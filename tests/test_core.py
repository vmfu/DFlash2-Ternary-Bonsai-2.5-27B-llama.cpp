"""Unit tests for the pieces that must be bit-faithful: the Hadamard transform,
the Q8_0 encoder, table dequantization and GGUF round-trips.

Run from the repository root::

    python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dflash_adapt import build, gguf_tables as gt  # noqa: E402

gguf = gt.gguf
QT = gt.QT
VT = gt.VT


class HadamardTests(unittest.TestCase):
    def test_fwht_matches_explicit_matrix(self):
        for block in (4, 16, 1024):
            x = np.random.default_rng(0).standard_normal((5, 2 * block)).astype(np.float32)
            ref = np.concatenate([x[:, :block] @ gt.hadamard_matrix(block).T,
                                  x[:, block:] @ gt.hadamard_matrix(block).T], axis=1)
            self.assertLess(float(np.max(np.abs(gt.fwht(x, block) - ref))), 1e-5)

    def test_fwht_is_involution(self):
        x = np.random.default_rng(1).standard_normal((3, 5120)).astype(np.float32)
        self.assertLess(float(np.max(np.abs(gt.fwht(gt.fwht(x, 1024), 1024) - x))), 2e-5)

    def test_unwrap_round_trip_with_signs(self):
        x = np.random.default_rng(2).standard_normal((3, 5120)).astype(np.float32)
        signs = np.where(np.random.default_rng(3).random(5120) < 0.5, -1.0, 1.0).astype(np.float32)
        h = gt.unwrap(x, signs, 1024)                      # h = signs * (H z)
        back = gt.fwht(signs[None, :] * h, 1024)           # x' = H (signs * x)
        self.assertLess(float(np.max(np.abs(back - x))), 2e-5)


class QuantTests(unittest.TestCase):
    def test_q8_0_matches_gguf_py(self):
        x = np.random.default_rng(4).standard_normal((37, 5120)).astype(np.float32)
        mine = build.quant_q8_0(x)
        ref = gguf.quants.quantize(x, QT.Q8_0).reshape(37, -1)
        self.assertEqual(mine.shape, ref.shape)
        d_mine = build.dequant_q8_0(mine)
        d_ref = gguf.quants.dequantize(np.ascontiguousarray(ref), QT.Q8_0).reshape(37, -1)
        step = float(np.abs(x).max()) / 127 * 1.01
        self.assertLess(float(np.max(np.abs(d_mine - d_ref))), step)

    def test_q8_0_zero_block(self):
        x = np.zeros((1, 64), dtype=np.float32)
        raw = build.quant_q8_0(x)
        self.assertTrue(np.all(raw == 0))
        self.assertTrue(np.all(build.dequant_q8_0(raw) == 0))

    def test_dequant_rows_q2_0(self):
        # 00=-1, 01=0, 10=+1, 11=+2 (ggml-quants.c, dequantize_row_q2_0); block 64
        if QT.Q2_0 not in gguf.constants.GGML_QUANT_SIZES:
            self.skipTest("gguf-py without Q2_0 support")
        codes = np.tile(np.array([0, 1, 2, 3], dtype=np.uint8), 16)      # 64 values
        qs = np.zeros(16, dtype=np.uint8)
        for j in range(64):
            qs[j // 4] |= codes[j] << (2 * (j % 4))
        block = np.concatenate([np.array([0.5], dtype="<f2").view(np.uint8), qs]).reshape(1, 18)
        out = gt.dequant_rows(block, QT.Q2_0, 64)
        np.testing.assert_allclose(out[0], np.tile(np.array([-0.5, 0.0, 0.5, 1.0], dtype=np.float32), 16))


class DepthBenchFillerTests(unittest.TestCase):
    def test_fillers_share_structure(self):
        from dflash_adapt import depth_bench
        en, ru = depth_bench.FILLERS["en"], depth_bench.FILLERS["ru"]
        self.assertEqual(sorted(en), sorted(ru))
        self.assertEqual(sorted(en["needles"]), sorted(ru["needles"]))
        for name in depth_bench.PLANT_AT.values():
            self.assertEqual(en["needles"][name][2], ru["needles"][name][2])
        for filler in (en, ru):
            self.assertIn("{n}", filler["packet"])
            self.assertEqual(len(filler["needles"]["N1"]), 3)


def close_reader(r):
    """Release the memory maps of a GGUFReader (Windows keeps open files locked)."""
    for m in [getattr(r, "data", None)] + [t.data for t in r.tensors]:
        mm = getattr(m, "_mmap", None)
        if mm is not None:
            mm.close()


class GgufRoundTripTests(unittest.TestCase):
    def test_write_and_validate(self):
        from gguf import GGUFReader, GGUFWriter
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            src_path = os.path.join(tmp, "src.gguf")
            w = GGUFWriter(src_path, "dflash")
            w.add_uint32("dflash.block_size", 8)
            w.add_string("general.name", "source")
            w.add_array("dflash.target_layers", [6, 20])
            w.add_bool("dflash.attention.causal", True)
            w.add_tensor("body.weight", np.arange(12, dtype=np.float32).reshape(3, 4))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            src = gt.open_gguf(src_path)
            x = np.random.default_rng(5).standard_normal((5, 5120)).astype(np.float32)
            extra = {"token_embd.weight": (build.quant_q8_0(x), (5120, 5), QT.Q8_0)}
            tensors = []
            for t in src.tensors:
                raw, shape = build.tensor_bytes(t)
                tensors.append((t.name, raw.reshape(shape), QT(t.tensor_type)))
            for name, (raw, _, qt) in extra.items():
                tensors.append((name, raw, qt))
            out_path = os.path.join(tmp, "out.gguf")
            build.write_gguf(out_path, src, tensors)
            self.assertTrue(build.validate(out_path, src, extra))
            r = GGUFReader(out_path)
            self.assertEqual(len(r.tensors), 2)
            got = gt.dequant_rows(*gt.rows_raw(r, "token_embd.weight"), 5120)
            self.assertLess(float(np.max(np.abs(got - x))), float(np.abs(x).max()) / 127 * 1.01)
            self.assertEqual(int(gt.read_array(r, "dflash.target_layers")[0]), 6)
            self.assertEqual(int(gt.read_array(r, "dflash.block_size", np.uint32)[0]), 8)
            close_reader(r)
            close_reader(src)


if __name__ == "__main__":
    unittest.main()
