"""Reading, dequantizing and unwrapping the Hadamard-latent tables of a GGUF target.

A ``prism.hadamard`` target (for example Ternary Bonsai 2.5 27B) stores its
token embedding table rotated and folds every weight that reads the
residual stream.  At run time llama.cpp restores the primal basis right
after the embedding lookup (``llm_graph_context::build_tok``)::

    h = signs * (H z)        z: stored (rotated) row, h: primal embedding

where ``H`` is the normalized Sylvester-Walsh-Hadamard transform applied
per block along the last axis and ``signs`` is a +-1 vector as wide as the
embedding.  The same relation turns the folded output head into a primal
one, row-wise along the input axis::

    W_primal[i, v] = signs[i] * (H W_folded)[i, v]

Dependencies: numpy and ``gguf`` (gguf-py) from a llama.cpp tree that knows
the target's tensor types (``Q2_0`` arrived with the Hadamard runtime).
"""
from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass

import numpy as np


def _import_gguf():
    extra = os.environ.get("DFLASH_GGUF_PY")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    try:
        import gguf
    except ImportError as exc:
        raise SystemExit(
            "gguf-py is required: `pip install gguf` or point DFLASH_GGUF_PY "
            "(or PYTHONPATH) at llama.cpp/gguf-py from a tree that supports "
            "the target's tensor types") from exc
    return gguf


gguf = _import_gguf()
QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


@dataclass
class HadamardInfo:
    block: int                  # Hadamard block size (power of two)
    widths: np.ndarray          # widths of the explicit sign vectors (empty for sign_mode identity)
    values: np.ndarray          # concatenated +-1 sign values
    inverse_names: list         # tables stored rotated (need the inverse)
    folded_names: list          # weights stored folded
    version: int = 1            # prism.hadamard.version
    tied: bool = False          # prism.hadamard.tied_output (version 2): no output.weight, the head IS the latent table


def open_gguf(path):
    return gguf.GGUFReader(path, "r")


def read_array(reader, key, dtype=np.int32):
    """Full array of a GGUF KV field (ReaderField.data holds indices into parts)."""
    fld = reader.fields[key]
    items = [np.asarray(fld.parts[i]).reshape(-1) for i in fld.data]
    return np.concatenate(items).astype(dtype) if items else np.array([], dtype=dtype)


def _read_strings(reader, key):
    fld = reader.fields[key]
    return [bytes(fld.parts[i]).decode("utf-8", "replace") for i in fld.data]


def hadamard_info(reader) -> HadamardInfo:
    version = int(read_array(reader, "prism.hadamard.version", np.uint32)[0])
    if version not in (1, 2):
        raise SystemExit(f"unsupported prism.hadamard.version {version} (known: 1 and 2)")
    tied = version == 2
    if "prism.hadamard.tied_output" in reader.fields:
        tied = bool(read_array(reader, "prism.hadamard.tied_output", np.uint8)[0])
    if tied != (version == 2):
        raise SystemExit("prism.hadamard version 2 requires tied_output=true; version 1 forbids it")
    # sign_mode identity keeps no sign tables; the transform then uses +1 everywhere
    if "prism.hadamard.sign_widths" in reader.fields:
        widths = read_array(reader, "prism.hadamard.sign_widths", np.int32)
        values = read_array(reader, "prism.hadamard.sign_values", np.int32)
    else:
        widths = values = np.zeros(0, np.int32)
    return HadamardInfo(
        block=int(read_array(reader, "prism.hadamard.block_size", np.uint32)[0]),
        widths=widths,
        values=values,
        inverse_names=_read_strings(reader, "prism.hadamard.inverse_weight_names") if
        "prism.hadamard.inverse_weight_names" in reader.fields else [],
        folded_names=_read_strings(reader, "prism.hadamard.weight_names"),
        version=version,
        tied=tied,
    )


def sign_vector(info: HadamardInfo, width: int) -> np.ndarray:
    off = 0
    for w in info.widths:
        if w == width:
            return info.values[off:off + w].astype(np.float32)
        off += int(w)
    if info.widths.size == 0:
        return np.ones(width, np.float32)          # sign_mode identity
    raise KeyError(f"no sign vector of width {width} (widths: {info.widths.tolist()})")


def tensor_shape(reader, name):
    t = next(x for x in reader.tensors if x.name == name)
    return int(t.shape[0]), int(t.shape[1]), QT(t.tensor_type)


def rows_raw(reader, name, row_start=0, row_end=None):
    """Raw bytes of tensor rows (axis ne1): uint8 [n_rows, bytes_per_row]."""
    t = next(x for x in reader.tensors if x.name == name)
    ne0, ne1 = int(t.shape[0]), int(t.shape[1])
    qt = QT(t.tensor_type)
    if qt in (QT.F32,):
        row_bytes = ne0 * 4
    elif qt in (QT.F16, QT.BF16):
        row_bytes = ne0 * 2
    else:
        block_size, type_size = gguf.constants.GGML_QUANT_SIZES[qt]
        if ne0 % block_size:
            raise SystemExit(f"{name}: ne0={ne0} is not a multiple of the {qt.name} block")
        row_bytes = ne0 // block_size * type_size
    raw = np.frombuffer(memoryview(t.data).cast("B"), dtype=np.uint8)
    if raw.size != row_bytes * ne1:
        raise SystemExit(f"{name}: {raw.size} bytes, expected {row_bytes} x {ne1}")
    raw = raw.reshape(ne1, row_bytes)
    row_end = ne1 if row_end is None else row_end
    return raw[row_start:row_end], qt


def dequant_rows(raw, qt, ne0):
    """uint8 [n, bytes_per_row] -> float32 [n, ne0] through gguf-py."""
    data = np.ascontiguousarray(raw)
    if qt == QT.F32:
        return data.view("<f4").astype(np.float32)
    if qt == QT.F16:
        return data.view("<f2").astype(np.float32)
    out = gguf.quants.dequantize(data, qt)
    return np.asarray(out, dtype=np.float32).reshape(raw.shape[0], ne0)


def table_rows(reader, name, chunk=16384, limit=None):
    """Whole table dequantized to float32 [ne1, ne0], streamed by row chunks."""
    ne0, ne1, qt = tensor_shape(reader, name)
    n = ne1 if limit is None else min(limit, ne1)
    out = np.empty((n, ne0), dtype=np.float32)
    for s in range(0, n, chunk):
        raw, _ = rows_raw(reader, name, s, min(n, s + chunk))
        out[s:s + raw.shape[0]] = dequant_rows(raw, qt, ne0)
    return out


def fwht(x, block):
    """Normalized Hadamard transform along the last axis, per ``block`` elements."""
    shape = np.shape(x)
    y = np.array(x, dtype=np.float32, copy=True).reshape(-1, block)
    h = 1
    while h < block:
        v = y.reshape(-1, block // (2 * h), 2, h)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        h *= 2
    return (y / np.float32(np.sqrt(block))).reshape(shape)


def unwrap(z, signs, block):
    """Rotated rows -> primal rows: h = signs * (H z)."""
    return signs * fwht(z, block)


def cosine_rows(a, b):
    num = np.sum(a.astype(np.float64) * b.astype(np.float64), axis=-1)
    return num / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def hadamard_matrix(block):
    """Explicit matrix as llama.cpp builds it (parity of ``row & col``)."""
    idx = np.arange(block, dtype=np.int64)
    par = np.bitwise_and(idx[:, None], idx[None, :])
    for shift in (16, 8, 4, 2, 1):
        par = par ^ (par >> shift)
    return np.where(par & 1, -1.0, 1.0).astype(np.float32) / np.float32(np.sqrt(block))


def read_tap(path):
    """DFSH layer-input tap (one record, interleaved per token): per token
    ``int32 topk_ids[topk]``, ``float32 topk_logits[topk]``,
    ``float32 feat[n_layers * n_embd]``.  Returns dict with ``tokens`` and
    ``feats`` [n_tokens, n_layers, n_embd]."""
    with open(path, "rb") as f:
        assert f.read(4) == b"DFSH", "not a DFSH dump"
        _ver, n_layers = struct.unpack("<II", f.read(8))
        layer_ids = struct.unpack("<%dI" % n_layers, f.read(4 * n_layers))
        n_embd, proj_dim, topk, n_vocab = struct.unpack("<IIII", f.read(16))
        assert proj_dim == 0, "tap dumps are expected without projection"
        (n_tok,) = struct.unpack("<I", f.read(4))
        tokens = np.frombuffer(f.read(4 * n_tok), dtype=np.int32)
        stride = topk * 2 + n_layers * n_embd
        body = np.frombuffer(f.read(stride * 4 * n_tok), dtype=np.float32)
        assert body.size == stride * n_tok, "truncated record"
    body = body.reshape(n_tok, stride)
    feats = body[:, topk * 2:].reshape(n_tok, n_layers, n_embd)
    return {"layers": list(layer_ids), "n_embd": n_embd, "topk": topk,
            "n_vocab": n_vocab, "tokens": tokens, "feats": feats}
