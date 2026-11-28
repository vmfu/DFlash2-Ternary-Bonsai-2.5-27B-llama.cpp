r"""Assemble an adapted DFlash2 draft card for a prism.hadamard target.

The stock draft borrows ``token_embd`` and ``output`` from the target.  On a
Hadamard-latent target both tensors are stored transformed, so the draft
reads rotated embedding rows and a folded head and accepts nothing.  The
adapted card ships both tables in the primal basis; llama.cpp then uses the
draft's own tensors (both are optional in the DFlash architecture) instead
of borrowing.  The draft body is copied byte for byte.

Table quantization modes:
    q8_0            numpy only, compatible with ggml's ``quantize_row_q8_0``
    llama-quantize  tables are written as F32 and encoded by the engine's
                    own quantizer (Q4_K, Q6_K, ...), then read back verbatim

Usage::

    python -m dflash_adapt.build --target trunk.gguf --base-draft draft.gguf \
        --out adapted.gguf [--emb-only] [--tables q8_0|llama-quantize] \
        [--emb-type Q4_K] [--head-type Q6_K] [--llama-quantize PATH] \
        [--work-dir DIR] [--rows N]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from .gguf_tables import (QT, VT, cosine_rows, dequant_rows, fwht, hadamard_info,
                          open_gguf, rows_raw, sign_vector, tensor_shape, unwrap)

CHUNK = 16384
EMB = "token_embd.weight"
HEAD = "output.weight"


def log(msg):
    print(f"[build {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- Q8_0 (numpy)

def quant_q8_0(x):
    """float32 [n, ne0] -> uint8 [n, ne0/32*34]; block of 32: fp16 scale, int8.

    Scale = max/127, reciprocal = 127/max, mantissas rounded to nearest
    with halves away from zero, all in float32.  Kept exactly as used for
    the published cards so that their hashes are reproducible.
    """
    n = x.shape[0]
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    mx = np.abs(b).max(axis=1)
    d = (mx / np.float32(127)).astype(np.float32)
    idv = np.where(mx > 0, np.float32(127) / np.where(mx > 0, mx, 1), np.float32(0)).astype(np.float32)
    q = _roundf(b * idv[:, None]).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(n, -1)


def _roundf(v):
    a = np.abs(v)
    floored = np.floor(a)
    return np.sign(v) * (floored + np.floor(np.float32(2) * (a - floored)))


def dequant_q8_0(raw):
    n = raw.shape[0]
    b = np.ascontiguousarray(raw).reshape(-1, 34)
    d = b[:, :2].copy().view("<f2").astype(np.float32).reshape(-1)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(n, -1)


# ------------------------------------------------------------ GGUF writing

def copy_kv(source, writer):
    """Copy every KV pair except the architecture (written by the writer)
    and the reader's pseudo-fields ``GGUF.*``."""
    n = 0
    for key, fld in source.fields.items():
        if key == "general.architecture" or key.startswith("GGUF."):
            continue
        vt = fld.types[0]
        if vt == VT.ARRAY:
            st = fld.types[1]
            val = [bytes(fld.parts[i]) for i in fld.data] if st == VT.STRING \
                else [fld.parts[i][0] for i in fld.data]
            writer.add_key_value(key, val, VT.ARRAY, sub_type=st)
        else:
            part = fld.parts[fld.data[0]]
            val = bytes(part).decode("utf-8") if vt == VT.STRING else part[0]
            if key == "general.alignment":
                writer.add_custom_alignment(int(val))
            else:
                writer.add_key_value(key, val, vt)
        n += 1
    return n


def tensor_bytes(t):
    data = t.data
    raw = np.frombuffer(memoryview(data).cast("B"), dtype=np.uint8)
    shape = (*data.shape[:-1], data.shape[-1] * data.dtype.itemsize)
    return raw, shape


def write_gguf(path, source, tensors):
    """Write a GGUF with ``source``'s KV pairs and the given tensors.

    ``tensors``: list of (name, uint8 2-D array [rows, bytes_per_row],
    ggml type).  Tensors of ``source`` are not copied; callers pass them
    through ``tensor_bytes`` when they want a verbatim copy."""
    from gguf import GGUFWriter
    arch = bytes(source.fields["general.architecture"].parts[
        source.fields["general.architecture"].data[0]]).decode()
    w = GGUFWriter(path, arch)
    n_kv = copy_kv(source, w)
    for name, raw, qt in tensors:
        w.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return n_kv


def arch_of(reader):
    return bytes(reader.fields["general.architecture"].parts[
        reader.fields["general.architecture"].data[0]]).decode()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------ table building

def primal_tables(target, info, limit=None, emb_only=False):
    """Primal tables streamed by row chunks: yields (name, ne0, ne1, rows)."""
    names = [EMB] if emb_only else [EMB, HEAD]
    for name in names:
        ne0, ne1, _ = tensor_shape(target, name)
        signs = sign_vector(info, ne0)
        n = ne1 if limit is None else min(limit, ne1)
        for s in range(0, n, CHUNK):
            raw, qt = rows_raw(target, name, s, min(n, s + CHUNK))
            yield name, ne0, ne1, unwrap(dequant_rows(raw, qt, ne0), signs, info.block)


def build_q8_0(target, info, limit=None, emb_only=False):
    extra, stats, pos = {}, {}, {}
    for name, ne0, ne1, h in primal_tables(target, info, limit, emb_only):
        if name not in extra:
            n = ne1 if limit is None else min(limit, ne1)
            extra[name] = [np.empty((n, ne0 // 32 * 34), dtype=np.uint8), (ne0, n), QT.Q8_0]
            pos[name] = 0
        s = pos[name]
        extra[name][0][s:s + h.shape[0]] = quant_q8_0(h)
        if s == 0:
            c = cosine_rows(dequant_q8_0(extra[name][0][:h.shape[0]]), h)
            stats[name] = (float(c.mean()), float(c.min()))
        pos[name] = s + h.shape[0]
    return {k: tuple(v) for k, v in extra.items()}, stats


def build_llama_quantize(target, info, base_draft, llama_quantize, work_dir,
                         emb_type="Q4_K", head_type="Q6_K", limit=None, emb_only=False):
    """F32 tables -> engine quantizer -> quantized tables (verbatim bytes)."""
    from gguf import GGUFWriter
    work = tempfile.mkdtemp(prefix="dflash-adapt-", dir=work_dir)
    try:
        n_kv = 0
        tensors = []
        shapes = {}
        for name, ne0, ne1, h in primal_tables(target, info, limit, emb_only):
            if name not in shapes:
                path = os.path.join(work, name.replace(".", "_") + ".f32")
                shapes[name] = [open(path, "wb"), (ne0, 0), path]
            fh, _, path = shapes[name]
            fh.write(h.astype("<f4").tobytes())
            shapes[name][1] = (ne0, shapes[name][1][1] + h.shape[0])
        for name, (fh, (ne0, n), path) in shapes.items():
            fh.close()
            mm = np.memmap(path, dtype="<f4", mode="r", shape=(n, ne0))
            raw = np.frombuffer(memoryview(mm).cast("B"), dtype=np.uint8).reshape(n, ne0 * 4)
            tensors.append((name, raw, QT.F32))
        f32_gguf = os.path.join(work, "tables_f32.gguf")
        n_kv = write_gguf(f32_gguf, base_draft, tensors)
        log(f"F32 tables written ({n_kv} KV pairs): {os.path.getsize(f32_gguf) / 2**30:.2f} GiB")
        out_gguf = os.path.join(work, "tables_quant.gguf")
        cmd = [llama_quantize, "--pure",
               "--token-embedding-type", emb_type, "--output-tensor-type", head_type,
               f32_gguf, out_gguf, "Q8_0"]
        log("running: " + subprocess.list2cmdline(cmd))
        subprocess.run(cmd, check=True)
        r = open_gguf(out_gguf)
        extra = {}
        for name in shapes:
            t = next(x for x in r.tensors if x.name == name)
            qt = QT(t.tensor_type)
            ne0, ne1 = int(t.shape[0]), int(t.shape[1])
            raw = np.frombuffer(memoryview(t.data).cast("B"), dtype=np.uint8)
            extra[name] = (raw.reshape(ne1, raw.size // ne1), (ne0, ne1), qt)
        return extra, work
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise


def assemble(out, base_draft, extra):
    """Write the card: draft body verbatim + the primal tables."""
    tensors = []
    for t in base_draft.tensors:
        raw, shape = tensor_bytes(t)
        tensors.append((t.name, raw.reshape(shape), QT(t.tensor_type)))
    for name, (raw, (ne0, ne1), qt) in extra.items():
        tensors.append((name, raw, qt))
    n_kv = write_gguf(out, base_draft, tensors)
    return n_kv


def validate(out, base_draft, extra):
    r = open_gguf(out)
    base = {t.name: t for t in base_draft.tensors}
    same, bad = 0, []
    for t in r.tensors:
        if t.name in extra:
            ne0, ne1 = extra[t.name][1]
            qt = extra[t.name][2]
            ok = int(t.tensor_type) == int(qt) and list(map(int, t.shape)) == [ne0, ne1]
            log(f"  added {t.name}: {QT(t.tensor_type).name} {list(map(int, t.shape))} "
                f"{'OK' if ok else 'MISMATCH'}")
            if not ok:
                bad.append(t.name)
            continue
        b = base.get(t.name)
        if b is None:
            bad.append(t.name + " (unexpected)")
            continue
        ra, sa = tensor_bytes(t)
        rb, sb = tensor_bytes(b)
        if int(t.tensor_type) == int(b.tensor_type) and sa == sb and np.array_equal(ra, rb):
            same += 1
        else:
            bad.append(t.name)
    keys = lambda rr: {k for k in rr.fields if not k.startswith("GGUF.")}
    if keys(r) != keys(base_draft):
        bad.append("KV keys")
    log(f"validation: draft body verbatim {same}/{len(base_draft.tensors)}"
        + (f"; MISMATCHES {bad}" if bad else ""))
    return not bad


def find_llama_quantize(hint):
    """Accept a PATH name, a file path or a llama.cpp binary directory."""
    if os.path.isdir(hint):
        for name in ("llama-quantize.exe", "llama-quantize"):
            p = os.path.join(hint, name)
            if os.path.isfile(p):
                return p
    found = shutil.which(hint) or (hint if os.path.isfile(hint) else None)
    if not found:
        raise SystemExit("llama-quantize not found: pass --llama-quantize <path or llama.cpp bin dir>")
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="Hadamard-latent target GGUF (e.g. Ternary-Bonsai-2.5-27B-Q2_0.gguf)")
    ap.add_argument("--base-draft", required=True, help="full-vocab DFlash2 draft GGUF (body is copied verbatim)")
    ap.add_argument("--out", required=True, help="output draft GGUF")
    ap.add_argument("--emb-only", action="store_true", help="embeddings only (control: the borrowed head still yields zero acceptance)")
    ap.add_argument("--tables", choices=["q8_0", "llama-quantize"], default="q8_0")
    ap.add_argument("--emb-type", default="Q4_K", help="embedding table type for --tables llama-quantize")
    ap.add_argument("--head-type", default="Q6_K", help="head table type for --tables llama-quantize")
    ap.add_argument("--llama-quantize", default="llama-quantize",
                    help="llama-quantize binary (name on PATH, path to the executable, or a directory holding it)")
    ap.add_argument("--work-dir", default=None, help="directory for intermediate files (default: temp)")
    ap.add_argument("--rows", type=int, default=None, help="limit table rows (smoke test only, card is not loadable)")
    a = ap.parse_args(argv)

    if a.tables == "llama-quantize":
        a.llama_quantize = find_llama_quantize(a.llama_quantize)

    target = open_gguf(a.target)
    info = hadamard_info(target)
    base_draft = open_gguf(a.base_draft)
    for name in ([EMB] if a.emb_only else [EMB, HEAD]):
        if name not in info.inverse_names and name not in info.folded_names:
            raise SystemExit(f"{name} of the target is neither rotated nor folded - is this a prism.hadamard target?")
    ne0 = tensor_shape(target, EMB)[0]
    signs = sign_vector(info, ne0)
    log(f"target: block={info.block}, signs +1 {int((signs > 0).sum())} / -1 {int((signs < 0).sum())}, "
        f"rotated tables {info.inverse_names}; draft: {len(base_draft.tensors)} tensors, arch {arch_of(base_draft)}")

    work = None
    if a.tables == "q8_0":
        extra, stats = build_q8_0(target, info, a.rows, a.emb_only)
        for name, (m, lo) in stats.items():
            log(f"A3 {name}: cos(f32 -> Q8_0) = {m:.6f} (min {lo:.6f})")
    else:
        extra, work = build_llama_quantize(target, info, base_draft, a.llama_quantize, a.work_dir,
                                           a.emb_type, a.head_type, a.rows, a.emb_only)
        for name, (raw, (n0, n1), qt) in extra.items():
            ref = np.memmap(os.path.join(work, name.replace(".", "_") + ".f32"), dtype="<f4", mode="r")
            k = min(2048, raw.shape[0])
            c = cosine_rows(dequant_rows(raw[:k], qt, n0), np.array(ref[:k * n0]).reshape(k, n0))
            log(f"A3 {name}: cos(f32 -> {qt.name}) = {c.mean():.6f} (min {c.min():.6f})")
    try:
        n_kv = assemble(a.out, base_draft, extra)
        log(f"written {os.path.basename(a.out)}: {n_kv} KV pairs, "
            f"{len(base_draft.tensors) + len(extra)} tensors, {os.path.getsize(a.out) / 2**30:.2f} GiB")
        ok = validate(a.out, base_draft, extra)
        log(f"sha256 {sha256_file(a.out)}")
        return 0 if ok else 1
    finally:
        if work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
