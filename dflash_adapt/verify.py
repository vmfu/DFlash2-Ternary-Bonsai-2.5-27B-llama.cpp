"""Verify the unwrap formula against a prism.hadamard target.

Two checks:

algebraic   ``H`` is an involution and the signs are +-1, so re-rotating an
            unwrapped row with the engine's forward transform
            (``x' = H (signs * x)``, ``build_hadamard_input``) must return the
            stored row.  Guards the implementation.
measured    with a layer-input tap of the target (the input to layer 0 is the
            primal embedding of each token), ``cos(unwrap(z), L0)`` must be
            >= 0.9999 for every tapped token.  Guards the semantics: which
            side is rotated and in which order signs and H apply.  Taps come
            from instrumented llama.cpp builds, so this check is optional.

Usage::

    python -m dflash_adapt.verify --target trunk.gguf [--tap taps.dsh] [--rows 2048]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .build import EMB, HEAD
from .gguf_tables import (cosine_rows, dequant_rows, fwht, hadamard_info, hadamard_matrix,
                          open_gguf, read_tap, rows_raw, sign_vector, tensor_shape, unwrap)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--tap", help="DFSH layer-input tap of the target (layers must include 0)")
    ap.add_argument("--rows", type=int, default=2048, help="rows for the algebraic check")
    ap.add_argument("--min-cos", type=float, default=0.9999)
    a = ap.parse_args(argv)

    target = open_gguf(a.target)
    info = hadamard_info(target)
    ok = True
    if EMB not in info.inverse_names:
        print(f"FAIL: {EMB} is not listed in prism.hadamard.inverse_weight_names ({info.inverse_names})")
        ok = False
    if HEAD not in info.folded_names:
        print(f"WARN: {HEAD} is not listed in prism.hadamard.weight_names; the head may not be folded")

    rng = np.random.default_rng(0)
    probe = rng.standard_normal((4, info.block)).astype(np.float32)
    err = float(np.max(np.abs(fwht(probe, info.block) - probe @ hadamard_matrix(info.block).T)))
    print(f"FWHT vs explicit Sylvester matrix: max|d| = {err:.2e}")
    ok &= err < 1e-4

    for name in (EMB, HEAD):
        if name not in [t.name for t in target.tensors]:
            continue
        ne0, _, qt = tensor_shape(target, name)
        signs = sign_vector(info, ne0)
        raw, qt = rows_raw(target, name, 0, a.rows)
        z = dequant_rows(raw, qt, ne0)
        back = fwht(signs[None, :] * unwrap(z, signs, info.block), info.block)
        scale = float(np.abs(z).max()) or 1.0
        err = float(np.max(np.abs(back - z))) / scale
        print(f"algebraic round-trip {name}: max|d| / max|z| = {err:.2e}")
        ok &= err < 1e-4

    if a.tap:
        tap = read_tap(a.tap)
        if 0 not in tap["layers"]:
            raise SystemExit("the tap does not include layer 0")
        l0 = tap["feats"][:, tap["layers"].index(0), :]
        ne0, _, qt = tensor_shape(target, EMB)
        signs = sign_vector(info, ne0)
        raw2d, qt = rows_raw(target, EMB)
        z = dequant_rows(np.ascontiguousarray(raw2d[tap["tokens"]]), qt, ne0)
        h = unwrap(z, signs, info.block)
        c_raw = cosine_rows(z, l0)
        c = cosine_rows(h, l0)
        norm = float(np.mean(np.linalg.norm(z, axis=1) / np.linalg.norm(l0, axis=1)))
        print(f"measured on {len(c)} tapped tokens: cos(raw row, L0) = {c_raw.mean():+.4f}; "
              f"cos(unwrap(row), L0) = {c.mean():.6f} (min {c.min():.6f}); |z|/|L0| = {norm:.4f}")
        ok &= float(c.min()) >= a.min_cos and abs(norm - 1.0) < 1e-2
    else:
        print("no --tap given: semantic check skipped (algebraic check only)")

    print("VERIFY:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
