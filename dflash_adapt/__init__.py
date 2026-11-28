"""Adapt a full-vocab DFlash2 draft GGUF to a prism.hadamard (Hadamard-latent)
target so that it drafts on stock llama.cpp.

Tools:
    verify          -- check the unwrap formula against the target (algebraic
                       round-trip and, with a layer tap, measured cosines)
    build           -- assemble the adapted draft card
    check_lossless  -- greedy output of a server must match the bare target
    bench           -- decode rate plus draft acceptance from /metrics
    depth_bench     -- decode / acceptance / needles ladder over context depth
"""

__version__ = "1.0.0"
