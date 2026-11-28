# Measurements

All numbers were taken on one workstation in one session (28 November 2026):
RTX 4070 Ti SUPER 16 GB, Windows, stock llama.cpp **b12345** (0.9.0-dev,
CUDA 13.5). Sampling follows the target's thinking-mode chain (temperature
1.0, top_p 0.95, top_k 20, min_p 0). Each variant was run six times in two
server restarts; run-to-run spread is large, so treat the ordering of the
variants as a strong hint rather than a settled result.

## Artifacts

| Artifact | Size | SHA-256 |
|---|---|---|
| Target `Ternary-Bonsai-2.5-27B-Q2_0.gguf` (prism-ml) | 7.67 GiB | `84496171ca79d4d3…` |
| Draft body `Qwen3.8-27B-DFlash2-Q4_K_M-tier1.gguf` | 1137 MiB | `6f985b5c4beebd7b…` |
| Card, embedding Q4_K + head Q6_K | 2,950,837,984 B | `b2a6bb8a3c8afde618f990aaa856654a840ac63a22f37db485cc28d8619fef82` |
| Card, both Q8_0 | 3,894,453,984 B | `ddad3dcdd8004a65a990e240f0177bf0c02363d4f16fcd6b36be37257d3370aa` |
| Card, both Q4_K | 2,623,055,584 B | `fc01b48102955fe63e1a61986783ea3c0a260707bd16b22e382ff604681cca5a` |
| Control, embedding only (Q8_0, not published) | 2,543,593,120 B | `f3f2eb95d4751a6ad18fa3289d0160981f46f2cd6e0ac8095c630efdaddde049` |

The draft body has 81 tensors; in every card all 81 are byte-identical to
the body and the KV pairs are byte-identical too. Rebuilding the Q8_0 card
from the target and the draft body with `dflash_adapt.build` reproduces its
SHA-256 exactly.

## Verification of the unwrap formula

Target metadata: `prism.hadamard.version 1`, block size 1024, transform
`normalized-sylvester-walsh-hadamard`, explicit sign vector of width 5120
with 2481 entries of +1 and 2639 of −1 (not a constant sign), rotated table
`token_embd.weight`, folded `output.weight`. Both target tables are `Q2_0`
(357.58 MB each; block of 64: fp16 scale + 16 bytes of trits, value
`(q − 1) · d`).

Measured against a layer-input tap of the target (input to layer 0 for 256
tokens), `cos(unwrap(z), L0)`:

| Quantity | Value |
|---|---|
| Raw stored row vs layer-0 input | −0.0001 |
| `signs ⊙ (H z)` vs layer-0 input | **1.000000** (min 1.000000) |
| `H z` without signs | −0.10 |
| `H (signs ⊙ z)` (wrong order) | +0.003 |
| ‖z‖ / ‖L0‖ | 1.0000 |

Algebraic round-trip (`H (signs ⊙ (signs ⊙ (H z)))` against `z`): exact.
Head orientation on random vectors, `cos(W_primalᵀ x, W_foldedᵀ H (signs ⊙ x))`:
1.000000.

Quantization error of the tables against the float32 unwrap (cosine, first
2048 rows):

| Table type | Embedding | Head |
|---|---|---|
| Q8_0 | 0.999985 (min 0.999913) | 0.999986 (min 0.999964) |
| Q6_K | – | 0.999842 (min 0.999673) |
| Q4_K | 0.997170 (min 0.994515) | 0.997460 (min 0.996003) |

The Q4_K and Q6_K tables were encoded by the engine's own `llama-quantize`
(`--pure --token-embedding-type … --output-tensor-type …`).

## Decode at 8k context

Fixed coding prompt, 700 completion tokens, thinking on, `n_max 4`,
`p_min 0`. Decode is completion tokens divided by the wall time of the
request. `tau` is tokens emitted per verification round.

| Variant | Runs, t/s | Pooled | Median | tau per run | VRAM used |
|---|---|---|---|---|---|
| Target alone | 55.8, 56.5, 56.8 | 56.4 | 56.5 | – | 8.3 GiB |
| Embedding Q4_K + head Q6_K | 59.6, 65.7, 73.8 · 77.4, 65.9, 76.0 | **69.1** | **71.7** | 2.74, 2.85, 3.28 · 3.70, 2.87, 3.19 | 12,059 MiB |
| Both Q8_0 | 64.7, 51.4, 65.3 · 52.9, 84.1, 66.6 | 62.6 | 65.0 | 2.90, 2.15, 2.77 · 2.29, 3.70, 2.88 | 12,342 MiB |
| Both Q4_K | 60.8, 52.0, 50.8 · 57.4, 77.9, 49.7 | 56.7 | 55.1 | 2.87, 2.19, 2.18 · 2.54, 3.37, 2.16 | 11,747 MiB |
| Original draft, not adapted | – | 23–25 | – | 1.00 | – |
| Control, embedding only (Q8_0) | 25.1, 25.5, 25.3 | 25.3 | 25.3 | 1.00 | 11,055 MiB |

Acceptance of the recommended variant over the first three runs: 44–68 % of
drafted tokens; per-position acceptance 62.8 / 41.4 / 29.5 / 22.4 %.

Other settings on the Q8_0 card: `n_max 7` gave 51.2, 39.3, 78.8 t/s
(pooled 52.0); `p_min 0.2` gave 56.7, 54.6, 56.6 (pooled 55.9).

### Window with every layer on the GPU

Server left to fit the context (`-ctk q4_0 -ctv q4_0 -ub 256
--spec-draft-n-ubatch 64`, no `-c`); target 65/65 layers and draft 6/6
layers on the GPU, about 15.27 GiB used and 0.79 GiB free:

| Configuration | Context |
|---|---|
| Target alone | 262,144 |
| Target + card, both Q4_K | 199,936 |
| Target + card, embedding Q4_K + head Q6_K | 185,600 |
| Target + card, both Q8_0 | 172,288 |
| Target's own MTP head file (for reference) | 229,888 |

The draft's embedding table is placed in host memory; only its head
occupies VRAM. With a context that does not fit, the server moves target
layers to the CPU without an error (decode falls to 6–7 t/s).

## Decode versus context fill

Measured with `python -m dflash_adapt.depth_bench` (the tool in this
repository; raw results in `docs/ladders/`). The context is filled in
packets of 3–5k tokens of boilerplate: one technical paragraph repeated,
closed by a one-line confirmation. At each level a prose question (384
tokens) and the coding prompt (400 tokens) are sent and never kept in the
conversation, then every needle planted so far (in the first turn, after 32k
and after 131k) is asked for. Decode is the server-side `eval time` of the
probe; `tau` and acceptance are the `/metrics` deltas over the probe.
Thinking is on for the whole session and every pass runs on a fresh server.
The filler text and the needles are English except where marked Russian
(`--filler ru`); the probes are always English.

**Target alone, two passes** (window 262,144; prose / code in t/s; the
second pass adds a level at 186k):

| Fill | Pass 1 | Pass 2 | Prefill, pass 1 / pass 2 | Needles |
|---|---|---|---|---|
| 8,233 | 52.9 / 53.0 | 51.1 / 51.4 | 1241 / 1258 t/s | 1 of 1 |
| 32,862 | 43.2 / 43.8 | 44.5 / 44.0 | 1066 / 1092 t/s | 1 of 1 |
| 65,630 | 36.5 / 37.5 | 37.6 / 37.8 | 875 / 892 t/s | 2 of 2 |
| 131,104 | 28.7 / 29.1 | 28.4 / 29.1 | 673 / 681 t/s | 2 of 2 |
| 186,082 | – | 24.1 / 24.2 | – / 520 t/s | 3 of 3 |
| 259,524 / 259,503 | 19.6 / 19.7 | 19.5 / 19.5 | 464 / 424 t/s | 3 of 3 |

The two passes agree within 4 % at every common level.

**Recommended card (embedding Q4_K + head Q6_K), window 185,600.** Three
passes on fresh servers, in this order: English filler, English filler,
Russian filler. Values are t/s with `tau` in brackets; "card / target" is
the mean of the six probes at the level:

| Fill | Target alone, prose / code | Card, prose | Card, code | Card / target |
|---|---|---|---|---|
| ~8k | 52.9 / 53.0 | 45.5 (2.02) · 44.2 (1.96) · 50.9 (2.26) | 48.9 (2.19) · 50.5 (2.24) · 45.4 (2.01) | 0.90 |
| ~33k | 43.2 / 43.8 | 34.8 (1.82) · 39.7 (2.08) · 37.5 (1.95) | 36.5 (1.91) · 42.9 (2.25) · 45.5 (2.38) | 0.91 |
| ~66k | 36.5 / 37.5 | 35.6 (2.22) · 38.0 (2.37) · 34.9 (2.18) | 40.7 (2.54) · 46.2 (2.89) · 33.1 (2.06) | 1.03 |
| ~131k | 28.7 / 29.1 | 30.8 (2.50) · 30.3 (2.46) · 30.9 (2.51) | 33.9 (2.77) · 30.9 (2.51) · 33.6 (2.74) | 1.10 |
| ~183k | 24.1 / 24.2 | 23.6 (2.25) · 20.6 (1.94) · 21.0 (1.95) | 23.7 (2.27) · 33.7 (3.24) · 25.1 (2.36) | 1.02 |

Over the eight probes up to 131k the card / target ratio averages 0.98
(0.81 to 1.23 per probe). Acceptance over the 30 probes: 21–56 % of drafted
tokens (mean 32.5 %). Every needle was found at every level in every pass.
The fill packets prefilled at 84–101 % of the target's prefill rate at the
same levels (mostly 90–98 %).

**What decides whether the draft pays is `tau`, not depth.** On this pair a
verification round costs about 2.3 single-token steps of the target,
whatever `tau` is: over the 30 probes of the recommended card,
`(tau / card rate) / (1 / target rate)` is 2.31 on average (2.24–2.38); the
Q8_0 card gives 2.38 (2.30–2.44) over its ten probes. The pair is therefore
faster than the target alone only when `tau` exceeds about 2.3, and its
speed-up is close to `tau / 2.3`. Over the probes of both cards:

| `tau` of the probe | Card / target |
|---|---|
| up to 2.3 | 0.75–0.98 |
| 2.3–2.4 | 0.95–1.04 |
| 2.5 and above | 1.04–1.48 |

In the ladders `tau` stayed between 1.8 and 2.4 over the first 32k tokens
(card 10 % slower than the target on average) and between 1.9 and 3.2
further in (parity to +17 % at 64k–183k). The levels use different prose
questions and every probe samples new text at temperature 1.0, so
level-to-level differences mix depth with the luck of the material: the
spread between passes of one level (`tau` 2.27 to 3.24 on the coding probe
at ~183k) is as large as the spread between levels. The single-request
benchmark at 8k above (`tau` 2.74–3.70, +22 %) is the favorable case, not a
lower bound; it also measures wall time per request, prefill included, which
sits a few percent below the server-side rate.

**Card with both tables in Q8_0, window 172,288.** One pass, English filler:

| Fill | Target alone, prose / code | Card, prose | Card, code | Card / target |
|---|---|---|---|---|
| ~8k | 52.9 / 53.0 | 39.9 (1.83) | 42.2 (1.93) | 0.78 |
| ~33k | 43.2 / 43.8 | 36.9 (1.97) | 64.9 (3.62) | 1.17 |
| ~66k | 36.5 / 37.5 | 36.7 (2.34) | 35.4 (2.24) | 0.97 |
| ~131k | 28.7 / 29.1 | 23.7 (1.92) | 34.1 (2.85) | 1.00 |
| ~170k | – | 22.2 (2.05) | 20.8 (1.92) | – |

Mean over the eight probes up to 131k: 0.98. Acceptance 21–66 %; every
needle found. The target ladders have no level near 170k.

**A first pass the night before** used an internal harness of the same
construction (same probes and levels, Russian filler and needles, one pass
per configuration). It gave higher values on the coding probe near the start
of the context, which the three passes above did not reproduce:

| Fill | Recommended card, prose / code (`tau`) | Q8_0 card, prose / code (`tau`) | Target alone |
|---|---|---|---|
| 8,237 | 48.5 / 78.3 (2.72 / 3.59) | 51.3 / 57.1 (2.43 / 2.57) | 52.8 / 52.8 |
| 32,757 | 37.6 / 52.7 (2.35 / 2.83) | 31.8 / 58.2 (2.17 / 3.09) | 44.5 / 44.7 |
| 65,594 | 42.3 / 32.2 (2.25 / 1.98) | 30.5 / 30.7 (1.89 / 1.90) | 37.8 / 38.0 |
| 131,131 | 26.3 / 31.5 (2.31 / 2.54) | 25.9 / 27.2 (2.15 / 2.19) | 28.8 / 29.0 |
| ~183k (Q8_0: ~170k) | 21.2 / 26.0 (2.20 / 2.46) | 20.7 / 28.6 (2.19 / 2.62) | about 24 / 24 |
| 229,091 | – | – | 21.3 / 21.3 |
| 259,588 | – | – | 19.7 / 19.7 |

Mean card / target over the eight probes up to 131k: 1.05 for the
recommended card, 0.94 for the Q8_0 card. The "about 24" for the target is
interpolated between 131k and 229k (the second pass above measured
24.1 / 24.2 at 186k). In that pass the fill packets prefilled 4–11 % slower
than with the target alone.

## Lossless

The draft never changes what the target computes. Greedy decoding
(temperature 0, thinking off, 400 tokens) on five prompts, recommended card
against the bare target:

| Prompt | Result |
|---|---|
| gcd (Euclid's algorithm) | differs at one point, 65 % into the output: target `modulo`, pair `taking the remainder` |
| hash map collisions | identical |
| merge two sorted lists | identical (255 tokens, natural stop) |
| binary search | identical |
| closures | identical |

Each server is deterministic: three repeats of the target gave the same
output, three repeats of the pair gave the same output. The single
divergence sits on two synonymous continuations of one sentence, which is
what a near-tie looks like when the target scores several tokens per
verification step instead of one (the likely cause; not measured directly,
the server returned no token probabilities for that position).

The Q8_0 card, the Q4_K card and the embedding-only control were each
checked on one further prompt (400 tokens, in Russian): identical to the
bare target for all three.

## Controls

| Configuration | Accepted / drafted | Decode |
|---|---|---|
| Original draft on the target (12 configurations, earlier session) | 0 / 5,932 | 23–25 t/s |
| Card with the embedding fixed, head still borrowed | 0 / 8,358 | 25.3 t/s |

The second row is the direct measurement of the second gap: a correct
embedding alone does not help while the borrowed head stays folded.

## Notes on method

- The server was started with `--metrics`; `tau` and acceptance come from
  the deltas of the `spec_decode_*` counters over a request.
- Depth probes and needle answers are not appended to the conversation. Left
  in the history, the model copies its own earlier answers at depth and
  acceptance inflates falsely (tau 2.04 → 3.75, acceptance 92 % at 64k in
  the first attempt).
- The thinking mode was held constant for a whole ladder session. The
  chat template changes its rendering from the first token when
  `enable_thinking` flips, which costs a full re-prefill (130 s at 131k).
- `nvidia-smi` was sampled once in the middle of a decode probe for the VRAM
  figures.
- Depth ladders carry one probe per level and pass. The prose question
  changes with the level (five questions rotate) and every probe samples new
  text at temperature 1.0, so `tau` differences between levels include the
  effect of the question; the pass-to-pass spread at one level is of the same
  size. The filler is repeated boilerplate, which is not a real conversation.
- `tau` and the cost of a verification round were derived from `/metrics`
  deltas and the server-side decode rate of the same request.
