# Measurements

## Tokens per verification round

A draft card is judged by **`tau`**, the number of tokens the target emits
per verification round (1.00 means no speculation). `tau` is a property of
the draft and of the material, not of the GPU. Its ceiling is `n_max + 1`:
5 for the DFlash2 cards (`n_max 4`) and 4 for the MTP head (`n_max 3`). The
share of drafted tokens that gets accepted depends on `n_max` as well, so it
is not comparable between the two and is not the headline number.

The reference is the **stock MTP head** that ships with the target (the
`-mtp` file, `--spec-type draft-mtp`, `n_max 3`, `p_min 0`): under llama.cpp
it is the only other way to speculate on this model. The MTP lane runs on
the `-mtp` file, the DFlash2 lanes on the base file. All rows come from one
session (29 November 2026), same prompts, same sampling chain.

**Sampled runs (temperature 1.0, thinking on), `tau` per card:**

| Card | Code, English | Code, multilingual | Prose, multilingual | All runs |
|---|---|---|---|---|
| Stock MTP head (`n_max 3`) | 2.63 (n=4, 2.35–3.26) | 2.37 (n=4, 2.09–2.84) | 2.10 (n=4, 1.83–2.30) | **2.38** (n=18) |
| Full vocabulary, embedding Q4_K + head Q6_K | 3.01 (n=4, 2.40–3.67) | 2.90 (n=4, 2.09–3.65) | 2.10 (n=4, 1.92–2.28) | **2.68** (n=18) |
| Combined, embedding Q2_K + head Q6_K on 98,304 tokens | 2.53 (n=10, 2.15–3.89) | 2.71 (n=4, 2.23–3.26) | 1.95 (n=4, 1.79–2.12) | **2.52** (n=24) |

Longer English code runs (700 tokens, six runs in two server restarts):
MTP 2.42 (2.21–2.63, acceptance 47.4 %), full vocabulary 2.71 (2.13–3.12,
43.0 %), combined 2.75 (2.12–3.82, 43.9 %).

**Greedy decoding (deterministic, same prompts):**

| Card | Code, English | Code, multilingual | Prose, multilingual |
|---|---|---|---|
| Stock MTP head (`n_max 3`) | 2.66 | 2.83 | 2.33 |
| Full vocabulary | 2.87 | 3.06 | 2.03 |
| Combined | 2.84 | 3.14 | 2.07 |

Reading:

- On code the DFlash2 cards earn more tokens per round than the MTP head in
  nine of ten comparisons (two code prompts, sampled and greedy runs), by
  7–22 %. The tenth (combined card, sampled English code) came out 4 % lower,
  within the spread of the runs.
- On multilingual prose the MTP head is ahead or level.
- Pooled over all sampled runs: full vocabulary +13 %, combined +6 % against
  the MTP head.
- `tau` moves a lot between sampled runs (1.8–3.9) because the material
  changes with every sample. Under greedy decoding the two DFlash2 cards
  produce the same text token for token; there the combined card is within
  3 % of the full-vocabulary card on every prompt.
- The MTP head's greedy text differs from the base file's at some point
  (near-ties under batched verification), so its greedy rows are same-prompt
  rather than strictly same-text.

All numbers were taken on one workstation over two sessions (28–29 November
2026): RTX 4070 Ti SUPER 16 GB, Windows, stock llama.cpp **b12345**
(0.9.0-dev, CUDA 13.5). Sampling follows the target's thinking-mode chain
(temperature 1.0, top_p 0.95, top_k 20, min_p 0). `tau`, the number of
tokens per verification round, is the primary metric; decode rates are
kept at the end as a hardware-dependent reference. Run-to-run spread is
large, so treat every ordering as a strong hint rather than a settled
result.

## Artifacts

| Artifact | Size | SHA-256 |
|---|---|---|
| Target `Ternary-Bonsai-2.5-27B-Q2_0.gguf` (prism-ml) | 7.67 GiB | `84496171ca79d4d3…` |
| Draft body `Qwen3.8-27B-DFlash2-Q4_K_M-tier1.gguf` | 1137 MiB | `6f985b5c4beebd7b…` |
| Card, embedding Q4_K + head Q6_K | 2,950,837,984 B | `b2a6bb8a3c8afde618f990aaa856654a840ac63a22f37db485cc28d8619fef82` |
| Card, both Q8_0 | 3,894,453,984 B | `ddad3dcdd8004a65a990e240f0177bf0c02363d4f16fcd6b36be37257d3370aa` |
| Card, both Q4_K | 2,623,055,584 B | `fc01b48102955fe63e1a61986783ea3c0a260707bd16b22e382ff604681cca5a` |
| Card, combined: embedding Q2_K + head Q6_K on 98,304 tokens | 2,023,573,248 B | `94ab3e6b12a2e1d638a4416b68f340f3819ae095216ad4544e2e8a8fb59f543d` |
| Control, embedding only (Q8_0, not published) | 2,543,593,120 B | `f3f2eb95d4751a6ad18fa3289d0160981f46f2cd6e0ac8095c630efdaddde049` |

The draft body has 81 tensors; in every card all 81 are byte-identical to
the body and the KV pairs are byte-identical too. Rebuilding the Q8_0 card
from the target and the draft body with `dflash_adapt.build` reproduces its
SHA-256 exactly. The combined card is the same body with the embedding in
Q2_K and the head restricted to 98,304 tokens (section below).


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

## What takes memory

A draft card has three parts. The draft body (5 layers and the candidate
selector, 81 tensors, about 1,127 MiB) and the head (`output.weight`) are
loaded into VRAM; the embedding table (`token_embd.weight`) is kept in
pinned host memory, one row being read per token. The head is read in full
at every draft step, so its size sets both the VRAM cost and the window.
Buffer sizes as the server reports them at load time:

| Card | Draft body, VRAM | Head, VRAM | Embedding, host RAM | VRAM total | Host RAM total |
|---|---|---|---|---|---|
| Combined, embedding Q2_K + head Q6_K on 98,304 tokens | 1,127 MiB | 394 MiB | 398 MiB | **1,522 MiB** | 398 MiB |
| Embedding Q4_K + head Q6_K | 1,127 MiB | 995 MiB | 682 MiB | 2,122 MiB | 682 MiB |
| Embedding Q4_K + head Q4_K | 1,127 MiB | 682 MiB | 682 MiB | 1,809 MiB | 682 MiB |
| Embedding Q8_0 + head Q8_0 | 1,127 MiB | 1,288 MiB | 1,288 MiB | 2,415 MiB | 1,288 MiB |
| Target alone (for reference) | – | – | – | 6,966 MiB | 341 MiB |
| Target with its own MTP head (for reference) | +228 MiB over the target | | | 7,194 MiB | 341 MiB |

### Window with every layer on the GPU

Server left to fit the context (`-ctk q4_0 -ctv q4_0 -ub 256
--spec-draft-n-ubatch 64`, no `-c`); target 65/65 layers and draft 6/6
layers on the GPU, about 15.27 GiB used and 0.79 GiB free (the combined
card: 14.9 GiB used, 1.1 GiB free):

| Configuration | Context |
|---|---|
| Target alone | 262,144 |
| Target + card, both Q4_K | 199,936 |
| Target + card, embedding Q4_K + head Q6_K | 185,600 |
| Target + combined card (head on 98,304 tokens) | 211,968 |
| Target + card, both Q8_0 | 172,288 |
| Target's own MTP head file (for reference) | 229,888 |

The draft's embedding table is placed in host memory; only its head
occupies VRAM. With a context that does not fit, the server moves target
layers to the CPU without an error (decode falls to 6–7 t/s).

## Reduced draft vocabulary

The combined card keeps 98,304 rows of the head (39.6 % of the target's
248,320 tokens) and a `d2t` table (I64) that maps draft rows to target token
ids. Stock llama.cpp b12345 reads the mapping from the tensor
(`DFlash using d2t mapping (draft_vocab_size = 98304)`) and requires the
type I64; with I32 it stops at an assertion.

- A token outside the list is never drafted. Nothing else changes: the rows
  of the head are byte-identical to the rows of the full head at the same
  token ids (checked on a sample of 1,014 rows), and the embedding is the
  same table as in the other cards.
- Paired greedy on three prompts: the combined card drafted and accepted
  the same numbers of tokens as the full-vocabulary card (835 drafted / 209
  rounds, 784 / 196, 1,175 / 294) and produced the same text.
- Sampled runs: within the spread of the full-vocabulary card (table above).
- The list is a third party's order (see `NOTICE.txt`). 75,625 of its ids are
  below 98,304; the rest are higher ids. A naive list of the first 98,304
  token ids would not work for multilingual material.
- Long material was not measured; rare tokens outside the list cost
  acceptance where they occur.

The embedding table of the combined card is quantized to Q2_K (398 MiB
instead of 682 MiB). On the paired greedy runs this moved `tau` by −1.0 %,
+2.6 % and +2.0 % on the three prompts; the text stayed the same. The
embedding never enters VRAM, so this only saves disk space and host memory.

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
checked on one further prompt (400 tokens, in another language): identical to the
bare target for all three.

## Controls

| Configuration | Accepted / drafted | Decode |
|---|---|---|
| Original draft on the target (12 configurations, earlier session) | 0 / 5,932 | 23–25 t/s |
| Card with the embedding fixed, head still borrowed | 0 / 8,358 | 25.3 t/s |

The second row is the direct measurement of the second gap: a correct
embedding alone does not help while the borrowed head stays folded.

## Stock MTP head against the combined card by context depth (Unsloth build)

A second engine and a second session (30 November 2026): Unsloth's llama.cpp
build `b12827-mix-034de92` on the same workstation. Nothing in the card is
specific to the build. The stock MTP head ran on the same trunk and the same
context flags as the reference. Both lanes used the `-mtp` file as the
trunk: the MTP lane with `--spec-type draft-mtp` (`n_min 0`, `n_max 3`,
`p_min 0`), the card lane without it, in which case the server reports the
head block as unused and loads nothing of it (layer count and memory are
those of the base file).

Method. One request per depth: the context is filled with repeated text (a
paragraph of about 115 tokens, or a Python listing of about 366 tokens for
the code rows) closed by a single task; five tasks rotate with the depth.
Every probe is its own conversation and every ladder runs on a fresh server.
`tau` and acceptance are the `/metrics` deltas over the request; decode is
the rate of the streamed chunks after the first few. Sampling as before
(temperature 1.0, top_p 0.95, top_k 20, min_p 0). Two passes per point, each
on a fresh server with new samples: the prose passes share their prompts,
the code passes use two task sets. Windows: 8,192 (q8_0 KV cache, default
micro-batch), 122,880 and 245,760 (q4_0 KV cache, `-ub 256
--spec-draft-n-ubatch 64`, plus `-fitt 512` at 245,760). Every layer of the
target and of the draft stayed on the GPU (66/66 and 6/6). Cells are
`tau` (acceptance %, verification rounds).

**Code, thinking off, 700 tokens per probe.** With thinking on, a 700-token
budget is spent on reasoning before any code appears, so code was measured
with thinking off.

| Window | Draft | Pass | 0.2k | 7k | 16k | 53k | 115k | 205k |
|---|---|---|---|---|---|---|---|---|
| 8k | Stock MTP head | 1 | 3.25 (75, 215) | 3.79 (93, 184) | – | – | – | – |
| 8k | Stock MTP head | 2 | 3.43 (81, 204) | 3.53 (85, 198) | – | – | – | – |
| 8k | Combined card | 1 | 4.14 (79, 169) | 4.02 (76, 174) | – | – | – | – |
| 8k | Combined card | 2 | 4.26 (82, 164) | 4.34 (84, 161) | – | – | – | – |
| 120k | Stock MTP head | 1 | 3.13 (71, 223) | – | 3.68 (89, 190) | 3.60 (87, 194) | 3.40 (80, 205) | – |
| 120k | Stock MTP head | 2 | 3.19 (73, 219) | – | 3.48 (83, 201) | 3.51 (84, 199) | 3.09 (70, 179) | – |
| 120k | Combined card | 1 | 3.97 (75, 176) | – | 4.51 (88, 155) | 4.06 (77, 172) | 3.88 (72, 180) | – |
| 120k | Combined card | 2 | 4.14 (79, 169) | – | 4.16 (80, 168) | 4.23 (81, 165) | 4.29 (83, 163) | – |
| 240k | Stock MTP head | 1 | 3.39 (80, 206) | – | 3.76 (92, 186) | 3.55 (85, 197) | 3.53 (85, 198) | 3.68 (90, 190) |
| 240k | Stock MTP head | 2 | 3.28 (76, 213) | – | 3.70 (90, 189) | 3.67 (89, 161) | 3.66 (89, 191) | 3.06 (69, 228) |
| 240k | Combined card | 1 | 3.42 (61, 204) | – | 4.16 (79, 168) | 4.14 (79, 169) | 3.99 (75, 175) | 4.45 (86, 157) |
| 240k | Combined card | 2 | 3.78 (70, 185) | – | 4.14 (79, 169) | 4.34 (83, 161) | 4.03 (76, 173) | 4.31 (83, 162) |

The card is ahead in all 22 comparisons (two passes at every depth of three
windows). On the mean of the two passes by 26 and 14 % (8k), 28, 21, 17 and
26 % (120k), 8, 11, 17, 12 and 30 % (240k). The MTP head is close to its
ceiling of 4 on this material; the card's ceiling is 5.

**Prose, thinking on, 256 tokens per probe.**

| Window | Draft | Pass | 0.2k | 7k | 16k | 53k | 115k | 205k |
|---|---|---|---|---|---|---|---|---|
| 8k | Stock MTP head | 1 | 3.00 (67, 85) | 2.33 (45, 109) | – | – | – | – |
| 8k | Stock MTP head | 2 | 3.26 (76, 78) | 2.14 (38, 119) | – | – | – | – |
| 8k | Combined card | 1 | 2.90 (47, 88) | 2.42 (36, 105) | – | – | – | – |
| 8k | Combined card | 2 | 3.15 (54, 81) | 2.76 (44, 92) | – | – | – | – |
| 120k | Stock MTP head | 1 | 3.15 (73, 81) | – | 2.04 (35, 125) | 2.30 (43, 111) | 2.19 (40, 116) | – |
| 120k | Stock MTP head | 2 | 2.93 (65, 87) | – | 2.74 (58, 93) | 2.03 (35, 125) | 2.28 (43, 112) | – |
| 120k | Combined card | 1 | 3.59 (66, 71) | – | 2.35 (34, 108) | 2.10 (28, 121) | 2.12 (28, 120) | – |
| 120k | Combined card | 2 | 3.09 (52, 78) | – | 2.22 (31, 115) | 2.21 (30, 115) | 2.74 (44, 93) | – |
| 240k | Stock MTP head | 1 | 3.40 (81, 75) | – | 2.32 (44, 110) | 2.87 (62, 89) | 2.33 (45, 109) | 2.44 (48, 104) |
| 240k | Stock MTP head | 2 | 2.80 (60, 88) | – | 2.27 (42, 112) | 1.85 (28, 138) | 2.17 (39, 117) | 2.32 (44, 110) |
| 240k | Combined card | 1 | 4.11 (79, 62) | – | 3.59 (65, 71) | 1.82 (21, 140) | 1.93 (23, 132) | 2.23 (31, 114) |
| 240k | Combined card | 2 | 3.12 (53, 78) | – | 2.06 (27, 124) | 2.07 (27, 123) | 1.98 (25, 129) | 2.41 (35, 106) |

No reliable leader. The card was ahead in both passes on a short context of
the 120k and 240k windows (3.1–4.1 against 2.8–3.4) and at 7k of the 8k
window; the MTP head in both passes at 115k of the 240k window and, by
3–4 %, on a short context of the 8k window. At the other six points the two
passes disagree on who leads; the pass-to-pass spread of a single cell
reaches 1.5 in `tau` (3.59 against 2.06 at 16k of the 240k window). A single
pass per point, as in an earlier reading of this build, is not enough to
rank the two drafts on prose.

**The same code prompts with thinking on** (600 tokens, three prompts, two
server restarts, 8k window): the card 2.40 / 2.29, 2.04 / 2.68, 2.03 / 2.77
(mean 2.37), the MTP head 2.72 / 2.67, 2.59 / 2.29, 2.66 / 2.60 (mean 2.59).
Within these budgets the output is reasoning, so the rows behave like prose.

**Window on this build** (combined card, `-ub 256 --spec-draft-n-ubatch 64`,
q4_0 KV cache, every layer on the GPU):

| Context | Fit target | Layers of the target on the GPU | VRAM free |
|---|---|---|---|
| 245,760 | 512 MiB | 66/66 | 1.0–1.2 GB |
| 256,000 | 512 MiB | 66/66 | 771 MiB |
| 262,144 | 512 MiB | 65/66 (`cannot meet free memory target of 512 MiB, need to reduce device memory by 5 MiB`) | 706 MiB |
| 262,144 | 480 MiB | 66/66 | 637 MiB after load, 499 MiB under load |

On stock b12345 the 245,760 configuration does not fit: three layers of the
target go to the CPU and decode falls to 10–20 t/s (session of 30 November,
morning). At 262,144 with a fit target of 480 MiB one code ladder was run:
`tau` 3.92 on a short context (147 t/s) and 4.29 at 250k (44 t/s).

**The card on the mainline builds b12774 and b12845** (8k window, the same
three code prompts with thinking on): it loads, maps the reduced draft
vocabulary (`DFlash using d2t mapping (draft_vocab_size = 98304)`) and
drafts as on b12345. `tau` 3.20 / 2.66 / 2.79 on b12774 and 1.90 / 2.56 /
2.52 on b12845, the first value being the first request after a server
start.

**Decode rates on this build** (t/s, mean of the two passes, card / MTP
head; code thinking off, prose thinking on):

| Window | 0.2k | 7k | 16k | 53k | 115k | 205k |
|---|---|---|---|---|---|---|
| 8k, code | 155 / 124 | 148 / 128 | – | – | – | – |
| 8k, prose | 118 / 119 | 94 / 81 | – | – | – | – |
| 120k, code | 154 / 120 | – | 141 / 112 | 98 / 81 | 68 / 51 | – |
| 120k, prose | 128 / 114 | – | 74 / 75 | 52 / 49 | 41 / 35 | – |
| 240k, code | 136 / 124 | – | 131 / 116 | 100 / 83 | 68 / 56 | 52 / 37 |
| 240k, prose | 139 / 117 | – | 89 / 74 | 47 / 55 | 34 / 36 | 28 / 26 |

On code the pair decoded 1.1–1.4 times as fast with the card as with the
MTP head at every depth; on prose the two were within about 20 % of each
other. A rough cost of a verification round on this build, from the
short-context code probes and the target's own 62 t/s there (bench-tiel):
`(tau / pair rate) × target rate` is about 1.7 single-token steps of the
target for either draft, against about 2.3 on b12345. That is why the same
`tau` yields more speed here.

## Calibrated tables: an importance matrix from the draft's own activations (1 December)

The two tables of a card are quantized from the primal tables of the target.
Up to the 1.1.0 cards this was done without an importance matrix, because
`llama-imatrix` cannot run a DFlash draft (it has no embedding and no head of
its own and needs the target's context). Importance matrices published for
the dense Qwen3.8-27B do not help either: they hold entries for the blocks
of the dense model only, none for `token_embd.weight` or `output.weight`.

The draft's activations can be collected inside a running speculative
session: a callback on the draft context sums the squares of the inputs of
every matrix multiplication of the draft (the head's input is the draft
body's own features). We used the patch by
[andrew-paul](https://huggingface.co/andrew-paul/Qwen3.8-27B-DFlash2-Q3_K_M-GGUF)
ported to b12345 (relaxed mode: draft batches of 1–8 rows and the top-level
`fc.weight` / `selector_hidden.weight` are included; stock filters keep 10 of
49 tensors), with three fixes of our own (named weights only, the data
callback always returns true, periodic saving). Calibration: 16 minutes of
live decoding on the combined card (code with thinking off, reasoning with
thinking on, prose, in two languages, 61,736 generated tokens, 21,764
verification rounds); `output.weight` got 107,232 rows, the largest input
weight is 34 times the mean.

Pipeline control: the head quantized to Q6_K from the F32 source without an
importance matrix is byte-identical to the head of the published combined
card (412,876,800 bytes). The head variants below differ from the combined
card only in the head quantization; the body variants only in the body.
Sampling as before; thinking on = 3 code prompts × 2 restarts on stock
b12345 plus 3 on Unsloth's build (n = 18); code = thinking off, two task
sets, 0.2k and 7k, both builds (n = 8); greedy = 6 prompts × 400 tokens on
both builds (n = 12), same text as the bare target on every card.

Ten cards were built from the same tables and body in the other
quantizations and measured in one session (every card on its own server,
interleaved); five of them were measured again in a second session with three
more restarts per card. `tau` on sampled text moves by about ±8 % between
sessions for one and the same card (the combined card: 2.55, then 2.71 on
thinking on), so only the two-session pooled column is used for conclusions.

| Card | Body | Head | Draft in VRAM | Greedy `tau` (n=12) | Thinking on, session 1 (n=18) | session 2 (n=18) | pooled | Code, thinking off (n=8) |
|---|---|---|---|---|---|---|---|---|
| Combined (published) | Q4_K_M | Q6_K, uncalibrated | 1,521 MiB | 2.37 | 2.55 | 2.71 | 2.63 | 4.09 |
| Calibrated head | Q4_K_M | Q6_K, imatrix | 1,521 MiB | 2.37 | 2.87 | – | 2.87 (+9 %) | 3.89 |
| Calibrated head | Q4_K_M | Q5_K, imatrix | 1,457 MiB | 2.37 | 2.71 | – | – | 3.96 |
| Calibrated head | Q4_K_M | Q4_K, imatrix | 1,397 MiB | 2.39 | 2.71 | 2.62 | 2.67 (+1 %) | 4.04 |
| Calibrated head | Q4_K_M | IQ4_XS, imatrix | 1,382 MiB | 2.36 | 2.77 | 2.56 | 2.67 (+1 %) | 4.06 |
| Control | Q4_K_M | Q5_K, uncalibrated | 1,457 MiB | 2.37 | 2.54 | – | – | 4.03 |
| Control | Q4_K_M | Q4_K, uncalibrated | 1,397 MiB | 2.38 | 2.40 | – | – | 4.14 |
| Compact body | Q3_K_M, imatrix | Q6_K, uncalibrated | 1,258 MiB | 2.35 | 2.76 | 2.48 | 2.62 (0 %) | 3.92 |
| Both | Q3_K_M, imatrix | Q4_K, imatrix | 1,134 MiB | 2.34 | 2.43 | 2.44 | 2.44 (−7 %) | 3.89 |
| Control | Q2_K, imatrix | Q6_K, uncalibrated | 1,056 MiB | 2.28 | 2.58 | – | – | 4.05 |
| Control | Q4_K_M, embedding Q4_K | Q6_K, uncalibrated | 1,521 MiB (+284 MiB host) | 2.38 | 2.63 | – | – | 3.92 |

("Both" was measured in two sessions of its own, each against the combined
card in the same session: 2.43 against 2.56 and 2.44 against 2.71.)

Reading:

- The compact-body card is the recommended one since 1.2.1: against the combined
  card it is level on every material (below) at 264 MiB less VRAM (1,258 against
  1,522 MiB, as the server reports at load time) and a context of 224,000 against
  211,968. Decode on code with thinking off in the first session (n = 8 cells per
  card): combined 142 t/s, compact 138, calibrated head 140, within the spread.
- No card differs from the combined card by more than the spread of the
  method. The calibrated head in Q4_K (124 MiB less VRAM) and the compact
  body in Q3_K_M (264 MiB less) are level on every material: greedy within
  1 %, thinking on +1 % and 0 % pooled, code within 4 %.
- The first session suggested +6–13 % of `tau` for the calibrated heads;
  the second put every variant 3–10 % below the combined card. The combined
  card itself moved by the same amount between the sessions. We therefore do
  not claim a `tau` gain from calibration; we keep it because it costs
  nothing and is the principled way to quantize a table with 34-fold
  outliers in its input weights.
- The plain cosine to the F32 source does not see the calibration either
  (Q4_K: 0.9974 uncalibrated against 0.9973 calibrated).
- The body in Q2_K loses 4 % on the deterministic greedy run and is not
  used. A more precise embedding table (Q4_K instead of Q2_K) changes
  nothing; the card keeps Q2_K.
- Both changes together (1,134 MiB of VRAM, 387 MiB less than the combined
  card) came out below the combined card on thinking-on text in all three
  of its sessions (−5 %, −16 %, −4 %). Within the spread, but always on the
  same side, so it was not released.
- Window with every layer of the target and of the draft on the GPU, chosen
  by the server's memory fitting (q4_0 KV cache, default fit target): combined
  211,968; calibrated head 217,600; compact body 224,000; both 229,632. With
  a 512 MiB fit target the same four reach 231,424 / 238,592 / 244,736 /
  251,904 (bisection to 4k tokens). On Unsloth's build all of them hold the
  full 262,144.

## Decode rates (hardware-dependent reference)


Reported for completeness only. Decode rates depend on the GPU, on the
engine build and on the cost of a verification round, and our setup is far
from an optimal one. Compare draft cards by `tau`, not by these numbers.

### First session (28 November)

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


### Second session (29 November), with the stock MTP head

Same cell, two restarts × three runs; target alone 54.5 t/s in three runs:

| Variant | Runs, t/s | Pooled | Mean `tau` |
|---|---|---|---|
| Target alone | 56.7, 52.8, 54.3 | 54.5 | – |
| Stock MTP head (`n_max 3`) | 64.4, 55.5, 62.4, 62.2, 57.5, 60.9 | 60.3 | 2.42 |
| Embedding Q4_K + head Q6_K | 62.8, 63.1, 72.6, 49.7, 62.7, 69.4 | 62.5 | 2.71 |
| Combined | 69.7, 53.2, 90.5, 57.2, 59.6, 66.6 | 63.2 | 2.75 |
| Embedding Q2_K, full head | 64.3, 87.1, 63.8, 59.4, 52.6, 81.6 | 66.0 | 3.01 |

The two sessions disagree on the level (the first gave 69.1 t/s for the
Q4_K + Q6_K card against 62.5 in the second): between-session spread is
about ±25 %, which is one reason decode rates are not the headline metric.

### Cost of a verification round

On this pair a verification round costs about 2.3 single-token steps of the
target, whatever `tau` is: `(tau / card rate) / (1 / target rate)` is 2.31
on average (2.24–2.38, 30 probes) for the full-vocabulary card, 2.31 for the
combined card and 2.38 for the Q8_0 card. The pair is therefore faster than
the target alone only when `tau` exceeds about 2.3. Shrinking the head from
995 MiB to 394 MiB did not change this cost.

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
The filler text and the needles are English except where marked non-English
(`--filler`); the probes are always English.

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
non-English filler. Values are t/s with `tau` in brackets; "card / target" is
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
construction (same probes and levels, non-English filler and needles, one pass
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
