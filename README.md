# DFlash2 draft for Ternary Bonsai 2.5 27B on llama.cpp and its forks

[![Model on Hugging Face](https://img.shields.io/badge/Hugging_Face-Model-ffc61c?logo=huggingface)](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp)
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FARRANCORE%2FDFlash2-Ternary-Bonsai-2.5-27B-llama.cpp&query=%24.downloads&label=downloads&color=yellow)](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp?tab=downloads)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-unittest-green)](tests/)

<div align="center"><sub>No sponsor, no funding: this project runs on stars alone. If this helped, leave a <b>★</b> — and a ♥ on the <a href="https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp">Hub</a>.</sub></div>

**Build code and measurements for a DFlash2 draft model that drafts for [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) on unpatched [llama.cpp](https://github.com/ggml-org/llama.cpp).** The ready-made draft cards live on [Hugging Face](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp); this repository holds the tools that verify, build and benchmark them, plus the source of the model card (`hf/README.md`).

The fix lives in the card, not in the engine, so it carries over to the builds derived from llama.cpp without a patch of their own. The card loads and drafts on stock b12345 and on the mainline builds b12774 and b12845; on Unsloth's build `b12827-mix-034de92` the pair also holds a 240k context with every layer on a 16 GB GPU (see [Running on Unsloth's build](#running-on-unsloths-build)).

## Why

Ternary Bonsai 2.5 27B stores its embedding table rotated and its output head folded (`prism.hadamard`). A DFlash2 draft borrows both tensors from the target and uses them as they are, so on this target it reads rotated rows and a folded head and every drafted token is rejected: acceptance 0.

**Which targets need it.** The need is read from the target's GGUF header: `prism.hadamard.inverse_weight_names` lists `token_embd.weight`, and the head is either folded (`output.weight` in `weight_names`, version 1) or tied to the embedding (`tied_output = true`, version 2 — the card then carries its own head). Targets that fold only block weights need no card. The same code built the cards for [Ternary Bonsai 2 27B](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2-27B-llama.cpp) and [Ternary Bonsai 2 9B](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2-9B-llama.cpp); Ternary Bonsai 2 4B has a card for code — [DFlash2-Ternary-Bonsai-2-4B-llama.cpp](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2-4B-llama.cpp), with the three-build measurements in [docs/measurements-4b.md](docs/measurements-4b.md).

```mermaid
flowchart TB
    subgraph target["Target graph (correct)"]
        direction LR
        Z1["token_embd<br/>(rotated)"] -->|"get_rows"| P1["primal embedding h<br/>= signs ⊙ (H z)"]
        P1 --> L1["layers"] --> W1["output<br/>(folded)"] --> LG1["logits"]
    end
    subgraph draft["Draft graph before this work (broken)"]
        direction LR
        Z2["token_embd<br/>(rotated, borrowed)"] -->|"get_rows"| D1["draft layers"]
        D1 --> W2["output<br/>(folded, borrowed)"] --> LG2["garbage logits"]
    end
    subgraph fixed["Adapted draft (this repository)"]
        direction LR
        E3["token_embd<br/>(primal, own)"] -->|"get_rows"| D2["draft layers"]
        D2 --> W3["output<br/>(primal, own)"] --> LG3["logits"]
    end
    target ~~~ draft ~~~ fixed
```

The fix is offline and leaves the target untouched: add both tables to the draft in the primal basis (`h = signs ⊙ (H z)`). The draft then uses its own tensors instead of borrowing. Details: the [model card](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp).

## How it works

The target stores an embedding row rotated and restores it in its own graph as `h = signs ⊙ (H z)`, where `H` is the normalized Sylvester–Walsh–Hadamard transform applied per block of 1024 along the last axis and `signs` is a ±1 vector of the embedding width. The folded output head obeys the same relation along its input axis. `build` dequantizes both tables of the target, unwraps them with the metadata in `prism.hadamard.*`, quantizes the result and writes it into a copy of the draft. Everything is offline; the target file is not modified.

```mermaid
flowchart TB
    T["Target GGUF<br/>token_embd,<br/>output (rotated,<br/>folded)"] --> U["dequantize,<br/>unwrap:<br/>h = signs·(H z)"]
    M["prism.hadamard<br/>block size,<br/>sign vector"] --> U
    U --> Q["quantize tables:<br/>Q8_0 / Q4_K /<br/>Q6_K"]
    B["DFlash2 draft GGUF<br/>(body verbatim)"] --> A["assemble card:<br/>body + 2 tables"]
    Q --> A
    A --> V["validate:<br/>body verbatim,<br/>tables present"]
    V --> LS["lossless check:<br/>greedy output =<br/>bare target"]
```

Diagram sources are in [`diagrams/`](diagrams). The model card on Hugging Face shows rendered copies of them, because the Hub does not render Mermaid.

## Tools

| Command | Purpose |
|---|---|
| `python -m dflash_adapt.verify` | Check the unwrap formula against the target: algebraic round-trip always, measured cosines with a layer-input tap |
| `python -m dflash_adapt.build` | Assemble the adapted draft card (body byte for byte, tables in Q8_0 or any llama-quantize type, optionally on a reduced draft vocabulary) |
| `python -m dflash_adapt.check_lossless` | Greedy output of a server, saved or compared: pair must equal bare target |
| `python -m dflash_adapt.bench` | Draft statistics of a running server: tokens per verification round (`tau`) and acceptance |
| `python -m dflash_adapt.depth_bench` | `tau`, acceptance, VRAM and needles along a context-depth ladder (`--filler` selects the language of the fill text) |

## Install

- Python 3.10 or newer, `numpy`.
- `gguf` (gguf-py) from a llama.cpp tree recent enough for the target's tensor types. `Q2_0` needs the tree that carries the Hadamard runtime (b11556 or newer). Either install the package from such a tree (`pip install path/to/llama.cpp/gguf-py`) or point `DFLASH_GGUF_PY` at `path/to/llama.cpp/gguf-py`.
- `llama-quantize` from the same llama.cpp build, for tables in Q2_K, Q4_K, Q6_K and other K-quants.
- A llama.cpp server build for the lossless check and the measurements.

```bash
git clone https://github.com/vmfu/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp
cd DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp
python -m unittest discover -s tests -v
```

## Usage

```bash
TARGET=Ternary-Bonsai-2.5-27B-Q2_0.gguf                 # prism-ml/Ternary-Bonsai-2.5-27B-GGUF
DRAFT=Qwen3.8-27B-DFlash2-Q4_K_M-tier1.gguf             # full-vocab DFlash2 draft

# 1. the formula holds for this target
python -m dflash_adapt.verify --target $TARGET [--tap taps.dsh]

# 2. build a card
python -m dflash_adapt.build --target $TARGET --base-draft $DRAFT --out adapted-TQ8_0.gguf
python -m dflash_adapt.build --target $TARGET --base-draft $DRAFT --out adapted-TQ4_K_Q6_K.gguf \
    --tables llama-quantize --emb-type Q4_K --head-type Q6_K --llama-quantize /path/to/llama.cpp/build/bin
#    ... on a reduced draft vocabulary (one target token id per line):
python -m dflash_adapt.build --target $TARGET --base-draft $DRAFT --out adapted-dv98304.gguf \
    --tables llama-quantize --emb-type Q2_K --head-type Q6_K --draft-vocab d2t.txt \
    --llama-quantize /path/to/llama.cpp/build/bin

# 3. outputs are preserved: start the bare target, wait for /health, save its greedy output;
#    stop it, start the target with the draft, save and compare (same sampling: greedy, thinking off)
llama-server -m $TARGET -c 8192 --metrics ...
python -m dflash_adapt.check_lossless --label target
llama-server -m $TARGET --model-draft adapted-TQ8_0.gguf --spec-type draft-dflash \
    --spec-draft-n-max 4 --spec-draft-p-min 0 --spec-draft-n-cpu-moe 0 -c 8192 --metrics ...
python -m dflash_adapt.check_lossless --label adapted
python -m dflash_adapt.check_lossless --compare target.txt adapted.txt

# 4. measure tau (tokens per verification round) against the stock MTP head
python -m dflash_adapt.bench adapted --repeat 3
python -m dflash_adapt.bench mtp --repeat 3
python -m dflash_adapt.depth_bench adapted --ctx 211968 --steps 8192,32768,65536,131072,211000 --server-log server.log
```

`build` streams the tables row by row and needs about 3 GiB of RAM; the K-quant mode additionally writes the two tables once as F32 (about 9.5 GiB for a 248k vocabulary, less with `--draft-vocab`) into `--work-dir`.

## Variants

The cards differ in the quantization of the two added tables and of the draft body and in the size of the draft vocabulary.

| Variant | Embedding / head table | Draft vocabulary | Size | Draft in VRAM | Draft in host RAM | Window on 16 GB |
|---|---|---|---|---|---|---|
| Compact body (Q3_K_M, imatrix) — recommended | Q2_K / Q6_K, 98,304 rows | 98,304 tokens | 1.63 GiB | 1,258 MiB | 398 MiB | 224,000 |
| Combined (recommended until 1.2.0) | Q2_K / Q6_K, 98,304 rows | 98,304 tokens | 1.88 GiB | 1,522 MiB | 398 MiB | 211,968 |
| Q4_K / Q6_K | Q4_K / Q6_K | full | 2.75 GiB | 2,122 MiB | 682 MiB | 185,600 |
| Q4_K / Q4_K | Q4_K / Q4_K | full | 2.44 GiB | 1,809 MiB | 682 MiB | 199,936 |
| Calibrated head (Q4_K, imatrix) | Q2_K / Q4_K, 98,304 rows | 98,304 tokens | 1.76 GiB | 1,397 MiB | 398 MiB | 217,600 |
| Q8_0 / Q8_0 | Q8_0 / Q8_0 | full | 3.63 GiB | 2,415 MiB | 1,288 MiB | 172,288 |

**What takes memory.** The draft body (5 layers and the candidate selector, about 1,127 MiB) and the head (`output.weight`) sit in VRAM; the head is read in full at every draft step, so its size sets the VRAM cost and the window. The embedding table never enters VRAM: llama.cpp keeps it in pinned host memory and reads one row per token, so it only counts against system RAM. The target alone takes 6,966 MiB of VRAM and 341 MiB of host memory; the vendor's MTP head adds 228 MiB of VRAM. The window is the context the server fits with every layer of the target and of the draft on the GPU (q4_0 KV cache); the bare target fits 262,144.

## Tokens per verification round

A draft card is judged by `tau`, the number of tokens the target emits per verification round (1.00 means no speculation). It is a property of the draft and of the material, not of the GPU. The reference is the stock MTP head that ships with the target (`-mtp` file, `n_max 3`, `p_min 0`), the only other way to speculate on this model under llama.cpp. RTX 4070 Ti SUPER 16 GB, llama.cpp b12345, one session, same prompts and sampling chain; three probes of 600 tokens (code in English, code and prose in more languages) and longer English code runs:

| Card | Code, English | Code, multilingual | Prose, multilingual | All sampled runs |
|---|---|---|---|---|
| Stock MTP head (`n_max 3`) | 2.63 (n=4) | 2.37 (n=4) | 2.10 (n=4) | **2.38** (n=18) |
| Q4_K / Q6_K, full vocabulary | 3.01 (n=4) | 2.90 (n=4) | 2.10 (n=4) | **2.68** (n=18) |
| Combined, 98,304 tokens | 2.53 (n=10) | 2.71 (n=4) | 1.95 (n=4) | **2.52** (n=24) |

Under greedy decoding (deterministic) the three cards give 2.66 / 2.87 / 2.84 on English code and 2.83 / 3.06 / 3.14 on multilingual code (MTP / full vocabulary / combined), and 2.33 / 2.03 / 2.07 on multilingual prose.

- On code the DFlash2 cards earn 7–22 % more tokens per round than the MTP head in nine of ten comparisons.
- On prose the MTP head is ahead.
- The combined card agrees with the full-vocabulary card within 3 % of `tau` under greedy decoding, where both produce the same text.

Decode speed is not tabulated: it follows from `tau` and from round costs that depend on the GPU and on the engine build, and our setup is far from an optimal one; the section on Unsloth's build below mentions it in passing. Full tables, the round-cost measurement and the depth ladders: [docs/measurements.md](docs/measurements.md). Raw ladder results: [docs/ladders](docs/ladders).

## Running on Unsloth's build

The fix lives in the card, not in the engine, so the same card runs on builds derived from llama.cpp with the same flags. On [Unsloth](https://huggingface.co/unsloth)'s build `b12827-mix-034de92` two things differ from stock b12345 on our 16 GB card: the pair fits a larger context, and a verification round costs less, so more of `tau` turns into speed.

**Settings.** Same as the quick start in the model card, plus `-c 245760 -fitt 512 -ctk q4_0 -ctv q4_0 -ub 256 --spec-draft-n-ubatch 64` for a long context with every layer of the target and of the draft on the GPU; this leaves 1.0–1.2 GB of VRAM free. The full context of 262,144 also fits with `-c 262144 -fitt 480`, with 0.5 GB left under load. On stock b12345 the 245,760 configuration does not fit: three layers of the target go to the CPU and decode falls to 10–20 t/s. The reference lane is the stock MTP head on the same trunk and context flags (`--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0`).

**`tau` by context depth**, both drafts on the same trunk, same sampling chain, one probe per depth on a fresh server, two passes per point with a new sample each (`first / second`):

Code, thinking off, 700 tokens per probe:

| Window | Draft | 0.2k | 7k | 16k | 53k | 115k | 205k |
|---|---|---|---|---|---|---|---|
| 8k | Stock MTP head | 3.25 / 3.43 | 3.79 / 3.53 | – | – | – | – |
| 8k | Combined card | 4.14 / 4.26 | 4.02 / 4.34 | – | – | – | – |
| 120k | Stock MTP head | 3.13 / 3.19 | – | 3.68 / 3.48 | 3.60 / 3.51 | 3.40 / 3.09 | – |
| 120k | Combined card | 3.97 / 4.14 | – | 4.51 / 4.16 | 4.06 / 4.23 | 3.88 / 4.29 | – |
| 240k | Stock MTP head | 3.39 / 3.28 | – | 3.76 / 3.70 | 3.55 / 3.67 | 3.53 / 3.66 | 3.68 / 3.06 |
| 240k | Combined card | 3.42 / 3.78 | – | 4.16 / 4.14 | 4.14 / 4.34 | 3.99 / 4.03 | 4.45 / 4.31 |

Prose, thinking on, 256 tokens per probe:

| Window | Draft | 0.2k | 7k | 16k | 53k | 115k | 205k |
|---|---|---|---|---|---|---|---|
| 8k | Stock MTP head | 3.00 / 3.26 | 2.33 / 2.14 | – | – | – | – |
| 8k | Combined card | 2.90 / 3.15 | 2.42 / 2.76 | – | – | – | – |
| 120k | Stock MTP head | 3.15 / 2.93 | – | 2.04 / 2.74 | 2.30 / 2.03 | 2.19 / 2.28 | – |
| 120k | Combined card | 3.59 / 3.09 | – | 2.35 / 2.22 | 2.10 / 2.21 | 2.12 / 2.74 | – |
| 240k | Stock MTP head | 3.40 / 2.80 | – | 2.32 / 2.27 | 2.87 / 1.85 | 2.33 / 2.17 | 2.44 / 2.32 |
| 240k | Combined card | 4.11 / 3.12 | – | 3.59 / 2.06 | 1.82 / 2.07 | 1.93 / 1.98 | 2.23 / 2.41 |

- On code the card is ahead in all 22 comparisons, by 8–30 % on the mean of the two passes. The MTP head comes close to its ceiling of 4 there; the card's ceiling is 5.
- On prose neither leads reliably: the card was ahead in both passes on a short context of the 120k and 240k windows and at 7k of the 8k window, the MTP head at 115k of the 240k window and, by 3–4 %, on a short context of the 8k window; at the other six points the passes disagree on who leads.
- Speed, in passing: on this build the code probes decoded 1.1–1.4 times as fast with the card as with the MTP head at every depth; on prose the two were within about 20 % of each other.
- Method: repeated boilerplate as filler, one machine, one session; at temperature 1.0 `tau` moves by about ±0.5 between samples, so read the tables by agreement between the two passes. Details, acceptance and the thinking-on code prompts: [docs/measurements.md](docs/measurements.md).

## Calibrated head and compact body

Two more cards built from the same tables: one with the head in Q4_K quantized with an importance matrix collected from the draft's own activations in a live speculative session (the patch by [andrew-paul](https://huggingface.co/andrew-paul/Qwen3.8-27B-DFlash2-Q3_K_M-GGUF), ported to b12345), one with the draft body in the imatrix-calibrated Q3_K_M tier published by andrew-paul. `llama-imatrix` cannot run a DFlash draft on its own and importance matrices for the dense Qwen3.8-27B hold no entry for `output.weight`, hence the live collection.

Measured against the combined card in two sessions (greedy on both builds, sampled text with thinking on, code with thinking off): parity. The compact body against the combined card: `tau` 2.35 against 2.37 on the deterministic greedy run (−1 %, n = 12, same text), 2.62 against 2.63 on sampled text with thinking on (0 %, n = 36), 3.92 against 4.09 on code (−4 %, n = 8); decode within the spread. The calibrated head: within 1 % on greedy, +1 % on sampled text with thinking on (n = 36), within 4 % on code. The first session showed +6–13 % for the calibrated heads and the second −3–10 % for every variant, with the combined card moving by as much between the sessions, so no `tau` gain is claimed. The gain is VRAM and window: 1,397 and 1,258 MiB of VRAM against 1,522, and 217,600 / 224,000 against 211,968 tokens of context on a 16 GB GPU. The compact card is the recommended one since 1.2.1 for that reason: same `tau`, 264 MiB less VRAM, 12,032 more tokens of context. A Q2_K body (4 % down on greedy) and a Q4_K embedding (no change) were not released. Details: [docs/measurements.md](docs/measurements.md).

## Reproducing the published cards

| Variant | `--tables` | `--emb-type` | `--head-type` | `--draft-vocab` | SHA-256 of the output |
|---|---|---|---|---|---|
| Combined | `llama-quantize` | `Q2_K` | `Q6_K` | see below | `94ab3e6b12a2e1d638a4416b68f340f3819ae095216ad4544e2e8a8fb59f543d` |
| Q4_K / Q6_K | `llama-quantize` | `Q4_K` | `Q6_K` | – | `b2a6bb8a3c8afde618f990aaa856654a840ac63a22f37db485cc28d8619fef82` |
| Q4_K / Q4_K | `llama-quantize` | `Q4_K` | `Q4_K` | – | `fc01b48102955fe63e1a61986783ea3c0a260707bd16b22e382ff604681cca5a` |
| Q8_0 | `q8_0` | – | – | – | `ddad3dcdd8004a65a990e240f0177bf0c02363d4f16fcd6b36be37257d3370aa` |
| Calibrated head | `llama-quantize --imatrix` | `Q2_K` | `Q4_K` | see below | `a281b555a9d61a1d87d1b7b6047a015e095b843fe3aebff6444f00b7e2ba08ae` |
| Compact body | body: [andrew-paul](https://huggingface.co/andrew-paul/Qwen3.8-27B-DFlash2-Q3_K_M-GGUF) Q3_K_M tier; tables: `llama-quantize` | `Q2_K` | `Q6_K` | see below | `496880632674fbc3a36a9f685a390b5fa25f9adea1ce7382fb0d521ed7fe54db` |

Inputs: target `Ternary-Bonsai-2.5-27B-Q2_0.gguf` (7.67 GiB) and draft body `Qwen3.8-27B-DFlash2-Q4_K_M-tier1.gguf` (1137 MiB, a Q4_K_M conversion of the [incoai](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) draft). Rebuilding the Q8_0 card with this code reproduces the hash above exactly; the K-quant cards were encoded with `llama-quantize` from llama.cpp b12345.

The combined card was assembled from the same body and the same head rows as the Q4_K / Q6_K card, restricted to a 98,304-token draft vocabulary (see `NOTICE.txt` for its origin). The token list is not republished as a file: it is the `d2t` tensor of the card, and `--draft-vocab` accepts any list of your own. We did not rebuild that card with this repository after adding the option.

The calibrated-head card was assembled like the combined card, with the head rows quantized to Q4_K by `llama-quantize --imatrix` from the F32 source. The importance matrix was collected inside a running speculative session with a port of the collector patch by andrew-paul; that collector is not part of this repository. Without the matrix the same Q4_K head stays within the spread of the measurements too (see `docs/measurements.md`). The compact-body card carries the Q3_K_M tier of the draft as published by andrew-paul as its body, with the tables of the combined card.

## Limitations

- The gain depends on `tau`: a draft pays only when `tau` exceeds the cost of a verification round. On code the DFlash2 cards earned more tokens per round than the MTP head; on prose with thinking on the MTP head was ahead or level.
- A 240k context with the draft fits on a 16 GB GPU only on some builds: on Unsloth's `b12827-mix-034de92` it does (and so does the full 262,144 with 0.5 GB to spare), on stock b12345 it does not. Other builds derived from llama.cpp are untested; the card asks nothing of them beyond DFlash2 draft support and the Hadamard runtime.
- The compact and combined cards draft from 98,304 tokens only; tokens outside the list are never proposed. Short probes showed no loss against the full-vocabulary card; long material was not measured.
- All numbers come from one machine in one session with a large run-to-run spread. Treat them as a starting point.
- The depth ladders use repeated boilerplate as filler and one probe per level; long real sessions were not measured.
- The tools read GGUF and talk to a llama.cpp server; they do not run models themselves.

## Acknowledgements

- **[Inco AI](https://huggingface.co/incoai)** for [DFlash 2](https://inco.ai/blog/dflash2/) and the [Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) draft; Jian Chen, Yesheng Liang and Zhijian Liu for the DFlash paper.
- **[Prism ML](https://huggingface.co/prism-ml)** for [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), the prism.hadamard format and its runtime ([PrismML-Eng](https://github.com/PrismML-Eng)). Created using Bonsai by Prism ML.
- **[Qwen](https://huggingface.co/Qwen)** (Alibaba Cloud) for Qwen3.8-27B.
- **[andrew-paul](https://huggingface.co/andrew-paul/Qwen3.8-27B-DFlash2-Q3_K_M-GGUF)** for the imatrix-calibrated Q3_K_M tier of the draft body and the collector patch behind the calibration of the tables.
- **[Unsloth](https://huggingface.co/unsloth)** for their llama.cpp build `b12827-mix-034de92`, on which the fork measurements were taken.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** contributors for the runtime, gguf-py and llama-quantize.
- **kristobalus** for the draft vocabulary order used by the combined card (Apache 2.0), and **[empyrealworks](https://huggingface.co/empyrealworks/Ternary-Bonsai-2.5-27B-DFlash2-GGUF)** for the card that pointed us to it.
- **[Dogukan Urker](https://x.com/DogukanUrker)** for community measurements that informed the VRAM budget.

## License

Apache 2.0. The draft body and the added tables derive from Apache 2.0 upstream works; see [NOTICE.txt](NOTICE.txt).
