# DFlash2 draft for Ternary Bonsai 2.5 27B on stock llama.cpp

[![Model on Hugging Face](https://img.shields.io/badge/Hugging_Face-Model-ffc61c?logo=huggingface)](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp)
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FARRANCORE%2FDFlash2-Ternary-Bonsai-2.5-27B-llama.cpp&query=%24.downloads&label=downloads&color=yellow)](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp?tab=downloads)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-unittest-green)](tests/)

**Build code and measurements for a DFlash2 draft model that drafts for [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) on unpatched [llama.cpp](https://github.com/ggml-org/llama.cpp).** The ready-made draft cards live on [Hugging Face](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp); this repository holds the tools that verify, build and benchmark them, plus the source of the model card (`hf/README.md`).

## Why

Ternary Bonsai 2.5 27B stores its embedding table rotated and its output head folded (`prism.hadamard`). A DFlash2 draft borrows both tensors from the target and uses them as they are, so on this target it reads rotated rows and a folded head and every drafted token is rejected: acceptance 0, decode down from 56 to 23–25 t/s.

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

The fix is offline and leaves the target untouched: add both tables to the draft in the primal basis (`h = signs ⊙ (H z)`). The draft then uses its own tensors instead of borrowing. Details and benchmarks: the [model card](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp).

## How it works

The target stores an embedding row rotated and restores it in its own graph as `h = signs ⊙ (H z)`, where `H` is the normalized Sylvester–Walsh–Hadamard transform applied per block of 1024 along the last axis and `signs` is a ±1 vector of the embedding width. The folded output head obeys the same relation along its input axis. `build` dequantizes both tables of the target, unwraps them with the metadata in `prism.hadamard.*`, quantizes the result and writes it into a copy of the draft. Everything is offline; the target file is not modified.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    T["Target GGUF:<br/>token_embd, output<br/>(rotated / folded)"] --> U["dequantize and unwrap:<br/>h = signs ⊙ (H z)"]
    M["prism.hadamard:<br/>block size, sign vector"] --> U
    U --> Q["quantize the two tables:<br/>Q8_0 / Q4_K / Q6_K"]
    B["DFlash2 draft GGUF<br/>(body verbatim)"] --> A["assemble the card:<br/>body + two tables"]
    Q --> A
    A --> V["validate:<br/>body byte-identical,<br/>tables present"]
    V --> LS["lossless check:<br/>greedy output<br/>= bare target"]
```

Diagram sources are in [`diagrams/`](diagrams). The model card on Hugging Face shows rendered copies of them, because the Hub does not render Mermaid.

## Tools

| Command | Purpose |
|---|---|
| `python -m dflash_adapt.verify` | Check the unwrap formula against the target: algebraic round-trip always, measured cosines with a layer-input tap |
| `python -m dflash_adapt.build` | Assemble the adapted draft card (body byte for byte, tables in Q8_0 or any llama-quantize type) |
| `python -m dflash_adapt.check_lossless` | Greedy output of a server, saved or compared: pair must equal bare target |
| `python -m dflash_adapt.bench` | Decode rate and draft acceptance (tau) of a running server |
| `python -m dflash_adapt.depth_bench` | Decode, acceptance, VRAM and needles along a context-depth ladder (`--filler` set to `en` or `ru`) |

## Install

- Python 3.10 or newer, `numpy`.
- `gguf` (gguf-py) from a llama.cpp tree recent enough for the target's tensor types. `Q2_0` needs the tree that carries the Hadamard runtime (b11556 or newer). Either install the package from such a tree (`pip install path/to/llama.cpp/gguf-py`) or point `DFLASH_GGUF_PY` at `path/to/llama.cpp/gguf-py`.
- `llama-quantize` from the same llama.cpp build, for tables in Q4_K, Q6_K and other K-quants.
- A llama.cpp server build for the lossless check and the benchmarks.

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

# 3. outputs are preserved: start the bare target, wait for /health, save its greedy output;
#    stop it, start the target with the draft, save and compare (same sampling: greedy, thinking off)
llama-server -m $TARGET -c 8192 --metrics ...
python -m dflash_adapt.check_lossless --label target
llama-server -m $TARGET --model-draft adapted-TQ8_0.gguf --spec-type draft-dflash \
    --spec-draft-n-max 4 --spec-draft-p-min 0 --spec-draft-n-cpu-moe 0 -c 8192 --metrics ...
python -m dflash_adapt.check_lossless --label adapted
python -m dflash_adapt.check_lossless --compare target.txt adapted.txt

# 4. measure
python -m dflash_adapt.bench adapted --repeat 3
python -m dflash_adapt.depth_bench adapted --ctx 185600 --steps 8192,32768,65536,131072,185000 --server-log server.log
# `tau` below about 2.3 means the draft costs more than it saves on this target (see docs/measurements.md)
```

`build` streams the tables row by row and needs about 3 GiB of RAM; the K-quant mode additionally writes the two tables once as F32 (about 9.5 GiB for a 248k vocabulary) into `--work-dir`.

## Reproducing the published cards

| Variant | `--tables` | `--emb-type` | `--head-type` | SHA-256 of the output |
|---|---|---|---|---|
| Recommended | `llama-quantize` | `Q4_K` | `Q6_K` | `b2a6bb8a3c8afde618f990aaa856654a840ac63a22f37db485cc28d8619fef82` |
| Q8_0 | `q8_0` | – | – | `ddad3dcdd8004a65a990e240f0177bf0c02363d4f16fcd6b36be37257d3370aa` |
| Q4_K | `llama-quantize` | `Q4_K` | `Q4_K` | `fc01b48102955fe63e1a61986783ea3c0a260707bd16b22e382ff604681cca5a` |

Inputs: target `Ternary-Bonsai-2.5-27B-Q2_0.gguf` (7.67 GiB) and draft body `Qwen3.8-27B-DFlash2-Q4_K_M-tier1.gguf` (1137 MiB, a Q4_K_M conversion of the [incoai](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) draft). Rebuilding the Q8_0 card with this code reproduces the hash above exactly; the K-quant cards were encoded with `llama-quantize` from llama.cpp b12345.

## Results

RTX 4070 Ti SUPER 16 GB, llama.cpp b12345, temperature 1.0, `n_max 4`; six runs per variant:

| Variant | Decode at 8k | Pooled vs target alone (56.4 t/s) | Window on 16 GB | Lossless |
|---|---|---|---|---|
| Original draft | 23–25 t/s | −56% | – | – |
| Embedding Q4_K + head Q6_K | 59.6–77.4 t/s | **+22%** | 185,600 | 4 of 5 prompts exact |
| Both Q8_0 | 51.4–84.1 t/s | +11% | 172,288 | 1 of 1 prompt exact |
| Both Q4_K | 49.7–77.9 t/s | 0% | 199,936 | 1 of 1 prompt exact |

\* Greedy decoding, 400 tokens per prompt. Where the outputs differ, the target had a near-tie between two synonymous continuations; see [docs/measurements.md](docs/measurements.md#lossless). The other two variants were checked on one prompt each.

**Depth ladders** (`depth_bench`, contexts filled with boilerplate; three passes of the recommended card on fresh servers, two with English and one with Russian filler; target alone for reference): card / target = 0.90 at 8k, 0.91 at 32k, 1.03 at 64k, 1.10 at 131k, 1.02 at ~183k. What decides whether the draft pays is `tau`, not depth: on this pair a verification round costs about 2.3 single-token steps of the target, so the pair is faster only when `tau` is above about 2.3. `tau` ranged from 1.8 to 3.2 in the ladders and from 2.7 to 3.7 in the 8k benchmark above.

Full per-run numbers, all depth ladders, VRAM facts and the tap verification: [docs/measurements.md](docs/measurements.md). Raw ladder results: [docs/ladders](docs/ladders).

## Limitations

- The speed-up is measured on one machine in one session with a large run-to-run spread; the ordering of the variants needs independent replication.
- The gain is not guaranteed: it depends on `tau`. In boilerplate-filled ladders the card was 10 % slower than the target alone at 8k and 32k and 2–10 % faster on average from 64k to 183k. Measure `tau` in `/metrics` on your own material.
- The depth ladders use repeated boilerplate as filler and one probe per level; long real sessions were not measured.
- The tools read GGUF and talk to a llama.cpp server; they do not run models themselves.

## Acknowledgements

- **[Inco AI](https://huggingface.co/incoai)** for [DFlash 2](https://inco.ai/blog/dflash2/) and the [Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) draft; Jian Chen, Yesheng Liang and Zhijian Liu for the DFlash paper.
- **[Prism ML](https://huggingface.co/prism-ml)** for [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), the prism.hadamard format and its runtime ([PrismML-Eng](https://github.com/PrismML-Eng)). Created using Bonsai by Prism ML.
- **[Qwen](https://huggingface.co/Qwen)** (Alibaba Cloud) for Qwen3.8-27B.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** contributors for the runtime, gguf-py and llama-quantize.
- **[Dogukan Urker](https://x.com/DogukanUrker)** for community measurements that informed the VRAM budget.

## License

Apache 2.0. The draft body and the added tables derive from Apache 2.0 upstream works; see [NOTICE.txt](NOTICE.txt).
