---
license: apache-2.0
library_name: llama.cpp
pipeline_tag: text-generation
base_model: prism-ml/Ternary-Bonsai-2.5-27B-GGUF
base_model_relation: adapter
tags:
- gguf
- llama.cpp
- llama-cpp
- dflash
- dflash2
- speculative-decoding
- draft-model
- ternary
- bonsai
- prismml
- hadamard
- multilingual
- qwen3.8
- 27B
---

# DFlash2 draft for Ternary Bonsai 2.5 27B on stock llama.cpp

**A DFlash2 draft model (Qwen3.8-27B backbone by Inco AI) adapted to draft for [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), bringing speculative decoding to the ternary target on unpatched llama.cpp while preserving the target's outputs.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](#license)
[![llama.cpp](https://img.shields.io/badge/runtime-llama.cpp%20(stock)-green)](https://github.com/ggml-org/llama.cpp)
[![GGUF](https://img.shields.io/badge/format-GGUF-lightgrey)](https://huggingface.co/docs/hub/gguf)
[![Target](https://img.shields.io/badge/target-Ternary%20Bonsai%202.5%2027B-orange)](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
[![Code](https://img.shields.io/badge/build%20code-GitHub-black)](https://github.com/vmfu/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp)
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FARRANCORE%2FDFlash2-Ternary-Bonsai-2.5-27B-llama.cpp&query=%24.downloads&label=downloads&color=yellow)](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp?tab=downloads)

Draft backbone: **Qwen3.8-27B-DFlash2** by [Inco AI](https://huggingface.co/incoai) (1.9B parameters) · Target: **Ternary Bonsai 2.5 27B, Q2_0** by [Prism ML](https://huggingface.co/prism-ml) · Runtime: stock **llama.cpp** (tested on b12345) · Build code and measurements: [GitHub](https://github.com/vmfu/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp) · [Model page](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp)

## The problem

Ternary Bonsai 2.5 27B is a *Hadamard-latent* model: llama.cpp loads its token embedding table rotated and every weight that reads the residual stream folded (`prism.hadamard`). The target restores the primal basis inside its own graph, right after the embedding lookup.

A DFlash2 draft has no embedding table and no output head of its own. It borrows both from the target and uses them as they are. On a Hadamard-latent target that means rotated embedding rows and a folded head, so every drafted token is rejected: acceptance is exactly 0 (0 of 5,932 tokens over 12 configurations), and the target still pays for every useless draft round.

![The target graph, the broken draft and the adapted draft](diagrams/problem.svg)

There are two independent gaps. Fixing only the embedding still yields zero acceptance (0 of 8,358 drafted tokens), because the borrowed head is folded.

## What is in this repository

Four adapted draft cards. Each one is the original **Q4_K_M** DFlash2 draft body copied byte for byte, plus two tensors in the primal basis: `token_embd.weight` and `output.weight`. Both are optional tensors of the DFlash architecture, so llama.cpp uses them instead of borrowing. The variants differ in how the two tables are quantized and in the size of the draft vocabulary.

| File | Embedding table | Head table | Size | Draft vocabulary | Draft in VRAM | Draft in host RAM | Window on a 16 GB GPU* |
|---|---|---|---|---|---|---|---|
| `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ2_K_Q6_K-DV98304.gguf` (recommended) | Q2_K (398 MiB) | Q6_K, 98,304 rows (394 MiB) | 1.88 GiB | 98,304 tokens¹ | 1,522 MiB | 398 MiB | 211,968 |
| `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ4_K_Q6_K.gguf` | Q4_K (682 MiB) | Q6_K (995 MiB) | 2.75 GiB | full (248,320) | 2,122 MiB | 682 MiB | 185,600 |
| `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ4_K.gguf` | Q4_K (682 MiB) | Q4_K (682 MiB) | 2.44 GiB | full (248,320) | 1,809 MiB | 682 MiB | 199,936 |
| `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ8_0.gguf` | Q8_0 (1288 MiB) | Q8_0 (1288 MiB) | 3.63 GiB | full (248,320) | 2,415 MiB | 1288 MiB | 172,288 |

\* Context size chosen by the server's memory fitting with every layer of the target and the draft on the GPU, q4_0 KV cache. The bare target fits 262,144.

¹ The recommended card carries a **reduced draft vocabulary**: the head has 98,304 rows and a `d2t` table maps them to the target's token ids. A token outside this list is never drafted. On our probes the card matched the full-vocabulary card within 3 % of `tau` under greedy decoding and within run-to-run noise on sampled runs; we did not measure long material, where rare tokens outside the list may cost acceptance. Research welcome.

SHA-256:

```
94ab3e6b12a2e1d638a4416b68f340f3819ae095216ad4544e2e8a8fb59f543d  ...-TQ2_K_Q6_K-DV98304.gguf
b2a6bb8a3c8afde618f990aaa856654a840ac63a22f37db485cc28d8619fef82  ...-TQ4_K_Q6_K.gguf
fc01b48102955fe63e1a61986783ea3c0a260707bd16b22e382ff604681cca5a  ...-TQ4_K.gguf
ddad3dcdd8004a65a990e240f0177bf0c02363d4f16fcd6b36be37257d3370aa  ...-TQ8_0.gguf
```

## What takes memory

A draft card has three parts, and two of them occupy VRAM:

| Part | Where it lives | Why |
|---|---|---|
| Draft body: 5 layers and the candidate selector, about 1,127 MiB | VRAM | Runs on the GPU at every draft step |
| Head (`output.weight`) | VRAM | Read in full at every draft step; its size sets the VRAM cost and the window |
| Embedding (`token_embd.weight`) | Host memory (pinned) | One row is read per token, so llama.cpp keeps it out of VRAM; it counts against system RAM only |

Per card, as reported by the server at load time:

| Card | Draft body, VRAM | Head, VRAM | Embedding, host RAM | VRAM total | Host RAM total |
|---|---|---|---|---|---|
| Combined, 98,304-token head | 1,127 MiB | 394 MiB | 398 MiB | **1,522 MiB** | 398 MiB |
| Q4_K + Q6_K | 1,127 MiB | 995 MiB | 682 MiB | 2,122 MiB | 682 MiB |
| Q4_K + Q4_K | 1,127 MiB | 682 MiB | 682 MiB | 1,809 MiB | 682 MiB |
| Q8_0 + Q8_0 | 1,127 MiB | 1,288 MiB | 1,288 MiB | 2,415 MiB | 1,288 MiB |

For reference: the target alone takes 6,966 MiB of VRAM and 341 MiB of host memory, and the vendor's own MTP head adds 228 MiB of VRAM on top of that.

## Quick start

Requirements: stock llama.cpp with the Hadamard activation runtime (release [b11556](https://github.com/ggml-org/llama.cpp/releases/tag/b11556) or newer, which the Q2_0 target needs anyway) and DFlash2 draft support. Tested on b12345, CUDA 13.5, RTX 4070 Ti SUPER 16 GB.

Use the **base** target file, not the `-mtp` variant (the MTP head and an external draft are not meant to be combined).

```bash
huggingface-cli download ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp \
    DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ2_K_Q6_K-DV98304.gguf --local-dir .
huggingface-cli download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-Q2_0.gguf --local-dir .

llama-server -m Ternary-Bonsai-2.5-27B-Q2_0.gguf \
  --model-draft DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ2_K_Q6_K-DV98304.gguf \
  --spec-type draft-dflash --spec-draft-n-max 4 --spec-draft-p-min 0 --spec-draft-n-cpu-moe 0 \
  -fa on -b 1024 -np 1 -jinja --metrics \
  -c 8192 -ctk q8_0 -ctv q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --repeat-penalty 1.0 \
  --host 127.0.0.1 --port 1234
```

The server reads the reduced vocabulary from the card's `d2t` tensor and logs `DFlash using d2t mapping (draft_vocab_size = 98304)`; no extra flag is needed.

For the largest window, drop `-c` and the q8 cache flags and add `-ctk q4_0 -ctv q4_0 -ub 256 --spec-draft-n-ubatch 64`; the server then picks the context that fits. Check the log (run with `-lv 4`) for `offloaded 65/65 layers`: with a window that does not fit, the server silently moves layers to the CPU and decode collapses.

Sampling follows the target's recommended thinking-mode chain (temperature 1.0, top_p 0.95, top_k 20, min_p 0). llama.cpp defaults to `min_p 0.05`; pass `--min-p 0`.

## How it works

The target stores an embedding row rotated and restores it in its graph as `h = signs ⊙ (H z)`, where `H` is the normalized Sylvester–Walsh–Hadamard transform applied per block of 1024 along the last axis and `signs` is a ±1 vector of the embedding width. The folded head obeys the same relation along its input axis: `W_primal[i, v] = signs[i] · (H W_folded)[i, v]`. Both relations were verified against the target: layer-0 inputs of 256 tokens match the unwrapped rows with cosine 1.000000, while the raw rows are orthogonal to them (−0.0001).

![From the target's tables to the validated card](diagrams/pipeline.svg)

Everything is offline. The target file is not modified.

## Tokens per verification round

A draft card is judged by **`tau`**: the number of tokens the target emits per verification round. 1.00 means no speculation. `tau` is a property of the draft and of the material, not of the GPU, and it is the quantity to compare between draft cards. Its ceiling is `n_max + 1`: 5 for these cards (`n_max 4`) and 4 for the MTP head (`n_max 3`). The share of drafted tokens that gets accepted is not comparable between drafts with different `n_max`, so it is not the headline number.

The reference is the **stock MTP head** that ships with the target (the `-mtp` file, `--spec-type draft-mtp`, `n_max 3`, `p_min 0`): on llama.cpp it is the only other way to speculate on this model. All rows below come from one session, same prompts, same sampling chain.

**Sampled runs (temperature 1.0, 600–700 tokens, thinking on):**

| Card | Code, English | Code, multilingual | Prose, multilingual | All runs |
|---|---|---|---|---|
| Stock MTP head (`n_max 3`) | 2.63 (n=4, 2.35–3.26) | 2.37 (n=4, 2.09–2.84) | 2.10 (n=4, 1.83–2.30) | **2.38** (n=18) |
| Full vocabulary (Q4_K + Q6_K) | 3.01 (n=4, 2.40–3.67) | 2.90 (n=4, 2.09–3.65) | 2.10 (n=4, 1.92–2.28) | **2.68** (n=18) |
| Combined (Q2_K + Q6_K, 98,304 tokens) | 2.53 (n=10, 2.15–3.89) | 2.71 (n=4, 2.23–3.26) | 1.95 (n=4, 1.79–2.12) | **2.52** (n=24) |

Longer code runs (700 tokens, six runs in two server restarts): MTP 2.42 (2.21–2.63), full vocabulary 2.71 (2.13–3.12), combined 2.75 (2.12–3.82).

**Greedy decoding (deterministic, same prompts):**

| Card | Code, English | Code, multilingual | Prose, multilingual |
|---|---|---|---|
| Stock MTP head (`n_max 3`) | 2.66 | 2.83 | 2.33 |
| Full vocabulary (Q4_K + Q6_K) | 2.87 | 3.06 | 2.03 |
| Combined (Q2_K + Q6_K, 98,304 tokens) | 2.84 | 3.14 | 2.07 |

What this says:

- On **code**, the DFlash2 cards earn more tokens per round than the stock MTP head in nine of ten comparisons, by **7–22 %**. The tenth (combined card, sampled English code) came out 4 % lower, within the spread of the runs.
- On **multilingual prose**, the MTP head is ahead or level: 2.33 against 2.03–2.07 under greedy decoding.
- Pooled over all sampled runs: full vocabulary **+13 %**, combined **+6 %** against the MTP head.
- The combined card and the full-vocabulary card agree within 3 % of `tau` under greedy decoding, where both produce the same text token for token.
- `tau` moves a lot between sampled runs (1.8–3.9 here) because the material changes with every sample; single runs mean little.

Decode speed follows from `tau` and from hardware-specific round costs and is not reported here. On our setup a verification round cost about 2.3 single-token steps of the target, so a draft pays off only when `tau` is above that mark.

## Lossless

The draft never changes what the target computes. With greedy decoding on five prompts (400 tokens each) the full-vocabulary card reproduced the bare target's output exactly on four; on the fifth the two diverged once, 65 % into the output, where the target picked `modulo` and the pair `taking the remainder`, two synonymous continuations of the same sentence. That is what a near-tie looks like when the target scores several tokens per step instead of one; the outputs are identical except on such near-ties. The combined card produced the same greedy text as the full-vocabulary card on every probe.

## Limitations and gotchas

- **The gain is not guaranteed: it depends on `tau`.** A draft pays only when `tau` exceeds the cost of a round (about 2.3 on our setup); watch `tau` in `/metrics` on your own material. On prose the stock MTP head was ahead of the DFlash2 cards.
- **The combined card drafts from 98,304 tokens only.** Tokens outside the list are never proposed. Short probes showed no loss; long material was not measured.
- **`n_max 7` and `p_min 0.2` did not help** on this pair: both were slower than `n_max 4` with `p_min 0` on our setup.
- **A window that does not fit fails silently.** Newer llama.cpp servers fit layers to free memory: check `offloaded 65/65 layers` in the log.
- **Do not switch `enable_thinking` between requests of one conversation.** The chat template changes from its first token, which costs a full re-prefill.
- The first request after a server start is slower.
- All numbers come from one machine in one session. Treat them as a starting point, not as a settled result.

## Acknowledgements

- **[Inco AI](https://huggingface.co/incoai)** for [DFlash 2](https://inco.ai/blog/dflash2/) and the [Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) draft this repository adapts (Apache 2.0), and Jian Chen, Yesheng Liang and Zhijian Liu for the original DFlash paper.
- **[Prism ML](https://huggingface.co/prism-ml)** for [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), the prism.hadamard format and its llama.cpp runtime ([PrismML-Eng](https://github.com/PrismML-Eng)). Created using Bonsai by Prism ML.
- **[Qwen](https://huggingface.co/Qwen)** (Alibaba Cloud) for Qwen3.8-27B, the common ancestor of the draft and the target.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** contributors for the runtime, gguf-py and llama-quantize, which encoded the Q2_K, Q4_K and Q6_K tables.
- **kristobalus** for the draft vocabulary order used by the combined card (Apache 2.0, `kristobalus/Ternary-Bonsai-2-27B-DFlash2-dv98304-GGUF`), and **[empyrealworks](https://huggingface.co/empyrealworks/Ternary-Bonsai-2.5-27B-DFlash2-GGUF)** for the card that pointed us to it.
- **[Unsloth](https://huggingface.co/unsloth)** for the UD-Q4_K_M conversion the target's upstream MTP head derives from.
- **[Dogukan Urker](https://x.com/DogukanUrker)** for community measurements of Bonsai 2.5 with speculative decoding that informed the VRAM budget.

## License

Apache 2.0. The draft body derives from [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (Apache 2.0); the added tables are derived from [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (Apache 2.0, see its NOTICE.txt for upstream attribution); the draft vocabulary order of the combined card derives from `kristobalus/Ternary-Bonsai-2-27B-DFlash2-dv98304-GGUF` (Apache 2.0). See `NOTICE.txt` in this repository.
