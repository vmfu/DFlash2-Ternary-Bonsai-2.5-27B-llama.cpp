# Changelog

Notable changes to this project. The cards are identified by their SHA-256;
the numbers behind every statement are in [docs/measurements.md](docs/measurements.md).

## [Unreleased]

### Fixed

- The Hugging Face badge in this README and the downloads badge on the model
  card pointed at a shields.io endpoint URL that expects a different JSON
  schema and rendered as "custom badge: invalid properties". Both are replaced
  by badges shields.io can serve: a static badge and a dynamic downloads badge.

### Added

- Mermaid diagrams in this README, which GitHub renders. The model card on the
  Hub cannot use them (the Hub does not render Mermaid), so it shows rendered
  copies from [`diagrams/`](diagrams), next to the sources.

## [1.0.0] - 2026-11-28

Initial release.

### Added

- Three adapted DFlash2 draft cards for Ternary Bonsai 2.5 27B (Q2_0) that run
  on stock llama.cpp, published on
  [Hugging Face](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp):

  | File | Embedding / head table | Size | SHA-256 |
  |---|---|---|---|
  | `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ4_K_Q6_K.gguf` (recommended) | Q4_K / Q6_K | 2,950,837,984 B | `b2a6bb8a3c8afde618f990aaa856654a840ac63a22f37db485cc28d8619fef82` |
  | `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ8_0.gguf` | Q8_0 / Q8_0 | 3,894,453,984 B | `ddad3dcdd8004a65a990e240f0177bf0c02363d4f16fcd6b36be37257d3370aa` |
  | `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ4_K.gguf` | Q4_K / Q4_K | 2,623,055,584 B | `fc01b48102955fe63e1a61986783ea3c0a260707bd16b22e382ff604681cca5a` |

- The `dflash_adapt` tools: `verify` (the unwrap formula against the target),
  `build` (assemble a card, Q8_0 or any `llama-quantize` type),
  `check_lossless` (greedy output against the bare target), `bench` and
  `depth_bench` (decode rate, draft acceptance and needles; `--filler en|ru`
  selects the language of the fill text), with 8 unit tests.
- Measurements ([docs/measurements.md](docs/measurements.md)) and the raw
  results of the depth ladders ([docs/ladders](docs/ladders)).

### Why

The stock Qwen3.8-27B-DFlash2 draft accepts no token on this target (0 of
5,932 drafted tokens over 12 configurations): Ternary Bonsai 2.5 27B stores
its embedding table rotated and its output head folded (`prism.hadamard`),
and the draft borrows both tensors as they are. Each card is the original
draft body byte for byte plus both tables unwrapped into the primal basis
(`h = signs ⊙ (H z)`). The engine is not patched and the target file is not
modified.

### Measured

One workstation (RTX 4070 Ti SUPER 16 GB, stock llama.cpp b12345, CUDA 13.5):

- **Decode at 8k context**, six runs per variant, target alone 56.4 t/s:
  recommended card 69.1 t/s (+22 %), both tables Q8_0 62.6 t/s (+11 %), both
  tables Q4_K 56.7 t/s (0 %). Single runs spread from 50 to 84 t/s.
- **Window with every layer on the GPU:** target alone 262,144; recommended
  card 185,600; both Q8_0 172,288; both Q4_K 199,936.
- **Lossless:** with greedy decoding the pair reproduced the bare target's
  output exactly on 4 of 5 prompts; the fifth differs at a single near-tie
  between two synonymous continuations.
- **Depth ladders** (`depth_bench`, contexts filled with boilerplate, three
  passes of the recommended card on fresh servers): the card ran at 0.90 of
  the target alone at 8k and 32k, at 1.03 at 64k, at 1.10 at 131k and at 1.02
  at ~183k, with `tau` between 1.8 and 3.2. A verification round costs about
  2.3 single-token steps of the target on this pair, so the pair is faster
  only when `tau` is above about 2.3; the 8k benchmark above (`tau` 2.7–3.7)
  is the favorable case, not a lower bound.

### Known limitations

- One machine, one session, large run-to-run spread. The ordering of the three
  cards needs independent replication.
- The gain depends on the material. Watch `tau` in `/metrics` (tokens emitted
  per verification round): below about 2.3 the draft costs more than it saves
  on this target.
- `n_max 7` and `p_min 0.2` were slower than `n_max 4` with `p_min 0`.
- A window that does not fit makes the server move layers to the CPU without
  an error; check `offloaded 65/65 layers` in the server log.

[Unreleased]: https://github.com/vmfu/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/vmfu/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp/releases/tag/v1.0.0
