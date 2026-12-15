# Changelog

Notable changes to this project. The cards are identified by their SHA-256;
the numbers behind every statement are in [docs/measurements.md](docs/measurements.md).

## [1.2.2] - 2026-12-16

### Added

- The model card states which targets need an adapted card, read from the GGUF header
  (folded or tied tables under `prism.hadamard`), and links the cards built by the same code
  for Ternary Bonsai 2 27B and 9B.
- [docs/measurements-4b.md](docs/measurements-4b.md): the Ternary Bonsai 2 4B build (version-2 target,
  tied head), three cards, three engines — measured and left unpublished.

### Changed

- `dflash_adapt`: version-2 targets with a tied head are built (`--tie-head-from-emb`); the reduced-vocabulary
  path of `build_llama_quantize` returns own copies and releases F32 memmaps.

## [1.2.1] - 2026-12-02

### Changed

- The recommended card is now the compact one,
  `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q3_K_M-IMX-TQ2_K_Q6_K-DV98304.gguf`
  (SHA-256 `49688063…`), instead of the combined card. Same tables, same
  `tau` within the spread of the measurements (2.35 against 2.37 on the
  deterministic greedy run, 2.62 against 2.63 on sampled text with thinking
  on over 36 cells each, 3.92 against 4.09 on code), 264 MiB less VRAM
  (1,258 against 1,522 MiB) and a context of 224,000 against 211,968 on a
  16 GB GPU. The download and launch commands in the model card follow.
  The combined card stays available; nothing in the files changed.


## [1.2.0] - 2026-12-01

### Added

- Two smaller cards built from the same tables, measured at parity with the
  combined card (greedy within 1 %, sampled text with thinking on level
  over 36 cells, code within 4 %):
  `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ2_K_Q4_K-IMX-DV98304.gguf`
  (1.76 GiB, SHA-256 `a281b555…`): the head in Q4_K quantized with an
  importance matrix collected from the draft's own activations; 1,397 MiB
  of VRAM, a context of 217,600 on a 16 GB GPU.
  `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q3_K_M-IMX-TQ2_K_Q6_K-DV98304.gguf`
  (1.63 GiB, SHA-256 `49688063…`): the draft body in the imatrix-calibrated
  Q3_K_M tier by andrew-paul; 1,258 MiB of VRAM, a context of 224,000.
- A section in both READMEs and in `docs/measurements.md` on the calibration
  of the tables: how the importance matrix is collected inside a running
  speculative session, the ten cards measured, and why no `tau` gain is
  claimed for the calibration.

## [Unreleased]

### Added

- A section on Unsloth's llama.cpp build (`b12827-mix-034de92`) in the model
  card and in this README: the combined card and the stock MTP head measured
  against each other by context depth (8k, 120k and 240k windows, two passes
  per point), plus the server settings for that build. On it the pair fits a
  context of 245,760 with every layer on a 16 GB GPU, which stock b12345
  does not.
- The card was loaded on the mainline builds b12774 and b12845: it drafts
  there as on b12345. The card now says in its first paragraphs that the fix
  lives in the card and carries over to builds derived from llama.cpp.

### Fixed

- File names on the Hub now match the model card. Since 1.0.0 the three
  full-vocabulary cards were stored without the `Q4_K_M-` body prefix and,
  since 1.1.0, the combined card as `…-TQ2_K_Q6_K-DV98304.gguf`, while the
  card's download and launch commands named `…-Q4_K_M-TQ2_K_Q6_K-DV98304.gguf`
  and so on: the commands failed with "file not found". All six files were
  re-committed under the documented names (same content, same SHA-256; the
  Hub deduplicated the upload) and the old names removed. If you downloaded a
  file under an old name, it is identical to the one the card now names.

### Changed

- The model card metadata names the target, `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`,
  as the base model with the relation `adapter`. The Hub now shows the card under
  the target it serves instead of under the draft backbone, and no longer labels it
  as a quantization. The draft body's origin (Inco AI) stays in the card text.

## [1.1.0] - 2026-11-29

### Added

- A fourth card, now the recommended one:
  `DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-Q4_K_M-TQ2_K_Q6_K-DV98304.gguf`
  (1.88 GiB, SHA-256 `94ab3e6b…`): the embedding table in Q2_K and the head on
  a reduced draft vocabulary of 98,304 tokens (`d2t` mapping). The draft
  takes 1,522 MiB of VRAM against 2,122 MiB for the full-vocabulary card,
  and a 16 GB GPU fits a context of 211,968 against 185,600. On our probes the
  card matched the full-vocabulary card within 3 % of `tau` under greedy
  decoding and produced the same text. Tokens outside the draft vocabulary
  are never drafted; long material was not measured.
- `build --draft-vocab FILE`: assemble a card on a reduced draft vocabulary
  from a list of token ids, one per line.
- Mermaid diagrams in this README, which GitHub renders. The model card on
  the Hub shows rendered copies from `diagrams/`, because the Hub does not
  render Mermaid.

### Changed

- The model card and this README now lead with **`tau`, the number of tokens
  the target emits per verification round, measured against the stock MTP
  head** (the `-mtp` file). Decode rates are no longer reported in them: they
  depend on the GPU, on the engine build and on the cost of a round, and
  this setup is far from an optimal one. They remain in
  `docs/measurements.md` as a reference.
- A "what takes memory" table per card: the draft body and the head sit in
  VRAM, the embedding table stays in host memory.

### Fixed

- The Hugging Face badge in this README and the downloads badge on the model
  card pointed at a shields.io endpoint URL that expects a different JSON
  schema and rendered as "custom badge: invalid properties". Both are
  replaced by badges shields.io can serve.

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

[Unreleased]: https://github.com/vmfu/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/vmfu/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp/releases/tag/v1.1.0
[1.0.0]: https://github.com/vmfu/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp/releases/tag/v1.0.0
