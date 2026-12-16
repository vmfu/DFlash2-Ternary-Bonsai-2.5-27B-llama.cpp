# Measurements: Ternary Bonsai 2 4B

The Bonsai 2 4B target is a version-2 Hadamard-latent model with a tied head: the embedding table is rotated
and there is no `output.weight` in the file. The card is built the same way (`dflash_adapt`, `--tie-head-from-emb`:
the head is the unwrapped latent table cut to the 98,304-token draft vocabulary), with the vendor's draft body
`Ternary-Bonsai-2-4B-DFlash2` (782M parameters, 6 layers) requantized to Q4_K. Three cards were built from one
unwrapping, round-trip cosine 1.0000000:

| Card | Bytes | SHA-256 | Embedding / head |
|---|---:|---|---|
| `…-Q4_K_M-TQ2_K_Q4_K-DV98304.gguf` (S1) | 802,309,888 | `139bfcf4…` | TQ2_K / Q4_K on 98,304 rows |
| `…-Q4_K_M-TQ4_K_Q4_K-DV98304.gguf` (S2) | 951,301,888 | `d624a841…` | TQ4_K / Q4_K on 98,304 rows |
| `…-Q3_K_M-TQ2_K_TQ2_K-DV98304.gguf` (S4) | 639,488,768 | `d27bdbf5…` | TQ2_K / TQ2_K on 98,304 rows |

Without tables the vendor draft accepts 7 of 4,744 tokens. With them every card loads on stock b12345, Unsloth
b12966 and mainline b13304 with all layers on the GPU and the draft initialized; the lossless check on b12345 gives
five near-ties and one divergence at token 16 that is identical for all three cards — on that prompt the *pair* on
b12345 is byte-identical to the bare target on Unsloth and on b13304, so the outlier is the bare decode path of
b12345 at a tie of logits, not the card.

## Decode against the bare target on the same engine

RTX 4070 Ti SUPER, context 8,192, temperature 1.0 with thinking on, 600 tokens per cell, `n_max` 4.
`tau` = tokens per verification round.

| Engine | bare target | S1: `tau` / decode | S1 by material | S2 | S4 |
|---|---:|---|---|---|---|
| stock b12345, 2 restarts × 4 materials | 177.8 t/s | 2.66 / 180.4 (+1 %) | English code +27 %, multilingual code +4 %, prose −12 % / −13 % | 2.41 / −4 % | 2.40 / −4 % |
| Unsloth b12966, 2 restarts × 4 | 219.6 t/s | 2.54 / 254.8 (+16 %) | English code +40 % / +46 %, multilingual code +15 % / +2 %, prose +5…+9 %; 0 of 8 cells below | 2.60 / +16 % (1 of 8 below) | 2.40 / +14 % (2 of 8) |
| mainline b13304, 1 × 4 | 189.0 t/s | 2.70 / 195.9 (+4 %) | English code +16 %, multilingual code +11 %, prose −5 % / −8 % (2 of 4 cells below) | — | — |

`n_max` 6 and 7 on S1 (stock): `tau` 2.84 / 2.97, decode −2 % / −3 %, 4 and 5 of 8 cells below the bare target.

## Why the 4B target gains less than the 9B one

A draft round with this body costs 14.6 ms on b12345, 13.8 ms on b13304 and 9.95 ms on Unsloth's build — the
same body, the same cost, whatever the target: 2.60, 2.61 and 2.18 steps of a target whose step takes 5.6, 5.3 and
4.6 ms. On the 9B target (step 7.7 ms) a round is 2.4 steps, on the 27B target (16.5 ms) 1.7. So the smaller the
target, the higher `tau` must be just to break even: about 2.6 here, against 2.4 for 9B and 1.7 for 27B. Code with
thinking off reaches it (3.2–3.6 on English code), prose with thinking on (2.2) does not on stock builds.

Only the English-code gain holds on all three engines and in every restart. Multilingual code moved between
+2 % and +23 % from one restart to the next (`tau` 2.15–2.75: the temperature-1.0 spread), prose is at +5 % on
Unsloth's build and below the bare target on b13304 (−5…−8 %) and on b12345 (-11…-15 % per restart, material means -12 / -13 %). The publication rule of the wave in its original form (pooled +10 % with both code materials at +10 % in both restarts) is met by none of the cards on any engine. The compact card is published as *a card for code* ([DFlash2-Ternary-Bonsai-2-4B-llama.cpp](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2-4B-llama.cpp)): it meets the rule on Unsloth's build (pooled +16 %, 0 of 8 cells below the bare target) and lifts English code on every build; the card states the prose losses on the stock builds. The other two cards stay unpublished. The build code in this repository reproduces all three from the target file and the vendor body.

Source: the wave's run manifests (`lane_chain`, two restarts per material) and the science log entry S-422.
