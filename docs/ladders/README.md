# Depth ladder results

Raw output of `python -m dflash_adapt.depth_bench --json …` for the ladders in
[measurements.md](../measurements.md#decode-versus-context-fill), measured on
28 November 2026 (RTX 4070 Ti SUPER 16 GB, stock llama.cpp b12345, thinking
on, `n_max 4`, `p_min 0`, q4_0 KV cache, every layer on the GPU).

| File | Server | Filler | Window |
|---|---|---|---|
| `target-alone-pass1-en.json` | target alone | en | 262,144 |
| `target-alone-pass2-en.json` | target alone | en | 262,144 |
| `q4k-q6k-pass1-en.json` | target + recommended card (Q4_K / Q6_K) | en | 185,600 |
| `q4k-q6k-pass2-en.json` | target + recommended card (Q4_K / Q6_K) | en | 185,600 |
| `q4k-q6k-pass3-ru.json` | target + recommended card (Q4_K / Q6_K) | ru | 185,600 |
| `q8_0-pass1-en.json` | target + card with both tables in Q8_0 | en | 172,288 |

Each pass ran on a fresh server. Fields per row: `step` (nominal level), `pt`
(context tokens at the probe), `prefill_tps` (prefill rate of the fill
packets of the segment), `prose` and `code` (`tps`: server-side decode rate,
`tau`: tokens per verification round, `acc`: acceptance in percent, `t_first`,
`ct`, `vram`: `[used, free]` in MiB), `needles` (planted code found or not).
`tau` and `acc` are 0 for the target alone, which has no draft.
