# Overlapped pipeline P2P (`--overlap-p2p`), real vs Phantora (2026-11-29)

First runs of the ported `overlap_p2p_comm` 1F1B schedule (`tests/p2p_overlap.py`, mechanism in
[`docs/overlap_p2p.md`](../../docs/overlap_p2p.md)) on gpu01, real and simulated.
Data: [`overlap_p2p.csv`](overlap_p2p.csv). Commit `e2879a1`. Runs are in
`gpu01:/home/dathar/Phantora/runs/<run>` with the names in the CSV.

## Summary

- The overlapped schedule runs to completion on real GPUs (NCCL) and under Phantora, on the
  stock communicator and on the uneven-TP communicator. No deadlock, no unmatched or
  size-mismatched P2P in any simulated run.
- Phantora does overlap the transfers with compute: with overlap on, 86% of the simulated
  activation/gradient transfer time coincides with compute on one stage; with overlap off, 0%.
- On this hardware the effect is too small to validate. All pipeline transfers together are
  about 7.9 ms of a 2,750 ms step, and the real overlap-on vs overlap-off differences (+3.4 ms
  and -3.6 ms) are the same size as the drift between iterations inside one real run (about 6 ms).
  So the real runs neither confirm nor contradict the size of Phantora's predicted saving.

## Conditions

- gpu01, 2x RTX PRO 6000 Blackwell Max-Q, one host. Megatron Core 0.16.0, torch build
  `4b9e62de`. Real runs with expandable segments (preset default) and a warm compile cache.
- Configuration 1 (real and simulated): Qwen3.5-0.8B shapes, `0.8b-l12` preset (12 decoder
  layers, 3 GDN : 1 gated full attention with flash attention), MTP 1, context length 8,192,
  micro-batch 1, 8 microbatches per step, TP 1 x DP 1 x PP 2 (layers 6 | 6), 1F1B, distributed
  optimizer with overlapped grad reduce.
- Configuration 2 (simulated only, needs 5 GPUs): Qwen3.5-0.8B, `0.8b` preset (24 decoder
  layers), MTP 1, context length 8,192, micro-batch 1, 8 microbatches per step, stage TP 2,1,2
  x DP 1 x PP 3 (layers 8 | 8 | 8). The predictor-comparison configuration.
- 4 iterations per run; step time = mean of iterations 2-4 of the slower rank. One run per cell.
- Stages discovery, profile, replay, real. Base DB for configuration 1:
  `20261129-123111-utp-l12-11-bd25f378/db`; for configuration 2:
  `20261128-210705-utp-l12-212-285b919d/db` (both copied, never modified). Replay misses 13
  compute keys in configuration 1 and 21 in configuration 2, the same counts as the earlier
  runs of these configurations without the port.
- Two P2P paths were run because `--overlap-p2p` also turns batched P2P off. "Uniform" is
  Megatron's own communicator (`--tp 1`): its default is batched P2P followed by
  `torch.cuda.synchronize()`. "Uneven-TP communicator" (`--stage-tp 1,1`) is already unbatched
  with no synchronize, so there overlap is the only change.

## Results, configuration 1 (0.8b-l12, MTP 1, context 8,192, TP 1 x DP 1 x PP 2)

| P2P path | Overlap | Real (ms) | Phantora replay (ms) | Replay vs real |
|---|---|---:|---:|---:|
| uniform, batched + synchronize | off | 2,748.068 | 2,362.376 | -14.03% |
| uniform, unbatched | on | 2,751.454 | 2,358.858 | -14.27% |
| uneven-TP communicator, unbatched | off | 2,754.957 | 2,365.734 | -14.13% |
| uneven-TP communicator, unbatched | on | 2,751.359 | 2,358.925 | -14.26% |

Effect of turning overlap on:

| P2P path | Real (ms) | Phantora (ms) |
|---|---:|---:|
| uniform (also drops batching and the synchronize) | +3.386 (+0.12%) | -3.518 (-0.15%) |
| uneven-TP communicator (overlap only) | -3.598 (-0.13%) | -6.809 (-0.29%) |

Real per-iteration step times (slower rank, ms) show the noise these differences sit in:

| Run | Iteration 2 | Iteration 3 | Iteration 4 |
|---|---:|---:|---:|
| uniform, overlap off | 2,744.338 | 2,749.262 | 2,750.604 |
| uniform, overlap on | 2,748.463 | 2,751.565 | 2,754.333 |
| uneven-TP communicator, overlap off | 2,752.336 | 2,754.270 | 2,758.264 |
| uneven-TP communicator, overlap on | 2,748.496 | 2,751.163 | 2,754.417 |

Every real run slows by about 6 ms from iteration 2 to iteration 4. Run-to-run variation of the
real step was not measured (one run per cell). The -14% replay-vs-real gap is the existing gap
for this configuration (-13.99% on 2026-11-29 before the port, run
`20261129-123111-utp-l12-11-bd25f378`) and is not about overlap.

## Results, configuration 2 (0.8b, 24 layers, MTP 1, context 8,192, stage TP 2,1,2 x DP 1 x PP 3), simulated only

| Overlap | Phantora replay (ms) | Change |
|---|---:|---:|
| off | 1,504.641 | (1,504.645 on 2026-11-28, commit `9541bc0`) |
| on | 1,494.325 | -10.316 (-0.69%) |

No real reference exists for this configuration.

## Does Phantora simulate the overlap

From `replay/events.jsonl.gz` of each configuration-1 run (4 iterations): 64 pipeline transfers of
16,777,216 bytes (8,192 x 1 x 1,024 bf16), 0.493 ms each at the calibrated 271.9 Gbit/s loopback,
31.55 ms in total, i.e. about 7.9 ms per step.

| Run | Transfer time overlapping compute on a stage |
|---|---:|
| uniform, overlap off | 0 of 31.55 ms |
| uniform, overlap on | 27.21 of 31.55 ms |
| uneven-TP communicator, overlap off | 0 of 31.58 ms |
| uneven-TP communicator, overlap on | 27.01 of 31.55 ms |

The remaining ~4.3 ms is the blocking warmup and first steady-state transfers, which the
schedule keeps blocking. "Overlapping compute" counts simulated torch kernels on either rank
whose interval intersects a transfer's interval. The visualizer timeline was not rendered.

## Limits

- The predicted saving is bounded by the total transfer time (7.9 ms per step here), and
  Phantora's network model has no per-operation latency and no contention between
  communication and compute, so its saving is an upper estimate.
- Single host, loopback transfers. A multi-node boundary with slower links is where overlap
  should matter and where the simulation of it needs a real reference; gpu01 cannot provide one.
- Real validation covers TP 1, PP 2 only. Uneven TP with overlap (2,1,2) is simulated only.
- The two Rust observability changes in the commit compiled and the build's 16 Rust tests pass;
  the unmatched-P2P warning never fired, so its message is untested.

## Pipeline with the Transformer Engine fused loss: real vs Phantora vs predictor (added 2026-11-30)

The first pipeline configuration with a real reference, both simulators' loss matching the
predictor's, and overlap off and on. Commit `763d784`. Runs in
`gpu01:/home/dathar/Phantora/runs/`, names `20261130-17*-pp2te-24-*-763d7840`.

Conditions: gpu01, 2x RTX PRO 6000 Blackwell Max-Q. Qwen3.5-0.8B, `0.8b` preset (24 decoder
layers, 18 GDN + 6 gated full attention with flash attention), MTP 1, context length 8,192,
micro-batch 1, 8 microbatches per step, TP 1 x DP 1 x PP 2 (Megatron's even split, 12 | 12
decoder layers), 1F1B, Transformer Engine 2.9.0 fused cross-entropy (`--te-ce`), distributed
optimizer. 4 iterations, step = mean of iterations 2-4 of the slower rank. Real: 3 runs per
mode, alternated blocking/overlapped, warm compile cache after the first. Phantora: stages
discovery, profile, replay; base DB `20261130-165937-tesim-24-212-te-overlap-763d7840/db`
(copied); replay misses 13 compute keys; no unmatched or mismatched P2P. Predictor: `gpu-ip`
`main` `76646fc` run locally, his Pro6000 profile for 8,192, micro-batch 1, TP 1; stage 0 =
profile entries 0-12, stage 1 = entries 13-26; excludes the optimizer step.

| | Blocking P2P (ms) | vs real | Overlapped P2P (ms) | vs real | Overlap saving (ms) |
|---|---:|---:|---:|---:|---:|
| Real, mean of 3 | 2,464.557 | | 2,465.785 | | +1.228 (not resolved) |
| Predictor | 2,257.140 | -8.42% | 2,254.461 | -8.57% | -2.680 |
| Phantora | 2,242.050 | -9.03% | 2,238.356 | -9.22% | -3.694 |

Real runs in the order taken (ms): blocking 2,452.136; overlapped 2,450.439; blocking
2,464.453; overlapped 2,470.914; blocking 2,477.081; overlapped 2,476.002. The real step rose
by about 25 ms over the six runs regardless of mode, and the paired overlapped-minus-blocking
differences are -1.697, +6.461 and -1.079 ms. The overlap effect is therefore not measurable on
this host: it is smaller than the drift between consecutive runs. Both tools predict a saving
of 3 to 4 ms (0.1-0.2%), which the real runs neither confirm nor contradict.

Phantora and the predictor differ by 0.7% in both modes (Phantora lower) and are both 8.4% to
9.2% below real. Real peak memory 34,332 and 34,312 MiB.
