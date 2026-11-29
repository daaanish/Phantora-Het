# Qwen3.5-0.8B uneven TP (per-stage TP): first Phantora runs (2026-11-28)

Question: does the uneven-TP backport (`tests/uneven_tp.py`, `--stage-tp`,
[mechanism](../../docs/uneven_tp_ult_trainer.md)) run end to end in Phantora, and how does its
step time compare with the existing uniform-TP path?

These are simulated step times only. gpu01 has 2 GPUs and these layouts need 5 or 6, so there
is no real run to compare with. Nothing here says how accurate the numbers are.

## Conditions (all rows)

- Model: preset `0.8b-l12`, the first 12 layers of Qwen3.5-0.8B (9 GDN + 3 gated full attention),
  plus its 1 MTP layer; flash attention; BF16; tied embeddings. A fixture, not a released checkpoint.
- Context length 8,192; MB 1; GA 8; DP 1; PP 3 with 4 decoder layers per stage (`--stage-layers 4,4,4`).
- Megatron Core 0.16.0, distributed optimizer on, 1F1B schedule.
- gpu01, commit `285b919`, `run.sh` stages discovery, profile, replay; all ranks on one simulated
  host. Step = mean of iterations 2 to 4 of the slowest rank, from the replay stage.
- Base DB: `runs/20261123-174154-upp-l12-111-d464f137/db` for the first run; that run's `db/`
  for the other two.

## Results

| Path | TP per stage | Simulated GPUs | Phantora step (ms) | Untimed compute keys |
|---|---|---:|---:|---:|
| uniform (`--tp 2`) | 2, 2, 2 | 6 | 1198.320 | 14 |
| uneven (`--stage-tp 2,2,2`) | 2, 2, 2 | 6 | 1201.706 | 14 |
| uneven (`--stage-tp 2,1,2`) | 2, 1, 2 | 5 | 1219.536 | 21 |

- Same layout through the two paths: the uneven path is 3.386 ms (+0.28%) slower. The paths
  differ in the pipeline boundary: batched P2P on the PP group followed by a CUDA synchronize
  (uniform) versus unbatched `isend`/`irecv` on the world group with no synchronize (uneven).
  Which of these accounts for the 3.4 ms was not measured.
- TP 2,1,2 versus 2,2,2 on the uneven path: +17.830 ms (+1.48%) with one GPU fewer.
- All ranks of a run report the same step time (1.20 s, 1.20 s, 1.22 s).
- The simulator logged no P2P size mismatch in any replay.
- Every run is `valid: false`, as all runs are: 14 known untimed keys. The 2,1,2 run has 7 more,
  all `ConvDType` (dtype conversion) on TP 1 shapes of the middle stage, which profiled as
  non-positive and are charged 0. Their real cost is unknown, so 1219.536 ms is a slight
  underestimate by an unmeasured amount.

## 24-layer model (added 2026-11-28, later the same day)

Same conditions as above except: preset `0.8b`, the full 24 layers of Qwen3.5-0.8B (18 GDN + 6
gated full attention) plus its 1 MTP layer; PP 3 with 8 decoder layers per stage
(`--stage-layers 8,8,8`); commit `9541bc0` (records-only change after `285b919`, same code).
Context length 8,192, MB 1, GA 8, DP 1. Base DBs chained from the 12-layer 2,1,2 run's `db/`,
in the order 2,1,2 then 2,2,2 then uniform. Simulated only, no real reference.

| Path | TP per stage | Simulated GPUs | Phantora step (ms) | Untimed compute keys |
|---|---|---:|---:|---:|
| uniform (`--tp 2`) | 2, 2, 2 | 6 | 1470.006 | 14 |
| uneven (`--stage-tp 2,2,2`) | 2, 2, 2 | 6 | 1473.428 | 14 |
| uneven (`--stage-tp 2,1,2`) | 2, 1, 2 | 5 | 1504.645 | 21 |

- Same layout through the two paths: uneven is 3.422 ms (+0.23%) slower, about the same absolute
  gap as at 12 layers (3.386 ms).
- TP 2,1,2 versus 2,2,2 on the uneven path: +31.217 ms (+2.12%) with one GPU fewer.
- The 2,1,2 run again has 21 untimed keys against 14 (count from the run log; the 7 extra were
  not re-listed for this run and are assumed to be the same `ConvDType` class as at 12 layers).

## Real 2-GPU check of the uneven code path (2026-11-29)

The only uneven-path layout that fits gpu01's two GPUs has equal TPs: `--stage-tp 1,1`, PP 2.
Preset `0.8b-l12` (12 layers, 9 GDN + 3 FA), MTP 1, flash, split 6,6, DP 1, context 8,192,
MB 1, GA 8. Commit `bd25f37`. Reference: the same layout through the uniform path (QH-07af).
Step = mean of iterations 2 to 4 of the slower rank.

| Path | Run | Phantora (ms) | Real (ms) | Phantora vs real | Whole-GPU peak (MiB, GPU 0 / 1) |
|---|---|---:|---:|---:|---|
| uniform (`--tp 1`) | `20261123-171735-upp-l12-66-d464f137` | 2362.376 | 2757.123 | -14.3% | 21,688 / 41,402 |
| uneven (`--stage-tp 1,1`) | `20261129-123111-utp-l12-11-bd25f378` | 2365.734 | 2750.581 | -14.0% | 22,068 / 41,402 |

- On real hardware the uneven path is 6.5 ms (0.24%) faster than the uniform path; in Phantora it
  is 3.4 ms (0.14%) slower. Both differences are small next to the 14% gap to real.
- PyTorch peak memory is identical in both real runs (rank 0: 15,097.46 MiB, rank 1:
  35,394.18 MiB), and whole-GPU usage matches, so the GPUs were not shared.
- This checks the uneven-TP group setup and boundary communicator under real NCCL and CUDA with
  the Qwen3.5 model, MTP, tied embeddings and the distributed optimizer, for equal TPs only.
  A stage boundary between different TP sizes has still not run on real GPUs (needs 3 or more).

## Comparison with Zhuocong's predictor (24 layers, TP 2,1,2, context 8,192; 2026-11-28)

Full record, raw predictor output and follow-up plan: [`../qwen35_predictor_comparison/README.md`](../qwen35_predictor_comparison/README.md).

His predictor (`dp_1f1b.calculate_3d_iteration_time_from_plan`, Pro6000 profiles, 8 microbatches,
blocking P2P, optimizer step not included) gives 1177.765 ms against Phantora's 1504.645 ms
(-21.7%). Phantora per-stage times are from a phase-timer replay
(`20261128-234251-utp-24-212-phases-d32419ad`, step 1504.689 ms), divided by 8 microbatches.

| Stage (TP) | Phantora forward (ms/microbatch) | Predictor forward | Phantora backward | Predictor backward |
|---|---:|---:|---:|---:|
| 0 (TP 2): embedding + layers 1-8 | 22.7 | 25.9 | 32.9 | 31.5 |
| 1 (TP 1): layers 9-16 | 27.0 | 24.2 | 54.0 | 56.2 |
| 2 (TP 2): layers 17-24 + norm, MTP, loss | 77.2 | 53.7 | 90.8 | 75.8 |

Stages 0 and 1 agree within 12%. The last stage accounts for the gap: 38.5 ms per microbatch,
308 ms over 8 microbatches, of the 327 ms difference. Phantora also charges about 12 ms per
step for the optimizer and embedding-gradient sync, which the predictor excludes. Neither
number has a real reference.

## Not shown by these runs

- Accuracy against real hardware (no machine with 5 GPUs was used).
- DP > 1, other PP depths, other context lengths.
- Whether the tied-embedding gradient sync and distributed optimizer compute the right values:
  Phantora carries no payloads. The CPU check in the mechanism doc covers groups and the
  schedule, not these.

Run directories and per-run numbers: [runs.csv](runs.csv) (under `~/Phantora/runs/` on gpu01).
