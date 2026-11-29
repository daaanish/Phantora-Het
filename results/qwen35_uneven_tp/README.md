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

## Not shown by these runs

- Accuracy against real hardware (no machine with 5 GPUs was used).
- DP > 1, other PP depths, other context lengths.
- Whether the tied-embedding gradient sync and distributed optimizer compute the right values:
  Phantora carries no payloads. The CPU check in the mechanism doc covers groups and the
  schedule, not these.

Run directories and per-run numbers: [runs.csv](runs.csv) (under `~/Phantora/runs/` on gpu01).
