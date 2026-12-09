# Phantora on A100 plans vs measured step times and planner estimates (2026-12-06)

Phantora replays of Zhuocong's A100 plans from the timing database profiled on one RunPod
A100, compared with the step times he measured on Hyperstack A100 nodes and with the planners'
own estimates. Every run of the day, including failed and superseded ones, is in
[`runs.csv`](runs.csv) (run directory under `gpu01:~/Phantora/runs/`, commit, layout, database,
cluster file, rates, step time, ranks reporting, missing keys, exit code).

## Which rows are current (added 2026-12-09)

This file is a log in the order things were found, so earlier sections hold numbers that later
sections replace. `runs.csv` has two columns that say where each row stands:

| `status` | Rows | Meaning |
|---|---:|---|
| `current` | 16 | The current standard: context 131,072, 8 x 1.97 GB/s node link (per-transfer rate), second A100 database (`db-a100-sxm4-80gb-20261207b`), `--te-ce --lazy-nccl-init --ult-loop`, step time before the optimizer step. These are the `a100new-*-pairs` runs |
| `current-lower-bound` | 8 | Same settings with inter-node transfers as fast as intra-node (`a100new-*-fast`). A lower bound, not a prediction |
| `old-settings` | 92 | Differs from the standard in at least one setting; `differs_from_current` lists which. Kept as recorded, not comparable with `current` rows |
| `failed` | 9 | No step time |

Counts are as of 2026-12-09 before that day's runs. The comparison tables that use only
`current` rows are in "New layers with the new kernels timed on the A100". Cluster files and
their three inter-node rates are listed in `tests/docker/megatron/a100/clusters/README.md`.

## Conditions

- Model: Qwen3.5-0.8B, preset `0.8b` (24 decoder layers, 18 GDN + 6 gated full attention), MTP 1,
  flash attention, Transformer Engine cross-entropy, micro-batch 1. Context 131,072, global batch
  32 (microbatches per replica = 32 / DP), 4 iterations; step = mean of iterations 2 to 4 of the
  slowest rank, computed from the `Rank N Time` lines (`metrics.py` prints nothing when a rank's
  `HYBRID_METRICS` line is garbled by interleaved output, which happens from about 32 ranks).
- Timing database: `gpu01:~/Phantora/a100/db-a100-sxm4-80gb-20261207` (RunPod NVIDIA A100-SXM4-80GB,
  see `tests/docker/megatron/a100/README.md`). Missing keys are charged zero: the 22 known
  non-positive ones in every run, plus optimizer and a few `ConvDType` / `Mul_` / `ZerosLike` keys in
  DP > 1 layouts (the key list was collected with every plan at DP 1). Counts per run in the CSV;
  effect not measured, expected well under 1% (one such optimizer key times 0.43 ms).
  Update 2026-12-07: for the current database and the `a100new-*` runs the zero-charged keys are
  all no-ops, see "Zero-charged compute keys are no-ops".
- Simulated memory 4,000,000 MiB: nothing here says whether a plan fits in 80 GB.
- Measured values and estimates: Zhuocong's sheet (pasted by Danish 2026-12-06) and
  `ult-trainer/Linus/gpu-ip/final_exps/` (`real_hardware_results/*.csv`, plan files with
  `metrics.estimated_makespan`). Hyperstack A100-SXM4-80GB, 8 GPUs per node, September 2026.
  Hand-entered tables, no raw logs; by his convention the optimizer step is excluded. Whether the
  Sailor measurements used blocking P2P is not stated; blocking is assumed.
  **Confirmed 2026-12-07 (Danish): the Sailor measurements used blocking P2P.** "(assumed)" in
  the tables below is kept as recorded at the time and no longer applies.
- Node placement: each plan file's own `node_ids` (`a100/plan_cluster.py`).

## Network model (the main source of error found today)

Three settings were used, in this order. The first two are kept in the CSV; they are not
predictions.

1. **Single host, gpu01 loopback 271.9 Gbit/s** (`a100r-*`, before commit `709082f`): every TP
   collective is charged at gpu01's PCIe rate. For the last stage of GPU-IP nodes3 that is about
   1,300 ms of 3,547 ms per microbatch (per-event run `a100r-n3-4x8-8x16-dp2-events`); GPU compute
   alone is 2,244 ms, against 1,943 ms in his A100 profile (which, per Danish, includes the TP
   all-reduces).
2. **Nodes with his TP 1 -> TP 1 rates, inter-node rate as one link shared by the node**
   (`a100net-n*` with cluster `a100-nN`): intra-node 244.45 GB/s per flow, inter-node 3.36 GB/s
   shared by all of a node's transfers. Too pessimistic: 16 transfers leave one node at once in
   nodes3.
3. **Bracket** (commit `b82e2e2`): intra-node 244.45 GB/s, and inter-node either equal to the
   intra-node rate ("inter-node free", a lower bound on network cost) or a node link of
   8 x 1.96866 GB/s (his TP 8 -> TP 8 entry read as a per-transfer rate with 8 transfers at once).
   Whether his rates are per transfer or per boundary is not confirmed with him.
   **Answered 2026-12-07 (Danish): per transfer.** So the 8 x 1.97 GB/s node link is the current
   model, "inter-node free" is only a lower bound, and setting 2 (3.36 GB/s) is superseded.

GB/s is read as GiB/s (his predictor divides payloads by 1024^3). No link latency is modelled
(his files hold 0.06 to 1.1 ms).

## Plans with a measurement

| Plan | GPUs | Layout (TP × decoder layers per stage) | DP | P2P | Measured s | Planner estimate s | Phantora s, inter-node free | Phantora s, 8 × 1.97 GB/s node link | Lazy NCCL init: inter-node free | Lazy NCCL init: 8 × 1.97 GB/s node link |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| GPU-IP nodes3 | 24 | 4×8, 8×16 | 2 | blocking | 37.22 | 34.22 (-8.1%, GPU-IP) | 39.81 (+7.0%) | 42.40 (+13.9%) | 39.81 (+7.0%) | 42.30 (+13.6%) |
| GPU-IP nodes4 | 32 | 4×5, 4×8, 8×11 | 2 | blocking | 30.68 | 28.40 (-7.4%, GPU-IP) | 32.10 (+4.6%) | 34.42 (+12.2%) | 32.10 (+4.6%) | 34.35 (+11.9%) |
| GPU-IP nodes5 | 40 | 4×5, 8×12, 8×7 | 2 | blocking | 27.96 | 23.20 (-17.0%, GPU-IP) | 24.77 (-11.4%) | 29.45 (+5.3%) | 24.74 (-11.5%) | 29.38 (+5.1%) |
| Sailor nodes3 | 24 | 8×8, 8×9, 8×7 | 1 | blocking (assumed) | 47.36 | 43.81 (-7.5%, Sailor) | 46.70 (-1.4%) | 50.89 (+7.5%) | 46.70 (-1.4%) | 50.89 (+7.5%) |
| Sailor nodes4 | 32 | 8×12, 8×12 | 2 | blocking (assumed) | 30.86 | 28.64 (-7.2%, Sailor) | 32.30 (+4.7%) | 34.44 (+11.6%) | 32.30 (+4.7%) | 34.44 (+11.6%) |
| GPU-IP nodes3 | 24 | 4×8, 8×16 | 2 | overlap | 33.43 | 32.61 (-2.4%, GPU-IP) | 39.66 (+18.6%) | 40.05 (+19.8%) | 39.66 (+18.6%) | 40.04 (+19.8%) |
| GPU-IP nodes4 | 32 | 8×12, 8×12 | 2 | overlap | 27.66 | 26.78 (-3.2%, GPU-IP) | 32.18 (+16.3%) | 32.54 (+17.6%) | 32.18 (+16.3%) | 32.54 (+17.6%) |
| GPU-IP nodes5 | 40 | 4×5, 8×12, 8×7 | 2 | overlap | 24.08 | 22.29 (-7.4%, GPU-IP) | 29.66 (+23.2%) | 34.52 (+43.3%) | **24.60 (+2.1%)** | **27.22 (+13.0%)** |

Percentages are relative to the measurement. Mean absolute error:

| | Planner estimate | Phantora, inter-node free | Phantora, 8 × 1.97 GB/s node link | Lazy NCCL init: inter-node free | Lazy NCCL init: 8 × 1.97 GB/s node link |
|---|---:|---:|---:|---:|---:|
| 5 blocking points | 9.4% | 5.8% | 10.1% | 5.8% | 9.9% |
| 3 overlap points | 4.4% | 19.4% | 26.9% | 12.3% | 16.8% |

- Blocking P2P: Phantora is in the same range as the planners. The planners are below the
  measurement on all five points; Phantora is above on most.
- Overlapped P2P: the measured runs are 10 to 14% faster than blocking (e.g. 37.22 -> 33.43 s,
  and 30.86 -> 27.66 s for the same 8×12, 8×12 layout). Phantora shows almost no gain
  (39.81 -> 39.66 s, 32.30 -> 32.18 s) and is slower with overlap on nodes5 (24.77 -> 29.66 s).
  `--overlap-p2p` also turns batched P2P off. Looked into later the same day: next section.

## Overlap slower than blocking on nodes5: cause and fix (2026-12-06, late)

The last two columns above are reruns at commit `e4d00fb` with `run.sh --lazy-nccl-init`; same
plans, cluster files, perf DB and flags otherwise (`~/Phantora/a100/replays-20261207-lazy` on
gpu01).

- **Cause.** `tests/test_megatron.py` called `init_process_group(..., device_id=device)`. That
  puts PyTorch's NCCL backend in eager-init mode, where every unbatched send/receive on the world
  group uses the world communicator and its one stream, so a rank's pipeline transfers run
  strictly in posting order (`ProcessGroupNCCL::pointToPoint`; PyTorch warns about exactly this).
  Megatron and Zhuocong's Megatron-Bridge initialise without `device_id`: each pair of ranks then
  gets its own two-rank communicator and stream. The uneven-TP communicator posts on the world
  group, as his does.
- **Effect.** A middle stage in overlap mode posts the receive for the next activation (from the
  previous stage) before the send of its current activation (to the next stage). On one stream
  the send waits for that receive. In the nodes5 events (`a100dbg-o-n5-fast-ev`,
  `tests/tools/p2p_timeline.py`) every stage-1 rank idles about 390 ms per microbatch, and the gap
  ends when the activation from stage 0 arrives. Compute time per rank is identical in blocking
  and overlap (51.6 / 82.9 / 84.2 s over 4 iterations for stages 0 / 1 / 2); all of the 4.9 s per
  step is this idle time. It needs a stage with both neighbours, so the PP 2 plans (nodes3,
  nodes4 overlap) were never affected, and blocking mode is unchanged everywhere.
- **Fix.** `--lazy-nccl-init` (`test_megatron.py --lazy_nccl_init`) drops `device_id`. nodes5
  overlap: 29.66 -> 24.60 s with inter-node free, 34.52 -> 27.22 s with the 8 × 1.97 GB/s link.
  The switch is off by default so that earlier runs stay reproducible; `config.json` and the
  `nccl_init` column of `runs.csv` record it.
- **Not a porting error.** The overlapped schedule is his only version (Megatron-Bridge
  `c8678653`); nothing later in his tree touches it.

What is left on the overlap points:

- nodes3 and nodes4 are still 16 to 20% above the measurement. With inter-node transfers free
  there is nothing for overlap to hide (39.81 -> 39.66 s), and with the link the simulated overlap
  does hide most of it (the link costs blocking 2.5 s and overlap 0.4 s on nodes3). But the
  measured gain (3.8 s on nodes3) is larger than all the transfer time Phantora has in the
  blocking run, and Phantora with free transfers (39.81 s) is already above the blocking
  measurement (37.22 s). So the remaining error is in compute time or in what a blocking transfer
  really costs, not in the overlap scheduling.
- Looked into the same night: next section.
- His launch scripts all pass `overlap_p2p_comm=false`, and his 2026-11-27 runner refuses overlap.
  Which commit and flags produced the measured overlap rows is not known here; to ask.
- Real-hardware lazy-vs-eager was not run; gpu01 real runs also use `test_megatron.py`, so earlier
  real PP >= 3 unbatched-P2P runs there were eager.

## Why nodes3 overlap is still +19%: the harness model is not his model (2026-12-06, late)

Runs `a100dig-{b,o}-n3-fast-ev` (`e4d00fb`, lazy NCCL init, inter-node free, event logging;
GPU-IP nodes3: stage TP 4,8 with 8/16 layers, DP 2, 16 microbatches, 24 GPUs).

Per-microbatch time on one rank, from the events, against his A100 per-layer profile
(`gpu-ip/profiles/Qwen3.5-0.8B/131072/NVIDIA-A100-SXM4-80GB/profile.json`, micro-batch 1; 27
entries = embedding, 24 decoder layers, MTP layer, output). "Block" is one full-attention layer
plus the three GDN layers after it, timed from one attention kernel start to the next, so it
includes the TP collectives in between:

| | Phantora | His profile | Difference |
|---|---:|---:|---:|
| Stage 1 (TP 8), block forward | 150.5 ms | 112 ms (64 + 3 × 16) | +34% |
| Stage 1 (TP 8), block backward | 311.4 ms | 246 ms (168 + 3 × 26) | +27% |
| Stage 1 (TP 8), one full-attention layer forward / backward | 84.7 / 206.0 ms | 64 / 168 ms | +32% / +23% |
| Stage 1 (TP 8), one GDN layer forward / backward | 21.9 / 35.1 ms | 16 / 26 ms | +37% / +35% |
| Stage 0 (TP 4), block forward | 227.7 ms | 167 ms (107 + 3 × 20) | +36% |
| Stage 0 (TP 4), block backward | 505.7 ms | 424 ms (319 + 3 × 35) | +19% |
| Stage 1 compute per microbatch (all ops) | 2,244 ms | 1,943 ms incl. TP collectives | +15% before collectives |
| Attention kernel alone, TP 8 forward / backward | 45.8 / 144.3 ms | (inside the 64 / 168 ms layer) | fits |

- His profile is close to the real runs: his overlap estimate for nodes3 is 32.61 s against
  33.43 s measured (-2.4%). So the real system spends about what his profile says per layer, and
  Phantora charges 20 to 35% more on every layer type and both stages.
- The attention kernels fit inside his layer times. The excess is in the operations around the
  kernels. Stage 1, per microbatch: `MatMul` 345 ms, GDN kernels 275, `Mul` 218, `cat` 94,
  `contiguous` 60, `ConvDType` 58, `Add` 56, and the RMSNorm pieces (`square`, `mean`, `pow`,
  `sum`, `MulScalar`, `DivScalar`) 150.
- **Cause (from the code, not yet measured):** his recipe sets
  `transformer_impl = "transformer_engine"` (`ult-trainer/Linus/qwen35_800m_text_recipe.py:108`),
  so norms, norm+linear and linears are Transformer Engine modules (the weight mappings name
  `linear_qkv.layer_norm_weight` and `in_proj.layer_norm_weight`, i.e. the norm is fused into
  the projection). This harness builds the layers from Megatron's local spec with
  `QwenRMSNorm` (`tests/qwen_hybrid_model.py`), which casts the BF16 activation to FP32 and
  normalises with separate elementwise operations on a tensor twice the size. That is where the
  `ConvDType`, `square`, `mean`, `pow`, `MulScalar`, `DivScalar` and a large share of the `Mul`
  time come from: about 210 ms per microbatch directly, roughly 340 ms with the norm's share of
  `Mul` (my estimate from call counts: 60 norms per microbatch on stage 1). The same kind of
  difference as the loss, which `--te-ce` already covers.
- So Phantora is simulating this harness's model, and that model is slower than his. The
  blocking points looked better only because two errors cancelled: compute too high, and
  blocking transfers cheaper than the real ones (measured blocking minus overlap is 3.8 s on
  nodes3; the simulated link costs 2.5 s).
- Not established: how much of the remaining gap (`MatMul`, `cat`, `contiguous`) is also
  implementation, and whether the RunPod A100 database over-charges any of these keys. No real
  A100 run of this harness exists to compare with.
- Full list of harness differences (model layers and training loop), with what needs the A100
  again: `docs/harness_vs_ult_trainer_audit.md`.
- Next step: use Transformer Engine's norm (and norm-fused linear) in the harness, as was done
  for the loss, profile those kernels, and rerun. Needs one more A100 profiling session for the
  new keys.

About the measured overlap rows: `gpu-ip/final_exps/real_hardware_results/node_sweep_sailor_heuristic.csv`
has separate columns "Sys-nonoverlapped measured" (37.218, 30.68, 27.962) and "Sys measured"
(33.43, 27.6652, 24.08), so his sheet does treat them as overlapped runs of the same plans; the
launch scripts in the copies here still show overlap off. To confirm with him.

## Training loop aligned with ult-trainer (`--ult-loop`, 2026-12-06, late)

`run.sh --ult-loop` (commit `26343a7`, default off) applies the training-loop items of
`docs/harness_vs_ult_trainer_audit.md`: replicated Adam with an FP32 gradient all-reduce and no
parameter all-gather, DP reduce overlapped on the first pipeline stage only, one on-device batch
reused, ranks start each step together, no GDN `out_norm` TP all-reduce, and the reported step
time stops before the optimizer step (his convention). Runs `a100ult-*`, with
`--lazy-nccl-init`, inter-node free, same plans and database
(`gpu01:~/Phantora/a100/replays-20261207-ultloop`). Step = slowest rank, mean of iterations 2 to 4.

| Plan | P2P | Measured s | Harness loop, lazy init | `--ult-loop`, lazy init | Missing keys (before -> with `--ult-loop`) |
|---|---|---:|---:|---:|---:|
| GPU-IP nodes3 (4×8, 8×16, DP 2) | blocking | 37.22 | 39.81 (+7.0%) | 40.00 (+7.5%) | 48 -> 104 |
| GPU-IP nodes3 | overlap | 33.43 | 39.66 (+18.6%) | 39.64 (+18.6%) | 48 -> 104 |
| GPU-IP nodes5 (4×5, 8×12, 8×7, DP 2) | blocking | 27.96 | 24.74 (-11.5%) | 24.85 (-11.1%) | 62 -> 110 |
| GPU-IP nodes5 | overlap | 24.08 | 24.60 (+2.1%) | 24.62 (+2.2%) | 62 -> 110 |

- The loop alignment changes the step by 0.02 to 0.19 s. The training loop is not where the
  remaining error is; that is the layers (section above).
- The 48 to 56 new missing keys are the FP32 gradient accumulation (`Add_` of a BF16 gradient
  into an FP32 buffer, `ConvDType` of weights, per weight shape) and are charged zero here, so
  these numbers are slightly low. They are on the list for the next A100 session
  (`replay/perfdb.missing/compute.csv` in each run).
- The slowest rank is on the first stage (it finishes its cooldown backward last). The last
  stage's own before-optimizer time is about 1.0 s (nodes3) and 1.5 s (nodes5) shorter. Which
  rank his sheet reports is not known.
- Not included: his NaN/Inf checks (they read tensor values on the host, which simulated
  tensors do not have), and running Megatron's scripted helper functions eagerly.

## Layers aligned with ult-trainer: lower bounds (2026-12-07)

Commit `74a9ef4`: the norms are Transformer Engine's RMSNorm kernel and the GDN forward is
Megatron 0.19's (FLA Triton convolution, one `l2norm` over q and k). This is now the harness's
only model; there is no flag. Runs `a100lay-*` with `--te-ce --lazy-nccl-init --ult-loop`
(`gpu01:~/Phantora/a100/replays-20261207-layers`).

**These are lower bounds, not predictions.** The new kernels (Transformer Engine norm, FLA
convolution, the joint `l2norm` shape: 12 to 18 fused keys per plan) and 84 to 140 compute keys
are not in the A100 database and are charged zero. The previous column is an upper bound in the
same sense (old layers, everything timed). Step = slowest rank, mean of iterations 2 to 4,
before the optimizer step.

| Plan | P2P | Measured s | Old layers, inter-node free | New layers, inter-node free (lower bound) | New layers, 8 × 1.97 GB/s link (lower bound) |
|---|---|---:|---:|---:|---:|
| GPU-IP nodes3 (4×8, 8×16, DP 2) | blocking | 37.22 | 40.00 | 30.26 (-18.7%) | 35.87 (-3.6%) |
| GPU-IP nodes4 (4×5, 4×8, 8×11, DP 2) | blocking | 30.68 | 32.10 * | 24.77 (-19.3%) | 27.36 (-10.8%) |
| GPU-IP nodes5 (4×5, 8×12, 8×7, DP 2) | blocking | 27.96 | 24.85 | 19.37 (-30.7%) | 24.09 (-13.8%) |
| Sailor nodes3 (8×8, 8×9, 8×7, DP 1) | blocking (assumed) | 47.36 | 46.70 * | 36.77 (-22.4%) | 40.98 (-13.5%) |
| Sailor nodes4 (8×12, 8×12, DP 2) | blocking (assumed) | 30.86 | 32.30 * | 24.60 (-20.3%) | 26.78 (-13.2%) |
| GPU-IP nodes3 | overlap | 33.43 | 39.64 | 29.90 (-10.6%) | 30.26 (-9.5%) |
| GPU-IP nodes4 (8×12, 8×12, DP 2) | overlap | 27.66 | 32.18 * | 24.47 (-11.5%) | 24.89 (-10.0%) |
| GPU-IP nodes5 | overlap | 24.08 | 24.62 | 19.20 (-20.3%) | 21.20 (-12.0%) |

\* harness loop (optimizer step included), lazy init; the others in that column are `--ult-loop`.

- Every lower bound is below its measurement, and on nodes3 and nodes4 the measurement lies
  between the two columns (for example nodes3 overlap: 29.90 < 33.43 < 39.64). The old layers
  cost 7 to 10 s per step more than the new ones with the new kernels free.
- nodes5 is different: the old layers were already at or below the measurement (24.62 vs 24.08
  overlap, 24.85 vs 27.96 blocking), so with timed kernels the new layers will most likely land
  below it. Something else is under-charged on that plan; not looked into.
- What decides the final numbers is the A100 timing of the missing kernels. Key lists:
  `replay/perfdb.missing/{gdn.missing.csv,compute.csv}` in each `a100lay-*` run.

Transformer Engine for real runs and profiling: finished later on 2026-12-07 (next section).
Between `67a7f15` and `d1e6a6e` real runs and the profile stage did not work. The last commit
with the old layers is `26343a7`.

## New layers, real vs simulated on gpu01 (2026-12-07)

Run `20261207-005346-telay-24-tp2-d1e6a6e6` (commit `d1e6a6e`), stages discovery, profile,
replay, real. Qwen3.5-0.8B, preset `0.8b` (24 layers), MTP 1, flash attention, Transformer Engine
cross-entropy, context 8,192, micro-batch 1, 8 microbatches, TP 2 × DP 1 × PP 1, harness loop
(optimizer step included), eager NCCL init, gpu01 (2 RTX PRO 6000 Blackwell Max-Q). Base
database `20261130-160020-tesim-24-te-5bb9e598/db`; the profile stage added the 14 new fused
keys (Transformer Engine norm, FLA convolution, joint `l2norm`) and 10 of 24 new compute keys
(the other 14 timed non-positive, as before, and are charged zero).

| Layers | Real ms | Phantora ms | Phantora vs real | Source |
|---|---:|---:|---:|---|
| Old (FP32 elementwise norms, 0.16 GDN forward) | 2,148.090 | 1,890.8 | -12.0% | `20261130-160020-tesim-24-te-5bb9e598` |
| New (Transformer Engine norms, 0.19 GDN forward) | 1,822.151 | 1,672.555 | -8.2% | this run |

- The real model is 15.2% faster with the new layers (2,148 -> 1,822 ms): the layer difference
  was real, not a simulator artefact. Peak memory 25,820 MiB per GPU (was 28,794).
- Before profiling, discovery gave 1,593.2 ms with the new kernels charged zero; with them
  timed, 1,672.6 ms. So on this configuration the new kernels are 79 ms of the step.
- Zhuocong's predictor gives 1,940.3 ms for this configuration (profile from this GPU, his
  Transformer Engine model): now 6.5% above our real run, where it was 9.7% below the old one.
  Not looked into.
- First real execution of: the Transformer Engine norm inside the model, the GDN forward
  backport with the real FLA convolution, and the profiler for the three new kernel kinds.
- Transformer Engine setup: `tests/docker/megatron/gpu01/setup_te.sh` (2.9.0 from PyPI, its
  extension compiled against the patched torch, cuDNN 9.10.2.21, ONNX packages for its import),
  installed in `gpu01:~/Phantora/env/te-deps` (1.7 GB), bound at `/qh-te`. The norm backward is
  profiled as forward plus backward minus forward, because Transformer Engine frees its backward
  state after one pass.

## `--lazy-nccl-init --ult-loop` on real GPUs, gpu01 (2026-12-07)

First real runs with the two flags (commit `55a2bfb`). Qwen3.5-0.8B, preset `0.8b` (24 layers),
MTP 1, flash attention, Transformer Engine cross-entropy, context 8,192, micro-batch 1,
8 microbatches per replica, 4 iterations, gpu01 (2 RTX PRO 6000 Blackwell Max-Q). Step = mean of
iterations 2 to 4, slower rank, **before the optimizer step** (so not comparable with the table
above). Base database `20261207-005346-telay-24-tp2-d1e6a6e6/db` plus each run's profile stage.
The 109 A100 key discoveries ran on the same machine's CPUs at the same time.

| TP x DP x PP | Real ms | Phantora ms | Phantora vs real | Zero-charged keys | Peak MiB per GPU | Run |
|---|---:|---:|---:|---:|---:|---|
| 2 x 1 x 1 | 1,805.527 | 1,676.160 | -7.2% | 26 | 23,622 | `20261207-011511-smoke-ult-tp2-55a2bfb9` |
| 1 x 2 x 1 | 3,079.967 | 2,794.597 | -9.3% | 24 | 43,858 | `20261207-011740-smoke-ult-tp1dp2-55a2bfb9` |
| 1 x 1 x 2 | 2,210.051 | 2,072.795 | -6.2% | 24 | 29,118 / 29,510 | `20261207-012130-smoke-ult-tp1pp2-55a2bfb9` |

All three exit 0 with finite losses. Lazy init changes scheduling only for unbatched P2P at
PP >= 3, which two GPUs cannot run; this shows only that the flag works on real NCCL.

## New layers with the new kernels timed on the A100 (2026-12-07, second pod session)

Runs `a100new-*` at commit `702b5ac` (`gpu01:~/Phantora/a100/replays-20261207-newdb`), flags
`--te-ce --lazy-nccl-init --ult-loop`, database `gpu01:~/Phantora/a100/db-a100-sxm4-80gb-20261207b`
(first database plus the second session's rows: Transformer Engine norm, FLA convolution, joint
`l2norm`, FP32 gradient accumulation, optimizer keys; `tests/docker/megatron/a100/README.md`).
Otherwise as under Conditions: Qwen3.5-0.8B, preset `0.8b` (24 layers), MTP 1, flash attention,
context 131,072, micro-batch 1, global batch 32, 4 iterations. Step = slowest rank, mean of
iterations 2 to 4, before the optimizer step, from the `Rank N Time` lines. No fused key is
missing in any run; 26 or 42 compute keys per run are charged zero (the `ConvDType` and `Dropout`
keys that time non-positive on the GPU). These replace the lower bounds of the section "Layers
aligned with ult-trainer", which stay above as recorded.

| Plan | P2P | Measured s | Lower bound before (inter-node free) | Inter-node free | 8 x 1.97 GB/s node link |
|---|---|---:|---:|---:|---:|
| GPU-IP nodes3 (4x8, 8x16, DP 2) | blocking | 37.22 | 30.26 | 31.73 (-14.7%) | 37.37 (+0.4%) |
| GPU-IP nodes4 (4x5, 4x8, 8x11, DP 2) | blocking | 30.68 | 24.77 | 25.86 (-15.7%) | 28.51 (-7.1%) |
| GPU-IP nodes5 (4x5, 8x12, 8x7, DP 2) | blocking | 27.96 | 19.37 | 20.15 (-27.9%) | 25.10 (-10.2%) |
| Sailor nodes3 (8x8, 8x9, 8x7, DP 1) | blocking (assumed) | 47.36 | 36.77 | 38.18 (-19.4%) | 42.40 (-10.5%) |
| Sailor nodes4 (8x12, 8x12, DP 2) | blocking (assumed) | 30.86 | 24.60 | 25.74 (-16.6%) | 27.93 (-9.5%) |
| GPU-IP nodes3 | overlap | 33.43 | 29.90 | 31.37 (-6.2%) | 31.73 (-5.1%) |
| GPU-IP nodes4 (8x12, 8x12, DP 2) | overlap | 27.66 | 24.47 | 25.62 (-7.4%) | 26.03 (-5.9%) |
| GPU-IP nodes5 | overlap | 24.08 | 19.20 | 19.97 (-17.1%) | 22.16 (-8.0%) |

Mean absolute error against the measurement:

| | Planner estimate | Inter-node free | 8 x 1.97 GB/s node link |
|---|---:|---:|---:|
| 5 blocking points | 9.4% | 18.9% | 7.5% |
| 3 overlap points | 4.4% | 10.2% | 6.3% |

- Timing the new kernels adds 0.8 to 1.5 s per step to the lower bounds. The aligned model is
  now below the measurement on 15 of the 16 values (nodes3 blocking with the node link is +0.4%).
- With the node link the error is 0 to 10.5% and has the same sign as the planners' (they are
  2 to 17% below). With inter-node transfers free it is 6 to 28% below, so the result depends
  on the inter-node model, which is still not settled (see Open).
- nodes5 is the furthest below in both modes, as expected from the lower bounds.
- Not established: whether the remaining gap is network, the unaligned items (attention
  backend, fused weight-gradient accumulation, eager helpers, NaN checks), or host-side time
  the simulator does not charge.

Estimate-only plans, same runs and conventions, 8 x 1.97 GB/s node link; percentage relative to
the planner's estimate (the earlier table below used the old layers and the harness loop):

| Plan | GPUs | Layout | DP | P2P | Planner estimate s | Phantora s |
|---|---:|---|---:|---|---:|---:|
| GPU-IP nodes2 | 16 | 4x5, 4x8, 8x11 | 1 | blocking | 54.63 | 55.17 (+1.0%) |
| GPU-IP nodes6 | 48 | 4x8, 8x16 | 4 | blocking | 17.90 | 19.48 (+8.8%) |
| GPU-IP nodes8 | 64 | 8x12, 8x12 | 4 | blocking | 15.09 | 14.71 (-2.5%) |
| GPU-IP nodes10 | 80 | 4x5, 8x12, 8x7 | 4 | blocking | 12.73 | 13.95 (+9.6%) |
| Sailor nodes2 | 16 | 8x12, 8x12 | 1 | blocking (assumed) | 56.05 | 54.37 (-3.0%) |
| GPU-IP nodes2 | 16 | 4x5, 4x8, 8x11 | 1 | overlap | 51.32 | 49.74 (-3.1%) |
| GPU-IP nodes6 | 48 | 4x8, 8x16 | 4 | overlap | 17.15 | 16.95 (-1.2%) |
| GPU-IP nodes8 | 64 | 8x12, 8x12 | 4 | overlap | not recorded here | 13.83 |

## Zero-charged compute keys are no-ops: closed (checked 2026-12-07)

The compute keys that time non-positive on the GPU and are charged zero are not missing time.
Checked on gpu01 from the key lists themselves:

| What was checked | Keys | `ConvDType` | `Dropout` | Keys that are not no-ops |
|---|---:|---:|---:|---:|
| Union of `replay/perfdb.missing/compute.csv` over all 24 `a100new-*` runs (`702b5ac`) | 42 | 41 | 1 | 0 |
| Keys wanted (`a100/keys-20261207/compute.csv`) but not stored by the second pod session (`a100/pod-runs/20261207-152855-a100-newlayers/db/compute.csv`) | 88 | 82 | 6 | 0 |

- Every `ConvDType` key casts to the dtype the tensor already has (`bf16` to `BFloat16`, or
  `f32` to `Float`), on weight shapes. PyTorch returns the same tensor: no kernel, no copy.
- Every `Dropout` key has probability 0 (in the replays: one key, `[131072, 1, 1024]` BF16).
  PyTorch returns the input unchanged.
- So the profiler has nothing to time and reads noise around zero. Charging zero is the correct
  value, and the step times in the section above are not low because of these keys.
- Per run: 42 keys in 15 runs (plans with a TP 4 stage) and 26 keys in 9 runs.
- Scope of the check: the key text (source dtype against target dtype, dropout probability),
  not a separate GPU measurement. It covers the second session's 88 keys and every key the 24
  `a100new-*` replays hit. The first session's non-positive keys ("the 22 known ones" under
  Conditions) were not re-read; the old-layer runs that used them are superseded.
- How to recheck after a new profile or a harness change: a zero-charged key matters only if it
  is a `ConvDType` whose two dtypes differ, a `Dropout` with probability above 0, or any other
  operation. Anything else in `perfdb.missing/compute.csv` is this same case.

## Node-link share per plan, from the placement (2026-12-07)

How many transfers share a node's link in each measured plan, and how the resulting rate per
transfer compares with his `inter_node.json` rate for that TP pair. From the plan files'
`node_ids` (the same placement `a100/plan_cluster.py` gives the simulator), the uneven-TP
communicator (each receiving rank gets one full tensor, so transfers per replica = TP of the
receiving stage) and the simulator's links (a node's outgoing and incoming links are separate,
15.75 GB/s each, shared max-min between active flows). The two replicas run in lockstep, so
where both use one node their transfers are counted together. **Counted from placement, not
read from run events** (gpu01 was not reachable); whether a node's forward and backward
transfers also overlap in time is not counted.

| Plan (both P2P modes unless noted) | Boundary | Direction | Transfers on the busiest link | Share GB/s | His rate GB/s | Share vs his |
|---|---|---|---:|---:|---:|---|
| GPU-IP nodes3 (stage 0 of both replicas on one node) | TP 4 / TP 8 | forward | 16 | 0.984 | 2.352 | 58% slower |
| | | backward | 8 | 1.969 | 2.624 | 25% slower |
| GPU-IP nodes4, blocking plan | TP 4 / TP 4 | both | same node, no link | 244.45 | n/a | n/a |
| | TP 4 / TP 8 | forward | 8 | 1.969 | 2.352 | 16% slower |
| | | backward | 4 | 3.937 | 2.624 | 50% faster |
| GPU-IP nodes5 (stage 0 of both replicas on one node) | TP 4 / TP 8 | forward | 16 | 0.984 | 2.352 | 58% slower |
| | | backward | 8 | 1.969 | 2.624 | 25% slower |
| | TP 8 / TP 8 | both | 8 | 1.969 | 1.969 | equal |
| Sailor nodes3 | TP 8 / TP 8 (two boundaries) | both | 8 | 1.969 | 1.969 | equal |
| Sailor nodes4 | TP 8 / TP 8 | both | 8 | 1.969 | 1.969 | equal |
| GPU-IP nodes4, overlap plan | TP 8 / TP 8 | both | 8 | 1.969 | 1.969 | equal |

Transfer time per microbatch at a boundary (forward plus backward, same tensor size; time is
size over rate), node link relative to his rates: nodes3 x 1.89, nodes4 blocking x 0.95, nodes5
x 1.39 (its two boundaries together), the three all-TP 8 plans x 1.00.

- So against his rates the node-link column is exact for Sailor nodes3, Sailor nodes4 and
  GPU-IP nodes4 overlap, slightly low for GPU-IP nodes4 blocking, and too high for GPU-IP
  nodes3 and nodes5.
- Rough size, **not a rerun**: scaling each run's link cost (node-link step minus inter-node-free
  step) by those factors gives about 34.7 s for nodes3 blocking (-6.7%, was +0.4%), 31.6 s for
  nodes3 overlap (-5.6%, was -5.1%), 28.7 s for nodes4 blocking (-6.6%, was -7.1%), 23.7 s for
  nodes5 blocking (-15.2%, was -10.2%) and 21.5 s for nodes5 overlap (-10.5%, was -8.0%).
  This assumes the link cost scales linearly with transfer time.
- His file has no rate for 16 transfers at once. The real rate there may be below his 2.352
  GB/s (his planner uses 2.352), so "too high" is against his table, not against the hardware.
- nodes5 is already the furthest below the measurement, and this correction moves it further
  down. Whatever is under-charged on nodes5 is not the network.

## Plans with an estimate only

Phantora with the 8 × 1.97 GB/s node link; percentage relative to the planner's estimate.

| Plan | GPUs | Layout | DP | P2P | Planner estimate s | Phantora s |
|---|---:|---|---:|---|---:|---:|
| GPU-IP nodes2 | 16 | 4×5, 4×8, 8×11 | 1 | blocking | 54.63 | 66.76 (+22.2%) |
| GPU-IP nodes6 | 48 | 4×8, 8×16 | 4 | blocking | 17.90 | 22.47 (+25.5%) |
| GPU-IP nodes8 | 64 | 8×12, 8×12 | 4 | blocking | 15.09 | 18.09 (+19.9%) |
| GPU-IP nodes10 | 80 | 4×5, 8×12, 8×7 | 4 | blocking | 12.73 | 16.19 (+27.1%) |
| Sailor nodes2 | 16 | 8×12, 8×12 | 1 | blocking (assumed) | 56.05 | 67.15 (+19.8%) |
| GPU-IP nodes2 | 16 | 4×5, 4×8, 8×11 | 1 | overlap | 51.32 | 67.01 (+30.6%) |
| GPU-IP nodes6 | 48 | 4×8, 8×16 | 4 | overlap | 17.15 | 21.14 (+23.2%) |

On the measured blocking plans the planners' estimates are 7 to 17% below the measurement, so a
Phantora value 20 to 27% above an estimate is not by itself evidence of the same error.

## Context 32,768, one node (no reference exists for A100)

Same model, 8 microbatches, PP 1 or 2, DP 1. A100: this database, one node, intra-node rate
244.45 GB/s. Blackwell: `a100/dryruns/20261205-211532-fullkeys2-gpu01-blackwell/db` with gpu01's
netconfig (271.9 Gbit/s). Step in seconds.

| TP | PP | GPUs | A100 | Blackwell |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 19.02 | 18.14 |
| 2 | 1 | 2 | 10.69 | 11.06 |
| 4 | 1 | 4 | 6.64 | 8.51 |
| 8 | 1 | 8 | 4.64 | 7.18 |
| 1 | 2 | 2 | 12.82 | 12.58 |
| 2 | 2 | 4 | 7.12 | 7.47 |
| 4 | 2 | 8 | 4.34 | 5.53 |

The two differ by 5% at TP 1; the gap at higher TP is the network rate, not the GPU.

## Failures (kept in the CSV)

- `a100net-n6/n8/n10` and the three `a100-k32-*-pp2` runs at `709082f`: the simulator aborted
  ("NCCL operation before registering its rank"). Fixed in `b82e2e2` (ranks identify themselves
  before their first NCCL call); the reruns complete.
- `a100net-n20/n30/n40` (160, 192, 256 ranks): PyTorch "Too many CUDA devices, DeviceIndex
  overflow". All ranks run in one process tree that reports as many GPUs as ranks; the limit is
  127. Not fixed.
  **Fixed 2026-12-09 in `558ffca`.** Cause: `gpu01/simulate.py` set `PHANTORA_NGPU` to the world
  size, so every rank process reported that many CUDA devices, and PyTorch keeps a device index
  in a signed 8-bit integer (assert at `c10/cuda/CUDAFunctions.cpp:112` in the old
  `worker.log`). Each rank process now sees one device and selects `cuda:0`; the simulator
  tells ranks apart by process (hostname, pid), not by device index. 127 itself was never
  measured: the largest run before the fix had 80 ranks, the smallest failure 160.
  Runs at `558ffca` (0.8B, MTP 1, context 131,072, lazy NCCL init, ult loop, TE cross-entropy,
  database `20261207b`, replay stage, rows `a100one-*`):

  | Run | Ranks | TP per stage / PP / DP | Cluster file | Step s | Ranks reporting | Wall |
  |---|---:|---|---|---:|---:|---|
  | `a100one-b-n10-pairs` | 80 | 4,8,8 / 3 / 4 | `a100-b-n10-pairs` | 13.915 | 80 | 8 min 9 s |
  | `a100one-b-n10-pairs-repeat` | 80 | 4,8,8 / 3 / 4 | `a100-b-n10-pairs` | 13.816 | 80 | 8 min 7 s |
  | `a100one-n20-4x5-8x12-8x7-dp8` | 160 | 4,8,8 / 3 / 8 | `a100-n20` (3.36 GB/s) | 15.591 | 160 | 14 min 22 s |
  | `a100one-n30-4x8-8x16-dp16` | 192 | 4,8 / 2 / 16 | `a100-n30` (3.36 GB/s) | 9.718 | 192 | 15 min 33 s |
  | `a100one-n40-8x12-8x12-dp16` | 256 | 8,8 / 2 / 16 | `a100-n40` (3.36 GB/s) | 7.271 | 256 | 20 min 51 s |

  The 80-rank rows repeat `a100new-b-n10-pairs` (`702b5acb`, 13.954 s), whose only code
  difference is this fix. The three values span 13.816 to 13.954 s (1.0%), and the two runs of
  the same commit differ by 0.7%, more than old against new (0.3%). So the fix shows no effect
  beyond run-to-run variation, and that variation is about 0.1 s at 80 ranks with 42 missing
  compute keys; its source was not investigated. The 256-rank run is close to the simulation
  timeout (`simulate.py --timeout-s`, 1,500 s).
- Plans with DP 3 (microbatches 11, 11, 10) were not run: the launcher takes equal splits only.
- `a100r-n8` and larger at `ba3fc46` exited on the build lock (started while `709082f` was
  building); not rerun, the networked runs replace them.

## Open

- What his inter-node rates measure (per transfer or per boundary), and with it the right
  inter-node model.
  **Answered 2026-12-07 (Danish): the rates are per transfer.** So "inter-node free" is not a
  candidate model, only a lower bound. Still open: the node link uses one rate (8 x 1.97 GB/s,
  his TP 8 -> TP 8 entry) for every boundary and shares it between the transfers active at
  once. That matches his file only for 8 transfers at a TP 8 -> TP 8 boundary. From the
  uneven-TP communicator (`tests/uneven_tp.py`: each receiving rank gets one full tensor) and
  his `inter_node.json`, per transfer and per replica:

  | Boundary | Transfers at once | His rate GB/s | Node-link share GB/s | Node link vs his |
  |---|---:|---:|---:|---|
  | TP 8 -> TP 8 | 8 | 1.969 | 1.969 | equal |
  | TP 4 -> TP 8 (forward) | 8 | 2.352 | 1.969 | 16% slower |
  | TP 8 -> TP 4 (backward) | 4 | 2.624 | 3.937 | 50% faster |
  | TP 4 -> TP 4 | 4 | 2.716 | 3.937 | 45% faster |

  Shares are halved when two replicas' transfers use the same node link at once. Not yet
  measured: how much step time each row is worth.
- Why the measured overlap gain (10 to 14%) exceeds all simulated transfer time on nodes3 and nodes4,
  and which runs of his produced the overlap measurements (section above).
- Non-attention compute (GDN layers, MLPs) is about 2.5 times his profile in the last stage of
  nodes3; attention matches (TP 8: 46 ms forward and 144 ms backward for the kernel, 64 and 168 ms
  for his whole layer). Explained 2026-12-06/07: the harness model was not his model; layers
  aligned in `d1e6a6e`. A100 timings of the new kernels are still missing.
- nodes5 is at or below the measurement even with the old layers; what is under-charged there.
- His predictor is 6.5% above our real gpu01 run with the new layers (1,940.3 vs 1,822.2 ms).
- Ordered next steps: `docs/harness_vs_ult_trainer_audit.md`, "Where this stands and what is next".
- With the shared-link network the four iterations differ (52.3 to 55.8 s for nodes3); with one
  host they repeat to the millisecond.
