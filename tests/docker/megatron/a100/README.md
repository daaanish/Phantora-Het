# Profiling a perf database on a rented A100 (started 2026-12-05)

Goal: a Phantora timing database for the NVIDIA A100 80 GB, the GPU Zhuocong's largest plans
target (Qwen3.5-0.8B, context 131,072, 16 to 256 GPUs), from one rented GPU and as little paid
time as possible.

Status (2026-12-07): two pod sessions done; current database `db-a100-sxm4-80gb-20261207b` (see "Second session: the pod run"). The original status line read: steps 1 to 4 are done and the pod script passes a dry run on gpu01.
Details of the first session under "State" at the end.

## Second session: what changed on 2026-12-07 (read before profiling again)

The first database (`db-a100-sxm4-80gb-20261207`) was profiled for the old harness model. Since
commit `d1e6a6e` the model follows ult-trainer's layers (Transformer Engine norms, Megatron 0.19
GDN forward) and the comparison runs use `--te-ce --lazy-nccl-init --ult-loop`. Those runs ask
for keys the database does not have: per plan 12 to 18 fused keys (`te_rmsnorm`,
`fla_causal_conv1d`, joint `l2norm`) and 84 to 140 compute keys (FP32 gradient accumulation and
changed shapes). Until they are profiled, A100 replays are lower bounds
(`results/qwen35_a100_plans/README.md`).

For the second session, in this order:

1. Discovery for every plan with the three flags against the existing A100 database (step 1
   below, `--base-db` the A100 database rather than an empty one), then `union_keys.py`: only the
   keys still missing are profiled. The 16 `a100lay-*` runs already list them for the eight
   measured plans (`replay/perfdb.missing/`); the estimate-only plans still need discovery.
2. `gpu01/setup_te.sh <torch-dir>` once per environment. `make_bundle.sh` now copies
   `$PH_ENV/te-deps` into the bundle and `profile_on_pod.sh` links it to `/qh-te`. The extension
   in `te-deps` was compiled against the gpu01 torch build; the sm_80 build has the same source
   and headers, but this pairing has not been run yet.
3. Dry run of the whole key list on gpu01 with the stock CUDA image before renting anything.
4. On the pod: profile into a new database, then merge its rows with the first database on gpu01.

Not yet exercised: the bundle with `te-deps`, and Transformer Engine on an A100.

### Second session: state on 2026-12-07 (steps 1 to 3 done, nothing rented yet)

All at commit `55a2bfb`; Qwen3.5-0.8B, preset `0.8b` (24 layers), MTP 1, flash attention,
micro-batch 1, `--te-ce --lazy-nccl-init --ult-loop`.

| Item | State |
|---|---|
| Discovery | 109 of 109 runs exit 0 (`gpu01:~/Phantora/runs/*-a100k2-*-55a2bfb9`, driver and logs `~/Phantora/a100/keygrid-20261207/`), base database `db-a100-sxm4-80gb-20261207`. Grid `key_grid_20261207.txt`: 93 runs from `key_grid.py --loss te --prefix a100k2 --extra "--lazy-nccl-init --ult-loop"` (contexts 2,048 to 131,072 x TP 1, 2, 4, 8 at PP 1 DP 1 and PP 2 DP 2; optimizer splits; plan stages) and the 16 plan points at context 131,072 with their own DP and P2P mode (`a100k2-pt-*`: 8 measured, 8 estimate-only). Unfused-loss runs are not in this grid |
| Key union | `~/Phantora/a100/keys-20261207`: 1,088 compute (`QwenOp` 294, three optimizer kinds 202 each, `ConvDType` 113, `Add_` 38, `ZerosLike` 31, `Dropout` 6), 1 memcpy, 167 fused (`te_rmsnorm` 104, `fla_causal_conv1d` 48, `l2norm` 12, `te_cross_entropy` 3). These are only the keys the first database lacks, so keys that failed or timed non-positive there are in the list again |
| Bundle | `~/Phantora/a100/bundle-55a2bfb-20261207` (5.3 GB, with `te-deps`; torch `…-sm80_120`; 8 system libraries in `syslibs/`) |
| Dry run, gpu01 GPU 1 (Blackwell), stock `nvidia/cuda:12.8.0-devel-ubuntu22.04`, `QH_CUDA_ARCH=sm_120` | `~/Phantora/a100/dryruns/20261207-021101-fullkeys3-gpu01-blackwell`, 806 s, exit 11 (failed keys, as expected): 1,000 of 1,088 compute stored (82 `ConvDType` and 6 `Dropout` timed non-positive, none out of memory), 1 of 1 memcpy, 164 of 167 fused. The 3 failures are the `te_cross_entropy` backward keys that also failed on the A100 (context 65,536 with shard 248,320; 131,072 with 248,320 and 124,160). Checked per run: every compute key of all 109 runs is stored or non-positive; fused keys are all stored except those 3, which 7 runs need (contexts 65,536 TP 1 and 131,072 TP 1 or 2). First execution of `te-deps` with the sm80_120 torch and of Transformer Engine in the stock image: works. 85 fused keys warn "profiler captured 18 or 19 of 20 iterations" and were stored |
| Still untested | Transformer Engine and the FLA convolution on an sm_80 GPU |

### Second session: the pod run (2026-12-07)

| Item | State |
|---|---|
| Pod | RunPod NVIDIA A100-SXM4-80GB (81,920 MiB, driver 595.112.07), Ubuntu 22.04.5, CUDA toolkit at `/usr/local/cuda`, 30 GB root disk, no `/workspace` volume, no `rsync` (tar over SSH both ways) |
| Transfer | gpu01's public key appended on the pod; tar pipe gpu01 -> pod, 58,275 files (count compared; no checksum, at Danish's request) |
| Profile | `gpu01:~/Phantora/a100/pod-runs/20261207-152855-a100-newlayers` (pod clock 15:28:55 to 15:40:06, 671 s, exit 11): 1,000 of 1,088 compute stored (82 `ConvDType`, 6 `Dropout` non-positive; none out of memory), 1 of 1 memcpy, 164 of 167 fused. Failed: the same 3 `te_cross_entropy` backward keys. No "no kernel image" error; 85 fused keys warn "captured 19 of 20 iterations" and were stored. Copy back: 113 files, count compared, plus `pod.out` |
| Database | `gpu01:~/Phantora/a100/db-a100-sxm4-80gb-20261207b` = first database + this run's rows: 4,474 compute, 84 memcpy, 353 fused; provenance records of old and new fused rows are identical. The first database is unchanged |
| Replays | 24 runs `a100new-*` (`~/Phantora/a100/replays-20261207-newdb`), all exit 0, no fused key missing. `results/qwen35_a100_plans/README.md` |
| Harness loop (no `--ult-loop`) | Checked with 25 discoveries (`a100k2h-*`, `keygrid-20261207-harnessloop{,2}`): the 9 grid configurations need no key beyond the list; plan points with DP > 1 need more (list in `~/Phantora/a100/keys-20261207b`, 16 plan points). Not profiled: Danish decided on 2026-12-07 that `--ult-loop` is always on |
| Not covered | micro-batch sizes other than 1; the unfused loss with the new layers; DP 3 plans and plans above 127 ranks (cannot be discovered; the 127-rank limit was lifted on 2026-12-09 in `558ffca`, their keys are still not profiled); the 3 `te_cross_entropy` keys (context 65,536 TP 1; 131,072 TP 1 and 2) |

Dry-run command (bundle bound at the pod path; move `runs/` out of the bundle afterwards):

```bash
cd ~/Phantora/a100 && apptainer exec --fakeroot --writable-tmpfs --nv -B $PWD/bundle-55a2bfb-20261207:/workspace/ph cuda-12.8.0-devel-ubuntu22.04.sif env QH_CUDA_ARCH=sm_120 PH_GPU_INDEX=1 bash /workspace/ph/src/tests/docker/megatron/a100/profile_on_pod.sh /workspace/ph fullkeys3-gpu01-blackwell
```

## How the work is split

Simulation never touches a real GPU, so only the `profile` stage needs the A100.

| Step | Where | GPU | What |
|---|---|---|---|
| 1. Discovery | gpu01 | none | `gpu01/run.sh --stages discovery` against an empty database lists every key a configuration needs |
| 2. Union | gpu01 | none | `union_keys.py` merges the lists |
| 3. Builds | gpu01 | none | torch and causal-conv1d compiled for sm_80 (A100) and sm_120 (gpu01) |
| 4. Bundle | gpu01 | none | `make_bundle.sh`: Python, builds, source, keys in one directory |
| 5. Profile | RunPod | one A100 | `profile_on_pod.sh` times the keys and writes the database |
| 6. Replay | gpu01 | none | `gpu01/run.sh --stages discovery,replay --base-db <A100 db>` |

The gpu01 image and build are reused for steps 1 and 6: the simulator and the tracer do not
depend on the GPU architecture. No new container image is built. (Rootless Podman on gpu01
cannot build the repository's `Dockerfile`: the account has no sub-UID range, so package
installs fail in `dpkg`. Tested 2026-12-05.)

## Step 1: which configurations

`key_grid.py <empty-db> --plans <gpu-ip/output_plan>` prints the discovery commands. All are
Qwen3.5-0.8B, preset `0.8b` (24 decoder layers, 18 GDN + 6 gated full attention), MTP 1,
micro-batch 1, flash attention.

- Part A, keys that depend on the context length: contexts 2,048, 8,192, 16,384, 32,768,
  65,536 and 131,072 × TP 1, 2, 4, 8 × loss (Transformer Engine fused, Megatron unfused), each
  at PP 1 DP 1 and at PP 2 DP 2. 96 runs.
- Part B, optimizer keys. The optimizer's keys (`ForeachAddCDiv_`, `ForeachAddCMul_`,
  `ForeachMulScalar_`, ...) name every parameter tensor of a pipeline stage, so they depend on
  which layers a stage holds and its TP, not on the context length. Run at context 2,048:
  even splits for PP 3, 4, 6, 8, 12 at each TP (20 runs), and every stage of Zhuocong's A100
  plans (13 runs from the 15 plans in `gpu-ip/output_plan` on 2026-12-05).

Limits of this list:

- A layer split that is not in the list can miss a few optimizer keys per new stage. Those
  are the only keys a new plan at a covered context length and TP should miss.
- Micro-batch 1 only. Other micro-batch sizes change most shapes and are not covered.
- The 0.8B presets tie embeddings and our uneven-TP port needs the first and last stage at the
  same TP. His plans often differ at the ends (e.g. TP 4, 8, 8). Each such plan is covered by
  two runs, one per end TP; the plan itself cannot be simulated until that restriction is
  lifted.
- `--vram-mib 4000000` in these runs only keeps simulated allocations from failing during key
  discovery. It says nothing about what fits on an 80 GB card.

Empty database: `gpu01:~/Phantora/a100/empty-db` (headers only).

### Plans whose first and last stage differ in TP (working since commit `bb85d0c`, 2026-12-05)

Most of Zhuocong's A100 plans are like this (e.g. TP 4,8,8). Two things from ult-trainer are
ported:

1. Untie the embeddings (`train_from_plan.py`, `untie_embeddings` ->
   `share_embeddings_and_output_weights=false`): `HybridConfig.tie_embeddings`. The last stage
   then has its own 248,320 x 1,024 output weight (about 254M parameters more).
2. Make the embedding group the rank's own single-rank group (Megatron-Bridge `initialize.py`,
   `_normalize_mpu_process_groups`): `initialize_uneven_model_parallel(tie_embeddings=False)`.

Without the second, the simulation hung before the first step (commit `ea54ed2`, reverted in
`118cc13`, reapplied in `5f2990a`). Cause: with MTP the last stage keeps a copy of the word
embedding, and Megatron all-reduces it with the first stage's at model setup on the embedding
group. With different end TPs the shards differ in size (simulator log: `NcclAllReduce` of
254,279,680 vs 127,139,840 elements at TP 1,2) and a first-stage rank belongs to several
lanes, so one rank's all-reduce never completes and its next `cudaStreamSynchronize` blocks.
Stacks and logs: `gpu01:~/Phantora/a100/hang-debug/`. Consequence, as in ult-trainer: the MTP
stage's embedding copy is not kept equal to the input embedding in these layouts.

Runs after the fix (commit `bb85d0c`): all 12 `a100k-planx-*` discoveries exit 0 (his 6
differing-end layouts at contexts 2,048 and 131,072). They add 18 optimizer keys to the union.
One of them with real timings: TP 4,8,8, layers 5/12/7, PP 3, DP 1, 20 GPUs, MTP 1, context
131,072, micro-batch 1, 8 microbatches per step, Transformer Engine loss, untied embeddings,
Blackwell database from the gpu01 dry run: Phantora step 19,111.575 ms
(`runs/20261205-222828-planx-4x5-8x12-8x7-k128-blackwell-bb85d0cb`; simulation only, no
real reference; his plan uses DP 4, this check used DP 1). The replay equals the discovery
step to the digit although 3 optimizer keys were added in between; not looked into.

## Step 3: builds for the A100

```bash
PH_TORCH_ARCH="8.0;12.0" tests/docker/megatron/gpu01/build.sh --torch-only   # prints the torch dir
tests/docker/megatron/a100/build_causal.sh <torch dir>
```

`build.sh --torch-only` copies the image's compiled PyTorch tree, reconfigures it for both
architectures and recompiles its 416 CUDA sources. Both architectures are built so the same
binaries can be checked on gpu01's Blackwell cards before any money is spent. The torch reports
the same base revision (`bbb19f8c`) as every other build; `torch.json` records the source
commit and the architectures.

## Step 5: on the pod

Pod requirements: one A100 80 GB (SXM to match Zhuocong's `NVIDIA-A100-SXM4-80GB` profiles; the
database records the exact name `nvidia-smi` reports), Ubuntu 22.04 with the CUDA 12.8 toolkit
at `/usr/local/cuda` (the gpu01 image is `nvidia/cuda:12.8.0-devel-ubuntu22.04`), a driver that
supports CUDA 12.8, root, about 15 GB of disk.

```bash
# from gpu01, once the pod is up (no registry, nothing published):
rsync -a -e "ssh -p <port>" <bundle>/ root@<pod-ip>:/workspace/ph/
# on the pod:
bash /workspace/ph/src/tests/docker/megatron/a100/profile_on_pod.sh /workspace/ph <name>
# back on gpu01, before stopping the pod:
rsync -a -e "ssh -p <port>" root@<pod-ip>:/workspace/ph/runs/ ~/Phantora/a100/pod-runs/
```

`profile_on_pod.sh` checks that there is exactly one idle GPU of the expected architecture,
links the bundle to the paths the in-container scripts use, starts a new database with the
GPU's name in its manifest, runs `gpu01/profile_inside.sh` (the same profiling code as every
gpu01 run) and `gpu01/merge.py`. Keys that fail or time non-positive are not added; they are
counted in `profile/merge.json`. A key whose tensors do not fit in 80 GB fails that way.

Non-positive keys are expected and are not a gap. All 88 of the second session (82 `ConvDType`,
6 `Dropout`) are no-ops: casts to the dtype the tensor already has, and dropout with
probability 0. Replays charge them zero, which is correct. Check and recheck rule:
`results/qwen35_a100_plans/README.md`, "Zero-charged compute keys are no-ops".

## Recording results

A100 numbers go next to the gpu01 ones as new rows or columns, never in place of them, with
the GPU named in every row and the pod run directory and commit recorded.

## State

| Item | State on 2026-12-05 |
|---|---|
| TP 4 and TP 8 for 0.8B (Megatron KV replication + gate backport) | simulate on gpu01; no real-GPU run exists for TP above 2. `results/qwen35_tp4_tp8/README.md` |
| Key discovery | done: 129 of 129 runs exit 0 at commit `a16281a` (`gpu01:~/Phantora/runs/*-a100k-*`, driver and logs in `~/Phantora/a100/keygrid-20261205/`) |
| Key union | `gpu01:~/Phantora/a100/keys-20261205b/`: 3,546 compute, 83 memcpy, 192 fused GDN keys from 141 runs (`union.json` lists every run). `keys-20261205/` is the first union (129 runs, 3,528 compute), the one the full dry runs used |
| Torch for sm_80 + sm_120 | built: `gpu01:~/Phantora/builds/torch-4b9e62de...-sm80_120` (16 minutes). `libtorch_cuda.so` holds 397 sm_80 and 410 sm_120 kernel images (and 4 sm_100) |
| causal-conv1d for it | built: `causal-deps/` in that directory |
| `profile_on_pod.sh` | dry-run on gpu01 inside the stock `nvidia/cuda:12.8.0-devel-ubuntu22.04` image as (mapped) root, GPU 1, `QH_CUDA_ARCH=sm_120`: 236 compute, 18 memcpy, 8 fused GDN keys in 148 s (`~/Phantora/a100/dryrun-gpu01-20261205-203947-dryrun-gpu01`); its database replays with the usual 14 zero keys (`runs/20261205-204225-a100dry-replay-k2-tp2-te-a16281a8`, 489.366 ms: 24 layers, MTP 1, context 2,048, TP 2, Blackwell timings). |
| Full key list, dry run on gpu01 (Blackwell, GPU 1, stock CUDA image) | first try `20261205-205939-fullkeys-gpu01-blackwell`, 680 s: fused GDN stored nothing (3 `te_cross_entropy` keys out of memory, then 61 keys refused with 2 of 20 iterations captured). With `QH_GDN_CHUNK=8` (commit `4d075b9`), `20261205-211532-fullkeys2-gpu01-blackwell`, 932 s: 3,461 of 3,511 compute keys stored (44 `ConvDType` and 6 `Dropout` time zero; 11 more dropped out of memory, 60 to 121 GiB), 83 of 83 memcpy, 189 of 192 fused GDN (the 3 `te_cross_entropy` keys at contexts 65,536 and 131,072 with TP 1 or 2 do not fit in 96 GB). Both in `gpu01:~/Phantora/a100/dryruns/`; the second is also a Blackwell database for these configurations |
| Bundle to copy to the pod | `gpu01:~/Phantora/a100/bundle-bb85d0c-20261205` (commit `bb85d0c`, key union `keys-20261205b`). The 18 keys added since the full dry run are optimizer keys of the same kinds and were not dry-run separately |
| Anything on an A100 | profiled 2026-12-06 (pod clock 2026-12-07 00:19 to 00:36 UTC, 1,059 s) on one RunPod NVIDIA A100-SXM4-80GB (81,920 MiB, driver 595.112.07, stock `nvidia/cuda:12.8.0-devel-ubuntu22.04`), bundle `bb85d0c`, key union `keys-20261205b`. Run `gpu01:~/Phantora/a100/pod-runs/20261207-001900-a100-full` (copy checked against the pod by sha256 of all 123 files; `pod.json` has the GPU and bundle details). Database `db/`: 3,473 compute rows, 83 of 83 memcpy rows, 189 of 192 fused GDN rows. Not stored: 50 compute keys timed non-positive (44 `ConvDType`, 6 `Dropout`, the same kinds as on gpu01); 15 compute keys (`ConvDType`, `Mul_`, `QwenOp`) and 6 exp_out `QwenOp` keys out of memory (allocations of 30 to 121 GiB); 3 fused `te_cross_entropy` backward keys (context 65,536 with vocabulary shard 248,320; context 131,072 with 248,320 and 124,160; `profile/gdn-chunks/failed.csv`). Profile exit code 11, as expected with failed keys. No "no kernel image" error in any log. One more compute key in that run, a `ForeachMulScalar_` optimizer key (needed by `opt-tp4-pp4` and the plans 4x6-4x9-4x9 and 4x6-4x9-8x9), was dropped with "profiler captured 0 complete iterations of 5"; it was profiled again alone on the same pod and stored (432,698 ns) in a second run, `pod-runs/20261207-005644-a100-retry-foreach` (database with that one row; not yet merged with the first into one database). Checked against the 141 discovery runs' key lists: with both runs, every compute key of every Transformer Engine-loss run and every optimizer run is stored or timed non-positive; the 22 out-of-memory compute keys are needed only by unfused-loss runs (context 32,768 TP 1; 65,536 TP 1 and 2; 131,072 TP 1, 2, 4, 8). The 3 failed fused `te_cross_entropy` keys failed again when run one per call, so they do not fit in 80 GB with this profiler; they are the Transformer Engine loss backward at context 65,536 TP 1 and 131,072 TP 1 and TP 2 (fused GDN key coverage per run was not cross-checked, the two key files use different formats). No replay from this database has been run yet |
| Network model for A100 nodes | RunPod A100 numbers provided by Zhuocong (passed on by Danish, 2026-12-06): inter-node 3.36 GB/s with 7 ms latency, intra-node 244.45 GB/s with 0 ms latency (the latencies were given as "0 and 7 ms" and assigned intra/inter by Claude; how Zhuocong measured them is not recorded here). Not yet in a `netconfig.toml`: replay still uses gpu01's. Units, read from the simulator source on 2026-12-06: `loopback_speed`, `host_bw` and `rack_uplink_port_bw` are all Gbit/s, 10^9 bits per second (`deserialize_bandwidth` in `phantora/netsim/src/simulator.rs` and `config.rs` call `.gbps()`; `bandwidth.rs` has `Gbps = 1_000_000_000`). `loopback_speed` is the rate of every flow between ranks on the same host (empty route), not shared between flows; `host_bw` is the host-to-ToR link and `rack_uplink_port_bw` each ToR-to-spine link. So intra-node maps to `loopback_speed` and inter-node to `host_bw`. Conversion: Zhuocong's predictor (`ult-trainer/dp_1f1b_sailor.py`) takes bandwidth in GB/s and divides payloads by 1024^3 in its main path (by 1e9 in one older function), so GB is most likely GiB: inter-node 28.86 Gbit/s, intra-node 2,099.81 Gbit/s. If GB is 10^9 bytes: 26.88 and 1,955.60 Gbit/s. Which one he means is not confirmed with him. Latency: Phantora's network model has no link latency. `Link` in `phantora/netsim/src/cluster.rs` holds only a bandwidth (`latency` and `drop_rate` are commented out) and a flow's time is bytes over its max-min fair rate. The 7 ms inter-node latency therefore cannot be given to the simulator; Zhuocong's predictor adds it per transfer (`latency + size / bandwidth`), so a comparison with his numbers on multi-node plans differs by that term unless it is added outside the simulator or the model is extended |

Open points:

- The torch build reports `sm_120` from `torch.cuda.get_arch_list()` although it was compiled
  for both architectures (cause not found). torch will warn on an A100 that the GPU is
  unsupported; the kernel images are there. `verify_torch.py` uses the counted images
  (`QH_KERNEL_ARCHS`).
- 13 sm_120 images have no sm_80 counterpart and 4 are sm_100. Which sources they come from
  is not established (NCCL's device code is a guess). If an operation has no sm_80 image, it
  fails on the pod with "no kernel image is available"; the profile log would show it.
- The dry-run warns "profiler captured N of 20 iterations" for some fused GDN keys (the A15
  short-capture case); not looked into for this run.
