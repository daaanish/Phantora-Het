# Profiling a perf database on a rented A100 (started 2026-12-05)

Goal: a Phantora timing database for the NVIDIA A100 80 GB, the GPU Zhuocong's largest plans
target (Qwen3.5-0.8B, context 131,072, 16 to 256 GPUs), from one rented GPU and as little paid
time as possible.

Status (2026-12-05): steps 1 to 4 are done and the pod script passes a dry run on gpu01.
Nothing has run on an A100 yet. Details under "State" at the end.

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
| Anything on an A100 | not run. The sm_80 kernel images cannot be executed on gpu01 |
| Network model for A100 nodes | not decided; replay still uses gpu01's `netconfig.toml` |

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
