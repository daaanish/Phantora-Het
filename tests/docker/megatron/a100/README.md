# Profiling a perf database on a rented A100 (started 2026-12-05)

Goal: a Phantora timing database for the NVIDIA A100 80 GB, the GPU Zhuocong's largest plans
target (Qwen3.5-0.8B, context 131,072, 16 to 256 GPUs), from one rented GPU and as little paid
time as possible.

Status (2026-12-05): scripts written; nothing here has run on an A100 yet. What has and has
not been run is listed under "State" at the end.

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
| TP 4 and TP 8 for 0.8B (Megatron KV replication + gate backport) | TP 4 simulates on gpu01 (run `20261205-195004-tp4chk-24-k8-te-01661224`); no real-GPU run exists for TP above 2 |
| `build.sh --torch-only` | first build started on gpu01 |
| `build_causal.sh`, `make_bundle.sh`, `union_keys.py`, `key_grid.py` | written, not run |
| `profile_on_pod.sh` | written, not run on any GPU |
| Network model for A100 nodes | not decided; replay still uses gpu01's `netconfig.toml` |
