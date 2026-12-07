# Running Phantora experiments on gpu01

Every gpu01 run starts from a pushed commit of this repository. A run records the
commit it used, so any result traces back to exact code, and code that is not
committed and pushed cannot be run by accident.

## The rule

1. Edit, commit and push on your own machine.
2. On gpu01: `git -C ~/Phantora/Phantora-Het pull`.
3. Run `run.sh`. It refuses if the clone has local changes or is not at its upstream commit.

Never edit files in `~/Phantora/Phantora-Het` or in `~/Phantora/builds` by hand.

## Layout on gpu01

| Path | What | Written by |
|---|---|---|
| `~/Phantora/Phantora-Het/` | clone of `daaanish/Phantora-Het`, branch `qwen-hybrid-layout` | `git pull` only |
| `~/Phantora/env/` | copies of the external dependencies (`causal-deps`, `upgraded-deps`, `cargo-home`) | `setup_env.sh`, once |
| `~/Phantora/builds/<commit>/` | `src/` (git archive of the commit), `dist/` (native simulator), `build.json`, logs | `build.sh`, once per commit |
| `~/Phantora/builds/torch-<pytorch commit>/` | torch built from the commit the `pytorch` submodule pins | `build.sh`, once per pin |
| `~/Phantora/runs/<date>-<name>-<commit8>/` | one directory per run | `run.sh` |
| `~/Phantora/Phantora/phantora-gpu01.sif` | base image: CUDA 12.8, Python 3.11, Megatron, Rust | unchanged |
| `~/Phantora/qh*/` | runs QH-02 to QH-07v, made before this workflow | kept as records; not used by it |

Builds and runs are never modified after they finish. `src/` and `dist/` are read-only.

## One-time setup

```bash
cd ~/Phantora
git clone -b qwen-hybrid-layout https://github.com/daaanish/Phantora-Het.git
Phantora-Het/tests/docker/megatron/gpu01/setup_env.sh
```

The clone does not need the `pytorch` submodule checked out; `build.sh` fetches only
what it needs. `setup_env.sh` copies the dependencies that used to live under `/tmp`
and never overwrites an existing copy.

## Running

```bash
cd ~/Phantora/Phantora-Het && git pull
tests/docker/megatron/gpu01/run.sh <name> --preset 0.8b --seq 8192 --base-db <db-dir>
```

- `<name>`: short label, e.g. `seq8192-layout`. The directory adds the date and commit.
- `--preset`: `0.8b` (24 layers) or the reduced-depth `0.8b-l4`, `0.8b-l8`, `0.8b-l12`,
  `0.8b-l16` (same shapes and 3 GDN : 1 attention pattern); `debug` and `9b` also exist.
- `--base-db`: the timing database to start from. It is copied into the run, never changed.
- `--stages`: any of `discovery,profile,replay,real` (default `discovery,profile,replay`).
- `--mtp N`: train N multi-token-prediction layers; applies to the simulated and the real
  stages alike. Default (since 2026-11-22; MTP is part of the target): the preset's own
  depth, 1 for `0.8b`, every reduced-depth `0.8b-l*` preset and `9b` as in the released
  checkpoints, 0 for `debug`. `--mtp 0` turns it off. Every run before 2026-11-22 except
  QH-07w used 0, so to reproduce those pass `--mtp 0`.
- `--phases`: after the chosen stages, run two extra passes with Megatron's phase timers
  (`test_megatron.py --phase_timings`, the same timers as vanilla's Llama/GPT phase study):
  `phases-sim` (a replay with the run's `db/`) and `phases-real` (a second real run). The
  timers synchronize CUDA at every start/stop and barrier at level 1, so they change overlap
  and step time; headline numbers always come from `replay` and `real`. Each pass writes
  `phases.json` (per rank and slowest-rank ms per step, iteration 0 excluded) and is copied
  into `summary.json`. Timers nest: `forward-backward` contains `forward-compute`,
  `backward-compute` and `all-grads-sync`; `optimizer-*` and `params-all-gather` follow it.
- Stage `trace-real`: a second real run with `torch.profiler` traces of iteration 2 (CUDA only) and
  iteration 3 (CPU+CUDA with shapes) per rank, in `trace-real/traces/` (QH-07r method; traced
  steps run slower). `attribute.py <run>/replay <run>/trace-real/traces out.csv` joins every real
  kernel to its outermost ATen op and compares per op group with the replay's charged time (needs
  `--sim-log debug`, the default, for `replay/events.jsonl.gz`).
- GPU clocks: the profile stage and every real stage log SM/memory clock, power, temperature,
  throttle reasons and utilization every 0.5 s to `clocks.csv`; `clocks.py clocks.csv` summarizes
  the busy samples.
- `--no-compile-cache`: since 2026-11-23 real runs (`real`, `phases-real`) keep Triton, Inductor
  and CUDA JIT caches in `~/Phantora/cache/real-compile/<torch build>/` across runs, so step 1
  no longer recompiles every kernel. Step time excludes iteration 0 either way. This flag gives
  the old fresh per-run cache. Each real stage records `compile_cache` (path and cold/warm, or
  `per-run`) and `wall_s` (whole stage) in its directory and in `summary.json`.
- `--pp N` (default 1) and `--stage-layers 1,3` (uneven split, one decoder-layer count per
  stage; default Megatron's even split).
- `--stage-tp 2,1,2` (added 2026-11-28, not yet run on gpu01): uneven TP, one TP size per
  pipeline stage, replacing `--tp`. Powers of two, each dividing the largest; GPUs =
  DP × sum of the entries. The 0.8B presets tie embeddings, which needs the first and last entry
  equal (smallest such uneven case: PP 3, `2,1,2`, 5 GPUs). Since 2026-12-05, when they differ
  the embeddings are untied, as ult-trainer's launcher does: the last stage gets its own
  248,320 × 1,024 output weight (about 254M parameters more), and `config.json` records
  `embeddings_untied_by_stage_tp`. Before that such layouts were rejected. Uneven layouts exceed
  gpu01's two GPUs, so only the simulated stages can run. Mechanism and limits: `docs/uneven_tp_ult_trainer.md`.
- `--overlap-p2p` (added 2026-11-29): overlap pipeline P2P with backward compute in the 1F1B
  schedule (Zhuocong's `overlap_p2p_comm`, `tests/p2p_overlap.py`). Needs `--pp` > 1. It also
  turns batched P2P off, so on the `--tp` path "on vs off" changes batching as well; on the
  `--stage-tp` path only overlap changes. Do not combine with `--phases` for timed runs.
  `config.json` records `overlap_p2p_comm` and `batch_p2p_comm`. See `docs/overlap_p2p.md`.
- `--lazy-nccl-init` (added 2026-12-06, `e4d00fb`; default off): initialise `torch.distributed`
  without `device_id`, as Megatron and Megatron-Bridge do. With `device_id` (the default here,
  inherited from upstream Phantora) PyTorch's NCCL backend is in eager-init mode and all of a
  rank's unbatched world-group send/receive share one communicator and one stream, so they run
  in posting order. Without it each pair of ranks has its own two-rank communicator and stream.
  It matters for unbatched pipeline P2P (`--stage-tp`, `--overlap-p2p`) at `--pp` >= 3, where a
  middle stage talks to two neighbours: eager init made overlap 4.9 s slower than blocking on
  the A100 nodes5 plan. PP 2 and batched P2P are unchanged. Use it for every comparison with
  Zhuocong's measurements or predictor. `config.json` records `lazy_nccl_init`. Applies to the
  real stage too (not yet run there). See `docs/overlap_p2p.md`,
  `results/qwen35_a100_plans/README.md`.
- Transformer Engine (needed since 2026-12-07 by the `profile` and every real stage): the
  hybrid model's norms are its RMSNorm kernel. One-time `setup_te.sh <torch-dir>` builds
  Transformer Engine 2.9.0 against the patched torch into `$PH_ENV/te-deps` (1.7 GB, with
  cuDNN 9.10.2.21); `run.sh` binds it at `/qh-te` and stops if it is missing. The simulated
  stages do not need it. `tests/qwen_hybrid_model.py load_te_rmsnorm` explains how it is kept
  from changing Megatron's other code paths.
- `--ult-loop` (added 2026-12-06, `26343a7`; default off): ult-trainer's training loop.
  Replicated Adam with an FP32 gradient all-reduce over DP (no distributed optimizer, no
  parameter all-gather), DP reduce overlapped with the last backward on the first pipeline stage
  only, one on-device batch reused with only the fields a stage needs, a barrier before each
  step, no GDN `out_norm` TP all-reduce. **The reported step time then stops before the
  optimizer step** (`Rank N Time`, `durations`; `Rank N TimeWithOptimizer` and
  `durations_with_optimizer` include it), so it is not comparable with runs without the flag.
  `config.json` records `ult_loop`. Works for the real stage too (not yet run there).
  `docs/harness_vs_ult_trainer_audit.md`.
- Loss implementation (added 2026-11-30; default unchanged: Megatron's unfused
  vocabulary-parallel cross-entropy, as in every earlier run):
  - `--te-ce`: Transformer Engine's fused cross-entropy, the loss ult-trainer trains with and
    Zhuocong's predictor profile times. Source vendored in `tests/third_party/te_cross_entropy`
    (2.9.0); real runs execute its Triton kernels, simulated runs charge one fused event per
    loss call and direction, profiled in the `profile` stage like the GDN kernels. About 60 ms
    per microbatch faster than unfused at 24 layers, TP 2, context 8,192.
  - `--fused-ce`: Megatron's own `native` fused cross-entropy. Real runs only gain about 5 ms
    per microbatch, and the simulation shows no change (it is `torch.compile`d code). Kept for
    reference; prefer `--te-ce` when comparing with the predictor.
  - The two are alternatives. `config.json` records `cross_entropy_loss_fusion`,
    `cross_entropy_fusion_impl` and `te_cross_entropy`. Results:
    `results/qwen35_fused_cross_entropy/README.md`.
- `--dp N` (default 1, as in every run before it was added): data-parallel replicas.
  GPUs = TP × PP × DP; gpu01's two GPUs allow a real run for TP 2, TP 1 PP 2 or TP 1 DP 2.
  Simulated stages accept any world size (all ranks on one simulated host at the measured
  loopback rate). `--ga` stays per replica, so the global batch is MB × GA × DP and each
  GPU does the same microbatches as at DP 1. The coverage plan expects each rank's own
  stage's events (pp_rank = rank // (TP × DP), Megatron's TP-DP-PP order); `metrics.py`
  waits for all ranks.
- Other options (`--mb`, `--ga`, `--tp`, `--iterations`, `--vram-mib`, `--sim-log`,
  `--expandable`) are listed at the top of `run.sh`. Defaults match the QH-07 sweeps:
  TP 2, micro-batch 1, accumulation 8, 4 iterations, 97,887 MiB simulated memory.

The first run of a new commit builds it first: about 2 minutes for the native
simulator, and about 5 minutes more if the `pytorch` pin changed. Later runs reuse it.

Run long jobs detached so they survive a dropped SSH session:

```bash
setsid nohup tests/docker/megatron/gpu01/run.sh <name> ... > ~/Phantora/runs/<name>.out 2>&1 < /dev/null &
```

`run.sh` prints the run directory first; `progress.log` inside it shows each stage.

### Stages

| Stage | Uses | Does |
|---|---|---|
| `discovery` | no GPU | simulates with `--base-db`; keys the DB lacks are charged 0 and listed in `discovery/perfdb.missing/` |
| `profile` | GPU 0 | times the missing keys (fused GDN keys with `gdn_profile.py`, `exp_out` separately, the rest with `bench.py`), copies the base DB to `db/` and appends every positive new timing |
| `replay` | no GPU | simulates again with `db/` (or `--base-db` if there was no profile stage); this is the Phantora step time |
| `real` | GPUs 0 and 1 | one real training run with the same configuration |
| `phases-sim`, `phases-real` | no GPU / GPUs 0 and 1 | extra replay and real passes with Megatron's phase timers (`--phases`); never the headline numbers |
| `trace-real` | GPUs 0 and 1 | extra real run with `torch.profiler` traces for `attribute.py` |

GPU stages wait until the GPUs are idle (no process, ≤16 MiB, 0% utilization),
checking once a minute for up to 8 hours.

### What a run leaves

```
commit.txt        the exact commit
config.json       every option, including the base DB path
build.json        build and torch provenance, test results of the build
progress.log      one line per stage with exit code and step time
discovery/        worker.log, status.json, runner.json, input-hashes.json, perfdb.missing/
profile/          keys/, measured*/, profile.log, bench*.log, gdn.log, merge.json
db/               base DB + newly profiled rows (feed it to later runs as --base-db)
replay/           as discovery, plus events.jsonl.gz (per-event charges) with --sim-log debug
real/             ranks/ (per-rank logs), trainer.log, mem.csv (device memory every 2 s)
summary.json      step times (mean of iterations 2..N, slower rank), validity, missing keys, % vs real
```

## Typical uses

Rerun a point after a simulator change, from that point's existing DB:

```bash
run.sh l4-24576 --preset 0.8b-l4 --seq 24576 --base-db ~/Phantora/qh07q-l4-sweep-3CPzh4/seq-24576/db
```

Check only that the current code reproduces a replay, with no profiling:

```bash
run.sh repro --preset 0.8b --seq 8192 --stages discovery,replay --base-db <db that already has every key>
```

A full point including the real run:

```bash
run.sh seq4096 --preset 0.8b --seq 4096 --base-db <db> --stages discovery,profile,replay,real
```

## Recording results

Copy the numbers you keep into `results/<study>/` with the run directory path
(`gpu01:/home/dathar/Phantora/runs/...`) and the commit, and add a row to
`QWEN_HYBRID_TRACKER.md`. Follow the rules in the tracker: never overwrite a number,
add a column or row when the method changes.

## Things to know

- **Torch version string.** The built torch reports `torch.version.git_version`
  `bbb19f8c…` (the base revision the code checks for provenance in `gdn_common.py`,
  `qwen_hybrid_runtime_check.py` and `gdn.rs`), not the fork commit. The fork commit
  (`daaanish/pytorch`, adds strides to the tracer) is in `builds/torch-*/torch.json`
  under `source_commit`, with the files taken from it. The QH-07u runs used a torch
  built the same way.
- **Torch builds are incremental.** `build.sh` copies the compiled PyTorch tree from
  the base image, replaces only the files that differ from the pinned commit, and stops
  if that would recompile CUDA code or touch more than 20 files. A larger PyTorch
  change needs a new base image.
- **One code path for all stages.** Simulation, profiling and real runs all use the
  build's torch and the commit's `tests/`. The tracer change only acts when Phantora
  enables the tracer, so it does not affect profiling or real runs.
- **Disk.** A native build is about 15 MB; a torch build about 1.5 GB; a 24-layer
  replay with `--sim-log debug` about 30 MB (the raw simulator log is aggregated, then
  deleted). Delete old builds with `chmod -R u+w <dir> && rm -rf <dir>`; runs keep their
  own `build.json`, so a deleted build can be rebuilt from the commit.
- **`--allow-unpushed`** lets you run a commit that is not on the upstream branch. Use
  it only for throwaway checks; the result is not reproducible from GitHub.

## Files here

| File | Role |
|---|---|
| `paths.sh` | every location above, in one place |
| `setup_env.sh` | one-time dependency copies |
| `build.sh` | builds a commit (native simulator + pinned torch) |
| `run.sh` | runs one configuration through the chosen stages |
| `simulate.py` | one GPU-free simulation (discovery or replay) |
| `profile_inside.sh`, `profile_keys.py` | profiling inside the container |
| `real_inside.sh` | real run inside the container |
| `merge.py` | appends new positive timings to the run's DB |
| `metrics.py` | step time from `HYBRID_METRICS` lines |
| `attribute.py` | per-op real vs charged time from a trace-real trace and a debug replay |
| `clocks.py` | summary of a `clocks.csv` GPU clock/power log |
| `phases.py` | phase timers from `HYBRID_PHASES` lines (phase passes) |
| `events_agg.py` | debug simulator log to per-event table |
| `../../../tools/p2p_timeline.py` | per-rank compute busy / idle gaps / pipeline P2P flows from a debug replay's `events.jsonl.gz`: `p2p_timeline.py <run>/replay --ranks 0,8,24 --list` |
| `verify_torch.py` | checks the container uses the build's torch |
| `reprofile_sessions.sh`, `reprofile_compare.py` | re-time every key earlier profile sessions measured, with an old and the current `bench.py`, and flag sessions with short captures (A15) |
| `netconfig.toml` | gpu01 network calibration (271.916 Gbit/s loopback) |
