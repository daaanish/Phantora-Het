# Uneven TP (per-stage tensor parallelism): what ult-trainer does and what a backport needs

Written 2026-11-28. Status: backport written and checked on CPU against Megatron Core 0.16.0
source (Part C). First Phantora replays on gpu01 are in `results/qwen35_uneven_tp/`; there is no
real-GPU run.
"Read" means read in source; "inferred" marks reasoning that no code or run confirms.

Phantora-Het today runs one TP size for every pipeline stage. Zhuocong Li's ult-trainer runs
a different TP size per pipeline stage. This file records how his version works (Part A), what
of it Phantora-Het lacks, and what porting it onto our Megatron Core 0.16.0 involves (Part B).

## Sources

| What | Where | Commit |
|---|---|---|
| ult-trainer | `Purdue-ISL/ult-trainer`, `main` | `9944a5a` (2026-11-27) |
| Megatron-Bridge fork (holds all uneven-TP code) | `Purdue-ISL/Megatron-Bridge`, submodule `Linus/Megatron-Bridge` | `d03fcfe1`, the commit ult-trainer `9944a5a` pins |
| Megatron-LM, vendored into the Bridge fork at `3rdparty/Megatron-LM` | upstream `NVIDIA/Megatron-LM` | `0823c731` (version 0.19.0), per `VENDORED_COMMIT` |
| Phantora-Het Megatron | PyPI wheel `megatron-core==0.16.0` | tag `core_v0.16.0` = `3bec9aa` |

The copy at `Phantora/Zhuocong/ult-trainer` has empty submodules. The code was read from the
populated clone at `/Users/dathar/Purdue/Research/ult-trainer`, after fetching `d03fcfe1` into
its `Linus/Megatron-Bridge`. `d03fcfe1` differs from the previously checked-out `d72ce35f` only
in `train_from_plan.py`, `config.py` and `train.py` (runtime checks and GPU telemetry), not in
the uneven-TP mechanism.

The other two submodules (`25SOSP--sailor`, `Linus/gpu-ip`) were not needed: the feature is
entirely inside Megatron-Bridge. The topology format is borrowed from Sailor.

All uneven-TP commits are by Zhuocong Li. The main one is `5d7da457` "Vendor Megatron-LM and
add heterogeneous stage TP" (2026-07-30).

## Part A: how ult-trainer does uneven TP

### A1. Interface

There is no CLI flag. The environment variable `MEGATRON_TOPOLOGY_CONFIG` points to a JSON file:

```
topology[pipeline_stage][data_replica][tensor_rank] = global_rank
```

Example, 3 stages with TP 1, 2, 1 and DP 2 (8 ranks):

```json
[[[0],[1]], [[2,3],[4,5]], [[6],[7]]]
```

World size is `DP * sum(tp_i)`, not `TP * DP * PP`.

Users do not write this file. `examples/train_from_plan.py` compiles a planner JSON
(`stage_assignments[*].tp_degree / layers / node_ids / gpu_ids`, `pipeline_parallel.dp_degree`)
into it, numbers global ranks stage-major, then replica, then TP rank, builds the Megatron
layout string (`E|t*k|...|m L`), and launches one process per rank.

### A2. Process groups (Megatron side)

`3rdparty/Megatron-LM/megatron/core/parallel_state.py`, class `HeterogeneousRankGenerator`
(about 150 lines). It replaces `RankGenerator` inside `initialize_model_parallel` when the
environment variable is set. Groups for the example above:

| Group | Rule | Example |
|---|---|---|
| TP | each `[stage][replica]` list | `[0] [1] [2,3] [4,5] [6] [7]` |
| DP | per stage, per TP index, across replicas | `[0,1] [2,4] [3,5] [6,7]` |
| PP ("lanes") | per replica, `max_tp` lanes; lane `l` takes `ranks[l // (max_tp/tp_i)]` from each stage | replica 0: `[0,2,6] [0,3,6]`; replica 1: `[1,4,7] [1,5,7]` |
| TP-PP (model parallel) | all ranks of one replica | `[0,2,3,6] [1,4,5,7]` |
| TP-DP | all ranks of one stage | `[0,1] [2,3,4,5] [6,7]` |
| CP, EP | single-rank groups | |

Consequences:

- DP size is the same in every stage. Only TP varies.
- A rank in a low-TP stage belongs to several PP groups, so its PP group is a list.
- The stage index and the per-stage TP size are stored in module globals
  (`_MPU_PIPELINE_MODEL_PARALLEL_RANK`, new `_TP_SIZE_THIS_STAGE`), and
  `get_tensor_model_parallel_world_size()` returns the per-stage value.
- The world-size divisibility check (`world % (TP*PP*CP) == 0`) is skipped.

No weight-partitioning code changed. `ColumnParallelLinear`, `RowParallelLinear` and attention
size their shards from their TP group, so each stage builds shards for its own TP size
automatically.

The complete diff of the vendored tree against upstream `0823c731` is six files:

| File | Change | Needed for uneven TP? |
|---|---|---|
| `core/parallel_state.py` | `HeterogeneousRankGenerator`, env-var switch, `_TP_SIZE_THIS_STAGE` | yes, the core |
| `core/utils.py`, `core/pipeline_parallel/utils.py` | `get_pg_size/rank`, `is_pp_first/last_stage` accept a list of PP groups | yes (list PP group) |
| `core/pipeline_parallel/schedules.py` | overlapped P2P for the non-interleaved (1F1B) schedule | no, a separate optimisation (ported 2026-11-29, see `docs/overlap_p2p.md`) |
| `training/training.py`, `training/models/dist_utils.py` | DDP init CUDA-stream fix | no |

### A3. Pipeline boundary between stages of different TP (Bridge side)

`src/megatron/bridge/training/heterogeneous_parallel.py` (726 lines):
`HeterogeneousParallelTopology` (pure rank arithmetic) and
`HeterogeneousP2PCommunicator(P2PCommunicator)`, which overrides `_communicate`.

Every boundary transfer is a full, unsharded activation (or gradient). Nothing is gathered or
scattered. With sequence parallelism off, the tensor between stages is already identical on
every TP rank of a stage (inferred; the code relies on it without comment), so:

| Boundary | Rule |
|---|---|
| TP grows by `k = target/source` | source rank `t` sends a full copy to target ranks `t*k .. (t+1)*k - 1` |
| TP shrinks by `k = source/target` | only source ranks with `t % k == 0` send, each to target rank `t // k`; the others send nothing |
| Backward gradients | same rule, opposite direction |

Each receiver has exactly one sender. Transfers are `dist.isend` / `dist.irecv` on the default
(world) group addressed by global rank, not on the PP group. Send/receive order follows stage
parity so all TP ranks of a stage make the same choice. His unit test asserts no `all_gather`.

### A4. Other Bridge changes

- `initialize.py`: reduces the PP group list to its first group for everything except boundary
  routing; de-duplicates embedding groups.
- `checkpointing.py`, `config.py`: RNG state indexed on a flattened model-parallel axis; per-layer
  checkpoint keys. His launcher sets checkpoint load/save to null, so this is probably
  unexercised (inferred).
- `train.py`, `eval.py`: construct the communicator through `create_p2p_communicator`.
- Launcher forces: sequence parallel off, CP 1, EP 1, no virtual pipeline,
  `deallocate_pipeline_outputs=false`, distributed optimizer off.

### A5. Limits of his implementation

- TP sizes are powers of two and each divides the largest TP.
- Same DP in every stage.
- No sequence parallel, context parallel, expert parallel, virtual pipeline, ring exchange or
  variable sequence lengths.
- Tied input/output embeddings require the first and last stage to have the same TP. His
  launcher unties them (`share_embeddings_and_output_weights=false`) whenever the embedding,
  MTP and output stages do not all share one TP.

### A6. What Phantora-Het has and lacks

| Piece | In Phantora-Het today |
|---|---|
| Per-stage layer counts (uneven PP), Megatron layout string | present (`tests/pipeline_split.py`, `--stage-layers`) |
| Topology description with one TP per stage | absent |
| Rank generator for per-stage TP groups and PP lanes | absent |
| Boundary communicator between different TP sizes | absent |
| World size `DP * sum(tp_i)` in config, launcher and reports | absent; `TP*DP*PP` is assumed in `qwen_hybrid_config.py`, `gpu01/run.sh`, `gpu01/simulate.py`, `real_inside.sh`, `hybrid_run.py`, `qwen_hybrid_report.py` |
| Per-stage shard-shape validation | absent; `validate_hybrid_structure` uses one TP |
| Simulator support for groups of any size and P2P between any two ranks | present in the native simulator (read); never exercised this way |

## Part B: backporting onto Megatron Core 0.16.0

Chosen route (user, 2026-11-28): port the rank generator and the boundary communicator into
`Phantora-Het/tests/` as runtime patches, like every other Megatron change in this fork.
Megatron stays the 0.16.0 wheel.

### B1. 0.16.0 versus 0.19.0, for the code this touches (read from tag `core_v0.16.0`)

| Item | 0.16.0 | Effect on the port |
|---|---|---|
| `P2PCommunicator` class with `_communicate` returning `(recv_prev, recv_next, requests)` | present, same signature | his subclass ports with small edits |
| `P2PCommunicator.is_pp_first_stage / total_stages / current_stage` properties | absent | not needed by the 0.16 schedule; our subclass defines its own |
| 1F1B schedule accepts `p2p_communicator=` and `pg_collection=` | present; reads `p2p_communicator.pp_group.size()/.rank()` | pass both explicitly; `pp_group` must be one group, not a list |
| `initialize_model_parallel` tolerates a rank in several PP groups (stores a list) | present | lanes can be created unchanged |
| `get_pg_size`, `get_pg_rank`, `is_pp_first_stage`, `is_pp_last_stage` accept a list | absent | after init, reduce the PP group to the first lane (what his Bridge `initialize.py` also does) |
| `get_tensor_model_parallel_world_size()` falls back to the TP group size | present | per-stage TP size comes out right without `_TP_SIZE_THIS_STAGE` |
| World-size divisibility checks in `initialize_model_parallel` | present, cannot be switched off | must be bypassed for the call (see B2) |
| `mtp_standalone` config field | present | our layout keeps MTP with the loss on the last stage, so it stays false |

Nothing the port needs is missing from 0.16.0.

### B2. What gets written

New `tests/uneven_tp.py`:

1. `Topology`: pure-Python port of `HeterogeneousParallelTopology` (validation, groups, lanes,
   routing). No torch import, so it is unit-testable anywhere and usable by the launcher.
2. `UnevenRankGenerator`: port of `HeterogeneousRankGenerator.get_ranks`.
3. `initialize_uneven_model_parallel`: calls the stock 0.16.0 `initialize_model_parallel` with
   `RankGenerator` swapped for ours and the world size seen by `parallel_state` reported as
   `PP * DP` (so the divisibility checks pass and DP is derived correctly), then reduces the PP
   group to the first lane and sets the stage index.
4. `UnevenP2PCommunicator`: port of `HeterogeneousP2PCommunicator._communicate` and routing.

Harness changes:

- `--stage-tp a,b,c` through `gpu01/run.sh`, `gpu01/simulate.py`, `real_inside.sh`,
  `test_megatron.py`. World size `DP * sum(tp_i)`. Rank numbering as in his launcher:
  stage-major, then replica, then TP rank.
- `HybridConfig` gains `stage_tensor_parallel_sizes`; divisibility checks run per stage.
- `validate_hybrid_structure` checks each stage against its own TP.
- The three `pp_rank = rank // (TP*DP)` sites use the topology instead.
- `test_megatron.py` passes `p2p_communicator` and `pg_collection` to the 1F1B schedule.

Not ported: `train_from_plan.py` (planner-to-launch compiler), checkpoint changes, the DDP
stream fix. The overlapped-P2P schedule edit was not part of this port; it was ported
separately on 2026-11-29 (`docs/overlap_p2p.md`).

### B3. Differences from his setup that the port has to face

| Topic | His runs | Our Qwen3.5-0.8B runs | Consequence |
|---|---|---|---|
| Embeddings | untied when stage TPs differ | tied (`tie_word_embeddings=True`) | first and last stage must share a TP, so the smallest uneven case is PP 3 (for example TP 2,1,2). PP 2 with different TPs needs untying, which adds a 248320 x 1024 output weight (about 254M parameters) and is a different model. Not done in the first version. |
| Distributed optimizer | off | on, with overlapped grad reduce and param gather | untested combination. DP groups stay uniform per stage, so it should work (inferred). At DP 1 it is a no-op. |
| MTP | supported, including standalone MTP stage | 1 MTP layer on the last stage with the loss | no boundary-shape change needed |
| GDN `out_norm` gradient all-reduce (`finalize_hybrid_grads`) | not present | uses the TP group | per-stage TP group is already the right group |
| Simulator | real GPUs | Phantora, payload-free NCCL | boundary uses send/recv only (supported). Sender and receiver sizes match, so P2P cost is exact. No control flow depends on received values (read). |
| Megatron | 0.19.0 vendored | 0.16.0 wheel | see B1 |
| P2P on the uniform path | n/a | Megatron default: batched ops on the PP group, then `torch.cuda.synchronize()` (`batch_p2p_comm`, `batch_p2p_sync`) | the uneven path posts unbatched `isend`/`irecv` on the world group with no synchronize, as his does. `--stage-tp 2,2` is therefore not expected to time identically to `--tp 2`; the difference has to be measured, not assumed zero. |
| Real hardware | multi-node A100 | gpu01 has 2 GPUs | the smallest tied-embedding uneven layout (TP 2,1,2) needs 5 GPUs. On gpu01 uneven TP can only be simulated; there is no real reference there. |

### B4. Not verifiable from source

- Whether P2P on the default (world) NCCL group behaves in Phantora as it does on the PP group.
  Existing runs only send on PP groups.
- Whether duplicate embedding groups (one per lane) cost anything in the simulator.
- Distributed optimizer with per-stage DP groups at DP > 1.
- Transformer Engine paths. We use `transformer_impl="local"`, so they are not on our path.

These are what the first gpu01 runs must show.

## Part C: what was built and checked (2026-11-28)

Files: `tests/uneven_tp.py` (topology, rank generator, initializer, boundary communicator),
`tests/test_uneven_tp.py`, `tests/uneven_tp_cpu_check.py`; `--stage-tp` in `gpu01/run.sh`,
`gpu01/simulate.py`, `gpu01/real_inside.sh`; `--stage_tensor_parallel_sizes` in
`tests/test_megatron.py`; `stage_tensor_parallel_sizes` in `HybridConfig`; per-stage TP in
`validate_hybrid_structure`. `tests/docker/megatron/hybrid_run.py` (Docker runner, debug/9B)
was not changed and stays uniform-TP only.

Checked:

1. `python3 -m unittest test_uneven_tp test_pipeline_split test_qwen_hybrid_config` in `tests/`:
   28 tests pass (rank arithmetic and config only, no torch).
2. `tests/uneven_tp_cpu_check.py` on macOS, torch 2.15.0 CPU, gloo backend, Megatron source at
   tag `core_v0.16.0` (`3bec9aa`), one process per rank. It runs the stock
   `initialize_model_parallel` through our initializer and Megatron's own
   `forward_backward_pipelining_without_interleaving` through our communicator, on a
   one-parameter-per-stage model, and compares every rank's groups, received activations and
   accumulated gradient with the expected values.

| Stage TP | DP | Ranks | Microbatches | Result |
|---|---:|---:|---:|---|
| 2,1,2 | 1 | 5 | 4 | pass |
| 2,1,2 | 2 | 10 | 1 | pass |
| 1,2,1 | 2 | 8 | 4 | pass |
| 4,1,4 | 1 | 9 | 5 | pass |
| 1,4,2,1 | 1 | 8 | 6 | pass |
| 2,2 | 1 | 4 | 3 | pass |
| 4 (PP 1) | 1 | 4 | 1 | pass (groups only) |
| 1,2 | 1 | 3 | 4 | schedule and gradients correct; embedding groups disagree between first and last stage, as expected. `HybridConfig` rejects this layout when embeddings are tied. |

What the CPU check does not cover: NCCL, CUDA, Phantora's interception, the Qwen3.5 model, MTP,
tied embedding gradient sync, the distributed optimizer, and all timing.

3. Phantora on gpu01, commit `285b919`, preset `0.8b-l12` with MTP 1, PP 3 (4,4,4), DP 1,
   context 8,192: `--stage-tp 2,2,2` and `--stage-tp 2,1,2` complete discovery, profile and
   replay, with per-stage shard shapes passing `validate_hybrid_structure` and no P2P size
   mismatch in the simulator. Step times and the comparison with the uniform path are in
   `results/qwen35_uneven_tp/README.md`. Answers to B4: P2P on the world group works in
   Phantora; duplicate embedding groups caused no failure. Still open: real-hardware accuracy,
   DP > 1, and numerical correctness of embedding sync and the optimizer under real NCCL.
