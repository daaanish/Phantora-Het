# Overlapped pipeline P2P for 1F1B (`--overlap-p2p`)

Port of Zhuocong Li's `overlap_p2p_comm` support for the non-interleaved 1F1B schedule
(commit `c8678653`, "feat(training): support non-interleaved P2P overlap", in
Purdue-ISL/Megatron-Bridge's vendored Megatron-LM 0.19) onto the stock `megatron-core==0.16.0`
wheel this repository runs. Written 2026-11-29.

Status: schedule ported, checked on CPU, and run on gpu01 real and simulated on 2026-11-29
(`results/qwen35_overlap_p2p/README.md`). It runs correctly on both, and Phantora overlaps the
transfers with compute, but on gpu01's single host the effect (a few ms of a 2,750 ms step) is
inside the real runs' noise, so the size of the simulated saving is not validated.

## What it changes

Stock 0.16.0 raises on `overlap_p2p_comm` in `forward_backward_pipelining_without_interleaving`.
`tests/p2p_overlap.py` holds a copy of that function with his change re-applied. With overlap
off it is statement-for-statement the stock function. With overlap on, steady state and
cooldown post their P2P without waiting:

| Step in one steady-state iteration | Blocking (default) | Overlapped |
|---|---|---|
| after forward compute | send activation and receive gradient, wait for both | post activation send and next-activation receive; post gradient receive, wait for the gradient only |
| backward compute | nothing in flight | activation send and next-activation receive in flight |
| after backward compute | send gradient and receive next activation, wait for both | post gradient send (waited once, after cooldown); wait for the activation send/receive |

Warmup and the first steady-state receive stay blocking, as in his version. The activation send
is posted before the gradient receive: his comment notes that posting the two unmatched receives
first on adjacent stages creates a cycle.

Overlap requires unbatched P2P, so `--overlap-p2p` sets `overlap_p2p_comm=True` and
`batch_p2p_comm=False`. The default path keeps Megatron's defaults (batched P2P followed by
`torch.cuda.synchronize()`), so **overlap on vs off changes two things at once** on the uniform-TP
path: overlap, and batched-with-synchronize vs unbatched. On the uneven-TP path (`--stage-tp`)
P2P is already unbatched, so there only overlap changes.

Adaptations from his 0.19 code to 0.16.0: `is_pp_first_stage(pp_group)` / `is_pp_last_stage(pp_group)`
instead of communicator properties, `backward_step(..., model_type, config)`, the
`pp_group.rank() == 0` grad-sync check, and no multi-module pipeline branch (0.16.0 has none).

## How to use

- `test_megatron.py --overlap_p2p` (needs PP > 1, no virtual pipeline).
- gpu01: `run.sh <name> ... --pp 2 --overlap-p2p`. `config.json` records `overlap_p2p_comm` and
  `batch_p2p_comm`.
- Works with the stock `P2PCommunicator` and with `uneven_tp.UnevenP2PCommunicator`.
- Do not combine timed runs with `--phases`: phase timers synchronise CUDA and remove the overlap.

## CPU checks (2026-11-29)

macOS, torch 2.15.0 CPU, gloo backend, Megatron source 0.16.0, one process per rank, DP 1 unless
noted. Model: one parameter per stage (no Qwen3.5 model, no MTP, no context length involved).

`tests/uneven_tp_cpu_check.py <stage TP> <DP> <microbatches> [overlap] [ported] [stock]` compares
every rank's received activations, accumulated gradient and loss count with the expected values;
a 120 s timeout reports a deadlock.

| Stage TP | Microbatches | Stock schedule, blocking | `p2p_overlap.py`, overlap off | `p2p_overlap.py`, overlap on | overlap on, stock communicator |
|---|---|---|---|---|---|
| 1,1 | 1, 2, 4, 8 | pass | pass | pass | pass |
| 1,1,1 | 1, 2, 4, 8 | pass | pass | pass | pass |
| 1,1,1,1 | 1, 2, 4, 8 | not run | not run | not run | pass |
| 2,1,2 | 1, 2, 4, 8 | pass | pass | pass | n/a (uneven) |
| 1,2,1,1 | 1, 2, 4, 8 | pass | pass | pass | n/a (uneven) |
| 2,1,2 at DP 2 | 4 | not run | not run | pass | n/a (uneven) |

`tests/p2p_overlap_order_check.py [PP] [microbatches]` (port of his unit test, recording fake
communicator, one process) asserts for every stage that each steady-state iteration runs
forward compute, activation post, gradient-receive post and wait, backward compute, gradient-send
post, activation wait, in that order, and that gradient sends are waited only after cooldown.
Passes for PP 2, 3, 4 with 1, 2, 4, 8 microbatches.

What these do not cover: NCCL, CUDA, Phantora's interception, the Qwen3.5 model, MTP, the
distributed optimizer, and all timing. gloo buffers sends differently from NCCL, so a pass here
does not rule out an NCCL-only ordering deadlock.

## Is the port faithful to his code, and does overlap leave training unchanged (2026-11-30)

**Side-by-side trace against his function.** `tests/p2p_overlap_trace_check.py` runs his Megatron
0.19 `forward_backward_pipelining_without_interleaving` (ult-trainer's Megatron-LM tree, Bridge
commit `d72ce35f`) and `tests/p2p_overlap.py` on Megatron 0.16.0, each in its own process,
against the same recording communicator with compute stubbed, and compares the event traces of
every stage: each P2P call with its arguments, each wait, each forward and backward, grad-sync
enable/disable and output deallocation, in order.

| Cases | Stage runs | Events compared | Result |
|---|---:|---:|---|
| overlap on and off, PP 2-4, 1-16 microbatches (96) | 288 | 17,919 | identical |

Negative control: with one wait moved in a copy of the port, the check reports 14 of 16 cases
different. On macOS (CPU, torch 2.15.0); his tree's `moe/ops/paged_stash` module, which needs
Triton and is not on the schedule's path, was stood in. Compute, real communication and
Megatron's own communicators are not exercised here.

**Training loss with overlap on vs off, real GPUs.** `test_megatron.py` now prints the
per-microbatch loss in real runs after each step's timer stops (`HYBRID_LOSS`). gpu01, commit
`22eb7d9`: Qwen3.5-0.8B, `0.8b` preset (24 layers, 12 | 12), MTP 1, flash attention, context
8,192, micro-batch 1, 8 microbatches per step, TP 1 x DP 1 x PP 2, Transformer Engine fused loss,
4 iterations, fixed seed. Two blocking and two overlapped runs, alternated
(`20261130-173*-loss-24-*-22eb7d9*`).

| Compared runs | Iteration 1 (8 losses) | Largest relative difference, iterations 2 / 3 / 4 |
|---|---|---|
| blocking A vs blocking B | bit-identical | 0.008% / 0.032% / 0.066% |
| overlapped A vs overlapped B | bit-identical | 0.005% / 0.036% / 0.072% |
| blocking A vs overlapped A | bit-identical | 0.004% / 0.012% / 0.018% |
| blocking B vs overlapped B | bit-identical | 0.006% / 0.010% / 0.008% |
| blocking A vs overlapped B | bit-identical | 0.007% / 0.033% / 0.062% |

The first iteration's losses (about 1.578) are identical in all four runs, so activations cross
the stage boundary intact with overlap on. After weight updates the loss falls to about 0.82 by
iteration 4 and runs differ by up to 0.07%, and blocking-vs-overlapped differences are no larger
than those between two runs of the same mode. Overlap does not change training beyond ordinary
GPU run-to-run nondeterminism. Step times of these runs: 2,448.754 and 2,469.658 ms blocking,
2,460.375 and 2,474.047 ms overlapped (same upward drift across consecutive runs as before).

## Simulator side

Read of `phantora/phantora/src/simulator.rs` (P2P matching, `schedule_p2p_flow`): a transfer
starts when both sides have posted and each side's NCCL stream is free, and `.wait()` is a
`cudaStreamWaitEvent`, the same mechanism as overlapped gradient reduction. No matching or timing
change was made. Posting early and waiting late first ran through the simulator on 2026-11-29
(results above): transfers overlap compute as intended, with no unmatched or mismatched P2P.

Two observability changes (compiled in the gpu01 build of `e2879a1`; 16 Rust tests pass):

- `cuda_call/src/lib.rs`: `get_cuda_stream` / `get_nccl_comm` now cover `NcclSend` / `NcclRecv`.
  The visualizer unwrapped `get_cuda_stream()` for every communication event and would panic on a
  P2P transfer.
- `phantora/src/simulator.rs` `handle_exit`: warns when a rank exits with unmatched posted P2P
  operations.

Expected limits of the simulated overlap (from the code, not measured): no per-operation latency,
no contention between communication and compute, single-host transfers at a fixed loopback rate,
and every send waits for its matching receive.

## Eager NCCL init serialises a rank's P2P: use `--lazy-nccl-init` (2026-12-06)

`test_megatron.py` initialises `torch.distributed` with `device_id`, which is PyTorch's eager-init
mode: unbatched send/receive on a group reuse the group communicator and its single stream, so
all of a rank's world-group P2P runs in posting order. Megatron and Megatron-Bridge initialise
without `device_id` and get one two-rank communicator and stream per pair of ranks. On a middle
pipeline stage with overlap on, eager mode makes the activation send to the next stage wait for
the early-posted receive from the previous stage. On the A100 nodes5 plan (Qwen3.5-0.8B, 24
layers, MTP 1, context 131,072, stage TP 4,8,8 with 5/12/7 layers, DP 2, 16 microbatches) that
cost 390 ms per microbatch and made overlap 4.9 s slower than blocking; with
`run.sh --lazy-nccl-init` (`test_megatron.py --lazy_nccl_init`) overlap is 24.60 s against
24.73 s blocking. PP 2 and blocking runs do not change. Details and all runs:
`results/qwen35_a100_plans/README.md`. `tests/tools/p2p_timeline.py REPLAY_DIR --ranks ... --list`
prints the per-rank compute/idle/P2P timeline that showed it.

Use `--lazy-nccl-init` for any comparison against Zhuocong's runs or predictor with PP >= 3 and
unbatched P2P. Not yet checked on real GPUs.

## Still to do

- Explain why Phantora's overlap saving on the TP 2,1,2 configuration (-10.3 ms) is 3.8 times
  the predictor's (-2.7 ms); both are recorded in `results/qwen35_predictor_comparison`.
- A real reference where transfers are not negligible (multi-node); gpu01 cannot provide one.
