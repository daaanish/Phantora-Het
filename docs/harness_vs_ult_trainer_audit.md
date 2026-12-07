# Harness vs ult-trainer: every known difference (audit of 2026-12-06)

Purpose: list, in one place, everything `tests/test_megatron.py` does differently from the
system Zhuocong's A100 numbers come from, so the harness can be aligned in one pass and the A100
profiled once more, not once per discovery. Prompted by the A100 plan comparison
(`results/qwen35_a100_plans/README.md`): Phantora charges 20 to 37% more per layer than his
profile, and his profile matches his measurements.

Workload: Qwen3.5-0.8B text decoder, 24 layers (18 GDN + 6 gated full attention), MTP 1, BF16,
micro-batch 1, context 131,072, uneven TP per pipeline stage, non-interleaved 1F1B.

## Sources

"His" side (A):

- Recipe `ult-trainer/Linus/qwen35_800m_text_recipe.py`; launcher `run_multi_node_plan.sh` ->
  `Megatron-Bridge/examples/train_from_plan.py` -> `run_recipe_verify_plan.py` ->
  `Megatron-Bridge/src/megatron/bridge/training/train.py`. Megatron-LM 0.19 vendored under
  `Megatron-Bridge/3rdparty/Megatron-LM` (Bridge `d72ce35f`).
- A real A100 run's printed model and config:
  `gpu-ip/profiles_data_sep9/hyperstack_a100_128k_qwen0.8_20260907/hyperstack_a100_128k_qwen0.8_full_sequence.log`
  (a `profile_qwen.py` run: 8 layers, TP 8, PP 1, DP 1). There are no raw logs of the measured
  multi-node plan runs; what they did is read from the launcher and runner code.

"Ours" (B): `tests/test_megatron.py`, `tests/qwen_hybrid_model.py`, `tests/uneven_tp.py`,
`tests/p2p_overlap.py`, on the stock `megatron-core==0.16.0` wheel.

How this was checked: two code read-throughs (model layers; training loop), by Claude. I
re-read the items marked **checked** myself in both code bases; the rest are from the
read-throughs and not independently re-read. Nothing here was measured unless it says so.
Impact ratings are judgement, not measurement, except where a number is given.

## A. Model layers (per-microbatch GPU work)

| # | Impact | What | His system | This harness | Fix needs |
|---|---|---|---|---|---|
| A1 | High | Pre-norms (input norm, pre-MLP norm) | Fused into Transformer Engine `LayerNormLinear` (`TELayerNormColumnParallelLinear` for GDN `in_proj`, attention `linear_qkv`, MLP `linear_fc1`); `input_layernorm` / `pre_mlp_layernorm` are identities. One norm kernel per direction, in BF16. **checked** (log lines 675-704) | `QwenRMSNorm`: cast to FP32, `square`, `mean`, `rsqrt`, two `mul`, cast back, plus the autograd backward of each, on a tensor twice the size | Transformer Engine's compiled norm kernel, profiled on the A100 |
| A2 | High | Standalone norms (GDN `out_norm`, Q/K norms, final norm, MTP norms) | `te.pytorch.RMSNorm`, one kernel per direction | The same FP32 elementwise chain. About 60 norms per microbatch on a 16-layer TP 8 stage; measured in simulation at about 210 ms of the stage's 2,244 ms directly, about 340 ms with their share of `Mul` (estimate) | Same kernel as A1 |
| A3 | Medium to high | GDN convolution | flash-linear-attention's Triton `causal_conv1d` on `[batch, seq, dim]`: no transpose, no copy. **checked** (0.19 `ssm/gated_delta_net.py:44, 443-452`) | Megatron 0.16 calls the `causal-conv1d` package's CUDA kernel on `[batch, dim, seq]` after `transpose(1, 2).contiguous()`, a real copy of the whole activation, and transposes back. **checked** (0.16 `:324-338`). Our database times a different kernel from the one he runs | Backport the 0.19 forward (Python); profile the FLA convolution on the A100 |
| A4 | Medium | GDN q/k/v preparation | One `l2norm` over q and k together, then the splits and `contiguous()` | Two `l2norm` calls and six eager `contiguous()` copies; with A3 about 7 copies per GDN layer (matches the 90 `contiguous` calls per microbatch in the events) | Backport (Python); the joint `l2norm` is a new key shape to profile |
| A5 | Medium, direction unknown | Attention kernel | `TEDotProductAttention` with `attention_backend=None`: Transformer Engine picks flash-attn or its cuDNN fused attention; the log does not say which | PyTorch SDPA with the flash backend. Our kernel time (45.8 / 144.3 ms forward / backward at TP 8) fits inside his layer time (64 / 168 ms) | Ask Zhuocong which backend ran (`NVTE_DEBUG=1 NVTE_DEBUG_LEVEL=2`); only then decide |
| A6 | Low to medium | Weight-gradient accumulation | `gradient_accumulation_fusion=True`: the weight-gradient GEMM adds straight into the FP32 `main_grad` | Off: BF16 `param.grad`, then `main_grad.add_(param.grad)` per parameter per microbatch (about 70 weight-sized adds) | Needs Transformer Engine linears or APEX's fused kernel; otherwise model as one fused event |
| A7 | Low to medium | Compiled helpers | `TORCH_COMPILE_DISABLE=1`, `TORCHDYNAMO_DISABLE=1` (`train_from_plan.py:987-988`, **checked**): Megatron's `jit_fuser` helpers (gated norm, output gate, g/beta) run eagerly | Not set. 0.16's `jit_fuser` is `torch.jit.script`; how the simulator charges scripted regions is not known | Set the two variables; check one scripted region's events |
| A8 | Low, his side does more | MTP acceptance metrics | 0.19 also computes MTP acceptance counts each microbatch (`max` over the logits, two TP all-gathers) | Not in 0.16 | Python patch if wanted |
| A9 | Low | Extra TP all-reduce | Only the Q/K-norm gradients are all-reduced over TP | Also one all-reduce per GDN `out_norm` (`finalize_hybrid_grads`) | Python |
| A10 | None for time | GDN `out_norm` scale | Zero-centred (1 + w) | Scale-one | Numerics only |
| A11 | Already handled | Loss | Transformer Engine fused cross-entropy | Same with `--te-ce`; unfused without it | Always pass `--te-ce` |

Found equal: GQA and the K/V and gate slicing under TP, rotary embedding (unfused in both), the
SwiGLU MLP, residuals, embedding, MTP layer structure, output layer (plain Megatron
`ColumnParallelLinear` in both), TP all-reduce pattern in the linears, no autocast in either
(`autocast_dtype` is only read when `enable_autocast` is set), `CUDA_DEVICE_MAX_CONNECTIONS=1`.

## B. Training loop, optimizer and what the step time includes

| # | Impact | What | His system | This harness | Fix needs |
|---|---|---|---|---|---|
| B1 | High for the comparison, small in time | What "step time" is | `Iteration_time before optimizer`: timer starts before `zero_grad`, stops after the schedule and a `cuda.synchronize()`, before `optimizer.step()` (`train.py:1534-1536`, **checked**) | Timer includes `optim.step()` | Stop the timer before the optimizer step. In the nodes3 simulation everything between the last backward and the next step is about 0.3 s of 39.7 s (measured from events) |
| B2 | High when DP > 1 | Optimizer and DP gradient sync | Replicated Adam (`use_distributed_optimizer=false`, `train_from_plan.py:849-850`, **checked**): one all-reduce of **FP32** gradient buffers (`grad_reduce_in_fp32=True`), no parameter all-gather | Distributed optimizer: BF16 reduce-scatter plus a parameter all-gather that lands in the next step's first forward (`overlap_param_gather=True`). About a quarter of his gradient traffic | `DDPConfig` and `OptimizerConfig` flags (Python) |
| B3 | Medium to high | When the DP reduce starts | `grad_sync_func = start_grad_sync` (`setup.py:489-491`, **checked**): only stage 0 overlaps the reduce with its last backward; other stages start it after the whole backward | `grad_sync_func` unset: every stage overlaps it | One line (Python) |
| B4 | Medium | NaN/Inf checks | `check_for_nan_in_grad=True` (two host syncs per gradient bucket per step) and a loss check (two host syncs per microbatch on the last stage) | Neither | Python; the simulator ignores CPU time, so the stalls may not show |
| B5 | Medium | Input batches | One on-device batch reused for every microbatch (`MEGATRON_REUSE_FIXED_BATCH=1`, **checked**), and only the fields a stage needs | Four pageable host-to-device copies per microbatch on every rank, middle stages included | Python |
| B6 | Medium | Step start | Every rank starts the timer after a barrier (logging at every iteration) | No barrier; a rank that finishes early starts early and absorbs the wait | Barrier and synchronize before the timer |
| B7 | Low | `average_in_collective`, FP32 buffer zeroing, `gc.disable()` | On | Off | Follows from B2; trivial |
| B8 | Fixed 2026-12-06 | NCCL init | No `device_id` (per-pair P2P communicators) | `device_id` (one stream per rank) | `--lazy-nccl-init` |

Found equal: the 1F1B schedule and its overlap variant, the uneven-TP P2P communicator (routing,
ordering, full unsharded BF16 tensors, which ranks send), process-group layout, no recompute, no
CUDA graphs, MTP loss scaling. One thing to keep an eye on: his layout allows the MTP layer on a
different stage from the output layer; the measured plans keep them together (stage assignments
all end at entry 26).

His per-layer profile is taken differently from his plan runs: `profile_qwen.py` runs with
`timing_log_level=2` (a `cuda.synchronize()` around every forward and backward), DP 1, PP 1 and a
no-op optimizer. Forward layer time is start-to-start of consecutive layers, so it includes the
layer's TP all-reduces.

Status 2026-12-06: `--ult-loop` (`26343a7`) implements B1, B2, B3, B5, B6, B7 and A9. Not
implemented: B4 (host reads of tensor values, not possible in simulation) and A7. Effect on the
A100 nodes3 and nodes5 plans: 0.02 to 0.19 s per step (`results/qwen35_a100_plans/README.md`).
B8 is `--lazy-nccl-init`. Use both flags, with `--te-ce`, for comparisons with his numbers.

Status 2026-12-07: A1, A2, A3, A4 and A10 are in the code (`74a9ef4`, no flag): Transformer
Engine RMSNorm kernel for every norm (`te_rmsnorm` fused event in simulation), Megatron 0.19's
GDN forward (`fla_causal_conv1d`, one joint `l2norm`). The new kernels are untimed on the A100;
lower-bound replays are in `results/qwen35_a100_plans/README.md`. Real runs need Transformer
Engine under `QH_TE_PATH` (`gpu01/setup_te.sh`, working since `d1e6a6e`; real vs simulated on
gpu01 in the same README). Not done: A5, A6, A7, A8.

## What needs the A100 again, and what does not

Needs new A100 timings (kernels that do not exist in the database):

1. Transformer Engine RMSNorm, forward and backward (A1, A2).
2. flash-linear-attention's `causal_conv1d` (A3).
3. `l2norm` at the joint q+k shape (A4).
4. Possibly his attention backend (A5), once known.
5. Every ordinary PyTorch operation whose shape or dtype changes because of the alignment
   (FP32 gradient buffers, removed copies, eager helpers): these are new compute keys.

Needs no A100 at all: B1 to B7, A7, A9, A11 are Python/config changes; their simulated cost
comes from communication and from keys of kinds already profiled.

Order that avoids repeated sessions:

1. Make all the changes in the harness behind flags (default off, as with `--te-ce` and
   `--lazy-nccl-init`).
2. Run discovery on gpu01 for every plan (no GPU timing needed): it lists every key the aligned
   harness asks for. Keys absent from the A100 database are the exact profiling list.
3. Before paying: replay with the missing keys charged zero. That is a lower bound on the step
   time; if the bound is still far above his measurements, something else is wrong and the
   session would not settle it.
4. One A100 session for that list.

## Where this stands and what is next (2026-12-07)

Done:

| What | Commit | Evidence |
|---|---|---|
| Lazy NCCL init (`--lazy-nccl-init`) | `e4d00fb` | nodes5 overlap 29.66 -> 24.60 s |
| Training loop (`--ult-loop`) | `26343a7` | changes the A100 step by 0.02 to 0.19 s |
| Layers, no flag: Transformer Engine norms, 0.19 GDN forward | `67a7f15` .. `d1e6a6e` | gpu01 real 2,148 -> 1,822 ms; Phantora -8.2% vs real |
| Transformer Engine build for real runs and profiling | `34a6aaf`, `d1e6a6e` | `gpu01/setup_te.sh`, `~/Phantora/env/te-deps` |

Next, in order:

1. Discovery of the estimate-only A100 plans with `--te-ce --lazy-nccl-init --ult-loop`, then the
   union of keys missing from the A100 database.
2. New pod bundle with `te-deps` (`a100/make_bundle.sh`).
3. Dry run of the full key list on gpu01 with the stock CUDA image.
4. One RunPod A100 session for the missing keys; merge into the A100 database.
5. Rerun the eight measured points and the estimate-only plans; update
   `results/qwen35_a100_plans/README.md`.
6. nodes5: find what is under-charged (old layers were already at or below the measurement).
7. Decide on the items left unaligned (A5 attention backend, A6 fused weight-gradient
   accumulation, A7 eager helpers, A8 MTP acceptance metrics, B4 NaN checks); all judged small.
8. Real-GPU check of `--lazy-nccl-init` and `--ult-loop` (neither has run on real GPUs).

Open questions for Zhuocong: Transformer Engine version in `nvcr.io/nvidia/nemo:26.02`; which
attention backend ran; which commit and flags produced the measured overlap rows; whether the
sheet's numbers are `Iteration_time before optimizer`.
