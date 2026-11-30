# Fused vs unfused cross-entropy, real vs Phantora (2026-11-30)

Why: Zhuocong's predictor profile times the loss with `cross_entropy_loss_fusion = True`
(Transformer Engine implementation); our harness has always run Megatron's unfused loss. The
loss is where his predictor and Phantora disagree
([`../qwen35_predictor_comparison/README.md`](../qwen35_predictor_comparison/README.md)). These
runs measure what fusion changes on our side and what the unfused loss really costs.

Data: [`attribute_unfused_tp2_seq8192_rank0.csv`](attribute_unfused_tp2_seq8192_rank0.csv)
(real GPU time per operation group against Phantora's charge). Commit `ea46fd3`. Runs in
`gpu01:/home/dathar/Phantora/runs/`:
`20261130-153453-fce-24-unfused-ea46fd3f`, `20261130-153918-fce-24-fused-ea46fd3f`,
`20261130-154331-fce-24-unfused-trace-ea46fd3f`.

## Summary

- **Transformer Engine's fused cross-entropy, the loss his profile timed, was run for real
  (section below): 2,150.6 ms against 2,627.4 ms unfused, 59.6 ms per microbatch less.** That
  is the loss-code difference behind the predictor gap, now measured.
- Megatron's **native** fused cross-entropy (`--fused-ce`) saves 37 ms per step on real GPUs
  (-1.4%). It is not the Transformer Engine implementation his profile used, which is not
  installed on gpu01, and it does not reproduce the saving his profile implies (about 40 ms per
  microbatch, 320 ms per step).
- Phantora does not see the fusion at all: the simulated step is unchanged and the event log
  shows the same unfused operations. The fused path is `torch.compile`d code, which the
  simulation does not run compiled.
- The real unfused loss costs at least what Phantora charges for it, and more: where Phantora
  models a loss operation its charge matches the real GPU time within 1%, and two loss
  operations (`sub_`, `max`) are not charged at all. So Phantora's higher loss cost, compared
  with his profile, is not a Phantora overcharge of the code we run.

## Conditions

- gpu01, 2x RTX PRO 6000 Blackwell Max-Q. Megatron Core 0.16.0, torch build `4b9e62de`.
- Qwen3.5-0.8B, `0.8b` preset (24 decoder layers, 18 GDN + 6 gated full attention with flash
  attention), MTP 1, context length 8,192, micro-batch 1, 8 microbatches per step,
  TP 2 x DP 1 x PP 1, distributed optimizer with overlapped grad reduce.
- 4 iterations; step time = mean of iterations 2-4 of the slower rank. One run per cell.
- Base DB `20261128-212209-utp-24-uniform-tp2-9541bc08/db` (copied, never modified). Replay
  misses 14 compute keys in every run (the known untimed dtype-conversion and dropout keys).
- Fused = `cross_entropy_loss_fusion=True`, `cross_entropy_fusion_impl="native"`. Real compile
  cache: cold for the unfused run's first iteration (65 s), warm afterwards.

## Step time

| Loss | Real (ms) | Phantora replay (ms) | Replay vs real |
|---|---:|---:|---:|
| unfused (default, as in every earlier run) | 2,614.958 | 2,224.083 | -14.95% |
| fused, Megatron native | 2,577.736 | 2,224.097 | -13.72% |
| fused minus unfused | -37.222 (-1.42%) | +0.014 | |

Per microbatch the real saving is 4.7 ms. The same configuration measured 2,651.774 ms real
and 2,220.720 ms replay on 2026-11-22 (`results/qwen35_flash_sweep`); the real step is 1.4%
lower today, which is the size of the fusion effect, so the real saving from one run per cell
is not well separated from run-to-run variation.

## Transformer Engine fused loss, real (added 2026-11-30, commit `edb8e7e`)

His loss itself, run on gpu01. Transformer Engine's fused cross-entropy is two pure-Python
source files with Triton kernels, so nothing was installed: the two files from the
`transformer_engine` 2.9.0 wheel are vendored unmodified in `tests/third_party/te_cross_entropy`
and `run.sh --te-ce` (`test_megatron.py --te_cross_entropy`) routes Megatron's own
`cross_entropy_fusion_impl = "te"` branch to them. Megatron still sees Transformer Engine as
absent, so only the loss changes. Real stages only; Phantora cannot run the Triton kernels.
Which Transformer Engine version ult-trainer's container ships is not known.

Same configuration and conditions as above, real runs alternated, warm compile cache:

| Loss | Run | Real (ms) | Iterations 2, 3, 4 (ms, slower rank) | Peak memory per GPU (MiB) |
|---|---|---:|---|---:|
| Transformer Engine fused | `20261130-155158-tece-24-te-a-edb8e7e1` | 2,150.058 | 2,148.800, 2,151.052, 2,150.323 | 28,794 |
| unfused | `20261130-155234-tece-24-unfused-b-edb8e7e1` | 2,630.153 | 2,627.043, 2,630.209, 2,633.207 | 36,310 |
| Transformer Engine fused | `20261130-155311-tece-24-te-b-edb8e7e1` | 2,151.181 | 2,148.358, 2,151.565, 2,153.619 | 28,794 |
| unfused | `20261130-155347-tece-24-unfused-c-edb8e7e1` | 2,636.952 | 2,632.975, 2,637.363, 2,640.517 | 36,310 |

| | Real (ms) |
|---|---:|
| unfused, mean of 3 runs today (2,614.958; 2,630.153; 2,636.952) | 2,627.354 |
| Transformer Engine fused, mean of 2 runs | 2,150.620 |
| Difference | -476.735 (-18.1%), 59.6 ms per microbatch |

- The Transformer Engine loss removes 59.6 ms per microbatch of real time and 7.5 GiB of peak
  memory per GPU. This is the saving his profile implies and Megatron's native fusion does not
  give (4.7 ms per microbatch).
- It agrees with the per-operation estimate below (unfused loss roughly 70 ms per microbatch,
  his profile 14.4 ms for the fused one).
- Repeats: the two fused runs differ by 1.1 ms; the three unfused runs span 22 ms.
- Against these real runs: his predictor gives 1,940.343 ms, -9.8% vs real with his loss.
  Phantora's 2,224.083 ms simulates the unfused loss: -15.3% vs real unfused. Phantora has no
  number for the Transformer Engine loss yet.

## What the unfused loss costs on the real GPU

Traced real run (`trace-real`, iteration 3, rank 0; traced step 2,649.5 ms), joined to
Phantora's charges by `attribute.py`. Per step, 16 loss calls (8 microbatches x 2 heads).
These operation groups are dominated by the loss's passes over the [8192, 1, 124160] logits:

| Operation group | Real GPU (ms) | Phantora charged (ms) | Phantora status |
|---|---:|---:|---|
| `exp` | 88.951 | 88.832 | modeled |
| `div_` | 87.423 | 88.712 | modeled |
| `mul_` | 88.402 | 88.712 | modeled |
| `sum` (all uses) | 66.193 | 65.568 | modeled |
| `to` (dtype conversion, all uses) | 175.770 | 158.767 | modeled |
| `sub_` | 87.448 | 0 | not charged (unmapped) |
| `max` | 42.096 | 0 | not charged (unmapped) |
| `matmul/linear` (all uses, includes the projections) | 795.100 | 791.864 | modeled |

- Phantora charges 55.3 ms per microbatch for the loss (from the event log). The real loss
  includes at least the 129.5 ms per step of `sub_` and `max` on top, about 16 ms per
  microbatch more.
- `sub_` and `max` were already on the tracker's unmapped-operation list. Together they are
  4.9% of the real step, about a third of the -15% replay-vs-real gap on this configuration.
- Whole-step totals on rank 0: real compute kernels 2,212.3 ms, Phantora charged 1,919.6 ms;
  NCCL residence 367.8 ms real.

## What this says about the predictor gap

His raw profile gives 14.4 ms per microbatch for both losses, forward and backward, with the
Transformer Engine fused loss. The unfused loss we run costs roughly 70 ms per microbatch on
the real GPU (Phantora's 55.3 ms plus the uncharged `sub_` and `max`). The difference, about
55 ms per microbatch, is larger than the 40.9 ms per microbatch gap between the two tools. So
the two tools differ mainly because they describe different loss code, and each is roughly
consistent with the code it describes. Estimated from operation groups, not from a direct
timing of the loss region.

## Not done

- A way for Phantora to charge the Transformer Engine loss (it would need to be profiled as
  fused operations, as the GDN kernels are). Until then Phantora can only simulate the unfused
  loss.
- Other context lengths and the pipeline configurations with the Transformer Engine loss.
