# Phantora vs Zhuocong's training-time predictor (started 2026-11-28)

Purpose: the long-term aim is for Phantora to replace the analytical training-time predictor
used in ult-trainer's planner. This study records every configuration on which both have
produced a number, what agrees, what does not, and what is still needed to say which is closer
to reality.

Status: one configuration compared. Neither side has a real measurement for it, so this
comparison shows where the two disagree, not which one is right.

## The two tools

| | Zhuocong's predictor | Phantora |
|---|---|---|
| Kind | analytical model of the 1F1B schedule (`dp_1f1b.calculate_3d_iteration_time_from_plan`) | simulator: runs the real Megatron training code against a simulated cluster |
| Compute cost | per-stage forward and backward times from profiles measured on the GPU type (`profiles/Qwen3.5-0.8B/8192/Pro6000/profile.json`) | per-operation times from a database profiled on gpu01 (same GPU type), charged as the real code issues each operation |
| Communication | measured latency and bandwidth per boundary; here TP 1 -> TP 1 numbers were substituted for TP 1 <-> TP 2 | each NCCL call simulated on a network model (single host, 271.9 Gbit/s loopback) |
| Optimizer step | not included | included |
| Input | a plan JSON | the training command itself |

## Configuration 1: uneven TP 2,1,2 (2026-11-28)

Qwen3.5-0.8B, 24 decoder layers (18 GDN + 6 gated full attention), MTP 1, context length 8,192,
micro-batch 1, 8 microbatches per step (global batch 8), DP 1, PP 3, blocking P2P, 1F1B.
GPU type Pro6000 (gpu01's RTX PRO 6000 Blackwell), all 5 GPUs on one node. No such node exists.

| Stage | TP | Contents |
|---|---:|---|
| 0 | 2 | embedding + decoder layers 1-8 |
| 1 | 1 | decoder layers 9-16 |
| 2 | 2 | decoder layers 17-24 + final norm + MTP + output and loss |

Plan sent: [`../qwen35_uneven_tp/plans/qwen35_08b_seq8192_pp3_tp212_dp1.json`](../qwen35_uneven_tp/plans/qwen35_08b_seq8192_pp3_tp212_dp1.json).
Predictor output as received: [`predictor_tp212_seq8192.json`](predictor_tp212_seq8192.json).
Phantora runs (gpu01): step time from `20261128-211853-utp-24-212-9541bc08` (replay); per-stage
times from `20261128-234251-utp-24-212-phases-d32419ad` (Megatron phase timers, step 1504.689 ms).

### Step time

| | Step (ms) | Real reference |
|---|---:|---|
| Predictor | 1177.765 | none (`recorded_makespan: null`) |
| Phantora | 1504.645 | none (needs 5 GPUs) |
| Predictor minus Phantora | -326.880 (-21.7%) | |

Microbatch counts match (8). The predictor excludes the optimizer step; Phantora's optimizer
and embedding-gradient sync come to about 12 ms per step.

### Step time with overlapped P2P (added 2026-11-29)

Same configuration with `overlap_p2p_comm=True`, `batch_p2p_comm=False` (the blocking rows above
are unchanged). Phantora: commit `e2879a1`, runs `20261129-132132-ovl-24-212-e2879a1a` (blocking,
re-run) and `20261129-132307-ovl-24-212-overlap-e2879a1a`. Details:
[`../qwen35_overlap_p2p/README.md`](../qwen35_overlap_p2p/README.md).

| | Blocking P2P (ms) | Overlapped P2P (ms) | Change |
|---|---:|---:|---:|
| Predictor | 1177.765 | 1175.086 | -2.680 (-0.23%) |
| Phantora | 1504.641 (1504.645 on 2026-11-28) | 1494.325 | -10.316 (-0.69%) |
| Predictor minus Phantora | -326.876 (-21.7%) | -319.239 (-21.4%) | |

No real reference for either column. Both tools predict a saving under 1%; Phantora's is 3.8
times the predictor's (10.3 ms vs 2.7 ms).

Source of the predictor's overlapped number: Zhuocong, by chat on 2026-11-29: 1,175.086 ms,
"2.680 ms (0.23%) faster than blocking P2P" (he first repeated the blocking 1,177.765 ms, then
corrected it). Cross-check: running his `dp_1f1b.calculate_iteration_time_with_comm` locally
(ult-trainer `3556051`) on the per-stage compute and boundary times he sent on 2026-11-28
(`predictor_tp212_seq8192.json`) gives 1177.76540996 ms with `overlap_p2p_comm=False`, exactly
his blocking number, and 1175.08583182 ms with `True`, matching what he reported.

### Running the predictor locally (2026-11-29)

The full plan path (`dp_1f1b.calculate_3d_iteration_time_from_plan`, plan + config + his
profiles) reproduces his numbers exactly on this configuration, so new configurations on
Pro6000 no longer need to go through him:

| | His output (ms) | Local run (ms) |
|---|---:|---:|
| Blocking P2P | 1177.76540996 | 1177.76540996 |
| Overlapped P2P | 1175.086 | 1175.08583182 |

Per-stage forward and backward times and boundary transfer times also match to every digit.
Three things were needed, none of them in the plan file as sent:

1. His repository `Purdue-ISL/gpu-ip` at `main` (`76646fc`, 2026-11-27). The copy under
   `ult-trainer/Linus/gpu-ip` is on an older branch (`01f9a84`, 2026-09-15) with older profiles
   and network numbers; it gives 1118.503 ms blocking for the same plan, 5.0% lower.
2. The profile metadata has 27 layer entries (0-26), while the plan sent on 2026-11-28 lists
   0-25. Giving the last stage layers 17-26 reproduces his result; the plan as sent is rejected
   ("stage assignments must partition layers 0..26"). Which model part entry 26 is was not
   checked.
3. `network/intra_node_Pro6000.json` only has a TP 1 -> TP 1 entry. The same numbers were used
   for TP 1 <-> TP 2 and TP 2 <-> TP 2 (in a scratch copy), as he said he did.

Config: his `real-test/pronet1-qwen0.8.json` with global batch 8, sequence length 8192, one
Pro6000 node of 5 GPUs, and `overlap_p2p_comm` false or true. Nothing in his repositories was
modified; the run used a separate clone.

### Splitting the gap: inputs vs schedule model (2026-11-29)

His schedule model (`calculate_iteration_time_with_comm`, PP 3, 8 microbatches) run locally with
Phantora's per-stage times substituted for his. Phantora's per-stage forward and backward times
are the phase-timer values in the table below (rounded to 0.01 ms, from the phase-timer run),
and its transfer time is 0.493 ms per boundary.

| Inputs to his schedule model | Blocking (ms) | Overlapped (ms) | Overlap saving (ms) |
|---|---:|---:|---:|
| his compute, his transfer time (his result) | 1177.765 | 1175.086 | -2.680 |
| his compute, Phantora's transfer time | 1178.978 | 1175.527 | -3.451 |
| Phantora's compute, his transfer time | 1484.901 | 1482.221 | -2.680 |
| Phantora's compute, Phantora's transfer time | 1486.113 | 1482.662 | -3.451 |
| his inputs, only stage 0 from Phantora | 1176.069 | | |
| his inputs, only stage 1 from Phantora | 1178.490 | | |
| his inputs, only stage 2 from Phantora | 1485.872 | | |
| Phantora itself | 1504.641 | 1494.325 | -10.316 |

Blocking step, 326.9 ms gap:

- 308.3 ms is per-stage compute input, and essentially all of it is the last stage (swapping
  only stage 2 moves his result by 308.1 ms; stages 0 and 1 move it by -1.7 and +0.7 ms).
- 1.2 ms is the transfer-time input.
- 18.5 ms remains between his schedule model with Phantora's inputs (1486.113) and Phantora
  (1504.641). About 12 ms of it is the optimizer step and embedding-gradient sync, which the
  predictor excludes; about 6.5 ms is not attributed.

Overlap saving: with Phantora's transfer time his model saves 3.451 ms (7 transfers of 0.493 ms),
Phantora saves 10.316 ms (about 21 transfers' worth). The transfer-time input explains 0.8 ms of
the 7.6 ms difference; the remaining 6.9 ms is a difference in how the two treat overlap, not
in inputs. Not yet traced to specific events.

### Per stage, per microbatch

Phantora: phase-timer `forward-compute` and `backward-compute` of the first rank of each stage,
divided by 8. Predictor: `stage_compute_fw` and `stage_compute_bw`. Difference is predictor
relative to Phantora. Table data: [`per_stage_tp212_seq8192.csv`](per_stage_tp212_seq8192.csv).

| Stage (TP) | Phantora fwd (ms) | Predictor fwd (ms) | Diff | Phantora bwd (ms) | Predictor bwd (ms) | Diff |
|---|---:|---:|---:|---:|---:|---:|
| 0 (TP 2) | 22.73 | 25.86 | +13.8% | 32.89 | 31.46 | -4.4% |
| 1 (TP 1) | 27.02 | 24.19 | -10.5% | 54.05 | 56.16 | +3.9% |
| 2 (TP 2) | 77.19 | 53.68 | -30.5% | 90.81 | 75.81 | -16.5% |

Compute per step (forward + backward, 8 microbatches):

| Stage | Phantora (ms) | Predictor (ms) | Predictor minus Phantora (ms) |
|---|---:|---:|---:|
| 0 | 444.9 | 458.5 | +13.6 |
| 1 | 648.6 | 642.8 | -5.8 |
| 2 | 1344.0 | 1035.9 | -308.1 |

### What this shows

- Both tools agree the last stage is the bottleneck: it is busy 88% of the step in the
  predictor and 90% in Phantora. The step time is therefore set almost entirely by the last
  stage's forward plus backward time (predictor: steady-state period 129.87 ms per microbatch,
  last-stage forward + backward 129.49 ms).
- Stages 0 and 1 agree within 14% per pass and within 3% summed over forward and backward.
  That covers both TP 2 and TP 1 compute.
- The last stage accounts for 308 ms of the 327 ms difference. The remainder is the optimizer
  and gradient sync that the predictor leaves out, less small differences elsewhere.
- Boundary transfers are negligible in both (predictor: 0.38 ms each).

### Open question that decides the comparison

What the predictor's last stage contains. In Phantora it runs, per microbatch: decoder layers
17-24, the final norm, the MTP block (one more full-attention layer, then a second projection
to the 248,320-token vocabulary and a second loss) and the main output projection and loss.
The predictor's adjustment note says it appended "logical node 26 (output projection/loss)".
If its profile covers one output projection and loss rather than two, or no MTP layer, the
gap is a workload difference, not a modelling difference. Not yet answered (asked 2026-11-28).

Answer received (Zhuocong, by chat, relayed 2026-11-29): "I assume layer 0 is embedding. MTP and
loss will be appended after layer 25 in the same stage." So the predictor's last stage does
include MTP and the loss. A missing MTP layer is ruled out as stated. What remains unknown is
how much work its MTP and output nodes stand for.

Arithmetic that narrows it (inferred, not measured). Stages 0 and 2 both hold 8 decoder layers
with the same mix (6 GDN + 2 full attention) at TP 2, so stage 2 minus stage 0 estimates the
cost of everything after the decoder layers (final norm, MTP, output projection, loss), less
the embedding lookup:

| Per microbatch | Phantora (ms) | Predictor (ms) |
|---|---:|---:|
| Forward: stage 2 minus stage 0 | 54.5 | 27.8 |
| Backward: stage 2 minus stage 0 | 57.9 | 44.4 |

The predictor's forward cost for the tail is about half of Phantora's. That is what one
projection to the 248,320-token vocabulary plus one loss would look like against two (main
head and MTP head). Megatron with MTP 1 computes logits and a loss for the main hidden states
and again for the MTP hidden states. Follow-up question for Zhuocong: does his profile time
the vocabulary projection and loss once or twice per microbatch, and was it profiled with
MTP on?

### Caveats on the Phantora side

- Simulated only. On the real 2-GPU configurations measured so far, Phantora is 14% to 16%
  below real at this context length (table below), so Phantora's own error is of the same
  order as the gap being discussed.
- The tracker records a known under-charge of the last stage's forward pass against real
  (-22.6%, QH-07af, TP 1 PP 2). If that holds here, the real last stage is slower than
  Phantora's, which would put the predictor further from real, not closer. Inferred, not measured.
- 21 untimed operation keys (14 known, 7 dtype conversions on the TP 1 stage), charged zero.
- The distributed optimizer and overlapped grad reduce are on in Phantora's run; ult-trainer's
  launchers turn the distributed optimizer's parameter gather off.

## Next: configurations where a real measurement exists

To say which tool is closer to reality, both must be run on a configuration that has been
measured. These exist already for the full 24-layer model with MTP 1, flash attention, TP 2,
DP 1, PP 1, micro-batch 1, 8 microbatches, on gpu01's two GPUs
(`results/qwen35_flash_sweep/phantora_vs_real_flash.csv`):

| Context length | Real (ms) | Phantora (ms) | Phantora vs real | Predictor (ms) | Predictor vs real |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 2651.774 | 2220.720 | -16.3% | not yet run | |
| 16,384 | 5716.638 | 4829.553 | -15.5% | not yet run | |
| 24,576 | 9405.486 | 8703.209 | -7.5% | not yet run | |

Asking Zhuocong for the predictor's number on these three is the cheapest way to get a
three-way comparison with ground truth. They are single-stage, so they test compute cost and
TP communication, not pipeline scheduling. The 2-GPU pipeline cases with real data use
reduced-depth presets (`0.8b-l4`, `0.8b-l12`), which the predictor's launcher does not accept
(it requires 24 decoder layers); a 24-layer TP 1, PP 2 real run at 8,192 would add a pipeline
case if it fits in memory.
