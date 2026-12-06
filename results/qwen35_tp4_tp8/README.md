# Qwen3.5-0.8B at TP 4 and TP 8 (started 2026-12-05)

Purpose: Zhuocong's A100 plans (context 131,072) use TP 4 and TP 8 on every plan. Until
2026-12-05 Phantora-Het rejected TP above 2 for this model.

Status: both sizes simulate. There is no real-GPU run at TP above 2 (gpu01 has two GPUs), so
nothing here says how close the simulated times are.

## What blocked it and what changed

Qwen3.5-0.8B has 8 attention heads in 2 key-value groups.

1. `tests/qwen_hybrid_config.py` required `num_query_groups` divisible by TP. Megatron's
   `SelfAttention` supports TP above the group count itself: each rank all-gathers the QKV
   projection across the TP group, keeps one KV group and its own heads / TP query heads.
   The config now requires TP to be a multiple of the group count in that case (commit `4755def`).
2. With `attention_output_gate` (which the gated full-attention layers use) Megatron Core
   0.16.0 slices the query to the rank's heads but not the gate, and fails in
   `_apply_output_gate` (run `20261205-194628-tp4chk-24-k8-te-4755def3`: shape `[8192, 1, 512]`
   invalid for 8,388,608 elements). ult-trainer's vendored Megatron 0.19 slices the gate the
   same way as the query. `install_gate_replication_backport` in `tests/qwen_hybrid_model.py`
   applies that slice (commit `0166122`). It does nothing when TP is at most the group count,
   so earlier runs are unaffected.

Unit tests: `test_qwen_hybrid_config`, `test_qwen_hybrid_model` (33 pass in the gpu01 image).

## First simulated runs (2026-12-05)

Qwen3.5-0.8B, preset `0.8b` (24 decoder layers: 18 GDN + 6 gated full attention), MTP 1,
flash attention, context length 8,192, micro-batch 1, 8 microbatches per step (global batch 8),
PP 1, DP 1, Transformer Engine fused cross-entropy, blocking P2P. gpu01
(RTX PRO 6000 Blackwell) timing database, base
`runs/20261130-170746-pp2te-24-overlap-763d7840/db`; each run profiled its missing keys on
gpu01's GPU 0. Commit `0166122`. Step time = mean of iterations 2 to 4, slowest rank.

| TP | GPUs | Context | Phantora step (ms) | Keys profiled (added) | Real step | Run (gpu01 `~/Phantora/runs/`) |
|---:|---:|---:|---:|---|---|---|
| 4 | 4 | 8,192 | 1681.311 | 135 (121) | none | `20261205-195004-tp4chk-24-k8-te-01661224` |
| 8 | 8 | 8,192 | 1523.307 | 147 (133) | none | `20261205-195654-tp8chk-24-k8-te-01661224` |

Both replays exit 0 with 14 missing compute keys, the same 14 zero-time keys (same-dtype
`ConvDType`, `Dropout` p = 0) every replay has. Not checked yet: how the extra all-gather is
charged, per-operation attribution, and uneven TP mixing 4 and 8 with other sizes.
