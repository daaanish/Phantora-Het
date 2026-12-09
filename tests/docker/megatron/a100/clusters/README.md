# A100 cluster files (`gpu01/run.sh --cluster`)

Each file places the ranks of one of Zhuocong's plans on simulated nodes and fixes the two network
rates. All are written by `../plan_cluster.py`; every file used by a row of
`results/qwen35_a100_plans/runs.csv` is here (until 2026-12-09 most existed only on gpu01).

Intra-node rate is 244.45 GB/s per flow in every file. The files differ in the **inter-node rate**:

| Inter-node rate | Files | Status |
|---|---|---|
| 15.74928 GB/s node link (8 x 1.96866, his TP 8 -> TP 8 entry as a per-transfer rate, 8 transfers at once) | `a100-{b,o,s}-nN-pairs`, `a100-nN-inter8pairs` | **current model** (rates are per transfer, confirmed 2026-12-07) |
| 244.45 GB/s (inter-node as fast as intra-node) | `a100-{o,s}-nN-fast`, `a100-nN-interfast` | lower bound only, not a candidate model |
| 3.36 GB/s (his TP 1 -> TP 1 entry as the whole node link) | `a100-nN`, `a100-1node-Kgpu` | superseded; kept because earlier rows used them |

Prefixes: `b` = GPU-IP no-overlap plan, `o` = GPU-IP overlap plan, `s` = Sailor heuristic plan.

Things that look inconsistent but are intended, or are known gaps:

- `a100-nN-inter8pairs` / `-interfast` (N = 3, 4, 5) hold the same placement and rates as
  `a100-b-nN-pairs` / `-fast` would; they were written first under the older name, and their
  `source` text says "per-pair" where later files say "per-transfer". Same model.
- `a100-n40` and `a100-b-n40-pairs` place 256 ranks on 32 nodes: the 40-node plan leaves 8 nodes unused.
- `a100-n30` and `a100-b-n30-pairs` have 12 nodes holding 4 ranks (one TP 4 replica each).
- Plans for 10 nodes and more exist only as GPU-IP no-overlap (`b`); there is no `o` or `s` file to make.
- Sailor 6 and 7 node plans (DP 3, microbatches 11/11/10) have no file: the launcher takes equal splits only.
- The node link uses one rate for every boundary. It matches his file only where 8 transfers cross
  a TP 8 -> TP 8 boundary; boundaries with a TP 4 stage are an open question
  (see `results/qwen35_a100_plans/README.md`, "Open").
