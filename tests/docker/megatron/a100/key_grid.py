#!/usr/bin/env python3
"""Print the gpu01/run.sh discovery commands whose missing keys make up the A100 key list.

Every command is GPU-free (--stages discovery) against an empty database, so each run lists
every key it needs. union_keys.py merges the lists. All runs: Qwen3.5-0.8B, preset 0.8b
(24 decoder layers, 18 GDN + 6 gated full attention), MTP 1, micro-batch 1, flash attention.

usage: key_grid.py <base-db> [--plans DIR] [--loss te|unf|both] [--prefix P] [--extra FLAGS]
  prints one command per line
  --plans DIR   Zhuocong's planner output (gpu-ip/output_plan); adds each A100 plan's stages
  --loss        which loss runs of part A to print (default both)
  --prefix P    run-name prefix (default a100k)
  --extra FLAGS run.sh flags appended to every command, e.g. "--lazy-nccl-init --ult-loop"
<base-db> is an empty database for a first key list, or an existing database of the target GPU:
then each run lists only the keys that database lacks (second A100 session, 2026-12-07).

Part A, context-dependent keys: every context length x TP x loss, once at PP 1 DP 1 and once
at PP 2 DP 2 (adds pipeline P2P and data-parallel keys).
Part B, optimizer keys: the optimizer's keys name every parameter tensor of a stage, so they
depend on the stage's layers and TP but not on the context length. Run at context 2,048:
even splits for PP 3, 4, 6, 8, 12 at every TP, and with --plans every stage of his plans.
A split outside this list can still miss optimizer keys (a few per new stage).
"""
import argparse, glob, json, os

parser = argparse.ArgumentParser()
parser.add_argument("empty_db")
parser.add_argument("--plans")
parser.add_argument("--loss", choices=("te", "unf", "both"), default="both")
parser.add_argument("--prefix", default="a100k")
parser.add_argument("--extra", default="")
args = parser.parse_args()

CONTEXTS = (2048, 8192, 16384, 32768, 65536, 131072)   # the lengths Zhuocong's profiles exist for
TPS = (1, 2, 4, 8)
VRAM = 4000000   # key discovery only: large enough that no simulated allocation fails
seen, lines = set(), []


def run(name, seq, loss, tp=None, pp=1, dp=1, stage_tp=None, stage_layers=None):
    key = (seq, loss, tp, pp, dp, stage_tp, stage_layers)
    if key in seen:
        return
    seen.add(key)
    parts = [f"run.sh {args.prefix}-{name}", "--preset 0.8b", f"--seq {seq}", f"--pp {pp}", f"--dp {dp}",
             "--stages discovery", f"--base-db {args.empty_db}", f"--vram-mib {VRAM}", "--sim-log info"]
    parts.append(f"--stage-tp {','.join(map(str, stage_tp))}" if stage_tp else f"--tp {tp}")
    if stage_layers:
        parts.append(f"--stage-layers {','.join(map(str, stage_layers))}")
    if loss == "te":
        parts.append("--te-ce")
    if args.extra:
        parts.append(args.extra)
    lines.append(" ".join(parts))


for seq in CONTEXTS:
    k = f"k{seq // 1024}"
    for tp in TPS:
        for loss in (("te", "unf") if args.loss == "both" else (args.loss,)):
            run(f"{k}-tp{tp}-pp1dp1-{loss}", seq, loss, tp=tp)
            run(f"{k}-tp{tp}-pp2dp2-{loss}", seq, loss, tp=tp, pp=2, dp=2)
for pp in (3, 4, 6, 8, 12):
    for tp in TPS:
        run(f"opt-tp{tp}-pp{pp}", 2048, "te", tp=tp, pp=pp)

if args.plans:
    # A plan stage lists entries 0..26: 0 is the embedding, 1..24 the decoder layers, 25 and 26
    # the final norm / MTP / output. The 0.8B presets tie embeddings, and our uneven-TP port
    # needs the first and last stage at the same TP, so a plan whose ends differ is covered by
    # two runs, one per end TP, with the middle stages unchanged.
    for path in sorted(glob.glob(os.path.join(args.plans, "*.json"))):
        plan = json.load(open(path))
        if plan.get("workload", {}).get("model_name") != "Qwen3.5-0.8B" or "stage_assignments" not in plan:
            continue
        stages = sorted(plan["stage_assignments"], key=lambda s: s["stage_id"])
        layers = tuple(sum(1 for i in s["layers"] if 1 <= i <= 24) for s in stages)
        tps = tuple(s["tp_degree"] for s in stages)
        if sum(layers) != 24 or min(layers) < 1 or len(stages) < 2:
            continue
        for end in {tps[0], tps[-1]}:
            stage_tp = (end,) + tps[1:-1] + (end,)
            tag = "-".join(f"{t}x{n}" for t, n in zip(stage_tp, layers))
            if len(set(stage_tp)) == 1:
                run(f"plan-{tag}", 2048, "te", tp=end, pp=len(stages), stage_layers=layers)
            else:
                run(f"plan-{tag}", 2048, "te", pp=len(stages), stage_tp=stage_tp, stage_layers=layers)
        if tps[0] != tps[-1]:
            # Since 2026-12-05 the plan itself runs: embeddings are untied when the end stages differ
            # in TP, which changes the first and last stage's parameters and so their optimizer keys.
            tag = "-".join(f"{t}x{n}" for t, n in zip(tps, layers))
            run(f"planx-{tag}", 2048, "te", pp=len(stages), stage_tp=tps, stage_layers=layers)
            run(f"planx-{tag}-k128", 131072, "te", pp=len(stages), stage_tp=tps, stage_layers=layers)
print("\n".join(lines))
