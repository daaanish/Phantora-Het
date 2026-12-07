#!/usr/bin/env python3
"""Write a gpu01/run.sh --cluster file from one of Zhuocong's planner outputs (gpu-ip plan JSON).

usage: plan_cluster.py <plan.json> <name> --intra-gb-s X --inter-gb-s Y [--source TEXT] > cluster.json

The plan gives, per pipeline stage and data-parallel replica, the node that holds it
(stage_assignments[s].node_ids[r]). Global ranks are numbered stage-major, then replica, then
TP rank (tests/uneven_tp.py), so each (stage, replica) is tp_degree consecutive ranks.

Rates: his network files hold [latency_s, bandwidth_GB/s] and his predictor divides payload
bytes by 1024^3 (dp_1f1b_sailor.py), so GB/s is read as GiB/s: Gbit/s = GB/s * 8 * 1.073741824.
The latency is not used: Phantora's network model has no link latency.

Also prints the run.sh layout options for the plan on stderr. A plan stage lists entries 0..26:
0 is the embedding, 1..24 the decoder layers, 25 and 26 the final norm / MTP / output.
"""
import argparse, json, sys

parser = argparse.ArgumentParser()
parser.add_argument("plan"); parser.add_argument("name")
parser.add_argument("--intra-gb-s", type=float, required=True)
parser.add_argument("--inter-gb-s", type=float, required=True)
parser.add_argument("--source", default="")
args = parser.parse_args()

plan = json.load(open(args.plan))
stages = plan["stage_assignments"]
dp = plan["pipeline_parallel"]["dp_degree"]
capacity = {node["node_id"]: node["gpu_count"] for node in plan["nodes"]}
order, used, rank_nodes = [], {}, []
for stage in stages:
    assert len(stage["node_ids"]) == dp, "one node per replica expected"
    for replica in range(dp):
        node = stage["node_ids"][replica]
        assert "gpu_ids" not in stage or len(stage["gpu_ids"][replica]) == stage["tp_degree"]   # Sailor plans list no GPU ids
        if node not in order:
            order.append(node)
        used[node] = used.get(node, 0) + stage["tp_degree"]
        rank_nodes += [order.index(node)] * stage["tp_degree"]
assert all(used[node] <= capacity[node] for node in used), "a node holds more ranks than it has GPUs"
gib = 8 * 1.073741824
json.dump(dict(
    name=args.name, plan_file=args.plan.split("/")[-1], source=args.source,
    intra_node_gb_s=args.intra_gb_s, inter_node_gb_s=args.inter_gb_s,
    intra_node_gbit_s=round(args.intra_gb_s * gib, 6), inter_node_gbit_s=round(args.inter_gb_s * gib, 6),
    unit_note="GB/s read as GiB/s (x 8 x 1.073741824 = Gbit/s); link latency not modelled",
    nodes=order, gpus_used_per_node=[used[node] for node in order], rank_nodes=rank_nodes), sys.stdout, indent=1)
print()
layers = [len([layer for layer in stage["layers"] if 1 <= layer <= 24]) for stage in stages]
tps = [stage["tp_degree"] for stage in stages]
mb = plan["data_parallel_schedule"]["num_microbatches_per_replica"] if "data_parallel_schedule" in plan else [plan["workload"]["global_batch_size"]]
print(f"{args.name}: --stage-tp {','.join(map(str, tps))} --stage-layers {','.join(map(str, layers))} --pp {len(stages)} --dp {dp} "
      f"--ga {mb[0]} (microbatches per replica {mb}); nodes {order} hold {[used[n] for n in order]} ranks; "
      f"estimated_makespan {plan['metrics']['estimated_makespan']}", file=sys.stderr)
