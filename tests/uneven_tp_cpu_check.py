"""Multi-process CPU check of uneven_tp.py against real Megatron Core 0.16.0 (no GPU, no Phantora).

Spawns one process per rank on the gloo backend, builds the per-stage TP groups with
initialize_uneven_model_parallel, runs Megatron's 1F1B schedule over a one-parameter stage model
through the uneven-TP boundary communicator, and checks every rank's groups, received
activations and gradient against the topology.

    PORT=29500 PYTHONPATH=tests:<megatron-core 0.16.0 source> python3 tests/uneven_tp_cpu_check.py 2,1,2 1 4

Arguments: stage TP sizes, DP, microbatches (default 4), then optional mode words:
  overlap   run tests/p2p_overlap.py's schedule with overlap_p2p_comm=True, batch_p2p_comm=False
            (default: Megatron's own schedule, blocking P2P)
  ported    run tests/p2p_overlap.py's schedule with overlap off (must equal the stock schedule)
  stock     use Megatron's own P2PCommunicator instead of the uneven-TP one (needs all stage TP 1)
Needs torch (CPU build is enough).
A first/last stage TP mismatch (e.g. 1,2) reports disagreeing embedding groups: expected, and the
reason tied embeddings are rejected for such layouts.
"""
import json, os, subprocess, sys
from types import SimpleNamespace

def worker():
    import torch, torch.distributed as dist
    from uneven_tp import Topology, initialize_uneven_model_parallel, make_p2p_communicator, parse_stage_tp
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    stage_tp, dp, mbs = parse_stage_tp(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    modes = set(sys.argv[4:])
    overlap = "overlap" in modes
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{os.environ['PORT']}", rank=rank, world_size=world)
    from megatron.core import parallel_state as ps
    topology = Topology.from_stage_tp(stage_tp, dp)
    initialize_uneven_model_parallel(topology, create_gloo_process_groups=False)
    ranks = dist.get_process_group_ranks
    embd = ps.get_embedding_group(check_initialized=False)
    info = dict(rank=rank, stage=ps.get_pipeline_model_parallel_rank(), pp_size=ps.get_pipeline_model_parallel_world_size(),
                tp=ranks(ps.get_tensor_model_parallel_group()), tp_size=ps.get_tensor_model_parallel_world_size(),
                tp_rank=ps.get_tensor_model_parallel_rank(),
                dp=ranks(ps.get_data_parallel_group()), dp_cp=ranks(ps.get_data_parallel_group(with_context_parallel=True)),
                pp=ranks(ps.get_pipeline_model_parallel_group()), mp=ranks(ps.get_model_parallel_group()),
                tp_dp=ranks(ps.get_tensor_and_data_parallel_group()),
                embd=ranks(embd) if embd is not None else None,
                first=ps.is_pipeline_first_stage(), last=ps.is_pipeline_last_stage())
    pp = topology.pipeline_parallel_size
    if pp > 1:
        torch.cuda.current_device = lambda: "cpu"
        real_zeros = torch.zeros   # the schedule allocates a token counter on "cuda"
        torch.zeros = lambda *a, **k: real_zeros(*a, **{**k, "device": "cpu"} if k.get("device") == "cuda" else k)
        from megatron.core.enums import ModelType
        from megatron.core.transformer.transformer_config import TransformerConfig
        if overlap or "ported" in modes:
            from p2p_overlap import forward_backward_pipelining_without_interleaving
        else:
            from megatron.core.pipeline_parallel.schedules import forward_backward_pipelining_without_interleaving
        config = TransformerConfig(num_layers=pp, hidden_size=8, num_attention_heads=8,
                                   tensor_model_parallel_size=topology.tp_size_of(rank),
                                   pipeline_model_parallel_size=pp, pipeline_dtype=torch.float32,
                                   deallocate_pipeline_outputs=False,
                                   **(dict(overlap_p2p_comm=True, batch_p2p_comm=False) if overlap else
                                      dict(batch_p2p_comm=False) if "stock" in modes else {}))
        class Stage(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config, self.model_type = config, ModelType.encoder_or_decoder
                self.w = torch.nn.Parameter(torch.tensor(1.5))
                self.input_tensor = None
            def set_input_tensor(self, tensor):
                self.input_tensor = tensor[0] if isinstance(tensor, list) else tensor
            def forward(self):
                x = torch.ones(4, 1, 8) if info["first"] else self.input_tensor
                return x * self.w
        model = Stage()
        seen = []
        def forward_step(data_iterator, model):
            out = model()
            if not info["first"]:
                seen.append(float(model.input_tensor.mean()))
            return out, lambda output: (output.mean(), {"loss": output.mean().detach()})
        comm, pgc = make_p2p_communicator(topology, config)
        schedule_groups = {} if "stock" in modes else dict(p2p_communicator=comm, pg_collection=pgc)
        losses = forward_backward_pipelining_without_interleaving(
            forward_step_func=forward_step, data_iterator=iter(range(10 ** 6)), model=model,
            num_microbatches=mbs, seq_length=4, micro_batch_size=1, forward_only=False,
            **schedule_groups)
        info.update(grad=float(model.w.grad), seen=sorted(set(round(v, 6) for v in seen)),
                    losses=len(losses), send_next=list(comm.send_next_ranks), send_prev=list(comm.send_prev_ranks))
    print("INFO " + json.dumps(info), flush=True)
    ps.destroy_model_parallel(); dist.destroy_process_group()

def parent():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from uneven_tp import Topology, parse_stage_tp
    stage_tp, dp = parse_stage_tp(sys.argv[1]), int(sys.argv[2])
    mbs = sys.argv[3] if len(sys.argv) > 3 else "4"
    topology = Topology.from_stage_tp(stage_tp, dp)
    world, pp = topology.world_size, topology.pipeline_parallel_size
    modes = sys.argv[4:]
    if set(modes) - {"overlap", "ported", "stock"}: sys.exit(f"unknown mode in {modes}")
    if "stock" in modes and set(stage_tp) != {1}: sys.exit("stock needs every stage TP to be 1")
    procs = [subprocess.Popen([sys.executable, __file__, sys.argv[1], sys.argv[2], mbs, *modes],
                              env=dict(os.environ, RANK=str(r), WORLD_SIZE=str(world), WORKER="1"),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for r in range(world)]
    infos, failed = {}, False
    for r, p in enumerate(procs):
        try:
            out, err = p.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            for q in procs: q.kill()
            print(f"TIMEOUT (deadlock?) waiting for rank {r}"); sys.exit(2)
        if p.returncode:
            failed = True; print(f"rank {r} failed:\n{err[-1500:]}")
        for line in out.splitlines():
            if line.startswith("INFO "):
                infos[r] = json.loads(line[5:])
    if failed or len(infos) != world: sys.exit(1)
    def group_of(groups, r): return next(g for g in groups if r in g)
    errors = []
    def check(r, name, got, want):
        if got != want: errors.append(f"rank {r} {name}: got {got}, want {want}")
    last = pp - 1
    for r in range(world):
        i, s = infos[r], topology.stage_of(r)
        check(r, "stage", i["stage"], s); check(r, "pp_size", i["pp_size"], pp)
        check(r, "tp", i["tp"], group_of(topology.tp_groups(), r)); check(r, "tp_size", i["tp_size"], topology.tp_size_of(r))
        check(r, "tp_rank", i["tp_rank"], topology.coordinates[r][2])
        check(r, "dp", i["dp"], group_of(topology.dp_groups(), r)); check(r, "dp_cp", i["dp_cp"], i["dp"])
        check(r, "mp", i["mp"], group_of(topology.model_parallel_groups(), r))
        check(r, "tp_dp", i["tp_dp"], group_of(topology.stage_groups(), r))
        check(r, "pp member", r in i["pp"] and i["pp"] in topology.pipeline_lanes() and i["pp"].index(r) == s, True)
        check(r, "first/last", (i["first"], i["last"]), (s == 0, s == last))
        if pp > 1:
            if s in (0, last):
                lanes = [l for l in topology.pipeline_lanes() if r in l]
                check(r, "embd", i["embd"] in [[l[0], l[-1]] for l in lanes], True)
            else:
                check(r, "embd", i["embd"], None)
            check(r, "grad", round(i["grad"], 4), round(1.5 ** (pp - 1), 4))
            check(r, "seen", i["seen"], [] if s == 0 else [round(1.5 ** s, 6)])
            check(r, "losses", i["losses"], int(mbs) if s == last else 0)
    # embedding peers must agree on their group
    if pp > 1:
        for r in range(world):
            for peer in infos[r]["embd"] or []:
                check(r, f"embd agrees with {peer}", infos[peer]["embd"], infos[r]["embd"])
    print(f"stage_tp={stage_tp} dp={dp} world={world} mbs={mbs} mode={'+'.join(modes) or 'blocking'}:", "OK" if not errors else "FAIL")
    for e in errors: print("  " + e)
    sys.exit(bool(errors))

if __name__ == "__main__":
    worker() if os.environ.get("WORKER") else parent()
