"""Side-by-side trace of the 1F1B schedule: Zhuocong's Megatron 0.19 function vs tests/p2p_overlap.py.

Runs each implementation in its own process (the two Megatron versions cannot share one) against
the same recording communicator, with compute stubbed, and requires the two event traces to be
identical for every stage: every P2P call with its arguments, every wait, every forward and
backward, grad-sync enable/disable and output deallocation, in order.

    REF_SRC=<his Megatron-LM tree> PORT_SRC=<megatron-core 0.16.0 source> \
        python3 tests/p2p_overlap_trace_check.py [max_stages] [max_microbatches]

REF_SRC: ult-trainer/Linus/Megatron-Bridge/3rdparty/Megatron-LM (commit c8678653 or later).
Checks overlap on and overlap off, PP 2..max_stages, 1..max_microbatches microbatches.
CPU only; needs torch.
"""
import json, os, subprocess, sys
from types import SimpleNamespace

SHAPE = (4, 1, 8)


def trace(impl, stages, microbatches, overlap):
    import contextlib
    import torch
    real_zeros = torch.zeros   # the schedule allocates a token counter on "cuda"
    torch.zeros = lambda *a, **k: real_zeros(*a, **{**k, "device": "cpu"} if k.get("device") == "cuda" else k)
    if impl == "port":
        import p2p_overlap as module
        module.is_pp_first_stage = lambda group: group.rank() == 0   # Megatron's helpers answer 0 / 1
        module.is_pp_last_stage = lambda group: group.rank() == group.size() - 1   # without torch.distributed
    else:
        try:
            import triton   # noqa: F401
        except ImportError:
            # 0.19 imports Triton for an unrelated MoE module; on a CPU-only host stand that one
            # module in (stubbing Triton itself breaks torch.compile's own import of it).
            from unittest import mock
            sys.modules["megatron.core.transformer.moe.ops.paged_stash"] = mock.MagicMock()
        from megatron.core.pipeline_parallel import schedules as module
    from megatron.core.enums import ModelType
    from megatron.core.process_groups_config import ProcessGroupCollection
    result = {}
    for stage in range(stages):
        events = []
        first, last = stage == 0, stage == stages - 1

        class Request:
            def __init__(self, name):
                self.name = name

            def wait(self):
                events.append("wait " + self.name)

        class Communicator:
            total_stages, current_stage = stages, stage
            is_pp_first_stage, is_pp_last_stage = first, last
            pp_group = SimpleNamespace(rank=lambda: stage, size=lambda: stages)
            posts = 0

            def tensor(self):
                return torch.ones(SHAPE)

            def recv_forward(self, shapes, is_first_stage):
                events.append(f"recv_forward first={bool(is_first_stage)}")
                return [None if is_first_stage else self.tensor()]

            def send_forward(self, output_tensor, is_last_stage):
                events.append(f"send_forward last={bool(is_last_stage)}")

            def recv_backward(self, shapes, is_last_stage):
                events.append(f"recv_backward last={bool(is_last_stage)}")
                return [None if is_last_stage else self.tensor()]

            def send_backward(self, input_tensor_grad, is_first_stage):
                events.append(f"send_backward first={bool(is_first_stage)}")

            def send_forward_recv_backward(self, output_tensor, shapes, is_last_stage):
                events.append(f"send_forward_recv_backward last={bool(is_last_stage)}")
                return [None if is_last_stage else self.tensor()]

            def send_backward_recv_forward(self, input_tensor_grad, shapes, is_first_stage):
                events.append(f"send_backward_recv_forward first={bool(is_first_stage)}")
                return [None if is_first_stage else self.tensor()]

            def post(self, call, send, recv, shape, overlap_p2p_comm):
                name = f"{call}#{self.posts}"
                self.posts += 1
                events.append(f"post {name} send={send is not None} recv={bool(recv)} "
                              f"shape={tuple(shape)} overlap={bool(overlap_p2p_comm)}")
                requests = {}
                if send is not None:
                    requests["send"] = Request(name + " send")
                if recv:
                    requests["recv"] = Request(name + " recv")
                return (self.tensor() if recv else None), requests

            def send_forward_recv_forward(self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm=False):
                return self.post("send_forward_recv_forward", output_tensor, recv_prev, tensor_shape, overlap_p2p_comm)

            def send_backward_recv_backward(self, input_tensor_grad, recv_next, tensor_shape, overlap_p2p_comm=False):
                return self.post("send_backward_recv_backward", input_tensor_grad, recv_next, tensor_shape, overlap_p2p_comm)

        @contextlib.contextmanager
        def no_sync():
            events.append("grad_sync disabled")
            yield
            events.append("grad_sync enabled")

        config = SimpleNamespace(
            overlap_p2p_comm=overlap, batch_p2p_comm=False, finalize_model_grads_func=None, timers=None,
            moe_paged_stash=False, no_sync_func=no_sync, grad_sync_func=lambda params: events.append("grad_sync_func"),
            num_microbatches_with_partial_activation_checkpoints=None, deallocate_pipeline_outputs=True,
            fine_grained_activation_offloading=False, calculate_per_token_loss=False, variable_seq_lengths=False)
        model = torch.nn.Linear(1, 1)
        model.config, model.model_type = config, ModelType.encoder_or_decoder
        communicator = Communicator()
        communicator.config = config

        def forward_step(*args, **kwargs):
            input_tensor = args[4]
            given = input_tensor[0] if isinstance(input_tensor, list) else input_tensor
            events.append(f"forward mb={kwargs['current_microbatch']} input_none={given is None} "
                          f"first_mb={kwargs['is_first_microbatch']} last_stage={bool(kwargs['is_last_stage'])}")
            return [torch.ones(SHAPE)], torch.tensor(1)

        def backward_step(input_tensor, output_tensor, output_tensor_grad, *rest):
            grad = output_tensor_grad[0] if isinstance(output_tensor_grad, list) else output_tensor_grad
            events.append(f"backward grad_none={grad is None}")
            return [None if first else torch.ones(SHAPE)]

        module.forward_step, module.backward_step = forward_step, backward_step
        module.get_tensor_shapes = lambda **kwargs: [SHAPE]
        module.deallocate_output_tensor = lambda out, flag=False: events.append(f"deallocate flag={bool(flag)}")
        group = SimpleNamespace(size=lambda: 1)
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = pg_collection.cp = pg_collection.dp_cp = group
        pg_collection.embd = pg_collection.pos_embd = None
        pg_collection.pp = communicator.pp_group
        try:
            module.forward_backward_pipelining_without_interleaving(
                forward_step_func=None, data_iterator=None, model=model, num_microbatches=microbatches,
                seq_length=4, micro_batch_size=1, p2p_communicator=communicator, pg_collection=pg_collection)
        except Exception as error:   # both sides must also fail alike
            events.append(f"raised {type(error).__name__}: {error}")
        result[stage] = events
    return result


def main():
    if os.environ.get("TRACE_IMPL"):
        cases = json.loads(os.environ["TRACE_CASES"])
        print("TRACE " + json.dumps([trace(os.environ["TRACE_IMPL"], *case) for case in cases]))
        return
    max_stages = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    max_microbatches = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    cases = [(stages, mbs, overlap) for overlap in (True, False) for stages in range(2, max_stages + 1)
             for mbs in range(1, max_microbatches + 1)]
    here = os.path.dirname(os.path.abspath(__file__))
    traces = {}
    for impl, source in (("reference", os.environ["REF_SRC"]), ("port", os.environ["PORT_SRC"])):
        env = dict(os.environ, TRACE_IMPL=impl, TRACE_CASES=json.dumps(cases), PYTHONPATH=os.pathsep.join([here, source]))
        run = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True)
        lines = [line for line in run.stdout.splitlines() if line.startswith("TRACE ")]
        if run.returncode or not lines:
            sys.exit(f"{impl} failed:\n{run.stderr[-3000:]}")
        traces[impl] = json.loads(lines[0][6:])
    different, events, raised = [], 0, 0
    for case, reference, port in zip(cases, traces["reference"], traces["port"]):
        for stage in reference:
            events += len(reference[stage])
            raised += any(e.startswith("raised") for e in reference[stage])
            if reference[stage] != port[stage]:
                different.append((case, stage, reference[stage], port[stage]))
    for case, stage, reference, port in different[:3]:
        index = next((i for i, (a, b) in enumerate(zip(reference, port)) if a != b), min(len(reference), len(port)))
        print(f"DIFFERENT stages={case[0]} microbatches={case[1]} overlap={case[2]} stage={stage} at event {index}:")
        print("  reference:", reference[max(0, index - 2):index + 3])
        print("  port:     ", port[max(0, index - 2):index + 3])
    stage_runs = sum(case[0] for case in cases)
    print(f"{len(cases)} cases, {stage_runs} stage runs, {events} reference events, "
          f"{raised} stage runs raising in the reference: {'IDENTICAL' if not different else str(len(different)) + ' DIFFERENT'}")
    sys.exit(bool(different))


if __name__ == "__main__":
    main()
