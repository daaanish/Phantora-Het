"""Event-order check of tests/p2p_overlap.py's overlapped 1F1B schedule (CPU, one process).

Port of Zhuocong Li's tests/unit_tests/training/test_non_interleaved_p2p_overlap.py
(Megatron-Bridge commit c8678653) to the Megatron Core 0.16.0 schedule. A recording fake
communicator stands in for P2P and compute is stubbed, so only the order of posts, waits and
compute is checked, for every stage of a PP-stage pipeline:

    PYTHONPATH=tests:<megatron-core 0.16.0 source> python3 tests/p2p_overlap_order_check.py [PP] [microbatches]
"""
import sys
from types import SimpleNamespace

import torch

real_zeros = torch.zeros   # the schedule allocates a token counter on "cuda"
torch.zeros = lambda *a, **k: real_zeros(*a, **{**k, "device": "cpu"} if k.get("device") == "cuda" else k)

import p2p_overlap
from megatron.core.enums import ModelType

SHAPE = (4, 1, 8)


class Request:
    def __init__(self, events, name):
        self.events, self.name = events, name

    def wait(self):
        self.events.append("wait " + self.name)


class Communicator:
    """Records every P2P call; returns waitable requests like the real communicators."""

    def __init__(self, config, stage, stages, events):
        self.config, self.events = config, events
        self.first, self.last = stage == 0, stage == stages - 1
        self.pp_group = SimpleNamespace(rank=lambda: stage, size=lambda: stages)
        self.fwd = self.bwd_recv = self.bwd_send = 0

    def recv_forward(self, shapes, is_first_stage):
        self.events.append("blocking recv_forward")
        return [None if is_first_stage else torch.ones(SHAPE)]

    def send_forward(self, output_tensor, is_last_stage):
        self.events.append("blocking send_forward")

    def send_forward_recv_forward(self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm=False):
        assert overlap_p2p_comm and tuple(tensor_shape) == SHAPE
        assert (output_tensor is None) == self.last
        name = f"forward {self.fwd}"
        self.fwd += 1
        self.events.append("post " + name)
        requests = {}
        if output_tensor is not None:
            requests["send_next"] = Request(self.events, name + " send")
        if recv_prev:
            requests["recv_prev"] = Request(self.events, name + " recv")
        return (torch.ones(SHAPE) if recv_prev else None), requests

    def send_backward_recv_backward(self, input_tensor_grad, recv_next, tensor_shape, overlap_p2p_comm=False):
        assert overlap_p2p_comm and tuple(tensor_shape) == SHAPE
        # The schedule alternates: gradient receive (a no-op post on the last stage), then send.
        is_receive = self.bwd_recv == self.bwd_send
        assert recv_next == (is_receive and not self.last)
        assert is_receive or (input_tensor_grad is None) == self.first
        assert not (is_receive and input_tensor_grad is not None)
        requests = {}
        if is_receive:
            name = f"backward_recv {self.bwd_recv}"
            self.bwd_recv += 1
            if recv_next:
                requests["recv_next"] = Request(self.events, name)
        else:
            name = f"backward_send {self.bwd_send}"
            self.bwd_send += 1
            if input_tensor_grad is not None:
                requests["send_prev"] = Request(self.events, name)
        self.events.append("post " + name)
        return (torch.ones(SHAPE) if recv_next else None), requests


def run_stage(stage, stages, microbatches):
    events = []
    config = SimpleNamespace(
        overlap_p2p_comm=True, batch_p2p_comm=False, finalize_model_grads_func=None, timers=None,
        no_sync_func=None, grad_sync_func=None, num_microbatches_with_partial_activation_checkpoints=None,
        deallocate_pipeline_outputs=False, fine_grained_activation_offloading=False,
        calculate_per_token_loss=False)
    model = torch.nn.Linear(1, 1)
    model.config, model.model_type = config, ModelType.encoder_or_decoder
    communicator = Communicator(config, stage, stages, events)
    count = dict(forward=0, backward=0)

    def forward_step(*args, **kwargs):
        events.append(f"compute forward {count['forward']}")
        count["forward"] += 1
        return [torch.ones(SHAPE)], 0

    def backward_step(input_tensor, output_tensor, output_tensor_grad, model_type, config):
        assert isinstance(output_tensor_grad, list) and len(output_tensor_grad) == 1
        assert (output_tensor_grad[0] is None) == communicator.last
        events.append(f"compute backward {count['backward']}")
        count["backward"] += 1
        return [None if communicator.first else torch.ones(SHAPE)]

    p2p_overlap.forward_step, p2p_overlap.backward_step = forward_step, backward_step
    p2p_overlap.get_tensor_shapes = lambda **kwargs: [SHAPE]
    # Megatron's helpers answer 0 / 1 when torch.distributed is not initialised
    p2p_overlap.is_pp_first_stage = lambda group: group.rank() == 0
    p2p_overlap.is_pp_last_stage = lambda group: group.rank() == group.size() - 1
    group = SimpleNamespace(size=lambda: 1)
    pg_collection = SimpleNamespace(tp=group, cp=group, embd=None, pos_embd=None, pp=communicator.pp_group, dp_cp=group)
    p2p_overlap.forward_backward_pipelining_without_interleaving(
        forward_step_func=None, data_iterator=None, model=model, num_microbatches=microbatches,
        seq_length=4, micro_batch_size=1, p2p_communicator=communicator, pg_collection=pg_collection)
    return events, count


def check_stage(stage, stages, microbatches):
    events, count = run_stage(stage, stages, microbatches)
    at = events.index
    warmup = min(stages - stage - 1, microbatches)
    steady = microbatches - warmup
    assert count == dict(forward=microbatches, backward=microbatches), count
    assert events.count("blocking send_forward") == warmup
    waits = [e for e in events if e.startswith("wait ")]
    assert len(waits) == len(set(waits)), "a request was waited twice"
    for k in range(steady):   # k-th steady-state iteration
        last_iteration = k == steady - 1
        order = [at(f"compute forward {warmup + k}"), at(f"post forward {k}"), at(f"post backward_recv {k}")]
        if stage < stages - 1:
            order.append(at(f"wait backward_recv {k}"))
        order += [at(f"compute backward {k}"), at(f"post backward_send {k}")]
        if stage < stages - 1:
            order.append(at(f"wait forward {k} send"))
        if stage > 0 and not last_iteration:
            order.append(at(f"wait forward {k} recv"))
        if not last_iteration:
            order.append(at(f"compute forward {warmup + k + 1}"))
        assert order == sorted(order), (stage, k, events)
    for k in range(steady, microbatches):   # cooldown
        order = [at(f"post backward_recv {k}"), at(f"wait backward_recv {k}"),
                 at(f"compute backward {k}"), at(f"post backward_send {k}")]
        assert order == sorted(order), (stage, k, events)
    if stage > 0:   # gradient sends are waited only at the very end, in order
        tail = [f"wait backward_send {k}" for k in range(microbatches)]
        assert events[-microbatches:] == tail, events
    else:
        assert not any(e.startswith("wait backward_send") for e in events)
    return events


if __name__ == "__main__":
    stages = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    microbatches = [int(sys.argv[2])] if len(sys.argv) > 2 else [1, 2, 4, 8]
    for mbs in microbatches:
        for stage in range(stages):
            events = check_stage(stage, stages, mbs)
            print(f"pp={stages} stage={stage} mbs={mbs}: OK ({len(events)} events)")
