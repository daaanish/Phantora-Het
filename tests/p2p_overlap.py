"""Megatron Core 0.16.0's non-interleaved 1F1B schedule with overlapped pipeline P2P.

Megatron stays the stock 0.16.0 wheel, whose forward_backward_pipelining_without_interleaving
raises on config.overlap_p2p_comm. This is that function (megatron/core/pipeline_parallel/
schedules.py, 0.16.0) with Zhuocong Li's overlap change re-applied onto it: commit c8678653
"feat(training): support non-interleaved P2P overlap" in Purdue-ISL/Megatron-Bridge's vendored
Megatron-LM 0.19.

With config.overlap_p2p_comm False every statement is the stock 0.16.0 one. With it True
(requires batch_p2p_comm False), steady state and cooldown post their P2P without waiting:

    forward compute
    post: send activation to next stage, receive next activation from previous stage
    post: receive gradient from next stage;  wait for it
    backward compute                       <- the forward send/receive is in flight here
    post: send gradient to previous stage  (waited once, after cooldown)
    wait: forward send/receive

Warmup and the first steady-state receive stay blocking, as in his version.

Works with the stock P2PCommunicator and with uneven_tp.UnevenP2PCommunicator: both return
waitable requests from send_forward_recv_forward / send_backward_recv_backward when
overlap_p2p_comm=True.
"""
import contextlib
from typing import Callable, Iterator, List, Optional, Union

import torch

from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import (
    CudaGraphScope,
    backward_step,
    check_first_val_step,
    clear_embedding_activation_buffer,
    create_cudagraphs,
    deallocate_output_tensor,
    finish_embedding_wgrad_compute,
    forward_step,
    get_tensor_shapes,
    off_interface,
)
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_model_config, get_model_type


def get_single_pipeline_tensor(tensor_or_tensors, operation):
    """Return the only pipeline tensor used by the overlapped schedule."""
    if not isinstance(tensor_or_tensors, list):
        return tensor_or_tensors
    if len(tensor_or_tensors) != 1:
        raise ValueError(
            f"Non-interleaved P2P overlap expected one tensor for {operation}, "
            f"but received {len(tensor_or_tensors)}"
        )
    return tensor_or_tensors[0]


def wait_p2p_requests(*request_groups):
    """Wait for one or more asynchronous P2P request groups (request, dict or list of them)."""

    def wait_request_group(request_group):
        if not request_group:
            return
        if hasattr(request_group, "wait"):
            request_group.wait()
            return
        requests = request_group.values() if isinstance(request_group, dict) else request_group
        for request in requests:
            wait_request_group(request)

    for request_group in request_groups:
        wait_request_group(request_group)


def forward_backward_pipelining_without_interleaving(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    force_all_reduce: Optional[bool] = False,
):
    """Run non-interleaved 1F1B schedule, with communication between pipeline
    stages. Returns dictionary with losses if the last stage, empty dict otherwise."""

    if isinstance(model, list):
        assert (
            len(model) == 1
        ), "non-interleaved pipeline-parallel schedule does not support model chunking"
        model = model[0]
    if isinstance(data_iterator, list):
        assert (
            len(data_iterator) == 1
        ), "non-interleaved pipeline-parallel schedule does not support model chunking"
        data_iterator = data_iterator[0]

    config = get_model_config(model)
    # (0.16.0 raises here on config.overlap_p2p_comm; the overlap path is below.)

    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        embd_group = parallel_state.get_embedding_group(check_initialized=False)
        pos_emb_group = parallel_state.get_position_embedding_group(check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()

        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = pp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
    elif p2p_communicator is not None and pg_collection is not None:
        model_type = get_model_type(model)
        assert model_type != ModelType.encoder_and_decoder, (
            "encoder PP stages not yet supported when passing custom process groups. "
            "support coming soon!"
        )
        assert hasattr(p2p_communicator, 'config'), "p2p_communicator must have a config"
        assert hasattr(pg_collection, 'tp'), "pg_collection must have tp_group"
        assert hasattr(pg_collection, 'cp'), "pg_collection must have cp_group"
        assert hasattr(pg_collection, 'embd'), "pg_collection must have a embd (may be None)"
        assert hasattr(pg_collection, 'pos_embd'), "pg_collection must have a pos_embd (may be None)"
        assert hasattr(pg_collection, 'pp'), "pg_collection must have pp_group"
        assert hasattr(pg_collection, 'dp_cp'), "pg_collection must have dp_cp_group"
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
    else:
        raise ValueError(
            "Invalid combination of p2p_communicator, pg_collection "
            "provide none or provide all the process groups"
        )

    first_stage = is_pp_first_stage(p2p_communicator.pp_group)
    last_stage = is_pp_last_stage(p2p_communicator.pp_group)

    # Needed only when gradients are finalized in M-Core
    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(config, model, last_stage)

    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)

    # Disable async grad reductions
    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        """Disable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        """Enable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    # Compute number of warmup microbatches.
    num_warmup_microbatches = (
        p2p_communicator.pp_group.size() - p2p_communicator.pp_group.rank() - 1
    )
    num_warmup_microbatches = min(num_warmup_microbatches, num_microbatches)
    num_microbatches_remaining = num_microbatches - num_warmup_microbatches

    # Checkpoint the activations of partial Transformer layers in a number of micro-batches
    # within the maximum outstanding micro-batch backpropagations (see stock schedule).
    max_outstanding_backprops = None
    if config.num_microbatches_with_partial_activation_checkpoints is not None:
        max_outstanding_backprops = num_warmup_microbatches + 1

    model_type = get_model_type(model)

    rank = p2p_communicator.pp_group.rank()
    recv_tensor_shapes = get_tensor_shapes(
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
        tp_group=tp_group,
        cp_group=cp_group,
    )
    send_tensor_shapes = get_tensor_shapes(
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
        tp_group=tp_group,
        cp_group=cp_group,
    )
    if adjust_tensor_shapes_fn is not None:
        recv_tensor_shapes, send_tensor_shapes = adjust_tensor_shapes_fn(
            recv_tensor_shapes, send_tensor_shapes
        )

    overlap = bool(config.overlap_p2p_comm) and not forward_only
    if config.overlap_p2p_comm:
        if config.batch_p2p_comm:
            raise ValueError("overlap_p2p_comm requires batch_p2p_comm=False")
        if len(recv_tensor_shapes) != 1 or len(send_tensor_shapes) != 1:
            raise ValueError(
                "Non-interleaved P2P overlap currently supports exactly one pipeline tensor"
            )
        if recv_tensor_shapes[0] != send_tensor_shapes[0]:
            raise ValueError(
                "Non-interleaved P2P overlap requires matching receive and send tensor shapes"
            )

    def post_backward_recv():
        """Post the receive of the next stage's gradient; returns ([grad], handles)."""
        output_tensor_grad, handles = p2p_communicator.send_backward_recv_backward(
            input_tensor_grad=None,
            recv_next=not last_stage,
            tensor_shape=send_tensor_shapes[0],
            overlap_p2p_comm=True,
        )
        return [output_tensor_grad], handles

    def post_backward_send(input_tensor_grad):
        """Post the send of this stage's input gradient; returns its handles (not waited)."""
        _, handles = p2p_communicator.send_backward_recv_backward(
            input_tensor_grad=(
                None
                if first_stage
                else get_single_pipeline_tensor(input_tensor_grad, "backward send")
            ),
            recv_next=False,
            tensor_shape=send_tensor_shapes[0],
            overlap_p2p_comm=True,
        )
        return handles

    # Input, output tensors only need to be saved when doing backward passes
    input_tensors = None
    output_tensors = None
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    if not forward_only:
        input_tensors = []
        output_tensors = []
    forward_data_store = []

    # Run warmup forward passes.
    for i in range(num_warmup_microbatches):
        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                i % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        input_tensor = p2p_communicator.recv_forward(recv_tensor_shapes, first_stage)
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=pg_collection.cp.size(),
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            is_first_microbatch=check_first_val_step(first_val_step, forward_only, i == 0),
            current_microbatch=i,
            is_last_stage=last_stage,
        )
        p2p_communicator.send_forward(output_tensor, last_stage)
        total_num_tokens += num_tokens

        if not forward_only:
            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            deallocate_output_tensor(output_tensor[0], config.deallocate_pipeline_outputs)

    # Before running 1F1B, need to receive first forward tensor.
    # If all microbatches are run in warmup / cooldown phase, then no need to
    # receive this tensor here.
    if num_microbatches_remaining > 0:
        input_tensor = p2p_communicator.recv_forward(recv_tensor_shapes, first_stage)

    pending_backward_send_handles = []

    # Run 1F1B in steady state.
    for i in range(num_microbatches_remaining):
        last_iteration = i == (num_microbatches_remaining - 1)

        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                (i + num_warmup_microbatches) % max_outstanding_backprops
            ) >= config.num_microbatches_with_partial_activation_checkpoints
        else:
            checkpoint_activations_microbatch = None

        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=pg_collection.cp.size(),
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, (i == 0) and (num_warmup_microbatches == 0)
            ),
            current_microbatch=i + num_warmup_microbatches,
            is_last_stage=last_stage,
        )
        total_num_tokens += num_tokens

        if forward_only:
            p2p_communicator.send_forward(output_tensor, last_stage)
            if not last_iteration:
                input_tensor = p2p_communicator.recv_forward(recv_tensor_shapes, first_stage)
        elif not overlap:
            output_tensor_grad = p2p_communicator.send_forward_recv_backward(
                output_tensor, send_tensor_shapes, last_stage
            )

            # Add input_tensor and output_tensor to end of list.
            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            deallocate_output_tensor(output_tensor[0], config.deallocate_pipeline_outputs)

            # Pop input_tensor and output_tensor from the start of the list for
            # the backward pass.
            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            # Enable grad sync for the last microbatch in the batch if the full
            # backward pass completes in the 1F1B stage.
            if num_warmup_microbatches == 0 and last_iteration:
                if config.grad_sync_func is None or rank == 0:
                    enable_grad_sync()

            input_tensor_grad = backward_step(
                input_tensor, output_tensor, output_tensor_grad, model_type, config
            )

            if last_iteration:
                input_tensor = None
                p2p_communicator.send_backward(input_tensor_grad, first_stage)
            else:
                input_tensor = p2p_communicator.send_backward_recv_forward(
                    input_tensor_grad, recv_tensor_shapes, first_stage
                )
        else:
            # Prefetch the next activation and send the current activation while
            # backward compute consumes the oldest outstanding microbatch.
            forward_output_tensor = output_tensor
            next_input_tensor, forward_wait_handles = p2p_communicator.send_forward_recv_forward(
                output_tensor=(
                    None
                    if last_stage
                    else get_single_pipeline_tensor(output_tensor, "forward send")
                ),
                recv_prev=(not first_stage and not last_iteration),
                tensor_shape=recv_tensor_shapes[0],
                overlap_p2p_comm=True,
            )

            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            # Post the forward send before the backward receive. Posting the
            # two unmatched receives first on adjacent stages creates a cycle
            # in which neither rank can enqueue its corresponding send.
            output_tensor_grad, backward_recv_handles = post_backward_recv()
            wait_p2p_requests(backward_recv_handles)

            if num_warmup_microbatches == 0 and last_iteration:
                if config.grad_sync_func is None or rank == 0:
                    enable_grad_sync()

            input_tensor_grad = backward_step(
                input_tensor, output_tensor, output_tensor_grad, model_type, config
            )

            pending_backward_send_handles.append(post_backward_send(input_tensor_grad))

            # The receive is needed by the next forward pass. Waiting here also
            # makes it safe to pseudo-deallocate the activation send buffer.
            wait_p2p_requests(forward_wait_handles)
            deallocate_output_tensor(
                get_single_pipeline_tensor(forward_output_tensor, "deallocation"),
                config.deallocate_pipeline_outputs,
            )
            input_tensor = None if last_iteration else [next_input_tensor]

    # Run cooldown backward passes.
    if not forward_only:
        for i in range(num_warmup_microbatches):

            # Enable async grad reduction in the last backward pass
            # Note: If grad sync function is provided, only enable
            # async grad reduction in first pipeline stage. Other
            # pipeline stages do grad reduction during pipeline
            # bubble.
            if i == num_warmup_microbatches - 1:
                if config.grad_sync_func is None or rank == 0:
                    enable_grad_sync()

            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            if overlap:
                output_tensor_grad, backward_recv_handles = post_backward_recv()
                wait_p2p_requests(backward_recv_handles)
            else:
                output_tensor_grad = p2p_communicator.recv_backward(send_tensor_shapes, last_stage)

            input_tensor_grad = backward_step(
                input_tensor, output_tensor, output_tensor_grad, model_type, config
            )

            if overlap:
                pending_backward_send_handles.append(post_backward_send(input_tensor_grad))
            else:
                p2p_communicator.send_backward(input_tensor_grad, first_stage)

        if overlap:
            wait_p2p_requests(pending_backward_send_handles)

        # Launch any remaining grad reductions.
        if no_sync_context is not None:
            enable_grad_sync()
            if config.grad_sync_func is not None:
                config.grad_sync_func(model.parameters())

    if config.finalize_model_grads_func is not None and not forward_only:

        # If defer_embedding_wgrad_compute is enabled we need to do the
        # weight gradient GEMM's here.
        finish_embedding_wgrad_compute(config, embedding_module, last_stage, tp_group)

        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism, layernorm all-reduce for sequence parallelism, and
        # embedding all-reduce for pipeline parallelism).
        config.finalize_model_grads_func(
            [model],
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if not forward_only and config.fine_grained_activation_offloading:
        off_interface.reset()

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if (
        hasattr(config, 'cuda_graph_impl')
        and config.cuda_graph_impl == "local"
        and CudaGraphScope.full_iteration not in config.cuda_graph_scope
    ):
        create_cudagraphs()

    return forward_data_store
