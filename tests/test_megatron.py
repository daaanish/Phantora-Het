from phantora_utils import (
    time_pair,
    enable_function_tracer,
    disable_function_tracer,
    get_phantora_metadata_process_group,
    install_phantora_megatron_moe_patches,
)
import os
import sys
if os.environ.get("PHANTORA") is not None and any(arg.split("=", 1)[0] == "--hybrid-preset" for arg in sys.argv):
    from qwen_hybrid_kernels import install_simulation_kernels
    install_simulation_kernels()
import functools
from unittest.mock import patch
import torch
from torch.utils.data import DataLoader
from megatron.core import parallel_state
from megatron.core.datasets.blended_megatron_dataset_builder import (
    BlendedMegatronDatasetBuilder,
)
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
try:
    from megatron.core.datasets.megatron_tokenizer import MegatronTokenizer
except ImportError:
    from megatron.core.datasets.megatron_tokenizer import MegatronLegacyTokenizer as MegatronTokenizer
from megatron.core.distributed import (
    DistributedDataParallelConfig as DDPConfig,
    DistributedDataParallel as DDP,
    finalize_model_grads,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_no_pipelining,
    forward_backward_pipelining_with_interleaving,
    forward_backward_pipelining_without_interleaving,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig


class NullTokenizer(MegatronTokenizer):
    def __init__(self, vocab_size):
        super().__init__(None, vocab_size=vocab_size)
        self._vocab_size_without_eod = int(vocab_size)
        self._eod_id = self._vocab_size_without_eod

    def tokenize(self, text):
        return [int(x) for x in text.split(" ")]

    def detokenize(self, ids):
        text = [str(x) for x in ids]
        return " ".join(text)

    def offsets(self, ids: list[int], text: str) -> list[int]:
        offsets, start_idx = [], 0
        for id_ in ids:
            offsets.append(start_idx)
            start_idx += 1 + len(str(id_))
        return offsets

    @property
    def vocab_size(self):
        return self._vocab_size_without_eod + 1

    @property
    def vocab(self):
        raise NotImplementedError

    @property
    def inv_vocab(self):
        raise NotImplementedError

    @property
    def cls(self):
        return -1

    @property
    def sep(self):
        return -1

    @property
    def mask(self):
        return -1

    @property
    def eod(self):
        return self._eod_id

    @property
    def additional_special_tokens_ids(self):
        return None


def get_model(
    tensor_parallel_size,
    pipeline_model_parallel_size,
    virtual_pipeline_model_parallel_size,
    vp_stage,
    num_layers,
    hidden_size,
    ffn_hidden_size,
    num_attention_heads,
    num_query_groups,
    vocab_size,
    sequence_length,
    recompute_activations,
    swiglu,
    position_embedding_type,
    rotary_base,
    normalization,
    disable_bias_linear,
    num_moe_experts=None,
    moe_router_topk=2,
    moe_token_dispatcher_type="alltoall",
    expert_model_parallel_size=1,
    kv_channels=None,
    qk_layernorm=False,
    hybrid_config=None,
    pipeline_layout=None,
):
    # MoE config is only added when num_moe_experts is set, so dense models are
    # unchanged. moe_token_dispatcher_type="alltoall" is what makes Megatron emit
    # the expert all-to-all (grouped ncclSend/ncclRecv across EP ranks).
    moe_config_kwargs = {}
    if hybrid_config is not None:
        from qwen_hybrid_model import require_hybrid_kernels, transformer_overrides
        require_hybrid_kernels()
        moe_config_kwargs.update(transformer_overrides(hybrid_config))
    if num_moe_experts is not None:
        moe_config_kwargs = dict(
            num_moe_experts=num_moe_experts,
            moe_router_topk=moe_router_topk,
            moe_token_dispatcher_type=moe_token_dispatcher_type,
            expert_model_parallel_size=expert_model_parallel_size,
            moe_grouped_gemm=False,
        )

    transformer_config = TransformerConfig(
        tensor_model_parallel_size=tensor_parallel_size,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
        virtual_pipeline_model_parallel_size=virtual_pipeline_model_parallel_size,
        # Megatron requires sequence parallelism when expert + tensor parallelism
        # are combined; enable it only in that case so dense / EP=1 runs are unchanged.
        sequence_parallel=(tensor_parallel_size > 1 and expert_model_parallel_size > 1),
        num_layers=num_layers,
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden_size,
        num_attention_heads=num_attention_heads,
        num_query_groups=num_query_groups,
        # head_dim; None -> Megatron's default hidden_size // num_attention_heads.
        # Qwen3 and gpt-oss use head_dim != hidden_size // num_attention_heads.
        kv_channels=kv_channels,
        # QK-norm (RMSNorm on Q and K); used by Qwen3. Megatron default is False.
        qk_layernorm=qk_layernorm,
        gated_linear_unit=swiglu,
        activation_func=torch.nn.functional.silu if swiglu else torch.nn.functional.gelu,
        normalization=normalization,
        add_bias_linear=not disable_bias_linear,
        perform_initialization=hybrid_config is not None,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        attention_backend=AttnBackend.local if hybrid_config is not None else AttnBackend.flash,
        recompute_granularity="selective" if recompute_activations else None,
        # Uneven PP: Megatron's layout string sets each stage's layer count and offset.
        # Left unset (None) so even-split runs build exactly as before.
        **(dict(pipeline_model_parallel_layout=pipeline_layout) if pipeline_layout is not None else {}),
        **moe_config_kwargs,
    )

    mtp_block_spec = None
    if hybrid_config is not None:
        from qwen_hybrid_model import build_hybrid_mtp_spec, build_hybrid_spec
        layer_spec = build_hybrid_spec(hybrid_config, parallel_state.get_pipeline_model_parallel_rank())
        mtp_block_spec = build_hybrid_mtp_spec(hybrid_config, parallel_state.get_pipeline_model_parallel_rank())
    elif num_moe_experts is not None:
        layer_spec = get_gpt_layer_local_spec(
            num_experts=num_moe_experts,
            moe_grouped_gemm=False,
            normalization=normalization,
        )
    else:
        layer_spec = get_gpt_layer_local_spec()

    gpt_model = Float16Module(
        transformer_config,
        GPTModel(
            config=transformer_config,
            transformer_layer_spec=layer_spec,
            vocab_size=vocab_size,
            max_sequence_length=sequence_length,
            position_embedding_type=position_embedding_type,
            rotary_base=rotary_base,
            **(dict(rotary_percent=hybrid_config.model.partial_rotary_factor,
                    share_embeddings_and_output_weights=hybrid_config.tie_embeddings) if hybrid_config is not None else {}),
            # Only passed when MTP is on, so runs without it build GPTModel exactly as before.
            **(dict(mtp_block_spec=mtp_block_spec) if mtp_block_spec is not None else {}),
            pre_process=parallel_state.is_pipeline_first_stage(
                ignore_virtual=False, vp_stage=vp_stage
            ),
            post_process=parallel_state.is_pipeline_last_stage(
                ignore_virtual=False, vp_stage=vp_stage
            ),
            vp_stage=vp_stage,
        ),
    )

    if hybrid_config is not None:
        from qwen_hybrid_model import drop_unused_mtp_output_weight, validate_hybrid_structure
        import json
        if drop_unused_mtp_output_weight(gpt_model):
            print("HYBRID_MTP_PP removed the unused output-layer weight on the MTP stage", flush=True)
        checked = validate_hybrid_structure(gpt_model, hybrid_config,
            parallel_state.get_pipeline_model_parallel_rank())
        print("HYBRID_STRUCTURE " + json.dumps(dict(layers=checked,
            memory_validated=False, hf_whole_model_equivalence=False)), flush=True)

    if ULT_LOOP:
        # ult-trainer: replicated Adam, one FP32 gradient all-reduce over DP, no parameter
        # all-gather (train_from_plan.py ddp.use_distributed_optimizer=false; _pretrain_common).
        # check_for_nan_in_grad (on there) is left off: it reads tensor values on the host,
        # which simulated tensors do not have.
        dp_config = DDPConfig(
            use_distributed_optimizer=False,
            overlap_grad_reduce=True,
            overlap_param_gather=False,
            grad_reduce_in_fp32=True,
            average_in_collective=True,
            bucket_size=40000000,
        )
    else:
        dp_config = DDPConfig(
            use_distributed_optimizer=True,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            bucket_size=40000000,
        )

    model = DDP(transformer_config, dp_config, gpt_model)
    transformer_config.no_sync_func = model.no_sync
    if ULT_LOOP:
        # Megatron-Bridge setup.py (align_grad_reduce): with grad_sync_func set, only the first
        # pipeline stage overlaps the DP reduce with its last backward; the others start it
        # after the schedule.
        transformer_config.grad_sync_func = model.start_grad_sync
    if hybrid_config is not None:
        from qwen_hybrid_model import finalize_hybrid_grads
        # ult-trainer all-reduces only the Q/K-norm gradients over TP, not the GDN out_norm ones.
        transformer_config.finalize_model_grads_func = (
            functools.partial(finalize_hybrid_grads, reduce_out_norm=False) if ULT_LOOP else finalize_hybrid_grads)
    else:
        transformer_config.finalize_model_grads_func = finalize_model_grads

    return model


def get_optimizer(model, timers=None):
    optim_config = OptimizerConfig(
        optimizer="adam",
        lr=5e-5,
        bf16=True,
        use_distributed_optimizer=not ULT_LOOP,
        clip_grad=0.0,  # no grad clipping because norm depends on communication and can cause error in simulation
        timers=timers,
    )

    model_chunks = model if isinstance(model, list) else [model]
    if os.environ.get("PHANTORA") is None:
        return get_megatron_optimizer(optim_config, model_chunks, use_gloo_process_groups=False)

    all_gather_object = torch.distributed.all_gather_object

    def gather_optimizer_metadata(object_list, obj, group=None):
        # Core 0.16 exchanges parameter-group keys, which need real payloads.
        if group is None:
            group = get_phantora_metadata_process_group()
        return all_gather_object(object_list, obj, group=group)

    with patch.object(torch.distributed, "all_gather_object", gather_optimizer_metadata):
        return get_megatron_optimizer(optim_config, model_chunks, use_gloo_process_groups=False)


# Set by main(ult_loop=True): align the training loop with ult-trainer's plan runs
# (docs/harness_vs_ult_trainer_audit.md, section B). Off by default so earlier runs reproduce.
ULT_LOOP = False


def iter_model_chunks(model):
    return model if isinstance(model, list) else [model]


def get_train_data_iterator(vocab_size, micro_batch_size, sequence_length, create_attention_mask=True):
    config = GPTDatasetConfig(
        random_seed=42,
        sequence_length=sequence_length,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        tokenizer=NullTokenizer(vocab_size-1),
        # Hybrid runs use causal flash attention, which needs no seq x seq mask tensor.
        create_attention_mask=create_attention_mask,
    )
    config.mock = True
    datasets = BlendedMegatronDatasetBuilder(
        MockGPTDataset, [None, None, None], lambda: True, config
    ).build()
    train_dataloader = DataLoader(datasets[0], batch_size=micro_batch_size)
    return iter(train_dataloader)


def prefetch_batches(data_iterator, count):
    """Materialize one step's host batches so dataset work stays outside the timed region."""
    return iter([next(data_iterator) for _ in range(count)])


_FIXED_BATCH = {}


def forward_step_func(device, data_iterator, model):
    def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor):
        loss_mask = loss_mask.view(-1).to(output_tensor.dtype)
        loss = torch.sum(output_tensor.view(-1) * loss_mask) / loss_mask.sum()
        return loss, {"lm-loss": loss}

    if ULT_LOOP:
        # ult-trainer (MEGATRON_REUSE_FIXED_BATCH=1, gpt_step.get_batch): the first batch is copied
        # to the device once and reused for every microbatch and iteration, and a stage gets only
        # the fields it uses: first stage tokens and positions, last stage labels and loss mask
        # (plus tokens and positions when it owns the MTP layer), middle stages nothing.
        batch = _FIXED_BATCH.get(device)
        if batch is None:
            data = next(data_iterator)
            first = parallel_state.is_pipeline_first_stage(ignore_virtual=True)
            last = parallel_state.is_pipeline_last_stage(ignore_virtual=True)
            inner = getattr(model, "module", model)
            inner = getattr(inner, "module", inner)
            needs_tokens = first or (last and getattr(inner, "mtp_process", False))
            batch = _FIXED_BATCH[device] = (
                data["tokens"].to(device) if needs_tokens else None,
                data["position_ids"].to(device) if needs_tokens else None,
                data["labels"].to(device) if last else None,
                data["loss_mask"].to(device) if last else None,
            )
        tokens, position_ids, labels, loss_mask = batch
        attention_mask = None
        output_tensor = model(tokens, position_ids, attention_mask, labels=labels)
        return output_tensor, functools.partial(loss_func, loss_mask)

    data = next(data_iterator)
    tokens = data["tokens"].to(device)
    attention_mask = data["attention_mask"].to(device) if "attention_mask" in data else None
    position_ids = data["position_ids"].to(device)
    labels = data["labels"].to(device)
    loss_mask = data["loss_mask"].to(device)

    output_tensor = model(tokens, position_ids, attention_mask, labels=labels)

    return output_tensor, functools.partial(loss_func, loss_mask)


def main(
    tensor_parallel_size,
    pipeline_model_parallel_size,
    virtual_pipeline_model_parallel_size,
    num_layers,
    hidden_size,
    ffn_hidden_size,
    num_attention_heads,
    num_query_groups,
    vocab_size,
    sequence_length,
    micro_batch_size,
    gradient_accumulation,
    recompute_activations,
    iterations,
    swiglu,
    position_embedding_type,
    rotary_base,
    normalization,
    disable_bias_linear,
    num_moe_experts=None,
    moe_router_topk=2,
    moe_token_dispatcher_type="alltoall",
    expert_model_parallel_size=1,
    kv_channels=None,
    qk_layernorm=False,
    hybrid_config=None,
    prefetch=True,
    pipeline_stage_layers=None,
    phase_timings=False,
    trace_dir=None,
    stage_tp=None,
    overlap_p2p=False,
    lazy_nccl_init=False,
    ult_loop=False,
    fused_cross_entropy=False,
    te_cross_entropy=False,
):
    global ULT_LOOP
    ULT_LOOP = bool(ult_loop)
    if ULT_LOOP:
        import gc
        gc.disable()   # ult-trainer: manual_gc=True
    if trace_dir is not None and iterations < 4:
        raise ValueError("Tracing needs at least four iterations (iterations 2 and 3 are traced)")
    if phase_timings and iterations < 2:
        raise ValueError("Phase timings require at least two iterations (one warmup)")
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if hybrid_config is not None:
        from qwen_hybrid_model import require_hybrid_kernels
        require_hybrid_kernels()
    # A process may see fewer devices than its node has ranks (gpu01 path: one per process).
    device_index = local_rank % torch.cuda.device_count()
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    if hybrid_config is not None:
        from qwen_hybrid_runtime_check import check_runtime
        check_runtime()
    torch.cuda.memory.reset_peak_memory_stats(device)

    if hybrid_config is not None and os.environ.get("PHANTORA_COVERAGE") == "1":
        from qwen_hybrid_control import identify
        identify(rank, world_size)   # before any NCCL call: the server may need this rank's node
    # device_id puts ProcessGroupNCCL in eager-init mode, where every unbatched send/recv on a
    # group shares that group's communicator and stream and so runs one after another. Without
    # it (Megatron's and Megatron-Bridge's own initialisation) each pair of ranks gets its own
    # two-rank communicator and stream. See docs/overlap_p2p.md.
    torch.distributed.init_process_group(
        world_size=world_size, rank=rank, **({} if lazy_nccl_init else {"device_id": device})
    )
    topology = None
    if stage_tp is not None:
        # Uneven TP: per-stage TP groups (tests/uneven_tp.py). From here on tensor_parallel_size
        # is this rank's own stage TP size.
        from uneven_tp import Topology, initialize_uneven_model_parallel
        topology = Topology.from_stage_tp(stage_tp, hybrid_config.data_parallel_size)
        initialize_uneven_model_parallel(topology, tie_embeddings=hybrid_config.tie_embeddings,
                                         create_gloo_process_groups=False)
        tensor_parallel_size = topology.tp_size_of(rank)
        print(f"UNEVEN_TP rank={rank} stage={topology.stage_of(rank)} tp={tensor_parallel_size} "
              f"stage_tp={list(topology.stage_tp)} dp={topology.data_parallel_size}", flush=True)
    else:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tensor_parallel_size,
            pipeline_model_parallel_size=pipeline_model_parallel_size,
            virtual_pipeline_model_parallel_size=virtual_pipeline_model_parallel_size,
            expert_model_parallel_size=expert_model_parallel_size,
            create_gloo_process_groups=False,
        )

    if num_moe_experts is not None:
        # Make MoE survive payload-free simulation: TE-absence shim + load-balanced
        # routing so the dispatch/all-to-all sizes are well-defined and uniform.
        install_phantora_megatron_moe_patches()

    model_parallel_cuda_manual_seed(42)

    pipeline_layout = None
    if pipeline_stage_layers is not None:
        from pipeline_split import layout_string
        pipeline_layout = layout_string(
            pipeline_stage_layers, hybrid_config.mtp_num_layers if hybrid_config is not None else 0)
        if rank == 0:
            print(f"Pipeline layout: {pipeline_layout}")

    if virtual_pipeline_model_parallel_size is None:
        model = get_model(
            tensor_parallel_size,
            pipeline_model_parallel_size,
            None,
            None,
            num_layers,
            hidden_size,
            ffn_hidden_size,
            num_attention_heads,
            num_query_groups,
            vocab_size,
            sequence_length,
            recompute_activations,
            swiglu,
            position_embedding_type,
            rotary_base,
            normalization,
            disable_bias_linear,
            num_moe_experts=num_moe_experts,
            moe_router_topk=moe_router_topk,
            moe_token_dispatcher_type=moe_token_dispatcher_type,
            expert_model_parallel_size=expert_model_parallel_size,
            kv_channels=kv_channels,
            qk_layernorm=qk_layernorm,
            hybrid_config=hybrid_config,
            pipeline_layout=pipeline_layout,
        )
        model = model.to(device)
        model.train()
    else:
        model = []
        for vp_stage in range(virtual_pipeline_model_parallel_size):
            parallel_state.set_virtual_pipeline_model_parallel_rank(vp_stage)
            model_chunk = get_model(
                tensor_parallel_size,
                pipeline_model_parallel_size,
                virtual_pipeline_model_parallel_size,
                vp_stage,
                num_layers,
                hidden_size,
                ffn_hidden_size,
                num_attention_heads,
                num_query_groups,
                vocab_size,
                sequence_length,
                recompute_activations,
                swiglu,
                position_embedding_type,
                rotary_base,
                normalization,
                disable_bias_linear,
                num_moe_experts=num_moe_experts,
                moe_router_topk=moe_router_topk,
                moe_token_dispatcher_type=moe_token_dispatcher_type,
                expert_model_parallel_size=expert_model_parallel_size,
                kv_channels=kv_channels,
                qk_layernorm=qk_layernorm,
                pipeline_layout=pipeline_layout,
            )
            model_chunk = model_chunk.to(device)
            model_chunk.train()
            model.append(model_chunk)
        parallel_state.set_virtual_pipeline_model_parallel_rank(0)

        no_sync_funcs = [model_chunk.no_sync for model_chunk in model]
        for model_chunk in model:
            model_chunk.config.no_sync_func = no_sync_funcs
            model_chunk.config.finalize_model_grads_func = finalize_model_grads

    if rank == 0:
        model_size = sum(
            p.numel()
            for model_chunk in iter_model_chunks(model)
            for p in model_chunk.parameters()
        )
        print(f"Model size: {model_size}")
    timers = None
    if phase_timings:
        # Megatron's own phase timers, as in vanilla Phantora's --phase_timings (Llama/GPT phase
        # study): attached through the model config and the optimizer config, Megatron unchanged.
        # They synchronize CUDA at every start/stop (and barrier at level 1), so they change
        # overlap and step time: use a separate pass, never the headline timing run.
        from types import SimpleNamespace
        import megatron.core.timers as timer_module
        # Read Phantora's simulated clock in simulation; replaces only this module's clock.
        clock = lambda: time_pair()[0]
        timer_module.time = SimpleNamespace(time=clock, perf_counter=clock)
        timers = timer_module.Timers(log_level=2, log_option="all")
        for model_chunk in iter_model_chunks(model):
            model_chunk.config.timers = timers
    optim = get_optimizer(model, timers=timers)

    if te_cross_entropy:
        # Transformer Engine's fused cross-entropy, the loss ult-trainer's Qwen3.5 recipe uses
        # (cross_entropy_loss_fusion=True, impl "te"). Only its two source files are loaded
        # (tests/third_party/te_cross_entropy); Megatron keeps believing Transformer Engine is
        # absent, so nothing but the loss changes. Under Phantora the Triton kernels cannot run:
        # a shape-only stand-in emits one fused event per direction, charged from timings
        # profiled on the real kernels (op "te_cross_entropy" in gdn.csv), like the GDN kernels.
        import megatron.core.models.common.language_module.language_module as language_module
        if os.environ.get("PHANTORA") is not None:
            if hybrid_config is None:
                raise RuntimeError("simulating --te_cross_entropy needs --hybrid-preset (fused event channel)")
            from qwen_hybrid_kernels import install_simulation_kernels
            adapters = install_simulation_kernels()

            def te_parallel_cross_entropy(logits, labels, tp_group, is_cg_capturable=False):
                return adapters.te_cross_entropy(logits, labels, tp_group)
        else:
            vendored = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "te_cross_entropy")
            sys.path.insert(0, vendored)
            try:
                from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy
            finally:
                sys.path.remove(vendored)
                for name in [n for n in sys.modules if n == "transformer_engine" or n.startswith("transformer_engine.")]:
                    del sys.modules[name]

            def te_parallel_cross_entropy(logits, labels, tp_group, is_cg_capturable=False):
                # Megatron's own wrapper (extensions/transformer_engine.py) for TE >= 2.7
                return parallel_cross_entropy(logits, labels, 0.0, False, tp_group, -100, is_cg_capturable)

        language_module.te_parallel_cross_entropy = te_parallel_cross_entropy
        for model_chunk in iter_model_chunks(model):
            model_chunk.config.cross_entropy_loss_fusion = True
            model_chunk.config.cross_entropy_fusion_impl = "te"
        if torch.distributed.get_rank() == 0:
            print("[Phantora] cross-entropy: Transformer Engine 2.9.0 fused (impl te, vendored source)", flush=True)
    if fused_cross_entropy:
        # Megatron's own fused vocabulary-parallel cross-entropy (fusions/fused_cross_entropy.py,
        # torch.compile'd) instead of the default unfused one. ult-trainer's Qwen3.5 recipe uses
        # cross_entropy_loss_fusion=True with the Transformer Engine implementation, which this
        # environment does not have; "native" is the closest available. Read at loss time.
        for model_chunk in iter_model_chunks(model):
            model_chunk.config.cross_entropy_loss_fusion = True
            model_chunk.config.cross_entropy_fusion_impl = "native"
        if torch.distributed.get_rank() == 0:
            print("[Phantora] cross-entropy: fused (cross_entropy_loss_fusion=True, impl native)", flush=True)
    pp_size = pipeline_model_parallel_size
    pipelining_without_interleaving = forward_backward_pipelining_without_interleaving
    if overlap_p2p:
        # Overlapped pipeline P2P for 1F1B (tests/p2p_overlap.py: Megatron 0.16.0's schedule with
        # Zhuocong's overlap change). Needs unbatched P2P; both communicators read the config
        # at call time.
        from p2p_overlap import forward_backward_pipelining_without_interleaving as pipelining_without_interleaving
        for model_chunk in iter_model_chunks(model):
            model_chunk.config.overlap_p2p_comm = True
            model_chunk.config.batch_p2p_comm = False
        if torch.distributed.get_rank() == 0:
            print("[Phantora] pipeline P2P: overlapped (overlap_p2p_comm=True, batch_p2p_comm=False)", flush=True)
    uneven_schedule = {}
    if topology is not None and pp_size > 1:
        from uneven_tp import make_p2p_communicator
        communicator, pg_collection = make_p2p_communicator(topology, model.config)
        uneven_schedule = dict(p2p_communicator=communicator, pg_collection=pg_collection)
    num_microbatches = gradient_accumulation if hybrid_config is not None else (
        max(gradient_accumulation, pp_size * 4) if pp_size > 1 else gradient_accumulation
    )
    if hybrid_config is not None:
        import json
        from dataclasses import asdict
        from qwen_hybrid_config import HYBRID_CONFIG_SOURCES
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        print("HYBRID_CONFIG " + json.dumps(dict(
            rank=rank, pp_rank=pp_rank, workload=asdict(hybrid_config),
            layers=hybrid_config.pipeline_layers(pp_rank),
            pipeline_stage_layers=hybrid_config.pipeline_stage_layers,
            tokens_per_iteration=hybrid_config.tokens_per_iteration,
            source=HYBRID_CONFIG_SOURCES.get(hybrid_config.model, "synthetic debug dimensions"),
            memory_validated=False,
            full_attention_backend="sdpa_flash",
        ), sort_keys=True), flush=True)

    duras = []
    duras_wall = []
    duras_full = []   # --ult_loop: step time including the optimizer step
    region = None
    if hybrid_config is not None and os.environ.get("PHANTORA_COVERAGE") == "1":
        from qwen_hybrid_control import TrainingRegion, expected_events
        region = TrainingRegion(rank, world_size, expected_events(hybrid_config, pp_rank, iterations))
        region.start_observer()
        region.emit("start")
    for i in range(iterations):
        if timers is not None and i == 1:
            for timer in timers._timers.values():   # exclude the warmup iteration 0
                timer.reset()
        mask = hybrid_config is None   # hybrid full attention is flash (causal, no mask tensor)
        if virtual_pipeline_model_parallel_size is None:
            train_iterator = get_train_data_iterator(vocab_size, micro_batch_size, sequence_length, mask)
        else:
            train_iterator = [
                get_train_data_iterator(vocab_size, micro_batch_size, sequence_length, mask)
                for _ in range(virtual_pipeline_model_parallel_size)
            ]
        if prefetch:
            # The mock dataset builds each sample (including a seq x seq mask) on the host.
            # Fetching inside the step leaves the GPU idle at the start of every step.
            if isinstance(train_iterator, list):
                train_iterator = [prefetch_batches(it, num_microbatches) for it in train_iterator]
            else:
                train_iterator = prefetch_batches(train_iterator, num_microbatches)
        profiler = None
        if trace_dir is not None and i in (2, 3):
            # QH-07r method: iteration 2 CUDA-only (light), iteration 3 CPU+CUDA with shapes, which maps
            # each kernel to its outermost ATen op. Traced iterations are slower; never use as headline.
            from torch.profiler import profile, ProfilerActivity
            profiler = (profile(activities=[ProfilerActivity.CUDA]) if i == 2 else
                        profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True))
            profiler.start()
        if ULT_LOOP:
            # ult-trainer's ranks start a step together: its per-iteration logging ends in a
            # barrier. A one-element all-reduce over all ranks, then wait for the GPU.
            torch.distributed.all_reduce(torch.zeros(1, device=device))
            torch.cuda.synchronize()
        start, start_wall = time_pair()
        for model_chunk in iter_model_chunks(model):
            model_chunk.zero_grad_buffer()
        optim.zero_grad()
        if pp_size > 1 and virtual_pipeline_model_parallel_size is not None:
            step_losses = forward_backward_pipelining_with_interleaving(
                forward_step_func=functools.partial(forward_step_func, device),
                data_iterator=train_iterator,
                model=model,
                num_microbatches=num_microbatches,
                seq_length=sequence_length,
                micro_batch_size=micro_batch_size,
                forward_only=False,
            )
        elif pp_size > 1:
            step_losses = pipelining_without_interleaving(
                forward_step_func=functools.partial(forward_step_func, device),
                data_iterator=train_iterator,
                model=model,
                num_microbatches=num_microbatches,
                seq_length=sequence_length,
                micro_batch_size=micro_batch_size,
                forward_only=False,
                **uneven_schedule,
            )
        else:
            step_losses = forward_backward_no_pipelining(
                forward_step_func=functools.partial(forward_step_func, device),
                data_iterator=train_iterator,
                model=model,
                num_microbatches=num_microbatches,
                seq_length=sequence_length,
                micro_batch_size=micro_batch_size,
                forward_only=False,
            )
        if ULT_LOOP:
            # ult-trainer reports "Iteration_time before optimizer": synchronize and read the
            # clock after the schedule, before optimizer.step() (Megatron-Bridge train.py).
            torch.cuda.synchronize()
            before_optim, before_optim_wall = time_pair()
        optim.step()
        torch.cuda.synchronize()
        end, end_wall = time_pair()
        if ULT_LOOP:
            duras_full.append(end - start)
            end, end_wall = before_optim, before_optim_wall
        if profiler is not None:
            profiler.stop()
            kind = "cuda" if i == 2 else "full"
            os.makedirs(trace_dir, exist_ok=True)
            profiler.export_chrome_trace(os.path.join(trace_dir, f"{kind}-rank-{rank}.json"))
            del profiler
            print(f"TRACE rank={rank} kind={kind} iteration={i} step_s={end - start:.6f}", flush=True)
        print(f"rank {rank} iter {i} time: {end - start:.2f} wall: {end_wall - start_wall:.2f}\n", end="")
        if os.environ.get("PHANTORA") is None and step_losses:
            # Real runs only, after the step's timer has stopped: per-microbatch loss of the ranks
            # that compute it (last pipeline stage). Lets two runs be compared for identical
            # training, e.g. overlapped vs blocking P2P. Simulated tensors hold no values.
            values = [float(item["lm-loss"]) for item in step_losses if isinstance(item, dict) and "lm-loss" in item]
            print("HYBRID_LOSS " + json.dumps(dict(rank=rank, iteration=i, losses=values)), flush=True)
        duras.append(end - start)
        duras_wall.append(end_wall - start_wall)

    if region is not None:
        region.stop_observer()
        region.emit("finish")

    if hybrid_config is not None:
        print("HYBRID_METRICS " + json.dumps(dict(
            version=1, run_id=os.environ.get("PHANTORA_RUN_ID"), rank=rank,
            world_size=world_size, durations=duras, wall_durations=duras_wall,
            tokens_per_iteration=hybrid_config.tokens_per_iteration,
            iterations=iterations, memory_validated=False,
            **(dict(step_scope="before_optimizer", durations_with_optimizer=duras_full) if ULT_LOOP else {}),
        ), sort_keys=True), flush=True)
    if timers is not None:
        # Per-rank output, no extra collectives just for reporting. Timers can nest
        # (forward-backward contains forward-compute, backward-compute and all-grads-sync).
        phases = {name: timer.elapsed(reset=False) * 1000 / (iterations - 1)
                  for name, timer in sorted(timers._timers.items())}
        for name, ms in phases.items():
            print(f"PHASE rank {rank} {name}: {ms:.3f} ms/step", flush=True)
        if hybrid_config is not None:
            print("HYBRID_PHASES " + json.dumps(dict(
                version=1, run_id=os.environ.get("PHANTORA_RUN_ID"), rank=rank,
                iterations_averaged=iterations - 1, ms_per_step=phases,
                durations=duras), sort_keys=True), flush=True)
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    print(f"Rank {rank} Time: {duras} Avg Time: {sum(duras[1:]) / (iterations - 1):.2f}\n", end="")
    if ULT_LOOP:
        # Time above stops before the optimizer step (ult-trainer's convention); this one includes it.
        print(f"Rank {rank} TimeWithOptimizer: {duras_full}\n", end="")
    memory_label = " Peak (unvalidated hybrid memory)" if hybrid_config is not None else " Peak"
    print(f"Rank {rank}{memory_label}: {peak_vram_mib:<.2f}MiB\n", end="")
    print(f"Rank {rank} Wall: {duras_wall} Avg Wall: {sum(duras_wall[1:]) / (iterations - 1):.2f}\n", end="")
    parallel_state.destroy_model_parallel()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    # kill -USR1 <pid> prints every thread's Python stack to stderr (the rank's log): the way to
    # see where a hung rank is waiting. No effect unless the signal is sent.
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    import argparse
    from qwen_hybrid_config import HYBRID_PRESETS

    parser = argparse.ArgumentParser()
    parser.add_argument("--hybrid-preset", choices=HYBRID_PRESETS, default=None)
    parser.add_argument("--mtp-layers", type=int, default=0,
        help="Train this many multi-token-prediction layers (hybrid presets only; Qwen3.5 has 1). Default 0 = off.")
    parser.add_argument("--trace_dir", default=None,
        help="Write torch.profiler traces of iterations 2 (CUDA only) and 3 (CPU+CUDA, shapes) per rank; slows those steps.")
    parser.add_argument("--phase_timings", action="store_true",
        help="Megatron phase timers (excluding iteration 0); synchronizes CUDA, so run as a separate pass.")
    parser.add_argument("--te_cross_entropy", action="store_true",
        help="Use Transformer Engine's fused cross-entropy (vendored source, Triton). Simulated as one fused event per direction.")
    parser.add_argument("--fused_cross_entropy", action="store_true",
        help="Use Megatron's native fused cross-entropy (cross_entropy_loss_fusion=True) instead of the unfused default.")
    parser.add_argument("--ult_loop", action="store_true",
        help="Align the training loop with ult-trainer's plan runs: replicated Adam with an FP32 "
             "gradient all-reduce, DP reduce overlapped on the first stage only, one on-device batch "
             "reused, ranks start each step together, and the reported step time stops before the "
             "optimizer step. docs/harness_vs_ult_trainer_audit.md section B.")
    parser.add_argument("--lazy_nccl_init", action="store_true",
        help="Initialise torch.distributed without device_id (lazy NCCL communicators, as Megatron "
             "does): unbatched pipeline P2P then uses one communicator and stream per pair of ranks "
             "instead of sharing the world communicator's single stream.")
    parser.add_argument("--overlap_p2p", action="store_true",
        help="Overlap pipeline P2P with backward compute in the 1F1B schedule (overlap_p2p_comm=True, "
             "batch_p2p_comm=False; tests/p2p_overlap.py). Needs PP > 1 and no virtual pipeline.")
    parser.add_argument("--global_batch_size", type=int, default=None)
    parser.add_argument("--data_parallel_size", type=int, default=None)
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--pipeline_model_parallel_size", type=int, default=1)
    parser.add_argument("--virtual_pipeline_model_parallel_size", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=32)
    parser.add_argument("--pipeline_stage_layers", type=str, default=None,
        help="Uneven PP: decoder layers per stage, e.g. 7,9,9,7 (PP*VPP entries, VPP-major). "
             "Default: Megatron's even split.")
    parser.add_argument("--stage_tensor_parallel_sizes", type=str, default=None,
        help="Uneven TP: TP size per pipeline stage, e.g. 2,1,2 (PP entries, powers of two). "
             "World size is DP * sum. Hybrid presets only; omit --tensor_parallel_size.")
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--ffn_hidden_size", type=int, default=11008)
    parser.add_argument("--num_attention_heads", type=int, default=32)
    parser.add_argument("--num_query_groups", type=int, default=None,
        help="Number of KV heads for GQA (None = MHA, i.e., equal to num_attention_heads).")
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--sequence_length", type=int, default=4096)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation", type=int, default=1)
    parser.add_argument("--recompute_activations", action="store_true")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--no_prefetch_batches", action="store_true",
        help="Fetch each microbatch inside the timed step (previous behavior).")
    # Architectural knobs (names mirror Megatron's TransformerConfig / GPTModel fields).
    parser.add_argument("--swiglu", action="store_true",
        help="Use SwiGLU gated MLP (Megatron's `gated_linear_unit=True`).")
    parser.add_argument("--position_embedding_type", type=str, default="learned_absolute",
        choices=["learned_absolute", "rope"])
    parser.add_argument("--rotary_base", type=float, default=10000.0)
    parser.add_argument("--normalization", type=str, default="LayerNorm",
        choices=["LayerNorm", "RMSNorm"])
    parser.add_argument("--disable_bias_linear", action="store_true",
        help="Set `add_bias_linear=False` (Megatron default is True).")
    # MoE knobs (names mirror Megatron's TransformerConfig). num_moe_experts=None => dense.
    parser.add_argument("--num_moe_experts", type=int, default=None,
        help="Number of routed experts (None = dense, no MoE).")
    parser.add_argument("--moe_router_topk", type=int, default=2)
    parser.add_argument("--moe_token_dispatcher_type", type=str, default="alltoall",
        choices=["allgather", "alltoall"])
    parser.add_argument("--expert_model_parallel_size", type=int, default=1)
    parser.add_argument("--kv_channels", type=int, default=None,
        help="Attention head_dim; None = hidden_size // num_attention_heads. "
             "Qwen3 and gpt-oss set this explicitly.")
    parser.add_argument("--qk_layernorm", action="store_true",
        help="Apply RMSNorm to Q and K (QK-norm); used by Qwen3.")
    args = parser.parse_args()
    from pipeline_split import parse_stage_layers, validate_stage_layers
    try:
        args.pipeline_stage_layers = parse_stage_layers(args.pipeline_stage_layers)
    except ValueError as exc:
        parser.error(str(exc))
    from uneven_tp import parse_stage_tp
    try:
        args.stage_tensor_parallel_sizes = parse_stage_tp(args.stage_tensor_parallel_sizes)
    except ValueError as exc:
        parser.error(str(exc))
    if args.stage_tensor_parallel_sizes is not None and (
            args.hybrid_preset is None or args.virtual_pipeline_model_parallel_size is not None):
        parser.error("--stage_tensor_parallel_sizes requires --hybrid-preset and no virtual pipeline")
    if args.te_cross_entropy and args.fused_cross_entropy:
        parser.error("--te_cross_entropy and --fused_cross_entropy are alternatives")
    if args.overlap_p2p and (
            args.pipeline_model_parallel_size < 2 or args.virtual_pipeline_model_parallel_size is not None):
        parser.error("--overlap_p2p requires --pipeline_model_parallel_size > 1 and no virtual pipeline")
    hybrid_config = None
    if args.hybrid_preset is not None:
        import sys
        from qwen_hybrid_config import configure_hybrid_args
        try:
            hybrid_config = configure_hybrid_args(args, sys.argv[1:], int(os.environ.get("WORLD_SIZE", "1")))
        except ValueError as exc:
            parser.error(str(exc))
    elif args.global_batch_size is not None or args.data_parallel_size is not None:
        parser.error("--global_batch_size/--data_parallel_size require --hybrid-preset")
    elif args.mtp_layers:
        parser.error("--mtp-layers requires --hybrid-preset")
    if args.pipeline_stage_layers is not None:
        try:
            validate_stage_layers(args.pipeline_stage_layers, args.num_layers,
                                  args.pipeline_model_parallel_size, args.virtual_pipeline_model_parallel_size)
        except ValueError as exc:
            parser.error(str(exc))
    if hybrid_config is not None and args.iterations < 2:
        parser.error("--iterations must be at least 2 for a steady-state average")

    enable_function_tracer()
    main(
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        virtual_pipeline_model_parallel_size=args.virtual_pipeline_model_parallel_size,
        num_layers=args.num_layers,
        hidden_size=args.hidden_size,
        ffn_hidden_size=args.ffn_hidden_size,
        num_attention_heads=args.num_attention_heads,
        vocab_size=args.vocab_size,
        sequence_length=args.sequence_length,
        micro_batch_size=args.micro_batch_size,
        gradient_accumulation=args.gradient_accumulation,
        recompute_activations=args.recompute_activations,
        iterations=args.iterations,
        num_query_groups=args.num_query_groups,
        swiglu=args.swiglu,
        position_embedding_type=args.position_embedding_type,
        rotary_base=args.rotary_base,
        normalization=args.normalization,
        disable_bias_linear=args.disable_bias_linear,
        num_moe_experts=args.num_moe_experts,
        moe_router_topk=args.moe_router_topk,
        moe_token_dispatcher_type=args.moe_token_dispatcher_type,
        expert_model_parallel_size=args.expert_model_parallel_size,
        kv_channels=args.kv_channels,
        qk_layernorm=args.qk_layernorm,
        hybrid_config=hybrid_config,
        prefetch=not args.no_prefetch_batches,
        pipeline_stage_layers=args.pipeline_stage_layers,
        phase_timings=args.phase_timings,
        trace_dir=args.trace_dir,
        stage_tp=args.stage_tensor_parallel_sizes,
        overlap_p2p=args.overlap_p2p,
        lazy_nccl_init=args.lazy_nccl_init,
        ult_loop=args.ult_loop,
        fused_cross_entropy=args.fused_cross_entropy,
        te_cross_entropy=args.te_cross_entropy,
    )
    disable_function_tracer()
