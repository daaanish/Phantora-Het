"""Opt-in local Megatron specs; imports Megatron/FLA only when building specs."""

from copy import deepcopy
import os

import torch
from torch import nn


_TE_RMSNORM = None
_TE_MODULES = {}


class _TransformerEngineVisible:
    """Put Transformer Engine's Python modules back in sys.modules for the duration of a call
    into it (it imports its own submodules lazily, inside forward), and take them out again."""

    def __enter__(self):
        import sys
        sys.modules.update(_TE_MODULES)

    def __exit__(self, *exc):
        import sys
        for name in _TE_MODULES:
            sys.modules.pop(name, None)


def _te_module_names():
    import sys
    return [n for n in sys.modules if n == "transformer_engine" or n.startswith(("transformer_engine.", "transformer_engine_"))]


def load_te_rmsnorm():
    """Transformer Engine's RMSNorm module class, for real runs. ult-trainer builds every norm
    from Transformer Engine (transformer_impl="transformer_engine"): te.pytorch.RMSNorm for the
    standalone norms and LayerNormLinear, whose norm half is the same kernel, for the pre-norms.

    Transformer Engine is loaded from QH_TE_PATH (default /qh-te; built by
    tests/docker/megatron/gpu01/setup_te.sh) and its Python modules are kept out of sys.modules
    except while its code runs (_TransformerEngineVisible), so Megatron, which looks for the
    package in many places, keeps taking its local code paths; only the norm changes. The
    directory also holds cuDNN 9, which Transformer Engine's core library links against;
    <QH_TE_PATH>/nvidia/cudnn/lib must be on LD_LIBRARY_PATH."""
    global _TE_RMSNORM
    if _TE_RMSNORM is None:
        import sys
        path = os.environ.get("QH_TE_PATH", "/qh-te")
        os.environ.setdefault("CUDNN_HOME", os.path.join(path, "nvidia", "cudnn"))
        sys.path.insert(0, path)
        try:
            from transformer_engine.pytorch import RMSNorm
        except ImportError as error:
            raise RuntimeError(
                f"Transformer Engine is needed for the norms of a real run and could not be loaded from {path} "
                "(QH_TE_PATH); see tests/docker/megatron/gpu01/README.md") from error
        finally:
            sys.path.remove(path)
            for name in _te_module_names():
                _TE_MODULES[name] = sys.modules.pop(name)
        _TE_RMSNORM = RMSNorm
    return _TE_RMSNORM


class QwenRMSNorm(nn.Module):
    """Qwen norm (pre, post, Q/K, GDN output) as ult-trainer runs it: Transformer Engine's
    RMSNorm kernel with zero-centered scale, in the activation's dtype.

    Until 2026-12-06 this was an FP32 chain of elementwise operations; see
    docs/harness_vs_ult_trainer_audit.md (A1, A2, A10). Under Phantora the kernel is one fused
    event per direction (qwen_hybrid_kernels.te_rmsnorm), timed on the real kernel."""

    def __init__(self, config, hidden_size, eps=1e-6):
        super().__init__()
        self.eps = eps
        cpu_init = getattr(config, "use_cpu_initialization", False) or not torch.cuda.is_available()
        device = "cpu" if cpu_init else torch.cuda.current_device()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=config.params_dtype, device=device))
        self.weight.sequence_parallel = config.sequence_parallel
        if os.environ.get("PHANTORA") is None:
            # Megatron's TENorm arguments. The kernel module is kept out of this module's
            # registry and uses this module's weight, so parameter names stay as they were.
            cls = load_te_rmsnorm()
            with _TransformerEngineVisible():
                kernel = cls(hidden_size, eps=eps, sequence_parallel=config.sequence_parallel,
                             zero_centered_gamma=True, params_dtype=config.params_dtype, device=device)
            kernel.weight = self.weight
            object.__setattr__(self, "_kernel", kernel)

    def forward(self, x):
        if os.environ.get("PHANTORA") is None:
            with _TransformerEngineVisible():
                return self._kernel(x)
        from qwen_hybrid_kernels import install_simulation_kernels
        return install_simulation_kernels().te_rmsnorm(x, self.weight, self.eps, zero_centered_gamma=True)


class GDNOutputRMSNorm(QwenRMSNorm):
    """GDN output norm. Megatron applies the SiLU gate after it. ult-trainer builds it like the
    other norms (zero-centered); it was scale-one here until 2026-12-06."""


class FlashCoreAttention(nn.Module):
    """Causal flash attention for the full-attention layers (and the MTP layer).

    Replaces Megatron's local unfused DotProductAttention (baddbmm -> softmax -> bmm with an
    s x s score matrix) with PyTorch SDPA on the flash backend, which is what real Qwen3.5
    training uses. The backend is forced, so a host or simulator that cannot run flash fails
    loudly instead of silently switching kernels. Grouped KV heads go to the kernel natively
    (enable_gqa) without the repeat_interleave copies of the unfused path. The causal mask is
    implicit (is_causal); no mask tensor is read. Same signature as DotProductAttention.
    """

    def __init__(self, config, layer_number, attn_mask_type, attention_type,
                 attention_dropout=None, softmax_scale=None, cp_comm_type=None,
                 pg_collection=None, **_):
        super().__init__()
        from megatron.core.transformer.enums import AttnMaskType
        if attn_mask_type != AttnMaskType.causal:
            raise ValueError(f"FlashCoreAttention supports causal masks only, got {attn_mask_type}")
        dropout = config.attention_dropout if attention_dropout is None else attention_dropout
        if dropout:
            raise ValueError("FlashCoreAttention assumes attention_dropout == 0")
        if getattr(config, "context_parallel_size", 1) != 1:
            raise ValueError("FlashCoreAttention does not support context parallelism")
        self.config = config
        self.softmax_scale = softmax_scale  # None = 1/sqrt(head_dim), Megatron's default too

    def forward(self, query, key, value, attention_mask=None, attn_mask_type=None,
                attention_bias=None, packed_seq_params=None):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        if attention_bias is not None or packed_seq_params is not None:
            raise ValueError("FlashCoreAttention supports neither attention_bias nor packed sequences")
        sq, b, heads, head_dim = query.shape
        # [s, b, h, d] -> [b, h, s, d]
        q, k, v = (t.permute(1, 2, 0, 3) for t in (query, key, value))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=self.softmax_scale,
                enable_gqa=k.shape[1] != heads)
        # [b, h, s, d] -> [s, b, h * d]
        return out.permute(2, 0, 1, 3).reshape(sq, b, heads * head_dim)


def require_hybrid_kernels():
    if os.environ.get("PHANTORA") is not None:
        from qwen_hybrid_kernels import install_simulation_kernels
        install_simulation_kernels()


def slice_replicated_gate(gate, heads_per_partition, groups, tp_size, tp_rank):
    """The output-gate heads one TP rank owns when TP > KV groups: the same slice Megatron
    takes from the query (attention.py, step 4 of "num_query_groups < world_size")."""
    per_group = tp_size // groups
    size = heads_per_partition // per_group
    index = tp_rank % per_group
    return gate[:, :, index * size:(index + 1) * size, :]


def install_gate_replication_backport():
    """Megatron Core 0.16.0 with attention_output_gate and TP > num_query_groups slices the
    query to this rank's heads but leaves the gate at all heads of the KV group, so
    _apply_output_gate fails (gate.view(*x.shape)). Later Megatron slices the gate the same
    way (ult-trainer's vendored 0.19, get_query_key_value_tensors); this applies that slice.
    A no-op when TP <= num_query_groups, i.e. for every run before 2026-12-05."""
    from megatron.core import parallel_state
    from megatron.core.transformer.attention import SelfAttention
    if getattr(SelfAttention, "_qh_gate_backport", False):
        return
    original = SelfAttention.get_query_key_value_tensors

    def get_query_key_value_tensors(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if len(out) != 4 or self.config.num_query_groups >= self.world_size:
            return out
        query, key, value, gate = out
        if gate.shape[2] != query.shape[2]:   # not already sliced by a newer Megatron
            gate = slice_replicated_gate(gate, self.num_attention_heads_per_partition, self.config.num_query_groups,
                                         self.world_size, parallel_state.get_tensor_model_parallel_rank())
        return query, key, value, gate

    SelfAttention.get_query_key_value_tensors = get_query_key_value_tensors
    SelfAttention._qh_gate_backport = True


def transformer_overrides(workload):
    model = workload.model
    return dict(
        transformer_impl="local",
        experimental_attention_variant="gated_delta_net", linear_attention_freq=4,
        linear_conv_kernel_dim=model.conv_kernel_dim,
        linear_key_head_dim=model.linear_key_head_dim,
        linear_value_head_dim=model.linear_value_head_dim,
        linear_num_key_heads=model.linear_num_key_heads,
        linear_num_value_heads=model.linear_num_value_heads,
        attention_output_gate=True, attention_dropout=0.0, hidden_dropout=0.0,
        layernorm_epsilon=model.rms_norm_eps, layernorm_zero_centered_gamma=True,
        bias_activation_fusion=False, bias_dropout_fusion=False,
        masked_softmax_fusion=False, persist_layer_norm=False,
        # None (not 0) keeps Megatron's MTP code paths fully off, as in every run before QH-07w.
        mtp_num_layers=workload.mtp_num_layers or None,
    )


def install_gdn_forward_backport():
    """Megatron 0.19's GatedDeltaNet.forward on the 0.16.0 class (ult-trainer runs 0.19).

    Differences from 0.16.0 (docs/harness_vs_ult_trainer_audit.md A3, A4):
    - the convolution is flash-linear-attention's Triton causal_conv1d on [batch, seq, channels];
      0.16.0 transposes to [batch, channels, seq], copies, and calls the causal-conv1d package;
    - one l2norm over query and key together instead of one each.
    Everything else is 0.16.0's own code. Context parallelism, packed sequences, inference and
    deterministic mode are not part of the hybrid workload and go to the original forward."""
    import torch.nn.functional as F
    import megatron.core.ssm.gated_delta_net as gdn
    cls = gdn.GatedDeltaNet
    if getattr(cls, "_qh_forward_backport", False):
        return
    original = cls.forward

    def forward(self, hidden_states, *args, **kwargs):
        if len(args) > 1:
            raise RuntimeError("GatedDeltaNet.forward backport expects keyword arguments after attention_mask")
        if (self.config.deterministic_mode or getattr(self, "sp_size", 1) != 1
                or any(kwargs.get(name) is not None for name in ("inference_context", "inference_params", "packed_seq_params"))):
            return original(self, hidden_states, *args, **kwargs)
        import fla.modules.convolution as convolution   # resolved per call: simulation installs a stand-in
        seq_len, batch, _ = hidden_states.shape
        qkvzba, _ = self.in_proj(hidden_states)
        qkvzba = qkvzba.transpose(0, 1)   # s b x -> b s x
        qkv, gate, beta, alpha = torch.split(
            qkvzba,
            [(self.qk_dim * 2 + self.v_dim) // self.tp_size, self.v_dim // self.tp_size,
             self.num_value_heads // self.tp_size, self.num_value_heads // self.tp_size],
            dim=-1,
        )
        gate = gate.reshape(batch, seq_len, -1, self.value_head_dim)
        beta = beta.reshape(batch, seq_len, -1)
        alpha = alpha.reshape(batch, seq_len, -1)

        assert self.activation in ["silu", "swish"]
        qkv, _ = convolution.causal_conv1d(
            x=qkv,   # FLA's convolution takes [b, s, d]
            weight=self.conv1d.weight.squeeze(1),   # d, 1, w -> d, w
            bias=self.conv1d.bias,
            activation=self.activation,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=None,
        )

        # 0.19 _prepare_qkv_for_gated_delta_rule
        query_key, value = torch.split(qkv, [2 * self.qk_dim // self.tp_size, self.v_dim // self.tp_size], dim=-1)
        query_key = query_key.reshape(batch, seq_len, -1, self.key_head_dim)
        value = value.reshape(batch, seq_len, -1, self.value_head_dim)
        if self.use_qk_l2norm:
            query_key = gdn.l2norm(query_key.contiguous())
        heads = self.qk_dim // self.tp_size // self.key_head_dim
        query, key = torch.split(query_key, [heads, heads], dim=2)
        if self.num_value_heads // self.num_key_heads > 1:
            repeat = self.num_value_heads // self.num_key_heads
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        gate, beta, alpha = gate.contiguous(), beta.contiguous(), alpha.contiguous()

        # 0.19 _compute_g_and_beta
        g = -self.A_log.exp() * F.softplus(alpha.float() + self.dt_bias)   # in fp32
        beta = beta.sigmoid()

        core_attn_out, _ = gdn.chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
        )
        norm_out = self._apply_gated_norm(core_attn_out, gate)
        norm_out = norm_out.reshape(batch, seq_len, -1).transpose(0, 1).contiguous()   # b s x -> s b x
        return self.out_proj(norm_out)

    cls.forward = forward
    cls._qh_forward_backport = True


def build_hybrid_spec(workload, pp_rank):
    require_hybrid_kernels()
    install_gate_replication_backport()
    install_gdn_forward_backport()
    from causal_conv1d import causal_conv1d_fn
    if not callable(causal_conv1d_fn):
        raise RuntimeError("hybrid requires the fused causal_conv1d implementation")
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules

    base = get_gpt_layer_local_spec(normalization="RMSNorm", qk_layernorm=True)
    layers = [_layer_spec(base, layer_type) for _, layer_type in workload.pipeline_layers(pp_rank)]
    return TransformerBlockSubmodules(layer_specs=layers, layer_norm=QwenRMSNorm)


def _layer_spec(base, layer_type):
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet, GatedDeltaNetSubmodules
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
    from megatron.core.transformer.spec_utils import ModuleSpec

    layer = deepcopy(base)
    layer.submodules.input_layernorm = QwenRMSNorm
    layer.submodules.pre_mlp_layernorm = QwenRMSNorm
    if layer_type == "gdn":
        layer.submodules.self_attention = ModuleSpec(
            module=GatedDeltaNet,
            params=dict(bias=False, conv_bias=False, use_qk_l2norm=True),
            submodules=GatedDeltaNetSubmodules(
                in_proj=ColumnParallelLinear, out_norm=GDNOutputRMSNorm,
                out_proj=RowParallelLinear,
            ),
        )
    else:
        attention = layer.submodules.self_attention.submodules
        attention.q_layernorm = QwenRMSNorm
        attention.k_layernorm = QwenRMSNorm
        # Flash attention always (since 2026-11-22); earlier runs used Megatron's local unfused path.
        attention.core_attention = FlashCoreAttention
    return layer


def build_hybrid_mtp_spec(workload, pp_rank):
    """Qwen3.5 MTP block for the stage that owns it, or None.

    Checkpoint layout (mtp.*): pre_fc_norm_embedding / pre_fc_norm_hidden -> fc (2h -> h) ->
    one gated full-attention layer with Q/K norm and dense SwiGLU MLP -> norm -> the shared,
    tied LM head. Megatron's MTP layer has the same pieces (enorm, hnorm, eh_proj,
    transformer_layer, final_layernorm); the norms here are Qwen's zero-centered RMSNorm.
    """
    if not workload.mtp_num_layers or pp_rank != workload.pipeline_parallel_size - 1:
        return None
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.transformer.multi_token_prediction import (
        MultiTokenPredictionBlockSubmodules, MultiTokenPredictionLayer,
        MultiTokenPredictionLayerSubmodules,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    base = get_gpt_layer_local_spec(normalization="RMSNorm", qk_layernorm=True)
    layer = ModuleSpec(
        module=MultiTokenPredictionLayer,
        submodules=MultiTokenPredictionLayerSubmodules(
            enorm=QwenRMSNorm, hnorm=QwenRMSNorm, eh_proj=ColumnParallelLinear,
            transformer_layer=_layer_spec(base, "full_attention"), layer_norm=QwenRMSNorm,
        ),
    )
    return MultiTokenPredictionBlockSubmodules(layer_specs=[layer] * workload.mtp_num_layers)


def _mtp_output_weight_unused(model):
    """True on a stage that owns MTP but not the input embedding, with tied embeddings."""
    return (getattr(model, "mtp_process", False) and not model.pre_process
            and model.post_process and model.share_embeddings_and_output_weights)


def drop_unused_mtp_output_weight(model):
    """Remove the output-layer weight Megatron Core 0.16 allocates but never uses with MTP + PP.

    On a last pipeline stage that owns MTP, Megatron keeps a copy of the word embedding and, with
    tied embeddings, computes the logits from it (shared_embedding_or_output_weight). The output
    layer still allocates its own weight there (skip_weight_param_allocation only checks
    pre_process), which never receives a gradient; DDP with overlap_grad_reduce then fails the
    per-parameter ready-count assertion in zero_grad_buffer. PP 1 is unaffected (pre_process is
    true on the MTP stage). Call before wrapping in DDP. Returns True if a weight was removed.
    """
    model = getattr(model, "module", model)
    if not _mtp_output_weight_unused(model) or model.output_layer.weight is None:
        return False
    model.output_layer.weight = None
    return True


def finalize_hybrid_grads(model, *args, reduce_out_norm=True, **kwargs):
    """Retain Megatron DP/QK reductions and sum shared GDN scales across TP.

    reduce_out_norm=False skips the GDN out_norm all-reduces, as Megatron 0.19 does."""
    from megatron.core import parallel_state
    from megatron.core.distributed import finalize_model_grads

    finalize_model_grads(model, *args, **kwargs)
    if not reduce_out_norm:
        return
    group = parallel_state.get_tensor_model_parallel_group()
    if torch.distributed.get_world_size(group) == 1:
        return
    for chunk in model if isinstance(model, list) else [model]:
        for name, param in chunk.named_parameters():
            if name.endswith("self_attention.out_norm.weight") and param.requires_grad:
                grad = getattr(param, "main_grad", None)
                if grad is None:
                    grad = param.grad
                if grad is None:
                    raise RuntimeError(f"missing hybrid output norm gradient: {name}")
                torch.distributed.all_reduce(grad, op=torch.distributed.ReduceOp.SUM, group=group)


def validate_hybrid_structure(model, workload, pp_rank):
    """Actual-model smoke assertions; equations/kernel and HF fidelity are separate gates."""
    model = getattr(model, "module", model)
    expected = workload.pipeline_layers(pp_rank)
    layers = model.decoder.layers
    if len(layers) != len(expected):
        raise RuntimeError("hybrid local layer count mismatch")
    checked = []
    dims, tp = workload.model, workload.stage_tp_sizes[pp_rank]
    def shape(parameter, expected, name):
        if tuple(parameter.shape) != expected:
            raise RuntimeError(f"hybrid {name} shape mismatch: {tuple(parameter.shape)} != {expected}")
    for layer, (global_index, kind) in zip(layers, expected):
        if layer.layer_number != global_index + 1:
            raise RuntimeError("hybrid global pipeline layer index mismatch")
        attention = layer.self_attention
        actual_gdn = attention.__class__.__name__ == "GatedDeltaNet"
        if actual_gdn != (kind == "gdn"):
            raise RuntimeError("hybrid attention pattern mismatch")
        shape(layer.mlp.linear_fc1.weight, (2 * dims.ffn_hidden_size // tp, dims.hidden_size), "SwiGLU fc1")
        shape(layer.mlp.linear_fc2.weight, (dims.hidden_size, dims.ffn_hidden_size // tp), "SwiGLU fc2")
        if actual_gdn:
            key_dim = dims.linear_key_head_dim * dims.linear_num_key_heads
            value_dim = dims.linear_value_head_dim * dims.linear_num_value_heads
            shape(attention.in_proj.weight, ((2 * key_dim + 2 * value_dim + 2 * dims.linear_num_value_heads) // tp, dims.hidden_size), "GDN input projection")
            shape(attention.conv1d.weight, ((2 * key_dim + value_dim) // tp, 1, dims.conv_kernel_dim), "GDN convolution")
            shape(attention.A_log, (dims.linear_num_value_heads // tp,), "GDN A_log")
            shape(attention.dt_bias, (dims.linear_num_value_heads // tp,), "GDN dt_bias")
            expected_norm = (workload.model.linear_value_head_dim,)
            if tuple(attention.out_norm.weight.shape) != expected_norm:
                raise RuntimeError("shared GDN output norm shape mismatch")
            if tuple(attention.out_proj.weight.shape) != (workload.model.hidden_size,
                    workload.model.linear_num_value_heads * workload.model.linear_value_head_dim // tp):
                raise RuntimeError("GDN output projection shape mismatch")
        else:
            shape(attention.linear_qkv.weight, ((2 * dims.num_attention_heads + 2 * dims.num_query_groups) * dims.head_dim // tp, dims.hidden_size), "gated QKV")
            shape(attention.linear_proj.weight, (dims.hidden_size, dims.num_attention_heads * dims.head_dim // tp), "attention projection")
            shape(attention.q_layernorm.weight, (dims.head_dim,), "Q norm")
            shape(attention.k_layernorm.weight, (dims.head_dim,), "K norm")
            if not isinstance(attention.core_attention, FlashCoreAttention):
                raise RuntimeError("hybrid full attention must use FlashCoreAttention")
        checked.append(dict(global_layer=global_index, kind=kind))
    mtp = getattr(model, "mtp", None)
    owns_mtp = workload.mtp_num_layers and pp_rank == workload.pipeline_parallel_size - 1
    if not owns_mtp:
        if mtp is not None:
            raise RuntimeError("hybrid MTP block built on a stage that should not own it")
        return checked
    if mtp is None or len(mtp.layers) != workload.mtp_num_layers:
        raise RuntimeError("hybrid MTP layer count mismatch")
    if _mtp_output_weight_unused(model) and model.output_layer.weight is not None:
        raise RuntimeError("unused output-layer weight on the MTP stage; call drop_unused_mtp_output_weight")
    for depth, mtp_layer in enumerate(mtp.layers):
        shape(mtp_layer.eh_proj.weight, (dims.hidden_size // tp, 2 * dims.hidden_size), "MTP eh_proj")
        for name in ("enorm", "hnorm", "final_layernorm"):
            if not isinstance(getattr(mtp_layer, name), QwenRMSNorm):
                raise RuntimeError(f"hybrid MTP {name} is not Qwen RMSNorm")
        layer = mtp_layer.transformer_layer
        attention = layer.self_attention
        if attention.__class__.__name__ == "GatedDeltaNet":
            raise RuntimeError("hybrid MTP layer must use full attention")
        shape(attention.linear_qkv.weight, ((2 * dims.num_attention_heads + 2 * dims.num_query_groups) * dims.head_dim // tp, dims.hidden_size), "MTP gated QKV")
        shape(attention.q_layernorm.weight, (dims.head_dim,), "MTP Q norm")
        if not isinstance(attention.core_attention, FlashCoreAttention):
            raise RuntimeError("hybrid MTP attention must use FlashCoreAttention")
        shape(layer.mlp.linear_fc1.weight, (2 * dims.ffn_hidden_size // tp, dims.hidden_size), "MTP SwiGLU fc1")
        checked.append(dict(mtp_depth=depth, kind="mtp_full_attention"))
    return checked
