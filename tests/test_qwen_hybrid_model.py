import argparse
from dataclasses import replace
import os
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from qwen_hybrid_config import DEBUG_MODEL, HybridConfig, configure_hybrid_args
from qwen_hybrid_model import (
    FlashCoreAttention, GDNOutputRMSNorm, QwenRMSNorm, build_hybrid_mtp_spec, build_hybrid_spec,
    drop_unused_mtp_output_weight, finalize_hybrid_grads, install_gate_replication_backport, require_hybrid_kernels,
    slice_replicated_gate, transformer_overrides, validate_hybrid_structure,
)


def fake_modules(exports):
    modules = {}
    for path, attributes in exports.items():
        parts = path.split(".")
        for end in range(1, len(parts) + 1):
            name = ".".join(parts[:end])
            if name not in modules:
                modules[name] = ModuleType(name)
        modules[path].__dict__.update(attributes)
    return modules


class HybridModelTests(unittest.TestCase):
    def test_actual_structure_guard_with_explicit_doubles(self):
        workload = HybridConfig()
        class GatedDeltaNet: pass
        layers = []
        for index, kind in workload.pipeline_layers(0):
            attention = GatedDeltaNet() if kind == "gdn" else SimpleNamespace()
            if kind == "gdn":
                dims = workload.model
                key_dim = dims.linear_key_head_dim * dims.linear_num_key_heads
                value_dim = dims.linear_value_head_dim * dims.linear_num_value_heads
                attention.in_proj = SimpleNamespace(weight=torch.empty(2 * key_dim + 2 * value_dim + 2 * dims.linear_num_value_heads, dims.hidden_size))
                attention.conv1d = SimpleNamespace(weight=torch.empty(2 * key_dim + value_dim, 1, dims.conv_kernel_dim))
                attention.A_log = torch.empty(dims.linear_num_value_heads)
                attention.dt_bias = torch.empty(dims.linear_num_value_heads)
                attention.out_norm = SimpleNamespace(weight=torch.empty(workload.model.linear_value_head_dim))
                attention.out_proj = SimpleNamespace(weight=torch.empty(workload.model.hidden_size, workload.model.linear_num_value_heads * workload.model.linear_value_head_dim))
            if kind != "gdn":
                dims = workload.model
                attention.linear_qkv = SimpleNamespace(weight=torch.empty((2 * dims.num_attention_heads + 2 * dims.num_query_groups) * dims.head_dim, dims.hidden_size))
                attention.linear_proj = SimpleNamespace(weight=torch.empty(dims.hidden_size, dims.num_attention_heads * dims.head_dim))
                attention.q_layernorm = SimpleNamespace(weight=torch.empty(dims.head_dim))
                attention.k_layernorm = SimpleNamespace(weight=torch.empty(dims.head_dim))
                attention.core_attention = FlashCoreAttention.__new__(FlashCoreAttention)
            mlp = SimpleNamespace(linear_fc1=SimpleNamespace(weight=torch.empty(2 * workload.model.ffn_hidden_size, workload.model.hidden_size)),
                linear_fc2=SimpleNamespace(weight=torch.empty(workload.model.hidden_size, workload.model.ffn_hidden_size)))
            layers.append(SimpleNamespace(layer_number=index + 1, self_attention=attention, mlp=mlp))
        model = SimpleNamespace(decoder=SimpleNamespace(layers=layers))
        self.assertEqual(len(validate_hybrid_structure(model, workload, 0)), 4)
        full = next(layer.self_attention for layer in layers if not isinstance(layer.self_attention, GatedDeltaNet))
        flash, full.core_attention = full.core_attention, SimpleNamespace()   # e.g. Megatron's unfused path
        with self.assertRaisesRegex(RuntimeError, "FlashCoreAttention"): validate_hybrid_structure(model, workload, 0)
        full.core_attention = flash
        layers[0].layer_number = 99
        with self.assertRaises(RuntimeError): validate_hybrid_structure(model, workload, 0)

    def test_norm_equations_and_gradients(self):
        config = SimpleNamespace(params_dtype=torch.bfloat16, sequence_parallel=False, use_cpu_initialization=True)
        for cls, centered in ((QwenRMSNorm, True), (GDNOutputRMSNorm, False)):
            norm = cls(config, 8)
            x = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)
            with torch.no_grad():
                norm.weight.copy_(torch.linspace(-0.5, 0.5, 8))
            value = x.float()
            reference = value / torch.sqrt(value.square().mean(-1, keepdim=True) + 1e-6)
            reference = (reference * (norm.weight.float() + 1)).to(x.dtype) if centered else norm.weight * reference.to(x.dtype)
            actual = norm(x)
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(actual, reference))
            actual.square().sum().backward()
            self.assertIsNotNone(x.grad)
            self.assertIsNotNone(norm.weight.grad)

    def test_gdn_norm_bfloat16_rounding_matches_cast_before_scale(self):
        config = SimpleNamespace(params_dtype=torch.bfloat16, sequence_parallel=False, use_cpu_initialization=True)
        norm = GDNOutputRMSNorm(config, 32)
        x = torch.linspace(0.1, 2.7, 32, dtype=torch.bfloat16).view(1, 32)
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(0.3, 1.7, 32))
        value = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        expected = norm.weight * value.to(x.dtype)
        late_cast = (norm.weight.float() * value).to(x.dtype)
        self.assertFalse(torch.equal(expected, late_cast))
        self.assertTrue(torch.equal(norm(x), expected))

    def test_shared_output_norm_gradient_is_sum_of_head_shards(self):
        config = SimpleNamespace(params_dtype=torch.float32, sequence_parallel=False, use_cpu_initialization=True)
        x = torch.randn(2, 8, 16)
        gate = torch.randn_like(x)
        full = GDNOutputRMSNorm(config, 16)
        (full(x) * torch.nn.functional.silu(gate)).square().sum().backward()
        grads = []
        for xs, gs in zip(x.chunk(2, dim=1), gate.chunk(2, dim=1)):
            shard = GDNOutputRMSNorm(config, 16)
            (shard(xs) * torch.nn.functional.silu(gs)).square().sum().backward()
            grads.append(shard.weight.grad)
        torch.testing.assert_close(full.weight.grad, grads[0] + grads[1])

    def test_gate_replication_backport_slices_gate_like_megatron_slices_query(self):
        # 0.8B at TP 4 and TP 8: 8 heads, 2 KV groups. Megatron hands every rank the 4 query
        # heads of its KV group and keeps heads/TP of them; the gate must get the same slice.
        for tp_size in (4, 8):
            heads_per_partition, groups = 8 // 2, 2
            gate = torch.arange(heads_per_partition).view(1, 1, -1, 1).expand(3, 1, -1, 5)
            kept = []
            for tp_rank in range(tp_size):
                part = slice_replicated_gate(gate, heads_per_partition, groups, tp_size, tp_rank)
                self.assertEqual(part.shape, (3, 1, 8 // tp_size, 5))
                kept.append(part[0, 0, :, 0].tolist())
            per_group = tp_size // groups
            # ranks of one KV group cover its heads once, in order; the next group starts over
            self.assertEqual(sum(kept[:per_group], []), list(range(heads_per_partition)))
            self.assertEqual(kept[:per_group], kept[per_group:])

        class Attention:
            def get_query_key_value_tensors(self, *args, **kwargs):
                return self.result

        state = SimpleNamespace(get_tensor_model_parallel_rank=lambda: 3)
        modules = fake_modules({"megatron.core.transformer.attention": {"SelfAttention": Attention}})
        modules["megatron.core"].parallel_state = state
        with patch.dict(sys.modules, modules):
            install_gate_replication_backport()
            install_gate_replication_backport()   # idempotent
            attention = Attention()
            attention.config = SimpleNamespace(num_query_groups=2)
            attention.num_attention_heads_per_partition = 4
            query, gate = torch.zeros(3, 1, 1, 5), torch.arange(4.0).view(1, 1, 4, 1).expand(3, 1, 4, 5)
            attention.world_size, attention.result = 8, (query, "k", "v", gate)
            out = attention.get_query_key_value_tensors()
            self.assertEqual(out[3].shape, query.shape)
            self.assertEqual(out[3][0, 0, 0, 0].item(), 3.0)   # rank 3 of 8: fourth head of group 0
            attention.result = (query, "k", "v")                # no output gate
            self.assertEqual(len(attention.get_query_key_value_tensors()), 3)
            attention.world_size, attention.result = 2, (query, "k", "v", gate)   # TP <= groups: untouched
            self.assertIs(attention.get_query_key_value_tensors()[3], gate)

    def test_simulation_installs_kernel_adapters(self):
        with patch.dict(os.environ, {"PHANTORA": "1"}), \
                patch("qwen_hybrid_kernels.install_simulation_kernels") as install:
            require_hybrid_kernels()
        install.assert_called_once_with()

    def test_spec_wiring_and_global_pipeline_pattern_with_test_doubles(self):
        class GDN:
            pass

        class Column:
            pass

        class Row:
            pass

        def local_spec(**kwargs):
            self.assertEqual(kwargs, dict(normalization="RMSNorm", qk_layernorm=True))
            return SimpleNamespace(submodules=SimpleNamespace(
                self_attention=SimpleNamespace(module="full", submodules=SimpleNamespace()),
                mlp=SimpleNamespace(module="local_mlp"),
            ))

        modules = fake_modules({
            "causal_conv1d": {"causal_conv1d_fn": lambda: None},
            "megatron.core.models.gpt.gpt_layer_specs": {"get_gpt_layer_local_spec": local_spec},
            "megatron.core.ssm.gated_delta_net": {"GatedDeltaNet": GDN, "GatedDeltaNetSubmodules": SimpleNamespace},
            "megatron.core.tensor_parallel.layers": {"ColumnParallelLinear": Column, "RowParallelLinear": Row},
            "megatron.core.transformer.spec_utils": {"ModuleSpec": SimpleNamespace},
            "megatron.core.transformer.transformer_block": {"TransformerBlockSubmodules": SimpleNamespace},
        })
        config = HybridConfig(model=replace(DEBUG_MODEL, num_layers=12), pipeline_parallel_size=2, world_size=2)
        with patch.dict(sys.modules, modules), patch.dict(os.environ), \
                patch("qwen_hybrid_model.install_gate_replication_backport") as backport:
            os.environ.pop("PHANTORA", None)
            spec = build_hybrid_spec(config, 1)
        backport.assert_called_once_with()
        self.assertIs(spec.layer_norm, QwenRMSNorm)
        for layer, (_, kind) in zip(spec.layer_specs, config.pipeline_layers(1)):
            self.assertIs(layer.submodules.input_layernorm, QwenRMSNorm)
            self.assertIs(layer.submodules.pre_mlp_layernorm, QwenRMSNorm)
            self.assertEqual(layer.submodules.mlp.module, "local_mlp")
            attention = layer.submodules.self_attention
            if kind == "gdn":
                self.assertIs(attention.module, GDN)
                self.assertIs(attention.submodules.in_proj, Column)
                self.assertIs(attention.submodules.out_proj, Row)
                self.assertIs(attention.submodules.out_norm, GDNOutputRMSNorm)
                self.assertFalse(attention.params["conv_bias"])
            else:
                self.assertIs(attention.submodules.q_layernorm, QwenRMSNorm)
                self.assertIs(attention.submodules.k_layernorm, QwenRMSNorm)
                self.assertIs(attention.submodules.core_attention, FlashCoreAttention)

    def test_mtp_spec_is_qwen_full_attention_on_last_stage_only(self):
        class GDN: pass
        class Column: pass
        class Row: pass
        class MTPLayer: pass

        def local_spec(**kwargs):
            return SimpleNamespace(submodules=SimpleNamespace(
                self_attention=SimpleNamespace(module="full", submodules=SimpleNamespace()),
                mlp=SimpleNamespace(module="local_mlp"),
            ))

        modules = fake_modules({
            "megatron.core.models.gpt.gpt_layer_specs": {"get_gpt_layer_local_spec": local_spec},
            "megatron.core.ssm.gated_delta_net": {"GatedDeltaNet": GDN, "GatedDeltaNetSubmodules": SimpleNamespace},
            "megatron.core.tensor_parallel.layers": {"ColumnParallelLinear": Column, "RowParallelLinear": Row},
            "megatron.core.transformer.spec_utils": {"ModuleSpec": SimpleNamespace},
            "megatron.core.transformer.multi_token_prediction": {
                "MultiTokenPredictionBlockSubmodules": SimpleNamespace, "MultiTokenPredictionLayer": MTPLayer,
                "MultiTokenPredictionLayerSubmodules": SimpleNamespace},
        })
        model = replace(DEBUG_MODEL, num_layers=8, mtp_num_hidden_layers=1)
        config = HybridConfig(model=model, pipeline_parallel_size=2, world_size=2, mtp_num_layers=1)
        with patch.dict(sys.modules, modules):
            self.assertIsNone(build_hybrid_mtp_spec(config, 0))
            self.assertIsNone(build_hybrid_mtp_spec(replace(config, mtp_num_layers=0), 1))
            spec = build_hybrid_mtp_spec(config, 1)
        self.assertEqual(len(spec.layer_specs), 1)
        layer = spec.layer_specs[0]
        self.assertIs(layer.module, MTPLayer)
        sub = layer.submodules
        for norm in (sub.enorm, sub.hnorm, sub.layer_norm):
            self.assertIs(norm, QwenRMSNorm)
        self.assertIs(sub.eh_proj, Column)
        self.assertEqual(sub.transformer_layer.submodules.self_attention.module, "full")
        self.assertIs(sub.transformer_layer.submodules.self_attention.submodules.q_layernorm, QwenRMSNorm)
        self.assertIs(sub.transformer_layer.submodules.self_attention.submodules.core_attention, FlashCoreAttention)
        self.assertIs(sub.transformer_layer.submodules.input_layernorm, QwenRMSNorm)

    def test_structure_guard_checks_mtp_block(self):
        model = replace(DEBUG_MODEL, mtp_num_hidden_layers=1)
        workload = HybridConfig(model=model, mtp_num_layers=1)
        dims = workload.model
        def full_layer():
            attention = SimpleNamespace(
                linear_qkv=SimpleNamespace(weight=torch.empty((2 * dims.num_attention_heads + 2 * dims.num_query_groups) * dims.head_dim, dims.hidden_size)),
                q_layernorm=SimpleNamespace(weight=torch.empty(dims.head_dim)),
                core_attention=FlashCoreAttention.__new__(FlashCoreAttention))
            mlp = SimpleNamespace(linear_fc1=SimpleNamespace(weight=torch.empty(2 * dims.ffn_hidden_size, dims.hidden_size)))
            return SimpleNamespace(self_attention=attention, mlp=mlp)
        config = SimpleNamespace(params_dtype=torch.float32, sequence_parallel=False, use_cpu_initialization=True)
        norm = lambda: QwenRMSNorm(config, dims.hidden_size)
        mtp_layer = SimpleNamespace(eh_proj=SimpleNamespace(weight=torch.empty(dims.hidden_size, 2 * dims.hidden_size)),
                                    enorm=norm(), hnorm=norm(), final_layernorm=norm(), transformer_layer=full_layer())
        # Decoder layers are covered above; here the stage has none, so only the MTP block is checked.
        bare = SimpleNamespace(decoder=SimpleNamespace(layers=[]))
        no_layers = workload
        with patch.object(HybridConfig, "pipeline_layers", return_value=()):
            with self.assertRaisesRegex(RuntimeError, "MTP layer count"):
                validate_hybrid_structure(bare, no_layers, 0)
            bare.mtp = SimpleNamespace(layers=[mtp_layer])
            checked = validate_hybrid_structure(bare, no_layers, 0)
            self.assertEqual(checked, [dict(mtp_depth=0, kind="mtp_full_attention")])
            attention = mtp_layer.transformer_layer.self_attention
            flash, attention.core_attention = attention.core_attention, SimpleNamespace()
            with self.assertRaisesRegex(RuntimeError, "MTP attention must use FlashCoreAttention"):
                validate_hybrid_structure(bare, no_layers, 0)
            attention.core_attention = flash
            mtp_layer.hnorm = SimpleNamespace()
            with self.assertRaisesRegex(RuntimeError, "hnorm"):
                validate_hybrid_structure(bare, no_layers, 0)
            with self.assertRaisesRegex(RuntimeError, "should not own"):
                validate_hybrid_structure(bare, replace(no_layers, mtp_num_layers=0), 0)

    def test_flash_core_attention_matches_causal_gqa_reference_and_rejects_unsupported(self):
        import enum, math
        class AttnMaskType(enum.Enum):
            causal = 1
            padding = 2
        modules = fake_modules({"megatron.core.transformer.enums": {"AttnMaskType": AttnMaskType}})
        config = SimpleNamespace(attention_dropout=0.0, context_parallel_size=1)
        with patch.dict(sys.modules, modules):
            attention = FlashCoreAttention(config, 1, AttnMaskType.causal, None)
            for bad_config, mask in ((SimpleNamespace(attention_dropout=0.1, context_parallel_size=1), AttnMaskType.causal),
                                     (SimpleNamespace(attention_dropout=0.0, context_parallel_size=2), AttnMaskType.causal),
                                     (config, AttnMaskType.padding)):
                with self.assertRaises(ValueError):
                    FlashCoreAttention(bad_config, 1, mask, None)
        torch.manual_seed(0)
        sq, b, heads, groups, d = 16, 2, 4, 2, 8   # [s, b, h, d], grouped KV
        q, k, v = torch.randn(sq, b, heads, d), torch.randn(sq, b, groups, d), torch.randn(sq, b, groups, d)
        out = attention(q, k, v, None)
        self.assertEqual(out.shape, (sq, b, heads * d))
        kr, vr = k.repeat_interleave(heads // groups, 2), v.repeat_interleave(heads // groups, 2)
        scores = torch.einsum("sbhd,tbhd->bhst", q, kr) / math.sqrt(d)
        scores = scores.masked_fill(torch.ones(sq, sq, dtype=torch.bool).triu(1), float("-inf"))
        reference = torch.einsum("bhst,tbhd->sbhd", scores.softmax(-1), vr).reshape(sq, b, heads * d)
        torch.testing.assert_close(out, reference, rtol=1e-4, atol=1e-5)
        with self.assertRaises(ValueError):
            attention(q, k, v, None, attention_bias=torch.zeros(1))

    def test_finalize_keeps_megatron_and_sums_only_gdn_scale(self):
        grad = torch.ones(8)
        param = SimpleNamespace(main_grad=grad, requires_grad=True)
        chunk = SimpleNamespace(named_parameters=lambda: [
            ("decoder.layers.0.self_attention.out_norm.weight", param),
            ("decoder.layers.0.input_layernorm.weight", param),
        ])
        original = Mock()
        modules = fake_modules({
            "megatron.core": {"parallel_state": SimpleNamespace(get_tensor_model_parallel_group=lambda: "tp")},
            "megatron.core.distributed": {"finalize_model_grads": original},
        })
        with patch.dict(sys.modules, modules), patch.object(torch.distributed, "get_world_size", return_value=2), \
                patch.object(torch.distributed, "all_reduce") as reduce:
            finalize_hybrid_grads([chunk], None)
        original.assert_called_once_with([chunk], None)
        reduce.assert_called_once_with(grad, op=torch.distributed.ReduceOp.SUM, group="tp")

    def test_mtp_pp_drops_only_the_unused_output_weight(self):
        def stage(pre, post, mtp, tied=True):
            module = torch.nn.Module()
            module.output_layer = torch.nn.Linear(4, 8, bias=False)
            module.pre_process, module.post_process, module.mtp_process = pre, post, mtp
            module.share_embeddings_and_output_weights = tied
            return SimpleNamespace(module=module)
        last = stage(pre=False, post=True, mtp=True)
        self.assertTrue(drop_unused_mtp_output_weight(last))
        self.assertIsNone(last.module.output_layer.weight)
        self.assertNotIn("output_layer.weight", dict(last.module.named_parameters()))
        self.assertFalse(drop_unused_mtp_output_weight(last))
        for kept in (stage(pre=True, post=True, mtp=True), stage(pre=False, post=True, mtp=False),
                     stage(pre=False, post=True, mtp=True, tied=False)):
            self.assertFalse(drop_unused_mtp_output_weight(kept))
            self.assertIsNotNone(kept.module.output_layer.weight)

    def test_transformer_flags(self):
        overrides = transformer_overrides(HybridConfig())
        self.assertTrue(overrides["attention_output_gate"])
        self.assertEqual(overrides["attention_dropout"], 0)
        self.assertEqual(overrides["hidden_dropout"], 0)
        self.assertEqual(overrides["layernorm_epsilon"], 1e-6)
        self.assertIsNone(overrides["mtp_num_layers"])
        mtp = HybridConfig(model=replace(DEBUG_MODEL, mtp_num_hidden_layers=1), mtp_num_layers=1)
        self.assertEqual(transformer_overrides(mtp)["mtp_num_layers"], 1)


class HybridCliTests(unittest.TestCase):
    def args(self):
        return argparse.Namespace(
            hybrid_preset="debug", tensor_parallel_size=4, pipeline_model_parallel_size=1,
            data_parallel_size=None, global_batch_size=None, micro_batch_size=1,
            sequence_length=4096, gradient_accumulation=1, num_moe_experts=None,
            expert_model_parallel_size=1, virtual_pipeline_model_parallel_size=None,
            recompute_activations=False,
        )

    def test_hybrid_defaults_and_dp_accumulation(self):
        args = self.args()
        config = configure_hybrid_args(args, [], 2)
        self.assertEqual(config.data_parallel_size, 2)
        self.assertEqual(config.gradient_accumulation, 4)
        self.assertEqual(args.tensor_parallel_size, 1)
        self.assertEqual(args.sequence_length, 128)
        self.assertEqual(args.normalization, "RMSNorm")
        self.assertTrue(args.qk_layernorm)

    def test_mtp_layers_flag_reaches_workload(self):
        args = self.args()
        args.hybrid_preset = "0.8b"
        args.tensor_parallel_size = 2
        self.assertEqual(configure_hybrid_args(args, ["--tensor_parallel_size", "2"], 2).mtp_num_layers, 0)
        args = self.args()
        args.hybrid_preset, args.tensor_parallel_size, args.mtp_layers = "0.8b", 2, 1
        self.assertEqual(configure_hybrid_args(args, ["--tensor_parallel_size", "2", "--mtp-layers", "1"], 2).mtp_num_layers, 1)
        args = self.args()
        args.mtp_layers = 1
        with self.assertRaisesRegex(ValueError, "MTP layer"):
            configure_hybrid_args(args, ["--mtp-layers", "1"], 1)

    def test_explicit_accumulation_is_not_rewritten(self):
        args = self.args()
        args.gradient_accumulation = 2
        args.global_batch_size = 4
        config = configure_hybrid_args(args, ["--gradient_accumulation=2"], 2)
        self.assertEqual(config.gradient_accumulation, 2)

    def test_conflicting_architecture_or_batch_rejected(self):
        args = self.args()
        args.num_layers = 8
        with self.assertRaisesRegex(ValueError, "conflicts"):
            configure_hybrid_args(args, ["--num_layers", "8"], 1)
        args = self.args()
        args.gradient_accumulation = 2
        with self.assertRaisesRegex(ValueError, "global_batch_size"):
            configure_hybrid_args(args, ["--gradient_accumulation", "2"], 1)


if __name__ == "__main__":
    unittest.main()
