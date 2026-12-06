"""Run with python3 -m unittest discover -s tests -p test_qwen_hybrid_config.py."""

import unittest
from dataclasses import replace

from qwen_hybrid_config import DEBUG_MODEL, HYBRID_PRESETS, QWEN35_9B, HybridConfig


class HybridConfigTests(unittest.TestCase):
    def test_text_preset_keeps_explicit_attention_dimensions(self):
        config = HybridConfig(model=QWEN35_9B)
        self.assertEqual(config.model.num_layers, 32)
        self.assertEqual(config.model.layer_types.count("full_attention"), 8)
        self.assertEqual(config.model.head_dim, 256)
        self.assertEqual(config.model.linear_key_head_dim, 128)
        self.assertEqual(config.model.linear_value_head_dim, 128)

    def test_08b_preset_supports_two_tensor_shards_with_tied_embeddings(self):
        model = HYBRID_PRESETS["0.8b"]
        config = HybridConfig(model=model, tensor_parallel_size=2, world_size=2)
        self.assertEqual(config.pipeline_layers(0), tuple(enumerate(
            ("gdn", "gdn", "gdn", "full_attention") * 6,
        )))
        self.assertEqual((model.hidden_size, model.ffn_hidden_size, model.vocab_size), (1024, 3584, 248320))
        self.assertEqual((model.num_attention_heads, model.num_query_groups, model.head_dim), (8, 2, 256))
        self.assertEqual((model.linear_num_key_heads, model.linear_num_value_heads,
                          model.linear_key_head_dim, model.linear_value_head_dim), (16, 16, 128, 128))
        self.assertTrue(model.tie_word_embeddings)
        self.assertFalse(DEBUG_MODEL.tie_word_embeddings)
        self.assertFalse(QWEN35_9B.tie_word_embeddings)

    def test_08b_four_layer_preset_keeps_layer_shapes(self):
        from dataclasses import replace
        full, short = HYBRID_PRESETS["0.8b"], HYBRID_PRESETS["0.8b-l4"]
        self.assertEqual(replace(short, name=full.name, num_layers=full.num_layers), full)
        config = HybridConfig(model=short, tensor_parallel_size=2, world_size=2)
        self.assertEqual(config.pipeline_layers(0), tuple(enumerate(
            ("gdn", "gdn", "gdn", "full_attention"),
        )))

    def test_08b_reduced_depth_presets_keep_shapes_pattern_and_mtp(self):
        from dataclasses import replace
        full = HYBRID_PRESETS["0.8b"]
        for depth in (4, 8, 12, 16):
            with self.subTest(depth=depth):
                short = HYBRID_PRESETS[f"0.8b-l{depth}"]
                self.assertEqual(short.num_layers, depth)
                self.assertEqual(replace(short, name=full.name, num_layers=full.num_layers), full)
                self.assertEqual(short.layer_types, ("gdn", "gdn", "gdn", "full_attention") * (depth // 4))
                HybridConfig(model=short, tensor_parallel_size=2, world_size=2, mtp_num_layers=1)

    def test_global_pattern_and_crossing_pipeline_boundary(self):
        config = HybridConfig(model=replace(DEBUG_MODEL, num_layers=12), pipeline_parallel_size=2, world_size=2)
        self.assertEqual(config.pipeline_layers(1), (
            (6, "gdn"), (7, "full_attention"), (8, "gdn"),
            (9, "gdn"), (10, "gdn"), (11, "full_attention"),
        ))
        joined = config.pipeline_layers(0) + config.pipeline_layers(1)
        self.assertEqual(joined, tuple(enumerate(config.model.layer_types)))

    def test_uneven_pipeline_split(self):
        # 5 layers is not divisible by PP=2, but an explicit split makes it valid.
        model = replace(DEBUG_MODEL, num_layers=5)
        config = HybridConfig(model=model, pipeline_parallel_size=2, world_size=2,
                              pipeline_stage_layers=(2, 3))
        self.assertEqual(config.pipeline_layers(0), ((0, "gdn"), (1, "gdn")))
        self.assertEqual(config.pipeline_layers(1), ((2, "gdn"), (3, "full_attention"), (4, "gdn")))
        joined = config.pipeline_layers(0) + config.pipeline_layers(1)
        self.assertEqual(joined, tuple(enumerate(model.layer_types)))
        for split in ((2, 2), (5,), (0, 5), (1, 2, 2)):
            with self.subTest(split=split), self.assertRaises(ValueError):
                HybridConfig(model=model, pipeline_parallel_size=2, world_size=2,
                             pipeline_stage_layers=split)

    def test_validation_matrix_has_exact_batch(self):
        for tp, dp, pp, ga in ((1, 1, 1, 8), (2, 1, 1, 8), (1, 2, 1, 4), (1, 1, 2, 8), (2, 2, 2, 4)):
            with self.subTest(tp=tp, dp=dp, pp=pp):
                config = HybridConfig(tensor_parallel_size=tp, data_parallel_size=dp,
                                      pipeline_parallel_size=pp, world_size=tp * dp * pp,
                                      gradient_accumulation=ga)
                self.assertEqual(config.effective_batch_size, 8)
                self.assertEqual(config.tokens_per_iteration, 1024)
                self.assertEqual(config.gradient_accumulation, ga)

    def test_pp_does_not_inflate_accumulation(self):
        config = HybridConfig(pipeline_parallel_size=2, world_size=2,
                              gradient_accumulation=1, global_batch_size=1)
        self.assertEqual(config.gradient_accumulation, 1)
        self.assertEqual(config.effective_batch_size, 1)

    def test_world_and_batch_mismatch_rejected(self):
        for kwargs in ({"world_size": 2}, {"global_batch_size": 16}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HybridConfig(**kwargs)

    def test_positive_integer_fields(self):
        for name in ("sequence_length", "micro_batch_size", "gradient_accumulation", "tensor_parallel_size"):
            for value in (0, -1, True, 1.5):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    HybridConfig(**{name: value})

    def test_unsupported_modes_rejected(self):
        cases = {"context_parallel_size": 2, "expert_parallel_size": 2,
                 "sequence_parallel": True, "virtual_pipeline_size": 1,
                 "recompute_activations": True, "packed_sequences": True,
                 "use_cache": True, "vision": True, "dtype": "float16"}
        for name, value in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                HybridConfig(**{name: value})

    def test_mtp_depth_bounded_by_checkpoint(self):
        from qwen_hybrid_config import QWEN35_08B, QWEN35_08B_L4, QWEN35_9B
        for model in (QWEN35_08B, QWEN35_08B_L4, QWEN35_9B):
            self.assertEqual(model.mtp_num_hidden_layers, 1)
            self.assertEqual(HybridConfig(model=model, tensor_parallel_size=2, world_size=2, mtp_num_layers=1).mtp_num_layers, 1)
        self.assertEqual(HybridConfig().mtp_num_layers, 0)
        for value in (-1, True, 1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                HybridConfig(model=QWEN35_08B, mtp_num_layers=value)
        with self.assertRaisesRegex(ValueError, "MTP layer"):
            HybridConfig(model=QWEN35_08B, mtp_num_layers=2)
        with self.assertRaisesRegex(ValueError, "MTP layer"):
            HybridConfig(mtp_num_layers=1)  # debug fixture has no MTP layer
        with self.assertRaisesRegex(ValueError, "full attention"):
            HybridConfig(model=replace(DEBUG_MODEL, num_layers=5, mtp_num_hidden_layers=1), mtp_num_layers=1)

    def test_partition_and_head_divisibility(self):
        for model, kwargs in (
            (replace(DEBUG_MODEL, num_layers=5), {"pipeline_parallel_size": 2}),
            (replace(DEBUG_MODEL, linear_num_key_heads=1), {"tensor_parallel_size": 2}),
            (replace(DEBUG_MODEL, ffn_hidden_size=769), {"tensor_parallel_size": 2}),
        ):
            with self.subTest(model=model), self.assertRaises(ValueError):
                HybridConfig(model=model, world_size=2, **kwargs)

    def test_tp_above_kv_groups_uses_megatron_kv_replication(self):
        # 0.8B: 8 heads, 2 KV groups. TP 4 and 8 are multiples of the group count, so Megatron
        # replicates the KV group per rank; the per-rank weight shards stay whole.
        model = HYBRID_PRESETS["0.8b"]
        for tp in (4, 8):
            with self.subTest(tp=tp):
                config = HybridConfig(model=model, tensor_parallel_size=tp, world_size=tp)
                self.assertEqual(config.stage_tp_sizes, (tp,))
        config = HybridConfig(model=model, tensor_parallel_size=8, pipeline_parallel_size=3, world_size=20,
                              pipeline_stage_layers=(6, 8, 10), stage_tensor_parallel_sizes=(8, 4, 8))
        self.assertEqual(config.stage_tp_sizes, (8, 4, 8))
        with self.assertRaisesRegex(ValueError, "num_attention_heads must be divisible by TP"):
            HybridConfig(model=model, tensor_parallel_size=16, world_size=16)
        # one KV group at TP 2 (rejected before 2026-12-05) is the same replication case
        HybridConfig(model=replace(DEBUG_MODEL, num_query_groups=1), tensor_parallel_size=2, world_size=2)

    def test_model_head_and_rotary_constraints(self):
        for kwargs in ({"num_query_groups": 3}, {"linear_num_value_heads": 7},
                       {"partial_rotary_factor": 0}, {"partial_rotary_factor": 0.1},
                       {"head_dim": 0}, {"rms_norm_eps": 0}, {"conv_kernel_dim": 5},
                       {"rotary_base": float("inf")}, {"rotary_base": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(DEBUG_MODEL, **kwargs)

    def test_invalid_stage_rejected(self):
        for stage in (-1, 1, True, 0.5):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                HybridConfig().pipeline_layers(stage)


if __name__ == "__main__":
    unittest.main()
