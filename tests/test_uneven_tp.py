"""Run with python3 -m unittest discover -s tests -p test_uneven_tp.py.

Rank arithmetic only (no torch). Expected groups and routes follow Zhuocong Li's
heterogeneous stage TP in Purdue-ISL/Megatron-Bridge d03fcfe1.
"""

import unittest

from qwen_hybrid_config import QWEN35_08B, HybridConfig
from uneven_tp import (Topology, UnevenRankGenerator, build_stages, parse_stage_tp,
                       uneven_world_size, validate_stage_tp)


class UnevenTPTests(unittest.TestCase):
    def test_parse_and_validate(self):
        self.assertEqual(parse_stage_tp("2,1,2"), (2, 1, 2))
        self.assertIsNone(parse_stage_tp(None))
        self.assertIsNone(parse_stage_tp(""))
        with self.assertRaises(ValueError):
            parse_stage_tp("2,x")
        self.assertEqual(validate_stage_tp([2, 1, 2], 3), (2, 1, 2))
        for sizes, pp in (((2, 1), 3), ((3, 1), 2), ((0, 1), 2)):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                validate_stage_tp(sizes, pp)

    def test_launch_order_and_world(self):
        self.assertEqual(build_stages((1, 2, 1), 2), [[[0], [1]], [[2, 3], [4, 5]], [[6], [7]]])
        self.assertEqual(uneven_world_size((1, 2, 1), 2), 8)
        self.assertEqual(uneven_world_size((2, 1, 2), 1), 5)

    def test_groups(self):
        topology = Topology.from_stage_tp((1, 2, 1), 2)
        self.assertEqual(topology.stage_tp, (1, 2, 1))
        self.assertEqual(topology.tp_groups(), [[0], [1], [2, 3], [4, 5], [6], [7]])
        self.assertEqual(topology.dp_groups(), [[0, 1], [2, 4], [3, 5], [6, 7]])
        self.assertEqual(topology.pipeline_lanes(), [[0, 2, 6], [0, 3, 6], [1, 4, 7], [1, 5, 7]])
        self.assertEqual(topology.model_parallel_groups(), [[0, 2, 3, 6], [1, 4, 5, 7]])
        self.assertEqual(topology.stage_groups(), [[0, 1], [2, 3, 4, 5], [6, 7]])
        self.assertEqual([topology.stage_of(r) for r in range(8)], [0, 0, 1, 1, 1, 1, 2, 2])
        self.assertEqual([topology.tp_size_of(r) for r in range(8)], [1, 1, 2, 2, 2, 2, 1, 1])

    def test_generator_tokens(self):
        topology = Topology.from_stage_tp((2, 1, 2), 1)
        generator = UnevenRankGenerator(topology)
        self.assertEqual(generator.get_ranks("tp"), [[0, 1], [2], [3, 4]])
        self.assertEqual(generator.get_ranks("pp"), [[0, 2, 3], [1, 2, 4]])
        for token in ("dp", "dp-cp"):
            self.assertEqual(generator.get_ranks(token), [[0], [1], [2], [3], [4]])
        for token in ("tp-pp", "tp-ep-pp"):
            self.assertEqual(generator.get_ranks(token), [[0, 1, 2, 3, 4]])
        for token in ("tp-dp", "tp-dp-cp"):
            self.assertEqual(generator.get_ranks(token), [[0, 1], [2], [3, 4]])
        for token in ("tp-cp", "tp-ep"):
            self.assertEqual(generator.get_ranks(token), [[0, 1], [2], [3, 4]])
        for token in ("cp", "ep"):
            self.assertEqual(generator.get_ranks(token), [[r] for r in range(5)])

    def test_uniform_matches_megatron_order(self):
        # Equal stage TP must give Megatron's default tp-dp-pp groups (TP 2, DP 2, PP 2).
        topology = Topology.from_stage_tp((2, 2), 2)
        self.assertEqual(topology.tp_groups(), [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(topology.dp_groups(), [[0, 2], [1, 3], [4, 6], [5, 7]])
        self.assertEqual(topology.pipeline_lanes(), [[0, 4], [1, 5], [2, 6], [3, 7]])

    def test_routing(self):
        topology = Topology.from_stage_tp((2, 1, 2), 1)   # ranks: [0,1] [2] [3,4]
        # TP shrinks 2 -> 1: only TP rank 0 sends.
        self.assertEqual(topology.send_ranks(0, 1), (2,))
        self.assertEqual(topology.send_ranks(1, 1), ())
        self.assertEqual(topology.receive_rank(2, 0), 0)
        # TP grows 1 -> 2: the one rank sends a full copy to both.
        self.assertEqual(topology.send_ranks(2, 2), (3, 4))
        self.assertEqual(topology.receive_rank(3, 1), 2)
        self.assertEqual(topology.receive_rank(4, 1), 2)
        # Backward (gradients) uses the same rule in the other direction.
        self.assertEqual(topology.send_ranks(3, 1), (2,))
        self.assertEqual(topology.send_ranks(4, 1), ())
        self.assertEqual(topology.send_ranks(2, 0), (0, 1))
        self.assertEqual(topology.receive_rank(1, 1), 2)
        with self.assertRaises(ValueError):
            topology.send_ranks(0, 2)   # not adjacent

    def test_every_receive_has_exactly_one_matching_send(self):
        for stage_tp, dp in (((2, 1, 2), 1), ((1, 4, 2, 1), 2), ((4, 4), 1), ((1, 2, 1), 2)):
            topology = Topology.from_stage_tp(stage_tp, dp)
            for rank in topology.all_ranks():
                stage = topology.stage_of(rank)
                for other in (stage - 1, stage + 1):
                    if not 0 <= other < topology.pipeline_parallel_size:
                        continue
                    source = topology.receive_rank(rank, other)
                    self.assertEqual(topology.stage_of(source), other)
                    self.assertIn(rank, topology.send_ranks(source, stage))
                    senders = [r for r in topology.all_ranks()
                               if topology.stage_of(r) == other and rank in topology.send_ranks(r, stage)]
                    self.assertEqual(senders, [source])

    def test_rejects_bad_topologies(self):
        for stages in ([], [[[0], [1]], [[2]]], [[[0, 1], [2]]], [[[0, 1, 2]]], [[[0], [0]]]):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                Topology(stages)
        topology = Topology.from_stage_tp((2, 1), 1)
        with self.assertRaises(ValueError):
            topology.validate_world(4, 2)
        with self.assertRaises(ValueError):
            topology.validate_world(3, 3)

    def test_hybrid_config(self):
        base = dict(model=QWEN35_08B, pipeline_parallel_size=3, pipeline_stage_layers=(8, 8, 8),
                    sequence_length=1024, mtp_num_layers=1)
        config = HybridConfig(tensor_parallel_size=2, world_size=5,
                              stage_tensor_parallel_sizes=(2, 1, 2), **base)
        self.assertEqual(config.stage_tp_sizes, (2, 1, 2))
        self.assertEqual([config.pipeline_rank(r) for r in range(5)], [0, 0, 1, 2, 2])
        self.assertTrue(config.tie_embeddings)
        # first and last stage at different TP: accepted, with the embeddings untied (ult-trainer's rule)
        untied = HybridConfig(tensor_parallel_size=2, world_size=4, stage_tensor_parallel_sizes=(2, 1, 1), **base)
        self.assertFalse(untied.tie_embeddings)
        uniform = HybridConfig(tensor_parallel_size=2, world_size=6, **base)
        self.assertTrue(uniform.tie_embeddings)
        self.assertEqual(uniform.stage_tp_sizes, (2, 2, 2))
        self.assertEqual([uniform.pipeline_rank(r) for r in range(6)], [0, 0, 1, 1, 2, 2])
        for kwargs in (
            dict(tensor_parallel_size=1, world_size=5, stage_tensor_parallel_sizes=(2, 1, 2)),  # TP not the max
            dict(tensor_parallel_size=2, world_size=6, stage_tensor_parallel_sizes=(2, 1, 2)),  # wrong world
            dict(tensor_parallel_size=2, world_size=3, stage_tensor_parallel_sizes=(2, 1)),     # wrong length
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HybridConfig(**kwargs, **base)


if __name__ == "__main__":
    unittest.main()
