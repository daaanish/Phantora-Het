"""Uneven TP: a different tensor-parallel size per pipeline stage, on Megatron Core 0.16.0.

Backport of Zhuocong Li's heterogeneous stage TP from Purdue-ISL/Megatron-Bridge d03fcfe1
(HeterogeneousRankGenerator in its vendored Megatron-LM 0.19 parallel_state.py, and
training/heterogeneous_parallel.py). See docs/uneven_tp_ult_trainer.md.

Rank layout: topology[pipeline_stage][data_replica][tensor_rank] = global_rank, numbered
stage-major, then replica, then TP rank. World size = DP * sum(stage TP sizes).

Topology and UnevenRankGenerator are plain Python; torch and Megatron are imported only by
the functions that need them.
"""

import math


def parse_stage_tp(text):
    """Parse "2,1,2" into (2, 1, 2); None or "" means uniform TP."""
    if text is None or text == "":
        return None
    try:
        sizes = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise ValueError(f"stage TP sizes must be comma-separated integers, got {text!r}")
    return sizes


def validate_stage_tp(sizes, pipeline_parallel_size):
    """One power-of-two TP size per pipeline stage, each dividing the largest."""
    sizes = tuple(sizes)
    if len(sizes) != pipeline_parallel_size:
        raise ValueError(f"stage TP has {len(sizes)} entries; PP = {pipeline_parallel_size}")
    for size in sizes:
        if type(size) is not int or size < 1 or size & (size - 1):
            raise ValueError("every stage TP size must be a positive power of two")
    return sizes


def uneven_world_size(stage_tp, data_parallel_size):
    return data_parallel_size * sum(stage_tp)


def build_stages(stage_tp, data_parallel_size):
    """Nested rank lists for the given per-stage TP sizes, in launch order."""
    stages, rank = [], 0
    for tp in stage_tp:
        stage = []
        for _ in range(data_parallel_size):
            stage.append(list(range(rank, rank + tp)))
            rank += tp
        stages.append(stage)
    return stages


class Topology:
    """Validated per-stage TP rank topology, with pipeline lanes and boundary routing."""

    def __init__(self, stages):
        if not isinstance(stages, list) or not stages:
            raise ValueError("topology must contain at least one pipeline stage")
        dp = len(stages[0]) if isinstance(stages[0], list) else 0
        self.coordinates = {}   # global rank -> (stage, replica, tp rank)
        normalized = []
        for stage_index, stage in enumerate(stages):
            if not isinstance(stage, list) or not stage or len(stage) != dp:
                raise ValueError("every pipeline stage must hold the same, non-zero number of data replicas")
            tp = len(stage[0]) if isinstance(stage[0], list) else 0
            if tp < 1 or tp & (tp - 1):
                raise ValueError(f"stage {stage_index}: TP size must be a positive power of two")
            replicas = []
            for replica_index, replica in enumerate(stage):
                if not isinstance(replica, list) or len(replica) != tp:
                    raise ValueError(f"stage {stage_index}: every data replica must use the same TP size")
                for tp_rank, rank in enumerate(replica):
                    if type(rank) is not int or rank < 0:
                        raise ValueError("topology ranks must be non-negative integers")
                    if rank in self.coordinates:
                        raise ValueError(f"global rank {rank} occurs more than once")
                    self.coordinates[rank] = (stage_index, replica_index, tp_rank)
                replicas.append(tuple(replica))
            normalized.append(tuple(replicas))
        self.stages = tuple(normalized)
        max_tp = max(self.stage_tp)
        if any(max_tp % tp for tp in self.stage_tp):
            raise ValueError("every stage TP size must divide the largest stage TP size")

    @classmethod
    def from_stage_tp(cls, stage_tp, data_parallel_size):
        return cls(build_stages(stage_tp, data_parallel_size))

    @property
    def pipeline_parallel_size(self):
        return len(self.stages)

    @property
    def data_parallel_size(self):
        return len(self.stages[0])

    @property
    def stage_tp(self):
        return tuple(len(stage[0]) for stage in self.stages)

    @property
    def world_size(self):
        return len(self.coordinates)

    def validate_world(self, world_size, pipeline_parallel_size):
        if sorted(self.coordinates) != list(range(world_size)):
            raise ValueError(
                f"topology must contain every launched rank exactly once: it has {self.world_size} "
                f"ranks, world size is {world_size}")
        if self.pipeline_parallel_size != pipeline_parallel_size:
            raise ValueError("topology stage count does not match the pipeline parallel size")

    def stage_of(self, rank):
        return self.coordinates[rank][0]

    def tp_size_of(self, rank):
        return len(self.stages[self.coordinates[rank][0]][0])

    # Process-group rank lists.

    def tp_groups(self):
        return [list(replica) for stage in self.stages for replica in stage]

    def dp_groups(self):
        return [[replica[tp_rank] for replica in stage]
                for stage in self.stages for tp_rank in range(len(stage[0]))]

    def pipeline_lanes(self):
        """PP groups: max_tp lanes per replica; a low-TP rank sits in several lanes."""
        max_tp = max(self.stage_tp)
        return [[stage[replica][lane // (max_tp // len(stage[replica]))] for stage in self.stages]
                for replica in range(self.data_parallel_size) for lane in range(max_tp)]

    def model_parallel_groups(self):
        return [[rank for stage in self.stages for rank in stage[replica]]
                for replica in range(self.data_parallel_size)]

    def stage_groups(self):
        return [[rank for replica in stage for rank in replica] for stage in self.stages]

    def all_ranks(self):
        return [rank for stage in self.stages for replica in stage for rank in replica]

    # Boundary routing: every transfer is a full (unsharded) tensor.

    def _adjacent(self, rank, stage):
        own_stage, replica, tp_rank = self.coordinates[rank]
        if abs(stage - own_stage) != 1 or not 0 <= stage < self.pipeline_parallel_size:
            raise ValueError(f"stage {stage} is not adjacent to stage {own_stage}")
        return tp_rank, len(self.stages[own_stage][replica]), self.stages[stage][replica]

    def send_ranks(self, rank, target_stage):
        """Ranks in the adjacent stage that receive a full tensor from `rank`."""
        tp_rank, source_tp, targets = self._adjacent(rank, target_stage)
        if len(targets) >= source_tp:
            fanout = len(targets) // source_tp
            return tuple(targets[tp_rank * fanout:(tp_rank + 1) * fanout])
        per_target = source_tp // len(targets)
        return () if tp_rank % per_target else (targets[tp_rank // per_target],)

    def receive_rank(self, rank, source_stage):
        """The one rank in the adjacent stage that sends a full tensor to `rank`."""
        tp_rank, own_tp, sources = self._adjacent(rank, source_stage)
        if own_tp >= len(sources):
            return sources[tp_rank // (own_tp // len(sources))]
        return sources[tp_rank * (len(sources) // own_tp)]


class UnevenRankGenerator:
    """Stands in for megatron.core.parallel_state.RankGenerator (get_ranks only)."""

    def __init__(self, topology):
        self.topology = topology

    def get_ranks(self, token):
        dims, topology = set(token.split("-")), self.topology
        if dims == {"pp"}:
            return topology.pipeline_lanes()
        if {"pp", "tp", "dp"} <= dims:
            return [topology.all_ranks()]
        if {"pp", "tp"} <= dims:
            return topology.model_parallel_groups()
        if {"tp", "dp"} <= dims:
            return topology.stage_groups()
        if "tp" in dims:
            return topology.tp_groups()
        if "dp" in dims:
            return topology.dp_groups()
        if dims <= {"cp", "ep"}:
            return [[rank] for rank in topology.all_ranks()]
        raise ValueError(f"unsupported uneven-TP group token: {token}")


class _ModuleProxy:
    """Forwards attribute reads to a module, with a few names overridden."""

    def __init__(self, module, **overrides):
        self.__dict__["_module"] = module
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._module, name)


def initialize_uneven_model_parallel(topology, tie_embeddings=True, **kwargs):
    """Megatron Core 0.16.0 initialize_model_parallel with per-stage TP groups.

    tie_embeddings=False (first and last stage at different TP): the embedding group becomes
    this rank alone. Megatron syncs the word embedding between the first stage and the stage
    that owns MTP or the tied output weight with all-reduces on the embedding group (once at
    model setup, then on the gradients every step), which needs equal shard shapes and one
    group per rank. With different end TPs neither holds: a first-stage rank sits in several
    lanes with different last-stage partners, and the shards are vocab/TP rows each. ult-trainer
    uses its single-rank CP group as the embedding group in that case (Megatron-Bridge
    initialize.py, _normalize_mpu_process_groups), so the syncs become no-ops and the MTP
    stage's embedding copy is a parameter of its own. Same here.

    Runs the stock function with its RankGenerator replaced. Its divisibility checks assume
    world = TP * PP * DP, so for this call only parallel_state sees a world size of PP * DP
    (with TP passed as 1), which also makes it derive the right DP. Everything else in
    parallel_state, including group creation, uses the real torch.distributed.
    """
    import torch
    from megatron.core import parallel_state

    world_size = torch.distributed.get_world_size()
    pp, dp = topology.pipeline_parallel_size, topology.data_parallel_size
    topology.validate_world(world_size, pp)
    for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size"):
        if name in kwargs:
            raise ValueError(f"{name} comes from the topology; do not pass it")
    for name, off in (("context_parallel_size", 1), ("expert_model_parallel_size", 1),
                      ("virtual_pipeline_model_parallel_size", None)):
        if kwargs.get(name, off) != off:
            raise ValueError(f"uneven TP does not support {name}")

    generator = UnevenRankGenerator(topology)
    real_get_world_size = torch.distributed.get_world_size

    def get_world_size(group=None):
        return pp * dp if group is None else real_get_world_size(group)

    real_torch, real_generator = parallel_state.torch, parallel_state.RankGenerator
    parallel_state.torch = _ModuleProxy(
        real_torch, distributed=_ModuleProxy(torch.distributed, get_world_size=get_world_size))
    parallel_state.RankGenerator = lambda *args, **kw: generator
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=pp, **kwargs)
    finally:
        parallel_state.torch, parallel_state.RankGenerator = real_torch, real_generator

    # A rank in several lanes holds a list of PP groups. Megatron 0.16 code outside the
    # boundary communicator expects one group; the rank's position (its stage) is the same in
    # every lane, so keep the first.
    if isinstance(parallel_state._PIPELINE_MODEL_PARALLEL_GROUP, list):
        parallel_state._PIPELINE_MODEL_PARALLEL_GROUP = parallel_state._PIPELINE_MODEL_PARALLEL_GROUP[0]
        parallel_state._PIPELINE_GLOBAL_RANKS = parallel_state._PIPELINE_GLOBAL_RANKS[0]
    rank = torch.distributed.get_rank()
    parallel_state.set_pipeline_model_parallel_rank(topology.stage_of(rank))
    parallel_state.set_pipeline_model_parallel_world_size(pp)

    if not tie_embeddings:
        parallel_state._EMBEDDING_GROUP = parallel_state.get_context_parallel_group()
        parallel_state._EMBEDDING_GLOBAL_RANKS = [rank]
        if torch.distributed.get_process_group_ranks(parallel_state._EMBEDDING_GROUP) != [rank]:
            raise RuntimeError("uneven TP: expected a single-rank CP group for untied embeddings")

    if parallel_state.get_tensor_model_parallel_world_size() != topology.tp_size_of(rank):
        raise RuntimeError("uneven TP: Megatron's TP group size does not match the topology")
    if parallel_state.get_data_parallel_world_size() != dp:
        raise RuntimeError("uneven TP: Megatron's DP group size does not match the topology")


def make_p2p_communicator(topology, config):
    """Boundary communicator and process-group collection for the 0.16.0 1F1B schedule.

    Returns (p2p_communicator, pg_collection), to pass to
    forward_backward_pipelining_without_interleaving.
    """
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    from megatron.core.process_groups_config import ProcessGroupCollection

    class UnevenP2PCommunicator(P2PCommunicator):
        """Full-tensor P2P between stages of different TP size (global ranks, world group)."""

        def __init__(self, pp_group, config, topology):
            self.pp_group = pp_group
            self.config = config
            self.topology = topology
            self.rank = dist.get_rank()
            self.stage = topology.stage_of(self.rank)
            self.next_rank = self.prev_rank = None   # base-class fields; routing is below
            self.virtual_pipeline_model_parallel_size = None
            last = topology.pipeline_parallel_size - 1
            self.send_prev_ranks = topology.send_ranks(self.rank, self.stage - 1) if self.stage > 0 else ()
            self.recv_prev_rank = topology.receive_rank(self.rank, self.stage - 1) if self.stage > 0 else None
            self.send_next_ranks = topology.send_ranks(self.rank, self.stage + 1) if self.stage < last else ()
            self.recv_next_rank = topology.receive_rank(self.rank, self.stage + 1) if self.stage < last else None
            unsupported = [name for name, off in (
                ("sequence_parallel", False), ("use_ring_exchange_p2p", False),
                ("variable_seq_lengths", False), ("mtp_standalone", False), ("virtual_pipeline_model_parallel_size", None),
            ) if getattr(config, name, off) not in (off,)]
            if getattr(config, "context_parallel_size", 1) != 1:
                unsupported.append("context_parallel_size")
            if getattr(config, "expert_model_parallel_size", 1) != 1:
                unsupported.append("expert_model_parallel_size")
            if unsupported:
                raise ValueError("uneven TP does not support: " + ", ".join(unsupported))

        def _communicate(self, *, tensor_send_next, tensor_send_prev, recv_prev, recv_next,
                         tensor_shape, wait_on_reqs=True):
            if (recv_prev or recv_next) and tensor_shape is None:
                raise ValueError("tensor_shape is required to receive pipeline tensors")
            shape = tuple(tensor_shape) if tensor_shape is not None else None
            numel = math.prod(shape) if shape is not None else None

            def outgoing(tensor):
                if tensor is None:
                    return None
                if numel is not None and tensor.numel() != numel:
                    raise ValueError(
                        f"pipeline send tensor has {tensor.numel()} elements, expected {numel}; "
                        "uneven TP sends full tensors, so shapes must not depend on TP")
                return tensor.detach().contiguous()

            def incoming(wanted, peer):
                if not wanted:
                    return None
                if peer is None:
                    raise ValueError("no adjacent stage to receive from")
                return torch.empty(shape, device=torch.cuda.current_device(),
                                   dtype=self.config.pipeline_dtype)

            send_next, send_prev = outgoing(tensor_send_next), outgoing(tensor_send_prev)
            buffer_prev = incoming(recv_prev, self.recv_prev_rank)
            buffer_next = incoming(recv_next, self.recv_next_rank)
            requests = {}

            def post_send(name, tensor, peers):
                if tensor is not None and peers:
                    requests[name] = _Requests([dist.isend(tensor=tensor, dst=peer) for peer in peers], tensor)

            def post_receive(name, buffer, peer):
                if buffer is not None:
                    requests[name] = _Requests([dist.irecv(tensor=buffer, src=peer)], buffer)

            # Megatron's deadlock-avoidance order, keyed on stage parity so that every TP rank
            # of a stage posts in the same order.
            if self.stage % 2 == 0:
                post_send("send_next", send_next, self.send_next_ranks)
                post_receive("recv_prev", buffer_prev, self.recv_prev_rank)
                post_send("send_prev", send_prev, self.send_prev_ranks)
                post_receive("recv_next", buffer_next, self.recv_next_rank)
            else:
                post_receive("recv_prev", buffer_prev, self.recv_prev_rank)
                post_send("send_next", send_next, self.send_next_ranks)
                post_receive("recv_next", buffer_next, self.recv_next_rank)
                post_send("send_prev", send_prev, self.send_prev_ranks)
            if wait_on_reqs:
                for request in requests.values():
                    request.wait()
                requests = None
            if buffer_prev is not None:
                buffer_prev = buffer_prev.requires_grad_(True)
            return buffer_prev, buffer_next, requests

    pg_collection = ProcessGroupCollection()
    pg_collection.tp = parallel_state.get_tensor_model_parallel_group()
    pg_collection.cp = parallel_state.get_context_parallel_group()
    pg_collection.embd = parallel_state.get_embedding_group(check_initialized=False)
    pg_collection.pos_embd = parallel_state.get_position_embedding_group(check_initialized=False)
    pg_collection.pp = parallel_state.get_pipeline_model_parallel_group()
    pg_collection.dp_cp = parallel_state.get_data_parallel_group(
        with_context_parallel=True, partial_data_parallel=False)
    return UnevenP2PCommunicator(pg_collection.pp, config, topology), pg_collection


class _Requests:
    """Waitable group of P2P operations that keeps their tensor alive until done."""

    def __init__(self, requests, tensor):
        self._requests, self._tensor = requests, tensor

    def wait(self):
        for request in self._requests:
            request.wait()
        self._requests, self._tensor = [], None
