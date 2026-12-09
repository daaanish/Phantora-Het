#!/usr/bin/env python3
"""One GPU-free Phantora simulation on gpu01 (discovery or replay), run by run.sh.

Derived from the QH-07a..QH-07v launcher; the workload is now given on the command line
instead of being edited in with sed. --perf-db is copied, never modified; keys it lacks
are written to <output>/discover-*/perfdb.missing/."""

import argparse
import __future__
import types
from dataclasses import asdict
import hashlib
import json
import re
import os
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

parser = argparse.ArgumentParser(description=__doc__)
for name in ("tests", "image", "native-dist", "torch-prefix", "causal-prefix",
             "upgraded-prefix", "perf-db", "calibrated-netconfig", "output-dir"):
    parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
parser.add_argument("--preset", required=True, help="hybrid preset, e.g. 0.8b or 0.8b-l4")
parser.add_argument("--sequence-length", type=int, required=True)
parser.add_argument("--micro-batch-size", type=int, default=1)
parser.add_argument("--gradient-accumulation", type=int, default=8)
parser.add_argument("--tensor-parallel-size", type=int, default=2)
parser.add_argument("--pipeline-parallel-size", type=int, default=1)
parser.add_argument("--data-parallel-size", type=int, default=1,
                    help="DP replicas; --gradient-accumulation is per replica, global batch = MB * GA * DP")
parser.add_argument("--pipeline-stage-layers", default=None,
                    help="uneven PP: decoder layers per stage, e.g. 1,3 (default: even split)")
parser.add_argument("--stage-tp", default=None,
                    help="uneven TP: TP size per PP stage, e.g. 2,1,2; world = DP * sum (default: uniform TP)")
parser.add_argument("--te-ce", action="store_true",
                    help="Transformer Engine's fused cross-entropy (test_megatron.py --te_cross_entropy)")
parser.add_argument("--fused-ce", action="store_true",
                    help="Megatron's native fused cross-entropy (test_megatron.py --fused_cross_entropy)")
parser.add_argument("--ult-loop", action="store_true",
                    help="ult-trainer's training loop (test_megatron.py --ult_loop)")
parser.add_argument("--lazy-nccl-init", action="store_true",
                    help="init_process_group without device_id (test_megatron.py --lazy_nccl_init)")
parser.add_argument("--overlap-p2p", action="store_true",
                    help="overlapped pipeline P2P in 1F1B (test_megatron.py --overlap_p2p; needs PP > 1)")
parser.add_argument("--iterations", type=int, default=4)
parser.add_argument("--mtp-layers", type=int, default=0, help="trained MTP layers (0 = off)")
parser.add_argument("--vram-mib", type=int, default=97887)
parser.add_argument("--sim-log-level", default="info", help="simulator log level; debug enables per-event aggregation")
parser.add_argument("--timeout-s", type=int, default=1500)
parser.add_argument("--phase-timings", action="store_true",
                    help="run test_megatron.py with --phase_timings (Megatron phase timers; a separate pass)")
parser.add_argument("--cluster", type=lambda path: Path(path).resolve(), default=None,
                    help="JSON cluster file (run.sh --cluster): ranks placed on several simulated nodes with "
                         "the file's intra-node and inter-node rates, instead of one host at the gpu01 loopback rate")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

sys.path[:0] = [str(args.tests / "docker" / "megatron"), str(args.tests)]
# Rocky's host Python is 3.9. Defer the config's type annotations outside the SIF.
if sys.version_info < (3, 10):
    name = "qwen_hybrid_config"
    source = args.tests / f"{name}.py"
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source.read_text(), str(source), "exec", __future__.annotations.compiler_flag), module.__dict__)
from hybrid_run import stop_processes, validate_final_status, wait_all
from qwen_hybrid_config import HYBRID_PRESETS, HybridConfig
from qwen_hybrid_control import expected_events
from pipeline_split import parse_stage_layers
from uneven_tp import parse_stage_tp

TP = args.tensor_parallel_size
PP = args.pipeline_parallel_size
DP = args.data_parallel_size
STAGE_TP = parse_stage_tp(args.stage_tp)   # uneven TP: one TP size per PP stage
if STAGE_TP is not None:
    TP = max(STAGE_TP)
WORLD = DP * sum(STAGE_TP) if STAGE_TP is not None else TP * DP * PP  # all ranks on this one host
WORKLOAD = HybridConfig(model=HYBRID_PRESETS[args.preset], tensor_parallel_size=TP,
                        pipeline_parallel_size=PP, data_parallel_size=DP, world_size=WORLD,
                        pipeline_stage_layers=parse_stage_layers(args.pipeline_stage_layers),
                        stage_tensor_parallel_sizes=STAGE_TP,
                        sequence_length=args.sequence_length, micro_batch_size=args.micro_batch_size,
                        gradient_accumulation=args.gradient_accumulation,
                        global_batch_size=args.micro_batch_size * args.gradient_accumulation * DP,
                        mtp_num_layers=args.mtp_layers)
ITERATIONS = args.iterations
HOST = "gpu01.pronet.rcac.purdue.edu"


def load_cluster(path):
    """A cluster file: {"name", "intra_node_gbit_s", "inter_node_gbit_s", "rank_nodes": [node index per global rank]}.

    Global ranks are numbered stage-major, then DP replica, then TP rank (uneven_tp.py; the same
    order as Megatron's tp-dp-pp for uniform TP). Rates are Gbit/s (10^9 bit/s), the unit of the
    netconfig fields. Returns (netconfig text, host name per rank, ranks per node).
    """
    cluster = json.loads(path.read_text())
    nodes, intra, inter = cluster["rank_nodes"], cluster["intra_node_gbit_s"], cluster["inter_node_gbit_s"]
    if len(nodes) != WORLD or any(type(node) is not int or node < 0 for node in nodes):
        raise ValueError(f"cluster rank_nodes needs {WORLD} non-negative node indices, one per rank")
    count = max(nodes) + 1
    if sorted(set(nodes)) != list(range(count)):
        raise ValueError("cluster node indices must be 0..N-1 with every node used")
    if not all(type(rate) in (int, float) and rate > 0 for rate in (intra, inter)):
        raise ValueError("cluster rates must be positive numbers (Gbit/s)")
    names = [f"node-{index}" for index in range(count)]
    # One rack: every node has one link of the inter-node rate to the same switch, so a node's
    # flows to and from other nodes share that rate (max-min). Same-node flows each get the
    # intra-node rate (loopback_speed is per flow, not shared). No link latency exists in netsim.
    netconfig = (f"host_mapping = {json.dumps(names)}\n\n[simulator]\nloopback_speed = {intra}\n"
                 f'fairness = "PerFlowMaxMin"\n\n[topology]\ntype = "TwoLayerMultiPath"\n\n[topology.args]\n'
                 f"nspines = 1\nnracks = 1\nrack_size = {count}\nhost_bw = {inter}\nrack_uplink_port_bw = {inter}\n"
                 f'load_balancer_type = "EcmpEverything"\n')
    return netconfig, [names[node] for node in nodes], [nodes.count(index) for index in range(count)]


CLUSTER = load_cluster(args.cluster) if args.cluster else None
GPU = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def sha256(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def prepare(output, shared):
    run_id = uuid.uuid4().hex
    # Core's default rank order is TP-DP-PP; PP is the slowest-varying coordinate.
    plan = dict(run_id=run_id, expected_world=WORLD, expected={
        str(rank): expected_events(WORKLOAD, WORKLOAD.pipeline_rank(rank), ITERATIONS) for rank in range(WORLD)})
    write_json(output / "plan.json", plan)
    if CLUSTER:
        (output / "netconfig.toml").write_text(CLUSTER[0])
        write_json(output / "rank-hosts.json", CLUSTER[1])
        (output / "cluster.json").write_bytes(args.cluster.read_bytes())
    else:
        (output / "netconfig.toml").write_bytes(args.calibrated_netconfig.read_bytes())
    for name in ("home", "tmp", "triton"):
        (shared / name).mkdir()
    binds = [
        (args.tests, "/phantora/tests", "ro"),
        (args.native_dist, "/phantora/dist", "ro"),
        (args.torch_prefix, "/qh-torch", "ro"),
        (args.causal_prefix, "/qh-causal", "ro"),
        (args.upgraded_prefix, "/qh-upgraded", "ro"),
        (output, "/qh-run", "rw"),
        (shared, "/qh-ipc", "rw"),
    ]
    env = dict(NVIDIA_VISIBLE_DEVICES="none", PYTHONDONTWRITEBYTECODE="1",
               PHANTORA_LOG="info",
               LD_LIBRARY_PATH="/qh-torch/torch/lib:/usr/local/python3.11.9/lib:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib",
               PYTHONPATH="/qh-torch:/qh-causal:/qh-upgraded",
               PHANTORA_SOCKET_PREFIX="/qh-ipc/p", PHANTORA_GPU_NAME=GPU,
               PHANTORA_IGNORE_CPU_TIME="1", PHANTORA_USE_CUPTI="1")
    # One visible GPU per rank process: PyTorch's device index is 8-bit, so a process that sees
    # WORLD devices cannot start above 127 ranks. The simulator tells ranks apart by process.
    runner_env = dict(PHANTORA_COVERAGE="1", PHANTORA_RUN_ID=run_id, PHANTORA_NGPU="1",
                      PHANTORA_VRAM_MIB=str(args.vram_mib), CUDA_DEVICE_MAX_CONNECTIONS="1")
    # Apptainer ranks and the server share the host PID namespace and the same socket directory.
    apptainer = ["apptainer", "exec", "--cleanenv", "--contain", "--no-mount", "home,cwd", "--pwd", "/qh-run"]
    for path, target, mode in binds:
        apptainer += ["--bind", f"{path}:{target}:{mode}"]

    def command(argv, extra):
        return apptainer + ["--env", ",".join(f"{key}={value}" for key, value in (env | extra).items()),
                            str(args.image), "env", "HOME=/qh-ipc/home", "TMPDIR=/qh-ipc/tmp",
                            "TRITON_CACHE_DIR=/qh-ipc/triton", *argv]

    commands = dict(
        runtime=command(["python3", "-c",
                         "import glob, runpy, sys; assert not glob.glob('/dev/nvidia*'); "
                         "sys.path.insert(0, '/phantora/tests'); "
                         "runpy.run_path('/phantora/tests/qwen_hybrid_runtime_check.py', run_name='__main__')"],
                        {"PHANTORA": "1", "LD_LIBRARY_PATH": "/phantora/dist:" + env["LD_LIBRARY_PATH"]}),
        simulator=command(["/phantora/dist/phantora_server", "--netconfig", "/qh-run/netconfig.toml",
                           "--perf-db", "/qh-run/perfdb", "--run-id", run_id, "--expected-ranks", str(WORLD),
                           "--coverage-plan", "/qh-run/plan.json", "--coverage-status", "/qh-run/status.json",
                           "--coverage-mode", "discovery",
                           *(["--rank-hosts", "/qh-run/rank-hosts.json"] if CLUSTER else [])],
                          {"PHANTORA_LOG": args.sim_log_level}),
        worker=command(["/phantora/dist/phantora_run", "torchrun", "--standalone", f"--nproc-per-node={WORLD}",
                        "/phantora/tests/test_megatron.py", "--hybrid-preset", args.preset,
                        "--tensor_parallel_size", str(TP), "--data_parallel_size", str(DP),
                        "--pipeline_model_parallel_size", str(PP), "--sequence_length", str(args.sequence_length),
                        "--micro_batch_size", str(args.micro_batch_size),
                        "--global_batch_size", str(args.micro_batch_size * args.gradient_accumulation * DP),
                        "--gradient_accumulation", str(args.gradient_accumulation),
                        "--iterations", str(ITERATIONS),
                        *(["--mtp-layers", str(args.mtp_layers)] if args.mtp_layers else []),
                        *(["--overlap_p2p"] if args.overlap_p2p else []),
                        *(["--lazy_nccl_init"] if args.lazy_nccl_init else []),
                        *(["--ult_loop"] if args.ult_loop else []),
                        *(["--fused_cross_entropy"] if args.fused_ce else []),
                        *(["--te_cross_entropy"] if args.te_ce else []),
                        *(["--phase_timings"] if args.phase_timings else []),
                        *(["--pipeline_stage_layers", args.pipeline_stage_layers] if args.pipeline_stage_layers else []),
                        *(["--stage_tensor_parallel_sizes", args.stage_tp] if args.stage_tp else [])], runner_env),
    )
    write_json(output / "commands.json", commands)
    write_json(output / "workload.json", dict(
        workload=asdict(WORKLOAD), iterations=ITERATIONS, cpu_time_policy="ignored in replay",
        gpu=GPU, gpu_per_host=CLUSTER[2] if CLUSTER else [WORLD], host=HOST, vram_mib=args.vram_mib, dtype="bfloat16", device_visibility="none",
        simulated_gpus_per_process=1,
        perf_db=str(args.perf_db), perf_db_manifest=(args.perf_db / "manifest.md").read_text(),
        network_policy=(f"cluster file {args.cluster.name}: ranks on {len(CLUSTER[2])} simulated nodes, one fixed "
                        "intra-node rate per flow, inter-node rate shared per node; no link latency") if CLUSTER
        else "same-host loopback rate from prior 8 MiB NCCL all-reduce; one fixed rate at all sizes",
        calibrated_netconfig=None if CLUSTER else str(args.calibrated_netconfig),
        cluster=json.loads(args.cluster.read_text()) if CLUSTER else None, timing_result_accepted=False))
    return run_id, commands


def wait_phase(path, run_id, phase, deadline, server):
    while time.monotonic() < deadline:
        if path.exists():
            status = json.loads(path.read_text())
            if status.get("version") != 1 or status.get("run_id") != run_id:
                raise RuntimeError("unexpected simulator status")
            if status.get("phase") == phase:
                return status
        if server.poll() is not None:
            raise RuntimeError(f"simulator exited {server.returncode} before reporting {phase}")
        time.sleep(0.1)
    raise TimeoutError(f"simulator did not report {phase}")


def main():
    netconfig = args.calibrated_netconfig.read_text()
    if CLUSTER:
        pass   # the network comes from --cluster; the saved gpu01 netconfig is not used
    elif (not re.search(r'^host_mapping = \["gpu01\.pronet\.rcac\.purdue\.edu"\]$', netconfig, re.M)
            or not re.search(r'^loopback_speed = 271\.91597719$', netconfig, re.M)):
        raise ValueError("expected saved gpu01 netconfig with the measured 271.91597719 Gbit/s loopback rate")
    if not args.dry_run:
        if socket.getfqdn() != HOST and socket.gethostname() != HOST:
            raise RuntimeError(f"execute on {HOST}; observed {socket.gethostname()}")
        required = [args.image, args.native_dist / "phantora_server", args.native_dist / "phantora_run",
                    args.native_dist / "libcuda.so.1", args.torch_prefix / "torch" / "version.py",
                    args.tests / "test_megatron.py", args.perf_db / "compute.csv", args.perf_db / "memcpy.csv"]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        for path in (args.causal_prefix, args.upgraded_prefix):
            if not path.is_dir():
                raise FileNotFoundError(path)
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="dry-run-" if args.dry_run else "discover-", dir=args.output_dir))
    print(output, flush=True)
    with tempfile.TemporaryDirectory(prefix="qh07a-") as scratch:
        run_id, commands = prepare(output, Path(scratch))
        if args.dry_run:
            return 0
        shutil.copytree(args.perf_db, output / "perfdb")
        paths = [*sorted(args.native_dist.glob("*")), *sorted((output / "perfdb").glob("*")),
                 *sorted(args.tests.glob("qwen_hybrid_*.py")), args.tests / "pipeline_split.py", args.tests / "test_megatron.py",
                 args.torch_prefix / "torch" / "version.py", args.calibrated_netconfig]
        write_json(output / "input-hashes.json", {str(path): sha256(path) for path in paths if path.is_file()})
        result = dict(run_id=run_id, exit_code=1, valid=False, timing_result_accepted=False, artifact_directory=str(output))
        processes = []
        deadline = time.monotonic() + args.timeout_s
        clean_env = {k: v for k, v in os.environ.items()
                     if k != "CUDA_VISIBLE_DEVICES" and not k.startswith(("APPTAINERENV_", "SINGULARITYENV_", "APPTAINER_BIND", "SINGULARITY_BIND"))}
        try:
            for name in ("runtime", "simulator", "worker"):
                with (output / f"{name}.log").open("w") as log:
                    process = subprocess.Popen(commands[name], stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True, env=clean_env)
                processes.append(process)
                if name == "runtime" and process.wait(timeout=60) != 0:
                    raise RuntimeError(f"runtime probe exited {process.returncode}")
                if name == "simulator":
                    wait_phase(output / "status.json", run_id, "ready", min(deadline, time.monotonic() + 30), process)
            result["worker_exit_codes"] = wait_all(processes[-1:], max(0, deadline - time.monotonic()))
            status = wait_phase(output / "status.json", run_id, "complete", deadline, processes[1])
            result["valid"] = validate_final_status(status, run_id, WORLD)
            result["exit_code"] = 0
        except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.SubprocessError) as error:
            result["error"] = str(error)
        finally:
            stop_processes(processes)
            write_json(output / "runner.json", result)
        return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
