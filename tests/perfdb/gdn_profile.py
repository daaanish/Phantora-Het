#!/usr/bin/env python3
"""Profile actual pinned fused boundaries; never imports simulation adapters."""

import argparse
import csv
import ctypes
from importlib import metadata
import json
import os
from pathlib import Path
import sys

from gdn_common import PINS, TORCH_REVISION, atomic_text, canonical_key, merge_profile, option_float


def assert_real_execution():
    if "PHANTORA" in os.environ or os.environ.get("LD_PRELOAD", "").strip():
        raise RuntimeError("real fused profiling forbids PHANTORA and LD_PRELOAD")
    aliases = sys.modules.get("qwen_hybrid_kernels")
    if aliases is not None and getattr(aliases, "_ADAPTERS", None) is not None:
        raise RuntimeError("simulation aliases are installed in this process")
    driver = ctypes.CDLL("libcuda.so.1")
    if hasattr(driver, "phantora_gdn_call"):
        raise RuntimeError("the CUDA library is a Phantora stub")


def load_kernels(gpu, method):
    assert_real_execution()
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != gpu:
        raise RuntimeError("actual GPU does not match --gpu-name")
    wrapper = metadata.version("flash-linear-attention")
    if wrapper != PINS["fla"]:
        raise RuntimeError(f'flash-linear-attention: expected {PINS["fla"]}, found {wrapper}')
    source = dict(gpu=gpu, torch=torch.__version__, torch_revision=torch.version.git_version, cuda=torch.version.cuda,
        triton=metadata.version("triton"), fla=metadata.version("fla-core"),
        causal_conv1d=metadata.version("causal-conv1d"), measurement=method)
    from gdn_common import validate_provenance
    validate_provenance(source, gpu)
    from causal_conv1d import causal_conv1d_fn
    from fla.modules.l2norm import l2norm
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    kernels = dict(causal_conv1d=causal_conv1d_fn, l2norm=l2norm, chunk_gated_delta_rule=chunk_gated_delta_rule)
    for name, function in kernels.items():
        prefix = "causal_conv1d" if name == "causal_conv1d" else "fla."
        if not getattr(function, "__module__", "").startswith(prefix):
            raise RuntimeError(f"unexpected/placeholder kernel implementation: {name}")
    kernels["te_cross_entropy"] = load_te_cross_entropy()
    from fla.modules.convolution import causal_conv1d
    if not getattr(causal_conv1d, "__module__", "").startswith("fla."):
        raise RuntimeError("unexpected/placeholder kernel implementation: fla_causal_conv1d")
    kernels["fla_causal_conv1d"] = causal_conv1d
    kernels["te_rmsnorm"] = te_rmsnorm_kernel
    return torch, kernels, source


def te_rmsnorm_kernel(x, weight, eps, zero_centered_gamma):
    """Transformer Engine's RMSNorm on the given weight, built as Megatron's TENorm builds it.
    Transformer Engine is loaded only when a te_rmsnorm key is profiled (QH_TE_PATH, see
    qwen_hybrid_model.load_te_rmsnorm). Module construction is outside the timed call."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from qwen_hybrid_model import _TransformerEngineVisible, load_te_rmsnorm
    finally:
        sys.path.pop(0)
    cls = load_te_rmsnorm()
    with _TransformerEngineVisible():
        module = cls(x.shape[-1], eps=eps, sequence_parallel=False, zero_centered_gamma=zero_centered_gamma,
                     params_dtype=weight.dtype, device=x.device)
    module.weight = weight if isinstance(weight, type(module.weight)) else type(module.weight)(weight)

    def call(value):
        with _TransformerEngineVisible():   # as QwenRMSNorm.forward calls it
            return module(value)

    call.weight = module.weight
    return call


def load_te_cross_entropy():
    """Transformer Engine's fused cross-entropy from the vendored source (tests/third_party/
    te_cross_entropy, version 2.9.0), without leaving a `transformer_engine` package importable.
    Timed on one GPU with no process group; the TP all-gather of per-row statistics is
    simulated separately."""
    vendored = str(Path(__file__).resolve().parents[1] / "third_party" / "te_cross_entropy")
    sys.path.insert(0, vendored)
    try:
        from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy
    finally:
        sys.path.remove(vendored)
        for name in [n for n in sys.modules if n == "transformer_engine" or n.startswith("transformer_engine.")]:
            del sys.modules[name]
    return parallel_cross_entropy


def allocate_strided(info, name, torch_api=None, device="cuda"):
    if torch_api is None:
        import torch as torch_api
    span = 1 + sum((size - 1) * stride for size, stride in zip(info["shape"], info["strides"]))
    base = torch_api.empty(span, dtype=getattr(torch_api, info["dtype"]), device=device)
    if name == "g":
        base.uniform_(-0.1, -0.01)
    elif name == "beta":
        base.uniform_(0.1, 0.9)
    else:
        base.uniform_(-0.2, 0.2)
    return base.as_strided(info["shape"], info["strides"]).detach().requires_grad_(info["requires_grad"])


def build_thunk(key, kernels, torch_api=None, allocator=None):
    if torch_api is None:
        import torch as torch_api
    key = json.loads(canonical_key(key))
    names = {"l2norm": ["x"], "causal_conv1d": ["x", "weight", "bias"],
             "chunk_gated_delta_rule": ["q", "k", "v", "g", "beta"], "te_cross_entropy": ["logits"],
             "fla_causal_conv1d": ["x", "weight", "bias"], "te_rmsnorm": ["x", "weight"]}[key["op"]]
    allocator = allocator or (lambda info, name: allocate_strided(info, name, torch_api))
    inputs = [allocator(info, name) if info is not None else None for name, info in zip(names, key["inputs"])]
    if key["op"] == "chunk_gated_delta_rule" and key["options"]["use_qk_l2norm_in_kernel"] == "false":
        # Stabilize long recurrences without changing recorded layout or leaf flags.
        with torch_api.no_grad():
            for value in inputs[:2]:
                unit = value.float() * torch_api.rsqrt(value.float().square().sum(-1, keepdim=True) + 1e-6)
                value.copy_(unit.to(value.dtype))
    function = kernels[key["op"]]
    options = key["options"]
    if key["op"] == "te_cross_entropy":
        # Megatron's call: parallel_cross_entropy(logits, labels, 0.0, False, tp_group, -100, False).
        # The kernels overwrite the logits with the gradient in place, as in training.
        logits = inputs[0]
        target = torch_api.randint(0, logits.shape[-1], tuple(logits.shape[:2]), device=logits.device)
        function, inputs, kwargs = (lambda x: kernels["te_cross_entropy"](x, target, 0.0, False, None, -100, False)), [logits], {}
    elif key["op"] == "fla_causal_conv1d":
        # Megatron 0.19's call; FLA returns (output, final_state)
        convolution, activation = function, None if options["activation"] == "none" else options["activation"]
        function, kwargs = (lambda x, weight, bias: convolution(
            x=x, weight=weight, bias=bias, activation=activation, initial_state=None,
            output_final_state=False, cu_seqlens=None)[0]), {}
    elif key["op"] == "te_rmsnorm":
        # the weight must be a leaf parameter of the kernel module; the module is built once, here
        module = function(inputs[0], inputs[1], option_float(options["eps"]), options["zero_centered_gamma"] == "true")
        inputs = [inputs[0]]
        leaves_override = [inputs[0], module.weight]
        function, kwargs = module, {}
    elif key["op"] == "l2norm":
        kwargs = dict(eps=option_float(options["eps"]), output_dtype=getattr(torch_api, options["output_dtype"]))
    elif key["op"] == "causal_conv1d":
        kwargs = dict(activation=None if options["activation"] == "none" else options["activation"])
    else:
        kwargs = dict(scale=option_float(options["scale"]), use_qk_l2norm_in_kernel=options["use_qk_l2norm_in_kernel"] == "true",
                      initial_state=None, output_final_state=False)

    def forward():
        with torch_api.set_grad_enabled(key["grad_enabled"]):
            return function(*inputs, **kwargs)

    if key["direction"] == "forward":
        return forward
    # Setup/forward graph and incoming gradient allocation are outside timing.
    output = forward()
    output = output[0] if isinstance(output, tuple) else output
    gradient = allocator(key["grad_output"], "grad_output")
    if key["op"] == "te_rmsnorm":
        # Transformer Engine frees its backward state after one backward pass, so the saved
        # graph cannot be replayed as for the other kernels. Each call runs forward and backward
        # on a fresh graph; main() times the forward alone as well and subtracts it.
        x, weight = leaves_override
        leaves = [value for value, info in zip((x, weight), key["inputs"]) if info["requires_grad"]]

        def forward_backward():
            return torch_api.autograd.grad(function(x), leaves, grad_outputs=gradient, allow_unused=False)

        forward_backward.subtract = lambda: function(x)
        return forward_backward
    leaves = [value for value, info in zip(inputs, key["inputs"]) if info is not None and info["requires_grad"]]
    return lambda: torch_api.autograd.grad(output, leaves, grad_outputs=gradient, retain_graph=True, allow_unused=False)


def checked_thunk(key, kernels, torch_api):
    thunk = build_thunk(key, kernels, torch_api)
    result = thunk()  # validation outside warmup and measurement
    if key["direction"] == "backward":
        expected = [info for info in key["inputs"] if info is not None and info["requires_grad"]]
        outputs = result
    else:
        outputs = [result[0] if isinstance(result, tuple) else result]
        info = key["inputs"][2] if key["op"] == "chunk_gated_delta_rule" else key["inputs"][0]
        expected = [dict(info, dtype=key["options"].get("output_dtype", info["dtype"]))]
        if key["op"] == "te_cross_entropy":
            expected = [dict(shape=info["shape"][:2], dtype="float32")]
    if len(outputs) != len(expected):
        raise ValueError("unexpected fused output arity")
    for output, info in zip(outputs, expected):
        if list(output.shape) != info["shape"] or output.dtype != getattr(torch_api, info["dtype"]) or not torch_api.isfinite(output).all().item():
            raise ValueError("invalid fused output/gradient shape, dtype or finiteness")
    return thunk


def read_keys(path):
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if "key" not in (reader.fieldnames or []):
            raise ValueError("expected a fused key or discovery CSV")
        keys = []
        for row in reader:
            if "status" in row and row["status"] != "missing":
                raise ValueError("unexpected discovery status")
            keys.append(canonical_key(row["key"]))
    if not keys:
        raise ValueError("no fused keys requested")
    return keys


def device_metadata(torch_api):
    metadata = {}
    try:
        props = torch_api.cuda.get_device_properties(0)
        metadata["properties"] = {name: getattr(props, name) for name in
            ("name", "major", "minor", "total_memory", "multi_processor_count")}
    except Exception as error:
        metadata["properties_error"] = str(error)
    try:
        import subprocess
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,pci.bus_id", "--format=csv,noheader"], capture_output=True, text=True, timeout=10, check=True)
        metadata["driver_and_pci"] = result.stdout.strip()
    except Exception as error:
        metadata["driver_error"] = str(error)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gpu-name", required=True)
    parser.add_argument("--method", choices=["cupti_kernel_sum", "cuda_event_wall"], default="cupti_kernel_sum")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 0 or args.iters <= 0:
        parser.error("warmup must be nonnegative and iters positive")
    torch, kernels, source = load_kernels(args.gpu_name, args.method)
    torch.manual_seed(42)
    manifest = args.out / "manifest.md"
    if manifest.exists():
        gpu_lines = [line.removeprefix("- **GPU:** ").strip() for line in manifest.read_text().splitlines() if line.startswith("- **GPU:** ")]
        if gpu_lines != [args.gpu_name]:
            raise ValueError("output DB manifest GPU mismatch")
    elif args.out.exists() and any(args.out.glob("*.csv")):
        raise ValueError("existing output tables require a validated GPU manifest")
    from bench import time_kernel, time_wall
    timer = time_kernel if args.method == "cupti_kernel_sum" else time_wall
    def measure(key):
        thunk = checked_thunk(key, kernels, torch)
        nanos = timer(thunk, args.warmup, args.iters)
        if hasattr(thunk, "subtract"):   # forward + backward on a fresh graph, minus the forward alone
            nanos -= timer(thunk.subtract, args.warmup, args.iters)
            if nanos <= 0:
                raise RuntimeError("backward time not positive after subtracting the forward")
        return nanos

    result = merge_profile(args.out / "gdn.csv", read_keys(args.keys), source, measure)
    result.update(device_metadata=device_metadata(torch), provenance=source, warmup=args.warmup, iters=args.iters, memory_validated=False)
    if result["committed"] and not manifest.exists():
        atomic_text(manifest, f"# Phantora performance database\n\n- **GPU:** {args.gpu_name}\n- **Schema version:** 1\n")
    atomic_text(args.out / "gdn.profile.json", json.dumps(result, indent=2))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
