#!/usr/bin/env bash
# Profile a list of missing perf-DB keys on one rented GPU (written for an A100 on RunPod).
# This is the "profile" stage of gpu01/run.sh without Apptainer: the pod is the container.
# Discovery and replay need no GPU and stay on gpu01. See README.md in this directory.
#
# usage: profile_on_pod.sh <bundle-dir> <name>
#   <bundle-dir>  made by make_bundle.sh on gpu01 and copied to the pod:
#       python3.11.9/   the base image's Python (Megatron Core 0.13.1, Triton, ...)
#       torch-deps/     torch built for this GPU's architecture (build.sh --torch-only)
#       causal-deps/    causal-conv1d built against that torch
#       upgraded-deps/  Megatron Core 0.16, FLA, ...
#       src/            git archive of the commit; bundle.json names it
#       keys/           compute.csv, memcpy.csv, gdn.missing.csv: the union of the missing keys
#       syslibs/        system libraries our binaries need that the stock CUDA image lacks
#   <name>        short label for the run directory
#
# Output: <bundle-dir>/runs/<YYYYmmdd-HHMMSS>-<name>/ with db/ (the new database), profile/
# (keys, measured timings, logs, clocks.csv, merge.json), pod.json (GPU, driver, commit).
# Copy that directory back before stopping the pod. Nothing is overwritten: every call makes
# a new run directory, and the database starts empty, so it only ever holds this GPU's timings.
#
# Env: QH_CUDA_ARCH (default sm_80), QH_EXP_ITERS (default 2), PH_TIMEOUT (seconds, default 7200),
# QH_GDN_CHUNK (fused GDN keys per profiler call, default 8; see gpu01/profile_inside.sh),
# PH_GPU_INDEX (which GPU to use on a machine with several, e.g. the gpu01 dry run; default: the
# machine must have exactly one).
set -euo pipefail
bundle=$(cd "${1:?usage: profile_on_pod.sh <bundle-dir> <name>}" && pwd)
name=${2:?usage: profile_on_pod.sh <bundle-dir> <name>}
[[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "name may use letters, digits, . _ - only" >&2; exit 1; }
arch=${QH_CUDA_ARCH:-sm_80}
die() { echo "ERROR: $*" >&2; exit 1; }
for d in python3.11.9 torch-deps causal-deps upgraded-deps src keys; do [[ -d $bundle/$d ]] || die "missing $bundle/$d"; done
[[ -f $bundle/keys/compute.csv && -f $bundle/bundle.json ]] || die "bundle has no keys/compute.csv or bundle.json"
[[ -d /usr/local/cuda/bin ]] || die "no CUDA toolkit at /usr/local/cuda (use a CUDA 12.8 devel image)"

# ---- the GPU: exactly one, of the architecture the bundle's torch was built for ----
gi=${PH_GPU_INDEX:-}
if [[ -z $gi ]]; then
    (( $(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l) == 1 )) || die "several GPUs here; this script profiles on one (set PH_GPU_INDEX)"
    gi=0
fi
gpu_name=$(nvidia-smi -i "$gi" --query-gpu=name --format=csv,noheader)
gpu_uuid=$(nvidia-smi -i "$gi" --query-gpu=uuid --format=csv,noheader)
[[ -n $gpu_name && -n $gpu_uuid ]] || die "no GPU $gi"
[[ -z "$(nvidia-smi -i "$gi" --query-compute-apps=pid --format=csv,noheader)" ]] || die "GPU $gi has other processes"

run="$bundle/runs/$(date +%Y%m%d-%H%M%S)-$name"
p="$run/profile"
mkdir -p "$p/keys" "$p/keys-exp" "$run/db" "$bundle/cache"
log() { printf '%s %s\n' "$(date +%F_%T)" "$*" | tee -a "$run/progress.log" >&2; }

# ---- the paths the in-container scripts expect (the pod runs as root) ----
# A path that already is the bundle directory (bind-mounted there, as in the gpu01 dry run) is left alone.
link() {
    [[ -e $2 && $1 -ef $2 ]] && return 0
    [[ -L $2 || ! -e $2 ]] || die "$2 exists and is not a symlink"
    ln -sfn "$1" "$2"
}
link "$bundle/python3.11.9" /usr/local/python3.11.9
link "$bundle/torch-deps" /qh-torch
link "$bundle/causal-deps" /qh-causal
link "$bundle/upgraded-deps" /qh-upgraded
link "$bundle/te-deps" /qh-te
link "$bundle/src" /qh-src
link "$run" /qh-run
link "$bundle/cache" /qh-cache
# the base image's environment (apptainer exec --cleanenv phantora-gpu01.sif env), minus its own torch;
# the caller's library path is kept at the end (where Apptainer --nv puts the driver's libcuda.so.1)
export PATH=/usr/local/python3.11.9/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/local/python3.11.9/lib:/usr/local/cuda/lib64:/usr/local/cuda/extras/CUPTI/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:$bundle/syslibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_HOME=/usr/local/cuda
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
python3 -c 'import sys; assert sys.version_info[:3] == (3, 11, 9), sys.version' || die "the bundle's Python does not run here (missing system libraries?)"

# ---- keys, split as run.sh does; a new database for this GPU ----
cp "$bundle"/keys/*.csv "$p/keys/"
[[ -f $p/keys/memcpy.csv ]] || echo "kind,size_bytes,nanos" > "$p/keys/memcpy.csv"
head -1 "$p/keys/memcpy.csv" > "$p/keys-exp/memcpy.csv"
head -1 "$p/keys/compute.csv" > "$p/keys-exp/compute.csv"
grep 'exp_out' "$p/keys/compute.csv" >> "$p/keys-exp/compute.csv" || true
grep -v 'exp_out' "$p/keys/compute.csv" > "$p/keys/compute.rest"; mv "$p/keys/compute.rest" "$p/keys/compute.csv"
head -1 "$p/keys/compute.csv" > "$run/db/compute.csv"
head -1 "$p/keys/memcpy.csv" > "$run/db/memcpy.csv"
printf '# Phantora performance database\n\n- **GPU:** %s\n- **Schema version:** 1\n- Recorded by tests/docker/megatron/a100/profile_on_pod.sh (run %s). CUPTI device activity durations; only positive timings included.\n' \
    "$gpu_name" "$(basename "$run")" > "$run/db/manifest.md"

torch_rev=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["torch_reported_git_version"])' "$bundle/bundle.json")
# architectures with kernel images in the bundle's libtorch_cuda.so, as build.sh counted them
kernel_archs=$(python3 -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["torch_kernel_images"]))' "$bundle/bundle.json")
[[ " $kernel_archs " == *" $arch "* ]] || die "the bundle's torch has kernel images for '$kernel_archs', not $arch"
python3 - "$run/pod.json" "$bundle/bundle.json" "$gpu_name" "$arch" "$gi" <<'P'
import json, subprocess, sys
out, bundle, gpu, arch, gi = sys.argv[1:]
q = lambda f: subprocess.run(["nvidia-smi", "-i", gi, f"--query-gpu={f}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
json.dump(dict(bundle=json.load(open(bundle)), gpu_name=gpu, cuda_arch=arch, driver=q("driver_version"),
               memory_total=q("memory.total"), gpu_uuid=q("uuid"),
               nvcc=subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1],
               os=open("/etc/os-release").read().splitlines()[0]), open(out, "w"), indent=1)
P
log "run $run: GPU '$gpu_name' ($arch), $(($(wc -l < "$p/keys/compute.csv") - 1)) compute keys, $(($(wc -l < "$p/keys-exp/compute.csv") - 1)) exp_out keys, $(($(wc -l < "$p/keys/memcpy.csv") - 1)) memcpy keys, $([[ -f $p/keys/gdn.missing.csv ]] && echo $(($(wc -l < "$p/keys/gdn.missing.csv") - 1)) || echo 0) fused GDN keys"

nvidia-smi -i "$gi" --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active,utilization.gpu \
    --format=csv,nounits -lms 500 > "$p/clocks.csv" 2>/dev/null &
glog=$!
trap 'kill "$glog" 2>/dev/null || true' EXIT
rc=0; t0=$SECONDS
CUDA_VISIBLE_DEVICES="$gpu_uuid" QH_TORCH_REVISION="$torch_rev" QH_GPU_NAME="$gpu_name" QH_CUDA_ARCH="$arch" QH_KERNEL_ARCHS="$kernel_archs" \
QH_EXP_ITERS="${QH_EXP_ITERS:-2}" QH_GDN_CHUNK="${QH_GDN_CHUNK:-8}" \
    timeout -k 15 "${PH_TIMEOUT:-7200}" bash /qh-src/tests/docker/megatron/gpu01/profile_inside.sh > "$p/profile.log" 2>&1 || rc=$?
kill "$glog" 2>/dev/null || true
echo "$rc" > "$p/exit"
log "profile exit $rc ($((SECONDS - t0)) s)"
python3 /qh-src/tests/docker/megatron/gpu01/merge.py "$run" > "$p/merge.log" 2>&1 || die "merge failed; see $p/merge.log"
log "merge: $(cat "$p/merge.log")"
[[ -f $p/gdn-chunks/failed.csv ]] && log "fused GDN: $(($(wc -l < "$run/db/gdn.csv") - 1)) rows in the database, $(($(wc -l < "$p/gdn-chunks/failed.csv") - 1)) keys failed (profile/gdn-chunks/failed.csv)"
log "database: $run/db ($(($(wc -l < "$run/db/compute.csv") - 1)) compute rows). Copy $run back before stopping the pod."
exit "$rc"
