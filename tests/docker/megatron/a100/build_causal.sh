#!/usr/bin/env bash
# Build causal-conv1d against a torch made by `gpu01/build.sh --torch-only` (run on gpu01).
# usage: build_causal.sh <torch-dir>      e.g. ~/Phantora/builds/torch-<commit>-sm80_120
# Output: <torch-dir>/causal-deps/ (pip --target prefix, like $PH_ENV/causal-deps) and
# causal.json. The CUDA architectures are read from the torch build's torch.json.
# Never overwrites: stops if causal-deps already exists.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../gpu01/paths.sh"
tdir=$(cd "${1:?usage: build_causal.sh <torch-dir>}" && pwd)
[[ -f $tdir/TORCH_OK ]] || ph_die "$tdir is not a finished torch build"
[[ ! -e $tdir/causal-deps ]] || { echo "$tdir/causal-deps"; exit 0; }
version=1.5.3.post1   # the pin in tests/perfdb/gdn_common.py
arch=$(python3 -c 'import json,sys; print(";".join(a[3:-1] + "." + a[-1] for a in json.load(open(sys.argv[1]))["cuda_arch_flags"].split()))' "$tdir/torch.json")
work=$(mktemp -d "$PH_SCRATCH/ph-causal-XXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{wheels,tmp,home,target}
export PH_LOG_FILE="$tdir/causal-build.log"
ph_log "causal-conv1d $version for CUDA architectures $arch against $tdir"
apptainer exec --cleanenv -B "$work:$work" -B "$tdir/torch-deps:/qhtorch:ro" "$PH_SIF" \
    env PYTHONPATH=/qhtorch LD_LIBRARY_PATH="/qhtorch/torch/lib:/usr/local/python3.11.9/lib:/usr/local/cuda/lib64" \
        TMPDIR="$work/tmp" HOME="$work/home" TORCH_CUDA_ARCH_LIST="$arch" CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 \
    python3 -m pip wheel --no-cache-dir --no-deps --no-build-isolation --no-binary causal-conv1d \
        --wheel-dir "$work/wheels" "causal-conv1d==$version" >> "$tdir/causal-build.log" 2>&1 \
    || ph_die "causal-conv1d build failed; see $tdir/causal-build.log"
apptainer exec --cleanenv -B "$work:$work" "$PH_SIF" env -u PYTHONPATH TMPDIR="$work/tmp" HOME="$work/home" \
    python3 -m pip --isolated install --no-index --no-deps --no-cache-dir --target "$work/target" "$work"/wheels/causal_conv1d-*.whl \
    >> "$tdir/causal-build.log" 2>&1 || ph_die "causal-conv1d install failed"
so=$(ls "$work"/target/causal_conv1d_cuda*.so)
found=$(apptainer exec --cleanenv -B "$work:$work" "$PH_SIF" cuobjdump -lelf "$so" 2>/dev/null | grep -o 'sm_[0-9]*' | sort -u | paste -sd' ' -)
for a in ${arch//;/ }; do
    [[ " $found " == *" sm_${a/./} "* ]] || ph_die "built extension has kernels for '$found', expected sm_${a/./}"
done
python3 - "$work/target/causal.json" "$version" "$arch" "$found" "$(sha256sum "$work"/wheels/causal_conv1d-*.whl | cut -d' ' -f1)" <<'P'
import json, sys
path, version, arch, found, sha = sys.argv[1:]
json.dump(dict(causal_conv1d=version, torch_cuda_arch_list=arch, kernels_found=found, wheel_sha256=sha), open(path, "w"), indent=1)
P
mv "$work/target/causal.json" "$tdir/causal.json"
mv "$work/target" "$tdir/causal-deps"
ph_log "causal-conv1d ready: $tdir/causal-deps (kernels: $found)"
echo "$tdir/causal-deps"
