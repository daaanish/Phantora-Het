#!/usr/bin/env bash
# Assemble everything profile_on_pod.sh needs into one directory (run on gpu01).
# usage: make_bundle.sh <commit> <torch-dir> <keys-dir> <out-dir>
#   <commit>     a built commit ($PH_BUILDS/<commit>/src is copied)
#   <torch-dir>  from `gpu01/build.sh --torch-only`, with causal-deps/ from build_causal.sh
#   <keys-dir>   compute.csv, memcpy.csv, gdn.missing.csv (from union_keys.py)
#   <out-dir>    must not exist
# Env: PH_POD_BASE_SIF, an image of the pod's base (default $PH_ROOT/a100/cuda-12.8.0-devel-ubuntu22.04.sif,
#   from `apptainer pull docker://nvidia/cuda:12.8.0-devel-ubuntu22.04`). System libraries the bundle's
#   binaries need that this base lacks (e.g. OpenMPI, which torch links) are copied to syslibs/.
# Then copy <out-dir> to the pod, e.g. rsync -a -e "ssh -p <port>" <out-dir>/ root@<pod>:/workspace/ph/
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../gpu01/paths.sh"
(( $# == 4 )) || ph_die "usage: make_bundle.sh <commit> <torch-dir> <keys-dir> <out-dir>"
commit=$(git -C "$PH_CLONE" rev-parse --verify "$1^{commit}")
tdir=$(cd "$2" && pwd) keys=$(cd "$3" && pwd) out=$4
build="$PH_BUILDS/$commit"
[[ -f $build/BUILD_OK ]] || ph_die "commit $commit is not built (run gpu01/build.sh)"
[[ -f $tdir/TORCH_OK && -d $tdir/causal-deps ]] || ph_die "$tdir needs TORCH_OK and causal-deps/"
[[ -f $keys/compute.csv ]] || ph_die "$keys has no compute.csv"
[[ ! -e $out ]] || ph_die "$out exists"
ref="${PH_POD_BASE_SIF:-$PH_ROOT/a100/cuda-12.8.0-devel-ubuntu22.04.sif}"
[[ -f $ref ]] || ph_die "pod base image missing: $ref (see PH_POD_BASE_SIF above)"
mkdir -p "$out"; out=$(cd "$out" && pwd)
ph_log "bundle $out: Python from the base image"
apptainer exec --cleanenv -B "$out:$out" "$PH_SIF" cp -a --no-preserve=ownership /usr/local/python3.11.9 "$out/python3.11.9"
cp -a "$tdir/torch-deps" "$out/torch-deps"
cp -a "$tdir/causal-deps" "$out/causal-deps"
cp -a "$PH_ENV/upgraded-deps" "$out/upgraded-deps"
[[ -d $PH_ENV/te-deps ]] || ph_die "$PH_ENV/te-deps missing: run gpu01/setup_te.sh (Transformer Engine, for the norm kernel)"
cp -a "$PH_ENV/te-deps" "$out/te-deps"
cp -a "$build/src" "$out/src"; chmod -R u+w "$out/src"
mkdir "$out/keys"; cp "$keys"/*.csv "$out/keys/"
[[ -f $keys/union.json ]] && cp "$keys/union.json" "$out/keys/"
# ---- system libraries present in our image but not in the pod's base ----
ph_log "bundle: system libraries the pod base lacks"
apptainer exec --cleanenv -B "$out:$out" "$PH_SIF" bash -c '
    export LD_LIBRARY_PATH="$1/torch-deps/torch/lib:$1/python3.11.9/lib:$1/te-deps/nvidia/cudnn/lib:/usr/local/cuda/lib64:/usr/local/cuda/extras/CUPTI/lib64"
    find "$1"/torch-deps "$1"/causal-deps "$1"/upgraded-deps "$1"/te-deps "$1"/python3.11.9 -type f -name "*.so*" -print0 |
        xargs -0 -n 64 -P 16 ldd 2>/dev/null | sed -n "s/.* => \(\/[^ ]*\) (0x.*/\1/p" | grep -E "^/(usr/)?lib" | sort -u' bash "$out" > "$out/syslibs.needed.txt"
apptainer exec --cleanenv -B "$out:$out" "$ref" bash -c 'while read -r f; do [[ -e $f ]] || echo "$f"; done < "$1/syslibs.needed.txt"' bash "$out" > "$out/syslibs.txt"
mkdir "$out/syslibs"
if [[ -s $out/syslibs.txt ]]; then
    apptainer exec --cleanenv -B "$out:$out" "$PH_SIF" bash -c 'while read -r f; do cp -L --no-preserve=ownership "$f" "$1/syslibs/"; done < "$1/syslibs.txt"' bash "$out"
fi
rm "$out/syslibs.needed.txt"
ph_log "bundle: $(wc -l < "$out/syslibs.txt") system libraries copied to syslibs/ ($(paste -sd' ' "$out/syslibs.txt" | cut -c1-300))"
python3 - "$out/bundle.json" "$commit" "$tdir" "$keys" "$ref" <<'P'
import json, sys, datetime, socket
path, commit, tdir, keys, ref = sys.argv[1:]
torch = json.load(open(tdir + "/torch.json"))
json.dump(dict(commit=commit, torch_dir=tdir, torch_source_commit=torch["source_commit"],
               torch_reported_git_version=torch["reported_git_version"], torch_cuda_arch_list=torch["cuda_arch_list"],
               torch_kernel_images=torch["kernel_images"], torch_reported_arch_flags=torch["reported_arch_flags"],
               causal=json.load(open(tdir + "/causal.json")), keys_dir=keys, pod_base_image=ref,
               made=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname()),
          open(path, "w"), indent=1)
P
ph_log "bundle ready: $out ($(du -sh "$out" | cut -f1))"
echo "$out"
