#!/usr/bin/env bash
# Assemble everything profile_on_pod.sh needs into one directory (run on gpu01).
# usage: make_bundle.sh <commit> <torch-dir> <keys-dir> <out-dir>
#   <commit>     a built commit ($PH_BUILDS/<commit>/src is copied)
#   <torch-dir>  from `gpu01/build.sh --torch-only`, with causal-deps/ from build_causal.sh
#   <keys-dir>   compute.csv, memcpy.csv, gdn.missing.csv (from union_keys.py)
#   <out-dir>    must not exist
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
mkdir -p "$out"; out=$(cd "$out" && pwd)
ph_log "bundle $out: Python from the base image"
apptainer exec --cleanenv -B "$out:$out" "$PH_SIF" cp -a --no-preserve=ownership /usr/local/python3.11.9 "$out/python3.11.9"
cp -a "$tdir/torch-deps" "$out/torch-deps"
cp -a "$tdir/causal-deps" "$out/causal-deps"
cp -a "$PH_ENV/upgraded-deps" "$out/upgraded-deps"
cp -a "$build/src" "$out/src"; chmod -R u+w "$out/src"
mkdir "$out/keys"; cp "$keys"/*.csv "$out/keys/"
[[ -f $keys/union.json ]] && cp "$keys/union.json" "$out/keys/"
python3 - "$out/bundle.json" "$commit" "$tdir" "$keys" <<'P'
import json, sys, datetime, socket
path, commit, tdir, keys = sys.argv[1:]
torch = json.load(open(tdir + "/torch.json"))
json.dump(dict(commit=commit, torch_dir=tdir, torch_source_commit=torch["source_commit"],
               torch_reported_git_version=torch["reported_git_version"], torch_cuda_arch_list=torch["cuda_arch_list"],
               torch_kernel_images=torch["kernel_images"], torch_reported_arch_flags=torch["reported_arch_flags"],
               causal=json.load(open(tdir + "/causal.json")), keys_dir=keys,
               made=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname()),
          open(path, "w"), indent=1)
P
ph_log "bundle ready: $out ($(du -sh "$out" | cut -f1))"
echo "$out"
