#!/usr/bin/env bash
# One-time: build NVIDIA Transformer Engine into $PH_ENV/te-deps (bound at /qh-te, QH_TE_PATH).
# The hybrid model's norms are Transformer Engine's RMSNorm kernel, as in ult-trainer
# (tests/qwen_hybrid_model.py load_te_rmsnorm); real runs and the profile stage need it,
# simulation does not. Never overwrites an existing te-deps.
#
# usage: setup_te.sh <torch-dir>      e.g. $PH_BUILDS/torch-<commit> (from build.sh; has torch-deps/)
#
# What goes in, all from PyPI, sha256-checked against PyPI's own index:
#   transformer_engine 2.9.0, transformer_engine_cu12 2.9.0 (prebuilt core library),
#   transformer_engine_torch 2.9.0 (sdist: a small extension compiled here against the patched torch),
#   nvidia-cudnn-cu12 9.10.2.21 (the core library links cuDNN 9 and the extension needs its
#   headers; the patched torch itself is built without cuDNN),
#   onnx, onnxscript, importlib-metadata and their dependencies, resolved for the image's NumPy
#   1.26.4 (imported by transformer_engine.pytorch for ONNX export; unused here).
# Packages the image already has (numpy, typing_extensions, packaging, sympy, mpmath) are removed
# from te-deps so that nothing there shadows them.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/paths.sh"
(( $# == 1 )) || ph_die "usage: setup_te.sh <torch-dir>"
t=$(cd "$1" && pwd)/torch-deps
[[ -d $t/torch ]] || ph_die "$t has no torch"
dest="$PH_ENV/te-deps"
[[ ! -e $dest ]] || { echo "keep   $dest"; exit 0; }
w="$PH_ENV/.tmp-te-deps"; mkdir -p "$w/dl" "$w/tmp" "$w/home"; rm -rf "$w/te-deps" "$w/te-torch" "$w/te-pydeps"
cd "$w"
python3 - <<'PY'
import hashlib, json, os, urllib.request
for name, version, keep in (("transformer_engine", "2.9.0", "none-any.whl"), ("transformer_engine_cu12", "2.9.0", "x86_64.whl"),
                            ("transformer_engine_torch", "2.9.0", ".tar.gz"), ("nvidia-cudnn-cu12", "9.10.2.21", "x86_64.whl")):
    for f in json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json"))["urls"]:
        if f["filename"].endswith(keep) and "aarch64" not in f["filename"]:
            dest = os.path.join("dl", f["filename"])
            if not os.path.exists(dest):
                urllib.request.urlretrieve(f["url"], dest)
            assert hashlib.sha256(open(dest, "rb").read()).hexdigest() == f["digests"]["sha256"], dest
            print(f["filename"], os.path.getsize(dest), f["digests"]["sha256"])
PY
img=(apptainer exec --cleanenv -B "$w:$w" -B "$t:/qh-torch:ro" -B "$PH_ENV/upgraded-deps:/qh-upgraded:ro" "$PH_SIF")
base=(env TMPDIR="$w/tmp" HOME="$w/home" CUDA_HOME=/usr/local/cuda
      PATH=/usr/local/python3.11.9/bin:/qh-upgraded/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
pip=(python3 -m pip --isolated install --no-cache-dir)
ph_log "te: prebuilt wheels"
"${img[@]}" "${base[@]}" PYTHONPATH=/qh-torch:/qh-upgraded "${pip[@]}" --no-index --no-deps --target "$w/te-deps" \
    dl/nvidia_cudnn_cu12-9.10.2.21-*x86_64.whl dl/transformer_engine_cu12-2.9.0-*x86_64.whl dl/transformer_engine-2.9.0-py3-none-any.whl
ph_log "te: compiling the torch extension against $t"
# a separate target: pip --target does not merge into the existing transformer_engine/ directory
"${img[@]}" "${base[@]}" PYTHONPATH="/qh-torch:/qh-upgraded:$w/te-deps" CPATH="$w/te-deps/nvidia/cudnn/include" LIBRARY_PATH="$w/te-deps/nvidia/cudnn/lib" \
    LD_LIBRARY_PATH="/qh-torch/torch/lib:/usr/local/python3.11.9/lib:/usr/local/cuda/lib64:$w/te-deps/nvidia/cudnn/lib" \
    "${pip[@]}" --no-index --no-deps --no-build-isolation --target "$w/te-torch" dl/transformer_engine_torch-2.9.0.tar.gz
cp -an "$w/te-torch/." "$w/te-deps/"
ph_log "te: Python dependencies"
"${img[@]}" "${base[@]}" "${pip[@]}" --target "$w/te-pydeps" onnx onnxscript importlib-metadata "numpy==1.26.4"
(cd "$w/te-pydeps" && rm -rf numpy numpy.libs numpy-*.dist-info typing_extensions.py typing_extensions-*.dist-info \
    packaging packaging-*.dist-info sympy sympy-*.dist-info mpmath mpmath-*.dist-info isympy.py bin share __pycache__)
cp -an "$w/te-pydeps/." "$w/te-deps/"
[[ -f $w/te-deps/transformer_engine/wheel_lib/transformer_engine_torch.cpython-311-x86_64-linux-gnu.so ]] || ph_die "torch extension missing from te-deps"
(cd "$w/te-deps" && ls -d *.dist-info | sort > VERSIONS.txt)
mv "$w/te-deps" "$dest"
(cd "$PH_ENV" && find te-deps -type f -print0 | sort -z | xargs -0 sha256sum > MANIFEST-te.sha256)
ph_log "te: ready in $dest ($(du -sh "$dest" | cut -f1)); $(tr '\n' ' ' < "$dest/VERSIONS.txt")"
