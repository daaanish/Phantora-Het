# Runs inside the container (see run.sh, stage "profile"). Profiles the keys discovery
# found missing on one GPU and writes timings under /qh-run/profile; fused GDN timings go
# straight into /qh-run/db through gdn_profile.py.
set -uo pipefail
unset PHANTORA LD_PRELOAD
export HOME=/qh-cache/home TMPDIR=/qh-cache/tmp TRITON_CACHE_DIR=/qh-cache/triton
export PYTHONDONTWRITEBYTECODE=1 PIP_CONFIG_FILE=/dev/null
export TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="/qh-torch/torch/lib:/qh-te/nvidia/cudnn/lib:$LD_LIBRARY_PATH"   # cuDNN 9: Transformer Engine (setup_te.sh)
export PYTHONPATH=/qh-torch:/qh-causal:/qh-upgraded:/qh-src/tests PATH="/qh-upgraded/bin:$PATH"
mkdir -p "$HOME" "$TMPDIR" "$TRITON_CACHE_DIR"
g=/qh-src/tests/docker/megatron/gpu01 p=/qh-run/profile
python3 "$g/verify_torch.py" || exit 1
python3 /qh-src/tests/qwen_hybrid_runtime_check.py || exit 1
rc=0
gdn_keys=$p/keys/gdn.missing.csv
gdn() { python3 -u /qh-src/tests/perfdb/gdn_profile.py --keys "$1" --out /qh-run/db --gpu-name "$QH_GPU_NAME"; }
if [[ -f $gdn_keys && $(wc -l < $gdn_keys) -gt 1 ]]; then
    if [[ -z ${QH_GDN_CHUNK:-} ]]; then   # one call, all or nothing: every gpu01 run so far
        gdn $gdn_keys > $p/gdn.log 2>&1 || rc=11
    else
        # QH_GDN_CHUNK=N (a100/profile_on_pod.sh): N keys per gdn_profile.py call, and a call that
        # fails is repeated one key per call. gdn_profile.py stores nothing if any key of a call
        # fails, and after a CUDA out-of-memory error every later key of that process captured
        # only 2 of 20 iterations and was refused (192 keys in one call, 2026-12-05: 3 OOM keys
        # cost 61 others). Keys that still fail alone go to gdn-chunks/failed.csv. Each call's
        # gdn.profile.json is kept in gdn-chunks/; the one in the database is the last call's.
        c=$p/gdn-chunks; mkdir -p $c; : > $p/gdn.log
        head -1 $gdn_keys > $c/failed.csv
        tail -n +2 $gdn_keys | split -l "$QH_GDN_CHUNK" -d -a 4 - $c/rows.
        gdn_call() {   # <file of key rows> <tag>
            { head -1 $gdn_keys; cat "$1"; } > $c/$2.csv
            local r=0; gdn $c/$2.csv >> $p/gdn.log 2>&1 || r=$?
            cp /qh-run/db/gdn.profile.json $c/$2.profile.json 2>/dev/null
            return $r
        }
        for rows in $c/rows.*; do
            tag=${rows##*/rows.}
            gdn_call $rows chunk-$tag && continue
            i=0
            while IFS= read -r line; do
                i=$((i + 1)); printf '%s\n' "$line" > $c/row
                gdn_call $c/row chunk-$tag-key-$i || { printf '%s\n' "$line" >> $c/failed.csv; rc=11; }
            done < $rows
        done
        rm -f $c/rows.* $c/row
        echo "fused GDN keys: $(($(wc -l < $gdn_keys) - 1)) requested, $(($(wc -l < $c/failed.csv) - 1)) failed alone (gdn-chunks/failed.csv)" >> $p/gdn.log
    fi
fi
QH_KEYS=$p/keys QH_OUT=$p/measured python3 -u "$g/profile_keys.py" > $p/bench.log 2>&1 || rc=12
if [[ $(wc -l < $p/keys-exp/compute.csv) -gt 1 ]]; then
    QH_KEYS=$p/keys-exp QH_OUT=$p/measured-exp QH_WARMUP=1 QH_ITERS=$QH_EXP_ITERS \
        python3 -u "$g/profile_keys.py" > $p/bench-exp.log 2>&1 || rc=13
fi
exit $rc
