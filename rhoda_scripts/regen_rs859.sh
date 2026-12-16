#!/bin/bash
# Regenerate one truncated image of abl_rope_standard shard 11 on 1 GPU (PyTorchJob), same settings as eval_shard_job.sh.
set -uo pipefail
ARM=abl_rope_standard s=11 NSHARDS=16 RUN=eval_shard
source "$(dirname "${BASH_SOURCE[0]}")/rhoda_env.sh"; setup_node_scratch
S3P=bchao/foveated_diffusion/results/iclr_abl TAG=circular_r0.25_randcenter42
lora=$(eval_lora "$ARM")
export PROMPTS="${EVAL_PROMPTS}" METHODS=ours MASK_CONFIGS="${EVAL_MASK}" FOV_LORA="$lora"
export RANDOM_MASK_CENTER=true MASK_CENTER_SEED=42 MODEL=base PY
out=/tmp/regen_rs11; pfx="${S3P}/${ARM}/shard_${s}"
mkdir -p $out/logs
"$PY" -I "${RHODA_DIR}/s3_sync.py" down "$pfx" "$out" | tail -1
mv "$out/$TAG/ours/img_0000000859.png" /tmp/regen_bad_859.png
OUT_ROOT="$out" LOG_DIR="$out/logs" CUDA_VISIBLE_DEVICES=0 "${REPO}/eval/eval.sh" shard ours "${EVAL_MASK}" $s $NSHARDS > $out/logs/regen.log 2>&1
echo "rc $?"; grep -E "Resuming|generated this run|manifest" $out/logs/regen.log
"$PY" -c "
from PIL import Image; import pandas as pd
im=Image.open('$out/$TAG/ours/img_0000000859.png'); im.load(); print('png ok', im.size)
d=pd.read_csv('$out/$TAG/ours/metadata_00011.csv'); assert len(d)==625==d.image.nunique(); print('rows ok')
print(d[d.image=='img_0000000859.png'].drop(columns='prompt').to_string())" || exit 1
"$PY" -I "${RHODA_DIR}/s3_sync.py" up "$out" "$pfx" | tail -1
echo "exit 0 at $(date -Is)"
