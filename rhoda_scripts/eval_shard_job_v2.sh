#!/bin/bash
# =====================================================================================
# Shards of one arm's Table 1 eval, one shard per GPU. Safe on preemptible GPUs: resumes from S3.
#   ARM=abl_rope_standard|abl_rope_lr|abl_res_embed|ref_rank32fov_10k  SHARDS=3,7,..  NSHARDS=16
# Settings = eval_job.sh: ours, circular:0.25, random centers seed 42, 10k metadata_test.csv
# prompts, base model, 50 steps, CFG 4.0. Every image uses --seed 42 and its global index,
# so the shard count does not change any image.
# S3: s3://$S3_BUCKET/${S3P}/<arm>/shard_<i>/circular_r0.25_randcenter42/ours/{img_*.png,metadata_<i>.csv}
#     plus ${S3P}/<arm>/shard_<i>/DONE when the shard is complete. Synced every 5 min.
# Run by supervise_eval.py.
# =====================================================================================
set -uo pipefail
ARM="${ARM:?}" SHARDS="${SHARDS:?}" NSHARDS="${NSHARDS:?}"
RUN=eval_shard
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/rhoda_env.sh"
setup_node_scratch
S3P=${S3P:-bchao/foveated_diffusion/results/iclr_abl}
TAG=circular_r0.25_randcenter42
lora=$(eval_lora "$ARM") || exit 1
[ -f "$lora" ] || { echo "missing checkpoint ${lora}" >&2; exit 1; }
export PROMPTS="${EVAL_PROMPTS}" METHODS=ours MASK_CONFIGS="${EVAL_MASK}" FOV_LORA="$lora"
export RANDOM_MASK_CENTER=true MASK_CENTER_SEED=42 MODEL=base PY
NPROMPTS=$("$PY" -c "import pandas as pd; print(len(pd.read_csv('${EVAL_PROMPTS}')))")
IFS=, read -r -a LIST <<< "$SHARDS"
[ "${#LIST[@]}" -le "$(nvidia-smi -L | wc -l)" ] || { echo "more shards than GPUs" >&2; exit 1; }
echo "eval ${ARM} shards ${SHARDS} of ${NSHARDS}  lora=${lora}  $(date -Is)"

one() {   # one <gpu> <shard>
    local g=$1 s=$2 pfx="${S3P}/${ARM}/shard_$2" out="/data/ev/${ARM}/shard_$2"
    local want=$(( (NPROMPTS - s + NSHARDS - 1) / NSHARDS ))
    mkdir -p "${out}/logs"
    "$PY" -I "${RHODA_DIR}/s3_sync.py" down "$pfx" "$out" 2>&1 | tail -1                       # resume
    ( while sleep 300; do "$PY" -I "${RHODA_DIR}/s3_sync.py" up "$out" "$pfx" >/dev/null 2>&1; done ) &
    local syncer=$!
    OUT_ROOT="$out" LOG_DIR="${out}/logs" CUDA_VISIBLE_DEVICES=$g \
        "${REPO}/eval/eval.sh" shard ours "${EVAL_MASK}" "$s" "$NSHARDS" > "${out}/logs/shard${s}.log" 2>&1
    local rc=$?
    kill "$syncer" 2>/dev/null
    local n rows
    n=$(ls "${out}/${TAG}/ours"/img_*.png 2>/dev/null | wc -l)
    # CSV rows, not lines: some prompts contain newlines (shard 11 has 635 lines for 625 rows)
    rows=$("$PY" -c "import pandas as pd,sys; print(pd.read_csv(sys.argv[1])['image'].nunique())" \
        "${out}/${TAG}/ours/metadata_$(printf %05d "$s").csv" 2>/dev/null || echo -1)
    if [ "$rc" -eq 0 ] && [ "$n" -eq "$want" ] && [ "$rows" -eq "$want" ]; then date -Is > "${out}/DONE"; fi
    "$PY" -I "${RHODA_DIR}/s3_sync.py" up "$out" "$pfx" 2>&1 | tail -1
    echo "shard ${s}: pngs ${n}/${want} rows ${rows} rc ${rc} $( [ -f "${out}/DONE" ] && echo DONE)"
    [ -f "${out}/DONE" ] || { tail -15 "${out}/logs/shard${s}.log"; return 1; }
}
pids=()
for ((g = 0; g < ${#LIST[@]}; g++)); do one "$g" "${LIST[$g]}" & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "exit ${rc} at $(date -Is)"
exit $rc
