#!/bin/bash
# =====================================================================================
# One 8-GPU job for all Table 1 evals and their IQA scores, so the GPUs are not released
# between arms (each release lost ~16 min to preemptible jobs, 2026-11-07).
#   1. Generate each arm (eval_job.sh settings: ours, circular:0.25, random centers seed 42,
#      10k metadata_test.csv prompts, base model, 50 steps, CFG 4.0) into the RAM disk /data.
#   2. Score all arms with /iqa (aesthetic_test10k FID/pFID stats), in parallel: per arm one
#      GPU for hpsv3 (slow) and one for the other 11 metrics.
#   3. Upload PNGs + metadata + scores to s3://$S3_BUCKET/bchao/foveated_diffusion/results/iclr_abl/<arm>/,
#      and copy metadata + scores (not PNGs) to RESULTS_ROOT on /home.
# A rerun downloads finished arms from S3 first, and eval.sh skips existing PNGs, so it resumes.
#   ARMS="abl_rope_standard abl_rope_lr abl_res_embed ref_rank32fov_10k" (default). NUM_PROMPTS=16 for a smoke test.
#   4 arms x 2 IQA parts = 8 processes, one per GPU.
# =====================================================================================
set -uo pipefail
RUN=eval_all
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/rhoda_env.sh"
setup_node_scratch
ARMS=(${ARMS:-abl_rope_standard abl_rope_lr abl_res_embed ref_rank32fov_10k})
LOCAL=/data/iclr_abl
S3P=${S3P:-bchao/foveated_diffusion/results/iclr_abl}
TAG=circular_r0.25_randcenter42
export PROMPTS="${EVAL_PROMPTS}" METHODS=ours MASK_CONFIGS="${EVAL_MASK}"
export RANDOM_MASK_CENTER=true MASK_CENTER_SEED=42 MODEL=base PY NUM_PROMPTS=${NUM_PROMPTS:-}
WANT=${NUM_PROMPTS:-10000}
NSH=$(nvidia-smi -L | wc -l)
JOB=${JOB_NAME:-$(hostname)}
mkdir -p "$LOCAL" "$RESULTS_ROOT"
echo "eval_all ${ARMS[*]}  job ${JOB}  gpus=${NSH}  want=${WANT}/arm  $(date -Is)"

# ---- 1. generate -------------------------------------------------------------------
rc=0
for arm in "${ARMS[@]}"; do
    lora=$(eval_lora "$arm") || exit 1
    [ -f "$lora" ] || { echo "missing checkpoint ${lora}" >&2; exit 1; }
    out="${LOCAL}/${arm}"
    "$PY" -I "${RHODA_DIR}/s3_sync.py" down "${S3P}/${arm}" "$out" 2>/dev/null   # resume
    echo "== ${arm}: lora=${lora}  $(date -Is)"
    "$PY" -c "from diffsynth.models.flux2_dit_foveated import read_foveation_arch as r; a=r('${lora}'); print('arch', a['rope_mode'], a['resolution_embedding'], 'metadata', a['has_metadata'])"
    mkdir -p "${out}/logs"
    pids=()
    for ((i = 0; i < NSH; i++)); do
        FOV_LORA="$lora" OUT_ROOT="$out" LOG_DIR="${out}/logs" CUDA_VISIBLE_DEVICES=$i \
            "${REPO}/eval/eval.sh" shard ours "${EVAL_MASK}" "$i" "$NSH" > "${out}/logs/shard${i}_${JOB}.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    n=$(ls "${out}/${TAG}/ours"/img_*.png 2>/dev/null | wc -l)
    echo "== ${arm}: pngs ${n}/${WANT}  $(date -Is)"
    [ "$n" -eq "$WANT" ] || { echo "${arm} incomplete" >&2; rc=1; }
    "$PY" -I "${RHODA_DIR}/s3_sync.py" up "$out" "${S3P}/${arm}"                  # keep images safe now
done

# ---- 2. score ----------------------------------------------------------------------
IQA=/home/bchao/bulk/code/iqa_suite/iqa.sh
FAST="niqe musiq clipiqa clipiqa+ topiq_nr laion_aes clipscore image_reward hpsv2.1 fid pfid"
pids=(); g=0
for arm in "${ARMS[@]}"; do
    d="${LOCAL}/${arm}/${TAG}/ours"
    for part in main hpsv3; do
        mets=$([ "$part" = main ] && echo "$FAST" || echo hpsv3)
        dev=$((g % NSH)); g=$((g + 1))
        $IQA "$d" --metrics $mets --fid_stats_name aesthetic_test10k --device "cuda:${dev}" --tag "ours_${part}" \
            > "${LOCAL}/${arm}/logs/iqa_${part}_${JOB}.log" 2>&1 &
        pids+=($!)
        sleep 60   # both parts of an arm write iqa_results/manifest.csv; let the first one finish it
    done
done
for p in "${pids[@]}"; do wait "$p" || { echo "an IQA run failed (see logs/iqa_*.log)" >&2; rc=1; }; done

# ---- 3. save -----------------------------------------------------------------------
for arm in "${ARMS[@]}"; do
    "$PY" -I "${RHODA_DIR}/s3_sync.py" up "${LOCAL}/${arm}" "${S3P}/${arm}"
    dst="${RESULTS_ROOT}/${arm}/${TAG}/ours"; mkdir -p "$dst"
    cp "${LOCAL}/${arm}/${TAG}/ours"/metadata_*.csv "$dst"/ 2>/dev/null
    cp -r "${LOCAL}/${arm}/${TAG}/ours/iqa_results" "$dst"/ 2>/dev/null
    cp -r "${LOCAL}/${arm}/logs" "${RESULTS_ROOT}/${arm}/" 2>/dev/null
    echo "== ${arm} summaries:"; ls "$dst"/iqa_results/*summary.json 2>/dev/null
done
echo "PNGs: s3://${S3_BUCKET:-ext-research}/${S3P}/<arm>/${TAG}/ours/   scores: ${RESULTS_ROOT}/<arm>/${TAG}/ours/iqa_results/"
echo "exit ${rc} at $(date -Is)"
exit $rc
