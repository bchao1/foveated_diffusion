#!/bin/bash
# =====================================================================================
# Body of one Rhoda PyTorchJob: Table 1 eval of one LoRA (ours arm, circular:0.25, random
# centers seed 42, 10k metadata_test.csv prompts, base model, 50 steps, CFG 4.0), one shard
# per GPU. Rhoda version of marlowe_scripts/eval_ablation_worker.sh.
#   ARM=ref_rank32fov_10k|abl_rope_standard|abl_res_embed   (FOV_LORA overrides the checkpoint)
#   NUM_PROMPTS=16 for a smoke test.
# eval.sh skips PNGs that already exist, so a rerun resumes.
# =====================================================================================
set -uo pipefail
ARM="${ARM:?set ARM}"
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/rhoda_env.sh"
setup_node_scratch
export FOV_LORA=${FOV_LORA:-$(eval_lora "$ARM")} || exit 1
[ -f "$FOV_LORA" ] || { echo "missing checkpoint ${FOV_LORA}" >&2; exit 1; }
export OUT_ROOT="${RESULTS_ROOT}/${ARM}" LOG_DIR="${RESULTS_ROOT}/${ARM}/logs"
export PROMPTS="${EVAL_PROMPTS}" METHODS=ours MASK_CONFIGS="${EVAL_MASK}"
export RANDOM_MASK_CENTER=true MASK_CENTER_SEED=42 MODEL=base PY NUM_PROMPTS=${NUM_PROMPTS:-}
mkdir -p "$LOG_DIR"
NSH=$(nvidia-smi -L | wc -l)
JOB=${JOB_NAME:-$(hostname)}
echo "eval ${ARM}  job ${JOB}  lora=${FOV_LORA}  shards=${NSH}  out=${OUT_ROOT}  num_prompts=${NUM_PROMPTS:-all}"
"${PY}" -c "from diffsynth.models.flux2_dit_foveated import read_foveation_arch as r; a=r('${FOV_LORA}'); print('arch', a['rope_mode'], a['resolution_embedding'], 'metadata', a['has_metadata'])"
df -h /home | tail -1

pids=()
for ((i = 0; i < NSH; i++)); do
    CUDA_VISIBLE_DEVICES=$i "${REPO}/eval/eval.sh" shard ours "${EVAL_MASK}" "$i" "$NSH" \
        > "${LOG_DIR}/shard${i}_${JOB}.log" 2>&1 &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=$?; done
"${REPO}/eval/eval.sh" check 2>/dev/null | tail -2
want=${NUM_PROMPTS:-10000}
n=$(ls "${OUT_ROOT}"/circular_r0.25_randcenter42/ours/img_*.png 2>/dev/null | wc -l)
echo "pngs: ${n}/${want}"; [ "$n" -eq "$want" ] || rc=1
echo "exit ${rc} at $(date -Is)"
exit $rc
