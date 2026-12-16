#!/bin/bash
# =====================================================================================
# Untrained base model (no LoRA effect), phase-aligned vs standard RoPE, side by side.
# Uses zero-B LoRA files that only carry the rope_mode metadata, so the run goes through the
# exact eval path (eval.sh -> inference.py --experiment ours). Plus the full-res base model.
# Table 1 mask setting: circular r=0.25, random centers seed 42, base model, 50 steps, CFG 4.0.
#   NUM_PROMPTS=8 (default). The three runs share the pod's GPUs round-robin (1 GPU = one after another).
# Montage: python -I rhoda_scripts/untrained_rope_montage.py <EXP_ROOT>/untrained_rope
# =====================================================================================
set -uo pipefail
RUN=untrained_rope
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/rhoda_env.sh"
setup_node_scratch
D="${EXP_ROOT}/untrained_rope"
export PROMPTS="${EVAL_PROMPTS}" NUM_PROMPTS=${NUM_PROMPTS:-8} MASK_CONFIGS="circular:0.25"
# eval.sh reads NOFOV_LORA="" as unset (${NOFOV_LORA:-apollo path}), so full-res gets the zero-effect LoRA too.
export RANDOM_MASK_CENTER=true MASK_CENTER_SEED=42 MODEL=base PY NOFOV_LORA="${D}/zero_lora_phase_aligned.safetensors"
NGPU=$(nvidia-smi -L | wc -l)

one() {   # one <gpu> <name> <method> [FOV_LORA]
    local gpu=$1 name=$2 method=$3
    export OUT_ROOT="${D}/${name}" LOG_DIR="${D}/${name}/logs" FOV_LORA="${4:-}"
    mkdir -p "$LOG_DIR"
    CUDA_VISIBLE_DEVICES=$gpu "${REPO}/eval/eval.sh" shard "$method" circular:0.25 0 1 > "${LOG_DIR}/${method}.log" 2>&1
}
runs=("phase_aligned ours ${D}/zero_lora_phase_aligned.safetensors"
      "standard ours ${D}/zero_lora_standard.safetensors"
      "lr_grid ours ${D}/zero_lora_lr_grid.safetensors"
      "high_res high_res")
# Lane g runs runs g, g+NGPU, ... one after another on GPU g.
pids=()
for ((g = 0; g < NGPU && g < ${#runs[@]}; g++)); do
    ( for ((k = g; k < ${#runs[@]}; k += NGPU)); do read -r n m l <<< "${runs[$k]}"; one "$g" "$n" "$m" "${l:-}" || exit 1; done ) &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=$?; done
grep -h "rope_mode=" "${D}"/*/logs/*.log | sort -u
echo "pngs: $(ls "${D}"/*/circular_r0.25_randcenter42/ours/img_*.png "${D}"/high_res/high_res/img_*.png 2>/dev/null | wc -l) (want $((${#runs[@]} * NUM_PROMPTS)))"
echo "exit ${rc} at $(date -Is)"
exit $rc
