#!/bin/bash
# =====================================================================================
# Rhoda paths for the ICLR 2027 architecture ablations. Sets the path variables first,
# then sources marlowe_scripts/ablation_env.sh, so train_args() and every training flag
# stay the same as on Marlowe. Only paths, the Python env and the launcher differ.
# =====================================================================================
RHODA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO="$(cd "${RHODA_DIR}/.." && pwd)"
export HOME=/home/bchao                                   # wandb key (~/.netrc), HF token
PYENV=/home/bchao/miniforge3/envs/imp_tome                # torch 2.9.1+cu128, peft 0.18 (same as Marlowe)
export PATH="${PYENV}/bin:${PATH}"
PY="${PYENV}/bin/python"

# The dataset is staged from S3 into the job's RAM disk (/data) at job start.
export DATASET_DIR=${DATASET_DIR:-/data/atv2}
export TRAIN_CSV=${TRAIN_CSV:-${REPO}/data/aesthetic_train_v2/metadata_train.csv}
export EVAL_PROMPTS=${EVAL_PROMPTS:-${REPO}/data/aesthetic_train_v2/metadata_test.csv}
OUT_BASE=${OUT_BASE:-/home/bchao/bulk/foveated_diffusion}
export EXP_ROOT=${EXP_ROOT:-${OUT_BASE}/experiments}
export LOG_ROOT=${LOG_ROOT:-${OUT_BASE}/logs}
export RESULTS_ROOT=${RESULTS_ROOT:-${OUT_BASE}/results/iclr_abl}
export DIFFSYNTH_MODEL_BASE_PATH=${DIFFSYNTH_MODEL_BASE_PATH:-/home/bchao/bulk/models/diffsynth}

# shellcheck disable=SC1091
source "${REPO}/marlowe_scripts/ablation_env.sh"
# Every training job logs ONLINE to wandb (Brian, 2026-11-07). A training job that cannot reach wandb stops here
# instead of logging offline. (HEAD on api.wandb.ai answers 404, so test the connection, not the status code.)
if [ "$(basename "$0")" = train_job.sh ]; then
    export WANDB_MODE=online
    timeout 15 curl -sI https://api.wandb.ai -o /dev/null || { echo "wandb unreachable: refusing to train offline" >&2; exit 1; }
fi
# wandb.init has no dir=, so it writes ./wandb in the pod's cwd, which is lost with the pod. Keep it on /home.
if [ -n "${RUN:-}" ]; then export WANDB_DIR="${EXP_ROOT}/${RUN}"; mkdir -p "$WANDB_DIR"; fi
# The reference row is retrained here (run ref_fov), not copied from apollo. Eval arm ref_rank32fov_10k reads it.
export REF_LORA=${REF_LORA_OVERRIDE:-${EXP_ROOT}/ref_fov/step-${MAX_STEPS}.safetensors}
# ablation_env.sh sets PYTHONPATH to DiffSynth-Studio; add deepgaze_pytorch (imported, unused with random masks).
export PYTHONPATH="${PYTHONPATH}:/home/bchao/bulk/envs/fovdiff_extra"

setup_node_scratch() {
    local base="/tmp/fovabl_$$"
    export TRITON_CACHE_DIR="${base}/triton" TORCHINDUCTOR_CACHE_DIR="${base}/torchinductor"
    mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
}
