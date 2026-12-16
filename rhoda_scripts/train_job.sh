#!/bin/bash
# =====================================================================================
# Body of one Rhoda PyTorchJob: stage the data from S3, then train one ablation arm.
# Rhoda version of marlowe_scripts/train_ablation_worker.sh.
#   RUN=abl_rope_standard|abl_res_embed   NPROC=8 (= effective batch)
#   SMOKE=1: stage SMOKE_SHARDS only, train SMOKE_STEPS steps, wandb offline, validation every 20 steps.
# =====================================================================================
set -uo pipefail
RUN="${RUN:?set RUN}"
SMOKE=${SMOKE:-0}
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/rhoda_env.sh"
setup_node_scratch
NPROC=${NPROC:-${TRAIN_PROCS}}
JOB=${JOB_NAME:-$(hostname)}
NGPU=$(nvidia-smi -L | wc -l)
[ "$NPROC" -le "$NGPU" ] || { echo "need ${NPROC} GPUs, pod has ${NGPU}" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NPROC - 1)))

# ---- data ----------------------------------------------------------------------------
if [ "$SMOKE" = 1 ]; then
    SHARDS=${SMOKE_SHARDS:-0000,0001,0002,0003}
    OUT="${EXP_ROOT}/smoke/${RUN}_${JOB}"
    mkdir -p "$OUT"
    CSV="${OUT}/smoke_train.csv"
    "$PY" -I - "$TRAIN_CSV" "$CSV" "$SHARDS" <<'EOF'
import csv, sys
src, dst, shards = sys.argv[1], sys.argv[2], set(sys.argv[3].split(","))
rows = [r for r in csv.DictReader(open(src)) if r["image"].split("/")[1] in shards]
w = csv.DictWriter(open(dst, "w", newline=""), fieldnames=["image", "prompt"]); w.writeheader(); w.writerows(rows)
print(f"smoke csv: {len(rows)} rows from shards {sorted(shards)}")
EOF
    export TRAIN_CSV="$CSV"
else
    SHARDS=""
    OUT="${EXP_ROOT}/${RUN}"
    mkdir -p "$OUT"
fi
"$PY" -I "${RHODA_DIR}/stage_data.py" --dest "${DATASET_DIR}" ${SHARDS:+--shards "$SHARDS"} --workers 32 --csv "${TRAIN_CSV}" || exit 1
df -h "${DATASET_DIR}" | tail -1

# ---- args: train_args() from ablation_env.sh, verbatim, plus Rhoda overrides --------
mapfile -t ARGS < <(train_args "$RUN" "$OUT") || exit 1
ARGS+=(--wandb_run_name "${RUN}_rhoda")                  # last flag wins; keeps Marlowe runs apart
if [ "$SMOKE" = 1 ]; then
    export WANDB_MODE=online
    ARGS+=(--max_training_steps "${SMOKE_STEPS:-60}" --save_steps "${SMOKE_STEPS:-60}" --validation_steps 20)
fi

echo "=============================================================="
echo " ${RUN}  job ${JOB}, $(date -Is)   smoke=${SMOKE}"
echo " gpus in pod=${NGPU}  processes=${NPROC}  out=${OUT}"
echo " repo $(git -C "${REPO}" rev-parse HEAD) ($(git -C "${REPO}" status --porcelain | wc -l) dirty files)"
echo "=============================================================="
{ echo "job ${JOB}"; echo "commit $(git -C "${REPO}" rev-parse HEAD)"; printf '%q ' "${ARGS[@]}"; echo; } > "${OUT}/launch_${JOB}.txt"

if [ "$SMOKE" != 1 ] && ! timeout 15 curl  -sI https://api.wandb.ai >/dev/null 2>&1; then
    export WANDB_MODE=offline; echo "wandb: no network, WANDB_MODE=offline (sync later: wandb sync ${OUT}/wandb)"
fi

nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 30 > "${OUT}/gpu_${JOB}.csv" &
smi_pid=$!
launch=(--num_machines 1 --num_processes "${NPROC}" --mixed_precision bf16 --dynamo_backend no)
[ "$NPROC" -gt 1 ] && launch+=(--multi_gpu)
accelerate launch "${launch[@]}" \
    "${REPO}/DiffSynth-Studio/examples/flux2/model_training/train_foveated.py" "${ARGS[@]}"
rc=$?
kill "$smi_pid" 2>/dev/null
echo "peak GPU memory (MiB): $(awk -F', ' 'NR>1{gsub(/ MiB/,"",$3); if($3>m)m=$3} END{print m}' "${OUT}/gpu_${JOB}.csv")"

# ---- the job succeeds only if the final checkpoint exists and describes the right DiT --
last=$(ls "${OUT}"/step-*.safetensors 2>/dev/null | sort -V | tail -1)
want_step=$([ "$SMOKE" = 1 ] && echo "${SMOKE_STEPS:-60}" || echo "${MAX_STEPS}")
if [ "$last" != "${OUT}/step-${want_step}.safetensors" ]; then
    echo "final checkpoint step-${want_step}.safetensors missing (last: ${last:-none})" >&2; rc=1
fi
"${PY}" - "$last" "$RUN" <<'EOF' || rc=1
import sys
from diffsynth.models.flux2_dit_foveated import read_foveation_arch
path, run = sys.argv[1], sys.argv[2]
a = read_foveation_arch(path)
want = {"rope_standard": ("standard", False), "res_embed": ("phase_aligned", True), "ref_fov": ("phase_aligned", False),
        "rope_lr": ("lr_grid", False)}
key = next(k for k in want if k in run)
got = (a["rope_mode"], a["resolution_embedding"])
print(f"checkpoint {path}: rope_mode={got[0]} resolution_embedding={got[1]} metadata={a['has_metadata']}")
if a["embedding"] is not None:
    print("  embedding |row| LR/HR:", a["embedding"].float().norm(dim=1).tolist())
sys.exit(0 if (a["has_metadata"] and got == want[key]) else 1)
EOF
echo "exit ${rc} at $(date -Is)"
exit $rc
