#!/bin/bash
# =====================================================================================
# Run the ablation jobs one after another on our 8 dedicated GPUs (one 8-GPU job at a time).
# Each stage starts when the job before it has Succeeded; a failure stops the chain.
#   nohup rhoda_scripts/chain.sh > /home/bchao/bulk/foveated_diffusion/logs/chain.log 2>&1 &
# A stage whose job already exists is not submitted again, so a rerun continues the chain.
# A launcher pod restart kills this script; start it again with the same command.
# =====================================================================================
set -uo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
STAGES=(
    "fovabl-rope-standard train_job.sh abl_rope_standard"
    "fovabl-res-embed train_job.sh abl_res_embed"
    "fovabl-ref-fov train_job.sh ref_fov"
    "fovabl-rope-lr train_job.sh abl_rope_lr"        # PI-LR: all ids on the LR grid
)   # evals + IQA: rhoda_scripts/supervise_eval.py (sharded 1-GPU jobs, dedicated + preemptible)
state() { kubectl get pytorchjob "$1" -o jsonpath='{.status.conditions[-1].type}' 2>/dev/null; }
for s in "${STAGES[@]}"; do
    read -r name worker run <<< "$s"
    if [ -z "$(state "$name")" ]; then
        echo "$(date -Is) submit $name"
        if [ "$worker" = eval_all_job.sh ]; then
            # No training data in RAM; the RAM disk holds 3 x 10k PNGs (~33 GB).
            WORKER=eval_all_job.sh CPUS=96 MEM=512 RAMDISK=80 "$DIR/submit.sh" "$name" "$run" || exit 1
        else
            "$DIR/submit.sh" "$name" "$run" || exit 1
        fi
    fi
    while :; do
        st=$(state "$name")
        case "$st" in
            Succeeded) echo "$(date -Is) $name Succeeded"; break ;;
            Failed) echo "$(date -Is) $name FAILED; chain stopped"; exit 1 ;;
        esac
        sleep 60
    done
done
echo "$(date -Is) chain done"
