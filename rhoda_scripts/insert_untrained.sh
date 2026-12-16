#!/bin/bash
# One-off (2026-11-07): after rope_standard succeeds, run the untrained RoPE comparison on 3 of our
# dedicated GPUs (the cluster had no idle GPU for a preemptible job), make the montage, then resume chain.sh.
#   nohup rhoda_scripts/insert_untrained.sh >> /home/bchao/bulk/foveated_diffusion/logs/chain.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
st() { kubectl get pytorchjob "$1" -o jsonpath='{.status.conditions[-1].type}' 2>/dev/null; }
until [ "$(st fovabl-rope-standard)" = Succeeded ]; do
    [ "$(st fovabl-rope-standard)" = Failed ] && { echo "$(date -Is) rope_standard Failed"; exit 1; }
    sleep 30
done
echo "$(date -Is) rope_standard Succeeded; submit untrained comparison"
[ -n "$(st fovabl-untrained-rope)" ] || \
    GPUS=3 CPUS=24 MEM=192 RAMDISK=1 WORKER=untrained_rope_job.sh rhoda_scripts/submit.sh fovabl-untrained-rope untrained_rope
until s=$(st fovabl-untrained-rope); [ "$s" = Succeeded ] || [ "$s" = Failed ]; do sleep 20; done
echo "$(date -Is) untrained comparison ${s}; resume chain"
/home/bchao/miniforge3/envs/imp_tome/bin/python -I rhoda_scripts/untrained_rope_montage.py \
    /home/bchao/bulk/foveated_diffusion/experiments/untrained_rope
exec rhoda_scripts/chain.sh
