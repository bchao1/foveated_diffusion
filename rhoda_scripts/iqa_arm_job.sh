#!/bin/bash
# =====================================================================================
# Score one arm's 10k eval images with /iqa, on 1 GPU. Run by supervise_eval.py once all
# shards of the arm have a DONE marker in S3.
#   ARM=<arm>  PART=main (11 metrics incl. FID/pFID vs aesthetic_test10k) | hpsv3
# Output: ${RESULTS_ROOT}/<arm>/circular_r0.25_randcenter42/ours/{metadata_*.csv,iqa_results/}
#         and the same under s3://$S3_BUCKET/${S3P}/<arm>/scored/, plus ${S3P}/<arm>/iqa_<part>_DONE.
# =====================================================================================
set -uo pipefail
ARM="${ARM:?}" PART="${PART:?}"
RUN=iqa_arm
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/rhoda_env.sh"
setup_node_scratch
S3P=${S3P:-bchao/foveated_diffusion/results/iclr_abl}
TAG=circular_r0.25_randcenter42
WANT=${WANT:-10000}
RAW="/data/raw/${ARM}"; D="/data/iqa/${ARM}/${TAG}/ours"
mkdir -p "$D"
"$PY" -I "${RHODA_DIR}/s3_sync.py" down "${S3P}/${ARM}" "$RAW" | tail -1
find "$RAW" -path "*/shard_*/${TAG}/ours/*" \( -name "img_*.png" -o -name "metadata_*.csv" \) -exec mv -t "$D" {} +
n=$(ls "$D"/img_*.png | wc -l); m=$(ls "$D"/metadata_*.csv | wc -l)
# CSV rows, not lines: some prompts contain newlines
rows=$("$PY" -c "import glob,sys,pandas as pd; print(sum(pd.read_csv(f)['image'].nunique() for f in glob.glob(sys.argv[1]+'/metadata_*.csv')))" "$D")
echo "iqa ${ARM} ${PART}: pngs ${n}/${WANT}, metadata files ${m}, rows ${rows}  $(date -Is)"
[ "$n" -eq "$WANT" ] && [ "$rows" -eq "$WANT" ] || { echo "incomplete arm, not scoring" >&2; exit 1; }
if [ "$PART" = main ]; then
    mets="niqe musiq clipiqa clipiqa+ topiq_nr laion_aes clipscore image_reward hpsv2.1 fid pfid"
else
    mets=hpsv3
fi
/home/bchao/bulk/code/iqa_suite/iqa.sh "$D" --metrics $mets --fid_stats_name aesthetic_test10k \
    --device cuda:0 --tag "ours_${PART}"
rc=$?
summary="$D/iqa_results/ours_${PART}_summary.json"
[ -f "$summary" ] || rc=1
dst="${RESULTS_ROOT}/${ARM}/${TAG}/ours"; mkdir -p "$dst/iqa_results"
cp "$D"/metadata_*.csv "$dst"/
cp "$D"/iqa_results/ours_${PART}_* "$dst/iqa_results/" 2>/dev/null
"$PY" -I "${RHODA_DIR}/s3_sync.py" up "$D/iqa_results" "${S3P}/${ARM}/scored/iqa_results" | tail -1
if [ "$rc" -eq 0 ]; then
    mkdir -p /data/marker && date -Is > "/data/marker/iqa_${PART}_DONE"
    "$PY" -I "${RHODA_DIR}/s3_sync.py" up /data/marker "${S3P}/${ARM}" | tail -1
fi
echo "exit ${rc} at $(date -Is)"
exit $rc
