#!/bin/bash
# =====================================================================================
# Submit one ablation arm as a Rhoda PyTorchJob on our dedicated queue (ext-research-bchao).
#   rhoda_scripts/submit.sh <job-name> <RUN> [ENV=VAL ...]
#   rhoda_scripts/submit.sh fovabl-smoke-rope abl_rope_standard SMOKE=1
#   rhoda_scripts/submit.sh fovabl-rope-standard abl_rope_standard
#   WORKER=eval_job.sh rhoda_scripts/submit.sh fovabl-eval-rope abl_rope_standard
# One whole 8-GPU node. The dataset (368 GB) is staged into a RAM disk at /data, so the
# memory request includes it. DRY=1 prints the YAML. PREEMPT=1 makes it preemptible
# (training has no optimizer-state resume, so an eviction restarts the arm from step 0).
# Logs: kubectl logs -f <job-name>-worker-0
# =====================================================================================
set -euo pipefail
NAME=${1:?job name}; RUN=${2:?RUN}; shift 2
DIR="$(cd "$(dirname "$0")" && pwd)"
N=${GPUS:-8}; CPUS=${CPUS:-128}; MEM=${MEM:-1100}; RAMDISK=${RAMDISK:-420}
PRE=$([ "${PREEMPT:-0}" = 1 ] && echo preemptible || echo non-preemptible)
WORKER=${WORKER:-train_job.sh}            # eval_job.sh for an eval (RUN is then the ARM)
ENVS="RUN=$RUN ARM=$RUN JOB_NAME=$NAME $*"
CMD="mkdir -p /home/bchao/bulk/foveated_diffusion/logs && env $ENVS bash $DIR/$WORKER 2>&1 | tee /home/bchao/bulk/foveated_diffusion/logs/$NAME.log; exit \${PIPESTATUS[0]}"
Y=$(cat <<YAML
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: $NAME
  namespace: ext-research
  labels: {kai.scheduler/queue: ext-research-bchao, kai.scheduler/preemptibility: $PRE}
spec:
  runPolicy: {cleanPodPolicy: None, backoffLimit: 1, ttlSecondsAfterFinished: 604800}
  pytorchReplicaSpecs:
    Worker:
      replicas: 1
      restartPolicy: Never
      template:
        metadata:
          labels: {kai.scheduler/queue: ext-research-bchao, kai.scheduler/preemptibility: $PRE}
        spec:
          schedulerName: kai-scheduler
          serviceAccountName: ext-research
          automountServiceAccountToken: false
          imagePullSecrets: [{name: ghcr}]
          securityContext: {seccompProfile: {type: RuntimeDefault}}
          containers:
            - name: pytorch
              image: ghcr.io/rhoda-ai/rhoda-external:v0.2
              command: ["bash", "-lc", $(printf '%s' "$CMD" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')]
              envFrom: [{secretRef: {name: ext-research-s3}}]
              resources:
                requests: {cpu: "$CPUS", memory: ${MEM}Gi}
                limits: {nvidia.com/gpu: "$N", cpu: "$CPUS", memory: ${MEM}Gi}
              securityContext: {allowPrivilegeEscalation: false, capabilities: {drop: ["ALL"]}}
              volumeMounts:
                - {name: workspace, mountPath: /home}
                - {name: shm, mountPath: /dev/shm}
                - {name: data, mountPath: /data}
          volumes:
            - {name: workspace, persistentVolumeClaim: {claimName: ext-research-workspace}}
            - {name: shm, emptyDir: {medium: Memory, sizeLimit: 64Gi}}
            - {name: data, emptyDir: {medium: Memory, sizeLimit: ${RAMDISK}Gi}}
YAML
)
if [ -n "${DRY:-}" ]; then echo "$Y"; else echo "$Y" | kubectl apply -f -; fi
