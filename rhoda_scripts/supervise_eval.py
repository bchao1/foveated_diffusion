"""Run all Table 1 evals + IQA scores overnight on our dedicated GPUs and any idle preemptible ones.

Per arm (once its training job has Succeeded): NSHARDS eval shards (eval_shard_job.sh, one shard
per GPU), then two IQA jobs (iqa_arm_job.sh: main metrics, hpsv3). A shard or score is done when
its marker object is in S3, so an evicted or failed job is just resubmitted and resumes from S3.
Which shards a live job covers is read from its command line, so this script can be restarted.

GPU policy (Brian, 2026-11-07: "use the dedicated and empty preemptible GPUs overnight"):
  - While any training job is unfinished, every eval job is preemptible (1 GPU each), so no eval
    ever delays a training run.
  - After all trainings: free dedicated GPUs (8 minus our live non-preemptible GPUs) get one packed
    job of up to 8 shards of one arm (one job slot); pending (never started) preemptible jobs are
    deleted first so their shards can move there. The remaining shards run as 1-GPU preemptible jobs.
  - The parent queue ext-research has a hard 32-GPU limit, and our own preemptible jobs count toward
    it. The scheduler does not evict them for our non-preemptible jobs (seen 2026-11-07: fovabl-rope-lr
    pending 48 min, "OverLimit"). So when one of our non-preemptible jobs is pending for > 3 min and
    the parent is too full for it, this script deletes our newest preemptible eval jobs until it fits
    (they resume from S3), and submits no preemptible job while it waits.
  - Finished jobs are deleted: the namespace allows 50 PyTorchJobs in total, finished ones included.

    nohup /home/bchao/miniforge3/envs/imp_tome/bin/python -I rhoda_scripts/supervise_eval.py \
        >> /home/bchao/bulk/foveated_diffusion/logs/supervise_eval.log 2>&1 &
"""
import json, os, re, subprocess, sys, time
from datetime import datetime

import boto3
from botocore.exceptions import ClientError

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBMIT = os.path.join(REPO, "rhoda_scripts", "submit.sh")
S3P = "bchao/foveated_diffusion/results/iclr_abl"
BUCKET = os.environ.get("S3_BUCKET", "ext-research")
NSHARDS = 16
DEDICATED = 8
JOB_CAP = 46                   # namespace limit is 50 PyTorchJobs; leave room for the chain and others
MAX_PREEMPT_INFLIGHT = 12      # pending + running 1-GPU preemptible eval jobs
QUEUE = "ext-research-bchao"
PARENT, PARENT_LIMIT, PENDING_GRACE = "ext-research", 32, 180
# eval arm, short name (job names), training job that must have Succeeded first
ARMS = [("abl_rope_standard", "rs", "fovabl-rope-standard"),
        ("abl_res_embed", "re", "fovabl-res-embed"),
        ("ref_rank32fov_10k", "rf", "fovabl-ref-fov"),
        ("abl_rope_lr", "rl", "fovabl-rope-lr")]
SHORT = {a: s for a, s, _ in ARMS}
TRAIN_JOBS = [t for _, _, t in ARMS]
IQA_RES = dict(GPUS="1", CPUS="16", MEM="128", RAMDISK="28", WORKER="iqa_arm_job.sh")

s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
counter = [int(time.time()) % 100000]


def log(msg):
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {msg}", flush=True)


def exists(key):
    try:
        s3.head_object(Bucket=BUCKET, Key=key)
        return True
    except ClientError:
        return False


def jobs():
    out = subprocess.run(["kubectl", "get", "pytorchjobs", "-o", "json"], capture_output=True, text=True, check=True)
    res = {}
    for j in json.loads(out.stdout)["items"]:
        conds = j.get("status", {}).get("conditions") or [{}]
        lab = j["metadata"].get("labels", {})
        specs = list(j["spec"]["pytorchReplicaSpecs"].values())
        cmd = " ".join(specs[0]["template"]["spec"]["containers"][0].get("command", []))
        gpus = sum(int(s.get("replicas", 1)) * int(s["template"]["spec"]["containers"][0]["resources"]
                   .get("limits", {}).get("nvidia.com/gpu", 0)) for s in specs)
        m_arm = re.findall(r"\bARM=(\S+)", cmd)
        m_sh = re.search(r"\bSHARDS=([\d,]+)", cmd)
        res[j["metadata"]["name"]] = dict(
            state=conds[-1].get("type"), created=j["metadata"]["creationTimestamp"], queue=lab.get("kai.scheduler/queue"),
            pre=lab.get("kai.scheduler/preemptibility"), gpus=gpus,
            arm=m_arm[-1] if m_arm else None, shards=[int(x) for x in m_sh.group(1).split(",")] if m_sh else [])
    return res


def parent_gpus():
    out = subprocess.run(["kubectl", "get", "queue", PARENT, "-o", "jsonpath={.status.allocated.nvidia\\.com/gpu}"],
                         capture_output=True, text=True)
    return int(out.stdout.strip() or 0)


def age_s(ts):
    return time.time() - datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def delete(name):
    subprocess.run(["kubectl", "delete", "pytorchjob", name, "--wait=false"], capture_output=True)


def submit(name, run, env, res, dedicated):
    e = dict(os.environ, **res, PREEMPT="0" if dedicated else "1")
    r = subprocess.run([SUBMIT, name, run] + [f"{k}={v}" for k, v in env.items()], env=e, capture_output=True, text=True)
    log(f"submit {name} ({'dedicated' if dedicated else 'preemptible'}) {env}: {(r.stdout + r.stderr).strip()}")
    return r.returncode == 0


def shard_res(n):
    return dict(GPUS=str(n), CPUS=str(8 * n), MEM=str(96 * n), RAMDISK=str(16 * n), WORKER="eval_shard_job_v2.sh")


def submit_shards(arm, shards, dedicated):
    counter[0] += 1
    name = f"fovev-{SHORT[arm]}-{'d' if dedicated else 'p'}{counter[0]}"
    env = dict(ARM=arm, SHARDS=",".join(map(str, shards)), NSHARDS=str(NSHARDS))
    return submit(name, arm, env, shard_res(len(shards)), dedicated)


def main():
    log(f"start: arms {[a for a, _, _ in ARMS]}, {NSHARDS} shards each")
    while True:
        try:
            js = jobs()
        except Exception as e:  # noqa: BLE001  (transient API error: try again next round)
            log(f"kubectl failed: {e}"); time.sleep(60); continue
        trainings_done = all(js.get(t, {}).get("state") == "Succeeded" for t in TRAIN_JOBS)
        ready = [a for a, _, t in ARMS if js.get(t, {}).get("state") == "Succeeded"]
        done = {a: {i for i in range(NSHARDS) if exists(f"{S3P}/{a}/shard_{i}/DONE")} for a in ready}
        iqa_done = {(a, p): exists(f"{S3P}/{a}/iqa_{p}_DONE") for a in ready for p in ("main", "hpsv3")}

        # 1. finished or failed eval jobs: delete (frees the job slot; failed shards get resubmitted)
        for n, j in list(js.items()):
            if not n.startswith("fovev-"):
                continue
            if j["state"] in ("Succeeded", "Failed"):
                if j["state"] == "Failed":
                    log(f"{n} Failed (shards {j['shards']}); will resubmit what is not DONE")
                delete(n); js.pop(n)
        live = {n: j for n, j in js.items() if j["state"] not in ("Succeeded", "Failed")}
        nonpre = sum(j["gpus"] for j in live.values() if j["queue"] == QUEUE and j["pre"] == "non-preemptible")
        free_ded = DEDICATED - nonpre if trainings_done else 0

        # 1b. our non-preemptible job blocked by the parent limit: delete our newest preemptible evals
        blocked = [n for n, j in live.items() if j["queue"] == QUEUE and j["pre"] == "non-preemptible"
                   and j["state"] == "Created" and age_s(j["created"]) > PENDING_GRACE]
        if blocked:
            need = sum(live[n]["gpus"] for n in blocked)
            try:
                over = parent_gpus() + need - PARENT_LIMIT
            except Exception:  # noqa: BLE001
                over = 0
            victims = sorted((j["created"], n) for n, j in live.items()
                             if n.startswith("fovev-") and j["pre"] == "preemptible")
            pend = [v for v in victims if live[v[1]]["state"] == "Created"]
            run = [v for v in victims if live[v[1]]["state"] != "Created"][::-1]   # newest first
            freed = 0
            for _, n in pend + run:
                if freed >= over and live[n]["state"] != "Created":
                    break
                log(f"{blocked} pending at parent limit (need {need}, over {over}): delete preemptible {n} "
                    f"{live[n]['arm']} {live[n]['shards']} ({live[n]['state']})")
                if live[n]["state"] != "Created":
                    freed += live[n]["gpus"]
                delete(n); live.pop(n); js.pop(n, None)
        # 2. after training: pending preemptible eval jobs give their shards to the dedicated GPUs
        if free_ded > 0:
            for n, j in list(live.items()):
                if n.startswith("fovev-") and j["pre"] == "preemptible" and j["state"] == "Created" and j["shards"]:
                    log(f"move pending {n} {j['arm']} {j['shards']} to dedicated GPUs")
                    delete(n); live.pop(n); js.pop(n, None)

        covered = {a: set() for a in ready}
        for j in live.values():
            if j["arm"] in covered:
                covered[j["arm"]].update(j["shards"])
        todo = [(a, sorted(set(range(NSHARDS)) - done[a] - covered[a])) for a in ready]

        # 3. dedicated: one packed job per arm, up to free_ded shards
        for a, shards in todo:
            if free_ded <= 0 or not shards or len(js) >= JOB_CAP:
                continue
            take = shards[:free_ded]
            if submit_shards(a, take, True):
                free_ded -= len(take); covered[a].update(take); js[f"_ded{a}"] = {}
        # 4. preemptible: 1-GPU jobs for the rest
        n_pre = sum(1 for n, j in live.items() if n.startswith("fovev-") and j["pre"] == "preemptible")
        if blocked:
            n_pre = MAX_PREEMPT_INFLIGHT     # submit no preemptible job while ours waits
        for a, _ in todo:
            for s in sorted(set(range(NSHARDS)) - done[a] - covered[a]):
                if n_pre >= MAX_PREEMPT_INFLIGHT or len(js) >= JOB_CAP:
                    break
                if submit_shards(a, [s], False):
                    n_pre += 1; covered[a].add(s); js[f"_pre{a}{s}"] = {}
        # 5. IQA once an arm's shards are all DONE
        for a in ready:
            if len(done[a]) < NSHARDS:
                continue
            for p in ("main", "hpsv3"):
                name = f"fovev-{SHORT[a]}-iqa-{p}"
                if iqa_done[(a, p)] or name in live or len(js) >= JOB_CAP:
                    continue
                ded = free_ded >= 1
                if submit(name, a, dict(ARM=a, PART=p), IQA_RES, ded):
                    js[name] = {}; free_ded -= 1 if ded else 0

        n_done = sum(len(v) for v in done.values())
        log(f"status: trainings_done={trainings_done} ready={ready} shards_done={n_done}/{NSHARDS * len(ARMS)} "
            f"iqa_done={sum(iqa_done.values())}/{2 * len(ARMS)} live_eval_jobs={sum(1 for n in live if n.startswith('fovev-'))} "
            f"nonpre_gpus={nonpre} jobs_in_ns={len([n for n in js if not n.startswith('_')])}")
        if trainings_done and len(iqa_done) == 2 * len(ARMS) and all(iqa_done.values()):
            log("all arms scored; exiting"); return
        time.sleep(90)


if __name__ == "__main__":
    sys.exit(main())
