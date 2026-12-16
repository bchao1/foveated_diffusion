"""Stream Aesthetic-Train-V2 tar shards from S3 and extract them into <dest>/images/<shard>/<name>.jpg.

This is the Rhoda version of marlowe_scripts/fetch_aesthetic_marlowe.sh. The tars on
s3://$S3_BUCKET/bchao/datasets/aesthetic-train-v2/images/ have the same sizes as HF revision 3902ab5.
Each tar holds ./<shard>/<name>.jpg, so the layout matches the split CSVs (images/NNNN/<id>.jpg).

    python -I stage_data.py --dest /data/atv2 [--shards 0000,0001] [--workers 32] [--csv a.csv,b.csv]

With --csv, the script checks that every image in those CSVs exists after extraction and exits 1 if not.
"""
import argparse, csv, os, tarfile, time
from concurrent.futures import ProcessPoolExecutor

import boto3

PREFIX = "bchao/datasets/aesthetic-train-v2/images"


def fetch(shard, dest, bucket):
    done = os.path.join(dest, "images", shard, ".done")
    if os.path.exists(done):
        return shard, 0
    c = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
    body = c.get_object(Bucket=bucket, Key=f"{PREFIX}/{shard}.tar")["Body"]
    n = 0
    with tarfile.open(fileobj=body, mode="r|", bufsize=16 << 20) as t:
        for m in t:
            if not m.isfile():
                continue
            name = os.path.normpath(m.name)
            if name.startswith("..") or os.path.isabs(name):
                raise ValueError(f"unsafe tar member {m.name}")
            out = os.path.join(dest, "images", name)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out + ".part", "wb") as f:
                f.write(t.extractfile(m).read())
            os.replace(out + ".part", out)
            n += 1
    os.makedirs(os.path.dirname(done), exist_ok=True)
    open(done, "w").close()
    return shard, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--shards", default="", help="comma list, default all 106 (0000..0105)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--csv", default="", help="comma list of split CSVs to check against")
    a = ap.parse_args()
    bucket = os.environ.get("S3_BUCKET", "ext-research")
    shards = a.shards.split(",") if a.shards else [f"{i:04d}" for i in range(106)]
    t0 = time.time()
    # Processes, not threads: tar parsing of a stream is CPU-bound and one GIL capped 32 threads
    # at ~0.14 GB/s in total (job fovabl-rope-standard, 2026-11-07).
    with ProcessPoolExecutor(a.workers) as ex:
        for shard, n in ex.map(fetch, shards, [a.dest] * len(shards), [bucket] * len(shards)):
            print(f"[stage] {shard}: {n} files, {time.time() - t0:.0f} s", flush=True)
    if a.csv:
        miss = []
        for path in a.csv.split(","):
            for r in csv.DictReader(open(path)):
                if r["image"].split("/")[1] in shards and not os.path.exists(os.path.join(a.dest, r["image"])):
                    miss.append(r["image"])
        print(f"[stage] missing {len(miss)} images listed in {a.csv}: {miss[:5]}", flush=True)
        if miss:
            raise SystemExit(1)
    print(f"[stage] done: {len(shards)} shards in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
