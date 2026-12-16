"""Upload a local folder tree to s3://$S3_BUCKET/<prefix>/, or download it back.

    python -I s3_sync.py up   <local_dir> <prefix>     # skips objects already there at the same size
    python -I s3_sync.py down <prefix> <local_dir>
Prefixes must start with bchao/ (our part of the shared bucket).
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor

import boto3

mode, a, b = sys.argv[1:4]
bucket = os.environ.get("S3_BUCKET", "ext-research")
prefix = (b if mode == "up" else a).rstrip("/")
assert prefix.startswith("bchao/"), f"refusing to touch {prefix}: only bchao/ is ours"
s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
have = {}
for pg in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "/"):
    for o in pg.get("Contents", []):
        have[o["Key"]] = o["Size"]

if mode == "up":
    files = [os.path.join(r, f) for r, _, fs in os.walk(a) for f in fs]
    todo = [(p, f"{prefix}/{os.path.relpath(p, a)}") for p in files]
    todo = [(p, k) for p, k in todo if have.get(k) != os.path.getsize(p)]
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(lambda t: s3.upload_file(t[0], bucket, t[1]), todo))
    print(f"[s3] up {len(todo)} of {len(files)} files -> s3://{bucket}/{prefix}/")
else:
    def get(k):
        p = os.path.join(b, os.path.relpath(k, prefix))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        s3.download_file(bucket, k, p)
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(get, have))
    print(f"[s3] down {len(have)} files from s3://{bucket}/{prefix}/ -> {b}")
