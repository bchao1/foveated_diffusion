"""Contact sheet of the 4 trained Table 1 arms: full images, same prompt, seed and mask center per row.

Rows: N images drawn at random (seed 0) from the 10k test prompts. Columns: arms.
The red circle is the r=0.25 high-res mask (radius 0.25 x half-diagonal). The prompt is printed above each row.

    python -I iclr_abl_contact_sheet.py <out.png> [--n 10] [--seed 0] [--size 420]
"""
import argparse, csv, io, math, os, textwrap

import boto3
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--n", type=int, default=10)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--size", type=int, default=420)
a = ap.parse_args()
S3P, TAG, NSH = "bchao/foveated_diffusion/results/iclr_abl", "circular_r0.25_randcenter42/ours", 16
RES = "/home/bchao/bulk/foveated_diffusion/results/iclr_abl"
ARMS = [("ref_rank32fov_10k", "Reference (phase-aligned RoPE)"), ("abl_rope_standard", "Standard RoPE (HR grid)"),
        ("abl_rope_lr", "LR-grid RoPE"), ("abl_res_embed", "+ resolution embedding")]
s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
meta = {}
for s in range(NSH):
    for r in csv.DictReader(open(f"{RES}/ref_rank32fov_10k/{TAG}/metadata_{s:05d}.csv")):
        meta[r["image"]] = r
idx = sorted(np.random.default_rng(a.seed).choice(len(meta), a.n, replace=False).tolist())
S, pad, head, ptxt = a.size, 8, 30, 34
import matplotlib
TTF = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/DejaVuSans.ttf")
try:
    font = ImageFont.truetype(TTF, 22); small = ImageFont.truetype(TTF, 15)
except OSError:
    font = small = ImageFont.load_default()
W = len(ARMS) * (S + pad) + pad
canvas = Image.new("RGB", (W, head + len(idx) * (ptxt + S + pad) + pad), "white")
d = ImageDraw.Draw(canvas)
for j, (_, t) in enumerate(ARMS):
    d.text((pad + j * (S + pad) + 4, 8), t, fill="black", font=font)
for i, k in enumerate(idx):
    name = f"img_{k:010d}.png"; m = meta[name]
    y = head + i * (ptxt + S + pad)
    line = textwrap.shorten(f"#{k}: {m['prompt']}", width=int(W / 8.6), placeholder=" ...")
    d.text((pad + 4, y + 10), line, fill=(60, 60, 60), font=small)
    for j, (arm, _) in enumerate(ARMS):
        key = f"{S3P}/{arm}/shard_{k % NSH}/{TAG}/{name}"
        im = Image.open(io.BytesIO(s3.get_object(Bucket="ext-research", Key=key)["Body"].read())).convert("RGB")
        w, h = im.size
        cx, cy = (float(m["center_x"]) + 0.5) * S, (float(m["center_y"]) + 0.5) * S
        rad = 0.25 * math.hypot(w, h) / 2 * S / w
        t = im.resize((S, S), Image.LANCZOS)
        ImageDraw.Draw(t).ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(220, 0, 0), width=2)
        canvas.paste(t, (pad + j * (S + pad), y + ptxt))
    print(name, m["prompt"][:90])
canvas.save(a.out)
print(a.out, canvas.size)
