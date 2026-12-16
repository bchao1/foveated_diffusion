"""Fovea crops (1:1 pixels) of the trained Table 1 arms, from the 10k eval images in S3.

Rows: images (same prompt, seed and mask center in every arm). Columns: arms.
The red circle is the r=0.25 mask (radius = 0.25 x half-diagonal = 181 px at 1024).

    python -I trained_fovea_crops.py <out.png> [--images 0,1,2,3,4,5] [--crop 448]
"""
import argparse, csv, io, math, os

import boto3
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--images", default="0,1,2,3,4,5")
ap.add_argument("--crop", type=int, default=448)
a = ap.parse_args()
S3P, TAG, NSH = "bchao/foveated_diffusion/results/iclr_abl", "circular_r0.25_randcenter42/ours", 16
RES = "/home/bchao/bulk/foveated_diffusion/results/iclr_abl"
ARMS = [("ref_rank32fov_10k", "reference (phase-aligned RoPE)"), ("abl_rope_standard", "standard RoPE (HR grid)"),
        ("abl_rope_lr", "LR-grid RoPE"), ("abl_res_embed", "+ resolution embedding")]
s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
meta = {}
for r in csv.DictReader(open(f"{RES}/ref_rank32fov_10k/{TAG}/metadata_00000.csv")):
    meta[r["image"]] = r
for s in range(NSH):
    p = f"{RES}/ref_rank32fov_10k/{TAG}/metadata_{s:05d}.csv"
    for r in csv.DictReader(open(p)):
        meta[r["image"]] = r
idx = [int(x) for x in a.images.split(",")]
C, H, pad = a.crop, 22, 6
font = ImageFont.load_default()
canvas = Image.new("RGB", (len(ARMS) * (C + pad) + pad, H + len(idx) * (C + pad) + pad), "white")
d = ImageDraw.Draw(canvas)
for j, (_, t) in enumerate(ARMS):
    d.text((pad + j * (C + pad) + 4, 6), f"{t} (fovea crop, 1:1 pixels)", fill="black", font=font)
for i, k in enumerate(idx):
    name = f"img_{k:010d}.png"
    m = meta[name]
    for j, (arm, _) in enumerate(ARMS):
        key = f"{S3P}/{arm}/shard_{k % NSH}/{TAG}/{name}"
        im = Image.open(io.BytesIO(s3.get_object(Bucket="ext-research", Key=key)["Body"].read())).convert("RGB")
        W, Hh = im.size
        cx, cy = (float(m["center_x"]) + 0.5) * W, (float(m["center_y"]) + 0.5) * Hh
        x0 = int(min(max(cx - C / 2, 0), W - C)); y0 = int(min(max(cy - C / 2, 0), Hh - C))
        crop = im.crop((x0, y0, x0 + C, y0 + C))
        rad = 0.25 * math.hypot(W, Hh) / 2
        ImageDraw.Draw(crop).ellipse((cx - x0 - rad, cy - y0 - rad, cx - x0 + rad, cy - y0 + rad), outline=(220, 0, 0), width=2)
        canvas.paste(crop, (pad + j * (C + pad), H + i * (C + pad)))
    print(name, m["prompt"][:80])
canvas.save(a.out)
print(a.out, canvas.size)
