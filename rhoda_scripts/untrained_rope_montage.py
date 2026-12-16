"""Contact sheet for untrained_rope_job.sh.

Rows: prompts. Columns: full-res base | phase-aligned RoPE | standard RoPE (HR grid) | LR-grid RoPE.
Every column is the base model with no trained LoRA, same prompt, seed and foveation mask.
Columns whose images are missing are left out. Prints each mode's mean |image - phase-aligned| (0-255).

    python -I untrained_rope_montage.py <experiments/untrained_rope> [--size 320]
"""
import argparse, csv, glob, os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--size", type=int, default=320)
a = ap.parse_args()
fov = "circular_r0.25_randcenter42/ours"
cols = [("full-res base", f"{a.root}/high_res/high_res"),
        ("phase-aligned RoPE (paper)", f"{a.root}/phase_aligned/{fov}"),
        ("standard RoPE (HR grid, ~PI-HR)", f"{a.root}/standard/{fov}"),
        ("LR-grid RoPE (PI-LR)", f"{a.root}/lr_grid/{fov}")]
cols = [c for c in cols if glob.glob(f"{c[1]}/img_*.png")]
ref = next(c for c in cols if c[0].startswith("phase"))
names = sorted(os.path.basename(p) for p in glob.glob(f"{ref[1]}/img_*.png"))
prompts = {}
for m in glob.glob(f"{ref[1]}/metadata_*.csv"):
    for r in csv.DictReader(open(m)):
        prompts[r["image"]] = r["prompt"]
S, H, pad = a.size, 24, 6
font = ImageFont.load_default()
canvas = Image.new("RGB", (len(cols) * (S + pad) + pad, H + len(names) * (S + pad) + pad), "white")
d = ImageDraw.Draw(canvas)
for j, (t, _) in enumerate(cols):
    d.text((pad + j * (S + pad) + 4, 7), t, fill="black", font=font)
print("image | mean |mode - phase-aligned| (0-255) for:", ", ".join(c[0] for c in cols if c is not ref))
for i, n in enumerate(names):
    ims = {c[0]: Image.open(f"{c[1]}/{n}").convert("RGB") for c in cols}
    r = np.asarray(ims[ref[0]], dtype=np.float32)
    diffs = [np.abs(np.asarray(ims[c[0]], dtype=np.float32) - r).mean() for c in cols if c is not ref]
    print(n, " ".join(f"{x:.1f}" for x in diffs), "|", prompts.get(n, "")[:60])
    for j, c in enumerate(cols):
        canvas.paste(ims[c[0]].resize((S, S), Image.LANCZOS), (pad + j * (S + pad), H + i * (S + pad)))
out = f"{a.root}/side_by_side.png"
canvas.save(out)
print(out)
