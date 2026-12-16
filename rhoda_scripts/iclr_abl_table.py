"""Results table for the ICLR 2027 architecture ablations (Table 1 setting, 10k images per arm).

Reads results/iclr_abl/<arm>/circular_r0.25_randcenter42/ours/iqa_results/ours_{main,hpsv3}_summary.json
and prints a Markdown table: rows = arms (reference first), best value per column in bold.
A cell is "pending" if its summary is missing, and gets a "*" if it scored fewer than 10000 images.

    python -I iclr_abl_table.py [--csv out.csv] [--rs_dir scored_9999_images]
"""
import argparse, json, os

RES = "/home/bchao/bulk/foveated_diffusion/results/iclr_abl"
TAG = "circular_r0.25_randcenter42/ours/iqa_results"
ARMS = [("ref_rank32fov_10k", "Reference (phase-aligned RoPE)"),
        ("abl_rope_standard", "Standard RoPE, HR grid (~PI-HR)"),
        ("abl_rope_lr", "LR-grid RoPE (PI-LR)"),
        ("abl_res_embed", "+ resolution embedding")]
# key, header, summary part, lower is better, decimals
COLS = [("fid", "FID ↓", "main", True, 2), ("pfid", "pFID ↓", "main", True, 2),
        ("musiq", "MUSIQ ↑", "main", False, 2), ("clipiqa", "CLIP-IQA ↑", "main", False, 4),
        ("image_reward", "ImageReward ↑", "main", False, 4), ("hpsv2.1", "HPSv2.1 ↑", "main", False, 4),
        ("hpsv3", "HPSv3 ↑", "hpsv3", False, 3), ("clipiqa+", "CLIP-IQA+ ↑", "main", False, 4),
        ("topiq_nr", "TOPIQ-NR ↑", "main", False, 4), ("laion_aes", "LAION-Aes ↑", "main", False, 3),
        ("clipscore", "CLIPScore ↑", "main", False, 4), ("niqe", "NIQE ↓", "main", True, 3)]


ap = argparse.ArgumentParser(); ap.add_argument("--csv")
ap.add_argument("--rs_dir", default="", help="fallback subfolder for abl_rope_standard (e.g. scored_9999_images)")
a = ap.parse_args()


def load(arm, part):
    p = f"{RES}/{arm}/{TAG}/ours_{part}_summary.json"
    if not os.path.exists(p) and arm == "abl_rope_standard" and a.rs_dir:
        p = f"{RES}/{arm}/{TAG}/{a.rs_dir}/ours_{part}_summary.json"
    return json.load(open(p)) if os.path.exists(p) else None
val, n = {}, {}
for arm, _ in ARMS:
    for part in ("main", "hpsv3"):
        s = load(arm, part)
        if s is None:
            continue
        for k, m in s["metrics"].items():
            val[(arm, k)] = m.get("value", m.get("mean"))
            n[(arm, k)] = s["num_images"]
rows = ["| Arm | " + " | ".join(c[1] for c in COLS) + " |", "|---|" + "---:|" * len(COLS)]
for arm, label in ARMS:
    cells = []
    for k, _, _, low, dec in COLS:
        v = val.get((arm, k))
        if v is None:
            cells.append("pending"); continue
        have = [val[(x, k)] for x, _ in ARMS if (x, k) in val]
        best = (min if low else max)(have)
        t = f"{v:.{dec}f}" + ("*" if n[(arm, k)] < 10000 else "")
        cells.append(f"**{t}**" if round(v, dec) == round(best, dec) and len(have) > 1 else t)
    rows.append(f"| {label} | " + " | ".join(cells) + " |")
print("\n".join(rows))
print("\nimages scored:", {arm: sorted({n[(arm, k)] for k, *_ in COLS if (arm, k) in n}) for arm, _ in ARMS})
if a.csv:
    import csv
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["arm"] + [c[0] for c in COLS] + ["num_images"])
        for arm, _ in ARMS:
            w.writerow([arm] + [val.get((arm, c[0]), "") for c in COLS] + [n.get((arm, "fid"), "")])
