"""Paired per-image differences vs the reference arm, with 95% bootstrap CIs (same prompt, seed, center).

    python -I iclr_abl_paired.py [--rs_dir scored_9999_images]
"""
import argparse, os
import numpy as np, pandas as pd

RES = "/home/bchao/bulk/foveated_diffusion/results/iclr_abl"
T = "circular_r0.25_randcenter42/ours/iqa_results"
ap = argparse.ArgumentParser(); ap.add_argument("--rs_dir", default=""); a = ap.parse_args()


def load(arm):
    d = f"{RES}/{arm}/{T}"
    if arm == "abl_rope_standard" and a.rs_dir and not os.path.exists(f"{d}/ours_main_per_image.csv"):
        d = f"{d}/{a.rs_dir}"
    out = []
    for p in ("main", "hpsv3"):
        f = f"{d}/ours_{p}_per_image.csv"
        if os.path.exists(f):
            out.append(pd.read_csv(f).assign(image=lambda x: x.image.map(os.path.basename)).set_index("image"))
    return pd.concat(out, axis=1) if out else None, d


ref, _ = load("ref_rank32fov_10k")
mets = ["musiq", "clipiqa", "image_reward", "hpsv2.1", "hpsv3", "clipiqa+", "topiq_nr", "laion_aes", "clipscore", "niqe"]
rng = np.random.default_rng(0)
for arm in ("abl_rope_standard", "abl_rope_lr", "abl_res_embed"):
    d, src = load(arm)
    if d is None:
        continue
    common = ref.index.intersection(d.index)
    print(f"\n{arm} vs reference: {len(common)} paired images ({src.replace(RES + '/', '')})")
    for m in mets:
        if m not in d or m not in ref:
            continue
        x = (d.loc[common, m] - ref.loc[common, m]).dropna().to_numpy()
        bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        better = (x < 0) if m == "niqe" else (x > 0)
        print(f"  {m:13s} diff {x.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {'(CI excludes 0)' if lo > 0 or hi < 0 else ''}"
              f"  arm better on {better.mean() * 100:.1f}% of images")
