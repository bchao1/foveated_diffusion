"""LaTeX table (standalone) of the ICLR ablation scores: best bold, second best underlined.

Reads results/iclr_abl/table.csv (written by iclr_abl_table.py --csv) and writes <dir>/main.tex.
Compile: /home/bchao/bulk/tools/texfast <dir> main.tex, then png: python -I iclr_abl_latex.py <dir> --png

    python -I iclr_abl_latex.py <dir>
"""
import csv, os, sys

out = sys.argv[1]
if "--png" in sys.argv:   # render the compiled pdf, cropped to the table, at 300 dpi
    import fitz
    page = fitz.open(os.path.join(out, "main.pdf"))[0]
    box = fitz.Rect()
    for b in page.get_text("dict")["blocks"]:
        box |= fitz.Rect(b["bbox"])
    for d in page.get_drawings():
        box |= d["rect"]
    pix = page.get_pixmap(dpi=300, clip=box + (-8, -8, 8, 8))
    pix.save(os.path.join(out, "table.png")); print(os.path.join(out, "table.png"), pix.width, pix.height); sys.exit()
rows = {r["arm"]: r for r in csv.DictReader(open("/home/bchao/bulk/foveated_diffusion/results/iclr_abl/table.csv"))}
ARMS = [("ref_rank32fov_10k", "Phase-aligned RoPE (ours, reference)"), ("abl_rope_standard", "Standard RoPE, HR grid"),
        ("abl_rope_lr", "Standard RoPE, LR grid"), ("abl_res_embed", "Ours + resolution embedding")]
# key, header, lower is better, decimals
COLS = [("fid", "FID", 1, 2), ("pfid", "pFID", 1, 2), ("musiq", "MUSIQ", 0, 2), ("clipiqa", "CLIP-IQA", 0, 3),
        ("clipiqa+", "CLIP-IQA+", 0, 3), ("topiq_nr", "TOPIQ", 0, 3), ("niqe", "NIQE", 1, 3),
        ("laion_aes", "Aes.", 0, 3), ("clipscore", "CLIPScore", 0, 3), ("image_reward", "ImgRwd", 0, 3),
        ("hpsv2.1", "HPSv2.1", 0, 4), ("hpsv3", "HPSv3", 0, 2)]
cells = {a: [] for a, _ in ARMS}
for k, _, low, dec in COLS:
    vals = {a: round(float(rows[a][k]), dec) for a, _ in ARMS}
    order = sorted(set(vals.values()), reverse=not low)
    for a, _ in ARMS:
        t = f"{vals[a]:.{dec}f}"
        if vals[a] == order[0]:
            t = rf"\textbf{{{t}}}"
        elif len(order) > 1 and vals[a] == order[1]:
            t = rf"\underline{{{t}}}"
        cells[a].append(t)
arrow = lambda low: r"$\downarrow$" if low else r"$\uparrow$"
hdr = " & ".join(f"{h}{arrow(low)}" for _, h, low, _ in COLS)
body = "\n".join(f"{lab} & " + " & ".join(cells[a]) + r" \\" + (r" \midrule" if a == ARMS[0][0] else "")
                 for a, lab in ARMS)
tex = rf"""\documentclass{{article}}
\usepackage[paperwidth=40cm,paperheight=10cm,margin=1cm]{{geometry}}
\pagestyle{{empty}}
\usepackage{{booktabs}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\begin{{document}}
\begin{{tabular}}{{l{'c' * len(COLS)}}}
\toprule
Method & {hdr} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{document}}
"""
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "main.tex"), "w").write(tex)
print(os.path.join(out, "main.tex"))
