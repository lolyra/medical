"""Figure 6: fig_failures.pdf -- 2x2 grid of the existing failures_<dataset>.png panels (embedded raster,
title strip cropped), and fig_confusion.pdf -- 2x2 grid of row-normalised FV confusion matrices."""
import csv
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mimg

import figstyle as fs

fs.setup()
DATASETS = ["breastmnist", "covidct", "isic2018", "pneumoniamnist"]
DNAME = {"breastmnist": "BreastMNIST", "covidct": "COVID-CT", "isic2018": "ISIC 2018",
         "pneumoniamnist": "PneumoniaMNIST"}
PANEL = ["(a)", "(b)", "(c)", "(d)"]

# ---------------- fig_failures: 2x2 panels, 4 cases x 4 maps each, labels as vector text
# The failures_<dataset>.png files (run_interp.py, 200 dpi) hold 8 case rows x 4 tiles; the tile frames
# sit at fixed pixel positions (identical in the four files). We crop the tiles at native resolution and
# redraw the column headers and the per-case labels (from interp_<dataset>.json) as text.
import json
from PIL import Image
TILE_X0 = [100, 475, 849, 1224]
TILE_Y0 = [133, 537, 942, 1347]      # first four of the eight case rows
TILE = 346
TILE_PX = 200                        # embedded size per tile (the PNG tiles are 346 px; sources are 28-224 px)
COLS = ["image", "Grad-CAM GAP", "Grad-CAM FV", "FV token\ncontribution"]
NAMES = {"isic2018": ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"],
         "covidct": ["COVID", "NonCOVID"],
         "breastmnist": ["malignant", "normal/benign"],
         "pneumoniamnist": ["normal", "pneumonia"]}

tile_in, gap_in, label_in, header_in, title_in = 0.74, 0.03, 0.12, 0.20, 0.16
panel_w = 4 * tile_in + 3 * gap_in
row_h = tile_in + label_in + gap_in
panel_h = title_in + header_in + 4 * row_h
col_gap, row_gap = 0.30, 0.10
FIG_W = 2 * panel_w + col_gap
FIG_H = 2 * panel_h + row_gap
fig = plt.figure(figsize=(FIG_W, FIG_H))

def ax_at(x_in, y_in_top, w_in, h_in):
    """axes from inch coordinates measured from the top-left corner of the figure"""
    return fig.add_axes([x_in / FIG_W, 1 - (y_in_top + h_in) / FIG_H, w_in / FIG_W, h_in / FIG_H])

for k, (d, p) in enumerate(zip(DATASETS, PANEL)):
    png = mimg.imread(os.path.join(fs.RESULTS, "figures", d, f"failures_{d}.png"))[..., :3]
    with open(os.path.join(fs.RESULTS, f"interp_{d}.json")) as fh:
        examples = json.load(fh)["examples"][:4]
    names = NAMES[d]
    px = (k % 2) * (panel_w + col_gap)
    py = (k // 2) * (panel_h + row_gap)
    fig.text(px / FIG_W, 1 - (py + 0.02) / FIG_H, f"{p} {DNAME[d]}", fontsize=8, ha="left", va="top")
    y = py + title_in
    for c, name in enumerate(COLS):
        fig.text((px + c * (tile_in + gap_in) + tile_in / 2) / FIG_W, 1 - (y + header_in - 0.02) / FIG_H,
                 name, fontsize=6.5, ha="center", va="bottom")
    y += header_in
    for r, (y0, e) in enumerate(zip(TILE_Y0, examples)):
        for c, x0 in enumerate(TILE_X0):
            ax = ax_at(px + c * (tile_in + gap_in), y, tile_in, tile_in)
            tile = Image.fromarray((png[y0:y0 + TILE, x0:x0 + TILE] * 255).astype(np.uint8))
            ax.imshow(np.asarray(tile.resize((TILE_PX, TILE_PX), Image.LANCZOS)), interpolation="none")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(0.4)
        label = (f"true {names[e['true']]};  FV {names[e['pred_fv']]} ({e['prob_fv']:.2f});  "
                 f"GAP {names[e['pred_gap']]} ({e['prob_gap']:.2f})")
        fig.text(px / FIG_W, 1 - (y + tile_in + 0.02) / FIG_H, label, fontsize=6.5, ha="left", va="top")
        y += row_h
out = os.path.join(fs.FIGDIR, "fig_failures.pdf")
fig.savefig(out, format="pdf", dpi=260, bbox_inches="tight", pad_inches=0.02)
print(f"[saved] {out}  ({os.path.getsize(out)} bytes, figsize {FIG_W:.2f} x {FIG_H:.2f} in)")
plt.close(fig)

# ---------------- fig_confusion: 2x2 row-normalised confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(fs.TWO_COL, 6.2))
print("\n== Key numbers: fig_confusion (FV, row-normalised recall) ==")
for ax, d, p in zip(axes.ravel(), DATASETS, PANEL):
    path = os.path.join(fs.RESULTS, "figures", d, f"confusion_{d}_fv.csv")
    try:
        with open(path) as fh:
            rd = list(csv.reader(fh))
        classes = rd[0][1:]
        M = np.array([[float(v) for v in row[1:]] for row in rd[1:]], dtype=float)
        assert M.shape == (len(classes), len(classes)), f"shape {M.shape} vs {len(classes)} classes"
        if len(classes) > 7:
            raise ValueError(f"{len(classes)} classes > 7")
    except Exception as exc:   # noqa: BLE001
        print(f"SKIPPED {d}: {exc}")
        ax.axis("off")
        ax.text(0.5, 0.5, f"{DNAME[d]}: skipped", ha="center", va="center", transform=ax.transAxes)
        continue
    rowsum = M.sum(axis=1, keepdims=True)
    N = M / np.where(rowsum == 0, 1, rowsum)
    ax.imshow(N, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    k = len(classes)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{N[i, j]:.2f}", ha="center", va="center",
                    fontsize=7 if k <= 3 else 5.5, color="white" if N[i, j] > 0.5 else "black")
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels([str(i) for i in range(k)]); ax.set_yticklabels([str(i) for i in range(k)])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.spines[["top", "right"]].set_visible(True)
    ax.set_title(f"{p} {DNAME[d]}", fontsize=8, loc="left", pad=3)
    acc = np.trace(M) / M.sum()
    print(f"{d}: classes {dict(enumerate(classes))}; n_test={int(M.sum())}; acc={acc:.3f}; "
          f"per-class recall={[round(v, 3) for v in np.diag(N)]}")
fig.tight_layout(h_pad=1.5, w_pad=1.5)
fs.save(fig, "fig_confusion.pdf")
