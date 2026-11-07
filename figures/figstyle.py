"""Shared matplotlib style and paths for the paper figures (PDF, vector)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
# result files (results*.jsonl, interp_<dataset>.json, figures/<dataset>/ from run_interp.py)
RESULTS = os.environ.get("FV_RESULTS", os.path.join(_HERE, "..", "results"))
# where the PDFs are written
FIGDIR = os.environ.get("FV_FIGDIR", os.path.join(_HERE, "out"))
os.makedirs(FIGDIR, exist_ok=True)

# colour-blind-safe (tab10) roles
C_FV = "#1f77b4"      # blue  : Fisher vector
C_GAP = "#ff7f0e"     # orange: GAP / native head
C_THIRD = "#2ca02c"   # green : third variant
C_GREY = "#7f7f7f"

ONE_COL = 3.4
TWO_COL = 7.0


def setup():
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,   # TrueType, editable text
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def load_jsonl(name):
    path = os.path.join(RESULTS, name)
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save(fig, name):
    out = os.path.join(FIGDIR, name)
    fig.savefig(out, format="pdf")
    size = os.path.getsize(out)
    w, h = fig.get_size_inches()
    print(f"[saved] {out}  ({size} bytes, figsize {w:.2f} x {h:.2f} in)")
    return out
