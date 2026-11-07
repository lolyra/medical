"""Figure 4: fig_robust.pdf -- results_robust: test AUC under corruptions, one panel per dataset,
three series: GAP native head, FV paper recipe, FV multi-res GMM + multi-res train (E12b, mean over clf_seed)."""
import collections

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.setup()
rows = fs.load_jsonl("results_robust.jsonl")
DATASETS = ["pneumoniamnist", "covidct", "isic2018"]
DNAME = {"pneumoniamnist": "PneumoniaMNIST", "covidct": "COVID-CT", "isic2018": "ISIC 2018"}
CONDS = [("clean", 0.0), ("resolution", 160.0), ("resolution", 320.0), ("blur", 1.5),
         ("noise", 0.05), ("noise", 0.1), ("contrast", 0.5), ("jpeg", 30.0), ("downscale", 112.0)]
CLAB = ["clean", "res 160", "res 320", "blur 1.5", "noise .05", "noise .1", "contr .5",
        "jpeg 30", "down 112"]
SERIES = [
    ("gap", None, "GAP (native head)", fs.C_GAP, "s"),
    ("fv", None, "FV (paper recipe)", fs.C_FV, "o"),
    ("fv", "fv_multires_gmm_multires_train", "FV multi-res GMM\n+ multi-res train", fs.C_THIRD, "^"),
]


def lookup(ds, head, variant, corr, level):
    vals = [r["auc"] for r in rows
            if r["dataset"] == ds and r["head"] == head and r.get("variant") == variant
            and r["corruption"] == corr and float(r["level"]) == level]
    if not vals and corr == "clean":   # fall back to resolution-224 row
        vals = [r["auc"] for r in rows
                if r["dataset"] == ds and r["head"] == head and r.get("variant") == variant
                and r["corruption"] == "resolution" and float(r["level"]) == 224.0]
    return (float(np.mean(vals)), len(vals)) if vals else (np.nan, 0)


fig, axes = plt.subplots(1, 3, figsize=(fs.TWO_COL, 2.8), sharey=True)
x = np.arange(len(CONDS))
summary = {}
for ax, ds in zip(axes, DATASETS):
    for head, variant, label, col, mk in SERIES:
        ys, ns = zip(*[lookup(ds, head, variant, c, l) for c, l in CONDS])
        summary[(ds, label)] = (ys, ns)
        ax.plot(x, ys, color=col, marker=mk, ms=3.5, lw=1.1, label=label,
                ls="--" if head == "gap" else "-")
    ax.set_xticks(x)
    ax.set_xticklabels(CLAB, rotation=55, ha="right", fontsize=6.5)
    ax.set_ylim(0.1, 1.0)
    ax.axhline(0.5, color="0.8", lw=0.5, ls=":", zorder=0)
    ax.text(0.03, 0.04, DNAME[ds], transform=ax.transAxes, fontsize=7.5, ha="left", va="bottom",
            color="0.2")
    ax.grid(axis="y", color="0.92", lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Test AUC")
axes[0].legend(loc="center", bbox_to_anchor=(0.37, 0.62), fontsize=6, handlelength=1.6,
               labelspacing=0.3, borderaxespad=0, frameon=True, framealpha=0.85,
               edgecolor="none", facecolor="white", borderpad=0.3)
fig.tight_layout(w_pad=0.8)
fs.save(fig, "fig_robust.pdf")

print("\n== Key numbers: fig_robust ==")
print("conditions:", CLAB)
for (ds, label), (ys, ns) in summary.items():
    print(f"{ds:<15s} {label:<36s} " + " ".join(f"{y:.3f}" for y in ys) + f"   (rows/pt: {ns})")
