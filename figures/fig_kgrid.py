"""Figure 2: fig_kgrid.pdf -- E4 K grid (n_label == all): mean test AUC per K (regimes B, A)
on the left axis and mean GMM fit time per K on a log right axis."""
import collections

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.setup()
rows = fs.load_jsonl("results_sweeps.jsonl")
e4 = [r for r in rows if r["experiment"] == "E4" and r["n_label"] == "all" and r.get("auc") is not None]
KS = [4, 8, 16, 32, 64]
COL = {"B": fs.C_FV, "A": fs.C_GAP}
LAB = {"B": "frozen (B)", "A": "fine-tuned (A)"}

auc = {reg: collections.defaultdict(list) for reg in "BA"}
fit = collections.defaultdict(list)
for r in e4:
    auc[r["regime"]][r["K"]].append(r["auc"])
    fit[r["K"]].append(r["gmm_fit_s"])

fig, ax = plt.subplots(figsize=(fs.ONE_COL, 2.4))
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
fit_mu = [np.mean(fit[k]) for k in KS]
bars = ax2.bar(np.arange(len(KS)), fit_mu, width=0.55, color="0.85", edgecolor="0.6", lw=0.5,
               zorder=0, label="GMM fit time")
ax2.set_yscale("log")
ax2.set_ylabel("GMM fit time (s, mean)")
ax2.set_ylim(1, max(fit_mu) * 6)

summary = {}
for reg in ["B", "A"]:
    mu = [np.mean(auc[reg][k]) for k in KS]
    se = [np.std(auc[reg][k]) / np.sqrt(len(auc[reg][k])) for k in KS]
    summary[reg] = list(zip(KS, mu, se, [len(auc[reg][k]) for k in KS]))
    ax.plot(np.arange(len(KS)), mu, color=COL[reg], marker="o", ms=3.5, lw=1.4,
            label=LAB[reg], zorder=3, ls="-" if reg == "B" else "--")
ax.set_xticks(np.arange(len(KS)))
ax.set_xticklabels([str(k) for k in KS])
ax.set_xlabel("Number of GMM components $K$")
ax.set_ylabel("Mean test AUC")
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
allmu = [m for reg in summary for _, m, _, _ in summary[reg]]
ax.set_ylim(min(allmu) - 0.02, max(allmu) + 0.035)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.5, ncol=1)
fig.tight_layout()
fs.save(fig, "fig_kgrid.pdf")

print("\n== Key numbers: fig_kgrid (E4, n_label=all) ==")
for reg in ["B", "A"]:
    for k, m, se, n in summary[reg]:
        print(f"regime {reg} K={k:>2d}: mean AUC={m:.4f} (se {se:.4f}, datasets={n})")
for k, m in zip(KS, fit_mu):
    print(f"K={k:>2d}: mean gmm_fit_s={m:.2f} s (rows={len(fit[k])})")
