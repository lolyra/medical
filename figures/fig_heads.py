"""Figure 3: fig_heads.pdf -- results_heads: selected rows, tier-1 datasets with all 8 heads,
mean test AUC over datasets (seed-averaged first) per head and regime; error = std/sqrt(n)."""
import collections

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.setup()
rows = fs.load_jsonl("results_heads.jsonl")
SEED = "clf_seed" if "clf_seed" in rows[0] else "seed"
sel = [r for r in rows if r.get("selected") is True]

HEADS = ["gap_s3", "gap_ms", "gem_ms", "gap_ms_proj", "attn_ms", "netvlad", "fv", "fv_gap"]
NAMES = ["GAP s3", "GAP s2+3", "GeM", "GAP proj", "Attn pool", "NetVLAD", "FV", "FV+GAP"]
COL = {"A": fs.C_GAP, "B": fs.C_FV}
LAB = {"A": "fine-tuned (A)", "B": "frozen (B)"}

# per (dataset, regime, head): seed-average
per = collections.defaultdict(list)
for r in sel:
    per[(r["dataset"], r["regime"], r["head"])].append(r["auc"])
seedavg = {k: float(np.mean(v)) for k, v in per.items()}

datasets = sorted(set(k[0] for k in seedavg))
complete = [d for d in datasets
            if all((d, reg, h) in seedavg for reg in "AB" for h in HEADS)]
dropped = [d for d in datasets if d not in complete]

fig, ax = plt.subplots(figsize=(fs.TWO_COL, 2.6))
x = np.arange(len(HEADS))
w = 0.38
summary = {}
for i, reg in enumerate(["A", "B"]):
    mu = np.array([np.mean([seedavg[(d, reg, h)] for d in complete]) for h in HEADS])
    sd = np.array([np.std([seedavg[(d, reg, h)] for d in complete]) for h in HEADS])
    se = sd / np.sqrt(len(complete))
    summary[reg] = list(zip(HEADS, mu, se))
    ax.bar(x + (i - 0.5) * w, mu, w, yerr=se, color=COL[reg], edgecolor="none",
           error_kw=dict(elinewidth=0.6, capsize=2, capthick=0.6, ecolor="0.25"), label=LAB[reg])
    for xi, m in zip(x + (i - 0.5) * w, mu):
        ax.text(xi, 0.8405, f"{m:.3f}", ha="center", va="bottom", fontsize=5.5, rotation=90,
                color="white")
ax.set_xticks(x)
ax.set_xticklabels(NAMES)
ax.set_ylim(0.84, 0.94)
ax.set_ylabel("Mean test AUC")
ax.set_xlabel("Head")
ax.legend(loc="upper left", ncol=2)
ax.text(0.99, 0.97, f"$n={len(complete)}$ tier-1 datasets", transform=ax.transAxes, ha="right",
        va="top", fontsize=7, color="0.3")
fig.tight_layout()
fs.save(fig, "fig_heads.pdf")

print("\n== Key numbers: fig_heads ==")
print(f"seed field used: {SEED}; datasets with all 8 heads (n={len(complete)}): {complete}")
print(f"dropped (incomplete heads): {dropped}")
for reg in ["A", "B"]:
    print(f"regime {reg}:")
    for h, m, se in summary[reg]:
        print(f"   {h:<12s} AUC={m:.4f} +/- {se:.4f} (se)")
