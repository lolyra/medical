"""Figure 5: fig_e6.pdf -- E6a regime B: mean test AUC over datasets (seed-averaged, selected rows)
per token set, FV vs GAP; n datasets per bar printed under the x labels."""
import collections

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.setup()
rows = fs.load_jsonl("results_e6.jsonl")
sub = [r for r in rows if r.get("experiment") == "E6a" and r["regime"] == "B"]
if any("selected" in r for r in sub):
    sub = [r for r in sub if r.get("selected") is True]
SEED = "clf_seed" if "clf_seed" in sub[0] else "seed"

TS = ["conv_s01", "conv_s1", "attn_only", "all_stages"]
TLAB = ["conv 1+2", "conv 2", "attention 3+4", "all 2–4"]
HEADS = [("fv", "FV", fs.C_FV), ("gap", "GAP", fs.C_GAP)]

per = collections.defaultdict(list)
for r in sub:
    per[(r["token_set"], r["head"], r["dataset"])].append(r["auc"])
seedavg = {k: float(np.mean(v)) for k, v in per.items()}

fig, ax = plt.subplots(figsize=(fs.ONE_COL, 2.6))
x = np.arange(len(TS))
w = 0.38
summary = {}
for i, (h, lab, col) in enumerate(HEADS):
    mu, se, ns = [], [], []
    for ts in TS:
        vals = [v for (t, hh, d), v in seedavg.items() if t == ts and hh == h]
        mu.append(np.mean(vals)); se.append(np.std(vals) / np.sqrt(len(vals))); ns.append(len(vals))
    summary[h] = list(zip(TS, mu, se, ns))
    xi = x + (i - 0.5) * w
    ax.bar(xi, mu, w, yerr=se, color=col, edgecolor="none", label=lab,
           error_kw=dict(elinewidth=0.6, capsize=2, capthick=0.6, ecolor="0.25"))
    for xx, m in zip(xi, mu):
        ax.text(xx, 0.8005, f"{m:.3f}", ha="center", va="bottom", fontsize=5.5, rotation=90,
                color="white")
ns_fv = [n for _, _, _, n in summary["fv"]]
ns_gap = [n for _, _, _, n in summary["gap"]]
labels = [f"{t}\n$n={a}$" if a == b else f"{t}\n$n={a}/{b}$" for t, a, b in zip(TLAB, ns_fv, ns_gap)]
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=6.5)
ax.set_ylim(0.80, 0.95)
ax.set_ylabel("Mean test AUC (frozen)")
ax.set_xlabel("Token set (EfficientViT stages)")
ax.legend(loc="upper left", ncol=2)
fig.tight_layout()
fs.save(fig, "fig_e6.pdf")

print("\n== Key numbers: fig_e6 (E6a, regime B, selected rows, seed field=%s) ==" % SEED)
for h, _, _ in HEADS:
    for ts, m, se, n in summary[h]:
        print(f"{h:<4s} {ts:<11s} AUC={m:.4f} +/- {se:.4f} (se)  n_datasets={n}")
