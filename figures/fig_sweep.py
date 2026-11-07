"""Figure 1: fig_sweep.pdf -- E4 GMM fitting-set size sweep (K=16).
Left: dAUC(n) = auc(n) - auc(all) per dataset, mean over datasets, regime B solid / A dashed.
Right: KL(GMM_n || GMM_full) vs n, mean +/- std over datasets, plus E5 seed-only floor.
"""
import collections

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.setup()
rows = fs.load_jsonl("results_sweeps.jsonl")
e4 = [r for r in rows if r["experiment"] == "E4" and r["K"] == 16 and r.get("auc") is not None]
e5 = [r for r in rows if r["experiment"] == "E5"]

NUMERIC = ["250", "500", "1000", "2000", "5000", "10000"]
STYLE = {"B": dict(ls="-", label="frozen (B)"), "A": dict(ls="--", label="fine-tuned (A)")}
COL = {"B": fs.C_FV, "A": fs.C_GAP}

# ---- gather per regime / dataset / n_label
data = collections.defaultdict(dict)   # (regime, dataset) -> {n_label: row}
for r in e4:
    data[(r["regime"], r["dataset"])][r["n_label"]] = r

fig, (axL, axR) = plt.subplots(1, 2, figsize=(fs.TWO_COL, 2.6))

# ---------------- left: dAUC
axL.axhspan(-0.005, 0.005, color="0.85", alpha=0.6, lw=0, zorder=0)
axL.axhline(0, color="0.5", lw=0.5, zorder=1)
summary = {}
for reg in ["B", "A"]:
    per_n = collections.defaultdict(list)   # n_label -> list of dAUC
    for (rg, ds), d in data.items():
        if rg != reg or "all" not in d:
            continue
        full = d["all"]["auc"]
        xs, ys = [], []
        for nl in NUMERIC + ["all"]:
            if nl in d:
                xs.append(d[nl]["n_images"])
                ys.append(d[nl]["auc"] - full)
                if nl != "all":
                    per_n[nl].append(d[nl]["auc"] - full)
        axL.plot(xs, ys, color="0.7", lw=0.5, ls=STYLE[reg]["ls"], alpha=0.9, zorder=2)
    xs = [int(nl) for nl in NUMERIC if per_n[nl]]
    ys = [np.mean(per_n[nl]) for nl in NUMERIC if per_n[nl]]
    ns = [len(per_n[nl]) for nl in NUMERIC if per_n[nl]]
    summary[reg] = list(zip(xs, ys, ns))
    axL.plot(xs, ys, color=COL[reg], lw=1.6, marker="o", ms=3, zorder=3, **STYLE[reg])
axL.set_xscale("log")
axL.set_xlabel("GMM fitting set size $n$ (images)")
axL.set_ylabel(r"$\Delta$AUC $=$ AUC($n$) $-$ AUC(all)")
axL.set_xticks([250, 500, 1000, 2000, 5000, 10000])
axL.set_xticklabels(["250", "500", "1k", "2k", "5k", "10k"])
axL.legend(loc="upper right")
axL.text(0.02, 0.97, "(a)", transform=axL.transAxes, va="top", ha="left", fontsize=8, fontweight="bold")

# ---------------- right: KL
kl_summary = {}
floor = {}
for reg in ["B", "A"]:
    per_n = collections.defaultdict(list)
    for (rg, ds), d in data.items():
        if rg != reg:
            continue
        for nl in NUMERIC:
            if nl in d and d[nl].get("kl_to_full") is not None:
                per_n[nl].append(d[nl]["kl_to_full"])
    xs = np.array([int(nl) for nl in NUMERIC if per_n[nl]])
    mu = np.array([np.mean(per_n[nl]) for nl in NUMERIC if per_n[nl]])
    sd = np.array([np.std(per_n[nl], ddof=0) for nl in NUMERIC if per_n[nl]])
    ns = [len(per_n[nl]) for nl in NUMERIC if per_n[nl]]
    kl_summary[reg] = list(zip(xs, mu, sd, ns))
    axR.plot(xs, mu, color=COL[reg], lw=1.6, marker="o", ms=3, zorder=3, **STYLE[reg])
    axR.fill_between(xs, np.maximum(mu - sd, 0.0), mu + sd, color=COL[reg], alpha=0.15, lw=0)
    # initialisation floor: E5, n_label == all, entropy_top, non-zero KL (seed-only re-fits)
    kl = [r["kl_to_full"] for r in e5
          if r["regime"] == reg and r["n_label"] == "all" and r["sampling"] == "entropy_top"
          and r.get("kl_to_full") is not None and r["kl_to_full"] > 0]
    floor[reg] = (float(np.mean(kl)), float(np.std(kl)), len(kl))
    axR.axhline(floor[reg][0], color=COL[reg], ls=":", lw=1.0, zorder=2,
                label=f"init. floor ({reg}), seed-only re-fit")
axR.set_xscale("log")
axR.set_ylim(0, None)
axR.set_xlabel("GMM fitting set size $n$ (images)")
axR.set_ylabel(r"KL$\,(\mathrm{GMM}_n \,\|\, \mathrm{GMM}_{\mathrm{all}})$ (nats)")
axR.set_xticks([250, 500, 1000, 2000, 5000, 10000])
axR.set_xticklabels(["250", "500", "1k", "2k", "5k", "10k"])
axR.legend(loc="upper right", fontsize=6.3)
axR.text(0.02, 0.97, "(b)", transform=axR.transAxes, va="top", ha="left", fontsize=8, fontweight="bold")

fig.tight_layout(w_pad=1.5)
fs.save(fig, "fig_sweep.pdf")

print("\n== Key numbers: fig_sweep ==")
for reg in ["B", "A"]:
    print(f"regime {reg}: mean dAUC(n) [n, mean, n_datasets]:")
    for x, y, n in summary[reg]:
        print(f"   n={x:>6d}  dAUC={y:+.4f}  (datasets={n})")
    print(f"regime {reg}: KL(n) [n, mean, std, n_datasets]:")
    for x, m, s, n in kl_summary[reg]:
        print(f"   n={x:>6d}  KL={m:.3f} +/- {s:.3f}  (datasets={n})")
    print(f"regime {reg}: initialisation floor = {floor[reg][0]:.3f} +/- {floor[reg][1]:.3f} "
          f"(n={floor[reg][2]} non-zero E5 seed re-fits)")
