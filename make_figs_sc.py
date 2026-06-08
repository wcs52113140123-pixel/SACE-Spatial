import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from ieee_style import COL1, METHOD, DATASETS, METHODS   # same interface as make_figs.py

# Single-column versions of Fig 2 (oracle-K) and Fig 3 (oracle gap), as 3-row vertical stacks.
# Height 3.8in keeps each panel readable AND lets LaTeX place them in-column next to their
# references (taller figures cause float backlog / piling). Fig 1 (schematic) is NOT touched:
# keep the original wide version produced by make_figs.py.
# Run order on the server:  python make_figs.py  ->  python fix_figs.py  ->  python make_figs_sc.py

RNG = np.random.RandomState(0)
TITLES = ["DLPFC", "BRCA", "MOSTA"]
H = 3.8   # single-column figure height in inches

def boot(x, B=2000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (x.mean() if len(x) else np.nan,) * 2
    m = [RNG.choice(x, len(x), replace=True).mean() for _ in range(B)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def save(fig, name):
    fig.savefig(f"paper/figs/{name}.pdf")
    fig.savefig(f"paper/figs/{name}.png", dpi=600)
    plt.close(fig)

# ===================== Fig 2 (oracle-K dependence) =====================
fig, axes = plt.subplots(3, 1, figsize=(COL1, H))
for ax, (name, path), t in zip(axes, DATASETS, TITLES):
    per = pd.read_csv(path); per = per[per["kind"] == "perK"]
    for me in METHODS:
        c, mk, ls = METHOD[me]
        g = per[per.method == me].groupby("offset").ari.agg(["mean", "std"]).reset_index()
        ax.plot(g.offset, g["mean"], marker=mk, ls=ls, color=c, markevery=2, ms=3.2, lw=1.0, label=me)
        ax.fill_between(g.offset, g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.12, lw=0)
    ax.axvline(0, ls=(0, (4, 3)), c="0.45", lw=0.8); ax.set_ylim(0, None)
    ax.set_ylabel("ARI"); ax.set_title(t, fontsize=8, loc="left")
axes[-1].set_xlabel(r"$K-K^\star$")
h, lb = axes[0].get_legend_handles_labels()
fig.legend(h, lb, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02),
           fontsize=7, handlelength=1.5, columnspacing=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.955]); save(fig, "fig_oracleK")

# ===================== Fig 3 (oracle gap by selector) =====================
SEL = [("SACE_trade", "#000000", None, "SACE"),
       ("silhouette", "#D55E00", "//", "Silhouette"),
       ("davies_bouldin", "#CC79A7", "xx", "Davies-Bouldin")]   # single hyphen (matches fix_figs.py)
fig, axes = plt.subplots(3, 1, figsize=(COL1, H))
for ax, (name, path), t in zip(axes, DATASETS, TITLES):
    sel = pd.read_csv(path); x = np.arange(len(METHODS)); w = 0.26
    for j, (s, col, hatch, lab) in enumerate(SEL):
        ms = []; el = []; eh = []
        for me in METHODS:
            v = sel[(sel.method == me) & (sel.criterion == s)].oracle_gap.astype(float).values
            m = v.mean(); lo, hi = boot(v); ms.append(m); el.append(max(m - lo, 0)); eh.append(max(hi - m, 0))
        fc = col if s == "SACE_trade" else "white"; ec = "0.6" if s == "SACE_trade" else "0.25"
        ax.bar(x + (j - 1) * w, ms, w, yerr=[el, eh], capsize=2, facecolor=fc, edgecolor=col,
               hatch=hatch, lw=0.8, error_kw=dict(lw=0.7, ecolor=ec), label=lab)
    ax.axhline(0, c="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(METHODS)
    ax.set_ylabel("oracle gap"); ax.set_title(t, fontsize=8, loc="left")
h, lb = axes[0].get_legend_handles_labels()
fig.legend(h, lb, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02),
           fontsize=7, handlelength=1.3, columnspacing=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.955]); save(fig, "fig_gap")

print("single-column figs re-saved at 3.8in: fig_oracleK, fig_gap  (fig_schematic left untouched)")
