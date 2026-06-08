# make_supp_figs.py
# Generates the SUPPLEMENT figures in the SAME style as the main paper.
# Run from the same folder you run make_figs.py (so `ieee_style` and the
# per-dataset CSVs in DATASETS are importable/readable). Outputs go to paper/figs/.
#
#   conda activate stbaselines
#   python make_supp_figs.py
#
# It produces (whichever inputs are available):
#   fig_supp_oracleK_spread.pdf   <- Fig S1 : ARI vs K-K* with full seed/section spread (always; uses DATASETS perK)
#   fig_supp_components.pdf        <- Fig S2 : SACE objective decomposition (needs supp_components.csv; see note)
#   fig_supp_sensitivity.pdf       <- Fig S3 : worst-case/mean gap vs neighbor-k and vs alpha (needs supp_sens_*.csv)
#
# Only Fig S1 uses data you already have. Fig S2 / Fig S3 are optional and are
# skipped with a printed message if their input CSVs are not present.

import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from ieee_style import COL1, COL2, METHOD, SELECTOR, DATASETS, METHODS   # same module as make_figs.py

OUT = "paper/figs"; os.makedirs(OUT, exist_ok=True)
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=600); plt.close(fig)
    print("wrote", name)

# ----------------------------------------------------------------------------
# Fig S1 : oracle-K dependence WITH the full per-seed / per-section spread.
# This is the supplementary companion to main Fig. 2: same curves, but every
# individual (section, seed) run is drawn faintly so the variance is visible,
# with the seed-mean overlaid in bold.  Uses exactly the per-dataset CSVs that
# make_figs.py already reads (the rows with kind == "perK").
# ----------------------------------------------------------------------------
def fig_s1():
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.35))
    for ax, (name, path) in zip(axes, DATASETS):
        per = pd.read_csv(path); per = per[per["kind"] == "perK"]
        for me in METHODS:
            c, mk, ls = METHOD[me]
            d = per[per.method == me]
            # faint individual points (all section/seed rows at each offset)
            ax.plot(d.offset, d.ari, ".", color=c, ms=1.6, alpha=0.18, zorder=1)
            g = d.groupby("offset").ari.mean().reset_index()
            ax.plot(g.offset, g.ari, marker=mk, ls=ls, color=c, markevery=2, lw=1.3, label=me, zorder=3)
        ax.axvline(0, ls=(0, (4, 3)), c="0.45", lw=0.8)
        ax.set_xlabel(r"$K-K^\star$"); ax.set_ylim(0, None)
    axes[0].set_ylabel("ARI")
    for ax, l, t in zip(axes, "abc", ["DLPFC", "BRCA", "MOSTA"]):
        ax.set_title(f"({l}) {t}")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(); save(fig, "fig_supp_oracleK_spread")

# ----------------------------------------------------------------------------
# Fig S2 (OPTIONAL) : SACE objective decomposition.
# Needs a CSV `supp_components.csv` with columns:
#   dataset, method, K, Shat_norm, Hhat_norm, score
# (the two min-max-normalized terms and their alpha=0.5 combination per K).
# If your pipeline does not already export these, you can produce the CSV by
# evaluating, for each candidate K, mean silhouette on the standardized PCA-30
# (Shat) and the chance-corrected 6-NN same-label coherence (Hhat) on the FROZEN
# labels, min-max normalizing each over the sweep, and writing score = 0.5*Shat_norm+0.5*Hhat_norm.
# ----------------------------------------------------------------------------
def fig_s2():
    f = "supp_components.csv"
    if not os.path.exists(f):
        print("skip Fig S2: supp_components.csv not found"); return
    comp = pd.read_csv(f)
    dss = [d for d in ["DLPFC", "BRCA", "MOSTA"] if d in comp.dataset.unique()]
    fig, axes = plt.subplots(1, len(dss), figsize=(COL2, 2.35), squeeze=False); axes = axes[0]
    for ax, ds in zip(axes, dss):
        sub = comp[comp.dataset == ds]
        # show the decomposition for the first embedding (or aggregate as you prefer)
        me = METHODS[0]; s = sub[sub.method == me].sort_values("K")
        ax.plot(s.K, s.Shat_norm, ls="--", lw=1.0, label=r"$\hat S_{\mathrm{norm}}$")
        ax.plot(s.K, s.Hhat_norm, ls=":",  lw=1.0, label=r"$\hat H_{\mathrm{norm}}$")
        ax.plot(s.K, s.score,     ls="-",  lw=1.4, label="SACE")
        khat = int(s.loc[s.score.idxmax(), "K"]); ax.axvline(khat, c="0.4", lw=0.8, ls=(0, (4, 3)))
        ax.set_xlabel("$K$"); ax.set_title(ds)
    axes[0].set_ylabel("normalized score")
    h, lb = axes[0].get_legend_handles_labels(); fig.legend(h, lb, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); save(fig, "fig_supp_components")

# ----------------------------------------------------------------------------
# Fig S3 (OPTIONAL) : sensitivity curves.
# Needs `supp_sens_nn.csv`   with columns: k, worst, mean
#   and `supp_sens_alpha.csv` with columns: alpha, worst, mean
# (worst-case and mean-absolute oracle gap over the nine cells at each setting).
# NOTE: do NOT build these from nn_sweep_long.csv as currently uploaded -- its
# dK/gap columns track a different/earlier selector and do NOT reproduce the
# paper's SACE_trade numbers.  Export them for the SACE_trade selector instead.
# ----------------------------------------------------------------------------
def fig_s3():
    fnn, fal = "supp_sens_nn.csv", "supp_sens_alpha.csv"
    have = [os.path.exists(fnn), os.path.exists(fal)]
    if not any(have):
        print("skip Fig S3: supp_sens_nn.csv / supp_sens_alpha.csv not found"); return
    n = sum(have)
    fig, axes = plt.subplots(1, n, figsize=(COL1 if n == 1 else COL2, 2.2), squeeze=False); axes = axes[0]; i = 0
    if have[0]:
        d = pd.read_csv(fnn); ax = axes[i]; i += 1
        ax.plot(d.k, d.worst, marker="o", lw=1.2, label="worst-case")
        ax.plot(d.k, d["mean"], marker="s", lw=1.2, label="mean $|\\Delta|$")
        ax.set_xlabel("neighbors $k$"); ax.set_ylabel("oracle gap"); ax.set_title("(a) vs neighbor count"); ax.legend()
    if have[1]:
        d = pd.read_csv(fal); ax = axes[i]
        ax.plot(d.alpha, d.worst, marker="o", lw=1.2, label="worst-case")
        ax.plot(d.alpha, d["mean"], marker="s", lw=1.2, label="mean $|\\Delta|$")
        ax.axvspan(0, 0.5, color="0.85", alpha=0.5, lw=0)
        ax.set_xlabel(r"trade-off $\alpha$"); ax.set_title(r"(b) vs $\alpha$"); ax.legend()
    fig.tight_layout(); save(fig, "fig_supp_sensitivity")

if __name__ == "__main__":
    fig_s1()
    fig_s2()
    fig_s3()
    print("done -> paper/figs/")
