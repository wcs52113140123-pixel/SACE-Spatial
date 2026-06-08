# export_supp_data.py
# Recomputes, from your FROZEN cluster labels, the quantities needed for the two
# optional supplement figures, and writes three CSVs that make_supp_figs.py reads:
#
#   supp_components.csv   -> Fig S2 (SACE objective decomposition: Shat_norm, Hhat_norm, score vs K)
#   supp_sens_nn.csv      -> Fig S3a (worst-case / mean |gap| vs neighbor count k)
#   supp_sens_alpha.csv   -> Fig S3b (worst-case / mean |gap| vs trade-off alpha)
#
# It also PRINTS a sanity check comparing the recomputed SACE oracle-gap and
# |Khat-Kstar| against T1_main.csv. If those match (they should, since this uses
# your frozen labels), the figures are faithful. If they do NOT match, your SACE
# uses a different separation/coherence definition than the reference below --
# in that case, swap in your own sep()/coh() and re-run.
#
#   conda activate stbaselines
#   python export_supp_data.py        # writes the 3 CSVs + prints the sanity table
#   python make_supp_figs.py          # now also produces Fig S2 / Fig S3
#
# YOU ONLY EDIT load_cells() BELOW.

import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# =========================== CONFIG ===========================
EMB        = ["STAGATE", "GraphST", "PCA"]      # embedding names, must match T1_main 'method'
SEEDS      = [0, 1, 2, 3, 4]
SWEEP      = {"DLPFC": range(2, 11), "BRCA": range(2, 26), "MOSTA": range(2, 21)}
ALPHA      = 0.5
K_NN       = 6
ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
NN_GRID    = [3, 6, 12, 24]
SIL_SAMPLE = None     # set e.g. 5000 to subsample silhouette on big sections (MOSTA) for speed

# =================== ADAPTER: FILL THIS IN ====================
def load_cells():
    """Return: {dataset_name: [sample, sample, ...]} where each `sample` is a dict:
        'pca30' : (N,30) float   standardized PCA used by SACE's separation term
        'coords': (N,2)  float   spatial coordinates
        'y'     : (N,)   int      annotation; use -1 for unannotated spots
        'Kstar' : int             oracle number of domains for this sample
        'labels': {emb: {K: {seed: (N,) int}}}   YOUR FROZEN cluster labels
      DLPFC -> 12 samples (one per section); BRCA / MOSTA -> 1 sample each.
      Load these straight from the frozen artifacts your pipeline already wrote.
    """
    raise NotImplementedError(
        "Map this to your frozen artifacts. Return frozen labels[emb][K][seed], "
        "pca30, coords, y (with -1 for unannotated), and Kstar per sample."
    )
# ==============================================================

def ari_ann(pred, y):
    m = y >= 0
    return adjusted_rand_score(y[m], pred[m])

def sep(pca30_std, pred):                       # separation: silhouette on standardized PCA-30
    if len(np.unique(pred)) < 2:
        return -1.0
    return silhouette_score(pca30_std, pred, metric="euclidean", sample_size=SIL_SAMPLE,
                            random_state=0)

def coh(knn_idx, pred):                          # chance-corrected k-NN same-label coherence
    same = (pred[knn_idx] == pred[:, None]).mean()
    _, c = np.unique(pred, return_counts=True); p = c / c.sum()
    return same - (p ** 2).sum()

def minmax(v):
    v = np.asarray(v, float); lo, hi = np.nanmin(v), np.nanmax(v)
    return np.zeros_like(v) if hi - lo < 1e-12 else (v - lo) / (hi - lo)

def main():
    cells = load_cells()
    rows_comp, per_curves = [], {}      # per_curves[(ds,emb)] -> dict for sensitivity reuse
    sanity = []

    for ds, samples in cells.items():
        sweep = list(SWEEP[ds])
        for emb in EMB:
            # accumulate, per sample-seed, the curves over K
            S_curves, H_curves_by_k, ARI_curves, Kstars = [], {k: [] for k in NN_GRID}, [], []
            for s in samples:
                pca = StandardScaler().fit_transform(s["pca30"])
                knn = {k: NearestNeighbors(n_neighbors=k + 1).fit(s["coords"])
                              .kneighbors(s["coords"], return_distance=False)[:, 1:] for k in NN_GRID}
                for seed in SEEDS:
                    Sv, Av = [], []; Hv = {k: [] for k in NN_GRID}
                    for K in sweep:
                        lab = s["labels"][emb][K][seed]
                        Av.append(ari_ann(lab, s["y"]))
                        Sv.append(sep(pca, lab))
                        for k in NN_GRID:
                            Hv[k].append(coh(knn[k], lab))
                    S_curves.append(Sv); ARI_curves.append(Av); Kstars.append(s["Kstar"])
                    for k in NN_GRID:
                        H_curves_by_k[k].append(Hv[k])
            S_curves = np.array(S_curves); ARI_curves = np.array(ARI_curves)
            Kstars = np.array(Kstars)
            H6 = np.array(H_curves_by_k[K_NN])

            # ---- components (k=6, alpha=0.5): normalize per run, then average ----
            Sn = np.array([minmax(c) for c in S_curves])
            Hn = np.array([minmax(c) for c in H6])
            score = ALPHA * Sn + (1 - ALPHA) * Hn
            for j, K in enumerate(sweep):
                rows_comp.append(dict(dataset=ds, method=emb, K=K,
                                      Shat_norm=Sn[:, j].mean(), Hhat_norm=Hn[:, j].mean(),
                                      score=score[:, j].mean()))
            per_curves[(ds, emb)] = dict(sweep=np.array(sweep), S=S_curves, ARI=ARI_curves,
                                         H_by_k=H_curves_by_k, Kstar=Kstars)

            # sanity at alpha=0.5,k=6: per-run select Khat, gap, |dK|
            khat = np.array([sweep[i] for i in score.argmax(1)])
            oracle = np.array([ARI_curves[r, sweep.index(int(Kstars[r]))]
                               if int(Kstars[r]) in sweep else np.nan for r in range(len(Kstars))])
            sace_ari = ARI_curves[np.arange(len(khat)), score.argmax(1)]
            sanity.append(dict(dataset=ds, method=emb,
                               recomp_gap=np.nanmean(oracle - sace_ari),
                               recomp_absdK=np.abs(khat - Kstars).mean()))

    pd.DataFrame(rows_comp).to_csv("supp_components.csv", index=False)
    print("wrote supp_components.csv")

    # ---- sensitivity sweeps over alpha (k=6) and over neighbor count (alpha=0.5) ----
    def cell_gap(pc, alpha, kk):
        Sn = np.array([minmax(c) for c in pc["S"]])
        Hn = np.array([minmax(c) for c in np.array(pc["H_by_k"][kk])])
        sc = alpha * Sn + (1 - alpha) * Hn
        sweep = pc["sweep"]; ai = pc["ARI"]; Ks = pc["Kstar"]
        sel = sc.argmax(1)
        oracle = np.array([ai[r, list(sweep).index(int(Ks[r]))] if int(Ks[r]) in sweep else np.nan
                           for r in range(len(Ks))])
        return np.nanmean(oracle - ai[np.arange(len(sel)), sel])

    rows_a, rows_n = [], []
    for a in ALPHA_GRID:
        g = [cell_gap(per_curves[c], a, K_NN) for c in per_curves]
        rows_a.append(dict(alpha=a, worst=np.nanmax(g), mean=np.nanmean(np.abs(g))))
    for k in NN_GRID:
        g = [cell_gap(per_curves[c], ALPHA, k) for c in per_curves]
        rows_n.append(dict(k=k, worst=np.nanmax(g), mean=np.nanmean(np.abs(g))))
    pd.DataFrame(rows_a).to_csv("supp_sens_alpha.csv", index=False); print("wrote supp_sens_alpha.csv")
    pd.DataFrame(rows_n).to_csv("supp_sens_nn.csv", index=False);     print("wrote supp_sens_nn.csv")

    # ---- sanity vs T1_main.csv ----
    print("\n=== SANITY CHECK (recomputed vs T1_main.csv) ===")
    try:
        t1 = pd.read_csv("T1_main.csv"); t1 = t1[t1.criterion == "SACE_trade"]
        sdf = pd.DataFrame(sanity)
        for _, r in sdf.iterrows():
            m = t1[(t1.dataset == r.dataset) & (t1.method == r.method)]
            if len(m):
                m = m.iloc[0]
                print(f"  {r.dataset:6s} {r.method:8s}  gap recomp={r.recomp_gap:+.3f} paper={float(m.gap):+.3f} | "
                      f"|dK| recomp={r.recomp_absdK:.2f} paper={float(m.absdK):.2f}")
    except FileNotFoundError:
        print("  (put T1_main.csv next to this script to enable the comparison)")
    print("If gap/|dK| match the paper, Fig S2/S3 are faithful; if not, swap in your own sep()/coh().")

if __name__ == "__main__":
    main()
