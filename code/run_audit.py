import os, glob, argparse, warnings, re
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import scanpy as sc
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, davies_bouldin_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import kendalltau
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

# ---------- SACE v2: spatial-coherence-gain K selection ----------
def spatial_coherence(coords, labels, n_neighbors=6):
    nn = NearestNeighbors(n_neighbors=n_neighbors+1).fit(coords)
    idx = nn.kneighbors(coords, return_distance=False)[:, 1:]
    return float((labels[idx] == labels[:, None]).mean())

def _null_coh(labels):
    _, c = np.unique(labels, return_counts=True); p = c/c.sum(); return float((p**2).sum())

def _minmax(d, Ks):
    v = np.array([d[K] for K in Ks]); lo, hi = v.min(), v.max()
    return {K: (d[K]-lo)/(hi-lo+1e-9) for K in Ks}

def _Xproc(emb):
    d = min(30, emb.shape[1])
    X = PCA(n_components=d, random_state=0).fit_transform(np.asarray(emb, float))
    return StandardScaler().fit_transform(X)

def select_K(embedding, labels_byK, coords, Ks, alpha=0.5, coh_nn=6):
    X = _Xproc(embedding)
    sep, dav, gap = {}, {}, {}
    for K in Ks:
        lab = labels_byK[K]
        if len(np.unique(lab)) < 2:
            sep[K], dav[K], gap[K] = -1.0, 1e9, -1.0; continue
        sep[K] = silhouette_score(X, lab)
        dav[K] = davies_bouldin_score(X, lab)
        gap[K] = spatial_coherence(coords, lab, coh_nn) - _null_coh(lab)
    gn, sn = _minmax(gap, Ks), _minmax(sep, Ks)
    Knorm = {K: (K-min(Ks))/(max(Ks)-min(Ks)+1e-9) for K in Ks}
    trade = {K: alpha*sn[K] + (1-alpha)*gn[K] for K in Ks}
    knee  = {K: gn[K] - Knorm[K] for K in Ks}
    return {
        "SACE":           max(Ks, key=lambda K: knee[K]),
        "SACE_argmax":    max(Ks, key=lambda K: gap[K]),
        "SACE_trade":     max(Ks, key=lambda K: trade[K]),
        "silhouette":     max(Ks, key=lambda K: sep[K]),
        "davies_bouldin": min(Ks, key=lambda K: dav[K]),
    }, sep, gap

# ---------- helpers ----------
_coord_cache = {}
def get_coords(sec, ddir):
    if sec not in _coord_cache:
        ad = sc.read_visium(path=f"{ddir}/{sec}", count_file=f"{sec}_filtered_feature_bc_matrix.h5")
        ad.var_names_make_unique()
        _coord_cache[sec] = np.asarray(ad.obsm["spatial"], dtype=float)
    return _coord_cache[sec]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen", default="data/baseline_frozen")
    p.add_argument("--ddir", default="data/DLPFC12")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--coh_nn", type=int, default=6)
    p.add_argument("--out", default="audit_out")
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)

    rows = []
    for f in sorted(glob.glob(f"{a.frozen}/*_seed*.npz")):
        m = re.match(r".*/([A-Za-z]+)_(\d+)_seed(\d+)\.npz", f)
        if not m: continue
        method, sec, seed = m.group(1), int(m.group(2)), int(m.group(3))
        z = np.load(f, allow_pickle=True)
        emb = z["embedding"]; mask = z["mask"]; trueK = int(z["true_K"])
        ann = z["annotation"]
        Ks = sorted(int(k[len("labels_K"):]) for k in z.files if k.startswith("labels_K"))
        labels_byK = {K: z[f"labels_K{K}"] for K in Ks}
        coords = z["coords"] if "coords" in z.files else get_coords(sec, a.ddir)
        if len(coords) != len(emb):
            print(f"!! align mismatch {f} (emb {len(emb)} vs coords {len(coords)}), skip spatial"); continue

        def ari(K): return adjusted_rand_score(ann[mask], labels_byK[K][mask])
        def nmi(K): return normalized_mutual_info_score(ann[mask], labels_byK[K][mask])

        sel, sep, coh = select_K(emb, labels_byK, coords, Ks, a.alpha, a.coh_nn)
        ari_oracle = ari(trueK)
        # 每 K 的 ARI(给 oracle 依赖曲线)
        for K in Ks:
            rows.append(dict(method=method, section=sec, seed=seed, true_K=trueK,
                             kind="perK", K=K, offset=K-trueK, ari=ari(K), nmi=nmi(K)))
        # 各选 K 准则 + oracle
        for crit, K in {**sel, "oracle": trueK}.items():
            rows.append(dict(method=method, section=sec, seed=seed, true_K=trueK,
                             kind="select", criterion=crit, selK=K, dK=K-trueK,
                             ari=ari(K), nmi=nmi(K), oracle_gap=ari_oracle-ari(K)))
    if not rows:
        print("no frozen files yet"); return
    df = pd.DataFrame(rows); df.to_csv(f"{a.out}/audit_long.csv", index=False)

    # ===== 汇总表:各方法 × 选K准则 的 ARI mean±std + oracle gap + |dK| =====
    sl = df[df.kind=="select"]
    summ = (sl.groupby(["method","criterion"])
              .agg(ari_mean=("ari","mean"), ari_std=("ari","std"),
                   gap_mean=("oracle_gap","mean"), absdK_mean=("dK", lambda s: s.abs().mean()),
                   n=("ari","size")).reset_index())
    summ.to_csv(f"{a.out}/summary.csv", index=False)
    print("\n===== ARI by method × selection criterion (mean±std) =====")
    for _, r in summ.iterrows():
        print(f"{r.method:9s} {r.criterion:14s} ARI={r.ari_mean:.4f}±{r.ari_std:.4f} "
              f"| oracle_gap={r.gap_mean:+.4f} | |dK|={r.absdK_mean:.2f} (n={int(r.n)})")

    # ===== ranking shift: oracle-K 排名 vs SACE-K 排名 =====
    piv = sl.pivot_table(index="method", columns="criterion", values="ari", aggfunc="mean")
    if {"oracle","SACE"}.issubset(piv.columns):
        ro = piv["oracle"].rank(ascending=False); rs = piv["SACE"].rank(ascending=False)
        tau, _ = kendalltau(ro, rs)
        print(f"\n===== ranking shift (oracle-K vs SACE-K): Kendall tau = {tau:.3f} =====")
        print(pd.DataFrame({"oracle_rank":ro, "SACE_rank":rs}).sort_values("oracle_rank").to_string())

    # ===== headline figure: ARI vs (K - true_K) =====
    pk = df[df.kind=="perK"]
    plt.figure(figsize=(6,4))
    for method, g in pk.groupby("method"):
        s = g.groupby("offset").ari.agg(["mean","std"]).reset_index()
        plt.plot(s.offset, s["mean"], marker="o", label=method)
        plt.fill_between(s.offset, s["mean"]-s["std"], s["mean"]+s["std"], alpha=0.15)
    plt.axvline(0, ls="--", c="gray"); plt.xlabel("K offset from true K"); plt.ylabel("ARI")
    plt.title("Oracle-K dependence (mean ± std across sections/seeds)"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{a.out}/oracle_k_dependence.png", dpi=150)
    print(f"\nsaved -> {a.out}/oracle_k_dependence.png , summary.csv , audit_long.csv")

if __name__ == "__main__":
    main()
