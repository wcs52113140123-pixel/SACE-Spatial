import os, argparse, warnings, csv
warnings.filterwarnings("ignore")
import numpy as np, scanpy as sc, torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import STAGATE_pyG

TRUE_K = {**{s:7 for s in [151507,151508,151509,151510]},
          **{s:5 for s in [151669,151670,151671,151672]},
          **{s:7 for s in [151673,151674,151675,151676]}}

def load_section(sec, ddir):
    d = f"{ddir}/{sec}"
    ad = sc.read_visium(path=d, count_file=f"{sec}_filtered_feature_bc_matrix.h5")
    ad.var_names_make_unique()
    gt = {}
    import glob
    for f in glob.glob(f"{d}/gt/layered/{sec}_*_barcodes.txt"):
        lab = os.path.basename(f).replace(f"{sec}_","").replace("_barcodes.txt","")
        for b in open(f):
            b=b.strip()
            if b: gt[b]=lab
    ad.obs["layer"] = ad.obs_names.map(gt)
    return ad

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def embed_STAGATE(ad_raw, seed, rad_cutoff, n_top):
    set_seed(seed)
    ad = ad_raw.copy()
    sc.pp.highly_variable_genes(ad, flavor="seurat_v3", n_top_genes=n_top)
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    STAGATE_pyG.Cal_Spatial_Net(ad, rad_cutoff=rad_cutoff)
    ad = STAGATE_pyG.train_STAGATE(ad, random_seed=seed)
    return ad.obsm["STAGATE"]

def embed_GraphST(ad_raw, seed, device):
    set_seed(seed)
    from GraphST import GraphST
    ad = ad_raw.copy()
    model = GraphST.GraphST(ad, device=device, random_seed=seed)
    ad = model.train()
    key = "emb" if "emb" in ad.obsm else ("emb_pca" if "emb_pca" in ad.obsm else None)
    return np.asarray(ad.obsm[key])

def embed_PCA(ad_raw, seed, n_top):
    set_seed(seed)
    ad = ad_raw.copy()
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=n_top)
    ad = ad[:, ad.var.highly_variable]
    sc.pp.scale(ad, max_value=10); sc.pp.pca(ad, n_comps=20, random_state=seed)
    return ad.obsm["X_pca"]

EMBED = {"STAGATE": embed_STAGATE, "GraphST": embed_GraphST, "PCA": embed_PCA}

def cluster_emb(emb, K, seed):
    X = np.asarray(emb, dtype=np.float64)
    d = min(30, X.shape[1])
    X = PCA(n_components=d, random_state=seed).fit_transform(X)
    X = StandardScaler().fit_transform(X)
    try:
        return GaussianMixture(n_components=K, covariance_type="tied", random_state=seed,
                               reg_covar=1e-4, max_iter=500, n_init=5).fit_predict(X).astype(int)
    except Exception:
        return GaussianMixture(n_components=K, covariance_type="full", random_state=seed,
                               reg_covar=1e-2, max_iter=500, n_init=5).fit_predict(X).astype(int)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ddir", default="data/DLPFC12")
    p.add_argument("--out", default="data/baseline_frozen")
    p.add_argument("--methods", default="STAGATE,GraphST,PCA")
    p.add_argument("--sections", default=",".join(map(str, TRUE_K)))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--kmin", type=int, default=2); p.add_argument("--kmax", type=int, default=10)
    p.add_argument("--rad_cutoff", type=int, default=150); p.add_argument("--n_top", type=int, default=3000)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = a.methods.split(","); sections=[int(x) for x in a.sections.split(",")]; seeds=[int(x) for x in a.seeds.split(",")]
    csv_path = f"{a.out}/metrics.csv"
    if not os.path.exists(csv_path):
        with open(csv_path,"w",newline="") as fh: csv.writer(fh).writerow(["method","section","seed","K","true_K","ari","nmi"])
    for sec in sections:
        ad_raw = load_section(sec, a.ddir)
        ann = ad_raw.obs["layer"]; mask = ann.notna().values; tK = TRUE_K[sec]
        for m in methods:
            for sd in seeds:
                outf = f"{a.out}/{m}_{sec}_seed{sd}.npz"
                if os.path.exists(outf):
                    print(f"skip {outf}"); continue
                try:
                    if m=="GraphST": emb = EMBED[m](ad_raw, sd, device)
                    elif m=="STAGATE": emb = EMBED[m](ad_raw, sd, a.rad_cutoff, a.n_top)
                    else: emb = EMBED[m](ad_raw, sd, a.n_top)
                    labels_byK={}; rows=[]
                    for K in range(a.kmin, a.kmax+1):
                        lab = cluster_emb(emb, K, sd)
                        ari = adjusted_rand_score(ann[mask], lab[mask]); nmi = normalized_mutual_info_score(ann[mask], lab[mask])
                        labels_byK[str(K)] = lab; rows.append([m,sec,sd,K,tK,round(ari,4),round(nmi,4)])
                        print(f"{m} {sec} seed{sd} K={K} ARI={ari:.4f}")
                    np.savez_compressed(outf, embedding=emb, mask=mask, true_K=tK,
                                        annotation=ann.values.astype(str), **{f"labels_K{k}":v for k,v in labels_byK.items()})
                    with open(csv_path,"a",newline="") as fh:
                        w=csv.writer(fh); [w.writerow(r) for r in rows]
                except Exception as e:
                    print(f"!! FAILED {m} {sec} seed{sd}: {repr(e)}")
    print("=== FREEZE DONE ===")

if __name__ == "__main__":
    main()
