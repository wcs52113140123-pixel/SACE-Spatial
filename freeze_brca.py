import os, csv, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scanpy as sc, torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import STAGATE_pyG
from freeze_baselines import embed_GraphST, embed_PCA, cluster_emb, set_seed

BASE  = "data/SEDR_analyses/data/BRCA1"
SECID = "1"
TRUE_K = 20
KMIN, KMAX = 2, 25
K_CUTOFF, NTOP = 6, 3000          # KNN k=6:尺度无关,等价于 DLPFC 的 6 邻居
OUT = "data/baseline_frozen_brca"

def load_brca():
    ad = sc.read_visium(path=f"{BASE}/V1_Human_Breast_Cancer_Block_A_Section_1",
                        count_file="filtered_feature_bc_matrix.h5")
    ad.var_names_make_unique()
    m = pd.read_csv(f"{BASE}/metadata.tsv", sep="\t", index_col=0)
    ad.obs["layer"] = m["fine_annot_type"].reindex(ad.obs_names)
    return ad

def embed_STAGATE_knn(ad_raw, seed, k_cutoff, n_top):
    set_seed(seed); ad = ad_raw.copy()
    sc.pp.highly_variable_genes(ad, flavor="seurat_v3", n_top_genes=n_top)
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    STAGATE_pyG.Cal_Spatial_Net(ad, model="KNN", k_cutoff=k_cutoff)
    STAGATE_pyG.Stats_Spatial_Net(ad)
    ad = STAGATE_pyG.train_STAGATE(ad, random_seed=seed)
    return ad.obsm["STAGATE"]

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default="STAGATE,GraphST,PCA")
    p.add_argument("--seeds",   default="0,1,2,3,4")
    a = p.parse_args(); os.makedirs(OUT, exist_ok=True)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = a.methods.split(","); seeds = [int(x) for x in a.seeds.split(",")]
    csvp = f"{OUT}/metrics.csv"
    if not os.path.exists(csvp):
        with open(csvp,"w",newline="") as fh:
            csv.writer(fh).writerow(["method","section","seed","K","true_K","ari","nmi"])
    ad_raw = load_brca()
    ann = ad_raw.obs["layer"]; mask = ann.notna().values
    coords = np.asarray(ad_raw.obsm["spatial"], dtype=float)
    print(f"BRCA1 loaded: {ad_raw.shape} | annotated {int(mask.sum())}/{ad_raw.n_obs} | true_K={TRUE_K}")
    for m in methods:
        for sd in seeds:
            outf = f"{OUT}/{m}_{SECID}_seed{sd}.npz"
            if os.path.exists(outf): print("skip", outf); continue
            try:
                if   m=="GraphST": emb = embed_GraphST(ad_raw, sd, device)
                elif m=="STAGATE": emb = embed_STAGATE_knn(ad_raw, sd, K_CUTOFF, NTOP)
                else:              emb = embed_PCA(ad_raw, sd, NTOP)
                labels_byK={}; rows=[]
                for K in range(KMIN, KMAX+1):
                    lab = cluster_emb(emb, K, sd)
                    ari = adjusted_rand_score(ann[mask], lab[mask])
                    nmi = normalized_mutual_info_score(ann[mask], lab[mask])
                    labels_byK[str(K)] = lab; rows.append([m,SECID,sd,K,TRUE_K,round(ari,4),round(nmi,4)])
                    print(f"{m} BRCA1 seed{sd} K={K} ARI={ari:.4f}")
                np.savez_compressed(outf, embedding=emb, coords=coords, mask=mask, true_K=TRUE_K,
                                    annotation=ann.values.astype(str),
                                    **{f"labels_K{k}":v for k,v in labels_byK.items()})
                with open(csvp,"a",newline="") as fh:
                    w=csv.writer(fh); [w.writerow(r) for r in rows]
            except Exception as e:
                print(f"!! FAILED {m} BRCA1 seed{sd}: {repr(e)}")
    print("=== BRCA FREEZE DONE ===")

if __name__ == "__main__":
    main()
