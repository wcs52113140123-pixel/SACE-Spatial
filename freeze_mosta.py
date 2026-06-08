import os, csv, warnings
warnings.filterwarnings("ignore")
import numpy as np, scanpy as sc, torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import STAGATE_pyG
from freeze_baselines import embed_PCA, cluster_emb, set_seed   # 复用:同一套聚类/PCA/种子

H5AD   = "data/MOSTA/E9.5_E1S1.MOSTA.h5ad"
SECID  = "2"               # 数字 token 让 run_audit 正则匹配(组织=MOSTA E9.5_E1S1)
ANNCOL = "annotation"      # GT 列(12 个器官区域)
KMIN, KMAX = 2, 20
K_CUTOFF, NTOP = 6, 3000   # Stereo-seq:KNN 图 k=6
OUT = "data/baseline_frozen_mosta"

def load_mosta():
    ad = sc.read_h5ad(H5AD)
    ad.var_names_make_unique()
    if "count" in ad.layers:          # X 是 log 化的;还原成原始计数喂给管线
        ad.X = ad.layers["count"].copy()
    ad.obs["layer"] = ad.obs[ANNCOL].astype(str)
    return ad

# Stereo 专用建图(只改图,其余与 DLPFC 完全一致)
def embed_STAGATE_knn(ad_raw, seed, k_cutoff, n_top):
    set_seed(seed); ad = ad_raw.copy()
    sc.pp.highly_variable_genes(ad, flavor="seurat_v3", n_top_genes=n_top)
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    STAGATE_pyG.Cal_Spatial_Net(ad, model="KNN", k_cutoff=k_cutoff)
    STAGATE_pyG.Stats_Spatial_Net(ad)
    ad = STAGATE_pyG.train_STAGATE(ad, random_seed=seed)
    return ad.obsm["STAGATE"]

def embed_GraphST_stereo(ad_raw, seed, device):
    set_seed(seed)
    from GraphST import GraphST
    ad = ad_raw.copy()
    model = GraphST.GraphST(ad, datatype="Stereo", device=device, random_seed=seed)
    ad = model.train()
    key = "emb" if "emb" in ad.obsm else ("emb_pca" if "emb_pca" in ad.obsm else None)
    return np.asarray(ad.obsm[key])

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
    ad_raw = load_mosta()
    ann = ad_raw.obs["layer"]; mask = ann.notna().values & (ann.values != "nan")
    coords = np.asarray(ad_raw.obsm["spatial"], dtype=float)
    TRUE_K = int(ann[mask].nunique())
    print(f"MOSTA loaded: {ad_raw.shape} | annotated {int(mask.sum())}/{ad_raw.n_obs} | true_K={TRUE_K}")
    for m in methods:
        for sd in seeds:
            outf = f"{OUT}/{m}_{SECID}_seed{sd}.npz"
            if os.path.exists(outf): print("skip", outf); continue
            try:
                if   m=="GraphST": emb = embed_GraphST_stereo(ad_raw, sd, device)
                elif m=="STAGATE": emb = embed_STAGATE_knn(ad_raw, sd, K_CUTOFF, NTOP)
                else:              emb = embed_PCA(ad_raw, sd, NTOP)
                labels_byK={}; rows=[]
                for K in range(KMIN, KMAX+1):
                    lab = cluster_emb(emb, K, sd)
                    ari = adjusted_rand_score(ann[mask], lab[mask])
                    nmi = normalized_mutual_info_score(ann[mask], lab[mask])
                    labels_byK[str(K)] = lab; rows.append([m,SECID,sd,K,TRUE_K,round(ari,4),round(nmi,4)])
                    print(f"{m} MOSTA seed{sd} K={K} ARI={ari:.4f}")
                np.savez_compressed(outf, embedding=emb, coords=coords, mask=mask, true_K=TRUE_K,
                                    annotation=ann.values.astype(str),
                                    **{f"labels_K{k}":v for k,v in labels_byK.items()})
                with open(csvp,"a",newline="") as fh:
                    w=csv.writer(fh); [w.writerow(r) for r in rows]
            except Exception as e:
                print(f"!! FAILED {m} MOSTA seed{sd}: {repr(e)}")
    print("=== MOSTA FREEZE DONE ===")

if __name__ == "__main__":
    main()
