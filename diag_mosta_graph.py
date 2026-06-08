import warnings; warnings.filterwarnings("ignore")
import numpy as np, scanpy as sc, torch
from sklearn.metrics import adjusted_rand_score
import STAGATE_pyG
from freeze_baselines import cluster_emb, set_seed, embed_PCA

H5AD="data/MOSTA/E9.5_E1S1.MOSTA.h5ad"; NTOP=3000; SEED=0
Ks=[6,8,10,12,14,16,18]

def load():
    ad=sc.read_h5ad(H5AD); ad.var_names_make_unique()
    if "count" in ad.layers: ad.X=ad.layers["count"].copy()
    ad.obs["layer"]=ad.obs["annotation"].astype(str)
    return ad

def stagate_knn(ad_raw, seed, k):
    set_seed(seed); ad=ad_raw.copy()
    sc.pp.highly_variable_genes(ad, flavor="seurat_v3", n_top_genes=NTOP)
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    STAGATE_pyG.Cal_Spatial_Net(ad, model="KNN", k_cutoff=k)
    ad=STAGATE_pyG.train_STAGATE(ad, random_seed=seed)
    return ad.obsm["STAGATE"]

ad=load(); ann=ad.obs["layer"]; mask=ann.notna().values & (ann.values!="nan")
def ari_at(emb,K):
    lab=cluster_emb(emb,K,SEED); return adjusted_rand_score(ann[mask],lab[mask])

print("PCA baseline (seed0):")
pemb=embed_PCA(ad, SEED, NTOP)
prow={K:ari_at(pemb,K) for K in Ks}
print("  ", {K:round(prow[K],3) for K in Ks}, "| @K12 =", round(prow[12],3))

print("\nSTAGATE vs graph density (KNN k):")
print(f"{'k':>4} | " + " ".join(f'K{K:>2}' for K in Ks) + " |  peakK peakARI  @K12")
for k in [6,12,18,24]:
    emb=stagate_knn(ad, SEED, k)
    row={K:ari_at(emb,K) for K in Ks}
    pk=max(Ks,key=lambda K:row[K])
    print(f"{k:>4} | " + " ".join(f'{row[K]:.2f}' for K in Ks) + f" |  {pk:>4} {row[pk]:.3f}   {row[12]:.3f}")
