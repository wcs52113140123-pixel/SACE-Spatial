import warnings; warnings.filterwarnings("ignore")
import glob, re, numpy as np, pandas as pd, scanpy as sc
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
def coh(coords,lab,k):
    nn=NearestNeighbors(n_neighbors=k+1).fit(coords)
    idx=nn.kneighbors(coords,return_distance=False)[:,1:]
    return float((lab[idx]==lab[:,None]).mean())
def mm(d,Ks):
    v=np.array([d[K] for K in Ks]); lo,hi=v.min(),v.max()
    return {K:(d[K]-lo)/(hi-lo+1e-9) for K in Ks}
_cc={}
def coords_dlpfc(sec):
    if sec not in _cc:
        ad=sc.read_visium(path=f"data/DLPFC12/{sec}",count_file=f"{sec}_filtered_feature_bc_matrix.h5")
        ad.var_names_make_unique(); _cc[sec]=np.asarray(ad.obsm["spatial"],float)
    return _cc[sec]
DS={"dlpfc":"data/baseline_frozen","brca":"data/baseline_frozen_brca","mosta":"data/baseline_frozen_mosta"}
NN=[3,6,12,24]; A=0.5; rng=np.random.RandomState(0); rows=[]
for ds,fr in DS.items():
    for f in sorted(glob.glob(f"{fr}/*_seed*.npz")):
        m=re.match(r".*/([A-Za-z]+)_(\w+)_seed(\d+)\.npz",f); meth,sec,seed=m.group(1),m.group(2),int(m.group(3))
        z=np.load(f,allow_pickle=True); emb=z["embedding"]; mask=z["mask"]; ann=z["annotation"]; tK=int(z["true_K"])
        coords=z["coords"] if "coords" in z.files else coords_dlpfc(sec)
        Ks=sorted(int(k[8:]) for k in z.files if k.startswith("labels_K"))
        n=emb.shape[0]; samp=rng.choice(n,size=min(1500,n),replace=False); sep={}; ari={}
        for K in Ks:
            lab=z[f"labels_K{K}"]; ari[K]=adjusted_rand_score(ann[mask],lab[mask])
            sep[K]=silhouette_score(emb[samp],lab[samp]) if len(np.unique(lab))>1 else -1.0
        sn=mm(sep,Ks); ariO=ari[tK]
        for k in NN:
            cohd={K:(coh(coords,z[f"labels_K{K}"],k) if len(np.unique(z[f"labels_K{K}"]))>1 else 0.0) for K in Ks}
            cn=mm(cohd,Ks); Ksel=max(Ks,key=lambda K:A*sn[K]+(1-A)*cn[K])
            rows.append([ds,meth,seed,k,Ksel-tK,ariO-ari[Ksel]])
t=pd.DataFrame(rows,columns=["dataset","method","seed","nn","dK","gap"])
piv=t.groupby(["dataset","method","nn"]).gap.mean().reset_index().pivot_table(index=["dataset","method"],columns="nn",values="gap")
print("=== SACE(α=0.5) oracle_gap by spatial-neighbor count k ==="); print(piv.round(3))
print("\nworst-case gap per k:"); print(piv.max(axis=0).round(3))
print("mean |gap| per k:"); print(piv.abs().mean(axis=0).round(3))
t.to_csv("nn_sweep_long.csv",index=False); print("\nsaved nn_sweep_long.csv")
