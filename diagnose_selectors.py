import os, glob, re, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scanpy as sc
from sklearn.metrics import (adjusted_rand_score, silhouette_score,
                             davies_bouldin_score, calinski_harabasz_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

FROZEN="data/baseline_frozen"; DDIR="data/DLPFC12"
_cc={}
def coords_of(sec):
    if sec not in _cc:
        ad=sc.read_visium(path=f"{DDIR}/{sec}",count_file=f"{sec}_filtered_feature_bc_matrix.h5")
        ad.var_names_make_unique(); _cc[sec]=np.asarray(ad.obsm["spatial"],float)
    return _cc[sec]
def Xproc(emb):
    d=min(30,emb.shape[1]); X=PCA(n_components=d,random_state=0).fit_transform(np.asarray(emb,float))
    return StandardScaler().fit_transform(X)
def spatial_coh(coords,lab,k=6):
    nn=NearestNeighbors(n_neighbors=k+1).fit(coords); idx=nn.kneighbors(coords,return_distance=False)[:,1:]
    return float((lab[idx]==lab[:,None]).mean())
def null_coh(lab):
    _,c=np.unique(lab,return_counts=True); p=c/c.sum(); return float((p**2).sum())

recs=[]; store={}
for f in sorted(glob.glob(f"{FROZEN}/*_seed*.npz")):
    mm=re.match(r".*/([A-Za-z]+)_(\d+)_seed(\d+)\.npz",f)
    method,sec,seed=mm.group(1),int(mm.group(2)),int(mm.group(3))
    z=np.load(f,allow_pickle=True); emb=z["embedding"]; mask=z["mask"]; ann=z["annotation"]; tK=int(z["true_K"])
    Ks=sorted(int(k[len("labels_K"):]) for k in z.files if k.startswith("labels_K"))
    coords=coords_of(sec); X=Xproc(emb)
    store.setdefault((method,sec),{})[seed]={}
    for K in Ks:
        lab=z[f"labels_K{K}"].astype(int); store[(method,sec)][seed][K]=lab
        u=len(np.unique(lab))
        sil=silhouette_score(X,lab) if u>1 else -1.0
        dbi=davies_bouldin_score(X,lab) if u>1 else 1e9
        chi=calinski_harabasz_score(X,lab) if u>1 else 0.0
        H=spatial_coh(coords,lab); gapH=H-null_coh(lab)
        bic=GaussianMixture(n_components=K,covariance_type="tied",random_state=seed,
                            reg_covar=1e-4,max_iter=200,n_init=1).fit(X).bic(X)
        ari=adjusted_rand_score(ann[mask],lab[mask])
        recs.append(dict(method=method,section=sec,seed=seed,true_K=tK,K=K,
                         sil=sil,db=dbi,chi=chi,H=H,gapH=gapH,bic=bic,ari=ari))
long=pd.DataFrame(recs)

stab=[]
for (method,sec),seeds in store.items():
    sd=sorted(seeds); Ks=sorted(next(iter(seeds.values())).keys())
    for K in Ks:
        labs=[seeds[s][K] for s in sd]
        ar=[adjusted_rand_score(labs[i],labs[j]) for i in range(len(labs)) for j in range(i+1,len(labs))]
        stab.append(dict(method=method,section=sec,K=K,stability=float(np.mean(ar)) if ar else np.nan))
long=long.merge(pd.DataFrame(stab),on=["method","section","K"],how="left")
long.to_csv("audit_out/diag_long.csv",index=False)

SIGS={"sil":"max","db":"min","chi":"max","gapH":"max","bic":"min","stability":"max"}
def pick(g,col,how):
    gg=g.dropna(subset=[col]); return int((gg.loc[gg[col].idxmax()] if how=="max" else gg.loc[gg[col].idxmin()]).K)
rows=[]
for (m,sec,seed),g in long.groupby(["method","section","seed"]):
    tK=int(g.true_K.iloc[0]); ari_at={int(r.K):r.ari for r in g.itertuples()}; oracle=ari_at[tK]
    for sig,how in SIGS.items():
        sk=pick(g,sig,how); rows.append(dict(method=m,section=sec,seed=seed,signal=sig,selK=sk,dK=sk-tK,ari=ari_at[sk],oracle_gap=oracle-ari_at[sk]))
    rows.append(dict(method=m,section=sec,seed=seed,signal="oracle",selK=tK,dK=0,ari=oracle,oracle_gap=0.0))
sel=pd.DataFrame(rows); sel.to_csv("audit_out/diag_select.csv",index=False)

print("\n===== selector diagnostic (mean over method×section×seed, n=180) =====")
agg=sel.groupby("signal").agg(ari=("ari","mean"),gap=("oracle_gap","mean"),
    absdK=("dK",lambda s:s.abs().mean()),signdK=("dK","mean")).sort_values("ari",ascending=False)
for s,r in agg.iterrows():
    print(f"{s:11s} ARI={r.ari:.4f} | oracle_gap={r.gap:+.4f} | |dK|={r.absdK:.2f} | signedΔK={r.signdK:+.2f}")

print("\n===== example per-K curves (STAGATE, mean over seeds) =====")
for sec in [151673,151669,151672]:
    sub=long[(long.method=="STAGATE")&(long.section==sec)].groupby("K").mean(numeric_only=True)
    tK=int(long[long.section==sec].true_K.iloc[0])
    print(f"\n-- section {sec} (trueK={tK}) --")
    print(sub[["sil","gapH","bic","stability","ari"]].round(3).to_string())
