import glob, re, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, anndata as ad, STAGATE_pyG, pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
SEEDS={0}   # 代表性子集:seed0 -> 3方法×12切片=36 拟合
def Xproc(emb):
    d=min(30,emb.shape[1]); return StandardScaler().fit_transform(PCA(n_components=d,random_state=0).fit_transform(np.asarray(emb,float)))
files=[f for f in sorted(glob.glob("data/baseline_frozen/*_seed*.npz")) if int(re.search(r"seed(\d+)",f).group(1)) in SEEDS]
print(f"{len(files)} files (seeds={SEEDS})",flush=True)
rows=[]
for i,f in enumerate(files):
    m=re.match(r".*/([A-Za-z]+)_(\d+)_seed(\d+)\.npz",f); method,sec,seed=m.group(1),int(m.group(2)),int(m.group(3))
    try:
        z=np.load(f,allow_pickle=True); emb=z["embedding"]; mask=z["mask"]; ann=z["annotation"]; tK=int(z["true_K"])
        X=Xproc(emb); t=time.time()
        a=ad.AnnData(np.zeros((len(X),1),dtype=float)); a.obs_names=[str(j) for j in range(len(X))]; a.obsm["Z"]=X
        a=STAGATE_pyG.mclust_R(a,used_obsm="Z",num_cluster=tK,random_seed=seed)
        mc=np.asarray(a.obs["mclust"]).astype(int); gmm=z[f"labels_K{tK}"].astype(int)
        rows.append([method,sec,seed,adjusted_rand_score(ann[mask],gmm[mask]),adjusted_rand_score(ann[mask],mc[mask])])
        print(f"[{i+1}/{len(files)}] {method} {sec} GMM={rows[-1][3]:.4f} mclust={rows[-1][4]:.4f} ({time.time()-t:.0f}s)",flush=True)
    except Exception as e:
        print(f"!! FAILED {f}: {repr(e)}",flush=True)
df=pd.DataFrame(rows,columns=["method","section","seed","ARI_GMM","ARI_mclust"]); df.to_csv("audit_out/xcheck_mclust.csv",index=False)
print(df.groupby("method")[["ARI_GMM","ARI_mclust"]].agg(["mean","std"]))
print("mean |GMM-mclust| =",(df.ARI_GMM-df.ARI_mclust).abs().mean())
