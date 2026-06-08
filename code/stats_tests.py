import pandas as pd, numpy as np
from scipy.stats import wilcoxon, kendalltau
df=pd.read_csv("audit_out/audit_long.csv")
sel=df[df.kind=="select"].pivot_table(index=["method","section","seed"],columns="criterion",values="ari").reset_index()
def boot_ci(x,n=2000):
    x=np.asarray(x); bs=[np.mean(np.random.choice(x,len(x),replace=True)) for _ in range(n)]; return np.percentile(bs,[2.5,97.5])
print("=== mean ARI + 95% bootstrap CI ===")
for m,g in sel.groupby("method"):
    for c in [x for x in ["oracle","SACE","silhouette","davies_bouldin"] if x in g]:
        lo,hi=boot_ci(g[c].dropna()); print(f"{m:9s} {c:14s} {g[c].mean():.4f}  CI[{lo:.4f},{hi:.4f}]")
print("\n=== paired Wilcoxon (across section×seed) ===")
for m,g in sel.groupby("method"):
    for a,b in [("oracle","SACE"),("SACE","silhouette"),("SACE","davies_bouldin")]:
        if a in g and b in g:
            d=g[[a,b]].dropna()
            if len(d)>=6:
                st,p=wilcoxon(d[a],d[b]); print(f"{m:9s} {a} vs {b}: median Δ={(d[a]-d[b]).median():+.4f}, p={p:.4g}, n={len(d)}")
print("\n=== ranking shift oracle vs SACE (Kendall tau) ===")
piv=sel.groupby("method")[["oracle","SACE"]].mean()
tau,p=kendalltau(piv["oracle"].rank(ascending=False),piv["SACE"].rank(ascending=False))
print(piv.assign(rank_oracle=piv.oracle.rank(ascending=False),rank_SACE=piv.SACE.rank(ascending=False))); print(f"Kendall tau={tau:.3f}, p={p:.4g}")
print("\n=== seed inflation @ oracle-K (best-of-seeds − mean) ===")
pk=df[(df.kind=="perK")]; pk=pk[pk.K==pk.true_K]
inf=pk.groupby(["method","section"]).ari.agg(["max","mean"]); inf["inflation"]=inf["max"]-inf["mean"]
print(inf.groupby(level=0).inflation.agg(["mean","max"]))
