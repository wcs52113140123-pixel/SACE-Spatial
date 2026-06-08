import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

DS=[("DLPFC","audit_out/audit_long.csv"),
    ("BRCA","audit_brca/audit_long.csv"),
    ("MOSTA","audit_mosta/audit_long.csv")]
METHODS=["STAGATE","GraphST","PCA"]; SELCRIT=["SACE_trade","silhouette","davies_bouldin"]
RNG=np.random.RandomState(0)
def boot(x,B=2000):
    x=np.asarray(x,float)
    if len(x)==0: return (np.nan,np.nan)
    m=[RNG.choice(x,len(x),replace=True).mean() for _ in range(B)]
    return (np.percentile(m,2.5),np.percentile(m,97.5))

df=pd.concat([pd.read_csv(p).assign(dataset=n) for n,p in DS],ignore_index=True)
perK=df[df["kind"]=="perK"].copy()
sel=df[df["criterion"].notna()&(df["criterion"]!="")].copy()
for c in ["ari","oracle_gap","dK"]: sel[c]=sel[c].astype(float)

# ---- F1: oracle-K dependence (1x3) ----
col={"STAGATE":"tab:green","GraphST":"tab:blue","PCA":"tab:orange"}
fig,ax=plt.subplots(1,3,figsize=(15,4.2))
for a,(name,_) in zip(ax,DS):
    sub=perK[perK.dataset==name]
    for me in METHODS:
        g=sub[sub.method==me].groupby("offset").ari.agg(["mean","std"]).reset_index()
        a.plot(g.offset,g["mean"],"-o",ms=3,color=col[me],label=me)
        a.fill_between(g.offset,g["mean"]-g["std"],g["mean"]+g["std"],color=col[me],alpha=0.15)
    a.axvline(0,ls="--",c="gray"); a.set_title(name); a.set_xlabel("K offset from true K")
    a.set_ylabel("ARI"); a.set_ylim(0,None)
ax[0].legend(); plt.tight_layout(); plt.savefig("F1_oracleK_3panel.png",dpi=160); plt.close()

# ---- T1 + stats ----
t1=[]
for name,_ in DS:
    for me in METHODS:
        s=sel[(sel.dataset==name)&(sel.method==me)]
        for crit in ["oracle"]+SELCRIT:
            c=s[s.criterion==crit]
            if len(c)==0: continue
            lo,hi=boot(c.oracle_gap.values); p_sil=p_db=np.nan
            if crit=="SACE_trade":
                for other,which in [("silhouette","sil"),("davies_bouldin","db")]:
                    mg=c[["section","seed","oracle_gap"]].merge(
                       s[s.criterion==other][["section","seed","oracle_gap"]],
                       on=["section","seed"],suffixes=("_s","_o"))
                    pv=np.nan
                    if len(mg)>=6 and np.any((mg.oracle_gap_s-mg.oracle_gap_o)!=0):
                        try: pv=wilcoxon(mg.oracle_gap_s,mg.oracle_gap_o).pvalue
                        except Exception: pv=np.nan
                    p_sil,p_db=(pv,p_db) if which=="sil" else (p_sil,pv)
            t1.append(dict(dataset=name,method=me,criterion=crit,n=len(c),
                ari=round(c.ari.mean(),3),ari_std=round(c.ari.std(),3),
                gap=round(c.oracle_gap.mean(),3),gap_lo=round(lo,3),gap_hi=round(hi,3),
                absdK=round(c.dK.abs().mean(),2),
                p_vs_sil=(round(p_sil,4) if p_sil==p_sil else np.nan),
                p_vs_db=(round(p_db,4) if p_db==p_db else np.nan)))
T1=pd.DataFrame(t1); T1.to_csv("T1_main.csv",index=False)
pd.set_option("display.width",220,"display.max_columns",30)
print("==== T1 main ===="); print(T1.to_string(index=False))

# ---- F2: oracle_gap bars + 95% CI ----
cc={"SACE_trade":"tab:green","silhouette":"tab:red","davies_bouldin":"tab:purple"}
fig,ax=plt.subplots(1,3,figsize=(15,4.2))
for a,(name,_) in zip(ax,DS):
    x=np.arange(len(METHODS)); w=0.25
    for j,crit in enumerate(SELCRIT):
        ms=[];el=[];eh=[]
        for me in METHODS:
            c=sel[(sel.dataset==name)&(sel.method==me)&(sel.criterion==crit)]
            m=c.oracle_gap.mean(); lo,hi=boot(c.oracle_gap.values)
            ms.append(m); el.append(m-lo); eh.append(hi-m)
        a.bar(x+(j-1)*w,ms,w,yerr=[el,eh],capsize=3,color=cc[crit],label=crit)
    a.axhline(0,c="k",lw=0.8); a.set_xticks(x); a.set_xticklabels(METHODS)
    a.set_title(name); a.set_ylabel("oracle_gap (lower=better)")
ax[0].legend(); plt.tight_layout(); plt.savefig("F2_gap_bars.png",dpi=160); plt.close()

# ---- BRCA ranking highlight ----
b=sel[sel.dataset=="BRCA"]
oa=b[b.criterion=="oracle"].groupby("method").ari.mean()
sa=b[b.criterion=="SACE_trade"].groupby("method").ari.mean()
R=pd.DataFrame({"oracleK_ARI":oa.round(3),"oracleK_rank":oa.rank(ascending=False).astype(int),
                "SACEtrade_ARI":sa.round(3),"SACEtrade_rank":sa.rank(ascending=False).astype(int)})
print("\n==== BRCA ranking: oracle-K vs SACE_trade-K ===="); print(R)
print("\nsaved: F1_oracleK_3panel.png, F2_gap_bars.png, T1_main.csv")
