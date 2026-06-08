import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from ieee_style import COL1,COL2,METHOD,DATASETS,METHODS
RNG=np.random.RandomState(0)
SEL=[("SACE_trade","#000000",None,"SACE"),
     ("silhouette","#D55E00","//","Silhouette"),
     ("davies_bouldin","#CC79A7","xx","Davies-Bouldin")]   # 单连字符
def boot(x,B=2000):
    x=np.asarray(x,float)
    if len(x)<2: return (x.mean() if len(x) else np.nan,)*2
    m=[RNG.choice(x,len(x),replace=True).mean() for _ in range(B)]
    return np.percentile(m,2.5),np.percentile(m,97.5)
def save(fig,n): fig.savefig(f"paper/figs/{n}.pdf"); fig.savefig(f"paper/figs/{n}.png",dpi=600); plt.close(fig)

# Fig 3 (gap) — 仅修连字符
fig,axes=plt.subplots(1,3,figsize=(COL2,2.25))
for ax,(name,path) in zip(axes,DATASETS):
    sel=pd.read_csv(path); x=np.arange(len(METHODS)); w=0.26
    for j,(s,col,hatch,lab) in enumerate(SEL):
        ms=[];el=[];eh=[]
        for me in METHODS:
            v=sel[(sel.method==me)&(sel.criterion==s)].oracle_gap.astype(float).values
            m=v.mean(); lo,hi=boot(v); ms.append(m); el.append(max(m-lo,0)); eh.append(max(hi-m,0))
        fc=col if s=="SACE_trade" else "white"; ec="0.6" if s=="SACE_trade" else "0.25"
        ax.bar(x+(j-1)*w,ms,w,yerr=[el,eh],capsize=2,facecolor=fc,edgecolor=col,hatch=hatch,
               lw=0.8,error_kw=dict(lw=0.7,ecolor=ec),label=lab)
    ax.axhline(0,c="k",lw=0.6); ax.set_xticks(x); ax.set_xticklabels(METHODS)
for ax,l,t in zip(axes,"abc",["DLPFC","BRCA","MOSTA"]): ax.set_title(f"({l}) {t}")
axes[0].set_ylabel("oracle gap (lower is better)")
h,lb=axes[0].get_legend_handles_labels(); fig.legend(h,lb,loc="upper center",ncol=3,bbox_to_anchor=(0.5,1.07))
fig.tight_layout(); save(fig,"fig_gap")

# Fig 4 (BRCA ranking) — 去图例、端点直接标方法名+值、修标题、留白
d=pd.read_csv("audit_brca/audit_long.csv"); d=d[d.criterion.isin(["oracle","SACE_trade"])]
oa=d[d.criterion=="oracle"].groupby("method").ari.apply(lambda s:s.astype(float).mean())
sa=d[d.criterion=="SACE_trade"].groupby("method").ari.apply(lambda s:s.astype(float).mean())
fig,ax=plt.subplots(figsize=(COL1,2.7))
for me in METHODS:
    c,_,_=METHOD[me]
    ax.plot([0,1],[oa[me],sa[me]],marker="o",color=c,ms=4.5,lw=1.8)
    ax.annotate(f"{oa[me]:.3f}",(0,oa[me]),xytext=(-4,0),textcoords="offset points",
                ha="right",va="center",color=c,fontsize=7)
    ax.annotate(f"{me} {sa[me]:.3f}",(1,sa[me]),xytext=(5,0),textcoords="offset points",
                ha="left",va="center",color=c,fontsize=7)
ax.set_xticks([0,1]); ax.set_xticklabels([r"Oracle $K{=}20$","SACE\n(label-free)"])
lo=min(oa.min(),sa.min()); hi=max(oa.max(),sa.max()); pad=(hi-lo)*0.20
ax.set_xlim(-0.65,1.85); ax.set_ylim(lo-pad,hi+pad)
ax.set_ylabel("BRCA ARI"); ax.set_title(r"Ranking: oracle-$K$ vs. label-free")
ax.spines["bottom"].set_visible(True)
fig.tight_layout(); save(fig,"fig_brca_ranking")
print("re-saved: fig_gap, fig_brca_ranking")
