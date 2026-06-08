import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from ieee_style import COL1,COL2,METHOD,SELECTOR,DATASETS,METHODS
os.makedirs("paper/figs",exist_ok=True); RNG=np.random.RandomState(0)
def boot(x,B=2000):
    x=np.asarray(x,float)
    if len(x)<2: return (x.mean() if len(x) else np.nan,)*2
    m=[RNG.choice(x,len(x),replace=True).mean() for _ in range(B)]
    return np.percentile(m,2.5),np.percentile(m,97.5)
def save(fig,name): fig.savefig(f"paper/figs/{name}.pdf"); fig.savefig(f"paper/figs/{name}.png",dpi=600); plt.close(fig)

# Fig 2: oracle-K dependence
fig,axes=plt.subplots(1,3,figsize=(COL2,2.25))
for ax,(name,path) in zip(axes,DATASETS):
    per=pd.read_csv(path); per=per[per["kind"]=="perK"]
    for me in METHODS:
        c,mk,ls=METHOD[me]
        g=per[per.method==me].groupby("offset").ari.agg(["mean","std"]).reset_index()
        ax.plot(g.offset,g["mean"],marker=mk,ls=ls,color=c,markevery=2,label=me)
        ax.fill_between(g.offset,g["mean"]-g["std"],g["mean"]+g["std"],color=c,alpha=0.12,lw=0)
    ax.axvline(0,ls=(0,(4,3)),c="0.45",lw=0.8); ax.set_xlabel(r"$K-K^\star$"); ax.set_ylim(0,None)
axes[0].set_ylabel("ARI")
for ax,l,t in zip(axes,"abc",["DLPFC","BRCA","MOSTA"]): ax.set_title(f"({l}) {t}")
h,lb=axes[0].get_legend_handles_labels(); fig.legend(h,lb,loc="upper center",ncol=3,bbox_to_anchor=(0.5,1.07))
fig.tight_layout(); save(fig,"fig_oracleK")

# Fig 3: oracle gap by selector
sels=["SACE_trade","silhouette","davies_bouldin"]
fig,axes=plt.subplots(1,3,figsize=(COL2,2.25))
for ax,(name,path) in zip(axes,DATASETS):
    sel=pd.read_csv(path); sel=sel[sel.criterion.isin(sels)]; x=np.arange(len(METHODS)); w=0.26
    for j,s in enumerate(sels):
        col,hatch,lab=SELECTOR[s]; ms=[];el=[];eh=[]
        for me in METHODS:
            v=sel[(sel.method==me)&(sel.criterion==s)].oracle_gap.astype(float).values
            m=v.mean(); lo,hi=boot(v); ms.append(m); el.append(max(m-lo,0)); eh.append(max(hi-m,0))
        fc= col if s=="SACE_trade" else "white"; ec="0.7" if s=="SACE_trade" else "0.2"
        ax.bar(x+(j-1)*w,ms,w,yerr=[el,eh],capsize=2,facecolor=fc,edgecolor=col,hatch=hatch,
               lw=0.8,error_kw=dict(lw=0.7,ecolor=ec),label=lab)
    ax.axhline(0,c="k",lw=0.6); ax.set_xticks(x); ax.set_xticklabels(METHODS)
for ax,l,t in zip(axes,"abc",["DLPFC","BRCA","MOSTA"]): ax.set_title(f"({l}) {t}")
axes[0].set_ylabel("oracle gap (lower is better)")
h,lb=axes[0].get_legend_handles_labels(); fig.legend(h,lb,loc="upper center",ncol=3,bbox_to_anchor=(0.5,1.07))
fig.tight_layout(); save(fig,"fig_gap")

# Fig 4: BRCA ranking slopegraph
d=pd.read_csv("audit_brca/audit_long.csv"); d=d[d.criterion.isin(["oracle","SACE_trade"])]
oa=d[d.criterion=="oracle"].groupby("method").ari.apply(lambda s:s.astype(float).mean())
sa=d[d.criterion=="SACE_trade"].groupby("method").ari.apply(lambda s:s.astype(float).mean())
fig,ax=plt.subplots(figsize=(COL1,2.7))
for me in METHODS:
    c,_,_=METHOD[me]
    ax.plot([0,1],[oa[me],sa[me]],marker="o",color=c,ms=4,lw=1.6,label=me)
    ax.annotate(f"{oa[me]:.3f}",(0,oa[me]),xytext=(-3,0),textcoords="offset points",ha="right",va="center",color=c)
    ax.annotate(f"{sa[me]:.3f}",(1,sa[me]),xytext=(3,0),textcoords="offset points",ha="left",va="center",color=c)
ax.set_xticks([0,1]); ax.set_xticklabels([r"Oracle $K{=}20$","SACE\n(label-free)"])
ax.set_xlim(-0.5,1.5); ax.set_ylabel("BRCA ARI"); ax.set_title("Ranking under oracle-$K$ vs.\\ SACE")
ax.legend(loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.02))
fig.tight_layout(); save(fig,"fig_brca_ranking")

# Fig 1: schematic
def box(ax,x,y,w,h,t,fc):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.02,rounding_size=0.06",fc=fc,ec="0.3",lw=0.8))
    ax.text(x,y,t,ha="center",va="center",fontsize=7)
def ar(ax,p,q,color="0.3",ls="-"):
    ax.annotate("",xy=q,xytext=p,arrowprops=dict(arrowstyle="-|>",lw=0.9,color=color,ls=ls,shrinkA=2,shrinkB=2))
fig,ax=plt.subplots(figsize=(COL2,2.55)); ax.set_xlim(0,10); ax.set_ylim(0,5.6); ax.axis("off")
ax.text(0.0,5.3,r"(a) Standard oracle-$K$ evaluation",fontsize=8,style="italic")
ys=4.25
box(ax,1.1,ys,1.5,0.7,"ST data\n$(X,\\mathrm{coords})$","#f0f0f0"); box(ax,3.4,ys,1.5,0.7,"Method\nembedding $Z$","#f0f0f0")
box(ax,5.7,ys,1.4,0.7,"Cluster\nat $K$","#f0f0f0"); box(ax,8.0,ys,1.7,0.7,"$\\mathrm{ARI}(C_K,Y)$","#f0f0f0")
for p,q in [((1.85,ys),(2.65,ys)),((4.15,ys),(5.0,ys)),((6.4,ys),(7.15,ys))]: ar(ax,p,q)
box(ax,5.7,3.0,2.9,0.82,"$K{=}K^\\star{=}|\\mathrm{unique}(Y)|$\n(derived from labels)","#fde8e8")
ar(ax,(5.7,3.41),(5.7,3.9),color="#c0392b",ls=(0,(3,2)))
ax.text(0.0,2.3,r"(b) SACE (proposed, label-free)",fontsize=8,style="italic")
yb=1.2
box(ax,1.1,yb,1.3,0.7,"embedding\n$Z$","#e8f0fb"); box(ax,3.2,yb,1.7,0.7,"cluster $K\\in$\n$\\{K_{\\min}..K_{\\max}\\}$","#e8f0fb")
box(ax,5.6,yb+0.75,1.8,0.6,"$\\hat S(K)$ separation","#e8f0fb"); box(ax,5.6,yb-0.75,1.8,0.6,"$\\hat H(K)$ coherence","#e8f0fb")
box(ax,7.9,yb,1.6,0.7,"$\\alpha\\hat S{+}(1{-}\\alpha)\\hat H$","#e8f0fb"); box(ax,9.55,yb,0.8,0.7,"$\\hat K$","#cfe3f7")
ar(ax,(1.75,yb),(2.35,yb)); ar(ax,(4.05,yb),(4.7,yb+0.45)); ar(ax,(4.05,yb),(4.7,yb-0.45))
ar(ax,(6.5,yb+0.55),(7.1,yb+0.18)); ar(ax,(6.5,yb-0.55),(7.1,yb-0.18)); ar(ax,(8.7,yb),(9.15,yb))
fig.tight_layout(); save(fig,"fig_schematic")
print("figs:",sorted(os.listdir("paper/figs")))
