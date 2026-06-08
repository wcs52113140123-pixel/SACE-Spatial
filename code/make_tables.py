import glob,re,os,numpy as np,pandas as pd
os.makedirs("paper/tables",exist_ok=True)
# Table I
FROZ=[("DLPFC","Visium (10x)","data/baseline_frozen"),("BRCA","Visium (10x)","data/baseline_frozen_brca"),
      ("MOSTA","Stereo-seq","data/baseline_frozen_mosta")]
L=[r"\begin{table}[t]\centering",
   r"\caption{Datasets and protocol. Five seeds per (section, method); uniform GMM clustering on frozen official embeddings.}",
   r"\label{tab:datasets}",r"\begin{tabular}{lccccc}",r"\toprule",
   r"Dataset & Platform & \#Sec. & \#Spots & $K^\star$ & $K$ sweep \\",r"\midrule"]
for name,plat,fr in FROZ:
    secs=set(); seeds=set(); sp=[]; tks=set(); kr=None
    for f in glob.glob(f"{fr}/*_seed*.npz"):
        m=re.match(r".*/([A-Za-z]+)_(\w+)_seed(\d+)\.npz",f); secs.add(m.group(2)); seeds.add(int(m.group(3)))
        z=np.load(f,allow_pickle=True); sp.append(int(z["mask"].shape[0])); tks.add(int(z["true_K"]))
        kk=[int(k[8:]) for k in z.files if k.startswith("labels_K")]; kr=(min(kk),max(kk))
    spmin,spmax=min(sp),max(sp); sps=f"{spmin:,}" if spmin==spmax else f"{spmin:,}--{spmax:,}"
    L.append(rf"{name} & {plat} & {len(secs)} & {sps} & {','.join(map(str,sorted(tks)))} & {kr[0]}--{kr[1]} \\")
L+=[r"\bottomrule",r"\end{tabular}",r"\end{table}"]; open("paper/tables/tab_datasets.tex","w").write("\n".join(L))
# Table II
T=pd.read_csv("T1_main.csv")
def gv(ds,me,cr,col):
    r=T[(T.dataset==ds)&(T.method==me)&(T.criterion==cr)]; return r[col].values[0] if len(r) else np.nan
def gf(v,b=False): s=f"{v:+.3f}"; return (r"\textbf{"+s+"}") if b else s
def pf(p): return "--" if p!=p else (r"$<$0.001" if p<0.001 else f"{p:.3f}")
L=[r"\begin{table}[t]\centering",
   r"\caption{Label-free $K$ selection vs.\ the oracle. $\Delta$: oracle gap (oracle ARI $-$ selected ARI, lower better); $|dK|{=}$mean$|\hat K-K^\star|$; $p$: paired Wilcoxon SACE vs.\ silhouette ($n{=}60$ on DLPFC; single-section sets $n{=}5$, see 95\% CI in text). Best (smallest $|\Delta|$) per row in bold.}",
   r"\label{tab:main}",r"\setlength{\tabcolsep}{4pt}",r"\begin{tabular}{llccccc}",r"\toprule",
   r"Data & Method & Oracle ARI & SACE $\Delta$ ($|dK|$) & Sil.\ $\Delta$ & DB $\Delta$ & $p$ \\",r"\midrule"]
for ds in ["DLPFC","BRCA","MOSTA"]:
    for i,me in enumerate(["STAGATE","GraphST","PCA"]):
        oa=gv(ds,me,"oracle","ari"); osd=gv(ds,me,"oracle","ari_std")
        sg=gv(ds,me,"SACE_trade","gap"); dk=gv(ds,me,"SACE_trade","absdK")
        sil=gv(ds,me,"silhouette","gap"); db=gv(ds,me,"davies_bouldin","gap"); p=gv(ds,me,"SACE_trade","p_vs_sil")
        best=min(abs(sg),abs(sil),abs(db))
        L.append(rf"{ds if i==0 else ''} & {me} & {oa:.3f}$\pm${osd:.3f} & {gf(sg,abs(sg)==best)} ({dk:.1f}) & {gf(sil)} & {gf(db)} & {pf(p)} \\")
    if ds!="MOSTA": L.append(r"\midrule")
L+=[r"\bottomrule",r"\end{tabular}",r"\end{table}"]; open("paper/tables/tab_main.tex","w").write("\n".join(L))
# Table III
rows=[]
for f in glob.glob("audit_*_a*/summary.csv"):
    a=float(re.match(r"audit_\w+?_a([0-9.]+)/summary.csv",f).group(1))
    d=pd.read_csv(f); 
    for _,r in d[d.criterion=="SACE_trade"].iterrows(): rows.append([a,r.gap_mean])
A=pd.DataFrame(rows,columns=["alpha","gap"])
S=A.groupby("alpha").gap.agg(worst="max",meanabs=lambda s:s.abs().mean()).reset_index().sort_values("alpha")
L=[r"\begin{table}[t]\centering",
   r"\caption{Sensitivity to the trade-off weight $\alpha$ (a-priori default $0.5$). Worst-case and mean $|$oracle gap$|$ over all 9 dataset$\times$method cells.}",
   r"\label{tab:alpha}",r"\begin{tabular}{ccc}",r"\toprule",
   r"$\alpha$ & worst-case $\Delta$ & mean $|\Delta|$ \\",r"\midrule"]
for _,r in S.iterrows():
    b=abs(r.alpha-0.5)<1e-6; w=lambda s:(r"\textbf{"+s+"}") if b else s
    L.append(rf"{w(f'{r.alpha:.2f}')} & {w(f'{r.worst:.3f}')} & {w(f'{r.meanabs:.3f}')} \\")
L+=[r"\bottomrule",r"\end{tabular}",r"\end{table}"]; open("paper/tables/tab_alpha.tex","w").write("\n".join(L))
print("tables:",sorted(os.listdir("paper/tables"))); print("\n----- tab_main.tex -----\n"+open("paper/tables/tab_main.tex").read())
