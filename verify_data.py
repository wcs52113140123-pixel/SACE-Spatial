import os, glob, warnings
warnings.filterwarnings("ignore")
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import STAGATE_pyG

SEC = "151673"
DDIR = f"data/DLPFC12/{SEC}"

# 1) 表达 + 空间坐标(标准 10x)
adata = sc.read_visium(path=DDIR, count_file=f"{SEC}_filtered_feature_bc_matrix.h5")
adata.var_names_make_unique()
print("loaded:", adata.shape, "| spatial in obsm:", "spatial" in adata.obsm)

# 2) 从 gt/layered/*_barcodes.txt 构建专家层标注
gt = {}
for f in glob.glob(os.path.join(DDIR, "gt", "layered", f"{SEC}_*_barcodes.txt")):
    label = os.path.basename(f).replace(f"{SEC}_", "").replace("_barcodes.txt", "")  # L1..L6, WM
    for b in open(f):
        b = b.strip()
        if b:
            gt[b] = label
adata.obs["layer"] = adata.obs_names.map(gt)
n_ann = adata.obs["layer"].notna().sum()
K = int(adata.obs["layer"].dropna().nunique())
print(f"annotated spots: {n_ann}/{adata.n_obs} | n_layers(K)={K}")
assert n_ann > 0, "标注没对上 barcode —— 检查 barcode 格式"

# 3) 预处理(STAGATE 教程)
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# 4) 官方 STAGATE
STAGATE_pyG.Cal_Spatial_Net(adata, rad_cutoff=150)
STAGATE_pyG.Stats_Spatial_Net(adata)          # 打印平均邻居数(正常≈6)
adata = STAGATE_pyG.train_STAGATE(adata)

# 5) oracle-K 下 mclust 聚类
adata = STAGATE_pyG.mclust_R(adata, used_obsm="STAGATE", num_cluster=K)

# 6) 对独立专家标注算 ARI/NMI(仅在有标注的 spot 上)
sub = adata[adata.obs["layer"].notna()]
ari = adjusted_rand_score(sub.obs["layer"], sub.obs["mclust"])
nmi = normalized_mutual_info_score(sub.obs["layer"], sub.obs["mclust"])
print(f"[VERIFY] {SEC} | K={K} | official STAGATE ARI={ari:.4f} NMI={nmi:.4f}")
print(">>> 链路 OK <<<" if ari > 0.40 else ">>> ARI 偏低,需排查加载/邻居图 <<<")
