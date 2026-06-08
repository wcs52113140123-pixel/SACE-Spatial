# 🧬 Oracle-K Dependence in Spatial Domain Identification & a Label-Free Spatially-Aware Selector (SACE)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Review](https://img.shields.io/badge/review-double--blind-lightgrey)
![Reproducible](https://img.shields.io/badge/results-frozen%20%26%20reproducible-success)

> 📦 **Anonymized** code and frozen evaluation artifacts accompanying a double-blind submission.
> Author, affiliation, and acknowledgments are withheld until acceptance.

---

## 📖 What this is

Spatial-domain methods are almost always benchmarked while being *handed* the ground-truth number of
domains `K*` (the **oracle K**) — information that is unavailable in real discovery. This repository:

- 📉 **quantifies** how strongly benchmark accuracy depends on that oracle `K`;
- 🧭 introduces **SACE**, a **label-free** K-selector that trades off transcriptional **separation** `Ŝ`
  against spatial **coherence** `Ĥ`; and
- 🔁 ships **every frozen intermediate result**, so all tables and figures reproduce exactly.

Everything runs under a **non-circular protocol** 🧊: embeddings and per-spot cluster labels are frozen
*first*; the selectors then read **only** those frozen artifacts, so no selector can ever tune on the
metric it is judged by.

---

## 🗂️ Repository layout

```
.
├── freeze_baselines.py / freeze_brca.py / freeze_mosta.py   ❄️ build & freeze embeddings
├── run_audit.py                                             🏃 main audit: cluster + score + select
├── nn_sweep.py                                              🔁 neighbor-count ablation
├── diagnose_selectors.py / xcheck_mclust.py                 🔎 selector diagnostics & cross-checks
├── verify_data.py / diag_mosta_graph.py                     🧮 integrity & graph diagnostics
├── make_analysis.py                                         📈 aggregate audits → T1_main.csv
├── make_tables.py / stats_tests.py                          📋 tables & statistics
├── make_figs.py / make_figs_sc.py / make_supp_figs.py       🖼️ main + appendix figures
├── fix_figs.py / ieee_style.py                              🎨 figure post-processing & styling
├── export_supp_data.py                                      🧷 (optional) SACE decomposition + sweeps
├── T1_main.csv  nn_sweep_long.csv                           ⭐ headline result tables
├── audit_*/                                                 🧪 frozen audit outputs (main + ablations)
└── data/baseline_frozen*/metrics.csv                        📊 frozen baseline metrics
```

### 🔧 Scripts — what each one does

| File | Role |
|---|---|
| `freeze_baselines.py` ❄️ | Compute the official **STAGATE** & **GraphST** embeddings plus a 30-component **PCA** baseline for the **DLPFC** sections, and freeze them (with per-spot metrics) to disk. |
| `freeze_brca.py` ❄️ | Same freezing step for the **breast-cancer** section. |
| `freeze_mosta.py` ❄️ | Same freezing step for the **MOSTA** mouse-embryo section. |
| `run_audit.py` 🏃 | **Core audit.** For each dataset × embedding, cluster the frozen embedding with one shared **GMM** (full covariance) over a sweep of `K` and 5 seeds, score **ARI** on annotated spots, and apply the K-selectors (**oracle / SACE / silhouette / Davies–Bouldin**). Writes `audit_*/audit_long.csv` and `summary.csv`. |
| `nn_sweep.py` 🔁 | Re-runs SACE while varying the spatial-coherence neighbor count `k ∈ {3, 6, 12, 24}`. Produces the `audit_*_nn*/` directories and `nn_sweep_long.csv`. |
| `diagnose_selectors.py` 🔎 | Side-by-side diagnostics of each selector's chosen `K` and resulting ARI → `audit_out/diag_*.csv`. |
| `xcheck_mclust.py` ✅ | Cross-checks the Python GMM partitions against R's `mclust` for consistency → `audit_out/xcheck_mclust.csv`. |
| `verify_data.py` 🧮 | Integrity / sanity checks on the frozen artifacts and annotations. |
| `diag_mosta_graph.py` 🧭 | Diagnostics for the MOSTA spatial-neighbor graph. |
| `make_analysis.py` 📈 | Aggregates the raw `audit_long.csv` across sections/seeds into the per-cell summary → `T1_main.csv`. |
| `make_tables.py` 📋 | Renders the paper's result tables from `T1_main.csv`. |
| `stats_tests.py` 📐 | Two-sided **Wilcoxon signed-rank** tests (DLPFC, `n = 60` section×seed pairs) and **bootstrap 95% CIs** (single-section datasets). |
| `make_figs.py` 🖼️ | Main-text figures: oracle-K dependence, oracle gap by selector, ranking distortion, qualitative domain maps. |
| `make_figs_sc.py` 🖼️ | Single-column variants of the main figures. |
| `make_supp_figs.py` 🖼️ | Appendix figure: ARI vs `K − K*` with the full per-run spread. |
| `export_supp_data.py` 🧷 | *(Optional)* recomputes the SACE objective decomposition (`Ŝ`/`Ĥ` per `K`) and the α / neighbor sensitivity sweeps from the frozen labels. |
| `fix_figs.py` 🩹 | Minor post-processing of generated figures. |
| `ieee_style.py` 🎨 | Shared `matplotlib` styling (column widths, fonts, color/marker maps) used by all figure scripts. |

### 🧪 Result directories

| Path | Contents |
|---|---|
| `audit_out/` | **DLPFC** main audit: `audit_long.csv`, `summary.csv`, `diag_long.csv`, `diag_select.csv`, `xcheck_mclust.csv`. |
| `audit_brca/`, `audit_mosta/` | Main audits for the **breast-cancer** and **MOSTA** sections. |
| `audit_{dlpfc,brca,mosta}_a{0.0,0.25,0.5,0.75,1.0}/` | **α-weight ablation** — SACE with the separation/coherence trade-off fixed to each α (paper default = **0.5**). |
| `audit_{dlpfc,brca,mosta}_nn{3,6,12,24}/` | **Neighbor-count ablation** — SACE's coherence graph built from `k` spatial neighbors. |
| `audit_a0/` | Auxiliary reference audit. |
| `data/baseline_frozen*/metrics.csv` | Frozen per-run baseline metrics for each dataset. |

### 📑 Key file schemas

**`T1_main.csv`** — one row per (dataset, embedding, criterion):
```
dataset, method, criterion, n, ari, ari_std, gap, gap_lo, gap_hi, absdK, p_vs_sil, p_vs_db
```

**`audit_*/audit_long.csv`** — long format:
```
method, section, seed, true_K, kind, K, offset, ari, nmi, criterion, selK, dK, oracle_gap
```
- `kind == "perK"` rows → ARI/NMI at each candidate `K` (with `offset = K − K*`).
- `criterion` rows (`oracle`, `SACE_trade`, `silhouette`, `davies_bouldin`) → the selected `selK`,
  its error `dK = selK − true_K`, and the `oracle_gap`.
- 👉 `SACE_trade` is the paper's **SACE**.

**`summary.csv`** — `method, criterion, ari_mean, ari_std, gap_mean, absdK_mean, n`
**`nn_sweep_long.csv`** — `dataset, method, seed, nn, dK, gap`

---

## ⚙️ Installation

```bash
pip install -r requirements.txt        # numpy, pandas, scikit-learn, scanpy, matplotlib
```

Regenerating the embeddings additionally requires the official **STAGATE** and **GraphST** packages,
and `xcheck_mclust.py` requires **R** with the `mclust` package.

---

## 🚀 Reproduce the paper — fast path (from frozen artifacts)

✨ No GPU and no raw data needed: the `audit_*/` CSVs are already in the repo.

```bash
pip install -r requirements.txt
python make_analysis.py      # 📈 aggregate audits        -> T1_main.csv
python stats_tests.py        # 📐 Wilcoxon + bootstrap CIs
python make_tables.py        # 📋 result tables
python make_figs.py          # 🖼️ main-text figures
python make_supp_figs.py     # 🖼️ appendix figure
```

## 🧬 Full pipeline — from scratch

Heavy steps (GPU + raw data + STAGATE/GraphST installed):

```bash
# 1) ❄️ freeze embeddings & baselines
python freeze_baselines.py   # DLPFC
python freeze_brca.py        # breast cancer
python freeze_mosta.py       # MOSTA

# 2) 🏃 run the audit and the ablations
python run_audit.py          # -> audit_out/, audit_brca/, audit_mosta/, audit_*_a*/, ...
python nn_sweep.py           # -> audit_*_nn*/ , nn_sweep_long.csv

# 3) 📊 then run the fast path above to rebuild every table and figure
```

---

## 📂 Datasets

All **public**:

- 🧠 **DLPFC** — 10x Visium human dorsolateral prefrontal cortex (12 sections, expert layer annotations).
- 🎀 **BRCA** — 10x Visium human breast cancer (Block A, Section 1).
- 🐭 **MOSTA** — Stereo-seq mouse organogenesis spatiotemporal atlas (one section).

Raw matrices / AnnData and the STAGATE/GraphST embeddings are **not** committed (size); regenerate them
with the official tools and the `freeze_*.py` scripts.

---

## 🔁 Reproducibility notes

- 🎲 **5 random seeds**, with **no best-seed selection** — every reported number is seed-averaged.
- 🧊 Embeddings and per-spot labels are **frozen** to disk; selectors read only frozen artifacts (non-circular by construction).
- 📏 **ARI** is computed on annotated spots only.
- 🧪 The α- and neighbor-count ablations are provided as separate `audit_*_a*/` and `audit_*_nn*/` directories.

---

## 📜 License

Released under the **MIT License** (see [`LICENSE`](LICENSE)).
Author, affiliation, and acknowledgments are withheld for double-blind review and will be restored upon acceptance. 🔒
