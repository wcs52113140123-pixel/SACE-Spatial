# Oracle-K Dependence in Spatial Domain Identification and a Label-Free Spatially-Aware Selector

Anonymized code and frozen evaluation artifacts for double-blind review.

`*.py` are the analysis pipeline; `audit_*/` hold the frozen per-K and per-cell results (including the alpha- and neighbor-count ablations) that reproduce every table and figure. Selectors read only these frozen artifacts, so the comparison is non-circular.

```bash
pip install -r requirements.txt
python make_tables.py
python stats_tests.py
python make_figs.py
python make_supp_figs.py
```

Datasets are public (10x Visium DLPFC, a 10x Visium breast-cancer section, a Stereo-seq MOSTA mouse-embryo section); official STAGATE/GraphST embeddings are used with default settings. Raw inputs/embeddings are not committed; regenerate them with the official tools and the `freeze_*.py` scripts. Author/affiliation withheld for double-blind review.
