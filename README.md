# Oracle-K Dependence in Spatial Domain Identification and a Label-Free Spatially-Aware Selector

Anonymized code and frozen evaluation artifacts for double-blind review.

## What is here
- `code/` — analysis and figure/table scripts.
- `data/` — small frozen artifacts (per-K accuracy curves and per-cell selector
  results) that reproduce every table and figure in the paper and appendix.
- `figs/` — rendered figures (optional).

## Reproduce the paper numbers
```bash
pip install -r requirements.txt
# tables (Table I/II of the paper, Table S1 of the appendix):
python code/make_tables.py
python code/stats_tests.py
# main-text figures:
python code/make_figs.py
# appendix figures:
python code/make_supp_figs.py
```
All scripts read only the frozen artifacts in `data/`, so the selector comparison
is non-circular and does not require re-running the embeddings.

## Data provenance
The three datasets are public: the 10x Visium human dorsolateral prefrontal cortex
(DLPFC) sections, a 10x Visium breast-cancer section, and a Stereo-seq mouse-embryo
section from the MOSTA atlas. The official, published STAGATE and GraphST embeddings
are used with default settings; see the paper for citations and exact settings.

## Notes
- Author, institution, and acknowledgments are withheld for double-blind review and
  will be added upon acceptance.
