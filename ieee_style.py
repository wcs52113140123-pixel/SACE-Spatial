import matplotlib as mpl
mpl.rcParams.update({
  "savefig.dpi":600,"savefig.bbox":"tight","pdf.fonttype":42,"ps.fonttype":42,
  "font.family":"serif","font.serif":["Times New Roman","DejaVu Serif","STIXGeneral"],
  "mathtext.fontset":"stix","font.size":8,"axes.titlesize":9,"axes.labelsize":8,
  "xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,"legend.frameon":False,
  "axes.linewidth":0.6,"lines.linewidth":1.2,"lines.markersize":3.2,
  "axes.spines.top":False,"axes.spines.right":False,
  "xtick.major.width":0.5,"ytick.major.width":0.5,
})
COL1,COL2=3.49,7.16
METHOD   ={"STAGATE":("#009E73","o","-"),"GraphST":("#0072B2","s","--"),"PCA":("#E69F00","^",":")}
SELECTOR ={"SACE_trade":("#000000",None,"SACE"),"silhouette":("#D55E00","//","Silhouette"),
           "davies_bouldin":("#CC79A7","xx","Davies--Bouldin")}
DATASETS =[("DLPFC","audit_out/audit_long.csv"),("BRCA","audit_brca/audit_long.csv"),("MOSTA","audit_mosta/audit_long.csv")]
METHODS  =["STAGATE","GraphST","PCA"]

# ===== genuine Times New Roman registration (appended) =====
import matplotlib as mpl
import matplotlib.font_manager as fm
import glob as _glob

import os as _os; _TNR_DIR = _os.environ.get("IEEE_FONT_DIR", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "fonts"))
for _p in _glob.glob(_TNR_DIR + "/*.[tT][tT][fF]"):
    try:
        fm.fontManager.addfont(_p)
    except Exception as _e:
        print("[ieee_style] addfont failed:", _p, _e)

mpl.rcParams["font.family"]        = "serif"
mpl.rcParams["font.serif"]         = ["Times New Roman", "Liberation Serif",
                                      "STIXGeneral", "DejaVu Serif"]
mpl.rcParams["mathtext.fontset"]   = "stix"
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["pdf.fonttype"]       = 42
mpl.rcParams["ps.fonttype"]        = 42

from matplotlib.font_manager import findfont as _ff, FontProperties as _FP
# font-path log removed for double-blind anonymity
# ===========================================================
