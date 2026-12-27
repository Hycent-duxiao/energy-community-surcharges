"""Shared style of the data figures (IEEE two-column page, full width 7.16 in)."""
import matplotlib as mpl
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

BLUE, BLUE_M, BLUE_L, BLUE_XL = "#1f5fa8", "#6f9bcb", "#c9d8e9", "#e8eff7"
ORANGE, ORANGE_L = "#d9730d", "#f6d8bf"
GREY, GREY_M, GREY_L, GREY_XL = "#7a7a7a", "#adadad", "#d6d6d6", "#efefef"
INK, RED = "#222222", "#a11d1d"
W = 7.16

REDS = LinearSegmentedColormap.from_list("viol", ["#ffffff", "#f7d9cf", "#e8a08c", "#cf5f4c", "#a32020", "#5e0b12"])
BLUES = LinearSegmentedColormap.from_list("surch", ["#ffffff", "#d5e3f2", "#9dbfe0", "#5b8fc7", "#1f5fa8", "#0c3263"])


def use():
    names = {f.name for f in fm.fontManager.ttflist}
    serif = next(n for n in ("Times New Roman", "Times", "TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "STIXGeneral") if n in names)
    mpl.rcParams.update({
        "font.family": serif, "mathtext.fontset": "stix", "font.size": 7.5,
        "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 4, "axes.titlelocation": "left",
        "grid.color": "#e2e2e2", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 1.5, "legend.borderpad": 0, "legend.handletextpad": 0.5,
        "lines.linewidth": 1.2, "lines.solid_capstyle": "butt", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
        "hatch.linewidth": 0.5,
    })
    return serif
