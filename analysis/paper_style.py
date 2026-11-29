"""House figure style for both papers (TFIM_DTWA_study/, squeezing_study/).

Taken from the Identity Lab house style (~/zero-vs-infinite-T-damping/paper/v5_pra/make_figures_v5.py and
~/identity_lab/kan-qkan/results/make_results_figs.py):
  - serif 8/7 pt, no top/right spines, muted grey axes and ticks, light horizontal and vertical grid;
  - full text width 7.0 in (single column 3.4 in), 2.4 in per row of panels;
  - bold panel tags (a), (b), ... top left; short plain panel titles;
  - direct labels in the series colour instead of legends;
  - the method under test (DTWA and its variants, the formula) in ONE red family;
    references (exact results, QMC) in near-black; secondary references (mean field, classical) in grey;
  - theory bounds and expected slopes dashed; readable in grayscale through markers and labels.
Usage: import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from paper_style import *
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

# ---- colours ------------------------------------------------------------------------------------
INK, MUTED = '#0b0b0b', '#8a8985'                        # text, axes / ticks / notes
RED1, RED2, RED3, RED4 = '#99000d', '#e0301e', '#fb8f67', '#f7a386'   # method: main, variant, 2nd variant, pale
BLK, GRY, LGRY = '#252525', '#8a8985', '#c9c8c4'          # references: exact, secondary, faint
GRID = '#e6e5e1'
EDGE_LIGHT = '#b8431f'                                   # marker edge for the light reds (house value)
DASH, DOT = (0, (4, 2)), ':'
MARKERS = ('o', 's', '^', 'D', 'v', 'P')

# ---- sizes ----------------------------------------------------------------------------------------
WIDE, NARROW, ROW = 7.0, 3.4, 2.4

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.frameon': False,
    'axes.edgecolor': INK, 'axes.linewidth': 0.6, 'xtick.color': INK, 'ytick.color': INK,   # black axes and tick labels (user request: gray is hard to read on white)
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'axes.labelcolor': INK, 'text.color': INK, 'axes.titlecolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'both', 'grid.color': GRID, 'grid.linewidth': 0.5,
    'axes.prop_cycle': matplotlib.cycler(color=[RED1, BLK, RED2, GRY, RED3]),
    'lines.linewidth': 1.4, 'lines.markersize': 4.5, 'errorbar.capsize': 2,
    'savefig.bbox': 'tight', 'savefig.dpi': 300, 'figure.dpi': 150,
})


# ---- ramps for ordered series (e.g. several ramp times T): light -> dark --------------------------
def _multi_ramp(stops, n):
    cols = np.array([to_rgb(c) for c in stops])
    out = []
    for x in np.linspace(0, len(stops) - 1, n):
        i = min(int(np.floor(x)), len(stops) - 2)
        out.append(to_hex(cols[i] + (cols[i + 1] - cols[i]) * (x - i)))
    return out


def reds(n):
    """n shades of the house red, light (first) to dark (last), for the method under test."""
    return [RED1] if n <= 1 else _multi_ramp([RED3, RED2, RED1, '#5c0008'], n)


def greys(n):
    """n greys, light to near-black, for reference series."""
    return [BLK] if n <= 1 else _multi_ramp([LGRY, GRY, BLK], n)


# ---- colour maps --------------------------------------------------------------------------------
CMAP_RED = LinearSegmentedColormap.from_list('house_red', ['#ffffff', '#fde0d2', RED3, RED2, RED1, '#4a0006'])
CMAP_GREY = LinearSegmentedColormap.from_list('house_grey', ['#ffffff', LGRY, GRY, BLK])
CMAP_DIV = LinearSegmentedColormap.from_list('house_div', [BLK, GRY, '#f4f3f0', RED3, RED1])   # -1 black, +1 red


# ---- helpers ------------------------------------------------------------------------------------
def panel(ax, tag, x=-0.16, y=1.02):
    """Bold panel tag, house position (font follows the current title size)."""
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=plt.rcParams['axes.titlesize'] + (0 if plt.rcParams['axes.titlesize'] < 8 else 0), fontweight='bold', va='bottom', ha='left')


def label(ax, x, y, txt, col, dx=4, dy=0, ha='left', va='center', fs=7):
    """Direct label next to a data point (data coordinates), in the series colour."""
    ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords='offset points', color=col, fontsize=fs, ha=ha, va=va)


def note(ax, x, y, txt, ha='right', va='top', fs=6.5, col=MUTED):
    """Muted explanatory note in axes coordinates (e.g. 'lines: exact; points: DTWA')."""
    ax.text(x, y, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=fs, color=col)


def pts(ax, x, y, col, mk='o', yerr=None, ls='-', ms=4.5, light=False, hollow=False, **kw):
    """Markers (optionally with error bars) in house style: white edge, thin caps.
    Points are connected by a thin line by default (user rule: never bare scatter points)."""
    kw.setdefault('lw', 0.9)
    mec = EDGE_LIGHT if light else ('white' if not hollow else col)
    return ax.errorbar(x, y, yerr=yerr, color=col, marker=mk, ms=ms, ls=ls, mfc='white' if hollow else col,
                       mec=mec, mew=0.9 if hollow else 0.6, capsize=2, elinewidth=0.8, **kw)


COL = 2.75   # single-column figure width (in); placed at 0.8\columnwidth, i.e. about 1:1

def compact():
    """smaller fonts and marks for single-column figures (call before creating the figure)"""
    plt.rcParams.update({'font.size': 6.5, 'axes.labelsize': 6.5, 'axes.titlesize': 6, 'xtick.labelsize': 5.5,
                         'ytick.labelsize': 5.5, 'legend.fontsize': 5.5, 'lines.linewidth': 1.0, 'lines.markersize': 3,
                         'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
                         'axes.labelpad': 1.5, 'axes.titlepad': 3})


def ygrid_off(ax):
    ax.grid(False)


def save(fig, path):
    """Save as both .pdf (for LaTeX) and .png (preview). `path` may end in .png/.pdf or have no suffix."""
    import pathlib
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    stem = p.with_suffix('') if p.suffix in ('.png', '.pdf') else p
    fig.savefig(str(stem) + '.pdf')
    fig.savefig(str(stem) + '.png', dpi=300)
    plt.close(fig)
    print('saved', str(stem) + '.{pdf,png}')
