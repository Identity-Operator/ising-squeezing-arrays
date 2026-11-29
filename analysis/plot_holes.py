"""Figures for the 16x16 arrays with holes (exact Ising squeezing). House style: paper_style.py, single column.
Colour roles: exact results in black/grey (alpha = 3: marker o, alpha = 6: marker s); the fitted penalty slope in red.
Reads data/holes_arrays.csv, holes_curves.csv, defects.csv. Writes paper/figures/fig_holes_arrays and fig_holes_squeezing."""
import csv, os, sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paper_style import *
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); D = os.path.join(ROOT, "data"); FIG = os.path.join(ROOT, "paper", "figures")
rows = lambda n: list(csv.DictReader(open(os.path.join(D, n))))
arr, cur, dfx = rows("holes_arrays.csv"), rows("holes_curves.csv"), rows("defects.csv")
AMK = {3.0: "o", 6.0: "s"}
compact()
leg = dict(handlelength=1.8, borderaxespad=0.3, labelspacing=0.2, frameon=False)

# ---------------- Figure A: the arrays (2 x 2)
fills = (1.0, 0.9, 0.7, 0.5)
allJ = np.array([float(r["Jsum_a3"]) for r in arr]); vmin, vmax = allJ.min(), allJ.max()
norm = Normalize(vmin - 0.2 * (vmax - vmin), vmax)           # keep the weakest-coupled atoms visibly tinted
fig, ax = plt.subplots(2, 2, figsize=(3.4, 3.75))   # full column width, placed at \columnwidth
fig.subplots_adjust(left=0.04, right=0.96, wspace=0.12, hspace=0.18, top=0.94, bottom=0.13)
for k, (a, f) in enumerate(zip(ax.flat, fills)):
    P = [(float(r["x"]), float(r["y"]), float(r["Jsum_a3"])) for r in arr if float(r["filling"]) == f]
    occ = {(int(x), int(y)) for x, y, _ in P}
    holes = [(x, y) for x in range(1, 17) for y in range(1, 17) if (x, y) not in occ]
    if holes:
        hx, hy = zip(*holes); a.scatter(hx, hy, s=6.5, facecolors="none", edgecolors=MUTED, linewidths=0.5)
    x, y, c = zip(*P)
    sc = a.scatter(x, y, s=11, c=c, cmap=CMAP_RED, norm=norm, edgecolors="none")
    a.set(xlim=(0.3, 16.7), ylim=(0.3, 16.7), aspect="equal", xticks=[], yticks=[]); a.grid(False)
    for sp in a.spines.values():
        sp.set_visible(False)
    panel(a, f"({'abcd'[k]})", x=-0.04, y=1.0)
cax = fig.add_axes([0.2, 0.065, 0.6, 0.018])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal"); cb.set_label(r"local field $h_j=\sum_i J_{ij}$ ($\alpha=3$)", labelpad=1.5)
cb.ax.tick_params(colors=INK, width=0.5); cb.outline.set_edgecolor(INK); cb.outline.set_linewidth(0.5)
save(fig, os.path.join(FIG, "fig_holes_arrays"))

# ---------------- Figure B: what the holes do to squeezing (3 stacked panels)
fig, ax = plt.subplots(3, 1, figsize=(COL, 4.6), gridspec_kw=dict(hspace=0.62))
# (a) xi^2(t) as the filling drops
a = ax[0]
F6 = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5); G6 = greys(7)[1:][::-1]           # 100% darkest -> 50% lightest
for k, f in enumerate(F6):
    c = [(float(r["t"]), float(r["xi2dB"])) for r in cur if float(r["alpha"]) == 3.0 and float(r["filling"]) == f]
    t, x = map(np.array, zip(*c))
    a.plot(t, x, "-", color=G6[k], label=f"{int(f * 100)}%")
    i = np.argmin(x); a.plot(t[i], x[i], "o", ms=2.6, color=G6[k], mec="white", mew=0.4, zorder=3)
a.axhline(0, color=MUTED, lw=0.5)
a.set(xlabel=r"time $t$ ($1/J_{\rm nn}$)", ylabel=r"squeezing $\xi^2$ (dB)", ylim=(-6.9, 3), xlim=(0, 0.6))
panel(a, "(a)", x=-0.2, y=1.0)
a.legend(title="filling", title_fontsize=5.5, ncol=2, loc="lower right", columnspacing=0.8, **leg)
# (b) holes vs defect-free arrays at the same atom number
a = ax[1]
for α in (3.0, 6.0):
    d = sorted([(int(r["N"]), float(r["xi2dB"])) for r in dfx if r["kind"] == "dense" and float(r["alpha"]) == α])
    a.plot(*zip(*d), "-", color=BLK, marker=AMK[α], ms=2.6, mec="white", mew=0.4, zorder=3)
    hm = []
    for f in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        h = [(int(r["N"]), float(r["xi2dB"])) for r in dfx if float(r["alpha"]) == α and float(r["filling"]) == f
             and (r["kind"] == "holes" or (f == 1.0 and r["L"] == "16"))]
        hm.append((np.mean([p[0] for p in h]), np.mean([p[1] for p in h])))
    a.plot(*zip(*hm), ls=DASH, color=GRY, marker=AMK[α], ms=2.8, mfc="white", mec=GRY, mew=0.6, zorder=2)
    label(a, d[-1][0], d[-1][1], rf"$\alpha={α:g}$", INK, dx=4, fs=5.5)
a.set(xlabel=r"number of atoms $N$", ylabel=r"best $\xi^2_{\min}$ (dB)", xlim=(0, 310), ylim=(-1.8, -6.4))
panel(a, "(b)", x=-0.2, y=1.0)
a.legend(handles=[Line2D([], [], color=BLK, marker="o", ms=2.6, mec="white", mew=0.4, label=r"defect-free $L\times L$"),
                  Line2D([], [], color=GRY, ls=DASH, marker="o", ms=2.8, mfc="white", mec=GRY, mew=0.6, label=r"$16\times16$ with holes")],
         loc="lower left", **leg)
# (c) disorder penalty: loss beyond that of a defect-free array with the same N
a = ax[2]; hk = []
for α, off, fitc in ((3.0, -0.8, RED1), (6.0, 0.8, RED3)):
    dense = sorted([(int(r["N"]), float(r["xi2dB"])) for r in dfx if r["kind"] == "dense" and float(r["alpha"]) == α])
    Nd, Xd = map(np.array, zip(*dense))
    hf, pm, ps = [], [], []
    for f in (0.9, 0.8, 0.7, 0.6, 0.5):
        h = [(int(r["N"]), float(r["xi2dB"])) for r in dfx if r["kind"] == "holes" and float(r["alpha"]) == α and float(r["filling"]) == f]
        N, X = map(np.array, zip(*h)); pen = X - np.interp(N, Nd, Xd)
        hf.append(1 - f); pm.append(pen.mean()); ps.append(pen.std())
    hf, pm = np.array(hf), np.array(pm); slope = (hf @ pm) / (hf @ hf)
    xx = np.linspace(0, 0.53, 10); a.plot(xx * 100, slope * xx, ls=DASH, lw=0.9, color=fitc, zorder=1)
    pts(a, hf * 100 + off, pm, BLK, AMK[α], yerr=ps, ls="none", hollow=(α == 6.0), ms=2.8, zorder=3)
    hk.append(Line2D([], [], color=BLK, ls="none", marker=AMK[α], ms=2.8, mfc="white" if α == 6.0 else BLK, mec=BLK if α == 6.0 else "white", mew=0.5, label=rf"$\alpha={α:g}$"))
hk.append(Line2D([], [], color=RED1, ls=DASH, lw=0.9, label="linear fit"))
a.set(xlabel="holes (% of sites empty)", ylabel="extra loss (dB)", xlim=(0, 55), ylim=(0, 2.1))
panel(a, "(c)", x=-0.2, y=1.0)
a.legend(handles=hk, loc="upper left", **leg)
save(fig, os.path.join(FIG, "fig_holes_squeezing"))
