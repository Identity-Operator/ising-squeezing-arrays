"""Design-rules figure for Sec. V (draft, single column, two panels).
(a) Rule 1: best squeezing for arrays of different shapes at N ~ 256 (same content as fig_design_geometry), exact and formula,
    kappa next to each exact point; colour = alpha (red 3, black 6).
(b) Rule 2: best squeezing versus the filling after loading, for the 16x16 grid with holes (open circles, dashed, mean and spread
    over eight hole patterns) and for a compact array that has lost a fifth of the atoms during rearrangement (filled circles,
    solid). Compact arrays are interpolated in N between
    defect-free LxL arrays, as in Fig. 3(b).
Reads data/design_geometry.csv, data/defects.csv. Writes paper/figures/fig_design_rules.{pdf,png}."""
import csv, os, sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paper_style import *
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); D = os.path.join(ROOT, "data"); FIG = os.path.join(ROOT, "paper", "figures")
rd = lambda f: list(csv.DictReader(open(os.path.join(D, f))))
G, X = rd("design_geometry.csv"), rd("defects.csv")
CA = {3.0: RED1, 6.0: BLK}; LOSS = 0.2; DDOT = (0, (5, 1.5, 1.2, 1.5))
compact()
fig, (a0, b0) = plt.subplots(2, 1, figsize=(COL, 4.1), gridspec_kw=dict(hspace=0.62, height_ratios=(1.0, 1.0)))

# (a) shapes at fixed N
pretty = {"square 16×16": "square $16\\times16$", "rectangle 32×8": "rectangle $32\\times8$", "rectangle 64×4": "rectangle $64\\times4$",
          "ladder 128×2": "ladder $128\\times2$", "chain 256": "chain", "disk (R=9)": "disk", "triangular 16×16": "triangular"}
geoms = sorted({r["geometry"] for r in G}, key=lambda g: float(next(r["kappa"] for r in G if r["geometry"] == g and r["alpha"] == "3.0")))
xs = np.arange(len(geoms))
for a in (3.0, 6.0):
    R = [next(r for r in G if r["geometry"] == g and float(r["alpha"]) == a) for g in geoms]
    ex = [float(r["exact_dB"]) for r in R]; fo = [float(r["formula_dB"]) for r in R]; ka = [float(r["kappa"]) for r in R]
    a0.plot(xs, ex, "-", lw=0.9, color=CA[a], marker="o", ms=3.4, mec="white", mew=0.4, zorder=3)
    a0.plot(xs, fo, ls=DASH, lw=0.7, color=CA[a], marker="x", ms=3.4, mew=0.8, zorder=4)
    for x, y, yf, k in zip(xs, ex, fo, ka):
        up = yf < y
        if x == 0:
            kw = dict(xytext=(-5, 0), ha="right", va="center")
        elif x == 1 and a == 3.0:
            kw = dict(xytext=(5, 1), ha="left", va="bottom")
        else:
            kw = dict(xytext=(0, 4 if up else -5), ha="center", va="bottom" if up else "top")
        a0.annotate(f"{k:.1f}", (x, y), textcoords="offset points", fontsize=5, color=INK, **kw)
a0.set_xticks(xs); a0.set_xticklabels([pretty[g] for g in geoms], rotation=35, ha="right", fontsize=5.5)
a0.tick_params(axis="x", length=0); a0.set_xlim(-0.9, len(geoms) - 0.5)
a0.set(ylabel=r"$\xi^2_{\min}$ (dB)", ylim=(-6.6, -2.1)); a0.set_yticks(np.arange(-6.5, -2.0, 0.5))
panel(a0, "(a)", x=-0.2, y=1.0)
a0.legend(handles=[Line2D([], [], color=RED1, lw=0.9, label=r"$\alpha=3$"), Line2D([], [], color=BLK, lw=0.9, label=r"$\alpha=6$"),
                   Line2D([], [], color=GRY, lw=0.9, marker="o", ms=3.4, mec="white", mew=0.4, label="exact"),
                   Line2D([], [], color=GRY, lw=0.7, ls=DASH, marker="x", ms=3.4, mew=0.8, label="formula")],
          loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.6, frameon=False, borderaxespad=0.3, labelspacing=0.2)

# (b) rearranging the atoms of an array with holes
fs = (0.9, 0.8, 0.7, 0.6, 0.5)
for a in (3.0, 6.0):
    dn = sorted({int(r["N"]): float(r["xi2dB"]) for r in X if r["kind"] == "dense" and float(r["alpha"]) == a}.items())
    Nd, Xd = map(np.array, zip(*dn))
    hm, hs, c0, c1 = [], [], [], []
    for f in fs:
        h = [(int(r["N"]), float(r["xi2dB"])) for r in X if r["kind"] == "holes" and float(r["alpha"]) == a and float(r["filling"]) == f]
        N, Xh = map(np.array, zip(*h))
        hm.append(Xh.mean()); hs.append(Xh.std())
        c0.append(np.interp(N, Nd, Xd).mean()); c1.append(np.interp((1 - LOSS) * N, Nd, Xd).mean())
    fx = 100 * np.array(fs)
    b0.errorbar(fx, hm, yerr=hs, ls=DASH, lw=0.9, color=CA[a], marker="o", ms=3, mfc="white", mec=CA[a], mew=0.6,
                elinewidth=0.6, capsize=1.5, zorder=3)
    b0.plot(fx, c1, "-", lw=0.9, color=CA[a], marker="o", ms=3, mec="white", mew=0.5, zorder=4)
b0.set(xlabel="filling after loading (%)", ylabel=r"$\xi^2_{\min}$ (dB)", xlim=(93, 47), ylim=(-6.4, -0.9))
b0.set_yticks(np.arange(-6.0, -0.9, 1.0))
panel(b0, "(b)", x=-0.2, y=1.0)
b0.legend(handles=[Line2D([], [], color=RED1, lw=0.9, label=r"$\alpha=3$"), Line2D([], [], color=BLK, lw=0.9, label=r"$\alpha=6$"),
                   Line2D([], [], color=BLK, lw=0.9, ls=DASH, marker="o", ms=3, mfc="white", mec=BLK, mew=0.6, label="with holes"),
                   Line2D([], [], color=BLK, lw=0.9, marker="o", ms=3, mec="white", mew=0.5, label=r"rearranged, $20\%$ lost")],
          loc="upper left", ncol=2, columnspacing=0.8, handlelength=2.2, frameon=False, borderaxespad=0.3, labelspacing=0.2)
save(fig, os.path.join(FIG, "fig_design_rules"))
