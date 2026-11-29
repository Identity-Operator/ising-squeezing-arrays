"""Dephasing figure for Sec. VI (draft, single column): best squeezing vs dephasing rate gamma, exact vs formula.
Colour = alpha (red 3, black 6); filled circles + solid line = full 16x16 array, open circles + dashed line = 70% filling;
crosses = formula. The leftmost point is gamma = 0, drawn at the left edge of the log axis.
Reads data/dephasing.csv (runs/design_and_dephasing.jl). Writes paper/figures/fig_dephasing.{pdf,png}."""
import csv, os, sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paper_style import *
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); D = os.path.join(ROOT, "data"); FIG = os.path.join(ROOT, "paper", "figures")
P = list(csv.DictReader(open(os.path.join(D, "dephasing.csv"))))
CA = {3.0: RED1, 6.0: BLK}; G0 = 0.03                     # where gamma = 0 is drawn
compact()
fig, ax = plt.subplots(figsize=(COL, 1.6))
for a in (3.0, 6.0):
    for fl, ls, filled in ((1.0, "-", True), (0.7, DASH, False)):
        R = sorted([r for r in P if float(r["alpha"]) == a and float(r["filling"]) == fl], key=lambda r: float(r["gamma"]))
        g = np.array([float(r["gamma"]) for r in R]); gg = np.where(g == 0, G0, g)
        ax.plot(gg, [float(r["exact_dB"]) for r in R], ls=ls, lw=0.9, color=CA[a], marker="o", ms=3,
                mfc=CA[a] if filled else "white", mec="white" if filled else CA[a], mew=0.6, zorder=3)
        ax.plot(gg, [float(r["formula_dB"]) for r in R], ls="none", marker="x", ms=3.2, color=CA[a], mew=0.7, zorder=4)
ax.set_xscale("log")
gam = sorted({float(r["gamma"]) for r in P})
ax.set_xticks([G0] + [x for x in gam if x > 0]); ax.set_xticklabels(["0"] + [f"{x:g}" for x in gam if x > 0])
ax.minorticks_off()
ax.set(xlabel=r"dephasing rate $\gamma$ ($J_{\rm nn}$)", ylabel=r"$\xi^2_{\min}$ (dB)")
ax.set_ylim(-6.4, 2.0)   # room for the legend above the data
ax.legend(handles=[Line2D([], [], color=RED1, lw=0.9, label=r"$\alpha=3$"), Line2D([], [], color=BLK, lw=0.9, label=r"$\alpha=6$"),
                   Line2D([], [], color=GRY, lw=0.9, ls="-", label="full array"),
                   Line2D([], [], color=GRY, lw=0.9, ls=DASH, label=r"$70\%$ filling"),
                   Line2D([], [], ls="none", marker="o", ms=3, color=GRY, mec="white", mew=0.6, label="exact"),
                   Line2D([], [], ls="none", marker="x", ms=3.2, color=GRY, mew=0.7, label="formula")],
          loc="upper left", ncol=3, columnspacing=0.8, handlelength=2.2, frameon=False, borderaxespad=0.3, labelspacing=0.2)
save(fig, os.path.join(FIG, "fig_dephasing"))
