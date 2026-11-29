"""Soft-core figure for Sec. VII (draft, single column, two panels).
(a) 16x16 square array (kappa next to each exact point) with soft-core couplings V0/[1+(r/Rc)^6]: best squeezing vs Rc, full array (solid) and 70% filling
    (dashed), exact (circles) and formula F(kappa, eps) (crosses).
(b) layouts of Eckner et al., Nature 621, 734 (2023), with their fitted Rb = 4.9 a_lat: exact coherent squeezing (circles),
    formula (crosses), kappa next to each exact point, and the measured squeezing (squares with error bars, N = 16 and 70).
Reads data/softcore.csv (runs/emission_softcore_run.jl) and data/experiment_eckner.csv (runs/experiment_eckner.jl).
Writes paper/figures/fig_softcore.{pdf,png}."""
import csv, os, sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paper_style import *
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); D = os.path.join(ROOT, "data"); FIG = os.path.join(ROOT, "paper", "figures")
rd = lambda f: list(csv.DictReader(open(os.path.join(D, f))))
S = rd("softcore.csv"); E = [r for r in rd("experiment_eckner.csv") if float(r["filling"]) == 1.0]
MEAS = {16: (-3.8, 0.6), 70: (-3.4, 0.3)}            # Eckner et al. 2023, Wineland squeezing at the optimal dressing time
compact()
fig, (a0, b0) = plt.subplots(2, 1, figsize=(COL, 3.7), gridspec_kw=dict(hspace=0.6))
# (a) squeezing vs soft-core radius
for fl, ls, filled in ((1.0, "-", True), (0.7, DASH, False)):
    R = sorted([r for r in S if float(r["filling"]) == fl], key=lambda r: float(r["Rc"]))
    rc = [float(r["Rc"]) for r in R]
    a0.plot(rc, [float(r["exact_dB"]) for r in R], ls=ls, lw=0.9, color=RED1, marker="o", ms=3,
            mfc=RED1 if filled else "white", mec="white" if filled else RED1, mew=0.6, zorder=3)
    a0.plot(rc, [float(r["formula_dB"]) for r in R], ls="none", marker="x", ms=3.4, color=BLK, mew=0.8, zorder=4)
    for r in R:   # kappa next to each exact point; the lines fall to the right, so below-left (full) and above-right (70%) are free
        kw = dict(xytext=(-4, -3), ha="right", va="top") if filled else dict(xytext=(3, 3), ha="left", va="bottom")
        a0.annotate(f"{float(r['kappa']):.1f}", (float(r["Rc"]), float(r["exact_dB"])), textcoords="offset points", fontsize=5, color=INK, **kw)
a0.set(xlabel=r"soft-core radius $R_c$ (lattice spacings)", ylabel=r"$\xi^2_{\min}$ (dB)")
a0.set_xlim(0.4, 3.3); a0.set_ylim(-8.6, -2.3)   # room for the kappa labels
panel(a0, "(a)", x=-0.2, y=1.0)
a0.legend(handles=[Line2D([], [], color=RED1, lw=0.9, ls="-", marker="o", ms=3, mec="white", mew=0.6, label="exact, full array"),
                   Line2D([], [], color=RED1, lw=0.9, ls=DASH, marker="o", ms=3, mfc="white", mec=RED1, mew=0.6, label=r"exact, $70\%$ filling"),
                   Line2D([], [], ls="none", marker="x", ms=3.4, color=BLK, mew=0.8, label="formula")],
          loc="upper right", frameon=False, handlelength=2.2, borderaxespad=0.3, labelspacing=0.2)
# (b) Eckner et al. layouts
lay = [("2x2 spacing 3x2", r"$2\times2$" + "\n" + r"$N=4$", None), ("4x4 spacing 2x2", r"$4\times4$" + "\n" + r"$N=16$", 16),
       ("5x14 spacing 3x2", r"$5\times14$" + "\n" + r"$N=70$", 70)]
xs = np.arange(len(lay))
ex = [float(next(r["exact_dB"] for r in E if r["layout"] == k)) for k, _, _ in lay]
fo = [float(next(r["formula_dB"] for r in E if r["layout"] == k)) for k, _, _ in lay]
b0.plot(xs, ex, "-", lw=0.9, color=RED1, marker="o", ms=3.2, mec="white", mew=0.5, zorder=3)
b0.plot(xs, fo, ls="none", marker="x", ms=3.6, color=BLK, mew=0.8, zorder=4)
ka = [float(next(r["kappa"] for r in E if r["layout"] == k)) for k, _, _ in lay]
for x, y, k in zip(xs, ex, ka):   # kappa above-right of each exact point
    b0.annotate(f"{k:.1f}", (x, y), textcoords="offset points", xytext=(3, 3), ha="left", va="bottom", fontsize=5, color=INK)
mx = [i for i, (_, _, n) in enumerate(lay) if n]; my = [MEAS[lay[i][2]][0] for i in mx]; me = [MEAS[lay[i][2]][1] for i in mx]
b0.errorbar(mx, my, yerr=me, ls="none", marker="s", ms=3.2, mfc="white", mec=BLK, mew=0.7, ecolor=BLK, elinewidth=0.7, capsize=2, zorder=5)
b0.set_xticks(xs); b0.set_xticklabels([l for _, l, _ in lay]); b0.tick_params(axis="x", length=0); b0.set_xlim(-0.5, len(lay) - 0.5)
b0.set(ylabel=r"$\xi^2_{\min}$ (dB)", ylim=(-6.6, -2.0))
panel(b0, "(b)", x=-0.2, y=1.0)
b0.legend(handles=[Line2D([], [], color=RED1, lw=0.9, marker="o", ms=3.2, mec="white", mew=0.5, label="exact, coherent"),
                   Line2D([], [], ls="none", marker="x", ms=3.6, color=BLK, mew=0.8, label="formula"),
                   Line2D([], [], ls="none", marker="s", ms=3.2, mfc="white", mec=BLK, mew=0.7, label="measured")],
          loc="upper right", frameon=False, handlelength=1.8, borderaxespad=0.3, labelspacing=0.2)
save(fig, os.path.join(FIG, "fig_softcore"))
