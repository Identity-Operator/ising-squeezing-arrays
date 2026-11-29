"""Emission figure for Sec. VI (draft, single column, two panels).
(a) 12x12 square array: best squeezing vs emission rate Gamma, exact with spontaneous emission (solid, filled), exact with
    dephasing at the same loss of coherence gamma = Gamma/2 (dashed, open), and the extended emission formula (crosses);
    colour = alpha (red 3, black 6); Gamma = 0 drawn at the left edge of the log axis.
(b) extended emission formula vs exact for all arrays and rates of data/emission_validate.csv.
Reads data/emission.csv, emission_formula_12x12.csv, emission_validate.csv. Writes paper/figures/fig_emission.{pdf,png}."""
import csv, os, sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paper_style import *
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); D = os.path.join(ROOT, "data"); FIG = os.path.join(ROOT, "paper", "figures")
rd = lambda f: list(csv.DictReader(open(os.path.join(D, f))))
E = [r for r in rd("emission.csv") if float(r["filling"]) == 1.0]
FX = rd("emission_formula_12x12.csv"); V = rd("emission_validate.csv")
CA = {3.0: RED1, 6.0: BLK}; G0 = 0.01
compact()
fig, (a0, b0) = plt.subplots(2, 1, figsize=(COL, 3.9), gridspec_kw=dict(hspace=0.55))
# (a)
for a in (3.0, 6.0):
    R = sorted([r for r in E if float(r["alpha"]) == a], key=lambda r: float(r["Gamma"]))
    g = np.array([float(r["Gamma"]) for r in R]); gg = np.where(g == 0, G0, g)
    a0.plot(gg, [float(r["emission_dB"]) for r in R], "-", lw=0.9, color=CA[a], marker="o", ms=3, mec="white", mew=0.5, zorder=3)
    a0.plot(gg, [float(r["dephasing_dB"]) for r in R], ls=DASH, lw=0.9, color=CA[a], marker="o", ms=3, mfc="white", mec=CA[a], mew=0.6, zorder=2)
    F = sorted([r for r in FX if float(r["alpha"]) == a], key=lambda r: float(r["Gamma"]))
    gf = np.array([float(r["Gamma"]) for r in F]); a0.plot(np.where(gf == 0, G0, gf), [float(r["formula_ext_dB"]) for r in F],
                                                            ls="none", marker="x", ms=3.4, color=CA[a], mew=0.8, zorder=4)
a0.set_xscale("log"); gam = sorted({float(r["Gamma"]) for r in E})
a0.set_xticks([G0] + [x for x in gam if x > 0]); a0.set_xticklabels(["0"] + [f"{x:g}" for x in gam if x > 0]); a0.minorticks_off()
a0.set(xlabel=r"emission rate $\Gamma$ ($J_{\rm nn}$)", ylabel=r"$\xi^2_{\min}$ (dB)")
panel(a0, "(a)", x=-0.2, y=1.0)
a0.legend(handles=[Line2D([], [], color=RED1, lw=0.9, label=r"$\alpha=3$"), Line2D([], [], color=BLK, lw=0.9, label=r"$\alpha=6$"),
                   Line2D([], [], color=GRY, lw=0.9, ls="-", label="exact, emission"),
                   Line2D([], [], color=GRY, lw=0.9, ls=DASH, label=r"exact, dephasing $\gamma=\Gamma/2$"),
                   Line2D([], [], ls="none", marker="x", ms=3.4, color=GRY, mew=0.8, label="formula with emission")],
          loc="upper left", ncol=2, columnspacing=0.8, handlelength=2.2, frameon=False, borderaxespad=0.3, labelspacing=0.2)
a0.set_ylim(None, -1.3)
# (b) parity over all validation arrays and rates
lo, hi = -6.2, -1.5
b0.plot([lo, hi], [lo, hi], color=GRY, lw=0.7, ls=DASH, zorder=1)
for r in V:
    soft = r["case"].startswith("soft")
    a = 3.0 if "a=3" in r["case"] else 6.0
    kw = dict(marker="D", ms=2.8, mfc="white", mec=GRY, mew=0.6) if soft else dict(marker="o", ms=3, color=CA[a], mec="white", mew=0.4)
    b0.plot([float(r["formula_dB"])], [float(r["exact_dB"])], ls="none", zorder=3, **kw)
b0.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=r"formula with emission (dB)", ylabel=r"exact $\xi^2_{\min}$ (dB)")
panel(b0, "(b)", x=-0.2, y=1.0)
b0.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3, color=RED1, mec="white", mew=0.4, label=r"$\alpha=3$"),
                   Line2D([], [], ls="none", marker="o", ms=3, color=BLK, mec="white", mew=0.4, label=r"$\alpha=6$"),
                   Line2D([], [], ls="none", marker="D", ms=2.8, mfc="white", mec=GRY, mew=0.6, label="soft-core"),
                   Line2D([], [], color=GRY, lw=0.7, ls=DASH, label="perfect agreement")],
          loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.3, labelspacing=0.2)
save(fig, os.path.join(FIG, "fig_emission"))
