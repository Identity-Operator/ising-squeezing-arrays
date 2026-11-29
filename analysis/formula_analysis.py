"""Accuracy of the parameter-free formula xi2_min = F(kappa, eps) and of its corrections; slope decomposition; summary figure.

Inputs (written by formula_theory.jl, formula_corrections.jl, formula_validate.jl):
  data/formula_results.csv, data/formula_corrections.csv, data/formula_validation.csv
Outputs: data/formula_accuracy.csv, formula_fig.png, printed tables.

F(kappa, eps) = min_u  e^u [ 1 + x/2 - sqrt(x^2/4 + X kappa) ],  X = u e^{-u},  x = X (kappa (1+eps) - 1)
  kappa = mean(h)^2 / mean(q),  eps = Var(h)/mean(h)^2,  h_j = sum_i J_ij,  q_j = sum_i J_ij^2,  u = 4 t^2 mean(q).
"""
import csv, os, sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paper_style import *          # house figure style (paper_style.py)

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); D = os.path.join(ROOT, "data"); FIG = os.path.join(ROOT, "paper", "figures")
AMK = {3.0: "o", 6.0: "s"}         # alpha = 3 / 6 markers; formula in red, exact in black, unseen geometries in grey

# ---------------- the formula
def xi2_u(u, k, e):
    X = u * np.exp(-u); x = X * (k * (1 + e) - 1)
    return np.exp(u) * (1 + x / 2 - np.sqrt(x * x / 4 + X * k))
UG = np.linspace(0.02, 1.5, 6000)
def F(k, e):
    v = xi2_u(UG, k, e); i = np.argmin(v)
    uu = np.linspace(UG[max(i - 1, 0)], UG[min(i + 1, len(UG) - 1)], 400); vv = xi2_u(uu, k, e); j = np.argmin(vv)
    return vv[j], uu[j]
U0 = 0.4                                         # explicit variant: optimum time replaced by fixed contrast C0 = e^{-U0/2} = 0.82
def F_explicit(k, e): return xi2_u(U0, k, e)

# ---------------- data
key = lambda r: (r["kind"], r["alpha"], r["L"], r["filling"], r["seed"])
res = list(csv.DictReader(open(os.path.join(D, "formula_results.csv"))))
cor = {key(r): r for r in csv.DictReader(open(os.path.join(D, "formula_corrections.csv")))}
val = list(csv.DictReader(open(os.path.join(D, "formula_validation.csv"))))
rows = []
for r in res:
    c = cor[key(r)]; k, e = float(r["kappa"]), float(r["cv2"]); fv, fu = F(k, e)
    rows.append(dict(kind=r["kind"], a=float(r["alpha"]), N=int(r["N"]), f=float(r["filling"]), k=k, e=e, ex=float(r["xi2_exact"]),
                     Cex=float(r["C_exact"]), tex=float(r["t_exact"]), qbar=float(r["qbar"]),
                     G1=fv, uF=fu, G1x=F_explicit(k, e), Gfull=float(r["xi2_Gfull"]), G4=float(c["xi2_G4"]),
                     G1c=float(c["xi2_G1c"]), G1cq=float(c["xi2_G1cq"])))
    assert abs(10 * np.log10(fv / float(r["xi2_G1"]))) < 2e-3, "python F disagrees with julia G1"
dB = lambda x: 10 * np.log10(np.asarray(x))

def stats(sel, lev):
    ex = np.array([r["ex"] for r in sel]); p = np.array([r[lev] for r in sel]); err = dB(p) - dB(ex)
    r2 = 1 - np.sum((p - ex) ** 2) / np.sum((ex - ex.mean()) ** 2)
    r2db = 1 - np.sum(err ** 2) / np.sum((dB(ex) - dB(ex).mean()) ** 2)
    return dict(n=len(sel), R2=r2, R2dB=r2db, mean=err.mean(), maxabs=np.abs(err).max(), rms=np.sqrt(np.mean(err ** 2)))

# baseline: the earlier 2-parameter linear fit xi2 = A + B CV^2 (per alpha)
for a in (3.0, 6.0):
    S = [r for r in rows if r["a"] == a]
    e = np.array([r["e"] for r in S]); x = np.array([r["ex"] for r in S]); A, B = np.polyfit(e, x, 1)[::-1]
    for r in S: r["lin"] = A + B * r["e"]
    print(f"baseline alpha={a:g}: fitted xi2 = {A:.4f} + {B:.3f} CV^2")

LEVELS = [("lin", "fit A+B*CV^2 (2 fitted par./alpha)"), ("Gfull", "Gaussian, site-resolved, inconsistent O(theta^2)"),
          ("G1", "F(kappa,eps)  [leading order, parameter-free]"), ("G1x", "F at fixed u0=0.4 (explicit)"),
          ("G1cq", "F + O(theta^2) + site-dephasing corrections"), ("G4", "quartic cumulant, site-resolved (needs full J)")]
out = open(os.path.join(D, "formula_accuracy.csv"), "w"); out.write("level,alpha,subset,n,R2_lin,R2_dB,mean_err_dB,max_abs_err_dB,rms_err_dB\n")
print(f"\n{'level':6s} {'α':>3s} {'subset':6s} {'n':>3s} {'R²lin':>7s} {'R²dB':>7s} {'mean dB':>8s} {'max|e|':>7s} {'rms':>6s}")
for lev, desc in LEVELS:
    for a in (3.0, 6.0):
        for sub in ("dense", "holes", "all"):
            S = [r for r in rows if r["a"] == a and (sub == "all" or r["kind"] == sub)]
            s = stats(S, lev)
            print(f"{lev:6s} {a:3.0f} {sub:6s} {s['n']:3d} {s['R2']:7.3f} {s['R2dB']:7.3f} {s['mean']:+8.3f} {s['maxabs']:7.3f} {s['rms']:6.3f}")
            out.write(f"{lev},{a:g},{sub},{s['n']},{s['R2']:.4f},{s['R2dB']:.4f},{s['mean']:.4f},{s['maxabs']:.4f},{s['rms']:.4f}\n")
    print(f"       ({desc})")
# pooled over both alpha (single universal function)
for lev in ("G1", "G1cq"):
    s = stats(rows, lev); print(f"{lev} pooled over both alpha (102 configs): R²lin={s['R2']:.3f}  max|e|={s['maxabs']:.3f} dB  rms={s['rms']:.3f} dB")
# out-of-sample
vrows = [dict(name=r["name"], a=float(r["alpha"]), k=float(r["kappa"]), e=float(r["eps"]), ex=float(r["xi2_exact"]), G1=float(r["xi2_F"])) for r in val]
for a in (3.0, 4.0, 6.0):
    S = [r for r in vrows if r["a"] == a]; err = dB([r["G1"] for r in S]) - dB([r["ex"] for r in S])
    print(f"validation (unseen geometries) alpha={a:g}: n={len(S)} mean {err.mean():+.3f} dB, max|e| {np.abs(err).max():.3f} dB")
    out.write(f"G1_validation,{a:g},unseen,{len(S)},,,{err.mean():.4f},{np.abs(err).max():.4f},{np.sqrt(np.mean(err**2)):.4f}\n")
out.close()

# optimal time and contrast
for a in (3.0, 6.0):
    S = [r for r in rows if r["a"] == a]
    tF = np.array([np.sqrt(r["uF"] / (4 * r["qbar"])) for r in S]); tex = np.array([r["tex"] for r in S])
    CF = np.exp(-np.array([r["uF"] for r in S]) / 2); Cex = np.array([r["Cex"] for r in S])
    print(f"alpha={a:g}: predicted t*/t_exact = {np.mean(tF/tex):.3f} (range {np.min(tF/tex):.3f}-{np.max(tF/tex):.3f}); "
          f"contrast C* - C_exact = {np.mean(CF-Cex):+.3f} (max |.| {np.max(np.abs(CF-Cex)):.3f})")

# ---------------- slope decomposition: why the fitted CV^2 slope differs between dense / hole arrays and between alpha
print("\nslope d(xi2)/d(CV^2) along each family: exact (linear regression) vs F, and F's split into ∂F/∂ε + ∂F/∂κ·dκ/dε")
for r in rows:
    h = 1e-4; r["dFde"] = (F(r["k"], r["e"] + h)[0] - F(r["k"], r["e"] - h)[0]) / (2 * h)
    h = 1e-3; r["dFdk"] = (F(r["k"] + h, r["e"])[0] - F(r["k"] - h, r["e"])[0]) / (2 * h)
    r["invC2"] = np.exp(r["uF"])
slopes = {}
for a in (3.0, 6.0):
    for sub in ("dense", "holes", "all"):
        S = [r for r in rows if r["a"] == a and (sub == "all" or r["kind"] == sub)]
        e = np.array([r["e"] for r in S]); k = np.array([r["k"] for r in S])
        sx = np.polyfit(e, [r["ex"] for r in S], 1)[0]; sf = np.polyfit(e, [r["G1"] for r in S], 1)[0]
        dkde = np.polyfit(e, k, 1)[0]; pe = np.mean([r["dFde"] for r in S]); pk = np.mean([r["dFdk"] for r in S])
        slopes[(a, sub)] = (sx, sf)
        print(f"  alpha={a:g} {sub:5s}: exact slope {sx:5.2f} | F slope {sf:5.2f} = ∂F/∂ε {pe:4.2f} + ∂F/∂κ {pk:+.4f} × dκ/dε {dkde:7.1f} "
              f"(= {pk*dkde:4.2f});  1/C*² = {np.mean([r['invC2'] for r in S]):.2f}")

# ---------------- figure: single column, all four panels stacked. Colour = alpha (red 3, black 6); filled = defect-free,
# open = with holes; grey diamonds = geometries not used to build F. Legends instead of notes.
from matplotlib.lines import Line2D
compact()
CA = {3.0: RED1, 6.0: BLK}
leg = dict(handlelength=1.6, borderaxespad=0.3, labelspacing=0.2, frameon=False, handletextpad=0.4)
def mk(a, sub, m="o", ms=3):
    return dict(ls="none", marker=m, ms=ms, mew=0.6, color=CA[a], mec=CA[a] if sub == "holes" else "white", mfc="white" if sub == "holes" else CA[a])
fig, (a0, b0) = plt.subplots(2, 1, figsize=(COL, 3.6), gridspec_kw=dict(hspace=0.6))          # Fig. 3: accuracy and mechanism
fig2, (c0, d0) = plt.subplots(2, 1, figsize=(COL, 3.7), gridspec_kw=dict(hspace=0.68))         # Fig. 4: the (kappa, eps) plane and the hierarchy
# (a) parity
lo, hi = -6.2, -1.7
a0.plot([lo, hi], [lo, hi], color=INK, lw=0.5, ls=(0, (4, 3)), zorder=1)
for a in (3.0, 6.0):
    for sub in ("dense", "holes"):
        S = [r for r in rows if r["a"] == a and r["kind"] == sub]
        a0.plot(dB([r["G1"] for r in S]), dB([r["ex"] for r in S]), zorder=3, **mk(a, sub))
V = vrows
a0.plot(dB([r["G1"] for r in V]), dB([r["ex"] for r in V]), ls="none", marker="D", ms=2.8, mfc="white", mec=GRY, mew=0.6, zorder=2)
s3, s6 = stats([r for r in rows if r["a"] == 3], "G1"), stats([r for r in rows if r["a"] == 6], "G1")
a0.text(0.97, 0.04, rf"$\alpha=3$: $R^2={s3['R2']:.3f}$, max {s3['maxabs']:.2f} dB" + "\n" + rf"$\alpha=6$: $R^2={s6['R2']:.3f}$, max {s6['maxabs']:.2f} dB",
        transform=a0.transAxes, ha="right", va="bottom", color=INK, fontsize=5.3)
a0.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=r"formula $F(\kappa,\epsilon)$ (dB)", ylabel=r"exact $\xi^2_{\min}$ (dB)")
panel(a0, "(a)", x=-0.2, y=1.0)
a0.legend(handles=[Line2D([], [], label=r"$\alpha=3$, defect-free", **mk(3.0, "dense")), Line2D([], [], label=r"$\alpha=3$, with holes", **mk(3.0, "holes")),
                   Line2D([], [], label=r"$\alpha=6$, defect-free", **mk(6.0, "dense")), Line2D([], [], label=r"$\alpha=6$, with holes", **mk(6.0, "holes")),
                   Line2D([], [], ls="none", marker="D", ms=2.8, mfc="white", mec=GRY, mew=0.6, label="other geometries")],
          loc="upper left", **leg)
# (b) xi2 vs eps: exact (markers) and formula (line: defect-free, x: holes), colour = alpha
for a in (3.0, 6.0):
    S = sorted([r for r in rows if r["a"] == a and r["kind"] == "dense"], key=lambda r: r["e"])
    b0.plot([r["e"] for r in S], [r["G1"] for r in S], "-", lw=1.0, color=CA[a], zorder=2)
    b0.plot([r["e"] for r in S], [r["ex"] for r in S], zorder=3, **mk(a, "dense"))
    H = [r for r in rows if r["a"] == a and r["kind"] == "holes"]
    b0.plot([r["e"] for r in H], [r["ex"] for r in H], zorder=3, **mk(a, "holes"))
    b0.plot([r["e"] for r in H], [r["G1"] for r in H], ls="none", marker="x", ms=3, color=CA[a], mew=0.6, zorder=4)
b0.set(xlabel=r"$\epsilon=\mathrm{Var}(h)/\bar h^{\,2}$", ylabel=r"$\xi^2_{\min}$ (linear)")
panel(b0, "(b)", x=-0.2, y=1.0)
b0.legend(handles=[Line2D([], [], color=RED1, lw=1.0, label=r"$\alpha=3$"), Line2D([], [], color=BLK, lw=1.0, label=r"$\alpha=6$"),
                   Line2D([], [], label="exact, defect-free", **mk(6.0, "dense")), Line2D([], [], label="exact, with holes", **mk(6.0, "holes")),
                   Line2D([], [], color=GRY, lw=1.0, label="formula, defect-free"), Line2D([], [], ls="none", marker="x", ms=3, color=GRY, mew=0.6, label="formula, with holes")],
          loc="upper left", ncol=2, columnspacing=0.6, **leg)
b0.set_ylim(0.24, 0.82)
# (c) the (kappa, eps) plane with contours of F
kk = np.linspace(1.8, 13, 90); ee = np.linspace(0.0, 0.27, 80)
Z = np.array([[10 * np.log10(F(k, e)[0]) for k in kk] for e in ee])
cs = c0.contour(kk, ee, Z, levels=np.arange(-7, -0.9, 0.5), colors=GRY, linewidths=0.5, linestyles="solid")
c0.clabel(cs, fmt="%.1f", fontsize=5, colors=MUTED)
for a in (3.0, 6.0):
    S = sorted([r for r in rows if r["a"] == a and r["kind"] == "dense"], key=lambda r: r["N"])
    c0.plot([r["k"] for r in S], [r["e"] for r in S], "-", lw=1.0, color=CA[a], marker="o", ms=2.4, mec="white", mew=0.3, zorder=3)
    c0.annotate("", xy=(S[-1]["k"], S[-1]["e"]), xytext=(S[-3]["k"], S[-3]["e"]), arrowprops=dict(arrowstyle="->", color=CA[a], lw=0.9))
    H = [r for r in rows if r["a"] == a and r["kind"] == "holes"]
    c0.plot([r["k"] for r in H], [r["e"] for r in H], zorder=3, **mk(a, "holes"))
c0.set(xlabel=r"$\kappa=\bar h^{\,2}/\bar q$ (effective twisting partners)", ylabel=r"$\epsilon$"); ygrid_off(c0)
panel(c0, "(a)", x=-0.2, y=1.0)
c0.legend(handles=[Line2D([], [], color=RED1, lw=1.0, label=r"$\alpha=3$"), Line2D([], [], color=BLK, lw=1.0, label=r"$\alpha=6$"),
                   Line2D([], [], color=GRY, lw=1.0, marker="o", ms=2.4, mec="white", mew=0.3, label=r"defect-free, $L=6\to16$"),
                   Line2D([], [], ls="none", marker="o", ms=3, mfc="white", mec=GRY, mew=0.6, label="with holes, decreasing filling")],
          loc="upper right", **{**leg, "frameon": True}, facecolor="white", edgecolor="none", framealpha=1.0)
# (d) controlled expansion: error of each level, colour = alpha
levs = [("Gfull", "Gaussian,\nsite-resolved"), ("G1", r"$F(\kappa,\epsilon)$" + "\nleading order"),
        ("G1cq", "$F$ + next\norder"), ("G4", "quartic,\nsite-resolved")]
rng = np.random.default_rng(0)
for i, (lev, lab) in enumerate(levs):
    for j, a in enumerate((3.0, 6.0)):
        S = [r for r in rows if r["a"] == a]
        err = dB([r[lev] for r in S]) - dB([r["ex"] for r in S])
        xs = i + (j - 0.5) * 0.34 + rng.uniform(-0.07, 0.07, len(err))
        d0.plot(xs, err, ls="none", marker="o", ms=2, color=CA[a], mec="none", alpha=0.8)
d0.axhline(0, color=INK, lw=0.6)
d0.set_xticks(range(len(levs))); d0.set_xticklabels([l for _, l in levs], fontsize=5.3)
d0.tick_params(axis="x", length=0)
d0.set(ylabel=r"formula $-$ exact (dB)"); panel(d0, "(b)", x=-0.2, y=1.0)
d0.legend(handles=[Line2D([], [], ls="none", marker="o", ms=2.5, color=RED1, mec="none", label=r"$\alpha=3$"),
                   Line2D([], [], ls="none", marker="o", ms=2.5, color=BLK, mec="none", label=r"$\alpha=6$")], loc="lower right", **leg)
save(fig, os.path.join(FIG, "formula_fig"))
save(fig2, os.path.join(FIG, "formula_fig_plane"))
print("\nwrote formula_fig, formula_fig_plane and data/formula_accuracy.csv")
