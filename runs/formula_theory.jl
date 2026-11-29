# Parameter-free prediction of optimal Ising squeezing from simple coupling statistics.
#
# Hierarchy of approximations to the EXACT moments of squeezing_exact.jl (θ_kj = 2 J_kj t, Q_k = Σ_j θ_kj²,
# M = θ·θ (matrix square, M_kl = Σ_j θ_kj θ_jl), φ_k = Σ_j θ_kj = 2t h_k):
#
#   exact : products of cosines (ising_moments)
#   Gfull : cumulant (Gaussian) resummation  Π_j cos x_j → exp(-½ Σ_j x_j²), kept site- and pair-resolved:
#             Sx  = ½ Σ_k e^{-Q_k/2}
#             Vyy = N/4 + ¼ Σ_{k≠l} e^{-(Q_k+Q_l)/2 + θ_kl²} sinh(M_kl)
#             Cyz = ¼ Σ_{k≠l} sin θ_kl e^{-(Q_k-θ_kl²)/2}
#   Glin  : Gfull with sinh M → M, θ_kl² → 0 (still site-resolved Q_k)
#   G1    : homogeneous dephasing Q_k → Q̄ = 4t² q̄. Then only three numbers survive:
#             κ = h̄²/q̄  (effective number of partners),  ε = CV² = Var(h)/h̄²,  u = Q̄ = 4t² q̄ (time)
#             C² = e^{-u},  x ≡ Vyy/(N/4) − 1 = u e^{-u} [κ(1+ε) − 1],  b² ≡ (Cyz/(N/4))² = u e^{-u} κ
#             ξ²(u) = e^{u} [1 + x/2 − sqrt(x²/4 + b²)],   ξ²_min = F(κ, ε) = min_u ξ²(u)
#   G1q   : G1 but with exact Sx = ½ Σ_k e^{-Q_k/2} and pair weights (edge spins dephase more slowly)
#
# Writes data/formula_results.csv (one row per configuration, same 102 configurations as data/defects.csv).
include("../src/squeezing_exact.jl")
using Printf, Random, Statistics

# ---------- generic 1D minimiser over t (first minimum): geometric scan + golden section
function first_min(f, t0; grow=1.15, tmax=1e3)
    t = t0; ts = Float64[]; vs = Float64[]
    while t < tmax
        push!(ts, t); push!(vs, f(t)); m = minimum(vs)
        (m < 1 && (vs[end] > 2m || vs[end] > 1 || (length(vs) > 3 && vs[end] > vs[end-1] > vs[end-2] && vs[end] > m + 0.05))) && break
        t *= grow
    end
    i = argmin(vs)
    a = i > 1 ? ts[i-1] : ts[1] / grow; b = i < length(ts) ? ts[i+1] : ts[i] * grow
    g = (sqrt(5) - 1) / 2; x1, x2 = b - g * (b - a), a + g * (b - a); f1, f2 = f(x1), f(x2)
    for _ in 1:40
        if f1 < f2; b, x2, f2 = x2, x1, f1; x1 = b - g * (b - a); f1 = f(x1)
        else;       a, x1, f1 = x1, x2, f2; x2 = a + g * (b - a); f2 = f(x2); end
    end
    tb = (a + b) / 2; (val=f(tb), t=tb)
end

vmin(Vyy, Vzz, Cyz) = (Vyy + Vzz) / 2 - sqrt(((Vyy - Vzz) / 2)^2 + Cyz^2)

# ---------- Gaussian (cumulant) approximations, site/pair resolved
function gauss_moments(J, J2, q, t; lin=false)
    N = size(J, 1); s = 4t^2
    Q = s .* q
    Sx = 0.5 * sum(exp.(-Q ./ 2))
    vy = 0.0; cy = 0.0
    @inbounds for l in 1:N, k in 1:N
        k == l && continue
        θ = 2t * J[k, l]; M = s * J2[k, l]
        if lin
            vy += exp(-(Q[k] + Q[l]) / 2) * M
            cy += θ * exp(-Q[k] / 2)
        else
            vy += exp(-(Q[k] + Q[l]) / 2 + θ^2) * sinh(M)
            cy += sin(θ) * exp(-(Q[k] - θ^2) / 2)
        end
    end
    Vyy = N / 4 + vy / 4; Cyz = cy / 4
    (Sx=Sx, Vyy=Vyy, Cyz=Cyz, ξ2=N * vmin(Vyy, N / 4, Cyz) / Sx^2)
end

# ---------- the universal two-number function (G1)
function xi2_G1(u, κ, ε)
    X = u * exp(-u); x = X * (κ * (1 + ε) - 1); b2 = X * κ
    exp(u) * (1 + x / 2 - sqrt(x^2 / 4 + b2))
end
F_G1(κ, ε) = first_min(u -> xi2_G1(u, κ, ε), 1e-3; grow=1.05)

# G1 moments at a given t (for checking against exact at t_opt)
function G1_moments(t, N, hbar, h2, qbar)
    u = 4t^2 * qbar
    Sx = N / 2 * exp(-u / 2)
    Vyy = N / 4 * (1 + exp(-u) * 4t^2 * (h2 - qbar))
    Cyz = N / 4 * exp(-u / 2) * 2t * hbar
    (Sx=Sx, Vyy=Vyy, Cyz=Cyz, ξ2=N * vmin(Vyy, N / 4, Cyz) / Sx^2)
end

function main()
    confs = []
    for α in (3.0, 6.0)
        for L in 6:16; push!(confs, ("dense", α, L, 1.0, 0, square_array(L))); end
        for f in (α == 3.0 ? (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3) : (0.9, 0.8, 0.7, 0.6, 0.5)), seed in 1:8   # alpha=3 extended to low filling so its epsilon range matches alpha=6
            push!(confs, ("holes", α, 16, f, seed, square_array(16; filling=f, rng=Xoshiro(1000 * seed + round(Int, 100f)))))
        end
    end
    path = joinpath(@__DIR__, "..", "data", "formula_results.csv")
    cols = ["kind", "alpha", "L", "filling", "seed", "N", "hbar", "h2", "cv2", "qbar", "cvq2", "kappa", "rho_hq",
            "xi2_exact", "t_exact", "C_exact",
            "xi2_Gfull", "t_Gfull", "xi2_Glin", "t_Glin", "xi2_G1", "t_G1", "C_G1",
            "Sx_ex", "Vyy_ex", "Cyz_ex", "Sx_Gfull", "Vyy_Gfull", "Cyz_Gfull", "Sx_Glin", "Vyy_Glin", "Cyz_Glin",
            "Sx_G1", "Vyy_G1", "Cyz_G1", "xi2_Gfull_at_tex", "xi2_G1_at_tex"]
    t0 = time()
    rows = Vector{String}(undef, length(confs))
    for (n, (kind, α, L, f, seed, pos)) in enumerate(confs)
        J = couplings(pos; α=α); N = size(J, 1)
        J2 = J * J; h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2))
        hbar = mean(h); h2 = mean(h .^ 2); cv2 = var(h; corrected=false) / hbar^2
        qbar = mean(q); cvq2 = var(q; corrected=false) / qbar^2; κ = hbar^2 / qbar
        ρ = cor(h, q)
        ex = best_squeezing(J)
        mex = ising_moments(J, ex.t)
        tstart = 0.02 / maximum(J)
        gf = first_min(t -> gauss_moments(J, J2, q, t).ξ2, tstart)
        gl = first_min(t -> gauss_moments(J, J2, q, t; lin=true).ξ2, tstart)
        g1 = F_G1(κ, cv2); tG1 = sqrt(g1.t / (4qbar))
        mgf = gauss_moments(J, J2, q, ex.t); mgl = gauss_moments(J, J2, q, ex.t; lin=true)
        mg1 = G1_moments(ex.t, N, hbar, h2, qbar)
        vals = (kind, α, L, f, seed, N, hbar, h2, cv2, qbar, cvq2, κ, ρ,
                ex.ξ2, ex.t, ex.contrast,
                gf.val, gf.t, gl.val, gl.t, g1.val, tG1, exp(-g1.t / 2),
                mex.Sx, mex.Vyy, mex.Cyz, mgf.Sx, mgf.Vyy, mgf.Cyz, mgl.Sx, mgl.Vyy, mgl.Cyz,
                mg1.Sx, mg1.Vyy, mg1.Cyz, mgf.ξ2, mg1.ξ2)
        rows[n] = join(vals, ",")
        el = time() - t0
        if n % 6 == 0 || n == length(confs)
            @printf("[stage: configs] %3d/%d (%3.0f%%)  elapsed %5.1fs  ETA %5.1fs   last: %s α=%g N=%d  exact %.3f dB  Gfull %.3f dB  G1 %.3f dB\n",
                    n, length(confs), 100n / length(confs), el, el / n * (length(confs) - n), kind, α, N,
                    10log10(ex.ξ2), 10log10(gf.val), 10log10(g1.val))
            flush(stdout)
        end
    end
    open(path, "w") do io
        println(io, join(cols, ",")); foreach(r -> println(io, r), rows)
    end
    println("wrote ", path)
end
main()
