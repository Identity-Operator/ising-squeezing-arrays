# Next order of the bond expansion: is G1 = F(κ, ε) the controlled leading term?
#
# Small parameter: a single bond angle θ_kl = 2 J_kl t (≈0.3 for nearest neighbours at the optimum), while the
# collective sums u = Q̄ = 4t² q̄ and φ = 2t h̄ stay O(1) and are resummed. Writing Π_j cos x_j = exp(Σ_j log cos x_j)
# and log cos x = −x²/2 − x⁴/12 − …, the Gaussian (x²) term gives G1/Gfull; the x⁴ term is the first correction.
#
#   G4   : site/pair-resolved, Gaussian + quartic cumulant (all O(θ²) relative corrections kept; needs full J)
#            Sx  = ½ Σ_k exp(−Q_k/2 − P_k/12)
#            Vyy = N/4 + ¼ Σ_{k≠l} exp(E_kl) sinh(O_kl)
#              E_kl = −(Q_k+Q_l)/2 + θ_kl² − [P_k + P_l − 2θ_kl⁴ + 6 Σ_j θ_kj²θ_lj²]/12
#              O_kl = M_kl + ⅓ Σ_j (θ_kj³θ_lj + θ_kjθ_lj³)
#            Cyz = ¼ Σ_{k≠l} sin θ_kl exp(−(Q_k − θ_kl²)/2 − (P_k − θ_kl⁴)/12)
#   G1c  : G1 + the same O(θ²) corrections after homogenisation (simple statistics only), s = 4t²:
#            C²  = e^{−u}(1 − s² p̄/6)
#            x   = e^{−u}(1 − s² p̄/6) · s [⟨h²⟩ − q̄ + s (T + ⅔(⟨c h⟩ − p̄))]
#            b   = e^{−u/2}(1 − s² p̄/12) · 2t [h̄ + s c̄/3]
#          with c_k = Σ_j J_kj³, p_k = Σ_j J_kj⁴, T = N⁻¹ Σ_{k,l} J_kl² (J²)_kl  (triangle term)
#   G1q  : G1 + first-order site inhomogeneity of the dephasing rate Q_k (δq_k = q_k − q̄):
#            b  → b − e^{−u/2} 2t (s/2) cov(q,h),   x → x − e^{−u} s² [cov(q, Jh) − Var(q)]
#   G1cq : both corrections.
# Reads exact optima from data/formula_results.csv; writes data/formula_corrections.csv.
include("../src/squeezing_exact.jl")
using Printf, Random, Statistics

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
xi2_norm(x, b, C2) = (1 + x / 2 - sqrt(x^2 / 4 + b^2)) / C2         # normalised: Vyy/(N/4) = 1 + x, Cyz/(N/4) = b

function G4_moments(J, A, t)
    N = size(J, 1); s = 4t^2
    Q = s .* A.q; P = s^2 .* A.p
    Sx = 0.5 * sum(exp.(-Q ./ 2 .- P ./ 12))
    vy = 0.0; cy = 0.0
    @inbounds for l in 1:N, k in 1:N
        k == l && continue
        θ = 2t * J[k, l]
        E = -(Q[k] + Q[l]) / 2 + θ^2 - (P[k] + P[l] - 2θ^4 + 6s^2 * A.J2J2[k, l]) / 12
        O = s * A.J2[k, l] + s^2 * (A.J3J[k, l] + A.J3J[l, k]) / 3
        vy += exp(E) * sinh(O)
        cy += sin(θ) * exp(-(Q[k] - θ^2) / 2 - (P[k] - θ^4) / 12)
    end
    Vyy = N / 4 + vy / 4; Cyz = cy / 4
    (Sx=Sx, Vyy=Vyy, Cyz=Cyz, ξ2=N * vmin(Vyy, N / 4, Cyz) / Sx^2)
end

function G1_family(t, S; corr=false, inhom=false)
    s = 4t^2; u = s * S.qbar
    C2 = exp(-u); x = exp(-u) * s * (S.h2 - S.qbar); b = exp(-u / 2) * 2t * S.hbar
    if corr
        fP = s^2 * S.pbar
        C2 *= 1 - fP / 6
        x = exp(-u) * (1 - fP / 6) * s * (S.h2 - S.qbar + s * (S.T + 2 / 3 * (S.ch - S.pbar)))
        b = exp(-u / 2) * (1 - fP / 12) * 2t * (S.hbar + s * S.cbar / 3)
    end
    if inhom
        b -= exp(-u / 2) * 2t * (s / 2) * S.cov_qh
        x -= exp(-u) * s^2 * (S.cov_qJh - S.var_q)
    end
    xi2_norm(x, b, C2)
end

function main()
    ex = Dict{Tuple,Dict{String,Float64}}()
    open(joinpath(@__DIR__, "..", "data", "formula_results.csv")) do io
        hdr = split(readline(io), ",")
        for line in eachline(io)
            v = split(line, ","); d = Dict(hdr[i] => (i == 1 ? NaN : parse(Float64, v[i])) for i in eachindex(v))
            ex[(v[1], d["alpha"], Int(d["L"]), d["filling"], Int(d["seed"]))] = d
        end
    end
    confs = []
    for α in (3.0, 6.0)
        for L in 6:16; push!(confs, ("dense", α, L, 1.0, 0, square_array(L))); end
        for f in (α == 3.0 ? (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3) : (0.9, 0.8, 0.7, 0.6, 0.5)), seed in 1:8   # alpha=3 extended to low filling so its epsilon range matches alpha=6
            push!(confs, ("holes", α, 16, f, seed, square_array(16; filling=f, rng=Xoshiro(1000 * seed + round(Int, 100f)))))
        end
    end
    cols = ["kind", "alpha", "L", "filling", "seed", "N", "cbar", "pbar", "T", "ch", "cov_ch", "cov_qh", "cov_qJh", "var_q",
            "xi2_exact", "xi2_G1", "xi2_G4", "t_G4", "xi2_G1c", "xi2_G1q", "xi2_G1cq",
            "Sx_G4", "Vyy_G4", "Cyz_G4", "xi2_G4_at_tex"]
    rows = String[]; t0 = time()
    for (n, (kind, α, L, f, seed, pos)) in enumerate(confs)
        J = couplings(pos; α=α); N = size(J, 1)
        h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2)); c = vec(sum(J .^ 3; dims=2)); p = vec(sum(J .^ 4; dims=2))
        J2 = J * J; J2J2 = (J .^ 2) * (J .^ 2); J3J = (J .^ 3) * J; Jh = J * h
        A = (q=q, p=p, J2=J2, J2J2=J2J2, J3J=J3J)
        cv(a, b) = mean(a .* b) - mean(a) * mean(b)
        S = (hbar=mean(h), h2=mean(h .^ 2), qbar=mean(q), pbar=mean(p), cbar=mean(c), ch=mean(c .* h),
             T=sum((J .^ 2) .* J2) / N, cov_qh=cv(q, h), cov_qJh=cv(q, Jh), var_q=cv(q, q))
        e = ex[(kind, α, L, f, seed)]
        tstart = 0.02 / maximum(J)
        g4 = first_min(t -> G4_moments(J, A, t).ξ2, tstart)
        g1 = first_min(t -> G1_family(t, S), tstart)
        g1c = first_min(t -> G1_family(t, S; corr=true), tstart)
        g1q = first_min(t -> G1_family(t, S; inhom=true), tstart)
        g1cq = first_min(t -> G1_family(t, S; corr=true, inhom=true), tstart)
        m4 = G4_moments(J, A, e["t_exact"])
        push!(rows, join((kind, α, L, f, seed, N, S.cbar, S.pbar, S.T, S.ch, S.ch - S.cbar * S.hbar, S.cov_qh, S.cov_qJh, S.var_q,
                          e["xi2_exact"], g1.val, g4.val, g4.t, g1c.val, g1q.val, g1cq.val, m4.Sx, m4.Vyy, m4.Cyz, m4.ξ2), ","))
        if n % 17 == 0 || n == length(confs)
            el = time() - t0
            @printf("[stage: corrections] %3d/%d (%3.0f%%) elapsed %5.1fs ETA %5.1fs | %s α=%g N=%d: exact %.3f  G1 %.3f  G4 %.3f  G1c %.3f  G1cq %.3f dB\n",
                    n, length(confs), 100n / length(confs), el, el / n * (length(confs) - n), kind, α, N,
                    10log10(e["xi2_exact"]), 10log10(g1.val), 10log10(g4.val), 10log10(g1c.val), 10log10(g1cq.val)); flush(stdout)
        end
    end
    path = joinpath(@__DIR__, "..", "data", "formula_corrections.csv")
    open(path, "w") do io; println(io, join(cols, ",")); foreach(r -> println(io, r), rows); end
    println("wrote ", path)
end
main()
