# Independent check of the G1 derivation: sum rules, neglected-term sizes, stepwise moment chain.
include("../src/squeezing_exact.jl")
using Printf, Random, Statistics, LinearAlgebra

vmin(Vyy, Vzz, Cyz) = (Vyy + Vzz) / 2 - sqrt(((Vyy - Vzz) / 2)^2 + Cyz^2)
xi(N, Sx, Vyy, Cyz) = N * vmin(Vyy, N / 4, Cyz) / Sx^2

# stepwise approximations, mode = :gfull, :lin_sinh (sinh->M, keep θkl²/sin), :glin, :hom (homogeneous Q)
function approx(J, t, mode)
    N = size(J, 1); θ = 2t .* J; Q = vec(sum(θ .^ 2; dims=2)); M = θ * θ
    u = mean(Q)
    Qk = mode == :hom ? fill(u, N) : Q
    Sx = 0.5 * sum(exp.(-Qk ./ 2)); vy = 0.0; cy = 0.0
    for k in 1:N, l in 1:N
        k == l && continue
        if mode == :gfull
            vy += exp(-(Qk[k] + Qk[l]) / 2 + θ[k, l]^2) * sinh(M[k, l]); cy += sin(θ[k, l]) * exp(-(Qk[k] - θ[k, l]^2) / 2)
        elseif mode == :lin_sinh
            vy += exp(-(Qk[k] + Qk[l]) / 2 + θ[k, l]^2) * M[k, l];       cy += sin(θ[k, l]) * exp(-(Qk[k] - θ[k, l]^2) / 2)
        else
            vy += exp(-(Qk[k] + Qk[l]) / 2) * M[k, l];                   cy += θ[k, l] * exp(-Qk[k] / 2)
        end
    end
    Vyy = N / 4 + vy / 4; Cyz = cy / 4
    (Sx=Sx, Vyy=Vyy, Cyz=Cyz, ξ2=xi(N, Sx, Vyy, Cyz))
end

function xi2_G1(u, κ, ε)
    X = u * exp(-u); x = X * (κ * (1 + ε) - 1); b2 = X * κ
    exp(u) * (1 + x / 2 - sqrt(x^2 / 4 + b2))
end

function report(name, pos, α)
    J = couplings(pos; α=α); N = size(J, 1)
    h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2))
    hb = mean(h); h2 = mean(h .^ 2); qb = mean(q); κ = hb^2 / qb; ε = var(h; corrected=false) / hb^2
    ex = best_squeezing(J); t = ex.t
    θ = 2t .* J; Q = vec(sum(θ .^ 2; dims=2)); M = θ * θ; u = 4t^2 * qb
    offM = [M[k, l] for k in 1:N, l in 1:N if k != l]
    quart = vec(sum(θ .^ 4; dims=2)) ./ 12
    @printf("\n=== %s  α=%g  N=%d ===\n", name, α, N)
    @printf("hbar=%.5f <h2>=%.5f qbar=%.5f  kappa=%.4f eps=%.4f   <h2>/qbar=%.4f  kappa(1+eps)=%.4f\n", hb, h2, qb, κ, ε, h2 / qb, κ * (1 + ε))
    @printf("exact: xi2=%.5f (%.3f dB)  t*=%.5f  contrast=%.4f\n", ex.ξ2, ex.ξ2dB, t, ex.contrast)
    @printf("u=4t²qbar=%.4f  Q_k: min %.4f max %.4f std %.4f   theta_max(nn)=%.4f  theta_max²=%.4f\n", u, minimum(Q), maximum(Q), std(Q), maximum(θ), maximum(θ)^2)
    @printf("M_kl(k≠l): max %.4f  mean %.2e  (max sinh-M rel err M²/6=%.2e)   M_kk=Q_k\n", maximum(offM), mean(offM), maximum(offM)^2 / 6)
    @printf("quartic cumulant Σ_j θ⁴/12: max %.2e  mean %.2e  (vs u/2=%.3f)\n", maximum(quart), mean(quart), u / 2)
    # sum rules
    s1 = sum(offM) / N; s1p = 4t^2 * (h2 - qb)
    s2 = (sum(θ)) / N; s2p = 2t * hb
    @printf("sum rule M: lhs %.10f rhs %.10f  rel diff %.1e\n", s1, s1p, abs(s1 - s1p) / abs(s1p))
    @printf("sum rule θ: lhs %.10f rhs %.10f  rel diff %.1e\n", s2, s2p, abs(s2 - s2p) / abs(s2p))
    # moments chain at t*
    m = ising_moments(J, t); n4 = N / 4
    @printf("%-9s %9s %9s %9s %9s\n", "level", "C=2Sx/N", "x=Vyy/n-1", "b=Cyz/n", "xi2(dB)")
    pr(l, S, V, C, X2) = @printf("%-9s %9.5f %9.5f %9.5f %9.3f\n", l, 2S / N, V / n4 - 1, C / n4, 10log10(X2))
    pr("exact", m.Sx, m.Vyy, m.Cyz, m.ξ2)
    for md in (:gfull, :lin_sinh, :glin, :hom)
        a = approx(J, t, md); pr(string(md), a.Sx, a.Vyy, a.Cyz, a.ξ2)
    end
    # closed-form G1 at same u
    X = u * exp(-u); xg = X * (κ * (1 + ε) - 1); bg = sqrt(κ * X)
    @printf("%-9s %9.5f %9.5f %9.5f %9.3f\n", "G1formula", exp(-u / 2), xg, bg, 10log10(xi2_G1(u, κ, ε)))
    # b two ways: e^{-u/2} 2t hbar vs sqrt(kappa X); and what one would get with <h2> instead of hbar²
    @printf("b = e^{-u/2}·2t·hbar = %.6f ; sqrt(κX) = %.6f ; sqrt(X<h2>/qbar) (wrong variant) = %.6f\n", exp(-u / 2) * 2t * hb, bg, sqrt(X * h2 / qb))
    # min over u of G1
    us = range(1e-3, 3, length=30001); vals = [xi2_G1(v, κ, ε) for v in us]; i = argmin(vals)
    @printf("G1 min: xi2=%.5f (%.3f dB) at u*=%.4f, t*=½√(u*/qbar)=%.5f  (exact t*=%.5f, exact u=%.4f)\n", vals[i], 10log10(vals[i]), us[i], 0.5sqrt(us[i] / qb), t, u)
end

report("dense 16x16", square_array(16), 3.0)
report("holes 16x16 f=0.5 seed1050", square_array(16; filling=0.5, rng=Xoshiro(1050)), 6.0)
report("holes 16x16 f=0.5 seed1050", square_array(16; filling=0.5, rng=Xoshiro(1050)), 3.0)
report("dense 16x16", square_array(16), 6.0)
