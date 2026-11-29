# Leading-order formula with spontaneous emission (rate Γ), no fitted parameters. Γ = 0 reduces to F(κ, ε).
# Decay statistics of one spin (z = ±1 with prob ½, decays up→down at rate Γ), with Z = ∫₀ᵗ z:
#   m1 = E[Z] = (1−e^{-Γt})/Γ − t,   v = Var Z,   w = Cov(z(t), Z),   z̄ = e^{-Γt} − 1
# Moments (normalised by N/4), u = 4 v q̄, X = u e^{-u}, D = exp(−2 m1² h̄² ε) (inhomogeneous precession):
#   C⊥ = e^{-Γt/2} e^{-u/2} D,  Var Sʸ' = 1 + e^{-Γt} D² X[κ(1+ε) − 1],  Cov = e^{-Γt/2} D e^{-u/2} 2 w h̄,  Var Sᶻ = 1 − z̄²
# Squeezing perpendicular to the tilted mean spin (tilt from z̄); Var along the tilted axis ≈ cos²β Var Sᶻ + sin²β (1 − C⊥²).
using Statistics
function formula_emission(J, Γ; tmax=nothing)
    h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2)); hb = mean(h); qb = mean(q)
    κ = hb^2 / qb; ε = var(h; corrected=false) / hb^2
    tmax = isnothing(tmax) ? 2.0 / sqrt(qb) : tmax
    best = Inf; tb = 0.0
    for t in range(1e-4, tmax, length=4000)
        if Γ == 0
            m1 = 0.0; v = t^2; w = t; zb = 0.0
        else
            E = exp(-Γ * t); m1 = (1 - E) / Γ - t
            EY = 0.5 * (1 - E) / Γ; EY2 = (1 - E * (1 + Γ * t)) / Γ^2
            v = 4 * (EY2 - EY^2); w = 2E * (t - (1 - E) / (2Γ)); zb = E - 1
        end
        u = 4v * qb; X = u * exp(-u); D = exp(-2 * m1^2 * hb^2 * ε); e1 = exp(-Γ * t / 2)
        Cp = e1 * exp(-u / 2) * D
        Vyy = 1 + e1^2 * D^2 * X * (κ * (1 + ε) - 1)
        b = e1 * D * exp(-u / 2) * 2 * w * hb
        Vzz = 1 - zb^2; m2 = Cp^2 + zb^2; cb2 = Cp^2 / m2; sb2 = zb^2 / m2
        Vn = cb2 * Vzz + sb2 * (1 - Cp^2); c = sqrt(cb2) * b
        Vmin = (Vyy + Vn) / 2 - sqrt(((Vyy - Vn) / 2)^2 + c^2)
        ξ2 = Vmin / m2
        ξ2 < best && (best = ξ2; tb = t)
    end
    10log10(best), tb
end
