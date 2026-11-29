# Exact spin squeezing for Ising interactions with arbitrary couplings (any geometry, holes, disorder)
#
#   H = Σ_{i<j} J_ij σᶻ_i σᶻ_j ,   initial state |+x⟩^N ,   S = ½ Σ σ
#
# σᶻ is conserved, so |ψ(t)⟩ = 2^{-N/2} Σ_z e^{-iE(z)t}|z⟩ and all needed correlators are products of cosines:
#   ⟨σ⁺_k⟩        = ½ Π_{j≠k}   cos(2 J_kj t)
#   ⟨σ⁺_k σ⁺_l⟩   = ¼ Π_{j≠k,l} cos(2t (J_kj + J_lj))
#   ⟨σ⁺_k σ⁻_l⟩   = ¼ Π_{j≠k,l} cos(2t (J_kj − J_lj))
#   ⟨σ⁺_k σᶻ_l⟩   = (i/2) sin(2 J_kl t) Π_{j≠k,l} cos(2 J_kj t)
# ⇒ ⟨Sˣ⟩ = ½ Σ_k Π_{j≠k} cos(2J_kj t),   ⟨Sʸ⟩ = ⟨Sᶻ⟩ = 0,   Var Sᶻ = N/4,
#   Var Sʸ = N/4 + ⅛ Σ_{k≠l} [Π cos(2t(J_kj−J_lj)) − Π cos(2t(J_kj+J_lj))],
#   Cov(Sʸ,Sᶻ) = ¼ Σ_{k≠l} sin(2J_kl t) Π_{j≠k,l} cos(2J_kj t).
# Wineland squeezing: ξ² = N · V_min / ⟨Sˣ⟩², V_min = smallest eigenvalue of the (y,z) covariance matrix.
# Cost O(N³) per time point (threaded over k).
# (Same structure as the arbitrary-range Ising solutions of Foss-Feig et al., PRA 87, 042101 (2013),
#  and van den Worm et al., NJP 15, 083007 (2013).)

using LinearAlgebra, Random, Base.Threads

# ---------------- geometry
"""Square L×L array (spacing 1). filling < 1 removes sites at random; σ_pos adds Gaussian position disorder."""
function square_array(L; filling=1.0, σ_pos=0.0, rng=Xoshiro(1))
    pos = [(Float64(x), Float64(y)) for y in 1:L for x in 1:L]
    keep = filling < 1 ? (rand(rng, length(pos)) .< filling) : trues(length(pos))
    pos = pos[keep]
    σ_pos > 0 && (pos = [(x + σ_pos * randn(rng), y + σ_pos * randn(rng)) for (x, y) in pos])
    reduce(vcat, [[x y] for (x, y) in pos])          # N×2 matrix
end

"""J_ij = J0 / r_ij^α (open array, no cutoff). α = 0 gives all-to-all with J_ij = J0."""
function couplings(pos; α=3.0, J0=1.0)
    N = size(pos, 1); J = zeros(N, N)
    for i in 1:N, j in i+1:N
        r = hypot(pos[i, 1] - pos[j, 1], pos[i, 2] - pos[j, 2])
        J[i, j] = J[j, i] = J0 / r^α
    end
    J
end

# ---------------- exact formulas
function ising_moments(J, t)
    N = size(J, 1)
    c1 = [cos(2 * J[k, j] * t) for k in 1:N, j in 1:N]   # cos(2 J_kj t) (diagonal = 1, harmless in products)
    s1 = [sin(2 * J[k, j] * t) for k in 1:N, j in 1:N]   # sin(2 J_kj t)
    P = [prod(@view c1[k, :]) for k in 1:N]               # Π_{j≠k} cos(2J_kj t)
    Sx = 0.5 * sum(P)
    accY = zeros(N); accC = zeros(N)                      # one slot per k (thread-safe)
    @threads for k in 1:N
        ay = 0.0; ac = 0.0
        @inbounds for l in 1:N
            l == k && continue
            pm = 1.0; pp = 1.0
            for j in 1:N
                (j == k || j == l) && continue
                cc = c1[j, k] * c1[j, l]; ss = s1[j, k] * s1[j, l]   # cos(a ∓ b) = cos a cos b ± sin a sin b (J symmetric)
                pm *= cc + ss
                pp *= cc - ss
            end
            ay += pm - pp
            # Π_{j≠k,l} cos(2J_kj t) = P_k / cos(2J_kl t); avoid dividing by ~0
            ckl = c1[k, l]
            pk = abs(ckl) > 1e-12 ? P[k] / ckl : prod(c1[k, j] for j in 1:N if j != k && j != l)
            ac += sin(2 * J[k, l] * t) * pk
        end
        accY[k] = ay; accC[k] = ac
    end
    Vyy = N / 4 + sum(accY) / 8
    Vzz = N / 4
    Cyz = sum(accC) / 4
    Vmin = (Vyy + Vzz) / 2 - sqrt(((Vyy - Vzz) / 2)^2 + Cyz^2)
    ξ2 = N * Vmin / Sx^2
    (Sx=Sx, Vyy=Vyy, Vzz=Vzz, Cyz=Cyz, Vmin=Vmin, ξ2=ξ2, ξ2dB=10 * log10(ξ2))
end

ising_squeezing(J, ts) = [ising_moments(J, t) for t in ts]

# ---------------- brute-force exact evolution (validation only, N ≲ 14)
function ed_squeezing(J, ts)
    N = size(J, 1); D = 2^N
    z = [((a >> (k - 1)) & 1 == 0 ? 1.0 : -1.0) for a in 0:D-1, k in 1:N]
    E = [sum(J[i, j] * z[a, i] * z[a, j] for i in 1:N for j in i+1:N; init=0.0) for a in 1:D]
    Sz = 0.5 .* vec(sum(z; dims=2))
    out = []
    for t in ts
        ψ = exp.(-im .* E .* t) ./ sqrt(D)
        Sxψ = zeros(ComplexF64, D); Syψ = zeros(ComplexF64, D)
        for k in 1:N, a in 0:D-1
            b = a ⊻ (1 << (k - 1))                       # σ^x_k |a⟩ = |b⟩, σ^y_k |a⟩ = i z_a |b⟩
            Sxψ[b+1] += 0.5 * ψ[a+1]
            Syψ[b+1] += 0.5 * im * z[a+1, k] * ψ[a+1]
        end
        Szψ = Sz .* ψ
        Sx = real(dot(ψ, Sxψ)); Sy = real(dot(ψ, Syψ))
        Vyy = real(dot(Syψ, Syψ)) - Sy^2; Vzz = real(dot(Szψ, Szψ))
        Cyz = real(dot(Syψ, Szψ)) - Sy * 0.0
        Vmin = (Vyy + Vzz) / 2 - sqrt(((Vyy - Vzz) / 2)^2 + Cyz^2)
        push!(out, (Sx=Sx, Vyy=Vyy, Vzz=Vzz, Cyz=Cyz, ξ2=N * Vmin / Sx^2))
    end
    out
end

# ---------------- optimal squeezing
"""Best (smallest) ξ² over time. Geometric scan from small t until ξ² has clearly passed its first minimum
(rises to > min + 3 dB, or above 1), then golden-section refinement. Returns (ξ2, ξ2dB, t, contrast = ⟨Sx⟩/(N/2))."""
function best_squeezing(J; t0=nothing, grow=1.25, tmax=1e4)
    N = size(J, 1)
    f(t) = ising_moments(J, t).ξ2
    t = isnothing(t0) ? 0.02 / maximum(abs, J) : t0
    ts = Float64[]; vals = Float64[]
    while t < tmax
        push!(ts, t); push!(vals, f(t))
        m = minimum(vals)
        (m < 1 && (vals[end] > 2 * m || vals[end] > 1)) && break   # passed the first minimum
        t *= grow
    end
    i = argmin(vals)
    a = i > 1 ? ts[i-1] : ts[1] / grow; b = i < length(ts) ? ts[i+1] : ts[i] * grow
    g = (sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a); f1, f2 = f(x1), f(x2)
    for _ in 1:30
        if f1 < f2; b, x2, f2 = x2, x1, f1; x1 = b - g * (b - a); f1 = f(x1)
        else;       a, x1, f1 = x1, x2, f2; x2 = a + g * (b - a); f2 = f(x2); end
    end
    tb = (a + b) / 2; mm = ising_moments(J, tb)
    (ξ2=mm.ξ2, ξ2dB=mm.ξ2dB, t=tb, contrast=mm.Sx / (N / 2), nevals=length(ts) + 32)
end
