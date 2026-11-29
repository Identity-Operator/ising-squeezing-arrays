# Exact Ising squeezing with spontaneous emission (decay |↑⟩→|↓⟩ at rate Γ, Lindblad L_k = √Γ σ⁻_k)
#   H = Σ_{i<j} J_ij σᶻ_i σᶻ_j,  initial |+x⟩^N
# Populations evolve classically and independently (H is diagonal), so each spin j outside the "coherent" set
# contributes an average over its decay history z_j(t'):
#   φ(c) = E[exp(2ic ∫₀ᵗ z_j)]      = ½e^{-2ict} + ½[e^{-Γt}e^{2ict} + Γ e^{-2ict}(e^{(4ic-Γ)t} − 1)/(4ic − Γ)]
#   ψ(c) = E[z_j(t) exp(2ic ∫₀ᵗ z_j)] = −½e^{-2ict} + ½[e^{-Γt}e^{2ict} − Γ e^{-2ict}(e^{(4ic-Γ)t} − 1)/(4ic − Γ)]
# and each coherent spin decays as e^{-Γt/2}:
#   ⟨σ⁺_k⟩ = ½ e^{-Γt/2} Π_{j≠k} φ(J_kj)
#   ⟨σ⁺_kσ⁺_l⟩ = ¼ e^{-Γt} Π_{j≠k,l} φ(J_kj+J_lj),   ⟨σ⁺_kσ⁻_l⟩ = ¼ e^{-Γt} Π_{j≠k,l} φ(J_kj−J_lj)
#   ⟨σ⁺_kσᶻ_l⟩ = ½ e^{-Γt/2} ψ(J_kl) Π_{j≠k,l} φ(J_kj),   ⟨σᶻ_k⟩ = e^{-Γt} − 1,   ⟨σᶻ_kσᶻ_l⟩ = ⟨σᶻ⟩²
# (Γ → 0 recovers the cosine formulas.) Squeezing: Wineland ξ² with the full 3×3 covariance, perpendicular to ⟨S⟩.
using LinearAlgebra, Base.Threads

@inline function φψ(c, t, Γ)
    Γ == 0 && return (cos(2c * t) + 0im, im * sin(2c * t))
    a = cis(-2c * t); b = exp(-Γ * t) * cis(2c * t)
    g = Γ * a * (exp((4im * c - Γ) * t) - 1) / (4im * c - Γ)
    (0.5 * (a + b + g), 0.5 * (-a + b - g))
end

function emission_moments(J, t, Γ)
    N = size(J, 1)
    Φ = Matrix{ComplexF64}(undef, N, N); Ψ = similar(Φ)
    for k in 1:N, j in 1:N
        f, p = φψ(J[k, j], t, Γ); Φ[k, j] = k == j ? 1.0 + 0im : f; Ψ[k, j] = p
    end
    Pk = [prod(@view Φ[k, :]) for k in 1:N]
    sp = 0.5 * exp(-Γ * t / 2) .* Pk                      # ⟨σ⁺_k⟩
    zm = exp(-Γ * t) - 1
    # ordered-pair sums of ⟨σ^a_k σ^b_l⟩, k≠l, for (a,b) ∈ {x,y}×{x,y} and {x,y}×z
    XX = zeros(N); YY = zeros(N); XY = zeros(N); XZ = zeros(N); YZ = zeros(N)
    @threads for k in 1:N
        xx = 0.0; yy = 0.0; xy = 0.0; xz = 0.0; yz = 0.0
        @inbounds for l in 1:N
            l == k && continue
            pp = 1.0 + 0im; pm = 1.0 + 0im; pk = 1.0 + 0im
            for j in 1:N
                (j == k || j == l) && continue
                pp *= φψ(J[k, j] + J[l, j], t, Γ)[1]
                pm *= φψ(J[k, j] - J[l, j], t, Γ)[1]
                pk *= Φ[k, j]
            end
            A = 0.25 * exp(-Γ * t) * pp; B = 0.25 * exp(-Γ * t) * pm
            Cz = 0.5 * exp(-Γ * t / 2) * Ψ[k, l] * pk          # ⟨σ⁺_k σᶻ_l⟩
            xx += 2 * real(A + B); yy += 2 * real(B - A); xy += 2 * (imag(A) - imag(B))
            xz += 2 * real(Cz); yz += 2 * imag(Cz)
        end
        XX[k] = xx; YY[k] = yy; XY[k] = xy; XZ[k] = xz; YZ[k] = yz
    end
    Sx = sum(real, sp); Sy = sum(imag, sp); Sz = N / 2 * zm
    ZZ = N * (N - 1) * zm^2
    m = [Sx, Sy, Sz]
    C = zeros(3, 3)
    C[1, 1] = N / 4 + sum(XX) / 4 - Sx^2; C[2, 2] = N / 4 + sum(YY) / 4 - Sy^2; C[3, 3] = N / 4 + ZZ / 4 - Sz^2
    C[1, 2] = C[2, 1] = sum(XY) / 4 - Sx * Sy
    C[1, 3] = C[3, 1] = sum(XZ) / 4 - Sx * Sz
    C[2, 3] = C[3, 2] = sum(YZ) / 4 - Sy * Sz
    n = m / norm(m); e1 = normalize(cross(n, abs(n[3]) < 0.9 ? [0, 0, 1.0] : [1.0, 0, 0])); e2 = cross(n, e1)
    P = [e1 e2]; Vmin = eigmin(Symmetric(P' * C * P))
    (ξ2=N * Vmin / dot(m, m), ξ2dB=10log10(N * Vmin / dot(m, m)), S=m, C=C)
end

function best_emission(J, Γ; t0, span=(0.3, 1.6), npts=27)
    f(t) = emission_moments(J, t, Γ).ξ2; ts = t0 .* range(span..., length=npts); v = f.(ts); i = argmin(v)
    a, b = ts[max(i - 1, 1)], ts[min(i + 1, end)]; g = (sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a); f1, f2 = f(x1), f(x2)
    for _ in 1:22
        f1 < f2 ? ((b, x2, f2) = (x2, x1, f1); x1 = b - g * (b - a); f1 = f(x1)) : ((a, x1, f1) = (x1, x2, f2); x2 = a + g * (b - a); f2 = f(x2))
    end
    (ξ2dB=10log10(min(f1, f2)), t=(a + b) / 2)
end

# ---------------- brute-force Lindblad (validation, N ≲ 7)
function lindblad_squeezing(J, ts, Γ; dt=2e-4)
    N = size(J, 1); D = 2^N
    z = [((a >> (k - 1)) & 1 == 0 ? 1.0 : -1.0) for a in 0:D-1, k in 1:N]
    E = [sum(J[i, j] * z[a, i] * z[a, j] for i in 1:N for j in i+1:N; init=0.0) for a in 1:D]
    sm = [zeros(D, D) for _ in 1:N]                      # σ⁻_k: |↑⟩(bit 0) → |↓⟩(bit 1)
    for k in 1:N, a in 0:D-1
        ((a >> (k - 1)) & 1) == 0 && (sm[k][(a|(1 << (k - 1)))+1, a+1] = 1.0)
    end
    Hd = Diagonal(E); nup = sum(sm[k]' * sm[k] for k in 1:N)
    ψ0 = fill(1 / sqrt(D), D); ρ = ComplexF64.(ψ0 * ψ0')
    L(ρ) = -im * (Hd * ρ - ρ * Hd) + Γ * (sum(sm[k] * ρ * sm[k]' for k in 1:N) - 0.5 * (nup * ρ + ρ * nup))
    Sx = sum(0.5 * (sm[k] + sm[k]') for k in 1:N); Sy = sum(0.5im * (sm[k] - sm[k]') for k in 1:N)   # σʸ = i(σ⁻ − σ⁺)
    Sz = Diagonal(0.5 .* vec(sum(z; dims=2)))
    out = []; t = 0.0
    for tt in ts
        while t < tt - 1e-12
            h = min(dt, tt - t); k1 = L(ρ); k2 = L(ρ + h / 2 * k1); k3 = L(ρ + h / 2 * k2); k4 = L(ρ + h * k3)
            ρ += h / 6 * (k1 + 2k2 + 2k3 + k4); t += h
        end
        ops = (Sx, Sy, Sz); m = [real(tr(ρ * O)) for O in ops]
        C = [real(tr(ρ * (ops[a] * ops[b] + ops[b] * ops[a]) / 2)) - m[a] * m[b] for a in 1:3, b in 1:3]
        n = m / norm(m); e1 = normalize(cross(n, abs(n[3]) < 0.9 ? [0, 0, 1.0] : [1.0, 0, 0])); e2 = cross(n, e1)
        P = [e1 e2]; push!(out, (ξ2=N * eigmin(Symmetric(P' * C * P)) / dot(m, m), S=m))
    end
    out
end
