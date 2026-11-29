# Does adding the x⁴ cumulant (log cos y ≈ -y²/2 - y⁴/12) to Gfull recover the exact moments?
include("../src/squeezing_exact.jl")
using Printf, Random, Statistics
vmin(V, W, C) = (V + W) / 2 - sqrt(((V - W) / 2)^2 + C^2)
function g4(J, t)
    N = size(J, 1); θ = 2t .* J
    lc(y) = -y^2 / 2 - y^4 / 12
    Sx = 0.5 * sum(exp(sum(lc(θ[k, j]) for j in 1:N)) for k in 1:N); vy = 0.0; cy = 0.0
    for k in 1:N, l in 1:N
        k == l && continue
        am = 0.0; ap = 0.0; ac = 0.0
        for j in 1:N
            (j == k || j == l) && continue
            am += lc(θ[k, j] - θ[l, j]); ap += lc(θ[k, j] + θ[l, j]); ac += lc(θ[k, j])
        end
        vy += exp(am) - exp(ap); cy += sin(θ[k, l]) * exp(ac)
    end
    V = N / 4 + vy / 8; C = cy / 4
    (Sx=Sx, V=V, C=C, ξ2=N * vmin(V, N / 4, C) / Sx^2)
end
for (nm, pos, α) in (("dense α=3", square_array(16), 3.0), ("holes α=6", square_array(16; filling=0.5, rng=Xoshiro(1050)), 6.0))
    J = couplings(pos; α=α); N = size(J, 1); t = best_squeezing(J).t
    m = ising_moments(J, t); g = g4(J, t)
    @printf("%s: exact x=%.5f b=%.5f C=%.5f xi2=%.3f dB | G+x⁴ x=%.5f b=%.5f C=%.5f xi2=%.3f dB\n", nm,
        m.Vyy / (N / 4) - 1, m.Cyz / (N / 4), 2m.Sx / N, m.ξ2dB, g.V / (N / 4) - 1, g.C / (N / 4), 2g.Sx / N, 10log10(g.ξ2))
end
