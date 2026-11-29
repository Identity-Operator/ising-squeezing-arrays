# Validate the exact Ising squeezing formulas against brute-force evolution on small arrays,
# and against the one-axis-twisting (all-to-all) limit.
include("../src/squeezing_exact.jl")
using Printf

function check(label, J, ts)
    a = ising_squeezing(J, ts); b = ed_squeezing(J, ts)
    err = maximum(max(abs(x.Sx - y.Sx), abs(x.Vyy - y.Vyy), abs(x.Cyz - y.Cyz)) for (x, y) in zip(a, b))
    rel = maximum(abs(x.ξ2 - y.ξ2) / abs(y.ξ2) for (x, y) in zip(a, b) if abs(y.Sx) > 1e-6 * size(J, 1))   # skip ⟨Sx⟩ = 0 points (ξ² = 0/0)
    best = argmin([x.ξ2 for x in a])
    @printf("%-52s N=%2d  moments: max abs err %.1e | ξ²: max rel err %.1e | best ξ² = %.3f (%.2f dB) at t=%.2f\n",
            label, size(J, 1), err, rel, a[best].ξ2, a[best].ξ2dB, ts[best])
end

ts = collect(0.0:0.05:3.0)
check("4×3 array, α=3, no holes", couplings(square_array(3; filling=1.0)[1:9, :]; α=3.0), ts)
p = square_array(4; filling=0.75, rng=Xoshiro(5)); p = p[1:min(end, 12), :]
check("4×4 array, α=3, random holes (75% filling)", couplings(p; α=3.0), ts)
p = square_array(4; filling=0.8, σ_pos=0.15, rng=Xoshiro(9)); p = p[1:min(end, 12), :]
check("4×4 array, α=6, holes + position disorder σ=0.15", couplings(p; α=6.0), ts)
p = square_array(4; rng=Xoshiro(2)); p = p[1:12, :]
check("12 spins, α=0 (all-to-all, one-axis twisting), J=1/N", couplings(p; α=0.0, J0=1 / 12), collect(0.0:0.2:12.0))
