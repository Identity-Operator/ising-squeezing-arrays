# First look: how do holes (incomplete filling) affect optimal Ising squeezing in a 2D square array?
# Compare a 16×16 array with random holes against defect-free arrays with the same atom number.
# Writes data/defects.csv. Prints progress per configuration.
include("../src/squeezing_exact.jl")
using Printf, Random
function main()
    mkpath(joinpath(@__DIR__, "..", "data")); path = joinpath(@__DIR__, "..", "data", "defects.csv")
    open(path, "w") do io; println(io, "kind,alpha,L,filling,seed,N,xi2dB,t,contrast"); end
    out(r) = open(path, "a") do io; println(io, join(r, ",")); end
    t0 = time()
    for α in (3.0, 6.0)
        for L in 6:16                                      # defect-free reference arrays
            r = best_squeezing(couplings(square_array(L); α=α))
            out(("dense", α, L, 1.0, 0, L^2, r.ξ2dB, r.t, r.contrast))
        end
        @printf("[%6.1fs] α=%g: defect-free reference L=6..16 done\n", time() - t0, α); flush(stdout)
        for f in (0.9, 0.8, 0.7, 0.6, 0.5), seed in 1:8
            pos = square_array(16; filling=f, rng=Xoshiro(1000 * seed + round(Int, 100f)))
            r = best_squeezing(couplings(pos; α=α))
            out(("holes", α, 16, f, seed, size(pos, 1), r.ξ2dB, r.t, r.contrast))
        end
        @printf("[%6.1fs] α=%g: 16×16 with holes done\n", time() - t0, α); flush(stdout)
    end
end
main()
