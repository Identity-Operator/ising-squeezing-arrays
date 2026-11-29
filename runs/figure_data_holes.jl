# Data for the 16×16 hole figures: example arrays (seed 1 per filling, same patterns as explore_defects.jl),
# each atom's total coupling Σ_j J_ij, and full squeezing-vs-time curves ξ²(t).
include("../src/squeezing_exact.jl")
using Printf, Random
function main()
    dir = joinpath(@__DIR__, "..", "data")
    open(joinpath(dir, "holes_arrays.csv"), "w") do io
        println(io, "filling,x,y,Jsum_a3")
        for f in (1.0, 0.9, 0.7, 0.5)
            pos = f == 1.0 ? square_array(16) : square_array(16; filling=f, rng=Xoshiro(1000 * 1 + round(Int, 100f)))
            J = couplings(pos; α=3.0); Js = vec(sum(J; dims=2))
            for i in 1:size(pos, 1); println(io, join((f, pos[i, 1], pos[i, 2], Js[i]), ",")); end
        end
    end
    open(joinpath(dir, "holes_curves.csv"), "w") do io
        println(io, "alpha,filling,t,xi2dB,contrast")
        t0 = time()
        for α in (3.0, 6.0), f in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
            pos = f == 1.0 ? square_array(16) : square_array(16; filling=f, rng=Xoshiro(1000 * 1 + round(Int, 100f)))
            J = couplings(pos; α=α); N = size(pos, 1)
            for t in range(0.005, 0.6, length=120)
                m = ising_moments(J, t)
                println(io, join((α, f, t, m.ξ2dB, m.Sx / (N / 2)), ","))
            end
            @printf("[%5.1fs] α=%g filling=%.1f done\n", time() - t0, α, f); flush(stdout)
        end
    end
end
main()
