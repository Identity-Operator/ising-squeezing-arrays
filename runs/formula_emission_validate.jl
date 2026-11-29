# Test of the spontaneous-emission formula (runs/formula_emission.jl) beyond the 12x12 square used so far:
# other sizes, alpha = 6, holes, a rectangle, the triangular lattice and soft-core couplings, each at several
# emission rates Gamma (units of the nearest-neighbour coupling; V0 = 1 for soft-core). Exact = src/emission_exact.jl.
#   julia -t auto runs/formula_emission_validate.jl
# Output: data/emission_validate.csv (case,N,kappa,eps,Gamma,exact_dB,formula_dB,diff_dB,t_exact,t_formula)
include("../src/squeezing_exact.jl"); include("../src/emission_exact.jl"); include("formula_emission.jl")
using Printf, Random, Statistics
const OUT = joinpath(@__DIR__, "..", "data"); const T0 = time()
tri(N) = (L = round(Int, sqrt(N)); reduce(vcat, [[x + 0.5 * (y % 2) y * sqrt(3) / 2] for y in 0:L-1 for x in 0:L-1]))
rect(Lx, Ly) = reduce(vcat, [[Float64(x) Float64(y)] for y in 1:Ly for x in 1:Lx])
function softcore(pos, Rc)
    N = size(pos, 1); J = zeros(N, N)
    for i in 1:N, j in i+1:N
        r = hypot(pos[i, 1] - pos[j, 1], pos[i, 2] - pos[j, 2]); J[i, j] = J[j, i] = 1 / (1 + (r / Rc)^6)
    end
    J
end
cases = [("square 8x8 a=3", couplings(square_array(8); α=3.0)),
         ("square 16x16 a=3", couplings(square_array(16); α=3.0)),
         ("square 16x16 a=6", couplings(square_array(16); α=6.0)),
         ("16x16 70% filled a=3", couplings(square_array(16; filling=0.7, rng=Xoshiro(70)); α=3.0)),
         ("16x16 70% filled a=6", couplings(square_array(16; filling=0.7, rng=Xoshiro(70)); α=6.0)),
         ("rectangle 32x8 a=3", couplings(rect(32, 8); α=3.0)),
         ("triangular 16x16 a=3", couplings(tri(256); α=3.0)),
         ("soft-core 16x16 Rc=1.5", softcore(square_array(16), 1.5))]
Γs = (0.1, 0.3, 1.0)
ntot = length(cases) * length(Γs); n = 0
open(joinpath(OUT, "emission_validate.csv"), "w") do io
    println(io, "case,N,kappa,eps,Gamma,exact_dB,formula_dB,diff_dB,t_exact,t_formula")
    for (name, J) in cases
        h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2)); κ = mean(h)^2 / mean(q); ε = var(h; corrected=false) / mean(h)^2
        t0 = best_squeezing(J).t
        for Γ in Γs
            global n += 1
            el = time() - T0
            @printf("[%7.1fs] stage %d/%d (%.0f%%) %s, Gamma=%g | ETA %s\n", el, n, ntot, 100 * (n - 1) / ntot, name, Γ,
                    n > 1 ? @sprintf("%.0fs", el / (n - 1) * (ntot - n + 1)) : "?"); flush(stdout)
            e = best_emission(J, Γ; t0=t0, npts=15)
            fd, ft = formula_emission(J, Γ)
            println(io, join((name, size(J, 1), κ, ε, Γ, e.ξ2dB, fd, fd - e.ξ2dB, e.t, ft), ",")); flush(io)
            @printf("            exact %6.2f dB | formula %6.2f dB | diff %+.2f dB\n", e.ξ2dB, fd, fd - e.ξ2dB); flush(stdout)
        end
    end
end
@printf("[%7.1fs] ALL DONE\n", time() - T0)
