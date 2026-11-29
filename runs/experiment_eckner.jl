# Coherent squeezing ceiling for the layouts of Eckner et al., Nature 621, 734 (2023) (arXiv:2303.08078).
# Soft-core dressed interaction V_ij = V0/[1+(r/Rb)^6] with their fitted Rb = 4.9 a_lat, V0 = h x 46.4 kHz.
# Their H = (1/4) sum V_ij sz sz; we take the sum over pairs i<j, i.e. J_ij = V_ij/4 (if the sum runs over i!=j,
# J_ij = V_ij/2 and all times halve; kappa, epsilon and the squeezing do not depend on this factor).
# Layouts: 2x2 and 5x14 at spacing (3,2) a_lat, 4x4 at spacing 2 a_lat; full filling and random filling 98% / 92%.
#   julia -t auto runs/experiment_eckner.jl      Output: data/experiment_eckner.csv
include("../src/squeezing_exact.jl"); include("formula_emission.jl")
using Printf, Random, Statistics
const OUT = joinpath(@__DIR__, "..", "data"); const T0 = time()
const RB = 4.9; const V0 = 2π * 46.4e3                       # rad/s
grid(nx, ny, dx, dy) = reduce(vcat, [[dx * x dy * y] for y in 0:ny-1 for x in 0:nx-1])
function Jmat(pos)
    N = size(pos, 1); J = zeros(N, N)
    for i in 1:N, j in i+1:N
        r = hypot(pos[i, 1] - pos[j, 1], pos[i, 2] - pos[j, 2]); J[i, j] = J[j, i] = 0.25 / (1 + (r / RB)^6)
    end
    J
end
layouts = [("2x2 spacing 3x2", grid(2, 2, 3, 2)), ("4x4 spacing 2x2", grid(4, 4, 2, 2)),
           ("5x14 spacing 3x2", grid(5, 14, 3, 2)), ("14x5 spacing 3x2", grid(14, 5, 3, 2))]
fills = (1.0, 0.98, 0.92); npat = 20
ntot = length(layouts) * length(fills); n = 0
open(joinpath(OUT, "experiment_eckner.csv"), "w") do io
    println(io, "layout,filling,N_mean,kappa,eps,exact_dB,formula_dB,t_exact_us,t_formula_us")
    for (name, pos) in layouts, f in fills
        global n += 1
        @printf("[%6.1fs] stage %d/%d (%.0f%%) %s filling %.2f\n", time() - T0, n, ntot, 100 * (n - 1) / ntot, name, f); flush(stdout)
        res = []
        for p in 1:(f == 1.0 ? 1 : npat)
            keep = f == 1.0 ? trues(size(pos, 1)) : (rand(Xoshiro(100p), size(pos, 1)) .< f)
            sum(keep) < 3 && continue
            J = Jmat(pos[keep, :])
            h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2)); κ = mean(h)^2 / mean(q); ε = var(h; corrected=false) / mean(h)^2
            r = best_squeezing(J); fd, ft = formula_emission(J, 0.0)
            push!(res, (size(J, 1), κ, ε, r.ξ2dB, fd, r.t / V0 * 1e6, ft / V0 * 1e6))
        end
        m = [mean(getindex.(res, k)) for k in 1:7]
        println(io, join((name, f, m...), ",")); flush(io)
        @printf("        N=%.1f kappa=%.2f eps=%.3f | exact %6.2f dB | F %6.2f dB | t* exact %.2f us, F %.2f us\n", m...); flush(stdout)
    end
end
@printf("[%6.1fs] ALL DONE\n", time() - T0)
