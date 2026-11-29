# (A) Spontaneous emission vs dephasing (exact) and the formula with γ_eff = Γ/2; (B) soft-core Rydberg-dressed couplings.
include("../src/squeezing_exact.jl"); include("../src/emission_exact.jl")
using Printf, Random, Statistics
const OUT = joinpath(@__DIR__, "..", "data")
function deph_best(J, γ; t0)                      # exact with pure dephasing (coherences × e^{-γt})
    f(t) = (m = ising_moments(J, t); N = size(J, 1); Sx = m.Sx * exp(-γ * t); Vyy = N / 4 + (m.Vyy - N / 4) * exp(-2γ * t); Cyz = m.Cyz * exp(-γ * t);
            Vmin = (Vyy + N / 4) / 2 - sqrt(((Vyy - N / 4) / 2)^2 + Cyz^2); N * Vmin / Sx^2)
    ts = t0 .* range(0.3, 1.6, length=27); 10log10(minimum(f.(ts)))
end
function formula(J; γ=0.0)
    h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2)); κ = mean(h)^2 / mean(q); ε = var(h; corrected=false) / mean(h)^2
    best = Inf
    for u in 0.005:0.0005:2.5
        t = 0.5 * sqrt(u / mean(q)); d = exp(-γ * t); X = u * exp(-u); x = X * (κ * (1 + ε) - 1) * d^2
        best = min(best, exp(u) / d^2 * (1 + x / 2 - sqrt(x^2 / 4 + κ * X * d^2)))
    end
    10log10(best), κ, ε
end
function main()
    T0 = time()
    open(joinpath(OUT, "emission.csv"), "w") do io
        println(io, "alpha,filling,Gamma,emission_dB,emission_t,dephasing_dB,formula_dB")
        cases = [(α, f) for α in (3.0, 6.0) for f in (1.0, 0.7)]; n = 0
        for (α, f) in cases
            pos = f == 1.0 ? square_array(12) : square_array(12; filling=f, rng=Xoshiro(70))
            J = couplings(pos; α=α); t0 = best_squeezing(J).t
            for Γ in (0.0, 0.03, 0.1, 0.3, 1.0)
                e = best_emission(J, Γ; t0=t0, npts=15)
                println(io, join((α, f, Γ, e.ξ2dB, e.t, deph_best(J, Γ / 2; t0=t0), formula(J; γ=Γ / 2)[1]), ","))
            end
            n += 1; el = time() - T0
            @printf("[%5.1fs] emission %d/%d (α=%g, filling %.1f) done | ETA %.0fs\n", el, n, length(cases), α, f, el / n * (length(cases) - n)); flush(stdout)
        end
    end
    open(joinpath(OUT, "softcore.csv"), "w") do io
        println(io, "Rc,filling,N,kappa,eps,exact_dB,formula_dB,t_exact")
        for Rc in (0.7, 1.0, 1.5, 2.0, 3.0), f in (1.0, 0.7)
            pos = f == 1.0 ? square_array(16) : square_array(16; filling=f, rng=Xoshiro(1070))
            N = size(pos, 1); J = zeros(N, N)
            for i in 1:N, j in i+1:N
                r = hypot(pos[i, 1] - pos[j, 1], pos[i, 2] - pos[j, 2]); J[i, j] = J[j, i] = 1 / (1 + (r / Rc)^6)
            end
            r = best_squeezing(J); fm, κ, ε = formula(J)
            println(io, join((Rc, f, N, κ, ε, r.ξ2dB, fm, r.t), ","))
            @printf("[%5.1fs] soft-core R_c=%.1f filling %.1f: κ=%5.2f ε=%.3f | exact %6.2f dB | formula %6.2f dB (diff %+.2f)\n",
                    time() - T0, Rc, f, κ, ε, r.ξ2dB, fm, fm - r.ξ2dB); flush(stdout)
        end
    end
end
main()
