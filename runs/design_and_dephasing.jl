# (1) Design rules from the formula F(κ, ε), checked against exact; (2) pure dephasing, exact and formula.
# Pure dephasing (rate γ, coherences ∝ e^{-γt}) commutes with the Ising Hamiltonian, so the exact moments are
# multiplied: ⟨Sx⟩ → ⟨Sx⟩e^{-γt}, pair terms of Var Sy → ×e^{-2γt}, Cov(Sy,Sz) → ×e^{-γt}; Var Sz unchanged.
include("../src/squeezing_exact.jl")
using Printf, Random, Statistics
const OUT = joinpath(@__DIR__, "..", "data")

function ising_moments_γ(J, t, γ)
    m = ising_moments(J, t); N = size(J, 1)
    Sx = m.Sx * exp(-γ * t); Vyy = N / 4 + (m.Vyy - N / 4) * exp(-2γ * t); Vzz = N / 4; Cyz = m.Cyz * exp(-γ * t)
    Vmin = (Vyy + Vzz) / 2 - sqrt(((Vyy - Vzz) / 2)^2 + Cyz^2); N * Vmin / Sx^2
end
function best_γ(J, γ; t0)
    f(t) = ising_moments_γ(J, t, γ); ts = t0 .* (0.3:0.05:1.6); v = f.(ts); i = argmin(v)
    a, b = ts[max(i - 1, 1)], ts[min(i + 1, end)]; g = (sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a); f1, f2 = f(x1), f(x2)
    for _ in 1:25
        f1 < f2 ? ((b, x2, f2) = (x2, x1, f1); x1 = b - g * (b - a); f1 = f(x1)) : ((a, x1, f1) = (x1, x2, f2); x2 = a + g * (b - a); f2 = f(x2))
    end
    10log10(min(f1, f2))
end
# formula F(κ, ε) with dephasing: x → x e^{-2γt}, b → b e^{-γt}, C² → C² e^{-2γt}, t = ½√(u/q̄)
function formula(J; γ=0.0)
    h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2)); κ = mean(h)^2 / mean(q); ε = var(h; corrected=false) / mean(h)^2
    best = Inf
    for u in 0.005:0.0005:2.5
        t = 0.5 * sqrt(u / mean(q)); d = exp(-γ * t)
        X = u * exp(-u); x = X * (κ * (1 + ε) - 1) * d^2; b2 = κ * X * d^2
        best = min(best, exp(u) / d^2 * (1 + x / 2 - sqrt(x^2 / 4 + b2)))
    end
    10log10(best), κ, ε
end
tri(N) = (L = round(Int, sqrt(N)); reduce(vcat, [[x + 0.5 * (y % 2) y * sqrt(3) / 2] for y in 0:L-1 for x in 0:L-1]))
disk(R) = reduce(vcat, [[Float64(x) Float64(y)] for x in -R:R for y in -R:R if x^2 + y^2 <= R^2])
rect(Lx, Ly) = reduce(vcat, [[Float64(x) Float64(y)] for y in 1:Ly for x in 1:Lx])

function main()
    t0 = time()
    open(joinpath(OUT, "design_geometry.csv"), "w") do io
        println(io, "alpha,geometry,N,kappa,eps,formula_dB,exact_dB")
        geoms = [("square 16×16", rect(16, 16)), ("rectangle 32×8", rect(32, 8)), ("rectangle 64×4", rect(64, 4)),
                 ("ladder 128×2", rect(128, 2)), ("chain 256", rect(256, 1)), ("disk (R=9)", disk(9)), ("triangular 16×16", tri(256))]
        for α in (3.0, 6.0), (name, pos) in geoms
            J = couplings(pos; α=α); f, κ, ε = formula(J); r = best_squeezing(J)
            println(io, join((α, name, size(pos, 1), κ, ε, f, r.ξ2dB), ","))
            @printf("[%5.1fs] α=%g %-18s N=%3d κ=%5.2f ε=%.3f | formula %6.2f dB | exact %6.2f dB\n", time() - t0, α, name, size(pos, 1), κ, ε, f, r.ξ2dB); flush(stdout)
        end
    end
    open(joinpath(OUT, "dephasing.csv"), "w") do io
        println(io, "alpha,filling,gamma,formula_dB,exact_dB")
        for α in (3.0, 6.0), fl in (1.0, 0.7)
            pos = fl == 1.0 ? square_array(16) : square_array(16; filling=fl, rng=Xoshiro(1070))
            J = couplings(pos; α=α); t0b = best_squeezing(J).t
            for γ in (0.0, 0.1, 0.3, 1.0, 3.0)
                f, _, _ = formula(J; γ=γ); e = best_γ(J, γ; t0=t0b)
                println(io, join((α, fl, γ, f, e), ","))
            end
            @printf("[%5.1fs] dephasing α=%g filling=%.1f done\n", time() - t0, α, fl); flush(stdout)
        end
    end
end
main()
