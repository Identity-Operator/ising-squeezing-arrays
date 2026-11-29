# Out-of-sample check of the parameter-free formula ξ²_min ≈ F(κ, ε) on geometries NOT used in the 102-configuration study:
# intermediate α = 4, very low filling (0.4), elongated arrays (6×24, 4×30: more edge), small position disorder.
# Writes data/formula_validation.csv.
include("../src/squeezing_exact.jl")
using Printf, Random, Statistics

function xi2_G1(u, κ, ε)
    X = u * exp(-u); x = X * (κ * (1 + ε) - 1)
    exp(u) * (1 + x / 2 - sqrt(x^2 / 4 + X * κ))
end
function F_G1(κ, ε)                                   # golden section on u ∈ (0.05, 1.5); unimodal in this range
    a, b = 0.05, 1.5; g = (sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a); f1, f2 = xi2_G1(x1, κ, ε), xi2_G1(x2, κ, ε)
    for _ in 1:60
        if f1 < f2; b, x2, f2 = x2, x1, f1; x1 = b - g * (b - a); f1 = xi2_G1(x1, κ, ε)
        else;       a, x1, f1 = x1, x2, f2; x2 = a + g * (b - a); f2 = xi2_G1(x2, κ, ε); end
    end
    u = (a + b) / 2; (val=xi2_G1(u, κ, ε), u=u)
end
rect(Lx, Ly; filling=1.0, rng=Xoshiro(1)) = begin
    pos = [(Float64(x), Float64(y)) for y in 1:Ly for x in 1:Lx]
    keep = filling < 1 ? (rand(rng, length(pos)) .< filling) : trues(length(pos))
    reduce(vcat, [[x y] for (x, y) in pos[keep]])
end

function main()
    confs = []
    for α in (3.0, 4.0, 6.0)
        push!(confs, ("dense 12x12", α, square_array(12)))
        push!(confs, ("holes 16x16 f=0.4", α, square_array(16; filling=0.4, rng=Xoshiro(77))))
        push!(confs, ("holes 14x14 f=0.75", α, square_array(14; filling=0.75, rng=Xoshiro(5))))
        push!(confs, ("rect 6x24", α, rect(6, 24)))
        push!(confs, ("rect 4x30", α, rect(4, 30)))
        push!(confs, ("rect 8x20 f=0.7", α, rect(8, 20; filling=0.7, rng=Xoshiro(9))))
        push!(confs, ("posdis 12x12 s=0.05", α, square_array(12; σ_pos=0.05, rng=Xoshiro(3))))
    end
    path = joinpath(@__DIR__, "..", "data", "formula_validation.csv")
    rows = String[]; t0 = time()
    for (n, (name, α, pos)) in enumerate(confs)
        J = couplings(pos; α=α); N = size(J, 1)
        h = vec(sum(J; dims=2)); q = vec(sum(J .^ 2; dims=2))
        κ = mean(h)^2 / mean(q); ε = var(h; corrected=false) / mean(h)^2
        ex = best_squeezing(J); F = F_G1(κ, ε)
        push!(rows, join((name, α, N, κ, ε, maximum(J), ex.ξ2, ex.t, ex.contrast, F.val, sqrt(F.u / (4mean(q))), exp(-F.u / 2)), ","))
        el = time() - t0
        @printf("[stage: validation] %2d/%d (%3.0f%%) elapsed %5.1fs ETA %5.1fs | %-20s α=%g N=%3d κ=%5.2f ε=%.3f  exact %6.3f dB  F %6.3f dB  diff %+.3f\n",
                n, length(confs), 100n / length(confs), el, el / n * (length(confs) - n), name, α, N, κ, ε,
                10log10(ex.ξ2), 10log10(F.val), 10log10(F.val / ex.ξ2)); flush(stdout)
    end
    open(path, "w") do io
        println(io, "name,alpha,N,kappa,eps,Jmax,xi2_exact,t_exact,C_exact,xi2_F,t_F,C_F"); foreach(r -> println(io, r), rows)
    end
    println("wrote ", path)
end
main()
