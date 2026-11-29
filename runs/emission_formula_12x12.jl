# Extended emission formula (runs/formula_emission.jl) on the 12x12 arrays of data/emission.csv, for the emission figure.
#   julia runs/emission_formula_12x12.jl      Output: data/emission_formula_12x12.csv (alpha,Gamma,formula_ext_dB)
include("../src/squeezing_exact.jl"); include("formula_emission.jl")
using Printf
open(joinpath(@__DIR__, "..", "data", "emission_formula_12x12.csv"), "w") do io
    println(io, "alpha,Gamma,formula_ext_dB")
    for α in (3.0, 6.0), Γ in (0.0, 0.03, 0.1, 0.3, 1.0)
        fd, _ = formula_emission(couplings(square_array(12); α=α), Γ)
        println(io, join((α, Γ, fd), ",")); @printf("alpha=%g Gamma=%g: %.3f dB\n", α, Γ, fd)
    end
end
