# These are just some basic checks and not a full test suite
# The Project.toml for the Julia code does not include
# a name or UUID so `runtests` from the REPL will not work.

using LinearAlgebra
using Test
using ToeplitzMatrices

const fs = 1 / (2.4189e-2)
const eV = 1 / (fs * 0.6582)

@testset verbose = true "QME.jl Tests" begin
    include("test_helper_functions.jl")
    include("test_floquet.jl")
    include("test_floquet_decoherence.jl")
    include("test_liouvillian.jl")
    include("test_random_quantum_network.jl")
    include("test_pauli_master_equation.jl")
    include("test_bloch_redfield.jl")
end;  # QME.jl Tests