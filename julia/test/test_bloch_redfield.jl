# Basic sanity checks for the Bloch-Redfield tensor implementation

using Test
using LinearAlgebra

include("../src/bloch_redfield_tensor.jl")

# fs and eV constants defined in runtests.jl

@testset "Bloch-Redfield tensor properties" begin
    N = 2
    H = Diagonal([0.0, 1.0])

    σz = [1.0 0.0; 0.0 -1.0]
    NPS_const(ω) = 0.1
    a_ops = [(σz, NPS_const)]

    R = BR_tensor(H, a_ops, false)

    @test size(R) == (N^2, N^2)

    # Trace preservation: trace of R[ρ] should be zero for any ρ
    ρ_vec = vec(Matrix{ComplexF64}(I, N, N))
    result = R * ρ_vec
    trace_result = sum(result[1:N+1:N^2])
    @test abs(trace_result) < 1e-10

    # Hermiticity preservation
    ρ = [0.6+0.0im 0.2-0.3im; 0.2+0.3im 0.4+0.0im]
    dρ = reshape(R * vec(ρ), N, N)
    @test dρ ≈ dρ' rtol=1e-10
end

@testset "Secular approximation" begin
    N = 4
    H = Diagonal([0.0, 0.1, 0.15, 0.25])
    NPS_broad(ω) = 0.5 * exp(-abs(ω) / 0.5)
    σx = [0.0 1.0 0.0 0.0; 1.0 0.0 1.0 0.0; 0.0 1.0 0.0 1.0; 0.0 0.0 1.0 0.0]
    a_ops = [(σx, NPS_broad)]

    R_secular = BR_tensor(H, a_ops, true, 0.01)
    R_nosecular = BR_tensor(H, a_ops, false, 0.01)

    @test all(isfinite.(R_secular))
    @test all(isfinite.(R_nosecular))

    # Secular should zero out more elements
    n_zeros_sec = count(abs.(R_secular) .< 1e-10)
    n_zeros_nosec = count(abs.(R_nosecular) .< 1e-10)
    @test n_zeros_sec >= n_zeros_nosec
end

@testset "Pure dephasing dynamics" begin
    N = 2
    H = Diagonal([0.0, 1.0])
    σz = [1.0 0.0; 0.0 -1.0]
    γ = 0.1
    NPS_dephasing(ω) = γ / π
    a_ops = [(σz, NPS_dephasing)]

    R = BR_tensor(H, a_ops, false)

    # Superposition state: populations should be preserved under pure dephasing
    ψ0 = [1.0, 1.0] / sqrt(2)
    ρ0 = ψ0 * ψ0'
    ρ = reshape(exp(R * 0.01) * vec(ρ0), N, N)

    @test abs(real(ρ[1, 1]) - real(ρ0[1, 1])) < 0.1
    @test abs(real(ρ[2, 2]) - real(ρ0[2, 2])) < 0.1
end;
