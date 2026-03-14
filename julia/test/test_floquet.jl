# Basic sanity checks for Floquet quasienergy implementation

using Test
using LinearAlgebra

include("../src/floquet_rates.jl")

@testset "Floquet Implementation Tests" begin
    σz = [1 0; 0 -1]
    σx = [0 1; 1 0]
    ω = 1.5
    ϵ = 0.2
    n_ph = 13
    meas_vec = [1, 0]

    Δ = -6.0
    V = 0.2
    H_0 = Δ / 2 * σz + ϵ * σx
    H_int = V * σz / 2

    @testset "Floquet Hamiltonian is Hermitian" begin
        dim = size(H_0, 1)
        n_max = floor(Int, n_ph / 2)
        H = kron(I(n_ph), H_0) + ω * kron(Diagonal(-n_max:n_max), I(dim)) + kron(offdiagonal_ones(n_ph), H_int)
        @test ishermitian(H)
    end

    @testset "Probability bounds" begin
        prob = floquet(H_0, H_int, ω, n_ph, meas_vec)
        @test 0 <= prob <= 1
        @test prob > 0
    end

    @testset "Sensitivity to detuning" begin
        probs = [floquet(Δ / 2 * σz + ϵ * σx, H_int, ω, n_ph, meas_vec) for Δ in [-6.0, 0.0, 3.0]]
        @test all(p -> 0 <= p <= 1, probs)
        @test !all(p -> p ≈ probs[1], probs)
    end
end;
