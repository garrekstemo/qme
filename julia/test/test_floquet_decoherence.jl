"""
Unit tests for Floquet decoherence implementation.
Pure-Julia tests checking physical properties of the propagator.
"""

using Test
using LinearAlgebra

include("../src/floquet_decoherence.jl")

@testset verbose = true "Floquet Decoherence Tests" begin
    # Test parameters
    ϵ = 0.2
    Δ = -6.0
    ω = 1.5
    n_ph = 13
    Γz = 0.1
    times = [10.0 / Γz]

    # Pauli matrices
    σz = [1 0; 0 -1]
    σx = [0 1; 1 0]

    # Hamiltonians and Lindblad operator
    H_0 = Δ / 2 * σz + ϵ * σx
    H_int = σz / 2
    L = sqrt(Γz) * σz

    # Liouvillians
    P0 = liouvillian(H_0, [L])
    P_int = liouvillian(H_int, [])

    # Initial state: ground state of H_0
    vals, vecs = eigen(H_0)
    ρ0 = vecs[:, 1] * vecs[:, 1]'
    ρ0_vec = reshape(ρ0, :, 1)

    @testset "Output dimensions" begin
        d = 2
        U_t = floquet_decoherence(times, ω, n_ph, P0, P_int, false)
        @test size(U_t) == (d^2, d^2, length(times))
    end

    @testset "Trace preservation" begin
        U_t = floquet_decoherence(times, ω, n_ph, P0, P_int, false)
        ρ_t = reshape(U_t[:, :, 1] * ρ0_vec, 2, 2)
        @test tr(ρ_t) ≈ 1.0 atol = 1e-10
    end

    @testset "Hermiticity preservation" begin
        U_t = floquet_decoherence(times, ω, n_ph, P0, P_int, false)
        ρ_t = reshape(U_t[:, :, 1] * ρ0_vec, 2, 2)
        @test ρ_t ≈ ρ_t' atol = 1e-10
    end

    @testset "Positivity" begin
        U_t = floquet_decoherence(times, ω, n_ph, P0, P_int, false)
        ρ_t = reshape(U_t[:, :, 1] * ρ0_vec, 2, 2)
        evals = eigvals(ρ_t)
        @test all(real(evals) .>= -1e-10)
        @test all(abs.(imag(evals)) .< 1e-10)
    end

    @testset "Multiple time points" begin
        times_multi = [10.0 / Γz, 20.0 / Γz, 30.0 / Γz]
        U_t = floquet_decoherence(times_multi, ω, n_ph, P0, P_int, false)
        @test size(U_t) == (4, 4, 3)

        for i in eachindex(times_multi)
            ρ_t = reshape(U_t[:, :, i] * ρ0_vec, 2, 2)
            @test tr(ρ_t) ≈ 1.0 atol = 1e-10
        end
    end

    @testset "Error handling" begin
        @test_throws ErrorException floquet_decoherence(times, ω, 12, P0, P_int, false)
    end

    @testset "Averaged vs non-averaged" begin
        U_t = floquet_decoherence(times, ω, n_ph, P0, P_int, false)
        U_t_avg = floquet_decoherence(times, ω, n_ph, P0, P_int, true)

        @test size(U_t) == size(U_t_avg)

        for (label, U) in [("non-averaged", U_t), ("averaged", U_t_avg)]
            ρ_t = reshape(U[:, :, 1] * ρ0_vec, 2, 2)
            @test tr(ρ_t) ≈ 1.0 atol = 1e-10
            @test ρ_t ≈ ρ_t' atol = 1e-10
            evals = eigvals(ρ_t)
            @test all(real(evals) .>= -1e-10)
        end
    end
end;
