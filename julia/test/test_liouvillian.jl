"""
Unit tests for Liouvillian superoperator construction.
"""

using Test
using LinearAlgebra

include("../src/liouvillian.jl")

@testset "Liouvillian Tests" begin
    @testset "Dimensions" begin
        for N in [2, 3, 4]
            H = Diagonal(range(0, 1, length=N))
            sL = liouvillian(H, [])
            @test size(sL) == (N^2, N^2)
        end
    end

    @testset "Trace preservation" begin
        # For any initial state, Tr[dρ/dt] = 0
        # This means the trace-extracting row dotted with each column of ℒ is zero
        N = 3
        H = Diagonal([0.0, 1.0, 2.0])
        L = sqrt(0.1) * [0 1 0; 0 0 0; 0 0 0]  # decay |1⟩→|0⟩
        sL = liouvillian(H, [L])

        # Trace indices in vec(ρ): 1, N+2, 2N+3, ... i.e. 1:N+1:N^2
        trace_idx = 1:N+1:N^2
        for col in eachindex(axes(sL, 2))
            @test abs(sum(sL[trace_idx, col])) < 1e-12
        end
    end

    @testset "Hermiticity preservation" begin
        N = 3
        H = [0.0 0.1 0.0; 0.1 1.0 0.2; 0.0 0.2 2.0]
        L = sqrt(0.05) * [0 1 0; 0 0 1; 0 0 0]
        sL = liouvillian(H, [L])

        # Apply to a Hermitian state
        ρ = [0.5 0.1+0.2im 0.0; 0.1-0.2im 0.3 0.05im; 0.0 -0.05im 0.2]
        dρ_vec = sL * vec(ρ)
        dρ = reshape(dρ_vec, N, N)
        @test dρ ≈ dρ' atol=1e-12
    end

    @testset "Known analytic case: spontaneous emission" begin
        # Qubit: H = (ω/2) σz, L = √γ σ⁻
        ω = 1.0
        γ = 0.1
        H = (ω / 2) * [1 0; 0 -1]
        σ_minus = [0 0; 1 0]
        L = sqrt(γ) * σ_minus

        sL = liouvillian(H, [L])

        # Column-major vec(ρ) = [ρ₁₁, ρ₂₁, ρ₁₂, ρ₂₂]
        # With H = (ω/2)σz: |1⟩ (index 1) is excited, |2⟩ (index 2) is ground
        # σ⁻ takes |1⟩→|2⟩ (excited→ground decay)
        # dρ₁₁/dt = -γ ρ₁₁
        # dρ₂₁/dt = (-γ/2 + iω) ρ₂₁
        # dρ₁₂/dt = (-γ/2 - iω) ρ₁₂
        # dρ₂₂/dt = +γ ρ₁₁
        expected = ComplexF64[
           -γ     0            0            0;
            0    -γ/2+im*ω     0            0;
            0     0           -γ/2-im*ω     0;
            γ     0            0            0
        ]

        @test sL ≈ expected atol=1e-12
    end

    @testset "Pure Hamiltonian (von Neumann)" begin
        N = 2
        H = [0.0 0.5; 0.5 1.0]
        sL = liouvillian(H, [])

        ρ = [0.6 0.2-0.3im; 0.2+0.3im 0.4]
        dρ_vec = sL * vec(ρ)
        dρ = reshape(dρ_vec, N, N)

        # Should equal -i[H, ρ]
        expected = -im * (H * ρ - ρ * H)
        @test dρ ≈ expected atol=1e-12
    end

    @testset "Multiple Lindblad operators (additivity)" begin
        N = 2
        H = Diagonal([0.0, 1.0])
        L1 = sqrt(0.1) * [0 0; 1 0]  # decay
        L2 = sqrt(0.05) * [1 0; 0 -1]  # dephasing

        sL_both = liouvillian(H, [L1, L2])
        sL_1 = liouvillian(H, [L1])
        sL_2 = liouvillian(H, [L2])

        # Hamiltonian part is the same, so dissipator should be additive:
        # D(both) = D(L1) + D(L2)
        # ℒ(both) = H_part + D(L1) + D(L2) = ℒ(L1) + ℒ(L2) - H_part
        sL_H = liouvillian(H, [])
        @test sL_both ≈ (sL_1 + sL_2 - sL_H) atol=1e-12
    end
end;
