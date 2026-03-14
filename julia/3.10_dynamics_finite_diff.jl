using LinearAlgebra
using DifferentialEquations
using GLMakie
include("src/liouvillian.jl")

# Parameters
Ω = 0.05
Γ = Ω / 5

# Build the superoperator
H_s = [0 Ω
       Ω 0]
d = size(H_s, 1)
L = sqrt(Γ) * [0 1; 1 0]
superop = liouvillian(H_s, [L])

# Initial state in vectorized form.
# Declared as ComplexF64 for compatibility with DifferentialEquations.jl.
ρ0_vec = ComplexF64[0, 0, 0, 1]

# --- Analytic solution via eigendecomposition (SVD approach from 3.6) ---

λ, right = eigen(superop)
left = inv(right')

function svd_solution(ρ0_vec, left, right, λ, ts)
    ρt_vec = zeros(ComplexF64, length(ρ0_vec), length(ts))
    for k in eachindex(λ)
        nrm = left[:, k]' * right[:, k]
        ρt_vec += (left[:, k]' * ρ0_vec * right[:, k]) * exp.(λ[k] * ts)' / nrm
    end
    return ρt_vec
end

ts = range(0, 200, length=200)
ρt_vec = svd_solution(ρ0_vec, left, right, λ, ts)

# --- Numerical solution via Runge-Kutta (DifferentialEquations.jl) ---

f(u, p, t) = superop * u

t0 = 0.0
tf = 200.0
times = range(t0, tf, 20)
prob = ODEProblem(f, ρ0_vec, (t0, tf))
sol = solve(prob, RK4(), saveat=times)

# --- Compare the two approaches ---

fig = Figure()
ax = Axis(fig[1, 1], xlabel="time (tΩ)", ylabel="Tr[ρ(t)ρ₀]")
lines!(ax, ts * Ω, real(ρt_vec[4, :]), label="SVD")
scatter!(ax, times .* Ω, real.(sol[4, :]), marker=:rect, color=:black, label="RK4")
axislegend(ax)
fig
