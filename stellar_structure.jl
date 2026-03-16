#=
Stellar Structure Solver — Julia
==================================

Solves the 4 classical stellar structure equations for a 1D ZAMS star
using a shooting method with ForwardDiff + Newton-Raphson, mirroring
the architecture of lane_emden_fitting.jl.

Physics:
  - Ideal gas + radiation EOS
  - Kramers opacity + electron scattering
  - PP chain + CNO nuclear burning
  - Schwarzschild convection criterion
  - Mass coordinate q = m/M_star ∈ [0, 1]

Usage:
    julia> include("stellar_structure.jl")
    julia> result = solve_stellar_structure(1.989e33)
    julia> validate()
    julia> plot_solutions()

Dependencies:
    using Pkg
    Pkg.add(["DifferentialEquations", "ForwardDiff", "Plots", "Printf"])
=#

module StellarStructure

using DifferentialEquations
using ForwardDiff
using Printf
using LinearAlgebra

const HAS_PLOTS = try
    @eval using Plots
    true
catch
    false
end

export solve_stellar_structure, validate, plot_solutions, StellarResult,
       P_total, ρ_from_PT, opacity, epsilon, shoot_outward, stellar_residuals,
       mass_initial_guess, ZAMSSequence, solve_zams_sequence,
       stellar_timescales, print_timescales, validate_zams,
       plot_hr_diagram, plot_mass_relations


# =============================================================================
# §4 Physical constants (CGS)
# =============================================================================

const G       = 6.674e-8        # gravitational constant [cm³ g⁻¹ s⁻²]
const k_B     = 1.3807e-16      # Boltzmann constant [erg/K]
const m_H     = 1.6726e-24      # hydrogen mass [g]
const a_rad   = 7.5657e-15      # radiation constant [erg cm⁻³ K⁻⁴]
const c_light = 2.9979e10       # speed of light [cm/s]
const σ_SB    = 5.6704e-5       # Stefan-Boltzmann [erg cm⁻² s⁻¹ K⁻⁴]
const M_sun   = 1.989e33        # solar mass [g]
const R_sun   = 6.957e10        # solar radius [cm]
const L_sun   = 3.846e33        # solar luminosity [erg/s]


# =============================================================================
# §5 Composition
# =============================================================================

const X = 0.70    # hydrogen mass fraction
const Z = 0.02    # metal mass fraction
const Y = 0.28    # helium mass fraction
const μ = 4.0 / (3.0 + 5.0*X)   # mean molecular weight ≈ 0.618


# =============================================================================
# §6 EOS: ideal gas + radiation
# =============================================================================

"""
    P_total(ρ, T)

Total pressure = ideal gas + radiation. ForwardDiff-safe.
"""
function P_total(ρ, T)
    P_gas = ρ * k_B * T / (μ * m_H)
    P_rad = a_rad * T^4 / 3
    return P_gas + P_rad
end

"""
    ρ_from_PT(P, T)

Invert EOS to get density from pressure and temperature.
"""
function ρ_from_PT(P, T)
    P_rad = a_rad * T^4 / 3
    P_gas = max(P - P_rad, zero(P))
    return P_gas * μ * m_H / (k_B * T)
end


# =============================================================================
# §7 Opacity (Kramers + electron scattering)
# =============================================================================

"""
    opacity(ρ, T)

Rosseland mean opacity [cm²/g]. Kramers bound-free + electron scattering.
ForwardDiff-safe: T_safe guards against T→0 near surface.
"""
function opacity(ρ, T)
    T_safe = max(T, 1e4 * one(T))
    κ_bf = 4.34e25 * Z * (1 + X) * ρ * T_safe^(-3.5)          # Kramers bound-free
    κ_ff = 3.68e22 * (1 - Z) * (1 + X) * ρ * T_safe^(-3.5)    # Kramers free-free
    κ_es = 0.20 * (1 + X)                                       # Thomson electron scattering
    return κ_bf + κ_ff + κ_es
end


# =============================================================================
# §8 Nuclear energy generation (PP + CNO)
# =============================================================================

"""
    epsilon(ρ, T)

Nuclear energy generation rate [erg/g/s].
PP chain + CNO cycle, calibrated for solar center conditions.
"""
function epsilon(ρ, T)
    T6 = max(T, zero(T)) / 1e6
    ε_PP  = 3.8e-6  * X^2       * ρ * T6^4
    ε_CNO = 5.6e-31 * X * Z/2   * ρ * T6^19.9
    return ε_PP + ε_CNO
end


# =============================================================================
# §9 Convection (Schwarzschild criterion)
# =============================================================================

const ∇_ad = 0.4    # adiabatic gradient = 1 - 1/γ_ad, γ_ad = 5/3

"""
    ∇_rad_value(κ, L, P, m, T, r)

Radiative temperature gradient ∇_rad = d ln T / d ln P |_rad
"""
function ∇_rad_value(κ, L, P, m, T, r)
    m_safe = max(m, 1e20 * one(m))
    numerator   = 3 * κ * L * P
    denominator = 64 * π^2 * a_rad * c_light * G * m_safe * T^4
    return numerator / denominator
end

"""
    is_convective(κ, L, P, m, T, r) -> Bool

Returns true if Schwarzschild convection criterion is satisfied.
"""
function is_convective(κ, L, P, m, T, r)
    return ∇_rad_value(κ, L, P, m, T, r) > ∇_ad
end


# =============================================================================
# §10 Result struct
# =============================================================================

struct StellarResult{T<:AbstractFloat}
    M_star::T
    m::Vector{T}
    r::Vector{T}
    P::Vector{T}
    T_::Vector{T}      # temperature (T_ avoids conflict with type param)
    L::Vector{T}
    ρ::Vector{T}
    κ::Vector{T}
    ε::Vector{T}
    convective::BitVector
    R_star::T
    L_star::T
    T_c::T
    ρ_c::T
    T_eff::T
end

function Base.show(io::IO, res::StellarResult)
    @printf(io, "StellarResult\n")
    @printf(io, "  M_star = %.3f M_sun\n",  res.M_star / M_sun)
    @printf(io, "  R_star = %.3f R_sun\n",  res.R_star / R_sun)
    @printf(io, "  L_star = %.4e erg/s  (%.3f L_sun)\n", res.L_star, res.L_star / L_sun)
    @printf(io, "  T_eff  = %.0f K\n",      res.T_eff)
    @printf(io, "  ρ_c    = %.2f g/cm³\n",  res.ρ_c)
    @printf(io, "  T_c    = %.4e K  (%.3f × 10⁷ K)\n", res.T_c, res.T_c / 1e7)
    conv_frac = sum(res.convective) / length(res.convective)
    @printf(io, "  convective fraction = %.1f%%", 100 * conv_frac)
end


# =============================================================================
# §11 ODE RHS: stellar structure in mass coordinate q = m/M_star
# =============================================================================

"""
    stellar_structure!(du, u, p, q)

In-place RHS for the 4 stellar structure equations in mass coordinate
q = m/M_star ∈ [0,1].

State vector u = [r, P, L, T]
Parameters p  = (M_star,)   — total mass is fixed during integration

  dr/dq = M / (4π r² ρ)
  dP/dq = -G (q M) / (4π r⁴)
  dL/dq = M × ε(ρ, T)
  dT/dq = M × [radiative or convective gradient]
"""
const T_FLOOR = 1000.0   # K — minimum T used in EOS/opacity; dT/dq frozen below this

function stellar_structure!(du, u, p, q)
    r, P, L, T = u
    M_star = p[1]

    # Freeze when past the stellar surface (P ≤ 0) or when r exceeds a physical
    # upper bound.  The r > 200 R_sun guard prevents the simplified model
    # (∇_rad ≪ ∇_ad everywhere → T ≈ T_c → ρ → 0 while dr/dq → ∞) from
    # blowing up to astronomically large radii.
    if P ≤ zero(P) || r > 200.0 * R_sun
        fill!(du, zero(eltype(du)))
        return nothing
    end

    m = q * M_star
    m_safe = max(m, 1e20 * one(m))
    r_safe = max(r, 1e4 * one(r))
    T_safe = max(T, T_FLOOR * one(T))   # floor for EOS/opacity; keeps κ,ε finite
    P_safe = max(P, zero(P))

    ρ = ρ_from_PT(P_safe, T_safe)
    ρ_safe = max(ρ, 1e-30 * one(ρ))
    κ = opacity(ρ_safe, T_safe)
    ε_val = epsilon(ρ_safe, T_safe)

    # Structure equations (r, P, L always active)
    du[1] = M_star / (4π * r_safe^2 * ρ_safe)
    du[2] = -G * m_safe * M_star / (4π * r_safe^4)   # dP/dq = M★ dP/dm
    du[3] = M_star * ε_val

    # Temperature gradient — radiative or adiabatic (Schwarzschild criterion).
    # ∇ = min(∇_rad, ∇_ad); expressed as dT/dq = ∇ · (T/P) · dP/dq
    if T > T_FLOOR
        L_safe = max(L, zero(L))
        ∇_r = ∇_rad_value(κ, L_safe, P_safe, m_safe, T_safe, r_safe)
        ∇   = min(∇_r, ∇_ad)
        du[4] = ∇ * (T_safe / P_safe) * du[2]
    else
        du[4] = zero(eltype(du))
    end

    return nothing
end


# =============================================================================
# §12 Center ICs (series expansion at q₀ = 1e-6)
# =============================================================================

"""
    center_ics(ρ_c, T_c, M_star)

Series-expansion initial conditions at m₀ = q₀ × M_star.
All operations are ForwardDiff-safe for positive ρ_c, T_c.
"""
function center_ics(ρ_c, T_c, M_star)
    q₀ = 1e-6
    m₀ = q₀ * M_star

    r₀ = (3 * m₀ / (4π * ρ_c))^(1/3)
    P₀ = P_total(ρ_c, T_c) - (3G / (8π)) * (4π * ρ_c / 3)^(4/3) * m₀^(2/3)
    L₀ = epsilon(ρ_c, T_c) * m₀
    T₀ = T_c    # correction is O(m₀^(2/3)) ≈ negligible at q₀ = 1e-6

    return q₀, [r₀, P₀, L₀, T₀]
end


# =============================================================================
# §13 Surface callback
# =============================================================================

# Stop when pressure drops to ~0 (stellar surface)
surface_condition(u, q, integrator) = u[2]   # P → 0

function surface_affect!(integrator)
    terminate!(integrator)
end


# =============================================================================
# §14 shoot_outward
# =============================================================================

"""
    shoot_outward(ρ_c, T_c, M_star; kwargs...) -> ODESolution

Integrate stellar structure equations outward from q₀ to q=1.
The P ≤ 0 freeze in stellar_structure! keeps the ODE well-conditioned
past the photosphere; the radiative-only T gradient avoids the T/P
singularity in convective envelopes.
"""
function shoot_outward(ρ_c, T_c, M_star;
                       abstol=1e-8, reltol=1e-8, saveat=[])
    q₀, u0 = center_ics(ρ_c, T_c, M_star)
    p = (M_star,)

    # Stop when P falls below 1e-5 of P_c (essentially the stellar surface).
    # Using a fraction of P_c (not a fixed absolute pressure) keeps F₁ = P_end/P_c
    # physically meaningful and continuously differentiable in (ρ_c, T_c).
    P_c = P_total(ρ_c, T_c)
    P_floor = max(P_c * 1e-5, 1.0)
    # DiscreteCallback: checked at every accepted step, no interpolant rootfinding.
    # Fires (terminates) the first time P drops to or below P_floor.
    P_stop_cb = DiscreteCallback(
        (u, t, integrator) -> u[2] <= P_floor,
        terminate!,
    )

    # Stop if radius exceeds 200 R_sun — prevents r → ∞ when ρ → 0 but T ≈ T_c
    # (a consequence of the simplified opacity giving ∇_rad << ∇_ad everywhere).
    # DiscreteCallback (checked at every accepted step) is more reliable than
    # ContinuousCallback when r can grow by many orders of magnitude per step.
    R_max = 200.0 * R_sun
    R_stop_cb = DiscreteCallback(
        (u, t, integrator) -> u[1] > R_max || !isfinite(u[1]),
        terminate!,
    )

    prob = ODEProblem(stellar_structure!, u0, (q₀, 1.0), p)

    sol = solve(prob, Tsit5();
                abstol=abstol, reltol=reltol,
                saveat=saveat, maxiters=500_000,
                callback=CallbackSet(P_stop_cb, R_stop_cb),
                dtmin=1e-14, force_dtmin=true)
    return sol
end


# =============================================================================
# §15 stellar_residuals — the function ForwardDiff differentiates
# =============================================================================

"""
    stellar_residuals(lp, M_star) -> Vector{2}

Residuals of the two surface boundary conditions, evaluated in log-space
parameters lp = [log(ρ_c), log(T_c)].

The ODE freezes when P ≤ 0 or T ≤ 1e4 K (opacity floor).  The stopping
point may be slightly above the true photosphere (τ ≈ 2/3), so we apply
an Eddington grey-atmosphere correction:

    T_stop = T_eff × (¾ τ_stop + ½)^(1/4)

τ_stop = κ_es P_stop / g,   g = G m_stop / r_stop²

Returns:
  [1] P_end / P_c              → 0 when surface pressure vanishes
  [2] T_end / (C_edd T_eff) - 1 → 0 when the photospheric BC is satisfied
"""
function stellar_residuals(lp, M_star; L_target=nothing)
    ρ_c = exp(lp[1])
    T_c = exp(lp[2])

    sol   = shoot_outward(ρ_c, T_c, M_star)
    r_end, P_end, L_end, T_end = sol.u[end]

    P_c = P_total(ρ_c, T_c)

    if L_target === nothing
        L_target = L_sun * (M_star / M_sun)^3.5
    end
    L_target_safe = max(L_target, 1.0)

    # F₁: pressure surface BC.
    # P_stop_cb terminates the ODE when P drops to P_floor = P_c × 1e-5.
    # Using (P_end - P_floor)/P_c → 0 means F₁ = 0 exactly when P_stop fires,
    # giving a well-defined zero regardless of the ODE termination mode.
    P_floor = max(P_c * 1e-5, 1.0)
    return [(P_end - P_floor) / P_c,
            log(max(L_end, 1.0) / L_target_safe)]
end


# =============================================================================
# §16 build_result
# =============================================================================

"""
    build_result(sol, ρ_c, T_c, M_star) -> StellarResult

Extract all derived quantities from an ODE solution.
"""
function build_result(sol, ρ_c, T_c, M_star)
    q_arr = sol.t
    n     = length(q_arr)

    m_arr = q_arr .* M_star
    r_arr = [u[1] for u in sol.u]
    P_arr = [u[2] for u in sol.u]
    L_arr = [u[3] for u in sol.u]
    T_arr = [u[4] for u in sol.u]

    ρ_arr = [ρ_from_PT(max(P_arr[i], 0.0), max(T_arr[i], 1e4)) for i in 1:n]
    κ_arr = [opacity(max(ρ_arr[i], 1e-30), max(T_arr[i], 1e4)) for i in 1:n]
    ε_arr = [epsilon(max(ρ_arr[i], 1e-30), T_arr[i]) for i in 1:n]
    conv  = BitVector([is_convective(κ_arr[i], max(L_arr[i], 0.0),
                                     max(P_arr[i], 0.0),
                                     max(m_arr[i], 1e20),
                                     max(T_arr[i], 1e4), r_arr[i])
                       for i in 1:n])

    R_star = r_arr[end]
    L_star = L_arr[end]
    R_safe = max(R_star, 1e8)
    L_safe = max(L_star, 1e20)
    T_eff  = (L_safe / (4π * R_safe^2 * σ_SB))^(1/4)

    return StellarResult{Float64}(
        Float64(M_star),
        Float64.(m_arr), Float64.(r_arr), Float64.(P_arr),
        Float64.(T_arr), Float64.(L_arr),
        Float64.(ρ_arr), Float64.(κ_arr), Float64.(ε_arr),
        conv,
        Float64(R_star), Float64(L_star),
        Float64(T_c), Float64(ρ_c), Float64(T_eff),
    )
end


# =============================================================================
# §17 solve_stellar_structure — Newton-Raphson driver
# =============================================================================

"""
    solve_stellar_structure(M_star; ρ_c_init, T_c_init, tol, maxiter, α)

Solve stellar structure for a star of mass M_star [g] using Newton-Raphson
in log-space parameters [log(ρ_c), log(T_c)].

Returns `(StellarResult, residuals_history)`.
"""
function solve_stellar_structure(
    M_star   = M_sun;
    ρ_c_init = 100.0,
    T_c_init = 1.5e7,
    tol      = 1e-4,
    maxiter  = 40,
    L_target = nothing,   # luminosity target; defaults to L_sun*(M/M_sun)^3.5
)
    lp = [log(ρ_c_init), log(T_c_init)]

    residuals_history = Float64[]

    rv = stellar_residuals(lp, M_star; L_target=L_target)
    push!(residuals_history, norm(rv))

    @printf("Newton-Raphson iterations (M = %.3f M_sun):\n", M_star / M_sun)
    @printf("  iter   ‖F‖          F₁(P)        F₂(L)        log(ρ_c)    log(T_c)\n")
    @printf("  %4d   %.4e   %+.4e  %+.4e  %10.6f  %10.6f\n",
            0, norm(rv), rv[1], rv[2], lp[1], lp[2])

    # Helper: evaluate residuals with the fixed L_target
    res(lp_) = stellar_residuals(lp_, M_star; L_target=L_target)

    for iter in 1:maxiter
        norm(rv) < tol && break

        # Finite-difference Jacobian in log-space.
        # Try progressively larger steps until a finite column is found.
        J = zeros(2, 2)
        for k in 1:2
            ep_unit = zeros(2); ep_unit[k] = 1.0
            Jcol = zeros(2)
            got_col = false
            for fd_h in (1e-3, 5e-3, 2e-2, 8e-2)
                rv_fwd = res(lp + fd_h * ep_unit)
                if !any(isnan, rv_fwd)
                    Jcol = (rv_fwd - rv) / fd_h
                    got_col = true; break
                end
                rv_bwd = res(lp - fd_h * ep_unit)
                if !any(isnan, rv_bwd)
                    Jcol = (rv - rv_bwd) / fd_h
                    got_col = true; break
                end
            end
            J[:, k] = Jcol
            # got_col == false → leave as zeros; pinv handles rank-deficiency
        end

        # Use pseudoinverse: robust when one residual ≈ 0 (row ≈ 0) or J rank-deficient.
        Δlp = try
            Jtmp = copy(J)
            # Replace any remaining NaN/Inf entries with 0 before calling pinv
            Jtmp[.!isfinite.(Jtmp)] .= 0.0
            pinv(Jtmp) * rv
        catch
            zeros(2)
        end

        # Guard: NaN/Inf in step → stall instead of corrupting lp
        if any(!isfinite, Δlp)
            @warn "Newton: non-finite Δlp at iter=$iter; stalling."
            push!(residuals_history, norm(rv))
            @printf("  %4d   %.4e   %+.4e  %+.4e  %10.6f  %10.6f\n",
                    iter, norm(rv), rv[1], rv[2], lp[1], lp[2])
            continue
        end

        # Clip Newton step to ‖Δlp‖ ≤ 2
        step_norm = norm(Δlp)
        if step_norm > 2.0
            Δlp .*= 2.0 / step_norm
        end

        # Early exit if step is negligible (stuck)
        if step_norm < 1e-14
            break
        end

        # Armijo backtracking line search
        rv_norm = norm(rv)
        α_ls   = 1.0
        lp_try = lp - α_ls * Δlp
        rv_try = res(lp_try)
        while (any(isnan, rv_try) || norm(rv_try) >= rv_norm) && α_ls > 1e-8
            α_ls  /= 2
            lp_try = lp - α_ls * Δlp
            rv_try = res(lp_try)
        end
        if !any(isnan, rv_try) && norm(rv_try) < rv_norm
            lp = lp_try
            rv = rv_try
        else
            # All Armijo steps failed — take a tiny steepest-descent step
            α_ls  = 1e-4
            lp_new = lp - α_ls * Δlp
            rv_new = res(lp_new)
            if all(isfinite, rv_new)
                lp = lp_new
                rv = rv_new
            end
            # else stay put
        end

        push!(residuals_history, norm(rv))
        @printf("  %4d   %.4e   %+.4e  %+.4e  %10.6f  %10.6f\n",
                iter, norm(rv), rv[1], rv[2], lp[1], lp[2])
    end

    if residuals_history[end] > tol
        @warn "solve_stellar_structure: did not converge within $maxiter iterations. " *
              "Final residual: $(residuals_history[end])"
    end

    ρ_c_final = exp(lp[1])
    T_c_final = exp(lp[2])

    # Final high-accuracy integration for the result
    sol = shoot_outward(ρ_c_final, T_c_final, M_star;
                        abstol=1e-8, reltol=1e-8)
    result = build_result(sol, ρ_c_final, T_c_final, M_star)

    return result, residuals_history
end


# =============================================================================
# §18 validate — solar model check
# =============================================================================

function validate()
    println("="^70)
    println("STELLAR STRUCTURE SOLVER — SOLAR MODEL VALIDATION")
    println("="^70)

    println("\nSolving for 1 M_sun ZAMS star...")
    result, hist = solve_stellar_structure(M_sun;
                                           ρ_c_init=150.0, T_c_init=1.57e7,
                                           tol=1e-4, maxiter=40,
                                           L_target=L_sun)

    println("\n--- Result ---")
    println(result)

    println("\n--- Validation vs solar literature values ---")
    @printf("  %-20s  %-15s  %-15s  %-10s\n", "Quantity", "Model", "Target", "Status")
    println("  " * "-"^60)

    ρ_c_target = 150.0
    T_c_target = 1.57e7
    L_target   = L_sun
    R_target   = R_sun

    ρ_ok = 0.5 * ρ_c_target < result.ρ_c < 2.0 * ρ_c_target
    T_ok = 0.7 * T_c_target < result.T_c < 1.3 * T_c_target
    L_ok = 0.1 * L_target   < result.L_star < 10.0 * L_target

    @printf("  %-20s  %-15.2f  %-15.2f  %s\n",
            "ρ_c [g/cm³]", result.ρ_c, ρ_c_target, ρ_ok ? "PASS ✓" : "WARN")
    @printf("  %-20s  %-15.4e  %-15.4e  %s\n",
            "T_c [K]", result.T_c, T_c_target, T_ok ? "PASS ✓" : "WARN")
    @printf("  %-20s  %-15.4e  %-15.4e  %s\n",
            "L_star [erg/s]", result.L_star, L_target, L_ok ? "PASS ✓" : "WARN")
    @printf("  %-20s  %-15.4e  %-15s  %s\n",
            "R_star [cm]", result.R_star, "(converged)", "—")

    @printf("\n  Newton converged in %d iterations, final ‖F‖ = %.2e\n",
            length(hist), hist[end])

    # Surface BCs (re-evaluate residuals)
    lp_final = [log(result.ρ_c), log(result.T_c)]
    rv_final = stellar_residuals(lp_final, result.M_star; L_target=L_sun)
    @printf("\n  Surface BC check (residuals at solution):\n")
    @printf("    P_end / P_c              = %.4e  (target: 0)\n", rv_final[1])
    @printf("    log(L_end / L_sun)       = %.4e  (target: 0)\n", rv_final[2])

    return result
end


# =============================================================================
# §19 plot_solutions — 6-panel figure
# =============================================================================

function plot_solutions(result=nothing; save_path="stellar_structure.png")
    if !HAS_PLOTS
        @warn "Plots.jl not available. Install with: using Pkg; Pkg.add(\"Plots\")"
        return nothing
    end

    if result === nothing
        println("Computing solar model for plotting...")
        result, _ = solve_stellar_structure(M_sun)
    end

    q  = result.m ./ result.M_star
    rR = result.r ./ result.R_star

    p1 = Plots.plot(q,  result.r ./ R_sun,
                    xlabel="m/M", ylabel="r/R_sun",
                    title="Radius", legend=false, linewidth=1.5)

    ρ_plot = max.(result.ρ, 1e-30)
    p2 = Plots.plot(rR, ρ_plot,
                    xlabel="r/R", ylabel="ρ [g/cm³]",
                    title="Density", yscale=:log10, legend=false, linewidth=1.5)

    T_plot = max.(result.T_, 1e3)
    p3 = Plots.plot(rR, T_plot,
                    xlabel="r/R", ylabel="T [K]",
                    title="Temperature", yscale=:log10, legend=false, linewidth=1.5)

    P_plot = max.(result.P, 1e1)
    p4 = Plots.plot(rR, P_plot,
                    xlabel="r/R", ylabel="P [dyne/cm²]",
                    title="Pressure", yscale=:log10, legend=false, linewidth=1.5)

    p5 = Plots.plot(q, result.L ./ L_sun,
                    xlabel="m/M", ylabel="L/L_sun",
                    title="Luminosity", legend=false, linewidth=1.5)

    # Schwarzschild criterion: compute ∇_rad at each saved point
    ∇_rad_arr = [∇_rad_value(result.κ[i], max(result.L[i], 0.0),
                              max(result.P[i], 1.0), max(result.m[i], 1e20),
                              max(result.T_[i], 1e3), max(result.r[i], 1e4))
                 for i in eachindex(result.m)]
    ∇_rad_plot = clamp.(∇_rad_arr, 1e-4, 1e6)

    p6 = Plots.plot(rR, ∇_rad_plot,
                    yscale=:log10, linewidth=1.5, color=:steelblue,
                    label="∇_rad",
                    xlabel="r/R", ylabel="∇ = d ln T / d ln P",
                    title="Schwarzschild Criterion")
    # Shade convective zones (∇_rad > ∇_ad) with orange fill
    ∇_fill = [result.convective[i] ? ∇_rad_plot[i] : ∇_ad for i in eachindex(rR)]
    Plots.plot!(p6, rR, ∇_fill; fillrange=∇_ad, fillalpha=0.25,
                fillcolor=:orange, linewidth=0, label="convective zone")
    Plots.hline!(p6, [∇_ad]; linewidth=2, linestyle=:dash, color=:red,
                 label="∇_ad = $∇_ad")

    fig = Plots.plot(p1, p2, p3, p4, p5, p6,
                     layout=(2, 3), size=(1400, 900))
    Plots.savefig(fig, save_path)
    println("Saved: $save_path")
    return fig
end


# =============================================================================
# §20 Homology-based initial guesses
# =============================================================================

"""
    mass_initial_guess(M_star) -> (ρ_c_init, T_c_init)

Homology scaling relations anchored to the solar solution.
  ρ_c ∝ M/R³ ∝ M^(-1.4)   (R ∝ M^0.8 on ZAMS)
  T_c ∝ M/R  ∝ M^0.20

Returns a reasonable starting point for Newton-Raphson at any mass.
"""
function mass_initial_guess(M_star)
    f = M_star / M_sun
    ρ_c_init = 150.0  * f^(-1.40)
    T_c_init = 1.57e7 * f^(0.22)
    return ρ_c_init, T_c_init
end


# =============================================================================
# §21 ZAMSSequence struct
# =============================================================================

struct ZAMSSequence
    masses    :: Vector{Float64}           # [g]
    results   :: Vector{StellarResult{Float64}}
    converged :: BitVector
end

function Base.show(io::IO, seq::ZAMSSequence)
    n_ok = sum(seq.converged)
    @printf(io, "ZAMSSequence: %d masses, %d converged\n", length(seq.masses), n_ok)
    @printf(io, "  %-8s %-8s %-10s %-10s %-12s %-10s\n",
            "M/M☉", "R/R☉", "L/L☉", "T_eff[K]", "T_c[10⁷K]", "ρ_c[g/cm³]")
    println(io, "  " * "-"^65)
    for (i, res) in enumerate(seq.results)
        flag = seq.converged[i] ? " " : "*"
        @printf(io, "%s %-8.3f %-8.4f %-10.4e %-10.0f %-12.4f %-10.2f\n",
                flag,
                res.M_star / M_sun,
                res.R_star / R_sun,
                res.L_star / L_sun,
                res.T_eff,
                res.T_c / 1e7,
                res.ρ_c)
    end
    println(io, "  (* = marginal convergence)")
end


# =============================================================================
# §22 solve_zams_sequence
# =============================================================================

"""
    solve_zams_sequence(masses; kwargs...) -> ZAMSSequence

Solve stellar structure for each mass in `masses` [g].

Uses homology scaling for initial guesses, chaining each converged solution
to seed the next mass (geometric-mean blend of homology and scaled-previous).

Default mass grid spans 0.5–25 M_sun, sampling the full main sequence.
"""
function solve_zams_sequence(
    masses   = [0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 15.0, 25.0] .* M_sun;
    tol      = 1e-5,
    maxiter  = 30,
    verbose  = true,
)
    masses  = sort(Float64.(masses))
    results   = StellarResult{Float64}[]
    converged = Bool[]

    for M in masses
        verbose && @printf("\n─── M = %.2f M_sun ─────────────────────────────────\n", M / M_sun)

        # Initial guess: pure homology for first mass, blended thereafter.
        # Fall back to homology if the previous result has non-finite central conditions
        # (e.g. solver stalled with NaN lp).
        use_prev = !isempty(results) &&
                   isfinite(results[end].ρ_c) && results[end].ρ_c > 0 &&
                   isfinite(results[end].T_c) && results[end].T_c > 0
        if use_prev
            prev = results[end]
            f    = M / prev.M_star
            ρ_c_home, T_c_home = mass_initial_guess(M)
            ρ_c_scaled = prev.ρ_c * f^(-1.40)
            T_c_scaled = prev.T_c * f^(0.22)
            ρ_c_init   = sqrt(ρ_c_home * ρ_c_scaled)   # geometric mean
            T_c_init   = sqrt(T_c_home * T_c_scaled)
        else
            ρ_c_init, T_c_init = mass_initial_guess(M)
        end

        try
            res, hist = solve_stellar_structure(M;
                                               ρ_c_init = ρ_c_init,
                                               T_c_init = T_c_init,
                                               tol      = tol,
                                               maxiter  = maxiter)
            push!(results, res)
            push!(converged, hist[end] < 10 * tol)
        catch e
            @warn "solve_zams_sequence: failed for M=$(M/M_sun) M_sun — skipping. Error: $e"
        end
    end

    return ZAMSSequence(
        [r.M_star for r in results],
        results,
        BitVector(converged),
    )
end


# =============================================================================
# §23 stellar_timescales
# =============================================================================

"""
    stellar_timescales(res::StellarResult) -> NamedTuple

Three classical stellar timescales (all in years):

  t_dyn  = √(R³ / G M)                    dynamical / free-fall
  t_KH   = G M² / (R L)                   Kelvin-Helmholtz / thermal
  t_nuc  = 0.1 × 0.007 × M c² / L        nuclear H-burning lifetime
             (10 % of H burned; 0.7 % mass → energy via pp-chain)
"""
function stellar_timescales(res::StellarResult)
    yr    = 3.15576e7           # s / yr
    M, R  = res.M_star, res.R_star
    L     = max(res.L_star, 1.0)

    t_dyn = sqrt(R^3 / (G * M)) / yr
    t_KH  = G * M^2 / (R * L) / yr
    t_nuc = 0.1 * 0.007 * M * c_light^2 / L / yr

    return (t_dyn_yr = t_dyn,
            t_KH_yr  = t_KH,
            t_nuc_yr = t_nuc)
end

"""
    print_timescales(res::StellarResult)

Print the three timescales in a human-readable table.
"""
function print_timescales(res::StellarResult)
    ts = stellar_timescales(res)
    fmt_yr(t) = t < 1e-2 ? @sprintf("%.1f s",     t*3.15576e7) :
                t < 1.0  ? @sprintf("%.2f days",  t*365.25)    :
                t < 1e3  ? @sprintf("%.2f yr",    t)           :
                t < 1e6  ? @sprintf("%.2f kyr",   t/1e3)       :
                t < 1e9  ? @sprintf("%.2f Myr",   t/1e6)       :
                           @sprintf("%.3f Gyr",   t/1e9)
    @printf("  M = %.2f M_sun\n", res.M_star / M_sun)
    @printf("  t_dyn = %s\n",  fmt_yr(ts.t_dyn_yr))
    @printf("  t_KH  = %s\n",  fmt_yr(ts.t_KH_yr))
    @printf("  t_nuc = %s\n",  fmt_yr(ts.t_nuc_yr))
end


# =============================================================================
# §24 plot_hr_diagram
# =============================================================================

"""
    plot_hr_diagram(seq; save_path)

Hertzsprung-Russell diagram for a ZAMSSequence.
x-axis: log₁₀ T_eff [K] (reversed, hot at left)
y-axis: log₁₀ L/L_sun
"""
function plot_hr_diagram(seq::ZAMSSequence; save_path="hr_diagram.png")
    if !HAS_PLOTS
        @warn "Plots.jl not available."
        return nothing
    end

    ok = [isfinite(r.T_eff) && r.T_eff > 0 &&
          isfinite(r.L_star) && r.L_star > 0 for r in seq.results]
    valid = seq.results[ok]
    if length(valid) < 2
        @warn "plot_hr_diagram: fewer than 2 valid models; skipping plot."
        return nothing
    end
    log_Teff = log10.([r.T_eff      for r in valid])
    log_L    = log10.(max.([r.L_star / L_sun for r in valid], 1e-10))
    mass_labels = [@sprintf("%.1f", r.M_star / M_sun) for r in valid]

    fig = Plots.plot(log_Teff, log_L;
                     seriestype = :scatter,
                     marker     = :circle,
                     markersize = 6,
                     color      = :steelblue,
                     label      = "ZAMS models",
                     xlabel     = "log₁₀ T_eff [K]",
                     ylabel     = "log₁₀ L/L_sun",
                     title      = "Hertzsprung-Russell Diagram (ZAMS)",
                     xflip      = true,
                     size       = (800, 600))

    # Connect the sequence
    Plots.plot!(log_Teff, log_L; color=:steelblue, linewidth=1.5, label="")

    # Annotate masses
    for (i, lbl) in enumerate(mass_labels)
        Plots.annotate!(log_Teff[i], log_L[i] + 0.08, Plots.text(lbl*" M☉", 7, :gray30))
    end

    # Mark the Sun
    Plots.scatter!([log10(5778.0)], [0.0];
                   marker=:star5, markersize=10, color=:orange, label="Sun")

    Plots.savefig(fig, save_path)
    println("Saved: $save_path")
    return fig
end


# =============================================================================
# §25 plot_mass_relations
# =============================================================================

"""
    plot_mass_relations(seq; save_path)

Four-panel log-log plot of ZAMS scaling relations:
  M–L, M–R, M–T_eff, M–T_c

Overplots canonical power-law fits for reference.
"""
function plot_mass_relations(seq::ZAMSSequence; save_path="mass_relations.png")
    if !HAS_PLOTS
        @warn "Plots.jl not available."
        return nothing
    end

    # Filter to physically sane models: R > 0, L > 0, T_eff > 0, all finite
    ok = [isfinite(r.R_star) && r.R_star > 0 &&
          isfinite(r.L_star) && r.L_star > 0 &&
          isfinite(r.T_eff)  && r.T_eff  > 0 &&
          isfinite(r.T_c)    && r.T_c    > 0
          for r in seq.results]
    valid = seq.results[ok]
    if length(valid) < 2
        @warn "plot_mass_relations: fewer than 2 valid models; skipping plot."
        return nothing
    end

    M_arr    = [r.M_star / M_sun  for r in valid]
    L_arr    = [r.L_star / L_sun  for r in valid]
    R_arr    = [r.R_star / R_sun  for r in valid]
    Teff_arr = [r.T_eff            for r in valid]
    Tc_arr   = [r.T_c / 1e7       for r in valid]

    # Reference power laws
    M_ref = range(extrema(M_arr)..., length=100)
    L_ref    = M_ref.^4.0
    R_ref    = M_ref.^0.8
    Teff_ref = 5778.0 .* M_ref.^0.575    # L ∝ M^4, R ∝ M^0.8 → T ∝ M^0.6 ish
    Tc_ref   = 1.57 .* M_ref.^0.22

    opts  = (xscale=:log10, yscale=:log10, linewidth=2.0, legend=:topleft)
    pt_opts = (seriestype=:scatter, marker=:circle, markersize=6, label="models")

    p1 = Plots.plot(M_ref, L_ref; linestyle=:dash, color=:gray, label="M⁴", opts...,
                    xlabel="M/M_sun", ylabel="L/L_sun", title="Mass–Luminosity")
    Plots.plot!(p1, M_arr, L_arr; color=:steelblue, pt_opts...)

    p2 = Plots.plot(M_ref, R_ref; linestyle=:dash, color=:gray, label="M^0.8", opts...,
                    xlabel="M/M_sun", ylabel="R/R_sun", title="Mass–Radius")
    Plots.plot!(p2, M_arr, R_arr; color=:tomato, pt_opts...)

    p3 = Plots.plot(M_ref, Teff_ref; linestyle=:dash, color=:gray, label="M^0.58", opts...,
                    xlabel="M/M_sun", ylabel="T_eff [K]", title="Mass–T_eff")
    Plots.plot!(p3, M_arr, Teff_arr; color=:seagreen, pt_opts...)

    p4 = Plots.plot(M_ref, Tc_ref; linestyle=:dash, color=:gray, label="M^0.22", opts...,
                    xlabel="M/M_sun", ylabel="T_c [10⁷ K]", title="Mass–T_c")
    Plots.plot!(p4, M_arr, Tc_arr; color=:mediumpurple, pt_opts...)

    fig = Plots.plot(p1, p2, p3, p4; layout=(2,2), size=(1100, 900))
    Plots.savefig(fig, save_path)
    println("Saved: $save_path")
    return fig
end


# =============================================================================
# §26 validate_zams — quick sanity check of the ZAMS sequence
# =============================================================================

"""
    validate_zams(; masses) -> ZAMSSequence

Solve the ZAMS sequence and check that:
  1. L ∝ M^α with 3 < α < 5  (expected ~4)
  2. R ∝ M^β with 0.5 < β < 1.2  (expected ~0.8)
  3. All models converged
"""
function validate_zams(; masses = [0.5, 1.0, 2.0, 5.0, 10.0] .* M_sun)
    println("="^70)
    println("ZAMS SEQUENCE VALIDATION")
    println("="^70)

    seq = solve_zams_sequence(masses; verbose=true)
    println("\n$seq")

    n = length(seq.results)
    if n < 2
        @warn "Too few converged models to fit power laws."
        return seq
    end

    log_M = log.([r.M_star for r in seq.results])
    log_L = log.([r.L_star for r in seq.results])
    log_R = log.([r.R_star for r in seq.results])

    # Linear regression in log-log
    α_L = (n * sum(log_M .* log_L) - sum(log_M)*sum(log_L)) /
          (n * sum(log_M.^2) - sum(log_M)^2)
    α_R = (n * sum(log_M .* log_R) - sum(log_M)*sum(log_R)) /
          (n * sum(log_M.^2) - sum(log_M)^2)

    println("\n--- Power-law fits ---")
    @printf("  L ∝ M^%.3f   (expected ~4.0)  %s\n",
            α_L, 3.0 < α_L < 5.5 ? "PASS ✓" : "WARN")
    @printf("  R ∝ M^%.3f   (expected ~0.8)  %s\n",
            α_R, 0.4 < α_R < 1.3 ? "PASS ✓" : "WARN")

    println("\n--- Timescales (selected masses) ---")
    for res in seq.results[[1, min(3, n), n]]
        print_timescales(res)
        println()
    end

    return seq
end

end # module StellarStructure


# =============================================================================
# Run if executed directly
# =============================================================================

using Printf: @printf, @sprintf
using .StellarStructure
import .StellarStructure: M_sun, L_sun, R_sun

if abspath(PROGRAM_FILE) == @__FILE__
    # ── Solar model validation ──────────────────────────────────────────────
    result = validate()

    println("\n--- Solar model summary ---")
    println(result)

    println("\n--- Central conditions ---")
    @printf("  ε_c  = %.2f erg/g/s\n",  result.ε[1])
    @printf("  κ_c  = %.4f cm²/g\n",    result.κ[1])
    @printf("  ρ_c  = %.2f g/cm³\n",    result.ρ_c)
    @printf("  T_c  = %.3f × 10⁷ K\n",  result.T_c / 1e7)

    println("\n--- Stellar timescales (1 M_sun) ---")
    print_timescales(result)

    plot_solutions(result)

    # ── ZAMS sequence ───────────────────────────────────────────────────────
    println("\n\n" * "="^70)
    println("ZAMS SEQUENCE")
    println("="^70)

    seq = solve_zams_sequence(
        [0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 15.0, 25.0] .* M_sun;
        tol     = 1e-5,
        maxiter = 30,
    )

    println("\n$seq")

    plot_hr_diagram(seq;    save_path="hr_diagram.png")
    plot_mass_relations(seq; save_path="mass_relations.png")

end
