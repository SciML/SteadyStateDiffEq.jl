"""
    SteadyStateDiffEqAlgorithm <: SciMLBase.AbstractSteadyStateAlgorithm

Developer interface for steady-state algorithms implemented in or extending
SteadyStateDiffEq.jl. Application code should use a concrete algorithm such as
[`SSRootfind`](@ref), [`DynamicSS`](@ref), or [`SICNM`](@ref) rather than
subtyping this type.

# Required Interface

A concrete subtype must implement the generic SciMLBase solve hook:

```julia
SciMLBase.__solve(
    prob::SciMLBase.AbstractSteadyStateProblem,
    alg::MySteadyStateAlgorithm,
    args...;
    kwargs...
)
```

The method must construct its result with
`SciMLBase.build_solution(prob, alg, u, resid; retcode = ...)`. The returned
solution must preserve the input `prob`, report the final state in `u`, report
the corresponding steady-state residual in `resid`, and use a
`SciMLBase.ReturnCode` that states whether the requested convergence criterion
was met. An implementation may restrict the problem subtypes it supports, but
that restriction must be documented and rejected with a clear error.

# Constructor Rules

Algorithm-specific choices belong in the algorithm constructor and its fields,
not in new keywords to the common `solve` interface. Concrete algorithm
docstrings must describe every field, its type or accepted values, and its
default. Common keywords such as `abstol`, `reltol`, `callback`, and
`save_idxs` should retain their SciMLBase meaning unless the algorithm
docstring explicitly documents a different interpretation.

# Optional Traits

Implement the relevant SciMLBase traits when an algorithm has restrictions on
adaptivity, automatic differentiation, complex states, or arbitrary number
types. Trait methods must describe the actual implementation capability; they
must not be used to bypass unsupported input types. If an algorithm delegates
to an inner algorithm, its trait methods should reflect the inner algorithm's
capabilities when that is part of the contract.

# Extension Rules

Extensions should dispatch on the public SciMLBase problem and algorithm
interfaces. They must not depend on private helpers or concrete storage fields
of `SteadyStateDiffEq` problems. The extension should be tested with a minimal
generic `AbstractSteadyStateProblem` solve path, independently of the concrete
algorithms shipped by this package.

# Example

```julia
using SciMLBase
using SteadyStateDiffEq

struct MySteadyStateAlgorithm <: SteadyStateDiffEqAlgorithm end

function SciMLBase.__solve(
        prob::SciMLBase.AbstractSteadyStateProblem,
        ::MySteadyStateAlgorithm,
        args...;
        kwargs...
    )
    u = copy(prob.u0)
    resid = zero.(u)
    return SciMLBase.build_solution(
        prob, MySteadyStateAlgorithm(), u, resid;
        retcode = SciMLBase.ReturnCode.Success
    )
end
```
"""
abstract type SteadyStateDiffEqAlgorithm <: SciMLBase.AbstractSteadyStateAlgorithm end

"""
    SSRootfind(alg = nothing) -> SSRootfind

Solve a steady-state problem by converting it to a `NonlinearProblem` and calling a
nonlinear solver.

An `SCCNonlinearProblem` and solve-time keywords can also be forwarded directly
to `alg`. Use `remake` for explicit full-system `u0` and `p` overrides. This
requires the SCC solver implementation from `SCCNonlinearSolve.jl` to be loaded,
for example with `using SCCNonlinearSolve` (`ModelingToolkit.jl` also loads it);
`alg` may be `nothing` or a nonlinear solver algorithm (wrapped in
`SCCNonlinearSolve.SCCAlg` automatically), or an `SCCAlg` configured with separate
linear and nonlinear block solvers.

A `SteadyStateProblem` that records a `lowered_problem` (for example the SCC
decomposition stored by `ModelingToolkit`) is solved through that lowering;
when the problem has symbolic variables resolved by the lowering, the returned
solution is re-expressed on the original `SteadyStateProblem` (in its state
ordering) with the lowered solution preserved in `sol.original`. Without a
symbolic mapping back to the original problem, the solution remains expressed
on the lowered problem.

# Arguments

  - `alg`: the nonlinear solver algorithm passed to `solve`. When `alg === nothing`,
    the default nonlinear solver is selected by the downstream solver package.

# Fields

  - `alg`: nonlinear solver algorithm, or `nothing` to request downstream default
    selection.

# Example

```jldoctest
julia> using SciMLBase: SteadyStateProblem, solve

julia> using SteadyStateDiffEq

julia> using NonlinearSolve

julia> prob = SteadyStateProblem((u, p, t) -> 1 .- u, [0.0]);

julia> sol = solve(prob, SSRootfind());
```

!!! note

    The default `alg` of `nothing` works only if `NonlinearSolve.jl` is installed and
    loaded.
"""
@concrete struct SSRootfind <: SteadyStateDiffEqAlgorithm
    alg
end

SSRootfind() = SSRootfind(nothing)

"""
    DynamicSS(alg = nothing; tspan = Inf) -> DynamicSS

Solve a steady-state problem by evolving the corresponding ODE until the derivative is
close to zero.

`DynamicSS` internally adds a `TerminateSteadyState` callback. The `abstol` and
`reltol` keywords passed to `solve` control the steady-state termination condition. Use
`odesolve_kwargs` to pass separate keyword arguments to the ODE solve.

An `SCCNonlinearProblem` can also be solved directly: its blocks are solved
sequentially in SCC order, updating each block's parameters from the upstream
solutions through `explicitfuns!` as in the SCC solve. `LinearProblem` blocks
are solved directly, and the remaining blocks are integrated to steady state by
`DynamicSS` on the block residual — so convergence only requires each
nonlinear block's residual to be attracting under its own pseudo-transient
dynamics, not a globally attracting concatenated field. Without an override
that supplies a state, a stateless block is evaluated once and its residual
must be empty. Solve-time full-system `u0` and aliased `p` overrides are applied
before the blocks are solved. Block-local overrides and unaliased `p` are forwarded to the nonlinear
block solves. A symbolic `u0` map whose keys all name nonlinear block variables
is interpreted by the blocks, even when those keys also name whole-system
variables. A symbolic parameter map that resolves in the blocks is forwarded
for standalone parameter overrides and block-local seeds. An outer-only symbolic
seed and its aliased parameter map use the whole-system provider when both
resolve there.
Use `remake(prob; u0 = ..., p = ...)` to select whole-system lookup explicitly.
A `SteadyStateProblem` with an `SCCNonlinearProblem` lowering
(for example one built by `ModelingToolkit`) takes the same sequential solve.
When the lowering resolves the original problem's symbolic variables, the solution is
re-expressed on the original `SteadyStateProblem` (with the lowered solution in
`sol.original`), and otherwise remains expressed on the lowered problem.

# Arguments

  - `alg`: the ODE solver algorithm passed to `solve`. When `alg === nothing`, the
    default ODE solver is selected by the downstream solver package.

# Keywords

  - `tspan`: the time span used for the ODE solve. If `tspan` is a number, it is
    equivalent to `(zero(tspan), tspan)`.

# Fields

  - `alg`: ODE solver algorithm, or `nothing` to request downstream default selection.
  - `tspan`: time span passed to the internal ODE solve.

# Example

```jldoctest
julia> using SciMLBase: SteadyStateProblem, solve

julia> using SteadyStateDiffEq

julia> using Sundials: CVODE_BDF

julia> prob = SteadyStateProblem((u, p, t) -> 1 .- u, [0.0]);

julia> sol = solve(prob, DynamicSS(CVODE_BDF()); dt = 1.0);
```

!!! note

    The default `alg` of `nothing` works only if `DifferentialEquations.jl` is installed and
    loaded.

!!! note

    If you use `CVODE_BDF` you may need to give a starting `dt` via `dt = ....`.
"""
@concrete struct DynamicSS <: SteadyStateDiffEqAlgorithm
    alg
    tspan
end

DynamicSS(alg = nothing; tspan = Inf) = DynamicSS(alg, tspan)

function DiffEqBase.prepare_alg(alg::DynamicSS, u0, p, f)
    return DynamicSS(DiffEqBase.prepare_alg(alg.alg, u0, p, f), alg.tspan)
end

"""
    SICNM(alg = nothing; tspan = Inf, linsolve = nothing) -> SICNM

The Semi-Implicit Continuous Newton Method for solving a steady-state (or nonlinear)
problem `0 = g(y)`. The problem is converted into the differential-algebraic system

```math
\\begin{aligned}
\\dot{y} &= z\\\\
0 &= J(y) z + g(y)
\\end{aligned}
```

with the consistent initialization ``z(0) = -J(y_0)^{-1} g(y_0)``, where ``J`` is the
Jacobian of ``g``. The exact solution of this DAE is the continuous Newton flow, along
which ``g(y(t)) = g(y_0) e^{-t}``, so integrating to steady state solves the nonlinear
system. Because the DAE is integrated with an implicitly stable method with step size
control, this is significantly more robust than Newton's method (which corresponds to
integrating the same flow with explicit Euler steps), at the cost of more work per
step. It is particularly effective on ill-conditioned problems such as power flow
equations where Newton's method diverges.

`SICNM` internally adds a callback that terminates the integration when the nonlinear
residual `g(y)` satisfies the termination condition. The `abstol` and `reltol` keywords
passed to `solve` control this termination condition — i.e. how small `g(y)` must be for
the returned point to count as a solution.

The accuracy of the transient DAE integration is a *separate* knob. Because only the
steady state matters (the trajectory that reaches it does not), the ODE solve defaults to
a loose tolerance so the stiffly accurate solver can take large damping steps toward
equilibrium, exactly as the reference SICNM implementation does. Tying the integration
tolerance to the (tight) residual tolerance would force an accurate transient and cost
roughly an order of magnitude more work for the same answer. Pass
`odesolve_kwargs = (abstol = ..., reltol = ...)` to override the integration tolerance,
along with any other keyword arguments for the ODE solve.

The Jacobian-vector products `J(y) z` required by the DAE are computed via ForwardDiff
dual numbers together with the residual evaluation, so no full Jacobian of `g` is ever
materialized inside the right-hand side. A single dense Jacobian is formed only for the
consistent initialization `z(0) = -J(y₀)⁻¹ g(y₀)`, whose linear solve is handled by
[LinearSolve.jl](https://docs.sciml.ai/LinearSolve/stable/) and is configurable through
the `linsolve` keyword.

An `SCCNonlinearProblem` can also be solved directly: its blocks are solved
sequentially in SCC order, updating each block's parameters from the upstream
solutions through `explicitfuns!` as in the SCC solve. `LinearProblem` blocks
are solved directly, and the remaining blocks each run their own SICNM
continuous-Newton flow on the block residual — so convergence only requires each
nonlinear block to be tractable for SICNM on its own, not the concatenated
system. Without an override that supplies a state, a stateless block is
evaluated once and its residual must be empty. Solve-time full-system `u0` and
aliased `p` overrides are applied before the blocks are solved. Block-local overrides and
unaliased `p` are forwarded to the nonlinear block solves.
A symbolic `u0` map whose keys all name nonlinear block variables is interpreted
by the blocks, even when those keys also name whole-system variables. A symbolic
parameter map that resolves in the blocks is forwarded for standalone parameter
overrides and block-local seeds. An outer-only symbolic seed and its aliased
parameter map use the whole-system provider when both resolve there. Use
`remake(prob; u0 = ..., p = ...)` to select whole-system lookup explicitly.
A `SteadyStateProblem` with an `SCCNonlinearProblem` lowering (for example one
built by `ModelingToolkit`) takes the same sequential solve. When the lowering
resolves the original problem's symbolic variables, the solution is re-expressed
on the original `SteadyStateProblem` (with the lowered solution in `sol.original`), and
otherwise remains expressed on the lowered problem.

# Arguments

  - `alg`: the ODE solver algorithm used to integrate the DAE. It must support mass
    matrices and should be stiffly accurate and L-stable.
    [`Rodas3d`](https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/) from
    OrdinaryDiffEqRosenbrock.jl was constructed specifically for this method and is the
    recommended choice; other Rosenbrock methods such as `Rodas4` or `Rodas5P` also work
    well. The linear solver used for the implicit stages of the DAE integration is
    configured on this ODE algorithm itself (e.g.
    `Rodas3d(; linsolve = KrylovJL_GMRES())`).

# Keywords

  - `tspan`: the time span used for the ODE solve. If `tspan` is a number, it is
    equivalent to `(zero(tspan), tspan)`. Since the residual decays like ``e^{-t}``
    along the exact flow, the default `Inf` combined with the termination callback is
    normally appropriate.
  - `linsolve`: the [LinearSolve.jl](https://docs.sciml.ai/LinearSolve/stable/) algorithm
    used for the consistent initialization solve `z(0) = -J(y₀)⁻¹ g(y₀)`. Defaults to
    `nothing`, which lets LinearSolve select an appropriate factorization for the
    Jacobian. Pass e.g. `linsolve = KrylovJL_GMRES()` for large or sparse systems.

# Fields

  - `alg`: ODE solver algorithm used for the DAE integration, or `nothing` to request
    downstream default selection.
  - `tspan`: time span passed to the internal DAE solve.
  - `linsolve`: LinearSolve algorithm used for consistent initialization, or `nothing`
    to select LinearSolve's default factorization.

# Example

```jldoctest
julia> using SciMLBase: SteadyStateProblem, solve

julia> using SteadyStateDiffEq

julia> using OrdinaryDiffEqRosenbrock: Rodas3d

julia> prob = SteadyStateProblem((u, p, t) -> 1 .- u, [0.0]);

julia> sol = solve(prob, SICNM(Rodas3d()));
```

# References

Yu, R., Gu, W., Xu, Y., Lu, S. (2024). Semi-implicit Continuous Newton Method for Power
Flow Analysis. arXiv:2312.02809. https://arxiv.org/abs/2312.02809
"""
@concrete struct SICNM <: SteadyStateDiffEqAlgorithm
    alg
    tspan
    linsolve
end

SICNM(alg = nothing; tspan = Inf, linsolve = nothing) = SICNM(alg, tspan, linsolve)

function DiffEqBase.prepare_alg(alg::SICNM, u0, p, f)
    return SICNM(DiffEqBase.prepare_alg(alg.alg, u0, p, f), alg.tspan, alg.linsolve)
end

## SciMLBase Trait Definitions
SciMLBase.isadaptive(::SSRootfind) = false

# SICNM computes Jacobian-vector products with ForwardDiff, which requires real numbers
SciMLBase.allowscomplex(::SICNM) = false

for aType in (:SSRootfind, :DynamicSS, :SICNM),
        op in (
            :isadaptive, :isautodifferentiable, :allows_arbitrary_number_types,
            :allowscomplex,
        )

    op == :isadaptive && aType == :SSRootfind && continue
    op == :allowscomplex && aType == :SICNM && continue

    @eval function SciMLBase.$(op)(alg::$aType)
        internal_alg = alg.alg
        # Internal Alg is nothing means we will handle everything correctly downstream
        internal_alg === nothing && return true
        !hasmethod(SciMLBase.$(op), Tuple{typeof(internal_alg)}) && return false
        return SciMLBase.$(op)(internal_alg)
    end
end
