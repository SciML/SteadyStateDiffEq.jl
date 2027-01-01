using SteadyStateDiffEq, NonlinearSolve, OrdinaryDiffEq, Test
using SteadyStateDiffEq: SymbolicIndexingInterface
using ModelingToolkit
using ModelingToolkit: t_nounits as t, D_nounits as D
using SCCNonlinearSolve: SCCAlg
using StaticArrays: MVector, SMatrix, SVector
using .SymbolicIndexingInterface: SymbolCache, parameter_values, state_values
using NonlinearSolve.NonlinearSolveBase: AbsNormSafeTerminationMode
using SciMLBase: HomotopyProblem, LinearProblem, NonlinearProblem, SCCNonlinearProblem,
    SteadyStateSolution, step!

function coupled_scc_problem(iip, use_vector)
    f = if iip
        (res, u, p) -> (res .= [u[1]^2 + u[2] - 3, u[1] + u[2]^2 - 5])
    else
        (u, p) -> [u[1]^2 + u[2] - 3, u[1] + u[2]^2 - 5]
    end
    firstprob = NonlinearProblem(f, [0.8, 1.8])
    secondprob = NonlinearProblem((u, p) -> [u[1]^2 - sum(p)], [1.5], zeros(2))
    probs = (firstprob, secondprob)
    updates = (Returns(nothing), (p, sols) -> (p .= sols[1].u))
    return SCCNonlinearProblem(
        use_vector ? collect(probs) : probs,
        use_vector ? collect(updates) : updates
    )
end

@testset "SSRootfind forwards SCCNonlinearProblem" begin
    @testset "iip=$iip vector=$use_vector alg=$alg" for iip in (false, true),
            use_vector in (false, true),
            alg in (
                SSRootfind(), SSRootfind(NewtonRaphson()),
                SSRootfind(SCCAlg()), SSRootfind(SCCAlg(; nlalg = NewtonRaphson())),
            )

        prob = coupled_scc_problem(iip, use_vector)
        sol = solve(prob, alg; abstol = 1.0e-12, reltol = 1.0e-12)
        @test successful_retcode(sol)
        @test sol.u ≈ [1, 2, sqrt(3)] atol = 1.0e-9
        @test maximum(abs, sol.resid) < 1.0e-9
        @test sol.prob === prob
        @test sol.original.prob isa SCCNonlinearProblem
        @test sol.alg.alg === sol.original.alg
        @test sol.u === sol.original.u
        @test sol.resid === sol.original.resid
        @test sol.retcode === sol.original.retcode
        @test sol.stats === sol.original.stats
        @test sol.left === sol.original.left
        @test sol.right === sol.original.right
    end

    @testset "Failure propagation" begin
        prob = SCCNonlinearProblem(
            (NonlinearProblem((u, p) -> u .^ 2 .- 2, [10.0]),),
            (Returns(nothing),)
        )
        sol = solve(prob, SSRootfind(NewtonRaphson()); maxiters = 1, abstol = 1.0e-12)
        @test !successful_retcode(sol)
        @test sol.retcode === sol.original.retcode
    end

    @testset "Ordinary steady-state wrapping" for alg in (
            SSRootfind(), SSRootfind(NewtonRaphson()),
        )
        prob = SteadyStateProblem((u, p, t) -> 1 .- u, [0.0])
        sol = solve(prob, alg)
        @test successful_retcode(sol)
        @test sol.u ≈ [1.0]
        @test sol.prob === prob
        @test sol.alg.alg === sol.original.alg
        @test sol.stats === sol.original.stats
    end
end

# `DynamicSS` solves the blocks sequentially: the `LinearProblem` block is
# solved directly (`A u = b` gives `a = 1, b = 2`), then its solution updates the
# nonlinear block's parameters through `explicitfuns!` to `p = (3, 5)`, and the
# block residual `x' = 3 - x^2 - y`, `y' = 5 - x - y^2` is integrated to the
# root `(1, 2)`.
function dynamicss_scc_problem(iip, use_vector)
    linprob = LinearProblem([3.0 1.0; 1.0 2.0], [5.0, 5.0]; u0 = [0.8, 1.8])
    f = if iip
        (res, u, p) -> (res .= [p[1] - u[1]^2 - u[2], p[2] - u[1] - u[2]^2])
    else
        (u, p) -> [p[1] - u[1]^2 - u[2], p[2] - u[1] - u[2]^2]
    end
    nlprob = NonlinearProblem(f, [0.8, 1.8], zeros(2))
    update = (p, sols) -> (
        p[1] = sols[1].u[1] + sols[1].u[2];
        p[2] = 3sols[1].u[1] + sols[1].u[2];
        nothing
    )
    probs = (linprob, nlprob)
    updates = (Returns(nothing), update)
    return SCCNonlinearProblem(
        use_vector ? collect(probs) : probs,
        use_vector ? collect(updates) : updates
    )
end

@testset "DynamicSS sequentially solves an SCCNonlinearProblem" begin
    @testset "iip=$iip vector=$use_vector" for iip in (false, true),
            use_vector in (false, true)

        prob = dynamicss_scc_problem(iip, use_vector)
        sol = solve(prob, DynamicSS(Tsit5()); abstol = 1.0e-10, reltol = 1.0e-10)
        @test successful_retcode(sol)
        @test sol.u ≈ [1, 2, 1, 2] atol = 1.0e-8
        @test sol.prob === prob
        # `original` is the per-block solutions: a direct linear solve and a
        # `DynamicSS` steady-state solve.
        @test sol.original isa Tuple{SciMLBase.LinearSolution, NonlinearSolution}
        @test sol.original[2].original isa SteadyStateSolution
        @test sol.original[2].original.original isa SciMLBase.AbstractODESolution
    end

    @testset "HomotopyProblem block" for iip in (false, true)
        # The target system is `u' = 2 - u^2` at `λ = λspan[2]` (`1 - u^2` at
        # `λspan[1]`), so integrating the wrong endpoint would give 1 instead
        # of √2.
        f = if iip
            (du, u, p, λ) -> (du .= (λ * 2 + (1 - λ)) .- u .^ 2)
        else
            (u, p, λ) -> (λ * 2 + (1 - λ)) .- u .^ 2
        end
        prob = SCCNonlinearProblem(
            (HomotopyProblem(f, [0.5]),), (Returns(nothing),)
        )
        sol = solve(prob, DynamicSS(Tsit5()); abstol = 1.0e-10, reltol = 1.0e-10)
        @test successful_retcode(sol)
        @test sol.u ≈ [sqrt(2)] atol = 1.0e-8
    end

    @testset "LinearProblem blocks are solved directly" begin
        # `A = -1` makes `u' = b - A*u = 1 + u` repelling, but the block is
        # solved directly rather than integrated, so it still converges.
        prob = SCCNonlinearProblem(
            (LinearProblem([-1.0;;], [1.0]; u0 = [0.0]),), (Returns(nothing),)
        )
        sol = solve(prob, DynamicSS(Tsit5(), tspan = 10.0))
        @test successful_retcode(sol)
        @test sol.u ≈ [-1.0]
        @test sol.original isa Tuple{SciMLBase.LinearSolution}
    end

    @testset "Non-converging residual" begin
        # `u' = 1 + u` diverges, so steady-state termination never fires.
        prob = SCCNonlinearProblem(
            (NonlinearProblem((u, p) -> 1.0 .+ u, [0.0]),), (Returns(nothing),)
        )
        sol = solve(prob, DynamicSS(Tsit5(), tspan = 10.0))
        @test !successful_retcode(sol)
        @test sol.prob === prob
    end
end

# `SICNM` takes the same sequential route: the `LinearProblem` block is solved
# directly and the nonlinear block runs its own continuous-Newton flow on the
# block residual `g(x) = (3 - x^2 - y, 5 - x - y^2)`, converging to `(1, 2)`.
@testset "SICNM sequentially solves an SCCNonlinearProblem" begin
    @testset "iip=$iip vector=$use_vector" for iip in (false, true),
            use_vector in (false, true)

        prob = dynamicss_scc_problem(iip, use_vector)
        sol = solve(prob, SICNM(Rodas5P()); abstol = 1.0e-10, reltol = 1.0e-10)
        @test successful_retcode(sol)
        @test sol.u ≈ [1, 2, 1, 2] atol = 1.0e-8
        @test sol.prob === prob
        @test sol.original isa Tuple{SciMLBase.LinearSolution, NonlinearSolution}
        @test sol.original[2].original isa SteadyStateSolution
        @test sol.original[2].original.original isa SciMLBase.AbstractODESolution
    end

    @testset "HomotopyProblem block" for iip in (false, true)
        # The target system is `u^2 = 2` at `λ = λspan[2]` (`u^2 = 1` at
        # `λspan[1]`), so evaluating the wrong endpoint would give 1 instead
        # of √2.
        f = if iip
            (du, u, p, λ) -> (du .= (λ * 2 + (1 - λ)) .- u .^ 2)
        else
            (u, p, λ) -> (λ * 2 + (1 - λ)) .- u .^ 2
        end
        prob = SCCNonlinearProblem(
            (HomotopyProblem(f, [0.5]),), (Returns(nothing),)
        )
        sol = solve(prob, SICNM(Rodas5P()); abstol = 1.0e-10, reltol = 1.0e-10)
        @test successful_retcode(sol)
        @test sol.u ≈ [sqrt(2)] atol = 1.0e-8
    end

    @testset "LinearProblem blocks are solved directly" begin
        prob = SCCNonlinearProblem(
            (LinearProblem([-1.0;;], [1.0]; u0 = [0.0]),), (Returns(nothing),)
        )
        sol = solve(prob, SICNM(Rodas5P()))
        @test successful_retcode(sol)
        @test sol.u ≈ [-1.0]
        @test sol.original isa Tuple{SciMLBase.LinearSolution}
    end

    @testset "Unsolvable residual" begin
        # `u^2 + 1 = 0` has no real root: the Newton flow is driven into the
        # singularity at `u = 0`, so the DAE solve cannot reach steady state.
        prob = SCCNonlinearProblem(
            (NonlinearProblem((u, p) -> u .^ 2 .+ 1, [1.0]),), (Returns(nothing),)
        )
        sol = solve(prob, SICNM(Rodas5P()))
        @test !successful_retcode(sol)
        @test sol.prob === prob
    end
end

struct TestSCCParameterForwarding <: SciMLBase.AbstractNonlinearAlgorithm end

function SciMLBase.solve(
        prob::SCCNonlinearProblem, ::TestSCCParameterForwarding, args...; p = nothing, kwargs...
    )
    block = only(prob.probs)
    p === nothing || (block = remake(block; p))
    return solve(block, NewtonRaphson(), args...; kwargs...)
end

@testset "solve-time u0 and p overrides for SCCNonlinearProblem" begin
    tol = (; abstol = 1.0e-10, reltol = 1.0e-10)
    kblock(p) = NonlinearProblem(
        NonlinearFunction(
            (u, p) -> [p[1] - u[1]]; sys = SymbolCache([:x], [:k])
        ), [0.0], p
    )
    xblock(u0) = NonlinearProblem((u, p) -> [u[1] - u[1]^3], [u0])
    yblock(u0) = NonlinearProblem((u, p) -> [4u[1] - u[1]^3], [u0])

    @testset "alg=$(nameof(typeof(alg)))" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        p = [1.0]
        prob = SCCNonlinearProblem(
            (kblock(p),), (Returns(nothing),), p, true;
            sys = SymbolCache([:x], [:k])
        )
        sol = solve(prob, alg; p = [3.0], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [3] atol = 1.0e-6
        @test parameter_values(sol.prob) == [3.0]
        @test parameter_values(prob) == [1.0]
        sol = solve(prob, alg; p = [:k => 3.0], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [3] atol = 1.0e-6

        prob = SCCNonlinearProblem(
            (xblock(0.8), yblock(1.5)), (Returns(nothing), Returns(nothing)),
            nothing, true; sys = SymbolCache([:x, :y], [])
        )
        sol = solve(prob, alg; u0 = [-0.8, -1.5], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1, -2] atol = 1.0e-6
        @test state_values(prob.probs[1]) == [0.8]
        @test state_values(prob.probs[2]) == [1.5]
        @test state_values(sol.prob.probs[1]) == [-0.8]
        @test state_values(sol.prob.probs[2]) == [-1.5]
        sol = solve(prob, alg; u0 = [:x => -0.8, :y => -1.5], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1, -2] atol = 1.0e-6
    end

    @testset "repeated aliased parameter overrides with explicitfuns! callback" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        make_cb_prob(p) = SCCNonlinearProblem(
            (
                NonlinearProblem((u, p) -> [p[1] - u[1]], [0.0], p),
                NonlinearProblem((u, p) -> [2 * p[2] - u[1]], [0.0], p),
            ),
            (Returns(nothing), (p, sols) -> (p[2] = sols[1].u[1]; nothing)),
            p, true
        )
        prob = make_cb_prob([1.0, 0.0])
        for k in (3.0, 7.0, 3.0)
            sol = solve(prob, alg; p = [k, 0.0], tol...)
            fresh = solve(make_cb_prob([k, 0.0]), alg; tol...)
            @test successful_retcode(sol)
            @test successful_retcode(fresh)
            @test sol.u ≈ [k, 2k] atol = 1.0e-6
            @test sol.u ≈ fresh.u atol = 1.0e-6
            @test parameter_values(sol.prob)[1] == k
        end
        @test parameter_values(prob) == [1.0, 0.0]
        @test state_values(prob.probs[1]) == [0.0]
        @test state_values(prob.probs[2]) == [0.0]
    end

    @testset "unaliased u0 overrides" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        prob = SCCNonlinearProblem(
            (xblock(0.8), yblock(1.5)), (Returns(nothing), Returns(nothing)),
            [1.0], false; sys = SymbolCache([:x, :y], [:k])
        )
        sol = solve(prob, alg; u0 = [-0.8, -1.5], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1, -2] atol = 1.0e-6
        @test state_values(prob.probs[1]) == [0.8]
        @test state_values(prob.probs[2]) == [1.5]
        @test state_values(sol.prob.probs[1]) == [-0.8]
        @test state_values(sol.prob.probs[2]) == [-1.5]
    end

    @testset "unaliased parameters reach DynamicSS and SICNM blocks" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        prob = SCCNonlinearProblem(
            (kblock([1.0]),), (Returns(nothing),), [1.0], false;
            sys = SymbolCache([:x], [:k])
        )
        sol = solve(prob, alg; p = [3.0], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [3] atol = 1.0e-6
        @test parameter_values(prob) == [1.0]
    end

    @testset "block-local overrides reach the integration algorithms" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        block = NonlinearProblem(
            NonlinearFunction((u, p) -> [u[1] - u[1]^3]; sys = SymbolCache([:x], [])),
            [0.8]
        )
        prob = SCCNonlinearProblem((block,), (Returns(nothing),))
        sol = solve(prob, alg; u0 = [:x => -0.8], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1] atol = 1.0e-6
        @test state_values(block) == [0.8]

        p = [1.0]
        prob = SCCNonlinearProblem((kblock(p),), (Returns(nothing),), p, true)
        sol = solve(prob, alg; p = [:k => 3.0], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [3] atol = 1.0e-6
        @test parameter_values(prob) == [1.0]

        prob = SCCNonlinearProblem((xblock(0.8), xblock(0.8)), (Returns(nothing), Returns(nothing)))
        sol = solve(prob, alg; u0 = [-0.8], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1, -1] atol = 1.0e-6
    end

    @testset "aliased standalone parameter maps use block indices" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        p = [1.0, 1.0]
        block = NonlinearProblem(
            NonlinearFunction((u, p) -> [p[2] - u[1]]; sys = SymbolCache([:x], [:j, :k])),
            [0.0], p
        )
        prob = SCCNonlinearProblem(
            (block,), (Returns(nothing),), p, true; sys = SymbolCache([:x], [:k, :j])
        )
        override = [:k => 3.0]
        direct = solve(block, alg; p = override, tol...)
        @test successful_retcode(direct)
        for seed in (nothing, [0.0], Pair{Symbol, Float64}[])
            sol = solve(prob, alg; u0 = seed, p = override, tol...)
            @test successful_retcode(sol)
            @test sol.u ≈ [3] atol = 1.0e-6
            @test sol.u ≈ direct.u
        end
        @test parameter_values(prob) == [1.0, 1.0]

        explicit = solve(remake(prob; p = override), alg; tol...)
        @test successful_retcode(explicit)
        @test explicit.u ≈ [1] atol = 1.0e-6

        outer_only = SCCNonlinearProblem(
            (block,), (Returns(nothing),), p, true; sys = SymbolCache([:x], [:j, :outer])
        )
        sol = solve(outer_only, alg; p = [:outer => 3.0], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [3] atol = 1.0e-6
    end

    @testset "symbolic block seeds take precedence over SCC names" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        symbolic_block(p) = NonlinearProblem(
            NonlinearFunction(
                (u, p) -> [u[1] - u[1]^3]; sys = SymbolCache([:x], [:k])
            ), [0.8], p
        )
        block = symbolic_block([0.8])
        prob = SCCNonlinearProblem(
            (block,), (Returns(nothing),), [0.8], false;
            sys = SymbolCache([:x], [:k])
        )
        sol = solve(prob, alg; u0 = [:x => :k], p = [:k => -0.8], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1] atol = 1.0e-6
        @test state_values(block) == [0.8]
        @test parameter_values(block) == [0.8]

        prob = SCCNonlinearProblem(
            (symbolic_block([0.8]), symbolic_block([0.8])),
            (Returns(nothing), Returns(nothing)); sys = SymbolCache([:x, :y], [])
        )
        u0 = [:x => -0.8]
        sol = solve(prob, alg; u0, tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1, -1] atol = 1.0e-6
        sol = solve(remake(prob; u0), alg; tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1, 1] atol = 1.0e-6
    end

    @testset "paired symbolic overrides use the same block provider" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        p = [0.8, 0.8]
        block = NonlinearProblem(
            NonlinearFunction((u, p) -> u .- u .^ 3; sys = SymbolCache([:x], [:j, :k])),
            [0.8], p
        )
        prob = SCCNonlinearProblem(
            (block,), (Returns(nothing),), p, true; sys = SymbolCache([:x], [:k, :j])
        )
        overrides = (; u0 = [:x => :k], p = [:k => -0.8])
        sol = solve(prob, alg; overrides..., tol...)
        direct = solve(block, alg; overrides..., tol...)
        full = solve(remake(prob; overrides...), alg; tol...)
        @test all(successful_retcode, (sol, direct, full))
        @test sol.u ≈ [-1] atol = 1.0e-6
        @test sol.u ≈ direct.u ≈ full.u
        @test parameter_values(prob) == [0.8, 0.8]

        outer_seed = SCCNonlinearProblem(
            (block,), (Returns(nothing),), p, true; sys = SymbolCache([:whole], [:k, :j])
        )
        sol = solve(outer_seed, alg; u0 = [:whole => :k], p = overrides.p, tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [-1] atol = 1.0e-6
    end

    @testset "empty symbolic seed maps preserve block seeds" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        prob = SCCNonlinearProblem((kblock([1.0]),), (Returns(nothing),))
        control = solve(prob, alg; tol...)
        @test successful_retcode(control)
        for u0 in (Pair{Symbol, Float64}[], Dict{Symbol, Float64}())
            sol = solve(prob, alg; u0, tol...)
            @test successful_retcode(sol)
            @test sol.u ≈ control.u ≈ [1]
        end
    end

    @testset "unaliased parameter overrides reach the solver wrapped by SSRootfind" begin
        prob = SCCNonlinearProblem(
            (kblock([1.0]),), (Returns(nothing),), [1.0], false;
            sys = SymbolCache([:x], [:k])
        )
        sol = solve(prob, SSRootfind(NewtonRaphson()); tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [1] atol = 1.0e-6
        alg = SSRootfind(TestSCCParameterForwarding())
        sol = solve(prob, alg; tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [1] atol = 1.0e-6
        sol = solve(prob, alg; p = [3.0], tol...)
        @test successful_retcode(sol)
        @test sol.u ≈ [3] atol = 1.0e-6
        @test parameter_values(only(prob.probs)) == [1.0]

        p = [0.8]
        block = NonlinearProblem(
            NonlinearFunction((u, p) -> u .- u .^ 3; sys = SymbolCache([:x], [:k])),
            [0.8], p
        )
        prob = SCCNonlinearProblem(
            (block,), (Returns(nothing),), p, false; sys = SymbolCache([:x], [:k])
        )
        overrides = (; u0 = [:x => :k], p = [:k => -0.8])
        direct = solve(prob, TestSCCParameterForwarding(); overrides..., tol...)
        wrapped = solve(prob, alg; overrides..., tol...)
        @test all(successful_retcode, (direct, wrapped))
        @test direct.u ≈ wrapped.u ≈ [-1]

    end
end

@testset "stateless and empty SCC blocks" begin
    @testset "alg=$(nameof(typeof(alg)))" for alg in (
            DynamicSS(Rodas5P()), SICNM(Rodas5P()),
        )
        seeded = NonlinearProblem((u, p) -> 1.0 .- u, Float64[])
        seeded_prob = SCCNonlinearProblem((seeded,), (Returns(nothing),))
        sol = solve(seeded_prob, alg; u0 = [0.0])
        @test successful_retcode(sol)
        @test sol.u ≈ [1] atol = 1.0e-6

        for iip in (false, true)
            counter = Ref(0)
            blk = if iip
                NonlinearProblem(
                    NonlinearFunction(
                        (res, u, p) -> (counter[] += 1; res .= [1.0]);
                        resid_prototype = [0.0]
                    ), Float64[]
                )
            else
                NonlinearProblem(
                    NonlinearFunction(
                        (u, p) -> (counter[] += 1; [1.0]); resid_prototype = [0.0]
                    ), Float64[]
                )
            end
            prob = SCCNonlinearProblem((blk,), (Returns(nothing),))
            counter[] = 0
            @test_throws DimensionMismatch solve(prob, alg)
            @test counter[] > 0
        end

        counter = Ref(0)
        blk = NonlinearProblem(
            NonlinearFunction(
                (u, p) -> (counter[] += 1; Float64[]); resid_prototype = Float64[]
            ), Float64[]
        )
        prob = SCCNonlinearProblem((blk,), (Returns(nothing),))
        counter[] = 0
        sol = solve(prob, alg)
        @test successful_retcode(sol)
        @test counter[] > 0

        counter = Ref(0)
        blk = NonlinearProblem(
            NonlinearFunction(
                (res, u, p) -> (counter[] += 1; nothing)
            ), Float64[]
        )
        prob = SCCNonlinearProblem((blk,), (Returns(nothing),))
        counter[] = 0
        sol = solve(prob, alg)
        @test successful_retcode(sol)
        @test counter[] == 1

        λ_seen = Ref(NaN)
        hblk_empty = HomotopyProblem(
            (u, p, λ) -> (λ_seen[] = λ; Float64[]), Float64[]
        )
        sol = solve(SCCNonlinearProblem((hblk_empty,), (Returns(nothing),)), alg)
        @test successful_retcode(sol)
        @test sol.u == Float64[]
        @test λ_seen[] == last(hblk_empty.λspan)

        hblk_nonempty = HomotopyProblem(
            (u, p, λ) -> [λ], Float64[]
        )
        @test_throws DimensionMismatch solve(
            SCCNonlinearProblem((hblk_nonempty,), (Returns(nothing),)), alg
        )

        lblk() = LinearProblem(zeros(0, 0), Float64[]; u0 = Float64[])
        sol = solve(SCCNonlinearProblem((lblk(),), (Returns(nothing),)), alg)
        @test successful_retcode(sol)
        @test sol.u == Float64[]
        prob = SCCNonlinearProblem(
            (lblk(), LinearProblem([2.0;;], [4.0]; u0 = [0.0])),
            (Returns(nothing), Returns(nothing))
        )
        sol = solve(prob, alg)
        @test successful_retcode(sol)
        @test sol.u ≈ [2.0]
    end
end

# A `SteadyStateProblem` recording an `SCCNonlinearProblem` lowering is solved
# through it: `DynamicSS` runs the sequential block solve and `SSRootfind`
# forwards the lowering to the nonlinear solver. The solution is expressed on
# the lowering (whose ordering need not match `prob.u0`), so `sol.prob` is the
# `SCCNonlinearProblem`.
@testset "SteadyStateProblem with an SCC lowering" begin
    f_iip(du, u, p, t) = (du .= 1 .- u)
    f_oop(u, p, t) = 1 .- u
    @testset "iip=$iip builder=$builder alg=$alg" for iip in (false, true),
            builder in (false, true),
            alg in (
                DynamicSS(Tsit5()),
                SICNM(Rodas5P()),
                SSRootfind(NewtonRaphson()),
                SSRootfind(SCCAlg(; nlalg = NewtonRaphson())),
            )

        sccprob = dynamicss_scc_problem(iip, false)
        lowered = builder ? (prob -> sccprob) : sccprob
        prob = SteadyStateProblem(
            iip ? f_iip : f_oop, [0.0, 0.0]; lowered_problem = lowered
        )
        sol = solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
        @test successful_retcode(sol)
        @test sol.u ≈ [1, 2, 1, 2] atol = 1.0e-8
        @test sol.prob === sccprob
        @test sol.original !== nothing
    end

    # Bare and `AbstractNonlinearAlgorithm` solves have no `__solve` dispatch of
    # their own here; they land on the generic nonlinear-solve path, which
    # converts back through `prob.u0` — absent on `SCCNonlinearProblem`. `solve`
    # forwards the lowering to its own `solve` dispatch (the SCC solver)
    # instead.
    @testset "bare and nonlinear-alg solve" for iip in (false, true),
            builder in (false, true),
            alg in (nothing, NewtonRaphson())

        sccprob = dynamicss_scc_problem(iip, false)
        lowered = builder ? (prob -> sccprob) : sccprob
        prob = SteadyStateProblem(
            iip ? f_iip : f_oop, [0.0, 0.0]; lowered_problem = lowered
        )
        sol = alg === nothing ? solve(prob) : solve(prob, alg)
        @test successful_retcode(sol)
        @test sol.u ≈ [1, 2, 1, 2] atol = 1.0e-9
    end

    # Non-SCC lowerings and problems without a lowering keep the upstream
    # nonlinear-solve path.
    @testset "non-SCC lowering" begin
        nlprob = NonlinearProblem((u, p) -> [u[1]^2 - 4], [1.0])
        prob = SteadyStateProblem(f_oop, [0.0]; lowered_problem = nlprob)
        sol = solve(prob)
        @test successful_retcode(sol)
        @test sol.u ≈ [2.0] atol = 1.0e-9

        plain = SteadyStateProblem(f_oop, [0.0])
        psol = solve(plain)
        @test successful_retcode(psol)
        @test psol.u ≈ [1.0] atol = 1.0e-9
    end

    # `remake`d values reach a callable lowering through the materialized
    # problem, so the block solve sees the new operating point.
    sccprob = dynamicss_scc_problem(false, false)
    prob = SteadyStateProblem(
        f_oop, [0.0, 0.0]; lowered_problem = prob -> sccprob
    )
    @test NonlinearProblem(prob) === sccprob
    prob2 = remake(prob; u0 = [5.0, 6.0])
    @test NonlinearProblem(prob2) === sccprob
end

@testset "SSRootfind on a ModelingToolkit SCC decomposition" begin
    @variables a(t) b(t) x(t) y(t) c(t) d(t) [irreducible = true]
    @named model = System(
        [
            D(a) ~ 5 - 3a - b,
            D(b) ~ 5 - a - 2b,
            D(x) ~ a + b - x^2 - y,
            D(y) ~ 3a + b - x - y^2,
            D(c) ~ x + y + 7 - 2c - d,
            D(d) ~ 2x + y + 11 - c - 3d,
        ], t
    )

    # Keep the linear blocks so both SCC block kinds are exercised.
    reassemble_alg = ModelingToolkit.StructuralTransformations.DefaultReassembleAlgorithm(
        inline_linear_sccs = false
    )
    sssys = mtkcompile(NonlinearSystem(model); reassemble_alg)
    guesses = [a => 0.8, b => 1.8, x => 0.8, y => 1.8, c => 2.8, d => 3.8]
    sccprob = SCCNonlinearProblem(sssys, guesses; combine_sccs = false)

    @test length(sccprob.probs) == 3
    @test sccprob.probs[1] isa LinearProblem
    @test sccprob.probs[2] isa NonlinearProblem
    @test sccprob.probs[3] isa LinearProblem

    states = [a, b, x, y, c, d]
    expected = [1, 2, 1, 2, 3, 4]

    direct = solve(sccprob, NewtonRaphson(); abstol = 1.0e-12, reltol = 1.0e-12)
    @test successful_retcode(direct)
    @test direct[states] ≈ expected atol = 1.0e-9

    @testset "alg=$alg" for alg in (
            SSRootfind(), SSRootfind(NewtonRaphson()),
            SSRootfind(SCCAlg()), SSRootfind(SCCAlg(; nlalg = NewtonRaphson())),
        )
        wrapped = solve(sccprob, alg; abstol = 1.0e-12, reltol = 1.0e-12)
        @test successful_retcode(wrapped)
        @test wrapped[states] ≈ expected atol = 1.0e-9
        @test maximum(abs, wrapped.resid) < 1.0e-9
        @test wrapped.prob === sccprob
        @test wrapped.original.prob isa SCCNonlinearProblem
        @test wrapped.u ≈ direct.u atol = 1.0e-9
    end
end

@testset "DynamicSS on a ModelingToolkit SCC decomposition" begin
    @variables a(t) b(t) x(t) [irreducible = true]
    # `DynamicSS` integrates `u' = resid(u)` with each state paired positionally
    # to a residual equation, so the steady state has to be attracting under
    # that field. Scalar blocks keep MTK's variable-to-equation pairing
    # unambiguous; a coupled block can pair crosswise and repel.
    @named model = System(
        [
            D(a) ~ 5 - 3a - b,
            D(b) ~ 5 - a - 2b,
            D(x) ~ a + b - x^3,
        ], t
    )

    reassemble_alg = ModelingToolkit.StructuralTransformations.DefaultReassembleAlgorithm(
        inline_linear_sccs = false
    )
    sssys = mtkcompile(NonlinearSystem(model); reassemble_alg)
    guesses = [a => 0.8, b => 1.8, x => 0.8]
    sccprob = SCCNonlinearProblem(sssys, guesses; combine_sccs = false)

    @test length(sccprob.probs) == 2
    @test sccprob.probs[1] isa LinearProblem
    @test sccprob.probs[2] isa NonlinearProblem

    direct = solve(sccprob, NewtonRaphson(); abstol = 1.0e-12, reltol = 1.0e-12)
    @test successful_retcode(direct)

    sol = solve(sccprob, DynamicSS(Tsit5()); abstol = 1.0e-10, reltol = 1.0e-10)
    @test successful_retcode(sol)
    @test sol.u ≈ direct.u atol = 1.0e-8
    @test sol[[a, b, x]] ≈ [1, 2, cbrt(3)] atol = 1.0e-8
    @test sol.prob === sccprob
    # Sequential solve: the linear block is a direct solve and the nonlinear
    # block is integrated to steady state by `DynamicSS`.
    @test sol.original[1] isa SciMLBase.LinearSolution
    @test sol.original[2] isa NonlinearSolution
    @test sol.original[2].original isa SteadyStateSolution
    @test sol.original[2].original.original isa SciMLBase.AbstractODESolution
end

@testset "SteadyStateProblem solves through an SCC lowering" begin
    @variables a(t) b(t) x(t) y(t) c(t) d(t) [irreducible = true]
    @named model = System(
        [
            D(a) ~ 5 - 3a - b,
            D(b) ~ 5 - a - 2b,
            D(x) ~ a + b - x^2 - y,
            D(y) ~ 3a + b - x - y^2,
            D(c) ~ x + y + 7 - 2c - d,
            D(d) ~ 2x + y + 11 - c - 3d,
        ], t
    )
    sys = mtkcompile(model)
    op = [a => 0.8, b => 1.8, x => 0.8, y => 1.8, c => 2.8, d => 3.8]
    prob = SteadyStateProblem(sys, op)

    @test prob.f.initialization_data.initializeprob isa SCCNonlinearProblem

    states = [a, b, x, y, c, d]
    expected = [1, 2, 1, 2, 3, 4]

    @test prob.lowered_problem !== nothing

    # The `SSRootfind` solve happens on the `SCCNonlinearProblem` lowering, and
    # the returned solution is lifted back onto `prob` with the lowered
    # solution kept in `sol.original`.
    sol = solve(
        prob, SSRootfind(NewtonRaphson()); abstol = 1.0e-12, reltol = 1.0e-12
    )
    @test successful_retcode(sol)
    @test sol[states] ≈ expected atol = 1.0e-9
    @test sol.prob isa SteadyStateProblem
    @test sol.prob.f.sys === prob.f.sys
    @test ModelingToolkit.is_time_dependent(sol.prob.f.sys)
    @test length(sol.u) == length(prob.u0)
    @test sol.u ≈ sol[unknowns(sys)] atol = 1.0e-9
    @test maximum(abs, sol.resid) < 1.0e-9
    @test sol.original.prob isa SCCNonlinearProblem
end

@testset "DynamicSS on a SteadyStateProblem with an SCC lowering" begin
    # Scalar nonlinear block `x' = 3 - x^3` has a unique real root `∛3`, so the
    # per-block pseudo-transient solve and the monolithic integration converge
    # to the same steady state.
    @variables a(t) b(t) x(t) [irreducible = true]
    @named model = System(
        [D(a) ~ 5 - 3a - b, D(b) ~ 5 - a - 2b, D(x) ~ a + b - x^3], t
    )
    sys = mtkcompile(model)
    prob = SteadyStateProblem(sys, [a => 0.8, b => 1.8, x => 0.8])

    sol = solve(prob, DynamicSS(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test successful_retcode(sol)
    @test sol[[a, b, x]] ≈ [1, 2, cbrt(3)] atol = 1.0e-8
    @test sol.prob isa SteadyStateProblem
    @test sol.prob.f.sys === prob.f.sys
    @test ModelingToolkit.is_time_dependent(sol.prob.f.sys)
    @test length(sol.u) == length(prob.u0)
    @test sol.u ≈ sol[unknowns(sys)] atol = 1.0e-8
    @test sol.original.prob isa SCCNonlinearProblem
    @test sol.original.original isa Tuple{SciMLBase.LinearSolution, NonlinearSolution}
end

@testset "SICNM on a SteadyStateProblem with an SCC lowering" begin
    # Scalar nonlinear block `3 - x^3` has a unique real root `∛3` that is
    # attracting under SICNM's continuous-Newton flow.
    @variables a(t) b(t) x(t) [irreducible = true]
    @named model = System(
        [D(a) ~ 5 - 3a - b, D(b) ~ 5 - a - 2b, D(x) ~ a + b - x^3], t
    )
    sys = mtkcompile(model)
    prob = SteadyStateProblem(sys, [a => 0.8, b => 1.8, x => 0.8])

    sol = solve(prob, SICNM(Rodas5P()); abstol = 1.0e-10, reltol = 1.0e-10)
    @test successful_retcode(sol)
    @test sol[[a, b, x]] ≈ [1, 2, cbrt(3)] atol = 1.0e-8
    @test sol.prob isa SteadyStateProblem
    @test sol.prob.f.sys === prob.f.sys
    @test ModelingToolkit.is_time_dependent(sol.prob.f.sys)
    @test length(sol.u) == length(prob.u0)
    @test sol.u ≈ sol[unknowns(sys)] atol = 1.0e-8
    @test sol.original.prob isa SCCNonlinearProblem
    @test sol.original.original isa Tuple{SciMLBase.LinearSolution, NonlinearSolution}
end

# `solve!(init(prob, alg))` goes through the same steady-state finalization as
# `solve(prob, alg)`: termination-condition retcodes, best-state selection,
# `save_idxs`, and the sequential SCC solve of a stored lowering.
@testset "init/solve! on DynamicSS/SICNM matches solve" begin
    function test_matches_solve(prob, alg; kwargs...)
        sol = solve!(init(prob, alg; kwargs...))
        ref = solve(prob, alg; kwargs...)
        @test sol isa NonlinearSolution
        @test sol.retcode == ref.retcode
        @test sol.u ≈ ref.u
        @test sol.resid ≈ ref.resid
        return sol
    end

    @testset "plain SteadyStateProblem, alg=$(nameof(typeof(alg)))" for alg in (
            DynamicSS(Tsit5()), SICNM(Rodas5P()),
        )
        prob = SteadyStateProblem((u, p, t) -> [1, 2] .- u, [0.0, 0.0])
        sol = test_matches_solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
        @test successful_retcode(sol)
        @test sol.u ≈ [1.0, 2.0] atol = 1.0e-6

        sol = test_matches_solve(
            prob, alg; save_idxs = [2], abstol = 1.0e-10, reltol = 1.0e-10
        )
        @test sol.u ≈ [2.0] atol = 1.0e-6

        cache = init(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
        step!(cache)
        @test cache.integrator.t > 0
        @test successful_retcode(solve!(cache))
    end

    @testset "finite-time nonconvergence, alg=$(nameof(typeof(alg)))" for alg in (
            DynamicSS(Tsit5(); tspan = 1.0e-3), SICNM(Rodas5P(); tspan = 1.0e-3),
        )
        prob = SteadyStateProblem((u, p, t) -> [1, 2] .- u, [0.0, 0.0])
        sol = test_matches_solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
        @test !successful_retcode(sol)
    end

    @testset "protective termination" begin
        # `u' = u` grows past the protective threshold.
        prob = SteadyStateProblem((u, p, t) -> u, [1.0])
        tc = AbsNormSafeTerminationMode(u -> maximum(abs, u); protective_threshold = 1.01)
        sol = test_matches_solve(
            prob, DynamicSS(Tsit5()); abstol = 1.0e-10, reltol = 1.0e-10,
            termination_condition = tc
        )
        @test sol.retcode == ReturnCode.Unstable
    end

    @testset "manually-built SCC lowering, alg=$(nameof(typeof(alg)))" for (alg, shortalg) in (
            (DynamicSS(Tsit5()), DynamicSS(Tsit5(); tspan = 1.0e-3)),
            (SICNM(Rodas5P()), SICNM(Rodas5P(); tspan = 1.0e-3)),
        )
        sccprob = dynamicss_scc_problem(false, false)
        prob = SteadyStateProblem(
            (u, p, t) -> 1 .- u, [0.0, 0.0]; lowered_problem = sccprob
        )
        sol = test_matches_solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
        @test successful_retcode(sol)
        @test sol.u ≈ [1, 2, 1, 2] atol = 1.0e-8

        sol = test_matches_solve(
            prob, alg; save_idxs = [2, 4], abstol = 1.0e-10, reltol = 1.0e-10
        )
        @test sol.u ≈ [2, 2] atol = 1.0e-8

        # The block cannot reach steady state within the short time span.
        failing = SCCNonlinearProblem(
            (NonlinearProblem((u, p) -> 1 .- u, [0.0]),), (Returns(nothing),)
        )
        prob = SteadyStateProblem(
            (u, p, t) -> 1 .- u, [0.0]; lowered_problem = failing
        )
        sol = test_matches_solve(prob, shortalg; abstol = 1.0e-10, reltol = 1.0e-10)
        @test !successful_retcode(sol)
    end

    @testset "ModelingToolkit SCC decomposition, alg=$(nameof(typeof(alg)))" for alg in (
            DynamicSS(Tsit5()), SICNM(Rodas5P()),
        )
        @variables a(t) b(t) x(t) [irreducible = true]
        @named model = System(
            [D(a) ~ 5 - 3a - b, D(b) ~ 5 - a - 2b, D(x) ~ a + b - x^3], t
        )
        sys = mtkcompile(model)
        prob = SteadyStateProblem(sys, [a => 0.8, b => 1.8, x => 0.8])

        sol = test_matches_solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
        @test successful_retcode(sol)
        @test sol[[a, b, x]] ≈ [1, 2, cbrt(3)] atol = 1.0e-8

        test_matches_solve(
            prob, alg; save_idxs = [1], abstol = 1.0e-10, reltol = 1.0e-10
        )
    end
end

@testset "Lowered SteadyStateProblem solutions stay in original problem coordinates" begin
    # ModelingToolkit < 11.45.2 errors while building SCC lowerings for
    # empty schedules, zero-unknown systems, and array-variable operating points.
    supports_edge_lowerings = pkgversion(ModelingToolkit) >= v"11.45.2"
    if supports_edge_lowerings
        @testset "Empty SCC schedule (chain)" begin
            @parameters a = 1.0 b = 2.0
            @variables x(t) = 1.0 y(t) = 1.0 z(t) = 1.0 w(t)
            eqs = [D(x) ~ a - x, D(y) ~ x - b * y, D(z) ~ y - z, w ~ x + y + z]
            sys = mtkcompile(System(eqs, t; name = :chain))
            op = [x => 0.1, y => 0.2, z => 0.3]
            prob = SteadyStateProblem(sys, op)
            sol_wo = solve(remake(prob; lowered_problem = nothing), NewtonRaphson())

            @testset "alg=$(alg === nothing ? :default : nameof(typeof(alg)))" for alg in (
                    nothing,
                    NewtonRaphson(),
                    SSRootfind(NewtonRaphson()),
                    DynamicSS(Tsit5()),
                    SICNM(Rodas5P()),
                )
                sol = alg === nothing ?
                    solve(prob; abstol = 1.0e-10, reltol = 1.0e-10) :
                    solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
                @test successful_retcode(sol)
                @test sol.prob isa SteadyStateProblem
                @test sol.prob.f.sys === prob.f.sys
                @test ModelingToolkit.is_time_dependent(sol.prob.f.sys)
                @test ModelingToolkit.is_time_dependent(
                    SymbolicIndexingInterface.symbolic_container(sol)
                )
                @test isequal(unknowns(sol.prob.f.sys), unknowns(sys))
                @test length(sol.u) == length(prob.u0)
                @test sol.u ≈ sol_wo.u atol = 1.0e-7
                @test length(sol.resid) == length(prob.u0)
                @test maximum(abs, sol.resid) < 1.0e-7
                @test sol[x] ≈ 1.0 atol = 1.0e-7
                @test sol[y] ≈ 0.5 atol = 1.0e-7
                @test sol[z] ≈ 0.5 atol = 1.0e-7
                @test sol[w] ≈ 2.0 atol = 1.0e-7
                rebuilt = SteadyStateProblem(sol.prob.f.sys, op)
                @test rebuilt isa SteadyStateProblem
            end
        end
    end

    @testset "Reordered single-block lowering (Lotka-Volterra)" begin
        @parameters α = 1.5 β = 1.0 γ = 3.0 δ = 1.0
        @variables u(t) = 1.0 v(t) = 1.0
        lv = mtkcompile(
            System([D(u) ~ α * u - β * u * v, D(v) ~ -γ * v + δ * u * v], t; name = :lv)
        )
        lvprob = SteadyStateProblem(lv, [u => 2.9, v => 1.6])
        lvsol_wo = solve(remake(lvprob; lowered_problem = nothing), NewtonRaphson())

        @testset "alg=$(alg === nothing ? :default : nameof(typeof(alg)))" for alg in (
                nothing, NewtonRaphson(), SSRootfind(NewtonRaphson()),
            )
            lvsol = alg === nothing ? solve(lvprob) : solve(lvprob, alg)
            @test successful_retcode(lvsol)
            @test lvsol.prob isa SteadyStateProblem
            @test lvsol.prob.f.sys === lvprob.f.sys
            @test ModelingToolkit.is_time_dependent(lvsol.prob.f.sys)
            @test isequal(unknowns(lvsol.prob.f.sys), unknowns(lv))
            @test lvsol.u ≈ lvsol_wo.u atol = 1.0e-9
            @test maximum(abs, lvsol.resid) < 1.0e-9
            @test lvsol[u] ≈ 3.0 atol = 1.0e-9
            @test lvsol[v] ≈ 1.5 atol = 1.0e-9
        end
    end

    @testset "Multi-block SCC lowering with eliminated state and save_idxs" begin
        @variables a(t) b(t) x(t) [irreducible = true]
        @named model = System(
            [D(a) ~ 5 - 3a - b, D(b) ~ 5 - a - 2b, D(x) ~ a + b - x^3], t
        )
        sys = mtkcompile(model)
        prob = SteadyStateProblem(sys, [a => 0.8, b => 1.8, x => 0.8])
        ref = solve(
            remake(prob; lowered_problem = nothing), NewtonRaphson();
            abstol = 1.0e-12, reltol = 1.0e-12
        )

        for sol in (
                solve(prob),
                solve(prob, NewtonRaphson(); abstol = 1.0e-12, reltol = 1.0e-12),
            )
            @test successful_retcode(sol)
            @test sol.prob isa SteadyStateProblem
            @test sol.prob.f.sys === prob.f.sys
            @test sol.u ≈ ref.u atol = 1.0e-9
            @test maximum(abs, sol.resid) < 1.0e-9
            @test sol[[a, b, x]] ≈ [1.0, 2.0, cbrt(3)] atol = 1.0e-9
        end

        for alg in (DynamicSS(Tsit5()), SICNM(Rodas5P()))
            sol_idx = solve(
                prob, alg; save_idxs = [1], abstol = 1.0e-10, reltol = 1.0e-10
            )
            @test successful_retcode(sol_idx)
            @test sol_idx.prob isa SteadyStateProblem
            @test sol_idx.prob.f.sys === prob.f.sys
            @test sol_idx.u ≈ ref.u[1:1] atol = 1.0e-8
            @test length(sol_idx.resid) == 1
            @test abs(only(sol_idx.resid)) < 1.0e-8
        end
    end

    if supports_edge_lowerings
        @testset "Array variables" begin
            @variables v(t)[1:3]
            eqs = [D(v[1]) ~ 1.0 - v[1], D(v[2]) ~ v[1] - 2.0 * v[2], D(v[3]) ~ v[2] - v[3]]
            sys = mtkcompile(System(eqs, t; name = :arr))
            prob = SteadyStateProblem(sys, [v => [0.1, 0.2, 0.3]])
            sol_wo = solve(remake(prob; lowered_problem = nothing), NewtonRaphson())

            for sol in (solve(prob), solve(prob, NewtonRaphson()))
                @test successful_retcode(sol)
                @test sol.prob isa SteadyStateProblem
                @test sol.prob.f.sys === prob.f.sys
                @test sol.u isa Vector{Float64}
                @test sol.u ≈ sol_wo.u atol = 1.0e-9
                @test maximum(abs, sol.resid) < 1.0e-9
                @test sol[v] ≈ [1.0, 0.5, 0.5] atol = 1.0e-9
            end
        end

        @testset "Zero-unknown symbolic system" begin
            @parameters c = 2.0
            @variables x(t) y(t)
            sys = mtkcompile(System([0 ~ x - c, y ~ 2x], t; name = :zero_unk))
            prob = SteadyStateProblem(sys, [c => 3.0])

            for sol in (solve(prob), solve(prob, NewtonRaphson()), solve(prob, SSRootfind()))
                @test successful_retcode(sol)
                @test sol.prob isa SteadyStateProblem
                @test ModelingToolkit.is_time_dependent(sol.prob.f.sys)
                @test isempty(sol.u)
                @test sol[x] ≈ 3.0
                @test sol[y] ≈ 6.0
            end
        end

        @testset "Operating-point override via solve kwargs" begin
            @parameters a = 1.0 b = 2.0
            @variables x(t) = 1.0 y(t) = 1.0 z(t) = 1.0
            sys = mtkcompile(
                System([D(x) ~ a - x, D(y) ~ x - b * y, D(z) ~ y - z], t; name = :chain_kw)
            )
            prob = SteadyStateProblem(sys, [x => 0.1, y => 0.2, z => 0.3])
            prob_remade = remake(prob; p = [a => 4.0, b => 2.0])

            sol = solve(prob, NewtonRaphson(); p = prob_remade.p)
            @test successful_retcode(sol)
            @test sol.prob isa SteadyStateProblem
            @test sol[x] ≈ 4.0 atol = 1.0e-9
            @test sol[y] ≈ 2.0 atol = 1.0e-9
            @test sol[z] ≈ 2.0 atol = 1.0e-9
            @test maximum(abs, sol.resid) < 1.0e-9
        end
    end

    @testset "$(typeof(u0)) state" for (u0, syms) in (
            (0.0, [:x]), (SVector(0.0, 0.0), [:x, :y]), (SVector(0, 0), [:x, :y]),
            (SMatrix{2, 2}(zeros(4)), [:x, :y, :z, :w]), (MVector(0.0, 0.0), [:x, :y]),
        )
        target = u0 isa Number ? 3.0 : oftype(float(u0), eachindex(u0))
        lowered = NonlinearProblem(
            NonlinearFunction((u, p) -> target - u; sys = SymbolCache(syms)), u0
        )
        prob = SteadyStateProblem(
            ODEFunction((u, p, t) -> target - u; sys = SymbolCache(syms, nothing, :t)), u0;
            lowered_problem = lowered
        )

        for alg in (NewtonRaphson(), SSRootfind())
            sol = solve(prob, alg)
            @test successful_retcode(sol)
            @test typeof(sol.u) === typeof(target)
            @test sol.u ≈ target
            @test typeof(sol.resid) === typeof(target)
            @test sol[:x] ≈ first(target)
        end
    end

    @testset "Failed solve preserves original problem coordinates" begin
        @parameters α = 1.5 β = 1.0 γ = 3.0 δ = 1.0
        @variables u(t) = 1.0 v(t) = 1.0
        lv = mtkcompile(
            System([D(u) ~ α * u - β * u * v, D(v) ~ -γ * v + δ * u * v], t; name = :lv_fail)
        )
        lvprob = SteadyStateProblem(lv, [u => 2.9, v => 1.6])

        sol = solve(lvprob, NewtonRaphson(); maxiters = 0)
        @test !successful_retcode(sol)
        @test sol.prob isa SteadyStateProblem
        @test length(sol.u) == length(lvprob.u0)
        @test length(sol.resid) == length(lvprob.u0)
    end
end
