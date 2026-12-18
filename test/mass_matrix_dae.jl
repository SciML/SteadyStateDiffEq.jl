using SteadyStateDiffEq, OrdinaryDiffEq, NonlinearSolve, SciMLBase, LinearAlgebra, Test
using NonlinearSolve.NonlinearSolveBase: AbsNormTerminationMode, NormTerminationMode
using SymbolicIndexingInterface: SymbolCache

function dae_rhs!(du, u, p, t)
    k, c = p
    du[1] = c - u[1]
    du[2] = k * (u[2]^3 + u[2] - u[1])
    return nothing
end

dae_rhs(u, p, t) = [p[2] - u[1], p[1] * (u[2]^3 + u[2] - u[1])]

function make_dae_problem(iip, p; mass_matrix = Diagonal([1.0, 0.0]), sys = nothing)
    y0 = cbrt((1 + sqrt(31 / 27)) / 2) + cbrt((1 - sqrt(31 / 27)) / 2)
    u0 = [1.0, y0]
    fn = if sys === nothing
        iip ? ODEFunction(dae_rhs!; mass_matrix) : ODEFunction(dae_rhs; mass_matrix)
    else
        iip ? ODEFunction(dae_rhs!; mass_matrix, sys) : ODEFunction(dae_rhs; mass_matrix, sys)
    end
    return SteadyStateProblem(fn, u0, p)
end

function eval_resid(prob, u, p = prob.p)
    if SciMLBase.isinplace(prob)
        du = similar(u)
        prob.f(du, u, p, 0.0)
        return du
    end
    return prob.f(u, p, 0.0)
end

@testset "DynamicSS mass-matrix DAE termination and residuals" begin
    @testset "Issue #182 DAE (iip=$iip)" for iip in (true, false)
        prob = make_dae_problem(iip, [1.0e5, 2.0])

        @testset "FBDF failure modes report residual without CheckInit throw" begin
            for odesolve_kwargs in (
                    (;),
                    (; initializealg = SciMLBase.NoInit()),
                    (; abstol = 0.1, reltol = 0.1),
                )
                sol = solve(
                    prob, DynamicSS(FBDF());
                    abstol = 1.0e-8, reltol = 1.0e-8, odesolve_kwargs
                )
                r = eval_resid(prob, sol.u)
                @test sol.resid ≈ r atol = 1.0e-12
                if iip
                    @test !SciMLBase.successful_retcode(sol.retcode)
                else
                    @test !SciMLBase.successful_retcode(sol.retcode) ||
                        norm(r, Inf) <= 2.0e-8
                end
                if iip && odesolve_kwargs == (; initializealg = SciMLBase.NoInit())
                    @test norm(sol.resid, Inf) > 1.0e-6
                end
            end
        end

        @testset "Accurate DAE solves succeed with true residual" begin
            for (alg, odesolve_kwargs) in (
                    (Rodas5P(), (;)),
                    (FBDF(), (; abstol = 1.0e-13, reltol = 1.0e-13, initializealg = SciMLBase.NoInit())),
                )
                sol = solve(
                    prob, DynamicSS(alg);
                    abstol = 1.0e-8, reltol = 1.0e-8, odesolve_kwargs
                )
                r = eval_resid(prob, sol.u)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ [2.0, 1.0] atol = 1.0e-7
                @test sol.resid ≈ r atol = 1.0e-12
                @test norm(sol.resid, Inf) <= 2.0e-8
            end
        end
    end

    @testset "Legitimate relative termination avoids CheckInitFailureError" begin
        prob = make_dae_problem(true, [1.0, 2.0])

        sol_norm = solve(
            prob, DynamicSS(FBDF());
            abstol = 1.0e-8, reltol = 1.0e-8,
            termination_condition = NormTerminationMode(SteadyStateDiffEq.infnorm)
        )
        @test sol_norm.retcode == ReturnCode.Success
        @test sol_norm.resid ≈ eval_resid(prob, sol_norm.u) atol = 1.0e-12
        @test 1.0e-8 < norm(sol_norm.resid, Inf) <= 2.0e-8

        sol_abs = solve(
            prob, DynamicSS(FBDF());
            abstol = 1.0e-8, reltol = 1.0e-8,
            termination_condition = AbsNormTerminationMode(SteadyStateDiffEq.infnorm)
        )
        @test sol_abs.retcode == ReturnCode.Success
        @test sol_abs.resid ≈ eval_resid(prob, sol_abs.u) atol = 1.0e-12
        @test norm(sol_abs.resid, Inf) <= 1.0e-8
    end

    @testset "Non-diagonal singular mass matrix" begin
        M = [1.0 0.0; 1.0 0.0]
        function coupled_dae!(du, u, p, t)
            k, c = p
            du[1] = c - u[1]
            du[2] = c - u[1] + k * (u[2]^3 + u[2] - u[1])
            return nothing
        end
        y0 = cbrt((1 + sqrt(31 / 27)) / 2) + cbrt((1 - sqrt(31 / 27)) / 2)

        prob_ok = SteadyStateProblem(
            ODEFunction(coupled_dae!; mass_matrix = M), [1.0, y0], [1.0e5, 2.0]
        )
        sol_rodas = solve(prob_ok, DynamicSS(Rodas5P()); abstol = 1.0e-8, reltol = 1.0e-8)
        @test sol_rodas.retcode == ReturnCode.Success
        @test sol_rodas.u ≈ [2.0, 1.0] atol = 1.0e-7
        @test sol_rodas.resid ≈ eval_resid(prob_ok, sol_rodas.u) atol = 1.0e-12

        sol_fbdf = solve(prob_ok, DynamicSS(FBDF()); abstol = 1.0e-8, reltol = 1.0e-8)
        r_fbdf = eval_resid(prob_ok, sol_fbdf.u)
        @test !SciMLBase.successful_retcode(sol_fbdf.retcode) || norm(r_fbdf, Inf) <= 2.0e-8
        @test sol_fbdf.resid ≈ r_fbdf atol = 1.0e-12
    end

    @testset "Nonsingular non-identity mass matrix" begin
        M = Diagonal([1.0e4, 1.0])
        f_nonsing = (u, p, t) -> [2.0 - u[1], 1.0 - u[2]]
        prob = SteadyStateProblem(ODEFunction(f_nonsing; mass_matrix = M), [0.0, 0.0])
        sol = solve(prob, DynamicSS(Rodas5P()); abstol = 1.0e-8, reltol = 1.0e-8)
        r = eval_resid(prob, sol.u)
        @test sol.retcode == ReturnCode.Success
        @test sol.resid ≈ r atol = 1.0e-12
        @test norm(r, Inf) <= 2.0e-8
    end

    @testset "Unreachable residual tolerance fails before time overflows ($T)" for T in
        (Float32, Float64)

        # `u^2 - 2` is nonzero for every floating point `u`.
        fn = ODEFunction(
            (u, p, t) -> [1 - u[1], u[2]^2 - 2]; mass_matrix = Diagonal(T[1, 0])
        )
        prob = SteadyStateProblem(fn, T[0, sqrt(T(2))])
        sol = solve(
            prob, DynamicSS(Rodas5P()); abstol = T(1.0e-20),
            termination_condition = AbsNormTerminationMode(SteadyStateDiffEq.infnorm),
            odesolve_kwargs = (; abstol = T(1.0e-4), reltol = T(1.0e-4))
        )
        @test sol.retcode == ReturnCode.Failure
        @test sqrt(floatmax(T)) < sol.original.t[end] < floatmax(T)^0.75
        @test sol.resid ≈ eval_resid(prob, sol.u)
    end

    @testset "Convergence takes precedence over the time horizon" begin
        fn = ODEFunction((u, p, t) -> 1 .- u; mass_matrix = Diagonal([2.0, 1.0]))
        sol = solve(
            SteadyStateProblem(fn, [0.0, 0.0]),
            DynamicSS(Rodas5P(); tspan = (1.0e160, Inf));
            odesolve_kwargs = (; dt = 1.0e150)
        )
        @test sol.retcode == ReturnCode.Success
        @test sol.original.t[end] > sqrt(floatmax(Float64))
    end

    @testset "Cache interface, parameter mutation, reinit!, and save_idxs" begin
        sys = SymbolCache([:x, :y], [:k, :c])
        prob = make_dae_problem(true, [1.0e5, 2.0]; sys)

        cache = init(prob, DynamicSS(Rodas5P()); abstol = 1.0e-8, reltol = 1.0e-8)
        cache.ps[:c] = 10.0
        sol1 = solve!(cache)
        r1 = eval_resid(prob, sol1.u, [1.0e5, 10.0])
        @test sol1.retcode == ReturnCode.Success
        @test sol1.u ≈ [10.0, 2.0] atol = 1.0e-7
        @test sol1.resid ≈ r1 atol = 1.0e-12

        SciMLBase.reinit!(cache, [0.0, 0.0]; p = [1.0e5, 2.0])
        sol2 = solve!(cache)
        r2 = eval_resid(prob, sol2.u, [1.0e5, 2.0])
        @test sol2.retcode == ReturnCode.Success
        @test sol2.u ≈ [2.0, 1.0] atol = 1.0e-7
        @test sol2.resid ≈ r2 atol = 1.0e-12

        sol_slice = solve(
            make_dae_problem(true, [1.0e5, 2.0]), DynamicSS(Rodas5P());
            abstol = 1.0e-8, reltol = 1.0e-8, save_idxs = 2
        )
        @test sol_slice.retcode == ReturnCode.Success
        @test sol_slice.u ≈ 1.0 atol = 1.0e-7
        @test abs(sol_slice.resid) <= 2.0e-8
    end
end
