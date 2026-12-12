module SteadyStateDiffEq

using ConcreteStructs: @concrete
import DiffEqBase
using NonlinearSolveBase: NonlinearSolveBase, termination_condition_result
using DiffEqCallbacks: TerminateSteadyState
using ForwardDiff: ForwardDiff
using LinearAlgebra: Diagonal, norm
using LinearSolve: LinearSolve
using SciMLPublic: @public
using SciMLBase: SciMLBase, CallbackSet, LinearProblem, NonlinearProblem, ODEProblem,
    NonlinearSolution, ReturnCode, SCCNonlinearProblem, SCCSteadyStateProblem,
    SteadyStateProblem, SteadyStateSolution, get_du, init,
    isinplace, remake, solve, solve!, step!, successful_retcode
using SymbolicIndexingInterface:
    NotSymbolic, SymbolicIndexingInterface, finalize_parameters_hook!,
    parameter_values, set_parameter!, set_state!,
    state_values, symbolic_type, variable_index, variable_symbols

const infnorm = Base.Fix2(norm, Inf)

include("algorithms.jl")
include("solve.jl")
include("precompilation.jl")

export SSRootfind, DynamicSS, SICNM
export NonlinearProblem, NonlinearSolution, ReturnCode, SCCSteadyStateProblem,
    SteadyStateProblem, SteadyStateSolution, remake, solve, successful_retcode
@public SteadyStateDiffEqAlgorithm

end
