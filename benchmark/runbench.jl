# =============================================================================
#  runbench.jl: TensND's benchmark suite.
#
#    julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
#    JULIA_NUM_THREADS=1 julia --project=benchmark benchmark/runbench.jl --record
#    JULIA_NUM_THREADS=1 julia --project=benchmark benchmark/runbench.jl --quick --filter=operators
#    julia --project=benchmark benchmark/runbench.jl --verify-only
#
#  See README.md for the levels, the history and the options (cli.jl).
# =============================================================================

using TensND
using LinearAlgebra
using StaticArrays
import ForwardDiff

include("harness.jl")
include("cli.jl")
include("fixtures.jl")
include("cases_algebra.jl")
include("cases_bases.jl")
include("cases_operators.jl")
include("cases_classes.jl")
include("cases_fields.jl")

exit(bench_main(ARGS; package = TensND, root = @__DIR__, tracked = ["ForwardDiff", "StaticArrays", "Tensors", "Rotations"]))
