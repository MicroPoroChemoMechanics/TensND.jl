# =============================================================================
#  ttfx.jl: the cost of starting, in fresh Julia processes.
#
#  Loading the package, then the first call of each common path: what a user
#  waits for in a new script. Each measure is the median of `--runs` fresh
#  processes; `--out` writes them as JSON.
#
#    julia --project=benchmark benchmark/ttfx.jl --runs=3 --out=ttfx.json
# =============================================================================

using JSON
using Statistics: median

# What one fresh process measures. Each path builds its inputs inside the timed
# call, as a new script does.
const CHILD = raw"""
t₀ = time()
using TensND, LinearAlgebra
const LOAD = time() - t₀
first_call(f) = (t = time(); f(); time() - t)
field(x) = x[3]^2 * sin(x[1]) + cos(x[2])
paths = [
    "iso.inverse" => () -> inv(TensISO{3}(60.0, 24.0)),
    "ti.dcontract" => () -> (t = TensTI{4}(20.0, 30.0, 4.0, 5.0, 8.0, (0.0, 0.0, 1.0)); t ⊡ inv(t)),
    "generic.inverse" => () -> inv(from_mandel(Matrix(100.0I, 6, 6) + ones(6, 6), CanonicalBasis{3, Float64}())),
    "rotated.express" => () -> express(Tens([3.0 0.5 0.3; 0.5 2.0 0.2; 0.3 0.2 1.5]), RotatedBasis(0.7, 0.4, 0.2)),
    "project.ti" => () -> project(from_mandel(Matrix(100.0I, 6, 6) + ones(6, 6), CanonicalBasis{3, Float64}()), :TI, [0.0, 0.0, 1.0]),
    "spherical.laplacian" => () -> laplacian(field, coorsys_spherical(PointwiseGeometry))([1.0, 0.8, 2.0]),
]
println("load\t", LOAD)
for (name, f) in paths
    println(name, "\t", first_call(f))
end
"""

function parse_args(argv)
    o = Dict{String, Any}("runs" => 3, "out" => "")
    for a in argv
        k, v = split(a[3:end], '='; limit = 2)
        o[k] = k == "runs" ? parse(Int, v) : String(v)
    end
    return o
end

function one_process()
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $CHILD`
    return Dict(String(k) => parse(Float64, v) for (k, v) in split.(readlines(cmd), '\t'))
end

function main(argv)
    o = parse_args(argv)
    runs = [one_process() for _ in 1:o["runs"]]
    medians = Dict(k => median(r[k] for r in runs) for k in keys(first(runs)))
    for k in sort!(collect(keys(medians)); by = k -> (k != "load", k))
        println(rpad(k, 26), round(medians[k]; digits = 3), " s")
    end
    isempty(o["out"]) || write(o["out"], JSON.json(Dict("runs" => o["runs"], "seconds" => medians)))
    return 0
end

exit(main(ARGS))
