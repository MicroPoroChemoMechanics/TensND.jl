# =============================================================================
#  harness.jl: the measurement of one benchmark case, the registry of cases,
#  the report of a run and its comparison with a reference.
#
#  A suite `include`s this file, registers its cases with `bcase` and calls
#  `bench_main` (cli.jl). TensND's suite is runbench.jl, next to this file; a
#  package built on TensND loads the same two files from
#  `joinpath(pkgdir(TensND), "benchmark")` and registers its own cases, so that
#  there is one harness.
#
#  Three channels per case, each answering a question the others cannot:
#
#    time   BenchmarkTools, minimum and median, `evals` tuned automatically, so
#           that a 10 ns kernel is measured against a window far above the
#           resolution of the clock.
#    alloc  a plain loop of `@allocated` on the thunk as written, without `$`,
#           after warm-up and in the same process, minimum and maximum. An
#           interpolated closure is hoisted out of the measured region, which
#           is what hides a boxed capture; a maximum above the minimum is the
#           sign of a type instability.
#    work   counters a package may provide (`WORK[]`), read around a separate
#           call: fewer quadrature nodes is a change of behavior, not a gain.
#
#  The checksum of a case is taken on the result of the call that is measured,
#  so that the identity of the results is checked on the real path.
# =============================================================================

using BenchmarkTools
using JSON
using SHA
using Printf
using Statistics
using Dates
using Random
using LinearAlgebra
import Pkg
using TensND

# ── Cases ────────────────────────────────────────────────────────────────────

"""
    BCase

One benchmark case: `setup()` builds the inputs once, outside the measure;
`body(ctx)` is the measured call; `checksum(result)` flattens the result to the
`Vector{Float64}` that identifies it. A `control` case is one no planned change
can touch: the controls calibrate the noise of a run. `skip_if()` skips the
case (an extension that is not loaded).
"""
struct BCase{S, B, C, K}
    id::String
    group::Symbol
    tags::Vector{Symbol}
    setup::S
    body::B
    checksum::C
    control::Bool
    skip_if::K
end

# Cases differ in the types of their functions: the registry holds them
# abstractly, and `run_case` is the function barrier behind which each is
# compiled for its own.
const REGISTRY = BCase[]

function bcase(
        id::AbstractString; group::Symbol, setup, body, tags = Symbol[],
        checksum = default_checksum, control::Bool = false, skip_if = () -> false
    )
    any(c -> c.id == id, REGISTRY) && throw(ArgumentError("duplicate benchmark id: $id"))
    push!(REGISTRY, BCase(String(id), group, collect(Symbol, tags), setup, body, checksum, control, skip_if))
    return nothing
end

# A case is selected by a pattern when the pattern is its group, one of its
# tags or a part of its identifier; by a list of patterns when one of them
# selects it; by an empty list always.
_selected(c::BCase, pattern::AbstractString) =
    String(c.group) == pattern || Symbol(pattern) in c.tags || occursin(pattern, c.id)
_selected(c::BCase, patterns) = isempty(patterns) || any(p -> _selected(c, p), patterns)

# ── Checksums ────────────────────────────────────────────────────────────────

"""
    default_checksum(x) -> Vector{Float64}

The result of a case as a vector of `Float64`, in a fixed order: a tensor by
its canonical components, a complex number by its real and imaginary parts, a
tuple or a named tuple in the order of its entries.
"""
default_checksum(x) = _flatten!(Float64[], x)

_flatten!(out, x::Real) = push!(out, Float64(x))
_flatten!(out, x::Complex) = push!(out, Float64(real(x)), Float64(imag(x)))
_flatten!(out, x::TensND.AbstractTens) = _flatten!(out, TensND.canonical_components(x))
_flatten!(out, x::TensND.AbstractBasis) = _flatten!(out, TensND.basis_vectors(x, :cov))
_flatten!(out, x::TensND.SolidHarmonicTable) = _flatten!(out, x.values)
_flatten!(out, x::NamedTuple) = _flatten!(out, values(x))
_flatten!(out, x) = (foreach(v -> _flatten!(out, v), x); out)

# `%.17g` gives a `Float64` back exactly, so the hash of the rendering is equal
# for two results if and only if they are equal bit for bit.
checksum_sha(v::AbstractVector{Float64}) = bytes2hex(sha256(join((@sprintf("%.17g", x) for x in v), ",")))

const _WITNESSES = 8

# What a report keeps of a checksum: its hash, which decides the identity, and
# a few numbers a reader can look at and the tolerance gate can compare. The
# whole vector is not kept: a viscoelastic case holds 360,000 values.
function checksum_record(v::AbstractVector{Float64})
    return (
        n = length(v), sha256 = checksum_sha(v), sum = sum(v),
        maxabs = maximum(abs, v; init = 0.0), head = v[1:min(end, _WITNESSES)],
    )
end

# ── Work counters ────────────────────────────────────────────────────────────

"""
    WorkChannel(; reset, counting, read, off)

The work counters of a package: `reset()` zeroes them, `counting(f)` runs `f`
with them on, `read()` returns them as a named tuple, `off()` tells that they
are off, which the timed run asserts. A suite that has counters sets `WORK[]`.
"""
Base.@kwdef struct WorkChannel{R, C, D, O}
    reset::R = () -> nothing
    counting::C = f -> f()
    read::D = () -> (;)
    off::O = () -> true
end

# Read four times per case, outside every measured region.
const WORK = Ref{WorkChannel}(WorkChannel())

# ── The measure of one case ──────────────────────────────────────────────────

"""
    run_case(c; warmups, samples, seconds, time_samples) -> NamedTuple

The five steps of a case, in this order and in this process: the result and its
checksum, the work counters, the warm-up, the allocations, the time. The
counters are on in the second step only.
"""
function run_case(c::BCase; warmups::Int = 3, samples::Int = 7, seconds::Float64 = 1.0, time_samples::Int = 10_000)
    work = WORK[]
    ctx = c.setup()

    chk = c.checksum(c.body(ctx))

    work.reset()
    work.counting(() -> c.body(ctx))
    counters = work.read()

    for _ in 1:warmups
        c.body(ctx)
    end
    GC.gc(true)

    allocs = [(@allocated c.body(ctx)) for _ in 1:samples]
    GC.gc(true)

    work.off() || error("the work counters are on during the timed run of $(c.id)")
    body = c.body
    # As many samples as the budget allows: with a handful, one collection of
    # the garbage lands in each of them and the minimum measures it.
    #
    # Each sample starts after a young collection. A case that allocates is
    # otherwise timed in the allocation regime of its process: when the
    # collector runs rarely (a large heap target, or little allocated so far),
    # each call writes to pages it has not touched yet, and a case of one
    # microsecond that allocates one kibibyte was measured at 0.9 µs or at 1.2
    # to 1.4 µs on the same sources, in the same process. After a collection
    # the freed pages are reused, whatever the heap target.
    b = @benchmark $body($ctx) samples = time_samples seconds = seconds setup = (GC.gc(false))

    return (
        group = String(c.group), tags = String.(c.tags), control = c.control,
        time_ns_min = minimum(b).time, time_ns_median = median(b).time,
        bm_evals = b.params.evals, bm_samples = length(b.times),
        alloc_bytes_min = minimum(allocs), alloc_bytes_max = maximum(allocs),
        counters = counters, checksum = checksum_record(chk),
    )
end

"""
    run_suite(cases; kw...) -> Dict{String, Any}

Run `cases` and return their records by identifier, in the form a report read
back from disk has, so that a run and a stored report are compared by one code.
"""
function run_suite(cases; shuffle::Bool = false, kw...)
    cases = shuffle ? Random.shuffle(cases) : cases
    results = Dict{String, Any}()
    for (i, c) in enumerate(cases)
        if c.skip_if()
            println(rpad("[$i/$(length(cases))] $(c.id)", 58), "  skipped")
            continue
        end
        print(rpad("[$i/$(length(cases))] $(c.id)", 58))
        flush(stdout)
        r = run_case(c; kw...)
        @printf(" %10s  %10s\n", fmt_time(r.time_ns_min), fmt_bytes(r.alloc_bytes_min))
        results[c.id] = r
    end
    return JSON.parse(JSON.json(results))
end

"""
    prime_suite()

Run every case of the registry once, whatever the selection, before anything is
timed. The cost of a dynamic dispatch depends on what the process has compiled
so far: timed in the middle of the compilation of the suite, a case would not
have the same time alone, in a group, or in the second pass of a full run.
"""
function prime_suite()
    work = WORK[]
    t₀ = time()
    for c in REGISTRY
        c.skip_if() && continue
        ctx = c.setup()
        c.checksum(c.body(ctx))
        work.counting(() -> c.body(ctx))
    end
    work.reset()
    @printf("every case run once in %.0f s\n", time() - t₀)
    return nothing
end

"""
    verify_suite(cases) -> Dict{String, Any}

The checksums alone, one call per case and no timing.
"""
function verify_suite(cases)
    results = Dict{String, Any}()
    for c in cases
        c.skip_if() && continue
        results[c.id] = (checksum = checksum_record(c.checksum(c.body(c.setup()))),)
    end
    return JSON.parse(JSON.json(results))
end

# ── Where a run was made ─────────────────────────────────────────────────────

_slug(s) = strip(replace(lowercase(s), r"[^a-z0-9]+" => "-"), '-')

_kernel_release() = isfile("/proc/sys/kernel/osrelease") ? strip(read("/proc/sys/kernel/osrelease", String)) : ""

function _os_release()
    isfile("/etc/os-release") || return string(Sys.KERNEL)
    line = findfirst(startswith("PRETTY_NAME="), readlines("/etc/os-release"))
    return line === nothing ? string(Sys.KERNEL) : strip(split(readlines("/etc/os-release")[line], '=')[2], '"')
end

"""
    machine_sheet() -> NamedTuple

The machine and the Julia session of a run. `id` names the processor; two runs
are comparable in time when they have the same `comparable` entry: processor,
Julia version, threads, optimization level, bounds checking, BLAS library and
its threads. The kernel and the memory are recorded and do not enter it.
"""
function machine_sheet()
    cpu = strip(first(Sys.cpu_info()).model)
    blas = join((basename(l.libname) for l in BLAS.get_config().loaded_libs), "+")
    id = "$(_slug(cpu))_$(Sys.CPU_THREADS)c"
    session = (
        julia = string(VERSION), threads = Threads.nthreads(),
        opt_level = Int(Base.JLOptions().opt_level), check_bounds = Int(Base.JLOptions().check_bounds),
        blas = blas, blas_threads = BLAS.get_num_threads(),
    )
    return (
        id = id, cpu = cpu, cpu_target = Sys.CPU_NAME, cores = Sys.CPU_THREADS,
        memory_gib = round(Sys.total_physical_memory() / 2^30; digits = 1),
        os = _os_release(), kernel = string(Sys.KERNEL, " ", _kernel_release()),
        word_size = Sys.WORD_SIZE, session...,
        comparable = join((id, values(session)...), " | "),
    )
end

function _git(dir, args...)
    cmd = pipeline(`git -C $dir $(collect(args))`; stderr = devnull)
    return success(cmd) ? strip(read(cmd, String)) : ""
end

# The state of a source tree: the commit, and the files that differ from it.
function source_state(dir)
    dirty = filter(!isempty, split(_git(dir, "status", "--porcelain"), '\n'))
    return (commit = _git(dir, "rev-parse", "HEAD"), clean = isempty(dirty), dirty_files = dirty)
end

"""
    dependency_versions(names) -> Dict

The resolved version of each named package of the active environment, with the
state of its source tree when it is developed from one.
"""
function dependency_versions(names)
    out = Dict{String, Any}()
    for info in values(Pkg.dependencies())
        info.name in names || continue
        entry = Dict{String, Any}("version" => string(info.version))
        info.is_tracking_path && (entry["source"] = source_state(info.source))
        out[info.name] = entry
    end
    return out
end

# ── Reports ──────────────────────────────────────────────────────────────────

const SCHEMA_VERSION = 2

"""
    write_report(path, results; package, label, settings, noise, tracked)

Write the report of a run: the package measured and the state of its sources,
the machine sheet, the resolved versions of the `tracked` packages, the
settings, the noise of the run and the record of each case.
"""
function write_report(path, results; package::Module, label, settings, noise, tracked)
    mkpath(dirname(abspath(path)))
    payload = (
        schema_version = SCHEMA_VERSION, label = label, created = string(now()),
        package = (name = string(nameof(package)), version = string(pkgversion(package)), source_state(pkgdir(package))...),
        machine = machine_sheet(), dependencies = dependency_versions(tracked),
        settings = settings, noise = noise, cases = results,
    )
    open(io -> JSON.json(io, payload; pretty = 2), path, "w")
    return path
end

read_report(path) = JSON.parsefile(path)

# ── Comparison ───────────────────────────────────────────────────────────────

fmt_time(ns) = ns < 1.0e3 ? @sprintf("%.1f ns", ns) : ns < 1.0e6 ? @sprintf("%.2f µs", ns / 1.0e3) :
    ns < 1.0e9 ? @sprintf("%.2f ms", ns / 1.0e6) : @sprintf("%.2f s", ns / 1.0e9)

fmt_bytes(b) = b < 1024 ? @sprintf("%d B", b) : b < 1024^2 ? @sprintf("%.2f KiB", b / 1024) : @sprintf("%.2f MiB", b / 1024^2)

_percent(new, old) = old == 0 ? (new == 0 ? 0.0 : Inf) : 100 * (new - old) / old

"""
    gate_check(new, ref, gate; tol) -> (ok, detail)

`:bitwise` compares the hashes: the results are equal bit for bit or the gate
fails. `:tol` compares what the reports keep (the first values, the sum and the
largest magnitude) within `tol` relative to the largest magnitude, for a change
that is meant to move the last bits.
"""
function gate_check(new, ref, gate::Symbol; tol::Float64 = 1.0e-14)
    new["sha256"] == ref["sha256"] && return (true, "bit-identical")
    gate === :bitwise && return (false, "BIT-FAIL")
    new["n"] == ref["n"] || return (false, "LEN-FAIL($(new["n"]) vs $(ref["n"]))")
    a = Float64[new["head"]..., new["sum"], new["maxabs"]]
    b = Float64[ref["head"]..., ref["sum"], ref["maxabs"]]
    d = maximum(abs, a - b) / max(1.0, ref["maxabs"])
    return d ≤ tol ? (true, @sprintf("within %.1e", d)) : (false, @sprintf("TOL-FAIL(%.1e)", d))
end

"""
    spreads(run1, run2) -> Dict

For each case of two passes of the same suite in the same session, `|Δt|/t`:
what its time moves by when nothing has changed.
"""
spreads(run1, run2) = Dict(
    id => abs(run2[id]["time_ns_min"] - a["time_ns_min"]) / a["time_ns_min"]
        for (id, a) in run1 if haskey(run2, id) && a["time_ns_min"] > 0
)

"""
    noise_floor(spread) -> Float64

The 90th percentile of the spreads of the cases: the noise of the run.
"""
noise_floor(spread) = isempty(spread) ? 0.0 : quantile(collect(values(spread)), 0.9)

function _work_delta(new, ref)
    parts = String[]
    for k in sort!(collect(union(keys(new), keys(ref))))
        a, b = get(ref, k, 0), get(new, k, 0)
        a == 0 == b && continue
        push!(parts, a == b ? "$k $a" : "$k $a→$b")
    end
    return isempty(parts) ? "" : join(parts, " ")
end

"""
    compare(results, ref; gate, noise, tol, floor, timed, comparable) -> NamedTuple

Print the cases of `results` against the report `ref` and count those that
moved, those whose results differ, and the controls that moved.

A case has moved when its minimum time differs from the reference by more than
its threshold: the largest of `floor`, twice the noise of the run and three
times the spread recorded for that case in either report. A case of a few
nanoseconds is thus judged on its own dispersion, not on that of the others.
Times are judged only when `comparable` (same machine sheet).
"""
function compare(results, ref; gate::Symbol = :bitwise, noise::Float64 = 0.0, tol = 1.0e-14, floor = 0.03, timed::Bool = true, comparable::Bool = true)
    refcases = ref["cases"]
    base = max(2 * noise, floor)
    moved = gatefail = ctrlfail = 0
    @printf("\n%-46s %11s %8s %11s %8s  %s\n", "CASE", "TIME(min)", "Δ", "ALLOC", "Δ", "RESULT")
    for id in sort!(collect(keys(results)))
        n = results[id]
        if !haskey(refcases, id)
            println(rpad(id, 46), "  new case")
            continue
        end
        r = refcases[id]
        ok, detail = gate_check(n["checksum"], r["checksum"], gate; tol)
        ok || (gatefail += 1)
        if !timed
            @printf("%-46s %s\n", id, detail)
            continue
        end
        dt = _percent(n["time_ns_min"], r["time_ns_min"])
        da = _percent(n["alloc_bytes_min"], r["alloc_bytes_min"])
        threshold = max(base, 3 * get(n, "spread", 0.0), 3 * get(r, "spread", 0.0))
        # Under a nanosecond of difference the timer decides, not the code.
        is_moved = comparable && abs(dt) / 100 > threshold && abs(n["time_ns_min"] - r["time_ns_min"]) > 1
        moved += is_moved
        ctrlfail += is_moved && n["control"]
        note = !is_moved ? "" : @sprintf("  %s (threshold %.0f %%)", n["control"] ? "CONTROL MOVED" : dt < 0 ? "faster" : "SLOWER", 100 * threshold)
        work = _work_delta(n["counters"], r["counters"])
        @printf(
            "%-46s %11s %+7.1f%% %11s %+7.1f%%  %s%s%s\n", id, fmt_time(n["time_ns_min"]), dt,
            fmt_bytes(n["alloc_bytes_min"]), da, detail, isempty(work) ? "" : "  [$work]", note
        )
    end
    timed && comparable && @printf(
        "threshold %.1f %% or three times the spread of the case (noise %.1f %%): %d moved, %d control(s) moved\n",
        100 * base, 100 * noise, moved, ctrlfail
    )
    println(gatefail == 0 ? "results: all identical to the reference" : "results: $gatefail case(s) DIFFER from the reference")
    return (; moved, gatefail, ctrlfail)
end
