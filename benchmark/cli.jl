# =============================================================================
#  cli.jl: the command line of a benchmark suite, and its history.
#
#  Included after harness.jl. A suite registers its cases, then calls
#
#      exit(bench_main(ARGS; package, root, tracked))
#
#  with the package it measures, the folder that holds its history and the
#  dependencies whose resolved versions a report records.
#
#  Three levels, from the fastest to the most complete:
#
#    --verify-only   the results alone, compared with the reference, no timing;
#    --quick         the cases selected by --filter and the controls: what is
#                    replayed after each change;
#    (default)       every selected case; with --repeat-suite=2 the noise of
#                    the run is measured too.
#
#  A case is timed on the same budget at every level. A shorter one measures
#  another thing on a case that allocates: its first tenths of a second after a
#  full collection were measured up to 2.5 times slower than its regime.
#
#  Before any timing, every case of the suite is run once, whatever the
#  selection (`prime_suite`): a case then has the same time alone or in a full
#  run.
#
#  The reference is the latest entry of the history recorded on this machine
#  (history/<machine>/<version>-<commit>.json), unless --baseline names a file.
#  --record adds the run to the history; it runs the suite twice and refuses a
#  tree that has uncommitted changes, unless --force.
#
#  Times are compared only between two runs of the same machine sheet
#  (`machine_sheet`); otherwise the results and the allocations are compared and
#  the times are printed without a verdict.
#
#  Exit code: 0, or 1 when a result differs from the reference, 2 when a control
#  case has moved (the run is not valid), 3 when the command is not understood.
# =============================================================================

import Profile

const _SWITCHES = ("record", "verify-only", "quick", "force", "shuffle", "list", "history")

function parse_args(argv)
    o = Dict{String, Any}(
        "label" => "", "out" => "", "baseline" => "latest", "gate" => "bitwise", "filter" => "",
        "samples" => 7, "warmups" => 3, "seconds" => 1.0, "repeat-suite" => 1, "tol" => 1.0e-14,
        "profile" => "", "mincount" => 20, "diff" => String[],
    )
    foreach(k -> o[k] = false, _SWITCHES)
    i = 1
    while i ≤ length(argv)
        a = argv[i]
        if a == "--diff"
            i + 2 ≤ length(argv) || throw(ArgumentError("--diff takes two report files"))
            o["diff"] = argv[(i + 1):(i + 2)]
            i += 3
            continue
        end
        startswith(a, "--") || throw(ArgumentError("unexpected argument $a"))
        k, v = occursin('=', a) ? split(a[3:end], '='; limit = 2) : (a[3:end], "")
        haskey(o, k) || throw(ArgumentError("unknown option --$k"))
        o[k] = k in _SWITCHES ? true : o[k] isa Int ? parse(Int, v) : o[k] isa Float64 ? parse(Float64, v) : String(v)
        i += 1
    end
    return o
end

# ── History ──────────────────────────────────────────────────────────────────

history_dir(root, sheet) = joinpath(root, "history", sheet.id)

function history_entries(root, sheet)
    dir = history_dir(root, sheet)
    isdir(dir) || return Pair{String, Any}[]
    entries = [joinpath(dir, f) => read_report(joinpath(dir, f)) for f in readdir(dir) if endswith(f, ".json")]
    return sort!(entries; by = e -> e.second["created"])
end

function print_history(root, sheet)
    entries = history_entries(root, sheet)
    println("history of ", sheet.id, ": ", isempty(entries) ? "no entry" : "")
    for (path, r) in entries
        @printf(
            "  %-34s %-10s %s  %3d cases  noise %.1f %%  Julia %s\n", basename(path), r["package"]["version"],
            first(r["created"], 16), length(r["cases"]), 100 * r["noise"], r["machine"]["julia"]
        )
    end
    return 0
end

function reference_report(o, root, sheet)
    o["baseline"] == "none" && return nothing
    if o["baseline"] != "latest"
        isfile(o["baseline"]) || throw(ArgumentError("no report at $(o["baseline"])"))
        return read_report(o["baseline"])
    end
    entries = history_entries(root, sheet)
    return isempty(entries) ? nothing : last(entries).second
end

function describe_reference(ref, sheet)
    comparable = ref["machine"]["comparable"] == sheet.comparable
    println(
        "reference: ", ref["package"]["name"], " ", ref["package"]["version"], " at ",
        first(ref["package"]["commit"], 9), ", recorded ", first(ref["created"], 16)
    )
    comparable || println(
        "  recorded on another machine sheet: the times are printed without a verdict\n",
        "    here      ", sheet.comparable, "\n    reference ", ref["machine"]["comparable"]
    )
    return comparable
end

# ── Profile of one case ──────────────────────────────────────────────────────

"""
    profile_case(c; seconds, mincount)

Profile the body of a case for `seconds` and print the lines sampled at least
`mincount` times, the most sampled last.
"""
function profile_case(c::BCase; seconds = 5.0, mincount = 20)
    ctx = c.setup()
    c.body(ctx)
    Profile.clear()
    t₀ = time()
    Profile.@profile while time() - t₀ < seconds
        c.body(ctx)
    end
    Profile.print(IOContext(stdout, :displaysize => (100, 220)); format = :flat, sortedby = :count, mincount)
    return 0
end

# ── Entry point ──────────────────────────────────────────────────────────────

function bench_main(argv; package::Module, root::AbstractString, tracked = String[])
    o = try
        parse_args(argv)
    catch err
        err isa ArgumentError || rethrow()
        println(stderr, err.msg)
        return 3
    end
    t₀ = time()
    sheet = machine_sheet()

    if !isempty(o["diff"])
        ref, new = read_report.(o["diff"])
        st = compare(
            new["cases"], ref; gate = Symbol(o["gate"]), tol = o["tol"], noise = max(ref["noise"], new["noise"]),
            comparable = ref["machine"]["comparable"] == new["machine"]["comparable"]
        )
        return st.gatefail > 0 ? 1 : st.ctrlfail > 0 ? 2 : 0
    end
    o["history"] && return print_history(root, sheet)

    patterns = filter(!isempty, split(o["filter"], ','))
    cases = [c for c in REGISTRY if _selected(c, patterns) || (o["quick"] && c.control)]
    if o["list"]
        foreach(c -> println(rpad(c.id, 46), rpad(c.group, 12), c.control ? "control  " : "         ", join(c.tags, ' ')), cases)
        println(length(cases), " cases")
        return 0
    end
    if !isempty(o["profile"])
        i = findfirst(c -> c.id == o["profile"], REGISTRY)
        i === nothing && (println(stderr, "no case named $(o["profile"])"); return 3)
        return profile_case(REGISTRY[i]; seconds = max(o["seconds"], 5.0), mincount = o["mincount"])
    end

    source = source_state(pkgdir(package))
    println(nameof(package), " ", pkgversion(package), " at ", first(source.commit, 9), source.clean ? "" : " (uncommitted changes)")
    println(sheet.cpu, ", ", sheet.cores, " cores, ", sheet.memory_gib, " GiB; Julia ", sheet.julia, ", ", sheet.threads, " thread(s), -O", sheet.opt_level)
    ref = reference_report(o, root, sheet)
    comparable = ref !== nothing && describe_reference(ref, sheet)

    if o["verify-only"]
        results = verify_suite(cases)
        ref === nothing && (println("no reference: ", length(results), " cases ran"); return 0)
        st = compare(results, ref; gate = Symbol(o["gate"]), tol = o["tol"], timed = false)
        @printf("%d cases in %.0f s\n", length(results), time() - t₀)
        return st.gatefail > 0 ? 1 : 0
    end

    if o["record"] && !source.clean && !o["force"]
        println(stderr, "a history entry is recorded from committed sources; uncommitted:\n  ", join(source.dirty_files, "\n  "))
        return 3
    end
    settings = (warmups = o["warmups"], samples = o["samples"], seconds = o["seconds"])
    repeats = o["record"] ? max(o["repeat-suite"], 2) : o["repeat-suite"]

    prime_suite()
    results = run_suite(cases; shuffle = o["shuffle"], settings...)
    noise = comparable ? Float64(ref["noise"]) : 0.0
    if repeats > 1
        println("\nsecond pass, for the noise of the run")
        results2 = run_suite(cases; shuffle = o["shuffle"], settings...)
        spread = spreads(results, results2)
        noise = noise_floor(spread)
        # The record of a case is the pass in which it was the fastest, with
        # its spread between the two.
        for (id, r2) in results2
            r2["time_ns_min"] < results[id]["time_ns_min"] && (results[id] = r2)
            results[id]["spread"] = get(spread, id, 0.0)
        end
    end

    label = isempty(o["label"]) ? (o["record"] ? "" : "run") : o["label"]
    name = string(pkgversion(package), "-", first(source.commit, 9), isempty(label) ? "" : "-$label")
    out = !isempty(o["out"]) ? o["out"] : o["record"] ? joinpath(history_dir(root, sheet), name * ".json") :
        joinpath(root, "results", label * ".json")
    write_report(out, results; package, label, settings, noise, tracked)
    println("\nreport: ", out, " (", length(results), " cases)")

    st = ref === nothing ? (gatefail = 0, ctrlfail = 0) : compare(
            results, ref; gate = Symbol(o["gate"]), tol = o["tol"], noise, comparable
        )
    @printf("%d cases in %.0f s\n", length(results), time() - t₀)
    return st.gatefail > 0 ? 1 : st.ctrlfail > 0 ? 2 : 0
end
