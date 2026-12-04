# Benchmark of TensND against itself

This folder measures TensND against its own previous states: the results of a
set of cases, their times and their allocations, recorded per machine and
compared from one commit to the next. It answers one question after a change:
did a result move, and did anything get slower?

```bash
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'      # once
```

## Three levels

| Command | What it checks | Duration |
|---|---|---|
| `runbench.jl --verify-only` | every result, bit for bit, against the reference | under a minute |
| `runbench.jl --quick --filter=operators` | the selected group and the control cases | a few minutes |
| `runbench.jl` | every case | see `--history` |

```bash
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=benchmark benchmark/runbench.jl --quick --filter=operators,bases
```

Times are measured alone on the machine, with one thread. Whatever the
selection, every case is first run once: the cost of a dynamic dispatch depends
on what the process has compiled so far, and a case timed alone would otherwise
not compare with the same case timed in a full run. For the same reason a case
is timed on the same budget at every level (`--seconds`, one second by
default): the first tenths of a second of a case that allocates, after a full
collection, are not its regime.

Each sample of the time starts after a young collection of the garbage. A case
that allocates is otherwise timed in the allocation regime of its process: when
the collector runs rarely, each call writes to pages it has not touched yet, and
a case of one microsecond that allocates one kibibyte was measured 30 to 50 %
slower on the same sources, in the same process. After a collection the freed
pages are reused, whatever the heap target of the process.

## What a case records

A case (`bcase` in `harness.jl`) has a `setup`, run once and not measured, and
a `body`, the measured call. Three quantities are recorded:

- **the result**: the sha256 of its components printed with 17 significant
  digits, with their number, their sum, their largest modulus and the first
  eight of them;
- **the time**: minimum and median of BenchmarkTools;
- **the allocations**: minimum and maximum of `@allocated` over the samples.

A package that builds its suite on this harness may add a fourth channel that
counts work (evaluations of an integrand, for instance) through `WORK[]`.

With two passes (`--repeat-suite=2`, implied by `--record`), each case also
records its spread, the relative difference of its time between the passes.
The 90th percentile of the spreads is the noise of the run. A case has moved
when its time differs from the reference by more than the largest of 3 %,
twice that noise and three times its own spread.

The cases marked `control` run on code no planned change reaches. A control
case that moves invalidates the run (exit code 2).

## History and machine sheet

`--record` runs the suite twice from committed sources and writes
`history/<machine>/<version>-<commit>.json`. Each entry holds the machine sheet
(processor, cores, memory, kernel, Julia version, threads, optimization level,
BLAS), the resolved versions of the dependencies and the noise of the run.

The reference of a run is the latest entry recorded on the same machine. Times
are compared only between two entries of the same sheet; otherwise the results
and the allocations are compared, and the times are printed without a verdict.

```bash
julia --project=benchmark benchmark/runbench.jl --history          # entries of this machine
julia --project=benchmark benchmark/runbench.jl --record           # add one
julia --project=benchmark benchmark/runbench.jl --diff a.json b.json
julia --project=benchmark benchmark/runbench.jl --profile=operators/spherical.hess.scalar
```

A change that is meant to alter a result (a correction) is compared with
`--gate=tol --tol=1e-12`, and a new entry is recorded once it is committed.

## Files

| File | Content |
|---|---|
| `harness.jl` | registry of cases, measurement, report, comparison |
| `cli.jl` | options, levels, history |
| `fixtures.jl` | tensors and bases shared by the cases |
| `cases_algebra.jl` | components, contractions, inverses, in space and in the plane |
| `cases_bases.jl` | construction of bases, change of basis, variance |
| `cases_operators.jl` | pointwise differential operators, surfaces |
| `cases_classes.jl` | projection on symmetry classes, averages, functions of a tensor |
| `cases_fields.jl` | plane waves, solid harmonics |
| `ttfx.jl` | load time and first calls, in fresh processes |
| `history/` | recorded entries, per machine |

Exit code: 0, 1 when a result differs from the reference, 2 when a control case
has moved, 3 when the command is not understood.
