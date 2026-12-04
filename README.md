# TensND.jl

<p align="center">
  <img src="docs/src/assets/logo.svg" alt="TensND.jl" width="180"/>
</p>

*Symbolic and numerical tensor calculations in arbitrary coordinate systems.*

[![Docs - Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://MicroPoroChemoMechanics.github.io/TensND.jl/stable/)
[![Docs - Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://MicroPoroChemoMechanics.github.io/TensND.jl/dev/)

[![CI](https://github.com/MicroPoroChemoMechanics/TensND.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/MicroPoroChemoMechanics/TensND.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/MicroPoroChemoMechanics/TensND.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/MicroPoroChemoMechanics/TensND.jl)

[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-pink)](https://github.com/fredrikekre/Runic.jl)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/MicroPoroChemoMechanics/TensND.jl/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.17985768-blue)](https://doi.org/10.5281/zenodo.17985768)

## Introduction

`TensND.jl` handles tensors of any order and dimension in arbitrary coordinate
systems — cartesian, polar, cylindrical, spherical, spheroidal (prolate and oblate), ellipsoidal, toroidal, or user-defined.
A basis carries its metric, so covariant and contravariant components are
related rather than assumed, and the differential operators follow from the
chart. The same code runs **symbolically** (via
[SymPyPythonCall.jl](https://github.com/jverzani/SymPyPythonCall.jl) and
[Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl)) and
**numerically** (via [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl)).

Dimension 3 is the reference dimension: every type and every function exists
there. The plane is supported as well, with its tensors, bases, isotropic,
square and orthotropic classes, elastic moduli, projections, and Cartesian and
polar coordinates; the tensor algebra, the Kelvin–Mandel notation, the
isotropic class and the Cartesian coordinate system hold in any dimension.
What exists in which dimension is listed in
[Two dimensions, and any dimension](https://MicroPoroChemoMechanics.github.io/TensND.jl/dev/manual/dimensions),
and what changes with the dimension is derived in
[Tensors of the plane, of space and of any dimension](https://MicroPoroChemoMechanics.github.io/TensND.jl/dev/theory/dimensions).

### Key features

- **Basis types**: canonical, rotated, orthogonal, and fully general non-orthogonal bases, with covariant/contravariant components and the metric that relates them
- **Tensor algebra**: products (`⊗`, `⊗ˢ`, `⊠`, `⊠ˢ`, `⋅`, `⊡`, `⊙`), cross product (`×`, `∧`) and mixed product in any dimension, Gram determinants, symmetric and skew parts, change of basis, variance management
- **Structured tensors**: isotropic (`TensISO`), transversely isotropic (`TensTI`), cubic (`TensCubic`), orthotropic (`TensOrtho`) — 2, 5, 3 and 9 stored scalars instead of 81 components, with closed-form products and inverses one to three orders of magnitude faster than the dense method; in the plane, the isotropic, square (`TensCubic{2}`) and orthotropic (`TensOrtho{4,2}`) classes
- **Symmetry projection**: closest ISO, TI, CUBIC or ORTHO tensor, with the orientation given or searched — deterministically, with no external optimizer, and in closed form at order 2 and in the plane
- **Differential operators**: `grad`, `symgrad`, `skewgrad`, `divergence`, `curl`, `laplacian`, `hess` in curvilinear coordinates — symbolically or pointwise by automatic differentiation (`CoordinateSystem` with an `ExactGeometry` or a `PointwiseGeometry`), on orthogonal **and genuinely non-orthogonal** charts
- **Submanifolds**: embedded hypersurfaces (`Submanifold`) with their first and second fundamental forms, connection coefficients and curvatures
- **Charts and spheroidal harmonics**: closed-form conversions between Cartesian, spherical, spheroidal, ellipsoidal and toroidal coordinates, Legendre functions of both kinds, and the re-expansion of spheroidal harmonics between systems of different focal distances
- **Generic type system**: works with `Float64`, symbolic types (`Sym`, `Num`), and `ForwardDiff.Dual` for automatic differentiation

The implementation is inspired by the Maple library [Tens3d](http://jean.garrigues.perso.centrale-marseille.fr/tens3d.html) developed by Jean Garrigues.

The example below illustrates what the library is for; the
[documentation home page](https://MicroPoroChemoMechanics.github.io/TensND.jl/stable/)
shows a condensed version of it.

```julia
julia> using SymPyPythonCall, TensND

julia> Spherical = coorsys_spherical() ; θ, ϕ, r = coordinates(Spherical) ; 𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ = unit_vectors(Spherical) ;

julia> @set_coorsys Spherical

julia> grad(𝐞ʳ) |> pprint
(1/r)𝐞ᶿ⊗𝐞ᶿ + (1/r)𝐞ᵠ⊗𝐞ᵠ

julia> divergence(𝐞ʳ ⊗ 𝐞ʳ) |> pprint
(2/r)𝐞ʳ

julia> laplacian(1/r) |> pprint
0

julia> f = SymFunction("f", real = true)
f

julia> divergence(f(r) * 𝐞ʳ ⊗ 𝐞ʳ) |> pprint
(Derivative(f(r), r) + 2*f(r)/r)𝐞ʳ

julia> laplacian(f(r)) |> pprint
              d
 2          2⋅──(f(r))
d             dr
───(f(r)) + ──────────
  2             r
dr

julia> for σⁱʲ ∈ ("σʳʳ", "σᶿᶿ", "σᵠᵠ") @eval $(Symbol(σⁱʲ)) = SymFunction($σⁱʲ, real = true)($r) end

julia> 𝛔 = σʳʳ * 𝐞ʳ ⊗ 𝐞ʳ + σᶿᶿ * 𝐞ᶿ ⊗ 𝐞ᶿ + σᵠᵠ * 𝐞ᵠ ⊗ 𝐞ᵠ ; pprint(𝛔)
(σᶿᶿ(r))𝐞ᶿ⊗𝐞ᶿ + (σᵠᵠ(r))𝐞ᵠ⊗𝐞ᵠ + (σʳʳ(r))𝐞ʳ⊗𝐞ʳ

julia> div𝛔 = tsimplify(divergence(𝛔)) ; pprint(div𝛔)
((-σᵠᵠ(r) + σᶿᶿ(r))/(r*tan(θ)))𝐞ᶿ + ((r*Derivative(σʳʳ(r), r) + 2*σʳʳ(r) - σᵠᵠ(r) - σᶿᶿ(r))/r)𝐞ʳ
```

The last line is the equilibrium equation of a spherically symmetric stress state, derived rather than transcribed.

## Installation

TensND.jl is registered in Julia's General registry. In the Julia REPL, press
`]` for the Pkg mode and add it:

```julia-repl
pkg> add TensND
```

then load it:

```julia
using TensND
```

Nothing else is installed by hand. The symbolic backend, SymPy, is reached
through [SymPyPythonCall.jl](https://github.com/jverzani/SymPyPythonCall.jl):
on the first `using TensND`, [CondaPkg.jl](https://github.com/JuliaPy/CondaPkg.jl)
installs a private Python with the `sympy` module into the `.CondaPkg` folder of
the active environment. This needs an internet connection once; the next loads
are offline.

- **Offline afterwards, or behind a proxy that blocks it:** run the first load
  once where the connection works, or set `JULIA_CONDAPKG_OFFLINE=true` once the
  environment exists.
- **An existing Python of your own** (it must have `sympy`): set
  `JULIA_CONDAPKG_BACKEND=Null` and `JULIA_PYTHONCALL_EXE=/path/to/python`
  before loading TensND, or store them as preferences of the environment, in
  its `LocalPreferences.toml`:

  ```toml
  [CondaPkg]
  backend = "Null"

  [PythonCall]
  exe = "/path/to/python"
  ```

  (the [PreferenceTools](https://github.com/cjdoris/PreferenceTools.jl) package
  writes them from the Pkg prompt). See the
  [CondaPkg](https://github.com/JuliaPy/CondaPkg.jl#preferences) and
  [PythonCall](https://juliapy.github.io/PythonCall.jl/stable/pythoncall/#pythoncall-config)
  documentation.

**Symbols of your own:** to write symbolic tensors, add the symbolic front end
as well (`pkg> add SymPyPythonCall`) and load it next to TensND
(`using TensND, SymPyPythonCall`); it provides `@syms`, `symbols` and `Sym`.

**Coming from SymPy.jl:** write `using SymPyPythonCall` instead of
`using SymPy`. The symbols of SymPy.jl (`Sym{PyObject}`) are another type than
those of SymPyPythonCall (`Sym{Py}`), which TensND uses.

## Documentation

- [**STABLE**](https://MicroPoroChemoMechanics.github.io/TensND.jl/stable/) &mdash; **most recently tagged version of the documentation.**
- [**DEV**](https://MicroPoroChemoMechanics.github.io/TensND.jl/dev/) &mdash; **development version of the documentation.**

The documentation is organized as a reading path:

| Section | For |
| :--- | :--- |
| **Theory** | the mathematics the library implements — tensor algebra, bases and variance, Kelvin–Mandel, the Walpole basis, projection algorithms, curvilinear calculus, submanifolds — every formula cited, derived, or read off the implementation |
| **Manual** | how to call it, task by task |
| **Tutorials** | runnable scripts from [`scripts/`](scripts), each also published as a Jupyter notebook |
| **Developer** | the source layout, and how to extend it |
| **API** | every exported name, grouped by theme |

## Release notes

See [CHANGELOG.md](CHANGELOG.md). The [API overview](https://MicroPoroChemoMechanics.github.io/TensND.jl/dev/api/) lists every exported name.

`@set_coorsys` stores the default chart, as do `set_coorsys!`, `default_coorsys` and `unset_coorsys!`. `∂(t, x)` always means the plain derivative with respect to the symbol `x`; the covariant derivative is `∂(t, x, CS)`.

## Citation

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.17985768-blue)](https://doi.org/10.5281/zenodo.17985768)

If you use TensND.jl in your research, please cite it:

```bibtex
@software{tensnd_jl,
  author    = {Barth{\'e}l{\'e}my, Jean-Fran{\c{c}}ois},
  title     = {{TensND.jl}: Package allowing tensor calculations in arbitrary coordinate systems},
  doi       = {10.5281/zenodo.17985768},
  url       = {https://doi.org/10.5281/zenodo.17985768},
}
```

The [CITATION.cff](CITATION.cff) file is also available for tools such as [Zenodo](https://zenodo.org/) and [citeas.org](https://citeas.org/).

## Acknowledgements

Parts of this codebase were developed with the assistance of Anthropic's
*Claude Code*, under the author's review and numerical validation.
