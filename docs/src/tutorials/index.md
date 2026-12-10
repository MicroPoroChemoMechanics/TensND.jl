# [Tutorials](@id tut-index)

Every page in this section is generated from a runnable script in `scripts/` by
[Literate.jl](https://github.com/fredrikekre/Literate.jl), so each one can be
executed, edited and re-run locally:

```bash
julia scripts/03_walpole.jl
```

The generated pages come with a pre-run Jupyter notebook and a cleaned
standalone script under `docs/generated_notebooks/` and
`docs/generated_scripts/`.

Simplest first within each group.

## Tensors and bases

| Page | What it shows |
| :--- | :--- |
| [Bases, variance and the metric](generated/bases_variance.md) | an oblique basis, dual basis and metric, covariant vs contravariant components, and where variance stops mattering |
| [Tensor products, contractions and their identities](generated/tensor_algebra.md) | the ⊠/⊠ˢ algebra checked numerically, the identity that **fails**, isotropic projection, and why it does not commute with inversion |

## Material symmetries

| Page | What it shows |
| :--- | :--- |
| [The Walpole basis end to end](generated/walpole.md) | the six ``\mathbb{W}_i`` as ``6\times6`` matrices, the multiplication table, the correct decomposition of ``\mathbb{I},\mathbb{J},\mathbb{K}``, and three parametrizations of one carbon/epoxy ply |
| [The eight-dimensional axially invariant space](generated/walpole_extended.md) | ``\mathbb{W}_7,\mathbb{W}_8``, the complex product rule, and what a five-parameter best fit silently discards |
| [Projection and symmetry detection](generated/projection.md) | fixed axis vs optimized, determinism, the detection cascade, and the cost of each path |
| [The isotropic tensor closest to a measured stiffness](generated/closest_isotropic.md) | a stiffness measured by ultrasound, and the isotropic tensors closest to it for the distances of the package |
| [The symmetry classes of a plane section](generated/plane_classes.md) | the three plane sections of the same measured stiffness, their distance to the isotropic, square and orthotropic classes, and the frame found in closed form |

## Elastic waves

| Page | What it shows |
| :--- | :--- |
| [Slowness and wave surfaces](generated/wave_surfaces.md) | the three sheets of the slowness and wave surfaces of a transversely isotropic and of a triclinic rock, in sections and in 3-D |
| [Thomsen's parameters and weak anisotropy](generated/thomsen_parameters.md) | Thomsen's table of rocks and crystals, the exact and first-order velocities, the series recovered with symbols, the moveout velocity |
| [Weak anisotropy of any symmetry](generated/generalized_thomsen.md) | the generalized parameters of two triclinic rocks, the first-order velocities against the exact ones, shear-wave splitting |
| [Reflection and transmission at an interface](generated/reflection_transmission.md) | Snell-Descartes, amplitudes and energies against the incidence, critical angles, a transversely isotropic side, a slip interface, the small-contrast limit |
| [Stress-induced anisotropy](generated/stress_induced_anisotropy.md) | third-order constants of rocks and materials, the velocities of a granite under uniaxial compression |

## Coordinate systems

| Page | What it shows |
| :--- | :--- |
| [Differential operators, symbolically](generated/symbolic_operators.md) | the operators in polar, cylindrical and spherical coordinates; the hoop strain that comes from the connection alone; the curl of a rigid rotation and of a vortex; the index-placement convention |
| [Christoffel symbols](generated/christoffel.md) | the definition checked term by term, every predefined system tabulated, symbolic and numerical routes compared, spheroidal harmonics |
| [Differential operators, numerically](generated/numerical_operators.md) | pointwise evaluation by AD, the Lamé hollow-sphere problem with its equilibrium residual, the curl of a rigid rotation, and sensitivities through the operators |
| [Oblique coordinates](generated/oblique_coordinates.md) | axes that are not orthogonal: the metric in the gradient and the Laplacian, the divergence and the curl, symbolically for any angle and numerically, then a chart both curved and oblique checked against Cartesian calculus |
| [Classical identities of the differential operators](generated/operator_identities.md) | every identity **checked**, not quoted, on four charts — including a deliberately non-orthogonal one, the only case that tests the covariant/contravariant bookkeeping — and those of the curl and of the products of two fields (`div(u × v)`, `curl(u × v)`, `curl curl`) on three charts of space |
| [The operators in the classical systems](generated/operators_catalog.md) | gradient, divergence, Laplacian, strain, curl and Hessian of arbitrary fields in polar, cylindrical and spherical coordinates, each compared with its textbook formula |
| [The spheroid in spheroidal coordinates](generated/spheroidal_appendix.md) | the prolate and oblate systems built step by step: Lamé coefficients, volume and surface of a spheroid, the operators, and the spheroid as a surface with its curvatures and its surface Laplacian |
| [Ellipsoidal coordinates](generated/ellipsoidal.md) | the confocal quadrics, the system and its operators, the inversion of the chart, the ellipsoid as a surface and the spheroidal limits |
| [Changing the focal distance of spheroidal harmonics](generated/spheroidal_reexpansion.md) | the harmonics of two coaxial spheroidal systems, the finite interior re-expansion, the exterior series and its domain of convergence |

## Surfaces

| Page | What it shows |
| :--- | :--- |
| [Surfaces: fundamental forms and curvature](generated/submanifolds.md) | sphere, cylinder, plane and paraboloid; Gauss's *Theorema Egregium*; the array-comparison trap |

## Applications in mechanics

| Page | What it shows |
| :--- | :--- |
| [Elastic Green's functions](generated/green_function.md) | the Kelvin solution in 2-D and 3-D, ``\mathbb{\Gamma}=-\mathrm{Hess}(\boldsymbol{G})`` matched against its closed form |
| [A two-point Green tensor between offset frames](generated/cluster.md) | combining tensors that live in two different spherical charts |
| [The elastic sphere, solved symbolically](generated/sphere_problems.md) | hydrostatic and deviatoric problems, the Lamé exponents, and how they assemble into an ``N``-layer sphere |
| [Acoustic and Hill tensors](generated/hill_tensors.md) | ``\boldsymbol{K}=\underline{\xi}\cdot\mathbb{C}\cdot\underline{\xi}`` and ``\mathbb{\Lambda}=\mathbb{C}:\mathbb{\Gamma}:\mathbb{C}``, written once and run on an isotropic *and* a transversely isotropic stiffness |

## Types, differentiation and performance

| Page | What it shows |
| :--- | :--- |
| [Differentiation and interoperability](generated/ad_interop.md) | `ForwardDiff` through the algebra and through a projection, symbolic vs automatic derivatives, `Tensors.jl` interop |
| [Performance of the structured types](generated/performance.md) | measured speed-ups of the closed forms over the dense route, allocations, and where the structure stops paying |

## Where to start

If you are new to the library, read
[Getting started](@ref man-getting-started) first, then
[Bases, variance and the metric](generated/bases_variance.md) — variance is the
one notion a Cartesian-only tensor library does not have, and everything else
rests on it.
