# [Essentials](@id essentials)

The functions most scripts need, grouped by the object they apply to. Each
name links to its description, and each section to the pages that explain the
object: the manual for the calls, the theory for the definitions. The whole
interface is in the pages listed by the [API overview](@ref api-index).

Names follow one rule. A function that reads something is the noun of what it
returns (`basis(t)`, `components(t)`); a function that transforms is a verb
(`express`, `project`); a question starts with `is` (`isisotropic`). Nothing
starts with `get_`.

## A tensor

Explained in [Tensors](@ref man-tensors) and
[Tensor algebra](@ref th-tensor-algebra); the Kelvin-Mandel notation in
[Kelvin–Mandel representation](@ref th-kelvin-mandel); every function in
[the API of the tensors](tensors.md).

```@example essentials
using TensND, LinearAlgebra
ℬ = RotatedBasis(0.3, 0.2, 0.1)
t = Tens([1.0 2.0 0.0; 2.0 3.0 0.0; 0.0 0.0 4.0], ℬ)
components(t)
```

| To | Call |
| :--- | :--- |
| build a tensor from an array, a basis and a variance | [`Tens`](@ref) |
| read its components in its own basis | [`components`](@ref) |
| read its components in the canonical basis | [`canonical_components`](@ref) |
| read its basis, the variance of its indices | [`basis`](@ref), [`variance`](@ref) |
| read its order and the dimension of its space | `ndims` (of Base), [`dimension`](@ref) |
| write it in another basis or variance | [`express`](@ref), [`canonical`](@ref) |
| write it as a Kelvin-Mandel vector or matrix, and back | [`mandel`](@ref), [`from_mandel`](@ref) |
| contract, multiply, invert | `⋅`, `⊡`, `⊗`, `inv`, `tr`, `norm` ([Tensors](@ref man-tensors)) |

```@example essentials
variance(t), ndims(t), dimension(t)
```

## A tensor of a material symmetry

Explained in [Structured tensors](@ref man-structured),
[Elastic moduli](@ref man-elastic-moduli) and
[Projection and symmetry detection](@ref man-projection); the classes in
[Isotropic tensors](@ref th-isotropic), [The Walpole basis](@ref th-walpole),
[Orthotropy](@ref th-orthotropy) and [Cubic symmetry](@ref th-cubic); every
function in the API pages [Structured tensors](structured.md),
[Walpole and orthotropy](walpole.md), [Cubic symmetry](cubic.md) and
[Projection](projection.md).

```@example essentials
ℂ = iso_stiffness(60.0, 24.0)          # bulk and shear moduli
coefficients(ℂ), bulk_shear(ℂ)
```

| To | Call |
| :--- | :--- |
| build an isotropic tensor, the identities and projectors | [`TensISO`](@ref), [`tens_Id2`](@ref), [`tens_Id4`](@ref), [`tens_J4`](@ref), [`tens_K4`](@ref) |
| build an isotropic stiffness or compliance from two moduli | [`iso_stiffness`](@ref), [`iso_compliance`](@ref) |
| read two moduli of an isotropic stiffness | [`bulk_shear`](@ref), [`young_poisson`](@ref) ([Elastic moduli](@ref man-elastic-moduli)) |
| build a transversely isotropic, orthotropic or cubic tensor | [`TensTI`](@ref), [`TensOrtho`](@ref), [`TensCubic`](@ref) |
| build one from engineering constants, and read them | [`ti_from_constants`](@ref), [`ti_constants`](@ref) |
| read the coefficients of the tensor on the basis of its class | [`coefficients`](@ref) |
| read its axis, its frame, the name of its class | [`axis`](@ref), [`frame`](@ref), [`symmetry`](@ref) |
| ask whether a tensor has a symmetry | [`isisotropic`](@ref), [`istransverselyisotropic`](@ref), [`isorthotropic`](@ref), [`iscubic`](@ref) |
| project a tensor on a class, or find its closest class | [`project`](@ref), [`best_sym_tens`](@ref) |

## A basis

Explained in [Bases](@ref man-bases) and
[Bases and variance](@ref th-bases-variance); the angles of a rotated basis in
[Rotations and Euler angles](@ref th-rotations); every function in
[the API of the bases](bases.md).

```@example essentials
basis_vectors(ℬ, 1), isorthonormal(ℬ)
```

| To | Call |
| :--- | :--- |
| build a basis | [`CanonicalBasis`](@ref), [`RotatedBasis`](@ref), [`OrthogonalBasis`](@ref), [`Basis`](@ref) |
| read its vectors, its metric, its angles | [`basis_vectors`](@ref), [`metric`](@ref), [`angles`](@ref) |
| ask whether it is orthogonal, orthonormal | [`isorthogonal`](@ref), [`isorthonormal`](@ref) |

## A coordinate system

Explained in [Charts, coordinate systems and surfaces](@ref man-coordinates-overview),
[Coordinate systems (symbolic)](@ref man-coorsystems) and
[Curvilinear differential calculus](@ref th-curvilinear); every function in
[the API of the coordinate systems](coorsystems.md).

```@example essentials
S = coorsys_spherical(PointwiseGeometry)         # coordinates (θ, φ, r)
laplacian(x -> x[3]^2, S)([0.8, 2.0, 1.5])       # Δ r² = 6
```

| To | Call |
| :--- | :--- |
| build a coordinate system | [`coorsys_cartesian`](@ref), [`coorsys_polar`](@ref), [`coorsys_cylindrical`](@ref), [`coorsys_spherical`](@ref) |
| read its coordinates, its position vector | [`coordinates`](@ref), [`position_vector`](@ref) |
| read its unit vectors, its natural vectors | [`unit_vectors`](@ref), [`natural_vectors`](@ref) |
| read its Lamé coefficients, its Christoffel symbols | [`lame_coefficients`](@ref), [`christoffel`](@ref) |
| differentiate a field | [`grad`](@ref), [`symgrad`](@ref), [`divergence`](@ref), [`curl`](@ref), [`laplacian`](@ref), [`hess`](@ref) |

`coorsys_spherical(PointwiseGeometry)` computes at a point, by automatic
differentiation ([Coordinate systems (numerical)](@ref man-coorsystems-num),
[its API](coorsystems_num.md)); without argument, the system is symbolic and
the same functions return expressions.

## A chart

Explained in [Charts and coordinate conversions](@ref man-charts) and
[Changes of coordinates](@ref th-coordinate-changes); every function in
[the API of the charts](charts.md).

```@example essentials
coords_to_cartesian(SphericalChart(), [π / 2, 0.0, 2.0])    # (θ, φ, r)
```

| To | Call |
| :--- | :--- |
| name a system of coordinates | [`SphericalChart`](@ref), [`CylindricalChart`](@ref), [`PolarChart`](@ref), [`ProlateSpheroidalChart`](@ref), [`OblateSpheroidalChart`](@ref) |
| convert coordinates | [`coords_to_cartesian`](@ref), [`cartesian_to_coords`](@ref), [`change_coords`](@ref) |

## A surface

Explained in [Submanifolds](@ref man-submanifolds) and
[Submanifolds](@ref th-submanifolds) of the theory; every function in
[the API of the surfaces](submanifold.md).

| To | Call |
| :--- | :--- |
| build a surface from its parametrization | [`Submanifold`](@ref) |
| read its normal, its metric, its curvature | [`normal`](@ref), [`submetric`](@ref), [`curvature`](@ref) |

## From the Julia prompt

`?components` prints the description of a function. `methodswith` lists what
applies to an object: here, the exported functions that accept the tensor `t`.

```@example essentials
using InteractiveUtils
found = unique(m.name for m in methodswith(typeof(t), TensND; supertypes = true))
found = sort!(filter(in(names(TensND)), found))
println(length(found), " functions, among which ", join(found[10:21], ", "))
```

`TensND.` followed by the tabulation key lists every name of the package, and
`apropos("Kelvin-Mandel")` those whose description holds these words.
[Getting started](@ref man-getting-started) then shows these functions at work.
