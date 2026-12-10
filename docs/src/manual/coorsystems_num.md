# [Coordinate systems (numerical)](@id man-coorsystems-num)

!!! tip "See also"
    **Theory**: [Curvilinear differential calculus](@ref th-curvilinear) · [Classical coordinate systems](@ref th-predefined-systems) · [Bases and variance](@ref th-bases-variance)

    **Manual**: [Charts, coordinate systems and surfaces](@ref man-coordinates-overview) · [Coordinate systems (symbolic)](@ref man-coorsystems) · [Charts and coordinate conversions](@ref man-charts) · [Tensors](@ref man-tensors)

    **Tutorials**: [Differential operators, symbolically](@ref tut-symbolic-operators) · [Christoffel symbols](@ref tut-christoffel) · [Differential operators, numerically](@ref tut-numerical-operators) · [Classical identities of the differential operators](@ref tut-operator-identities) · [The operators in the classical systems](@ref tut-operators-catalog) · [Oblique coordinates](@ref tut-oblique-coordinates) · [Bases, variance and the metric](@ref tut-bases-variance)

The same operators as in [Coordinate systems](@ref man-coorsystems), with
derivatives taken by automatic differentiation instead of SymPy. No symbolic
setup, constant cost per point, and results are numbers rather than formulas.

## The key difference: operators return functions

A pointwise [`CoordinateSystem`](@ref) operator takes a **field** — an ordinary Julia
function of the coordinate vector — and returns a **function**, which is then
called at a point. The field receives the coordinates as a static vector
(`SVector`), which it indexes as any vector, so that the derivatives and the
type of the result are known to the compiler:

```@example csn
using TensND

CS = coorsys_spherical(PointwiseGeometry)
x₀ = [π / 4, π / 3, 3.0]          # (θ, φ, r)

laplacian(x -> x[3]^3, CS)(x₀)      # ∇²(r³) = 12 r
```

```@example csn
12 * x₀[3]
```

## Predefined systems

| Constructor | Coordinates |
| :--- | :--- |
| [`coorsys_cartesian`](@ref)`(PointwiseGeometry)` | ``(x,y,z)`` |
| [`coorsys_cartesian`](@ref)`(PointwiseGeometry, Val(d))` | ``(x_1,\ldots,x_d)``, any dimension |
| [`coorsys_polar`](@ref)`(PointwiseGeometry)` | ``(r,\theta)`` |
| [`coorsys_cylindrical`](@ref)`(PointwiseGeometry)` | ``(r,\theta,z)`` |
| [`coorsys_spherical`](@ref)`(PointwiseGeometry)` | ``(\theta,\varphi,r)`` |

The coordinate ordering matches the symbolic systems exactly, spherical
included.

## In two dimensions

The Cartesian system of the plane is `coorsys_cartesian(PointwiseGeometry, Val(2))`,
and the polar one `coorsys_polar(PointwiseGeometry)`; a field is a function of
the vector of the two coordinates.

```@example csn
Plane = coorsys_cartesian(PointwiseGeometry, Val(2))
u = x -> x[1]^3 * x[2]
laplacian(u, Plane)([1.0, 2.0]), components(grad(u, Plane)([1.0, 2.0]))
```

```@example csn
laplacian(x -> x[1]^2, coorsys_polar(PointwiseGeometry))([2.0, 0.3])      # the Laplacian of r² is 4
```

See [Two dimensions, and any dimension](@ref man-dimensions) for the whole of
what is built in the plane and beyond.

## The curl of a vector field

A vector field is a function returning its components in the normalized basis
at the point; [`curl`](@ref) returns a function whose value is a vector in that
basis in dimension 3, a number in the plane. The rigid rotation of rate
``\omega`` about ``\underline{e}_3``, ``\omega\,r\sin\theta\,\underline{e}_\varphi``, has
the uniform curl ``2\omega\,\underline{e}_3``:

```@example csn
ω = 0.5
v = x -> [0.0, ω * x[3] * sin(x[1]), 0.0]        # (v_θ, v_φ, v_r)
w = curl(v, CS)(x₀)
components(w), 2ω .* [-sin(x₀[1]), 0.0, cos(x₀[1])]
```

The formula on which it rests, without Christoffel symbols, is on
[The curl](@ref th-curl); [`skewgrad`](@ref) returns the skew part of the
gradient, in any dimension.

## A custom system needs only a position map

```julia
CoordinateSystem(OM_func, dim)
CoordinateSystem(OM_func, dim, T)
```

`OM_func` maps a coordinate vector to the position vector and must be
differentiable — nothing else is required. The Lamé coefficients, the unit
vectors of the normalized frame and the Christoffel symbols are all derived by
`ForwardDiff`. The chart need not be orthogonal: the normalized basis is then a
general [`Basis`](@ref), and the operators use its metric
([Oblique coordinates](@ref th-oblique-coordinates)).

```@example csn
a = 2.0
CS_ell = CoordinateSystem(x -> [a * cosh(x[1]) * cos(x[2]), a * sinh(x[1]) * sin(x[2])], 2)
x_ell = [1.0, 0.8]

lame_coefficients(CS_ell, x_ell), a * sqrt(sinh(x_ell[1])^2 + sin(x_ell[2])^2)
```

```@example csn
laplacian(x -> cosh(x[1]) * cos(x[2]), CS_ell)(x_ell)   # harmonic ⟹ 0
```

Oblique axes at ``\pi/3``: the Laplacian is ``g^{ij}\partial_i\partial_jf``,
with the metric of the axes, and the normalized basis is not orthonormal.

```@example csn
A = [1 cos(π / 3); 0 sin(π / 3)]
CS_obl = CoordinateSystem(x -> A * x, 2)
x_obl = [0.4, -0.3]
H = [2x_obl[2] 2x_obl[1]; 2x_obl[1] 0]          # Hessian of x₁²x₂
laplacian(x -> x[1]^2 * x[2], CS_obl)(x_obl), sum(inv(A' * A) .* H)
```

```@example csn
metric(normalized_basis(CS_obl, x_obl), :cov)
```

The tutorial [Oblique coordinates](@ref tut-oblique-coordinates) takes the
same chart symbolically, then a chart both curved and oblique.

## Pointwise accessors

Every accessor takes the point as an extra argument, because the geometry is
stored as closures rather than expressions:

| Symbolic | Numerical |
| :--- | :--- |
| `lame_coefficients(CS)` | [`lame_coefficients`](@ref)`(CS, x₀)` |
| `christoffel(CS)` | [`christoffel`](@ref)`(CS, x₀)` |
| `normalized_basis(CS)` | [`normalized_basis`](@ref)`(CS, x₀)` |
| `natural_basis(CS)` | [`natural_basis`](@ref)`(CS, x₀)` |
| `unit_vectors(CS, i)` | [`unit_vectors`](@ref)`(CS, x₀, i)` |
| `natural_vectors(CS, i, var)` | [`natural_vectors`](@ref)`(CS, x₀, i, var)` |

The Christoffel array uses the same convention as the symbolic approach,
``\Gamma[i,j,k]=\Gamma^k_{ij}``.

```@example csn
round.(christoffel(coorsys_spherical(PointwiseGeometry), [0.7, 1.1, 2.3])[1, 1, 3], digits = 10)
```

## Composing with `ForwardDiff`

The operators are built on `ForwardDiff` and compose with it in **both**
directions — with respect to the evaluation point, and with respect to a
parameter carried by the field:

```@example csn2
using TensND, ForwardDiff

CS = coorsys_spherical(PointwiseGeometry)
x₀ = [0.7, 1.1, 2.3]

ForwardDiff.gradient(x -> laplacian(y -> y[3]^3, CS)(x), x₀)   # ∇(12r)
```

```@example csn2
ForwardDiff.derivative(α -> laplacian(x -> α * x[3]^2, CS)(x₀), 3.0)   # ∇²(αr²) = 6α
```

```@example csn2
# d/dω of the curl of the rotation ω r sinθ e_φ: the vector 2 e₃ in the spherical basis
ForwardDiff.derivative(ω -> components(curl(x -> [0, ω * x[3] * sin(x[1]), 0], CS)(x₀)), 0.5)
```

This makes a sensitivity analysis of a field problem a one-liner: wrap the
computation in a function of the parameter and differentiate.

## Choosing between the two approaches

| | [`CoordinateSystem`](@ref) | the pointwise [`CoordinateSystem`](@ref) |
| :--- | :--- | :--- |
| derivatives | exact, symbolic | machine precision, AD |
| result | a formula, valid everywhere | a number, at one point |
| cost | grows with expression size | constant per point |
| needs | a symbolic ``\underline{OM}`` | any differentiable `OM(x)` |
| best for | deriving closed forms | field evaluation, sweeps, gradients |

The two agree wherever both apply, which is checked in
[Christoffel symbols](@ref tut-christoffel).
