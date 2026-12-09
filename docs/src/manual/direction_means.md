# [Means over directions](@id man-direction-means)

!!! tip "See also"
    **Theory**: [Isotropic tensors](@ref th-isotropic) · [Tensor algebra](@ref th-tensor-algebra)

    **Manual**: [Projection and symmetry detection](@ref man-projection) · [Tensors](@ref man-tensors) · [Coordinate systems (numerical)](@ref man-coorsystems-num)

Orientation averages, Hill tensors and Green operators are means of a function
of a unit vector ``\underline{\xi}`` over the directions of the plane or of
space. [`circle_mean`](@ref) and [`sphere_mean`](@ref) compute them by
quadrature; the function receives the direction as a tensor of order 1 and
returns a number or a tensor of any order.

```math
\langle f\rangle_{\mathcal{C}}=\frac{1}{2\pi}\int_0^{2\pi}f(\underline{\xi}(\varphi))\,\mathrm{d}\varphi,
\qquad
\langle f\rangle_{\mathcal{S}}=\frac{1}{4\pi}\int_{\|\underline{\xi}\|=1}f(\underline{\xi})\,\mathrm{d}S,
```

with ``\underline{\xi}=\cos\varphi\,\underline{e}_1+\sin\varphi\,\underline{e}_2``
on the circle and
``\underline{\xi}=\sin\theta\,(\cos\varphi\,\underline{e}_1+\sin\varphi\,\underline{e}_2)+\cos\theta\,\underline{e}_3``
on the sphere. The rule is the trapezoidal rule in ``\varphi`` and, on the
sphere, Gauss–Legendre in ``\cos\theta``. It is exact on the polynomials of
``\underline{\xi}`` of degree up to ``2\,\mathtt{nodes}-1`` (and below
`azimuth`), and the error on a periodic analytic integrand decreases
geometrically with the number of nodes.

## Moments of the direction

The mean of ``\underline{\xi}\otimes\underline{\xi}`` is ``\boldsymbol{1}/d`` in
dimension ``d``, and that of the fourth power on the sphere is
``(\boldsymbol{1}\otimes\boldsymbol{1}+2\,\mathbb{I})/15``:

```@example means
using TensND, Tensors, LinearAlgebra

𝟏, 𝕀 = tens_Id2(), tens_Id4()
m₂ = sphere_mean(ξ -> ξ ⊗ ξ)
m₄ = sphere_mean(ξ -> ξ ⊗ ξ ⊗ ξ ⊗ ξ)
m₂ ≈ 𝟏 / 3, canonical_components(m₄) ≈ canonical_components((𝟏 ⊗ 𝟏 + 2 * 𝕀) / 15)
```

In the plane the same call is `circle_mean`, with the identity of the plane:

```@example means
circle_mean(ξ -> ξ ⊗ ξ) ≈ tens_Id2(Val(2)) / 2
```

## Scalar integrands, and the number of nodes

``\langle 1/(1+\kappa\,\xi_3^2)\rangle_{\mathcal{S}}=\arctan\sqrt\kappa/\sqrt\kappa``
on the sphere and
``\langle 1/(1+\kappa\,\xi_2^2)\rangle_{\mathcal{C}}=1/\sqrt{1+\kappa}`` on the
circle. `nodes` is the number of nodes of the rule, `T` the floating-point
type of the nodes (`BigFloat` for a reference):

```@example means
κ = 3.0
g₃ = ξ -> 1 / (1 + κ * components(ξ)[3]^2)
g₂ = ξ -> 1 / (1 + κ * components(ξ)[2]^2)
(
    sphere_mean(g₃; nodes = 40) ≈ atan(sqrt(κ)) / sqrt(κ),
    circle_mean(g₂; nodes = 64) ≈ 1 / sqrt(1 + κ),
    isapprox(sphere_mean(g₃; nodes = 80, T = BigFloat), atan(sqrt(big(κ))) / sqrt(big(κ)); rtol = 1.0e-25),
)
```

## Even functions

When ``f(-\underline{\xi})=f(\underline{\xi})``, `even = true` evaluates it on
half the directions and gives the result of the full rule with twice the
azimuth steps:

```@example means
f = ξ -> exp(ξ ⋅ (TensOrtho{2}(1.0, 2.0, 3.0, CanonicalBasis{3, Float64}()) ⋅ ξ))
isapprox(sphere_mean(f; even = true), sphere_mean(f); rtol = 1.0e-14)
```

## Average over the rotations

The mean of the rotated copies of a tensor over the sphere of directions is its
isotropic part. For a transversely isotropic tensor, whose axis is the direction
``\underline{\xi}``, it is [`isotropify`](@ref), the exact average over the
rotations ([Projection and symmetry detection](@ref man-projection)), which
needs no quadrature:

```@example means
ℂ = TensTI{4}(12.0, 13.0, 3.5, 7.0, 4.0, [0.0, 0.0, 1.0])
axisym = ξ -> TensTI{4}(coefficients(ℂ)..., components(ξ))
isapprox(canonical_components(sphere_mean(axisym)), canonical_components(isotropify(ℂ)); rtol = 1.0e-12)
```

## Derivatives and symbols

The integrand may carry `ForwardDiff` duals or symbols
([Coordinate systems (numerical)](@ref man-coorsystems-num) for the
differentiation of fields). The nodes are floating-point numbers, so a symbolic
factor passes through and is multiplied by the weight to rounding:

```@example means
using ForwardDiff
h(κ) = sphere_mean(ξ -> 1 / (1 + κ * components(ξ)[3]^2); nodes = 40)
dh(κ) = (1 / (1 + κ) - atan(sqrt(κ)) / sqrt(κ)) / (2κ)     # derivative of arctan(√κ)/√κ
ForwardDiff.derivative(h, 3.0) ≈ dh(3.0)
```

```@example means
using SymPyPythonCall
a = symbols("a", real = true)
Float64(simplify(sphere_mean(ξ -> a * components(ξ)[3]^2) / a)) ≈ 1 / 3
```
