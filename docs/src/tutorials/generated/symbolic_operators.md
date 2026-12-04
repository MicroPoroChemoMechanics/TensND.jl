```@meta
EditURL = "../../../../scripts/10_symbolic_operators.jl"
```

# [Differential operators, symbolically](@id tut-symbolic-operators)

!!! tip "See also"
    **Theory**: [Curvilinear differential calculus](@ref th-curvilinear) · [Classical coordinate systems](@ref th-predefined-systems)

    **Manual**: [Charts, coordinate systems and surfaces](@ref man-coordinates-overview) · [Coordinate systems (symbolic)](@ref man-coorsystems) · [Coordinate systems (numerical)](@ref man-coorsystems-num) · [Charts and coordinate conversions](@ref man-charts) · [Symbolic and numeric](@ref man-symbolic-numeric) · [Elastic moduli](@ref man-elastic-moduli)

    **Tutorials**: [Christoffel symbols](@ref tut-christoffel) · [Differential operators, numerically](@ref tut-numerical-operators) · [Classical identities of the differential operators](@ref tut-operator-identities) · [The operators in the classical systems](@ref tut-operators-catalog) · [Differentiation and interoperability](@ref tut-ad-interop) · [Performance of the structured types](@ref tut-performance) · [The elastic sphere, solved symbolically](@ref tut-sphere-problems)

The operators of [Curvilinear differential calculus](@ref th-curvilinear)
— `grad`, `symgrad`, `divergence`, `curl`, `laplacian`, `hess` — applied in polar, cylindrical
and spherical coordinates, with exact SymPy derivatives. The results are
closed-form expressions, valid everywhere, not values at a point.

The definitions, once:

```math
\begin{aligned}
\mathrm{grad}(t)&=\sum_i\partial_i t\otimes\underline{a}^i,\\
\mathrm{grad}^{\mathrm{s}}(t)&=\sum_i\partial_i t\stackrel{s}{\otimes}\underline{a}^i,\\
\mathrm{div}(t)&=\sum_i\partial_i t\cdot\underline{a}^i,\\
\underline{\mathrm{curl}}\,\underline{v}&=-\boldsymbol{\varepsilon}:\mathrm{grad}\,\underline{v} .
\end{aligned}
```

````@example symbolic_operators
using TensND
using LinearAlgebra
using SymPyPythonCall
````

## Setting a default coordinate system

[`@set_coorsys`](@ref) makes a system the default, so the operators can be
called with one argument.

````@example symbolic_operators
Polar = coorsys_polar()
r, θ = coordinates(Polar)
𝐞ʳ, 𝐞ᶿ = unit_vectors(Polar)
@set_coorsys Polar
````

## The polar Laplacian

Applied to an arbitrary function, `laplacian` reproduces the textbook operator
``\partial_{rr}f+\tfrac{1}{r}\partial_r f+\tfrac{1}{r^2}\partial_{\theta\theta}f``:

````@example symbolic_operators
f = SymFunction("f", real = true)(r, θ)
laplacian(f)
````

Harmonic functions in the plane are ``r^n\cos n\theta`` and ``r^n\sin n\theta``;
their Laplacian vanishes identically for **symbolic** ``n``:

````@example symbolic_operators
n = symbols("n", integer = true)
simplify(laplacian(r^n * cos(n * θ)))
````

while a mismatched pair of exponents does not vanish, and the residual is the
familiar ``(n^2-m^2)r^{n-2}``:

````@example symbolic_operators
m = symbols("m", integer = true)
simplify(laplacian(r^n * sin(m * θ)) / (r^(n - 2) * sin(m * θ)))
````

## The Hessian

``\mathrm{Hess}=\mathrm{grad}\circ\mathrm{grad}``, and its trace is the
Laplacian:

````@example symbolic_operators
H = simplify(hess(r^n))
````

````@example symbolic_operators
simplify(tr(H) - laplacian(r^n))
````

## Cylindrical coordinates: an axisymmetric strain tensor

`symgrad` applied to a displacement field is directly the linearized strain
tensor. For an axisymmetric field ``\underline{\xi}(r,z)=\xi^r\underline{e}^r
+\xi^z\underline{e}^z``, the hoop strain ``\varepsilon_{\theta\theta}=\xi^r/r``
appears from the Christoffel terms alone — there is no ``\theta`` derivative
anywhere in the field.

````@example symbolic_operators
Cylindrical = coorsys_cylindrical()
rc, θc, zc = coordinates(Cylindrical)
𝐞ʳᶜ, 𝐞ᶿᶜ, 𝐞ᶻᶜ = unit_vectors(Cylindrical)
@set_coorsys Cylindrical

ξʳ = SymFunction("ξʳ", real = true)(rc, zc)
ξᶻ = SymFunction("ξᶻ", real = true)(rc, zc)
𝛏 = ξʳ * 𝐞ʳᶜ + ξᶻ * 𝐞ᶻᶜ

𝛆 = tsimplify(symgrad(𝛏))
````

Read off the hoop component:

````@example symbolic_operators
components(𝛆)[2, 2]
````

## Cylindrical coordinates: the curl of two swirling flows

The curl is twice the local rotation of a field
([The curl](@ref th-curl)). A rigid rotation of angular velocity ``\omega``
about ``\underline{e}_z``, ``\underline{v}=\omega\,r\,\underline{e}_\theta``,
has the curl ``2\omega\,\underline{e}_z`` everywhere:

````@example symbolic_operators
ω = symbols("ω", real = true)
tsimplify(curl(ω * rc * 𝐞ᶿᶜ))
````

The vortex ``\underline{v}=\underline{e}_\theta/r`` also turns about the axis,
yet its curl vanishes off the axis: each element of fluid travels round the
circle without rotating on itself.

````@example symbolic_operators
tsimplify(curl(𝐞ᶿᶜ / rc))
````

## Spherical coordinates

Recall the unusual ordering ``(\theta,\varphi,r)``, chosen so that
``\theta=\varphi=0`` gives the canonical basis in the canonical order.

````@example symbolic_operators
Spherical = coorsys_spherical()
θs, ϕs, rs = coordinates(Spherical)
𝐞ᶿ, 𝐞ᵠ, 𝐞ʳˢ = unit_vectors(Spherical)
@set_coorsys Spherical

coordinates(Spherical), lame_coefficients(Spherical)
````

The gradient of the radius is the radial unit vector, and the divergence of
that vector is ``2/r``:

````@example symbolic_operators
tsimplify(grad(rs)), tsimplify(divergence(𝐞ʳˢ))
````

The gradient of ``\underline{e}^r`` is the transverse projector divided by
``r`` — the relation that makes a sphere's curvature ``-1/r``, see
[Submanifolds](@ref th-submanifolds):

````@example symbolic_operators
tsimplify(grad(𝐞ʳˢ) - (𝐞ᶿ ⊗ 𝐞ᶿ + 𝐞ᵠ ⊗ 𝐞ᵠ) / rs)
````

``1/r`` is the kernel of the three-dimensional Laplace equation:

````@example symbolic_operators
tsimplify(laplacian(1 / rs))
````

## Radial equilibrium of a spherical stress state

A diagonal stress field in the spherical frame. Its divergence gives the
equilibrium equation of a spherically symmetric problem — the ``2(\sigma^{rr}
-\sigma^{\theta\theta})/r`` term coming entirely from the connection.

````@example symbolic_operators
σʳʳ = SymFunction("σʳʳ", real = true)(rs)
σᶿᶿ = SymFunction("σᶿᶿ", real = true)(rs)
σᵠᵠ = SymFunction("σᵠᵠ", real = true)(rs)
𝛔 = σʳʳ * 𝐞ʳˢ ⊗ 𝐞ʳˢ + σᶿᶿ * 𝐞ᶿ ⊗ 𝐞ᶿ + σᵠᵠ * 𝐞ᵠ ⊗ 𝐞ᵠ

simplify(divergence(𝛔))
````

## Index placement is a convention

`grad` appends the derivative index **on the right**, so
``(\nabla\underline{v})_{ij}=\partial_j v_i``, and `divergence` contracts the **last**
index, ``(\mathrm{div}\,\boldsymbol{\sigma})_i=\partial_j\sigma_{ij}``. In
Cartesian coordinates, where all Christoffel symbols vanish, this is easy to
read off:

````@example symbolic_operators
Cartesian = coorsys_cartesian()
X = coordinates(Cartesian)
E = unit_vectors(Cartesian)
@set_coorsys Cartesian

v = sum(SymFunction("v$i", real = true)(X...) * E[i] for i in 1:3)
Gv = components(grad(v))

(Gv[1, 2], diff(SymFunction("v1", real = true)(X...), X[2]))
````

The ``(1,2)`` entry is ``\partial_y v_1``, not ``\partial_x v_2``. A library
using the opposite convention differs by a transpose.

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

