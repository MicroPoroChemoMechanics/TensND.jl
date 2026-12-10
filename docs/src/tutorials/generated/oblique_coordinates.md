```@meta
EditURL = "../../../../scripts/19_oblique_coordinates.jl"
```

# [Oblique coordinates](@id tut-oblique-coordinates)

!!! tip "See also"
    **Theory**: [Curvilinear differential calculus](@ref th-curvilinear) · [Bases and variance](@ref th-bases-variance)

    **Manual**: [Coordinate systems (symbolic)](@ref man-coorsystems) · [Coordinate systems (numerical)](@ref man-coorsystems-num)

    **Tutorials**: [Bases, variance and the metric](@ref tut-bases-variance)

Coordinates measured along axes that are not orthogonal: the simplest chart
whose natural basis is not orthonormal, and the one where covariant and
contravariant components first differ in a differential operator. This
tutorial builds such a chart from its position vector, checks the formulas of
[Oblique coordinates](@ref th-oblique-coordinates) symbolically and
numerically, then goes on to a chart that is both curved and oblique.

````@example oblique_coordinates
using TensND
using LinearAlgebra
using SymPyPythonCall
using ForwardDiff
````

## Two unit axes at an angle

In the plane, take the unit vectors ``\underline{a}_1=\underline{e}_1`` and
``\underline{a}_2=\cos\alpha\,\underline{e}_1+\sin\alpha\,\underline{e}_2``,
at the angle ``\alpha`` from each other, and the coordinates ``(x^1,x^2)`` of a
point along them, ``\underline{OM}=x^1\underline{a}_1+x^2\underline{a}_2``:

````@example oblique_coordinates
α = symbols("α", positive = true)
x¹, x² = symbols("x¹ x²", real = true)
A = [1 cos(α); 0 sin(α)]
OM = x¹ * Tens(A[:, 1]) + x² * Tens(A[:, 2])
Oblique = CoordinateSystem(OM, (x¹, x²));
nothing #hide
````

The natural basis is ``(\underline{a}_1,\underline{a}_2)`` at every point, and
its metric is that of [Bases and variance](@ref th-bases-variance):

````@example oblique_coordinates
ℬ = natural_basis(Oblique)
metric(ℬ, :cov)
````

````@example oblique_coordinates
tsimplify(metric(ℬ, :cont))
````

The axes are constant, so the Christoffel symbols vanish:

````@example oblique_coordinates
all(iszero, christoffel(Oblique))
````

## Gradient and Laplacian

A scalar field ``f(x^1,x^2)`` has the gradient
``\partial_if\,\underline{a}^i``: its covariant components in the natural
basis are the plain derivatives, its contravariant ones are raised by the
metric.

````@example oblique_coordinates
f = SymFunction("f", real = true)(x¹, x²)
∇f = grad(f, Oblique)
tsimplify(components(∇f, ℬ, (:cov,)))
````

````@example oblique_coordinates
tsimplify(components(∇f, ℬ, (:cont,)))
````

The Laplacian is ``g^{ij}\partial_i\partial_jf``. With unit axes,
``g^{11}=g^{22}=1/\sin^2\alpha`` and ``g^{12}=-\cos\alpha/\sin^2\alpha``:

````@example oblique_coordinates
Δf = laplacian(f, Oblique)
f₁₁, f₁₂, f₂₂ = diff(f, x¹, 2), diff(f, x¹, x²), diff(f, x², 2)
simplify(Δf - (f₁₁ - 2cos(α) * f₁₂ + f₂₂) / sin(α)^2)
````

At ``\alpha=\pi/2`` it is the Laplacian of an orthonormal frame:

````@example oblique_coordinates
simplify(subs(Δf, α => PI / 2))
````

## Divergence and curl

A vector field written in the natural basis,
``\underline{v}=v^1\underline{a}_1+v^2\underline{a}_2``, has the divergence
``\partial_iv^i``, with no term from the metric:

````@example oblique_coordinates
v¹ = SymFunction("v¹", real = true)(x¹, x²)
v² = SymFunction("v²", real = true)(x¹, x²)
v = v¹ * Tens(A[:, 1]) + v² * Tens(A[:, 2])
simplify(divergence(v, Oblique) - (diff(v¹, x¹) + diff(v², x²)))
````

The curl uses the covariant components ``v_k=g_{kj}v^j`` and the area
``J=\det[\underline{a}_1\ \underline{a}_2]=\sin\alpha``:

````@example oblique_coordinates
g = metric(ℬ, :cov)
v₁, v₂ = g * [v¹, v²]
simplify(curl(v, Oblique) - (diff(v₂, x¹) - diff(v₁, x²)) / sin(α))
````

## The same chart, numerically

The pointwise geometry builds the chart from the position vector as a
function, at ``\alpha=\pi/3``. Its operators take a field as a function of the
coordinates and return a function of the point:

````@example oblique_coordinates
αₙ = π / 3
Aₙ = [1 cos(αₙ); 0 sin(αₙ)]
Obliqueₙ = CoordinateSystem(x -> Aₙ * x, 2)
F(x) = x[1]^3 * x[2] + sin(x[2])
x₀ = [0.4, -0.3]
H = ForwardDiff.hessian(F, x₀)
laplacian(F, Obliqueₙ)(x₀) - sum(inv(transpose(Aₙ) * Aₙ) .* H)
````

The exact chart, evaluated at the same point, gives the same value:

````@example oblique_coordinates
Fs = x¹^3 * x² + sin(x²)
at = (α => PI / 3, x¹ => 0.4, x² => -0.3)
Δ_exact = Float64(N(subs(laplacian(Fs, Oblique), at...)))
Δ_exact, laplacian(F, Obliqueₙ)(x₀)
````

The normalized basis of a pointwise oblique chart is a general `Basis`, of unit
vectors that are not orthogonal:

````@example oblique_coordinates
ℬₙ = normalized_basis(Obliqueₙ, x₀)
typeof(ℬₙ)
````

````@example oblique_coordinates
metric(ℬₙ, :cov)
````

## A curved oblique chart

Shearing the cylindrical coordinates makes a chart whose natural vectors are
neither constant nor orthogonal:
``\underline{OM}=(r\cos\theta,\ r\sin\theta+z/2,\ z)``. A field given in
Cartesian coordinates has, at the image point, the Laplacian and the curl of
Cartesian calculus, which the operators of the chart must return:

````@example oblique_coordinates
OMc(q) = [q[1] * cos(q[2]), q[1] * sin(q[2]) + q[3] / 2, q[3]]
Sheared = CoordinateSystem(OMc, 3)
q₀ = [1.3, π / 4, -0.4]
X₀ = OMc(q₀)
G(X) = X[1]^2 * X[2] + X[3] * sin(X[1])
ΔG = tr(ForwardDiff.hessian(G, X₀))
laplacian(q -> G(OMc(q)), Sheared)(q₀) - ΔG
````

A vector field is given by its components on the unit vectors of the chart,
contravariant:

````@example oblique_coordinates
V(X) = [X[2] * X[3], X[1]^2, X[1] * X[2]]
function unit_frame(q)
    # the columns of the Jacobian are the natural vectors
    J = ForwardDiff.jacobian(OMc, q)
    return J ./ transpose(norm.(eachcol(J)))
end
v_chart(q) = unit_frame(q) \ V(OMc(q))
∇V = ForwardDiff.jacobian(V, X₀)
curl_cartesian = [
    ∇V[3, 2] - ∇V[2, 3],
    ∇V[1, 3] - ∇V[3, 1],
    ∇V[2, 1] - ∇V[1, 2],
]
canonical_components(curl(v_chart, Sheared)(q₀)) - curl_cartesian
````

The divergence follows the Voss–Weyl form ``(1/J)\,\partial_i(Jv^i)`` of
[Oblique coordinates](@ref th-oblique-coordinates), with no orthogonality
assumed:

````@example oblique_coordinates
divergence(v_chart, Sheared)(q₀) - tr(∇V)
````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

