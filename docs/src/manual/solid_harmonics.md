# [Solid harmonics and the Lamé solutions](@id man-solid-harmonics)

!!! info "See also"
    **Theory**: [Solid harmonics, vector harmonics and the Lamé solutions](@ref th-solid-harmonics), [Ellipsoidal harmonics](@ref th-ellipsoidal-harmonics) · **API**: [Solid harmonics](@ref api-solid-harmonics), [Ellipsoidal harmonics](@ref api-ellipsoidal-harmonics)

The complex solid harmonics expand a harmonic field about a point; the vector
harmonics and the solutions of the Lamé equation built on them expand the
displacement of an isotropic elastic solid. This page computes them, translates
them from one center to another (a decaying field to regular ones or to
decaying ones, a regular field to regular ones) and sums them over a periodic
array.

## Tables of harmonics at a point

[`regular_solid_harmonics`](@ref) and [`irregular_solid_harmonics`](@ref)
return a [`SolidHarmonicTable`](@ref) of all the harmonics of degree
``n \le N`` at a point, indexed by `[n, m]` with ``|m| \le n``:

```@example solid
using TensND, LinearAlgebra
x = [0.3, -0.7, 0.45]
y = regular_solid_harmonics(x, 2)
Y = irregular_solid_harmonics(x, 2)
(y[1, 0], y[1, 1], Y[1, 0] * norm(x)^3)       # x₃, (x₁ + i x₂)/2, x₃
```

An order beyond the degree reads as zero, and the negative orders follow from
the conjugates:

```@example solid
(y[1, 2], y[1, -1] ≈ -conj(y[1, 1]))
```

[`solid_harmonic_norm`](@ref) is the factor ``\sqrt{(n-m)!\,(n+m)!}`` that
scales the coefficients of an expansion; with a number type as first argument
it has the precision of that type:

```@example solid
(solid_harmonic_norm(3, 1), solid_harmonic_norm(BigFloat, 3, 1))
```

## From one center to another

A harmonic about one center is a sum of harmonics about another, whose
coefficients are harmonics of the vector ``\underline{R}`` that joins the two
centers ([theory](@ref th-solid-harmonics)).
[`solid_harmonic_translation`](@ref) returns the coefficient of the term of
degree `n` and order `m` in the expansion of the harmonic of degree `n′` and
order `m′`, from the table of the harmonics of ``\underline{R}``; the kind of
the expansion is its first argument. The function below sums the terms up to a
degree `N` on a table `t` of harmonics about the second center:

```@example solid
translated(kind, n′, m′, h, t, N) =
    sum(solid_harmonic_translation(kind, n′, n, m′, m, h) * t[n, m] for n in 0:N for m in -n:n)
nothing # hide
```

A [`RegularToRegular`](@ref) translation is a finite sum, which stops at the
degree of the harmonic and holds wherever the two points are:

```@example solid
R, r = [1.1, -0.6, 0.9], [0.4, 1.7, -0.8]
yR, yr = regular_solid_harmonics(R, 3), regular_solid_harmonics(r, 3)
abs(translated(RegularToRegular(), 3, 1, yR, yr, 3) / regular_solid_harmonics(r + R, 3)[3, 1] - 1)
```

Its coefficients are polynomials of the components of ``\underline{R}``, which
may be symbols: those of ``y_2^1`` on ``y_0^0``, ``y_1^0`` and ``y_2^0`` are
``y_2^1``, ``y_1^1`` and zero,

```@example solid
import Symbolics
Symbolics.@variables X Y Z
yS = regular_solid_harmonics([X, Y, Z], 2)
[solid_harmonic_translation(RegularToRegular(), 2, n, 1, 0, yS) for n in 0:2]
```

An [`IrregularToRegular`](@ref) translation expands a decaying harmonic on the
regular ones inside the sphere ``\|\underline{r}\| < \|\underline{R}\|``, with
decaying harmonics of ``\underline{R}`` as coefficients. The error of the
series truncated at the degree ``N`` decreases as
``(\|\underline{r}\|/\|\underline{R}\|)^N``, here ``0.17^N``:

```@example solid
r = [0.15, 0.2, -0.1]
exact = irregular_solid_harmonics(r + R, 2)[2, 1]
[abs(translated(IrregularToRegular(), 2, 1, irregular_solid_harmonics(R, N + 2), regular_solid_harmonics(r, N), N) / exact - 1)
    for N in (5, 10, 20)]
```

An [`IrregularToIrregular`](@ref) translation expands it on the decaying ones
outside the sphere ``\|\underline{r}\| > \|\underline{R}\|``, with regular
harmonics of ``\underline{R}`` as coefficients. The two points of the previous
example exchange their roles:

```@example solid
exact = irregular_solid_harmonics(R + r, 2)[2, 1]
[abs(translated(IrregularToIrregular(), 2, 1, regular_solid_harmonics(r, N), irregular_solid_harmonics(R, N), N) / exact - 1)
    for N in (5, 10, 20)]
```

## Vector harmonics and Lamé solutions

[`regular_vector_harmonic`](@ref) and [`irregular_vector_harmonic`](@ref) read
the vector harmonics of a family from a table that reaches the degree
``n + 1``; [`regular_lame_solution`](@ref) and
[`irregular_lame_solution`](@ref) give the displacements of an isotropic solid
of Poisson ratio ``\nu``. The lowest ones are the dilatation and the uniform
strains:

```@example solid
ν = 0.3
(regular_lame_solution(3, 0, 0, x, ν) ≈ (4ν - 2) / 3 * x,
 regular_lame_solution(1, 2, 0, x, ν) ≈ [-x[1] / 2, -x[2] / 2, x[3]])
```

The relations that define these fields
([Vector harmonics](@ref th-solid-harmonics)) are checked by the operators of a
pointwise Cartesian system ([Coordinate systems (numerical)](@ref man-coorsystems-num)),
on the real and imaginary parts of each complex field: the curl of
``\underline{Y}^{(3)}_{21}`` is ``\underline{Y}^{(2)}_{21}``,

```@example solid
Cart = coorsys_cartesian(PointwiseGeometry)
parts(f) = (v -> real(f(v)), v -> imag(f(v)))
Y3(v) = irregular_vector_harmonic(3, 2, 1, irregular_solid_harmonics(v, 3))
Y2(v) = irregular_vector_harmonic(2, 2, 1, irregular_solid_harmonics(v, 3))
[components(curl(f, Cart)(x)) for f in parts(Y3)] ≈ [g(x) for g in parts(Y2)]
```

and the Lamé solution ``\underline{U}^{(3)}_{21}`` solves the Lamé equation,
whose residual is at the level of rounding:

```@example solid
U(v) = irregular_lame_solution(3, 2, 1, v, ν)
lame(f) = 2(1 - ν) / (1 - 2ν) * components(grad(divergence(f, Cart), Cart)(x)) -
    components(curl(v -> components(curl(f, Cart)(v)), Cart)(x))
maximum(norm, lame.(parts(U)))
```

[`lame_solution_translation`](@ref) gives the coefficients that carry a Lamé
solution about one center to the Lamé solutions about another, for the same
three kinds, as the two parts ``(a, b)`` of an affine function
``a + 4(1-\nu)\,b`` of the Poisson ratio. The solution of family `i` expands
on the families `j ≤ i`:

```@example solid
function translated(kind, i, n′, m′, h, R, target, r, N)
    s = zeros(ComplexF64, 3)
    for j in 1:i, n in 0:N, m in -n:n
        a, b = lame_solution_translation(kind, i, j, n′, n, m′, m, h, R)
        iszero(a) && iszero(b) && continue          # a term absent from the sum
        s += (a + 4 * (1 - ν) * b) * target(j, n, m, r, ν)
    end
    return s
end
relerr(u, v) = norm(u - v) / norm(v)
nothing # hide
```

The regular solution ``\underline{u}^{(3)}_{21}`` is a finite sum of regular
solutions, up to the degree ``n' + 2``:

```@example solid
R, r = [1.1, -0.6, 0.9], [0.4, 1.7, -0.8]
relerr(translated(RegularToRegular(), 3, 2, 1, regular_solid_harmonics(R, 4), R, regular_lame_solution, r, 4),
    regular_lame_solution(3, 2, 1, r + R, ν))
```

The decaying solution ``\underline{U}^{(3)}_{21}`` is a series of regular
solutions near the second center, and a series of decaying ones far from it:

```@example solid
r, N = [0.15, 0.2, -0.1], 24
(relerr(translated(IrregularToRegular(), 3, 2, 1, irregular_solid_harmonics(R, N + 2), R, regular_lame_solution, r, N),
        irregular_lame_solution(3, 2, 1, r + R, ν)),
 relerr(translated(IrregularToIrregular(), 3, 2, 1, regular_solid_harmonics(r, N), r, irregular_lame_solution, R, N),
        irregular_lame_solution(3, 2, 1, R + r, ν)))
```

Without a kind, `lame_solution_translation(i, j, n′, n, m′, m, Y, R)` is the
coefficient of the series of regular solutions without its sign
``(-1)^{n+m}``, the form the periodic arrays below use.

## Periodic arrays

[`lattice_solid_harmonics`](@ref) sums the decaying harmonics over the images
of a source repeated on an orthogonal lattice. At the source itself, the
degree 0 of the simple cubic lattice of unit period is the constant of its
periodic potential:

```@example solid
S = lattice_solid_harmonics(zeros(3), (1.0, 1.0, 1.0), 4)
real(S[0, 0])
```

and the cubic symmetry leaves no harmonic of degree 2:

```@example solid
abs(S[2, 0]) < 1e-13
```

[`lattice_solid_biharmonics`](@ref) returns, with the same table, the sums
that the translation of the Lamé solutions needs over the images; with
`lame_solution_translation(i, j, n′, n, m′, m, Y, B)` the coefficients are
those of the sum of a solution over the array.

## [Ellipsoidal harmonics](@id man-ellipsoidal-harmonics)

Around a triaxial ellipsoid the harmonics separate in the coordinates of an
[`EllipsoidalChart`](@ref) ([theory](@ref th-ellipsoidal-harmonics)). For the
ellipsoid of semi-axes ``(1.3, 0.9, 0.5)``, ``h_2^2 = a_1^2 - a_3^2`` and
``h_3^2 = a_1^2 - a_2^2``; the three harmonics of degree 1 are the coordinates
up to constant factors:

```@example solid
a₁, a₂, a₃ = 1.3, 0.9, 0.5
chart = EllipsoidalChart(sqrt(a₁^2 - a₃^2), sqrt(a₁^2 - a₂^2))
K1, L1, M1 = lame_functions(chart, 1)
c = ellipsoidal_signed_coordinates(chart, x)
prod(first(lame_value(K1, c, i)) for i in 1:3) ≈ chart.h₂ * chart.h₃ * x[1]
```

The exterior harmonic of the same degree decays as the field of a dipole:

```@example solid
far = 300 .* [0.3, 0.5, -0.8]
cf = ellipsoidal_signed_coordinates(chart, far)
F = first(lame_second_kind(chart, K1, cf.ρ)) * first(lame_value(K1, cf, 2)) * first(lame_value(K1, cf, 3))
F / (chart.h₂ * chart.h₃ * far[1] / norm(far)^3)
```

### [Derivatives and extended precision](@id man-ellipsoidal-number-types)

The Lamé functions take the number type of the semi-focal distances
([theory](@ref th-lame-number-types)). At the degree 2 the first function of
the class K is ``E(x) = x^2 + c_1``, and the Lamé equation gives
``3c_1^2 + 2(h_2^2 + h_3^2)\,c_1 + h_2^2 h_3^2 = 0``, hence

```math
c_1 = -\frac{1}{3}\Big(h_2^2 + h_3^2 + \sqrt{h_2^4 - h_2^2 h_3^2 + h_3^4}\Big) ,
```

a reference for what follows:

```@example solid
c₁(h₂, h₃) = -(h₂^2 + h₃^2 + sqrt(h₂^4 - h₂^2 * h₃^2 + h₃^4)) / 3
lame_functions(chart, 2)[1].coefficients[2] ≈ c₁(chart.h₂, chart.h₃)
```

A dual number in a semi-focal distance gives the derivative of the separation
constant, of the coefficients and of everything computed from them:

```@example solid
using ForwardDiff
E₂(h₂) = lame_functions(EllipsoidalChart(h₂, chart.h₃), 2)[1]
ForwardDiff.derivative(h₂ -> E₂(h₂).coefficients[2], chart.h₂) ≈
    ForwardDiff.derivative(h₂ -> c₁(h₂, chart.h₃), chart.h₂)
```

```@example solid
ForwardDiff.derivative(h₂ -> first(lame_second_kind(EllipsoidalChart(h₂, chart.h₃), E₂(h₂), 1.7)), chart.h₂)
```

A chart in `BigFloat` gives the functions to the rounding of its precision
(256 bits by default, ``10^{-77}``):

```@example solid
big_chart = EllipsoidalChart(big(chart.h₂), big(chart.h₃))
abs(lame_functions(big_chart, 2)[1].coefficients[2] - c₁(big_chart.h₂, big_chart.h₃)) < 1e-75
```

In machine precision the separation constants lose digits as the degree
grows; the same chart in `BigFloat` measures it, here at the degree 12:

```@example solid
Δp = maximum(abs(E.p - Eᵦ.p) for (E, Eᵦ) in zip(lame_functions(chart, 12), lame_functions(big_chart, 12)))
round(Float64(Δp); sigdigits = 1)
```
