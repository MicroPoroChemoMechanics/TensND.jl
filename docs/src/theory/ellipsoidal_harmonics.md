# [Ellipsoidal harmonics](@id th-ellipsoidal-harmonics)

This page defines the harmonics that separate in the coordinates of an
[`EllipsoidalChart`](@ref): the Lamé functions of the first and second kinds
and the products they form [dassios2012](@cite). They expand a harmonic field
inside and outside a triaxial ellipsoid, as the
[spheroidal harmonics](@ref th-spheroidal-harmonics) do for a spheroid.

## 1. Lamé functions

Let ``h_2 > h_3 > 0`` be the semi-focal distances of the chart,
``h_1^2 = h_2^2 - h_3^2``, and ``(\rho, \mu, \nu)`` the coordinates of a point,
``\nu^2 \le h_3^2 \le \mu^2 \le h_2^2 \le \rho^2``. A harmonic function separates
as ``E(\rho)\,E(\mu)\,E(\nu)``, ``E`` a Lamé function of degree ``n``: a solution of

```math
(x^2 - h_3^2)(x^2 - h_2^2)\,E'' + x\,(2x^2 - h_3^2 - h_2^2)\,E'
  + \big[(h_3^2 + h_2^2)\,p - n(n+1)\,x^2\big]\,E = 0
```

of the form ``\psi(x)\,P(x)``, with ``P`` a polynomial of the powers of one
parity and ``\psi`` one of ``1``, ``\sqrt{|x^2 - h_3^2|}``,
``\sqrt{|x^2 - h_2^2|}`` and their product: the classes K, L, M and N. Writing
``P = \sum_k c_k\,x^{d-2k}``, ``d`` the degree of ``P``, turns the equation into a
three-term recurrence on the ``c_k``; the recurrence stops at ``k = \lfloor d/2\rfloor``
only for the values of ``p`` that are the eigenvalues of a tridiagonal matrix.
Each class gives as many functions as its matrix has eigenvalues, ``2n + 1``
in all, normalized by ``c_0 = 1``; [`lame_functions`](@ref) returns them in the
number type of ``h_2`` and ``h_3`` ([section 3](@ref th-lame-number-types)).

## 2. Interior and exterior harmonics

The products ``E(\rho)\,E(\mu)\,E(\nu)`` are polynomials of degree ``n`` in the
Cartesian coordinates, harmonic in the whole space once the square roots of
each class take the signs of the octant of the point: ``\nu`` carries the sign
of ``x_1``, ``\sqrt{h_3^2-\nu^2}`` that of ``x_2`` and ``\sqrt{h_2^2-\mu^2}`` that of
``x_3`` [dassios2012](@cite), which [`ellipsoidal_signed_coordinates`](@ref)
returns with the coordinates and [`lame_value`](@ref) uses. The harmonics that
vanish at infinity replace ``E(\rho)`` by the function of the second kind

```math
F(\rho) = (2n+1)\,E(\rho)\int_\rho^\infty
  \frac{\mathrm{d}t}{E(t)^2\sqrt{t^2-h_3^2}\,\sqrt{t^2-h_2^2}} ,
```

which decays as ``\rho^{-n-1}``. [`lame_second_kind`](@ref) computes it by
Gauss–Legendre quadrature in ``s = \rho/t``, the interval being split at
``s = 1/2`` and its upper half mapped by ``1 - s^2 = (\kappa/h_2)^2\sinh^2\tau``,
``\kappa = \sqrt{\rho^2 - h_2^2}``, which keeps the integrand smooth when
``\kappa`` is small, that is for an elongated ellipsoid.
The two kinds are computed in the number type of the chart, which the next
section describes.

## [3. Number types and derivatives](@id th-lame-number-types)

A Lamé function of a class is a pair ``(p, c)``, ``c = (c_0, \dots, c_{r-1})``
the coefficients of its polynomial: an eigenvalue and an eigenvector of the
tridiagonal matrix of the recurrence, divided by ``h_2^2 + h_3^2``, written
``B`` here,

```math
(B - p\,\boldsymbol{1})\,c = 0 , \qquad c_0 = 1 .
```

The eigenvalues of ``B`` are real and distinct, a classical property of the
Lamé functions [dassios2012](@cite), and the functions of a class are ordered
by increasing ``p``: an order is a comparison of values. It is therefore decided once, on the values of ``B`` in machine
precision, where LAPACK returns the ``r`` pairs; each pair is then carried to
the number type of ``h_2`` and ``h_3`` without any further comparison between
pairs.

**Newton's method on a pair.** With the unknown ``x = (p, c_1, \dots, c_{r-1})``,
the ``r`` equations ``F(x) = (B - p\,\boldsymbol{1})\,c`` have the Jacobian

```math
J = \frac{\partial F}{\partial x}
  = \Big[\; {-c} \;\Big|\; \big(B - p\,\boldsymbol{1}\big)_{\cdot,\,1 \dots r-1} \;\Big] ,
```

the matrix ``B - p\,\boldsymbol{1}`` whose first column, the derivative with
respect to the fixed ``c_0``, is replaced by ``\partial F/\partial p = -c``. It
is invertible at a pair: if ``J\,(\delta p, \delta c) = 0`` with
``\delta c_0 = 0``, then ``(B - p\,\boldsymbol{1})\,\delta c = \delta p\,c``; the
product with the left eigenvector ``y`` of ``p`` gives ``\delta p\,(y \cdot c) = 0``,
hence ``\delta p = 0`` since ``y \cdot c \ne 0`` for a simple eigenvalue; then
``\delta c`` is proportional to ``c`` and vanishes with its first component.
The iteration ``x \leftarrow x - J^{-1} F(x)`` therefore converges
quadratically from the pair of LAPACK: each step doubles the number of exact
digits. It stops after a step whose correction, relative to the pair, is under
the square root of the rounding of the type, the error left being then of the
order of the rounding; three steps bring a pair exact to ``10^{-16}`` to the
256 bits of a `BigFloat`. An iteration that has not converged after 12 steps,
or two pairs that end on the same eigenvalue, are refused: ``r`` converged
pairs of distinct ``p`` are the whole spectrum, hence, once sorted, each the
refinement of its start.

**Derivatives.** When ``h_2`` and ``h_3`` depend on a parameter ``t``, so does
``B``, and the pair follows from ``F(x(t), B(t)) = 0`` by the implicit-function
theorem:

```math
\frac{\partial x}{\partial t} = -J^{-1}\,\frac{\partial B}{\partial t}\,c .
```

This is one Newton step from the converged pair, in which the residual has no
value and the derivative ``(\partial B/\partial t)\,c``. Under dual numbers the
step is taken once per level, with ``J`` at the level below: the first level
gives the derivatives, a second one the second derivatives. The values of the
pair are those of the chart without derivatives.

**Machine precision.** In `Float64` the pairs are those of LAPACK, unchanged.
The matrix ``B`` is not symmetric and its eigenvalues are less and less well
conditioned as the degree grows; a chart in `BigFloat` gives the pairs to the
rounding of its precision at every degree, the pairs of machine precision
being only its starting point
([manual](@ref man-ellipsoidal-number-types)).

**Second kind.** The quadrature of ``F(\rho)`` takes its nodes and weights in
the floating-point type under ``\rho``, ``h_2`` and ``h_3``: they are constants
of the rule, plain numbers under dual numbers, and as precise as the data
otherwise. The nodes are the roots of the Legendre polynomial ``P_N``, refined
by the same iteration, ``x \leftarrow x - P_N(x)/P_N'(x)``, and the weights on
``[-1, 1]`` are ``2/[(1 - x^2)\,P_N'(x)^2]``. Their default number, ``n + 24``
in machine precision, grows in proportion to the number of bits of the type.
A symbolic chart is refused, since symbols are not ordered; ``\rho`` and the
point of a harmonic may be symbolic.
