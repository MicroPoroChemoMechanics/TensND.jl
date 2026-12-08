# ── Solid harmonics, vector harmonics and the solutions of the Lamé equation ──
#
# With (r, θ, ϕ) the spherical coordinates of x about 𝐞₃ and
# χ_n^m = (-1)^m P_n^m(cos θ) e^{imϕ} the surface harmonic of degree n and order
# 0 ≤ m ≤ n (P_n^m of `legendre_P`, P_1^1(p) = -√(1-p²), so χ_1^1 = sin θ e^{iϕ}),
# the complex solid harmonics are normalized as in kushch2013, Eq. (2.9):
#
#     y_n^m(x) = rⁿ χ_n^m / (n+m)! ,     Y_n^m(x) = (n-m)! χ_n^m / r^{n+1} ,
#
# the normalization in which a harmonic translates to another center with
# harmonics as coefficients and no other factor than a sign (the section
# "Translation of the solid harmonics" below).
#
# They are the meridian harmonics of `interior_harmonics` and
# `exterior_harmonics` in the spherical chart, times e^{imϕ}, (-1)^m and
# 1/(n+m)! or (n-m)!. Both families are evaluated by recurrences on the
# Cartesian components, with w = x₁ + i x₂,
#
#     y_m^m     = y_{m-1}^{m-1} w / (2m) ,
#     y_{n+1}^m = [(2n+1) x₃ y_n^m - r² y_{n-1}^m] / [(n-m+1)(n+m+1)] ,
#     Y_m^m     = Y_{m-1}^{m-1} (2m-1) w / r² ,
#     Y_{n+1}^m = [(2n+1) x₃ Y_n^m - (n-m)(n+m) Y_{n-1}^m] / r² ,
#
# with neither an angle nor a factorial, valid at the origin for y. Negative
# orders follow from h_n^{-m} = (-1)^m conj(h_n^m).
#
# The file holds, in this order: the tables of harmonics at a point, their
# translation to another center, the vector harmonics, the solutions of the
# Lamé equation and the translation of these solutions.

"""
    SolidHarmonicTable{C}

Values of a family of complex solid harmonics at one point, for the degrees
``0 \\le n \\le N``: `h[n, m]` for ``|m| \\le n``. Only the orders ``m \\ge 0`` are
stored, the others following from ``h_n^{-m} = (-1)^m\\,\\overline{h_n^m}``; an
order beyond the degree reads as zero, as the translation formulas need. The
fields are `nmax` (``N``) and `values`, which holds ``h_n^m``, ``m \\ge 0``, at
the position [`solid_harmonic_index`](@ref)`(n, m)`: tables of one degree add,
scale and accumulate on their `values`.

See also [`regular_solid_harmonics`](@ref), [`irregular_solid_harmonics`](@ref).
"""
struct SolidHarmonicTable{C <: Complex}
    nmax::Int
    values::Vector{C}
end

"""
    SolidHarmonicTable(f, N)

The table of the values `f(n, m)` for ``0 \\le m \\le n \\le N``, the negative
orders following from the conjugates: a family of harmonics that shares the
symmetry ``h_n^{-m} = (-1)^m\\,\\overline{h_n^m}`` of the solid harmonics, read
with the same indexing and by the same vector harmonics.

# Examples
```jldoctest
julia> h = SolidHarmonicTable((n, m) -> complex(n, m), 2);

julia> h[2, -1]
-2 + 1im
```
"""
SolidHarmonicTable(f::F, N::Integer) where {F} = SolidHarmonicTable(Int(N), [complex(f(n, m)) for n in 0:N for m in 0:n])

# The position of (n, m ≥ 0) in the packed storage.
@inline _packed(n::Integer, m::Integer) = (n * (n + 1)) >> 1 + m + 1

"""
    solid_harmonic_index(n, m) -> Int

The position of ``h_n^m`` (``0 \\le m \\le n``) in the `values` of a
[`SolidHarmonicTable`](@ref): the degrees in increasing order and, within a
degree, the orders ``0, \\dots, n``; a table of degree ``N`` holds
`solid_harmonic_index(N, N)` values.
"""
solid_harmonic_index(n::Integer, m::Integer) =
    0 ≤ m ≤ n ? _packed(n, m) : throw(DomainError((n, m), "a stored harmonic has 0 ≤ m ≤ n"))

function Base.getindex(h::SolidHarmonicTable{C}, n::Integer, m::Integer) where {C}
    0 ≤ n ≤ h.nmax || throw(BoundsError(h, (n, m)))
    abs(m) > n && return zero(C)
    v = h.values[_packed(n, abs(m))]
    return m ≥ 0 ? v : (isodd(m) ? -conj(v) : conj(v))
end

# A harmonic of a table, zero beyond the degrees it holds.
@inline _entry(h::SolidHarmonicTable{C}, n::Integer, m::Integer) where {C} = 0 ≤ n ≤ h.nmax ? h[n, m] : zero(C)

# The sectoral terms (n = m), then each order upward in the degree: recurrences.
function _solid_table(x::AbstractVector, nmax::Integer, sectoral::F, step::G) where {F, G}
    length(x) == 3 || throw(DimensionMismatch("solid harmonics are defined in 3D; got a $(length(x))-component point"))
    nmax ≥ 0 || throw(DomainError(nmax, "the highest degree of the solid harmonics must be non-negative"))
    T = float(eltype(x))
    w = complex(T(x[1]), T(x[2]))
    z = T(x[3])
    r² = abs2(w) + z * z
    v = Vector{Complex{T}}(undef, _packed(nmax, nmax))
    v[1] = sectoral(0, zero(Complex{T}), w, r²)
    for m in 0:nmax
        m > 0 && (v[_packed(m, m)] = sectoral(m, v[_packed(m - 1, m - 1)], w, r²))
        prev = zero(Complex{T})
        for n in m:(nmax - 1)
            cur = v[_packed(n, m)]
            v[_packed(n + 1, m)] = step(n, m, cur, prev, z, r²)
            prev = cur
        end
    end
    return SolidHarmonicTable(Int(nmax), v)
end

"""
    regular_solid_harmonics(x, N) -> SolidHarmonicTable

Regular solid harmonics
``y_n^m(\\underline{x}) = (-1)^m\\,r^n P_n^m(\\cos\\theta)\\,e^{\\mathrm{i}m\\varphi}/(n+m)!``
at the point `x`, up to the degree `N` [kushch2013](@cite). They are
homogeneous polynomials of the coordinates, defined at the origin too, and the
coordinates may be numbers, duals or symbols.

# Examples
```jldoctest
julia> y = regular_solid_harmonics([0.0, 0.0, 2.0], 2);

julia> y[2, 0] ≈ 2.0^2 / 2
true
```

See also [`irregular_solid_harmonics`](@ref), [`interior_harmonics`](@ref).
"""
regular_solid_harmonics(x::AbstractVector, N::Integer) = _solid_table(
    x, N,
    (m, prev, w, r²) -> m == 0 ? one(w) : prev * w / (2m),
    (n, m, cur, prev, z, r²) -> ((2n + 1) * z * cur - r² * prev) / ((n - m + 1) * (n + m + 1))
)

"""
    irregular_solid_harmonics(x, N) -> SolidHarmonicTable

Decaying solid harmonics
``Y_n^m(\\underline{x}) = (-1)^m\\,(n-m)!\\,P_n^m(\\cos\\theta)\\,e^{\\mathrm{i}m\\varphi}/r^{n+1}``
at the point `x ≠ 0`, up to the degree `N` [kushch2013](@cite).

# Examples
```jldoctest
julia> Y = irregular_solid_harmonics([0.0, 0.0, 2.0], 1);

julia> Y[1, 0] ≈ 1 / 2.0^2
true
```

See also [`regular_solid_harmonics`](@ref), [`exterior_harmonics`](@ref).
"""
function irregular_solid_harmonics(x::AbstractVector, N::Integer)
    all(iszero, x) && throw(DomainError(x, "the decaying solid harmonics are singular at the origin"))
    return _solid_table(
        x, N,
        (m, prev, w, r²) -> m == 0 ? complex(inv(sqrt(r²))) : prev * (2m - 1) * w / r²,
        (n, m, cur, prev, z, r²) -> ((2n + 1) * z * cur - (n - m) * (n + m) * prev) / r²
    )
end

"""
    solid_harmonic_norm(n, m) -> Float64

``\\sqrt{(n-m)!\\,(n+m)!}``, the factor that brings the coefficients of an
expansion in the solid harmonics of [`regular_solid_harmonics`](@ref) to the
same order at every degree [kushch2013; Eq. (2.52)](@cite); in floating point,
from the logarithms of the factorials, beyond the range of the factorials.

    solid_harmonic_norm(T, n, m) -> T

The same factor in the real number type `T`, to the precision of `T`: the
square root of the exact product of the factorials. With `BigFloat` it follows
the precision in force; with `Float64` it is correctly rounded as long as the
product is below `floatmax`, that is up to ``n = 85``.

# Examples
```jldoctest
julia> solid_harmonic_norm(BigFloat, 2, 1) == sqrt(big(6))
true
```
"""
solid_harmonic_norm(n::Integer, m::Integer) = exp((logfactorial(n - m) + logfactorial(n + m)) / 2)
solid_harmonic_norm(::Type{T}, n::Integer, m::Integer) where {T <: Real} =
    sqrt(convert(T, factorial(big(n - m)) * factorial(big(n + m))))

# ── Translation of the solid harmonics ───────────────────────────────────────
#
# A harmonic about a first center is expanded about a second one, at R from the
# first: x = r + R. The three cases are (kushch2013, Eqs. (2.34)–(2.36))
#
#   Y_n'^m'(r + R) = Σ_{n ≥ 0}  Σ_m (-1)^{n+m}       Y_{n'+n}^{m'-m}(R) y_n^m(r) ,   ‖r‖ < ‖R‖ ,
#   y_n'^m'(r + R) = Σ_{n ≤ n'} Σ_m                  y_{n'-n}^{m'-m}(R) y_n^m(r) ,
#   Y_n'^m'(r + R) = Σ_{n ≥ n'} Σ_m (-1)^{n'+n+m'+m} y_{n-n'}^{m'-m}(R) Y_n^m(r) ,   ‖r‖ > ‖R‖ ,
#
# a harmonic whose order exceeds its degree being zero. The first is the
# addition theorem of 1/‖r + R‖ differentiated; the other two follow from it and
# from two properties of the harmonics.
#
# Regular to regular. With g(x, t) = x₃ + (t w - conj(w)/t)/2, linear in x and
# such that g = c·x with c·c = 0, gⁿ/n! is a harmonic polynomial of degree n and
# its term in t^m depends on the azimuth as e^{imϕ}: it is y_n^m up to a factor,
# which is 1 since both hold the monomial x₃^{n-m} w^m / (2^m m! (n-m)!) (the
# recurrences above, where w conj(w) is set to zero, for m ≥ 0; the negative
# orders by conjugation, conj(g(x, t)) = g(x, -1/conj(t))). Hence
#
#   g(x, t)ⁿ / n! = Σ_{|m| ≤ n} y_n^m(x) t^m ,
#
# and the binomial expansion of g(r + R, t)^n' = [g(r, t) + g(R, t)]^n' gives
# the finite sum, with no condition on r and R.
#
# Irregular to irregular. At n' = m' = 0 it is the first formula with the roles
# of r and R exchanged. The gradient of the harmonics (the first vector
# harmonics below) gives the ladders, with ∂± = ∂₁ ± i ∂₂,
#
#   ∂₃ Y_n^m = -Y_{n+1}^m ,  ∂₊ Y_n^m = -Y_{n+1}^{m+1} ,  ∂₋ Y_n^m = Y_{n+1}^{m-1} ,
#   ∂₃ y_n^m =  y_{n-1}^m ,  ∂₊ y_n^m = -y_{n-1}^{m+1} ,  ∂₋ y_n^m = y_{n-1}^{m-1} ,
#
# so that Y_n'^m' = (-1)^n' ∂₃^{n'-m'} ∂₊^m' Y_0^0 for m' ≥ 0 (and
# (-1)^{n'+m'} ∂₃^{n'+m'} ∂₋^{-m'} Y_0^0 for m' < 0). A function of r + R is
# differentiated along R as well: applied to y_n^{-m}(R), term by term inside
# the sphere of convergence, the same operator gives (-1)^{n'+m'} y_{n-n'}^{m'-m}(R).
#
# In what follows the three cases are told apart by the type of a singleton, on
# which the sign of a term and the harmonic of R it holds dispatch.

"""
    SolidHarmonicTranslation

The supertype of the three ways a solid harmonic, or a solution of the Lamé
equation, about one center is expanded about another one at
``\\underline{R}`` from the first:

- [`IrregularToRegular`](@ref): a decaying harmonic on the regular ones, where
  ``\\|\\underline{r}\\| < \\|\\underline{R}\\|``, ``\\underline{r}`` being the position
  from the second center;
- [`RegularToRegular`](@ref): a regular harmonic on the regular ones, a finite
  sum that holds everywhere;
- [`IrregularToIrregular`](@ref): a decaying harmonic on the decaying ones, where
  ``\\|\\underline{r}\\| > \\|\\underline{R}\\|``.

See [`solid_harmonic_translation`](@ref) and [`lame_solution_translation`](@ref).
"""
abstract type SolidHarmonicTranslation end

"""
    IrregularToRegular()

The expansion of a decaying harmonic on the regular ones about another center,
inside the sphere about that center which reaches the first one; its
coefficients are decaying harmonics of the vector joining the centers. See
[`SolidHarmonicTranslation`](@ref).
"""
struct IrregularToRegular <: SolidHarmonicTranslation end

"""
    RegularToRegular()

The expansion of a regular harmonic on the regular ones about another center:
a finite sum, exact everywhere, whose coefficients are regular harmonics of the
vector joining the centers. See [`SolidHarmonicTranslation`](@ref).
"""
struct RegularToRegular <: SolidHarmonicTranslation end

"""
    IrregularToIrregular()

The expansion of a decaying harmonic on the decaying ones about another center,
outside the sphere about that center which reaches the first one; its
coefficients are regular harmonics of the vector joining the centers. See
[`SolidHarmonicTranslation`](@ref).
"""
struct IrregularToIrregular <: SolidHarmonicTranslation end

# The sign of the term (n, m) in the expansion of the harmonic (n′, m′).
_translation_sign(::IrregularToRegular, n′::Integer, n::Integer, m′::Integer, m::Integer) = isodd(n + m) ? -1 : 1
_translation_sign(::RegularToRegular, n′::Integer, n::Integer, m′::Integer, m::Integer) = 1
_translation_sign(::IrregularToIrregular, n′::Integer, n::Integer, m′::Integer, m::Integer) = isodd(n′ + n + m′ + m) ? -1 : 1

# The three expansions are one formula in the indices κ′ of the source and κ of
# the target, κ′ = n′ and κ = n when a decaying harmonic becomes regular ones:
# a regular source of degree n′ has κ′ = -(n′+1) and a decaying target of degree
# n has κ = -(n+1), the exchange n ↔ -(n+1) that leaves n(n+1) and hence the
# equation of the radial part unchanged. κ is the degree of homogeneity of the
# target. The harmonic of R is the decaying one of degree κ′ + κ in the first
# case and the regular one of degree -(κ′+κ) - 1 in the other two, which
# `_conversion` tells apart (1 and -1).
_source_index(::RegularToRegular, n′::Integer) = -(n′ + 1)
_source_index(::SolidHarmonicTranslation, n′::Integer) = n′
_target_index(::IrregularToIrregular, n::Integer) = -(n + 1)
_target_index(::SolidHarmonicTranslation, n::Integer) = n
_conversion(::IrregularToRegular) = 1
_conversion(::SolidHarmonicTranslation) = -1
_translated_degree(::IrregularToRegular, K::Integer) = K
_translated_degree(::SolidHarmonicTranslation, K::Integer) = -K - 1

# A table that stops below the degree a coefficient reads would give it as zero.
_reaches(h::SolidHarmonicTable, N::Integer) = N ≤ h.nmax || throw(
    ArgumentError("the table of the harmonics of R stops at the degree $(h.nmax): this coefficient reads the degree $N")
)

"""
    solid_harmonic_translation(kind, n′, n, m′, m, h::SolidHarmonicTable)

Coefficient of the harmonic of degree `n` and order `m` about a second center
in the expansion of the harmonic of degree `n′` and order `m′` about a first
one, the second center being at ``\\underline{R}`` from the first
[kushch2013; Eqs. (2.34)–(2.36)](@cite):

```math
\\begin{aligned}
Y_{n'}^{m'}(\\underline{r}+\\underline{R}) &= \\sum_{n \\ge 0}\\,\\sum_{|m| \\le n}
  (-1)^{n+m}\\,Y_{n'+n}^{m'-m}(\\underline{R})\\;y_n^m(\\underline{r}) ,
  & \\|\\underline{r}\\| &< \\|\\underline{R}\\| , \\\\
y_{n'}^{m'}(\\underline{r}+\\underline{R}) &= \\sum_{n = 0}^{n'}\\,\\sum_{|m| \\le n}
  y_{n'-n}^{m'-m}(\\underline{R})\\;y_n^m(\\underline{r}) , \\\\
Y_{n'}^{m'}(\\underline{r}+\\underline{R}) &= \\sum_{n \\ge n'}\\,\\sum_{|m| \\le n}
  (-1)^{n'+n+m'+m}\\,y_{n-n'}^{m'-m}(\\underline{R})\\;Y_n^m(\\underline{r}) ,
  & \\|\\underline{r}\\| &> \\|\\underline{R}\\| ,
\\end{aligned}
```

for `kind` an [`IrregularToRegular`](@ref), a [`RegularToRegular`](@ref) and an
[`IrregularToIrregular`](@ref) in this order. The sign is included. `h` is the
table of the harmonics of ``\\underline{R}`` the formula holds: that of
[`irregular_solid_harmonics`](@ref) up to the degree ``n' + n`` in the first
case, that of [`regular_solid_harmonics`](@ref) up to ``n' - n`` or ``n - n'``
in the other two; a table that stops below is refused. A term absent from the
sum has a zero coefficient.

# Examples
```jldoctest
julia> R, r = [0.4, -0.3, 0.2], [0.1, 0.5, -0.7];

julia> yR, yr = regular_solid_harmonics(R, 3), regular_solid_harmonics(r, 3);

julia> s = sum(solid_harmonic_translation(RegularToRegular(), 3, n, 1, m, yR) * yr[n, m] for n in 0:3 for m in -n:n);

julia> s ≈ regular_solid_harmonics(r + R, 3)[3, 1]
true
```

See also [`lame_solution_translation`](@ref).
"""
function solid_harmonic_translation(
        kind::SolidHarmonicTranslation, n′::Integer, n::Integer, m′::Integer, m::Integer, h::SolidHarmonicTable
    )
    N = _translated_degree(kind, _source_index(kind, n′) + _target_index(kind, n))
    _reaches(h, N)
    return _translation_sign(kind, n′, n, m′, m) * _entry(h, N, m′ - m)
end

# ── Vector harmonics ─────────────────────────────────────────────────────────
#
# In the complex Cartesian basis 𝐞₊ = (𝐢₁ + i 𝐢₂)/2, 𝐞₋ = conj(𝐞₊), 𝐞₃ = 𝐢₃, the
# three families of harmonic vectors (kushch2013, Eqs. (4.14), (4.15)) are
#
#   Y⁽¹⁾_nm = 𝐞₊ Y_{n+1}^{m-1} - 𝐞₋ Y_{n+1}^{m+1} - 𝐞₃ Y_{n+1}^m              (= grad Y_n^m)
#   Y⁽²⁾_nm = (i/n) [𝐞₊ (n+m) Y_n^{m-1} + 𝐞₋ (n-m) Y_n^{m+1} - 𝐞₃ m Y_n^m]
#   Y⁽³⁾_nm = [𝐞₊ (n+m-1)(n+m) Y_{n-1}^{m-1} - 𝐞₋ (n-m-1)(n-m) Y_{n-1}^{m+1}
#             + 𝐞₃ (n-m)(n+m) Y_{n-1}^m] / [n(2n-1)]
#
#   y⁽¹⁾_nm = 𝐞₊ y_{n-1}^{m-1} - 𝐞₋ y_{n-1}^{m+1} + 𝐞₃ y_{n-1}^m              (= grad y_n^m)
#   y⁽²⁾_nm = (i/(n+1)) [-𝐞₊ (n-m+1) y_n^{m-1} - 𝐞₋ (n+m+1) y_n^{m+1} + 𝐞₃ m y_n^m]
#   y⁽³⁾_nm = [𝐞₊ (n-m+1)(n-m+2) y_{n+1}^{m-1} - 𝐞₋ (n+m+1)(n+m+2) y_{n+1}^{m+1}
#             - 𝐞₃ (n-m+1)(n+m+1) y_{n+1}^m] / [(n+1)(2n+3)]
#
# The first is a gradient, the second a rotation field (Y⁽²⁾_nm = grad Y_n^m × x/n),
# both of zero divergence; the third has the divergence -Y_n^m (-y_n^m). The
# regular families are the decaying ones with -(n+1) in place of n and the
# opposite component along 𝐞₃, up to the sign of y⁽²⁾.

# 𝐞₊ a + 𝐞₋ b + 𝐞₃ c in Cartesian components.
@inline _complex_cartesian(a, b, c) = SVector((a + b) / 2, im * (a - b) / 2, c)

# The factors of the three components of Y⁽³⁾_κm and their common divisor; those
# of y⁽³⁾_nm at κ = -(n+1), with the opposite third one.
@inline _third_family(κ::Integer, m::Integer) =
    ((κ + m - 1) * (κ + m), -(κ - m - 1) * (κ - m), (κ - m) * (κ + m)), κ * (2κ - 1)

"""
    irregular_vector_harmonic(i, n, m, Y::SolidHarmonicTable) -> SVector{3}

Cartesian components of the decaying vector solid harmonic
``\\underline{Y}^{(i)}_{nm}`` (``i = 1, 2, 3``; ``n \\ge 1`` for ``i > 1``) of
[kushch2013](@citet), Eqs. (4.14)–(4.15), from the table `Y` of
[`irregular_solid_harmonics`](@ref) at the point, which reaches the degree
``n + 1``: ``\\underline{Y}^{(1)}_{nm} = \\underline{\\operatorname{grad}}\\,Y_n^m``,
``\\underline{Y}^{(2)}_{nm}`` tangent to the spheres, and
``\\underline{Y}^{(3)}_{nm}`` of divergence ``-Y_n^m``.

See also [`regular_vector_harmonic`](@ref), [`irregular_lame_solution`](@ref).
"""
function irregular_vector_harmonic(i::Integer, n::Integer, m::Integer, Y::SolidHarmonicTable{C}) where {C}
    i == 1 && return _complex_cartesian(_entry(Y, n + 1, m - 1), -_entry(Y, n + 1, m + 1), -_entry(Y, n + 1, m))
    # 1/n in the real type of the table, not in Float64
    i == 2 && return (im * inv(convert(real(C), n))) * _complex_cartesian(
        (n + m) * _entry(Y, n, m - 1), (n - m) * _entry(Y, n, m + 1), -m * _entry(Y, n, m)
    )
    i == 3 || throw(DomainError(i, "the family of a vector solid harmonic is 1, 2 or 3"))
    (p, q, t), d = _third_family(n, m)
    return _complex_cartesian(p * _entry(Y, n - 1, m - 1), q * _entry(Y, n - 1, m + 1), t * _entry(Y, n - 1, m)) / d
end

"""
    regular_vector_harmonic(i, n, m, y::SolidHarmonicTable) -> SVector{3}

Cartesian components of the regular vector solid harmonic
``\\underline{y}^{(i)}_{nm}`` (``i = 1, 2, 3``) of [kushch2013](@citet), from the
table `y` of [`regular_solid_harmonics`](@ref) at the point, which reaches the
degree ``n + 1``.

See also [`irregular_vector_harmonic`](@ref), [`regular_lame_solution`](@ref).
"""
function regular_vector_harmonic(i::Integer, n::Integer, m::Integer, y::SolidHarmonicTable{C}) where {C}
    i == 1 && return _complex_cartesian(_entry(y, n - 1, m - 1), -_entry(y, n - 1, m + 1), _entry(y, n - 1, m))
    i == 2 && return (im * inv(convert(real(C), n + 1))) * _complex_cartesian(
        -(n - m + 1) * _entry(y, n, m - 1), -(n + m + 1) * _entry(y, n, m + 1), m * _entry(y, n, m)
    )
    i == 3 || throw(DomainError(i, "the family of a vector solid harmonic is 1, 2 or 3"))
    (p, q, t), d = _third_family(-(n + 1), m)
    return _complex_cartesian(p * _entry(y, n + 1, m - 1), q * _entry(y, n + 1, m + 1), -t * _entry(y, n + 1, m)) / d
end

# ── Solutions of the Lamé equation ───────────────────────────────────────────
#
# The displacements of an isotropic solid of Poisson ratio ν with no body force
# are the first two families as they are and the Papkovich–Neuber field of the
# third harmonic vector,
#
#   U⁽¹⁾ = Y⁽¹⁾ ,  U⁽²⁾ = Y⁽²⁾ ,  U⁽³⁾ = 4(1-ν) Y⁽³⁾ - grad(x·Y⁽³⁾) ,
#
# with x·Y⁽³⁾_nm = r² Y_n^m/(2n-1) and x·y⁽³⁾_nm = -r² y_n^m/(2n+3) (kushch2013,
# Eq. (4.27), written without a biharmonic function).

"""
    irregular_lame_solution(i, n, m, x, ν[, Y]) -> SVector{3}

Decaying solution ``\\underline{U}^{(i)}_{nm}`` of the Lamé equation of an
isotropic solid of Poisson ratio `ν` at the point `x`: the vector harmonics
``\\underline{Y}^{(1)}_{nm}``, ``\\underline{Y}^{(2)}_{nm}`` and
``\\underline{U}^{(3)}_{nm} = 4(1-\\nu)\\,\\underline{Y}^{(3)}_{nm}
- \\underline{\\operatorname{grad}}\\,(\\underline{x}\\cdot\\underline{Y}^{(3)}_{nm})``
[kushch2013](@cite). `Y`, the table of [`irregular_solid_harmonics`](@ref) at
`x` up to a degree ``n + 1`` or more, is computed when not given.

See also [`regular_lame_solution`](@ref), [`lame_solution_translation`](@ref).
"""
irregular_lame_solution(i::Integer, n::Integer, m::Integer, x::AbstractVector, ν) =
    irregular_lame_solution(i, n, m, x, ν, irregular_solid_harmonics(x, n + 1))
function irregular_lame_solution(i::Integer, n::Integer, m::Integer, x::AbstractVector, ν, Y::SolidHarmonicTable)
    i < 3 && return irregular_vector_harmonic(i, n, m, Y)
    r² = sum(abs2, x)
    # grad(x·Y⁽³⁾) = grad(r² Y_n^m)/(2n-1) = (2 x Y_n^m + r² Y⁽¹⁾_nm)/(2n-1)
    grad = (2 * Y[n, m] * SVector{3}(x) + r² * irregular_vector_harmonic(1, n, m, Y)) / (2n - 1)
    return 4 * (1 - ν) * irregular_vector_harmonic(3, n, m, Y) - grad
end

"""
    regular_lame_solution(i, n, m, x, ν[, y]) -> SVector{3}

Regular solution ``\\underline{u}^{(i)}_{nm}`` of the Lamé equation at the point
`x`, for the Poisson ratio `ν`: the counterpart of
[`irregular_lame_solution`](@ref) on the regular vector harmonics. The
solutions of the lowest degrees are the dilatation ``\\underline{u}^{(3)}_{00}``,
the translations ``\\underline{u}^{(1)}_{1m}``, the rotations
``\\underline{u}^{(2)}_{1m}`` and the uniform deviatoric strains
``\\underline{u}^{(1)}_{2m}``. `y`, the table of
[`regular_solid_harmonics`](@ref) at `x` up to a degree ``n + 1`` or more, is
computed when not given.
"""
regular_lame_solution(i::Integer, n::Integer, m::Integer, x::AbstractVector, ν) =
    regular_lame_solution(i, n, m, x, ν, regular_solid_harmonics(x, n + 1))
function regular_lame_solution(i::Integer, n::Integer, m::Integer, x::AbstractVector, ν, y::SolidHarmonicTable)
    i < 3 && return regular_vector_harmonic(i, n, m, y)
    r² = sum(abs2, x)
    # grad(x·y⁽³⁾) = -grad(r² y_n^m)/(2n+3) = -(2 x y_n^m + r² y⁽¹⁾_nm)/(2n+3)
    grad = -(2 * y[n, m] * SVector{3}(x) + r² * regular_vector_harmonic(1, n, m, y)) / (2n + 3)
    return 4 * (1 - ν) * regular_vector_harmonic(3, n, m, y) - grad
end

# ── Translation of the Lamé solutions ────────────────────────────────────────
#
# The vector harmonics. The components of a vector harmonic in (𝐞₊, 𝐞₋, 𝐞₃) are
# scalar harmonics, which translate as above; collected on the components of
# the vector harmonics about the second center, they give (kushch2013,
# Eq. (4.85), for the first case)
#
#   Y⁽ⁱ⁾_n'm'(r + R) = Σ_{j ≤ i} Σ_{n,m} (-1)^{n+m}       α⁽ⁱ⁾⁽ʲ⁾_n'nm'm(R) y⁽ʲ⁾_nm(r) ,   ‖r‖ < ‖R‖ ,
#   y⁽ⁱ⁾_n'm'(r + R) = Σ_{j ≤ i} Σ_{n,m}                  β⁽ⁱ⁾⁽ʲ⁾_n'nm'm(R) y⁽ʲ⁾_nm(r) ,
#   Y⁽ⁱ⁾_n'm'(r + R) = Σ_{j ≤ i} Σ_{n,m} (-1)^{n'+n+m'+m} γ⁽ⁱ⁾⁽ʲ⁾_n'nm'm(R) Y⁽ʲ⁾_nm(r) ,   ‖r‖ > ‖R‖ ,
#
# with the signs of the scalar formulas. In the first case
#
#   α⁽¹⁾⁽¹⁾ = α⁽²⁾⁽²⁾ = α⁽³⁾⁽³⁾ = Y_{n'+n}^{m'-m} ,
#   α⁽²⁾⁽¹⁾ = i (m/n + m'/n') Y_{n'+n-1}^{m'-m} ,           α⁽³⁾⁽²⁾ = -α⁽²⁾⁽¹⁾ ,
#   α⁽³⁾⁽¹⁾ = [1 + m m'/(n n') - c(n', m') - c(n, m)] Y_{n'+n-2}^{m'-m} ,   c(κ, μ) = (κ²-μ²)/(κ(2κ-1)) ,
#
# and the other two are the same expressions of the indices κ′ and κ of the
# scalar formulas, on the regular harmonics of R and with the opposite sign of
# the coefficient from the second family to the first:
#
#   β⁽ⁱ⁾⁽ⁱ⁾ = y_{n'-n}^{m'-m} ,   β⁽²⁾⁽¹⁾ = -β⁽³⁾⁽²⁾ = i (m'/(n'+1) - m/n) y_{n'-n+1}^{m'-m} ,
#   β⁽³⁾⁽¹⁾ = [1 - m m'/(n (n'+1)) - c(-n'-1, m') - c(n, m)] y_{n'-n+2}^{m'-m} ,
#   γ⁽ⁱ⁾⁽ⁱ⁾ = y_{n-n'}^{m'-m} ,   γ⁽²⁾⁽¹⁾ = -γ⁽³⁾⁽²⁾ = i (m/(n+1) - m'/n') y_{n-n'+1}^{m'-m} ,
#   γ⁽³⁾⁽¹⁾ = [1 - m m'/((n+1) n') - c(n', m') - c(-n-1, m)] y_{n-n'+2}^{m'-m} ,
#
# with c(-n-1, m) = ((n+1)²-m²)/((n+1)(2n+3)). How the components are collected:
# the scalar harmonic of degree k and order l about the second center appears,
# along 𝐞₊, in the vector harmonics (j, n, m) = (1, k+1, l+1), (2, k, l+1) and
# (3, k-1, l+1) for the regular ones ((1, k-1, l+1), (2, k, l+1), (3, k+1, l+1)
# for the decaying ones), and likewise along 𝐞₋ and 𝐞₃ with the orders l-1 and
# l; on each of them the harmonic of R is the same on both sides, so that every
# component is a relation between rational functions of the four indices. For
# i = 2 one component gives the coefficient on the first family and the other
# two hold; for i = 3 two components give the two coefficients and the third
# holds.
#
# The Lamé solutions. With x = r + R and B the third vector harmonic of the
# source at r + R, the third solution is [4(1-ν) B - grad(r·B)] - grad(R·B).
# B expanded as above, the bracket is term by term a Lamé solution about the
# second center: the third one for the third vector harmonic, 4(1-ν) times the
# second for the second, which is orthogonal to r, and (4(1-ν) - κ) times the
# first for the first, the gradient of a harmonic of degree of homogeneity κ
# (r·grad f = κ f: κ = n on y_n^m, -(n+1) on Y_n^m). The last term is the
# gradient of the harmonic R·B, whose three terms translate as scalars: with H
# its coefficient on the harmonic (n, m), sign apart, it contributes -H times
# the first solution. In the first case
#
#   H_n'nm'm = [(R·𝐞₊)(n'+m'-1)(n'+m') Y_{n'-1+n}^{m'-1-m} - (R·𝐞₋)(n'-m'-1)(n'-m') Y_{n'-1+n}^{m'+1-m}
#              + R₃ (n'-m')(n'+m') Y_{n'-1+n}^{m'-m}] / [n'(2n'-1)] ,
#
# and in the other two the same expression of κ′ on the regular harmonics of
# degree n'+1-n or n-n'+1, with the opposite term in R₃. Hence the coefficients
# η of the Lamé solutions: those of the vector harmonics for i < 3, and
#
#   η⁽³⁾⁽³⁾ = α⁽³⁾⁽³⁾ ,  η⁽³⁾⁽²⁾ = 4(1-ν) α⁽³⁾⁽²⁾ ,  η⁽³⁾⁽¹⁾ = (4(1-ν) - κ) α⁽³⁾⁽¹⁾ - H ,
#
# each of them affine in 4(1-ν) (kushch2013, Eqs. (4.90)–(4.94), where the
# products R_k Y_N^M are written on other harmonics).
#
# Over the images of a periodic array, in the first case, Y_N^M(R) is replaced
# by the lattice sums of `lattice_solid_harmonics` and the products R_k Y_N^M(R)
# of H by their periodic counterparts, from
#
#   (x₁ + i x₂)/2 · Y_N^M = [ r² Y_{N+1}^{M+1} - (N-M)(N-M-1) Y_{N-1}^{M+1}] / [2(2N+1)] ,
#   (x₁ - i x₂)/2 · Y_N^M = [-r² Y_{N+1}^{M-1} + (N+M)(N+M-1) Y_{N-1}^{M-1}] / [2(2N+1)] ,
#   x₃ · Y_N^M           = [ r² Y_{N+1}^M + (N-M)(N+M) Y_{N-1}^M] / (2N+1) ,
#
# in which r² Y_K^μ becomes -(2K-1) B_K^μ, B the table of `lattice_solid_biharmonics`.

# No Lamé solution of the first two regular families, nor of the last two
# decaying ones, has the degree 0.
_no_target(::IrregularToIrregular, j::Integer, n::Integer) = n == 0 && j > 1
_no_target(::SolidHarmonicTranslation, j::Integer, n::Integer) = n == 0 && j < 3

# The highest degree of the harmonics of R in the coefficient of the family
# i - j below that of the source: that of the vector harmonics, and that of H.
_highest_degree(::IrregularToRegular, K::Integer, below::Integer) = K - min(below, 1)
_highest_degree(::SolidHarmonicTranslation, K::Integer, below::Integer) = below - K - 1

# c(κ, μ) = (κ² - μ²) / (κ (2κ - 1)) in the real type of the table.
@inline _third_share(::Type{T}, κ::Integer, μ::Integer) where {T} = convert(T, κ^2 - μ^2) / (κ * (2κ - 1))

# The two parts (a, b) of a coefficient η = a + 4(1-ν) b, the sign of the term
# apart. `W` is the vector R, or the table of the lattice biharmonics in its place.
function _lame_translation(
        kind::SolidHarmonicTranslation, i::Integer, j::Integer, n′::Integer, n::Integer, m′::Integer, m::Integer,
        h::SolidHarmonicTable{C}, W::Union{AbstractVector, SolidHarmonicTable}
    ) where {C}
    z = zero(C)
    (j > i || _no_target(kind, j, n)) && return (z, z)
    T = real(C)
    κ′, κ, σ, M = _source_index(kind, n′), _target_index(kind, n), _conversion(kind), m′ - m
    K = κ′ + κ - (i - j)
    i == j && return (_entry(h, _translated_degree(kind, K), M), z)
    if i - j == 1
        α = im * (σ * (convert(T, m) / κ + convert(T, m′) / κ′)) * _entry(h, _translated_degree(kind, K), M)
        return i == 2 ? (α, z) : (z, -α)
    end
    α = (1 + convert(T, m * m′) / (κ * κ′) - _third_share(T, κ′, m′) - _third_share(T, κ, m)) *
        _entry(h, _translated_degree(kind, K), M)
    N = _translated_degree(kind, K + 1)
    (p, q, t), d = _third_family(κ′, m′)
    H = (p * _weighted_plus(W, h, N, M - 1) + q * _weighted_minus(W, h, N, M + 1) + σ * t * _weighted_3(W, h, N, M)) / d
    return (-κ * α - H, α)
end

"""
    lame_solution_translation(kind, i, j, n′, n, m′, m, h::SolidHarmonicTable, R) -> (a, b)

Coefficient ``a + 4(1-\\nu)\\,b`` of the Lamé solution of family `j`, degree `n`
and order `m` about a second center in the expansion of the solution of family
`i`, degree `n′` and order `m′` about a first one, the second center being at
`R` from the first:

```math
\\begin{aligned}
\\underline{U}^{(i)}_{n'm'}(\\underline{r}+\\underline{R}) &= \\sum_{j \\le i}\\,\\sum_{n \\ge 0}\\,\\sum_{|m| \\le n}
  (a + 4(1-\\nu)\\,b)\\;\\underline{u}^{(j)}_{nm}(\\underline{r}) ,
  & \\|\\underline{r}\\| &< \\|\\underline{R}\\| , \\\\
\\underline{u}^{(i)}_{n'm'}(\\underline{r}+\\underline{R}) &= \\sum_{j \\le i}\\,\\sum_{n = 0}^{n'+i-j}\\,\\sum_{|m| \\le n}
  (a + 4(1-\\nu)\\,b)\\;\\underline{u}^{(j)}_{nm}(\\underline{r}) , \\\\
\\underline{U}^{(i)}_{n'm'}(\\underline{r}+\\underline{R}) &= \\sum_{j \\le i}\\,\\sum_{n \\ge n'-i+j}\\,\\sum_{|m| \\le n}
  (a + 4(1-\\nu)\\,b)\\;\\underline{U}^{(j)}_{nm}(\\underline{r}) ,
  & \\|\\underline{r}\\| &> \\|\\underline{R}\\| ,
\\end{aligned}
```

for `kind` an [`IrregularToRegular`](@ref), a [`RegularToRegular`](@ref) and an
[`IrregularToIrregular`](@ref) in this order
[kushch2013; Eqs. (4.90)–(4.94)](@cite). The sign of the term is included and
the two parts are returned apart, the Poisson ratio of the solid entering
through ``4(1-\\nu)`` alone; a term absent from the sum has zero parts. `h` is
the table of the harmonics of `R` that [`solid_harmonic_translation`](@ref)
takes for the same `kind`, up to the degree ``n' + n`` in the first case and
``n' - n + 2`` or ``n - n' + 2`` in the other two; a table that stops below the
degree a coefficient reads is refused.

# Examples
```jldoctest
julia> R, r, ν = [0.4, -0.3, 0.2], [0.1, 0.5, -0.7], 0.3;

julia> yR = regular_solid_harmonics(R, 4);

julia> s = zeros(ComplexF64, 3);

julia> for j in 1:3, n in 0:4, m in -n:n
           a, b = lame_solution_translation(RegularToRegular(), 3, j, 2, n, 1, m, yR, R)
           s .+= (a + 4 * (1 - ν) * b) * regular_lame_solution(j, n, m, r, ν)
       end

julia> s ≈ regular_lame_solution(3, 2, 1, r + R, ν)
true
```

See also [`regular_lame_solution`](@ref), [`irregular_lame_solution`](@ref).
"""
function lame_solution_translation(
        kind::SolidHarmonicTranslation, i::Integer, j::Integer, n′::Integer, n::Integer, m′::Integer, m::Integer,
        h::SolidHarmonicTable, R::AbstractVector
    )
    (j > i || _no_target(kind, j, n)) ||
        _reaches(h, _highest_degree(kind, _source_index(kind, n′) + _target_index(kind, n), i - j))
    s = _translation_sign(kind, n′, n, m′, m)
    a, b = _lame_translation(kind, i, j, n′, n, m′, m, h, R)
    return (s * a, s * b)
end

"""
    lame_solution_translation(i, j, n′, n, m′, m, Y::SolidHarmonicTable, R) -> (a, b)
    lame_solution_translation(i, j, n′, n, m′, m, Y::SolidHarmonicTable, B::SolidHarmonicTable) -> (a, b)

Coefficient ``\\eta^{(i)(j)}_{n'n\\,m'm} = a + 4(1-\\nu)\\,b`` of the regular Lamé
solution ``\\underline{u}^{(j)}_{nm}`` in the expansion of the decaying one
``\\underline{U}^{(i)}_{n'm'}`` about a center at `R` from its own,

```math
\\underline{U}^{(i)}_{n'm'}(\\underline{r} + \\underline{R}) = \\sum_{j \\le i}\\sum_{n,m}
  (-1)^{n+m}\\,\\eta^{(i)(j)}_{n'n\\,m'm}(\\underline{R})\\;\\underline{u}^{(j)}_{nm}(\\underline{r}),
\\qquad \\|\\underline{r}\\| < \\|\\underline{R}\\| ,
```

from the table `Y` of [`irregular_solid_harmonics`](@ref) at `R`, which reaches
the degree ``n' + n`` [kushch2013; Eq. (4.85)](@cite). The two parts are
returned apart, the Poisson ratio of the solid entering through ``4(1-\\nu)``
alone. It is the coefficient of the [`IrregularToRegular`](@ref) translation
without its sign ``(-1)^{n+m}``, the form in which the sums over a lattice take
the place of the harmonics.

With the tables `Y` and `B` of [`lattice_solid_harmonics`](@ref) and
[`lattice_solid_biharmonics`](@ref) in place of `Y` and `R`, the coefficient is
that of the sum of ``\\underline{U}^{(i)}_{n'm'}`` over the images of a periodic
array, apart from the uniform terms of its background at the lowest degrees.
"""
lame_solution_translation(
    i::Integer, j::Integer, n′::Integer, n::Integer, m′::Integer, m::Integer,
    Y::SolidHarmonicTable, W::Union{AbstractVector, SolidHarmonicTable}
) = _lame_translation(IrregularToRegular(), i, j, n′, n, m′, m, Y, W)

# (R₁ + i R₂)/2 · Y_N^M, (R₁ - i R₂)/2 · Y_N^M and R₃ Y_N^M at the point R of a
# single source, and their sums over the images of a periodic array.
_weighted_plus(R::AbstractVector, Y, N, M) = (R[1] + im * R[2]) / 2 * _entry(Y, N, M)
_weighted_minus(R::AbstractVector, Y, N, M) = (R[1] - im * R[2]) / 2 * _entry(Y, N, M)
_weighted_3(R::AbstractVector, Y, N, M) = R[3] * _entry(Y, N, M)
_weighted_plus(B::SolidHarmonicTable, Y, N, M) =
    -(_entry(B, N + 1, M + 1) + (N - M) * (N - M - 1) * _entry(Y, N - 1, M + 1) / (2N + 1)) / 2
_weighted_minus(B::SolidHarmonicTable, Y, N, M) =
    (_entry(B, N + 1, M - 1) + (N + M) * (N + M - 1) * _entry(Y, N - 1, M - 1) / (2N + 1)) / 2
_weighted_3(B::SolidHarmonicTable, Y, N, M) =
    -_entry(B, N + 1, M) + (N - M) * (N + M) * _entry(Y, N - 1, M) / (2N + 1)

export SolidHarmonicTable, solid_harmonic_index, regular_solid_harmonics, irregular_solid_harmonics, solid_harmonic_norm
export SolidHarmonicTranslation, IrregularToRegular, RegularToRegular, IrregularToIrregular, solid_harmonic_translation
export regular_vector_harmonic, irregular_vector_harmonic
export regular_lame_solution, irregular_lame_solution, lame_solution_translation
