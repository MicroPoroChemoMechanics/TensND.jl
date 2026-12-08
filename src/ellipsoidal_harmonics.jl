# ── Lamé functions and ellipsoidal harmonics ─────────────────────────────────
#
# In the ellipsoidal coordinates (ρ, μ, ν) of an `EllipsoidalChart` of
# semi-focal distances h₂ > h₃ (h₁² = h₂² - h₃², ν² ≤ h₃² ≤ μ² ≤ h₂² ≤ ρ²), a
# harmonic function separates as E(ρ) E(μ) E(ν), E being a Lamé function of
# degree n: one of the 2n + 1 solutions of
#
#     (x² - h₃²)(x² - h₂²) E″ + x (2x² - h₃² - h₂²) E′ + [(h₃² + h₂²) p - n(n+1) x²] E = 0
#
# of the form ψ(x) P(x), P a polynomial of every other power and ψ one of 1,
# √|x² - h₃²|, √|x² - h₂²| and their product: the classes K, L, M, N
# (dassios2012, chapter 3). Writing P = Σ_k c_k x^{d-2k} turns the equation into a
# three-term recurrence on the c_k whose truncation is a tridiagonal
# eigenproblem for p (dassios2012, Eqs. (3.22), (3.48), (3.81)); its eigenvalues
# give the functions of the class, with c₀ = 1.
#
# The interior harmonics E(ρ) E(μ) E(ν) are polynomials of degree n in x; the
# exterior ones are F(ρ) E(μ) E(ν), with the Lamé function of the second kind
#
#     F(ρ) = (2n + 1) E(ρ) I(ρ) ,   I(ρ) = ∫_ρ^∞ dt / [E(t)² √(t² - h₃²) √(t² - h₂²)] ,
#
# which decays as ρ^{-n-1}.
#
# Number types. The eigenvalues are real and simple; they are computed and
# sorted on the values of the matrix by LAPACK, and each pair (p, c) is then
# brought to the number type of the chart: by Newton's method on
# (B - p 𝟏) c = 0, c₀ = 1, to the rounding of a floating-point type LAPACK does
# not serve (`BigFloat`), and by one step of it, taken with the Jacobian on the
# values, for each level of `ForwardDiff.Dual`, which gives the derivatives
# with respect to h₂ and h₃ (implicit-function theorem). The quadrature of
# F(ρ) takes its nodes in the floating-point type under the data. Symbols are
# refused: a sort and a convergence test compare values.

"""
    LameFunction{T}

Lamé function ``E(x) = \\psi(x) \\sum_k c_k\\,x^{d - 2k}`` of degree `n` of an
[`EllipsoidalChart`](@ref), with ``\\psi`` the product of
``\\sqrt{|x^2 - h_3^2|}`` (if `a == 1`) and ``\\sqrt{|x^2 - h_2^2|}`` (if `b == 1`),
``d = n - a - b``, `p` its separation constant and `coefficients` the ``c_k``,
``c_0 = 1``, in the number type `T` of the chart.

See also [`lame_functions`](@ref), [`lame_value`](@ref), [`lame_second_kind`](@ref).
"""
struct LameFunction{T <: Real}
    n::Int
    a::Int
    b::Int
    p::T
    coefficients::Vector{T}
end

"""
    lame_functions(chart::EllipsoidalChart, n) -> Vector{LameFunction{T}}

The ``2n + 1`` Lamé functions of degree `n` of `chart`, by class (K, L, M, N)
and, within a class, by increasing separation constant [dassios2012](@cite).

Their number type `T` is the floating-point type of the semi-focal distances
of the chart: `Float64`, `BigFloat`, or `ForwardDiff.Dual` at any nesting, in
which case the separation constants and the coefficients carry their
derivatives with respect to ``h_2`` and ``h_3``. The eigenvalues are computed
and sorted on the values by LAPACK; each eigenpair is then refined in `T` by
Newton's method, to the rounding of a `BigFloat` and by one step per level of
dual numbers ([theory](@ref th-lame-number-types)). A symbolic chart is
refused: eigenvalues are sorted by value.

# Examples
```jldoctest
julia> length(lame_functions(EllipsoidalChart(1.2, 0.8), 3))
7
```
"""
function lame_functions(chart::EllipsoidalChart{S}, n::Integer) where {S}
    n ≥ 0 || throw(DomainError(n, "the degree of a Lamé function must be non-negative"))
    # eigenvalues sorted by value, pairs refined to a tolerance: numbers only
    is_hard_numeric(S) || throw(
        ArgumentError(
            "the Lamé functions are computed from eigenvalues sorted by value: the semi-focal " *
                "distances of the chart must be numbers (floats or ForwardDiff duals), got $S"
        )
    )
    T = float(S)
    h₂², h₃² = T(chart.h₂)^2, T(chart.h₃)^2
    α, β = h₃² + h₂², h₃² * h₂²
    out = LameFunction{T}[]
    for (a, b) in ((0, 0), (1, 0), (0, 1), (1, 1))
        d = n - a - b
        d ≥ 0 || continue
        r = d ÷ 2 + 1                   # coefficients of x^d, x^{d-2}, …, x^{d mod 2}
        # 2(k+1)(2n-2k-1) c_{k+1} = [α (p - s_k²) - e_k] c_k + β f_k c_{k-1}, that
        # is α p c = A c with A tridiagonal, c_r = 0 closing it
        A = zeros(T, r, r)
        for k in 0:(r - 1)
            s, e, f = _lame_recurrence(n, a, b, k, h₂², h₃²)
            A[k + 1, k + 1] = α * s^2 + e
            k + 1 < r && (A[k + 1, k + 2] = 2 * (k + 1) * (2n - 2k - 1))
            k > 0 && (A[k + 1, k] = -β * f)
        end
        for x in _lame_eigenpairs(A ./ α)
            p = x[1]
            x[1] = one(T)               # the pair (p, c₁, …) becomes c
            push!(out, LameFunction{T}(n, a, b, p, x))
        end
    end
    return out
end

# The eigenpairs (p, c) of the matrix B of a class, c₀ = 1, by increasing p,
# each stored as the vector c with p in place of c₀: the unknowns of Newton's
# method below. In the types of LAPACK, its decomposition is the answer.
function _lame_eigenpairs(B::Matrix{T}) where {T <: LinearAlgebra.BlasReal}
    F = eigen(B)
    λ = real.(F.values)
    return Vector{T}[_lame_pair(λ[j], view(F.vectors, :, j)) for j in sortperm(λ)]
end
function _lame_pair(p, v::AbstractVector)
    x = real.(v) ./ real(v[1])
    x[1] = p
    return x
end

# In another floating-point type, the pairs of the matrix rounded to `Float64`
# start Newton's method in that type. The corrections are measured against the
# starting pair, with the floor that the recurrence sets on each coefficient:
# 1 for p and for c₀, 1/B_{k,k+1} from c_k to c_{k+1}, which carries the unit
# of length that c_{k+1}/c_k has.
function _lame_eigenpairs(B::Matrix{T}) where {T <: AbstractFloat}
    w = cumprod(vcat(1.0, inv.(Float64.(diag(B, 1)))))
    pairs = map(_lame_eigenpairs(Float64.(B))) do x₀
        _newton_to_rounding(x -> _lame_jacobian(B, x) \ _lame_residual(B, x), T.(x₀), max.(w, abs.(x₀)))
    end
    _lame_separated(first.(pairs))
    return pairs
end

# r converged pairs of distinct p are the whole spectrum of B, hence, sorted,
# each the refinement of its start. Two starts that led to one eigenvalue,
# which a start in `Float64` as wrong as the gap between two of them allows,
# differ by a rounding, far below the tolerance of the iteration: refused.
function _lame_separated(p::Vector{T}) where {T <: AbstractFloat}
    all(>(sqrt(eps(T))), diff(p) ./ max.(1, abs.(@view p[2:end]))) && return nothing
    error("the refinement of the Lamé functions in $T did not separate the separation constants $p")
end

# Under dual numbers, the pairs of the matrix of the values are converged, and
# one Newton step from them gives their partial derivatives exactly
# (implicit-function theorem): the residual of a pair without partials has the
# partials (∂ₖB) c, hence ∂ₖx = -J⁻¹ (∂ₖB) c with the Jacobian on the values.
# The step is written partial by partial, in the arithmetic of the values
# alone: numbers of two levels of duals are never combined, which keeps it
# exact when the levels bear the same tag, as those of `ForwardDiff.hessian`
# do. The values are those of the chart without derivatives, to the bit.
function _lame_eigenpairs(B::Matrix{D}) where {V, N, D <: ForwardDiff.Dual{<:Any, V, N}}
    Bᵥ = ForwardDiff.value.(B)
    ∂B = ntuple(k -> ForwardDiff.partials.(B, k), Val(N))
    return map(_lame_eigenpairs(Bᵥ)) do x
        J, c = _lame_jacobian(Bᵥ, x), _lame_coefficients(x)
        ∂x = map(∂ₖB -> J \ (∂ₖB * c), ∂B)
        [D(x[i], -ForwardDiff.Partials(map(∂ₖx -> ∂ₖx[i], ∂x))) for i in eachindex(x)]
    end
end

# The coefficients c of the pair x = (p, c₁, …): c₀ = 1 back in its place.
function _lame_coefficients(x::Vector)
    c = copy(x)
    c[1] = one(eltype(x))
    return c
end

# The residual F = (B - p 𝟏) c of the pair x and its Jacobian, factorized:
# B - p 𝟏 with its first column, the derivative with respect to the fixed c₀,
# replaced by ∂F/∂p = -c.
function _lame_residual(B::Matrix, x::Vector)
    c = _lame_coefficients(x)
    return B * c - x[1] * c
end
function _lame_jacobian(B::Matrix, x::Vector)
    J = B - x[1] * I
    J[:, 1] .= .-_lame_coefficients(x)
    return lu(J)
end

# Newton's steps granted to reach the rounding of a type from a start in
# `Float64`: each doubles the digits, so that 12 steps cover any precision in
# use; an iteration that needs more does not converge quadratically.
const _NEWTON_ROUNDING_STEPS = 12

# Newton's method x ← x - correction(x) from a start close to the root, until
# a correction, measured against `scale`, falls under the square root of the
# rounding of the type of x: the convergence being quadratic, the step that
# follows it would be at the rounding. An iteration that does not get there
# is refused rather than returned.
function _newton_to_rounding(correction::F, x, scale) where {F}
    tol = sqrt(eps(eltype(x)))
    for _ in 1:_NEWTON_ROUNDING_STEPS
        δ = correction(x)
        x -= δ
        norm(δ ./ scale, Inf) ≤ tol && return x
    end
    error("Newton's method did not reach the rounding of $(eltype(x)) in $(_NEWTON_ROUNDING_STEPS) steps from its start in Float64")
end

# The terms of the recurrence of the class (a, b) at the step k: the square s²
# of the shifted degree, the diagonal term e of the classes L and M, and the
# factor f of c_{k-1} (dassios2012, Eqs. (3.22), (3.48), (3.81)).
function _lame_recurrence(n, a, b, k, h₂², h₃²)
    a == b == 0 && return (n - 2k, zero(h₂²), (n - 2k + 2) * (n - 2k + 1))
    if a + b == 1
        h² = a == 1 ? h₂² : h₃²          # class L carries h₂² in its diagonal, M h₃²
        return (n - 2k - 1, (2n - 4k - 1) * h², (n - 2k + 1) * (n - 2k))
    end
    return (n - 2k - 1, zero(h₂²), (n - 2k) * (n - 2k - 1))
end

# The polynomial part of E and its derivative at x.
function _lame_polynomial(E::LameFunction{T}, x) where {T}
    d = E.n - E.a - E.b
    P = dP = zero(promote_type(T, typeof(x)))
    for (k, c) in enumerate(E.coefficients)
        j = d - 2 * (k - 1)
        P += c * x^j
        j > 0 && (dP += c * j * x^(j - 1))
    end
    return P, dP
end

"""
    lame_value(E, x, s₃, s₂, σ₃, σ₂) -> (value, derivative)
    lame_value(E, c, i) -> (value, derivative)

The Lamé function `E` and its derivative at `x`, the square roots of its class
being given as ``s_3 = \\sqrt{|x^2 - h_3^2|}`` and ``s_2 = \\sqrt{|x^2 - h_2^2|}``
with the sign of the coordinate's branch, their derivatives following from
``s\\,s' = \\sigma x``, ``\\sigma`` (`σ₃`, `σ₂`) the sign of ``x^2 - h^2``. The second
form takes the coordinates `c` of [`ellipsoidal_signed_coordinates`](@ref) and
the coordinate `i` = 1, 2, 3 (``\\rho``, ``\\mu``, ``\\nu``).
"""
function lame_value(E::LameFunction, x, s₃, s₂, σ₃::Int, σ₂::Int)
    P, dP = _lame_polynomial(E, x)
    R = promote_type(typeof(x), typeof(s₃), typeof(s₂))
    ψ, dψ = one(R), zero(R)
    if E.a == 1
        ψ, dψ = ψ * s₃, dψ * s₃ + ψ * σ₃ * x / s₃
    end
    if E.b == 1
        ψ, dψ = ψ * s₂, dψ * s₂ + ψ * σ₂ * x / s₂
    end
    return ψ * P, dψ * P + ψ * dP
end
function lame_value(E::LameFunction, c::NamedTuple, i::Integer)
    i == 1 && return lame_value(E, c.ρ, c.ρ3, c.ρ2, 1, 1)
    i == 2 && return lame_value(E, c.μ, c.μ3, c.μ2, 1, -1)
    i == 3 || throw(DomainError(i, "the ellipsoidal coordinate is 1 (ρ), 2 (μ) or 3 (ν)"))
    return lame_value(E, c.ν, c.ν3, c.ν2, -1, -1)
end

"""
    ellipsoidal_signed_coordinates(chart::EllipsoidalChart, x) -> NamedTuple

The ellipsoidal coordinates ``(\\rho, \\mu, \\nu)`` of the point `x`, from
[`cartesian_to_coords`](@ref), and the six square roots
``\\sqrt{|\\xi^2 - h_k^2|}`` that enter the Lamé functions, signed by the octant
of `x` [dassios2012; § 1.2](@cite): ``\\nu`` carries the sign of ``x_1``,
``\\sqrt{h_3^2 - \\nu^2}`` that of ``x_2`` and ``\\sqrt{h_2^2 - \\mu^2}`` that of
``x_3``. Fields `ρ, μ, ν, ρ3, ρ2, μ3, μ2, ν3, ν2`. With them the products
``E(\\rho)E(\\mu)E(\\nu)`` are harmonic in the whole space, whereas the chart alone
covers the quarter space ``x_2, x_3 \\ge 0``.
"""
function ellipsoidal_signed_coordinates(chart::EllipsoidalChart, x)
    ρ, μ, ν = cartesian_to_coords(chart, x)
    h₂², h₃² = chart.h₂^2, chart.h₃^2
    return (;
        ρ, μ, ν,
        ρ3 = sqrt(ρ^2 - h₃²), ρ2 = sqrt(ρ^2 - h₂²),
        μ3 = sqrt(μ^2 - h₃²), μ2 = _octant_sign(x[3]) * sqrt(h₂² - μ^2),
        ν3 = _octant_sign(x[2]) * sqrt(h₃² - ν^2), ν2 = sqrt(h₂² - ν^2),
    )
end
# The sign of a Cartesian component for the octants, +1 on its zero plane.
_octant_sign(v) = primal(v) < 0 ? -1 : 1

"""
    lame_second_kind(chart::EllipsoidalChart, E, ρ[, nodes]) -> (F, dF)

The Lamé function of the second kind ``F(\\rho) = (2n+1)\\,E(\\rho)\\,I(\\rho)`` and
its derivative, with
``I(\\rho) = \\int_\\rho^\\infty \\mathrm{d}t / [E(t)^2 \\sqrt{t^2-h_3^2}\\sqrt{t^2-h_2^2}]``,
computed as
``\\rho \\int_0^1 \\mathrm{d}s / [E(\\rho/s)^2 \\sqrt{\\rho^2-h_3^2 s^2}\\sqrt{\\rho^2-h_2^2 s^2}]``.
The factor ``\\sqrt{\\rho^2-h_2^2 s^2}`` falls to ``\\kappa = \\sqrt{\\rho^2-h_2^2}`` at
``s = 1``: for an elongated ellipsoid the integrand varies there over a length
``(\\kappa/h_2)^2``. The interval is split at ``s = 1/2``; on ``[1/2, 1]`` the
variable ``\\tau``, with ``1 - s^2 = (\\kappa/h_2)^2 \\sinh^2\\tau``, turns that
factor into ``\\kappa\\cosh\\tau`` and leaves a smooth integrand. Both parts are
integrated by Gauss–Legendre on `nodes` (nodes and weights on ``[0, 1]``; a
caller evaluating many functions passes them once). By default they are
``n + 24`` in `Float64`, a number that grows as the precision of the type does,
and are computed in the floating-point type under `ρ`, the chart and `E`: plain
numbers under duals, `BigFloat` under `BigFloat`. `ρ` and the semi-focal
distances may carry derivatives.
"""
function lame_second_kind(
        chart::EllipsoidalChart{S}, E::LameFunction{T}, ρ,
        nodes = _lame_quadrature(primal_type(promote_type(S, T, typeof(ρ))), E.n)
    ) where {S, T}
    h₂, h₃ = chart.h₂, chart.h₃
    xs, ws = nodes
    κ = sqrt(ρ^2 - h₂^2)
    τ₁ = asinh(sqrt(oftype(κ, 3)) * h₂ / (2κ))     # s = 1/2
    Eρs(s) = first(lame_value(E, ρ / s, sqrt((ρ / s)^2 - h₃^2), sqrt((ρ / s)^2 - h₂^2), 1, 1))
    I = zero(promote_type(S, T, typeof(ρ), eltype(xs), eltype(ws)))
    for (x, w) in zip(xs, ws)
        s = x / 2                                             # on [0, 1/2]
        I += (w / 2) / (Eρs(s)^2 * sqrt(ρ^2 - h₃^2 * s^2) * sqrt(ρ^2 - h₂^2 * s^2))
        τ = τ₁ * x                                            # on [1/2, 1]
        sh = sinh(τ)
        s = sqrt(1 - (κ * sh / h₂)^2)
        I += τ₁ * w * κ * sh / (h₂^2 * s * Eρs(s)^2 * sqrt(ρ^2 - h₃^2 * s^2))
    end
    I *= ρ
    s₃ = sqrt(ρ^2 - h₃^2)
    Eρ, dEρ = lame_value(E, ρ, s₃, κ, 1, 1)
    dI = -1 / (Eρ^2 * s₃ * κ)
    return (2E.n + 1) * Eρ * I, (2E.n + 1) * (dEρ * I + Eρ * dI)
end

# The default rule of the function of the second kind of degree n in the
# floating-point type T: n + 24 nodes at the 53 bits of `Float64`, the 24 in
# proportion of the precision beyond (the integrand is analytic: the digits
# gained are proportional to the number of nodes).
_lame_quadrature(::Type{T}, n::Integer) where {T <: AbstractFloat} =
    _gauss_legendre_01(T, n + cld(24 * precision(T), precision(Float64)))
# A symbolic ρ has no floating-point type under it: the rule in `Float64`.
_lame_quadrature(::Type, n::Integer) = _lame_quadrature(Float64, n)

# Gauss–Legendre rule of n nodes on [0, 1]. In the types of LAPACK, from the
# Jacobi matrix (Golub–Welsch): its eigenvalues are the nodes on [-1, 1], the
# squares of the first components of its eigenvectors the weights over 2.
_gauss_legendre_01(n::Integer) = _gauss_legendre_01(Float64, n)
function _gauss_legendre_01(::Type{T}, n::Integer) where {T <: LinearAlgebra.BlasReal}
    β = [k / sqrt(T(4k^2 - 1)) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(T, n), β))
    return (1 .+ F.values) ./ 2, F.vectors[1, :] .^ 2
end
# In another floating-point type, the nodes in `Float64` start Newton's method
# on the Legendre polynomial P_n in that type, and the weights on [-1, 1] are
# 2/[(1 - x²) P_n′(x)²].
function _gauss_legendre_01(::Type{T}, n::Integer) where {T <: AbstractFloat}
    x₀, _ = _gauss_legendre_01(Float64, n)
    x = [_newton_to_rounding(ξ -> first(_legendre_newton(n, ξ)), 2 * T(ξ₀) - 1, 1) for ξ₀ in x₀]
    return (1 .+ x) ./ 2, [1 / ((1 - ξ) * (1 + ξ) * last(_legendre_newton(n, ξ))^2) for ξ in x]
end

# The Newton correction P_n/P_n′ at x and P_n′(x), with
# (1 - x²) P_n′ = n (P_{n-1} - x P_n).
function _legendre_newton(n::Integer, x)
    P = legendre_P(n, 0, x)
    dP = n * (P[n] - x * P[n + 1]) / ((1 - x) * (1 + x))
    return P[n + 1] / dP, dP
end

export LameFunction, lame_functions, lame_value, lame_second_kind, ellipsoidal_signed_coordinates
