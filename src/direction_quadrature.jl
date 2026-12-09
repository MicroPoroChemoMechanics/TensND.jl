# ── Means over the directions of space ──────────────────────────────────────
#
# The mean of a function of the unit vector `ξ` over the unit circle (plane) or
# the unit sphere (space): Hill tensors, Green operators and orientation
# averages are such means. The value of the function is anything that can be
# added and scaled, a number or a tensor; the direction it receives is a `Tens`
# of order 1 in the canonical basis.
#
# The rules are the ones that are exact on the polynomials of the direction:
# the trapezoidal rule in the azimuth, whose error on a periodic analytic
# integrand decreases geometrically with the number of nodes, and
# Gauss-Legendre in the cosine of the polar angle. They differ from the exact
# averages over rotations of `tens_rotational_average.jl`, which act on a
# tensor and need no quadrature.

"""
    _gauss_legendre(T, n) -> (x, w)

Nodes and weights of the Gauss-Legendre rule of `n` nodes on `[-1, 1]`, in the
floating-point type `T`: the roots of the Legendre polynomial `Pₙ` by Newton's
method on its three-term recurrence, from the Chebyshev-like starting points
`cos(π (i - 1/4) / (n + 1/2))`, and the weights `2 / ((1 - x²) Pₙ′(x)²)`.
Newton's stopping test compares numbers: the rule exists in numeric types only
(`Float64`, `BigFloat`), which is where the nodes of a quadrature live; the
integrand may carry duals or symbols.
"""
function _gauss_legendre(::Type{T}, n::Integer) where {T <: AbstractFloat}
    n ≥ 1 || throw(ArgumentError("a Gauss-Legendre rule has at least one node, got n = $n"))
    x, w = Vector{T}(undef, n), Vector{T}(undef, n)
    for i in 1:n
        z = cos(T(π) * (i - one(T) / 4) / (n + one(T) / 2))
        dp = one(T)
        # Quadratic convergence from a start accurate to O(n⁻²): the bound is
        # generous for the 512 bits of the reference computations.
        for _ in 1:64
            p, dp = _legendre_and_derivative(n, z)
            δ = p / dp
            z -= δ
            abs(δ) ≤ 4 * eps(T) * max(abs(z), one(T)) && break
        end
        _, dp = _legendre_and_derivative(n, z)
        x[i], w[i] = z, 2 / ((1 - z^2) * dp^2)
    end
    return x, w
end

# `Pₙ(z)` and `Pₙ′(z)` by the recurrence `k Pₖ = (2k - 1) z Pₖ₋₁ - (k - 1) Pₖ₋₂`
# and `(z² - 1) Pₙ′ = n (z Pₙ - Pₙ₋₁)`; the roots are interior, `z² ≠ 1`.
function _legendre_and_derivative(n::Integer, z::T) where {T}
    p₀, p₁ = one(T), z
    for k in 2:n
        p₀, p₁ = p₁, ((2k - 1) * z * p₁ - (k - 1) * p₀) / k
    end
    return p₁, n * (z * p₁ - p₀) / (z^2 - 1)
end

_direction(c::T, s::T) where {T} = Tens(Vec{2, T}((c, s)))
_direction(sθ::T, cθ::T, cφ::T, sφ::T) where {T} = Tens(Vec{3, T}((sθ * cφ, sθ * sφ, cθ)))

"""
    circle_mean(f; nodes = 32, even = false, T = Float64)

Mean over the unit circle of the plane, ``\\frac{1}{2\\pi}\\int_0^{2\\pi}
f(\\underline{\\xi}(\\varphi))\\,\\mathrm{d}\\varphi`` with
``\\underline{\\xi} = \\cos\\varphi\\,\\underline{e}_1 + \\sin\\varphi\\,\\underline{e}_2``,
by the trapezoidal rule of `nodes` equal steps. `f` receives the direction as a
tensor of order 1 of the plane, with components of type `T`, and returns a
number or a tensor.

The rule is exact on the trigonometric polynomials of degree below `nodes`,
hence on the polynomials of ``\\underline{\\xi}`` of that degree, and its error
on a periodic analytic integrand decreases geometrically with `nodes`. With
`even = true` the function is taken as even, ``f(-\\underline{\\xi}) =
f(\\underline{\\xi})``, and evaluated on a half circle only: `nodes` evaluations
then give the accuracy of `2 nodes`.

# Examples
```jldoctest
julia> circle_mean(ξ -> ξ ⊗ ξ) ≈ tens_Id2(Val(2), Val(Float64)) / 2
true
```

See also [`sphere_mean`](@ref).
"""
function circle_mean(f::F; nodes::Integer = 32, even::Bool = false, T::Type{S} = Float64) where {F, S <: AbstractFloat}
    nodes ≥ 1 || throw(ArgumentError("circle_mean: at least one node is needed, got nodes = $nodes"))
    step = (even ? S(π) : 2 * S(π)) / nodes
    return _sum_values(j -> f(_direction(reverse(sincos(step * (j - 1)))...)), nodes) / nodes
end

# `g(1) + … + g(n)`, the accumulator taking the type of the values: a number or
# a tensor, of a type that the function alone decides.
function _sum_values(g::G, n::Integer) where {G}
    acc = g(1)
    for j in 2:n
        acc += g(j)
    end
    return acc
end

"""
    sphere_mean(f; nodes = 16, azimuth = even ? nodes : 2 * nodes, even = false, T = Float64)

Mean over the unit sphere, ``\\frac{1}{4\\pi}\\int_{\\|\\underline{\\xi}\\|=1}
f(\\underline{\\xi})\\,\\mathrm{d}S`` with ``\\underline{\\xi} =
\\sin\\theta\\,(\\cos\\varphi\\,\\underline{e}_1 + \\sin\\varphi\\,\\underline{e}_2) +
\\cos\\theta\\,\\underline{e}_3``, by a Gauss-Legendre rule of `nodes` nodes in
``\\cos\\theta`` and the trapezoidal rule of `azimuth` equal steps in
``\\varphi``. `f` receives the direction as a tensor of order 1, with
components of type `T`, and returns a number or a tensor.

The rule is exact on the polynomials of ``\\underline{\\xi}`` of degree up to
`2 nodes - 1` (and below `azimuth`). With `even = true` the function is taken
as even, ``f(-\\underline{\\xi}) = f(\\underline{\\xi})``, and evaluated on the
half sphere ``0 \\le \\varphi < \\pi`` only: the nodes in ``\\cos\\theta`` being
symmetric, the result is that of the full rule of `2 azimuth` steps, at half
the evaluations.

# Examples
```jldoctest
julia> sphere_mean(ξ -> ξ ⊗ ξ) ≈ tens_Id2(Val(3), Val(Float64)) / 3
true

julia> C = TensISO{3}(3.0, 2.0);

julia> sphere_mean(ξ -> ξ ⋅ C ⋅ ξ; even = true) ≈ sphere_mean(ξ -> ξ ⋅ C ⋅ ξ)
true
```

See also [`circle_mean`](@ref), and [`isotropify`](@ref) for the exact average
of a tensor over the rotations.
"""
function sphere_mean(
        f::F; nodes::Integer = 16, even::Bool = false, azimuth::Integer = even ? nodes : 2 * nodes,
        T::Type{S} = Float64,
    ) where {F, S <: AbstractFloat}
    azimuth ≥ 1 || throw(ArgumentError("sphere_mean: at least one azimuth is needed, got azimuth = $azimuth"))
    z, w = _gauss_legendre(S, nodes)
    step = (even ? S(π) : 2 * S(π)) / azimuth
    trig = [sincos(step * (j - 1)) for j in 1:azimuth]
    return _sum_values(i -> w[i] * _ring_sum(f, z[i], trig), nodes) / (2 * azimuth)
end

# The sum of `f` over the azimuths of the parallel of cosine `cθ`.
function _ring_sum(f::F, cθ, trig) where {F}
    sθ = sqrt(1 - cθ^2)
    return _sum_values(j -> f(_direction(sθ, cθ, trig[j][2], trig[j][1])), length(trig))
end

export circle_mean, sphere_mean
