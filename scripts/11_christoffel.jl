# # [Christoffel symbols](@id tut-christoffel)
#
# !!! tip "See also"
#     **Theory**: [Curvilinear differential calculus](@ref th-curvilinear) · [Classical coordinate systems](@ref th-predefined-systems)
#
#     **Manual**: [Charts, coordinate systems and surfaces](@ref man-coordinates-overview) · [Coordinate systems (symbolic)](@ref man-coorsystems) · [Coordinate systems (numerical)](@ref man-coorsystems-num) · [Charts and coordinate conversions](@ref man-charts)
#
#     **Tutorials**: [Differential operators, symbolically](@ref tut-symbolic-operators) · [Differential operators, numerically](@ref tut-numerical-operators) · [Classical identities of the differential operators](@ref tut-operator-identities) · [The operators in the classical systems](@ref tut-operators-catalog)
#
# The connection coefficients are what distinguish a derivative in a curvilinear
# chart from a plain partial derivative. This tutorial computes them from their
# definition, checks that definition term by term, tabulates them for every
# predefined system, confirms that the symbolic and the automatic-differentiation
# computations agree, and builds a non-trivial custom chart.
#
# ```math
# \frac{\partial\underline{a}_j}{\partial q^i}=\Gamma^k_{ij}\,\underline{a}_k
# \qquad\Longleftrightarrow\qquad
# \Gamma^k_{ij}=\frac{\partial\underline{a}_j}{\partial q^i}\cdot\underline{a}^k
# ```
#
# Theory: [Curvilinear differential calculus](@ref th-curvilinear).
#
# !!! note "Storage convention"
#     [`christoffel`](@ref) returns an array indexed
#     `Γ[i,j,k]` ``=\Gamma^k_{ij}`` — the contravariant index **last**.

import Pkg                                                          #jl
Pkg.activate(joinpath(@__DIR__, "..", "docs"); io = devnull)        #jl
## The `docs` environment declares every dependency the tutorials use     #jl
## (SymPy, Symbolics, BenchmarkTools, ...) and resolves TensND             #jl
## itself through `[sources]`. These four lines are stripped from the      #jl
## generated page and notebook, which already run inside that project.     #jl

using TensND
using LinearAlgebra
using SymPyPythonCall
using Printf

# ## Checking the definition term by term
#
# Compute ``\partial_i\underline{a}_j\cdot\underline{a}^k`` directly from the
# natural basis and compare with the stored array. In spherical coordinates:

Spherical = coorsys_spherical()
coords = coordinates(Spherical)
Γ = christoffel(Spherical)
d = 3

residuals = [
    tsimplify(
        ∂(natural_vectors(Spherical, j, :cov), coords[i], Spherical) ⋅ natural_vectors(Spherical, k, :cont)
            - Γ[i, j, k],
    )
        for i in 1:d, j in 1:d, k in 1:d
]
println("all Γ recovered from the definition ? ", all(iszero, residuals))

# Symmetry in the lower pair, ``\Gamma^k_{ij}=\Gamma^k_{ji}``, which follows
# from ``\partial_i\partial_j\underline{OM}=\partial_j\partial_i\underline{OM}``:

tsimplify(maximum(abs.(Γ - permutedims(Γ, (2, 1, 3)))))

# ## Every predefined system
#
# Only the non-vanishing symbols are listed.

function christoffel_table(name, CS)
    c = coordinates(CS)
    G = christoffel(CS)
    dim = length(c)
    println("── ", name, "   coords = ", c, "   Lamé = ", lame_coefficients(CS))
    any_nz = false
    for i in 1:dim, j in 1:dim, k in 1:dim
        v = tsimplify(G[i, j, k])
        if !iszero(v)
            @printf "     Γ^%s_%s%s = %s\n" string(c[k]) string(c[i]) string(c[j]) string(v)
            any_nz = true
        end
    end
    any_nz || println("     (all vanish — this is a Cartesian chart)")
    return println()
end

christoffel_table("cartesian", coorsys_cartesian())
christoffel_table("polar", coorsys_polar())
christoffel_table("cylindrical", coorsys_cylindrical())
christoffel_table("spherical", coorsys_spherical())

# The Cartesian chart is precisely the one whose connection vanishes; every other
# chart has a ``\Gamma`` term.

# ## Why they matter
#
# The divergence of the radial unit vector is ``2/r`` in spherical coordinates,
# although the field has constant components ``(0,0,1)`` in the normalized
# basis. The whole answer comes from the connection.

θ, ϕ, r = coordinates(Spherical)
𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ = unit_vectors(Spherical)
@set_coorsys Spherical

components(𝐞ʳ), tsimplify(divergence(𝐞ʳ))

# ## Symbolic and numerical computations agree
#
# the pointwise [`CoordinateSystem`](@ref) evaluates the same geometry pointwise with
# `ForwardDiff` instead of SymPy. The Christoffel closure uses the same
# ``\Gamma[i,j,k]=\Gamma^k_{ij}`` convention, so the two can be compared
# directly.

CSnum = coorsys_spherical(PointwiseGeometry)
x₀ = [0.7, 1.1, 2.3]                       # (θ, ϕ, r)

Γnum = christoffel(CSnum, x₀)
at_x₀ = Dict(θ => x₀[1], ϕ => x₀[2], r => x₀[3])
Γsym = map(γ -> Float64(tsimplify(γ).subs(at_x₀)), Γ)

println("‖Γ_num − Γ_sym‖ at (θ,ϕ,r) = ", x₀, " : ", norm(Γnum - Γsym))

# The same for the Lamé coefficients ``\chi=(r,\,r\sin\theta,\,1)``:

(lame_coefficients(CSnum, x₀), (x₀[3], x₀[3] * sin(x₀[1]), 1.0))

# ## A custom chart: prolate spheroidal coordinates
#
# Non-trivial charts produce metric expressions SymPy will not reduce on its
# own. [`CoordinateSystem`](@ref) therefore accepts auxiliary variables and rewrite
# rules — `tmp_coords` standing for compound expressions, `tmp_var` substituting
# them in, and `to_coords` eliminating them again before differentiation.
#
# Prolate spheroidal coordinates ``(\varphi,p,q)`` with focal distance ``c``:
#
# ```math
# \underline{OM}=c\bigl(\bar p\,\bar q\cos\varphi,\;
#                       \bar p\,\bar q\sin\varphi,\;
#                       p\,q\bigr),
# \qquad
# \bar p=\sqrt{1-p^2},\quad \bar q=\sqrt{q^2-1}.
# ```

Spheroidal = coorsys_spheroidal()
coordinates(Spheroidal)

#-

canonical_components(position_vector(Spheroidal))

# The Lamé coefficients, which without the simplification machinery come out as
# unreadable nested radicals:

lame_coefficients(Spheroidal)

# A harmonic check: the first Cartesian coordinate squared has Laplacian 2,
# whatever the chart used to compute it.

simplify(laplacian(position_vector(Spheroidal)[1]^2, Spheroidal))

# ## Spheroidal harmonics
#
# Associated Legendre products ``P_n^m(p)\,P_n^m(q)\cos m\varphi`` are harmonic
# in this chart — a genuine test of the connection, since the result is zero
# only if every ``\Gamma`` term is right.

ϕs, ps, qs = coordinates(Spheroidal)
P = sympy.assoc_legendre

for (n, m) in ((2, 0), (2, 1), (3, 2))
    T = P(n, m, ps) * P(n, m, qs) * cos(m * ϕs)
    lap = simplify(laplacian(T, Spheroidal))
    @printf "  ∇²[P_%d^%d(p) P_%d^%d(q) cos(%dφ)] = %s\n" n m n m m string(lap)
end

# ## Building a chart from an `OM` function alone
#
# The numerical computation needs no symbolic setup at all: hand
# the pointwise [`CoordinateSystem`](@ref) a differentiable position map and it derives the Lamé
# coefficients, the rotation to the normalized frame and the Christoffel symbols
# by automatic differentiation.
#
# Elliptic coordinates in the plane,
# ``\underline{OM}(\mu,\nu)=a(\cosh\mu\cos\nu,\;\sinh\mu\sin\nu)``:

a_ell = 2.0
OM_elliptic = x -> [a_ell * cosh(x[1]) * cos(x[2]), a_ell * sinh(x[1]) * sin(x[2])]
CS_ell = CoordinateSystem(OM_elliptic, 2)

x_ell = [1.0, 0.8]
χ_ell = lame_coefficients(CS_ell, x_ell)
χ_exact = a_ell * sqrt(sinh(x_ell[1])^2 + sin(x_ell[2])^2)
println("Lamé  : ", round.(χ_ell, digits = 10), "   exact (both equal) : ", round(χ_exact, digits = 10))

# ``\cosh\mu\cos\nu`` is harmonic in elliptic coordinates — it is the real part
# of ``\cosh(\mu+i\nu)``:

lap_harm = laplacian(x -> cosh(x[1]) * cos(x[2]), CS_ell)(x_ell)
@printf "∇²(cosh μ cos ν) = %.3e   (should vanish)\n" lap_harm
