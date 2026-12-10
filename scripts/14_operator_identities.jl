# # [Classical identities of the differential operators](@id tut-operator-identities)
#
# !!! tip "See also"
#     **Theory**: [Curvilinear differential calculus](@ref th-curvilinear) · [Classical coordinate systems](@ref th-predefined-systems)
#
#     **Manual**: [Charts, coordinate systems and surfaces](@ref man-coordinates-overview) · [Coordinate systems (symbolic)](@ref man-coorsystems) · [Coordinate systems (numerical)](@ref man-coorsystems-num) · [Charts and coordinate conversions](@ref man-charts)
#
#     **Tutorials**: [Differential operators, symbolically](@ref tut-symbolic-operators) · [Christoffel symbols](@ref tut-christoffel) · [Differential operators, numerically](@ref tut-numerical-operators) · [The operators in the classical systems](@ref tut-operators-catalog)
#
# Every identity below is **checked**, not quoted: each cell computes a residual
# that must be identically zero. Run on five charts of increasing awkwardness —
# Cartesian, polar, spherical, prolate spheroidal, and a deliberately
# **non-orthogonal** one — they exercise the Christoffel symbols, the index
# placement of each operator, and the covariant/contravariant bookkeeping all at
# once.
#
# This is the cheapest possible correctness net for a coordinate system: an
# identity that holds in Cartesian coordinates by inspection only survives a
# curvilinear chart if every connection term is right, and only survives a skew
# chart if the variances are right too.
#
# Theory: [Curvilinear differential calculus](@ref th-curvilinear),
# [Tensor algebra](@ref th-tensor-algebra).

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

# ## The charts under test
#
# The last one is the important one: every predefined system is **orthogonal**,
# and on an orthogonal chart the covariant and contravariant natural vectors
# coincide — so a whole class of mistakes stays invisible until a skew chart is
# tried.

u, v, w = symbols("u v w", real = true)

charts = [
    "cartesian" => coorsys_cartesian(),
    "polar" => coorsys_polar(),
    "spherical" => coorsys_spherical(),
    "non-orthogonal" => CoordinateSystem(Tens([u + v^2, v]), (u, v)),
]

for (name, CS) in charts
    ortho = isorthonormal(normalized_basis(CS))
    @printf "  %-16s dim %d   coords %-14s orthogonal: %s\n" name dimension(CS) string(coordinates(CS)) ortho
end

# ## A helper
#
# `residual` reduces a scalar, an array or a tensor to a single simplified
# expression that should vanish.

zeroresidual(x::Number) = tsimplify(x)
zeroresidual(x::AbstractArray) = tsimplify(maximum(abs, tsimplify.(x)))
zeroresidual(t::AbstractTens) = zeroresidual(components(t))

function check(label, chart, residual)
    r = zeroresidual(residual)
    ok = iszero(r)
    @printf "  %-14s %-42s %s\n" chart label (ok ? "0  ✓" : "→ $r")
    return ok
end

# ## Scalar identities
#
# ```math
# \nabla^{2}f=\mathrm{div}\bigl(\mathrm{grad}\,f\bigr),
# \qquad
# \nabla^{2}f=\mathrm{tr}\,\mathrm{Hess}\,f,
# \qquad
# \mathrm{Hess}\,f=(\mathrm{Hess}\,f)^{\!T}
# ```
#
# A generic function of the coordinates is used, so nothing can accidentally
# cancel.

println("\n── scalar identities ──")
for (name, CS) in charts
    q = coordinates(CS)
    f = SymFunction("f", real = true)(q...)
    g = SymFunction("g", real = true)(q...)

    check("∇²f = divergence(grad f)", name, laplacian(f, CS) - divergence(grad(f, CS), CS))
    check("∇²f = tr(hess f)", name, laplacian(f, CS) - tr(hess(f, CS)))
    H = canonical_components(hess(f, CS))       # not `components`: mixed variances in a skew basis
    check("hess f symmetric", name, H - transpose(H))
    check("grad(fg) = f grad g + g grad f", name, grad(f * g, CS) - (f * grad(g, CS) + g * grad(f, CS)))
    check("∇²(fg) = f∇²g + 2∇f·∇g + g∇²f", name,
        laplacian(f * g, CS) - (f * laplacian(g, CS) + 2 * (grad(f, CS) ⋅ grad(g, CS)) + g * laplacian(f, CS)))
end

# All zero on every chart, the skew one included — which is what makes these
# checks worth running.

# ## Vector identities
#
# ```math
# \mathrm{div}(f\,\underline{v})
# =\mathrm{grad}f\cdot\underline{v}+f\,\mathrm{div}\,\underline{v},
# \qquad
# \mathrm{div}(f\,\boldsymbol{1})=\mathrm{grad}\,f
# ```
#
# The vector field is built from arbitrary component functions **on the
# normalized basis**, so it has no special structure.

println("\n── vector identities ──")
for (name, CS) in charts
    d = dimension(CS)
    q = coordinates(CS)
    f = SymFunction("f", real = true)(q...)
    𝐯 = sum(SymFunction("v$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:d)
    𝟏 = tens_Id2(Val(d), Val(Sym))

    check("divergence(f𝐯) = grad f ⋅ 𝐯 + f divergence 𝐯", name,
        divergence(f * 𝐯, CS) - (grad(f, CS) ⋅ 𝐯 + f * divergence(𝐯, CS)))
    check("divergence(f𝟏) = grad f", name, divergence(f * 𝟏, CS) - grad(f, CS))
    check("divergence(grad 𝐯) = ∇²𝐯", name, divergence(grad(𝐯, CS), CS) - laplacian(𝐯, CS))
    check("tr(grad 𝐯) = divergence 𝐯", name, tr(grad(𝐯, CS)) - divergence(𝐯, CS))
end

# ## The Leibniz rule for `∂`
#
# The covariant derivative along one coordinate is a derivation: it satisfies
# the product rule for every product of the algebra.
#
# ```math
# \partial_i(\mathcal{T}\otimes\mathcal{T}')
# =\partial_i\mathcal{T}\otimes\mathcal{T}'
# +\mathcal{T}\otimes\partial_i\mathcal{T}'
# ```

println("\n── Leibniz rule for ∂ ──")
for (name, CS) in charts
    d = dimension(CS)
    q = coordinates(CS)
    𝐚 = sum(SymFunction("a$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:d)
    𝐛 = sum(SymFunction("b$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:d)
    i = 1

    check("∂(𝐚⊗𝐛) = ∂𝐚⊗𝐛 + 𝐚⊗∂𝐛", name,
        ∂(𝐚 ⊗ 𝐛, i, CS) - (∂(𝐚, i, CS) ⊗ 𝐛 + 𝐚 ⊗ ∂(𝐛, i, CS)))
    check("∂(𝐚⊗ˢ𝐛) = ∂𝐚⊗ˢ𝐛 + 𝐚⊗ˢ∂𝐛", name,
        ∂(𝐚 ⊗ˢ 𝐛, i, CS) - (∂(𝐚, i, CS) ⊗ˢ 𝐛 + 𝐚 ⊗ˢ ∂(𝐛, i, CS)))
    check("∂(𝐚⋅𝐛) = ∂𝐚⋅𝐛 + 𝐚⋅∂𝐛", name,
        ∂(𝐚 ⋅ 𝐛, i, CS) - (∂(𝐚, i, CS) ⋅ 𝐛 + 𝐚 ⋅ ∂(𝐛, i, CS)))
end

# ## Order-2 fields
#
# The equilibrium-type identity, stated for a **symmetric** field to keep the
# transposes out of the way:
#
# ```math
# \mathrm{div}(\boldsymbol{\sigma}\cdot\underline{v})
# =\mathrm{div}\,\boldsymbol{\sigma}\cdot\underline{v}
# +\boldsymbol{\sigma}:\mathrm{grad}\,\underline{v}
# \qquad(\boldsymbol{\sigma}=\boldsymbol{\sigma}^{\!T})
# ```
#
# and the metric being covariantly constant, `∂𝟏 = 0` — the statement that the
# connection is metric-compatible.

println("\n── order-2 fields ──")
for (name, CS) in charts
    d = dimension(CS)
    q = coordinates(CS)
    𝟏 = tens_Id2(Val(d), Val(Sym))
    𝐯 = sum(SymFunction("v$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:d)
    𝛔 = sum(
        SymFunction("s$(min(i, j))$(max(i, j))", real = true)(q...) *
            unit_vectors(CS, i) ⊗ˢ unit_vectors(CS, j) for i in 1:d, j in 1:d
    )

    check("∂𝟏 = 0  (metric compatibility)", name, ∂(𝟏, 1, CS))
    check("divergence(f𝟏) with f=1 ⟹ 0", name, divergence(𝟏, CS))
    check("divergence(𝛔⋅𝐯) = divergence 𝛔⋅𝐯 + 𝛔:grad 𝐯", name,
        divergence(𝛔 ⋅ 𝐯, CS) - (divergence(𝛔, CS) ⋅ 𝐯 + 𝛔 ⊡ grad(𝐯, CS)))
end

# ## The curl
#
# The curl is defined in dimension 3 (and in the plane), so its identities are
# checked on three charts of space: two orthogonal ones and a non-orthogonal
# one, built like the plane chart above from its position vector.
#
# ```math
# \underline{\mathrm{curl}}\,\underline{\mathrm{grad}}\,f=\underline{0},
# \qquad
# \mathrm{div}\,\underline{\mathrm{curl}}\,\underline{v}=0,
# \qquad
# \underline{\mathrm{curl}}(f\,\underline{v})
# =\underline{\mathrm{grad}}\,f\times\underline{v}+f\,\underline{\mathrm{curl}}\,\underline{v},
# \qquad
# \underline{\mathrm{curl}}\,\underline{v}
# =-\boldsymbol{\varepsilon}:\mathrm{skw}\,\mathrm{grad}\,\underline{v}
# ```
#
# The last one compares the formula `curl` uses, free of Christoffel symbols
# ([The curl](@ref th-curl)), with its definition from the skew part of the
# gradient, which goes through the connection.

charts3 = [
    "cylindrical" => coorsys_cylindrical(),
    "spherical" => coorsys_spherical(),
    "non-orthogonal" => CoordinateSystem(Tens([u + v^2, v, w + u]), (u, v, w)),
]

# On the skew chart the normalized basis carries ``\sqrt{(4v^2+1)^2}``, which
# SymPy reduces only once the expression is factored:

factored(t::AbstractTens) = factor.(components(t))

println("\n── the curl ──")
for (name, CS) in charts3
    q = coordinates(CS)
    f = SymFunction("f", real = true)(q...)
    𝐯 = sum(SymFunction("v$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:3)
    ε = Tens(levi_civita(Sym))

    check("curl(grad f) = 0", name, curl(grad(f, CS), CS))
    check("divergence(curl 𝐯) = 0", name, divergence(curl(𝐯, CS), CS))
    check("curl(f𝐯) = grad f × 𝐯 + f curl 𝐯", name,
        curl(f * 𝐯, CS) - (grad(f, CS) × 𝐯 + f * curl(𝐯, CS)))
    check("curl 𝐯 = −ε : skewgrad 𝐯", name, factored(curl(𝐯, CS) + ε ⊡ skewgrad(𝐯, CS)))
end

# ## Products of two fields
#
# The classical identities of vector analysis that mix the curl with the cross
# and the scalar products of two fields ``\underline{u}`` and ``\underline{v}``,
# and the double curl, which brings in the vector Laplacian:
#
# ```math
# \begin{aligned}
# \mathrm{div}(\underline{u}\times\underline{v})
# &=\underline{v}\cdot\underline{\mathrm{curl}}\,\underline{u}-\underline{u}\cdot\underline{\mathrm{curl}}\,\underline{v},\\
# \underline{\mathrm{curl}}(\underline{u}\times\underline{v})
# &=\underline{u}\,\mathrm{div}\,\underline{v}-\underline{v}\,\mathrm{div}\,\underline{u}
# +\mathrm{grad}\,\underline{u}\cdot\underline{v}-\mathrm{grad}\,\underline{v}\cdot\underline{u},\\
# \underline{\mathrm{grad}}(\underline{u}\cdot\underline{v})
# &=(\mathrm{grad}\,\underline{u})^{\!T}\cdot\underline{v}+(\mathrm{grad}\,\underline{v})^{\!T}\cdot\underline{u},\\
# \underline{\mathrm{curl}}\,\underline{\mathrm{curl}}\,\underline{v}
# &=\underline{\mathrm{grad}}\,\mathrm{div}\,\underline{v}-\nabla^{2}\underline{v} .
# \end{aligned}
# ```
#
# With the convention of `grad` (derivative index on the right),
# ``\mathrm{grad}\,\underline{u}\cdot\underline{v}`` is the derivative of
# ``\underline{u}`` in the direction ``\underline{v}``. `factored` extends to the
# scalar residuals:

factored(x::Number) = factor(x)

println("\n── products of two fields ──")
for (name, CS) in charts3
    q = coordinates(CS)
    𝐮 = sum(SymFunction("u$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:3)
    𝐯 = sum(SymFunction("v$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:3)

    check("div(𝐮×𝐯) = 𝐯⋅curl 𝐮 − 𝐮⋅curl 𝐯", name,
        factored(divergence(𝐮 × 𝐯, CS) - (𝐯 ⋅ curl(𝐮, CS) - 𝐮 ⋅ curl(𝐯, CS))))
    check("curl(𝐮×𝐯) = 𝐮 div 𝐯 − 𝐯 div 𝐮 + …", name,
        factored(curl(𝐮 × 𝐯, CS) - (𝐮 * divergence(𝐯, CS) - 𝐯 * divergence(𝐮, CS) + grad(𝐮, CS) ⋅ 𝐯 - grad(𝐯, CS) ⋅ 𝐮)))
    check("grad(𝐮⋅𝐯) = ᵗgrad 𝐮⋅𝐯 + ᵗgrad 𝐯⋅𝐮", name,
        factored(grad(𝐮 ⋅ 𝐯, CS) - (transpose(grad(𝐮, CS)) ⋅ 𝐯 + transpose(grad(𝐯, CS)) ⋅ 𝐮)))
    check("curl curl 𝐯 = grad div 𝐯 − ∇²𝐯", name,
        factored(curl(curl(𝐯, CS), CS) - (grad(divergence(𝐯, CS), CS) - laplacian(𝐯, CS))))
end

# ## Why the skew chart matters
#
# Every identity above holds in Cartesian coordinates for trivial reasons. On an
# orthogonal curvilinear chart they start to test the Christoffel symbols. Only
# on a **non-orthogonal** chart do they test the covariant/contravariant
# bookkeeping as well, because that is the only case where the natural basis and
# its dual differ.
#
# A concrete illustration: `x²−y²` is harmonic, and stays harmonic whatever the
# chart used to express it.

println("\n── harmonic functions survive any chart ──")
harmonics = [
    "cartesian" => (coorsys_cartesian(), (q -> q[1]^2 - q[2]^2)),
    "polar" => (coorsys_polar(), (q -> q[1]^2 * cos(2q[2]))),
    "spherical" => (coorsys_spherical(), (q -> 1 / q[3])),
    "non-orthogonal" => (charts[4][2], (q -> (q[1] + q[2]^2)^2 - q[2]^2)),
]
for (name, (CS, f)) in harmonics
    check("∇²(harmonic) = 0", name, laplacian(f(coordinates(CS)), CS))
end

# ## The spheroidal chart
#
# The hardest symbolic case, kept apart because its expressions are large. The
# associated Legendre products are harmonic in prolate spheroidal coordinates —
# a check that fails unless every one of the nine non-vanishing Christoffel
# symbols is correct.

Spheroidal = coorsys_spheroidal()
ϕs, ps, qs = coordinates(Spheroidal)
P = sympy.assoc_legendre

println("\n── spheroidal harmonics ──")
for (n, m) in ((2, 0), (2, 1))
    T = P(n, m, ps) * P(n, m, qs) * cos(m * ϕs)
    check("∇²[P_$(n)^$(m)(p)P_$(n)^$(m)(q)cos($(m)φ)] = 0", "spheroidal",
        simplify(laplacian(T, Spheroidal)))
end

# ## Summary
#
# | Family | What it exercises |
# |:--|:--|
# | scalar identities | the Laplacian as `divergence∘grad`, symmetry of the Hessian |
# | vector identities | the connection terms, `tr(grad 𝐯) = divergence 𝐯` |
# | Leibniz for `∂` | that the covariant derivative really is a derivation |
# | order-2 fields | metric compatibility `∂𝟏 = 0`, the equilibrium identity |
# | the curl | its Christoffel-free formula against its definition |
# | products of two fields | the curl and the divergence of a cross product, the gradient of a scalar product, the double curl |
# | skew chart | covariant vs contravariant bookkeeping — invisible otherwise |
#
# The same identities are asserted as tests in `test/test_conventions.jl`, so a
# regression fails the suite rather than merely printing a nonzero here.
