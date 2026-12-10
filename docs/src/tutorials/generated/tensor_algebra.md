```@meta
EditURL = "../../../../scripts/02_tensor_algebra.jl"
```

# [Tensor products, contractions and their identities](@id tut-tensor-algebra)

!!! tip "See also"
    **Theory**: [Tensor algebra](@ref th-tensor-algebra) · [Notation and conventions](@ref th-notation) · [Kelvin–Mandel representation](@ref th-kelvin-mandel)

    **Manual**: [Tensors](@ref man-tensors)

    **Tutorials**: [Performance of the structured types](@ref tut-performance)

The products of [Tensor algebra](@ref th-tensor-algebra), checked rather than
asserted: the index formulas, the eight algebraic identities, the two order-4
identities, and the isotropic projection they make possible.

The operators, once:

| symbol | function | index formula |
|:--|:--|:--|
| `⊗` | `otimes` | ``(\mathcal{T}\otimes\mathcal{T}')_{i\ldots j\ldots}=\mathcal{T}_{i\ldots}\mathcal{T}'_{j\ldots}`` |
| `⊗ˢ` | [`sotimes`](@ref) | symmetrized over the last index of the left and the first of the right |
| `⊠` | [`otimesu`](@ref) | ``(\boldsymbol{a}\boxtimes\boldsymbol{b})_{ijkl}=a_{ik}b_{jl}`` |
| `⊠ˢ` | [`otimesul`](@ref) | ``(a_{ik}b_{jl}+a_{il}b_{jk})/2`` |
| `⋅` | `dot` | one contracted index |
| `⊡` | `dcontract` | two contracted indices (pair-wise convention) |
| `⊙` | [`qcontract`](@ref) | four contracted indices |

and [`contract`](@ref)`(t, i, j)` for the contraction of two slots of one tensor.

````@example tensor_algebra
using TensND
using LinearAlgebra
using SymPyPythonCall
using Tensors
using Random

Random.seed!(20260804)
````

## Symmetrized tensor product

``\underline{u}\stackrel{s}{\otimes}\underline{v}
 =(\underline{u}\otimes\underline{v}+\underline{v}\otimes\underline{u})/2``:

````@example tensor_algebra
a = Tens(Vec{3}((i) -> symbols("a$i", real = true)))
b = Tens(Vec{3}((i) -> symbols("b$i", real = true)))
a ⊗ b
````

````@example tensor_algebra
a ⊗ˢ b
````

Their difference is the antisymmetric part, which ``\otimes^s`` removes:

````@example tensor_algebra
tsimplify(components(a ⊗ b - a ⊗ˢ b))
````

## Contraction and contracted products in an oblique basis

The [contraction](@ref th-contraction) pairs one upper index with one lower
index, so its result does not depend on the basis. Take an oblique basis and a
tensor of order 3 stored there with mixed variances:

````@example tensor_algebra
ℬ = Basis(randn(3, 3) + 3I)
T3 = express(Tens(randn(3, 3, 3)), ℬ, (:cov, :cont, :cov))
variance(T3)
````

Contracting its first and third slots gives an order-1 tensor; its canonical
components are the sum of the canonical components over the two slots:

````@example tensor_algebra
c13 = contract(T3, 1, 3)
canonical_components(c13) - [sum(canonical_components(T3)[k, j, k] for k in 1:3) for j in 1:3]
````

The [contracted products](@ref th-contracted-products) are a tensor product
followed by such a contraction. Between vectors and order-2 tensors of the same
basis, with ``\boldsymbol{a}`` acting as a linear map:

````@example tensor_algebra
u, v, w = (express(Tens(randn(3)), ℬ) for _ in 1:3)
𝐚, 𝐛 = (express(Tens(randn(3, 3)), ℬ, (:cont, :cov)) for _ in 1:2)
[
    "(u⊗v)·w = (v·w) u" => norm((u ⊗ v) ⋅ w - (v ⋅ w) * u),
    "u·a = ᵗa·u" => norm(u ⋅ 𝐚 - transpose(𝐚) ⋅ u),
    "(a·b)·u = a·(b·u)" => norm((𝐚 ⋅ 𝐛) ⋅ u - 𝐚 ⋅ (𝐛 ⋅ u)),
    "ᵗ(a·b) = ᵗb·ᵗa" => norm(transpose(𝐚 ⋅ 𝐛) - transpose(𝐛) ⋅ transpose(𝐚)),
]
````

The double contraction of `TensND` contracts pair with pair,
``\boldsymbol{a}:\boldsymbol{b}=\mathrm{tr}(\boldsymbol{a}\cdot{}^{t}\boldsymbol{b})``;
the nested convention would give
``\mathrm{tr}(\boldsymbol{a}\cdot\boldsymbol{b})``. The two differ for two
general tensors and coincide as soon as one of them is symmetric:

````@example tensor_algebra
𝐬 = (𝐛 + transpose(𝐛)) / 2
(𝐚 ⊡ 𝐛 - tr(𝐚 ⋅ transpose(𝐛)), 𝐚 ⊡ 𝐛 - tr(𝐚 ⋅ 𝐛), 𝐚 ⊡ 𝐬 - tr(𝐚 ⋅ 𝐬))
````

The same with symbols, in the canonical basis: the difference between the two
conventions only involves the skew part of ``\boldsymbol{b}``.

````@example tensor_algebra
𝐚ₛ = Tens(Tensor{2, 3}((i, j) -> symbols("a$i$j", real = true)))
𝐛ₛ = Tens(Tensor{2, 3}((i, j) -> symbols("b$i$j", real = true)))
tsimplify(𝐚ₛ ⊡ 𝐛ₛ - tr(𝐚ₛ ⋅ 𝐛ₛ))
````

## The two order-4 identities

``\mathbb{1}=\boldsymbol{1}\boxtimes\boldsymbol{1}`` is the identity of *all*
order-2 tensors; ``\mathbb{I}=\boldsymbol{1}\stackrel{s}{\boxtimes}\boldsymbol{1}``
only of the **symmetric** ones.

````@example tensor_algebra
𝟏 = Matrix(1.0I, 3, 3)
𝕀 = components(tens_Id4(Val(3), Val(Float64)))

norm(𝕀 - 𝟏 ⊠ˢ 𝟏)
````

On a *non*-symmetric argument they differ: ``\mathbb{I}`` returns the
symmetric part, ``\mathbb{1}`` the tensor itself.

````@example tensor_algebra
m = rand(3, 3)
norm((𝟏 ⊠ 𝟏) ⊡ m - m), norm((𝟏 ⊠ˢ 𝟏) ⊡ m - m), norm((𝟏 ⊠ˢ 𝟏) ⊡ m - (m + m') / 2)
````

## The identities of the box algebra

All five hold to machine precision on random arguments.

````@example tensor_algebra
A, B, C, D = rand(3, 3), rand(3, 3), rand(3, 3), rand(3, 3)

ids = [
    "(a⊠b):(c⊠d) = (a·c)⊠(b·d)" => norm((A ⊠ B) ⊡ (C ⊠ D) - (A * C) ⊠ (B * D)),
    "(a⊠b):c     = a·c·ᵗb" => norm((A ⊠ B) ⊡ C - A * C * B'),
    "(a⊠ˢb):c    = (a·c·ᵗb + a·ᵗc·ᵗb)/2" => norm((A ⊠ˢ B) ⊡ C - (A * C * B' + A * C' * B') / 2),
    "(a⊗b):(c⊗d) = (b:c) a⊗d" => norm((A ⊗ B) ⊡ (C ⊗ D) - sum(B .* C) * (A ⊗ D)),
    "(a⊠b):(a⁻¹⊠b⁻¹) = 1⊠1" => norm((A ⊠ B) ⊡ (inv(A) ⊠ inv(B)) - 𝟏 ⊠ 𝟏),
]
for (name, residual) in ids
    println(rpad(name, 38), " residual = ", residual)
end
````

## The one that fails

There is **no** termwise inverse for ``\stackrel{s}{\boxtimes}``. Equality
requires ``\boldsymbol{a}`` and ``\boldsymbol{b}`` to be *proportional* —
commuting is not enough, and taking ``\boldsymbol{b}=\boldsymbol{1}`` does not
help either.

````@example tensor_algebra
chk(x, y) = norm((x ⊠ˢ y) ⊡ (inv(x) ⊠ˢ inv(y)) - 𝟏 ⊠ˢ 𝟏)
D1, D2 = diagm(rand(3)), diagm(rand(3))     # diagonal ⟹ they commute

for (name, r) in [
        "b = a          " => chk(A, A),
        "b = 3a         " => chk(A, 3A),
        "a, b commuting " => chk(D1, D2),
        "b = 1          " => chk(A, 𝟏),
    ]
    println(name, " residual = ", round(r, sigdigits = 4))
end
````

Only proportionality works. This is why inversion is implemented per symmetry
class rather than by one generic formula.

## Quadruple contraction is the Frobenius product

``\mathbb{J}`` and ``\mathbb{K}`` are complementary orthogonal projectors, and
their norms are the dimensions of the subspaces they project onto.

````@example tensor_algebra
𝕁 = tens_J4(Val(3), Val(Float64))
𝕂 = tens_K4(Val(3), Val(Float64))

(𝕁 ⊙ 𝕁, 𝕂 ⊙ 𝕂, 𝕁 ⊙ 𝕂)
````

``\mathbb{J}::\mathbb{J}=1`` (one spherical direction),
``\mathbb{K}::\mathbb{K}=5`` (five deviatoric ones), and they are orthogonal.
In dimension ``d`` the second is ``d(d+1)/2-1``:

````@example tensor_algebra
[(d, tens_K4(Val(d), Val(Float64)) ⊙ tens_K4(Val(d), Val(Float64)), d * (d + 1) ÷ 2 - 1) for d in 2:3]
````

## Isotropic projection

The closest isotropic tensor for the Frobenius distance, obtained by dividing
each scalar product by the corresponding norm:

```math
\mathrm{ISO}(\mathbb{T})=(\mathbb{T}::\mathbb{J})\,\mathbb{J}
+\frac{\mathbb{T}::\mathbb{K}}{5}\,\mathbb{K}
```

On a genuinely isotropic input it is exact — here a stiffness with bulk
modulus ``k`` and shear modulus ``\mu``:

````@example tensor_algebra
k, μ = symbols("k μ", positive = true)
𝕀s, 𝕁s, 𝕂s = iso_projectors(Val(3), Val(Sym))
ℂ = 3k * 𝕁s + 2μ * 𝕂s

(tsimplify(ℂ ⊙ 𝕁s / 3), tsimplify(ℂ ⊙ 𝕂s / 10))
````

recovering ``k`` and ``\mu`` exactly.

On an anisotropic input it is a genuine approximation. Take an orthotropic
stiffness and isotropize it:

````@example tensor_algebra
t = TensOrtho(10.0, 8.0, 9.0, 3.0, 2.0, 4.0, 2.5, 3.0, 1.5, CanonicalBasis{3, Float64}())
Ct = components(t)
kiso = (Ct ⊙ components(𝕁)) / 3
μiso = (Ct ⊙ components(𝕂)) / 10
(kiso, μiso)
````

````@example tensor_algebra
Biso, d, drel = project(Ct, :ISO)
println("closest isotropic tensor : ", Biso)
println("relative distance        : ", round(drel, sigdigits = 4))
````

The projection agrees with the closed form:

````@example tensor_algebra
norm(components(Biso) - (3kiso * components(𝕁) + 2μiso * components(𝕂)))
````

## Isotropization does not commute with inversion

Projecting a stiffness and projecting its compliance give **different**
isotropic materials, because the Euclidean distance is not invariant under
inversion.

````@example tensor_algebra
Siso, _, _ = project(components(inv(t)), :ISO)
lhs = components(inv(Biso))          # ISO(ℂ) then invert
rhs = components(Siso)               # invert then ISO

println("‖inv(ISO(ℂ)) − ISO(inv(ℂ))‖ = ", round(norm(lhs - rhs), sigdigits = 4))
println("relative                    = ", round(norm(lhs - rhs) / norm(rhs), sigdigits = 4))
````

A reported isotropic estimate must therefore always say **which** of the
stiffness or the compliance was projected. Distances that repair this are
discussed in [Isotropic tensors](@ref th-isotropic).

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

