# Products of vectors through the volume form of a basis: the cross product of
# d − 1 vectors of dimension d (`cross`, `×` and `∧` in dimension 3), the mixed
# product of d vectors, and the Gram matrix and determinant of k vectors.
#
# Rests on `_volume_form` (bases.jl), the signed volume `V = det[𝐠₁ ⋯ 𝐠_d]` of a
# basis, which makes the Levi-Civita tensor `ε = V ε̄` in it, and on the
# pivot-free determinants and cofactors of `array_utils.jl`. Theory: Tensor
# algebra, "Cross product and orientation".

# The basis the operands are written in, the best of theirs (as `same_basis`
# chooses for two); the components are then read in it, not through `express`,
# whose result type is not inferred in a general basis.
_common_basis(ts::AbstractTens...) = foldl(choose_best_basis, map(get_basis, ts))

# The contravariant components of vectors in `ℬ` as the columns of a static
# matrix, read by index: `components` returns a `Vec` or a `Vector` according
# to the basis, which a `Tuple` of unknown length would leave uninferred.
function _column(u::AbstractTens{1, dim}, ℬ::AbstractBasis{dim}) where {dim}
    c = components(u, ℬ, (:cont,))
    return SVector{dim}(ntuple(i -> c[i], Val(dim)))
end
_columns(us::Tuple, ℬ::AbstractBasis) = hcat(map(u -> _column(u, ℬ), us)...)

"""
    cross(u₁::AbstractTens{1,d}, …, u_{d-1}::AbstractTens{1,d}) -> AbstractTens{1,d}
    u × v,  u ∧ v                       (dimension 3)

Cross product of `d − 1` vectors of dimension `d`: the vector `c` such that

    [u₁, …, u_{d-1}, x] = c ⋅ x   for every vector x,

`[⋯]` being the [`mixed_product`](@ref). Its covariant components are
`cᵢ = V ε̄_{j₁⋯j_{d-1} i} u₁^{j₁} ⋯ u_{d-1}^{j_{d-1}}`, with `ε̄` the permutation
symbol and `V = det[𝐠₁ ⋯ 𝐠_d]` the signed volume of the basis: the product keeps
its meaning in a basis that is neither orthonormal nor direct. The result is
written in the basis of the operands (the best of theirs when they differ).

In dimension 3 it is the usual `u × v`, also written `u ∧ v`; in the plane,
`cross(u)` is `u` turned by `π/2`. `×` and `∧` take two vectors of dimension 3
only: in another dimension the product has `d − 1` factors, and a chain
`u₁ ∧ u₂ ∧ u₃` would be read as `(u₁ ∧ u₂) ∧ u₃`.

`‖cross(u₁, …, u_{d-1})‖²` is the [`gram_determinant`](@ref) of the factors.

# Examples
```jldoctest
julia> cross(Tens([1, 0, 0]), Tens([0, 1, 0])) == Tens([0, 0, 1])
true

julia> cross(Tens([1, 0])) == Tens([0, 1])
true
```
"""
function LinearAlgebra.cross(u::AbstractTens{1, dim}, vs::Vararg{AbstractTens{1, dim}, N}) where {dim, N}
    N == dim - 2 ||
        throw(ArgumentError("cross: $(dim - 1) vectors of dimension $dim are needed, got $(N + 1)"))
    ℬ = _common_basis(u, vs...)
    V = _volume_form(ℬ)
    c = _cofactors(_columns((u, vs...), ℬ))
    # The factor inside: no static vector times a `Num`.
    return Tens(_vector(ntuple(i -> V * c[i], Val(dim))), ℬ, (:cov,))
end

# The storage of a vector of TensND: a `Vec` of Tensors.jl up to dimension 3, a
# `Vector` beyond, where Tensors.jl has no type.
_vector(c::NTuple{N}) where {N} = _vector(c, Val(N ≤ 3))
_vector(c::Tuple, ::Val{true}) = Vec(c)
_vector(c::Tuple, ::Val{false}) = collect(c)

# `∧` is not a function of TensND's own: SymPyCore already defines it, and
# SymPyPythonCall exports it, so that a second binding would make the name
# ambiguous in every session that loads both.
"""
    u ∧ v

The cross product of two vectors of dimension 3, `cross(u, v)`, in the notation
of the French texts. It is a method of the `∧` of SymPyCore (the logical "and"
of two symbols), so that `using TensND, SymPyPythonCall` exports one function;
a package that gives `∧` another meaning, the exterior product of a geometric
algebra for instance, requires qualifying one of them.
"""
SymPyCore.:∧(u::AbstractTens{1, 3}, v::AbstractTens{1, 3}) = cross(u, v)

"""
    mixed_product(u₁::AbstractTens{1,d}, …, u_d::AbstractTens{1,d}) -> Number

Mixed product `[u₁, …, u_d] = ε(u₁, …, u_d)`, the signed volume of the
parallelotope of the `d` vectors: `V det[u₁ ⋯ u_d]`, the determinant of their
contravariant components times the signed volume `V` of their basis. In
dimension 3, `[u, v, w] = (u × v) ⋅ w`.

# Examples
```jldoctest
julia> mixed_product(Tens([1, 0, 0]), Tens([0, 1, 0]), Tens([0, 0, 2]))
2
```
"""
function mixed_product(u::AbstractTens{1, dim}, vs::Vararg{AbstractTens{1, dim}, N}) where {dim, N}
    N == dim - 1 ||
        throw(ArgumentError("mixed_product: $dim vectors of dimension $dim are needed, got $(N + 1)"))
    ℬ = _common_basis(u, vs...)
    return _volume_form(ℬ) * _det(_columns((u, vs...), ℬ))
end

"""
    gram_matrix(u₁::AbstractTens{1,d}, …, u_k::AbstractTens{1,d}) -> SMatrix{k,k}

Gram matrix `Gᵢⱼ = uᵢ ⋅ uⱼ` of `k` vectors, the scalar products taken with the
metric of their bases. Its determinant, [`gram_determinant`](@ref), is the
square of the `k`-dimensional volume of the parallelotope they span: zero when they are linearly dependent,
`‖u₁‖² ‖u₂‖² − (u₁ ⋅ u₂)²` for two, `[u₁, …, u_d]²` for `k = d`, and
`‖cross(u₁, …, u_{d-1})‖²` for `k = d − 1`.

# Examples
```jldoctest
julia> gram_determinant(Tens([1, 1, 0]), Tens([0, 1, 1]))
3
```
"""
function gram_matrix(u::AbstractTens{1, dim}, vs::Vararg{AbstractTens{1, dim}, N}) where {dim, N}
    us = (u, vs...)
    return SMatrix{N + 1, N + 1}(ntuple(k -> us[(k - 1) % (N + 1) + 1] ⋅ us[(k - 1) ÷ (N + 1) + 1], Val((N + 1)^2)))
end

"""
    gram_determinant(u₁::AbstractTens{1,d}, …, u_k::AbstractTens{1,d}) -> Number

Determinant of the [`gram_matrix`](@ref) of the `k` vectors, the square of the
`k`-dimensional volume they span, taken without pivoting for exact numbers and
symbols.
"""
gram_determinant(u::AbstractTens{1}, vs::AbstractTens{1}...) = _det(gram_matrix(u, vs...))

# `ε̄ₚᵢₖ dᵢₖ` for the two dimensions where it is a vector or a number: in 3-D
# `(d₂₃ − d₃₂, d₃₁ − d₁₃, d₁₂ − d₂₁)`, in the plane `d₁₂ − d₂₁`. Only the
# antisymmetric combinations of `d(i, k)` are read, so a caller passing a lazy
# `d` (the curl) computes six derivatives instead of nine.
_epsilon_contraction(d, ::Val{3}) = Vec{3}((d(2, 3) - d(3, 2), d(3, 1) - d(1, 3), d(1, 2) - d(2, 1)))
_epsilon_contraction(d, ::Val{2}) = d(1, 2) - d(2, 1)

using SymPyCore: ∧
export cross, ×, ∧, mixed_product, gram_matrix, gram_determinant
