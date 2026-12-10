# ── Tensor algebra: arithmetic, products and contractions ────────────────────

for OP in (:+, :-)
    @eval @inline function Base.$OP(
            t1::AbstractTens{order, dim},
            t2::AbstractTens{order, dim},
        ) where {order, dim}
        nt1, nt2 = same_basis_same_var(t1, t2)
        return Tens($OP(components(nt1), components(nt2)), basis(nt1), variance(nt1))
    end
    @eval @inline function Base.$OP(
            t1::AllTensOrthogonal{order, dim, T},
            t2::UniformScaling{T},
        ) where {order, dim, T <: Sym}
        nt1 = TensOrthonormal(t1)
        return Tens($OP(components(nt1), t2), basis(nt1), variance(nt1))
    end
    @eval @inline function Base.$OP(
            t1::UniformScaling{T},
            t2::AllTensOrthogonal{order, dim, T},
        ) where {order, dim, T <: Sym}
        nt2 = TensOrthonormal(t2)
        return Tens($OP(t1, components(nt2)), basis(nt2), variance(nt2))
    end
end

# `-` rather than `.-`: on a Tensors.jl array the broadcast returns a plain
# `Array`, whose symmetries the constructor would check back over every
# component; the negation keeps the storage, as `*` and `/` below do.
@inline Base.:-(t::AbstractTens) = Tens(-components(t), basis(t), variance(t))
@inline Base.:*(α::Number, t::AbstractTens) = Tens(α * components(t), basis(t), variance(t))
@inline Base.:*(t::AbstractTens, α::Number) = Tens(α * components(t), basis(t), variance(t))
@inline Base.:/(t::AbstractTens, α::Number) = Tens(components(t) / α, basis(t), variance(t))
# The same tie with Symbolics as for the structured tensors
# (`structured_tens_ops.jl`); the components are divided elementwise, since a
# real array divided by a `Num` would otherwise go to Symbolics' own method.
@inline Base.:/(t::AbstractTens{order, dim, <:Real}, α::Symbolics.Num) where {order, dim} =
    Tens(components(t) ./ α, basis(t), variance(t))

@inline Base.inv(t::AbstractTens{2}) =
    Tens(inv(components(t)), basis(t), (invvar(variance(t, 2)), invvar(variance(t, 1))))
@inline Base.inv(t::AbstractTens{4}) = Tens(
    _inv_array(components(t)),
    basis(t),
    (
        invvar(variance(t, 3)),
        invvar(variance(t, 4)),
        invvar(variance(t, 1)),
        invvar(variance(t, 2)),
    ),
)

# The components of the inverse of a 4th-order tensor: the matrix inverse of its
# Mandel (minor symmetries) or Voigt (none) form, as Tensors.jl takes it.
#
# A tensor left in full storage by an operation although its components have
# the minor symmetries (to the tolerance of `_store_symmetric`, which decides
# the storage when a tensor is built) is singular as a 9×9 matrix: its three
# minor-antisymmetric directions are null. `inv(𝕀 + ℙ : δℂ)` then failed, or
# returned the inverse of round-off, depending on the basis the operands were
# written in. Such a tensor is inverted on the symmetric tensors, as it would
# be had it been stored symmetric.
_inv_array(A) = inv(A)
# A plain array, in dimension 4 and above: the inverse of its Kelvin-Mandel
# matrix, of the symmetric form or of the form without symmetry as its
# components have the minor symmetries or not.
_inv_array(A::Array{T, 4}) where {T} = _from_mandel_array(inv(_mandel_array(A)); dim = size(A, 1))
_inv_array(A::SymmetricTensor{4, dim, <:ForwardDiff.Dual}) where {dim} =
    frommandel(SymmetricTensor{4, dim}, _inv_matrix(tomandel(SMatrix, A)))
# Components that do not compare (`Symbolics.Num`, `SymPy.Sym`): Tensors.jl
# factorizes with pivoting, which compares them. The inverse of the Mandel (or
# Voigt) matrix is taken instead, by the elimination without pivot the symbolic
# packages give a matrix of their numbers. Decided on the type: the numerical
# path is that of `inv`.
_inv_array(A::SymmetricTensor{4, dim, T}) where {dim, T} = _inv_symmetric(Val(is_hard_numeric(T)), A)
_inv_symmetric(::Val{true}, A) = inv(A)
_inv_symmetric(::Val{false}, A::SymmetricTensor{4, dim}) where {dim} =
    frommandel(SymmetricTensor{4, dim}, inv(Matrix(tomandel(A))))
_inv_array(A::Tensor{4, dim}) where {dim} =
    _store_symmetric(A) ? Tensor{4, dim}(_inv_array(Tensors.symmetric(A))) : _inv_full(A)

_inv_full(A::Tensor{4, dim, T}) where {dim, T} = _inv_full(Val(is_hard_numeric(T)), A)
_inv_full(::Val{true}, A) = inv(A)
_inv_full(::Val{false}, A::Tensor{4, dim}) where {dim} = fromvoigt(Tensor{4, dim}, inv(Matrix(tovoigt(A))))
_inv_full(A::Tensor{4, dim, <:ForwardDiff.Dual}) where {dim} =
    fromvoigt(Tensor{4, dim}, _inv_matrix(tovoigt(SMatrix, A)))

# The inverse of a matrix of duals by the implicit-function theorem,
# d(M⁻¹) = -M⁻¹ dM M⁻¹: one inverse of the values, then two products per
# partial, recursively for nested duals. Factorizing the duals themselves would
# unroll StaticArrays' LU over the dual type, a much larger function, which
# LLVM 23 (Julia 1.14) miscompiles on AVX-512 targets (a crash in its register
# coalescer).
_inv_matrix(M::StaticMatrix) = inv(M)
function _inv_matrix(M::StaticMatrix{N, N, ForwardDiff.Dual{Tg, V, P}}) where {N, Tg, V, P}
    Mi = _inv_matrix(ForwardDiff.value.(M))
    dMi = ntuple(k -> -(Mi * ForwardDiff.partials.(M, k) * Mi), Val(P))
    return map((v, d...) -> ForwardDiff.Dual{Tg}(v, d...), Mi, dMi...)
end

"""
    otimes(t1::AbstractTens{order1,dim}, t2::AbstractTens{order2,dim})

Define a tensor product between two tensors

`(aⁱeᵢ) ⊗ (bʲeⱼ) = aⁱbʲ eᵢ⊗eⱼ`
"""
function Tensors.otimes(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    if isequal(t1, t2)
        return otimes(t1)
    else
        nt1, nt2 = same_basis(t1, t2)
        data = otimes(components(nt1), components(nt2))
        var = (variance(nt1)..., variance(nt2)...)
        return Tens(data, basis(nt1), var)
    end
end

function Tensors.otimes(
        t1::TensOrthonormal{order1, dim},
        t2::TensOrthonormal{order2, dim},
    ) where {order1, order2, dim}
    if isequal(t1, t2)
        return otimes(t1)
    else
        nt1, nt2 = same_basis(t1, t2)
        data = otimes(components(nt1), components(nt2))
        return Tens(data, basis(nt1))
    end
end

# The product of a tensor with itself. Tensors.jl stores `v ⊗ v` and `S ⊗ S`
# (`S` symmetric) with their symmetries; any other array, a non-symmetric
# order-2 tensor or a vector beyond dimension 3, goes the general way.
_self_otimes(a::Vec) = otimes(a)
_self_otimes(a::SymmetricTensor{2}) = otimes(a)
_self_otimes(a::AbstractArray) = otimes(a, a)

Tensors.otimes(v::AbstractTens{1, dim}) where {dim} =
    Tens(_self_otimes(components(v)), basis(v), (variance(v)..., variance(v)...))

Tensors.otimes(v::TensOrthonormal{1, dim}) where {dim} =
    Tens(_self_otimes(components(v)), basis(v))

@inline function Tensors.otimes(S::SymmetricTensor{2, dim}) where {dim}
    return SymmetricTensor{4, dim}(
        @inline function (i, j, k, l)
            return @inbounds S[i, j] * S[k, l]
        end
    )
end

Tensors.otimes(t::AbstractTens{2, dim}) where {dim} =
    Tens(_self_otimes(components(t)), basis(t), (variance(t)..., variance(t)...))

Tensors.otimes(t::TensOrthonormal{2, dim}) where {dim} =
    Tens(_self_otimes(components(t)), basis(t))


scontract(t1::AbstractArray, t2::AbstractArray) = _contract_trailing(t1, t2, Val(1))

scontract(t1::AbstractArray{T1, 1}, t2::AbstractArray{T2, 1}) where {T1, T2} =
    _full_contraction(t1, t2)

for TT1 in (Vec, SecondOrderTensor), TT2 in (Vec, SecondOrderTensor)
    @eval scontract(S1::$TT1, S2::$TT2) = dot(S1, S2)
end

# A vector with a fourth-order tensor, and the third-order result with a vector:
# the two steps of `y ⋅ ℂ ⋅ y`, the acoustic tensor, on static arrays. The
# general method reshapes into heap matrices for one BLAS product per step,
# twenty times slower at these sizes. The sums run in index order with
# `muladd`, so that the last bit may differ from the BLAS product's.
function scontract(a::Vec{dim, T1}, C::FourthOrderTensor{dim, T2}) where {dim, T1, T2}
    T = promote_type(T1, T2)
    # Components read once into a full tensor: indexing the symmetric storage
    # computes the position of every component, ten times slower.
    Cf = Tensor{4, dim}(C)
    return SArray{Tuple{dim, dim, dim}}(
        ntuple(Val(dim^3)) do n
            j, k, l = Tuple(CartesianIndices((dim, dim, dim))[n])
            s = zero(T)
            @inbounds for i in 1:dim
                s = muladd(a[i], Cf[i, j, k, l], s)
            end
            s
        end
    )
end
function scontract(t::SArray{Tuple{dim, dim, dim}, T1}, b::Vec{dim, T2}) where {dim, T1, T2}
    T = promote_type(T1, T2)
    return Tensor{2, dim}(
        @inline function (j, k)
            s = zero(T)
            @inbounds for l in 1:dim
                s = muladd(t[j, k, l], b[l], s)
            end
            return s
        end
    )
end

"""
    dot(t1::AbstractTens{order1,dim}, t2::AbstractTens{order2,dim})

Define a contracted product between two tensors

`a ⋅ b = aⁱbⱼ`
"""
function LinearAlgebra.dot(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    var = (invvar(variance(nt1)[end]), variance(nt2)[(begin + 1):end]...)
    nt2 = express(nt2, basis(nt2), var)
    data = scontract(components(nt1), components(nt2))
    var = (variance(nt1)[begin:(end - 1)]..., variance(nt2)[(begin + 1):end]...)
    return Tens(data, basis(nt1), var)
end

function LinearAlgebra.dot(
        t1::TensOrthonormal{order1, dim},
        t2::TensOrthonormal{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = scontract(components(nt1), components(nt2))
    return Tens(data, basis(nt1))
end

function LinearAlgebra.dot(t1::AbstractTens{1, dim}, t2::AbstractTens{1, dim}) where {dim}
    nt1, nt2 = same_basis(t1, t2)
    var = (invvar(variance(nt1)[end]), variance(nt2)[(begin + 1):end]...)
    nt2 = express(nt2, basis(nt2), var)
    return scontract(components(nt1), components(nt2))
end

function LinearAlgebra.dot(
        t1::TensOrthonormal{1, dim},
        t2::TensOrthonormal{1, dim},
    ) where {dim}
    nt1, nt2 = same_basis(t1, t2)
    return scontract(components(nt1), components(nt2))
end

LinearAlgebra.dot(v::TensOrthonormal{1, dim}) where {dim} = dot(components(v))

LinearAlgebra.dot(t::TensOrthonormal{2, dim}) where {dim} = dot(components(t))

"""
    norm(t::AbstractTens)

Euclidean (Frobenius) norm of a tensor of any order: the square root of its
**full** self-contraction, `√(uᵢuⁱ)` at order 1, `√(tᵢⱼtⁱʲ)` at order 2,
`√(tᵢⱼₖtⁱʲᵏ)` at order 3, `√(tᵢⱼₖₗtⁱʲᵏˡ)` at order 4 — a scalar in every case,
and independent of the basis and of the variances in which the tensor is
expressed.

At order 2 this is the double contraction `⊡`, not the single contraction
`⋅`: `t ⋅ t` is again a second-order tensor, so `√(dot(t, t))` would return a
matrix rather than a number (and would then break `isapprox`, which needs a
scalar distance).

# Examples
```jldoctest
julia> norm(Tens(reshape(collect(1.0:8.0), 2, 2, 2))) ≈ sqrt(sum(abs2, 1:8))
true
```
"""
LinearAlgebra.norm(t::AbstractTens) = √(sqnorm(t))

"""
    sqnorm(t::AbstractTens)

The square of `norm(t)`, the self-contraction `uᵢuⁱ`, `tᵢⱼtⁱʲ`, `tᵢⱼₖtⁱʲᵏ` or
`tᵢⱼₖₗtⁱʲᵏˡ`, computed without the square root: smooth at zero, where the
derivative of `norm` is not, and exact for symbolic components. On complex
components it is Hermitian, `t̄ ⋅ t`: the contractions do not conjugate (they
are contractions), so the self-contraction of a complex tensor is not its squared
norm. Real element types, duals and symbols included, keep the plain
self-contraction, with no `abs` in a symbolic result.

Orders 1, 2 and 4 contract the tensor with itself; any other order is the sum of
the squares of its canonical components, which is the same scalar since the
canonical basis is orthonormal.

# Examples
```jldoctest
julia> sqnorm(Tens(reshape(collect(1.0:8.0), 2, 2, 2))) == sum(abs2, 1:8)
true
```
"""
sqnorm(u::AbstractTens{1}) = dot(u, u)
sqnorm(t::AbstractTens{2}) = dcontract(t, t)
sqnorm(t::AbstractTens{4}) = qcontract(t, t)
sqnorm(u::AbstractTens{1, dim, <:Complex}) where {dim} = real(inner(u, u))
sqnorm(t::AbstractTens{2, dim, <:Complex}) where {dim} = real(inner(t, t))
sqnorm(t::AbstractTens{4, dim, <:Complex}) where {dim} = real(inner(t, t))
sqnorm(t::AbstractTens) = sum(_square, canonical_components(t))

# One term of the self-contraction in an orthonormal basis: the square, or the
# squared modulus on complex components (Hermitian form).
_square(x) = x^2
_square(z::Complex) = abs2(z)

export sqnorm

"""
    inner(t1::AbstractTens{order}, t2::AbstractTens{order})

The Hermitian inner product of two tensors of the same order: the full contraction
of the conjugate of `t1` with `t2`, `ūᵢvⁱ` at order 1, `t̄₁ᵢⱼt₂ⁱʲ` at order 2,
`t̄₁ᵢⱼₖₗt₂ⁱʲᵏˡ` at order 4, and the sum of the products of the canonical components
at any other order (the canonical basis being orthonormal, the same scalar). It is
antilinear in `t1`, linear in `t2`, `inner(t2, t1) == conj(inner(t1, t2))`, and
`inner(t, t)` is the real, nonnegative `sqnorm(t)`.

The contractions `⋅`, `⊡` and `⊙` stay bilinear on complex components: they are
the contractions of the complexified Euclidean space, those of complex moduli and
complex wave vectors. `inner` is the one Hermitian form, the conjugation written
in its name. On real components, duals and real symbols included, it is the plain
full contraction, with no conjugation.

# Examples
```jldoctest
julia> u = Tens(ComplexF64[1, im, 0]);

julia> (u ⋅ u, inner(u, u))
(0.0 + 0.0im, 2.0 + 0.0im)
```
"""
inner(t1::AbstractTens{order, dim}, t2::AbstractTens{order, dim}) where {order, dim} =
    _full_contraction(_conj_unless_real(t1), t2)

# A real tensor is its own conjugate: no copy on the real paths.
_conj_unless_real(t::AbstractTens{<:Any, <:Any, <:Real}) = t
_conj_unless_real(t::AbstractTens) = conj(t)

_full_contraction(u::AbstractTens{1}, v::AbstractTens{1}) = dot(u, v)
_full_contraction(a::AbstractTens{2}, b::AbstractTens{2}) = dcontract(a, b)
_full_contraction(a::AbstractTens{4}, b::AbstractTens{4}) = qcontract(a, b)
_full_contraction(a::AbstractTens, b::AbstractTens) =
    sum(splat(*), zip(canonical_components(a), canonical_components(b)))

export inner

"""
    isapprox(t1::AbstractTens, t2::AbstractTens; kwargs...)

Approximate equality of two tensors as mathematical objects: two tensors written
in different bases, or stored in different concrete types (a `TensISO`, a `TensTI`
and a plain `Tens` may denote the same tensor), compare equal whenever they are
the same tensor — which the generic `AbstractArray` fallback cannot guarantee,
since it subtracts the stored components.

The comparison is made exactly as `==` makes it, in one basis with one set of
variances (`same_basis_same_var`): two tensors already written in the same basis
with the same variances, orthonormal or not, are compared by their arrays with no
change at all; otherwise the second is written in the basis `choose_best_basis`
picks, never in the canonical basis by default (in a moving frame, a curvilinear
one above all, its components are the costly ones).

`kwargs` are forwarded to the array `isapprox` (`atol`, `rtol`, `nans`): the
tolerance applies to the components in that common basis.
"""
function Base.isapprox(
        t1::AbstractTens{order, dim}, t2::AbstractTens{order, dim}; kwargs...
    ) where {order, dim}
    a, b = same_basis_same_var(t1, t2)
    return isapprox(components(a), components(b); kwargs...)
end

"""
    contract(t::AbstractTens{order,dim}, i::Integer, j::Integer)

Contraction of the slots `i` and `j` of `t`: the tensor of order `order - 2`
obtained by summing one index against the other, an upper index against a lower
one. Slot `j` is first written at the level opposite to that of slot `i`
(`express` in the basis of `t`), then the array is summed over the two indices,
so that the result does not depend on the basis nor on the variances `t` is
stored with. The other slots keep their order and their variances. For an
order-2 tensor the result is the scalar `tr(t)`. See
[Contraction](@ref th-contraction).

```jldoctest
julia> ℬ = Basis([1.0 0.5 0.0; 0.0 1.0 0.0; 0.0 0.0 2.0]);

julia> u, v = Tens([1.0, 2.0, 3.0]), Tens([0.0, 1.0, -1.0]);

julia> contract(express(u ⊗ v, ℬ, (:cov, :cov)), 1, 2) ≈ u ⋅ v
true
```
"""
function contract(t::AbstractTens{order, dim}, i::Integer, j::Integer) where {order, dim}
    var = ntuple(k -> k == j ? invvar(variance(t, i)) : variance(t, k), order)
    nt = express(t, basis(t), var)
    data = contract(components(nt), i, j)
    m = min(i, j)
    M = max(i, j)
    # `variance(nt)` once, and the two contracted slots dropped by a predicate
    # rather than by splatting three ranges: the ranges are not compile-time
    # constants, so each `...` built a tuple of unknown length and the result
    # was type-unstable — `ntuple` with `Val(order - 2)` gives the compiler the
    # length it needs.
    v = variance(nt)
    var = ntuple(k -> v[k < m ? k : (k < M - 1 ? k + 1 : k + 2)], Val(order - 2))
    return Tens(data, basis(nt), var)
end

function contract(t::AbstractTens{2, dim}, i::Integer, j::Integer) where {dim}
    var = ntuple(k -> k == j ? invvar(variance(t, i)) : variance(t, k), 2)
    nt = express(t, basis(t), var)
    return contract(components(nt), i, j)
end

contract(t::TensOrthonormal{order, dim}, i::Integer, j::Integer) where {order, dim} =
    Tens(contract(components(t), i, j), basis(t))

contract(t::TensOrthonormal{2, dim}, i::Integer, j::Integer) where {dim} =
    contract(components(t), i, j)

LinearAlgebra.tr(t::AbstractTens{2}) = contract(t, 1, 2)

"""
    invariants(t::AbstractTens{2,dim})  → (I₁, …, I_dim)

Principal invariants of a second-order tensor in any dimension, the
coefficients of its characteristic polynomial

    det(λ 𝟏 − t) = λᵈ − I₁ λᵈ⁻¹ + I₂ λᵈ⁻² − … + (−1)ᵈ I_d,

independent of the basis and of the variances in which `t` is written: `I₁` is
the trace, `I_d` the determinant and `I_k` the sum of the principal minors of
size `k`. In dimension 3

    I₁ = tr t,   I₂ = ((tr t)² − tr(t ⋅ t)) / 2,   I₃ = det t,

and in dimension 2, `I₁ = tr t` and `I₂ = det t`. They are computed on the
canonical components: in dimensions 2 and 3 with a determinant that expands
without pivoting, beyond by the Faddeev–LeVerrier recurrence, which divides by
integers only; exact and symbolic numbers go through both (see
[`christoffel_invariants`](@ref) for the same coefficients of the acoustic
tensor of a stiffness).

# Examples
```jldoctest
julia> invariants(Tens([1.0 2.0; 3.0 4.0])) == (5.0, -2.0)
true
```
"""
invariants(t::AbstractTens{2, 2}) = _invariants2(canonical_components(t))
invariants(t::AbstractTens{2, 3}) = _invariants3(canonical_components(t))
invariants(t::AbstractTens{2, dim}) where {dim} =
    _invariants_recurrence(_dense(canonical_components(t)), Val(dim))

# Faddeev–LeVerrier: `M₁ = 𝟏`, `I₁ = tr A`, then `Mₖ = A ⋅ Mₖ₋₁ − Iₖ₋₁ 𝟏` up to
# a sign carried by `c`, and `Iₖ = ± tr(A ⋅ Mₖ) / k`. Each step reads the
# previous one: a recurrence, kept as a loop.
function _invariants_recurrence(A::AbstractMatrix, ::Val{dim}) where {dim}
    AM = A * one(A)
    c = -tr(AM)
    coefficients = [c]
    for k in 2:dim
        AM = A * (AM + c * I)
        c = -tr(AM) / k
        push!(coefficients, c)
    end
    return ntuple(k -> isodd(k) ? -coefficients[k] : coefficients[k], Val(dim))
end

_invariants2(A::AbstractMatrix) = (tr(A), _det(A))

# `tr(A ⋅ A)` written on the components: the storage of Tensors.jl has no `*`.
function _invariants3(A::AbstractMatrix)
    I₁ = tr(A)
    return (I₁, (I₁^2 - sum(A[i, j] * A[j, i] for i in axes(A, 1), j in axes(A, 2))) / 2, _det(A))
end

export invariants

"""
    dcontract(t1::AbstractTens{order1,dim}, t2::AbstractTens{order2,dim})

Define a double contracted product between two tensors

`𝛔 ⊡ 𝛆 = σⁱʲεᵢⱼ`
`𝛔 = ℂ ⊡ 𝛆`

# Examples
```jldoctest
julia> 𝛆 = Tens(SymmetricTensor{2,3}((i, j) -> symbols(string("ε", i, j), real = true))) ;

julia> k, μ = symbols("k μ", real =true) ;

julia> ℂ = 3k * tens_J4(3, Sym) + 2μ * tens_K4(3, Sym) ;

julia> 𝛔 = ℂ ⊡ 𝛆
TensND.TensCanonical{2, 3, Sym{PythonCall.Py}, SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}}
→ array: 3×3 SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}:
 2*ε11*μ + (3*k - 2*μ)*(ε11 + ε22 + ε33)/3  …                                    2⋅ε₃₁⋅μ
                                   2⋅ε₂₁⋅μ                                       2⋅ε₃₂⋅μ
                                   2⋅ε₃₁⋅μ     2*ε33*μ + (3*k - 2*μ)*(ε11 + ε22 + ε33)/3
→ basis: 3×3 TensND.Id2{3, Sym{PythonCall.Py}}:
 1  ⋅  ⋅
 ⋅  1  ⋅
 ⋅  ⋅  1
```
"""
function Tensors.dcontract(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    var = (invvar(variance(nt1)[end - 1]), invvar(variance(nt1)[end]), variance(nt2)[(begin + 2):end]...)
    nt2 = express(nt2, basis(nt2), var)
    data = Tensors.dcontract(components(nt1), components(nt2))
    var = (variance(nt1)[begin:(end - 2)]..., variance(nt2)[(begin + 2):end]...)
    return Tens(data, basis(nt1), var)
end

function Tensors.dcontract(
        t1::TensOrthonormal{order1, dim},
        t2::TensOrthonormal{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = Tensors.dcontract(components(nt1), components(nt2))
    return Tens(data, basis(nt1))
end

"""
    dotdot(v1::AbstractTens{order1,dim}, S::AbstractTens{orderS,dim}, v2::AbstractTens{order2,dim})

Define a bilinear operator `𝐯₁⋅𝕊⋅𝐯₂`

# Examples
```jldoctest
julia> n = Tens(Sym[0, 0, 1]) ;

julia> k, μ = symbols("k μ", real =true) ;

julia> ℂ = 3k * tens_J4(3, Sym) + 2μ * tens_K4(3, Sym) ;

julia> dotdot(n,ℂ,n) # Acoustic tensor
TensND.TensCanonical{2, 3, Sym{PythonCall.Py}, SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}}
→ array: 3×3 SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}:
 μ  0          0
 0  μ          0
 0  0  k + 4*μ/3
→ basis: 3×3 TensND.Id2{3, Sym{PythonCall.Py}}:
 1  ⋅  ⋅
 ⋅  1  ⋅
 ⋅  ⋅  1
```
"""
function Tensors.dotdot(
        v1::AbstractTens{order1, dim},
        S::AbstractTens{orderS, dim},
        v2::AbstractTens{order2, dim},
    ) where {order1, orderS, order2, dim}
    nS, nv1, nv2 = _same_basis3(S, v1, v2)
    var = (invvar(variance(nS)[begin]),)
    nv1 = express(nv1, basis(nv1), var)
    var = (invvar(variance(nS)[end]),)
    nv2 = express(nv2, basis(nv2), var)
    data = dotdot(components(nv1), components(nS), components(nv2))
    var = (variance(nS)[begin + 1], variance(nS)[end - 1])
    return Tens(data, basis(nS), var)
end

function Tensors.dotdot(
        v1::TensOrthonormal{order1, dim},
        S::TensOrthonormal{orderS, dim},
        v2::TensOrthonormal{order2, dim},
    ) where {order1, orderS, order2, dim}
    nS, nv1, nv2 = _same_basis3(S, v1, v2)
    data = dotdot(components(nv1), components(nS), components(nv2))
    return Tens(data, basis(nS))
end

# The three operands in one basis. Two calls to `same_basis(S, ⋅)` could each
# move `S` to another basis, leaving `v1` in the first and `S` in the second.
# `components` rather than `.data`: the data of a structured tensor is its
# coefficient tuple, not its components.
function _same_basis3(S::AbstractTens, v1::AbstractTens, v2::AbstractTens)
    nS, nv1 = same_basis(S, v1)
    nS, nv2 = same_basis(nS, v2)
    return nS, express(nv1, basis(nS)), nv2
end

"""
    qcontract(t1::AbstractTens{order1,dim}, t2::AbstractTens{order2,dim})

Define a quadruple contracted product between two tensors

`𝔸 ⊙ 𝔹 = AᵢⱼₖₗBⁱʲᵏˡ`

# Examples
```jldoctest
julia> 𝕀, 𝕁, 𝕂 = iso_projectors(3, Sym) ;

julia> 𝕀 ⊙ 𝕀
6

julia> 𝕁 ⊙ 𝕀
1

julia> 𝕂 ⊙ 𝕀
5

julia> 𝕂 ⊙ 𝕁
0
```
"""
function qcontract(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    var = (
        invvar(variance(nt1)[end - 3]),
        invvar(variance(nt1)[end - 2]),
        invvar(variance(nt1)[end - 1]),
        invvar(variance(nt1)[end]),
        variance(nt2)[(begin + 4):end]...,
    )
    nt2 = express(nt2, basis(nt2), var)
    data = qcontract(components(nt1), components(nt2))
    var = (variance(nt1)[begin:(end - 4)]..., variance(nt2)[(begin + 4):end]...)
    return Tens(data, basis(nt1), var)
end

function qcontract(
        t1::TensOrthonormal{order1, dim},
        t2::TensOrthonormal{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = qcontract(components(nt1), components(nt2))
    return Tens(data, basis(nt1))
end

function qcontract(t1::AbstractTens{4, dim}, t2::AbstractTens{4, dim}) where {dim}
    nt1, nt2 = same_basis(t1, t2)
    var = (
        invvar(variance(nt1)[end - 3]),
        invvar(variance(nt1)[end - 2]),
        invvar(variance(nt1)[end - 1]),
        invvar(variance(nt1)[end]),
        variance(nt2)[(begin + 4):end]...,
    )
    nt2 = express(nt2, basis(nt2), var)
    return qcontract(components(nt1), components(nt2))
end

function qcontract(t1::TensOrthonormal{4, dim}, t2::TensOrthonormal{4, dim}) where {dim}
    nt1, nt2 = same_basis(t1, t2)
    return qcontract(components(nt1), components(nt2))
end

"""
    otimesu(t1::AbstractTens{order1,dim}, t2::AbstractTens{order2,dim})

Define a special tensor product between two tensors of at least second order

`(𝐚 ⊠ 𝐛) ⊡ 𝐩 = 𝐚⋅𝐩⋅ᵗ𝐛 = aⁱᵏbʲˡpₖₗ eᵢ⊗eⱼ`
"""
function Tensors.otimesu(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = otimesu(components(nt1), components(nt2))
    return Tens(data, basis(nt1), _otimesu_variance(variance(nt1), variance(nt2)))
end

# Levels of the indices of the box products, in the order in which the array
# kernels of `array_utils.jl` place the indices of the operands: `otimesu` puts
# the last index of `t1` after the first of `t2`, `otimesl` after the first two.
_otimesu_variance(v1, v2) = (v1[begin:(end - 1)]..., v2[begin], v1[end], v2[(begin + 1):end]...)
_otimesl_variance(v1, v2) = (v1[begin:(end - 1)]..., v2[begin], v2[begin + 1], v1[end], v2[(begin + 2):end]...)

function Tensors.otimesu(
        t1::TensOrthonormal{order1, dim},
        t2::TensOrthonormal{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = otimesu(components(nt1), components(nt2))
    return Tens(data, basis(nt1))
end

function Tensors.otimesl(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = otimesl(components(nt1), components(nt2))
    return Tens(data, basis(nt1), _otimesl_variance(variance(nt1), variance(nt2)))
end

function Tensors.otimesl(
        t1::TensOrthonormal{order1, dim},
        t2::TensOrthonormal{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = otimesl(components(nt1), components(nt2))
    return Tens(data, basis(nt1))
end

"""
    otimesul(t1::AbstractTens{order1,dim}, t2::AbstractTens{order2,dim})

Define a special tensor product between two tensors of at least second order

`(𝐚 ⊠ˢ 𝐛) ⊡ 𝐩 = (𝐚 ⊠ 𝐛) ⊡ (𝐩 + ᵗ𝐩)/2  = 1/2(aⁱᵏbʲˡ+aⁱˡbʲᵏ) pₖₗ eᵢ⊗eⱼ`
"""
function otimesul(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    # The half-sum adds the arrays of `otimesu` and `otimesl`, which carry the
    # same levels once the second index of `t2` is at the level of the last of
    # `t1`: then both are those of `otimesu`.
    var = (variance(nt1)[end - 1], variance(nt1)[end], variance(nt2)[(begin + 2):end]...)
    nt2 = express(nt2, basis(nt2), var)
    data = otimesul(components(nt1), components(nt2))
    return Tens(data, basis(nt1), _otimesu_variance(variance(nt1), variance(nt2)))
end

function otimesul(
        t1::TensOrthonormal{order1, dim},
        t2::TensOrthonormal{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = otimesul(components(nt1), components(nt2))
    return Tens(data, basis(nt1))
end


"""
    sotimes(t1::AbstractTens{order1,dim}, t2::AbstractTens{order2,dim})

Define a symmetric tensor product between two tensors

`(aⁱeᵢ) ⊗ˢ (bʲeⱼ) = 1/2(aⁱbʲ + aʲbⁱ) eᵢ⊗eⱼ`
"""
function sotimes(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    var = (variance(nt1)[end], variance(nt2)[(begin + 1):end]...)
    nt2 = express(nt2, basis(nt2), var)
    data = sotimes(components(nt1), components(nt2))
    var = (variance(nt1)..., variance(nt2)...)
    return Tens(data, basis(nt1), var)
end

function sotimes(
        t1::AbstractTens{1, dim},
        t2::AbstractTens{1, dim},
    ) where {dim}
    if isequal(t1, t2)
        return otimes(t1)
    else
        nt1, nt2 = same_basis(t1, t2)
        var = (variance(nt1)[end], variance(nt2)[(begin + 1):end]...)
        nt2 = express(nt2, basis(nt2), var)
        data = sotimes(components(nt1), components(nt2))
        var = (variance(nt1)..., variance(nt2)...)
        return Tens(data, basis(nt1), var)
    end
end

function sotimes(
        t1::TensOrthonormal{order1, dim},
        t2::TensOrthonormal{order2, dim},
    ) where {order1, order2, dim}
    nt1, nt2 = same_basis(t1, t2)
    data = sotimes(components(nt1), components(nt2))
    return Tens(data, basis(nt1))
end

function sotimes(
        t1::TensOrthonormal{1, dim},
        t2::TensOrthonormal{1, dim},
    ) where {dim}
    if isequal(t1, t2)
        return otimes(t1)
    else
        nt1, nt2 = same_basis(t1, t2)
        data = sotimes(components(nt1), components(nt2))
        return Tens(data, basis(nt1))
    end
end

# The transposes act on the array of components, whatever holds it: a tensor of
# Tensors.jl up to dimension 3, a plain array beyond, where the same
# permutations of the indices are written out. At order 4 the transpose is the
# major one, `Tᵢⱼₖₗ ↦ Tₖₗᵢⱼ`: that of the linear map `ε ↦ T ⊡ ε` and of its
# Kelvin-Mandel matrix, on every type (Tensors.jl takes the minor one there).
const _Storage2 = Union{SecondOrderTensor, Array{<:Any, 2}}
const _Storage4 = Union{FourthOrderTensor, Array{<:Any, 4}}

_transpose_array(a::SecondOrderTensor) = transpose(a)
_transpose_array(a::Array{<:Any, 2}) = permutedims(a, (2, 1))
_transpose_array(a::FourthOrderTensor) = _majortranspose(a)
_transpose_array(a::Array{<:Any, 4}) = permutedims(a, (3, 4, 1, 2))
_minortranspose_array(a::FourthOrderTensor) = minortranspose(a)
_minortranspose_array(a::Array{<:Any, 4}) = permutedims(a, (2, 1, 4, 3))

Base.transpose(t::TensArray{order, dim, T, <:_Storage2}) where {order, dim, T} =
    Tens(_transpose_array(components(t)), basis(t), (variance(t)[2], variance(t)[1]))

Base.transpose(t::TensOrthonormal{order, dim, T, <:_Storage2}) where {order, dim, T} =
    Tens(_transpose_array(components(t)), basis(t))

Base.transpose(t::TensArray{order, dim, T, <:_Storage4}) where {order, dim, T} = Tens(
    _transpose_array(components(t)),
    basis(t),
    (variance(t)[3], variance(t)[4], variance(t)[1], variance(t)[2]),
)

Base.transpose(t::TensOrthonormal{order, dim, T, <:_Storage4}) where {order, dim, T} =
    Tens(_transpose_array(components(t)), basis(t))

# The adjoint stays a tensor, in the basis and the variances of its argument
# (`conj` of `structured_tens_ops.jl` keeps them): the fallback of
# `AbstractArray` returned a `LinearAlgebra` wrapper of the components in the
# tensor's own basis, so that `(t - t')/2` was a `Matrix`. The adjoint of a
# vector is left to Julia's row vector.
Base.adjoint(t::TensArray{order, dim, T, <:Union{_Storage2, _Storage4}}) where {order, dim, T} =
    transpose(conj(t))

"""
    majortranspose(t::AbstractTens{4})

The major transpose `Tᵢⱼₖₗ ↦ Tₖₗᵢⱼ` of a fourth-order tensor, in its basis:
the transpose of the linear map `ε ↦ t ⊡ ε`, hence `transpose(t)` itself.

!!! note "Difference with Tensors.jl"
    `transpose` of a fourth-order tensor of Tensors.jl is the *minor*
    transpose. On every tensor of TensND, full or structured, it is the major
    one; the minor transpose is [`minortranspose`](@ref).
"""
Tensors.majortranspose(t::AbstractTens{4}) = transpose(t)

"""
    minortranspose(t::AbstractTens{4})

The minor transpose `Tᵢⱼₖₗ ↦ Tⱼᵢₗₖ` of a fourth-order tensor, in its basis. A
tensor with the minor symmetries is its own minor transpose: the structured
classes (`TensISO`, `TensCubic`, `TensTI`, `TensOrtho`) and the lazy identity
and zero are returned as they are.
"""
Tensors.minortranspose(t::TensArray{order, dim, T, <:_Storage4}) where {order, dim, T} =
    Tens(
    _minortranspose_array(components(t)),
    basis(t),
    (variance(t)[2], variance(t)[1], variance(t)[4], variance(t)[3]),
)

Tensors.minortranspose(
    t::TensOrthonormal{order, dim, T, <:_Storage4},
) where {order, dim, T} = Tens(_minortranspose_array(components(t)), basis(t))

export majortranspose, minortranspose
