# ──────────────────────────────────────────────────────────────────────────────
# Shared operations for structured tensor types (TensISO, TensTI{4}, TensTI,
# TensOrtho, TensCubic).  Each type must implement:
#   • coefficients(t)        → NTuple of scalar coefficients
#   • _rebuild(t, data) → new tensor of the same kind with updated data
# ──────────────────────────────────────────────────────────────────────────────

# ── Symbolic helpers (generic T) ─────────────────────────────────────────────
# A single definition per operation, dispatched on the union of the
# structured types.

for OP in (:tsimplify, :tfactor, :tsubs, :tdiff, :ttrigsimp, :texpand_trig, :tlimit)
    @eval $OP(A::Union{TensISO, TensTI{4}, TensTI, TensOrtho, TensCubic}, args...; kwargs...) =
        _rebuild(A, $OP(coefficients(A), args...; kwargs...))
end

# ── Explicit Num dispatch ────────────────────────────────────────────────────
# Resolves method ambiguity with the AbstractArray{Num} methods defined in
# array_utils.jl for Symbolics.jl support.  The element-type parameter (Num)
# sits at a different position in each type, so we enumerate them explicitly.

for OP in (:tsimplify, :tsubs, :tdiff)
    @eval $OP(A::TensISO{order, dim, Num}, args...; kwargs...) where {order, dim} =
        _rebuild(A, $OP(coefficients(A), args...; kwargs...))
    @eval $OP(A::TensTI{4, Num, N}, args...; kwargs...) where {N} =
        _rebuild(A, $OP(coefficients(A), args...; kwargs...))
    @eval $OP(A::TensTI{order, Num, N}, args...; kwargs...) where {order, N} =
        _rebuild(A, $OP(coefficients(A), args...; kwargs...))
    @eval $OP(A::TensOrtho{order, dim, Num}, args...; kwargs...) where {order, dim} =
        _rebuild(A, $OP(coefficients(A), args...; kwargs...))
    @eval $OP(A::TensCubic{dim, Num}, args...; kwargs...) where {dim} =
        _rebuild(A, $OP(coefficients(A), args...; kwargs...))
end

# ── Scalar arithmetic ────────────────────────────────────────────────────────
# Negation, scalar multiplication, and scalar division are identical across all
# structured tensor types: apply the operation element-wise on coefficients, then
# _rebuild.  Type promotion is handled correctly by _rebuild (which uses
# eltype(new_data)), supporting generic Number types including ForwardDiff.Dual.

for ST in (TensISO, TensTI{4}, TensTI, TensOrtho, TensCubic)
    @eval @inline Base.:-(A::$ST) = _rebuild(A, .-(coefficients(A)))
    @eval @inline Base.:*(α::Number, A::$ST) = _rebuild(A, α .* coefficients(A))
    @eval @inline Base.:*(A::$ST, α::Number) = _rebuild(A, coefficients(A) .* α)
    @eval @inline Base.:/(A::$ST, α::Number) = _rebuild(A, coefficients(A) ./ α)
end

# `Symbolics.Num <: Real`, and Symbolics divides any real array by a `Num`
# (`/(::AbstractArray{<:Real}, ::Num)`). A structured tensor with real entries
# divided by a `Num` matches that method and the one above equally well, so the
# call was refused as ambiguous; the structured division is restated on the
# intersection of the two signatures, which keeps the result structured.
for ST in (TensISO, TensTI{4}, TensTI, TensOrtho, TensCubic)
    @eval @inline Base.:/(A::$(typeintersect(ST, AbstractArray{<:Real})), α::Symbolics.Num) =
        _rebuild(A, coefficients(A) ./ α)
end

# ── Tensors.jl form of a fourth-order structured tensor ──────────────────────
# Minor-symmetric by construction, so the `SymmetricTensor` is built from its 36
# independent components in closed form (`getindex`), instead of all 81 into an
# array whose symmetry `_store_symmetric` then checks: the same storage,
# `express`, `⊡` and every path through `_static_tensor` without the detour.
@inline _static_tensor(t::TensTI{4}) = SymmetricTensor{4, 3, eltype(t)}((i, j, k, l) -> @inbounds t[i, j, k, l])
@inline _static_tensor(t::Union{TensOrtho{4, dim}, TensCubic{dim}}) where {dim} =
    SymmetricTensor{4, dim, eltype(t)}((i, j, k, l) -> @inbounds t[i, j, k, l])

# An isotropic tensor of order 2 or 4 is symmetric by construction too: built at
# the static dimension of its type, where the array route read the dimension at
# run time and left `express` uninferred.
@inline _static_tensor(t::TensISO{order, dim}) where {order, dim} =
    order in (2, 4) && dim in (2, 3) ?
    SymmetricTensor{order, dim, eltype(t)}((ij...) -> @inbounds t[ij...]) :
    _static_tensor(components(t), Val(dim), Val(order))

# ── Real and imaginary parts ──────────────────────────────────────────────────

"""
    real(t::AbstractTens)
    imag(t::AbstractTens)

The real or imaginary part of the tensor `t`, in its class: a `TensISO`,
`TensTI`, `TensOrtho` or `TensCubic` stays one (its coefficients are linear in
the tensor, its axis or frame a real geometry), a tensor in a real basis stays in
that basis. In a complex basis the real part of the components is not the
components of the real part, so such a tensor comes back in the canonical basis.
"""
Base.real(t::AbstractTens) = _part(real, t)
Base.imag(t::AbstractTens) = _part(imag, t)
"""
    conj(t::AbstractTens)

The complex conjugate of the tensor `t`, in its class, as `real` and
`imag` are.
"""
Base.conj(t::AbstractTens) = _part(conj, t)

_part(f, t::Union{TensISO, TensOrtho, TensCubic}) = _rebuild(t, map(f, coefficients(t)))
function _part(f, t::TensTI{order, T, N}) where {order, T, N}
    d = map(f, coefficients(t))
    return TensTI{order, eltype(d), N}(d, map(x -> convert(eltype(d), real(x)), axis(t)))
end
_part(f, t::AbstractTens) = _part(f, t, basis(t))
_part(f, t::AbstractTens, ℬ::Union{CanonicalBasis, AbstractBasis{<:Any, <:Real}}) =
    Tens(f.(Array(components(t))), ℬ, variance(t))
_part(f, t::AbstractTens{order, dim}, ::AbstractBasis) where {order, dim} =
    Tens(f.(Array(canonical_components(t))), CanonicalBasis{dim, real(eltype(t))}())

# ── Coefficients: rebuild, norms of the coefficient basis, flat vectors ──────

"""
    rebuild(t, data)

The tensor of the class of `t` — same order, same axis or frame — whose
coefficients ([`coefficients`](@ref), in the same order) are `data`, a tuple or a
vector. The coefficients are promoted to a common type; a transversely isotropic
tensor also promotes its axis, which shares their type. A `TensTI` given six or
eight coefficients becomes the six- or eight-parameter form.

```jldoctest
julia> rebuild(TensISO{3}(3.0, 2.0), (1.0, 4.0)) == TensISO{3}(1.0, 4.0)
true
```
"""
rebuild(t::Union{TensISO, TensOrtho, TensCubic}, data) = _rebuild(t, _common_tuple(t, data))
function rebuild(t::TensTI{order}, data) where {order}
    d = _common_tuple(t, data)
    # The axis is a real geometry stored in the type of the coefficients: a
    # complex prototype rebuilt from real coefficients is real, as `real` gives.
    T = promote_type(eltype(d), real(eltype(t)))
    return TensTI{order, T, length(d)}(map(x -> convert(T, x), d), map(x -> convert(T, real(x)), axis(t)))
end

function _common_tuple(data)
    d = Tuple(data)
    T = mapreduce(typeof, promote_type, d)
    return map(x -> convert(T, x), d)
end

# A vector of one concrete element type (the state of an ODE or of a solver) is
# already of a common type: read as a tuple of static length, where `Tuple(data)`
# has a length the compiler ignores.
_common_tuple(t, data) = _common_tuple(data)
# Classes with a fixed number of coefficients: the result is inferred.
function _common_tuple(t::Union{TensISO, TensCubic}, data::AbstractVector{T}) where {T}
    isconcretetype(T) || return _common_tuple(data)
    return _static_tuple(coefficients(t), data)
end
# Classes with several forms (five, six or eight coefficients about an axis,
# nine or twelve in a frame): static when the vector has the form of `t`.
function _common_tuple(t::Union{TensTI, TensOrtho}, data::AbstractVector{T}) where {T}
    (isconcretetype(T) && length(data) == length(coefficients(t))) || return _common_tuple(data)
    return _static_tuple(coefficients(t), data)
end
function _static_tuple(::NTuple{N, Any}, data::AbstractVector) where {N}
    length(data) == N || throw(DimensionMismatch("$N coefficients expected, got $(length(data))"))
    return ntuple(i -> data[begin + i - 1], Val(N))
end

"""
    param_norms(t) → NTuple

The Frobenius norms of the tensors the coefficients of `t` multiply,
`‖rebuild(t, eᵢ)‖`: `(1, √5)` for the isotropic `(𝕁, 𝕂)` in 3-D, the norms of
the Walpole, orthotropic or cubic basis tensors for the other classes. These
bases are orthogonal, so `norm(t) == norm(param_norms(t) .* coefficients(t))`: the
weights that make the Euclidean norm of the coefficients the norm of the tensor.
For a generic tensor, whose [`to_vector`](@ref) coordinates are orthonormal
Kelvin-Mandel components, they are all one.
"""
function param_norms(t::Union{TensISO, TensTI, TensOrtho, TensCubic})
    d = coefficients(t)
    N = length(d)
    o, z = one(eltype(d)), zero(eltype(d))
    return ntuple(i -> norm(rebuild(t, ntuple(j -> j == i ? o : z, N))), N)
end
# The coordinates of `to_vector` of a generic tensor are Kelvin-Mandel components,
# orthonormal: every weight is one.
param_norms(t::AbstractTens) = ones(primal_type(real(eltype(t))), length(to_vector(t)))

"""
    to_vector(t) → Vector
    from_vector(prototype, v)

A tensor as a flat vector of real coordinates, and back: its coefficients
([`coefficients`](@ref)) for a `TensISO`, `TensTI`, `TensOrtho` or `TensCubic`, the
Kelvin-Mandel components in the canonical basis otherwise (6 or 9 at order 2, 36
or 81 at order 4). `from_vector` rebuilds a tensor of the class of `prototype`,
with its axis or frame; a generic tensor comes back in the canonical basis. Both
are linear, for an ODE state, a nonlinear solver or a sequence accelerator.
"""
to_vector(t::Union{TensISO, TensTI, TensOrtho, TensCubic}) = collect(coefficients(t))
to_vector(t::AbstractTens{order, dim}) where {order, dim} = vec(collect(mandel(t, CanonicalBasis{dim, eltype(t)}())))

"""
    from_vector(prototype, v)

The tensor whose flat vector ([`to_vector`](@ref)) is `v`: of the class of
`prototype`, with its axis or frame, or in the canonical basis for a generic one.
"""
from_vector(prototype::Union{TensISO, TensTI, TensOrtho, TensCubic}, v) = rebuild(prototype, v)
from_vector(::AbstractTens{2}, v) = from_mandel(collect(v))
from_vector(::AbstractTens{4}, v) = (n = isqrt(length(v)); from_mandel(reshape(collect(v), n, n)))

export rebuild, param_norms, to_vector, from_vector

# A structured tensor is written with its canonical components already (its
# axis or frame is carried apart): rewriting it in the canonical basis is the
# identity, and keeps its class.
canonical(t::Union{TensISO, TensTI, TensOrtho, TensCubic}) = t

# A generic tensor is generic already: `generic_tens` writes it in the canonical
# basis, its own components rotated if need be (they are not canonical in
# another basis). The structured classes keep `generic_tens(t::AbstractTens)`,
# their components being canonical.
generic_tens(t::TensArray) = canonical(t)

export generic_tens
