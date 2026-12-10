# ── Tensor types ──────────────────────────────────────────────────────────────
#
# `AbstractTens` and the general tensor types — `Tens` (any basis, with
# variances), `TensRotated`, `TensCanonical`, `TensOrthogonal` — with their
# accessors and the storage of components as Tensors.jl arrays. Displaying them
# is in `tens_display.jl`, their components in other bases in
# `tens_components.jl`, Kelvin-Mandel notation in `kelvin_mandel.jl`, and their
# algebra in `tens_algebra.jl`.

"""
    AbstractTens{order,dim,T}

Supertype of every tensor in `TensND`: a tensor of a given `order` and `dim`,
with element type `T`.

A tensor is **not** an array. It is an array of components *together with* the
basis those components refer to and the variance of each index, which is what
lets tensors expressed in different frames be combined, and what makes comparing
raw component arrays meaningless. See
[Bases and variance](@ref th-bases-variance).

The concrete subtypes fall in two families:

| Family | Types | Stores |
|:--|:--|:--|
| general | [`Tens`](@ref), `TensRotated`, `TensCanonical`, `TensOrthogonal` | a full component array |
| structured | [`TensISO`](@ref), [`TensTI`](@ref), [`TensOrtho`](@ref) | a few scalars plus an orientation |

The type follows the basis: only the non-orthonormal cases carry a variance
tuple. The accessors common to all of them are [`order`](@ref) (`ndims(t)`,
as for any array), [`dimension`](@ref), [`basis`](@ref), [`variance`](@ref), [`coefficients`](@ref)
and [`components`](@ref).
"""
abstract type AbstractTens{order, dim, T <: Number} <: AbstractArray{T, order} end

"""
    dimension(t::AbstractTens) → Int
    dimension(ℬ::AbstractBasis) → Int

Dimension of the underlying space.
"""
dimension(::AbstractTens{order, dim, T}) where {order, dim, T} = dim

"""
    order(t::AbstractTens) → Int
    order(::Type{<:AbstractTens}) → Int

Order of a tensor, the number of its indices (`ndims` of its component array):
1 for a vector, 2 for a second-order tensor, 4 for an elasticity tensor.

# Examples
```jldoctest
julia> order(Tens(ones(3, 3, 3))) == 3
true

julia> order(typeof(Tens(ones(2, 2)))) == 2
true
```
"""
order(::AbstractTens{o}) where {o} = o
order(::Type{<:AbstractTens{o}}) where {o} = o
Base.eltype(::Type{AbstractTens{order, dim, T}}) where {order, dim, T} = T


# The storage of a tensor is decided on its values (`tensor_or_array`: symmetric
# or full), so that the array it returns is of one of two types, known at run
# time only. Each constructor hands it to a second method, marked by this
# sentinel, whose type parameters are then those of a value of concrete type:
# Julia splits the union at that call, where building the type of the tensor
# from the union itself cost about 100 ns on every construction.
struct _Stored end

"""
    Tens{order,dim,T,A<:AbstractArray,B<:Basis}

Tensor type of any order defined by
- a multidata of components (of any type inheriting from `AbstractArray`, e.g. `Tensor` or `SymmetricTensor`)
- a basis of `AbstractBasis` type, whose concrete type is the parameter `B`
- a tuple of variances (covariant `:cov` or contravariant `:cont`) of length equal to the `order` of the tensor

The variance tuple only matters when the basis is not orthonormal; on an
orthonormal basis the covariant and contravariant components coincide, which is
why `TensCanonical`, `TensRotated` and `TensOrthonormal` do not carry one. See [Bases and variance](@ref th-bases-variance).

# Examples

Storing the covariant metric of a non-orthogonal basis as a twice-covariant
tensor, and raising one index — which necessarily returns the identity, since
`gⁱᵏ gₖⱼ = δⁱⱼ`:

```jldoctest
julia> ℬ = Basis(Sym[1 0 0; 0 1 0; 0 1 1]) ;

julia> T = Tens(metric(ℬ, :cov), ℬ, (:cov, :cov))
Tens{2, 3, Sym, SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}, Basis{3, Sym}}
→ array: 3×3 SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}:
 1  0  0
 0  2  1
 0  1  1
→ basis: 3×3 Matrix{Sym}:
 1  0  0
 0  1  0
 0  1  1
→ var: (:cov, :cov)

julia> components(T, (:cont, :cov))
3×3 Matrix{Sym{PythonCall.Py}}:
 1  0  0
 0  1  0
 0  0  1
```

See also [`components`](@ref), [`express`](@ref), [`variance`](@ref).
"""
struct Tens{order, dim, T, A <: AbstractArray, B <: Basis} <: AbstractTens{order, dim, T}
    data::A
    # A type parameter rather than an abstract field: every `basis`, and
    # everything dispatched on its result, would otherwise be resolved at run
    # time.
    basis::B
    var::NTuple{order, Symbol}
    function Tens(
            data::AbstractArray{T, order},
            basis::Basis{dim},
            var::NTuple{order, Symbol} = ntuple(_ -> :cont, Val(order)),
        ) where {order, dim, T}
        return Tens(_Stored(), _static_tensor(data, Val(dim), Val(order)), basis, var, T)
    end
    # The storage decided, a value of concrete type: see `_Stored`.
    Tens(::_Stored, data::A, basis::B, var::NTuple{order, Symbol}, ::Type{T}) where {order, T, A <: AbstractArray, dim, B <: Basis{dim}} =
        new{order, dim, T, A, B}(data, basis, var)
    Tens(data::AbstractArray, basis::RotatedBasis, args...) = TensRotated(data, basis)
    Tens(data::AbstractArray, basis::OrthogonalBasis, args...) =
        TensOrthogonal(data, basis, args...)
    Tens(data::AbstractArray{T}, basis::OrthonormalBasis, args...) where {T} = TensOrthonormal(data, basis)
    # Without a basis the dimension of a plain array is known at run time only:
    # `TensCanonical` stores it directly, where building the canonical basis
    # first would add a dynamic dispatch on a method with static parameters.
    Tens(data::AbstractArray{T}) where {T} = TensCanonical(data)
    Tens(data::AbstractArray, var::NTuple, basis::AbstractBasis = CanonicalBasis{_dim_of(data), eltype(data)}()) = Tens(data, basis, var)
    Tens(data::AbstractArray{T, 0}, args...) where {T} = T(data[1])
    # A zero-dimensional array is a wrapped scalar and unwraps to one whatever
    # follows it. The method above says so, but it is generic in `args...` while
    # every constructor above is specific in its second argument: each pair is
    # more specific on one side and less on the other, which is an ambiguity
    # rather than a preference. Naming the crossings settles it; all of them
    # unwrap, exactly as the generic method does.
    Tens(data::AbstractArray{T, 0}, ::Basis, args...) where {T} = T(data[1])
    Tens(data::AbstractArray{T, 0}, ::RotatedBasis, args...) where {T} = T(data[1])
    Tens(data::AbstractArray{T, 0}, ::OrthogonalBasis, args...) where {T} = T(data[1])
    Tens(data::AbstractArray{T, 0}, ::OrthonormalBasis, args...) where {T} = T(data[1])
    Tens(data::AbstractArray{T, 0}, ::NTuple, args...) where {T} = T(data[1])
    # And the two three-argument forms, specific in their third argument where
    # the ones above are generic.
    Tens(data::AbstractArray{T, 0}, ::NTuple, ::AbstractBasis) where {T} = T(data[1])
    Tens(data::AbstractArray{T, 0}, ::Basis, ::NTuple{0, Symbol}) where {T} = T(data[1])
    Tens(data::T, args...) where {T} = data
end


struct TensRotated{order, dim, T, A <: AbstractArray, B <: RotatedBasis} <: AbstractTens{order, dim, T}
    data::A
    basis::B
    function TensRotated(
            data::AbstractArray{T, order},
            basis::RotatedBasis{dim},
        ) where {order, dim, T}
        return TensRotated(_Stored(), _static_tensor(data, Val(dim), Val(order)), basis, T, Val(order))
    end
    TensRotated(::_Stored, data::A, basis::B, ::Type{T}, ::Val{order}) where {T, order, A <: AbstractArray, dim, B <: RotatedBasis{dim}} =
        new{order, dim, T, A, B}(data, basis)
end

# The dimension, from the type of the array when it carries one (every
# Tensors.jl array) so that the type of the tensor is inferred, from its size
# otherwise.
_dim_of(::Tensors.AbstractTensor{order, dim}) where {order, dim} = dim
_dim_of(a::AbstractArray) = size(a, 1)

struct TensCanonical{order, dim, T, A <: AbstractArray} <: AbstractTens{order, dim, T}
    data::A
    TensCanonical(data::AbstractArray{T, order}) where {order, T} =
        TensCanonical(_Stored(), tensor_or_array(data), T, Val(order))
    TensCanonical(::_Stored, data::A, ::Type{T}, ::Val{order}) where {T, order, A <: AbstractArray} =
        new{order, _dim_of(data), T, A}(data)
    # The dimension given by a type, for components already stored (by
    # `_static_tensor`) at that dimension: the type of the tensor is inferred
    # even when the array, of order 3 for instance, does not carry it.
    TensCanonical(data::A, ::Val{dim}) where {dim, T, order, A <: AbstractArray{T, order}} =
        new{order, dim, T, A}(data)
end

struct TensOrthogonal{order, dim, T, A <: AbstractArray, B <: OrthogonalBasis} <: AbstractTens{order, dim, T}
    data::A
    basis::B
    var::NTuple{order, Symbol}
    function TensOrthogonal(
            data::AbstractArray{T, order},
            basis::OrthogonalBasis{dim},
            var::NTuple{order, Symbol} = ntuple(_ -> :cont, Val(order)),
        ) where {order, dim, T}
        return TensOrthogonal(_Stored(), _static_tensor(data, Val(dim), Val(order)), basis, var, T)
    end
    TensOrthogonal(::_Stored, data::A, basis::B, var::NTuple{order, Symbol}, ::Type{T}) where {order, T, A <: AbstractArray, dim, B <: OrthogonalBasis{dim}} =
        new{order, dim, T, A, B}(data, basis, var)
end

const TensOrthonormal{order, dim, T, A} =
    Union{TensRotated{order, dim, T, A}, TensCanonical{order, dim, T, A}}
const AllTensOrthogonal{order, dim, T, A} = Union{TensOrthonormal{order, dim, T, A}, TensOrthogonal{order, dim, T, A}}
const TensVar{order, dim, T, A} = Union{Tens{order, dim, T, A}, TensOrthogonal{order, dim, T, A}}
const TensBasis{order, dim, T, A} =
    Union{Tens{order, dim, T, A}, TensRotated{order, dim, T, A}, TensOrthogonal{order, dim, T, A}}
const TensArray{order, dim, T, A} = Union{
    Tens{order, dim, T, A},
    TensRotated{order, dim, T, A},
    TensCanonical{order, dim, T, A},
    TensOrthogonal{order, dim, T, A},
}

TensOrthonormal(data::AbstractArray, basis::RotatedBasis) = TensRotated(data, basis)
TensOrthonormal(data::AbstractArray{<:Any, order}, ::CanonicalBasis{dim}) where {order, dim} =
    TensCanonical(_static_tensor(data, Val(dim), Val(order)), Val(dim))

TensOrthonormal(t::TensOrthonormal) = t
function TensOrthonormal(t::TensOrthogonal{order, dim, T}) where {order, dim, T}
    ℬ = basis(t)
    m = _narrow_eltype(_components_eltype(T, ℬ), Array(components(t)))
    _scale_by_variance!(m, variance(t), inv.(ℬ.λ), ℬ.λ)
    return Tens(m, relevant_OrthonormalBasis(ℬ))
end

# `m[i₁, …, iₙ] *= s₁[i₁] ⋯ sₙ[iₙ]`, where `sₖ` is `cov` if the k-th index is
# covariant and `cont` if it is contravariant: the scale factors between the
# components in an orthogonal basis and in its orthonormal counterpart.
function _scale_by_variance!(m::AbstractArray{<:Any, order}, var::NTuple{order, Symbol}, cov, cont) where {order}
    s = ntuple(k -> _by_variance(_pick_by_variance, var[k], cov, cont), Val(order))
    for ind in CartesianIndices(m)
        m[ind] *= prod(ntuple(k -> s[k][ind[k]], Val(order)))
    end
    return m
end
_pick_by_variance(cov, cont, ::Val{:cov}) = cov
_pick_by_variance(cov, cont, ::Val{:cont}) = cont

@inline Base.size(t::TensArray) = size(components(t))
@inline Base.getindex(t::TensArray, ind...) = getindex(components(t), ind...)

@inline Base.zero(t::AbstractTens) = Tens(zero.(components(t)), basis(t), variance(t))

# This function aims at storing the table of components in the `Tensor` type whenever possible
# Convert a raw array into the best matching Tensors.jl type (Vec, Tensor, or
# SymmetricTensor).  Falls through to the input unchanged for types that are
# already Tensors.AllTensors, for orders not in {1,2,4}, and for dimensions
# above 3, where Tensors.jl has no type.
tensor_or_array(tab::AbstractArray{T, 1}) where {T} = size(tab, 1) ≤ 3 ? Vec{size(tab, 1)}(tab) : tab
# `dim` comes from `size(tab, 1)`, i.e. it is a RUNTIME value.  Writing
# `Tensor{order, dim}(tab)` with such a `dim` builds a non-concrete type at
# compile time, so the construction is fully dynamic: measured at 3147 ns and
# 3120 bytes for an 81-element array — versus 311 ns to produce that array in
# the first place.  Since every structured tensor reaches the generic route
# through this function (`express` → `same_basis` → every binary
# operation), that cost was paid twice per `⊡` between structured operands.
#
# Funnel the runtime `dim` through `Val` so each branch constructs a concrete
# type.  Only 2 and 3 are specialized — the dimensions this package actually
# uses; anything else falls back to the previous dynamic path.
@inline function _to_tensor(tab, ::Val{dim}, ::Val{order}) where {dim, order}
    newtab = Tensor{order, dim}(tab)
    return _store_symmetric(newtab) ? Tensors.symmetric(newtab) : newtab
end

"""
    _store_symmetric(t) -> Bool

Whether a freshly built `Tensor` should be kept in its symmetric form.

`Tensors.issymmetric` compares components exactly, which makes the storage
decision hinge on the last bit. Writing a structured tensor (`TensISO`,
`TensTI`, `TensOrtho`) about a non-canonical axis leaves minor-antisymmetric
residue of order `1e-16`: a tensor whose components are of size 30 then lands
on the 81-component `Tensor` where the very same tensor written about `e₃`
lands on the 36-component `SymmetricTensor`.

The two are not interchangeable downstream. `inv` of the full fourth-order
form solves a 9×9 system whose three minor-antisymmetric directions are null,
so it throws `SingularException` — a dilute localization `inv(𝕀 + ℙ : δℂ)`
would fail or succeed depending on the last bit of an intermediate. Residue at
the scale of the tensor's own rounding error is noise, not antisymmetry, and
is treated as such.

Truly exact element types (symbolic, rational, integer) keep the exact
comparison: there is no round-off to absorb, and no tolerance to define. The
split is [`ApproxType`](@ref) — **not** `AbstractFloat`: a `ForwardDiff.Dual`
subtypes `Real` without subtyping `AbstractFloat`, yet it carries exactly the
same round-off as the float it is built on, so it belongs on the tolerant side.
Keying on `AbstractFloat` made automatic differentiation impossible through any
structured tensor written about a non-canonical axis: `mandel` of a `Dual`-valued
`TensISO` in a `RotatedBasis` returned a 9×9 matrix where the same tensor in
`Float64` returned a 6×6 one.
"""
@inline _store_symmetric(t::Tensors.AbstractTensor) = _issym(t)

@inline function _store_symmetric(
        t::Tensors.AbstractTensor{order, dim, T}
    ) where {order, dim, T <: ApproxType}
    _issym(t) && return true
    scale = maximum(abs, t)
    iszero(scale) && return true
    return maximum(abs, t - Tensor{order, dim}(Tensors.symmetric(t))) <= 16 * _approx_eps(T) * scale
end

# A dual number compares by its value only (`==`, `<=`), so the test above
# would keep in symmetric form a tensor that is symmetric in value and not in
# its derivatives (the tangent of a prestressed solid at the unstressed state),
# and the derivatives would be symmetrized without a word. The value is decided
# as a tensor of numbers; the derivatives, of every order for nested duals, are
# judged together against the largest of them: a derivative that vanishes in
# exact arithmetic carries the round-off of the others, which another order of
# the floating-point operations (another processor) makes nonzero.
@inline function _store_symmetric(
        t::Tensors.AbstractTensor{order, dim, T}
    ) where {order, dim, T <: ForwardDiff.Dual}
    _store_symmetric(Tensor{order, dim}((i...) -> _dual_primal(t[i...]))) || return false
    asymmetry = maximum(_dual_derivative_size, t - Tensor{order, dim}(Tensors.symmetric(t)))
    return asymmetry <= _symmetry_round_off(_dual_primal_type(T)) * maximum(_dual_derivative_size, t)
end

# The primal number of a (nested) dual number, and its type.
@inline _dual_primal(x) = x
@inline _dual_primal(x::ForwardDiff.Dual) = _dual_primal(ForwardDiff.value(x))
_dual_primal_type(::Type{T}) where {T} = T
_dual_primal_type(::Type{ForwardDiff.Dual{G, V, N}}) where {G, V, N} = _dual_primal_type(V)

# The largest modulus among the numbers a (nested) dual number carries:
# all of them, or its derivatives only.
@inline _dual_size(x) = abs(x)
@inline _dual_size(x::ForwardDiff.Dual) = max(_dual_size(ForwardDiff.value(x)), _dual_derivative_size(x))
@inline _dual_derivative_size(x) = zero(abs(x))
@inline _dual_derivative_size(x::ForwardDiff.Dual) = mapreduce(
    _dual_size, max, ForwardDiff.partials(x).values; init = _dual_derivative_size(ForwardDiff.value(x))
)

# Relative round-off tolerated in a symmetry: none for exact numbers.
_symmetry_round_off(::Type{T}) where {T <: ApproxType} = 16 * _approx_eps(T)
_symmetry_round_off(::Type) = false

"""
    _approx_eps(::Type{T}) -> AbstractFloat

Machine epsilon of the floating-point type underlying `T`, for the tolerance of
[`_store_symmetric`](@ref).

`eps` is already defined on a `ForwardDiff.Dual` type (it forwards to the value
type), but not on a `Complex` one — hence this thin dispatcher rather than a
bare `eps(T)`.
"""
@inline _approx_eps(::Type{T}) where {T <: Complex} = eps(real(T))
@inline _approx_eps(::Type{T}) where {T} = eps(T)

# Tensors.jl holds the components up to dimension 3, a plain array beyond.
_in_tensors_jl(::Val{dim}) where {dim} = Val(dim ≤ 3)

# The vector of the components `f(1), …, f(dim)`, in the storage of its dimension.
_vector_storage(f, dim::Val, ::Type{T}) where {T} = _vector_storage(f, dim, T, _in_tensors_jl(dim))
_vector_storage(f, ::Val{dim}, ::Type, ::Val{true}) where {dim} = Vec{dim}(f)
_vector_storage(f, ::Val{dim}, ::Type{T}, ::Val{false}) where {dim, T} = T[f(j) for j in 1:dim]

for order in (2, 4)
    @eval function tensor_or_array(tab::AbstractArray{T, $order}) where {T}
        dim = size(tab, 1)
        dim == 3 && return _to_tensor(tab, Val(3), Val($order))
        dim == 2 && return _to_tensor(tab, Val(2), Val($order))
        dim == 1 || return tab
        newtab = Tensor{$order, dim}(tab)
        return _store_symmetric(newtab) ? Tensors.symmetric(newtab) : newtab
    end
    @eval tensor_or_array(tab::Tensor{$order, dim}) where {dim} = _store_symmetric(tab) ? Tensors.symmetric(tab) : tab
end
tensor_or_array(tab::Tensors.AllTensors) = tab
tensor_or_array(tab::AbstractArray) = tab

# `tensor_or_array` for an array whose order and dimension the caller knows from
# a type, a basis type in the constructors: the same storage decisions (a `Vec`
# up to dimension 3, a `Tensor` or `SymmetricTensor` at orders 2 and 4 up to
# dimension 3, the array itself otherwise), taken at a static dimension, where
# `tensor_or_array` reads the dimension from the array at run time and leaves
# every caller, and every operation that rebuilds a tensor from an array, with
# an uninferred result. A Tensors.jl array carries its dimension and keeps
# `tensor_or_array`.
@inline _static_tensor(a, ::Val{dim}, ::Val{order}) where {dim, order} =
    order in (2, 4) && dim ≤ 3 ? _to_tensor(a, Val(dim), Val(order)) : a
@inline _static_tensor(a::Tensors.AllTensors, ::Val, ::Val) = tensor_or_array(a)
@inline _static_tensor(a::AbstractVector, ::Val{dim}, ::Val{1}) where {dim} = _vector_storage(i -> a[i], Val(dim), eltype(a))
@inline _static_tensor(a::Vector, ::Val{dim}, ::Val{1}) where {dim} = dim ≤ 3 ? Vec{dim}(a) : a
@inline _static_tensor(a::Vec, ::Val, ::Val{1}) = a
@inline _static_tensor(t::AbstractTens{order, dim}) where {order, dim} =
    _static_tensor(components(t), Val(dim), Val(order))

##############################
# Utility/Accessor Functions #
##############################

components(t::TensArray) = t.data
"""
    basis(t::AbstractTens) → AbstractBasis

Basis the components of `t` refer to. Structured types report the canonical
basis, their orientation being carried separately by [`axis`](@ref) or
[`frame`](@ref).
"""
basis(t::TensBasis) = t.basis
basis(::TensCanonical{order, dim, T}) where {order, dim, T} = CanonicalBasis{dim, T}()
"""
    variance(t::AbstractTens) → NTuple{order,Symbol}
    variance(t::AbstractTens, i::Integer) → Symbol

Variance of each index of `t`, `:cov` (covariant) or `:cont` (contravariant).

On an orthonormal basis the two coincide, so tensors stored on one report a
constant tuple and the distinction may be ignored. See
[Bases and variance](@ref th-bases-variance).
"""
variance(::TensOrthonormal{order}) where {order} = ntuple(_ -> :cov, Val(order))
variance(::TensOrthonormal, i::Integer) = :cov
variance(t::TensVar) = t.var
variance(t::TensVar, i::Integer) = t.var[i]


"""
    static_tens(a::AbstractArray, ℬ::AbstractBasis) -> Tens

The tensor of components `a` in the basis `ℬ`, as `Tens(a, ℬ)`, with its order
read on the type of the array and its dimension on that of the basis: the
result is inferred, where `Tens(a, ℬ)` reads the dimension on the size of `a`
at run time.

The storage is decided as `Tens` does, on the values: symmetric storage when
the components are symmetric to rounding, so that the type is one of two. For
an array symmetric by construction, [`symmetric_tens`](@ref) has one type.
"""
@inline static_tens(a::AbstractArray{T, order}, ℬ::AbstractBasis{dim}) where {T, order, dim} =
    Tens(_static_tensor(a, Val(dim), Val(order)), ℬ)

"""
    symmetric_tens(a::AbstractArray, ℬ::AbstractBasis) -> Tens

The tensor of components `a` in the basis `ℬ` for an array symmetric by
construction (the transpose at order 2, the two minor symmetries at order 4),
in dimension 2 or 3: it stores the mean over these symmetries, in symmetric
storage, and its type is known before the values, where that of
[`static_tens`](@ref) depends on them.
"""
@inline symmetric_tens(a::AbstractArray{T, order}, ℬ::AbstractBasis{dim}) where {T, order, dim} =
    Tens(Tensors.symmetric(Tensor{order, dim, T}(a)), ℬ)

export AbstractTens, Tens, static_tens, symmetric_tens
export coefficients, components, basis, variance, order
