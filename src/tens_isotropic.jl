"""
    TensISO{order,dim,T,N}

Isotropic tensor stored as `N` scalars instead of `dim^order` components, in
**arbitrary dimension**.

| Parametrization       | Role             | Invariance group | Stored coefficients        |
|-----------------------|------------------|------------------|----------------------------|
| `TensISO{2, dim, T, 1}` | 2nd-order isotropic | `O(dim)`      | `data = (λ,)`: `λ 𝟏`       |
| `TensISO{4, dim, T, 2}` | 4th-order isotropic | `O(dim)`      | `data = (α, β)`: `α 𝕁 + β 𝕂` |

with `𝕁 = (𝟏⊗𝟏)/dim` the spherical projector and `𝕂 = 𝕀 − 𝕁` the deviatoric
one. In 3-D elasticity `α = 3k` and `β = 2μ`.

Because `𝕁` and `𝕂` are complementary orthogonal projectors, the algebra is that
of a pair of independent scalars: products multiply them termwise and inverses
take their reciprocals, both in closed form and both staying in the type; an
isotropic tensor is its own transpose and major-symmetric. It has no
orientation, so it needs none stored. As [`TensTI`](@ref) and
[`TensOrtho`](@ref), the type carries its order and number of coefficients.

# Constructors

`TensISO{dim}(λ)` and `TensISO{dim}(α, β)`, plus the named ones
[`tens_Id2`](@ref), [`tens_Id4`](@ref), [`tens_J4`](@ref), [`tens_K4`](@ref),
and [`iso_projectors`](@ref).

# Examples
```jldoctest
julia> ℂ = TensISO{3}(3 * 20.0, 2 * 8.0);

julia> coefficients(inv(ℂ))
(0.016666666666666666, 0.0625)

julia> typeof(inv(ℂ)) === typeof(ℂ)
true
```

See also [Isotropic tensors](@ref th-isotropic),
[Structured tensors](@ref man-structured).
"""
struct TensISO{order, dim, T, N} <: AbstractTens{order, dim, T}
    data::NTuple{N, T}
    TensISO{dim}(λ::T) where {dim, T} = new{2, dim, T, 1}((λ,))
    # The projectors 𝕁 and 𝕂 carry 1/dim in their components (see `halves_eltype`).
    function TensISO{dim}(α::T1, β::T2) where {dim, T1, T2}
        T = halves_eltype(promote_type(T1, T2))
        return new{4, dim, T, 2}((convert(T, α), convert(T, β)))
    end
    TensISO{dim}(data::Tuple{T, Vararg{T}}) where {dim, T} = TensISO{dim}(data...)
    function TensISO{order, dim, T}() where {order, dim, T}
        order == 4 && T !== halves_eltype(T) && throw(
            ArgumentError(
                "a fourth-order TensISO stores its coefficients in the type of its components, " *
                    "which carry 1/$dim: $T cannot hold them; use $(halves_eltype(T))"
            )
        )
        return new{order, dim, T, order ÷ 2}(ntuple(_ -> one(T), Val(order ÷ 2)))
    end
end

dimension(::TensISO{order, dim}) where {order, dim} = dim
Base.eltype(::Type{TensISO{order, dim, T}}) where {order, dim, T} = T
Base.length(::TensISO{order, dim, T, N}) where {order, dim, T, N} = dim^order
Base.size(::TensISO{order, dim}) where {order, dim} = ntuple(_ -> dim, Val(order))
Base.getindex(t::TensISO{2}, i::Integer, j::Integer) = t.data[1] * I[i, j]
Base.getindex(
    t::TensISO{4, dim},
    i::Integer,
    j::Integer,
    k::Integer,
    l::Integer,
) where {dim} =
    (t.data[1] - t.data[2]) * I[i, j] * I[k, l] / dim +
    t.data[2] * (I[i, k] * I[j, l] + I[i, l] * I[j, k]) / 2
function Base.replace_in_print_matrix(
        ::TensISO{2},
        i::Integer,
        j::Integer,
        s::AbstractString,
    )
    return i == j ? s : Base.replace_with_centered_mark(s)
end

"""
    tens_Id2()
    tens_Id2(dim)
    tens_Id2(dim, T)

Identity tensor of order 2, ``\\boldsymbol{1}``, of components ``\\delta_{ij}``,
in dimension `dim` (3 by default) and of element type `T` (by default
[`default_number_type`](@ref)`()`), both positional. The arguments may also be
given as `Val(dim)`, `Val(T)`; so do they for the other isotropic tensors below.

# Examples
```jldoctest
julia> mandel(tens_Id2(3, Float64))
6-element Vector{Float64}:
 1.0
 1.0
 1.0
 0.0
 0.0
 0.0
```
"""
tens_Id2(::Val{dim} = Val(3), ::Val{T} = Val(default_number_type())) where {dim, T} = TensISO{2, dim, T}()

"""
    tens_Id4()
    tens_Id4(dim)
    tens_Id4(dim, T)

Symmetric identity tensor of order 4, ``\\mathbb{I}``, of components
``(\\delta_{ik}\\delta_{jl}+\\delta_{il}\\delta_{jk})/2``.

# Examples
```jldoctest
julia> mandel(tens_Id4(3, Float64))
6×6 Matrix{Float64}:
 1.0  0.0  0.0  0.0  0.0  0.0
 0.0  1.0  0.0  0.0  0.0  0.0
 0.0  0.0  1.0  0.0  0.0  0.0
 0.0  0.0  0.0  1.0  0.0  0.0
 0.0  0.0  0.0  0.0  1.0  0.0
 0.0  0.0  0.0  0.0  0.0  1.0
```
"""
tens_Id4(::Val{dim} = Val(3), ::Val{T} = Val(default_number_type())) where {dim, T} = TensISO{4, dim, T}()

"""
    tens_J4()
    tens_J4(dim)
    tens_J4(dim, T)

Spherical projector of order 4, ``\\mathbb{J}=(\\boldsymbol{1}\\otimes\\boldsymbol{1})/\\mathrm{dim}``,
of components ``\\delta_{ij}\\delta_{kl}/\\mathrm{dim}``.

# Examples
```jldoctest
julia> mandel(tens_J4(2, Float64))
3×3 Matrix{Float64}:
 0.5  0.5  0.0
 0.5  0.5  0.0
 0.0  0.0  0.0
```
"""
tens_J4(::Val{dim} = Val(3), ::Val{T} = Val(default_number_type())) where {dim, T} =
    TensISO{dim}(one(T), zero(T))

"""
    tens_K4()
    tens_K4(dim)
    tens_K4(dim, T)

Deviatoric projector of order 4, ``\\mathbb{K}=\\mathbb{I}-\\mathbb{J}``.

# Examples
```jldoctest
julia> mandel(tens_K4(2, Float64))
3×3 Matrix{Float64}:
  0.5  -0.5  0.0
 -0.5   0.5  0.0
  0.0   0.0  1.0
```
"""
tens_K4(::Val{dim} = Val(3), ::Val{T} = Val(default_number_type())) where {dim, T} =
    TensISO{dim}(zero(T), one(T))


"""
    iso_projectors()
    iso_projectors(dim)
    iso_projectors(dim, T)

The three isotropic tensors of order 4, ``(\\mathbb{I},\\mathbb{J},\\mathbb{K})``: any
isotropic tensor of order 4 is ``\\alpha\\,\\mathbb{J}+\\beta\\,\\mathbb{K}``.

# Examples
```jldoctest
julia> 𝕀, 𝕁, 𝕂 = iso_projectors(3, Float64);

julia> 𝕁 + 𝕂 == 𝕀
true
```

See also [`tens_Id4`](@ref), [`tens_J4`](@ref), [`tens_K4`](@ref).
"""
iso_projectors(::Val{dim} = Val(3), ::Val{T} = Val(default_number_type())) where {dim, T} =
    tens_Id4(Val(dim), Val(T)), tens_J4(Val(dim), Val(T)), tens_K4(Val(dim), Val(T))

for FUNC in (:tens_Id2, :tens_Id4, :tens_J4, :tens_K4, :iso_projectors)
    @eval $FUNC(args...) = $FUNC(Val.(args)...)
end

"""
    coefficients(t::AbstractTens)

The **stored** data: the coefficient tuple for a structured tensor
([`TensISO`](@ref), [`TensTI`](@ref), [`TensOrtho`](@ref)), the component array
otherwise. Use [`components`](@ref) when the full component array is wanted in
every case.
"""
coefficients(t::TensISO) = t.data
components(t::TensISO) = Array(t)
basis(::TensISO{order, dim, T}) where {order, dim, T} = CanonicalBasis{dim, T}()
variance(::TensISO{order}) where {order} = ntuple(_ -> :cont, Val(order))
variance(::TensISO, i::Integer) = :cont
# An isotropic tensor has the same components in every orthonormal basis, whatever
# the element type of that basis: no rotation, ever. Requiring the basis to share
# the tensor's element type sent a dual tensor in a `Float64` frame through the full
# change of basis of its components, right but needless.
components(
    t::TensISO{order, dim},
    ::OrthonormalBasis{dim},
    ::NTuple{order, Symbol},
) where {order, dim} = components(t)
components(t::TensISO{order, dim, T}, ::NTuple{order, Symbol}) where {order, dim, T} =
    components(t)

express(t::TensISO{order, dim}, ℬ::OrthonormalBasis{dim}) where {order, dim} =
    Tens(_static_tensor(t), ℬ)
express(
    t::TensISO{order, dim},
    ℬ::OrthonormalBasis{dim},
    ::NTuple{order, Symbol},
) where {order, dim} = Tens(_static_tensor(t), ℬ)

# Scalar arithmetic (-, α*A, A*α, A/α) defined in structured_tens_ops.jl
for OP in (:+, :-, :*)
    @eval @inline Base.$OP(
        A1::TensISO{order, dim},
        A2::TensISO{order, dim},
    ) where {order, dim} = TensISO{dim}($OP.(coefficients(A1), coefficients(A2)))
    @eval @inline Base.$OP(
        A1::TensISO{order, dim, T, N},
        A2::UniformScaling,
    ) where {order, dim, T, N} = TensISO{dim}($OP.(coefficients(A1), ntuple(_ -> A2.λ, N)))
    @eval @inline Base.$OP(
        A1::UniformScaling,
        A2::TensISO{order, dim, T, N},
    ) where {order, dim, T, N} = TensISO{dim}($OP.(ntuple(_ -> A1.λ, N), coefficients(A2)))
    @eval @inline function Base.$OP(
            A1::TensISO{order, dim, T, N},
            A2::AbstractTens{order, dim},
        ) where {order, dim, T, N}
        m1 = components(A1, basis(A2), variance(A2))
        return Tens(_static_tensor($OP(m1, components(A2)), Val(dim), Val(order)), basis(A2), variance(A2))
    end
    @eval @inline function Base.$OP(
            A1::AbstractTens{order, dim},
            A2::TensISO{order, dim, T, N},
        ) where {order, dim, T, N}
        m2 = components(A2, basis(A1), variance(A1))
        return Tens(_static_tensor($OP(components(A1), m2), Val(dim), Val(order)), basis(A1), variance(A1))
    end
end
for OP in (:(==), :(<=), :(>=), :(<), :(>))
    @eval @inline Base.$OP(
        A1::TensISO{order, dim},
        A2::TensISO{order, dim},
    ) where {order, dim} = all($OP.(coefficients(A1), coefficients(A2)))
end
@inline Base.inv(A::TensISO{order, dim, T}) where {order, dim, T} =
    TensISO{dim}(one(T) ./ coefficients(A))
@inline Base.one(A::TensISO{order, dim, T}) where {order, dim, T} =
    TensISO{dim}(one.(coefficients(A)))
@inline Base.zero(A::TensISO{order, dim, T}) where {order, dim, T} =
    TensISO{dim}(zero.(coefficients(A)))

for FUNC in (:one, :zero)
    @eval begin
        @inline Base.$FUNC(A::AbstractTens{4, dim, T}) where {dim, T} =
            TensISO{dim}($FUNC(T), $FUNC(T))
        @inline Base.$FUNC(A::AbstractTens{2, dim, T}) where {dim, T} = TensISO{dim}($FUNC(T))
    end
end

@inline Base.literal_pow(::typeof(^), A::TensISO, ::Val{-1}) = inv(A)
@inline Base.literal_pow(::typeof(^), A::TensISO, ::Val{0}) = one(A)
@inline Base.literal_pow(::typeof(^), A::TensISO, ::Val{1}) = A
@inline Base.literal_pow(
    ::typeof(^),
    A::TensISO{order, dim, T},
    ::Val{p},
) where {order, dim, T, p} = TensISO{dim}(coefficients(A) .^ (p))

@inline Base.transpose(A::TensISO) = A
# The coefficients of an isotropic tensor are those of its transpose: the adjoint
# conjugates them, and a real tensor is its own adjoint.
@inline Base.adjoint(A::TensISO) = conj(A)
@inline Base.adjoint(A::TensISO{<:Any, <:Any, <:Real}) = A

# ── Display ───────────────────────────────────────────────────────────────────

function Base.show(io::IO, A::TensISO{4})
    return print(io, "(", coefficients(A)[1], ") 𝕁 + (", coefficients(A)[2], ") 𝕂")
end
function Base.show(io::IO, A::TensISO{2})
    return print(io, "(", coefficients(A)[1], ") 𝟏")
end


pprint(A::TensISO{4}) = println("(", coefficients(A)[1], ") 𝕁 + (", coefficients(A)[2], ") 𝕂")
pprint(A::TensISO{2}) = println("(", coefficients(A)[1], ") 𝟏")

# ── Rebuild helper (used by symbolic ops) ─────────────────────────────────────

_rebuild(::TensISO{order, dim}, new_data) where {order, dim} = TensISO{dim}(new_data)

# Symbolic helpers (tsimplify, tsubs, …) defined in structured_tens_ops.jl


"""
    mandel(A::TensISO{2,dim}) -> Vector
    mandel(A::TensISO{4,dim}) -> Matrix

Kelvin-Mandel vector or matrix representation of an isotropic tensor, in closed
form.

With `m = dim(dim+1)/2` the Mandel size, `λ𝟏` is the vector whose first `dim`
entries are `λ`, and `α𝕁 + β𝕂` is

```math
M = \\beta\\, I_m + \\frac{\\alpha - \\beta}{dim}\\, E ,
```

`E` being the matrix with ones on the leading `dim × dim` block. Nothing is
materialized at order `dim^4`.

This is also what makes `mandel` of a symbolic isotropic tensor possible: going
through `tomandel(SymmetricTensor{order,dim}(A))` would have `Tensors` validate
the symmetry of the full component array, a check that cannot be answered on a
`Symbolics.Num` and concludes "not symmetric", so that `mandel`, and `show`
through it, would throw an `InexactError`.
"""
function _mandel(A::TensISO{4, dim}) where {dim}
    α, β = coefficients(A)
    m = dim * (dim + 1) ÷ 2
    sph = (α - β) / dim
    # The type of the spherical part too: `(α - β) / dim` of integer moduli is
    # not an integer.
    T = promote_type(typeof(α), typeof(β), typeof(sph))
    M = zeros(T, m, m)
    @inbounds for i in 1:m
        M[i, i] = T(β)
    end
    @inbounds for i in 1:dim, j in 1:dim
        M[i, j] += sph
    end
    return M
end

function _mandel(A::TensISO{2, dim}) where {dim}
    λ = coefficients(A)[1]
    m = dim * (dim + 1) ÷ 2
    v = zeros(typeof(λ), m)
    @inbounds for i in 1:dim
        v[i] = λ
    end
    return v
end

Tensors.otimes(A::TensISO{2, dim}, B::TensISO{2, dim}) where {dim} =
    TensISO{dim}(dim * coefficients(A)[1] * coefficients(B)[1], zero(eltype(A)))

scontract(A::TensISO{2, dim}, B::TensISO{2, dim}) where {dim} =
    TensISO{dim}(coefficients(A)[1] * coefficients(B)[1])

Tensors.otimes(A::TensISO{2, dim}) where {dim} =
    TensISO{dim}(dim * coefficients(A)[1]^2, zero(eltype(A)))

scontract(A::TensISO{2, dim}) where {dim} =
    TensISO{dim}(coefficients(A)[1]^2)

scontract(A::TensISO{2, dim}, B::AbstractArray) where {dim} = coefficients(A)[1] * B
scontract(A::AbstractArray, B::TensISO{2, dim}) where {dim} = A * coefficients(B)[1]

LinearAlgebra.dot(A::TensISO{2, dim}, B::TensISO{2, dim}) where {dim} = scontract(A, B)
# Two isotropic tensors of DIFFERENT dimension match neither the method above
# nor, unambiguously, the mirror pair generated below: each of that pair is more
# specific on one side and less on the other. Contracting a 2-D tensor with a
# 3-D one is meaningless anyway, so say which dimensions were given instead of
# surfacing an ambiguity the caller cannot act on.
LinearAlgebra.dot(::TensISO{2, d1}, ::TensISO{2, d2}) where {d1, d2} = throw(
    DimensionMismatch(
        "cannot contract a $(d1)-dimensional isotropic tensor with a " *
            "$(d2)-dimensional one"
    )
)
scontract(::TensISO{2, d1}, ::TensISO{2, d2}) where {d1, d2} = throw(
    DimensionMismatch(
        "cannot contract a $(d1)-dimensional isotropic tensor with a " *
            "$(d2)-dimensional one"
    )
)
# The plain arrays a tensor contracts with hold numbers, as the tensor does.
# Saying so keeps these methods off the `dot` that MutableArithmetics (loaded by
# Symbolics) defines on arrays of its mutable numbers, which are not `Number`s:
# unrestricted, the two tied on such an array.
for T in (AbstractArray{<:Number}, AbstractTens)
    @eval LinearAlgebra.dot(A::TensISO{2, dim}, B::$T) where {dim} = scontract(A, B)
    @eval LinearAlgebra.dot(A::$T, B::TensISO{2, dim}) where {dim} = scontract(A, B)
end
# LinearAlgebra contracts a `Diagonal` with any matrix through its own `dot`,
# which tied with the pair above; the contraction is restated for that pair, as
# for any other array.
LinearAlgebra.dot(A::TensISO{2, dim}, B::Diagonal{<:Number}) where {dim} = scontract(A, B)
LinearAlgebra.dot(A::Diagonal{<:Number}, B::TensISO{2, dim}) where {dim} = scontract(A, B)

Tensors.dcontract(A::TensISO{2, dim}, B::TensISO{2, dim}) where {dim} =
    dim * coefficients(A)[1] * coefficients(B)[1]
Tensors.dcontract(A::TensISO{4, dim}, B::TensISO{2, dim}) where {dim} =
    TensISO{dim}(coefficients(A)[1] * coefficients(B)[1])
Tensors.dcontract(A::TensISO{2, dim}, B::TensISO{4, dim}) where {dim} =
    TensISO{dim}(coefficients(A)[1] * coefficients(B)[1])
Tensors.dcontract(A::TensISO{4, dim}, B::TensISO{4, dim}) where {dim} =
    TensISO{dim}(coefficients(A)[1] * coefficients(B)[1], coefficients(A)[2] * coefficients(B)[2])

Tensors.dcontract(A::TensISO{2, dim}, B::AbstractTens{order, dim}) where {order, dim} = coefficients(A)[1] * contract(B, 1, 2)
Tensors.dcontract(A::AbstractTens{order, dim}, B::TensISO{2, dim}) where {order, dim} = contract(A, order - 1, order) * coefficients(B)[1]

"""
    _id2_like(t::AbstractTens{order,dim}) -> Tens{2,dim}

The 2nd-order identity ``\\boldsymbol\\delta`` expressed **in the basis of
`t`**.

`LinearAlgebra.I` is a `UniformScaling`, not a tensor. Adding it to a `Tens`
falls back to plain array arithmetic and returns a bare `Array`: the wrapper is
lost, and with it the basis — so a result computed in a rotated basis silently
becomes an unlabeled array that the caller will read as canonical components.

``\\boldsymbol\\delta`` has the same components in every orthonormal basis, so
it is built directly in `t`'s own basis. Nothing is re-expressed in the
canonical frame, and the result of an operation stays in the basis its operands
were given in.
"""
_id2_like(t::AbstractTens{order, dim}) where {order, dim} =
    Tens(Id2{dim, eltype(t)}(), basis(t))

# `(α𝕁 + β𝕂) ⊡ 𝐚 = β sym(𝐚) + ((α−β)/dim) (tr 𝐚) 𝛅`, kept in `𝐚`'s basis: 𝕂
# carries the minor symmetries, so it sees only the symmetric part of `𝐚`. For a
# symmetric `𝐚`, `(𝐚 + 𝐚ᵀ)/2` is `𝐚` to the bit.
function Tensors.dcontract(A::TensISO{4, dim}, B::TensOrthonormal{2}) where {dim}
    α, β = coefficients(A)[1], coefficients(A)[2]
    return β * ((B + transpose(B)) / 2) + ((α - β) * tr(B) / dim) * _id2_like(B)
end

function Tensors.dcontract(A::TensOrthonormal{2}, B::TensISO{4, dim}) where {dim}
    α, β = coefficients(B)[1], coefficients(B)[2]
    return β * ((A + transpose(A)) / 2) + ((α - β) * tr(A) / dim) * _id2_like(A)
end

function Tensors.dcontract(
        A::TensISO{4, dim, T},
        B::AllTensOrthogonal{order, dim},
    ) where {order, dim, T}
    nB = TensOrthonormal(B)
    m = components(nB)
    # The symmetrized product needs the first two axes swapped: a plain
    # `permutedims`.
    ec2 = (2, 1, ntuple(i -> i + 2, order - 2)...)
    m2 = permutedims(m, ec2)
    newm =
        coefficients(A)[2] * (m + m2) / 2 +
        (coefficients(A)[1] - coefficients(A)[2]) * Id2{dim, T}() ⊗ contract(m, 1, 2) / dim
    return Tens(_static_tensor(newm, Val(dim), Val(order)), basis(nB))
end

function Tensors.dcontract(
        A::AllTensOrthogonal{order, dim},
        B::TensISO{4, dim, T},
    ) where {order, dim, T}
    nA = TensOrthonormal(A)
    m = components(nA)
    # The last two axes swapped, as in the mirror-image method above.
    ec2 = (ntuple(i -> i, order - 2)..., order, order - 1)
    m2 = permutedims(m, ec2)
    newm =
        (m + m2) * coefficients(B)[2] / 2 +
        contract(m, order - 1, order) ⊗ Id2{dim, T}() * (coefficients(B)[1] - coefficients(B)[2]) / dim
    return Tens(_static_tensor(newm, Val(dim), Val(order)), basis(nA))
end

# A tensor with the minor symmetries stored as such, in an orthonormal basis: an
# isotropic tensor has the same components in every such basis, and its sum
# with it or its contraction with it keeps the minor symmetries. The methods
# above go through the 81 components and check the symmetries back at run
# time, which cost most of a Mori–Tanaka step with cracks; these stay in the
# minor-symmetric storage.
const _TensMinorSymmetric{dim} = TensOrthonormal{4, dim, <:Any, <:SymmetricTensor{4, dim}}

# `α𝕁 + β𝕂` as a Tensors.jl minor-symmetric tensor of element type `T`.
@inline function _iso_minor_symmetric(A::TensISO{4, dim}, ::Type{T}) where {dim, T}
    α, β = coefficients(A)
    δ = one(SymmetricTensor{2, dim, T})
    𝕁 = Tensors.otimes(δ, δ) / dim
    return α * 𝕁 + β * (one(SymmetricTensor{4, dim, T}) - 𝕁)
end

for OP in (:+, :-)
    @eval @inline Base.$OP(A1::TensISO{4, dim}, A2::_TensMinorSymmetric{dim}) where {dim} =
        Tens($OP(_iso_minor_symmetric(A1, promote_type(eltype(A1), eltype(A2))), components(A2)), basis(A2))
    @eval @inline Base.$OP(A1::_TensMinorSymmetric{dim}, A2::TensISO{4, dim}) where {dim} =
        Tens($OP(components(A1), _iso_minor_symmetric(A2, promote_type(eltype(A1), eltype(A2)))), basis(A1))
end

# `(α𝕁 + β𝕂) ⊡ 𝔸 = β𝔸 + ((α − β)/dim) 𝛅 ⊗ (𝛅 ⊡ 𝔸)` for `𝔸` with the minor
# symmetries, which `𝕂` leaves unchanged; and the mirror image.
function Tensors.dcontract(A::TensISO{4, dim}, B::_TensMinorSymmetric{dim}) where {dim}
    α, β = coefficients(A)
    b = components(B)
    δ = one(SymmetricTensor{2, dim, eltype(b)})
    return Tens(β * b + ((α - β) / dim) * Tensors.otimes(δ, dcontract(δ, b)), basis(B))
end
function Tensors.dcontract(A::_TensMinorSymmetric{dim}, B::TensISO{4, dim}) where {dim}
    α, β = coefficients(B)
    a = components(A)
    δ = one(SymmetricTensor{2, dim, eltype(a)})
    return Tens(a * β + Tensors.otimes(dcontract(a, δ), δ) * ((α - β) / dim), basis(A))
end

for order in (2, 4)
    for OP in (:+, :-, :*)
        @eval @inline Base.$OP(
            A1::AbstractTensor{$order, dim, T},
            A2::UniformScaling{T},
        ) where {dim, T <: Number} = $OP(A1, A2.λ * one(A1))
        @eval @inline Base.$OP(
            A1::UniformScaling{T},
            A2::AbstractTensor{$order, dim, T},
        ) where {dim, T <: Number} = $OP(A1.λ * one(A2), A2)
        @eval @inline Base.$OP(
            A1::AbstractTensor{$order, dim, T},
            A2::UniformScaling{T},
        ) where {dim, T <: SymType} = $OP(A1, A2.λ * one(A1))
        @eval @inline Base.$OP(
            A1::UniformScaling{T},
            A2::AbstractTensor{$order, dim, T},
        ) where {dim, T <: SymType} = $OP(A1.λ * one(A2), A2)
    end
end

Tensors.dotdot(v1::AbstractTens{1}, S::TensISO{2, dim}, v2::AbstractTens{1}) where {dim} =
    coefficients(S)[1] * v1 ⋅ v2
function Tensors.dotdot(
        v1::AbstractTens{1}, S::TensISO{4, dim}, v2::AbstractTens{1}
    ) where {dim}
    # `_id2_like` rather than `LinearAlgebra.I`: see its docstring — mixing a
    # `Tens` with a `UniformScaling` returns a bare `Array` and loses the basis.
    P = v2 ⊗ v1
    return (coefficients(S)[1] - coefficients(S)[2]) * (v1 ⊗ v2) / dim +
        coefficients(S)[2] * (P + (v1 ⋅ v2) * _id2_like(P)) / 2
end

Tensors.dotdot(a1::AbstractTens{2}, S::TensISO{4, dim}, a2::AbstractTens{2}) where {dim} =
    (coefficients(S)[1] - coefficients(S)[2]) * tr(a1) * tr(a2) / dim + coefficients(S)[2] * a1 ⊡ a2

# `𝕁 ⊙ 𝕁 = 1` and `𝕂 ⊙ 𝕂 = d(d+1)/2 − 1`, the dimension of the space of the
# symmetric deviators: 5 in space, 2 in the plane.
qcontract(A::TensISO{4, dim}, B::TensISO{4, dim}) where {dim} =
    coefficients(A)[1] * coefficients(B)[1] + (mandel_length(dim) - 1) * coefficients(A)[2] * coefficients(B)[2]

function qcontract(A::TensISO{4, dim, T}, B::AllTensOrthogonal{order, dim}) where {order, dim, T}
    nB = TensOrthonormal(B)
    m = components(nB)
    newm =
        coefficients(A)[2] *
        (contract(contract(m, 1, 3), 1, 2) + contract(contract(m, 1, 4), 1, 2)) / 2 +
        (coefficients(A)[1] - coefficients(A)[2]) * contract(contract(m, 1, 2), 1, 2) / dim
    return Tens(newm, basis(nB))
end

function qcontract(A::AllTensOrthogonal{order, dim}, B::TensISO{4, dim, T}) where {order, dim, T}
    nA = TensOrthonormal(A)
    m = components(nA)
    newm =
        (
        contract(contract(m, order - 2, order), order - 1, order) +
            contract(contract(m, order - 3, order), order - 1, order)
    ) * coefficients(B)[2] / 2 +
        contract(contract(m, order - 1, order), order - 1, order) *
        (coefficients(B)[1] - coefficients(B)[2]) / dim
    return Tens(newm, basis(nA))
end

"""
    isotropify(A) → TensISO

Closest **isotropic** tensor to `A` for the Frobenius distance, i.e. its
orthogonal projection onto `span(𝕁, 𝕂)`:

    ISO(𝕋) = (𝕋 ⊙ 𝕁) 𝕁 + (𝕋 ⊙ 𝕂)/(𝕂 ⊙ 𝕂) 𝕂

For an order-2 tensor this reduces to `tr(A)/dim · 𝟏`.

!!! warning "It does not commute with inversion"
    `isotropify(inv(A)) ≠ inv(isotropify(A))`: the Euclidean distance is not
    invariant under inversion, so projecting a stiffness and projecting the
    corresponding compliance give different isotropic materials. State which one
    was projected whenever a result is reported.

See also [`project`](@ref), [Isotropic tensors](@ref th-isotropic).
"""
isotropify(A::AbstractArray{T, 2}) where {T} = TensISO{size(A)[1]}(tr(A) / size(A)[1])

# The dimension of a plain array is known at run time only: one branch per
# dimension in use turns it into a type parameter, so that the `TensISO` built
# below has a concrete type instead of being constructed dynamically.
function isotropify(A::AbstractArray{T, 4}) where {T}
    d = _dim_of(A)
    d == 3 && return _isotropify4(A, Val(3))
    d == 2 && return _isotropify4(A, Val(2))
    return _isotropify4(A, Val(d))
end

function _isotropify4(A::AbstractArray{T, 4}, ::Val{d}) where {T, d}
    # 𝔸 ⊙ 𝕁 = Aᵢᵢⱼⱼ/d and 𝔸 ⊙ 𝕂 = (Aᵢⱼᵢⱼ + Aᵢⱼⱼᵢ)/2 − 𝔸 ⊙ 𝕁, summed directly: d²
    # terms, where contracting with 𝕁 and 𝕂 built for the purpose read 2·3⁴.
    sJ = zero(T)    # Aᵢᵢⱼⱼ
    sI = zero(T)    # Aᵢⱼᵢⱼ + Aᵢⱼⱼᵢ
    @inbounds for j in 1:d, i in 1:d
        sJ += A[i, i, j, j]
        sI += A[i, j, i, j] + A[i, j, j, i]
    end
    α = sJ / d
    # 𝕂 ⊙ 𝕂 = d(d+1)/2 − 1, the dimension of the deviatoric space (5 in 3D): an
    # integer, so that exact and symbolic element types stay exact.
    β = (sI / 2 - α) / (d * (d + 1) ÷ 2 - 1)
    return TensISO{d}(α, β)
end

TensISO(A::AbstractArray) = isotropify(Tens(A))

function project(A::AbstractArray, ::Val{:ISO})
    norm = x -> tsimplify(√(sum(x .^ 2)))
    nA = norm(A)
    if nA == zero(eltype(A))
        return zero(A), nA, nA
    else
        B = isotropify(A)
        d = norm(B - A)
        return B, d, d / nA
    end
end

isisotropic(::TensISO) = true
# isisotropic(A::AbstractArray; ε = 1.0e-6) is defined in tens_projection.jl using
# the closed-form projection (O(1)) and a relative-residual tolerance.
istransverselyisotropic(::TensISO) = false
isorthotropic(::TensISO) = false

LinearAlgebra.issymmetric(::TensISO) = true
Tensors.isminorsymmetric(::TensISO{4}) = true
Tensors.ismajorsymmetric(::TensISO{4}) = true

export TensISO, tens_Id2, tens_Id4, tens_J4, tens_K4, iso_projectors, isotropify, isisotropic, istransverselyisotropic, isorthotropic
