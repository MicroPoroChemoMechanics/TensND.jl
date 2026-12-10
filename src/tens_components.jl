# ── Components in another basis, with other variances ────────────────────────

"""
    components(t::AbstractTens{order,dim,T},ℬ::AbstractBasis{dim},var::NTuple{order,Symbol})
    components(t::AbstractTens{order,dim,T},ℬ::AbstractBasis{dim})
    components(t::AbstractTens{order,dim,T},var::NTuple{order,Symbol})
    components(t::AbstractTens)

Extract the components of a tensor for new variances and/or in a new basis.

With the tensor alone, `components(t)` returns the components as stored, that
is in the tensor's **own** basis and variances: the rotated basis of a tensor
held in a rotated basis, not the canonical one. [`canonical_components`](@ref)`(t)`
gives the components in the canonical basis.

# Examples
```jldoctest
julia> ℬ = Basis(Sym[0 1 1; 1 0 1; 1 1 0]) ;

julia> TV = Tens(Tensor{1,3}(i->symbols(string("v", i), real = true)))
TensND.TensCanonical{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
 v₁
 v₂
 v₃
→ basis: 3×3 TensND.Id2{3, Sym{PythonCall.Py}}:
 1  ⋅  ⋅
 ⋅  1  ⋅
 ⋅  ⋅  1

julia> factor.(components(TV, ℬ, (:cont,)))
3-element Vector{Sym{PythonCall.Py}}:
 -(v1 - v2 - v3)/2
  (v1 - v2 + v3)/2
  (v1 + v2 - v3)/2

julia> components(TV, ℬ, (:cov,))
3-element Vector{Sym{PythonCall.Py}}:
 v₂ + v₃
 v₁ + v₃
 v₁ + v₂

julia> simplify.(components(TV, normalize(ℬ), (:cov,)))
3-element Vector{Sym{PythonCall.Py}}:
 sqrt(2)*(v2 + v3)/2
 sqrt(2)*(v1 + v3)/2
 sqrt(2)*(v1 + v2)/2

julia> TT = Tens(Tensor{2,3}((i,j)->symbols(string("t", i, j), real = true)))
TensND.TensCanonical{2, 3, Sym{PythonCall.Py}, Tensor{2, 3, Sym{PythonCall.Py}, 9}}
→ array: 3×3 Tensor{2, 3, Sym{PythonCall.Py}, 9}:
 t₁₁  t₁₂  t₁₃
 t₂₁  t₂₂  t₂₃
 t₃₁  t₃₂  t₃₃
→ basis: 3×3 TensND.Id2{3, Sym{PythonCall.Py}}:
 1  ⋅  ⋅
 ⋅  1  ⋅
 ⋅  ⋅  1

julia> components(TT, ℬ, (:cov,:cov))
3×3 Matrix{Sym{PythonCall.Py}}:
 t₂₂ + t₂₃ + t₃₂ + t₃₃  t₂₁ + t₂₃ + t₃₁ + t₃₃  t₂₁ + t₂₂ + t₃₁ + t₃₂
 t₁₂ + t₁₃ + t₃₂ + t₃₃  t₁₁ + t₁₃ + t₃₁ + t₃₃  t₁₁ + t₁₂ + t₃₁ + t₃₂
 t₁₂ + t₁₃ + t₂₂ + t₂₃  t₁₁ + t₁₃ + t₂₁ + t₂₃  t₁₁ + t₁₂ + t₂₁ + t₂₂

julia> factor.(components(TT, ℬ, (:cont,:cov)))
3×3 Matrix{Sym{PythonCall.Py}}:
 -(t12 + t13 - t22 - t23 - t32 - t33)/2  …  -(t11 + t12 - t21 - t22 - t31 - t32)/2
  (t12 + t13 - t22 - t23 + t32 + t33)/2      (t11 + t12 - t21 - t22 + t31 + t32)/2
  (t12 + t13 + t22 + t23 - t32 - t33)/2      (t11 + t12 + t21 + t22 - t31 - t32)/2
```
"""
components(t::TensOrthonormal, ::NTuple) = components(t)

function components(
        t::TensOrthogonal{order, dim, T},
        var::NTuple{order, Symbol},
    ) where {order, dim, T}
    if isequal(var, variance(t))
        return components(t)
    else
        m = Array(components(t))
        ℬ = basis(t)
        g_or_G = ntuple(i -> isequal(variance(t, i), var[i]) ? I : metric(ℬ, var[i]), order)
        for ind in CartesianIndices(m)
            m[ind] *= prod(ntuple(i -> g_or_G[i][ind[i], ind[i]], Val(order)))
        end
        return m
    end
end

for B in (AbstractBasis, OrthogonalBasis, OrthonormalBasis)
    @eval function components(
            t::TensOrthogonal{order, dim, T},
            ℬ::$B{dim},
            var::NTuple{order, Symbol},
        ) where {order, dim, T}
        if isequal(ℬ, basis(t))
            return components(t, var)
        else
            return components(TensOrthonormal(t), ℬ, var)
        end
    end
end

"""
    _components_eltype(T, bases...) -> Type

Element type of the components of a tensor of element type `T` written through
the given bases: wide enough for a `Float64` tensor in a basis of duals or
symbols, which converting back to `T` cannot hold. The conversion that follows
each contraction narrows the output of the contraction to this type.

The canonical basis imposes no type: its entries are exact zeros and ones,
which every number type represents. Without that exception, the default
`CanonicalBasis()` — of element type `Sym` — would turn every `Float64`
tensor written in it into a symbolic one.
"""
_components_eltype(::Type{T}, bases::AbstractBasis...) where {T} =
    promote_type(T, map(_entry_type, bases)...)

_entry_type(::CanonicalBasis) = Union{}
_entry_type(::AbstractBasis{dim, T}) where {dim, T} = T

function components(t::Tens{order, dim, T}, var::NTuple{order, Symbol}) where {order, dim, T}
    if isequal(var, variance(t))
        return components(t)
    else
        Tc = _components_eltype(T, basis(t))
        m = _narrow_eltype(Tc, Array(components(t)))
        for i in 1:order
            if !isequal(variance(t, i), var[i])
                m = _narrow_eltype(Tc, _contract_index(m, metric(basis(t), var[i]), i))
            end
        end
        return m
    end
end

function components(
        t::AbstractTens{order, dim, T},
        ℬ::AbstractBasis{dim},
        var::NTuple{order, Symbol},
    ) where {order, dim, T}
    if isequal(ℬ, basis(t))
        return components(t, var)
    else
        Tc = _components_eltype(T, basis(t), ℬ)
        m = _narrow_eltype(Tc, Array(components(t)))
        for i in 1:order
            # The matrix of the change for this index, from the variance it has
            # to the one asked: computed here rather than stored in a
            # `Dict{…, AbstractMatrix}`, whose abstract values every use read
            # at run time.
            c = transpose(basis_vectors(basis(t), invvar(variance(t, i)))) * basis_vectors(ℬ, var[i])
            if !isone(c)
                m = _narrow_eltype(Tc, _contract_index(m, c, i))
            end
        end
        return m
    end
end

# A tensor whose own basis is `ℬ` is a `TensOrthogonal`, served above: here
# the basis always changes.
function components(
        t::AbstractTens{order, dim, T},
        ℬ::OrthogonalBasis{dim},
        var::NTuple{order, Symbol},
    ) where {order, dim, T}
    m0 = components(t, relevant_OrthonormalBasis(ℬ))
    m = _narrow_eltype(_components_eltype(eltype(m0), ℬ), Array(m0))
    return _scale_by_variance!(m, var, ℬ.λ, inv.(ℬ.λ))
end

components(t::AbstractTens{order, dim, T}, ℬ::AbstractBasis{dim}) where {order, dim, T} =
    components(t, ℬ, variance(t))

components(t::AbstractTens{order, dim, T}, ℬ::OrthonormalBasis{dim}) where {order, dim, T} =
    components(t, ℬ, ntuple(_ -> :cont, Val(order)))

function components(
        t::TensOrthonormal{order, dim, T},
        ℬ::OrthonormalBasis{dim},
    ) where {order, dim, T}
    isequal(ℬ, basis(t)) && return components(t)
    return _as_array(_components_in_orthonormal(components(t), t, ℬ))
end

# The components of `t` in another orthonormal basis ℬ. With `R` the transpose
# of the change matrix `bb` (`bb[i, a] = eᵢ ⋅ e′ₐ`), they are `R ⋅ x ⋅ Rᵀ` at
# order 2 and `(R ⊠ R) ⊡ x ⊡ (Rᵀ ⊠ Rᵀ)` at order 4: Tensors.jl's static
# operations, about seven times faster than four contractions of an `Array`,
# and of a type known at compile time. The orders Tensors.jl has no type for
# keep the contractions.
function _components_in_orthonormal(
        x::Union{Vec{dim}, Tensor{2, dim}, SymmetricTensor{2, dim}, Tensor{4, dim}, SymmetricTensor{4, dim}},
        t::TensOrthonormal{order, dim, T},
        ℬ::OrthonormalBasis{dim},
    ) where {order, dim, T}
    Tc = _components_eltype(T, basis(t), ℬ)
    bb = transpose(basis_vectors(basis(t))) * basis_vectors(ℬ)
    return _rotate_components(x, Tensor{2, dim, Tc}(transpose(bb)))
end
function _components_in_orthonormal(
        x::AbstractArray, t::TensOrthonormal{order, dim, T}, ℬ::OrthonormalBasis{dim}
    ) where {order, dim, T}
    bb = transpose(basis_vectors(basis(t))) * basis_vectors(ℬ)
    Tc = _components_eltype(T, basis(t), ℬ)
    m = _narrow_eltype(Tc, Array(x))
    if !isone(bb)
        for i in 1:order
            m = _narrow_eltype(Tc, _contract_index(m, bb, i))
        end
    end
    return m
end

_rotate_components(x::Vec, R) = R ⋅ x
_rotate_components(x::Tensor{2}, R) = R ⋅ x ⋅ transpose(R)
_rotate_components(x::SymmetricTensor{2}, R) = Tensors.unsafe_symmetric(R ⋅ x ⋅ transpose(R))
_rotate_components(x::Tensor{4}, R) = otimesu(R, R) ⊡ x ⊡ otimesu(transpose(R), transpose(R))
_rotate_components(x::SymmetricTensor{4}, R) =
    Tensors.unsafe_symmetric(otimesu(R, R) ⊡ x ⊡ otimesu(transpose(R), transpose(R)))

# `components` has always returned a plain `Array` after a change of basis.
_as_array(x::Tensors.AbstractTensor) = Array(x)
_as_array(x::AbstractArray) = x

# The same change, kept in its Tensors.jl form: the type of the new tensor is
# then that of its storage, known at compile time.
function express(t::TensOrthonormal{order, dim}, ℬ::OrthonormalBasis{dim}) where {order, dim}
    isequal(ℬ, basis(t)) && return t
    return Tens(_components_in_orthonormal(components(t), t, ℬ), ℬ)
end
# Covariant and contravariant components coincide in an orthonormal basis.
express(t::TensOrthonormal{order, dim}, ℬ::OrthonormalBasis{dim}, ::NTuple{order, Symbol}) where {order, dim} =
    express(t, ℬ)

components(
    t::TensOrthonormal{order, dim, T},
    basis::OrthonormalBasis{dim},
    ::NTuple{order, Symbol},
) where {order, dim, T} = components(t, basis)

"""
    canonical_components(t::AbstractTens)

The components of `t` in the canonical basis, with its variances: the array
[`components`](@ref)`(t, ℬ)` gives in a basis `ℬ`, for the canonical one. The
tensor itself, re-expressed in that basis, is [`canonical`](@ref)`(t)`.
"""
canonical_components(t::AbstractTens) =
    components(t, CanonicalBasis{dimension(t), eltype(t)}(), variance(t))

canonical_components(t::TensOrthonormal) = components(t, CanonicalBasis{dimension(t), eltype(t)}())

"""
    express(t::AbstractTens{order,dim,T},ℬ::AbstractBasis{dim},var::NTuple{order,Symbol})
    express(t::AbstractTens{order,dim,T},ℬ::AbstractBasis{dim})
    express(t::AbstractTens{order,dim,T},var::NTuple{order,Symbol})

The same tensor, expressed in the basis `ℬ` and/or with the variances `var`: its
components are those [`components`](@ref) gives there, and the result is again a
tensor. [`canonical`](@ref)`(t)` expresses it in the canonical basis.

```jldoctest
julia> ℬ = Basis(Sym[0 1 1; 1 0 1; 1 1 0]) ;

julia> TV = Tens(Tensor{1,3}(i->symbols(string("v", i), real = true)))
TensND.TensCanonical{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
 v₁
 v₂
 v₃
→ basis: 3×3 TensND.Id2{3, Sym{PythonCall.Py}}:
 1  ⋅  ⋅
 ⋅  1  ⋅
 ⋅  ⋅  1

julia> factor.(components(TV, ℬ, (:cont,)))
3-element Vector{Sym{PythonCall.Py}}:
 -(v1 - v2 - v3)/2
  (v1 - v2 + v3)/2
  (v1 + v2 - v3)/2

julia> ℬ₀ = Basis(Sym[0 1 1; 1 0 1; 1 1 1]) ;

julia> TV0 = express(TV, ℬ₀)
Tens{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}, Basis{3, Sym}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
      v₂ + v₃
      v₁ + v₃
 v₁ + v₂ + v₃
→ basis: 3×3 Matrix{Sym}:
 0  1  1
 1  0  1
 1  1  1
→ var: (:cov,)
```
"""
function express(t::AbstractTens, ℬ::AbstractBasis, newvar::NTuple)
    if isequal(ℬ, basis(t)) && isequal(newvar, variance(t))
        return t
    else
        return Tens(_kept_symmetric(components(t), components(t, ℬ, newvar), newvar), ℬ, newvar)
    end
end

function express(t::AbstractTens, newbasis::AbstractBasis)
    if isequal(newbasis, basis(t))
        return t
    else
        return Tens(_kept_symmetric(components(t), components(t, newbasis, variance(t)), variance(t)), newbasis, variance(t))
    end
end

function express(t::AbstractTens, newvar::NTuple)
    if isequal(newvar, variance(t))
        return t
    else
        return Tens(_kept_symmetric(components(t), components(t, basis(t), newvar), newvar), basis(t), newvar)
    end
end

# A change of basis keeps the symmetry of a tensor stored symmetric, when both
# indices of each symmetric pair keep the same variance: the new components are
# symmetrized as the constructor symmetrizes them when they pass its test, but unconditionally. From a non-orthonormal basis the round-off of the new
# components grows with the conditioning of the basis, beyond the tolerance of
# `_store_symmetric`, and a minor-symmetric tensor came back in full storage,
# whose 9×9 inverse is singular (a dilute localization `inv(𝕀 + ℙ : δℂ)` failed
# in some bases). Exact element types are exact already and left as they are.
_kept_symmetric(source, c, var) = c
_kept_symmetric(::SymmetricTensor{2, dim}, c::AbstractArray{T, 2}, var) where {dim, T <: ApproxType} =
    var[1] == var[2] ? Tensors.symmetric(Tensor{2, dim}(c)) : c
_kept_symmetric(::SymmetricTensor{4, dim}, c::AbstractArray{T, 4}, var) where {dim, T <: ApproxType} =
    var[1] == var[2] && var[3] == var[4] ? Tensors.symmetric(Tensor{4, dim}(c)) : c

"""
    canonical(t::AbstractTens)

The same tensor, expressed in the canonical basis: [`express`](@ref)`(t, ℬ)` for
the canonical `ℬ`, its components being [`canonical_components`](@ref)`(t)`.
A `TensISO`, `TensTI`, `TensOrtho` or `TensCubic` has canonical components
already and is returned as it is, in its class.

```jldoctest
julia> ℬ = Basis(Sym[0 1 1; 1 0 1; 1 1 0]) ;

julia> TV = Tens(Tensor{1,3}(i->symbols(string("v", i), real = true)), ℬ)
Tens{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}, Basis{3, Sym}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
 v₁
 v₂
 v₃
→ basis: 3×3 Matrix{Sym}:
 0  1  1
 1  0  1
 1  1  0
→ var: (:cont,)

julia> TV0 = canonical(TV)
TensND.TensCanonical{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
 v₂ + v₃
 v₁ + v₃
 v₁ + v₂
→ basis: 3×3 TensND.Id2{3, Sym{PythonCall.Py}}:
 1  ⋅  ⋅
 ⋅  1  ⋅
 ⋅  ⋅  1
```
"""
canonical(t::AbstractTens) = express(t, CanonicalBasis{dimension(t), eltype(t)}())


for OP in (:(tsimplify), :(tfactor), :(tsubs), :(ttrigsimp), :(texpand_trig), :(tlimit))
    @eval $OP(t::Tensors.AllTensors{dim, T}, args...; kwargs...) where {dim, T <: Sym} =
        Tensors.get_base(typeof(t))($OP.(Tensors.get_data(t), args...; kwargs...))
    @eval $OP(t::AbstractTens{order, dim, T}, args...; kwargs...) where {order, dim, T <: Sym} =
        Tens($OP(components(t), args...; kwargs...), $OP(basis(t), args...; kwargs...), variance(t))
end
for OP in (:(tdiff),)
    @eval $OP(t::Tensors.AllTensors{dim, T}, args...; kwargs...) where {dim, T <: Sym} =
        Tensors.get_base(typeof(t))($OP.(Tensors.get_data(t), args...; kwargs...))
    @eval $OP(t::AbstractTens{order, dim, T}, args...; kwargs...) where {order, dim, T <: Sym} =
        Tens($OP(components(t), args...; kwargs...), basis(t), variance(t))
end
"""
    diff_with_basis(t::AbstractTens, args...; kwargs...)

Differentiate `t` **including its basis**, then re-express the result on the
original basis and variance.

This differs from [`∂`](@ref) applied componentwise: when the basis itself
depends on the differentiation variable — as a rotated or curvilinear frame does
— the derivative of the basis vectors contributes, and dropping it is the
classic way to lose the Christoffel terms.
"""
diff_with_basis(t::AbstractTens{order, dim, T}, args...; kwargs...) where {order, dim, T <: Sym} =
    express(Tens(diff(canonical_components(t), args...; kwargs...)), basis(t), variance(t))


for OP in (:(tsimplify), :(tsubs))
    @eval $OP(t::Tensors.AllTensors{dim, Num}, args...; kwargs...) where {dim} =
        Tensors.get_base(typeof(t))($OP.(Tensors.get_data(t), args...; kwargs...))
    @eval $OP(t::AbstractTens{order, dim, Num}, args...; kwargs...) where {order, dim} =
        Tens($OP(components(t), args...; kwargs...), $OP(basis(t), args...; kwargs...), variance(t))
end
for OP in (:(tdiff),)
    @eval $OP(t::Tensors.AllTensors{dim, Num}, args...; kwargs...) where {dim} =
        Tensors.get_base(typeof(t))($OP.(Tensors.get_data(t), args...; kwargs...))
    @eval $OP(t::AbstractTens{order, dim, Num}, args...; kwargs...) where {order, dim} =
        Tens($OP(components(t), args...; kwargs...), basis(t), variance(t))
end
diff_with_basis(t::AbstractTens{order, dim, Num}, args...; kwargs...) where {order, dim} =
    express(Tens(diff(canonical_components(t), args...; kwargs...)), basis(t), variance(t))


# ── The common basis of two operands, and equality ───────────────────────────

choose_best_basis(ℬ::AbstractBasis, ::AbstractBasis) = ℬ

choose_best_basis(ℬ::OrthonormalBasis, ::AbstractBasis) = ℬ
choose_best_basis(ℬ::OrthogonalBasis, ::AbstractBasis) = ℬ
choose_best_basis(::AbstractBasis, ℬ::OrthonormalBasis) = ℬ
choose_best_basis(::AbstractBasis, ℬ::OrthogonalBasis) = ℬ

choose_best_basis(::CanonicalBasis, ℬ::OrthonormalBasis) = ℬ
choose_best_basis(::CanonicalBasis, ℬ::OrthogonalBasis) = ℬ
choose_best_basis(ℬ::OrthonormalBasis, ::CanonicalBasis) = ℬ
choose_best_basis(ℬ::OrthogonalBasis, ::CanonicalBasis) = ℬ

choose_best_basis(::OrthonormalBasis, ℬ::OrthogonalBasis) = ℬ
choose_best_basis(ℬ::OrthogonalBasis, ::OrthonormalBasis) = ℬ
choose_best_basis(ℬ::CanonicalBasis, ::CanonicalBasis) = ℬ
choose_best_basis(ℬ::OrthonormalBasis, ::OrthonormalBasis) = ℬ
choose_best_basis(ℬ::OrthogonalBasis, ::OrthogonalBasis) = ℬ

function same_basis(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    ℬ = choose_best_basis(basis(t1), basis(t2))
    return express(t1, ℬ), express(t2, ℬ)
end

# Two tensors in the canonical basis are in the same basis already, whatever
# the element types of their two `CanonicalBasis` objects. The generic method
# would find so at run time, through `isequal`, but return a type it cannot
# infer, and every product of a dual tensor with a plain one paid a dynamic
# dispatch for it.
same_basis(t1::TensCanonical, t2::TensCanonical) = (t1, t2)

function same_basis_same_var(
        t1::AbstractTens{order1, dim},
        t2::AbstractTens{order2, dim},
    ) where {order1, order2, dim}
    ℬ = choose_best_basis(basis(t1), basis(t2))
    return express(t1, ℬ, variance(t1)), express(t2, ℬ, variance(t1))
end


# `==` compares tensors as mathematical objects, whatever the basis and the
# variances they are written in. `isequal` is structural — same variances, same
# basis, same components — so that it agrees with `hash`, as `Dict` and `Set`
# require: the basis-independent `isequal` held two tensors equal whose hashes,
# those of their components, differed.
for OP in (:(==), :(!=))
    @eval @inline function Base.$OP(
            t1::AbstractTens{order, dim},
            t2::AbstractTens{order, dim},
        ) where {order, dim}
        nt1, nt2 = same_basis_same_var(t1, t2)
        return $OP(components(nt1), components(nt2))
    end
end

Base.isequal(t1::AbstractTens, t2::AbstractTens) =
    isequal(_var_key(t1), _var_key(t2)) && isequal(basis(t1), basis(t2)) &&
    isequal(components(t1), components(t2))

Base.hash(t::AbstractTens, h::UInt) =
    hash(components(t), hash(basis(t), hash(_var_key(t), hash(0x5d3c2b7e1a4f6089, h))))

# In an orthonormal basis covariant and contravariant components coincide: the
# variances are then no part of what the tensor is.
_var_key(t::AbstractTens) = _var_key(basis(t), variance(t))
_var_key(::OrthonormalBasis, var) = nothing
_var_key(::AbstractBasis, var) = var

tens_basis(ℬ::AbstractBasis{dim, T}, i::Integer, ::Val{:cov}) where {dim, T} =
    Tens(_unit_components(Val(dim), T, i), ℬ, (:cont,))
tens_basis(ℬ::AbstractBasis{dim, T}, i::Integer, ::Val{:cont}) where {dim, T} =
    Tens(_unit_components(Val(dim), T, i), ℬ, (:cov,))

# The components of the `i`-th basis vector, in the storage `tensor_or_array`
# would choose (a `Vec` up to dimension 3) but built with their static size:
# from a `Vector`, the size is a run-time value, and so was the type of every
# basis vector, which cost a type instantiation and a dynamic dispatch per call.
_unit_components(::Val{dim}, ::Type{T}, i::Integer) where {dim, T} =
    dim ≤ 3 ? Vec{dim, T}(ntuple(j -> T(Int(j == i)), Val(dim))) : [T(Int(j == i)) for j in 1:dim]
"""
    tens_basis(ℬ::AbstractBasis, i::Integer, var = :cov) → AbstractTens{1}
    tens_basis(ℬ::AbstractBasis, var = :cov) → NTuple

The `i`-th basis vector of `ℬ` as a first-order tensor, or all of them as a
tuple. `var = :cov` gives the basis vectors `𝐞ᵢ`, `var = :cont` the dual
vectors `𝐞ⁱ`.
"""
tens_basis(ℬ::AbstractBasis, i::Integer, var::Symbol = :cov) = _by_variance(tens_basis, var, ℬ, i)
tens_basis(ℬ::AbstractBasis, var::Symbol = :cov) = _by_variance(tens_basis, var, ℬ)
tens_basis(ℬ::AbstractBasis{dim}, var::Val) where {dim} = ntuple(i -> tens_basis(ℬ, i, var), Val(dim))

export components, canonical_components, express, canonical
export diff_with_basis
export tens_basis
