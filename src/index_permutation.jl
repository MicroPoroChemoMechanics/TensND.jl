# ── Permutation of the indices of a tensor ──────────────────────────────────
#
# `permutedims(t, perm)` is the tensor whose index `k` is the index `perm[k]` of
# `t`, as for an array: the transposes are the permutations `(2, 1)`,
# `(3, 4, 1, 2)` (major) and `(2, 1, 4, 3)` (minor). The result is a tensor in
# the basis of `t`, each variance following its index. A structured tensor is
# kept in its class by the permutations of its symmetries and written in full
# by the others.

function _checked_perm(perm, order)
    length(perm) == order && isperm(perm) || throw(
        ArgumentError("permutedims: $perm is not a permutation of the $order indices of the tensor")
    )
    return ntuple(k -> Int(perm[k]), Val(order))
end

"""
    permutedims(t::AbstractTens, perm)

The tensor obtained by permuting the indices of `t`: its index `k` is the index
`perm[k]` of `t`, as `permutedims` of an array, in the same basis and with the
variances permuted alike. `permutedims(t, (2, 1))` is `transpose(t)` at order 2;
at order 4, `(3, 4, 1, 2)` is the major transpose and `(2, 1, 4, 3)` the minor
one.

A structured tensor (`TensISO`, `TensCubic`, `TensTI`, `TensOrtho`, the lazy
identity and zero) stays in its class under the permutations that its
symmetries allow, and is returned as a full tensor in the canonical basis under
the others.

# Examples
```jldoctest
julia> A = Tens(reshape(collect(1.0:81.0), 3, 3, 3, 3));

julia> permutedims(A, (3, 4, 1, 2)) == transpose(A)
true

julia> C = TensISO{3}(3.0, 2.0);

julia> permutedims(C, (2, 1, 3, 4)) === C   # a minor symmetry of the class
true

julia> permutedims(C, (1, 3, 2, 4)) isa TensISO   # the pairs are mixed: full tensor
false
```

See also [`majortranspose`](@ref), [`minortranspose`](@ref).
"""
function Base.permutedims(t::TensArray{order}, perm) where {order}
    p = _checked_perm(perm, order)
    v = variance(t)
    return Tens(permutedims(_dense(components(t)), p), basis(t), ntuple(k -> v[p[k]], Val(order)))
end

Base.permutedims(t::TensOrthonormal{order}, perm) where {order} =
    Tens(permutedims(_dense(components(t)), _checked_perm(perm, order)), basis(t))

_full_canonical(t::AbstractTens) = Tens(canonical_components(t))

# Order 2: the identity or the transpose, which every structured class holds.
function Base.permutedims(t::Union{TensISO{2}, TensTI{2}, TensOrtho{2}, _LazyTens{2}}, perm)
    p = _checked_perm(perm, 2)
    return p == (1, 2) ? t : transpose(t)
end

# Order 4, with the minor symmetries: the permutations that keep each pair
# together are the identity (pairs in place) or the major transpose (pairs
# exchanged); any other one mixes the pairs and leaves the class. The test is on
# the value of the permutation, hence at run time.
function Base.permutedims(t::Union{_MinorSymmetricStructured, TensZero{4}, TensIdentity{4, <:Any, <:Any, :sym}}, perm)
    p = _checked_perm(perm, 4)
    p[1] ≤ 2 && p[2] ≤ 2 && return t
    p[1] ≥ 3 && p[2] ≥ 3 && return transpose(t)
    return permutedims(_full_canonical(t), p)
end

# 𝕀ᶠ = δᵢₖδⱼₗ has the major symmetry and is its own minor transpose, and no
# minor symmetry on a single pair.
function Base.permutedims(t::TensIdentity{4, <:Any, <:Any, :full}, perm)
    p = _checked_perm(perm, 4)
    p in ((1, 2, 3, 4), (2, 1, 4, 3), (3, 4, 1, 2), (4, 3, 2, 1)) && return t
    return permutedims(_full_canonical(t), p)
end
