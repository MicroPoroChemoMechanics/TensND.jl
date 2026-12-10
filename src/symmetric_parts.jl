# =============================================================================
#  symmetric_parts.jl — the symmetric and skew parts of TensND tensors:
#  `Tensors.symmetric` and `Tensors.skew` at order 2, the major parts
#  (`majorsymmetric`, `majorskew`) and the minor parts of each pair of indices
#  or of both (`minorsymmetric`, `minorskew`) at order 4, the symmetry class
#  kept where the class allows it; the Hermitian and skew-Hermitian parts
#  (`hermitianpart`, `skewhermitianpart`) of complex tensors of order 2 and 4,
#  which reduce to the symmetric and skew parts on real components. A general tensor stays in its basis, the
#  exchanged indices written first with the same variance, since a transpose
#  pairs components of the same variance only.
# =============================================================================

Tensors.majorsymmetric(t::Union{TensISO{4}, TensCubic, TensOrtho{4, 3, <:Any, 9}, TensOrtho{4, 2, <:Any, 4}}) = t
# The symmetric part of the normal block, the nine-constant form on the same frame.
function Tensors.majorsymmetric(t::TensOrtho{4, 3, <:Any, 12})
    C11, C22, C33, C12, C13, C23, C44, C55, C66, C21, C31, C32 = coefficients(t)
    return _rebuild(t, (C11, C22, C33, (C12 + C21) / 2, (C13 + C31) / 2, (C23 + C32) / 2, C44, C55, C66))
end
function Tensors.majorsymmetric(t::TensOrtho{4, 2, T, 5}) where {T}
    C11, C22, C12, C66, C21 = coefficients(t)
    return TensOrtho{4, 2, T}((C11, C22, (C12 + C21) / 2, C66), frame(t))
end
Tensors.majorsymmetric(t::TensTI{4, T, 5}) where {T} = t
# In the Walpole basis the major transpose swaps ℓ₃ and ℓ₄ and changes the sign
# of ℓ₇ and ℓ₈, the major-antisymmetric generators of the six- and
# eight-parameter forms: the major-symmetric part is the five-parameter tensor.
function Tensors.majorsymmetric(t::TensTI{4, T}) where {T}
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, _, _ = walpole_coeffs(t, Val(8))
    return TensTI{4, T, 5}((ℓ₁, ℓ₂, (ℓ₃ + ℓ₄) / 2, ℓ₅, ℓ₆), axis(t))
end

"""
    Tensors.majorsymmetric(t::AbstractTens{4}) -> AbstractTens{4}

Major-symmetric part ``\\tfrac12(t_{ijkl} + t_{klij})`` of a fourth-order
tensor, a method of the `Tensors.jl` function.

The symmetry class is kept: an isotropic, cubic or nine-constant orthotropic
tensor is its own major-symmetric part, a twelve-constant orthotropic one (a
product of orthotropic tensors lands there) returns the nine-constant form on
the same frame, and a transversely isotropic tensor in the six- or
eight-parameter Walpole form (a product of TI tensors lands there) returns the
five-parameter form about the same axis. A general tensor stays in its basis;
in a basis that is not orthonormal, the transpose pairs components of the same
variance, so they are first written with the variance of the first pair on the
second as well.

See also `Tensors.symmetric` for a second-order tensor.
"""
function Tensors.majorsymmetric(t::AbstractTens{4})
    v = variance(t)
    w = (v[1], v[2], v[1], v[2])
    A = components(t, w)
    return Tens((A + permutedims(A, (3, 4, 1, 2))) / 2, basis(t), w)
end

# Every structured fourth-order tensor has the minor symmetries.
Tensors.minorsymmetric(t::Union{TensISO{4}, TensTI{4}, TensOrtho{4}, TensCubic}) = t

"""
    Tensors.minorsymmetric(t::AbstractTens{4}) -> AbstractTens{4}

Minor-symmetric part ``\\tfrac14(t_{ijkl} + t_{jikl} + t_{ijlk} + t_{jilk})`` of a
fourth-order tensor, a method of the `Tensors.jl` function. A structured tensor
(isotropic, transversely isotropic, orthotropic, cubic) is its own minor-symmetric
part; a general tensor stays in its basis, stored symmetric. In a basis that is
not orthonormal, the transposed indices are first given the same variance, that
of the first index of each pair.

For instance, the half sum ``\\tfrac12\\bigl((\\underline{a}\\otimes\\underline{a})
\\stackrel{s}{\\boxtimes}\\boldsymbol{N} + \\boldsymbol{N}\\stackrel{s}{\\boxtimes}
(\\underline{a}\\otimes\\underline{a})\\bigr)``, that is
``\\underline{a}\\stackrel{s}{\\otimes}\\boldsymbol{N}\\stackrel{s}{\\otimes}\\underline{a}``
for a symmetric ``\\boldsymbol{N}``, is `minorsymmetric((a ⊗ a) ⊠ˢ N)`: one product
instead of two.

See also `Tensors.majorsymmetric`.
"""
function Tensors.minorsymmetric(t::AbstractTens{4})
    v = variance(t)
    w = (v[1], v[1], v[3], v[3])
    return Tens(_minorsymmetric(components(t, w)), basis(t), w)
end
_minorsymmetric(A::Tensors.SymmetricTensor{4}) = A
_minorsymmetric(A::Tensors.Tensor{4}) = Tensors.minorsymmetric(A)
_minorsymmetric(A::AbstractArray{T, 4}) where {T} =
    ((A + permutedims(A, (2, 1, 3, 4))) + (permutedims(A, (1, 2, 4, 3)) + permutedims(A, (2, 1, 4, 3)))) / 4

Tensors.symmetric(t::TensISO{2}) = t
Tensors.symmetric(t::TensOrtho{2}) = t
Tensors.symmetric(t::TensTI{2, T, 2}) where {T} = t
# a·𝟏ₜ + b·n⊗n + c·w: the skew in-plane part c·w goes.
function Tensors.symmetric(t::TensTI{2, T, 3}) where {T}
    a, b, _ = coefficients(t)
    return TensTI{2}(a, b, axis(t))
end

"""
    Tensors.symmetric(t::AbstractTens{2}) -> AbstractTens{2}

Symmetric part ``\\tfrac12(t_{ij} + t_{ji})`` of a second-order tensor, a
method of the `Tensors.jl` function. An isotropic or transversely isotropic
tensor keeps its class (the skew part `c·w` of a three-parameter `TensTI{2}`
goes); a general one stays in its basis, its components written with one
variance before transposing.
"""
function Tensors.symmetric(t::AbstractTens{2})
    v = variance(t)
    w = (v[1], v[1])
    A = components(t, w)
    return Tens((A + transpose(A)) / 2, basis(t), w)
end

# The skew part of a structured order-2 tensor is the remainder of its symmetric
# part, so that the class is kept: zero for an isotropic, orthotropic or
# two-parameter transversely isotropic tensor, `c·w` for the three-parameter one.
Tensors.skew(t::Union{TensISO{2}, TensOrtho{2}, TensTI{2}}) = t - Tensors.symmetric(t)

"""
    Tensors.skew(t::AbstractTens{2}) -> AbstractTens{2}

Skew (antisymmetric) part ``\\tfrac12(t_{ij} - t_{ji})`` of a second-order
tensor, a method of the `Tensors.jl` function, so that
`t == symmetric(t) + skew(t)`. A structured tensor keeps its class; a general
one stays in its basis, its components written with one variance before
transposing. Applied to the gradient of a displacement it is the tensor of
infinitesimal rotation, see [`skewgrad`](@ref).
"""
function Tensors.skew(t::AbstractTens{2})
    v = variance(t)
    w = (v[1], v[1])
    A = components(t, w)
    return Tens((A - transpose(A)) / 2, basis(t), w)
end

# Every structured fourth-order tensor has the minor symmetries, and the
# isotropic, cubic and nine-constant orthotropic ones the major symmetry too.
const _MinorSymmetricStructured = Union{TensISO{4}, TensTI{4}, TensOrtho{4}, TensCubic}

majorskew(t::Union{TensISO{4}, TensCubic, TensOrtho{4, 3, <:Any, 9}, TensOrtho{4, 2, <:Any, 4}}) = zero(t)
# The other structured forms: the remainder of the major-symmetric part, in the
# class of the tensor (the twelve-constant orthotropic form, the six- or
# eight-parameter Walpole form).
majorskew(t::Union{TensOrtho{4}, TensTI{4}}) = t - Tensors.majorsymmetric(t)

"""
    majorskew(t::AbstractTens{4}) -> AbstractTens{4}

Major-skew part ``\\tfrac12(t_{ijkl} - t_{klij})`` of a fourth-order tensor,
so that `t == majorsymmetric(t) + majorskew(t)`. A structured tensor keeps its
class (zero for an isotropic, cubic or nine-constant orthotropic one); a general
one stays in its basis, the components of the second pair first written with
the variances of the first.

See also `Tensors.majorsymmetric`, [`minorskew`](@ref).
"""
function majorskew(t::AbstractTens{4})
    v = variance(t)
    w = (v[1], v[2], v[1], v[2])
    A = components(t, w)
    return Tens((A - permutedims(A, (3, 4, 1, 2))) / 2, basis(t), w)
end

# The pair `p` (1 for `ij`, 2 for `kl`) of a fourth-order tensor: its two
# variances made equal, and the permutation that exchanges its two indices.
_pair_var(v, ::Val{1}) = (v[1], v[1], v[3], v[4])
_pair_var(v, ::Val{2}) = (v[1], v[2], v[3], v[3])
_pair_perm(::Val{1}) = (2, 1, 3, 4)
_pair_perm(::Val{2}) = (1, 2, 4, 3)

# `½(t ± t transposed on the pair p)`: `s = +1` for the symmetric part, `-1` for
# the skew one.
function _pair_part(t::AbstractTens{4}, p::Val, s)
    w = _pair_var(variance(t), p)
    A = components(t, w)
    return Tens((A + s * permutedims(A, _pair_perm(p))) / 2, basis(t), w)
end

# One pair or the other, a single signature for both, so that the structured
# methods are more specific than the general ones on the first argument alone.
const _Pair = Union{Val{1}, Val{2}}

Tensors.minorsymmetric(t::_MinorSymmetricStructured, ::_Pair) = t
Tensors.minortranspose(t::_MinorSymmetricStructured) = t
minorskew(t::_MinorSymmetricStructured) = zero(t)
minorskew(t::_MinorSymmetricStructured, ::_Pair) = zero(t)

"""
    minorskew(t::AbstractTens{4}, Val(p)) -> AbstractTens{4}
    minorskew(t::AbstractTens{4}) -> AbstractTens{4}
    Tensors.minorsymmetric(t::AbstractTens{4}, Val(p)) -> AbstractTens{4}

Symmetric and skew parts of a fourth-order tensor on one pair of its indices,
`p = 1` for ``ij`` and `p = 2` for ``kl``:

    minorsymmetric(t, Val(1)) = ½(tᵢⱼₖₗ + tⱼᵢₖₗ),   minorskew(t, Val(1)) = ½(tᵢⱼₖₗ − tⱼᵢₖₗ),

and likewise on ``kl``. Without a pair, `minorskew(t)` is skew on both,
``\\tfrac14(t_{ijkl} - t_{jikl} - t_{ijlk} + t_{jilk})``, as
`Tensors.minorsymmetric(t)` is symmetric on both. The four parts

    minorsymmetric(t),
    minorskew(minorsymmetric(t, Val(1)), Val(2)),
    minorsymmetric(minorskew(t, Val(1)), Val(2)),
    minorskew(t)

sum to `t`. A structured tensor (isotropic, transversely isotropic,
orthotropic, cubic) has the minor symmetries: it is its own symmetric part and
its skew parts vanish.

See also `Tensors.majorsymmetric`, [`majorskew`](@ref).
"""
minorskew(t::AbstractTens{4}, p::_Pair) = _pair_part(t, p, -1)
minorskew(t::AbstractTens{4}) = minorskew(minorskew(t, Val(1)), Val(2))

"""
    Tensors.minorsymmetric(t::AbstractTens{4}, Val(p)) -> AbstractTens{4}

Symmetric part ``\\tfrac12(t_{ijkl} + t_{jikl})`` (`p = 1`) or
``\\tfrac12(t_{ijkl} + t_{ijlk})`` (`p = 2`) of a fourth-order tensor on one
pair of its indices; see [`minorskew`](@ref) for the decomposition into four
parts.
"""
Tensors.minorsymmetric(t::AbstractTens{4}, p::_Pair) = _pair_part(t, p, 1)

# The parts that are methods of Tensors.jl's functions are exported with the
# others, so that `using TensND` alone reaches all of them.
export symmetric, skew, majorsymmetric, majorskew, minorsymmetric, minorskew

# ── Hermitian parts ───────────────────────────────────────────────────────────

# The adjoint of a tensor of order 2 or 4: the conjugate of its transpose, major
# at order 4, in the class of the tensor.
_hermitian_adjoint(t::AbstractTens) = conj(transpose(t))

"""
    hermitianpart(t::AbstractTens{2})
    hermitianpart(t::AbstractTens{4})

The Hermitian part ``\\tfrac12(t + \\bar t^{\\!T})`` of a tensor of order 2,
or ``\\tfrac12(t_{ijkl} + \\bar t_{klij})`` of a tensor of order 4 (the adjoint of
the linear map ``\\boldsymbol{\\varepsilon} \\mapsto t:\\boldsymbol{\\varepsilon}`` for the Hermitian form
[`inner`](@ref)), a method of the `LinearAlgebra` function. The symmetry class is
kept. On real components it is `symmetric(t)` or `majorsymmetric(t)`.

A complex modulus ``C = C' + \\mathrm i\\,C''`` with ``C'`` and ``C''`` real and
major-symmetric has the Hermitian part ``C'`` and the skew-Hermitian part
``\\mathrm i\\,C''`` ([`skewhermitianpart`](@ref)).

# Examples
```jldoctest
julia> C = TensISO{3}(3.0 + 0.2im, 2.0 + 0.1im);

julia> hermitianpart(C) == TensISO{3}(3.0 + 0.0im, 2.0 + 0.0im)
true
```
"""
LinearAlgebra.hermitianpart(t::AbstractTens{2}) = (t + _hermitian_adjoint(t)) / 2
LinearAlgebra.hermitianpart(t::AbstractTens{4}) = (t + _hermitian_adjoint(t)) / 2
LinearAlgebra.hermitianpart(t::AbstractTens{2, <:Any, <:Real}) = Tensors.symmetric(t)
LinearAlgebra.hermitianpart(t::AbstractTens{4, <:Any, <:Real}) = Tensors.majorsymmetric(t)

"""
    skewhermitianpart(t::AbstractTens{2})
    skewhermitianpart(t::AbstractTens{4})

The skew-Hermitian part ``\\tfrac12(t - \\bar t^{\\!T})`` of a tensor of
order 2, or ``\\tfrac12(t_{ijkl} - \\bar t_{klij})`` of order 4, so that
`t == hermitianpart(t) + skewhermitianpart(t)`. The symmetry class is kept. On real
components it is `skew(t)` or `majorskew(t)`.
"""
skewhermitianpart(t::AbstractTens{2}) = (t - _hermitian_adjoint(t)) / 2
skewhermitianpart(t::AbstractTens{4}) = (t - _hermitian_adjoint(t)) / 2
skewhermitianpart(t::AbstractTens{2, <:Any, <:Real}) = Tensors.skew(t)
skewhermitianpart(t::AbstractTens{4, <:Any, <:Real}) = majorskew(t)

export hermitianpart, skewhermitianpart
