##############################################################################
# TensTI{4,T,8} — full axially-invariant (azimuthal-average) 4th-order space #
# TensTI{2,T,3} — full axially-invariant 2nd-order space                     #
##############################################################################
#
# The space of minor-symmetric 4th-order tensors invariant under all rotations
# about an axis n is EIGHT-dimensional — it is the commutant of the SO(2)
# action on the 6-dim Kelvin-Mandel space, which decomposes into
#
#   m=0 (invariants)      : {ε_nn-axial, ε-in-plane-spherical} → full 2×2 block
#                            (4 parameters: ℓ₁, ℓ₂, ℓ₃, ℓ₄ — Walpole W₁..W₄)
#   m=1 (axial shears)    : commutant ≅ ℂ → z₁ = ℓ₆ + i ℓ₇
#   m=2 (in-plane devia.) : commutant ≅ ℂ → z₂ = ℓ₅ + i ℓ₈
#
# The two extra generators beyond the classical Walpole basis are the
# antisymmetric (major-antisymmetric) couplings that appear e.g. in the exact
# azimuthal average of strain-concentration tensors:
#
#   W₇[i,j,k,l] = −(1/2)( w[i,k]nₙ[j,l] + w[i,l]nₙ[j,k]
#                        + w[j,k]nₙ[i,l] + w[j,l]nₙ[i,k] )
#   W₈[i,j,k,l] = +(1/4)( w[i,k]nT[j,l] + w[i,l]nT[j,k]
#                        + w[j,k]nT[i,l] + w[j,l]nT[i,k] )
#
# where w is the in-plane rotation generator w·p = n × p (w[i,j] = ε[i,k,j]n[k],
# odd in n).  In the Kelvin-Mandel frame with n = e₃ (ordering 11,22,33,23,13,12):
#
#   W₇ : M₄₅ = −1, M₅₄ = +1                       (m=1 antisymmetric coupling)
#   W₈ : M₆₁ = +1/√2, M₆₂ = −1/√2, M₁₆ = −1/√2, M₂₆ = +1/√2   (m=2)
#
# Because the 8-dim space is a commutant ALGEBRA, it is closed under double
# contraction and inversion, with the cheap product rule
#
#   block 2×2 :  [[ℓ₁,ℓ₃],[ℓ₄,ℓ₂]]  → matrix product / matrix inverse
#   z₁ = ℓ₆ + i ℓ₇                   → complex product / complex inverse
#   z₂ = ℓ₅ + i ℓ₈                   → complex product / complex inverse
#
# W₇ and W₈ annihilate, under double contraction, exactly those 2nd-order
# tensors that are themselves axially invariant about n — i.e. of the form
# a·nT + b·nₙ. (They do NOT annihilate a general symmetric 2nd-order tensor:
# W₇ maps the (23,13) axial-shear pair onto itself rotated by a quarter turn,
# and W₈ does the same for the (11-22, 12) in-plane deviatoric pair. Both
# results are symmetric and generally nonzero.)
#
# That weaker statement is all the ℓ₁..ℓ₄-based rules need, since those concern
# contraction with nT and nₙ; they therefore remain valid for N=8. Contraction
# with a *general* symmetric 2nd-order tensor does pick up ℓ₇ and ℓ₈, and the
# N=8 `dcontract` methods account for them — verified against the generic dense
# route in `test/test_tens_anisotropic.jl`.
#
# Similarly, the space of 2nd-order tensors invariant under rotations about n
# is THREE-dimensional: a·nT + b·nₙ + c·w (the antisymmetric in-plane part c·w
# is what a plain symmetric TI parametrization cannot represent).
# ─────────────────────────────────────────────────────────────────────────────

# ── Constructors ─────────────────────────────────────────────────────────────

# TensTI{4}(ℓ₁,…,ℓ₈, n) → TensTI{4, T, 8}
# Full axially-invariant 4th-order tensor (see block comment above).
function TensTI{4}(ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈, n)
    T = sqrt2_eltype(
        promote_type(
            typeof(ℓ₁), typeof(ℓ₂), typeof(ℓ₃), typeof(ℓ₄),
            typeof(ℓ₅), typeof(ℓ₆), typeof(ℓ₇), typeof(ℓ₈), eltype_of(n)
        )
    )
    nv = _extract_vec(n)
    return TensTI{4, T, 8}(
        (T(ℓ₁), T(ℓ₂), T(ℓ₃), T(ℓ₄), T(ℓ₅), T(ℓ₆), T(ℓ₇), T(ℓ₈)),
        (T(nv[1]), T(nv[2]), T(nv[3]))
    )
end

# TensTI{2}(a, b, c, n) → TensTI{2, T, 3}
# Full axially-invariant 2nd-order tensor a·nT + b·nₙ + c·w.
function TensTI{2}(a, b, c, n)
    T = promote_type(typeof(a), typeof(b), typeof(c), eltype_of(n))
    nv = _extract_vec(n)
    return TensTI{2, T, 3}((T(a), T(b), T(c)), (T(nv[1]), T(nv[2]), T(nv[3])))
end

"""
    tens_W7(n) → TensTI{4, T, 8}   (m=1 antisymmetric generator)
"""
tens_W7(n) = TensTI{4}(
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)),
    zero(eltype_of(n)), zero(eltype_of(n)), one(eltype_of(n)), zero(eltype_of(n)), n
)

"""
    tens_W8(n) → TensTI{4, T, 8}   (m=2 antisymmetric generator)
"""
tens_W8(n) = TensTI{4}(
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)),
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)), one(eltype_of(n)), n
)

# ── Accessors ────────────────────────────────────────────────────────────────

# For N=8, `walpole_coeffs(t)` returns the six Walpole coefficients (dropping ℓ₇, ℓ₈).
# This keeps every ℓ₁..ℓ₄-based 4th⊡2nd contraction rule valid (W₅..W₈
# annihilate symmetric 2nd-order tensors); use `walpole_coeffs(t, Val(8))` when the
# antisymmetric couplings matter.
walpole_coeffs(t::TensTI{4, T, 8}) where {T} =
    (t.data[1], t.data[2], t.data[3], t.data[4], t.data[5], t.data[6])

walpole_coeffs(t::TensTI{4}, ::Val{5}) = coefficients(_major_symmetric_five(t))

# The eight coefficients on the full axially invariant basis {W₁, …, W₈}: the
# couplings ℓ₇ and ℓ₈ vanish for a tensor stored on five or six.
walpole_coeffs(t::TensTI{4, T, 5}, ::Val{8}) where {T} =
    (t.data[1], t.data[2], t.data[3], t.data[3], t.data[4], t.data[5], zero(T), zero(T))
walpole_coeffs(t::TensTI{4, T, 6}, ::Val{8}) where {T} =
    (t.data[1], t.data[2], t.data[3], t.data[4], t.data[5], t.data[6], zero(T), zero(T))
walpole_coeffs(t::TensTI{4, T, 8}, ::Val{8}) where {T} = t.data

"""
    _lift_walpole_N8(A::TensTI{4, T, N}) → TensTI{4, T, 8}

Lift a Walpole tensor (`N=5` or `N=6`) to the full axially-invariant `N=8`
form with vanishing antisymmetric couplings.
"""
_lift_walpole_N8(A::TensTI{4, T, 5}) where {T} = TensTI{4, T, 8}(walpole_coeffs(A, Val(8)), axis(A))
_lift_walpole_N8(A::TensTI{4, T, 6}) where {T} = TensTI{4, T, 8}(walpole_coeffs(A, Val(8)), axis(A))

# ── Major transpose ───────────────────────────────────────────────────────────
#
# `tᵀ_ijkl = t_klij` (order 4), `tᵀ_ij = t_ji` (order 2), shape kept: in the
# Walpole basis the transpose swaps ℓ₃ and ℓ₄ and changes the sign of the
# major-antisymmetric ℓ₇, ℓ₈; at order 2 it changes the sign of the skew c·w.
# The symmetric shapes are their own transposes.

@inline Base.transpose(A::Union{TensTI{2, <:Any, 2}, TensTI{4, <:Any, 5}}) = A
@inline function Base.transpose(A::TensTI{4, <:Any, 6})
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆ = coefficients(A)
    return _rebuild(A, (ℓ₁, ℓ₂, ℓ₄, ℓ₃, ℓ₅, ℓ₆))
end
@inline function Base.transpose(A::TensTI{4, <:Any, 8})
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈ = coefficients(A)
    return _rebuild(A, (ℓ₁, ℓ₂, ℓ₄, ℓ₃, ℓ₅, ℓ₆, -ℓ₇, -ℓ₈))
end
@inline function Base.transpose(A::TensTI{2, <:Any, 3})
    a, b, c = coefficients(A)
    return _rebuild(A, (a, b, -c))
end
@inline Base.adjoint(A::TensTI) = transpose(conj(A))
_lift_walpole_N8(A::TensTI{4, T, 8}) where {T} = A

# Lift a 2nd-order symmetric TI (N=2) to the full axially-invariant N=3 form.
_lift_ti2_N3(A::TensTI{2, T, 2}) where {T} =
    TensTI{2, T, 3}((A.data[1], A.data[2], zero(T)), axis(A))
_lift_ti2_N3(A::TensTI{2, T, 3}) where {T} = A

# ── components ────────────────────────────────────────────────────────────────

# `[n]ₓ`, the matrix of `p ↦ n × p`: the in-plane rotation generator of a TI
# tensor about `n` (`transpose`-free, so a symbolic axis is not conjugated).
@inline function _cross_matrix(n::NTuple{3, T}) where {T}
    n₁, n₂, n₃ = n
    return @SMatrix [zero(T) -n₃ n₂; n₃ zero(T) -n₁; -n₂ n₁ zero(T)]
end

function components(t::TensTI{4, T, 8}) where {T}
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈ = t.data
    n = t.n
    sq2 = sqrt(T(2))
    δ(i, j) = i == j ? one(T) : zero(T)
    nn(i, j) = n[i] * n[j]
    nT(i, j) = δ(i, j) - nn(i, j)
    # In-plane rotation generator w·p = n × p  (odd in n)
    W = _cross_matrix(n)
    w(i, j) = W[i, j]
    result = Array{T, 4}(undef, 3, 3, 3, 3)
    # Fill the canonical (i ≤ j, k ≤ l) entries only, then mirror — this keeps
    # the minor symmetry EXACT in floating point (summation order would
    # otherwise differ between mirrored entries, breaking the
    # `tensor_or_array` SymmetricTensor detection and the 6×6 Mandel routes).
    for i in 1:3, j in i:3, k in 1:3, l in k:3
        W1 = nn(i, j) * nn(k, l)
        W2 = nT(i, j) * nT(k, l) / 2
        W3 = nn(i, j) * nT(k, l) / sq2
        W4 = nT(i, j) * nn(k, l) / sq2
        W5 = (nT(i, k) * nT(j, l) + nT(i, l) * nT(j, k)) / 2 - nT(i, j) * nT(k, l) / 2
        W6 = (nT(i, k) * nn(j, l) + nT(i, l) * nn(j, k) + nn(i, k) * nT(j, l) + nn(i, l) * nT(j, k)) / 2
        W7 = -(w(i, k) * nn(j, l) + w(i, l) * nn(j, k) + w(j, k) * nn(i, l) + w(j, l) * nn(i, k)) / 2
        W8 = (w(i, k) * nT(j, l) + w(i, l) * nT(j, k) + w(j, k) * nT(i, l) + w(j, l) * nT(i, k)) / 4
        val =
            ℓ₁ * W1 + ℓ₂ * W2 + ℓ₃ * W3 + ℓ₄ * W4 +
            ℓ₅ * W5 + ℓ₆ * W6 + ℓ₇ * W7 + ℓ₈ * W8
        result[i, j, k, l] = val
        result[j, i, k, l] = val
        result[i, j, l, k] = val
        result[j, i, l, k] = val
    end
    return result
end

# Canonicalizes (i,j) and (k,l) before evaluating — mirrors `components`'s own
# canonical-fill-then-mirror strategy, so `getindex` matches it bit-for-bit
# (the W7/W8 sums are not literally invariant to summation order under an
# (i,j) or (k,l) swap, unlike the simple products in W1-W4).
function Base.getindex(t::TensTI{4, T, 8}, i::Integer, j::Integer, k::Integer, l::Integer) where {T}
    ii, jj = i <= j ? (i, j) : (j, i)
    kk, ll = k <= l ? (k, l) : (l, k)
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈ = t.data
    n = t.n
    sq2 = sqrt(T(2))
    δ(a, b) = a == b ? one(T) : zero(T)
    nn(a, b) = n[a] * n[b]
    nT(a, b) = δ(a, b) - nn(a, b)
    W = _cross_matrix(n)
    w(a, b) = W[a, b]
    W1 = nn(ii, jj) * nn(kk, ll)
    W2 = nT(ii, jj) * nT(kk, ll) / 2
    W3 = nn(ii, jj) * nT(kk, ll) / sq2
    W4 = nT(ii, jj) * nn(kk, ll) / sq2
    W5 = (nT(ii, kk) * nT(jj, ll) + nT(ii, ll) * nT(jj, kk)) / 2 - nT(ii, jj) * nT(kk, ll) / 2
    W6 = (nT(ii, kk) * nn(jj, ll) + nT(ii, ll) * nn(jj, kk) + nn(ii, kk) * nT(jj, ll) + nn(ii, ll) * nT(jj, kk)) / 2
    W7 = -(w(ii, kk) * nn(jj, ll) + w(ii, ll) * nn(jj, kk) + w(jj, kk) * nn(ii, ll) + w(jj, ll) * nn(ii, kk)) / 2
    W8 = (w(ii, kk) * nT(jj, ll) + w(ii, ll) * nT(jj, kk) + w(jj, kk) * nT(ii, ll) + w(jj, ll) * nT(ii, kk)) / 4
    return ℓ₁ * W1 + ℓ₂ * W2 + ℓ₃ * W3 + ℓ₄ * W4 + ℓ₅ * W5 + ℓ₆ * W6 + ℓ₇ * W7 + ℓ₈ * W8
end

function components(t::TensTI{2, T, 3}) where {T}
    a, b, c = t.data
    n = SVector(t.n)
    nn = n * transpose(n)
    return copyto!(Matrix{T}(undef, 3, 3), a * (I - nn) + b * nn + c * _cross_matrix(t.n))
end

function Base.getindex(t::TensTI{2, T, 3}, i::Integer, j::Integer) where {T}
    a, b, c = t.data
    n = t.n
    δij = i == j ? one(T) : zero(T)
    wij = _cross_matrix(n)[i, j]
    nnij = n[i] * n[j]
    return a * (δij - nnij) + b * nnij + c * wij
end

# ── Symmetry queries ─────────────────────────────────────────────────────────

LinearAlgebra.issymmetric(t::TensTI{4, T, 8}) where {T} =
    isequal(t.data[3], t.data[4]) && iszero(t.data[7]) && iszero(t.data[8])
Tensors.ismajorsymmetric(t::TensTI{4, T, 8}) where {T} = issymmetric(t)
LinearAlgebra.issymmetric(t::TensTI{2, T, 3}) where {T} = iszero(t.data[3])

LinearAlgebra.tr(t::TensTI{2, T, 3}) where {T} = 2 * t.data[1] + t.data[2]

# ── Double contraction (commutant-algebra product rule) ──────────────────────

"""
    dcontract(A::TensTI{4,T,8}, B::TensTI{4,T,8}) → TensTI{4, T, 8}

Closed product rule in the 8-dim commutant algebra:
2×2 block product for (ℓ₁..ℓ₄), complex products for z₁ = ℓ₆ + iℓ₇ (m=1)
and z₂ = ℓ₅ + iℓ₈ (m=2).
"""
function Tensors.dcontract(A::TensTI{4, <:Any, 8}, B::TensTI{4, <:Any, 8})
    A.n == B.n || return Tensors.dcontract(generic_tens(A), generic_tens(B))
    return _dcontract_coaxial(A, B)
end

function _dcontract_coaxial(A::TensTI{4, <:Any, 8}, B::TensTI{4, <:Any, 8})
    ℓA₁, ℓA₂, ℓA₃, ℓA₄, ℓA₅, ℓA₆, ℓA₇, ℓA₈ = A.data
    ℓB₁, ℓB₂, ℓB₃, ℓB₄, ℓB₅, ℓB₆, ℓB₇, ℓB₈ = B.data
    n₁ = ℓA₁ * ℓB₁ + ℓA₃ * ℓB₄
    n₃ = ℓA₁ * ℓB₃ + ℓA₃ * ℓB₂
    n₄ = ℓA₄ * ℓB₁ + ℓA₂ * ℓB₄
    n₂ = ℓA₄ * ℓB₃ + ℓA₂ * ℓB₂
    n₆ = ℓA₆ * ℓB₆ - ℓA₇ * ℓB₇
    n₇ = ℓA₆ * ℓB₇ + ℓA₇ * ℓB₆
    n₅ = ℓA₅ * ℓB₅ - ℓA₈ * ℓB₈
    n₈ = ℓA₅ * ℓB₈ + ℓA₈ * ℓB₅
    T = promote_type(eltype(A), eltype(B))
    return TensTI{4, T, 8}(
        (T(n₁), T(n₂), T(n₃), T(n₄), T(n₅), T(n₆), T(n₇), T(n₈)), A.n
    )
end

Tensors.dcontract(A::TensTI{4, <:Any, 8}, B::TensTI{4}) =
    Tensors.dcontract(A, _lift_walpole_N8(B))
Tensors.dcontract(A::TensTI{4}, B::TensTI{4, <:Any, 8}) =
    Tensors.dcontract(_lift_walpole_N8(A), B)
_dcontract_coaxial(A::TensTI{4, <:Any, 8}, B::TensTI{4}) = _dcontract_coaxial(A, _lift_walpole_N8(B))
_dcontract_coaxial(A::TensTI{4}, B::TensTI{4, <:Any, 8}) = _dcontract_coaxial(_lift_walpole_N8(A), B)

# ── Inverse ──────────────────────────────────────────────────────────────────

"""
    inv(t::TensTI{4, T, 8}) → TensTI{4, T, 8}

Inverse in the commutant algebra: 2×2 block inverse + two complex inverses.
"""
function Base.inv(t::TensTI{4, T, 8}) where {T}
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈ = t.data
    det = ℓ₁ * ℓ₂ - ℓ₃ * ℓ₄
    d₁ = ℓ₆ * ℓ₆ + ℓ₇ * ℓ₇     # |z₁|²
    d₂ = ℓ₅ * ℓ₅ + ℓ₈ * ℓ₈     # |z₂|²
    return TensTI{4, T, 8}(
        (
            ℓ₂ / det, ℓ₁ / det, -ℓ₃ / det, -ℓ₄ / det,
            ℓ₅ / d₂, ℓ₆ / d₁, -ℓ₇ / d₁, -ℓ₈ / d₂,
        ), t.n
    )
end

@inline Base.literal_pow(::typeof(^), A::TensTI{4, <:Any, 8}, ::Val{-1}) = inv(A)

"""
    inv(t::TensTI{2, T, 3}) → TensTI{2, T, 3}

Inverse of `a·nT + b·nₙ + c·w`: the in-plane part is the complex number
`a + ic` (since `w² = −nT`), the axial part is `b`:
`(a + ic)⁻¹ ⊕ b⁻¹` → `(a/(a²+c²), 1/b, −c/(a²+c²))`.
"""
function Base.inv(t::TensTI{2, T, 3}) where {T}
    a, b, c = t.data
    d = a * a + c * c
    return TensTI{2}(a / d, inv(b), -c / d, t.n)
end

@inline Base.literal_pow(::typeof(^), A::TensTI{2, <:Any, 3}, ::Val{-1}) = inv(A)

# ── Mixed-N ± (same order, lift to the richer parametrization) ───────────────

for OP in (:+, :-)
    @eval Base.$OP(A::TensTI{4, <:Any, 8}, B::TensTI{4, <:Any, 5}) =
        $OP(A, _lift_walpole_N8(B))
    @eval Base.$OP(A::TensTI{4, <:Any, 5}, B::TensTI{4, <:Any, 8}) =
        $OP(_lift_walpole_N8(A), B)
    @eval Base.$OP(A::TensTI{4, <:Any, 8}, B::TensTI{4, <:Any, 6}) =
        $OP(A, _lift_walpole_N8(B))
    @eval Base.$OP(A::TensTI{4, <:Any, 6}, B::TensTI{4, <:Any, 8}) =
        $OP(_lift_walpole_N8(A), B)
    @eval Base.$OP(A::TensTI{2, <:Any, 3}, B::TensTI{2, <:Any, 2}) =
        $OP(A, _lift_ti2_N3(B))
    @eval Base.$OP(A::TensTI{2, <:Any, 2}, B::TensTI{2, <:Any, 3}) =
        $OP(_lift_ti2_N3(A), B)
    @eval function Base.$OP(A::TensISO{4, 3}, B::TensTI{4, <:Any, 8})
        return _coaxial_binary($OP, _lift_walpole_N8(iso_to_ti(A, axis(B))), B)
    end
    @eval function Base.$OP(A::TensTI{4, <:Any, 8}, B::TensISO{4, 3})
        return _coaxial_binary($OP, A, _lift_walpole_N8(iso_to_ti(B, axis(A))))
    end
    @eval function Base.$OP(A::TensISO{2, 3}, B::TensTI{2, <:Any, 3})
        λ = coefficients(A)[1]
        a, b, c = coefficients(B)
        return TensTI{2}($OP(λ, a), $OP(λ, b), $OP(zero(λ), c), axis(B))
    end
    @eval function Base.$OP(A::TensTI{2, <:Any, 3}, B::TensISO{2, 3})
        a, b, c = coefficients(A)
        λ = coefficients(B)[1]
        return TensTI{2}($OP(a, λ), $OP(b, λ), c, axis(A))
    end
end

# ── 2nd-order products (dot) in the N=3 space ────────────────────────────────
#
# With nT, nₙ orthogonal projectors and w the in-plane rotation generator:
#   nT·nT = nT, nₙ·nₙ = nₙ, nT·nₙ = 0, w·nT = nT·w = w, w·nₙ = nₙ·w = 0,
#   w·w = −nT
# so the in-plane part (a, c) multiplies like the complex number a + ic and
# the axial part like the scalar b.

function LinearAlgebra.dot(A::TensTI{2, <:Any, 3}, B::TensTI{2, <:Any, 3})
    axis(A) == axis(B) || return LinearAlgebra.dot(generic_tens(A), generic_tens(B))
    a₁, b₁, c₁ = coefficients(A)
    a₂, b₂, c₂ = coefficients(B)
    return TensTI{2}(a₁ * a₂ - c₁ * c₂, b₁ * b₂, a₁ * c₂ + c₁ * a₂, axis(A))
end

LinearAlgebra.dot(A::TensTI{2, <:Any, 3}, B::TensTI{2, <:Any, 2}) =
    LinearAlgebra.dot(A, _lift_ti2_N3(B))
LinearAlgebra.dot(A::TensTI{2, <:Any, 2}, B::TensTI{2, <:Any, 3}) =
    LinearAlgebra.dot(_lift_ti2_N3(A), B)

function LinearAlgebra.dot(A::TensTI{2, <:Any, 3}, B::TensISO{2, 3})
    a, b, c = coefficients(A)
    λ = coefficients(B)[1]
    return TensTI{2}(a * λ, b * λ, c * λ, axis(A))
end
function LinearAlgebra.dot(A::TensISO{2, 3}, B::TensTI{2, <:Any, 3})
    λ = coefficients(A)[1]
    a, b, c = coefficients(B)
    return TensTI{2}(λ * a, λ * b, λ * c, axis(B))
end

# ── 4th ⊡ 2nd with the N=3 space ─────────────────────────────────────────────
# A minor-symmetric 4th-order tensor annihilates the antisymmetric part c·w,
# so the contraction reduces to the symmetric (a, b) part.

Tensors.dcontract(A::TensTI{4}, B::TensTI{2, <:Any, 3}) =
    Tensors.dcontract(A, TensTI{2}(B.data[1], B.data[2], axis(B)))
Tensors.dcontract(A::TensTI{2, <:Any, 3}, B::TensTI{4}) =
    Tensors.dcontract(TensTI{2}(A.data[1], A.data[2], axis(A)), B)

# ── isisotropic for the new shapes ────────────────────────────────────────────────

isisotropic(t::TensTI{2, <:Any, 3}) = t.data[1] == t.data[2] && iszero(t.data[3])

# ── Display ──────────────────────────────────────────────────────────────────

function Base.show(io::IO, A::TensTI{4, <:Any, 8})
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈ = A.data
    print(
        io, "(", ℓ₁, ") W₁ + (", ℓ₂, ") W₂ + (", ℓ₃, ") W₃ + (", ℓ₄,
        ") W₄ + (", ℓ₅, ") W₅ + (", ℓ₆, ") W₆ + (", ℓ₇, ") W₇ + (", ℓ₈, ") W₈"
    )
    return print(io, "\n  axis n = ", A.n)
end

function pprint(A::TensTI{4, <:Any, 8})
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈ = A.data
    println(
        "(", ℓ₁, ") W₁ + (", ℓ₂, ") W₂ + (", ℓ₃, ") W₃ + (", ℓ₄,
        ") W₄ + (", ℓ₅, ") W₅ + (", ℓ₆, ") W₆ + (", ℓ₇, ") W₇ + (", ℓ₈, ") W₈"
    )
    return println("  axis n = ", A.n)
end

function Base.show(io::IO, A::TensTI{2, <:Any, 3})
    a, b, c = coefficients(A)
    print(io, "(", a, ") nT + (", b, ") nₙ + (", c, ") w")
    return print(io, "\n  axis n = ", A.n)
end

function pprint(A::TensTI{2, <:Any, 3})
    a, b, c = coefficients(A)
    println("(", a, ") nT + (", b, ") nₙ + (", c, ") w")
    return println("  axis n = ", A.n)
end
