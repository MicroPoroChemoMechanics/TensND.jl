##############################################################################
# tens_ti.jl — transversely isotropic tensors of order 4 (Walpole basis,
# five or six coefficients) and of order 2 (two coefficients), with their axis.
# Included by `tens_anisotropic.jl`, which holds the exports.
##############################################################################

# ─────────────────────────────────────────────────────────────────────────────
# TensTI{4}
# ─────────────────────────────────────────────────────────────────────────────
#
# A transversely isotropic (TI) 4th-order tensor with symmetry axis n can be
# written in the Walpole basis {W₁,…,W₆} as
#
#   L = ℓ₁W₁ + ℓ₂W₂ + ℓ₃W₃ + ℓ₄W₄ + ℓ₅W₅ + ℓ₆W₆
#
# where (nₙ = n⊗n, nT = 1 − nₙ):
#   W₁ = nₙ⊗nₙ
#   W₂ = (nT⊗nT)/2
#   W₃ = (nₙ⊗nT)/√2
#   W₄ = (nT⊗nₙ)/√2
#   W₅ = nT⊠ˢnT − (nT⊗nT)/2
#   W₆ = nT⊠ˢnₙ + nₙ⊠ˢnT
#
# For major-symmetric tensors ℓ₃ = ℓ₄ → stored with N=5 data scalars.
# General (non-major-sym) tensors use N=6.
#
# Synthetic notation: L ≡ ([[ℓ₁,ℓ₃],[ℓ₄,ℓ₂]], ℓ₅, ℓ₆)
#   Product:  (L⊡M)_mat = L_mat × M_mat  ,  (L⊡M)₅ = ℓ₅m₅ , (L⊡M)₆ = ℓ₆m₆
#   Inverse:  (L⁻¹)_mat = (L_mat)⁻¹      ,  1/ℓ₅           , 1/ℓ₆
# ─────────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────────
# TensTI — parametric transversely isotropic tensor (order 2 or 4)
# ──────────────────────────────────────────────────────────────────────────────

"""
    TensTI{order, T, N} <: AbstractTens{order, 3, T}

Transversely isotropic tensor of order `order` (always `dim=3`) with symmetry
axis `n`, parametrized like `TensISO{order, dim, T, N}`: `N` is the number of
stored coefficients, and the invariance group fixes which tensors a shape holds.

Five concrete shapes are supported:

| Parametrization   | Role                                   | Invariance group | Stored coefficients              |
|-------------------|----------------------------------------|------------------|----------------------------------|
| `TensTI{2, T, 2}` | 2nd-order TI                           | `D∞h`            | `data = (a, b)`, `n::NTuple{3}`  |
| `TensTI{2, T, 3}` | 2nd-order, axially invariant           | `SO(2)`          | `data = (a, b, c)`, `n`          |
| `TensTI{4, T, 5}` | 4th-order TI, major-symmetric          | `D∞h`            | `data = (ℓ₁,ℓ₂,ℓ₃,ℓ₅,ℓ₆)`, `n`   |
| `TensTI{4, T, 6}` | 4th-order TI, general                  | `D∞h`            | `data = (ℓ₁,…,ℓ₆)`, `n`          |
| `TensTI{4, T, 8}` | 4th-order, axially invariant           | `SO(2)`          | `data = (ℓ₁,…,ℓ₈)`, `n`          |

`D∞h` is the full transverse-isotropy group (rotations about `n`, mirrors
through and across it); `SO(2)` keeps only the rotations about `n`, and with
them the terms odd in `n` (`c·w`, `ℓ₇W₇`, `ℓ₈W₈`, built on the in-plane
rotation generator `w`). The two orders correspond: `N=2` ↔ `N=5, 6`, `N=3` ↔
`N=8` (the contraction of an order-4 shape with an order-2 one of the same
group stays in it).

- **Order 2** (`N=2`): `𝐀 = a·nT + b·nₙ` where `nₙ = n⊗n`, `nT = 𝟏 − nₙ`.
  `a` is the transverse coefficient, `b` the axial one.  When `a = b`, the
  tensor is isotropic and equivalent to `TensISO{2,3,T}(a)`.

- **Order 2, `N=3`**: `𝐀 = a·nT + b·nₙ + c·w`, the skew part `c·w` invariant
  under the rotations about `n` but not under the mirrors.

- **Order 4**: stored in the Walpole basis `{W₁,…,W₆}`, with
  `W₁ = nₙ⊗nₙ`, `W₂ = (nT⊗nT)/2`, `W₃ = (nₙ⊗nT)/√2`,
  `W₄ = (nT⊗nₙ)/√2`, `W₅ = nT⊠ˢnT − (nT⊗nT)/2`, `W₆ = nT⊠ˢnₙ + nₙ⊠ˢnT`.
  Major-symmetric tensors have `ℓ₃ = ℓ₄` and are stored under `N=5`.
  Synthetic notation: `L ≡ ([[ℓ₁,ℓ₃],[ℓ₄,ℓ₂]], ℓ₅, ℓ₆)`. `N=8` adds the two
  major-antisymmetric generators `W₇`, `W₈` of the `SO(2)` commutant.

The product of two shapes of the same order returns the smallest shape holding
it (`N=5 ⊡ N=5 → N=6`), the inverse keeps the shape, the major transpose swaps
`ℓ₃` and `ℓ₄` (and changes the sign of `ℓ₇`, `ℓ₈`), and
`Tensors.majorsymmetric` returns `N=5`.

See also [`TensOrtho`](@ref), [`ti_from_constants`](@ref).
"""
struct TensTI{order, T, N} <: AbstractTens{order, 3, T}
    data::NTuple{N, T}
    n::NTuple{3, T}       # symmetry axis (assumed unit vector)
    function TensTI{order, T, N}(data::NTuple{N, T}, n::NTuple{3, T}) where {order, T, N}
        order == 4 && T !== sqrt2_eltype(T) && throw(
            ArgumentError(
                "a fourth-order TensTI stores its Walpole coefficients in the type of its " *
                    "components, which carry 1/√2: $T cannot hold them; use " *
                    "$(sqrt2_eltype(T)), which the constructors `TensTI{4}(ℓ…, n)` choose"
            )
        )
        return new{order, T, N}(data, n)
    end
end

# Mixed-eltype constructor.  The symmetry axis is a piece of GEOMETRY and is
# routinely a plain `Float64` (`(0.0, 0.0, 1.0)`) while the Walpole
# coefficients get promoted — most importantly to `ForwardDiff.Dual` when a
# scheme is differentiated with respect to a modulus.  Requiring a single `T`
# for both made every such call fail with
# `MethodError: no method matching TensTI{4, Dual, N}(::NTuple{N, Dual}, ::NTuple{3, Float64})`.
# Convert both tuples to `T` instead.
TensTI{order, T, N}(data::NTuple{N, Any}, n::NTuple{3, Any}) where {order, T, N} =
    TensTI{order, T, N}(map(T, data), map(T, n))

# ── Traits ────────────────────────────────────────────────────────────────────

Base.eltype(::Type{TensTI{order, T, N}}) where {order, T, N} = T
Base.length(::TensTI{order}) where {order} = 3^order
Base.size(::TensTI{order}) where {order} = ntuple(_ -> 3, Val(order))

basis(::TensTI{order, T}) where {order, T} = CanonicalBasis{3, T}()
variance(::TensTI{order}) where {order} = ntuple(_ -> :cont, Val(order))
variance(::TensTI, ::Integer) = :cont
coefficients(t::TensTI) = t.data
"""
    axis(t::TensTI)

Return the symmetry axis of a transversely isotropic tensor.
"""
axis(t::TensTI) = t.n

# ── Rebuild helper (used by symbolic ops) ─────────────────────────────────────
_rebuild(t::TensTI{order}, new_data) where {order} =
    TensTI{order, _ti_eltype(Val(order), eltype(new_data)), length(new_data)}(new_data, axis(t))

# The element type of a TensTI of order `order` holding coefficients of type `T`:
# those of order 4 carry 1/√2 in their components (see `sqrt2_eltype`).
_ti_eltype(::Val{4}, ::Type{T}) where {T} = sqrt2_eltype(T)
_ti_eltype(::Val, ::Type{T}) where {T} = T

# ── 4th-order TI accessors ───────────────────────────────────────────────────

"""
    walpole_coeffs(t::TensTI{4}) → NTuple{6}
    walpole_coeffs(t::TensTI{4}, Val(5)) → NTuple{5}
    walpole_coeffs(t::TensTI{4}, Val(8)) → NTuple{8}

The coefficients of a transversely isotropic tensor on the Walpole basis about
its axis, in one of three lengths that do not depend on how `t` is stored:

- six, `(ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆)`, the default: the coefficients on which the
  products and the contractions of the class are written, for a tensor with or
  without major symmetry. A major-symmetric tensor has `ℓ₃ = ℓ₄`; the two
  couplings `ℓ₇`, `ℓ₈` of a tensor stored on eight are dropped;
- five, `(ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆)`, with `Val(5)`: the independent coefficients of a
  **major-symmetric** tensor, a stiffness or a compliance. A tensor that is not
  major-symmetric is refused, as in [`ti_constants`](@ref), of which this is
  the form `:walpole`;
- eight, with `Val(8)`: those of the full axially invariant basis, `ℓ₇ = ℓ₈ = 0`
  for a tensor stored on five or six.

!!! warning
    The six of the default are not the five constants of `form = :walpole`
    followed by one more: `ℓ₄` sits in fourth place. To build a tensor back
    with [`ti_from_constants`](@ref) or [`radial_ti`](@ref), read five with
    `Val(5)`.

# Examples
```jldoctest
julia> ℂ = TensTI{4}(12.0, 38.0, 7.0, 22.0, 8.0, (0.0, 0.0, 1.0));     # ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆

julia> walpole_coeffs(ℂ)
(12.0, 38.0, 7.0, 7.0, 22.0, 8.0)

julia> walpole_coeffs(ℂ, Val(5)) == ti_constants(ℂ; form = :walpole) == (12.0, 38.0, 7.0, 22.0, 8.0)
true
```
"""
walpole_coeffs(t::TensTI{4, T, 5}) where {T} =
    (t.data[1], t.data[2], t.data[3], t.data[3], t.data[4], t.data[5])
walpole_coeffs(t::TensTI{4, T, 6}) where {T} = t.data


# ── Constructors ──────────────────────────────────────────────────────────────

# TensTI{4}(ℓ₁,ℓ₂,ℓ₃,ℓ₄,ℓ₅,ℓ₆, n) → TensTI{4, T, 6}
# General (not necessarily major-symmetric) TI 4th-order tensor with axis `n`.
function TensTI{4}(ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, n)
    T = sqrt2_eltype(
        promote_type(
            typeof(ℓ₁), typeof(ℓ₂), typeof(ℓ₃), typeof(ℓ₄),
            typeof(ℓ₅), typeof(ℓ₆), eltype(n)
        )
    )
    nv = _extract_vec(n)
    return TensTI{4, T, 6}(
        (T(ℓ₁), T(ℓ₂), T(ℓ₃), T(ℓ₄), T(ℓ₅), T(ℓ₆)),
        (T(nv[1]), T(nv[2]), T(nv[3]))
    )
end

# TensTI{4}(ℓ₁,ℓ₂,ℓ₃,ℓ₅,ℓ₆, n) → TensTI{4, T, 5}
# Major-symmetric TI 4th-order tensor (ℓ₃ = ℓ₄), 5 independent scalars.
function TensTI{4}(ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆, n)
    T = sqrt2_eltype(
        promote_type(
            typeof(ℓ₁), typeof(ℓ₂), typeof(ℓ₃),
            typeof(ℓ₅), typeof(ℓ₆), eltype(n)
        )
    )
    nv = _extract_vec(n)
    return TensTI{4, T, 5}(
        (T(ℓ₁), T(ℓ₂), T(ℓ₃), T(ℓ₅), T(ℓ₆)),
        (T(nv[1]), T(nv[2]), T(nv[3]))
    )
end

# Extract a plain 3-vector from various input types
_extract_vec(n::NTuple{3}) = n
# Mixed element types (`(sin(θ), 0, cos(θ))`): promoted to one.
_extract_vec(n::Tuple{Number, Number, Number}) = promote(n...)
_extract_vec(n::AbstractVector) = (n[1], n[2], n[3])
# Canonical components: an axis is canonical, whatever basis the vector that
# gives it is written in.
_extract_vec(n::AbstractTens) = _extract_vec(canonical_components(n))
_extract_vec(n::Vec{3}) = (n[1], n[2], n[3])
_extract_vec(n::AbstractArray) = (n[1], n[2], n[3])

"""
    canonical_vector(v) -> NTuple{3}

The three components, in the canonical basis, of a vector of space given as a
tuple, an array, a `Vec{3}` or a first-order tensor. A tensor is read in the
canonical basis whatever the basis it is stored in; the components of a tuple
of mixed types are promoted to one.

```jldoctest
julia> canonical_vector([1.0, 2.0, 3.0])
(1.0, 2.0, 3.0)

julia> v = Tens([1.0, 0.0, 0.0], RotatedBasis(π / 2, 0.0, 0.0));

julia> all(canonical_vector(v) .≈ canonical_components(v))
true
```
"""
canonical_vector(v) = _extract_vec(v)

# ── Basis tensors Wᵢ ─────────────────────────────────────────────────────────

"""
    tens_W1(n) → TensTI{4, T, 6}   (W₁ = nₙ⊗nₙ, coeffs (1,0,0,0,0,0))
"""
tens_W1(n) = TensTI{4}(
    one(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)),
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)), n
)

"""
    tens_W2(n) → TensTI{4, T, 6}   (W₂ = (nT⊗nT)/2, coeffs (0,1,0,0,0,0))
"""
tens_W2(n) = TensTI{4}(
    zero(eltype_of(n)), one(eltype_of(n)), zero(eltype_of(n)),
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)), n
)

"""
    tens_W3(n) → TensTI{4, T, 6}   (W₃ = (nₙ⊗nT)/√2, coeffs (0,0,1,0,0,0))
"""
tens_W3(n) = TensTI{4}(
    zero(eltype_of(n)), zero(eltype_of(n)), one(eltype_of(n)),
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)), n
)

"""
    tens_W4(n) → TensTI{4, T, 6}   (W₄ = (nT⊗nₙ)/√2, coeffs (0,0,0,1,0,0))
"""
tens_W4(n) = TensTI{4}(
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)),
    one(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)), n
)

"""
    tens_W5(n) → TensTI{4, T, 6}   (W₅ = nT⊠ˢnT − (nT⊗nT)/2, coeffs (0,0,0,0,1,0))
"""
tens_W5(n) = TensTI{4}(
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)),
    zero(eltype_of(n)), one(eltype_of(n)), zero(eltype_of(n)), n
)

"""
    tens_W6(n) → TensTI{4, T, 6}   (W₆ = nT⊠ˢnₙ + nₙ⊠ˢnT, coeffs (0,0,0,0,0,1))
"""
tens_W6(n) = TensTI{4}(
    zero(eltype_of(n)), zero(eltype_of(n)), zero(eltype_of(n)),
    zero(eltype_of(n)), zero(eltype_of(n)), one(eltype_of(n)), n
)

# Helper: get element type from various axis representations
eltype_of(::AbstractArray{T}) where {T} = T
# `NTuple{N, T}` also matches the empty tuple, where `T` is bound by nothing.
eltype_of(::Tuple{T, Vararg{T}}) where {T} = T
eltype_of(::AbstractTens{1, 3, T}) where {T} = T

"""
    walpole_basis(n) → (W₁, W₂, W₃, W₄, W₅, W₆)

Return the six general (`N=6`) Walpole basis tensors for the symmetry axis
`n`. These span the full TI 4th-order tensor space, including the
non-major-symmetric components `W₃ ≠ W₄`.
"""
walpole_basis(n) = (tens_W1(n), tens_W2(n), tens_W3(n), tens_W4(n), tens_W5(n), tens_W6(n))

"""
    walpole_basis_sym(n) → (W₁ˢ, W₂ˢ, W₃ˢ, W₄ˢ, W₅ˢ)

Return the five major-symmetric (`N=5`) Walpole basis tensors for the symmetry
axis `n`, where `W₃ˢ = W₃ + W₄`. Use this for building stiffness / compliance
TI tensors, which are always major-symmetric.
"""
function walpole_basis_sym(n)
    T = eltype_of(n)
    o, z = one(T), zero(T)
    W1s = TensTI{4}(o, z, z, z, z, n)         # ℓ₁=1
    W2s = TensTI{4}(z, o, z, z, z, n)         # ℓ₂=1
    W3s = TensTI{4}(z, z, o, z, z, n)         # ℓ₃=1  (W₃+W₄)
    W4s = TensTI{4}(z, z, z, o, z, n)         # ℓ₅=1
    W5s = TensTI{4}(z, z, z, z, o, n)         # ℓ₆=1
    return W1s, W2s, W3s, W4s, W5s
end

# ── components ─────────────────────────────────────────────────────────────────

"""
    components(t::TensTI{4, T}) → Array{T,4}

Compute the 3×3×3×3 component array from the Walpole coefficients and axis.
"""
function components(t::TensTI{4, T}) where {T}
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆ = walpole_coeffs(t)
    n = t.n
    sq2 = sqrt(T(2))
    δ(i, j) = i == j ? one(T) : zero(T)
    nn(i, j) = n[i] * n[j]
    nT(i, j) = δ(i, j) - nn(i, j)
    result = Array{T, 4}(undef, 3, 3, 3, 3)
    for i in 1:3, j in 1:3, k in 1:3, l in 1:3
        W1 = nn(i, j) * nn(k, l)
        W2 = nT(i, j) * nT(k, l) / 2
        W3 = nn(i, j) * nT(k, l) / sq2
        W4 = nT(i, j) * nn(k, l) / sq2
        W5 = (nT(i, k) * nT(j, l) + nT(i, l) * nT(j, k)) / 2 - nT(i, j) * nT(k, l) / 2
        W6 = (nT(i, k) * nn(j, l) + nT(i, l) * nn(j, k) + nn(i, k) * nT(j, l) + nn(i, l) * nT(j, k)) / 2
        result[i, j, k, l] = ℓ₁ * W1 + ℓ₂ * W2 + ℓ₃ * W3 + ℓ₄ * W4 + ℓ₅ * W5 + ℓ₆ * W6
    end
    return result
end

function Base.getindex(t::TensTI{4}, i::Integer, j::Integer, k::Integer, l::Integer)
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆ = walpole_coeffs(t)
    n = t.n
    T = eltype(t)
    sq2 = sqrt(T(2))
    δ(a, b) = a == b ? one(T) : zero(T)
    nn(a, b) = n[a] * n[b]
    nT(a, b) = δ(a, b) - nn(a, b)
    W1 = nn(i, j) * nn(k, l)
    W2 = nT(i, j) * nT(k, l) / 2
    W3 = nn(i, j) * nT(k, l) / sq2
    W4 = nT(i, j) * nn(k, l) / sq2
    W5 = (nT(i, k) * nT(j, l) + nT(i, l) * nT(j, k)) / 2 - nT(i, j) * nT(k, l) / 2
    W6 = (nT(i, k) * nn(j, l) + nT(i, l) * nn(j, k) + nn(i, k) * nT(j, l) + nn(i, l) * nT(j, k)) / 2
    return ℓ₁ * W1 + ℓ₂ * W2 + ℓ₃ * W3 + ℓ₄ * W4 + ℓ₅ * W5 + ℓ₆ * W6
end

# ── Kelvin-Mandel matrix ──────────────────────────────────────────────────────

"""
    _mandel(t::TensTI{4})

Kelvin-Mandel (6×6) matrix of the Walpole tensor.
"""
_mandel(t::TensTI{4}) = Matrix(_km_by_entries(t))

# ── Arithmetic ────────────────────────────────────────────────────────────────
# Scalar ops (-, α*A, A*α, A/α) defined in structured_tens_ops.jl.
# Binary ± (same-N, mixed-N, mixed-axis fallback) implemented in the unified
# block further below (see "Arithmetic — axis-aware ±").

# ── Double contraction (Walpole product rule) ─────────────────────────────────

"""
    dcontract(A::TensTI{4}, B::TensTI{4}) → TensTI{4, T, 6}

Product rule via 2×2 matrix product + scalar products for ℓ₅, ℓ₆.
Always returns N=6 since the product of two symmetric tensors need not be symmetric.

If the axes differ, the operation falls back to the generic (unstructured)
`Tens` method via `components` — the product of two TI tensors with different
axes is generally fully anisotropic.
"""
function Tensors.dcontract(A::TensTI{4}, B::TensTI{4})
    A.n == B.n || return Tensors.dcontract(generic_tens(A), generic_tens(B))
    return _dcontract_coaxial(A, B)
end

# The Walpole product of two TI tensors sharing their axis (not checked): the
# callers that build one operand on the other's axis call it directly, so that
# the result is inferred as a `TensTI` rather than a union with the generic route.
function _dcontract_coaxial(A::TensTI{4}, B::TensTI{4})
    ℓA₁, ℓA₂, ℓA₃, ℓA₄, ℓA₅, ℓA₆ = walpole_coeffs(A)
    ℓB₁, ℓB₂, ℓB₃, ℓB₄, ℓB₅, ℓB₆ = walpole_coeffs(B)
    # 2×2 matrix rule: M_A × M_B where M = [[ℓ₁,ℓ₃],[ℓ₄,ℓ₂]]
    n₁ = ℓA₁ * ℓB₁ + ℓA₃ * ℓB₄
    n₃ = ℓA₁ * ℓB₃ + ℓA₃ * ℓB₂
    n₄ = ℓA₄ * ℓB₁ + ℓA₂ * ℓB₄
    n₂ = ℓA₄ * ℓB₃ + ℓA₂ * ℓB₂
    n₅ = ℓA₅ * ℓB₅
    n₆ = ℓA₆ * ℓB₆
    T = promote_type(eltype(A), eltype(B))
    return TensTI{4, T, 6}((T(n₁), T(n₂), T(n₃), T(n₄), T(n₅), T(n₆)), A.n)
end

# ── Inverse ───────────────────────────────────────────────────────────────────

"""
    inv(t::TensTI{4, T, 5}) → TensTI{4, T, 5}
    inv(t::TensTI{4, T, 6}) → TensTI{4, T, 6}

Inverse via the 2×2 Walpole matrix and scalar inverses for ℓ₅, ℓ₆.
"""
function Base.inv(t::TensTI{4, T, 5}) where {T}
    ℓ₁, ℓ₂, ℓ₃, _, ℓ₅, ℓ₆ = walpole_coeffs(t)   # ℓ₄=ℓ₃ for N=5
    det = ℓ₁ * ℓ₂ - ℓ₃ * ℓ₃
    return TensTI{4, T, 5}((ℓ₂ / det, ℓ₁ / det, -ℓ₃ / det, one(T) / ℓ₅, one(T) / ℓ₆), t.n)
end

function Base.inv(t::TensTI{4, T, 6}) where {T}
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆ = walpole_coeffs(t)
    det = ℓ₁ * ℓ₂ - ℓ₃ * ℓ₄
    return TensTI{4, T, 6}((ℓ₂ / det, ℓ₁ / det, -ℓ₃ / det, -ℓ₄ / det, one(T) / ℓ₅, one(T) / ℓ₆), t.n)
end

@inline Base.literal_pow(::typeof(^), A::TensTI{4}, ::Val{-1}) = inv(A)

# ── Symmetry tests ────────────────────────────────────────────────────────────

LinearAlgebra.issymmetric(::TensTI{4, T, 5}) where {T} = true
LinearAlgebra.issymmetric(t::TensTI{4, T, 6}) where {T} = isequal(t.data[3], t.data[4])
Tensors.isminorsymmetric(::TensTI{4}) = true
Tensors.ismajorsymmetric(::TensTI{4, T, 5}) where {T} = true
Tensors.ismajorsymmetric(t::TensTI{4, T, 6}) where {T} = isequal(t.data[3], t.data[4])

# ── iso_to_ti ───────────────────────────────────────────────────────────────────

"""
    iso_to_ti(A::TensISO{4,3}, n) → TensTI{4, T, 5}

Convert an isotropic 4th-order tensor `αJ + βK` into its Walpole representation.

Formulas: ℓ₁=(α+2β)/3, ℓ₂=(2α+β)/3 (note: dim=3 → these are (3k,2μ) related),
          ℓ₃=ℓ₄=√2(α−β)/3, ℓ₅=ℓ₆=β.
Here `α` = data[1] and `β` = data[2] in TensISO (coefficients of J and K).
"""
function iso_to_ti(A::TensISO{4, 3, T}, n) where {T}
    α, β = coefficients(A)    # A = α*J + β*K
    sq2 = sqrt(T(2))
    ℓ₁ = (α + 2β) / 3
    ℓ₂ = (2α + β) / 3   # Note: for 3D, 1-1/dim = 2/3 and 1/dim = 1/3
    ℓ₃ = sq2 * (α - β) / 3
    ℓ₅ = β
    ℓ₆ = β
    return TensTI{4}(ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆, n)
end

"""
    dcontract(A::TensTI{4}, B::TensISO{4,3}) → TensTI{4, T, 6}
    dcontract(A::TensISO{4,3}, B::TensTI{4}) → TensTI{4, T, 6}
"""
function Tensors.dcontract(A::TensTI{4}, B::TensISO{4, 3})
    return _dcontract_coaxial(A, iso_to_ti(B, A.n))
end
function Tensors.dcontract(A::TensISO{4, 3}, B::TensTI{4})
    return _dcontract_coaxial(iso_to_ti(A, B.n), B)
end

# ── TI constants ─────────────────────────────────────────────────────────────

"""
    ti_from_constants(c₁, c₂, c₃, c₄, c₅, n; form = :components, role = :compliance, density = nothing) → TensTI{4, T, 5}

The major-symmetric transversely isotropic tensor of axis `n` given by five
constants, read according to `form`:

- `:walpole`: its coefficients `(ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆)` on the Walpole basis
  about `n`, for a stiffness or a compliance alike, as `TensTI{4}(ℓ₁, ℓ₂, ℓ₃,
  ℓ₅, ℓ₆, n)` takes them; [`walpole_coeffs`](@ref)`(t, Val(5))` reads them back.
- `:components` (the default): its components
  `(C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₃₃, C₂₃₂₃)` in a frame whose third axis is `n`, for
  a stiffness or a compliance alike. Its Walpole coefficients are
  `ℓ₁ = C₃₃₃₃`, `ℓ₂ = C₁₁₁₁ + C₁₁₂₂`, `ℓ₃ = √2 C₁₁₃₃`, `ℓ₅ = C₁₁₁₁ − C₁₁₂₂`,
  `ℓ₆ = 2 C₂₃₂₃`.
- `:hill`: Hill's moduli `(k, l, m, n, p)` [hill1964](@cite), which are sums and
  differences of those components: `k = (C₁₁₁₁ + C₁₁₂₂)/2`, `l = C₁₁₃₃`,
  `m = (C₁₁₁₁ − C₁₁₂₂)/2`, `n = C₃₃₃₃`, `p = C₂₃₂₃`, for a stiffness or a
  compliance alike. For a stiffness, `k` is the plane-strain bulk modulus, `m`
  the shear modulus in the plane of isotropy and `p` the shear modulus along the
  axis. Its Walpole coefficients are `ℓ₁ = n`, `ℓ₂ = 2k`, `ℓ₃ = √2 l`,
  `ℓ₅ = 2m`, `ℓ₆ = 2p`. [`hill_moduli`](@ref) reads them back by name.
- `:engineering`: the **compliance** of the engineering constants
  `(E₁, E₃, ν₁₂, ν₃₁, G₃₁)`: the transverse and axial Young's moduli, the
  in-plane and axial-transverse Poisson's ratios (`ν₃₁/E₃ = ν₁₃/E₁`) and the
  axial shear modulus, so that `S₁₁₁₁ = 1/E₁`, `S₃₃₃₃ = 1/E₃`,
  `S₁₁₂₂ = −ν₁₂/E₁`, `S₁₁₃₃ = −ν₃₁/E₃`, `S₂₃₂₃ = 1/(4G₃₁)`.
- `:hoenig`: the **compliance** of Hoenig's parameters `(E, ν₁, ν₂, H, Γ)`
  [hoenig1978](@cite): `S₁₁₁₁ = 1/E`, `S₁₁₂₂ = −ν₁/E`, `S₁₁₃₃ = −ν₂/E`,
  `S₃₃₃₃ = 1/(E H)`, `S₂₃₂₃ = (1 + ν₁)/(2 E Γ)`.
- `:thomsen`: the **stiffness** of Thomsen's parameters
  `(V_P0, V_S0, ε, δ, γ)` [thomsen1986](@cite), with the mass density given as
  the keyword `density`: `C₃₃₃₃ = ρV_P0²`, `C₂₃₂₃ = ρV_S0²`,
  `C₁₁₁₁ = C₃₃₃₃(1 + 2ε)`, `C₁₁₁₁ − C₁₁₂₂ = 2C₂₃₂₃(1 + 2γ)` and
  `(C₁₁₃₃ + C₂₃₂₃)² = (C₃₃₃₃ − C₂₃₂₃)[C₃₃₃₃(1 + 2δ) − C₂₃₂₃]`, the positive
  root being kept ([`thomsen_parameters`](@ref)). `role` has no effect on it.

With `role = :stiffness`, `:engineering` and `:hoenig` build the **stiffness** of the same
material instead, directly (never through an inverse): with
``\\Delta = E_3(1 - \\nu_{12}) - 2E_1\\nu_{31}^2``,
`C₁₁₁₁ = E₁(E₃ − E₁ν₃₁²)/((1 + ν₁₂)Δ)`, `C₁₁₂₂ = E₁(E₁ν₃₁² + E₃ν₁₂)/((1 + ν₁₂)Δ)`,
`C₁₁₃₃ = E₁E₃ν₃₁/Δ`, `C₃₃₃₃ = E₃²(1 − ν₁₂)/Δ`, `C₂₃₂₃ = G₃₁`, Hoenig's parameters
being those of ``E_1 = E``, ``E_3 = EH``, ``\\nu_{12} = \\nu_1``, ``\\nu_{31} = H\\nu_2``,
``G_{31} = E\\Gamma/(2(1 + \\nu_1))``. `role` is `:compliance` by default, and has
no effect on `form = :walpole`, `:components` and `:hill`. [`ti_constants`](@ref)
reads the constants back.

!!! warning
    Each form has its own order, and five numbers given in the order of
    another form build the tensor of another material without any error:
    `:walpole` starts with the axial coefficient `ℓ₁ = C₃₃₃₃` and carries the
    factors `ℓ₂ = 2k`, `ℓ₃ = √2 l`, `ℓ₅ = 2m`, `ℓ₆ = 2p`; `:hill` is
    `(k, l, m, n, p)`. `:engineering` and `:hoenig` build a compliance unless
    `role = :stiffness` is given.

With **six** constants the tensor has no major symmetry, ``C_{3311} \\neq C_{1133}``
(a concentration tensor, a product of two stiffnesses), in three of the forms:
`(C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₁₁, C₃₃₃₃, C₂₃₂₃)` for `:components`,
`(k, l, m, n, p, lt)` for `:hill` with ``l = C_{1133}`` and ``l_t = C_{3311}``
([`hill_moduli`](@ref)`(t, Val(6))` reads them back), and the six Walpole
coefficients for `:walpole`.
"""
function ti_from_constants end

# Six constants: a tensor without the major symmetry, `C₃₃₁₁ ≠ C₁₁₃₃`. In the
# Walpole basis ℓ₃ = √2 C₃₃₁₁ and ℓ₄ = √2 C₁₁₃₃.
Base.@constprop :aggressive function ti_from_constants(c₁, c₂, c₃, c₄, c₅, c₆, n; form::Symbol = :components)
    form === :walpole && return TensTI{4}(c₁, c₂, c₃, c₄, c₅, c₆, n)
    form === :hill && return _ti_from_hill(c₁, c₂, c₃, c₄, c₅, c₆, n)
    form === :components && return _ti_from_components(c₁, c₂, c₃, c₄, c₅, c₆, n)
    throw(
        ArgumentError(
            "ti_from_constants: six constants are those of a tensor without the major symmetry, in the " *
                "forms `:components`, `:hill` or `:walpole`; got `form = :$form`"
        )
    )
end
function _ti_from_hill(k, l, m, n, p, lt, axis)
    T = promote_type(typeof(k), typeof(l), typeof(m), typeof(n), typeof(p), typeof(lt))
    s = sqrt(convert(sqrt2_eltype(T), 2))
    return TensTI{4}(n, 2 * k, s * lt, s * l, 2 * m, 2 * p, axis)
end
# (C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₁₁, C₃₃₃₃, C₂₃₂₃)
_ti_from_components(C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₁₁, C₃₃₃₃, C₂₃₂₃, axis) =
    _ti_from_hill((C₁₁₁₁ + C₁₁₂₂) / 2, C₁₁₃₃, (C₁₁₁₁ - C₁₁₂₂) / 2, C₃₃₃₃, C₂₃₂₃, C₃₃₁₁, axis)

Base.@constprop :aggressive function ti_from_constants(
        c₁, c₂, c₃, c₄, c₅, n; form::Symbol = :components, role::Symbol = :compliance, density = nothing
    )
    form === :thomsen && return _ti_from_components(_components_of_thomsen(c₁, c₂, c₃, c₄, c₅, _thomsen_density(density))..., n)
    form === :components && return _ti_from_components(c₁, c₂, c₃, c₄, c₅, n)
    form === :hill && return _ti_from_hill(c₁, c₂, c₃, c₄, c₅, n)
    form === :walpole && return TensTI{4}(c₁, c₂, c₃, c₄, c₅, n)
    form === :engineering && return _ti_from_components(_components(_role(role), Val(:engineering), c₁, c₂, c₃, c₄, c₅)..., n)
    form === :hoenig && return _ti_from_components(_components(_role(role), Val(:hoenig), c₁, c₂, c₃, c₄, c₅)..., n)
    throw(_unknown_ti_form(form))
end

"""
    ti_constants(t::TensTI{4}; form = :components, role = :compliance, density = nothing) → NTuple{5}

The five constants of a transversely isotropic tensor, the reciprocal of
[`ti_from_constants`](@ref) for the same `form`: its components
`(C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₃₃, C₂₃₂₃)` in its axis frame, read from the stored
Walpole coefficients (`C₃₃₃₃ = ℓ₁`, `C₁₁₁₁ = (ℓ₂ + ℓ₅)/2`,
`C₁₁₂₂ = (ℓ₂ − ℓ₅)/2`, `C₁₁₃₃ = ℓ₃/√2`, `C₂₃₂₃ = ℓ₆/2`); with `form = :walpole`,
those coefficients themselves, `(ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆)`; with `form = :hill`,
Hill's moduli `(k, l, m, n, p)` (`k = ℓ₂/2`, `l = ℓ₃/√2`, `m = ℓ₅/2`, `n = ℓ₁`,
`p = ℓ₆/2`; see [`hill_moduli`](@ref)); with `form = :engineering`, `(E₁, E₃, ν₁₂, ν₃₁, G₃₁)` of the **compliance** `t`; with
`form = :hoenig`, `(E, ν₁, ν₂, H, Γ)` of the **compliance** `t`; with
`form = :thomsen` and the keyword `density = ρ`, Thomsen's parameters
`(V_P0, V_S0, ε, δ, γ)` of the **stiffness** `t` ([`thomsen_parameters`](@ref)). With
`role = :stiffness`, the last two forms read the constants of the material whose
**stiffness** is `t`, directly (never through an inverse): with
``D = C_{1111}C_{3333} - C_{1133}^2``, `E₁ = (C₁₁₁₁ − C₁₁₂₂)(C₁₁₁₁C₃₃₃₃ + C₁₁₂₂C₃₃₃₃ − 2C₁₁₃₃²)/D`,
`E₃ = C₃₃₃₃ − 2C₁₁₃₃²/(C₁₁₁₁ + C₁₁₂₂)`, `ν₁₂ = (C₁₁₂₂C₃₃₃₃ − C₁₁₃₃²)/D`,
`ν₃₁ = C₁₁₃₃/(C₁₁₁₁ + C₁₁₂₂)`, `G₃₁ = C₂₃₂₃`, and Hoenig's ``\\nu_2 = E_1\\nu_{31}/E_3``,
``H = E_3/E_1``, ``\\Gamma = 2(1 + \\nu_{12})G_{31}/E_1``. `role` is `:compliance` by
default, and has no effect on `form = :walpole`, `:components` and `:hill`.

A six- or eight-parameter tensor (a product of TI tensors lands there) has
these five constants only when it is major-symmetric, ``\\ell_3 = \\ell_4`` and
``\\ell_7 = \\ell_8 = 0``: exactly for symbolic coefficients, to rounding for
numbers. Otherwise it is refused, rather than read as if `ℓ₄`, `ℓ₇` and `ℓ₈` were
not there; take `Tensors.majorsymmetric(t)` first if its symmetric part is meant.
"""
function ti_constants end

Base.@constprop :aggressive function ti_constants(
        t::TensTI{4}; form::Symbol = :components, role::Symbol = :compliance, density = nothing
    )
    form === :thomsen && return _thomsen_of_components(_ti_components(t)..., _thomsen_density(density))
    form === :components && return _ti_components(t)
    form === :hill && return values(hill_moduli(t))
    form === :walpole && return walpole_coeffs(t, Val(5))
    form === :engineering && return _constants(_role(role), Val(:engineering), _ti_components(t)...)
    form === :hoenig && return _constants(_role(role), Val(:hoenig), _ti_components(t)...)
    throw(_unknown_ti_form(form))
end

_unknown_ti_form(form) =
    ArgumentError("unknown form `:$form` of the TI constants; use `:walpole`, `:components`, `:hill`, `:engineering`, `:hoenig` or `:thomsen`")

function _ti_from_components(C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₃₃, C₂₃₂₃, n)
    T = promote_type(
        typeof(C₁₁₁₁), typeof(C₁₁₂₂), typeof(C₁₁₃₃),
        typeof(C₃₃₃₃), typeof(C₂₃₂₃)
    )
    sq2 = sqrt(T(2))
    ℓ₁ = C₃₃₃₃
    ℓ₂ = C₁₁₁₁ + C₁₁₂₂
    ℓ₃ = sq2 * C₁₁₃₃
    ℓ₅ = C₁₁₁₁ - C₁₁₂₂
    ℓ₆ = 2 * C₂₃₂₃
    return TensTI{4}(ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆, n)
end

# The five-coefficient tensor a major-symmetric TI tensor is, whatever the
# number of coefficients it is stored on; a tensor that is not is refused.
_major_symmetric_five(t::TensTI{4, T, 5}) where {T} = t
function _major_symmetric_five(t::TensTI{4})
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈ = walpole_coeffs(t, Val(8))
    _major_symmetric_ti(ℓ₃ - ℓ₄, ℓ₇, ℓ₈, max(abs(ℓ₁), abs(ℓ₂), abs(ℓ₃), abs(ℓ₅), abs(ℓ₆))) || throw(
        ArgumentError(
            "ti_constants: the tensor is not major-symmetric (ℓ₃ ≠ ℓ₄, or ℓ₇, ℓ₈ ≠ 0), so it has " *
                "no five TI constants; take `Tensors.majorsymmetric(t)` first if its " *
                "symmetric part is meant"
        )
    )
    return TensTI{4, eltype(t), 5}((ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆), axis(t))
end

_ti_components(t::TensTI{4}) = _ti_components(_major_symmetric_five(t))

function _ti_components(t::TensTI{4, T, 5}) where {T}
    ℓ₁, ℓ₂, ℓ₃, _, ℓ₅, ℓ₆ = walpole_coeffs(t)
    sq2 = sqrt(T(2))
    C₃₃₃₃ = ℓ₁
    C₁₁₁₁ = (ℓ₂ + ℓ₅) / 2
    C₁₁₂₂ = (ℓ₂ - ℓ₅) / 2
    C₁₁₃₃ = ℓ₃ / sq2
    C₂₃₂₃ = ℓ₆ / 2
    return (C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₃₃, C₂₃₂₃)
end

# Hill's moduli are the Walpole coefficients up to a factor: no sum, so that the
# round trip is exact.
function _ti_from_hill(k, l, m, n, p, axis)
    T = promote_type(typeof(k), typeof(l), typeof(m), typeof(n), typeof(p))
    return TensTI{4}(n, 2 * k, sqrt(convert(sqrt2_eltype(T), 2)) * l, 2 * m, 2 * p, axis)
end

"""
    hill_moduli(t::TensTI{4}) → (; k, l, m, n, p)
    hill_moduli(t::TensISO{4, 3}) → (; k, l, m, n, p)
    hill_moduli(F::ChartTens) → (; k, l, m, n, p)

Hill's moduli of a major-symmetric transversely isotropic tensor
[hill1964](@cite), by name: with its components in a frame whose third axis is
the axis of the tensor,

```math
k = \\frac{C_{1111} + C_{1122}}{2},\\quad l = C_{1133},\\quad
m = \\frac{C_{1111} - C_{1122}}{2},\\quad n = C_{3333},\\quad p = C_{2323} ,
```

read from its Walpole coefficients (`k = ℓ₂/2`, `l = ℓ₃/√2`, `m = ℓ₅/2`,
`n = ℓ₁`, `p = ℓ₆/2`). An isotropic tensor ``3\\kappa\\,\\mathbb{J} + 2\\mu\\,\\mathbb{K}``
has ``k = \\kappa + \\mu/3``, ``l = \\kappa - 2\\mu/3``, ``m = p = \\mu`` and
``n = \\kappa + 4\\mu/3``, about any axis. Of a field [`ChartTens`](@ref), the
moduli are those of its pattern, about the axis the frame of the chart carries:
the radial direction for a field built by [`radial_ti`](@ref).

`ti_from_constants(k, l, m, n, p, axis; form = :hill)` builds the tensor back,
and `ti_constants(t; form = :hill)` returns the same five values as a tuple. A
tensor that is not major-symmetric is refused, as in [`ti_constants`](@ref).

# Examples
```jldoctest
julia> ℂ = ti_from_constants(19.0, 5.0, 11.0, 12.0, 4.0, (0.0, 0.0, 1.0); form = :hill);

julia> hill_moduli(ℂ)
(k = 19.0, l = 5.0, m = 11.0, n = 12.0, p = 4.0)

julia> ti_constants(ℂ; form = :components)        # (C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₃₃, C₂₃₂₃)
(30.0, 8.0, 5.0, 12.0, 4.0)

julia> hill_moduli(iso_stiffness(10.0, 3.0))      # κ = 10, μ = 3
(k = 11.0, l = 8.0, m = 3.0, n = 14.0, p = 3.0)
```
"""
function hill_moduli end

hill_moduli(t::TensTI{4}) = _hill_moduli(_major_symmetric_five(t))
function _hill_moduli(t::TensTI{4, T, 5}) where {T}
    ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆ = coefficients(t)
    return (k = ℓ₂ / 2, l = ℓ₃ / sqrt(T(2)), m = ℓ₅ / 2, n = ℓ₁, p = ℓ₆ / 2)
end
function hill_moduli(t::TensISO{4, 3})
    κ, μ = bulk_shear(t)     # t = 3κ 𝕁 + 2μ 𝕂
    return (k = κ + μ / 3, l = κ - 2 * μ / 3, m = μ, n = κ + 4 * μ / 3, p = μ)
end

"""
    hill_moduli(t::TensTI{4}, Val(6)) → (; k, l, m, n, p, lt)
    hill_moduli(t::TensISO{4, 3}, Val(6)) → (; k, l, m, n, p, lt)

Hill's moduli of a transversely isotropic tensor **without the major symmetry**
(a concentration tensor, a product of two stiffnesses): the five of
[`hill_moduli`](@ref)`(t)`, where ``l = C_{1133}``, and a sixth one,
``l_t = C_{3311}``, which equals ``l`` when the tensor is major-symmetric.
They are read from the six Walpole coefficients, `l = ℓ₄/√2` and
`lt = ℓ₃/√2`, and `ti_from_constants(k, l, m, n, p, lt, axis; form = :hill)`
builds the tensor back. A tensor that carries the couplings `ℓ₇`, `ℓ₈` of the
rotations alone is refused: it has no such moduli.
"""
function hill_moduli(t::TensTI{4}, ::Val{6})
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆ = _mirror_invariant_six(t)
    s = sqrt(convert(sqrt2_eltype(typeof(ℓ₁)), 2))
    return (k = ℓ₂ / 2, l = ℓ₄ / s, m = ℓ₅ / 2, n = ℓ₁, p = ℓ₆ / 2, lt = ℓ₃ / s)
end
hill_moduli(t::TensISO{4, 3}, ::Val{6}) = (h = hill_moduli(t); (; h..., lt = h.l))

# The six Walpole coefficients of a tensor invariant under the mirrors through
# its axis, whatever the number of coefficients it is stored on.
_mirror_invariant_six(t::TensTI{4, T, 5}) where {T} = (d = coefficients(t); (d[1], d[2], d[3], d[3], d[4], d[5]))
_mirror_invariant_six(t::TensTI{4, T, 6}) where {T} = coefficients(t)
function _mirror_invariant_six(t::TensTI{4, T, 8}) where {T}
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆, ℓ₇, ℓ₈ = coefficients(t)
    _major_symmetric_ti(zero(T), ℓ₇, ℓ₈, max(abs(ℓ₁), abs(ℓ₂), abs(ℓ₃), abs(ℓ₄), abs(ℓ₅), abs(ℓ₆))) || throw(
        ArgumentError(
            "hill_moduli: the tensor carries the couplings ℓ₇, ℓ₈ of the rotations about its axis alone; " *
                "it is not invariant under the mirrors through the axis and has no Hill moduli"
        )
    )
    return (ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆)
end

# Whether the major-antisymmetric generators vanish: to rounding against the
# scale `s` for comparable numbers, structurally for symbolic ones.
_major_symmetric_ti(d, ℓ₇, ℓ₈, s) = _major_symmetric_ti(Val(is_hard_numeric(typeof(d))), d, ℓ₇, ℓ₈, s)
_major_symmetric_ti(::Val{true}, d, ℓ₇, ℓ₈, s) =
    max(abs(d), abs(ℓ₇), abs(ℓ₈)) <= 16 * eps(float(primal(s)))      # 16 ulps of the scale
_major_symmetric_ti(::Val{false}, d, ℓ₇, ℓ₈, s) =
    all(x -> isequal(tsimplify(x), zero(x)), (d, ℓ₇, ℓ₈))

# The compliance components of the engineering constants, and back.
_compliance_engineering(E₁, E₃, ν₁₂, ν₃₁, G₃₁) = (inv(E₁), -ν₁₂ / E₁, -ν₃₁ / E₃, inv(E₃), inv(4 * G₃₁))

_engineering_of_compliance(S₁₁₁₁, S₁₁₂₂, S₁₁₃₃, S₃₃₃₃, S₂₃₂₃) =
    _engineering(inv(S₁₁₁₁), inv(S₃₃₃₃), S₁₁₂₂, S₁₁₃₃, S₂₃₂₃)
_engineering(E₁, E₃, S₁₁₂₂, S₁₁₃₃, S₂₃₂₃) = (E₁, E₃, -E₁ * S₁₁₂₂, -E₃ * S₁₁₃₃, inv(4 * S₂₃₂₃))

# The compliance components of Hoenig's parameters, and back.
_compliance_hoenig(E, ν₁, ν₂, H, Γ) = (inv(E), -ν₁ / E, -ν₂ / E, inv(E * H), (1 + ν₁) / (2 * E * Γ))

_hoenig_of_compliance(S₁₁₁₁, S₁₁₂₂, S₁₁₃₃, S₃₃₃₃, S₂₃₂₃) = _hoenig(inv(S₁₁₁₁), S₁₁₂₂, S₁₁₃₃, S₃₃₃₃, S₂₃₂₃)
# `1 − E·S₁₁₂₂` is `1 + ν₁` to the last bit: adding a negated number is subtracting it.
_hoenig(E, S₁₁₂₂, S₁₁₃₃, S₃₃₃₃, S₂₃₂₃) = (E, -E * S₁₁₂₂, -E * S₁₁₃₃, inv(S₃₃₃₃ * E), (1 - E * S₁₁₂₂) / (2 * E * S₂₃₂₃))

# The constants of a form read from the components of a compliance (the formulas
# above) or of a stiffness (in closed form), and the components built from them.
_constants(::Val{:compliance}, ::Val{:engineering}, S...) = _engineering_of_compliance(S...)
_constants(::Val{:compliance}, ::Val{:hoenig}, S...) = _hoenig_of_compliance(S...)
_constants(::Val{:stiffness}, ::Val{:engineering}, C...) = _engineering_of_stiffness(C...)
_constants(::Val{:stiffness}, ::Val{:hoenig}, C...) = _hoenig_of_engineering(_engineering_of_stiffness(C...)...)
_components(::Val{:compliance}, ::Val{:engineering}, c...) = _compliance_engineering(c...)
_components(::Val{:compliance}, ::Val{:hoenig}, c...) = _compliance_hoenig(c...)
_components(::Val{:stiffness}, ::Val{:engineering}, c...) = _stiffness_engineering(c...)
_components(::Val{:stiffness}, ::Val{:hoenig}, c...) = _stiffness_engineering(_engineering_of_hoenig(c...)...)

function _engineering_of_stiffness(C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₃₃, C₂₃₂₃)
    D = C₁₁₁₁ * C₃₃₃₃ - C₁₁₃₃^2
    E₁ = (C₁₁₁₁ - C₁₁₂₂) * (C₁₁₁₁ * C₃₃₃₃ + C₁₁₂₂ * C₃₃₃₃ - 2 * C₁₁₃₃^2) / D
    E₃ = C₃₃₃₃ - 2 * C₁₁₃₃^2 / (C₁₁₁₁ + C₁₁₂₂)
    return (E₁, E₃, (C₁₁₂₂ * C₃₃₃₃ - C₁₁₃₃^2) / D, C₁₁₃₃ / (C₁₁₁₁ + C₁₁₂₂), C₂₃₂₃)
end

function _stiffness_engineering(E₁, E₃, ν₁₂, ν₃₁, G₃₁)
    Δ = E₃ * (1 - ν₁₂) - 2 * E₁ * ν₃₁^2
    C₁₁₁₁ = E₁ * (E₃ - E₁ * ν₃₁^2) / ((1 + ν₁₂) * Δ)
    C₁₁₂₂ = E₁ * (E₁ * ν₃₁^2 + E₃ * ν₁₂) / ((1 + ν₁₂) * Δ)
    return (C₁₁₁₁, C₁₁₂₂, E₁ * E₃ * ν₃₁ / Δ, E₃^2 * (1 - ν₁₂) / Δ, G₃₁)
end

# Hoenig's parameters and the engineering constants of the same material.
_hoenig_of_engineering(E₁, E₃, ν₁₂, ν₃₁, G₃₁) = (E₁, ν₁₂, E₁ * ν₃₁ / E₃, E₃ / E₁, 2 * (1 + ν₁₂) * G₃₁ / E₁)
_engineering_of_hoenig(E, ν₁, ν₂, H, Γ) = (E, E * H, ν₁, H * ν₂, E * Γ / (2 * (1 + ν₁)))

# ── Plane strain and plane stress in the plane of isotropy ────────────────────

"""
    plane_strain_stiffness(ℂ::TensTI{4}) → TensISO{4,2}

The stiffness, in its plane of isotropy, of a transversely isotropic material
under **plane strain** (no strain along the axis): with the components of `ℂ`
in a frame whose third axis is the axis of the material,

```math
2k\\,\\mathbb{J} + 2\\mu_t\\,\\mathbb{K},\\qquad
k = \\frac{C_{1111} + C_{1122}}{2},\\quad \\mu_t = \\frac{C_{1111} - C_{1122}}{2} ,
```

an isotropic tensor of the plane. `ℂ` must be major-symmetric
([`ti_constants`](@ref)). Read as every `TensISO{4,2}` is, its moduli are those
of the isotropic material that behaves as `ℂ` does in that plane:
[`iso_from_plane_strain`](@ref) builds it.
"""
function plane_strain_stiffness(ℂ::TensTI{4})
    C₁₁₁₁, C₁₁₂₂ = ti_constants(ℂ)
    return TensISO{2}(C₁₁₁₁ + C₁₁₂₂, C₁₁₁₁ - C₁₁₂₂)
end

"""
    plane_stress_stiffness(ℂ::TensTI{4}) → TensISO{4,2}

The stiffness, in its plane of isotropy, of a transversely isotropic material
under **plane stress** (no stress on the planes normal to the axis): the axial
strain is eliminated from ``\\sigma_{33} = 0``, which keeps the shear modulus
``\\mu_t`` of [`plane_strain_stiffness`](@ref) and replaces its bulk modulus by

```math
k^* = k - \\frac{C_{1133}^2}{C_{3333}} .
```

With the engineering constants of the plane, ``k^* = E_1/(2(1 - \\nu_{12}))``.
"""
function plane_stress_stiffness(ℂ::TensTI{4})
    C₁₁₁₁, C₁₁₂₂, C₁₁₃₃, C₃₃₃₃ = ti_constants(ℂ)
    return TensISO{2}(C₁₁₁₁ + C₁₁₂₂ - 2 * C₁₁₃₃^2 / C₃₃₃₃, C₁₁₁₁ - C₁₁₂₂)
end

# ── isisotropic / istransverselyisotropic ─────────────────────────────────────────────────────────────

"""
    istransverselyisotropic(A)

Return `true` if `A` is a `TensTI{4}`, indicating transverse isotropy.
"""
istransverselyisotropic(::TensTI{4}) = true
istransverselyisotropic(::Any) = false
isisotropic(::TensTI{4}) = false
isorthotropic(::TensTI{4}) = false

# Symbolic helpers (tsimplify, tsubs, …) defined in structured_tens_ops.jl

# ── Display ───────────────────────────────────────────────────────────────────

function Base.show(io::IO, A::TensTI{4, <:Any, 5})
    ℓ₁, ℓ₂, ℓ₃, _, ℓ₅, ℓ₆ = walpole_coeffs(A)
    print(
        io, "(", ℓ₁, ") W₁ˢ + (", ℓ₂, ") W₂ˢ + (", ℓ₃,
        ") W₃ˢ + (", ℓ₅, ") W₄ˢ + (", ℓ₆, ") W₅ˢ"
    )
    return print(io, "\n  axis n = ", A.n)
end
function Base.show(io::IO, A::TensTI{4, <:Any, 6})
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆ = walpole_coeffs(A)
    print(
        io, "(", ℓ₁, ") W₁ + (", ℓ₂, ") W₂ + (", ℓ₃,
        ") W₃ + (", ℓ₄, ") W₄ + (", ℓ₅, ") W₅ + (", ℓ₆, ") W₆"
    )
    return print(io, "\n  axis n = ", A.n)
end

function pprint(A::TensTI{4, <:Any, 5})
    ℓ₁, ℓ₂, ℓ₃, _, ℓ₅, ℓ₆ = walpole_coeffs(A)
    println(
        "(", ℓ₁, ") W₁ˢ + (", ℓ₂, ") W₂ˢ + (", ℓ₃,
        ") W₃ˢ + (", ℓ₅, ") W₄ˢ + (", ℓ₆, ") W₅ˢ"
    )
    return println("  axis n = ", A.n)
end
function pprint(A::TensTI{4, <:Any, 6})
    ℓ₁, ℓ₂, ℓ₃, ℓ₄, ℓ₅, ℓ₆ = walpole_coeffs(A)
    println(
        "(", ℓ₁, ") W₁ + (", ℓ₂, ") W₂ + (", ℓ₃,
        ") W₃ + (", ℓ₄, ") W₄ + (", ℓ₅, ") W₅ + (", ℓ₆, ") W₆"
    )
    return println("  axis n = ", A.n)
end


##############################################################################
# TensTI — transversely isotropic tensor (parametric on order)              #
##############################################################################
#
# Follows the same parametric-order pattern as TensISO{order,dim,T,N}:
#
# TensTI{order,T,N} <: AbstractTens{order,3,T}
#
# Order 2 (N=2):  𝐀 = a·nT + b·nₙ  where nₙ=n⊗n, nT=𝟏−nₙ
#   data = (a, b), a = transverse coeff, b = axial coeff
#   When a = b, isotropic: 𝐀 = a·𝟏 (equiv. TensISO{2,3,T}(a))
#
# Order 4 is handled by TensTI{4, T, N} (Walpole basis, N=5 or 6).
# Future unification TensTI{4} → TensTI{4,T,N} is possible.
# ─────────────────────────────────────────────────────────────────────────────

# (The TensTI struct + traits are defined at the top of this file.)

# ── Convenience constructors ─────────────────────────────────────────────────

# TensTI{2}(a, b, n) → TensTI{2,T,2}
#
# Construct a TI 2nd-order tensor `a·nT + b·nₙ` with symmetry axis `n`.
#
# Examples:
#   n = [0., 0., 1.]
#   A = TensTI{2}(5.0, 8.0, n)
#   components(A) → [5 0 0; 0 5 0; 0 0 8]
function TensTI{2}(a, b, n)
    T = promote_type(typeof(a), typeof(b), eltype(n))
    nv = _extract_vec(n)
    return TensTI{2, T, 2}((T(a), T(b)), (T(nv[1]), T(nv[2]), T(nv[3])))
end

# ── components (order 2) ──────────────────────────────────────────────────────

"""
    components(t::TensTI{2,T,2}) → Array{T,2}

Compute the 3×3 component array: `a*(δᵢⱼ − nᵢnⱼ) + b*nᵢnⱼ`.

# Examples
```jldoctest
julia> A = TensTI{2}(5.0, 8.0, [0., 0., 1.]);

julia> components(A)
3×3 Matrix{Float64}:
 5.0  0.0  0.0
 0.0  5.0  0.0
 0.0  0.0  8.0
```
"""
function components(t::TensTI{2, T, 2}) where {T}
    a, b = t.data
    n = SVector(t.n)
    # Static algebra copied once into the result: faster than filling it entry
    # by entry, and `(b n) nᵀ` keeps the association of the component formula.
    return copyto!(Matrix{T}(undef, 3, 3), a * (I - n * transpose(n)) + (b * n) * transpose(n))
end

function Base.getindex(t::TensTI{2, T, 2}, i::Integer, j::Integer) where {T}
    a, b = t.data
    n = t.n
    δij = i == j ? one(T) : zero(T)
    nnij = n[i] * n[j]
    return a * (δij - nnij) + b * nnij
end

# ── KM ───────────────────────────────────────────────────────────────────────

_mandel(t::TensTI{2}) = tomandel(_static_tensor(t))

# ── Arithmetic — axis-aware ± ────────────────────────────────────────────────
# Scalar ops (-, α*A, A*α, A/α) defined in structured_tens_ops.jl.
#
# Binary ± between two TensTI of the same order:
#   • same axis, same N     → structured result (data-wise ±)
#   • same axis, mixed N    → lift to the richer parametrization (see the
#                              mixed-N methods in the N=8 / N=3 section below
#                              and in structured_tens_promotion.jl)
#   • different axes        → fall back to the generic `Tens` route: the sum
#                              of two TI tensors with different axes has no TI
#                              structure. This replaces the former hard
#                              assertion, enabling multi-axis accumulation in
#                              scheme kernels (e.g. self-consistent estimates
#                              with several inclusion-family axes).
# Note: axes are compared for strict equality; `n` and `−n` are treated as
# different axes (the antisymmetric components ℓ₇, ℓ₈ and the order-2 `c`
# coefficient are odd in `n`), falling back to the generic route.

"""
    generic_tens(t::AbstractTens)

The tensor `t` as a generic `Tens` of its canonical components: a structured
tensor (`TensISO`, `TensTI`, `TensOrtho`, `TensCubic`) forgets its class, so that
it accepts any update — `zero(generic_tens(t))` is a zero of the same order,
dimension and element type that a non-isotropic term can be added to, where
`zero(t)` of a `TensTI` is a `TensISO`.
"""
generic_tens(t::AbstractTens) = Tens(_static_tensor(t))

@inline _generic_binary(op, A::AbstractTens{order, dim}, B::AbstractTens{order, dim}) where {order, dim} =
    Tens(_static_tensor(broadcast(op, components(A), components(B)), Val(dim), Val(order)))

for OP in (:+, :-)
    @eval @inline function Base.$OP(A::TensTI{order, <:Any, N}, B::TensTI{order, <:Any, N}) where {order, N}
        axis(A) == axis(B) && return _coaxial_binary($OP, A, B)
        c = _axis_cosine(axis(A), axis(B))
        c === nothing && return _structured_sum($OP, A, B)
        abs(abs(c) - one(c)) < 1.0e-10 && return _coaxial_binary($OP, A, _about_axis(B, axis(A), c))
        abs(c) < 1.0e-10 && _has_orthogonal_ortho(A) && return _orthogonal_ti_binary($OP, A, B)
        return _structured_sum($OP, A, B)
    end
end

# Two TI tensors on different axes keep the symmetries the two share: about one
# axis when the axes are parallel (opposite, or equal within 1e-10), the second
# operand being written about the first's axis; orthotropic on the frame
# (n_A, n_B, n_A × n_B) when they are orthogonal and both of the D∞h shapes,
# which have the three mirrors of that frame; nothing else otherwise, the
# generic route. On a symbolic axis only equal axes are recognized: the cosine
# is `nothing`.
@inline _axis_cosine(nA, nB) = is_hard_numeric(real(promote_type(eltype(nA), eltype(nB)))) ?
    _real_cosine(_real_axis(nA), _real_axis(nB)) : nothing
@inline _real_cosine(nA, nB) = nA[1] * nB[1] + nA[2] * nB[2] + nA[3] * nB[3]

# An axis is a direction: a tensor of complex components (a viscoelastic or a
# frequency-domain stiffness) stores it in its own complex type, with a zero
# imaginary part, and the frames and the cosines are built on its real part.
@inline _real_axis(n) = map(_real_axis_component, n)
@inline _real_axis_component(x) = x
@inline _real_axis_component(x::Complex) = iszero(imag(x)) ? real(x) : throw(
        ArgumentError("the axis of a transversely isotropic tensor is a direction, with real components; got $x")
    )

# B written about n, parallel to its own axis: the terms odd in the axis (`c·w`
# of `N = 3`, `ℓ₇`, `ℓ₈` of `N = 8`) change sign when n is opposite.
_about_axis(B::TensTI{order, T, N}, n, c) where {order, T, N} =
    TensTI{order, promote_type(T, eltype(n)), N}(c > 0 ? coefficients(B) : _odd_in_axis_flipped(coefficients(B)), n)
_odd_in_axis_flipped(d::NTuple{3}) = (d[1], d[2], -d[3])
_odd_in_axis_flipped(d::NTuple{8}) = (d[1], d[2], d[3], d[4], d[5], d[6], -d[7], -d[8])
_odd_in_axis_flipped(d::NTuple) = d

# Orthogonal axes: the D∞h shapes are orthotropic on (n_A, n_B, n_A × n_B), n_B
# made exactly orthogonal to n_A; the SO(2) shapes share no symmetry there.
_has_orthogonal_ortho(::Union{TensTI{2, <:Any, 2}, TensTI{4, <:Any, 5}, TensTI{4, <:Any, 6}}) = true
_has_orthogonal_ortho(::TensTI) = false
@noinline function _orthogonal_ti_binary(op::F, A::TensTI, B::TensTI) where {F}
    nA, nB = SVector(_real_axis(axis(A))), SVector(_real_axis(axis(B)))
    e₂ = normalize(nB - (transpose(nA) * nB) * nA)
    ℱ = RotatedBasis(hcat(nA, e₂, cross(nA, e₂)), Val(3), Val(:typed))
    return _same_frame_binary(op, walpole_to_ortho(A, ℱ, 1), walpole_to_ortho(B, ℱ, 2))
end

# The data-wise sum or difference of two TI tensors of the same parametrization
# sharing their axis (not checked): an isotropic operand lifted onto the other's
# axis goes straight here, so that the result is inferred as a `TensTI`.
@inline _coaxial_binary(op::F, A::TensTI{order, <:Any, N}, B::TensTI{order, <:Any, N}) where {F, order, N} =
    _rebuild(A, broadcast(op, coefficients(A), coefficients(B)))

# ── Inverse (order 2) ───────────────────────────────────────────────────────

# In the type of 1/a, as `inv` of an integer matrix is a float one.
"""
    inv(t::TensTI{2,T,2}) → TensTI{2,T,2}

Inverse: `(a·nT + b·nₙ)⁻¹ = (1/a)·nT + (1/b)·nₙ`.

# Examples
```jldoctest
julia> A = TensTI{2}(5.0, 8.0, [0., 0., 1.]);

julia> inv(A).data
(0.2, 0.125)
```
"""
@inline Base.inv(t::TensTI{2, T, 2}) where {T} = TensTI{2}(inv(t.data[1]), inv(t.data[2]), t.n)
@inline Base.literal_pow(::typeof(^), A::TensTI{2}, ::Val{-1}) = inv(A)

# ── Trace (order 2) ─────────────────────────────────────────────────────────

"""
    tr(t::TensTI{2}) → scalar

Trace: `tr(a·nT + b·nₙ) = 2a + b`.
"""
LinearAlgebra.tr(t::TensTI{2}) = 2 * t.data[1] + t.data[2]

# ── Symmetry ─────────────────────────────────────────────────────────────────

LinearAlgebra.issymmetric(::TensTI{2}) = true
isisotropic(t::TensTI{2}) = t.data[1] == t.data[2]
istransverselyisotropic(::TensTI) = true
isorthotropic(::TensTI) = false

# Symbolic helpers (tsimplify, tsubs, …) defined in structured_tens_ops.jl

# ── Display ──────────────────────────────────────────────────────────────────

function Base.show(io::IO, A::TensTI{2})
    a, b = coefficients(A)
    print(io, "(", a, ") nT + (", b, ") nₙ")
    return print(io, "\n  axis n = ", A.n)
end

function pprint(A::TensTI{2})
    a, b = coefficients(A)
    println("(", a, ") nT + (", b, ") nₙ")
    return println("  axis n = ", A.n)
end


# ── express / components for TensTI ──────────────────────────────────────
#
# A structured tensor keeps its Walpole/parametric components in the CANONICAL
# frame — `basis(::TensTI) === CanonicalBasis` — with the symmetry axis
# stored separately. Re-expressing it in another orthonormal basis therefore
# needs the very same multi-index rotation as any other tensor. Wrapping the
# stored components in the new basis *without* rotating them relabels them, and
# silently returns a DIFFERENT physical tensor: that is only correct when the
# target basis is canonical, or for `TensISO`, which is genuinely invariant.
#
# The rotation itself is not re-derived here: the components are wrapped as a
# plain `Tens` in the canonical basis and handed to the generic
# `TensOrthonormal` path, which is the one already exercised by the rest of the
# package. `express` short-circuits on an equal basis, so the canonical
# target stays allocation-free apart from the wrapper.

_as_canonical_tens(t::AbstractTens{order, dim, T}) where {order, dim, T} =
    Tens(_static_tensor(t), CanonicalBasis{dim, T}())

express(t::TensTI{2, T}, ℬ::OrthonormalBasis{3, T}) where {T} =
    express(_as_canonical_tens(t), ℬ)
components(t::TensTI{2, T}, ℬ::OrthonormalBasis{3, T}, v::NTuple{2, Symbol}) where {T} =
    components(_as_canonical_tens(t), ℬ, v)
components(t::TensTI{2}, ::NTuple{2, Symbol}) = components(t)

# ── otimes specializations (TensTI{2} → TensTI{4}) ───────────────────────

"""
    otimes(A::TensTI{2}) → TensTI{4, T, 5}

Self tensor product of a TI 2nd-order tensor.  The result is always
major-symmetric (ℓ₃ = ℓ₄) and lives in the Walpole basis with N=5.

    (a·nT + b·nₙ) ⊗ (a·nT + b·nₙ)
    = b²W₁ + 2a²W₂ + √2·ab·(W₃+W₄)
"""
function Tensors.otimes(A::TensTI{2, T, 2}) where {T}
    a, b = A.data
    sq2 = sqrt(T(2))
    return TensTI{4, T, 5}((b * b, T(2) * a * a, sq2 * a * b, zero(T), zero(T)), A.n)
end

"""
    otimes(A::TensTI{2}, B::TensTI{2}) → TensTI{4, T, 6}

Tensor product of two TI 2nd-order tensors with the same axis.
Falls back to generic `otimes` if axes differ.

    (a₁·nT + b₁·nₙ) ⊗ (a₂·nT + b₂·nₙ)
    = b₁b₂·W₁ + 2a₁a₂·W₂ + √2·b₁a₂·W₃ + √2·a₁b₂·W₄
"""
function Tensors.otimes(A::TensTI{2, T1, 2}, B::TensTI{2, T2, 2}) where {T1, T2}
    if A.n != B.n
        return invoke(Tensors.otimes, Tuple{AbstractTens{2, 3}, AbstractTens{2, 3}}, A, B)
    end
    T = promote_type(T1, T2)
    a₁, b₁ = A.data
    a₂, b₂ = B.data
    sq2 = sqrt(T(2))
    return TensTI{4, T, 6}(
        (
            T(b₁ * b₂), T(2) * a₁ * a₂, sq2 * T(b₁ * a₂), sq2 * T(a₁ * b₂),
            zero(T), zero(T),
        ), A.n
    )
end

"""
    otimes(A::TensISO{2,3}, B::TensTI{2}) → TensTI{4, T, 6}

Tensor product of a 3D isotropic 2nd-order tensor with a TI 2nd-order tensor.
The isotropic tensor `λ·𝟏` is treated as `TensTI{2}(λ,λ,n)` with the axis of B.
"""
function Tensors.otimes(A::TensISO{2, 3}, B::TensTI{2, T2, 2}) where {T2}
    T = promote_type(eltype(A), T2)
    λ = A.data[1]
    a₂, b₂ = B.data
    sq2 = sqrt(T(2))
    return TensTI{4, T, 6}(
        (
            T(λ * b₂), T(2) * λ * a₂, sq2 * T(λ * a₂), sq2 * T(λ * b₂),
            zero(T), zero(T),
        ), B.n
    )
end

"""
    otimes(A::TensTI{2}, B::TensISO{2,3}) → TensTI{4, T, 6}

Tensor product of a TI 2nd-order tensor with a 3D isotropic 2nd-order tensor.
The isotropic tensor `λ·𝟏` is treated as `TensTI{2}(λ,λ,n)` with the axis of A.
"""
function Tensors.otimes(A::TensTI{2, T1, 2}, B::TensISO{2, 3}) where {T1}
    T = promote_type(T1, eltype(B))
    a₁, b₁ = A.data
    λ = B.data[1]
    sq2 = sqrt(T(2))
    return TensTI{4, T, 6}(
        (
            T(b₁ * λ), T(2) * a₁ * λ, sq2 * T(b₁ * λ), sq2 * T(a₁ * λ),
            zero(T), zero(T),
        ), A.n
    )
end
