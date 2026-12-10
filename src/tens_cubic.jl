# ─────────────────────────────────────────────────────────────────────────────
#  tens_cubic.jl — 4th-order tensors of CUBIC symmetry.
#
#  A hybrid of the two types that surround it, and it is worth saying which half
#  comes from where.
#
#  **The algebra is `TensISO`'s.** Under the octahedral group the space of
#  minor-symmetric 4th-order tensors splits as A1g + Eg + T2g, of dimensions
#  1 + 2 + 3 — three inequivalent irreducible representations, each of
#  multiplicity one. The commutant is therefore spanned by three **mutually
#  orthogonal projectors** summing to the identity, exactly as 𝕁 and 𝕂 span the
#  isotropic one. So sums, products and inverses are all componentwise:
#
#      ℂ = α𝕁 + β𝔼 + γ𝕋 ,   ℂ⁻¹ = α⁻¹𝕁 + β⁻¹𝔼 + γ⁻¹𝕋 ,
#      ℂ ⊡ ℂ′ = αα′𝕁 + ββ′𝔼 + γγ′𝕋 .
#
#  Two consequences follow that neither `TensTI` nor `TensOrtho` enjoys. The
#  double contraction of two cubic tensors is **cubic**, where TI widens from
#  N=5 to N=6 and orthotropic widens out of its class entirely. And every cubic
#  tensor is automatically **major-symmetric**, the three projectors being
#  symmetric: a localization tensor, which in general has no major symmetry,
#  recovers it here.
#
#  **The geometry is `TensOrtho`'s.** Unlike an isotropic tensor, a cubic one is
#  only cubic relative to its cube axes, so the type carries an orthonormal
#  frame. Where it differs from orthotropy is that the three projectors are
#  invariant under the *whole* octahedral group, so two frames related by a
#  signed permutation of the axes describe the same tensor with the same
#  coefficients — see `_same_cube_frame`. Permuting the axes of an orthotropic
#  tensor permutes C₁₁, C₂₂, C₃₃; permuting those of a cubic one changes
#  nothing.
#
#  Storage is the projector coefficients `(α, β, γ)`, following `TensISO`'s
#  `(3k, 2μ)` rather than the engineering constants, because that is what makes
#  the algebra above literal. `cubic_from_constants` / `cubic_constants` convert.
# ─────────────────────────────────────────────────────────────────────────────

"""
    TensCubic{dim, T, B<:OrthonormalBasis{dim}} <: AbstractTens{4,dim,T}

Cubic 4th-order tensor with cube axes `frame`, in dimension `dim`, 3 or 2 (the
square class of the plane, below), and **three** independent
coefficients `(α, β, γ)` on the three orthogonal projectors of the octahedral
group:

```math
\\mathbb C = \\alpha\\,\\mathbb J + \\beta\\,\\mathbb E + \\gamma\\,\\mathbb T ,
```

where, in Kelvin-Mandel form and in the cube frame,

```math
\\mathbb J = \\tfrac13 \\underline v\\,\\underline v^{\\!T}, \\quad
\\underline v = (1,1,1,0,0,0)^{\\!T}, \\qquad
\\mathbb E = \\begin{pmatrix} \\mathbb I_3 - \\tfrac13\\underline 1\\,\\underline 1^{\\!T} & 0 \\\\ 0 & 0\\end{pmatrix},
\\qquad
\\mathbb T = \\begin{pmatrix} 0 & 0 \\\\ 0 & \\mathbb I_3\\end{pmatrix} .
```

They are mutually orthogonal, idempotent, and sum to the identity, with traces
`1, 2, 3`. The Kelvin-Mandel matrix in the cube frame is therefore

    [[C₁₁, C₁₂, C₁₂,  0,    0,    0  ],
     [C₁₂, C₁₁, C₁₂,  0,    0,    0  ],
     [C₁₂, C₁₂, C₁₁,  0,    0,    0  ],
     [ 0,   0,   0,  2C₄₄,  0,    0  ],
     [ 0,   0,   0,   0,   2C₄₄,  0  ],
     [ 0,   0,   0,   0,    0,   2C₄₄]]

with `α = C₁₁ + 2C₁₂ = 3K`, `β = C₁₁ - C₁₂`, `γ = 2C₄₄`. Use
[`cubic_from_constants`](@ref) to build one from `(C₁₁, C₁₂, C₄₄)` and [`cubic_constants`](@ref)
to read them back.

The isotropic class is the case `β = γ`: `TensISO{3}(α, β)` is
`α𝕁 + β(𝔼 + 𝕋)`, since `𝕂 = 𝔼 + 𝕋`. What a two-constant approximation of a
cubic tensor discards is measured by [`cubic_anisotropy`](@ref).

| Parametrization    | Role                | Invariance group | Stored coefficients                  |
|--------------------|---------------------|------------------|--------------------------------------|
| `TensCubic{3, T, B}`  | 4th-order cubic     | `Oₕ`             | `data = (α, β, γ)`, `frame::B`       |

**In the plane** the class is that of the square, with the same three
constants and the same algebra: in the frame of the square, the Kelvin-Mandel
matrix is `[[C₁₁, C₁₂, 0], [C₁₂, C₁₁, 0], [0, 0, 2C₄₄]]`, `C₄₄ = C₁₂₁₂`, and
`α = C₁₁ + C₁₂ = 2k`, `β = C₁₁ - C₁₂`, `γ = 2C₄₄` on the projectors of traces
`1, 1, 1`; in dimension `d`, `α = C₁₁ + (d-1)C₁₂`. It is built by the same
constructors with a frame of the plane, `Basis(θ)` or `CanonicalBasis{2, T}()`,
and it is the restriction of a cubic tensor to a face of its cube
([`plane_strain_stiffness`](@ref)).

One shape only, so the type carries neither order nor length: at order 2 a
cubic tensor is isotropic (a `TensISO{2}`), and the product of two cubic
tensors on a cube is cubic and major-symmetric, so there is no general shape
(`Oₕ` and its rotation group `O` have the same invariants at even order). The
inverse stays cubic, and a cubic tensor is its own transpose.

As for [`TensOrtho`](@ref), the frame's element type `B` is a free type
parameter independent of the data eltype `T`: differentiating with respect to
the constants does not require a `Dual`-typed geometric frame.

# Examples
```jldoctest
julia> C = cubic_from_constants(10.0, 4.0, 2.0, CanonicalBasis{3,Float64}());

julia> cubic_constants(C)
(10.0, 4.0, 2.0)

julia> cubic_constants(inv(C) ⊡ C)          # the identity, exactly
(1.0, 0.0, 0.5)
```

See also [`cubic_from_constants`](@ref), [`cubic_constants`](@ref),
[`cubic_anisotropy`](@ref), [`iso_to_cubic`](@ref), [`cubic_to_ortho`](@ref).
"""
struct TensCubic{dim, T, B <: OrthonormalBasis{dim}} <: AbstractTens{4, dim, T}
    data::NTuple{3, T}     # (α, β, γ) on (𝕁, 𝔼, 𝕋)
    frame::B               # cube axes (e₁, e₂, e₃), or those of the square (e₁, e₂)
    function TensCubic{dim, T, B}(data::NTuple{3}, frame::B) where {dim, T, B <: OrthonormalBasis{dim}}
        dim in (2, 3) || throw(ArgumentError("the cubic class is written for dimensions 2 and 3; got $dim"))
        T === halves_eltype(T) || throw(
            ArgumentError(
                "a TensCubic stores its coefficients in the type of its components, which " *
                    "carry 1/2 and 1/3: $T cannot hold them; use $(halves_eltype(T)), which " *
                    "`TensCubic(α, β, γ, frame)` chooses"
            )
        )
        return new{dim, T, B}(map(x -> convert(T, x), data), frame)
    end
end

# Outer constructor preserving the `TensCubic{dim, T}(data, frame)` call form used by
# `_rebuild` and the constructors below — infers `B` from the frame.
TensCubic{dim, T}(data::NTuple{3}, frame::B) where {dim, T, B <: OrthonormalBasis{dim}} =
    TensCubic{dim, T, B}(data, frame)

# ── Traits ───────────────────────────────────────────────────────────────────

Base.eltype(::Type{<:TensCubic{dim, T}}) where {dim, T} = T
Base.length(::TensCubic{dim}) where {dim} = dim^4
Base.size(::TensCubic{dim}) where {dim} = (dim, dim, dim, dim)

basis(::TensCubic{dim, T}) where {dim, T} = CanonicalBasis{dim, T}()
variance(::TensCubic) = (:cont, :cont, :cont, :cont)
variance(::TensCubic, ::Integer) = :cont
coefficients(t::TensCubic) = t.data
frame(t::TensCubic) = t.frame

# ── Rebuild helper (used by the symbolic ops) ────────────────────────────────
_rebuild(t::TensCubic{dim}, new_data) where {dim} = TensCubic{dim, halves_eltype(eltype(new_data))}(new_data, frame(t))

# ── Constructors ─────────────────────────────────────────────────────────────

"""
    TensCubic(α, β, γ, frame)

Cubic tensor from its three **projector** coefficients on `(𝕁, 𝔼, 𝕋)`. For the
engineering constants use [`cubic_from_constants`](@ref).
"""
function TensCubic(α, β, γ, frame::OrthonormalBasis{dim}) where {dim}
    T = halves_eltype(promote_type(typeof(α), typeof(β), typeof(γ), eltype(frame)))
    return TensCubic{dim, T}((T(α), T(β), T(γ)), frame)
end

"""
    cubic_from_constants(C₁₁, C₁₂, C₄₄, frame) -> TensCubic

Cubic tensor from the three elastic constants, `C₄₄ = C₂₃₂₃`:

```math
\\alpha = C_{11} + 2C_{12}, \\qquad \\beta = C_{11} - C_{12},
\\qquad \\gamma = 2C_{44}.
```

`C₁₁ = C₁₂ + 2C₄₄` gives back an isotropic tensor — the identity worth
remembering, since the departure from it is what [`cubic_anisotropy`](@ref)
measures.
"""
cubic_from_constants(C₁₁, C₁₂, C₄₄, frame::OrthonormalBasis{dim}) where {dim} =
    TensCubic(C₁₁ + (dim - 1) * C₁₂, C₁₁ - C₁₂, 2C₄₄, frame)

"""
    TensCubic(KMmat::AbstractMatrix, frame)

Build a `TensCubic` from a 6×6 Kelvin-Mandel matrix **expressed in the cube
frame**. Only `KM[1,1]`, `KM[1,2]` and `KM[4,4]` are read: the matrix is assumed
to have the cubic structure, and anything else in it is discarded silently. To
project a general tensor onto the class instead, and to learn how far it was,
use [`best_fit_cubic`](@ref) or `project(A, Val(:CUBIC), …)`.
"""
TensCubic(KMmat::AbstractMatrix, frame::OrthonormalBasis{dim}) where {dim} =
    cubic_from_constants(KMmat[1, 1], KMmat[1, 2], KMmat[dim + 1, dim + 1] / 2, frame)

"""
    cubic_constants(t::TensCubic) -> (C₁₁, C₁₂, C₄₄)

The three elastic constants, the inverse of [`cubic_from_constants`](@ref).
"""
function cubic_constants(t::TensCubic{dim}) where {dim}
    α, β, γ = coefficients(t)
    return (α / dim + (dim - 1) * β / dim, α / dim - β / dim, γ / 2)
end

"""
    cubic_anisotropy(t::TensCubic) -> Real

``(C_{11} - C_{12} - 2C_{44})/C_{11} = (\\beta - \\gamma)/C_{11}``: a
Zener-type measure of how far a cubic tensor departs from an isotropic one.

Exactly zero when `β = γ`, which is exactly when the tensor is isotropic. It is
precisely the quantity a two-constant approximation of a cubic tensor throws
away.
"""
function cubic_anisotropy(t::TensCubic{dim}) where {dim}
    α, β, γ = coefficients(t)
    C₁₁ = α / dim + (dim - 1) * β / dim
    return (β - γ) / C₁₁
end

# ── components and getindex ───────────────────────────────────────────────────

"""
    components(t::TensCubic{3, T}) -> Array{T,4}

The 3×3×3×3 component array in the canonical frame.

Evaluated through `_ortho_entry` with `C₁₁ = C₂₂ = C₃₃`, `C₁₂ = C₁₃ = C₂₃` and
`C₄₄ = C₅₅ = C₆₆`, which is what a cubic tensor *is* as an orthotropic one — no
second copy of that algebra.
"""
components(t::TensCubic) = Array(_static_tensor(t))

"""
    getindex(t::TensCubic, i, j, k, l)

Single component in closed form, so that the generic algorithms that walk a
tensor element by element — `Array`, `norm`, broadcasting, `show`, `tomandel` —
do not each pay for materializing all 81.
"""
Base.@propagate_inbounds function Base.getindex(
        t::TensCubic, i::Integer, j::Integer, k::Integer, l::Integer
    )
    return _ortho_entry(basis_vectors(t.frame, :cov), _ortho_coefficients(t)..., i, j, k, l)
end

Base.IndexStyle(::Type{<:TensCubic}) = IndexCartesian()

# ── Kelvin-Mandel ────────────────────────────────────────────────────────────

"""
    mandel(t::TensCubic)

The 6×6 Kelvin-Mandel matrix in the **canonical** frame. Use
[`mandel_material`](@ref) for the sparse form in the cube frame.
"""
_mandel(t::TensCubic) = Matrix(_km_in_frame(t))

"""
    mandel_material(t::TensCubic)

The 6×6 Kelvin-Mandel matrix in the cube frame, where a cubic tensor has only
three distinct entries.
"""
function mandel_material(t::TensCubic{3, T}) where {T}
    C₁₁, C₁₂, C₄₄ = cubic_constants(t)
    z = zero(T)
    return @SMatrix [
        C₁₁ C₁₂ C₁₂  z    z    z;
        C₁₂ C₁₁ C₁₂  z    z    z;
        C₁₂ C₁₂ C₁₁  z    z    z;
        z   z   z   2C₄₄  z    z;
        z   z   z    z   2C₄₄  z;
        z   z   z    z    z   2C₄₄
    ]
end

# ── Frames that describe the same cube ───────────────────────────────────────

"""
    _same_cube_frame(A::TensCubic, B::TensCubic) -> Bool

Whether two cube frames describe the **same** cube, which for this class is a
weaker and more useful question than whether they are equal.

The three projectors are invariant under the whole octahedral group, so two
frames related by a signed permutation of the axes carry the *same*
coefficients: `Fᴬᵀ Fᴮ` being a signed permutation matrix is exactly the
condition, and it costs nine comparisons rather than enumerating 24 rotations.
That is genuinely specific to cubic symmetry — permuting the axes of an
orthotropic tensor permutes `C₁₁, C₂₂, C₃₃`, so a `TensOrtho` on a permuted
frame has its coefficients permuted (`_ortho_on_frame`).

On an element type where a comparison does not return a genuine `Bool` — a
symbolic frame — the test is not attempted and plain equality is required
instead.
"""
@inline _same_cube_frame(A::TensCubic{dim}, B::TensCubic{dim}) where {dim} = frame(A) == frame(B) || _permuted_frames(frame(A), frame(B))
@noinline _permuted_frames(FA, FB) = _frame_permutation(FA, FB) !== nothing

"""
    _frame_permutation(FA::OrthonormalBasis{3}, FB::OrthonormalBasis{3}) -> Union{NTuple{3, Int}, Nothing}

The permutation `π` such that the axis `j` of `FB` is the axis `π[j]` of `FA`
up to its sign, when `Fᴬᵀ Fᴮ` is a signed permutation matrix (within `1e-10`);
`nothing` otherwise. Two such frames carry the same orthotropic or cubic
symmetry. On an element type whose comparisons do not return a genuine `Bool`, a
symbolic frame, only equal frames are recognized, with the identity.
"""
function _frame_permutation(FA::OrthonormalBasis{dim}, FB::OrthonormalBasis{dim}) where {dim}
    EA, EB = basis_vectors(FA, :cov), basis_vectors(FB, :cov)
    is_hard_numeric(real(promote_type(eltype(EA), eltype(EB)))) ||
        return FA == FB ? ntuple(identity, Val(dim)) : nothing
    M = transpose(EA) * EB
    π = ntuple(j -> _matched_axis(M, j), Val(dim))
    return all(>(0), π) && isperm(π) ? π : nothing
end

# The row i where the column j of a signed permutation matrix holds ±1, the
# others holding zero (within 1e-10); 0 when the column is not of that form.
@noinline function _matched_axis(M, j)
    i₀ = 0
    for i in axes(M, 1)
        a = abs(M[i, j])
        if a > 0.5
            i₀ == 0 && isapprox(a, one(a); atol = 1.0e-10) || return 0
            i₀ = i
        elseif a > 1.0e-10
            return 0
        end
    end
    return i₀
end

# ── Arithmetic ───────────────────────────────────────────────────────────────
# Scalar operations (-, α*A, A*α, A/α) come from structured_tens_ops.jl. Two
# cubic tensors on the same cube add coefficient by coefficient; on different
# cubes the sum is generally fully anisotropic, and takes the generic route.

@inline function Base.:+(A::TensCubic{dim}, B::TensCubic{dim}) where {dim}
    _same_cube_frame(A, B) || return _structured_sum(+, A, B)
    return _same_frame_binary(+, A, B)
end
@inline function Base.:-(A::TensCubic{dim}, B::TensCubic{dim}) where {dim}
    _same_cube_frame(A, B) || return _structured_sum(-, A, B)
    return _same_frame_binary(-, A, B)
end

# ── Inverse, identity, zero ──────────────────────────────────────────────────

"""
    inv(t::TensCubic) -> TensCubic

`α⁻¹𝕁 + β⁻¹𝔼 + γ⁻¹𝕋`. The three projectors being orthogonal and idempotent,
the inverse is componentwise — no adjugate, no factorization, and the result is
still cubic on the same frame.
"""
Base.inv(t::TensCubic) = _rebuild(t, map(inv, coefficients(t)))

"""
    one(t::TensCubic)

The 4th-order symmetric identity `𝕀 = 𝕁 + 𝔼 + 𝕋`, cubic on the same frame.
"""
Base.one(t::TensCubic{dim, T}) where {dim, T} = _rebuild(t, (one(T), one(T), one(T)))

"""
    zero(t::TensCubic)

The zero tensor, kept **in the class and on the same frame** rather than
narrowed to a `TensISO`. Narrowing would silently change the type of an
accumulator initialized with `zero`, which has caught this package out before.
"""
Base.zero(t::TensCubic{dim, T}) where {dim, T} = _rebuild(t, (zero(T), zero(T), zero(T)))

@inline Base.literal_pow(::typeof(^), A::TensCubic, ::Val{-1}) = inv(A)
@inline Base.literal_pow(::typeof(^), A::TensCubic, ::Val{0}) = one(A)
@inline Base.literal_pow(::typeof(^), A::TensCubic, ::Val{1}) = A
@inline Base.literal_pow(::typeof(^), A::TensCubic, ::Val{n}) where {n} =
    _rebuild(A, map(x -> x^n, coefficients(A)))

@inline Base.transpose(A::TensCubic) = A
# A cubic tensor is its own transpose: the adjoint conjugates its coefficients, and
# a real tensor is its own adjoint.
@inline Base.adjoint(A::TensCubic) = conj(A)
@inline Base.adjoint(A::TensCubic{<:Any, <:Real}) = A

# ── Double contraction ───────────────────────────────────────────────────────

"""
    dcontract(A::TensCubic, B::TensCubic) -> TensCubic

`(α_Aα_B, β_Aβ_B, γ_Aγ_B)` on the same frame.

**The product stays in the class**, which neither of the other structured types
manages: `dcontract(::TensTI{4}, ::TensTI{4})` widens from five Walpole
coefficients to six, and `dcontract(::TensOrtho, ::TensOrtho)` from nine
orthotropic constants to twelve, because the product of two symmetric 3×3
blocks is not symmetric unless they commute. Here the three projectors are one-dimensional in
the sense that matters — each irreducible representation appears once — so
every cubic tensor commutes with every other on the same cube, and the product
is cubic and still major-symmetric.

If the two frames do not describe the same cube the product is generally fully
anisotropic and the generic method is taken.
"""
function Tensors.dcontract(A::TensCubic{dim}, B::TensCubic{dim}) where {dim}
    _same_cube_frame(A, B) ||
        return Tensors.dcontract(generic_tens(A), generic_tens(B))
    return _rebuild(A, coefficients(A) .* coefficients(B))
end

# ── Symmetry ─────────────────────────────────────────────────────────────────

LinearAlgebra.issymmetric(::TensCubic) = true
Tensors.isminorsymmetric(::TensCubic) = true
# Automatic, and not by construction: the three projectors are symmetric, so any
# combination of them is. It is why a cubic *localization* tensor is
# major-symmetric although a localization tensor in general is not.
Tensors.ismajorsymmetric(::TensCubic) = true

# ── Class predicates and the unified accessors ───────────────────────────────

isisotropic(::TensCubic) = false
istransverselyisotropic(::TensCubic) = false
isorthotropic(::TensCubic) = false

"""
    iscubic(t) -> Bool

Whether `t` is stored as a [`TensCubic`](@ref). A *type-level* query, like
[`isisotropic`](@ref) and [`istransverselyisotropic`](@ref): it says what the container guarantees,
not whether the components happen to satisfy a tighter symmetry.
"""
iscubic(::TensCubic) = true
iscubic(::Any) = false

symmetry(::TensCubic) = :CUBIC
reference(t::TensCubic) = frame(t)

# ── express / components ─────────────────────────────────────────────────
#
# Same reasoning as for `TensTI{4}` and `TensOrtho`, and the same three methods.
# A `TensCubic` stores its coefficients with `basis` canonical and the cube
# frame kept separately, so re-expressing it in another orthonormal basis is a
# genuine multi-index rotation: wrapping the stored components in the new basis
# would relabel them and silently return a different physical tensor. The
# rotation is done in closed form, for `TensOrtho` as well: in an orthonormal
# basis ℬ the tensor has the same coefficients with its frame written in ℬ, and
# `_ortho_entry` gives its components there, exact for every element type,
# without the 81 canonical ones rotated index by index. A left-handed ℬ needs no
# care: each frame vector enters the formula an even number of times.
function express(t::Union{TensOrtho{4, dim, T}, TensCubic{dim, T}}, ℬ::OrthonormalBasis{dim, T}) where {dim, T}
    F = basis_vectors(frame(t), :cov)
    Tf = promote_type(T, eltype(F))
    E = transpose(SMatrix{dim, dim, Tf}(basis_vectors(ℬ, :cov))) * SMatrix{dim, dim, Tf}(F)
    C = _ortho_coefficients(t)
    S = SymmetricTensor{4, dim}((i, j, k, l) -> @inbounds _ortho_entry(E, C..., i, j, k, l))
    return Tens(S, ℬ, variance(t))
end

# The nine orthotropic coefficients, a cubic tensor being an orthotropic one
# with C₁₁ = C₂₂ = C₃₃, C₁₂ = C₁₃ = C₂₃ and C₄₄ = C₅₅ = C₆₆.
_ortho_coefficients(t::TensOrtho{4}) = coefficients(t)
_ortho_coefficients(t::TensCubic{3}) =
    ((C₁₁, C₁₂, C₄₄) = cubic_constants(t); (C₁₁, C₁₁, C₁₁, C₁₂, C₁₂, C₁₂, C₄₄, C₄₄, C₄₄))
components(t::TensCubic{dim, T}, ℬ::OrthonormalBasis{dim, T}, v::NTuple{4, Symbol}) where {dim, T} =
    components(_as_canonical_tens(t), ℬ, v)
components(t::TensCubic, ::NTuple{4, Symbol}) = components(t)

# ── Display ──────────────────────────────────────────────────────────────────

function Base.show(io::IO, A::TensCubic)
    α, β, γ = coefficients(A)
    print(io, "(", α, ") 𝕁 + (", β, ") 𝔼 + (", γ, ") 𝕋")
    return print(io, "\n  cube frame: ", basis_vectors(A.frame, :cov))
end

function pprint(A::TensCubic)
    α, β, γ = coefficients(A)
    C₁₁, C₁₂, C₄₄ = cubic_constants(A)
    println("(", α, ") 𝕁 + (", β, ") 𝔼 + (", γ, ") 𝕋")
    println("  C₁₁ = ", C₁₁, ", C₁₂ = ", C₁₂, ", C₄₄ = ", C₄₄)
    return println("  cube frame: ", basis_vectors(A.frame, :cov))
end

##############################################################################
# Exports
##############################################################################

export TensCubic, cubic_from_constants, cubic_constants, cubic_anisotropy

# Structured tensors: their decomposition (the compact `show`), then their
# Kelvin–Mandel matrix.
function Base.show(io::IO, ::MIME"text/plain", A::Union{TensISO, TensTI, TensOrtho, TensCubic})
    println(io, typeof(A))
    print(io, "→ decomposition: ")
    show(io, A)
    return _show_km(io, A)
end

_show_km(io::IO, A::AbstractTens{2}) = nothing
function _show_km(io::IO, A::AbstractTens{4})
    print(io, "\n→ KM: ")
    return show(io, MIME"text/plain"(), mandel(A))
end
function _show_km(io::IO, A::TensOrtho{4})
    print(io, "\n→ KM (material frame): ")
    show(io, MIME"text/plain"(), mandel_material(A))
    print(io, "\n→ KM (canonical frame): ")
    return show(io, MIME"text/plain"(), mandel(A))
end
