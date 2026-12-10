using ForwardDiff

"""
    PointwiseGeometry{X,R,G} <: AbstractGeometry

The geometry of a chart as three functions of the point `x` (an `AbstractVector`
of coordinates), for differential operators by automatic differentiation:

- `χ_func(x)` : the Lamé coefficients at `x`;
- `R_func(x)` : the matrix whose columns are the unit vectors of the
  normalized basis at `x`, in Cartesian components, a rotation when the chart
  is orthogonal;
- `Γ_func(x)` : the Christoffel symbols at `x`, `Γ[i,j,k] = Γᵏᵢⱼ`.

A fourth field says whether the unit vectors are orthogonal: the predefined
charts and the pointwise [`Submanifold`](@ref) are, `CoordinateSystem(OM_func,
dim)` accepts any chart. The operators are the same; on an oblique chart the
gradient raises its last index with the metric of the normalized basis and
`curl` lowers the field with it.

A [`CoordinateSystem`](@ref) of this geometry takes fields as functions of the
point and returns functions of the point: `grad(f, CS)` is `x₀ -> ∇f(x₀)`. The
bases and the Lamé coefficients depend on the point too, and are read with it:
`normalized_basis(CS, x₀)`, `lame_coefficients(CS, x₀)`, ….

Predefined: `coorsys_cartesian(PointwiseGeometry)`, `coorsys_polar(PointwiseGeometry)`,
`coorsys_cylindrical(PointwiseGeometry)`, `coorsys_spherical(PointwiseGeometry)`,
each with an optional element type (`Float64` by default);
`coorsys_spheroidal(PointwiseGeometry, c)`,
`coorsys_spheroidal_oblate(PointwiseGeometry, c)`,
`coorsys_ellipsoidal(PointwiseGeometry, h₂, h₃)` and
`coorsys_toroidal(PointwiseGeometry, a)`; any chart from its
position vector with `CoordinateSystem(OM_func, dim, T)`.
"""
struct PointwiseGeometry{X, R, G, F} <: AbstractGeometry
    # The three functions are type parameters rather than `::Function` fields,
    # so that what they return is inferred.
    χ_func::X   # x -> Vector of Lamé coefficients
    R_func::R   # x -> Matrix  (columns = unit vectors eᵢ in Cartesian frame)
    Γ_func::G   # x -> Array{T,3}  Γ[i,j,k] = Γᵏᵢⱼ
    frames::F   # _RotatedFrames(), _CanonicalFrames() or _ObliqueFrames(jacobian_func)
end

# What the unit vectors of a pointwise chart are at every point, as a type, so
# that the normalized basis has a type that does not depend on the point and
# the orthogonal charts skip the metric of that basis at compile time: rotated
# (a `RotatedBasis`, even where it happens to be the identity), canonical (the
# Cartesian system), or oblique (a general `Basis`). An oblique chart carries
# the Jacobian of its position vector, `x -> [𝐚₁ … 𝐚ₙ]`: the Lamé coefficients,
# the metric and the volume factor are all read from one evaluation of it.
abstract type _OrthogonalFrames end
struct _RotatedFrames <: _OrthogonalFrames end
struct _CanonicalFrames <: _OrthogonalFrames end
struct _ObliqueFrames{J}
    jacobian_func::J
end
PointwiseGeometry(χ_func, R_func, Γ_func) = PointwiseGeometry(χ_func, R_func, Γ_func, _RotatedFrames())

# The pointwise systems, and how a dimension and an element type make one. A
# pointwise submanifold shares the geometry and the operators; it differentiates
# along its `nderiv` surface coordinates only.
const _PointwiseSystem{dim, T} = Union{CoordinateSystem{dim, T, <:PointwiseGeometry}, Submanifold{dim, T, <:PointwiseGeometry}}
CoordinateSystem{dim, T}(g::PointwiseGeometry) where {dim, T <: Real} =
    CoordinateSystem{dim, T, typeof(g)}(g)
_pointwise_system(::Val{dim}, ::Type{T}, χ_func, R_func, Γ_func) where {dim, T} =
    CoordinateSystem{dim, T}(PointwiseGeometry(χ_func, R_func, Γ_func))

# The three functions of a pointwise system.
_χ_func(CS::_PointwiseSystem) = getfield(CS, :geometry).χ_func
_R_func(CS::_PointwiseSystem) = getfield(CS, :geometry).R_func
_Γ_func(CS::_PointwiseSystem) = getfield(CS, :geometry).Γ_func
_frames(CS::_PointwiseSystem) = getfield(CS, :geometry).frames

# The point as a static vector of the coordinates along which the system
# differentiates (all of them for a coordinate system, the surface ones for a
# submanifold): the chunk of ForwardDiff is then known to the compiler, and the
# derivatives of a field are inferred.
_static_point(::CoordinateSystem{dim}, x) where {dim} = SVector{dim}(x)
_static_point(::Submanifold{dim}, x) where {dim} = SVector{dim - 1}(x)

# The Lamé coefficients χᵢ = |𝐚ᵢ|, the norms of the columns of the Jacobian.
_column_norms(J) = [sqrt(sum(abs2, view(J, :, i))) for i in axes(J, 2)]

# The Lamé coefficients at `x₀` and the inverse metric ĝ⁻¹ of the normalized
# basis, which enters only on an oblique chart: the gradient, computed as
# covariant components ∇ᵢ/χᵢ in the normalized basis, is returned with
# contravariant ones, so that every operator reads and returns the same
# components. With g = JᵀJ the metric of the natural basis and D = diag(χ),
# ĝ = D⁻¹gD⁻¹, so ĝ⁻¹ = D g⁻¹ D.
_lame_and_inverse_metric(::_OrthogonalFrames, CS, x₀) = (_χ_func(CS)(x₀), nothing)
function _lame_and_inverse_metric(fr::_ObliqueFrames, CS, x₀)
    J = fr.jacobian_func(x₀)
    χ = _column_norms(J)
    return χ, χ .* inv(transpose(J) * J) .* transpose(χ)
end
_raise_last(::Nothing, G) = G
_raise_last(ĝinv::AbstractMatrix, G) = reshape(reshape(G, :, size(ĝinv, 1)) * ĝinv, size(G))

# The covariant components vₖ = 𝐚ₖ ⋅ 𝐯 of a field of physical components f on
# the unit vectors, as a function of the point, for `curl`: χₖfₖ on an
# orthogonal chart, g (f/χ) on an oblique one.
_covariant_field(::_OrthogonalFrames, χ, f_arr, ::Val{dim}) where {dim} = x -> SVector{dim}(χ(x) .* f_arr(x))
_covariant_field(fr::_ObliqueFrames, χ, f_arr, ::Val{dim}) where {dim} =
    x -> (J = fr.jacobian_func(x); SVector{dim}(transpose(J) * (J * (f_arr(x) ./ _column_norms(J)))))

# The Lamé coefficients and the volume factor det[𝐚₁ … 𝐚ₙ] at `x₀`, for `curl`.
function _lame_and_volume(::_OrthogonalFrames, CS::_PointwiseSystem{dim}, x₀) where {dim}
    χ₀ = _χ_func(CS)(x₀)
    return χ₀, det(SMatrix{dim, dim}(_R_func(CS)(x₀))) * prod(χ₀)
end
function _lame_and_volume(fr::_ObliqueFrames, CS::_PointwiseSystem{dim}, x₀) where {dim}
    J = fr.jacobian_func(x₀)
    return _column_norms(J), det(SMatrix{dim, dim}(J))
end

# ─────────────────────────────────────────────────────────────────
# Christoffel symbol helpers
# ─────────────────────────────────────────────────────────────────

"""
Compute Christoffel symbols for an **orthogonal** system from the Jacobian of
the Lamé-coefficient function.

Convention: `Γ[i,j,k] = Γᵏᵢⱼ`.
"""
function _christoffel_orthogonal(χ::AbstractVector, ∂χ::AbstractMatrix)
    # ∂χ[k,i] = ∂χₖ/∂xⁱ  (Jacobian: row=Lamé index, col=coordinate index)
    dim = length(χ)
    T = eltype(∂χ)
    Γ = zeros(T, dim, dim, dim)
    for i in 1:dim, j in 1:dim, k in 1:dim
        if i == j == k
            Γ[i, j, k] = ∂χ[k, i] / χ[k]
        elseif i == j && i != k
            Γ[i, j, k] = -(χ[i] / χ[k]^2) * ∂χ[i, k]
        elseif i != j && k == j
            Γ[i, j, k] = ∂χ[j, i] / χ[j]
        elseif i != j && k == i
            Γ[i, j, k] = ∂χ[i, j] / χ[i]
            # else 0
        end
    end
    return Γ
end

"""
Compute Christoffel symbols from position vector function `OM` via nested AD.
`OM_func(x)` returns a vector of Cartesian coordinates.
"""
function _christoffel_from_OM(OM_func::F, x::AbstractVector) where {F}
    dim = length(x)
    # Jacobian J[α,i] = ∂OM[α]/∂x[i]
    J = ForwardDiff.jacobian(OM_func, x)
    # Metric function g(y) = J(y)'J(y)
    g_func(y) = let Jy = ForwardDiff.jacobian(OM_func, y)
        Jy' * Jy
    end
    # Reshape flat Jacobian of metric into 3-array:
    #   dg[a,b,c] = ∂g[a,b]/∂x[c]
    # (column-major: vec(g)[(b-1)*dim+a] = g[a,b], so dg_flat[(b-1)*dim+a, c] = ∂g[a,b]/∂x[c])
    dg = reshape(ForwardDiff.jacobian(y -> vec(g_func(y)), x), dim, dim, dim)
    return _christoffel_from_metric(inv(J' * J), dg)
end

# Γᵏᵢⱼ = ½ gᵏˡ (∂ᵢgⱼₗ + ∂ⱼgᵢₗ − ∂ₗgᵢⱼ), from the inverse metric and
# dg[a, b, c] = ∂g[a, b]/∂x[c]. The position vector may capture a parameter that carries a derivative: the
# element type is that of the metric, not that of the point.
function _christoffel_from_metric(ginv::AbstractMatrix, dg::AbstractArray{<:Any, 3})
    dim = size(ginv, 1)
    Tg = promote_type(eltype(ginv), eltype(dg))
    Γ = zeros(Tg, dim, dim, dim)
    for i in 1:dim, j in 1:dim, k in 1:dim
        val = zero(Tg)
        for l in 1:dim
            val += ginv[k, l] * (dg[l, j, i] + dg[l, i, j] - dg[j, i, l])
        end
        Γ[i, j, k] = val / 2
    end
    return Γ
end

# ─────────────────────────────────────────────────────────────────
# Covariant derivative correction: ∇ᵢtʲ… += Γᵢₖʲ tᵏ…
# ─────────────────────────────────────────────────────────────────

"""
Apply the Christoffel correction to a rank-`order` tensor in natural contravariant components.
`t_arr` : array of natural contravariant components (size dim^order)
`Γᵢ`    : Γ[i,:,:] slice (dim×dim matrix, entry [k,j] = Γᵏᵢₖ ... = Γᵏᵢⱼ)
"""
function _apply_christoffel(t_arr::AbstractArray, Γᵢ::AbstractMatrix)
    dim = size(Γᵢ, 1)
    order = ndims(t_arr)
    result = zero(t_arr)
    for o in 1:order
        for idx in CartesianIndices(t_arr)
            j = idx[o]
            for k in 1:dim
                new_idx = CartesianIndex(ntuple(s -> s == o ? k : idx[s], order))
                result[idx] += Γᵢ[k, j] * t_arr[new_idx]
            end
        end
    end
    return result
end

_apply_christoffel(t_arr::Number, ::AbstractMatrix) = zero(t_arr)

# ─────────────────────────────────────────────────────────────────
# χ outer product helper: builds χ^⊗order for natural-frame conversions
# ─────────────────────────────────────────────────────────────────

"""
Return an array of shape (dim, dim, ...) (`order` times) where entry [i₁,…,iₙ] = χᵢ₁ ⋯ χᵢₙ.
The order is a type, so that the dimension of the array is inferred.
"""
function _χ_outer(χ::AbstractVector, ::Val{order}) where {order}
    dim = length(χ)
    result = ones(eltype(χ), ntuple(_ -> dim, Val(order)))
    for o in 1:order
        result = result .* reshape(χ, ntuple(k -> k == o ? dim : 1, Val(order)))
    end
    return result
end

# ─────────────────────────────────────────────────────────────────
# Point-wise covariant derivative ∂
# Returns a plain scalar or Array (ForwardDiff-compatible)
# ─────────────────────────────────────────────────────────────────

# A field as a function of plain values: the components of a tensor, a number
# or an array as it is.
_plain_value(v::AbstractTens) = Array(v)
_plain_value(v) = v
_plain_field(f) = x -> _plain_value(f(x))

"""
    ∂(f::Function, i::Integer, CS::_PointwiseSystem, x₀)

Covariant derivative of `f` with respect to the `i`-th coordinate, evaluated at `x₀`.

`f` must accept an `AbstractVector` of length `dim` and return either a scalar or a
plain `Array` of **physical (normalized-frame) components** of the tensor field.
Returns a plain scalar or plain `Array` (suitable for further `ForwardDiff` differentiation).

See also `grad`, `divergence`, `curl`, `laplacian`, `hess`, `symgrad` for high-level operators that wrap
results in `AbstractTens`.
"""
function ∂(f::Function, i::Integer, CS::_PointwiseSystem{dim, T}, x₀::AbstractVector) where {dim, T}
    f_arr = _plain_field(f)
    return _∂(f_arr(x₀), f_arr, i, CS, x₀)
end

# A scalar field: the plain partial derivative, no Christoffel correction.
_∂(::Number, f_arr::F, i, CS, x₀) where {F} = ForwardDiff.gradient(f_arr, _static_point(CS, x₀))[i]

_∂(val::AbstractArray, f_arr, i, CS, x₀) = _covariant_derivative(_covariant_data(val, f_arr, CS, x₀), i, size(val))

# What the covariant derivatives of an array field share at a point, whatever
# the direction: the Jacobian of its natural contravariant components
# t_nat = t_phys / (χᵢ₁ ⋯ χᵢₙ), one column per direction, these components, the
# Christoffel symbols and the products χᵢ₁ ⋯ χᵢₙ. `grad` and `divergence` take
# every direction from one of these.
function _covariant_data(val::AbstractArray{<:Any, order}, f_arr::F, CS, x₀) where {order, F}
    χ = _χ_func(CS)
    scale = _χ_outer(χ(x₀), Val(order))
    Jac = ForwardDiff.jacobian(x -> vec(f_arr(x) ./ _χ_outer(χ(x), Val(order))), _static_point(CS, x₀))
    return (; Jac, val_nat = Array(val ./ scale), Γ = _Γ_func(CS)(x₀), scale)
end

# ∇ᵢt in physical components: the partial derivative and the Christoffel
# correction in the natural frame, brought back to the normalized one.
_covariant_derivative(d, i, sz) = (reshape(d.Jac[:, i], sz) .+ _apply_christoffel(d.val_nat, d.Γ[i, :, :])) .* d.scale

# ─────────────────────────────────────────────────────────────────
# Point-wise basis accessors (the exact geometry stores them as fields)
# ─────────────────────────────────────────────────────────────────

"""
    normalized_basis(CS::_PointwiseSystem, x₀) → AbstractBasis

Return the normalized basis at point `x₀`, of unit vectors, of a type that does
not depend on the point: a `RotatedBasis` on an orthogonal chart (even where it
is the identity), the `CanonicalBasis` on the Cartesian system, a general
`Basis` on an oblique chart.
"""
function normalized_basis(CS::_PointwiseSystem{dim, T}, x₀::AbstractVector) where {dim, T}
    R = _R_func(CS)(x₀)
    # The dimension is that of the system: no dispatch on the size of `R`.
    return _normalized_basis(_frames(CS), Matrix{eltype(R)}(R), Val(dim))
end
_normalized_basis(::_RotatedFrames, R, ::Val{dim}) where {dim} = RotatedBasis(R, Val(dim), Val(:typed))
_normalized_basis(::_CanonicalFrames, R, ::Val{dim}) where {dim} = CanonicalBasis{dim, eltype(R)}()
_normalized_basis(::_ObliqueFrames, E, ::Val{dim}) where {dim} = Basis(E, Val(:full), Val(dim))

"""
    natural_basis(CS::_PointwiseSystem, x₀) → AbstractBasis

Return the natural (non-normalized) basis at point `x₀`: the normalized basis
scaled by the Lamé coefficients.
"""
function natural_basis(CS::_PointwiseSystem{dim, T}, x₀::AbstractVector) where {dim, T}
    ℬnorm = normalized_basis(CS, x₀)
    χ = _χ_func(CS)(x₀)
    ET = eltype(χ)
    return Basis(ℬnorm, Vector{ET}(χ))
end

"""
    natural_vectors(CS::_PointwiseSystem, x₀, i, var=:cov) → AbstractTens

Return the `i`-th natural basis vector at point `x₀`, either `𝐚ᵢ = χᵢ 𝐞ᵢ`
(`var=:cov`) or the dual vector `𝐚ⁱ` (`var=:cont`), in the normalized basis:
`𝐚ᵢ` has the contravariant components `χᵢ δᵢⱼ` there, `𝐚ⁱ` the covariant ones
`δⁱⱼ / χᵢ`.
"""
natural_vectors(CS::_PointwiseSystem, x₀::AbstractVector, i::Integer, var::Symbol = :cov) = _by_variance(natural_vectors, var, CS, x₀, i)

function natural_vectors(CS::_PointwiseSystem{dim}, x₀::AbstractVector, i::Integer, ::Val{:cov}) where {dim}
    χ = _χ_func(CS)(x₀)
    ET = eltype(χ)
    data = Vec{dim}(j -> j == i ? χ[i] : zero(ET))
    return Tens(data, normalized_basis(CS, x₀), (:cont,))
end

function natural_vectors(CS::_PointwiseSystem{dim}, x₀::AbstractVector, i::Integer, ::Val{:cont}) where {dim}
    χ = _χ_func(CS)(x₀)
    ET = eltype(χ)
    data = Vec{dim}(j -> j == i ? one(ET) / χ[i] : zero(ET))
    return Tens(data, normalized_basis(CS, x₀), (:cov,))
end

"""
    unit_vectors(CS::_PointwiseSystem, x₀, i) → AbstractTens

Return the `i`-th unit vector of the normalized basis at point `x₀`.
"""
function unit_vectors(CS::_PointwiseSystem{dim, T}, x₀::AbstractVector, i::Integer) where {dim, T}
    ℬnorm = normalized_basis(CS, x₀)
    ET = eltype(_χ_func(CS)(x₀))
    data = Vec{dim}(j -> j == i ? one(ET) : zero(ET))
    return Tens(data, ℬnorm, (:cont,))
end

# ─────────────────────────────────────────────────────────────────
# Point-wise accessors (override AbstractCoorSystem field access)
# ─────────────────────────────────────────────────────────────────

lame_coefficients(CS::_PointwiseSystem, x::AbstractVector) = _χ_func(CS)(x)
christoffel(CS::_PointwiseSystem, x::AbstractVector) = _Γ_func(CS)(x)

# ─────────────────────────────────────────────────────────────────
# Internal raw operators — return plain Arrays (ForwardDiff-safe)
# Used internally by laplacian and hess to avoid creating bases with Dual numbers
# ─────────────────────────────────────────────────────────────────

function _grad_raw(f::Function, CS::_PointwiseSystem{dim}) where {dim}
    return function (x₀::AbstractVector)
        f_arr = _plain_field(f)
        val = f_arr(x₀)
        χ, ĝinv = _lame_and_inverse_metric(_frames(CS), CS, x₀)
        # The buffer must hold both the geometry (χ, from the coordinate system)
        # and the field value. Taking `eltype(χ)` alone makes the operators
        # undifferentiable with respect to a parameter carried by the *field*:
        # the system is built at a `Float64` point, so a `Dual`-valued field had
        # nowhere to go and the call failed converting a `Dual` to a `Float64`.
        # Promoting costs nothing when both are `Float64`.
        G = _grad_at(val, f_arr, CS, χ, promote_type(eltype(χ), eltype(val)), x₀)
        return _raise_last(ĝinv, G)
    end
end

# The covariant components ∇ᵢ/χᵢ in the normalized basis, along the directions
# of differentiation; on a submanifold the normal one vanishes.
function _grad_at(::Number, f_arr::F, CS::_PointwiseSystem{dim}, χ, ET, x₀) where {F, dim}
    ∇f = ForwardDiff.gradient(f_arr, _static_point(CS, x₀))
    return [i ≤ nderiv(CS) ? ∇f[i] / χ[i] : zero(ET) for i in 1:dim]
end

function _grad_at(val::AbstractArray, f_arr, CS::_PointwiseSystem{dim}, χ, ET, x₀) where {dim}
    order = ndims(val)
    result = zeros(ET, size(val)..., dim)
    d = _covariant_data(val, f_arr, CS, x₀)
    for i in 1:nderiv(CS)
        result[fill(:, order)..., i] = _covariant_derivative(d, i, size(val)) ./ χ[i]
    end
    return result
end

function _div_raw(f::Function, CS::_PointwiseSystem{dim}) where {dim}
    return function (x₀::AbstractVector)
        f_arr = _plain_field(f)
        val = f_arr(x₀)
        χ = _χ_func(CS)(x₀)
        order = ndims(val)
        result_size = Base.front(size(val))
        # Same promotion as in `_grad_raw`: the buffer holds geometry *and*
        # field, so a field carrying `Dual` numbers stays differentiable.
        result = zeros(promote_type(eltype(χ), eltype(val)), result_size...)
        d = _covariant_data(val, f_arr, CS, x₀)
        for i in 1:nderiv(CS)
            cov_∂ = _covariant_derivative(d, i, size(val))
            sl = selectdim(cov_∂, order, i)
            result .+= sl ./ χ[i]
        end
        return ndims(result) == 0 ? result[] : result
    end
end

# ─────────────────────────────────────────────────────────────────
# Public differential operators — return AbstractTens or scalar
# ─────────────────────────────────────────────────────────────────

"""
    grad(f::Function, CS::_PointwiseSystem) -> Function

Return a function `x₀ -> gradient` as an `AbstractTens` in the normalized basis at `x₀`.
- If `f` returns a scalar, the gradient is a rank-1 `AbstractTens`.
- If `f` returns a rank-`n` `AbstractTens` or array, the gradient is a rank-`n+1` `AbstractTens`.
"""
function grad(f::Function, CS::_PointwiseSystem{dim}) where {dim}
    return function (x₀::AbstractVector)
        f_arr = _plain_field(f)
        val = f_arr(x₀)
        G = _grad_raw(f_arr, CS)(x₀)
        return _grad_tens(val, G, normalized_basis(CS, x₀))
    end
end

# The gradient of a scalar field is a vector; of an order-n field, order n + 1.
_grad_tens(::Number, G, ℬ::AbstractBasis{dim}) where {dim} = Tens(_vector_storage(i -> G[i], Val(dim), eltype(G)), ℬ, (:cont,))
_grad_tens(::AbstractArray, G, ℬ) = _frame_tens(G, ℬ)

# A tensor of contravariant components `A` in the normalized basis `ℬ`, stored as
# `Tens(A, ℬ, …)` would store it but decided at the dimension and order the types
# carry, so that the result is inferred.
_frame_tens(A::AbstractArray{<:Any, order}, ℬ::AbstractBasis{dim}) where {order, dim} =
    Tens(_static_tensor(A, Val(dim), Val(order)), ℬ, ntuple(_ -> :cont, Val(order)))
# In the canonical basis (the Cartesian system) the dimension is passed to the
# tensor, which an array of order 3 does not carry in its type.
_frame_tens(A::AbstractArray{<:Any, order}, ::CanonicalBasis{dim}) where {order, dim} =
    TensCanonical(_static_tensor(A, Val(dim), Val(order)), Val(dim))

"""
    symgrad(f::Function, CS::_PointwiseSystem) -> Function

Return a function `x₀ -> symmetric gradient` as an `AbstractTens{2}` in the normalized
basis at `x₀`. Applies to vector-valued functions `f`.
"""
symgrad(f::Function, CS::_PointwiseSystem) = _gradient_part(f, CS, +)

# The symmetric (`+`) or skew (`-`) part (G ± Gᵀ)/2 of the gradient of a vector
# field, from its plain matrix of components.
function _gradient_part(f::Function, CS::_PointwiseSystem, op::Op) where {Op}
    f_arr = _plain_field(f)
    return function (x₀::AbstractVector)
        G = _grad_raw(f_arr, CS)(x₀)
        return _frame_tens(op(G, permutedims(G, (2, 1))) / 2, normalized_basis(CS, x₀))
    end
end

"""
    divergence(f::Function, CS::_PointwiseSystem) -> Function

Return a function `x₀ -> divergence` as a scalar (if `f` is a vector field) or
`AbstractTens` (if `f` is a tensor field of order ≥ 2).

`f` may return a plain `Array` or an `AbstractTens` (components are extracted via `Array`).
"""
function divergence(f::Function, CS::_PointwiseSystem{dim}) where {dim}
    return function (x₀::AbstractVector)
        return _div_tens(_div_raw(f, CS)(x₀), CS, x₀)
    end
end

# The divergence of a vector field is a number; of an order-n field, order n − 1.
_div_tens(d::Number, CS, x₀) = d
_div_tens(d::AbstractArray, CS, x₀) = _frame_tens(d, normalized_basis(CS, x₀))

"""
    laplacian(f::Function, CS::_PointwiseSystem) -> Function

Return a function `x₀ -> Laplacian` (scalar). Uses the raw (plain-array) gradient and
divergence internally, so it is fully compatible with `ForwardDiff` differentiation.
"""
function laplacian(f::Function, CS::_PointwiseSystem{dim}) where {dim}
    f_arr = _plain_field(f)
    return x₀ -> _div_raw(_grad_raw(f_arr, CS), CS)(x₀)
end

"""
    hess(f::Function, CS::_PointwiseSystem) -> Function

Return a function `x₀ -> Hessian` as an `AbstractTens{2}` in the normalized basis.
Uses the raw (plain-array) double gradient internally.
"""
function hess(f::Function, CS::_PointwiseSystem{dim}) where {dim}
    f_arr = _plain_field(f)
    return function (x₀::AbstractVector)
        H = _grad_raw(_grad_raw(f_arr, CS), CS)(x₀)
        return _frame_tens(H, normalized_basis(CS, x₀))
    end
end

"""
    skewgrad(f::Function, CS::_PointwiseSystem) -> Function

Return a function `x₀ -> skew part of the gradient` as an `AbstractTens{2}` in
the normalized basis at `x₀`, for a vector field `f`: the tensor of
infinitesimal rotation when `f` is a displacement.
"""
skewgrad(f::Function, CS::_PointwiseSystem) = _gradient_part(f, CS, -)

# The element type bounded, so that these are more specific than the refusal that follows.
"""
    curl(f::Function, CS::CoordinateSystem{3,T,<:PointwiseGeometry}) -> Function
    curl(f::Function, CS::CoordinateSystem{2,T,<:PointwiseGeometry}) -> Function

Return a function `x₀ -> curl` of the vector field `f`, whose values are its
components in the normalized basis: an `AbstractTens{1,3}` in that basis at
`x₀` in dimension 3, the number normal to the plane in dimension 2. The same
formula as on an exact chart, from the covariant components `vₖ = χₖ fₖ` of the
field and the signed volume `J = det(R) Πχᵢ` of the natural basis, by automatic
differentiation; a parameter carried by the field as a `Dual` goes through. On an
oblique chart `vₖ = χₖ ĝₖⱼ fʲ`, with `ĝ` the metric of the normalized basis.
"""
curl(f::Function, CS::CoordinateSystem{3, <:Real, <:PointwiseGeometry}) = x₀ -> _curl_at(f, CS, x₀)
curl(f::Function, CS::CoordinateSystem{2, <:Real, <:PointwiseGeometry}) = x₀ -> _curl_at(f, CS, x₀)
curl(::Function, CS::_PointwiseSystem) = throw(
    ArgumentError(
        "curl: a vector field on a pointwise coordinate system of dimension 2 or 3 is needed, " *
            "got a $(nameof(typeof(CS))) of dimension $(dimension(CS)); " *
            "`skewgrad(f, CS)`, the skew part of the gradient, is defined in any case."
    )
)

function _curl_at(f, CS::_PointwiseSystem{dim}, x₀::AbstractVector) where {dim}
    f_arr = _plain_field(f)
    fr = _frames(CS)
    # M[k, i] = ∂ᵢvₖ, the covariant components vₖ = 𝐚ₖ ⋅ 𝐯. At a static point,
    # so that the chunk is the dimension and the Jacobian a static matrix of
    # an inferred type.
    M = ForwardDiff.jacobian(_covariant_field(fr, _χ_func(CS), f_arr, Val(dim)), SVector{dim}(x₀))
    χ₀, J = _lame_and_volume(fr, CS, x₀)
    return _curl_tens(_epsilon_contraction((i, k) -> M[k, i] / J, Val(dim)), χ₀, CS, x₀)
end

# Contravariant components cᵖ in the natural basis, χₚcᵖ in the normalized one.
_curl_tens(c::Vec{3}, χ₀, CS, x₀) = Tens(Vec{3}(ntuple(p -> χ₀[p] * c[p], Val(3))), normalized_basis(CS, x₀), (:cont,))
_curl_tens(c::Number, χ₀, CS, x₀) = c

# ─────────────────────────────────────────────────────────────────
# Predefined factory functions
# ─────────────────────────────────────────────────────────────────

"""
    coorsys_cartesian(PointwiseGeometry, T = Float64)
    coorsys_cartesian(PointwiseGeometry, Val(dim), T = Float64)

Numerical Cartesian coordinate system, of dimension 3 with the coordinates
`(x, y, z)` unless a dimension is given: `Val(2)` for the plane, or any other.
"""
coorsys_cartesian(G::Type{PointwiseGeometry}, ::Type{T} = Float64) where {T <: Real} = coorsys_cartesian(G, Val(3), T)
function coorsys_cartesian(::Type{PointwiseGeometry}, ::Val{dim}, ::Type{T} = Float64) where {dim, T <: Real}
    χ_func = x -> fill(one(x[1]), dim)
    R_func = x -> [i == j ? one(x[1]) : zero(x[1]) for i in 1:dim, j in 1:dim]
    Γ_func = x -> zeros(typeof(x[1]), dim, dim, dim)
    return CoordinateSystem{dim, T}(PointwiseGeometry(χ_func, R_func, Γ_func, _CanonicalFrames()))
end

"""
    coorsys_polar(PointwiseGeometry, T = Float64)

Numerical polar coordinate system. Coordinates: (r, θ). Lamé coefficients: (1, r).
"""
coorsys_polar(::Type{PointwiseGeometry}, ::Type{T} = Float64) where {T <: Real} =
    _pointwise_system(PolarChart(), T)

"""
    coorsys_cylindrical(PointwiseGeometry, T = Float64)

Numerical cylindrical coordinate system. Coordinates: (r, θ, z). Lamé coefficients: (1, r, 1).
"""
coorsys_cylindrical(::Type{PointwiseGeometry}, ::Type{T} = Float64) where {T <: Real} =
    _pointwise_system(CylindricalChart(), T)

"""
    coorsys_spherical(PointwiseGeometry, T = Float64)

Numerical spherical coordinate system. Coordinates: (θ, ϕ, r) — same convention as
`coorsys_spherical()`. Lamé coefficients: (r, r·sin(θ), 1).
"""
coorsys_spherical(::Type{PointwiseGeometry}, ::Type{T} = Float64) where {T <: Real} =
    _pointwise_system(SphericalChart(), T)

# A pointwise system from a chart: its closed-form Lamé coefficients and unit
# vectors, the Christoffel symbols from the derivatives of the former.
function _pointwise_system(chart::AbstractChart{dim}, ::Type{T}) where {dim, T <: Real}
    χ_func = (x::AbstractVector{<:Number}) -> collect(_lame(chart, x))
    R_func = (x::AbstractVector{<:Number}) -> Matrix(_frame(chart, x))
    Γ_func = (x::AbstractVector{<:Number}) -> begin
        χ = χ_func(x)
        ∂χ = ForwardDiff.jacobian(χ_func, SVector{dim}(x))
        _christoffel_orthogonal(χ, ∂χ)
    end
    return _pointwise_system(Val(dim), T, χ_func, R_func, Γ_func)
end

"""
    coorsys_spheroidal(PointwiseGeometry, c)

Numerical prolate spheroidal coordinate system of semi-focal distance `c`.
Coordinates: (ϕ, p, q) — same convention as `coorsys_spheroidal()`, see
[`ProlateSpheroidalChart`](@ref).
"""
coorsys_spheroidal(::Type{PointwiseGeometry}, c::T) where {T <: Real} =
    _pointwise_system(ProlateSpheroidalChart(c), float(T))

"""
    coorsys_spheroidal_oblate(PointwiseGeometry, c)

Numerical oblate spheroidal coordinate system of semi-focal distance `c`.
Coordinates: (ϕ, p, τ) — same convention as `coorsys_spheroidal_oblate()`, see
[`OblateSpheroidalChart`](@ref).
"""
coorsys_spheroidal_oblate(::Type{PointwiseGeometry}, c::T) where {T <: Real} =
    _pointwise_system(OblateSpheroidalChart(c), float(T))

"""
    coorsys_ellipsoidal(PointwiseGeometry, h₂, h₃)

Numerical ellipsoidal coordinate system of semi-focal distances `h₂ > h₃ > 0`.
Coordinates: (ρ, μ, ν) — same convention as `coorsys_ellipsoidal()`, see
[`EllipsoidalChart`](@ref).
"""
function coorsys_ellipsoidal(::Type{PointwiseGeometry}, h₂::Real, h₃::Real)
    chart = EllipsoidalChart(h₂, h₃)
    return _pointwise_system(chart, float(typeof(chart.h₂)))
end

"""
    coorsys_toroidal(PointwiseGeometry, a)

Numerical toroidal coordinate system of focal radius `a`. Coordinates:
(ϕ, α, β) — same convention as `coorsys_toroidal()`, see
[`ToroidalChart`](@ref).
"""
coorsys_toroidal(::Type{PointwiseGeometry}, a::T) where {T <: Real} =
    _pointwise_system(ToroidalChart(a), float(T))

"""
    CoordinateSystem(OM_func::Function, dim::Integer, T::Type = Float64)

A pointwise system from its position vector: `OM_func(x)` returns the Cartesian
components of the point of coordinates `x`, which it receives as a static
vector of length `dim` (`SVector`), so that the derivatives are inferred. The Lamé
coefficients and the normalized basis come from the Jacobian of `OM_func`, the
Christoffel symbols from the derivatives of the metric `g = JᵀJ`, all by
automatic differentiation. The chart need not be orthogonal: the normalized
basis is a general `Basis`, whose metric the gradient and `curl` use.

```jldoctest
julia> A = [1.0 0.5 0.0; 0.0 1.0 0.3; 0.0 0.0 2.0] ;   # oblique Cartesian axes

julia> Oblique = CoordinateSystem(x -> A * x, 3) ;

julia> F(x) = x[1]^2 + x[2] * x[3] ;  x₀ = [0.3, -0.7, 1.1] ;

julia> laplacian(F, Oblique)(x₀) ≈ sum(inv(A' * A) .* [2 0 0; 0 0 1; 0 1 0])
true
```
"""
CoordinateSystem(OM_func::Function, dim::Integer, ::Type{T} = Float64) where {T <: Real} =
    _position_system(OM_func, Val(dim), T)

# The point enters the derivatives as a static vector, so that the chunk of
# ForwardDiff is the dimension and every function of the geometry is inferred.
function _position_system(OM_func::F, ::Val{dim}, ::Type{T}) where {F, dim, T}
    # The natural vectors 𝐚ᵢ are the columns of the Jacobian; eᵢ = 𝐚ᵢ/χᵢ.
    jacobian_func = x -> ForwardDiff.jacobian(OM_func, SVector{dim}(x))
    χ_func = x -> _column_norms(jacobian_func(x))
    R_func = x -> (J = jacobian_func(x); J ./ transpose(_column_norms(J)))
    Γ_func = x -> _christoffel_from_OM(OM_func, SVector{dim}(x))
    return CoordinateSystem{dim, T}(PointwiseGeometry(χ_func, R_func, Γ_func, _ObliqueFrames(jacobian_func)))
end
