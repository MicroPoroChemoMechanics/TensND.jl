##############################################################################
# Shared express / components for TensTI{4} and TensOrtho
# (both are 3D order-4 tensors stored in the canonical frame)
##############################################################################

# See the note above `_as_canonical_tens`: the components must be rotated, not
# relabeled. They are, in closed form: in an orthonormal basis ℬ the tensor has
# the same coefficients with its axis written in ℬ, so its components there come
# from the Walpole formula itself, exact for every element type, instead of the
# 81 canonical ones rotated index by index. The eight-coefficient form keeps the
# generic route: its ℓ₇ and ℓ₈ terms change sign with the orientation of ℬ.
express(t::TensTI{4, T}, ℬ::OrthonormalBasis{3, T}) where {T} =
    Tens(_static_tensor(_with_axis_in(t, ℬ)), ℬ, get_var(t))
express(t::TensTI{4, T, 8}, ℬ::OrthonormalBasis{3, T}) where {T} =
    express(_as_canonical_tens(t), ℬ)

# The same tensor written about the components of its axis in ℬ.
_with_axis_in(t::TensTI{4, T, N}, ℬ::OrthonormalBasis{3, T}) where {T, N} =
    TensTI{4, T, N}(get_data(t), Tuple(transpose(SMatrix{3, 3, T}(vecbasis(ℬ, :cov))) * SVector(axis(t))))
components(t::TensTI{4, T}, ℬ::OrthonormalBasis{3, T}, v::NTuple{4, Symbol}) where {T} =
    components(_as_canonical_tens(t), ℬ, v)
components(t::TensTI{4}) = get_array(t)
components(t::TensTI{4}, ::NTuple{4, Symbol}) = get_array(t)

# TensOrtho — same reasoning: stored in the canonical frame, so a rotated basis
# needs a genuine change of components (`express` in `tens_cubic.jl`, shared
# with `TensCubic`).
components(t::TensOrtho{4, dim, T}, ℬ::OrthonormalBasis{dim, T}, v::NTuple{4, Symbol}) where {dim, T} =
    components(_as_canonical_tens(t), ℬ, v)
components(t::TensOrtho{order}) where {order} = get_array(t)
components(t::TensOrtho{order}, ::NTuple{order, Symbol}) where {order} = get_array(t)
