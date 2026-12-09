module TensND

import Base: eltype
import LinearAlgebra: normalize, dot, tr

using LinearAlgebra, Tensors, Rotations
# `divergence` and `curl` are Tensors.jl's functions, extended to the coordinate
# systems: one function each, not two that the same `using` would make ambiguous.
import Tensors: divergence, curl
using ForwardDiff, StaticArrays
using SpecialFunctions: erfc, loggamma, logfactorial
using Random: Random, AbstractRNG
using SymPyCore: SymPyCore, Sym
using Symbolics

include("contraction_kernels.jl")
include("array_utils.jl")
include("default_number.jl")
include("bases.jl")
include("tens.jl")
include("tens_display.jl")
include("tens_components.jl")
include("tensors_bridge.jl")
include("kelvin_mandel.jl")
include("mandel_vectors.jl")
include("voigt_matrix.jl")
include("tens_algebra.jl")
include("cross_products.jl")
include("tens_isotropic.jl")
include("iso_moduli.jl")
include("tens_anisotropic.jl")
include("tens_cubic.jl")
include("structured_tens_ops.jl")
include("structured_tens_promotion.jl")
include("symmetry_blocks.jl")
include("symmetric_parts.jl")
include("tens_lazy.jl")
include("index_permutation.jl")
include("tens_projection.jl")
include("orientation_search.jl")
include("symmetry_search.jl")
include("tens_rotational_average.jl")
include("direction_quadrature.jl")
include("tens_distances.jl")
include("km_blocks.jl")
include("special_tens.jl")
include("random_tens.jl")
include("tens_plane_classes.jl")
include("tens_plane_projection.jl")
include("plane_space.jl")
include("ortho_constants.jl")
include("operator_matrix.jl")
include("waves_christoffel.jl")
include("waves_thomsen.jl")
include("waves_weak_anisotropy.jl")
include("waves_splitting.jl")
include("waves_interface.jl")
include("plane_characteristic.jl")
include("third_order_elasticity.jl")
include("charts.jl")
include("spheroidal_harmonics.jl")
include("toroidal_harmonics.jl")
include("solid_harmonics.jl")
include("lattice_harmonics.jl")
include("ellipsoidal_harmonics.jl")
include("coorsystems.jl")
# The exact submanifold before the pointwise geometry, whose operators serve both
# the pointwise systems and the pointwise submanifolds.
include("submanifold.jl")
include("coorsystems_num.jl")
include("chart_fields.jl")
include("submanifold_num.jl")

# The constructors whose default coordinates are SymPy symbols get them from the
# extension that SymPyPythonCall loads. Called without coordinates while it is
# not loaded, they would end in a bare `MethodError`: the hint says what to do.
const _SYMPY_DEFAULTS = (
    coorsys_cartesian, coorsys_polar, coorsys_cylindrical, coorsys_spherical, coorsys_spheroidal,
    coorsys_spheroidal_oblate, coorsys_ellipsoidal, coorsys_toroidal,
    init_cartesian, init_polar, init_cylindrical, init_spherical, init_rotated,
)

function _sympy_defaults_hint(io, exc, argtypes, kwargs)
    exc.f in _SYMPY_DEFAULTS || return nothing
    Base.get_extension(TensND, :TensNDSymPyPythonCallExt) === nothing || return nothing
    print(
        io, "\nThe default coordinates of `", exc.f, "` are SymPy symbols: load SymPyPythonCall ",
        "(`using SymPyPythonCall`), or pass the coordinates (for instance from Symbolics' `@variables`)."
    )
    return nothing
end

__init__() = Base.Experimental.register_error_hint(_sympy_defaults_hint, MethodError)

# The inverse of a fourth-order tensor in three dimensions, symmetric or full,
# goes through the LU factorization of a static 6×6 or 9×9 matrix, whose
# inference took about two seconds at the first call of every new process.
# Compiled into the package image instead; no dual is involved.
for A in (Tensors.SymmetricTensor{4, 3, Float64, 36}, Tensors.Tensor{4, 3, Float64, 81})
    precompile(inv, (TensCanonical{4, 3, Float64, A},))
end

end # module
