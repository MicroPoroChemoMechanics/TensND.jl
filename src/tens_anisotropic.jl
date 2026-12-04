##############################################################################
# tens_anisotropic.jl — the structured ANISOTROPIC tensor types, the           #
# counterpart of `tens_isotropic.jl`:                                          #
#                                                                              #
#   TensTI     transversely isotropic tensors, stored in the Walpole basis     #
#   TensOrtho  orthotropic tensors, nine or twelve constants plus a frame      #
#                                                                              #
# One file per subject, included in this order:                                #
#                                                                              #
#   tens_ti.jl                TensTI of order 4 (five or six coefficients)     #
#                             and of order 2 (two coefficients)                #
#   tens_ortho.jl             TensOrtho of orders 4 and 2                      #
#   tens_ti_ortho_express.jl  both in an orthonormal basis                     #
#   tens_ti_extended.jl       the full axially invariant spaces,               #
#                             TensTI{4,T,8} and TensTI{2,T,3}                  #
##############################################################################

include("tens_ti.jl")
include("tens_ortho.jl")
include("tens_ti_ortho_express.jl")
include("tens_ti_extended.jl")

##############################################################################
# Exports
##############################################################################

export TensTI, TensOrtho
export tens_W1, tens_W2, tens_W3, tens_W4, tens_W5, tens_W6, tens_W7, tens_W8
export walpole_basis, walpole_basis_sym
export walpole_coeffs, axis, frame, reference, symmetry, canonical_vector
export iso_to_ti, istransverselyisotropic, isorthotropic
export ti_from_constants, ti_constants, hill_moduli
export mandel_material
