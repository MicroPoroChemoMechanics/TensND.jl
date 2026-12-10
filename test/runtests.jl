using TensND
using Aqua
using Test
using TimerOutputs
using LinearAlgebra, SymPyPythonCall, Tensors, Rotations
using ForwardDiff
using Random

# `test_bases.jl` and `test_tens_isotropic.jl` draw random bases and moduli.
# Seed once so a CI failure is always reproducible locally instead of
# depending on the draw.
Random.seed!(20260723)

macro testsection(str, block)
    return quote
        @timeit "$($(esc(str)))" begin
            @testset "$($(esc(str)))" begin
                $(esc(block))
            end
        end
    end
end

reset_timer!()

# The index-by-index references of the tests of the algebra.
include("reference_contractions.jl")

"""
    aqua_persistent_tasks(m::Module) -> Bool

`Aqua.test_persistent_tasks` in a child process with default bounds checking.

The check precompiles a synthetic package that depends on `m` and waits for a
sentinel written from that package's module body. Julia writes no
precompilation cache when `--check-bounds` is forced, so the body never runs,
the sentinel never appears, and the check fails for a reason that says nothing
about `m`. `Pkg.test()` forces the flag by default.

Running it in a child with `--check-bounds=auto` keeps both halves: the test
suite proper still runs with bounds checking on, and the check still runs.
"""
function aqua_persistent_tasks(m::Module)
    code = """
    using Aqua, $(nameof(m)), Test
    @testset "persistent_tasks" begin
        Aqua.test_persistent_tasks($(nameof(m)))
    end
    """
    cmd = `$(first(Base.julia_cmd())) --check-bounds=auto --startup-file=no --project=$(Base.active_project()) -e $code`
    return success(run(ignorestatus(cmd)))
end

@testsection "Aqua" begin
    Aqua.test_all(
        TensND;
        # `array_utils.jl` extends `Tensors` and `LinearAlgebra` functions to
        # `Tensors.Tensor`, `SymmetricTensor` and plain `AbstractArray`s. Both
        # the function and the type belong elsewhere, so it is type piracy by
        # definition, and it is deliberate: the array-level operators are what
        # let the tensor algebra accept ordinary arrays. Declared rather than
        # hidden. (The symmetry predicates are no longer among them: TensND's
        # tolerant ones are internal, `_issym` and friends, and Tensors.jl's
        # keep their exact meaning on Tensors.jl's types.)
        #
        # What the declaration does NOT fix: `Tensors.otimes(::AbstractArray,
        # ::AbstractArray)` applies to any array as soon as TensND is loaded,
        # including in code that never asked for it.
        piracies = (
            treat_as_own = [
                # `FourthOrderTensor` is an alias for a three-member union;
                # `is_foreign` on a union is an `any`, so every member has to be
                # named or the whole alias counts as foreign.
                Tensors.Tensor, Tensors.SymmetricTensor, Tensors.MixedTensor,
                Tensors.AbstractTensor,
                Tensors.otimes, Tensors.otimesu, Tensors.otimesl,
                Tensors.dcontract, Tensors.dotdot,
                # `tens_isotropic.jl` also defines `+` and `*` between a
                # `UniformScaling` and a `Tensors.AbstractTensor`, which is what
                # makes `I + t` and `2I * t` work on tensors.
                LinearAlgebra.UniformScaling,
                # `sympy_matrix.jl` assembles the `sympy.Matrix` of a `Sym` array
                # row by row instead of SymPyCore's one-piece conversion, which
                # crashes the compiler of Julia 1.15-DEV (JuliaLang/julia#63672).
                SymPyPythonCall.SymPyCore.:↓,
            ],
        ),
        # No ambiguity is excluded. The package's own, seventeen of them, were
        # fixed first; the thirteen crossings with third-party signatures —
        # Symbolics' `/(::AbstractArray{<:Real}, ::Num)`, `LinearAlgebra.dot`
        # on a `Diagonal`, MutableArithmetics' `dot` on mutable element types and
        # `LinearAlgebra.normalize(::AbstractArray, ::Real)` — are settled with
        # the answer TensND already gives for every other number or array.
        # Run apart, see `aqua_persistent_tasks` above.
        persistent_tasks = false,
    )
    @test aqua_persistent_tasks(TensND)
end

opequal(x, y) = x == y || x ≈ y


include("test_bases.jl")
include("test_tens.jl")
include("test_kelvin_mandel.jl")
include("test_tensor_products.jl")
include("test_cross_products.jl")
include("test_hot_paths.jl")
include("test_dual_inverse.jl")
include("test_symmetry_blocks.jl")
include("test_default_number.jl")
include("test_names.jl")
include("test_tens_isotropic.jl")
include("test_tens_lazy.jl")
include("test_iso_moduli.jl")
include("test_iso_moduli_dimensions.jl")
include("test_tens_distances.jl")
include("test_tens_anisotropic.jl")
include("test_tens_cubic.jl")
include("test_plane_classes.jl")
include("test_plane_projection.jl")
include("test_repatriated.jl")
include("test_operator_matrix.jl")
include("test_plane_space.jl")
# Plane waves: the Christoffel problem, Thomsen's parameters, weak anisotropy
# and shear-wave splitting.
include("test_waves_christoffel.jl")
include("test_waves_thomsen.jl")
include("test_waves_weak_anisotropy.jl")
# Two-index (Voigt) matrices, generalized Thomsen parameters, waves at a
# plane interface.
include("test_voigt_matrix.jl")
include("test_waves_generalized.jl")
include("test_waves_interface.jl")
include("test_third_order_elasticity.jl")
include("test_plane_characteristic.jl")
include("test_ortho_constants.jl")
include("test_coefficient_types.jl")
# The twelve-constant orthotropic form, without major symmetry.
include("test_ortho_general.jl")
include("test_structured_binary_frames.jl")
include("test_random_tens.jl")
# Symmetries kept through a change of basis; inverses on the symmetric tensors.
include("test_symmetry_kept.jl")
# Symmetric tensors as Kelvin–Mandel vectors.
include("test_mandel_vectors.jl")
# `mandel` and `express` of the structured classes in closed form.
include("test_structured_closed_forms.jl")
# Kelvin-Mandel block algebra about a normal (in-plane / out-of-plane).
include("test_km_blocks.jl")
include("test_tens_projection.jl")
include("test_orientation_search.jl")
include("test_tens_rotational_average.jl")
# Every operation, with each operand written in its own random basis.
include("test_random_bases.jl")
include("test_rotations_any_dimension.jl")
include("test_any_dimension_algebra.jl")
include("test_book_remarks_small.jl")
include("test_complex_scalars.jl")
include("test_permutation_and_means.jl")
include("test_special_tens.jl")
include("test_coorsystems.jl")
include("test_coorsystems_num.jl")
include("test_coorsystems_num_cartesian_reference.jl")
include("test_curl.jl")
# Charts as maps, the confocal systems built on them, and the spheroidal harmonics.
include("test_charts.jl")
include("test_chart_fields.jl")
include("test_coorsystems_confocal.jl")
include("test_coorsystems_toroidal.jl")
include("test_spheroidal_harmonics.jl")
include("test_toroidal_harmonics.jl")
include("test_solid_harmonics.jl")
include("test_lattice_harmonics.jl")
include("test_ellipsoidal_harmonics.jl")
include("test_submanifold.jl")
include("test_submanifold_num.jl")
# Charts whose natural vectors are not orthogonal, exact and pointwise.
include("test_oblique_coordinates.jl")
# Calls that tied a TensND method with one of a package it loads.
include("test_third_party_ties.jl")
include("test_sympy_matrix.jl")
include("test_sympy_extension.jl")
include("test_tensors_bridge.jl")
include("test_symmetric_parts.jl")
include("test_frame_from_axis.jl")
# Pins the conventions the documentation asserts — the Walpole identities, the
# Kelvin-Mandel congruence, the operator index placement, and so on — so that
# the code cannot drift away from the docs unnoticed. See
# `docs/src/developer/testing_conventions.md`.
include("test_conventions.jl")
# The nomenclature of the documentation and the typography of its formulas.
include("test_docs_nomenclature.jl")
# The bitwise lock of the tensor algebra; see `golden/cases.jl`.
include("test_golden.jl")

print_timer()
println()
