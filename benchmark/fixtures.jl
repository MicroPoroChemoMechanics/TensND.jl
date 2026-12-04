# =============================================================================
#  fixtures.jl: the tensors and bases the cases of TensND's suite share.
#
#  The stiffnesses are those of the test suite (a triclinic Kelvin-Mandel
#  matrix, a transversely isotropic and an orthotropic tensor), so that a case
#  takes the branches a real computation takes.
# =============================================================================

const KM_TRI = [
    210.0 80.0 75.0 5.0 4.0 3.0;
    80.0 195.0 90.0 -2.0 3.0 -1.0;
    75.0 90.0 220.0 1.0 -2.0 2.0;
    5.0 -2.0 1.0 60.0 2.5 1.5;
    4.0 3.0 -2.0 2.5 65.0 -1.0;
    3.0 -1.0 2.0 1.5 -1.0 55.0
]

const CB3 = CanonicalBasis{3, Float64}()

iso4() = TensISO{3}(3 * 20.0, 2 * 12.0)
ti4() = TensTI{4}(20.0, 30.0, 4.0, 5.0, 8.0, (0.0, 0.0, 1.0))
ortho4(ℬ = CB3) = TensOrtho(220.0, 80.0, 75.0, 195.0, 90.0, 210.0, 60.0, 65.0, 55.0, ℬ)
gen4() = from_mandel(KM_TRI, CB3)
sym2() = Tens([3.0 0.5 0.3; 0.5 2.0 0.2; 0.3 0.2 1.5])

# A rotated basis and a non-orthonormal one, neither aligned with anything.
rotated() = RotatedBasis(0.7, 0.4, 0.2)
oblique() = Basis([1.0 0.2 0.1; 0.0 1.1 0.3; 0.0 0.0 0.9])
orthogonal() = Basis(rotated(), [2.0, 1.0, 0.5])
