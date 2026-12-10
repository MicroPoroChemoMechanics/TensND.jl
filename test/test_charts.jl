# Charts: a curvilinear system as a map between coordinates and points.
# References are independent of the code under test: the focal distances of the
# prolate system, the equation of the confocal quadrics, the Jacobian of the
# map by ForwardDiff, the implicit-function theorem for the parameters, and
# extended precision.

import Symbolics
using StaticArrays: SVector

# Points of the three charts, fixed once: every octant (and several azimuths)
# is represented.
const _ch_prolate_ξ = [
    (0.3, 0.4, 1.7), (-2.1, -0.6, 2.5), (1.2, 0.9, 1.05), (-0.7, -0.2, 4.0),
    (2.8, 0.55, 1.3), (-1.9, 0.1, 3.3), (0.9, -0.95, 1.8), (-3.0, -0.35, 1.2),
]
const _ch_oblate_ξ = [
    (0.3, 0.4, 1.7), (-2.1, -0.6, 0.5), (1.2, 0.9, 0.05), (-0.7, -0.2, 4.0),
    (2.8, 0.55, 1.3), (-1.9, 0.1, 0.3), (0.9, -0.95, 0.8), (-3.0, -0.35, 2.2),
]
# (ρ, μ, ν) with h₂ = 2, h₃ = 1: ρ > 2, 1 < μ < 2, |ν| < 1.
const _ch_ellipsoidal_ξ = [
    (2.5, 1.3, 0.4), (3.1, 1.8, -0.7), (2.05, 1.05, 0.95), (4.0, 1.5, -0.1),
    (2.2, 1.95, 0.6), (5.0, 1.1, -0.9), (2.8, 1.6, 0.25), (3.7, 1.4, -0.5),
]
# (ϕ, α, β): α > 0, -π < β < π; small and large α, both signs of β.
const _ch_toroidal_ξ = [
    (0.3, 0.4, 1.7), (-2.1, 1.6, -2.5), (1.2, 0.05, 0.9), (-0.7, 2.2, -0.2),
    (2.8, 0.55, 3.0), (-1.9, 1.1, -1.3), (0.9, 3.5, 0.8), (-3.0, 0.35, -2.9),
]
# Cartesian points covering the eight octants.
const _ch_x = [
    SVector(s₁ * 0.7, s₂ * 1.9, s₃ * 1.3) for s₁ in (-1, 1) for s₂ in (-1, 1) for s₃ in (-1, 1)
]

_ch_cases = (
    (ProlateSpheroidalChart(1.5), _ch_prolate_ξ),
    (OblateSpheroidalChart(1.5), _ch_oblate_ξ),
    (EllipsoidalChart(2.0, 1.0), _ch_ellipsoidal_ξ),
    (ToroidalChart(1.5), _ch_toroidal_ξ),
)

# The same chart with a dual parameter.
_ch_dual_chart(::ProlateSpheroidalChart) = ProlateSpheroidalChart(ForwardDiff.Dual(1.5, 1.0))
_ch_dual_chart(::OblateSpheroidalChart) = OblateSpheroidalChart(ForwardDiff.Dual(1.5, 1.0))
_ch_dual_chart(::EllipsoidalChart) = EllipsoidalChart(ForwardDiff.Dual(2.0, 1.0), ForwardDiff.Dual(1.0, 0.0))
_ch_dual_chart(::ToroidalChart) = ToroidalChart(ForwardDiff.Dual(1.5, 1.0))

# The orderings of the ellipsoidal coordinates.
_ch_ordered(h₂, h₃, ξ) = ξ[3]^2 <= h₃^2 <= ξ[2]^2 <= h₂^2 <= ξ[1]^2

# Allocation of a call, measured inside a function after warm-up.
function _ch_alloc(chart, ξ, x)
    coords_to_cartesian(chart, ξ)
    cartesian_to_coords(chart, x)
    a = @allocated coords_to_cartesian(chart, ξ)
    b = @allocated cartesian_to_coords(chart, x)
    return a, b
end

@testsection "Charts" begin

    @testsection "Round trips" begin
        for (chart, ξs) in _ch_cases, ξ in ξs
            x = coords_to_cartesian(chart, ξ)
            @test cartesian_to_coords(chart, x) ≈ SVector(ξ) rtol = 1.0e-12
        end
        for chart in (
                    PolarChart(), CylindricalChart(), SphericalChart(),
                    ProlateSpheroidalChart(1.5), OblateSpheroidalChart(1.5),
                    ToroidalChart(1.5),
                ), x in _ch_x
            n = chart isa PolarChart ? 2 : 3
            xs = SVector{n}(x[1:n])
            @test coords_to_cartesian(chart, cartesian_to_coords(chart, xs)) ≈ xs rtol = 1.0e-12
        end
        @test cartesian_to_coords(PolarChart(), SVector(0.0, 2.0)) ≈ [2.0, π / 2]
        @test cartesian_to_coords(SphericalChart(), SVector(0.0, 0.0, -3.0)) ≈ [π, 0.0, 3.0]
        @test coords_to_cartesian(SphericalChart(), (π / 2, π / 2, 2.0)) ≈ [0.0, 2.0, 0.0] atol = 1.0e-15
        @test coords_to_cartesian(CylindricalChart(), (2.0, π, 5.0)) ≈ [-2.0, 0.0, 5.0] atol = 1.0e-15
        @test coords_to_cartesian(PolarChart(), (2.0, π / 2)) ≈ [0.0, 2.0] atol = 1.0e-15
        # the docstring examples
        @test coords_to_cartesian(ProlateSpheroidalChart(1.0), (0.0, 0.0, 2.0)) ≈ [√3, 0, 0]
    end

    @testsection "Ellipsoidal contract: mirror image in the quarter space" begin
        chart = EllipsoidalChart(2.0, 1.0)
        for x in _ch_x
            ξ = cartesian_to_coords(chart, x)
            @test coords_to_cartesian(chart, ξ) ≈ SVector(x[1], abs(x[2]), abs(x[3])) rtol = 1.0e-12
            @test sign(ξ[3]) == sign(x[1])
            @test _ch_ordered(2.0, 1.0, ξ)
        end
        for ξ in _ch_ellipsoidal_ξ
            @test _ch_ordered(2.0, 1.0, ξ)
        end
        # semi-axes constructor: h₂² = a₁² - a₃², h₃² = a₁² - a₂²
        @test EllipsoidalChart(3.0, 2.0, 1.0) == EllipsoidalChart(√8, √5)
        # EllipsoidalChart(h₂, h₃) promotes mixed arguments
        @test EllipsoidalChart(2, 1.0) isa EllipsoidalChart{Float64}
    end

    @testsection "Independent references" begin
        # prolate: 2cq = sum of the distances to the foci ±c 𝐞₃, 2cp = difference
        c = 1.5
        chart = ProlateSpheroidalChart(c)
        for ξ in _ch_prolate_ξ
            x = coords_to_cartesian(chart, ξ)
            d₊ = norm(x - SVector(0, 0, c))
            d₋ = norm(x + SVector(0, 0, c))
            @test d₊ + d₋ ≈ 2c * ξ[3] rtol = 1.0e-13
            @test d₋ - d₊ ≈ 2c * ξ[2] rtol = 1.0e-13
            # on the spheroid of semi-axes c q (axis) and c √(q²-1)
            @test (x[1]^2 + x[2]^2) / (c^2 * (ξ[3]^2 - 1)) + x[3]^2 / (c * ξ[3])^2 ≈ 1 rtol = 1.0e-13
            # and cartesian_to_coords finds these distances
            ξ′ = cartesian_to_coords(chart, x)
            @test d₊ + d₋ ≈ 2c * ξ′[3] rtol = 1.0e-13
        end
        # oblate: on the spheroid ϱ²/(c²(τ²+1)) + z²/(c²τ²) = 1
        chart = OblateSpheroidalChart(c)
        for ξ in _ch_oblate_ξ
            x = coords_to_cartesian(chart, ξ)
            ϱ² = x[1]^2 + x[2]^2
            @test ϱ² / (c^2 * (ξ[3]^2 + 1)) + x[3]^2 / (c^2 * ξ[3]^2) ≈ 1 rtol = 1.0e-13
            ξ′ = cartesian_to_coords(chart, x)
            @test ϱ² / (c^2 * (ξ′[3]^2 + 1)) + x[3]^2 / (c^2 * ξ′[3]^2) ≈ 1 rtol = 1.0e-13
            # the hyperboloid p = const: ϱ²/(c²(1-p²)) - z²/(c²p²) = 1
            @test ϱ² / (c^2 * (1 - ξ′[2]^2)) - x[3]^2 / (c^2 * ξ′[2]^2) ≈ 1 rtol = 1.0e-12
        end
        # ellipsoidal: the three quadrics of parameters ρ², μ², ν²
        h₂, h₃ = 2.0, 1.0
        chart = EllipsoidalChart(h₂, h₃)
        quadric(x, κ) = x[1]^2 / κ + x[2]^2 / (κ - h₃^2) + x[3]^2 / (κ - h₂^2)
        for x in _ch_x
            ξ = cartesian_to_coords(chart, x)
            for κ in ξ .^ 2
                @test quadric(x, κ) ≈ 1 rtol = 1.0e-9
            end
        end
        for ξ in _ch_ellipsoidal_ξ
            x = coords_to_cartesian(chart, ξ)
            for κ in ξ .^ 2
                @test quadric(x, κ) ≈ 1 rtol = 1.0e-12
            end
        end
        # a point of the ellipsoid of semi-axes a has ρ = a₁
        a₁, a₂, a₃ = 3.0, 2.0, 1.0
        chart = EllipsoidalChart(a₁, a₂, a₃)
        for (u, v) in ((0.3, 0.8), (1.1, 0.2), (2.0, 0.9), (0.6, 0.5))
            x = SVector(a₁ * sin(u) * cos(v), a₂ * sin(u) * sin(v), a₃ * cos(u))
            @test cartesian_to_coords(chart, x)[1] ≈ a₁ rtol = 1.0e-12
        end
    end

    @testsection "Toroidal chart: independent references" begin
        a = 1.5
        chart = ToroidalChart(a)
        for ξ in _ch_toroidal_ξ
            ϕ, α, β = ξ
            x = coords_to_cartesian(chart, ξ)
            ϱ = hypot(x[1], x[2])
            # on the torus of center-line radius a coth α and tube radius a / sinh α
            @test (ϱ - a * coth(α))^2 + x[3]^2 ≈ (a / sinh(α))^2 rtol = 1.0e-12
            # on the sphere of center a cot β 𝐞₃ through the focal circle
            @test ϱ^2 + (x[3] - a * cot(β))^2 ≈ (a / sin(β))^2 rtol = 1.0e-11
            # e^α is the ratio of the distances to the far and near focal points
            @test hypot(ϱ + a, x[3]) / hypot(ϱ - a, x[3]) ≈ exp(α) rtol = 1.0e-12
            # the meridian half-plane
            @test atan(x[2], x[1]) ≈ ϕ rtol = 1.0e-13
            # 𝐞ₐ points into the torus, toward the focal circle
            R = unit_vectors(chart, ξ)
            focal = SVector(a * cos(ϕ), a * sin(ϕ), 0.0)
            @test dot(R[:, 2], focal - x) > 0
        end
        # the chart of a torus given by its two radii
        R₀, r₀ = 2.0, 0.5
        chart = ToroidalChart(R₀, r₀)
        @test chart.a ≈ sqrt(R₀^2 - r₀^2)
        α₀ = acosh(R₀ / r₀)
        for (ϕ, θ) in ((0.3, 0.0), (1.1, 2.0), (-2.0, -1.2), (2.9, π))
            x = SVector((R₀ + r₀ * cos(θ)) * cos(ϕ), (R₀ + r₀ * cos(θ)) * sin(ϕ), r₀ * sin(θ))
            @test cartesian_to_coords(chart, x)[2] ≈ α₀ rtol = 1.0e-12
        end
        @test ToroidalChart(2, 0.5) isa ToroidalChart{Float64}
    end

    @testsection "Toroidal chart: degenerate points" begin
        a = 1.5
        chart = ToroidalChart(a)
        # the origin is α = 0, β = π
        ξ = cartesian_to_coords(chart, SVector(0.0, 0.0, 0.0))
        @test ξ[2] == 0
        @test ξ[3] ≈ π
        # the axis is α = 0, and β follows from x₃ = a cot(β/2)
        for z in (-7.3, -0.4, 0.9, 12.0)
            ξ = cartesian_to_coords(chart, SVector(0.0, 0.0, z))
            @test ξ[2] == 0
            @test a * cot(ξ[3] / 2) ≈ z rtol = 1.0e-12
            @test coords_to_cartesian(chart, ξ) ≈ [0.0, 0.0, z] atol = 1.0e-12
        end
        # close to the axis, α keeps its relative accuracy: α ≈ 2 a ϱ / (a² + z²)
        for ϱ in (1.0e-9, 1.0e-13), z in (0.0, 0.8)
            ξ = cartesian_to_coords(chart, SVector(ϱ, 0.0, z))
            @test ξ[2] ≈ 2 * a * ϱ / (a^2 + z^2) rtol = 1.0e-9
        end
        # the focal circle is α = ∞; close to it α = ln(2a/δ) to first order
        @test cartesian_to_coords(chart, SVector(a, 0.0, 0.0))[2] == Inf
        @test cartesian_to_coords(chart, SVector(0.0, -a, 0.0))[2] == Inf
        δ = 1.0e-8
        @test cartesian_to_coords(chart, SVector(a + δ, 0.0, 0.0))[2] ≈ log(2a / δ) rtol = 1.0e-7
        # far away, α → 0 and β → 0 with x ≈ 2a (α 𝐞ᵨ + β 𝐞₃)/(α² + β²)
        x = SVector(3.0e5, -4.0e5, 1.2e6)
        ξ = cartesian_to_coords(chart, x)
        @test coords_to_cartesian(chart, ξ) ≈ x rtol = 1.0e-9
        @test 2a * ξ[3] / (ξ[2]^2 + ξ[3]^2) ≈ x[3] rtol = 1.0e-6
        # the equatorial plane: β = 0 outside the focal circle, π inside
        @test cartesian_to_coords(chart, SVector(2a, 0.0, 0.0))[3] == 0
        @test cartesian_to_coords(chart, SVector(a / 2, 0.0, 0.0))[3] ≈ π
    end

    @testsection "Degenerate points" begin
        # prolate: on the axis beyond the foci, on the focal segment, at a focus
        c = 1.5
        chart = ProlateSpheroidalChart(c)
        for z in (-4.0, -2.0, 2.0, 5.0)
            ξ = cartesian_to_coords(chart, SVector(0.0, 0.0, z))
            @test all(isfinite, ξ)
            @test ξ[3] ≈ abs(z) / c && ξ[2] ≈ sign(z)
            @test coords_to_cartesian(chart, ξ) ≈ [0, 0, z] atol = 1.0e-14
        end
        for z in (-1.4, -0.5, 0.0, 0.9, 1.4)
            ξ = cartesian_to_coords(chart, SVector(0.0, 0.0, z))
            @test ξ[3] ≈ 1 atol = 1.0e-15
            @test ξ[2] ≈ z / c
            @test coords_to_cartesian(chart, ξ) ≈ [0, 0, z] atol = 1.0e-14
        end
        # a point of the focal segment off the axis is not on it: the equator point
        ξ = cartesian_to_coords(chart, SVector(0.0, 0.0, c))
        @test all(isfinite, ξ) && ξ[3] ≈ 1 && ξ[2] ≈ 1

        # oblate: focal disk (z = 0, ϱ < c), focal circle, axis, equatorial plane beyond
        c = 1.5
        chart = OblateSpheroidalChart(c)
        for ϱ in (0.0, 0.4, 1.0, 1.49)
            x = SVector(ϱ * cos(0.6), ϱ * sin(0.6), 0.0)
            ξ = cartesian_to_coords(chart, x)
            @test all(isfinite, ξ)
            @test ξ[3] == 0
            @test ξ[2] ≈ sqrt(1 - ϱ^2 / c^2)
            @test coords_to_cartesian(chart, ξ) ≈ x atol = 1.0e-14
        end
        x = SVector(c * cos(0.6), c * sin(0.6), 0.0)           # focal circle
        ξ = cartesian_to_coords(chart, x)
        # τ = √(rounding of order 1e-16): absolute accuracy of order 1e-8 on the circle
        @test ξ[2] == 0 && abs(ξ[3]) < 1.0e-7 && ξ[1] ≈ 0.6
        @test coords_to_cartesian(chart, ξ) ≈ x atol = 1.0e-14
        for z in (-3.0, -0.2, 0.2, 2.0)                        # axis
            ξ = cartesian_to_coords(chart, SVector(0.0, 0.0, z))
            @test all(isfinite, ξ)
            @test ξ[2] ≈ sign(z) && ξ[3] ≈ abs(z) / c
            @test coords_to_cartesian(chart, ξ) ≈ [0, 0, z] atol = 1.0e-14
        end
        for ϱ in (1.6, 3.0)                                    # equatorial plane beyond the circle
            x = SVector(ϱ, 0.0, 0.0)
            ξ = cartesian_to_coords(chart, x)
            @test ξ[2] == 0 && ξ[3] ≈ sqrt(ϱ^2 / c^2 - 1)
            @test coords_to_cartesian(chart, ξ) ≈ x atol = 1.0e-14
        end

        # ellipsoidal: the three coordinate planes, and the axes
        chart = EllipsoidalChart(2.0, 1.0)
        planes = (
            SVector(0.0, 1.3, 0.8), SVector(0.0, 0.0, 0.8), SVector(0.0, 1.3, 0.0),     # x₁ = 0
            SVector(0.9, 0.0, 0.7), SVector(2.6, 0.0, 1.1), SVector(0.4, 0.0, 1.9),     # x₂ = 0
            SVector(0.9, 1.4, 0.0), SVector(0.2, 2.3, 0.0), SVector(3.1, 0.6, 0.0),     # x₃ = 0
            SVector(1.2, 0.0, 0.0), SVector(0.0, 2.0, 0.0), SVector(0.0, 0.0, 1.5),     # axes
        )
        # On these planes the roots of the cubic meet the bounds `h₃²`, `h₂²`:
        # the coordinates stay in their intervals and map back to the point.
        in_range(ξ) = ξ[1] ≥ 2.0 && 1.0 ≤ ξ[2] ≤ 2.0 && -1.0 ≤ ξ[3] ≤ 1.0
        for x in planes
            ξ = cartesian_to_coords(chart, x)
            @test all(isfinite, ξ)
            @test in_range(ξ)
            @test coords_to_cartesian(chart, ξ) ≈ x rtol = 1.0e-6 atol = 1.0e-6
        end
        # A point at a distance `ε` of a plane is recovered to the accuracy of
        # the square root of a rounded difference, about `1e-8` in absolute terms.
        for ε in (1.0e-3, 1.0e-6, 1.0e-9)
            for x in (SVector(ε, 1.3, 0.8), SVector(0.9, ε, 0.7), SVector(0.9, 1.4, ε))
                ξ = cartesian_to_coords(chart, x)
                @test in_range(ξ)
                @test coords_to_cartesian(chart, ξ) ≈ x rtol = 1.0e-6 atol = 1.0e-7
            end
        end
        # On the axis of a spheroidal chart, beyond the foci, `|p| = 1` up to
        # rounding and never more, so that it stays an argument of `legendre_P`.
        for chart in (ProlateSpheroidalChart(1.3), OblateSpheroidalChart(1.3)), z in (-7.3, -1.9, 2.2, 1.0e6 / 3, 3.0e-7 + 1.3)
            p = cartesian_to_coords(chart, SVector(0.0, 0.0, z))[2]
            @test abs(p) ≤ 1.0
            @test abs(p) ≈ 1.0
            @test all(isfinite, legendre_P(4, 2, p))
        end
    end

    @testsection "Lamé coefficients and unit vectors" begin
        for (chart, ξs) in _ch_cases, ξ in ξs
            ξv = SVector(ξ)
            J = ForwardDiff.jacobian(u -> coords_to_cartesian(chart, u), ξv)
            χ = TensND._lame(chart, ξ)
            R = TensND._frame(chart, ξ)
            @test collect(χ) ≈ [norm(J[:, i]) for i in 1:3] rtol = 1.0e-12
            @test Matrix(R) ≈ J ./ SVector(χ...)' rtol = 1.0e-12
            @test R' * R ≈ I atol = 1.0e-13
            @test det(R) ≈ (chart isa EllipsoidalChart ? -1 : 1) atol = 1.0e-13
            # the public accessors are these closed forms
            @test lame_coefficients(chart, ξ) == SVector(χ...)
            @test unit_vectors(chart, ξ) == R
        end
        # the cylindrical, spherical and polar charts, against the same Jacobian
        for (chart, ξ) in (
                (CylindricalChart(), (1.3, 0.7, -0.4)), (CylindricalChart(), (0.2, -2.9, 1.1)),
                (SphericalChart(), (0.4, 1.9, 2.2)), (SphericalChart(), (2.7, -0.6, 0.5)),
                (PolarChart(), (1.3, 0.7)), (PolarChart(), (0.5, -2.2)),
            )
            ξv = SVector(ξ)
            J = ForwardDiff.jacobian(u -> coords_to_cartesian(chart, u), ξv)
            χ = lame_coefficients(chart, ξ)
            R = unit_vectors(chart, ξ)
            @test χ ≈ [norm(J[:, i]) for i in axes(J, 2)] rtol = 1.0e-12
            @test Matrix(R) ≈ J ./ χ' rtol = 1.0e-12
            @test det(R) ≈ 1 atol = 1.0e-13
            # closed forms on the stack
            f(c, u) = unit_vectors(c, u)
            f(chart, ξ)
            @test (@allocated f(chart, ξ)) == 0
        end
    end

    @testsection "ForwardDiff: Jacobian of the inverse" begin
        # J = R diag(χ) ⇒ J⁻¹ = diag(1/χ) Rᵀ
        for (chart, ξs) in _ch_cases, ξ in ξs
            x = coords_to_cartesian(chart, ξ)
            Jinv = ForwardDiff.jacobian(y -> cartesian_to_coords(chart, y), x)
            ξ′ = cartesian_to_coords(chart, x)
            χ = TensND._lame(chart, ξ′)
            R = TensND._frame(chart, ξ′)
            @test Jinv ≈ (R ./ SVector(χ...)')' rtol = 1.0e-8
        end
        # on the equatorial plane of the oblate chart, where p = 0: the
        # derivatives are finite and those of the map inverted
        for x in (SVector(1.9, 0.7, 0.0), SVector(-0.4, 2.6, 0.0))
            chart = OblateSpheroidalChart(1.5)
            Jinv = ForwardDiff.jacobian(y -> cartesian_to_coords(chart, y), x)
            ξ′ = cartesian_to_coords(chart, x)
            @test ξ′[2] == 0
            @test Jinv ≈ (unit_vectors(chart, ξ′) ./ lame_coefficients(chart, ξ′)')' rtol = 1.0e-12
        end
        # a Jacobian at points of every sign for the spheroidal charts
        for chart in (ProlateSpheroidalChart(1.5), OblateSpheroidalChart(1.5)), x in _ch_x
            Jinv = ForwardDiff.jacobian(y -> cartesian_to_coords(chart, y), x)
            ξ′ = cartesian_to_coords(chart, x)
            χ = TensND._lame(chart, ξ′)
            R = TensND._frame(chart, ξ′)
            @test Jinv ≈ (R ./ SVector(χ...)')' rtol = 1.0e-8
        end
    end

    @testsection "ForwardDiff: parameters (implicit-function theorem)" begin
        # x = X(ξ, c) with ξ = ξ(x, c): ∂ξ/∂c = -J⁻¹ ∂X/∂c
        x = SVector(0.7, 1.9, 1.3)
        for (mk, c₀) in (
                (c -> ProlateSpheroidalChart(c), 1.5),
                (c -> OblateSpheroidalChart(c), 1.5),
                (a -> ToroidalChart(a), 1.5),
            )
            ξ = cartesian_to_coords(mk(c₀), x)
            dξ = ForwardDiff.derivative(c -> cartesian_to_coords(mk(c), x), c₀)
            dX = ForwardDiff.derivative(c -> coords_to_cartesian(mk(c), ξ), c₀)
            J = ForwardDiff.jacobian(u -> coords_to_cartesian(mk(c₀), u), ξ)
            @test dξ ≈ -(J \ dX) rtol = 1.0e-8
        end
        # ellipsoidal: h₂ and h₃ separately
        h₂, h₃ = 2.0, 1.0
        ξ = cartesian_to_coords(EllipsoidalChart(h₂, h₃), x)
        J = ForwardDiff.jacobian(u -> coords_to_cartesian(EllipsoidalChart(h₂, h₃), u), ξ)
        dξ₂ = ForwardDiff.derivative(h -> cartesian_to_coords(EllipsoidalChart(h, h₃), x), h₂)
        dX₂ = ForwardDiff.derivative(h -> coords_to_cartesian(EllipsoidalChart(h, h₃), ξ), h₂)
        @test dξ₂ ≈ -(J \ dX₂) rtol = 1.0e-8
        dξ₃ = ForwardDiff.derivative(h -> cartesian_to_coords(EllipsoidalChart(h₂, h), x), h₃)
        dX₃ = ForwardDiff.derivative(h -> coords_to_cartesian(EllipsoidalChart(h₂, h), ξ), h₃)
        @test dξ₃ ≈ -(J \ dX₃) rtol = 1.0e-8
        # the three semi-axes constructor is differentiable too
        dξ = ForwardDiff.derivative(a -> cartesian_to_coords(EllipsoidalChart(3.0, 2.0, a), x), 1.0)
        @test all(isfinite, dξ)
        # the coordinates and the parameter dual together
        c₀ = 1.5
        f(c, y) = cartesian_to_coords(ProlateSpheroidalChart(c), y)
        g = ForwardDiff.gradient(v -> f(v[1], SVector(v[2], v[3], v[4]))[3], [c₀, x...])
        Jinv = ForwardDiff.jacobian(y -> f(c₀, y), x)
        @test g[2:4] ≈ Jinv[3, :] rtol = 1.0e-10
        @test g[1] ≈ ForwardDiff.derivative(c -> f(c, x)[3], c₀) rtol = 1.0e-10
    end

    @testsection "ForwardDiff: nested derivatives" begin
        # X(ξ(x, c), c) = x for every c: all its derivatives vanish, the second
        # one through the nested duals of cartesian_to_coords.
        x = SVector(0.7, 1.9, 1.3)
        for mk in (
                c -> ProlateSpheroidalChart(c), c -> OblateSpheroidalChart(c),
                c -> EllipsoidalChart(2.0 + c, 1.0),
                a -> ToroidalChart(a),
            )
            id(c) = coords_to_cartesian(mk(c), cartesian_to_coords(mk(c), x))
            @test ForwardDiff.derivative(id, 1.0) ≈ zeros(3) atol = 1.0e-10
            @test ForwardDiff.derivative(c -> ForwardDiff.derivative(id, c), 1.0) ≈ zeros(3) atol = 1.0e-9
            # mixed second derivative with respect to a coordinate and the parameter
            idx(c, y) = coords_to_cartesian(mk(c), cartesian_to_coords(mk(c), y))
            H = ForwardDiff.derivative(c -> ForwardDiff.jacobian(y -> idx(c, y), x), 1.0)
            @test H ≈ zeros(3, 3) atol = 1.0e-9
        end
        # the Hessian of the coordinate q of the prolate chart against the
        # closed form of its Laplacian-free part: for q = (d₊ + d₋)/(2c),
        # ∇q·∇q = (q² - 1)/(c²(q² - p²)) (= 1/χ_q²).
        c = 1.5
        chart = ProlateSpheroidalChart(c)
        q(y) = cartesian_to_coords(chart, y)[3]
        ξ = cartesian_to_coords(chart, x)
        gq = ForwardDiff.gradient(q, x)
        @test dot(gq, gq) ≈ (ξ[3]^2 - 1) / (c^2 * (ξ[3]^2 - ξ[2]^2)) rtol = 1.0e-10
        # the second derivative of q along 𝐞₃ against the second derivative of
        # the distances d± to the foci: ∂²d/∂z² = (ϱ²)/d³
        ϱ² = x[1]^2 + x[2]^2
        d₊, d₋ = norm(x - SVector(0, 0, c)), norm(x + SVector(0, 0, c))
        h₃₃ = ForwardDiff.hessian(q, x)[3, 3]
        @test h₃₃ ≈ (ϱ² / d₊^3 + ϱ² / d₋^3) / (2c) rtol = 1.0e-9
    end

    @testsection "BigFloat round trip" begin
        setprecision(BigFloat, 256) do
            for (chart, ξs) in (
                        (ProlateSpheroidalChart(big"1.5"), _ch_prolate_ξ),
                        (OblateSpheroidalChart(big"1.5"), _ch_oblate_ξ),
                        (EllipsoidalChart(big"2.0", big"1.0"), _ch_ellipsoidal_ξ),
                        (ToroidalChart(big"1.5"), _ch_toroidal_ξ),
                    ), ξ in ξs
                ξb = SVector(BigFloat.(ξ)...)
                x = coords_to_cartesian(chart, ξb)
                @test eltype(x) == BigFloat
                @test maximum(abs.(cartesian_to_coords(chart, x) - ξb)) < big"1.0e-60"
            end
        end
    end

    @testsection "Type stability and allocations" begin
        Dual = ForwardDiff.Dual{Nothing, Float64, 3}
        for (chart, ξs) in _ch_cases
            ξ = SVector(ξs[1])
            x = coords_to_cartesian(chart, ξ)
            @inferred coords_to_cartesian(chart, ξ)
            @inferred coords_to_cartesian(chart, ξs[1])
            @inferred cartesian_to_coords(chart, x)
            @inferred change_coords(chart, chart, ξ)
            ξd = SVector(ForwardDiff.Dual(ξ[1], 1.0, 0.0, 0.0), ForwardDiff.Dual(ξ[2], 0.0, 1.0, 0.0), ForwardDiff.Dual(ξ[3], 0.0, 0.0, 1.0))
            xd = coords_to_cartesian(chart, ξd)
            @test eltype(@inferred coords_to_cartesian(chart, ξd)) <: ForwardDiff.Dual
            @test eltype(@inferred cartesian_to_coords(chart, xd)) <: ForwardDiff.Dual
            @test eltype(@inferred change_coords(chart, chart, ξd)) <: ForwardDiff.Dual
            # a dual parameter
            cd = _ch_dual_chart(chart)
            @inferred coords_to_cartesian(cd, ξ)
            @inferred cartesian_to_coords(cd, x)
            a, b = _ch_alloc(chart, ξ, x)
            @test a == 0
            @test b == 0
        end
        for chart in (PolarChart(), CylindricalChart(), SphericalChart())
            n = chart isa PolarChart ? 2 : 3
            ξ = SVector{n}(ntuple(i -> 0.3i, n))
            @inferred coords_to_cartesian(chart, ξ)
            @inferred cartesian_to_coords(chart, SVector{n}(ntuple(i -> 0.4i, n)))
        end
    end

    @testsection "change_coords" begin
        ξ = (0.4, 0.3, 2.5)
        P₁, P₂ = ProlateSpheroidalChart(1.0), ProlateSpheroidalChart(2.5)
        x = coords_to_cartesian(P₁, ξ)
        ξ₂ = change_coords(P₂, P₁, ξ)
        @test coords_to_cartesian(P₂, ξ₂) ≈ x rtol = 1.0e-12
        @test change_coords(P₁, P₂, ξ₂) ≈ [ξ...] rtol = 1.0e-12
        @test change_coords(P₁, P₁, ξ) ≈ [ξ...] rtol = 1.0e-12
        O₁, O₂ = OblateSpheroidalChart(0.8), OblateSpheroidalChart(1.7)
        ξo = (-1.3, -0.5, 0.9)
        @test coords_to_cartesian(O₂, change_coords(O₂, O₁, ξo)) ≈ coords_to_cartesian(O₁, ξo) rtol = 1.0e-12
        # prolate ↔ oblate
        @test coords_to_cartesian(O₁, change_coords(O₁, P₁, ξ)) ≈ x rtol = 1.0e-12
        @test coords_to_cartesian(P₂, change_coords(P₂, O₁, ξo)) ≈ coords_to_cartesian(O₁, ξo) rtol = 1.0e-12
        # spheroidal ↔ spherical: r = |x|, cos θ = x₃/r, ϕ unchanged
        θ, ϕ, r = change_coords(SphericalChart(), P₁, ξ)
        @test r ≈ norm(x) && cos(θ) ≈ x[3] / norm(x) && ϕ ≈ ξ[1]
        @test coords_to_cartesian(P₂, change_coords(P₂, SphericalChart(), (0.7, -1.1, 3.0))) ≈
            coords_to_cartesian(SphericalChart(), (0.7, -1.1, 3.0)) rtol = 1.0e-12
        # cylindrical ↔ spheroidal
        @test coords_to_cartesian(CylindricalChart(), change_coords(CylindricalChart(), O₁, ξo)) ≈
            coords_to_cartesian(O₁, ξo) rtol = 1.0e-12
        # ellipsoidal ↔ prolate (a point of the quarter space)
        E = EllipsoidalChart(2.0, 1.0)
        ξe = (2.5, 1.3, 0.4)
        @test coords_to_cartesian(P₁, change_coords(P₁, E, ξe)) ≈ coords_to_cartesian(E, ξe) rtol = 1.0e-12
        # dimensions must agree
        @test_throws MethodError change_coords(PolarChart(), P₁, ξ)
    end

    @testsection "Limits" begin
        # a large q: the prolate chart approaches the spherical one
        c = 1.5
        chart = ProlateSpheroidalChart(c)
        for p in (-0.8, 0.1, 0.9)
            q = 1.0e6
            x = coords_to_cartesian(chart, (0.7, p, q))
            θ, ϕ, r = cartesian_to_coords(SphericalChart(), x)
            @test r ≈ c * q rtol = 1.0e-9
            @test cos(θ) ≈ p rtol = 1.0e-9
            @test ϕ ≈ 0.7
        end
        # the oblate chart too, with p = cos θ
        chart = OblateSpheroidalChart(c)
        for p in (-0.8, 0.1, 0.9)
            τ = 1.0e6
            θ, ϕ, r = cartesian_to_coords(SphericalChart(), coords_to_cartesian(chart, (0.7, p, τ)))
            @test r ≈ c * τ rtol = 1.0e-9
            @test cos(θ) ≈ p rtol = 1.0e-9
        end
        # q → 1: the segment between the foci; p = x₃/c
        x = coords_to_cartesian(ProlateSpheroidalChart(c), (0.2, 0.6, 1.0))
        @test x ≈ [0, 0, 0.6c] atol = 1.0e-15
        # τ → 0: the focal disk, ϱ = c √(1 - p²)
        x = coords_to_cartesian(OblateSpheroidalChart(c), (0.0, 0.6, 0.0))
        @test x ≈ [0.8c, 0, 0] atol = 1.0e-15
        # ellipsoidal, ρ large: x ≈ ρ times a unit vector (confocal ellipsoids become spheres)
        chart = EllipsoidalChart(2.0, 1.0)
        ρ = 1.0e6
        x = coords_to_cartesian(chart, (ρ, 1.3, 0.4))
        @test norm(x) ≈ ρ rtol = 1.0e-6
    end

    @testsection "Parameters: errors and symbols" begin
        @test_throws DomainError ProlateSpheroidalChart(-1.0)
        @test_throws DomainError ProlateSpheroidalChart(0.0)
        @test_throws DomainError OblateSpheroidalChart(0.0)
        @test_throws DomainError OblateSpheroidalChart(-2)
        @test_throws DomainError EllipsoidalChart(0.5, 0.7)
        @test_throws DomainError EllipsoidalChart(1.0, 0.0)
        @test_throws DomainError EllipsoidalChart(1.0, 1.0)
        @test_throws DomainError EllipsoidalChart(1.0, 2.0, 3.0)
        @test_throws DomainError ToroidalChart(0.0)
        @test_throws DomainError ToroidalChart(-1.5)
        @test_throws DomainError ToroidalChart(1.0, 1.0)
        @test_throws DomainError ToroidalChart(1.0, 2.0)
        @test_throws DomainError ToroidalChart(2.0, 0.0)
        @test ProlateSpheroidalChart(2) isa ProlateSpheroidalChart{Int}
        @test ProlateSpheroidalChart(1.5f0) isa ProlateSpheroidalChart{Float32}
        @test eltype(coords_to_cartesian(ProlateSpheroidalChart(1.5f0), (0.3f0, 0.2f0, 2.0f0))) == Float32

        # SymPy
        cs, h₂s, h₃s = symbols("c h2 h3", positive = true)
        ϕs, ps, qs = symbols("ϕ p q", real = true)
        for (chart, ξ, ξ₀) in (
                (ProlateSpheroidalChart(cs), (ϕs, ps, qs), (0.3, 0.4, 1.7)),
                (OblateSpheroidalChart(cs), (ϕs, ps, qs), (0.3, 0.4, 1.7)),
            )
            @test chart.c == cs
            X = coords_to_cartesian(chart, ξ)
            Xnum = coords_to_cartesian(chart isa ProlateSpheroidalChart ? ProlateSpheroidalChart(1.5) : OblateSpheroidalChart(1.5), ξ₀)
            at = Dict(cs => 1.5, ϕs => ξ₀[1], ps => ξ₀[2], qs => ξ₀[3])
            @test [Float64(X[i].subs(at)) for i in 1:3] ≈ Xnum rtol = 1.0e-12
        end
        E = EllipsoidalChart(h₂s, h₃s)
        ρs, μs, νs = symbols("ρ μ", positive = true)..., symbols("ν", real = true)
        X = coords_to_cartesian(E, (ρs, μs, νs))
        at = Dict(h₂s => 2.0, h₃s => 1.0, ρs => 2.5, μs => 1.3, νs => 0.4)
        @test [Float64(X[i].subs(at)) for i in 1:3] ≈ coords_to_cartesian(EllipsoidalChart(2.0, 1.0), (2.5, 1.3, 0.4)) rtol = 1.0e-12
        as, αs = symbols("a α", positive = true)
        βs = symbols("β", real = true)
        Tor = ToroidalChart(as)
        @test Tor.a == as
        X = coords_to_cartesian(Tor, (ϕs, αs, βs))
        at = Dict(as => 1.5, ϕs => 0.3, αs => 0.4, βs => 1.7)
        @test [Float64(X[i].subs(at)) for i in 1:3] ≈ coords_to_cartesian(ToroidalChart(1.5), (0.3, 0.4, 1.7)) rtol = 1.0e-12
        # the radii of a torus as symbols: nothing is compared
        Rs, rs = symbols("R r", positive = true)
        @test ToroidalChart(Rs, rs).a == sqrt(Rs^2 - rs^2)

        # Symbolics
        Symbolics.@variables c ϕ p q ρ μ ν h₂ h₃
        val(e, d) = Float64(Symbolics.value(Symbolics.substitute(e, d; fold = Val(true))))
        P = ProlateSpheroidalChart(c)
        X = coords_to_cartesian(P, (ϕ, p, q))
        d = Dict(c => 1.5, ϕ => 0.3, p => 0.4, q => 1.7)
        @test [val(X[i], d) for i in 1:3] ≈ coords_to_cartesian(ProlateSpheroidalChart(1.5), (0.3, 0.4, 1.7)) rtol = 1.0e-12
        O = OblateSpheroidalChart(c)
        X = coords_to_cartesian(O, (ϕ, p, q))
        @test [val(X[i], d) for i in 1:3] ≈ coords_to_cartesian(OblateSpheroidalChart(1.5), (0.3, 0.4, 1.7)) rtol = 1.0e-12
        E = EllipsoidalChart(h₂, h₃)
        X = coords_to_cartesian(E, (ρ, μ, ν))
        d = Dict(h₂ => 2.0, h₃ => 1.0, ρ => 2.5, μ => 1.3, ν => 0.4)
        @test [val(X[i], d) for i in 1:3] ≈ coords_to_cartesian(EllipsoidalChart(2.0, 1.0), (2.5, 1.3, 0.4)) rtol = 1.0e-12
        # the Lamé coefficients and the frame accept symbols too
        χ = TensND._lame(E, (ρ, μ, ν))
        @test [val(χ[i], d) for i in 1:3] ≈ collect(TensND._lame(EllipsoidalChart(2.0, 1.0), (2.5, 1.3, 0.4))) rtol = 1.0e-12
        Symbolics.@variables a α β
        Tor = ToroidalChart(a)
        d = Dict(a => 1.5, ϕ => 0.3, α => 0.4, β => 1.7)
        X = coords_to_cartesian(Tor, (ϕ, α, β))
        @test [val(X[i], d) for i in 1:3] ≈ coords_to_cartesian(ToroidalChart(1.5), (0.3, 0.4, 1.7)) rtol = 1.0e-12
        χ = TensND._lame(Tor, (ϕ, α, β))
        @test [val(χ[i], d) for i in 1:3] ≈ collect(TensND._lame(ToroidalChart(1.5), (0.3, 0.4, 1.7))) rtol = 1.0e-12
        R = TensND._frame(Tor, (ϕ, α, β))
        @test [val(R[i, j], d) for i in 1:3, j in 1:3] ≈ Matrix(TensND._frame(ToroidalChart(1.5), (0.3, 0.4, 1.7))) rtol = 1.0e-12
    end

    # A derivative carried by one coordinate only: the frame takes the type of an
    # entry that reads the three, and its derivative is that of the frame with all
    # the coordinates promoted to the dual type. The azimuth of the spheroidal
    # charts was converted to the type of the other two.
    @testset "frame — a derivative along one coordinate" begin
        for (chart, pts) in _ch_cases, ξ in pts[1:3], k in 1:3
            D(x, i) = i == k ? ForwardDiff.Dual{:charts}(x, 1.0) : x
            one_dual = Tuple(D(ξ[i], i) for i in 1:3)
            all_dual = promote(one_dual...)
            E₁ = unit_vectors(chart, one_dual)
            E₃ = unit_vectors(chart, all_dual)
            @test eltype(E₁) <: ForwardDiff.Dual
            @test ForwardDiff.partials.(E₁) == ForwardDiff.partials.(E₃)
            @test ForwardDiff.value.(E₁) ≈ unit_vectors(chart, ξ) rtol = 1.0e-14
        end
        # the azimuth alone, against the closed form ∂e_φ/∂φ = -(cos φ, sin φ, 0)
        for chart in (ProlateSpheroidalChart(1.5), OblateSpheroidalChart(1.5))
            ϕ = 0.7
            ∂e = ForwardDiff.derivative(φ -> unit_vectors(chart, (φ, 0.4, 1.7))[:, 1], ϕ)
            @test ∂e ≈ [-cos(ϕ), -sin(ϕ), 0.0] rtol = 1.0e-14
        end
    end
end
