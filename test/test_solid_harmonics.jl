# Solid harmonics, vector harmonics, solutions of the Lamé equation and their
# translation. References independent of the Cartesian recurrences under test:
# closed forms of the low degrees, the meridian harmonics of the spherical chart,
# the differential relations that define the families (gradient, divergence,
# curl) and the Lamé equation through ForwardDiff, and the direct evaluation of
# a translated harmonic or solution at points drawn at random.

import Symbolics

# Real and imaginary parts differentiated apart: the fields are complex.
_so_jac(f, x) = ForwardDiff.jacobian(v -> real.(f(v)), x) + im * ForwardDiff.jacobian(v -> imag.(f(v)), x)
_so_div(f, x) = tr(_so_jac(f, x))
function _so_curl(f, x)
    J = _so_jac(f, x)
    return [J[3, 2] - J[2, 3], J[1, 3] - J[3, 1], J[2, 1] - J[1, 2]]
end
# The Lamé operator 2(1-ν)/(1-2ν) ∇(∇·u) - ∇×∇×u.
function _so_lame(f, x, ν)
    graddiv = ForwardDiff.gradient(v -> real(_so_div(f, v)), x) + im * ForwardDiff.gradient(v -> imag(_so_div(f, v)), x)
    return 2 * (1 - ν) / (1 - 2ν) * graddiv - _so_curl(v -> _so_curl(f, v), x)
end

# The series of a harmonic translated to a center at R: the terms of degree
# n ≤ N on the table `t` of the harmonics of the target at r.
_so_scalar_series(kind, n′, m′, h, t, N) =
    sum(solid_harmonic_translation(kind, n′, n, m′, m, h) * t[n, m] for n in 0:N for m in (-n):n)
# The same for a Lamé solution, `target` being `regular_lame_solution` or
# `irregular_lame_solution`. A term whose coefficient is zero is skipped: the
# decaying solutions of the last two families do not exist at the degree 0.
function _so_lame_series(kind, i, n′, m′, h, R, target, r, ν, t, N)
    terms = [
        (c[1] + 4 * (1 - ν) * c[2]) * target(j, n, m, r, ν, t)
            for j in 1:i for n in 0:N for m in (-n):n
            for c in (lame_solution_translation(kind, i, j, n′, n, m′, m, h, R),) if !all(iszero, c)
    ]
    return sum(terms)
end
_so_relerr(a, b) = Float64(norm(a - b) / norm(b))
# The value of a symbolic complex number at the point `at` of its variables.
_so_part(e, at) = Float64(Symbolics.value(Symbolics.substitute(e, at; fold = Val(true))))
_so_value(e, at) = complex(_so_part(real(e), at), _so_part(imag(e), at))
# A point drawn at random on the sphere of radius ρ.
_so_point(ρ) = (v = randn(3); ρ * v / norm(v))

@testsection "Solid harmonics" begin
    x = [0.3, -0.7, 0.45]

    @testsection "Closed forms of the low degrees" begin
        w, z, r = complex(x[1], x[2]), x[3], norm(x)
        y = regular_solid_harmonics(x, 3)
        Y = irregular_solid_harmonics(x, 3)
        @test y[0, 0] ≈ 1 && y[1, 0] ≈ z && y[1, 1] ≈ w / 2 && y[1, -1] ≈ -conj(w) / 2
        @test y[2, 0] ≈ (3z^2 - r^2) / 4 && y[2, 1] ≈ z * w / 2 && y[2, 2] ≈ w^2 / 8 && y[2, -2] ≈ conj(w)^2 / 8
        @test Y[0, 0] ≈ 1 / r && Y[1, 0] ≈ z / r^3 && Y[1, 1] ≈ w / r^3 && Y[1, -1] ≈ -conj(w) / r^3
        @test Y[2, 0] ≈ (3z^2 - r^2) / r^5 && Y[2, 1] ≈ 3z * w / r^5
        # an order beyond the degree reads as zero, a degree beyond the table is refused
        @test y[2, 3] == 0 && Y[1, -2] == 0
        @test_throws BoundsError y[4, 0]
        @test_throws BoundsError y[-1, 0]
        @test regular_solid_harmonics(zeros(3), 2)[0, 0] == 1
        # a table from its values
        h = SolidHarmonicTable((n, m) -> y[n, m], 3)
        @test h.values == y.values && h[2, -1] == y[2, -1]
        @test y.values[solid_harmonic_index(2, 1)] == y[2, 1] && solid_harmonic_index(3, 3) == length(y.values)
        @test_throws DomainError solid_harmonic_index(2, 3)
    end

    @testsection "The meridian harmonics of the spherical chart" begin
        ξ = cartesian_to_coords(SphericalChart(), x)       # (θ, ϕ, r)
        N = 8
        y = regular_solid_harmonics(x, N)
        Y = irregular_solid_harmonics(x, N)
        for m in 0:N
            I = interior_harmonics(SphericalChart(), N, m, ξ)
            E = exterior_harmonics(SphericalChart(), N, m, ξ)
            for n in m:N
                @test y[n, m] ≈ (-1)^m * I[n + 1] * cis(m * ξ[2]) / factorial(n + m) rtol = 1.0e-12
                @test Y[n, m] ≈ (-1)^m * factorial(n - m) * E[n + 1] * cis(m * ξ[2]) rtol = 1.0e-12
            end
        end
        # Y_n^m = (n-m)! (n+m)! y_n^m / r^{2n+1}, and the norm
        for n in 0:N, m in (-n):n
            @test Y[n, m] ≈ solid_harmonic_norm(n, m)^2 * y[n, m] / norm(x)^(2n + 1) rtol = 1.0e-12
        end
        @test solid_harmonic_norm(2, 1) ≈ sqrt(6) && solid_harmonic_norm(3, -3) ≈ sqrt(720)
        # in a number type: the Float64 one agrees with the logarithms to rounding,
        # the BigFloat one with the factorials written as products of integers
        for n in (0, 3, 17, 40, 85), m in (-n, -1, 0, 2, n)
            abs(m) ≤ n || continue
            @test @inferred(solid_harmonic_norm(Float64, n, m)) ≈ solid_harmonic_norm(n, m) rtol = 1.0e-12
            setprecision(BigFloat, 256) do
                exact = prod(big(1):big(n - m)) * prod(big(1):big(n + m))
                @test abs(solid_harmonic_norm(BigFloat, n, m)^2 / exact - 1) < 1.0e-70
            end
        end
        @test solid_harmonic_norm(BigFloat, 4, 1) isa BigFloat && solid_harmonic_norm(Float32, 4, 1) isa Float32
    end

    @testsection "Derivatives and harmonicity" begin
        N = 5
        y = regular_solid_harmonics(x, N + 1)
        Y = irregular_solid_harmonics(x, N + 1)
        dy = ForwardDiff.derivative(h -> real.(regular_solid_harmonics(x .+ h .* [0, 0, 1], N).values), 0.0)
        dY = ForwardDiff.derivative(h -> imag.(irregular_solid_harmonics(x .+ h .* [0, 0, 1], N).values), 0.0)
        k = 0
        for t in 0:N, s in 0:t
            k += 1
            # ∂₃ y_t^s = y_{t-1}^s and ∂₃ Y_t^s = -Y_{t+1}^s (Hobson)
            @test dy[k] ≈ (t > 0 ? real(y[t - 1, s]) : 0.0) atol = 1.0e-13
            @test dY[k] ≈ -imag(Y[t + 1, s]) rtol = 1.0e-12 atol = 1.0e-13
        end
        lap(f) = tr(ForwardDiff.hessian(f, x))
        @test abs(lap(v -> real(regular_solid_harmonics(v, 4)[4, 2]))) < 1.0e-12
        @test abs(lap(v -> imag(irregular_solid_harmonics(v, 4)[4, 3]))) < 1.0e-9
    end

    @testsection "Translation of a decaying harmonic" begin
        # Y_k^l(r + R) = Σ (-1)^{t+s} Y_{k+t}^{l-s}(R) y_t^s(r), ‖r‖ < ‖R‖
        R, r = [1.1, -0.6, 0.9], [0.15, 0.2, -0.1]
        N = 30
        YR = irregular_solid_harmonics(R, N + 3)
        yr = regular_solid_harmonics(r, N)
        direct = irregular_solid_harmonics(R .+ r, 3)
        for (k, l) in ((1, 0), (2, -1), (3, 3))
            @test sum((-1)^(t + s) * YR[k + t, l - s] * yr[t, s] for t in 0:N for s in (-t):t) ≈ direct[k, l] rtol = 1.0e-12
        end
    end

    @testsection "Types, symbols and refusals" begin
        @test @inferred(regular_solid_harmonics([1.0, 2.0, 3.0], 3)) isa SolidHarmonicTable{ComplexF64}
        @test @inferred(irregular_solid_harmonics([1, 2, 3], 3)) isa SolidHarmonicTable{ComplexF64}
        @test regular_solid_harmonics(Float32[1, 2, 3], 2) isa SolidHarmonicTable{ComplexF32}
        Symbolics.@variables a b c
        ys = regular_solid_harmonics([a, b, c], 3)
        val(e) = _so_value(e, Dict(a => 0.3, b => -0.7, c => 0.45))
        @test val(ys[3, 1]) ≈ regular_solid_harmonics(x, 3)[3, 1] rtol = 1.0e-12
        @test_throws DimensionMismatch regular_solid_harmonics([1.0, 2.0], 2)
        @test_throws DomainError regular_solid_harmonics([1.0, 2.0, 3.0], -1)
        @test_throws DomainError irregular_solid_harmonics(zeros(3), 2)
    end
end

@testsection "Vector harmonics and Lamé solutions" begin
    x, ν = [0.3, -0.7, 0.45], 0.3
    Yt(v, n) = irregular_solid_harmonics(v, n)
    yt(v, n) = regular_solid_harmonics(v, n)
    grad(f) = ForwardDiff.gradient(v -> real(f(v)), x) + im * ForwardDiff.gradient(v -> imag(f(v)), x)

    @testsection "The relations that define the families" begin
        for (t, s) in ((1, 0), (2, 1), (3, -2), (4, 4))
            Y1(v) = irregular_vector_harmonic(1, t, s, Yt(v, t + 1))
            Y2(v) = irregular_vector_harmonic(2, t, s, Yt(v, t + 1))
            Y3(v) = irregular_vector_harmonic(3, t, s, Yt(v, t + 1))
            y1(v) = regular_vector_harmonic(1, t, s, yt(v, t + 1))
            y2(v) = regular_vector_harmonic(2, t, s, yt(v, t + 1))
            y3(v) = regular_vector_harmonic(3, t, s, yt(v, t + 1))
            @test Y1(x) ≈ grad(v -> Yt(v, t)[t, s]) rtol = 1.0e-11
            @test y1(x) ≈ grad(v -> yt(v, t)[t, s]) rtol = 1.0e-11
            @test Y2(x) ≈ cross(Y1(x), x) / t rtol = 1.0e-12          # rotation fields
            @test y2(x) ≈ -cross(y1(x), x) / (t + 1) rtol = 1.0e-12
            @test abs(_so_div(Y2, x)) < 1.0e-9 && abs(_so_div(y2, x)) < 1.0e-11
            @test _so_div(Y3, x) ≈ -Yt(x, t)[t, s] rtol = 1.0e-10
            @test _so_div(y3, x) ≈ -yt(x, t)[t, s] rtol = 1.0e-10
            @test _so_curl(Y2, x) ≈ -Y1(x) rtol = 1.0e-10
            @test _so_curl(Y3, x) ≈ Y2(x) rtol = 1.0e-10
            @test _so_curl(y3, x) ≈ y2(x) rtol = 1.0e-10
            # x·Y⁽³⁾ = r² Y_t^s/(2t-1) and x·y⁽³⁾ = -r² y_t^s/(2t+3)
            @test dot(x, Y3(x)) ≈ sum(abs2, x) * Yt(x, t)[t, s] / (2t - 1) rtol = 1.0e-12
            @test dot(x, y3(x)) ≈ -sum(abs2, x) * yt(x, t)[t, s] / (2t + 3) rtol = 1.0e-12
        end
        @test_throws DomainError regular_vector_harmonic(4, 1, 0, yt(x, 2))
        @test_throws DomainError irregular_vector_harmonic(0, 1, 0, Yt(x, 2))
    end

    @testsection "The Lamé equation and the low degrees" begin
        for (t, s) in ((1, 1), (2, 0), (3, -1)), i in 1:3
            U(v) = irregular_lame_solution(i, t, s, v, ν)
            u(v) = regular_lame_solution(i, t, s, v, ν)
            @test norm(_so_lame(U, x, ν)) < 1.0e-7 * norm(U(x)) / norm(x)^2
            @test norm(_so_lame(u, x, ν)) < 1.0e-9
        end
        # the dilatation, the translations, a rotation, a uniform deviatoric strain
        @test regular_lame_solution(3, 0, 0, x, ν) ≈ (4ν - 2) / 3 * x
        @test regular_lame_solution(1, 1, 0, x, ν) ≈ [0, 0, 1]
        @test regular_lame_solution(1, 1, 1, x, ν) ≈ [1, im, 0] / 2
        @test regular_lame_solution(2, 1, 0, x, ν) ≈ [x[2], -x[1], 0] / 2
        @test regular_lame_solution(1, 2, 0, x, ν) ≈ [-x[1] / 2, -x[2] / 2, x[3]]
        @test irregular_lame_solution(1, 0, 0, x, ν) ≈ -x / norm(x)^3     # a center of dilatation
        # divergence and curl of the third family (kushch2013, Eq. (4.35))
        for (t, s) in ((2, 1), (3, 0))
            @test _so_div(v -> irregular_lame_solution(3, t, s, v, ν), x) ≈ 2 * (2ν - 1) * Yt(x, t)[t, s] rtol = 1.0e-9
            @test _so_curl(v -> regular_lame_solution(3, t, s, v, ν), x) ≈ 4 * (1 - ν) * regular_lame_solution(2, t, s, x, ν) rtol = 1.0e-9
        end
        @test @inferred(regular_lame_solution(3, 2, 1, x, ν)) isa AbstractVector{ComplexF64}
        @test @inferred(irregular_lame_solution(2, 2, 1, x, ν)) isa AbstractVector{ComplexF64}
        # the Poisson ratio may carry a derivative: dU⁽³⁾/dν = -4 Y⁽³⁾
        @test ForwardDiff.derivative(n -> real(irregular_lame_solution(3, 2, 1, x, n)), ν) ≈
            -4 * real(irregular_vector_harmonic(3, 2, 1, Yt(x, 3))) rtol = 1.0e-12
    end

    @testsection "Translation of the Lamé solutions" begin
        R, r = [1.1, -0.6, 0.9], [0.12, 0.2, -0.1]
        kmax = 26
        Y = irregular_solid_harmonics(R, kmax + 4)
        for (i, t, s) in ((1, 0, 0), (1, 2, 1), (2, 1, 0), (2, 3, 2), (3, 1, 0), (3, 1, 1), (3, 2, 0), (3, 2, 2), (3, 3, -1))
            series = zeros(ComplexF64, 3)
            for k in 0:kmax, l in (-k):k, j in 1:3
                a, b = lame_solution_translation(i, j, t, k, s, l, Y, R)
                series += (-1)^(k + l) * (a + 4 * (1 - ν) * b) * regular_lame_solution(j, k, l, r, ν)
            end
            @test series ≈ irregular_lame_solution(i, t, s, R + r, ν) rtol = 1.0e-12
        end
        # the families above the one translated do not appear
        @test lame_solution_translation(1, 2, 2, 3, 0, 1, Y, R) == (0, 0)
        @test lame_solution_translation(2, 3, 2, 3, 0, 1, Y, R) == (0, 0)
        # the derivative along the position of the second center, against the
        # derivative of the direct evaluation of the translated solution
        f(h) = (
            Rh = R + h * [0, 0, 1]; Yh = irregular_solid_harmonics(Rh, 34);
            sum((-1)^(k + l) * sum(lame_solution_translation(3, j, 2, k, 1, l, Yh, Rh) .* (1, 4 * (1 - ν))) * regular_lame_solution(j, k, l, r, ν) for k in 0:30 for l in (-k):k for j in 1:3)
        )
        @test ForwardDiff.derivative(h -> real(f(h)), 0.0) ≈
            ForwardDiff.derivative(h -> real(irregular_lame_solution(3, 2, 1, R + h * [0, 0, 1] + r, ν)), 0.0) rtol = 1.0e-9
    end
end

@testsection "Translations between two centers" begin
    I2R, R2R, I2I = IrregularToRegular(), RegularToRegular(), IrregularToIrregular()
    ν = 0.3

    @testsection "Regular to regular: a finite sum" begin
        for _ in 1:3
            R, r = _so_point(0.5 + rand()), _so_point(0.5 + rand())     # no condition on r and R
            N = 6
            yR, yr, direct = regular_solid_harmonics(R, N + 2), regular_solid_harmonics(r, N + 3), regular_solid_harmonics(r + R, N + 1)
            for n′ in 0:N, m′ in (-n′):n′
                @test _so_scalar_series(R2R, n′, m′, yR, yr, n′) ≈ direct[n′, m′] rtol = 1.0e-12 atol = 1.0e-13
                for i in (n′ == 0 ? 3 : 1):3     # at the degree 0, the dilatation alone
                    u = regular_lame_solution(i, n′, m′, r + R, ν, direct)
                    # the terms are of order one where r + R is close to the first center
                    @test _so_lame_series(R2R, i, n′, m′, yR, R, regular_lame_solution, r, ν, yr, n′ + 2) ≈ u rtol = 1.0e-12 atol = 1.0e-13
                end
            end
        end
        # the terms beyond the sum are zero: n > n′ + i - j, an order beyond the degree
        yR, R = regular_solid_harmonics([0.4, -0.3, 0.2], 6), [0.4, -0.3, 0.2]
        @test solid_harmonic_translation(R2R, 2, 3, 0, 1, yR) == 0 && solid_harmonic_translation(R2R, 2, 1, 2, -1, yR) == 0
        @test lame_solution_translation(R2R, 3, 3, 2, 3, 0, 1, yR, R) == (0, 0)
        @test lame_solution_translation(R2R, 3, 2, 2, 4, 0, 1, yR, R) == (0, 0)
        @test lame_solution_translation(R2R, 3, 1, 2, 5, 0, 1, yR, R) == (0, 0)
        @test lame_solution_translation(R2R, 1, 2, 2, 1, 0, 1, yR, R) == (0, 0)       # a family above the one translated
        @test lame_solution_translation(R2R, 3, 1, 2, 0, 0, 0, yR, R) == (0, 0)       # no first solution of degree 0
    end

    @testsection "Regular to regular: there and back" begin
        # the translation by -R undoes the translation by R
        R = _so_point(0.8)
        yp, ym = regular_solid_harmonics(R, 8), regular_solid_harmonics(-R, 8)
        for (n′, m′) in ((0, 0), (2, -1), (4, 3)), n in 0:n′, m in (-n):n
            back = sum(
                solid_harmonic_translation(R2R, n′, k, m′, l, yp) * solid_harmonic_translation(R2R, k, n, l, m, ym)
                    for k in 0:n′ for l in (-k):k
            )
            @test back ≈ ((n′, m′) == (n, m)) atol = 1.0e-13
        end
        full(c) = c[1] + 4 * (1 - ν) * c[2]
        for (i, n′, m′) in ((1, 2, 1), (2, 2, -1), (3, 1, 0), (3, 2, 2)), j in 1:3, n in (j < 3):(n′ + 2), m in (-n):n
            back = sum(
                full(lame_solution_translation(R2R, i, q, n′, k, m′, l, yp, R)) * full(lame_solution_translation(R2R, q, j, k, n, l, m, ym, -R))
                    for q in 1:3 for k in 0:(n′ + 2) for l in (-k):k
            )
            @test back ≈ ((i, n′, m′) == (j, n, m)) atol = 1.0e-12
        end
    end

    @testsection "Irregular to irregular: a series outside the sphere" begin
        ρ = 0.2
        R, r = _so_point(ρ), _so_point(1.0)                              # ‖r‖ > ‖R‖
        N = 40
        yR, Yr, direct = regular_solid_harmonics(R, N + 2), irregular_solid_harmonics(r, N + 1), irregular_solid_harmonics(r + R, 5)
        for n′ in 0:4, m′ in (-n′):n′
            @test _so_scalar_series(I2I, n′, m′, yR, Yr, N) ≈ direct[n′, m′] rtol = 1.0e-12
            for i in 1:(n′ == 0 ? 1 : 3)
                U = irregular_lame_solution(i, n′, m′, r + R, ν, direct)
                @test norm(_so_lame_series(I2I, i, n′, m′, yR, R, irregular_lame_solution, r, ν, Yr, N) - U) ≤ 1.0e-12 * norm(U)
            end
        end
        # geometric convergence: every degree divides the error by ‖r‖/‖R‖, less the
        # growth of the coefficients with the degree (a factor 4.0 to 4.7 measured here)
        for (i, n′, m′) in ((1, 2, 1), (3, 2, 1))
            U = irregular_lame_solution(i, n′, m′, r + R, ν, direct)
            e = [_so_relerr(_so_lame_series(I2I, i, n′, m′, yR, R, irregular_lame_solution, r, ν, Yr, K), U) for K in (8, 14, 20)]
            @test 0.6 / ρ < (e[1] / e[2])^(1 / 6) < 1.1 / ρ
            @test 0.6 / ρ < (e[2] / e[3])^(1 / 6) < 1.1 / ρ
        end
        # the terms below the sum are zero, and so are the families that do not exist at the degree 0
        @test solid_harmonic_translation(I2I, 3, 2, 1, 0, yR) == 0
        @test lame_solution_translation(I2I, 2, 2, 3, 2, 1, 0, yR, R) == (0, 0)
        @test lame_solution_translation(I2I, 3, 1, 3, 0, 1, 0, yR, R) == (0, 0)
        @test lame_solution_translation(I2I, 3, 2, 1, 0, 0, 0, yR, R) == (0, 0)
        @test lame_solution_translation(I2I, 3, 3, 1, 0, 0, 0, yR, R) == (0, 0)
        @test lame_solution_translation(I2I, 3, 1, 2, 0, 0, 0, yR, R) != (0, 0)       # the center of dilatation
    end

    @testsection "Irregular to regular, and the three together" begin
        # with its sign, the coefficient of the series of the regular solutions
        R, r = _so_point(1.0), _so_point(0.2)
        N = 34
        YR, yr = irregular_solid_harmonics(R, N + 4), regular_solid_harmonics(r, N + 1)
        direct = irregular_solid_harmonics(r + R, 4)
        @test _so_scalar_series(I2R, 3, -2, YR, yr, N) ≈ direct[3, -2] rtol = 1.0e-12
        for (i, n′, m′) in ((1, 0, 0), (2, 2, 1), (3, 1, 1), (3, 3, -2))
            U = irregular_lame_solution(i, n′, m′, r + R, ν, direct)
            @test norm(_so_lame_series(I2R, i, n′, m′, YR, R, regular_lame_solution, r, ν, yr, N) - U) ≤ 1.0e-12 * norm(U)
        end
        for (i, j, n′, n, m′, m) in ((3, 1, 2, 3, 1, -2), (3, 2, 2, 2, 0, 1), (2, 1, 1, 4, 1, 3), (3, 3, 2, 1, -1, 0))
            @test lame_solution_translation(I2R, i, j, n′, n, m′, m, YR, R) ==
                (-1)^(n + m) .* lame_solution_translation(i, j, n′, n, m′, m, YR, R)
        end
        # A decaying field carried by R₁ + R₂ in one step, or by R₁ onto the
        # decaying fields and then by R₂ onto the regular ones (‖R₁‖ < ‖R₂‖).
        R₁, R₂ = _so_point(0.2), _so_point(1.0)
        K = 36
        y₁, Y₂, Y₁₂ = regular_solid_harmonics(R₁, K + 2), irregular_solid_harmonics(R₂, K + 8), irregular_solid_harmonics(R₁ + R₂, 12)
        full(c) = c[1] + 4 * (1 - ν) * c[2]
        for (n′, m′, n, m) in ((0, 0, 1, 1), (2, 1, 3, -2), (3, -3, 2, 0))
            two = sum(
                solid_harmonic_translation(I2I, n′, k, m′, l, y₁) * solid_harmonic_translation(I2R, k, n, l, m, Y₂)
                    for k in 0:K for l in (-k):k
            )
            @test two ≈ solid_harmonic_translation(I2R, n′, n, m′, m, Y₁₂) rtol = 1.0e-11
        end
        for (i, j, n′, n, m′, m) in ((1, 1, 1, 2, 0, 1), (2, 1, 2, 2, 1, 0), (3, 1, 2, 3, 1, -1), (3, 2, 2, 1, 0, 1), (3, 3, 1, 0, 1, 0))
            two = sum(
                full(lame_solution_translation(I2I, i, q, n′, k, m′, l, y₁, R₁)) * full(lame_solution_translation(I2R, q, j, k, n, l, m, Y₂, R₂))
                    for q in 1:i for k in (q > 1):K for l in (-k):k     # no decaying solution (2, 0) or (3, 0)
            )
            @test two ≈ full(lame_solution_translation(I2R, i, j, n′, n, m′, m, Y₁₂, R₁ + R₂)) rtol = 1.0e-10
        end
    end

    @testsection "Derivatives along the centers and the Poisson ratio" begin
        # against the derivative of the direct evaluation of the translated field
        d = _so_point(1.0)
        re1(v) = real(v[1]) + imag(v[2]) + real(v[3])
        # `table` gives the harmonics of R and `about` those of r, of the family of `target`
        function check(kind, table, source, target, about, R, r, N, tol)
            t = about(r, N + 1)
            series(h, p) = (Rh = R + h * d; _so_lame_series(kind, 3, 2, 1, table(Rh, N + 4), Rh, target, r, p, t, N))
            direct(h, p) = source(3, 2, 1, r + R + h * d, p)
            @test ForwardDiff.derivative(h -> re1(series(h, ν)), 0.0) ≈ ForwardDiff.derivative(h -> re1(direct(h, ν)), 0.0) rtol = tol
            @test ForwardDiff.derivative(p -> re1(series(0.0, p)), ν) ≈ ForwardDiff.derivative(p -> re1(direct(0.0, p)), ν) rtol = tol
            # nested, under two tags: ∂²/∂h∂ν
            @test ForwardDiff.derivative(p -> ForwardDiff.derivative(h -> re1(series(h, p)), 0.0), ν) ≈
                ForwardDiff.derivative(p -> ForwardDiff.derivative(h -> re1(direct(h, p)), 0.0), ν) rtol = tol
            return nothing
        end
        check(R2R, regular_solid_harmonics, regular_lame_solution, regular_lame_solution, regular_solid_harmonics, _so_point(0.7), _so_point(1.2), 4, 1.0e-11)
        check(I2I, regular_solid_harmonics, irregular_lame_solution, irregular_lame_solution, irregular_solid_harmonics, _so_point(0.2), _so_point(1.0), 36, 1.0e-9)
        check(I2R, irregular_solid_harmonics, irregular_lame_solution, regular_lame_solution, regular_solid_harmonics, _so_point(1.0), _so_point(0.2), 30, 1.0e-9)
        # a scalar harmonic along R
        R, r = _so_point(0.2), _so_point(1.0)
        Yr = irregular_solid_harmonics(r, 37)
        @test ForwardDiff.derivative(h -> real(_so_scalar_series(I2I, 2, 1, regular_solid_harmonics(R + h * d, 36), Yr, 36)), 0.0) ≈
            ForwardDiff.derivative(h -> real(irregular_solid_harmonics(r + R + h * d, 2)[2, 1]), 0.0) rtol = 1.0e-10
    end

    @testsection "Extended precision, inference and symbols" begin
        # the finite sum to the precision of the numbers; the series beyond that of Float64
        setprecision(BigFloat, 256) do
            R, r, νb = big.([0.15, 0.2, -0.1]), big.([1.1, -0.6, 0.9]), big"0.3"
            yR, yr = regular_solid_harmonics(R, 6), regular_solid_harmonics(r, 7)
            @test abs(_so_scalar_series(R2R, 4, -3, yR, yr, 4) / regular_solid_harmonics(r + R, 4)[4, -3] - 1) < 1.0e-70
            for i in 1:3
                @test _so_relerr(_so_lame_series(R2R, i, 4, 2, yR, R, regular_lame_solution, r, νb, yr, 6), regular_lame_solution(i, 4, 2, r + R, νb)) < 1.0e-70
            end
            N = 60                                                      # (‖R‖/‖r‖)⁶⁰ ≈ 3e-46
            yR, Yr = regular_solid_harmonics(R, N + 2), irregular_solid_harmonics(r, N + 1)
            @test abs(_so_scalar_series(I2I, 2, 1, yR, Yr, N) / irregular_solid_harmonics(r + R, 2)[2, 1] - 1) < 1.0e-38
            for i in 1:3
                e = _so_relerr(_so_lame_series(I2I, i, 2, 1, yR, R, irregular_lame_solution, r, νb, Yr, N), irregular_lame_solution(i, 2, 1, r + R, νb))
                @test e < 1.0e-36
            end
            YR, yr = irregular_solid_harmonics(r, N + 4), regular_solid_harmonics(R, N + 1)      # the centers exchanged
            for i in 1:3
                e = _so_relerr(_so_lame_series(I2R, i, 2, 1, YR, r, regular_lame_solution, R, νb, yr, N), irregular_lame_solution(i, 2, 1, r + R, νb))
                @test e < 1.0e-36
            end
        end
        R = [0.4, -0.3, 0.2]
        yR, YR = regular_solid_harmonics(R, 8), irregular_solid_harmonics(R, 8)
        dual(v) = ForwardDiff.Dual.(v, 1.0)
        for (kind, h) in ((I2R, YR), (R2R, yR), (I2I, yR))
            @test @inferred(solid_harmonic_translation(kind, 2, 3, 1, -1, h)) isa ComplexF64
            for (i, j) in ((1, 1), (2, 1), (3, 2), (3, 1), (1, 3))
                @test @inferred(lame_solution_translation(kind, i, j, 3, 2, 1, -1, h, R)) isa NTuple{2, ComplexF64}
            end
        end
        hd = regular_solid_harmonics(dual(R), 8)
        @test @inferred(lame_solution_translation(R2R, 3, 1, 3, 2, 1, -1, hd, dual(R))) isa NTuple{2, Complex{<:ForwardDiff.Dual}}
        @test @inferred(lame_solution_translation(3, 1, 3, 2, 1, -1, YR, R)) isa NTuple{2, ComplexF64}
        @test I2R isa SolidHarmonicTranslation && R2R isa SolidHarmonicTranslation && I2I isa SolidHarmonicTranslation
        # a table that stops below the degree a coefficient reads is refused, not read as zero
        @test_throws ArgumentError solid_harmonic_translation(I2R, 5, 4, 0, 0, YR)
        @test_throws ArgumentError solid_harmonic_translation(R2R, 9, 0, 0, 0, yR)
        @test_throws ArgumentError solid_harmonic_translation(I2I, 0, 9, 0, 0, yR)
        @test_throws ArgumentError lame_solution_translation(I2R, 3, 3, 5, 4, 0, 0, YR, R)
        @test_throws ArgumentError lame_solution_translation(I2R, 3, 1, 5, 5, 0, 0, YR, R)      # H reads n′ + n - 1
        @test lame_solution_translation(I2R, 3, 1, 5, 4, 0, 0, YR, R) isa NTuple{2, ComplexF64}
        @test lame_solution_translation(R2R, 3, 1, 9, 0, 0, 0, yR, R) == (0, 0)                 # no first solution of degree 0: nothing read
        @test_throws ArgumentError lame_solution_translation(R2R, 3, 1, 8, 1, 0, 0, yR, R)
        @test_throws ArgumentError lame_solution_translation(I2I, 2, 1, 1, 9, 0, 0, yR, R)
        @test lame_solution_translation(I2I, 1, 2, 1, 30, 0, 0, yR, R) == (0, 0)                # a family above: nothing read
        # symbolic centers: the coefficients of the finite sum are polynomials of R
        Symbolics.@variables a b c
        val(e) = _so_value(e, Dict(a => R[1], b => R[2], c => R[3]))
        ys = regular_solid_harmonics([a, b, c], 4)
        @test val(solid_harmonic_translation(R2R, 3, 1, 2, 0, ys)) ≈ solid_harmonic_translation(R2R, 3, 1, 2, 0, yR) rtol = 1.0e-12
        for (i, j, n) in ((3, 3, 2), (3, 2, 3), (3, 1, 2), (2, 1, 3))
            cs, cn = lame_solution_translation(R2R, i, j, 3, n, 2, 1, ys, [a, b, c]), lame_solution_translation(R2R, i, j, 3, n, 2, 1, yR, R)
            @test val(cs[1]) ≈ cn[1] atol = 1.0e-12
            @test val(cs[2]) ≈ cn[2] atol = 1.0e-12
        end
    end
end
