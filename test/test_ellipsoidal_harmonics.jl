# Lamé functions and ellipsoidal harmonics. References: the closed forms of the
# low degrees (Dassios 2012, Eqs. (3.37), (3.38), (3.95), (3.96)), harmonicity
# checked by automatic differentiation, the degree 1 in closed form, and the
# normalization constants of Kushch (2020), Table 1, p. 8 (ellipsoid of
# semi-axes (1.5, 1, 0.5)), computed here by a quadrature of the surface
# harmonics independent of the code under test. The number types (`BigFloat`,
# duals in the semi-focal distances) are checked on the Lamé equation itself,
# which the functions of both kinds satisfy in every channel of derivative, on
# two precisions compared, and on centered differences taken in `BigFloat`.

import Symbolics

# The chart of the ellipsoid of semi-axes a₁ > a₂ > a₃.
_eh_chart(a₁, a₂, a₃) = EllipsoidalChart(sqrt(a₁^2 - a₃^2), sqrt(a₁^2 - a₂^2))

# The functions x ↦ (E, E′) of the two kinds on ρ > h₂.
_eh_first_kind(h₂, h₃, E) = x -> lame_value(E, x, sqrt(x^2 - h₃^2), sqrt(x^2 - h₂^2), 1, 1)
_eh_second_kind(h₂, h₃, E) = x -> lame_second_kind(EllipsoidalChart(h₂, h₃), E, x)

# The residual of the Lamé equation of degree n and separation constant p at
# x > h₂ for the function f: x ↦ (E, E′), E″ by automatic differentiation,
# relative to the largest of its three terms.
function _eh_lame_residual(h₂, h₃, n, p, f::F, x) where {F}
    E, dE = f(x)
    d²E = ForwardDiff.derivative(t -> f(t)[2], x)
    terms = ((x^2 - h₃^2) * (x^2 - h₂^2) * d²E, x * (2 * x^2 - h₃^2 - h₂^2) * dE, ((h₃^2 + h₂^2) * p - n * (n + 1) * x^2) * E)
    return sum(terms) / maximum(abs ∘ primal, terms)
end
# The same for every Lamé function of the degrees 1 to nmax of the chart
# z = (h₂, h₃), of the kind `kind`.
_eh_lame_residuals(kind::K, z, nmax, x) where {K} = [
    _eh_lame_residual(z[1], z[2], n, E.p, kind(z[1], z[2], E), x) for n in 1:nmax for E in lame_functions(EllipsoidalChart(z[1], z[2]), n)
]

# Centered difference of f at x in `BigFloat`: a reference for a derivative
# computed by dual numbers, of truncation error δ² f‴/6 ≈ 1e-41 f‴.
_eh_centered(f::F, x; δ = big"1e-20") where {F} = Float64.((f(big(x) + δ) .- f(big(x) - δ)) ./ (2δ))

# Kushch (2020), Table 1: (n, γ) for the ellipsoid (1.5, 1, 0.5).
const _EH_KUSHCH_2020 = ((1, 10.471975), (1, 6.2831853), (5, 0.021145271), (5, 0.050203007), (10, 4.1852909e-5), (10, 2.1196723e-4))

@testsection "Ellipsoidal harmonics" begin
    a = (1.3, 0.9, 0.5)
    chart = _eh_chart(a...)
    h₂, h₃ = chart.h₂, chart.h₃
    h₁ = sqrt(h₂^2 - h₃^2)

    @testsection "Lamé functions: classes and closed forms" begin
        for n in 0:6
            E = lame_functions(chart, n)
            @test length(E) == 2n + 1
            @test all(e -> e.coefficients[1] == 1, E)
        end
        # degree 2, class K: x² + Λ - a₁², Λ the roots of Σ 1/(Λ - aᵢ²) = 0
        a² = a .^ 2
        s₁, s₂ = sum(a²), a²[1] * a²[2] + a²[2] * a²[3] + a²[3] * a²[1]
        Λ = sort([(s₁ + sqrt(s₁^2 - 3s₂)) / 3, (s₁ - sqrt(s₁^2 - 3s₂)) / 3])
        @test sort([E.coefficients[2] for E in lame_functions(chart, 2)[1:2]]) ≈ Λ .- a²[1] rtol = 1.0e-13
        # class N: p = 1 at degree 2 and 4 at degree 3 (Dassios, § 3.4)
        @test only(E.p for E in lame_functions(chart, 2) if E.a == E.b == 1) ≈ 1 rtol = 1.0e-13
        @test only(E.p for E in lame_functions(chart, 3) if E.a == E.b == 1) ≈ 4 rtol = 1.0e-13
        @test_throws DomainError lame_functions(chart, -1)
        @test_throws DomainError lame_value(first(lame_functions(chart, 1)), ellipsoidal_signed_coordinates(chart, [0.1, 0.2, 0.3]), 4)
    end

    @testsection "Harmonic inside and outside" begin
        nodes = TensND._gauss_legendre_01(30)
        interior(E, x) = (c = ellipsoidal_signed_coordinates(chart, x); prod(first(lame_value(E, c, i)) for i in 1:3))
        exterior(E, x) = (c = ellipsoidal_signed_coordinates(chart, x); first(lame_second_kind(chart, E, c.ρ, nodes)) * first(lame_value(E, c, 2)) * first(lame_value(E, c, 3)))
        # points in several octants
        for x in ([0.7, -0.4, 0.3], [-0.5, 0.6, -0.2]), n in 0:3, E in lame_functions(chart, n)
            @test abs(tr(ForwardDiff.hessian(z -> interior(E, z), x))) ≤ 1.0e-11
        end
        for y in ([1.9, 0.8, -1.2], [-1.4, -1.1, 0.9]), n in 0:3, E in lame_functions(chart, n)
            @test abs(tr(ForwardDiff.hessian(z -> exterior(E, z), y))) ≤ 1.0e-12
        end
        # degree 1: the three coordinates, x₁ = ρμν/(h₂h₃), and their decaying counterparts
        x = [0.7, -0.4, 0.3]
        K1, L1, M1 = lame_functions(chart, 1)
        @test interior(K1, x) ≈ h₂ * h₃ * x[1] rtol = 1.0e-12
        @test interior(L1, x) ≈ h₁ * h₃ * x[2] rtol = 1.0e-12
        @test interior(M1, x) ≈ h₁ * h₂ * x[3] rtol = 1.0e-12
        far = 300 .* [0.3, 0.5, -0.8]
        @test exterior(K1, far) ≈ h₂ * h₃ * far[1] / norm(far)^3 rtol = 1.0e-4
        # the derivative of the second kind against the derivative of its integral
        E = lame_functions(chart, 2)[1]
        @test ForwardDiff.derivative(ρ -> first(lame_second_kind(chart, E, ρ)), 1.7) ≈ last(lame_second_kind(chart, E, 1.7)) rtol = 1.0e-10
        # the default nodes, and the rule itself
        xs, ws = TensND._gauss_legendre_01(12)
        @test sum(ws) ≈ 1 && sum(w * x^11 for (x, w) in zip(xs, ws)) ≈ 1 / 12
    end

    @testsection "Normalization: Kushch (2020), Table 1" begin
        # γ = ∫ (E(μ)E(ν))² dΩ on the surface, dΩ = (μ²-ν²) dμ dν / [√(μ²-h₃²)√(h₂²-μ²)√(h₃²-ν²)√(h₂²-ν²)],
        # in μ² = h₃² + (h₂²-h₃²) sin²α, α ∈ [0, π], and ν = h₃ sin β, β ∈ [0, 2π),
        # where dΩ = (μ²-ν²)/(μ √(h₂²-ν²)) dα dβ and the roots take the signs of
        # cos α and cos β
        c₂ = _eh_chart(1.5, 1.0, 0.5)
        H₂, H₃ = c₂.h₂, c₂.h₃
        H₁ = sqrt(H₂^2 - H₃^2)
        α, wα = TensND._gauss_legendre_01(80)
        nβ = 160
        γ(E) = sum(
            begin
                A, B = π * α[i], 2π * (j - 1) / nβ
                μ, ν = sqrt(H₃^2 + H₁^2 * sin(A)^2), H₃ * sin(B)
                c = (; μ, ν, μ3 = H₁ * sin(A), μ2 = H₁ * cos(A), ν3 = H₃ * cos(B), ν2 = sqrt(H₂^2 - ν^2))
                S = first(lame_value(E, c, 2)) * first(lame_value(E, c, 3))
                π * wα[i] * (2π / nβ) * S^2 * (μ^2 - ν^2) / (μ * sqrt(H₂^2 - ν^2))
            end for i in eachindex(α), j in 1:nβ
        )
        g₁ = γ.(lame_functions(c₂, 1))
        @test g₁ ≈ (4π / 3) .* [(H₂ * H₃)^2, (H₁ * H₃)^2, (H₁ * H₂)^2] rtol = 1.0e-12
        for (n, ref) in _EH_KUSHCH_2020
            @test minimum(abs.(γ.(lame_functions(c₂, n)) .- ref)) ≤ 1.0e-6 * ref
        end
    end

    @testsection "Lamé functions in BigFloat" begin
        setprecision(BigFloat, 256) do
            H₂, H₃ = big(h₂), big(h₃)       # the chart of the tests above, exactly
            cb = EllipsoidalChart(H₂, H₃)
            @test eltype(lame_functions(cb, 3)) == LameFunction{BigFloat}
            # the Lamé equation, to the rounding of the type
            @test maximum(abs, _eh_lame_residuals(_eh_first_kind, (H₂, H₃), 8, big"1.7")) ≤ 1.0e-70
            @test maximum(abs, _eh_lame_residuals(_eh_second_kind, (H₂, H₃), 4, big"1.7")) ≤ 1.0e-60
            # the pairs LAPACK returns in `Float64` are the starts of these
            for n in 0:8, (Eb, Ef) in zip(lame_functions(cb, n), lame_functions(chart, n))
                @test (Eb.n, Eb.a, Eb.b) == (Ef.n, Ef.a, Ef.b)
                @test Eb.p ≈ Ef.p atol = 1.0e-10
                @test Eb.coefficients ≈ Ef.coefficients rtol = 1.0e-11
            end
            # twice the precision changes nothing above the rounding
            E512, F512 = setprecision(BigFloat, 512) do
                c512 = EllipsoidalChart(big(h₂), big(h₃))
                lame_functions(c512, 6), [lame_second_kind(c512, E, 2 * big(h₂)) for E in lame_functions(c512, 3)]
            end
            for (E, E′) in zip(lame_functions(cb, 6), E512)
                @test abs(E.p - E′.p) ≤ 1.0e-70 * abs(E′.p)
                @test all(abs.(E.coefficients .- E′.coefficients) .≤ 1.0e-70 .* abs.(E′.coefficients))
            end
            for (E, (F′, dF′)) in zip(lame_functions(cb, 3), F512)
                F, dF = lame_second_kind(cb, E, 2 * H₂)
                @test abs(F - F′) ≤ 1.0e-60 * abs(F′) && abs(dF - dF′) ≤ 1.0e-60 * abs(dF′)
            end
            # the quadrature rule in the type: exact on the polynomials of degree 2n - 1
            xs, ws = TensND._gauss_legendre_01(BigFloat, 20)
            @test eltype(xs) == eltype(ws) == BigFloat
            @test abs(sum(ws) - 1) ≤ 1.0e-70 && abs(sum(w * x^39 for (x, w) in zip(xs, ws)) - big(1) / 40) ≤ 1.0e-70
            x₆₄, w₆₄ = TensND._gauss_legendre_01(20)
            @test x₆₄ ≈ xs rtol = 1.0e-14
            @test w₆₄ ≈ ws rtol = 1.0e-12
        end
    end

    @testsection "Derivatives with respect to the semi-focal distances" begin
        h = [h₂, h₃]
        chart_of(z) = EllipsoidalChart(z[1], z[2])
        # the values under dual numbers are those of the plain chart, to the bit
        Ed = lame_functions(EllipsoidalChart(ForwardDiff.Dual(h₂, 1.0, 0.0), ForwardDiff.Dual(h₃, 0.0, 1.0)), 5)
        for (D, E) in zip(Ed, lame_functions(chart, 5))
            @test ForwardDiff.value(D.p) === E.p && ForwardDiff.value.(D.coefficients) == E.coefficients
            @test D.coefficients[1] == 1 && iszero(ForwardDiff.partials(D.coefficients[1]))
        end
        # the Lamé equation holds with its first and second derivatives
        for (kind, nmax, tol) in ((_eh_first_kind, 5, 1.0e-11), (_eh_second_kind, 3, 1.0e-10))
            r(z) = _eh_lame_residuals(kind, z, nmax, 1.7)
            ∂r(z) = ForwardDiff.jacobian(r, z)
            @test maximum(abs, r(h)) ≤ tol
            @test maximum(abs, ∂r(h)) ≤ 10 * tol
            @test maximum(abs, ForwardDiff.jacobian(vec ∘ ∂r, h)) ≤ 100 * tol
        end
        # separation constant, coefficients, values of both kinds: against centered differences in BigFloat
        setprecision(BigFloat, 256) do
            for n in (2, 4, 5), j in (1, n + 1, 2n + 1)
                E_of(z) = lame_functions(chart_of(z), n)[j]
                pair(z) = vcat(E_of(z).p, E_of(z).coefficients)
                first_kind(z) = collect(_eh_first_kind(z[1], z[2], E_of(z))(1.7))
                second_kind(z) = collect(lame_second_kind(chart_of(z), E_of(z), 1.7))
                for f in (pair, first_kind, second_kind)
                    J = ForwardDiff.jacobian(f, h)
                    # (the class N of the degree 2 has p = 1 and no other coefficient: zero derivatives)
                    @test J[:, 1] ≈ _eh_centered(t -> f([t, big(h₃)]), h₂) rtol = 1.0e-9 atol = 1.0e-12
                    @test J[:, 2] ≈ _eh_centered(t -> f([big(h₂), t]), h₃) rtol = 1.0e-9 atol = 1.0e-12
                end
                # second derivatives: one tag or two, and a difference of the gradient taken in BigFloat
                p(z) = E_of(z).p
                H = ForwardDiff.hessian(p, h)
                @test H ≈ transpose(H) rtol = 1.0e-10 atol = 1.0e-12
                @test H ≈ ForwardDiff.jacobian(z -> ForwardDiff.gradient(p, z), h) rtol = 1.0e-12 atol = 1.0e-12
                @test H[:, 1] ≈ _eh_centered(t -> ForwardDiff.gradient(p, [t, big(h₃)]), h₂) rtol = 1.0e-8 atol = 1.0e-12
            end
            # duals on BigFloat: the derivative to the precision of the type
            dp = ForwardDiff.derivative(t -> lame_functions(EllipsoidalChart(t, big(h₃)), 4)[3].p, big(h₂))
            δ = big"1e-20"                  # truncation 1e-40, rounding 1e-57
            p₊, p₋ = (lame_functions(EllipsoidalChart(big(h₂) + s * δ, big(h₃)), 4)[3].p for s in (1, -1))
            @test dp isa BigFloat && abs(dp - (p₊ - p₋) / (2δ)) ≤ 1.0e-36 * abs(dp)
        end
    end

    @testsection "Inference and refusals" begin
        d₂, d₃ = ForwardDiff.Dual(h₂, 1.0), ForwardDiff.Dual(h₃, 0.0)
        cd = EllipsoidalChart(d₂, d₃)
        E, Ed = @inferred(lame_functions(chart, 4))[2], @inferred(lame_functions(cd, 4))[2]
        @test Ed isa LameFunction{typeof(d₂)}
        @test @inferred(lame_value(E, 1.7, 1.2, 1.1, 1, 1)) isa NTuple{2, Float64}
        @test @inferred(lame_value(Ed, 1.7, 1.2, 1.1, 1, 1)) isa NTuple{2, typeof(d₂)}
        @test @inferred(lame_value(E, ForwardDiff.Dual(1.7, 1.0), 1.2, 1.1, 1, 1)) isa NTuple{2, typeof(d₂)}
        @test @inferred(lame_second_kind(chart, E, 1.7)) isa NTuple{2, Float64}
        @test @inferred(lame_second_kind(cd, Ed, 1.7)) isa NTuple{2, typeof(d₂)}
        @test @inferred(lame_second_kind(chart, E, ForwardDiff.Dual(1.7, 1.0))) isa NTuple{2, typeof(d₂)}
        @test @inferred(ellipsoidal_signed_coordinates(cd, [0.7, -0.4, 0.3])).ρ isa typeof(d₂)
        # integers are floated, the single precision of LAPACK is kept
        @test eltype(lame_functions(EllipsoidalChart(2, 1), 2)) == LameFunction{Float64}
        @test lame_functions(EllipsoidalChart(1.2f0, 0.8f0), 2)[1].p ≈ lame_functions(EllipsoidalChart(1.2, 0.8), 2)[1].p rtol = 1.0e-5
        # the interior harmonic of degree 1, h₂ h₃ x₁, differentiated through the chart
        x = [0.7, -0.4, 0.3]
        K1(z) = (c = EllipsoidalChart(z[1], z[2]); s = ellipsoidal_signed_coordinates(c, x); prod(first(lame_value(lame_functions(c, 1)[1], s, i)) for i in 1:3))
        @test ForwardDiff.gradient(K1, [h₂, h₃]) ≈ x[1] .* [h₃, h₂] rtol = 1.0e-12
        # a symbolic chart has no sorted eigenvalues; a symbolic ρ takes the rule in Float64
        Symbolics.@variables η ϱ
        @test_throws ArgumentError lame_functions(EllipsoidalChart(η, η / 2), 2)
        Fϱ = first(lame_second_kind(chart, E, ϱ))
        @test Symbolics.value(Symbolics.substitute(Fϱ, Dict(ϱ => 1.7); fold = Val(true))) ≈ first(lame_second_kind(chart, E, 1.7)) rtol = 1.0e-13
        # an iteration that does not converge quadratically and separation
        # constants that merged are refused
        @test_throws ErrorException TensND._newton_to_rounding(x -> one(x), big"1.0", 1)
        @test_throws ErrorException TensND._lame_separated([big"1.0", big"1.0" + big"1e-50"])
        @test isnothing(TensND._lame_separated([1.0, 2.0]))
    end
end
