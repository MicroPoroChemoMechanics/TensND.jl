# =============================================================================
#  test_book_remarks_small.jl — the norm of a tensor of any order, `order`,
#  the principal invariants of a second-order tensor, and the semi-axes of the
#  confocal quadrics of the spheroidal and ellipsoidal charts.
#
#  References independent of the code under test: explicit sums over the
#  indices with the metric of the basis, the determinant and trace of the
#  matrix of components, the Cayley-Hamilton identity, the equation of the
#  quadric through points of the charts, and analytic derivatives.
# =============================================================================

const BRS_SEED = 20261209

# Full self-contraction by its definition: each index stored covariantly is
# raised with the contravariant metric, each one stored contravariantly is
# lowered with the covariant one. `hermitian` conjugates the first factor.
function brs_selfcontract(a, var, ℬ; hermitian = false)
    M = [v == :cov ? Matrix(metric(ℬ, :cont)) : Matrix(metric(ℬ, :cov)) for v in var]
    s = zero(real(eltype(a)))
    for I in CartesianIndices(a), J in CartesianIndices(a)
        w = prod(M[k][I[k], J[k]] for k in eachindex(var))
        s += real((hermitian ? conj(a[I]) : a[I]) * a[J] * w)
    end
    return s
end

# `@inferred` wrapped in top-level functions, as the other files do.
brs_inferred_norm(t) = @inferred norm(t)
brs_inferred_sqnorm(t) = @inferred sqnorm(t)
brs_inferred_order(t) = @inferred order(t)
brs_inferred_invariants(t) = @inferred invariants(t)
brs_inferred_semiaxes(chart, ξ) = @inferred semiaxes(chart, ξ)

# The three polynomial identities of Cayley-Hamilton, in the plane and in space.
# `A^d − I₁ A^(d−1) + I₂ A^(d−2) − … + (−1)^d I_d 𝟏`, zero by Cayley-Hamilton.
brs_cayley_hamilton(A, inv...) =
    A^length(inv) + sum((-1)^k * inv[k] * A^(length(inv) - k) for k in eachindex(inv))

@testsection "Book remarks: norm, order, invariants, semi-axes" begin
    rng = Xoshiro(BRS_SEED)

    @testsection "norm and sqnorm at any order" begin
        for d in (2, 3, 4)
            a3 = randn(rng, d, d, d)
            ℬ = random_basis(rng, Val(d))
            # Canonical and rotated bases: the sum of the squares of the components.
            for t in (Tens(a3), Tens(a3, ℬ))
                @test sqnorm(t) ≈ sum(abs2, a3)
                @test norm(t) ≈ sqrt(sum(abs2, a3))
                @test norm(t)^2 ≈ sqnorm(t)
            end
            @test brs_inferred_norm(Tens(a3)) ≈ sqrt(sum(abs2, a3))
            @test brs_inferred_sqnorm(Tens(a3, ℬ)) ≈ sum(abs2, a3)
            # A basis that is not orthonormal, every variance: the metric contracts.
            𝒢 = Basis(randn(rng, d, d) + d * I)
            for var in ((:cov, :cov, :cov), (:cont, :cont, :cont), (:cov, :cont, :cov), (:cont, :cov, :cont))
                t = Tens(a3, 𝒢, var)
                @test sqnorm(t) ≈ brs_selfcontract(a3, var, 𝒢)
                @test norm(t) ≈ sqrt(brs_selfcontract(a3, var, 𝒢))
            end
            # Complex components: Hermitian, real and non-negative.
            z3 = a3 + im * randn(rng, d, d, d)
            @test sqnorm(Tens(z3)) ≈ sum(abs2, z3)
            @test sqnorm(Tens(z3, 𝒢, (:cov, :cont, :cov))) ≈ brs_selfcontract(z3, (:cov, :cont, :cov), 𝒢; hermitian = true)
            @test norm(Tens(z3, ℬ)) ≈ sqrt(sum(abs2, z3))
            # Orders 1, 2 and 4 keep their contractions: the same scalar.
            a1, a2, a4 = randn(rng, d), randn(rng, d, d), randn(rng, d, d, d, d)
            @test norm(Tens(a1, ℬ)) ≈ norm(a1)
            @test norm(Tens(a2, ℬ)) ≈ norm(a2)
            @test norm(Tens(a4, ℬ)) ≈ norm(a4)
        end

        # ForwardDiff: d/dx ‖x A‖² = 2 x ‖A‖², d/dx ‖x A‖ = ‖A‖, second derivative 2‖A‖².
        A = randn(rng, 3, 3, 3)
        @test ForwardDiff.derivative(x -> sqnorm(Tens(x .* A)), 0.7) ≈ 2 * 0.7 * sum(abs2, A)
        @test ForwardDiff.derivative(x -> norm(Tens(x .* A)), 0.7) ≈ sqrt(sum(abs2, A))
        @test ForwardDiff.derivative(y -> ForwardDiff.derivative(x -> sqnorm(Tens(x .* y .* A)), 1.0), 1.0) ≈ 4 * sum(abs2, A)

        # Symbols: exact, with no absolute value.
        s = [symbols("s$i$j$k", real = true) for i in 1:2, j in 1:2, k in 1:2]
        @test simplify(sqnorm(Tens(s)) - sum(x -> x^2, s)) == 0
        @test simplify(norm(Tens(s))^2 - sum(x -> x^2, s)) == 0
    end

    @testsection "order of a tensor" begin
        for d in (2, 3, 4)
            ℬ = random_basis(rng, Val(d))
            for o in (1, 2, 3, 4)
                t = Tens(randn(rng, ntuple(_ -> d, o)...), ℬ)
                @test order(t) == o == ndims(t)
                @test order(typeof(t)) == o
                @test brs_inferred_order(t) == o
            end
        end
        # Structured types.
        @test order(TensISO{3}(1.0, 2.0)) == 4
        @test order(typeof(TensISO{3}(1.0, 2.0))) == 4
        @test order(tens_Id2(Val(2), Val(Float64))) == 2
    end

    @testsection "invariants of a second-order tensor" begin
        for d in (2, 3)
            a = randn(rng, d, d)
            ℬ = random_basis(rng, Val(d))
            𝒢 = Basis(randn(rng, d, d) + d * I)
            # Written in the canonical basis and in a rotated one.
            for t in (Tens(a), Tens(a, ℬ))
                inv = invariants(t)
                C = canonical_components(t)
                @test length(inv) == d
                @test inv[1] ≈ tr(C)
                @test inv[end] ≈ det(C)
                d == 3 && @test inv[2] ≈ (tr(C)^2 - tr(Matrix(C) * Matrix(C))) / 2
                # Cayley-Hamilton: the matrix annihilates its characteristic polynomial.
                @test norm(brs_cayley_hamilton(Matrix(C), inv...)) < 1.0e-10
                # The characteristic polynomial has the eigenvalues of C as roots.
                for λ in eigvals(Matrix(C))
                    @test abs(λ^d - inv[1] * λ^(d - 1) + (d == 3 ? inv[2] * λ - inv[3] : inv[2])) < 1.0e-9
                end
            end
            @test all(invariants(Tens(a, ℬ)) .≈ invariants(Tens(a)))
            @test all(brs_inferred_invariants(Tens(a)) .≈ invariants(Tens(a)))
            # Mixed components of a basis that is not orthonormal: tr and det of the
            # matrix of the linear map, whatever the placement of the indices.
            for var in ((:cov, :cont), (:cont, :cov))
                inv = invariants(Tens(a, 𝒢, var))
                @test inv[1] ≈ tr(a)
                @test inv[end] ≈ det(a)
                d == 3 && @test inv[2] ≈ (tr(a)^2 - tr(a * a)) / 2
            end
            # Purely covariant or contravariant components: the invariants of the
            # canonical matrix, written with the metric.
            for var in ((:cov, :cov), (:cont, :cont))
                M = var[1] == :cov ? Matrix(metric(𝒢, :cont)) : Matrix(metric(𝒢, :cov))
                inv = invariants(Tens(a, 𝒢, var))
                @test inv[1] ≈ tr(M * a)
                @test inv[end] ≈ det(M * a)
            end
        end

        # Exact values.
        # Beyond dimension 3: the elementary symmetric functions of the
        # eigenvalues of a symmetric matrix, and Cayley-Hamilton on any matrix.
        for d in (4, 5)
            a = randn(rng, d, d)
            inv = brs_inferred_invariants(Tens(a))
            @test length(inv) == d
            @test inv[1] ≈ tr(a) && inv[end] ≈ det(a)
            @test norm(brs_cayley_hamilton(a, inv...)) < 1.0e-9 * norm(a)^d
            λ = eigvals(Symmetric(a + a'))
            sym = invariants(Tens(a + a'))
            @test sym[2] ≈ sum(λ[i] * λ[j] for i in 1:d for j in (i + 1):d)
            @test sym[3] ≈ sum(λ[i] * λ[j] * λ[k] for i in 1:d for j in (i + 1):d for k in (j + 1):d)
        end
        # The recurrence gives the closed forms of dimensions 2 and 3.
        for d in (2, 3)
            a = randn(rng, d, d)
            @test all(TensND._invariants_recurrence(a, Val(d)) .≈ invariants(Tens(a)))
        end
        # Exact on integers and on symbols: it divides by integers only.
        @test invariants(Tens(Matrix(2I, 4, 4))) == (8, 24, 32, 16)
        x = symbols("x", real = true)
        @test all(iszero ∘ simplify, invariants(Tens(Matrix(x * I, 4, 4))) .- (4x, 6x^2, 4x^3, x^4))
        @test invariants(Tens([1.0 2.0; 3.0 4.0])) == (5.0, -2.0)
        @test invariants(Tens([2 1 0; 1 2 1; 0 1 2])) == (6, 10, 4)
        @test invariants(Tens(Matrix(2.5I, 3, 3))) == (7.5, 3 * 2.5^2, 2.5^3)

        # ForwardDiff: I₁, I₂, I₃ of x A are x I₁, x² I₂, x³ I₃.
        A = randn(rng, 3, 3)
        I₁, I₂, I₃ = invariants(Tens(A))
        @test ForwardDiff.derivative(x -> collect(invariants(Tens(x .* A))), 0.7) ≈ [I₁, 2 * 0.7 * I₂, 3 * 0.7^2 * I₃]
        B = randn(rng, 2, 2)
        J₁, J₂ = invariants(Tens(B))
        @test ForwardDiff.derivative(x -> collect(invariants(Tens(x .* B))), 0.7) ≈ [J₁, 2 * 0.7 * J₂]

        # Symbols: the closed forms, and Cayley-Hamilton exactly.
        s = [symbols("a$i$j", real = true) for i in 1:3, j in 1:3]
        i₁, i₂, i₃ = invariants(Tens(s))
        @test simplify(i₁ - (s[1, 1] + s[2, 2] + s[3, 3])) == 0
        @test simplify(i₂ - (s[1, 1] * s[2, 2] + s[2, 2] * s[3, 3] + s[1, 1] * s[3, 3] - s[1, 2] * s[2, 1] - s[2, 3] * s[3, 2] - s[1, 3] * s[3, 1])) == 0
        @test simplify(
            i₃ - (
                s[1, 1] * (s[2, 2] * s[3, 3] - s[2, 3] * s[3, 2]) - s[1, 2] * (s[2, 1] * s[3, 3] - s[2, 3] * s[3, 1]) +
                    s[1, 3] * (s[2, 1] * s[3, 2] - s[2, 2] * s[3, 1])
            )
        ) == 0
        @test all(x -> expand(x) == 0, brs_cayley_hamilton(Matrix(s), i₁, i₂, i₃))
        p = [symbols("b$i$j", real = true) for i in 1:2, j in 1:2]
        j₁, j₂ = invariants(Tens(p))
        @test simplify(j₁ - (p[1, 1] + p[2, 2])) == 0
        @test simplify(j₂ - (p[1, 1] * p[2, 2] - p[1, 2] * p[2, 1])) == 0
        @test all(x -> expand(x) == 0, brs_cayley_hamilton(Matrix(p), j₁, j₂))
    end

    @testsection "semi-axes of the confocal quadrics" begin
        # Every point of the coordinate surface lies on the quadric of these semi-axes.
        on_quadric(x, a) = sum(abs2, x ./ a)
        c = 1.3
        for q in (1.2, 2.0, 3.5)
            prolate = ProlateSpheroidalChart(c)
            a = brs_inferred_semiaxes(prolate, q)
            @test a[1] == a[2]
            @test a[3] ≈ c * q
            @test a[1] ≈ c * sqrt(q^2 - 1)
            for (ϕ, p) in ((0.3, 0.4), (-2.0, -0.9), (1.1, 0.0), (2.7, 0.75))
                @test on_quadric(coords_to_cartesian(prolate, (ϕ, p, q)), a) ≈ 1
            end
        end
        for τ in (0.2, 1.0, 2.5)
            oblate = OblateSpheroidalChart(c)
            a = brs_inferred_semiaxes(oblate, τ)
            @test a[1] == a[2]
            @test a[3] ≈ c * τ
            @test a[1] ≈ c * sqrt(τ^2 + 1)
            for (ϕ, p) in ((0.3, 0.4), (-2.0, -0.9), (1.1, 0.0), (2.7, 0.75))
                @test on_quadric(coords_to_cartesian(oblate, (ϕ, p, τ)), a) ≈ 1
            end
        end
        # The ellipsoid ρ = a₁ of the chart built from semi-axes has these semi-axes.
        ell = EllipsoidalChart(3.0, 2.0, 1.0)
        @test all(brs_inferred_semiaxes(ell, 3.0) .≈ (3.0, 2.0, 1.0))
        for ρ in (3.0, 3.6, 4.2)
            a = semiaxes(ell, ρ)
            @test a[1] == ρ
            for (μ, ν) in ((ell.h₂ - 0.1, 0.4), (ell.h₃ + 0.1, -0.7), ((ell.h₂ + ell.h₃) / 2, 0.0))
                @test on_quadric(coords_to_cartesian(ell, (ρ, μ, ν)), a) ≈ 1
            end
        end
        # Integers in the radial coordinate.
        @test semiaxes(ProlateSpheroidalChart(2.0), 2) == (2.0 * sqrt(3.0), 2.0 * sqrt(3.0), 4.0)

        # Symbols.
        cs, qs = symbols("c q", positive = true)
        sa = semiaxes(ProlateSpheroidalChart(cs), qs)
        @test sa[3] == cs * qs
        @test simplify(sa[1]^2 - cs^2 * (qs^2 - 1)) == 0
        so = semiaxes(OblateSpheroidalChart(cs), qs)
        @test simplify(so[1]^2 - cs^2 * (qs^2 + 1)) == 0
    end

    @testsection "spheroidal chart from the semi-axes" begin
        for (a, b) in ((1.0, 2.0), (2.0, 1.0), (0.4, 3.0), (5.0, 0.7))
            chart, ξ = spheroidal_chart(a, b)
            @test chart isa (b > a ? ProlateSpheroidalChart : OblateSpheroidalChart)
            @test chart.c ≈ sqrt(abs(b^2 - a^2))
            @test all(semiaxes(chart, ξ) .≈ (a, a, b))
            # The spheroid passes through the pole x₃ = b and the equator of radius a.
            @test coords_to_cartesian(chart, (0.0, 1.0, ξ))[3] ≈ b
            @test hypot(coords_to_cartesian(chart, (0.0, 0.0, ξ))[1:2]...) ≈ a
        end
        # Integers are promoted; the pair `(a, b)` of mixed types too.
        chart, ξ = spheroidal_chart(1, 2)
        @test chart.c ≈ sqrt(3) && ξ ≈ 2 / sqrt(3)
        chart, ξ = spheroidal_chart(1, 2.0)
        @test chart isa ProlateSpheroidalChart{Float64}

        # A sphere has no focal distance; non-positive axes are refused.
        err = try
            spheroidal_chart(1.5, 1.5)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("1.5", err.msg) && occursin("sphere", err.msg)
        @test_throws ArgumentError spheroidal_chart(2, 2)
        @test_throws DomainError spheroidal_chart(-1.0, 2.0)
        @test_throws DomainError spheroidal_chart(1.0, 0.0)

        # ForwardDiff against the derivatives of c = √(b²-a²), ξ = b / c (prolate)
        # and c = √(a²-b²), ξ = b / c (oblate).
        a, b = 1.0, 2.0
        c = sqrt(b^2 - a^2)
        @test ForwardDiff.derivative(x -> spheroidal_chart(a, x)[1].c, b) ≈ b / c
        @test ForwardDiff.derivative(x -> spheroidal_chart(a, x)[2], b) ≈ -a^2 / c^3
        a, b = 2.0, 1.0
        c = sqrt(a^2 - b^2)
        @test ForwardDiff.derivative(x -> spheroidal_chart(a, x)[1].c, b) ≈ -b / c
        @test ForwardDiff.derivative(x -> spheroidal_chart(a, x)[2], b) ≈ a^2 / c^3
        # The semi-axes follow the derivatives: they are a, a, b whatever b is.
        @test ForwardDiff.derivative(x -> collect(semiaxes(spheroidal_chart(1.0, x)...)), 2.0) ≈ [0.0, 0.0, 1.0]
    end
end
