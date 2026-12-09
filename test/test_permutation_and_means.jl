# =============================================================================
#  test_permutation_and_means.jl — permutation of the indices of a tensor and
#  means of a function of the direction over the circle and the sphere.
#
#  References: `permutedims` of the canonical components for the permutations;
#  the isotropic moments of the direction, `⟨ξ⊗ξ⟩ = 𝟏/d` and
#  `⟨ξ⊗ξ⊗ξ⊗ξ⟩ = (𝟏⊗𝟏 + 2𝕀)/(d(d+2))`, the exact average `isotropify`, and a
#  closed-form integral for the means.
# =============================================================================

const PAM_SEED = 20261209

pam_inferred_sphere(f) = @inferred sphere_mean(f)
pam_inferred_circle(f) = @inferred circle_mean(f)

@testsection "Permutation of the indices" begin
    rng = Xoshiro(PAM_SEED)
    perms4 = ((1, 2, 3, 4), (2, 1, 3, 4), (1, 2, 4, 3), (2, 1, 4, 3), (3, 4, 1, 2), (4, 3, 2, 1), (1, 3, 2, 4), (4, 1, 2, 3))
    @testsection "full tensors" begin
        for d in (2, 3, 4)
            ℬ = random_basis(rng, Val(d))
            for (order, perms) in ((2, ((1, 2), (2, 1))), (3, ((1, 2, 3), (3, 1, 2), (2, 1, 3))), (4, perms4))
                a = randn(rng, ntuple(_ -> d, order)...)
                t = Tens(a, ℬ)
                for p in perms
                    @test canonical_components(permutedims(t, p)) ≈ permutedims(canonical_components(t), p)
                    @test components(permutedims(t, p)) ≈ permutedims(a, p)
                    @test permutedims(permutedims(t, p), invperm(p)) ≈ t
                end
            end
            # Variances follow their indices in a basis that is not orthonormal.
            𝒢 = Basis(randn(rng, d, d) + d * I)
            var = (:cov, :cont, :cont, :cov)
            t = Tens(randn(rng, d, d, d, d), 𝒢, var)
            for p in perms4
                q = permutedims(t, p)
                @test variance(q) == ntuple(k -> var[p[k]], 4)
                @test canonical_components(q) ≈ permutedims(canonical_components(t), p)
            end
            @test permutedims(t, (3, 4, 1, 2)) == transpose(t)
            @test permutedims(t, (2, 1, 4, 3)) == minortranspose(t)
            @test permutedims(t, [3, 4, 1, 2]) == transpose(t)
        end
        t = Tens(randn(rng, 3, 3, 3, 3), random_basis(rng, Val(3)))
        @test permutedims(t, (3, 4, 1, 2)) == transpose(t)
        @test_throws ArgumentError permutedims(t, (1, 2, 3))
        @test_throws ArgumentError permutedims(t, (1, 1, 3, 4))
    end
    @testsection "structured tensors" begin
        n = random_basis(rng, Val(3))
        n₂ = random_basis(rng, Val(2))
        classes4 = (
            TensISO{3}(3.0, 2.0),
            TensCubic(1.0 + rand(rng), 2.0 + rand(rng), 3.0 + rand(rng), n),
            TensTI{4}((1 .+ rand(rng, 5))..., n[:, 3]),
            TensTI{4}((1 .+ rand(rng, 6))..., n[:, 3]),
            TensTI{4}((1 .+ rand(rng, 8))..., n[:, 3]),
            TensOrtho((1 .+ rand(rng, 9))..., n),
            TensOrtho((1 .+ rand(rng, 12))..., n),
            TensOrtho((1 .+ rand(rng, 5))..., n₂),
            TensIdentity{4, 3}(2.0),
            TensIdentity{4, 3}(2.0, Val(:full)),
            TensZero{4, 3, Float64}(),
        )
        for A in classes4, p in perms4
            @test canonical_components(permutedims(A, p)) ≈ permutedims(canonical_components(A), p)
        end
        C = TensTI{4}((1 .+ rand(rng, 6))..., n[:, 3])
        @test permutedims(C, (2, 1, 4, 3)) === C
        @test permutedims(C, (4, 3, 1, 2)) == transpose(C)
        @test permutedims(C, (4, 3, 1, 2)) isa TensTI
        @test !(permutedims(C, (1, 3, 2, 4)) isa TensTI)
        𝕀ᶠ = TensIdentity{4, 3}(1.0, Val(:full))
        @test permutedims(𝕀ᶠ, (4, 3, 2, 1)) === 𝕀ᶠ
        @test !(permutedims(𝕀ᶠ, (2, 1, 3, 4)) isa TensIdentity)
        classes2 = (
            TensISO{3}(2.0), TensTI{2}(1.0, 2.0, n[:, 3]), TensTI{2}(1.0, 2.0, 0.5, n[:, 3]),
            TensOrtho{2}(1.0, 2.0, 3.0, n), TensIdentity{2, 3}(2.0), TensZero{2, 3, Float64}(),
        )
        for A in classes2, p in ((1, 2), (2, 1))
            @test canonical_components(permutedims(A, p)) ≈ permutedims(canonical_components(A), p)
        end
        @test_throws ArgumentError permutedims(C, (1, 2, 3, 5))
        @test_throws ArgumentError permutedims(𝕀ᶠ, (1, 2))
        @test_throws ArgumentError permutedims(TensISO{3}(2.0), (1, 1))
    end
    @testsection "duals and symbols" begin
        A = randn(rng, 3, 3, 3, 3)
        d = ForwardDiff.derivative(x -> components(permutedims(Tens(x .* A), (1, 3, 2, 4))), 0.7)
        @test d == permutedims(A, (1, 3, 2, 4))
        s = [symbols("p$i$j$k", real = true) for i in 1:2, j in 1:2, k in 1:2]
        @test components(permutedims(Tens(s), (3, 1, 2))) == permutedims(s, (3, 1, 2))
    end
end

@testsection "Means over the directions" begin
    rng = Xoshiro(PAM_SEED + 1)
    @testsection "Gauss-Legendre rule" begin
        for T in (Float64, BigFloat), n in (1, 2, 5, 16)
            x, w = TensND._gauss_legendre(T, n)
            @test eltype(x) == T && eltype(w) == T
            @test sum(w) ≈ 2
            # Exact on the monomials of degree up to 2n - 1.
            for k in 0:(2n - 1)
                @test isapprox(sum(w .* x .^ k), iseven(k) ? T(2) / (k + 1) : zero(T); atol = 64 * eps(T))
            end
        end
        @test_throws ArgumentError TensND._gauss_legendre(Float64, 0)
    end
    @testsection "sphere" begin
        𝟏, 𝕀 = tens_Id2(Val(3), Val(Float64)), tens_Id4(Val(3), Val(Float64))
        @test sphere_mean(ξ -> 1.0) ≈ 1
        @test sphere_mean(ξ -> ξ ⊗ ξ) ≈ 𝟏 / 3
        m4 = sphere_mean(ξ -> ξ ⊗ ξ ⊗ ξ ⊗ ξ)
        @test canonical_components(m4) ≈ canonical_components((𝟏 ⊗ 𝟏 + 2 * 𝕀) / 15)
        # An odd function has a zero mean; the half-sphere rule is for even ones
        # and is the full rule of twice the azimuths.
        @test norm(sphere_mean(ξ -> ξ)) < 1.0e-15
        f = ξ -> exp(ξ ⋅ (TensOrtho{2}(1.0, 2.0, 3.0, CanonicalBasis{3, Float64}()) ⋅ ξ))
        @test sphere_mean(f; even = true) ≈ sphere_mean(f) rtol = 1.0e-14
        @test sphere_mean(f; nodes = 12, azimuth = 9, even = true) ≈ sphere_mean(f; nodes = 12, azimuth = 18) rtol = 1.0e-14
        # ⟨(a⋅ξ)⁻²⟩-type closed form: ⟨1/(1 + κ ξ₃²)⟩ = atan(√κ)/√κ.
        κ = 3.0
        g = ξ -> 1 / (1 + κ * components(ξ)[3]^2)
        @test sphere_mean(g; nodes = 40) ≈ atan(sqrt(κ)) / sqrt(κ) rtol = 1.0e-13
        @test sphere_mean(g; nodes = 80, T = BigFloat) ≈ atan(sqrt(big(κ))) / sqrt(big(κ)) rtol = 1.0e-25
        # The mean of the rotated copies of a tensor is its isotropic average.
        n = TensTI{4}((1 .+ rand(rng, 5))..., [0.0, 0.0, 1.0])
        axisym = ξ -> TensTI{4}(coefficients(n)..., components(ξ))
        @test canonical_components(sphere_mean(axisym)) ≈ canonical_components(isotropify(n)) rtol = 1.0e-12
        # Inferred on numbers; a sum of tensors keeps the small union of the
        # two storages (symmetric or not) of the tensor arithmetic.
        @test pam_inferred_sphere(ξ -> components(ξ)[3]^2) ≈ 1 / 3
        @test_throws ArgumentError sphere_mean(ξ -> 1.0; azimuth = 0)
        @test_throws ArgumentError sphere_mean(ξ -> 1.0; nodes = 0)
    end
    @testsection "circle" begin
        𝟏 = tens_Id2(Val(2), Val(Float64))
        @test circle_mean(ξ -> 1.0) ≈ 1
        @test circle_mean(ξ -> ξ ⊗ ξ) ≈ 𝟏 / 2
        m4 = circle_mean(ξ -> ξ ⊗ ξ ⊗ ξ ⊗ ξ)
        δ(i, j) = i == j ? 1 : 0
        ref = [(δ(i, j) * δ(k, l) + δ(i, k) * δ(j, l) + δ(i, l) * δ(j, k)) / 8 for i in 1:2, j in 1:2, k in 1:2, l in 1:2]
        @test canonical_components(m4) ≈ ref
        @test norm(circle_mean(ξ -> ξ)) < 1.0e-15
        # ⟨1/(1 + κ ξ₂²)⟩ = 1/√(1 + κ), an even function: geometric convergence.
        κ = 3.0
        g = ξ -> 1 / (1 + κ * components(ξ)[2]^2)
        @test circle_mean(g; nodes = 64) ≈ 1 / sqrt(1 + κ) rtol = 1.0e-14
        @test circle_mean(g; nodes = 32, even = true) ≈ circle_mean(g; nodes = 64) rtol = 1.0e-14
        @test circle_mean(g; nodes = 200, T = BigFloat) ≈ 1 / sqrt(1 + big(κ)) rtol = 1.0e-40
        @test pam_inferred_circle(ξ -> components(ξ)[1]^2) ≈ 1 / 2
        @test_throws ArgumentError circle_mean(ξ -> 1.0; nodes = 0)
    end
    @testsection "duals and symbols in the integrand" begin
        # d/dκ ⟨1/(1 + κ ξ₃²)⟩ against the derivative of the closed form.
        h(κ) = sphere_mean(ξ -> 1 / (1 + κ * components(ξ)[3]^2); nodes = 40)
        dref(κ) = (1 / (1 + κ) - atan(sqrt(κ)) / sqrt(κ)) / (2κ)
        @test ForwardDiff.derivative(h, 3.0) ≈ dref(3.0) rtol = 1.0e-12
        hc(κ) = circle_mean(ξ -> 1 / (1 + κ * components(ξ)[2]^2); nodes = 64)
        @test ForwardDiff.derivative(hc, 3.0) ≈ -1 / (2 * (1 + 3.0)^(3 / 2)) rtol = 1.0e-12
        a = symbols("a", real = true)
        # The nodes are floating-point numbers: the symbol goes through, its factor is 1/3 to rounding.
        @test Float64(simplify(sphere_mean(ξ -> a * components(ξ)[3]^2) / a)) ≈ 1 / 3 rtol = 1.0e-14
        @test Float64(simplify(circle_mean(ξ -> a * components(ξ)[1]^2) / a)) ≈ 1 / 2 rtol = 1.0e-14
    end
end
