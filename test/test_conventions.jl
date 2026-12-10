# Conventions asserted by the documentation.
#
# Every test here corresponds to a statement made on a Theory page. Their job is
# not to find bugs in new code but to make it impossible for the code to drift
# away from what the documentation says without something going red. See
# `docs/src/developer/testing_conventions.md`.

@testsection "Documented conventions" begin

    arr(x) = components(x)
    n = (0.0, 0.0, 1.0)
    W = walpole_basis(n)
    Ws = walpole_basis_sym(n)
    𝕀, 𝕁, 𝕂 = iso_projectors(Val(3), Val(Float64))
    s2 = sqrt(2)

    # ── The Walpole basis ────────────────────────────────────────────────────
    # docs/src/theory/walpole.md

    @testset "Walpole: decomposition of 𝕀, 𝕁, 𝕂" begin
        @test arr(𝕀) ≈ arr(W[1]) + arr(W[2]) + arr(W[5]) + arr(W[6])
        @test arr(𝕁) ≈ (arr(W[1]) + 2arr(W[2]) + s2 * arr(W[3]) + s2 * arr(W[4])) / 3
        @test arr(𝕂) ≈ (2arr(W[1]) + arr(W[2]) - s2 * (arr(W[3]) + arr(W[4]))) / 3 +
            arr(W[5]) + arr(W[6])

        # And the two widely repeated identities that are FALSE. If either of
        # these ever passes, the basis convention has changed and the theory
        # page must be revisited.
        @test !(arr(𝕀) ≈ sum(arr(W[i]) for i in 1:6))
        @test !(arr(𝕁) ≈ arr(W[1]) + arr(W[2]))
    end

    @testset "Walpole: Gram matrix is diagonal (1,1,1,1,2,2)" begin
        gram = [sum(arr(W[i]) .* arr(W[j])) for i in 1:6, j in 1:6]
        @test gram ≈ Diagonal([1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    end

    @testset "Walpole: multiplication table" begin
        # (𝕎₁,𝕎₂,𝕎₃,𝕎₄) behave as the matrix units (E₁₁,E₂₂,E₁₂,E₂₁);
        # 𝕎₅ and 𝕎₆ are orthogonal idempotents.
        expected = Dict(
            (1, 1) => 1, (1, 3) => 3,
            (2, 2) => 2, (2, 4) => 4,
            (3, 2) => 3, (3, 4) => 1,
            (4, 1) => 4, (4, 3) => 2,
            (5, 5) => 5, (6, 6) => 6,
        )
        for i in 1:6, j in 1:6
            P = arr(W[i]) ⊡ arr(W[j])
            if haskey(expected, (i, j))
                @test P ≈ arr(W[expected[(i, j)]])
            else
                @test norm(P) < 1.0e-12
            end
        end
    end

    @testset "Walpole: symmetrized basis and its Gram" begin
        @test arr(Ws[1]) ≈ arr(W[1])
        @test arr(Ws[2]) ≈ arr(W[2])
        @test arr(Ws[3]) ≈ arr(W[3]) + arr(W[4])
        @test arr(Ws[4]) ≈ arr(W[5])
        @test arr(Ws[5]) ≈ arr(W[6])
        # These denominators are exactly the ones in `_project_TI_KM`.
        @test [sum(arr(Ws[i]) .* arr(Ws[i])) for i in 1:5] ≈ [1.0, 1.0, 2.0, 2.0, 2.0]
    end

    @testset "Walpole: N=5 ⊡ N=5 widens to N=6" begin
        A = TensTI{4}(2.0, 1.0, 0.5, 0.9, 1.3, n)
        B = TensTI{4}(3.0, 1.5, 0.2, 1.1, 0.4, n)
        P = A ⊡ B
        @test P isa TensTI{4, Float64, 6}
        @test arr(P) ≈ arr(A) ⊡ arr(B)
        ℓ = walpole_coeffs(P)
        @test !isapprox(ℓ[3], ℓ[4])          # major symmetry genuinely lost
    end

    # ── The extended Walpole algebra ─────────────────────────────────────────
    # docs/src/theory/walpole_extended.md

    @testset "𝕎₇, 𝕎₈ are major-antisymmetric" begin
        for Wx in (tens_W7(n), tens_W8(n))
            a = arr(Wx)
            @test norm(a + permutedims(a, (3, 4, 1, 2))) < 1.0e-12
        end
    end

    @testset "𝕎₇, 𝕎₈ annihilate axially invariant order-2 tensors — and only those" begin
        𝟏ₙ = [0.0 0 0; 0 0 0; 0 0 1]
        𝟏ₜ = [1.0 0 0; 0 1 0; 0 0 0]
        for Wx in (tens_W7(n), tens_W8(n))
            @test norm(arr(Wx) ⊡ 𝟏ₙ) < 1.0e-12
            @test norm(arr(Wx) ⊡ 𝟏ₜ) < 1.0e-12
            @test norm(arr(Wx) ⊡ (3.0𝟏ₜ + 5.0𝟏ₙ)) < 1.0e-12
        end
        # A *general* symmetric tensor is NOT annihilated. A source comment once
        # claimed otherwise; the documentation now says the opposite, so this is
        # the test that keeps it honest.
        g = [2.0 0.7 0.3; 0.7 1.5 0.4; 0.3 0.4 3.0]
        @test norm(arr(tens_W7(n)) ⊡ g) > 1.0e-3
        @test norm(arr(tens_W8(n)) ⊡ g) > 1.0e-3
    end

    @testset "the N=8 space is closed under ⊡ and inv" begin
        A = TensTI{4}(2.0, 1.0, 0.5, 0.7, 0.9, 1.3, 0.4, 0.6, n)
        B = TensTI{4}(3.0, 1.2, 0.3, 0.8, 1.1, 0.5, 0.2, 0.9, n)
        P = A ⊡ B
        @test P isa TensTI{4, Float64, 8}
        @test arr(P) ≈ arr(A) ⊡ arr(B)
        @test arr(A ⊡ inv(A)) ≈ arr(𝕀)

        # The product rule: one 2×2 block and two complex numbers.
        ℓA, ℓB, ℓP = walpole_coeffs(A, Val(8)), walpole_coeffs(B, Val(8)), walpole_coeffs(P, Val(8))
        LA = [ℓA[1] ℓA[3]; ℓA[4] ℓA[2]]
        LB = [ℓB[1] ℓB[3]; ℓB[4] ℓB[2]]
        @test LA * LB ≈ [ℓP[1] ℓP[3]; ℓP[4] ℓP[2]]
        @test (ℓA[6] + im * ℓA[7]) * (ℓB[6] + im * ℓB[7]) ≈ ℓP[6] + im * ℓP[7]
        @test (ℓA[5] + im * ℓA[8]) * (ℓB[5] + im * ℓB[8]) ≈ ℓP[5] + im * ℓP[8]
    end

    @testset "walpole_coeffs zero-pads N=5 and N=6" begin
        ℓ = walpole_coeffs(TensTI{4}(2.0, 1.0, 0.5, 0.9, 1.3, n), Val(8))
        @test ℓ[3] == ℓ[4]
        @test ℓ[7] == 0 && ℓ[8] == 0
    end

    # ── Kelvin–Mandel ────────────────────────────────────────────────────────
    # docs/src/theory/kelvin_mandel.md

    @testset "Kelvin–Mandel is an isometry" begin
        A = TensISO{3}(3.0, 2.0)
        B = TensISO{3}(5.0, 7.0)
        @test norm(arr(A)) ≈ norm(mandel(A))
        @test mandel(A ⊡ B) ≈ mandel(A) * mandel(B)
        @test mandel(inv(A)) ≈ inv(Matrix(mandel(A)))
        @test mandel(𝕀) ≈ Matrix(1.0I, 6, 6)
    end

    @testset "the KM rotation is orthogonal, and the congruence holds" begin
        θ, ϕ, ψ = 0.37, 0.83, 0.29
        Q = TensND.mandel_rotation(θ, ϕ, ψ)
        @test Q'Q ≈ I
        @test Q ≈ mandel(rotation_tensor4(θ, ϕ, ψ))
        @test arr(rotation_tensor4(θ, ϕ, ψ)) ≈ arr(Tens(Matrix(rotation_matrix(θ, ϕ, ψ))) ⊠ˢ Tens(Matrix(rotation_matrix(θ, ϕ, ψ))))

        # Mat(t) = Q · Mat_material(t) · Qᵀ, checked on a ROTATED frame: in the
        # canonical frame Q is the identity and every convention error hides.
        t = TensOrtho(10.0, 8.0, 9.0, 3.0, 2.0, 4.0, 2.5, 3.0, 1.5, Basis(θ, ϕ, ψ))
        Qc = TensND._km_congruence(frame(t))
        @test Qc'Qc ≈ I
        @test mandel(t) ≈ Qc * mandel_material(t) * transpose(Qc)
        @test !(Matrix(Qc) ≈ Matrix(1.0I, 6, 6))    # the frame really is rotated
    end

    # ── Dual basis, tensor product, contraction, contracted products ────────
    # docs/src/theory/bases_variance.md and docs/src/theory/tensor_algebra.md,
    # checked in an oblique basis so that every level conversion is exercised

    rng = Xoshiro(20261210)
    ℬo = Basis(randn(rng, 3, 3) + 3I)
    canon(x) = canonical_components(x)
    u, v, w = (express(Tens(randn(rng, 3)), ℬo) for _ in 1:3)
    𝐚, 𝐛 = (express(Tens(randn(rng, 3, 3)), ℬo, (:cont, :cov)) for _ in 1:2)

    @testset "dual basis and metric: eⁱ·eⱼ = δ, u·v = gᵢⱼuⁱvʲ = uⁱvᵢ" begin
        E, Ed = basis_vectors(ℬo, :cov), basis_vectors(ℬo, :cont)
        @test transpose(Ed) * E ≈ I
        @test metric(ℬo, :cont) * metric(ℬo, :cov) ≈ I
        uc, vc = components(u, (:cont,)), components(v, (:cont,))
        @test u ⋅ v ≈ transpose(uc) * metric(ℬo, :cov) * vc
        @test u ⋅ v ≈ transpose(uc) * components(v, (:cov,))
    end

    @testset "(u⊗v)(x, y) = (u·x)(v·y), four representations of one tensor" begin
        @test w ⋅ (u ⊗ v) ⋅ u ≈ (u ⋅ w) * (v ⋅ u)
        t = u ⊗ v
        reps = (express(t, ℬo, var) for var in ((:cont, :cont), (:cov, :cov), (:cont, :cov), (:cov, :cont)))
        @test all(canon(r) ≈ canon(u) * transpose(canon(v)) for r in reps)
    end

    @testset "contraction: independent of the basis and of the variances" begin
        T = Tens(randn(rng, 3, 3, 3))
        ref = [sum(canon(T)[k, j, k] for k in 1:3) for j in 1:3]
        for var in ((:cov, :cont, :cov), (:cont, :cont, :cont), (:cov, :cov, :cont))
            @test canon(contract(express(T, ℬo, var), 1, 3)) ≈ ref
        end
        @test contract(express(u ⊗ v, ℬo, (:cov, :cov)), 1, 2) ≈ u ⋅ v
        @test tr(𝐚) ≈ tr(canon(𝐚))
        # a derivative passes through the level conversion
        f(x) = contract(express(Tens(x * canon(𝐚) + canon(𝐛)), ℬo, (:cov, :cov)), 1, 2)
        @test ForwardDiff.derivative(f, 0.3) ≈ tr(canon(𝐚))
    end

    @testset "simple contraction: linear map, composition, transpose" begin
        @test (u ⊗ v) ⋅ w ≈ (v ⋅ w) * u
        @test u ⋅ 𝐚 ≈ transpose(𝐚) ⋅ u
        @test (𝐚 ⋅ 𝐛) ⋅ u ≈ 𝐚 ⋅ (𝐛 ⋅ u)
        @test transpose(𝐚 ⋅ 𝐛) ≈ transpose(𝐛) ⋅ transpose(𝐚)
        @test canon(𝐚 ⋅ 𝐛) ≈ canon(𝐚) * canon(𝐛)
    end

    @testset "double contraction pair with pair, not nested" begin
        @test 𝐚 ⊡ 𝐛 ≈ tr(𝐚 ⋅ transpose(𝐛))
        @test 𝐚 ⊡ 𝐛 ≈ sum(canon(𝐚) .* canon(𝐛))
        @test (u ⊗ v) ⊡ (w ⊗ u) ≈ (u ⋅ w) * (v ⋅ u)
        @test !(𝐚 ⊡ 𝐛 ≈ tr(𝐚 ⋅ 𝐛))                    # the nested convention differs
        𝐬 = (𝐛 + transpose(𝐛)) / 2
        @test 𝐚 ⊡ 𝐬 ≈ tr(𝐚 ⋅ 𝐬)                       # and agrees on a symmetric pair
        # symbolically, the gap is the contraction with the skew part of b only
        as = [symbols("a$i$j", real = true) for i in 1:3, j in 1:3]
        bs = [symbols("b$i$j", real = true) for i in 1:3, j in 1:3]
        gap = Tens(as) ⊡ Tens(bs) - tr(Tens(as) ⋅ Tens(bs))
        @test SymPyPythonCall.simplify(gap - sum(as .* (bs - transpose(bs)))) == 0
    end

    # ── Order-4 identities ───────────────────────────────────────────────────
    # docs/src/theory/tensor_algebra.md

    @testset "𝟙 = 1⊠1 and 𝕀 = 1⊠ˢ1" begin
        𝟏 = Matrix(1.0I, 3, 3)
        m = [1.0 0.4 0.2; 0.1 2.0 0.3; 0.5 0.6 3.0]     # not symmetric
        @test (𝟏 ⊠ 𝟏) ⊡ m ≈ m                            # identity of ALL order-2
        @test (𝟏 ⊠ˢ 𝟏) ⊡ m ≈ (m + m') / 2                # identity of the SYMMETRIC ones
        @test arr(tens_Id4(Val(3), Val(Float64))) ≈ 𝟏 ⊠ˢ 𝟏
    end

    @testset "⊠ˢ does not invert termwise" begin
        𝟏 = Matrix(1.0I, 3, 3)
        Isym = 𝟏 ⊠ˢ 𝟏
        a = [1.0 0.4 0.2; 0.1 2.0 0.3; 0.5 0.6 3.0]
        chk(x, y) = norm((x ⊠ˢ y) ⊡ (inv(x) ⊠ˢ inv(y)) - Isym)
        @test chk(a, a) < 1.0e-10                     # proportional: holds
        @test chk(a, 3a) < 1.0e-10
        @test chk(a, 𝟏) > 1.0e-3                      # b = 1 does NOT help
        d1, d2 = Diagonal([1.0, 2.0, 3.0]), Diagonal([4.0, 5.0, 6.0])
        @test norm(d1 * d2 - d2 * d1) < 1.0e-14        # they commute
        @test chk(Matrix(d1), Matrix(d2)) > 1.0e-3     # yet it still fails
    end

    @testset "𝕁 ⊙ 𝕁 = 1, 𝕂 ⊙ 𝕂 = d(d+1)/2 − 1" begin
        @test 𝕁 ⊙ 𝕁 ≈ 1
        @test 𝕂 ⊙ 𝕂 ≈ 5
        @test 𝕁 ⊙ 𝕂 ≈ 0
        for d in 2:3
            @test tens_K4(Val(d), Val(Float64)) ⊙ tens_K4(Val(d), Val(Float64)) ≈
                d * (d + 1) / 2 - 1
        end
    end

    # ── Projection ───────────────────────────────────────────────────────────
    # docs/src/theory/projection.md

    @testset "the TI projection is the orthogonal projection on the Walpole basis" begin
        # The closed forms of `_project_TI_KM` must equal ⟨A,𝕎ˢᵢ⟩ / gᵢ.
        C = [
            10.0 3.0 2.5 0 0 0; 3.0 10.0 2.5 0 0 0; 2.5 2.5 12.0 0 0 0
            0 0 0 4.0 0 0; 0 0 0 0 4.0 0; 0 0 0 0 0 7.0
        ]
        A = arr(from_mandel(C))
        g = [1.0, 1.0, 2.0, 2.0, 2.0]
        by_hand = ntuple(i -> sum(A .* arr(Ws[i])) / g[i], 5)
        @test collect(TensND._project_TI_KM(C)) ≈ collect(by_hand)
    end

    @testset "project round trips and returns (B, d, drel)" begin
        nv = [0.0, 0.0, 1.0]
        C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, nv)
        B, d, drel = project(arr(C), :TI, nv)
        @test B isa TensTI{4, Float64, 5}
        @test drel < 1.0e-12
        @test drel ≈ d / norm(arr(C))
    end

    @testset "ForwardDiff passes through a projection" begin
        # Regression: `ForwardDiff.Dual` is not `<: AbstractFloat`, so before
        # `ApproxType` existed a few ulp of round-off made a Dual-valued tensor
        # look non-minor-symmetric, `_KM_of_array` built a 9×9 matrix and this
        # threw a DimensionMismatch.
        nf = [0.0, 0.0, 1.0]
        f(α) = coefficients(
            project(arr(ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, [sin(α), 0.0, cos(α)])), :TI, nf)[1]
        )[1]
        for α in (0.3, 0.7)
            fd = (f(α + 1.0e-6) - f(α - 1.0e-6)) / 2.0e-6
            @test ForwardDiff.derivative(f, α) ≈ fd rtol = 1.0e-5
        end

        # And through an ORTHO projection, where the material frame used to be
        # converted to the field's element type and produced NaN derivatives at
        # the gimbal-lock point of the canonical frame.
        for fr in (CanonicalBasis{3, Float64}(), Basis(0.3, 0.8, 0.2))
            g(α) = coefficients(
                project(arr(ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, [sin(α), 0.0, cos(α)])), :ORTHO, fr)[1]
            )[1]
            ad = ForwardDiff.derivative(g, 0.5)
            @test isfinite(ad)
            @test ad ≈ (g(0.5 + 1.0e-6) - g(0.5 - 1.0e-6)) / 2.0e-6 rtol = 1.0e-5
        end
    end

    # ── Curvilinear differential calculus ────────────────────────────────────
    # docs/src/theory/curvilinear.md

    @testset "Γᵏᵢⱼ = ∂ᵢ𝐚ⱼ ⋅ 𝐚ᵏ, with Γ[i,j,k] = Γᵏᵢⱼ" begin
        CS = coorsys_spherical()
        coords = coordinates(CS)
        Γ = christoffel(CS)
        for i in 1:3, j in 1:3, k in 1:3
            direct = ∂(natural_vectors(CS, j, :cov), coords[i], CS) ⋅ natural_vectors(CS, k, :cont)
            @test iszero(tsimplify(direct - Γ[i, j, k]))
        end
        # Symmetric in the lower pair.
        @test all(iszero, tsimplify.(Γ - permutedims(Γ, (2, 1, 3))))
    end

    @testset "operator index placement" begin
        # grad appends the derivative index on the RIGHT: (∇v)ᵢⱼ = ∂ⱼvᵢ.
        # divergence contracts the LAST index:                  (div σ)ᵢ = ∂ⱼσᵢⱼ.
        # Both are invisible on symmetric fields, hence the deliberately
        # non-symmetric one below.
        Cartesian = coorsys_cartesian()
        X = coordinates(Cartesian)
        E = unit_vectors(Cartesian)
        v = sum(SymFunction("v$i", real = true)(X...) * E[i] for i in 1:3)
        Gv = components(grad(v, Cartesian))
        for i in 1:3, j in 1:3
            @test iszero(tsimplify(Gv[i, j] - diff(SymFunction("v$i", real = true)(X...), X[j])))
        end

        t = Tens(Tensor{2, 3}((i, j) -> SymFunction("t$i$j", real = true)(X...)))
        dv = components(divergence(t, Cartesian))
        for i in 1:3
            expected = sum(diff(SymFunction("t$i$j", real = true)(X...), X[j]) for j in 1:3)
            @test iszero(tsimplify(dv[i] - expected))
        end
    end

    @testset "non-orthogonal charts" begin
        # Every predefined system is orthogonal, and on an orthogonal chart the
        # covariant and contravariant natural vectors coincide — so a swap
        # between the two is invisible there. It was not invisible here: with
        # the variances exchanged, `natural_vectors(CS, i, :cov)` returned the *dual*
        # vector instead of ∂OM/∂qⁱ and the Laplacian of a harmonic function
        # came out nonzero on any skew chart.
        u, v = symbols("u v", real = true)
        CS = CoordinateSystem(Tens([u + v^2, v]), (u, v))          # x = u+v², y = v

        @test !isorthonormal(normalized_basis(CS))               # genuinely skew

        # aᵢ = ∂OM/∂qⁱ
        @test all(iszero, tsimplify(canonical_components(natural_vectors(CS, 1, :cov)) - [Sym(1), Sym(0)]))
        @test all(iszero, tsimplify(canonical_components(natural_vectors(CS, 2, :cov)) - [2v, Sym(1)]))
        # duality aᵢ ⋅ aʲ = δ
        for i in 1:2, j in 1:2
            @test iszero(tsimplify(natural_vectors(CS, i, :cov) ⋅ natural_vectors(CS, j, :cont) - (i == j)))
        end
        # the induced metric
        @test all(iszero, tsimplify(metric(natural_basis(CS), :cov) - [1 2v; 2v 1 + 4v^2]))

        # x² − y² and x·y are harmonic; expressed in (u, v) they must stay so.
        @test iszero(simplify(laplacian((u + v^2)^2 - v^2, CS)))
        @test iszero(simplify(laplacian((u + v^2) * v, CS)))
    end

    @testset "Lamé coefficients of the predefined systems" begin
        @test all(isone, lame_coefficients(coorsys_cartesian()))
        r, θ = coordinates(coorsys_polar())
        @test collect(lame_coefficients(coorsys_polar())) == [1, r]
        θs, ϕs, rs = coordinates(coorsys_spherical())
        @test collect(lame_coefficients(coorsys_spherical())) == [rs, rs * sin(θs), 1]
    end

    @testset "classical operator identities" begin
        # The compact assertion form of the `operator_identities` tutorial. Each
        # identity holds trivially in Cartesian coordinates, tests the
        # Christoffel symbols on a curvilinear chart, and tests the
        # covariant/contravariant bookkeeping on the skew one — which is the
        # only chart where the natural basis and its dual differ.
        uu, vv = symbols("u v", real = true)
        for CS in (
                coorsys_cartesian(),
                coorsys_polar(),
                coorsys_spherical(),
                CoordinateSystem(Tens([uu + vv^2, vv]), (uu, vv)),   # non-orthogonal
            )
            d = dimension(CS)
            q = coordinates(CS)
            f = SymFunction("f", real = true)(q...)
            g = SymFunction("g", real = true)(q...)
            𝐯 = sum(SymFunction("v$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:d)
            𝟏 = tens_Id2(Val(d), Val(Sym))

            zero_res(x) = iszero(tsimplify(maximum(abs, tsimplify.(components(x)))))
            zero_sc(x) = iszero(tsimplify(x))

            @test zero_sc(laplacian(f, CS) - divergence(grad(f, CS), CS))
            @test zero_sc(laplacian(f, CS) - tr(hess(f, CS)))
            # the Hessian is symmetric: read in the canonical basis, since its
            # mixed components in a skew basis are not
            H = canonical_components(hess(f, CS))
            @test all(iszero, tsimplify.(H - transpose(H)))
            @test zero_res(grad(f * g, CS) - (f * grad(g, CS) + g * grad(f, CS)))
            @test zero_sc(
                laplacian(f * g, CS) -
                    (f * laplacian(g, CS) + 2 * (grad(f, CS) ⋅ grad(g, CS)) + g * laplacian(f, CS))
            )
            @test zero_sc(divergence(f * 𝐯, CS) - (grad(f, CS) ⋅ 𝐯 + f * divergence(𝐯, CS)))
            @test zero_res(divergence(f * 𝟏, CS) - grad(f, CS))
            @test zero_sc(tr(grad(𝐯, CS)) - divergence(𝐯, CS))
            # `∂𝟏 = 0` is metric compatibility of the connection.
            @test zero_res(∂(𝟏, 1, CS))
            # Leibniz: `∂` is a derivation.
            𝐚 = sum(SymFunction("a$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:d)
            @test zero_res(∂(𝐚 ⊗ 𝐯, 1, CS) - (∂(𝐚, 1, CS) ⊗ 𝐯 + 𝐚 ⊗ ∂(𝐯, 1, CS)))
        end
    end

    @testset "harmonic functions are annihilated" begin
        # The single strongest check on a coordinate system: it fails unless
        # every connection term is right.
        Polar = coorsys_polar()
        r, θ = coordinates(Polar)
        nn = symbols("n", integer = true)
        @test iszero(simplify(laplacian(r^nn * cos(nn * θ), Polar)))

        Spherical = coorsys_spherical()
        θs, ϕs, rs = coordinates(Spherical)
        @test iszero(tsimplify(laplacian(1 / rs, Spherical)))
        @test iszero(tsimplify(tr(hess(1 / rs, Spherical)) - laplacian(1 / rs, Spherical)))
    end

    @testset "symbolic and numerical operators agree" begin
        CS = coorsys_spherical()
        θs, ϕs, rs = coordinates(CS)
        Γ = christoffel(CS)
        x₀ = [0.7, 1.1, 2.3]
        Γnum = christoffel(coorsys_spherical(PointwiseGeometry), x₀)
        at_x₀ = Dict(θs => x₀[1], ϕs => x₀[2], rs => x₀[3])
        Γsym = map(γ -> Float64(tsimplify(γ).subs(at_x₀)), Γ)
        @test Γnum ≈ Γsym
        @test collect(lame_coefficients(coorsys_spherical(PointwiseGeometry), x₀)) ≈ [x₀[3], x₀[3] * sin(x₀[1]), 1.0]
    end

    # ── Submanifolds ─────────────────────────────────────────────────────────
    # docs/src/theory/submanifolds.md

    @testset "grad(n) = −b on a sphere, as tensors" begin
        R = symbols("R", positive = true)
        θ = symbols("θ", positive = true)
        ϕ = symbols("ϕ", real = true)
        Sphere = Submanifold(
            Tens(R * [sin(θ)cos(ϕ), sin(θ)sin(ϕ), cos(θ)]), (θ, ϕ), (), (R,);
            rules = Dict(abs(sin(θ)) => sin(θ)),
        )
        b = curvature(Sphere)
        G = grad(normal(Sphere), Sphere)
        ℬ = natural_basis(Sphere)
        # The identity holds between TENSORS: it must be checked in a common
        # basis and variance, never by subtracting `components`s.
        for var in ((:cov, :cov), (:cont, :cov), (:cov, :cont), (:cont, :cont))
            @test all(iszero, tsimplify.(components(G, ℬ, var) + components(b, ℬ, var)))
        end
        # b = −a/R for a sphere with the outward normal.
        @test all(iszero, tsimplify.(components(b) + components(submetric(Sphere)) / R))
    end

end
