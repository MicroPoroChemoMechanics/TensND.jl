# Symmetric and skew parts of TensND tensors: the class is kept where it can be,
# and the components in the canonical basis are those of the symmetrized or
# antisymmetrized canonical array, whatever basis a tensor is written in.

@testsection "Symmetric parts" begin
    rng = Xoshiro(20261023)
    R = Matrix(qr(randn(rng, 3, 3)).Q)
    det(R) < 0 && (R[:, 1] .*= -1)
    ℬr = RotatedBasis(R)
    ℬg = Basis([1.0 0.3 0.1; 0.0 1.2 0.2; 0.1 0.0 0.9])     # neither orthogonal nor normed
    msym(A) = (A + permutedims(A, (3, 4, 1, 2))) / 2
    n = (0.36, 0.48, 0.8)

    # Structured classes: the class is kept.
    for t in (
            TensISO{3}(3.0, 2.0), TensCubic(9.0, 4.0, 3.0, ℬr),
            TensOrtho(9.0, 8.0, 7.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, ℬr),
            TensTI{4, Float64, 5}((1.0, 2.0, 0.3, 4.0, 5.0), n),
        )
        @test majorsymmetric(t) === t
    end
    for N in (6, 8)
        data = N == 6 ? (1.0, 2.0, 0.3, 0.7, 4.0, 5.0) : (1.0, 2.0, 0.3, 0.7, 4.0, 5.0, 0.2, 0.1)
        t = TensTI{4, Float64, N}(data, n)
        s = majorsymmetric(t)
        @test s isa TensTI{4, Float64, 5}
        @test canonical_components(s) ≈ msym(canonical_components(t))
    end
    # A general tensor: in a rotated basis and in a general one, with variances.
    A = randn(rng, 3, 3, 3, 3)
    A = (A + permutedims(A, (2, 1, 3, 4)) + permutedims(A, (1, 2, 4, 3)) + permutedims(A, (2, 1, 4, 3))) / 4
    for t in (
            Tens(A), express(Tens(A), ℬr), express(Tens(A), ℬg),
            express(Tens(A), ℬg, (:cov, :cont, :cont, :cov)),
        )
        s = majorsymmetric(t)
        @test canonical_components(s) ≈ msym(A)
        @test get_basis(s) == get_basis(t)
    end

    # Order 2.
    @test symmetric(TensISO{3}(2.0)) === TensISO{3}(2.0)
    @test symmetric(TensTI{2}(1.0, 2.0, n)) === TensTI{2}(1.0, 2.0, n)
    P = TensTI{2}(2.0, 5.0, 0.7, n)
    @test symmetric(P) isa TensTI{2, Float64, 2}
    @test canonical_components(symmetric(P)) ≈ (canonical_components(P) + transpose(canonical_components(P))) / 2
    B = randn(rng, 3, 3)
    for t in (Tens(B), express(Tens(B), ℬr), express(Tens(B), ℬg, (:cov, :cont)))
        @test canonical_components(symmetric(t)) ≈ (B + transpose(B)) / 2
    end

    # Derivatives and symbols go through.
    f(x) = canonical_components(majorsymmetric(TensTI{4, typeof(x), 8}((x, 2.0, 0.3, 0.7, 4.0, 5.0, x^2, 0.1), n)))[1, 1, 1, 1]
    @test ForwardDiff.derivative(f, 0.4) ≈ ForwardDiff.derivative(x -> canonical_components(TensTI{4, typeof(x), 8}((x, 2.0, 0.3, 0.7, 4.0, 5.0, x^2, 0.1), n))[1, 1, 1, 1], 0.4)
    TensND.Symbolics.@variables a b c
    Ps = symmetric(TensTI{2}(a, b, c, (0, 0, 1)))
    @test isequal(get_data(Ps), (a, b))

    # Skew parts, against the canonical arrays.
    mskew(A) = (A - permutedims(A, (3, 4, 1, 2))) / 2
    pair(A, p, sgn) = (A + sgn * permutedims(A, p == 1 ? (2, 1, 3, 4) : (1, 2, 4, 3))) / 2
    for t in (Tens(B), express(Tens(B), ℬr), express(Tens(B), ℬg, (:cov, :cont)))
        @test canonical_components(skew(t)) ≈ (B - transpose(B)) / 2
        @test get_basis(skew(t)) == get_basis(t)
        @test symmetric(t) + skew(t) ≈ t
    end
    G = randn(rng, 3, 3, 3, 3)          # no symmetry at all
    for t in (Tens(G), express(Tens(G), ℬr), express(Tens(G), ℬg, (:cov, :cont, :cont, :cov)))
        @test canonical_components(majorskew(t)) ≈ mskew(G)
        @test majorsymmetric(t) + majorskew(t) ≈ t
        for p in (1, 2), (f, sgn) in ((minorsymmetric, 1), (minorskew, -1))
            @test canonical_components(f(t, Val(p))) ≈ pair(G, p, sgn)
            @test get_basis(f(t, Val(p))) == get_basis(t)
        end
        @test canonical_components(minorskew(t)) ≈ pair(pair(G, 1, -1), 2, -1)
        parts = (
            minorsymmetric(t), minorskew(minorsymmetric(t, Val(1)), Val(2)),
            minorsymmetric(minorskew(t, Val(1)), Val(2)), minorskew(t),
        )
        @test sum(parts) ≈ t
    end
    # Structured classes: zero skew parts, or the skew remainder in the class.
    @test iszero(canonical_components(skew(TensISO{3}(2.0))))
    @test skew(P) isa TensTI{2, Float64, 3}
    @test canonical_components(skew(P)) ≈ (canonical_components(P) - transpose(canonical_components(P))) / 2
    for t in (TensISO{3}(3.0, 2.0), TensCubic(9.0, 4.0, 3.0, ℬr), TensOrtho(9.0, 8.0, 7.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, ℬr))
        @test iszero(canonical_components(majorskew(t)))
    end
    for t in (
            TensISO{3}(3.0, 2.0), TensTI{4, Float64, 8}((1.0, 2.0, 0.3, 0.7, 4.0, 5.0, 0.2, 0.1), n),
            TensOrtho(9.0, 8.0, 7.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, ℬr),
        )
        @test minorsymmetric(t, Val(1)) === t && minorsymmetric(t, Val(2)) === t
        @test iszero(canonical_components(minorskew(t))) && iszero(canonical_components(minorskew(t, Val(2))))
    end
    T8 = TensTI{4, Float64, 8}((1.0, 2.0, 0.3, 0.7, 4.0, 5.0, 0.2, 0.1), n)
    @test majorskew(T8) isa TensTI{4, Float64}
    @test canonical_components(majorskew(T8)) ≈ mskew(canonical_components(T8))
    O12 = TensOrtho{4, 3, Float64}((9.0, 8.0, 7.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.5, 2.5, 3.5), frame(TensOrtho(9.0, 8.0, 7.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, ℬr)))
    @test canonical_components(majorskew(O12)) ≈ mskew(canonical_components(O12))
    # Derivatives and symbols go through the skew parts as well.
    @test ForwardDiff.derivative(x -> canonical_components(skew(Tens([x 2x; x^2 1.0])))[1, 2], 0.3) ≈ (2 - 2 * 0.3) / 2
    Ss = skew(Tens([a b; c a]))
    @test isequal(TensND.Symbolics.simplify(get_array(Ss)[1, 2]), TensND.Symbolics.simplify((b - c) / 2))
end
