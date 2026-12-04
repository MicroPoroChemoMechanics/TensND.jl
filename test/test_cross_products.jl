# The cross product of d − 1 vectors of dimension d, the mixed product and the
# Gram determinant, against the determinant of the canonical components, in
# bases drawn at random (general, rotated, inverse), with duals and symbols.

using TensND, Test, Random, ForwardDiff, SymPyPythonCall
using LinearAlgebra: qr, det, Diagonal, I, norm
import Symbolics

@testsection "Cross product, mixed product and Gram determinant" begin
    rng = Xoshiro(20261203)
    rot(d) = (Q = Matrix(qr(randn(rng, d, d)).Q); det(Q) < 0 && (Q[:, 1] .*= -1); RotatedBasis(Q))
    general(d) = Basis(randn(rng, d, d) + 3I(d))
    inverse(d) = RotatedBasis(basis_vectors(rot(d), :cov) * Diagonal([-1.0; ones(d - 1)]))

    @testset "Definition [u₁, …, u_{d-1}, x] = cross(u₁, …, u_{d-1}) ⋅ x, d = $d" for d in 2:5
        us = ntuple(_ -> randn(rng, d), d - 1)
        x = randn(rng, d)
        ref = det(hcat(us..., x))
        bases = (general(d), rot(d), inverse(d), CanonicalBasis{d, Float64}())
        ts = ntuple(k -> express(Tens(us[k]), bases[mod1(k, 4)]), d - 1)
        c = cross(ts...)
        @test c isa AbstractTens{1, d}
        @test c ⋅ Tens(x) ≈ ref
        @test mixed_product(ts..., express(Tens(x), general(d))) ≈ ref
        @test gram_determinant(ts...) ≈ c ⋅ c
        @test gram_determinant(ts..., Tens(x)) ≈ ref^2
        @test gram_matrix(ts...) ≈ [ui ⋅ uj for ui in us, uj in us]
        # all the operands in one inverse basis: the volume form carries the sign
        L = inverse(d)
        @test cross(map(u -> express(Tens(u), L), us)...) ⋅ Tens(x) ≈ ref
        d ≤ 3 && @test @inferred(cross(ts...)) isa AbstractTens{1, d}
    end

    @testset "Dimensions 2 and 3" begin
        @test cross(Tens([1.0, 2.0])) ≈ Tens([-2.0, 1.0])            # turned by π/2
        u, v = Tens([1, 2, 3]), Tens([0, 1, -1])
        @test u ∧ v == u × v == cross(u, v)
        @test canonical_components(u × v) == [-5, 1, 1]
        # Lagrange's identity and the mixed product as (u × v) ⋅ w
        w = Tens([2, -1, 4])
        @test (u × v) ⋅ (u × v) == (u ⋅ u) * (v ⋅ v) - (u ⋅ v)^2 == gram_determinant(u, v)
        @test mixed_product(u, v, w) == (u × v) ⋅ w
        @test gram_matrix(u, v) == [14 -1; -1 2]
    end

    @testset "Refusals" begin
        u = Tens([1.0, 2.0, 3.0])
        @test_throws "2 vectors of dimension 3" cross(u)
        @test_throws "2 vectors of dimension 3" cross(u, u, u)
        @test_throws "3 vectors of dimension 3" mixed_product(u, u)
    end

    @testset "Duals" begin
        f(p) = mixed_product(Tens([p, 0, 0]), Tens([0, p^2, 0]), Tens([0, 0, 1.0]))
        @test ForwardDiff.derivative(f, 2.0) ≈ 12
        g(p) = gram_determinant(Tens([p, 1.0, 0, 0]), Tens([0, 1.0, p, 0]))
        # ‖u‖²‖v‖² − (u⋅v)² = (p² + 1)² − 1, derivative 4p(p² + 1)
        @test ForwardDiff.derivative(g, 1.5) ≈ 4 * 1.5 * (1.5^2 + 1)
        h(p) = canonical_components(cross(Tens([1.0, p, 0, 0]), Tens([0, 1.0, p, 0]), Tens([0, 0, 1.0, p])))
        @test ForwardDiff.derivative(h, 0.5) ≈ [-3 * 0.5^2, 2 * 0.5, -1, 0]
    end

    @testset "Symbols beyond dimension 3, without pivoting" begin
        Symbolics.@variables a[1:4] b[1:4] c[1:4]
        A, B, C = Tens(collect(a)), Tens(collect(b)), Tens(collect(c))
        n = cross(A, B, C)
        @test all(t -> iszero(Symbolics.expand(n ⋅ t)), (A, B, C))
        s = symbols("s1:5", real = true)
        e(i) = Tens(Sym[j == i ? 1 : 0 for j in 1:4])
        @test mixed_product(Tens(collect(s)), e(1), e(2), e(3)) == -s[4]
        # the volume of a basis of symbols: a triangular matrix of determinant 2
        @test TensND._volume_form(Basis(Sym[1 1 0 0; 0 1 1 0; 0 0 1 1; 0 0 0 2])) == 2
        @test TensND._volume_form(Basis(Symbolics.Num[1 1 0 0; 0 1 1 0; 0 0 1 1; 0 0 0 2])) == 2
    end
end
