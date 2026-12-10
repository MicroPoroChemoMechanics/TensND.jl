# =============================================================================
#  test_complex_scalars.jl — tensors with complex components and complex bases:
#  the bilinear algebra of the complexified Euclidean space (metric `Vᵀ V`,
#  dual basis, variance), the Hermitian inner product `inner`, the Hermitian
#  and skew-Hermitian parts, and the adjoint of complex structured tensors.
#
#  References independent of the code under test: the canonical components
#  conjugated and multiplied by hand, the matrices and arrays of canonical
#  components with `LinearAlgebra` and `permutedims`, and analytic
#  derivatives.
# =============================================================================

const CPX_SEED = 20261210

# The Hermitian full contraction by its definition, on canonical components.
cpx_inner_ref(a, b) = sum(conj.(collect(canonical_components(a))) .* collect(canonical_components(b)))
cpx_canon(t) = collect(canonical_components(t))

# `@inferred` wrapped in top-level functions, as the other files do. The
# Hermitian parts are inferred up to the storage of the result, symmetric or
# full, which depends on the values.
cpx_inferred_inner(a, b) = @inferred inner(a, b)
cpx_inferred_hpart(t::AbstractTens{o, d, T}) where {o, d, T} = @inferred AbstractTens{o, d, T} hermitianpart(t)
cpx_inferred_skpart(t::AbstractTens{o, d, T}) where {o, d, T} = @inferred AbstractTens{o, d, T} skewhermitianpart(t)

# A tensor given by canonical components, written in the basis `ℬ` with the
# variances `var`.
cpx_in(ℬ, a, var) = express(Tens(a), ℬ, var)

@testsection "Complex scalars: bilinear algebra, inner, Hermitian parts" begin
    rng = Xoshiro(CPX_SEED)
    V = randn(rng, ComplexF64, 3, 3)
    ℬ = Basis(V)

    @testset "complex basis: metric, dual basis, variance" begin
        @test ℬ isa Basis{3, ComplexF64}
        @test metric(ℬ, :cov) ≈ transpose(V) * V
        @test transpose(basis_vectors(ℬ, :cont)) * basis_vectors(ℬ, :cov) ≈ I
        a = randn(rng, ComplexF64, 3)
        u = cpx_in(ℬ, a, (:cont,))
        @test collect(components(u)) ≈ V \ a
        @test cpx_canon(u) ≈ a
        @test collect(components(express(u, (:cov,)))) ≈ metric(ℬ, :cov) * collect(components(u))
        m = randn(rng, ComplexF64, 3, 3)
        t = cpx_in(ℬ, m, (:cont, :cov))
        @test cpx_canon(t) ≈ m
        @test tr(t) ≈ tr(m)
        # The contractions stay bilinear, the norm is Hermitian.
        w = Tens(ComplexF64[1, im, 0])
        @test w ⋅ w == 0
        @test norm(w) ≈ √2
        @test u ⋅ u ≈ sum(a .^ 2)
        @test norm(u) ≈ norm(a)
    end

    @testset "inner: definition, sesquilinearity, any order and basis" begin
        vars = ((:cov,), (:cont, :cov), (:cov, :cont, :cov), (:cont, :cov, :cov, :cont))
        for order in 1:4
            A = randn(rng, ComplexF64, ntuple(_ -> 3, order))
            B = randn(rng, ComplexF64, ntuple(_ -> 3, order))
            a, b = Tens(A), cpx_in(ℬ, B, vars[order])
            λ = 0.7 - 1.3im
            ref = sum(conj.(A) .* B)
            @test inner(a, b) ≈ ref
            @test inner(cpx_in(ℬ, A, vars[order]), Tens(B)) ≈ ref
            @test inner(b, a) ≈ conj(inner(a, b))
            @test inner(λ * a, b) ≈ conj(λ) * ref
            @test inner(a, λ * b) ≈ λ * ref
            @test inner(a, a) ≈ sqnorm(a)
            @test imag(inner(a, a)) == 0
        end
        # On real components, the plain full contraction, unchanged.
        x, y = Tens(randn(rng, 3, 3)), Tens(randn(rng, 3, 3))
        @test inner(x, y) == dcontract(x, y)
        p, q = Tens(randn(rng, 3)), Tens(randn(rng, 3))
        @test inner(p, q) == dot(p, q)
        P, Q = Tens(randn(rng, 3, 3, 3, 3)), Tens(randn(rng, 3, 3, 3, 3))
        @test inner(P, Q) == qcontract(P, Q)
        r3, s3 = Tens(randn(rng, 2, 2, 2)), Tens(randn(rng, 2, 2, 2))
        @test inner(r3, s3) ≈ sum(collect(canonical_components(r3)) .* collect(canonical_components(s3)))
        # Structured tensors, complex coefficients.
        C = TensISO{3}(3.0 + 0.2im, 2.0 - 0.1im)
        D = Tens(randn(rng, ComplexF64, 3, 3, 3, 3))
        @test inner(C, D) ≈ cpx_inner_ref(C, D)
        @test cpx_inferred_inner(Tens(randn(rng, ComplexF64, 3)), Tens(randn(rng, ComplexF64, 3))) isa ComplexF64
        @test cpx_inferred_inner(Tens(randn(rng, ComplexF64, 3, 3)), Tens(randn(rng, ComplexF64, 3, 3))) isa ComplexF64
        @test cpx_inferred_inner(x, y) isa Float64
        @test cpx_inferred_inner(p, q) isa Float64
    end

    @testset "Hermitian and skew-Hermitian parts" begin
        # Order 2, in an oblique complex basis with mixed variances.
        m = randn(rng, ComplexF64, 3, 3)
        t = cpx_in(ℬ, m, (:cov, :cont))
        H, K = hermitianpart(t), skewhermitianpart(t)
        @test cpx_canon(H) ≈ (m + m') / 2
        @test cpx_canon(K) ≈ (m - m') / 2
        @test cpx_canon(H + K) ≈ m
        # Order 4: the major transpose conjugated.
        A = randn(rng, ComplexF64, 3, 3, 3, 3)
        Aᴴ = conj(permutedims(A, (3, 4, 1, 2)))
        @test cpx_canon(hermitianpart(Tens(A))) ≈ (A + Aᴴ) / 2
        @test cpx_canon(skewhermitianpart(Tens(A))) ≈ (A - Aᴴ) / 2
        @test cpx_canon(hermitianpart(cpx_in(ℬ, A, (:cont, :cov, :cov, :cont)))) ≈ (A + Aᴴ) / 2
        # A complex modulus C′ + i C″: Hermitian part C′, skew-Hermitian i C″, class kept.
        C = TensISO{3}(3.0 + 0.2im, 2.0 + 0.1im)
        @test hermitianpart(C) isa TensISO
        @test hermitianpart(C) == TensISO{3}(3.0 + 0.0im, 2.0 + 0.0im)
        @test skewhermitianpart(C) == TensISO{3}(0.2im, 0.1im)
        Cc = TensCubic(18.0 + 1.0im, 6.0 + 0.5im, 4.0 + 0.2im, CanonicalBasis{3, Float64}())
        @test hermitianpart(Cc) isa TensCubic
        @test cpx_canon(hermitianpart(Cc)) ≈ real.(cpx_canon(Cc))
        @test cpx_canon(skewhermitianpart(Cc)) ≈ im * imag.(cpx_canon(Cc))
        # On real components, the symmetric and skew parts, class kept.
        r = Tens(randn(rng, 3, 3))
        @test hermitianpart(r) == symmetric(r)
        @test skewhermitianpart(r) == skew(r)
        R4 = Tens(randn(rng, 3, 3, 3, 3))
        @test hermitianpart(R4) == majorsymmetric(R4)
        @test skewhermitianpart(R4) == majorskew(R4)
        Ciso = TensISO{3}(3.0, 2.0)
        @test hermitianpart(Ciso) === Ciso
        @test eltype(cpx_inferred_hpart(t)) == ComplexF64
        @test eltype(cpx_inferred_skpart(Tens(A))) == ComplexF64
        @test cpx_inferred_hpart(R4) == majorsymmetric(R4)
    end

    @testset "adjoint of complex structured tensors" begin
        C = TensISO{3}(3.0 + 0.2im, 2.0 + 0.1im)
        @test C' == conj(C)
        @test cpx_canon(C') ≈ conj.(permutedims(cpx_canon(C), (3, 4, 1, 2)))
        Ciso = TensISO{3}(3.0, 2.0)
        @test Ciso' === Ciso
        Cc = TensCubic(18.0 + 1.0im, 6.0 + 0.5im, 4.0 + 0.2im, CanonicalBasis{3, Float64}())
        @test Cc' == conj(Cc)
        Cr = TensCubic(18.0, 6.0, 4.0, CanonicalBasis{3, Float64}())
        @test Cr' === Cr
    end

    @testset "derivatives through inner" begin
        # conj(a(x)) ⋅ b(x) = x³ + 2x + i(1 − 2x²) for the vectors below.
        a(x) = Tens([x + 2im, 1 - x * im, 3 + 0im])
        b(x) = Tens([x^2 + 0im, 1im, x + 0im])
        f(x) = inner(a(x), b(x))
        for x in (0.3, -1.7)
            @test f(x) ≈ x^3 + 2x + im * (1 - 2x^2)
            @test ForwardDiff.derivative(x -> real(f(x)), x) ≈ 3x^2 + 2
            @test ForwardDiff.derivative(x -> imag(f(x)), x) ≈ -4x
        end
        # Real duals: the plain contraction, its derivative too.
        g(x) = inner(Tens([x, 2x, 1.0]), Tens([1.0, x^2, x]))
        @test ForwardDiff.derivative(g, 0.4) ≈ 1 + 6 * 0.4^2 + 1
    end

    @testset "symbolic components" begin
        @syms α::real β::real γ::real
        u = Tens([α + IM * β, γ, zero(α)])
        @test simplify(inner(u, u) - (α^2 + β^2 + γ^2)) == 0
        @test simplify(u ⋅ u - ((α + IM * β)^2 + γ^2)) == 0
        T = Tens([α + IM * β γ; zero(α) β])
        H = hermitianpart(T)
        @test simplify.(collect(components(H)) - [α (γ / 2); (γ / 2) β]) == zeros(Int, 2, 2)
    end
end
