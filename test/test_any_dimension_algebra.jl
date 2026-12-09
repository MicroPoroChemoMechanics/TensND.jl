# =============================================================================
#  test_any_dimension_algebra.jl — the tensor algebra beyond dimension 3:
#  transposes, products with an isotropic tensor, the isotropic symmetry
#  basis, random generic tensors, the vectors of the canonical basis and the
#  Cartesian coordinate systems.
#
#  Tensors.jl stops at dimension 3: beyond, the components are held by plain
#  arrays. The references are explicit sums over the indices (`reference_contractions.jl`),
#  Tensors.jl itself in dimensions 2 and 3, where the array kernels must give
#  what it gives, and derivatives taken by SymPy.
# =============================================================================

using StaticArrays: SMatrix, SVector

const ADA_SEED = 20261127

"The full array of `α 𝕁 + β 𝕂` in dimension `d`, from its definition."
function ada_iso_array(α, β, d)
    δ(i, j) = i == j ? 1 : 0
    J(i, j, k, l) = δ(i, j) * δ(k, l) / d
    Is(i, j, k, l) = (δ(i, k) * δ(j, l) + δ(i, l) * δ(j, k)) / 2
    return [α * J(i, j, k, l) + β * (Is(i, j, k, l) - J(i, j, k, l)) for i in 1:d, j in 1:d, k in 1:d, l in 1:d]
end

ada_inferred_basis(L) = @inferred symmetry_basis(L)
ada_inferred_layout(L) = @inferred symmetry_layout(L)

@testsection "Tensor algebra beyond dimension 3" begin
    rng = Xoshiro(ADA_SEED)

    @testsection "transposes on array storage" begin
        for d in (4, 5)
            a, A = randn(rng, d, d), randn(rng, d, d, d, d)
            ta, tA = Tens(a), Tens(A)
            @test transpose(ta) isa AbstractTens{2, d}
            @test components(transpose(ta)) == permutedims(a)
            @test components(transpose(tA)) == permutedims(A, (3, 4, 1, 2))
            @test components(minortranspose(tA)) == permutedims(A, (2, 1, 4, 3))
            @test components(majortranspose(tA)) == permutedims(A, (3, 4, 1, 2))
            @test transpose(transpose(tA)) == tA
            @test majortranspose(majortranspose(tA)) == tA
            # In a rotated basis the components are permuted in that basis.
            ℬ = random_basis(rng, Val(d))
            @test transpose(Tens(a, ℬ)) == Tens(permutedims(a), ℬ)
            @test majortranspose(Tens(A, ℬ)) == Tens(permutedims(A, (3, 4, 1, 2)), ℬ)
            @test minortranspose(Tens(A, ℬ)) == Tens(permutedims(A, (2, 1, 4, 3)), ℬ)
            @test transpose(Tens(A, ℬ)) == Tens(permutedims(A, (3, 4, 1, 2)), ℬ)
            # In a basis that is not orthonormal the variances follow the indices:
            # the canonical components of the transpose are the transposed ones.
            𝒢 = Basis(randn(rng, d, d) + d * I)
            for var in ((:cov, :cont), (:cont, :cont), (:cov, :cov))
                t = Tens(a, 𝒢, var)
                @test variance(transpose(t)) == reverse(var)
                @test canonical_components(transpose(t)) ≈ permutedims(canonical_components(t))
            end
            T4 = Tens(A, 𝒢, (:cov, :cont, :cont, :cov))
            @test variance(majortranspose(T4)) == (:cont, :cov, :cov, :cont)
            @test canonical_components(majortranspose(T4)) ≈ permutedims(canonical_components(T4), (3, 4, 1, 2))
            @test variance(minortranspose(T4)) == (:cont, :cov, :cov, :cont)
            @test canonical_components(minortranspose(T4)) ≈ permutedims(canonical_components(T4), (2, 1, 4, 3))
            @test transpose(T4) == majortranspose(T4)
            @test T4' == transpose(T4)
            @test (im * T4)' == -im * transpose(T4)
        end
        # The array kernels give what Tensors.jl gives in dimensions 2 and 3.
        for d in (2, 3)
            x2, x4 = Tensor{2, d}(randn(rng, d, d)), Tensor{4, d}(randn(rng, d, d, d, d))
            @test TensND._transpose_array(Array(x2)) == Array(transpose(x2))
            @test TensND._transpose_array(Array(x4)) == Array(majortranspose(x4))
            @test TensND._minortranspose_array(Array(x4)) == Array(minortranspose(x4))
            # Storage of Tensors.jl: the transpose is the major one there too,
            # where `transpose` of Tensors.jl itself is the minor one.
            t4 = Tens(x4)
            @test components(transpose(t4)) == majortranspose(x4)
            @test components(minortranspose(t4)) == minortranspose(x4)
            @test majortranspose(t4) == transpose(t4)
            S4 = Tens(symmetric(x4))
            @test canonical_components(transpose(S4)) ≈ permutedims(canonical_components(S4), (3, 4, 1, 2))
        end
        # Dual numbers and symbols go through: a transpose only moves components.
        A = randn(rng, 4, 4, 4, 4)
        @test ForwardDiff.derivative(x -> components(majortranspose(Tens(x .* A))), 0.7) == permutedims(A, (3, 4, 1, 2))
        s = [symbols("s$i$j", real = true) for i in 1:4, j in 1:4]
        @test components(transpose(Tens(s))) == permutedims(s)
    end

    @testsection "products with an isotropic tensor" begin
        for d in (4, 5)
            α, β = 3.0 + rand(rng), 2.0 + rand(rng)
            L, Lfull = TensISO{d}(α, β), ada_iso_array(α, β, d)
            a, A = randn(rng, d, d), randn(rng, d, d, d, d)
            @test Array(L) ≈ Lfull
            # Order 2: a tensor comes back, not a bare matrix.
            @test L ⊡ Tens(a) isa AbstractTens{2, d}
            @test Tens(a) ⊡ L isa AbstractTens{2, d}
            @test components(L ⊡ Tens(a)) ≈ ref_dc(Lfull, a)
            @test components(Tens(a) ⊡ L) ≈ ref_dc(a, Lfull)
            ℬ = random_basis(rng, Val(d))
            @test L ⊡ Tens(a, ℬ) isa AbstractTens{2, d}
            @test components(L ⊡ Tens(a, ℬ)) ≈ ref_dc(Lfull, a)
            # Order 4.
            @test components(L ⊡ Tens(A)) ≈ ref_dc(Lfull, A)
            @test components(Tens(A) ⊡ L) ≈ ref_dc(A, Lfull)
            @test (L ⊙ Tens(A)) ≈ ref_full(Lfull, A)
            @test (Tens(A) ⊙ L) ≈ ref_full(A, Lfull)
            # Sum, inverse, Kelvin-Mandel matrix.
            @test components(L + Tens(A)) ≈ Lfull + A
            @test Array(inv(L)) ≈ ada_iso_array(1 / α, 1 / β, d)
            @test mandel(L) ≈ mandel(Tens(Lfull))
        end
        # The full contraction of two isotropic tensors, in closed form.
        for d in 2:5
            A, B = TensISO{d}(1.3, 0.7), TensISO{d}(-0.4, 2.1)
            @test (@inferred A ⊙ B) ≈ ref_full(ada_iso_array(1.3, 0.7, d), ada_iso_array(-0.4, 2.1, d))
            @test ForwardDiff.gradient(x -> TensISO{d}(x[1], x[2]) ⊙ B, [1.3, 0.7]) ≈ [-0.4, (d * (d + 1) ÷ 2 - 1) * 2.1]
        end
        # Derivatives with respect to the moduli, first and second order.
        a = randn(rng, 4, 4)
        energy(x) = Tens(a) ⊡ (TensISO{4}(x[1], x[2]) ⊡ Tens(a))
        sa = (a + a') / 2
        g = ForwardDiff.gradient(energy, [3.0, 2.0])
        @test g ≈ [tr(a)^2 / 4, sum(abs2, sa) - tr(a)^2 / 4]
        @test ForwardDiff.hessian(x -> energy(x)^2, [3.0, 2.0]) ≈ 2 * g * g'
        # With symbols.
        α, β = symbols("α β", positive = true)
        Lˢ = TensISO{4}(α, β)
        e = Tens([symbols("ε$(min(i, j))$(max(i, j))", real = true) for i in 1:4, j in 1:4])
        σ = Lˢ ⊡ e
        @test σ isa AbstractTens{2, 4}
        @test simplify(tr(σ) - α * tr(e)) == 0
        @test simplify(σ[1, 2] - β * e[1, 2]) == 0
        @test simplify(Lˢ ⊙ Lˢ - (α^2 + 9β^2)) == 0
    end

    @testsection "isotropic symmetry basis in dimension d" begin
        for d in (4, 5)
            n = d * (d + 1) ÷ 2
            L = TensISO{d}(3.0, 2.0)
            Q = ada_inferred_basis(L)
            @test Q isa SMatrix{n, n, Float64}
            @test Q' * Q ≈ I
            @test Q[:, 1] ≈ mandel(tens_Id2(Val(d), Val(Float64))) / sqrt(d)
            @test Q' * mandel(L) * Q ≈ Diagonal([3.0; fill(2.0, n - 1)])
            layout = ada_inferred_layout(L)
            @test layout == ((SVector(1),), ntuple(i -> SVector(i + 1), n - 1))
            @test symmetry_matrix(L, symmetry_blocks(L)) ≈ mandel(L)
            # The blocks of any matrix: the projections on 𝕁 and on 𝕂, read on the first copy.
            M = mandel(Tens(ada_iso_array(1.7, 0.3, d)))
            b = symmetry_blocks(L, M)
            @test b[1][1] ≈ 1.7 && b[2][1] ≈ 0.3
            @test ForwardDiff.derivative(x -> symmetry_blocks(L, mandel(TensISO{d}(x, 2.0)))[1][1], 3.0) ≈ 1
        end
        # In the plane and in space the general basis is the one written out.
        @test TensND._iso_mandel_basis(Float64, Val(2)) ≈ symmetry_basis(TensISO{2}(3.0, 2.0))
        @test TensND._iso_mandel_basis(Float64, Val(3)) ≈ symmetry_basis(TensISO{3}(3.0, 2.0))
        Qb = TensND._iso_mandel_basis(BigFloat, Val(4))
        @test eltype(Qb) === BigFloat
        @test norm(Qb' * Qb - I) < 1.0e-70
    end

    @testsection "random generic tensors" begin
        for d in (4, 5)
            n = d * (d + 1) ÷ 2
            a = rand(rng, Tens{2, d})
            @test a isa AbstractTens{2, d, Float64}
            @test components(a) == permutedims(components(a))
            @test rand(rng, Tens{2, d, Float32}) isa AbstractTens{2, d, Float32}
            g = rand(rng, Tens{2, d}; symmetry = Val(:none))
            @test components(g) != permutedims(components(g))
            p = rand(rng, Tens{2, d}; definite = true)
            @test all(>(0), eigvals(Symmetric(components(p))))
            A = rand(rng, Tens{4, d})
            @test A isa AbstractTens{4, d, Float64}
            @test size(mandel(A)) == (n, n)
            @test mandel(A) ≈ mandel(A)'
            @test all(>(0), eigvals(Symmetric(mandel(rand(rng, Tens{4, d}; definite = true)))))
            B = rand(rng, Tens{4, d}; symmetry = Val(:minor))
            @test components(B) ≈ permutedims(components(B), (2, 1, 4, 3))
            @test !(mandel(B) ≈ mandel(B)')
            C = rand(rng, Tens{4, d}; symmetry = Val(:none))
            @test size(components(C)) == (d, d, d, d)
            @test !(components(C) ≈ permutedims(components(C), (2, 1, 3, 4)))
            @test_throws ArgumentError rand(rng, Tens{2, d}; symmetry = Val(:none), definite = true)
        end
        # Up to dimension 3 the components stay in Tensors.jl.
        @test components(rand(rng, Tens{2, 3})) isa SymmetricTensor{2, 3, Float64}
        @test components(rand(rng, Tens{2, 2}; symmetry = Val(:none))) isa Tensor{2, 2, Float64}
        @test components(rand(rng, Tens{4, 3}; symmetry = Val(:none))) isa Tensor{4, 3, Float64}
    end

    @testsection "vectors of the canonical basis" begin
        for d in (4, 5)
            e = ntuple(i -> 𝐞(i, d, Float64), d)
            @test all(v -> v isa AbstractTens{1, d, Float64}, e)
            @test [e[i] ⋅ e[j] for i in 1:d, j in 1:d] == I
            @test components(𝐞(Val(2), Val(d), Val(Float64))) == [j == 2 for j in 1:d]
            @test eltype(𝐞(1, d)) <: Sym                       # the default number type of the session
            @test sum(i * e[i] for i in 1:d) == Tens(collect(1.0:d))
            coords, vectors, ℬ = init_cartesian(d)
            @test coords == ntuple(i -> symbols("x$i", real = true), d)
            @test length(vectors) == d && ℬ isa CanonicalBasis{d}
            @test init_cartesian(Val(d)) == init_cartesian(d)
        end
        @test components(𝐞(1, 3, Float64)) isa Vec{3, Float64}
        @test components(𝐞(2, 2, Float64)) isa Vec{2, Float64}
        # Without a symbolic package the default coordinates are refused.
        @test_throws ArgumentError TensND._default_cartesian_coords(Val(4), Float64)
    end

    @testsection "Cartesian coordinate system in dimension 4, with symbols" begin
        CS = coorsys_cartesian(Val(4))
        x = coordinates(CS)
        @test x == ntuple(i -> symbols("x$i", real = true), 4)
        @test all(isone, lame_coefficients(CS))
        f = x[1]^2 * x[4] + x[2] * x[3]^3 + sin(x[1] * x[2])
        ∂(g, i) = diff(g, x[i])
        @test all(i -> simplify(grad(f, CS)[i] - ∂(f, i)) == 0, 1:4)
        @test simplify(laplacian(f, CS) - sum(∂(∂(f, i), i) for i in 1:4)) == 0
        H = hess(f, CS)
        @test all(simplify(H[i, j] - ∂(∂(f, i), j)) == 0 for i in 1:4, j in 1:4)
        𝐞ᵢ = unit_vectors(CS)
        u = ntuple(i -> x[i]^2 * x[mod1(i + 1, 4)], 4)
        𝐮 = sum(u[i] * 𝐞ᵢ[i] for i in 1:4)
        G = grad(𝐮, CS)
        @test all(simplify(G[i, j] - ∂(u[i], j)) == 0 for i in 1:4, j in 1:4)
        E = symgrad(𝐮, CS)
        @test all(simplify(E[i, j] - (∂(u[i], j) + ∂(u[j], i)) / 2) == 0 for i in 1:4, j in 1:4)
        @test simplify(divergence(𝐮, CS) - sum(∂(u[i], i) for i in 1:4)) == 0
        # The plane, by its dimension or by its coordinates.
        @test coordinates(coorsys_cartesian(Val(2))) == symbols("x y", real = true)
        @test coordinates(coorsys_cartesian(Val(3))) == coordinates(coorsys_cartesian())
    end

    @testsection "Pointwise Cartesian coordinate system in any dimension" begin
        for d in (2, 4)
            CS = coorsys_cartesian(PointwiseGeometry, Val(d))
            @test CS isa CoordinateSystem{d, Float64}
            x₀ = collect(1.0:d) ./ 3
            f(x) = x[1]^2 * x[d] + sin(x[1] * x[2])
            ∇f = ForwardDiff.gradient(f, x₀)
            @test components(grad(f, CS)(x₀)) ≈ ∇f
            @test laplacian(f, CS)(x₀) ≈ tr(ForwardDiff.hessian(f, x₀))
            @test components(hess(f, CS)(x₀)) ≈ ForwardDiff.hessian(f, x₀)
            u(x) = [x[i]^2 * x[mod1(i + 1, d)] for i in 1:d]
            J = ForwardDiff.jacobian(u, x₀)
            @test components(grad(u, CS)(x₀)) ≈ J
            @test components(symgrad(u, CS)(x₀)) ≈ (J + J') / 2
            @test divergence(u, CS)(x₀) ≈ tr(J)
            # A derivative with respect to a parameter of the field, through the operator.
            @test ForwardDiff.derivative(p -> laplacian(x -> p * x[1]^2 * x[d], CS)(x₀), 1.5) ≈ 2 * x₀[d]
        end
        @test coorsys_cartesian(PointwiseGeometry, Val(2), Float32) isa CoordinateSystem{2, Float32}
        # Without a dimension the system is three-dimensional.
        CS₃ = coorsys_cartesian(PointwiseGeometry)
        @test CS₃ isa CoordinateSystem{3, Float64}
        g(x) = x[1] * x[2]^2 * x[3]^3
        @test components(grad(g, CS₃)([1.0, 2.0, 3.0])) == components(grad(g, coorsys_cartesian(PointwiseGeometry, Val(3)))([1.0, 2.0, 3.0]))
        @test components(grad(g, CS₃)([1.0, 2.0, 3.0])) ≈ [108.0, 108.0, 108.0]
    end
end

# One meaning of `transpose` at order 4, whatever holds the tensor: the major
# transpose, that of the Kelvin-Mandel matrix. Each structured class is compared
# with its own full form, in a basis drawn at random.
@testsection "Transposes at order 4: one meaning on every type" begin
    rng = Xoshiro(ADA_SEED + 1)
    major(t) = permutedims(canonical_components(t), (3, 4, 1, 2))
    minor(t) = permutedims(canonical_components(t), (2, 1, 4, 3))
    n = random_basis(rng, Val(3))
    classes = (
        TensISO{3}(3.0, 2.0),
        TensCubic(1.0 + rand(rng), 2.0 + rand(rng), 3.0 + rand(rng), n),
        TensTI{4}((1 .+ rand(rng, 5))..., n[:, 3]),
        TensTI{4}((1 .+ rand(rng, 6))..., n[:, 3]),
        TensTI{4}((1 .+ rand(rng, 8))..., n[:, 3]),
        TensOrtho(Tuple(1 .+ rand(rng, 9))..., n),
        TensOrtho(Tuple(1 .+ rand(rng, 12))..., n),
        TensIdentity{4, 3}(2.0),
        TensIdentity{4, 3}(2.0, Val(:full)),
        TensZero{4, 3, Float64}(),
    )
    for A in classes
        @test canonical_components(transpose(A)) ≈ major(A)
        @test majortranspose(A) == transpose(A)
        @test canonical_components(minortranspose(A)) ≈ minor(A)
        @test minortranspose(A) === A
        @test transpose(transpose(A)) == A
        # The full form of the same tensor transposes to the same tensor.
        F = Tens(canonical_components(A))
        @test canonical_components(transpose(F)) ≈ major(A)
    end
    # The transpose of the linear map ε ↦ A ⊡ ε: (Aᵀ ⊡ a) ⊡ b = a ⊡ (A ⊡ b),
    # on a tensor without any symmetry, in a rotated basis.
    A = Tens(randn(rng, 3, 3, 3, 3), n)
    a, b = Tens(randn(rng, 3, 3), n), Tens(randn(rng, 3, 3))
    @test (transpose(A) ⊡ a) ⊡ b ≈ a ⊡ (A ⊡ b)
    @test A' == transpose(A)
    # And of its Kelvin-Mandel matrix, on a tensor with the minor symmetries.
    C = TensTI{4}((1 .+ rand(rng, 6))..., n[:, 3])
    @test operator_matrix(transpose(C)) ≈ transpose(operator_matrix(C))
    @test operator_matrix(transpose(Tens(canonical_components(C)))) ≈ transpose(operator_matrix(C))
    # Dual numbers and symbols: a transpose only moves components.
    d = ForwardDiff.derivative(x -> canonical_components(transpose(Tens(x .* canonical_components(C)))), 0.7)
    @test d ≈ major(C)
    s = [symbols("s$i$j$k$l", real = true) for i in 1:2, j in 1:2, k in 1:2, l in 1:2]
    @test components(transpose(Tens(s))) == permutedims(s, (3, 4, 1, 2))
    @test components(minortranspose(Tens(s))) == permutedims(s, (2, 1, 4, 3))
    # The plane classes.
    for A in (TensOrtho(Tuple(1 .+ rand(rng, 4))..., random_basis(rng, Val(2))), TensOrtho(Tuple(1 .+ rand(rng, 5))..., random_basis(rng, Val(2))))
        @test canonical_components(transpose(A)) ≈ major(A)
        @test minortranspose(A) === A
        @test majortranspose(A) == transpose(A)
    end
end
