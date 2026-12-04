@testsection "Bases" begin
    for T in (Sym, Float64)
        @testsection "type $T" begin
            sq2 = √T(2)
            v = T[1 0 0; 0 1 0; 0 1 1]
            bv = Basis(v)
            @test eltype(bv) == T
            @test basis_vectors(bv) == T[1 0 0; 0 1 0; 0 1 1]
            @test basis_vectors(bv, :cont) == T[1 0 0; 0 1 -1; 0 0 1]
            @test metric(bv) == T[1 0 0; 0 2 1; 0 1 1]
            @test metric(bv, :cont) == bv.gⁱʲ == T[1 0 0; 0 1 -1; 0 -1 2]
            @test isone(basis_vectors(bv, :cont)' * basis_vectors(bv, :cov))
            @test isone(metric(bv, :cont)' * metric(bv, :cov))
            @test !isorthogonal(bv)

            bw = Basis(basis_vectors(bv, :cont), :cont)
            @test eltype(bw) == T
            @test basis_vectors(bw) == T[1 0 0; 0 1 0; 0 1 1]
            @test basis_vectors(bw, :cont) == T[1 0 0; 0 1 -1; 0 0 1]
            @test metric(bw) == T[1 0 0; 0 2 1; 0 1 1]
            @test metric(bw, :cont) == T[1 0 0; 0 1 -1; 0 -1 2]
            @test isone(basis_vectors(bw, :cont)' * basis_vectors(bw, :cov))
            @test isone(metric(bw, :cont)' * metric(bw, :cov))
            @test !isorthogonal(bw)

            nb = normalize(bv)
            @test opequal(basis_vectors(nb), basis_vectors(nb, :cov))
            @test opequal(basis_vectors(nb), T[1 0 0; 0 sq2 / 2 0; 0 sq2 / 2 1])
            θ, ϕ, ψ = T == Sym ? symbols("θ, ϕ, ψ", real = true) : rand(T, 3)
            br = Basis(θ, ϕ, ψ)
            @test br isa RotatedBasis
            @test opequal(metric(br), 1I)
            @test opequal(basis_vectors(br, :cont), basis_vectors(br, :cov))
            if T == Sym
                @test angles(br) == (θ = θ, ϕ = ϕ, ψ = ψ)
            else
                angbr = angles(br)
                @test angbr.θ ≈ θ && angbr.ϕ ≈ ϕ && angbr.ψ ≈ ψ
                angbr = angles(Array(br))
                @test angbr.θ ≈ θ && angbr.ϕ ≈ ϕ && angbr.ψ ≈ ψ
            end
            λ = T == Sym ? [symbols("λ$i", real = true) for i in 1:dimension(br)] : rand(dimension(br))
            e = basis_vectors(br, :cov) .* λ'
            bo = Basis(e)
            @test bo isa OrthogonalBasis
            @test bo isa AllOrthogonalBasis

            br = Basis(θ)
            @test opequal(metric(br), 1I)
            @test opequal(basis_vectors(br, :cont), basis_vectors(br, :cov))
            if T == Sym
                @test angles(br) == (θ = θ,)
            else
                @test angles(br).θ ≈ θ
                @test angles(Array(br)).θ ≈ θ
            end
            λ = T == Sym ? [symbols("λ$i", real = true) for i in 1:dimension(br)] : rand(dimension(br))
            e = basis_vectors(br, :cov) .* λ'
            bo = Basis(e)
            @test bo isa OrthogonalBasis
            @test bo isa AllOrthogonalBasis

            b2 = Basis(zero(T))
            @test b2 isa CanonicalBasis
            @test dimension(b2) == 2
            b3 = Basis(zero(T), zero(T), zero(T))
            @test b3 isa CanonicalBasis
            @test dimension(b3) == 3

            if T ≠ Sym
                # General (non-orthogonal) basis built from a random invertible
                # matrix.  Note the duality relations are only satisfied up to
                # rounding here, unlike the exact integer basis `bv` above, so
                # compare with `≈` rather than `isone`.
                v = rand(T, 3, 3)
                while det(v) ≈ 0
                    v = rand(T, 3, 3)
                end
                bvr = Basis(v)
                @test eltype(bvr) == T
                @test !isorthogonal(bvr)
                @test basis_vectors(bvr, :cont)' * basis_vectors(bvr, :cov) ≈ 1I
                @test metric(bvr, :cont)' * metric(bvr, :cov) ≈ 1I
                @test Array(basis_vectors(bvr, :cov)) ≈ v
            end

        end
    end
end

@testsection "Bases from integer angles" begin
    # A rotated basis took the element type of its angles, which integer
    # angles cannot hold — their cosines are floating-point — so building one
    # threw `InexactError`. It now takes the type of the rotation.
    @test RotatedBasis(1, 0, 0) isa RotatedBasis{3, Float64}
    @test basis_vectors(RotatedBasis(1, 2, 3), :cov) == basis_vectors(RotatedBasis(1.0, 2.0, 3.0), :cov)
    @test RotatedBasis(1) isa RotatedBasis{2, Float64}
    @test basis_vectors(RotatedBasis(1), :cov) == basis_vectors(RotatedBasis(1.0), :cov)
    @test RotatedBasis(0, 0, 0) isa CanonicalBasis
    # From an orthogonal matrix, in any dimension: 2 and 3 by a branch, the
    # others by a dispatch on the size.
    for d in 2:4
        Q = Matrix(qr(Float64[i == j ? 2 : i + 2j for i in 1:d, j in 1:d]).Q)
        ℬ = RotatedBasis(Q)
        @test ℬ isa RotatedBasis{d, Float64}
        @test basis_vectors(ℬ, :cov) == Q
        @test RotatedBasis(Matrix(1.0I, d, d)) isa CanonicalBasis{d, Float64}
    end
end

@testsection "A variance is :cov or :cont" begin
    ℬ = RotatedBasis(0.3, 0.2, 0.1)
    @test basis_vectors(ℬ, :cov) == basis_vectors(ℬ, Val(:cov))
    @test_throws ArgumentError basis_vectors(ℬ, :covariant)
    @test_throws ArgumentError metric(ℬ, :foo)
    # Every function taking a variance as a `Symbol` reads it through the same
    # bridge, so a wrong one says so instead of failing to find a `Val` method.
    @test Basis(Matrix(ℬ), :cont) == Basis(Matrix(ℬ), Val(:cont))
    @test_throws ArgumentError Basis(ℬ, :foo)
    @test tens_basis(ℬ, 2, :cont) == tens_basis(ℬ, 2, Val(:cont))
    @test tens_basis(ℬ, :cont) == tens_basis(ℬ, Val(:cont))
    @test length(tens_basis(ℬ)) == 3
    @test_throws ArgumentError tens_basis(ℬ, :foo)
    @test TensND.strvecbasis(ℬ, 2, :cont) == "𝐞²"
    @test TensND.strvecbasis(ℬ, "θ", :cov; vec = "𝐚") == "𝐚" * TensND.subscriptchar("θ")
    @test_throws ArgumentError TensND.strvecbasis(ℬ, 1, :foo)
end

@testsection "Basis vectors are inferred" begin
    # `tens_basis` builds its components with their static size: from a
    # `Vector`, the type of every basis vector was decided at run time. The
    # reference is the column of `basis_vectors`, the vectors the basis stores.
    ℬ = Basis([1.0 0 0; 0 1 0; 0 1 1])
    for i in 1:3, var in (:cov, :cont)
        e = @inferred tens_basis(ℬ, i, Val(var))
        @test components(e) isa Vec{3, Float64}
        @test canonical_components(e) == basis_vectors(ℬ, var)[:, i]
    end
    e = @inferred tens_basis(RotatedBasis(0.3), 2)
    @test canonical_components(e) ≈ basis_vectors(RotatedBasis(0.3))[:, 2]
    @test (@inferred tens_basis(CanonicalBasis{3, Float64}(), 1)) == Tens(Vec{3}((1.0, 0.0, 0.0)))
    # Above dimension 3 the components stay a `Vector`, as `tensor_or_array`
    # keeps them (whose storage it then decides at run time).
    ℬ₄ = Basis(Matrix(1.0I, 4, 4) + [0 0 0 0; 0 0 0 0; 0 1 0 0; 0 0 0 0])
    e₄ = tens_basis(ℬ₄, 2)
    @test components(e₄) isa Vector{Float64}
    @test canonical_components(e₄) == basis_vectors(ℬ₄)[:, 2]
end

@testsection "Bases from contravariant vectors" begin
    @test Basis(Matrix(1.0I, 3, 3), :cont) isa CanonicalBasis
    # Orthogonal columns of lengths 1, 4 and 2: an orthogonal basis whose
    # covariant vectors are the duals of the given ones.
    M = [1.0 0.0 0.0; 0.0 0.0 -2.0; 0.0 4.0 0.0]
    ℬ = Basis(M, :cont)
    @test ℬ isa OrthogonalBasis
    @test basis_vectors(ℬ, :cont) ≈ M
    @test transpose(basis_vectors(ℬ, :cov)) * basis_vectors(ℬ, :cont) ≈ I
    # Unit scale factors leave the orthonormal frame itself.
    R = Basis(π / 6, π / 4, π / 3)
    @test OrthogonalBasis(R, [1.0, 1.0, 1.0]) isa RotatedBasis
    @test Matrix(OrthogonalBasis(R, [1.0, 1.0, 1.0])) ≈ Matrix(R)
    @test TensND.strvecbasis(ℬ, 2, :cov) == "𝐞₂"
    @test TensND.subscriptnumber(-12) == "₋₁₂"
end
