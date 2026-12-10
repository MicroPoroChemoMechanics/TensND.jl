# =============================================================================
#  test_tensor_products.jl — the outer products, pinned against their definition.
#
#  `otimes`, `otimesu`, `otimesl` and `sotimes` on `AbstractArray` contract
#  nothing — their output indices are the union of the input indices — so they
#  are single broadcasts, and all that can go wrong is how elements are placed:
#  a wrong placement is a silent numerical error, not an exception.
#
#  Two independent references:
#
#  1. the **definition** written out as explicit loops, which owes nothing to
#     any implementation;
#  2. **algebraic identities** the products must satisfy whatever the code.
#
#  And, deliberately, coverage over the *types the callers actually pass*.
#  A regression once reached the documentation build — `transpose` of a
#  `Tensors.Vec` is discontinued upstream — through every array-based check and
#  the whole suite, because nothing here exercised a first-order `Tensors`
#  operand. That gap is the reason for the "Tensors element types" section.
# =============================================================================

# ── Reference 1: the definitions, as explicit loops ──────────────────────────
#
# `out[…] = t1[…] * t2[…]` with each operand's m-th index at output position
# `ec[m]`. Nothing clever: this is the specification.

function _ref_placed(t1, t2, ec1, ec2)
    n = length(ec1) + length(ec2)
    sz = ntuple(n) do k
        m = findfirst(isequal(k), ec1)
        m === nothing ? size(t2, findfirst(isequal(k), ec2)) : size(t1, m)
    end
    out = Array{promote_type(eltype(t1), eltype(t2))}(undef, sz)
    for I in CartesianIndices(out)
        i1 = ntuple(m -> I[ec1[m]], length(ec1))
        i2 = ntuple(m -> I[ec2[m]], length(ec2))
        out[I] = t1[i1...] * t2[i2...]
    end
    return out
end

_ec_otimes(o1, o2) = (ntuple(i -> i, o1), ntuple(i -> o1 + i, o2))
_ec_otimesu(o1, o2) = ((ntuple(i -> i, o1 - 1)..., o1 + 1), (o1, ntuple(i -> o1 + 1 + i, o2 - 1)...))
_ec_otimesl(o1, o2) = ((ntuple(i -> i, o1 - 1)..., o1 + 2), (o1, o1 + 1, ntuple(i -> o1 + 2 + i, o2 - 2)...))

_ref_otimes(a, b) = _ref_placed(a, b, _ec_otimes(ndims(a), ndims(b))...)
_ref_otimesu(a, b) = _ref_placed(a, b, _ec_otimesu(ndims(a), ndims(b))...)
_ref_otimesl(a, b) = _ref_placed(a, b, _ec_otimesl(ndims(a), ndims(b))...)
_ref_sotimes(a, b) = (_ref_otimes(a, b) .+ _ref_otimesu(a, b)) ./ 2

@testsection "Tensor products (otimes family)" begin

    @testset "the convention, spelled out for order 2 ⊗ 2" begin
        # The four products differ only in which index of which operand goes
        # where. Writing that out once, by hand, is what stops a refactor from
        # silently permuting them.
        a = rand(3, 3)
        b = rand(3, 3)
        o, u, l = otimes(a, b), otimesu(a, b), otimesl(a, b)
        s = TensND.sotimes(a, b)
        for i in 1:3, j in 1:3, k in 1:3, m in 1:3
            @test o[i, j, k, m] == a[i, j] * b[k, m]
            @test u[i, j, k, m] == a[i, k] * b[j, m]
            @test l[i, j, k, m] == a[i, m] * b[j, k]
            @test s[i, j, k, m] == (a[i, j] * b[k, m] + a[i, k] * b[j, m]) / 2
        end
    end

    @testset "against the definition, over shapes and orders" begin
        shapes = (
            ((3, 3), (3, 3)), ((2, 2), (2, 2)), ((4, 4), (4, 4)),
            ((2, 3), (3, 2)), ((3, 3), (3, 3, 3)), ((3, 3, 3), (3, 3)),
            ((3, 3, 3), (3, 3, 3)), ((2, 3, 4), (4, 3)),
        )
        for (s1, s2) in shapes
            a = rand(s1...)
            b = rand(s2...)
            # `===` and not `≈`: the rewrite must not even reassociate, it
            # places the same products in the same order.
            @test all(otimes(a, b) .=== _ref_otimes(a, b))
            @test all(otimesu(a, b) .=== _ref_otimesu(a, b))
            @test all(otimesl(a, b) .=== _ref_otimesl(a, b))
            @test TensND.sotimes(a, b) ≈ _ref_sotimes(a, b)
            @test size(otimes(a, b)) == (s1..., s2...)
        end

        # `otimes` and `otimesu` also accept a first-order second operand;
        # `otimesl` needs two indices there to displace.
        for (s1, s2) in (((3, 3), (3,)), ((3, 3, 3), (3,)), ((3,), (3,)))
            a = rand(s1...)
            b = rand(s2...)
            @test all(otimes(a, b) .=== _ref_otimes(a, b))
            @test all(otimesu(a, b) .=== _ref_otimesu(a, b))
        end
    end

    @testset "Tensors element types — the first-order operand" begin
        # This is the case that once broke the documentation build while
        # every array-based test stayed green: `transpose` of a `Tensors.Vec`
        # is discontinued upstream, so an implementation that transposed raised
        # here and nowhere else.
        v2 = Tensors.Vec{2}((1.0, 2.0))
        v3 = Tensors.Vec{3}((1.0, 2.0, 3.0))
        t2 = Tensors.Tensor{2, 3}((i, j) -> 1.0i + 3.0j)
        s2 = Tensors.SymmetricTensor{2, 3}((i, j) -> 1.0i + 1.0j)
        arr = rand(3, 3)

        for (x, y) in (
                (v2, v2), (v3, v3), (t2, t2), (s2, s2),
                (arr, v3), (v3, arr), (t2, arr),
            )
            p = otimes(x, y)
            @test size(p) == (size(x)..., size(y)...)
            for I in CartesianIndices(p)
                i1 = ntuple(m -> I[m], ndims(x))
                i2 = ntuple(m -> I[ndims(x) + m], ndims(y))
                @test p[I] ≈ x[i1...] * y[i2...]
            end
        end

        # …and the interleaving products on second-order Tensors arrays.
        for (x, y) in ((t2, t2), (t2, arr), (arr, t2))
            @test otimesu(x, y) ≈ _ref_otimesu(collect(x), collect(y))
            @test otimesl(x, y) ≈ _ref_otimesl(collect(x), collect(y))
        end

        # `sotimes` of two second-order Tensors arrays has a method of its own,
        # which used to raise `UndefVarError` — and every order-2 `Tens`
        # stores such an array, so `S ⊗ˢ S` raised as well. The result of two
        # symmetric operands is not minor-symmetric in general, hence a full
        # `Tensor`, with the same products in the same order as the array
        # method: equal to the bit.
        for (x, y) in ((t2, t2), (s2, s2), (t2, s2), (s2, t2))
            p = TensND.sotimes(x, y)
            @test p isa Tensors.Tensor{4, 3}
            @test all(collect(p) .=== TensND.sotimes(collect(x), collect(y)))
            @test collect(p) ≈ _ref_sotimes(collect(x), collect(y))
        end
        S = Tens(collect(s2))
        @test components(S) isa Tensors.SymmetricTensor{2, 3}
        @test all(collect(components(S ⊗ˢ S)) .=== TensND.sotimes(collect(s2), collect(s2)))
    end

    @testset "exact and generic element types" begin
        # Rational arithmetic is exact, so any misplacement shows as an exact
        # inequality rather than as a tolerance question.
        a = [1 // 2 1 // 3; 1 // 5 1 // 7]
        b = [2 // 3 3 // 5; 5 // 7 7 // 11]
        @test all(otimes(a, b) .== _ref_otimes(a, b))
        @test all(otimesu(a, b) .== _ref_otimesu(a, b))
        @test all(otimesl(a, b) .== _ref_otimesl(a, b))
        @test eltype(otimes(a, b)) <: Rational

        # Integers must not be silently promoted to Float64.
        ai = [1 2; 3 4]
        bi = [5 6; 7 8]
        @test eltype(otimes(ai, bi)) === Int
        @test all(otimesu(ai, bi) .== _ref_otimesu(ai, bi))

        # Forward-mode duals must survive: these products sit under every
        # sensitivity computation in MeanFieldHomogenization.
        d = ForwardDiff.Dual(2.0, 1.0)
        ad = fill(d, 2, 2)
        bd = rand(2, 2)
        pd = otimes(ad, bd)
        @test eltype(pd) <: ForwardDiff.Dual
        @test ForwardDiff.value(pd[1, 1, 1, 1]) ≈ 2.0 * bd[1, 1]
        @test ForwardDiff.partials(pd[1, 1, 1, 1], 1) ≈ bd[1, 1]
        @test all(otimesu(ad, bd) .≈ _ref_otimesu(ad, bd))

        # And symbolic elements, where no BLAS path could ever be taken.
        @syms x::real y::real
        as = [x 0; 0 y]
        bs = [y x; x y]
        @test simplify(otimes(as, bs)[1, 1, 1, 2] - x * x) == 0
        @test simplify(otimesu(as, bs)[1, 1, 1, 2] - x * x) == 0
        # `sotimes` divides by 2 rather than multiplying by 0.5, which keeps a
        # symbolic result readable; both are bit-identical in Float64.
        @test simplify(TensND.sotimes(as, bs)[1, 1, 1, 1] - x * y) == 0
    end

    @testset "algebraic identities" begin
        𝟏 = Matrix(1.0I, 3, 3)
        m = [1.0 0.4 0.2; 0.1 2.0 0.3; 0.5 0.6 3.0]     # deliberately not symmetric

        # Documented in the `otimesu` docstring: 𝟏 ⊠ 𝟏 is the identity of ALL
        # order-2 tensors, where ⊠ˢ gives the identity of the symmetric ones.
        @test (𝟏 ⊠ 𝟏) ⊡ m ≈ m
        @test (𝟏 ⊠ˢ 𝟏) ⊡ m ≈ (m + m') / 2

        # Also documented: ⊠ inverts termwise, unlike its symmetrized partner.
        a = rand(3, 3) + 3I
        b = rand(3, 3) + 3I
        @test (a ⊠ b) ⊡ (inv(a) ⊠ inv(b)) ≈ 𝟏 ⊠ 𝟏

        # The symmetrized product of two vectors is symmetric by construction.
        u = Tensors.Vec{3}((1.0, 2.0, 3.0))
        w = Tensors.Vec{3}((4.0, 5.0, 6.0))
        su = TensND.sotimes(u, w)
        @test su ≈ (otimes(u, w) + otimes(w, u)) / 2
        @test su[1, 2] ≈ su[2, 1]

        # ⊠ and ⊠ˡ differ by a transposition of the second operand's indices.
        x = rand(3, 3)
        y = rand(3, 3)
        @test otimesl(x, y) ≈ permutedims(otimesu(x, y), (1, 2, 4, 3))
    end

    @testset "no allocation beyond the result" begin
        # The rewrite's point: one broadcast, one array. A future change that
        # reintroduces an intermediate shows up here rather than in a profile.
        a = rand(3, 3)
        b = rand(3, 3)
        result_bytes = sizeof(Float64) * 81
        for f in (otimes, otimesu, otimesl)
            @test (@allocated f(a, b)) < 3 * result_bytes
        end
        # `sotimes` sums two placements; still a single output array.
        @test (@allocated TensND.sotimes(a, b)) < 3 * result_bytes
    end
end

# =============================================================================
#  best_sym_tens: restricting `proj` must not change the answers it does give.
#
#  The candidate axis and frame are now derived only when `proj` asks for the
#  symmetry that reads them, and from the array already materialized rather
#  than from two fresh copies. Laziness that changed a result would be a silent
#  behavior change, so the restricted calls are compared with the full one.
#
#  Note the nesting ISO ⊂ TI ⊂ ORTHO: an isotropic tensor is also transversely
#  isotropic, so restricting `proj` legitimately changes *which* symmetry is
#  reported. What must not change are the numbers for a given symmetry.
# =============================================================================

@testsection "best_sym_tens — restricting proj" begin
    Ciso = TensISO{3}(3 * 10.0, 2 * 4.0)
    Cti = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, [0.0, 0.0, 1.0])

    @testset "the most restrictive symmetry wins when all are offered" begin
        @test best_sym_tens(Ciso)[4] === :ISO
        @test best_sym_tens(Cti)[4] === :TI
    end

    @testset "a restricted proj gives the same numbers for that symmetry" begin
        for C in (Ciso, Cti), sym in (:TI, :ORTHO)
            # Both tensors are at least TI, so TI and ORTHO always fit.
            r = best_sym_tens(C; proj = (sym,))
            @test r[4] === sym
            @test r[3] < 1.0e-12
            # Asking for the same symmetry twice must be deterministic, which
            # is what the lazy candidate could have broken.
            r2 = best_sym_tens(C; proj = (sym,))
            @test r[1] ≈ r2[1]
            @test r[2] == r2[2]
            @test r[3] == r2[3]
        end
        # An isotropic tensor is isotropic; a TI one is not.
        @test best_sym_tens(Ciso; proj = (:ISO,))[4] === :ISO
        @test best_sym_tens(Cti; proj = (:ISO,))[4] === :ANISO
    end

    @testset "the full call agrees with the restricted one it selected" begin
        for C in (Ciso, Cti)
            full = best_sym_tens(C)
            restricted = best_sym_tens(C; proj = (full[4],))
            @test restricted[4] === full[4]
            @test restricted[1] ≈ full[1]
            @test restricted[3] ≈ full[3]
        end
    end
end

# =============================================================================
#  Arbitrary orders, and variance.
#
#  TensND is an N-dimensional package: these products must work for any pair of
#  orders. The broadcast that computes them relies on a property that has to
#  hold at every order, that both index lists are increasing, so that neither
#  operand's own axes need reordering; that property is checked here rather
#  than assumed.
#
#  The contraction paths (`contract`, `dcontract`, `dotdot`, `qcontract`) are
#  exercised too.
# =============================================================================

@testsection "Arbitrary orders and variance" begin

    @testset "outer products at every order pair" begin
        # Dense coverage at dim 3, where the arrays stay small.
        for o1 in 1:5, o2 in 1:5
            o1 + o2 > 8 && continue
            a = rand(ntuple(_ -> 3, o1)...)
            b = rand(ntuple(_ -> 3, o2)...)

            @test all(otimes(a, b) .=== _ref_placed(a, b, _ec_otimes(o1, o2)...))
            @test all(otimesu(a, b) .=== _ref_placed(a, b, _ec_otimesu(o1, o2)...))
            @test ndims(otimes(a, b)) == o1 + o2
            if o2 ≥ 2                         # otimesl needs two indices to displace
                @test all(otimesl(a, b) .=== _ref_placed(a, b, _ec_otimesl(o1, o2)...))
            end
        end
    end

    @testset "high orders, and lopsided splits" begin
        # There is no order limit in the implementation — `ntuple(…, Val(n))`
        # and singleton axes are generic, and the products were checked by hand
        # up to 9 ⊗ 9. What bounds this test is array size and run time, not
        # the code: a handful of representative cases at dim 2, including the
        # lopsided splits that push the interleaved lists to their extremes,
        # where an off-by-one in `otimesu`/`otimesl` would show first. Raise
        # these if you ever need the reassurance; nothing in the code cares.
        for (o1, o2) in ((1, 9), (9, 1), (2, 8))
            a = rand(ntuple(_ -> 2, o1)...)
            b = rand(ntuple(_ -> 2, o2)...)

            @test all(otimes(a, b) .=== _ref_placed(a, b, _ec_otimes(o1, o2)...))
            @test all(otimesu(a, b) .=== _ref_placed(a, b, _ec_otimesu(o1, o2)...))
            @test ndims(otimes(a, b)) == o1 + o2
            o2 ≥ 2 && @test all(otimesl(a, b) .=== _ref_placed(a, b, _ec_otimesl(o1, o2)...))
        end
    end

    @testset "the index lists stay increasing at every order" begin
        # What lets the products be a single broadcast: neither operand needs
        # its own axes reordered, only singleton axes inserted. This is a
        # statement about index arithmetic alone, so it is checked well beyond
        # the orders exercised numerically — sampled rather than exhaustive,
        # since it costs a test each.
        increasing(t) = all(t[i] < t[i + 1] for i in 1:(length(t) - 1))
        for o1 in (1, 2, 3, 5, 8, 13, 20), o2 in (1, 2, 3, 5, 8, 13, 20)
            @test all(increasing, _ec_otimes(o1, o2))
            @test all(increasing, _ec_otimesu(o1, o2))
            # The two lists must also cover the output positions exactly once.
            u1, u2 = _ec_otimesu(o1, o2)
            @test sort(collect((u1..., u2...))) == collect(1:(o1 + o2))
            if o2 ≥ 2
                @test all(increasing, _ec_otimesl(o1, o2))
                l1, l2 = _ec_otimesl(o1, o2)
                @test sort(collect((l1..., l2...))) == collect(1:(o1 + o2))
            end
        end
    end

    @testset "contractions still reduce the order correctly" begin
        for (o1, o2) in ((5, 3), (3, 5), (4, 2), (2, 4), (5, 2), (3, 3), (4, 4))
            a = rand(ntuple(_ -> 3, o1)...)
            b = rand(ntuple(_ -> 3, o2)...)
            @test ndims(dcontract(a, b)) == o1 + o2 - 4
        end
        @test ndims(TensND.contract(rand(3, 3, 3, 3, 3), 2, 4)) == 3
    end

    @testset "variance is carried, on a non-orthonormal basis" begin
        # A non-orthonormal basis is what makes co- and contravariance
        # observable at all: on an orthonormal one the two coincide.
        ℬ = Basis(rand(3, 3) + 2I)
        for (o1, o2) in ((2, 1), (2, 2), (3, 2), (5, 3), (2, 3))
            v1 = ntuple(_ -> rand((:cov, :cont)), o1)
            v2 = ntuple(_ -> rand((:cov, :cont)), o2)
            t1 = Tens(rand(ntuple(_ -> 3, o1)...), ℬ, v1)
            t2 = Tens(rand(ntuple(_ -> 3, o2)...), ℬ, v2)

            p = t1 ⊗ t2
            @test variance(p) == (v1..., v2...)
            # Basis-independent invariant: the canonical components of the
            # product are the product of the canonical components.
            @test Array(canonical_components(p)) ≈ _ref_placed(
                Array(canonical_components(t1)), Array(canonical_components(t2)),
                _ec_otimes(o1, o2)...
            )

            # ⊠ interleaves the indices, so it must interleave the variance the
            # same way — a mismatch there would be silent on an orthonormal
            # basis and wrong on any other.
            pu = t1 ⊠ t2
            @test variance(pu) == (v1[1:(end - 1)]..., v2[1], v1[end], v2[2:end]...)
            @test Array(canonical_components(pu)) ≈ _ref_placed(
                Array(canonical_components(t1)), Array(canonical_components(t2)),
                _ec_otimesu(o1, o2)...
            )

            # `otimesl` places the last index of `t1` after the first two of
            # `t2`, and ⊠ˢ is the half-sum of the two arrays: the levels must
            # follow, which a basis that is not orthonormal is the one to see.
            c1, c2 = Array(canonical_components(t1)), Array(canonical_components(t2))
            @test Array(canonical_components(t1 ⊗ˢ t2)) ≈
                (_ref_placed(c1, c2, _ec_otimes(o1, o2)...) + _ref_placed(c1, c2, _ec_otimesu(o1, o2)...)) / 2
            o2 ≥ 2 || continue
            pl = otimesl(t1, t2)
            @test variance(pl) == (v1[1:(end - 1)]..., v2[1], v2[2], v1[end], v2[3:end]...)
            @test Array(canonical_components(pl)) ≈ _ref_placed(c1, c2, _ec_otimesl(o1, o2)...)
            @test Array(canonical_components(t1 ⊠ˢ t2)) ≈
                (_ref_placed(c1, c2, _ec_otimesu(o1, o2)...) + _ref_placed(c1, c2, _ec_otimesl(o1, o2)...)) / 2
        end
    end
end

@testsection "dotdot on plain arrays, against its definition" begin
    # (v₁·𝔸·v₂)ⱼₖ = Σᵢₗ v₁ᵢ Aᵢⱼₖₗ v₂ₗ, at any order of the middle array.
    A = [0.1 * i + 0.2 * j * k + 0.03 * l for i in 1:3, j in 1:3, k in 1:3, l in 1:3]
    v1, v2 = [1.0, -2.0, 0.5], [0.3, 1.0, 2.0]
    ref = [sum(v1[i] * A[i, j, k, l] * v2[l] for i in 1:3, l in 1:3) for j in 1:3, k in 1:3]
    @test dotdot(v1, A, v2) ≈ ref
    @test dotdot(v1, A[:, :, :, 1], v2) ≈ [sum(v1[i] * A[i, j, k, 1] * v2[k] for i in 1:3, k in 1:3) for j in 1:3]
end

@testsection "Full contractions of plain arrays do not conjugate" begin
    # `Σ aᵢ bᵢ`, the contraction: `dot`, the Hermitian product, gave `Σ āᵢ bᵢ`.
    rng = Xoshiro(20261023)
    A2, B2 = randn(rng, ComplexF64, 3, 3), randn(rng, 3, 3)
    A4, B4 = randn(rng, ComplexF64, 3, 3, 3, 3), randn(rng, ComplexF64, 3, 3, 3, 3)
    a1, b1 = randn(rng, ComplexF64, 3), randn(rng, ComplexF64, 3)
    @test Tensors.dcontract(A2, B2) ≈ sum(A2[i, j] * B2[i, j] for i in 1:3, j in 1:3)
    @test qcontract(A4, B4) ≈ sum(A4[I] * B4[I] for I in CartesianIndices(A4))
    @test TensND.scontract(a1, b1) ≈ sum(a1 .* b1)
    # The same on real arrays, and the plain-array route agrees with the
    # tensor one.
    R2 = real(A2)
    @test Tensors.dcontract(R2, B2) ≈ components(Tens(R2)) ⊡ components(Tens(B2))
    @test Tensors.dcontract(R2, B2) ≈ Tens(R2) ⊡ Tens(B2)
    # A symbol of unknown reality is not conjugated either.
    @syms a b
    @test Tensors.dcontract(Sym[a 0; 0 b], Sym[1 0; 0 2]) == a + 2b
    @test TensND.scontract(Sym[a, b], Sym[1, 1]) == a + b
    @test_throws DimensionMismatch Tensors.dcontract(A2, ones(2, 2))
end

@testsection "Norm of a complex tensor: Hermitian" begin
    # √(Σ |tᵢⱼ…|²) in an orthonormal basis, whatever the order or the class;
    # the self-contraction of a complex tensor is not its squared norm.
    rng = Xoshiro(20261024)
    ℬ = RotatedBasis(0.7, -0.4, 1.1)
    for a in (randn(rng, ComplexF64, 3), randn(rng, ComplexF64, 3, 3), randn(rng, ComplexF64, 3, 3, 3, 3))
        ref = sqrt(sum(abs2, a))
        @test norm(Tens(a)) ≈ ref
        @test norm(Tens(a, ℬ)) ≈ ref
        @test norm(Tens(a)) isa Float64
    end
    @test norm(TensISO{3}(1.0 + 2im, 3.0 - 1im)) ≈ sqrt(sum(abs2, Array(components(TensISO{3}(1.0 + 2im, 3.0 - 1im)))))
    @test conj(Tens(ComplexF64[1 + 2im 0 0; 0 1 0; 0 0 1im]))[1, 1] == 1 - 2im
    # sqnorm: the square, without the root, smooth at zero.
    @test sqnorm(Tens(randn(rng, ComplexF64, 3, 3))) isa Float64
    a2 = randn(rng, 3, 3)
    @test sqnorm(Tens(a2, ℬ)) ≈ sum(abs2, a2)
    @test ForwardDiff.derivative(x -> sqnorm(Tens(x .* a2)), 0.0) == 0
    # Real element types are unchanged, symbols with no `abs`.
    @test norm(Tens([1.0 2; 3 4][[1, 2, 2], [1, 2, 2]])) ≈ sqrt(sum(abs2, [1.0 2; 3 4][[1, 2, 2], [1, 2, 2]]))
    @syms x::real
    @test norm(Tens(Sym[x 0 0; 0 x 0; 0 0 x])) == sqrt(3x^2)
end

@testsection "a ⊗ˢ N ⊗ˢ a on static arrays, as the array method" begin
    rng = Xoshiro(20261030)
    for _ in 1:50
        a = Tens(randn(rng, 3))
        A = randn(rng, 3, 3)
        N = Tens(A + transpose(A))
        t = a ⊗ˢ N ⊗ˢ a
        # The same bits as the general method on plain arrays, and the same
        # tensor as the half sum of the two symmetrized box products.
        ref = TensND.sotimes(TensND.sotimes(Array(components(a)), Array(components(N))), Array(components(a)))
        @test Array(components(t)) == ref
        @test components(t) ≈ components(((a ⊗ a) ⊠ˢ N + N ⊠ˢ (a ⊗ a)) / 2)
        @test components(a ⊗ˢ N) isa TensND.SymmetricFirstPair
        @test components(t) isa Tensors.SymmetricTensor{4, 3}
    end
    # 2-D, and a non-symmetric second-order tensor: the two symmetrizations,
    # of (i, j) and of (k, l), give the minor symmetries whatever `B` is.
    a2, B = Tens(randn(rng, 2)), Tens(randn(rng, 2, 2))
    @test Array(components(a2 ⊗ˢ B ⊗ˢ a2)) ==
        TensND.sotimes(TensND.sotimes(Array(components(a2)), Array(components(B))), Array(components(a2)))
    @test components(a2 ⊗ˢ B ⊗ˢ a2) isa Tensors.SymmetricTensor{4, 2}
    # Symbolic, exactly.
    y = Tens([symbols("y$i", real = true) for i in 1:3])
    m = [symbols("n$(min(i, j))$(max(i, j))", real = true) for i in 1:3, j in 1:3]
    Ns = Tens(m)
    d = components(y ⊗ˢ Ns ⊗ˢ y) - components(((y ⊗ y) ⊠ˢ Ns + Ns ⊠ˢ (y ⊗ y)) / 2)
    @test all(iszero ∘ simplify, d)
    # Duals.
    f(x) = components(Tens([x, 1.0, 0.5]) ⊗ˢ Tens([2.0 1.0 0.0; 1.0 3.0 0.0; 0.0 0.0 1.0]) ⊗ˢ Tens([x, 1.0, 0.5]))[1, 1, 1, 1]
    @test ForwardDiff.derivative(f, 0.7) ≈ 2 * 2.0 * 0.7    # (2x²)′ = 4x, N₁₁ = 2
end

@testsection "Symmetry predicates of the storage decision" begin
    S = Tensors.SymmetricTensor{4, 3}((i, j, k, l) -> i + j + k + l)
    T = Tensor{4, 3}(S)
    @test TensND._isminorsym(T) && TensND._ismajorsym(T) && TensND._issym(T)
    @test !TensND._isminorsym(Tensor{4, 3}((i, j, k, l) -> i - j + k + l))
    @test !TensND._ismajorsym(Tensor{4, 3}((i, j, k, l) -> i + j + 2k + l))
    @test TensND._issym(Tensor{2, 3}((i, j) -> i + j)) && !TensND._issym(Tensor{2, 3}((i, j) -> i - j))
    # Allocation-free, which the generators they replace were not.
    TensND._isminorsym(T)
    @test @allocated(TensND._isminorsym(T)) == 0
end

@testsection "y ⋅ ℂ ⋅ y on static arrays, against the general contraction" begin
    rng = Xoshiro(20261031)
    gen(a, C, b) = TensND._contract_trailing(TensND._contract_trailing(Array(a), Array(C), Val(1)), Array(b), Val(1))
    for dim in (3, 2), sym in (true, false)
        for _ in 1:20
            M = randn(rng, ntuple(_ -> dim, 4)...)
            C = Tens(sym ? Array(Tensors.minorsymmetric(Tensor{4, dim}(M))) : M)
            y = Tens(randn(rng, dim))
            K = y ⋅ C ⋅ y
            ref = gen(components(y), components(C), components(y))
            # The sums run in index order where the general method calls BLAS: to an ulp.
            @test maximum(abs, Array(components(K)) - ref) <= 4 * eps(maximum(abs, ref))
            @test components(y ⋅ C) isa TensND.SArray
        end
    end
    # Symbolic, exactly, and through derivatives.
    y = Tens([symbols("y$i", real = true) for i in 1:3])
    Cs = iso_stiffness(symbols("k", positive = true), symbols("μ", positive = true))
    Cg = Tens(Tensors.SymmetricTensor{4, 3}(components(Cs)))
    @test all(iszero ∘ simplify, components(y ⋅ Cg ⋅ y) - gen(components(y), components(Cg), components(y)))
    f(x) = components(Tens([x, 0.0, 0.0]) ⋅ Tens(Tensors.SymmetricTensor{4, 3}(components(iso_stiffness(5.0, 2.0)))) ⋅ Tens([x, 0.0, 0.0]))[1, 1]
    @test ForwardDiff.derivative(f, 0.7) ≈ 2 * 0.7 * (5.0 + 4 * 2.0 / 3)    # (k + 4μ/3) x²
end

@testsection "a ⊗ˢ N carries its symmetry in its type" begin
    a = Tens([1.0, 2.0, 3.0])
    N = Tens([2.0 1.0 0.5; 1.0 3.0 0.0; 0.5 0.0 1.0])
    t = components(a ⊗ˢ N)
    @test t isa TensND.SymmetricFirstPair{3, Float64} && size(t) == (3, 3, 3)
    @test all(t[i, j, k] == t[j, i, k] for i in 1:3, j in 1:3, k in 1:3)
    @test Array(t) == TensND.sotimes(Array(components(a)), Array(components(N)))
end

@testsection "minorsymmetric on tensors" begin
    rng = Xoshiro(20261101)
    avg(A) = (A + permutedims(A, (2, 1, 3, 4)) + permutedims(A, (1, 2, 4, 3)) + permutedims(A, (2, 1, 4, 3))) / 4
    # Structured tensors are their own minor-symmetric part.
    for t in (
            TensISO{3}(3.0, 2.0), TensTI{4}(1.0, 2.0, 0.5, 1.5, 0.7, (0.0, 0.0, 1.0)),
            TensCubic(3.0, 2.0, 1.0, CanonicalBasis{3, Float64}()),
        )
        @test Tensors.minorsymmetric(t) === t
    end
    # A general tensor, in its basis; stored symmetric.
    M = randn(rng, 3, 3, 3, 3)
    t = Tens(M, RotatedBasis(0.3, 0.2, 0.1))
    s = Tensors.minorsymmetric(t)
    @test basis(s) == basis(t) && components(s) isa Tensors.SymmetricTensor{4, 3}
    @test Array(components(s)) ≈ avg(M)
    @test Tensors.minorsymmetric(s) == s
    # The half sum of the two box products, for a symmetric N.
    a = Tens(randn(rng, 3)); B = randn(rng, 3, 3); N = Tens(B + transpose(B))
    @test components(Tensors.minorsymmetric((a ⊗ a) ⊠ˢ N)) ≈ components(((a ⊗ a) ⊠ˢ N + N ⊠ˢ (a ⊗ a)) / 2)
    # In a basis that is not orthonormal, the transposed indices share a variance.
    ℬ = Basis([1.0 0.2 0.0; 0.0 1.0 0.3; 0.1 0.0 1.0])
    u = Tens(M, ℬ)
    su = Tensors.minorsymmetric(u)
    @test variance(su) == (:cont, :cont, :cont, :cont)
    @test Array(components(su, CanonicalBasis{3, Float64}())) ≈ avg(Array(components(u, CanonicalBasis{3, Float64}())))
    # Beyond dimension 3, a plain array.
    P = randn(rng, 4, 4, 4, 4)
    @test Array(components(Tensors.minorsymmetric(Tens(P)))) ≈ avg(P)
    # Symbolic, exactly.
    S = [symbols("c$i$j$k$l", real = true) for i in 1:2, j in 1:2, k in 1:2, l in 1:2]
    @test all(iszero ∘ simplify, Array(components(Tensors.minorsymmetric(Tens(S)))) - avg(S))
end

@testsection "Tensors built from a value whose storage is decided at run time" begin
    # Each constructor hands the stored array to a method of concrete type: same
    # tensors as before, symmetric or full storage as the values say.
    S = Tensors.SymmetricTensor{2, 3}((i, j) -> i + j)
    F = Tensor{2, 3}((i, j) -> i - j)
    for data in (Tensor{2, 3}(S), F)
        for t in (
                Tens(data), Tens(data, RotatedBasis(0.1, 0.2, 0.3)), Tens(data, Basis([1.0 0.2 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0])),
                Tens(data, Basis([2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 3.0])),
            )
            @test components(t) isa (data == F ? Tensor{2, 3} : Tensors.SymmetricTensor{2, 3})
            @test Array(components(t)) == Array(data)
        end
    end
    # No allocation once compiled.
    T4 = Tensor{4, 3}(Tensors.SymmetricTensor{4, 3}((i, j, k, l) -> float(i + j + k + l)))
    Tens(T4)
    @test @allocated(Tens(T4)) == 0
end

# The adjoint and the cross product stay tensors, in the basis of their operands, and agree with the canonical arrays whatever the bases.
@testsection "Adjoint and cross product" begin
    rng = Xoshiro(20261202)
    rot() = (Q = Matrix(qr(randn(rng, 3, 3)).Q); det(Q) < 0 && (Q[:, 1] .*= -1); RotatedBasis(Q))
    ℬg = Basis([1.0 0.3 0.1; 0.0 1.2 0.2; 0.1 0.0 0.9])          # neither orthogonal nor normed
    L = RotatedBasis(basis_vectors(rot(), :cov) * Diagonal([1.0, 1.0, -1.0]))   # left-handed
    B = randn(rng, 3, 3) + im * randn(rng, 3, 3)
    for t in (Tens(B), express(Tens(B), rot()), express(Tens(B), ℬg, (:cov, :cont)))
        @test conj(t) isa AbstractTens{2, 3}
        @test t' isa AbstractTens{2, 3}
        @test Array(canonical_components(t')) ≈ adjoint(B)
        @test Array(canonical_components(conj(t))) ≈ conj(B)
    end
    G = randn(rng, 3, 3)
    g = express(Tens(G), rot())
    @test g' ≈ transpose(g)
    @test (g - g') / 2 isa AbstractTens{2, 3}
    @test (g - g') / 2 ≈ skew(g)

    a, b = randn(rng, 3), randn(rng, 3)
    ref = cross(a, b)
    for (ℬa, ℬb) in ((rot(), rot()), (ℬg, rot()), (L, L), (ℬg, ℬg))
        u, v = express(Tens(Vec{3}(Tuple(a))), ℬa), express(Tens(Vec{3}(Tuple(b))), ℬb)
        c = u × v
        @test c isa AbstractTens{1, 3}
        @test canonical_components(c) ≈ ref
    end
    @test TensND._volume_form(L) ≈ -1                               # a left-handed frame
    # Duals and symbols.
    @test ForwardDiff.derivative(x -> canonical_components(express(Tens(Vec{3}((x, 1.0, 0.0))), ℬg) × Tens(Vec{3}((0.0, x^2, 1.0))))[3], 0.5) ≈ 3 * 0.5^2
    θ = TensND.Symbolics.@variables(θ)[1]
    ℬs = RotatedBasis([cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1])
    cs = Tens(Vec{3}((1, 0, 0)), ℬs) × Tens(Vec{3}((0, 1, 0)), ℬs)
    @test all(isequal.(TensND.Symbolics.simplify.(components(cs)), [0, 0, 1]))
end

@testsection "Box products, by their action on an order-2 tensor" begin
    # (a ⊠ b) ⊡ p = a⋅p⋅bᵀ and (a ⊠ˢ b) ⊡ p = a⋅(p + pᵀ)/2⋅bᵀ, whatever the
    # storage: a canonical `Tens` (stored as a `Tensors` tensor), raw `Tensors`
    # tensors, plain arrays, and a basis drawn at random. `a ≠ b`, both not
    # symmetric: the part of `a ⊠ b` symmetric in both pairs, which `Tensors`
    # operands gave, differs from the half-sum.
    rng = Xoshiro(20261210)
    A, B, P = randn(rng, 3, 3), randn(rng, 3, 3), randn(rng, 3, 3)
    sym(x) = (x + transpose(x)) / 2
    half = [(A[i, k] * B[j, l] + A[i, l] * B[j, k]) / 2 for i in 1:3, j in 1:3, k in 1:3, l in 1:3]
    @test Array(otimesul(Tensor{2, 3}(A), Tensor{2, 3}(B))) ≈ half
    @test otimesul(A, B) ≈ half
    for ℬ in (CanonicalBasis{3, Float64}(), TensND.random_basis(rng))
        a, b, p = (express(Tens(M), ℬ) for M in (A, B, P))
        @test Array(canonical_components(a ⊠ˢ b)) ≈ half
        @test Array(canonical_components((a ⊠ b) ⊡ p)) ≈ A * P * transpose(B)
        @test Array(canonical_components((a ⊠ˢ b) ⊡ p)) ≈ A * sym(P) * transpose(B)
    end
    # exchanging the first two indices of a ⊠ˢ b gives b ⊠ˢ a
    @test permutedims(otimesul(A, B), (2, 1, 3, 4)) ≈ otimesul(B, A)
    # derivatives go through: d/dt of (a ⊠ˢ (b + t p)) at t = 0 is a ⊠ˢ p
    d = ForwardDiff.derivative(t -> Array(canonical_components(Tens(A) ⊠ˢ Tens(B + t * P))), 0.0)
    @test d ≈ [(A[i, k] * P[j, l] + A[i, l] * P[j, k]) / 2 for i in 1:3, j in 1:3, k in 1:3, l in 1:3]
    # and symbols, stored as `Tensors` tensors as a canonical `Tens` of them is
    x = TensND.Symbolics.@variables(x)[1]
    As, Bs = SymmetricTensor{2, 3}((x, 1, 0, 2, 0, 3)), SymmetricTensor{2, 3}((0, x, 1, 0, 0, 1))
    hs = otimesul(As, Bs)
    @test hs isa Tensor{4, 3, TensND.Symbolics.Num}
    vs = [Float64(TensND.Symbolics.value(TensND.Symbolics.substitute(e, Dict(x => 0.7); fold = Val(true)))) for e in Array(hs)]
    An, Bn = Array(SymmetricTensor{2, 3}((0.7, 1, 0, 2, 0, 3))), Array(SymmetricTensor{2, 3}((0, 0.7, 1, 0, 0, 1)))
    @test vs ≈ [(An[i, k] * Bn[j, l] + An[i, l] * Bn[j, k]) / 2 for i in 1:3, j in 1:3, k in 1:3, l in 1:3]
end
