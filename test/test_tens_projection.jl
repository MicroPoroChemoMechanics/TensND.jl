@testsection "Tensor projections (TI, ORTHO)" begin

    atol_num = 1.0e-10

    # ── helpers ──────────────────────────────────────────────────────────────────
    n_e3 = [0.0, 0.0, 1.0]
    n_e1 = [1.0, 0.0, 0.0]
    frame_canon = CanonicalBasis{3, Float64}()

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "TensTI{2} — construction & components" begin
        A = TensTI{2}(5.0, 8.0, n_e3)
        @test A isa TensTI{2, Float64, 2}
        @test A.data == (5.0, 8.0)
        @test A.n == (0.0, 0.0, 1.0)

        M = components(A)
        @test size(M) == (3, 3)
        @test M[1, 1] ≈ 5.0  atol = atol_num
        @test M[2, 2] ≈ 5.0  atol = atol_num
        @test M[3, 3] ≈ 8.0  atol = atol_num
        @test M[1, 2] ≈ 0.0  atol = atol_num
        @test M[1, 3] ≈ 0.0  atol = atol_num
    end

    @testsection "TensTI{2} — traits" begin
        A = TensTI{2}(5.0, 8.0, n_e3)
        @test tr(A) ≈ 18.0  atol = atol_num
        @test issymmetric(A)
        @test istransverselyisotropic(A)
        @test !isisotropic(A)
        @test !isorthotropic(A)

        B = TensTI{2}(5.0, 5.0, n_e3)
        @test isisotropic(B)
        @test tr(B) ≈ 15.0  atol = atol_num
    end

    @testsection "TensTI{2} — arithmetic" begin
        A = TensTI{2}(5.0, 8.0, n_e3)
        B = TensTI{2}(3.0, 2.0, n_e3)

        C = A + B
        @test C.data == (8.0, 10.0)

        D = A - B
        @test D.data == (2.0, 6.0)

        E = 2.0 * A
        @test E.data == (10.0, 16.0)

        F = A / 2.0
        @test F.data == (2.5, 4.0)

        G = -A
        @test G.data == (-5.0, -8.0)

        H = inv(A)
        @test H.data[1] ≈ 0.2    atol = atol_num
        @test H.data[2] ≈ 0.125  atol = atol_num
    end

    @testsection "TensTI{2} — rotated axis" begin
        # TI tensor with axis along e₁
        A = TensTI{2}(5.0, 8.0, n_e1)
        M = components(A)
        @test M[1, 1] ≈ 8.0  atol = atol_num   # axial
        @test M[2, 2] ≈ 5.0  atol = atol_num   # transverse
        @test M[3, 3] ≈ 5.0  atol = atol_num   # transverse

        # General axis
        n45 = [1 / √2, 0.0, 1 / √2]
        A45 = TensTI{2}(3.0, 7.0, n45)
        M45 = components(A45)
        # diagonal entries:
        # M[1,1] = 3*(1-0.5) + 7*0.5 = 1.5 + 3.5 = 5.0
        @test M45[1, 1] ≈ 5.0  atol = atol_num
        @test M45[2, 2] ≈ 3.0  atol = atol_num  # n₂=0 → pure transverse
        @test M45[3, 3] ≈ 5.0  atol = atol_num
        @test tr(A45) ≈ 13.0  atol = atol_num  # 2*3 + 7
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "project :TI order 4 — round-trip (n=e₃)" begin
        C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n_e3)
        A = components(C)
        B, d, drel = project(A, :TI, n_e3)
        @test d < atol_num
        @test drel < atol_num
        @test B isa TensTI{4}
        # Walpole coefficients should match
        @test collect(ti_constants(B)) ≈ collect(ti_constants(C))  atol = atol_num
    end

    @testsection "project :TI order 4 — isotropic tensor" begin
        𝕀, 𝕁, 𝕂 = iso_projectors(Val(3), Val(Float64))
        k, μ = 10.0, 5.0
        C_iso = 3k * 𝕁 + 2μ * 𝕂
        A = components(C_iso)
        # Any axis should give distance ≈ 0 for an isotropic tensor
        B, d, drel = project(A, :TI, n_e3)
        @test drel < 1.0e-10
    end

    @testsection "project :TI order 4 — rotated axis" begin
        n45 = [1 / √2, 0.0, 1 / √2]
        C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n45)
        A = components(C)
        B, d, drel = project(A, :TI, n45)
        @test drel < 1.0e-8
    end

    @testsection "project :TI order 4 — non-trivial projection" begin
        # Random anisotropic tensor → project to TI → should have TI structure
        C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n_e3)
        A_TI = components(C)
        # Add a perturbation that breaks TI symmetry
        A_pert = copy(A_TI)
        A_pert[1, 1, 1, 1] += 1.0
        B, d, drel = project(A_pert, :TI, n_e3)
        @test d > 0  # non-zero distance (perturbation was applied)
        @test drel < 0.1  # but not too far from TI
        # Re-projecting should give distance 0
        B2, d2, _ = project(components(B), :TI, n_e3)
        @test d2 < atol_num
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "project :TI order 2 — round-trip (n=e₃)" begin
        A_TI = TensTI{2}(5.0, 8.0, n_e3)
        M = components(A_TI)
        B, d, drel = project(M, :TI, n_e3)
        @test d < atol_num
        @test B isa TensTI{2}
        @test B.data[1] ≈ 5.0  atol = atol_num
        @test B.data[2] ≈ 8.0  atol = atol_num
    end

    @testsection "project :TI order 2 — rotated axis" begin
        n45 = [1 / √2, 0.0, 1 / √2]
        A_TI = TensTI{2}(5.0, 8.0, n45)
        M = components(A_TI)
        B, d, drel = project(M, :TI, n45)
        @test drel < 1.0e-8
        @test B.data[1] ≈ 5.0  atol = 1.0e-8
        @test B.data[2] ≈ 8.0  atol = 1.0e-8
    end

    @testsection "project :TI order 2 — isotropic → TI" begin
        M_iso = 7.0 * I(3) |> Matrix{Float64}
        B, d, drel = project(M_iso, :TI, n_e3)
        @test drel < atol_num
        @test isisotropic(B)
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "project :ORTHO order 4 — round-trip" begin
        t = TensOrtho(10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5, frame_canon)
        A = components(t)
        B, d, drel = project(A, :ORTHO, frame_canon)
        @test drel < atol_num
        @test B isa TensOrtho
        @test collect(coefficients(B)) ≈ collect(coefficients(t))  atol = atol_num
    end

    @testsection "project :ORTHO order 4 — TI tensor → ORTHO distance ≈ 0" begin
        C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n_e3)
        A = components(C)
        B, d, drel = project(A, :ORTHO, frame_canon)
        @test drel < 1.0e-8
    end

    @testsection "project :ORTHO order 4 — rotated frame" begin
        frame_rot = RotatedBasis(0.3, 0.5, 0.7)
        t = TensOrtho(10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5, frame_rot)
        A = components(t)
        B, d, drel = project(A, :ORTHO, frame_rot)
        @test drel < 1.0e-8
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "project :ORTHO order 2 — round-trip" begin
        M = diagm([5.0, 8.0, 12.0])
        B, d, drel = project(M, :ORTHO, frame_canon)
        @test drel < atol_num
        @test B ≈ M  atol = atol_num
    end

    @testsection "project :ORTHO order 2 — non-diagonal" begin
        M = Float64[5 1 2; 1 8 3; 2 3 12]
        B, d, drel = project(M, :ORTHO, frame_canon)
        @test B ≈ diagm([5.0, 8.0, 12.0])  atol = atol_num
        @test d > 0  # off-diagonal terms removed
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "best_sym_tens — fixed basis" begin
        # TI tensor → should detect :TI
        # (skip :ISO in proj due to pre-existing simplify ambiguity in tens_isotropic.jl)
        C_ti = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n_e3)
        _, _, _, sym_ti = best_sym_tens(C_ti, n_e3; proj = (:TI, :ORTHO))
        @test sym_ti == :TI

        # ORTHO tensor → should detect :ORTHO
        t_ortho = TensOrtho(10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5, frame_canon)
        _, _, _, sym_ortho = best_sym_tens(t_ortho, frame_canon; proj = (:TI, :ORTHO))
        @test sym_ortho == :ORTHO
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "Projection helpers — _rot3_raw" begin
        using TensND: _rot3_raw
        R0 = _rot3_raw(0.0, 0.0, 0.0)
        @test R0 ≈ I(3)  atol = atol_num

        # Third column should be (sinθ cosϕ, sinθ sinϕ, cosθ)
        θ, ϕ = 0.5, 0.8
        R = _rot3_raw(θ, ϕ, 0.0)
        # Third column = (sinθ·cosϕ, sinθ·sinϕ, cosθ)
        @test R[1, 3] ≈ sin(θ) * cos(ϕ)  atol = atol_num
        @test R[2, 3] ≈ sin(θ) * sin(ϕ)  atol = atol_num
        @test R[3, 3] ≈ cos(θ)  atol = atol_num
        # R should be orthogonal
        @test R' * R ≈ I(3)  atol = atol_num
    end

    @testsection "Projection helpers — mandel_rotation" begin
        using TensND: mandel_rotation
        Q0 = mandel_rotation(0.0, 0.0, 0.0)
        @test Q0 ≈ I(6)  atol = atol_num

        # Q should be orthogonal for any angles
        Q = mandel_rotation(0.3, 0.5, 0.7)
        @test Q' * Q ≈ I(6)  atol = atol_num
        @test Q * Q' ≈ I(6)  atol = atol_num
    end

    @testsection "Projection helpers — _project_TI_KM round-trip" begin
        using TensND: _project_TI_KM, _build_TI_KM
        # Build a TI matrix, project it, rebuild → should match
        ℓ = (12.0, 13.0, sqrt(2) * 2.5, 7.0, 4.0)
        B = _build_TI_KM(ℓ...)
        ℓ2 = _project_TI_KM(B)
        @test collect(ℓ2) ≈ collect(ℓ)  atol = atol_num
        B2 = _build_TI_KM(ℓ2...)
        @test B2 ≈ B  atol = atol_num
    end

    @testsection "Projection helpers — _project_ORTHO_KM round-trip" begin
        using TensND: _project_ORTHO_KM, _build_ORTHO_KM
        params = (10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5)
        B = _build_ORTHO_KM(params...)
        params2 = _project_ORTHO_KM(B)
        @test collect(params2) ≈ collect(params)  atol = atol_num
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "Value-level predicates — isisotropic / istransverselyisotropic / isorthotropic" begin
        # ── isisotropic on arrays
        I4 = TensISO{3}(2.0, 3.0)
        @test isisotropic(components(I4))
        @test !isisotropic(Float64[10 3 2.5; 3 8 1.5; 2.5 1.5 12])

        # ── istransverselyisotropic (fixed axis)
        C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n_e3)
        @test istransverselyisotropic(components(C), n_e3)
        @test !istransverselyisotropic(components(C), n_e1)

        # ── isorthotropic (fixed frame)
        O = TensOrtho(10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5, frame_canon)
        @test isorthotropic(components(O), frame_canon)

        # ── isorthotropic (frame proposed from the array)
        Or = TensOrtho(10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5, RotatedBasis(0.3, 0.2, 0.1))
        @test isorthotropic(components(O)) && isorthotropic(Array(canonical_components(Or)))
        G = [100.0 + 10i * j + (i == j ? 50.0 : 0.0) + sin(i * j) for i in 1:6, j in 1:6]
        @test !isorthotropic(components(from_mandel((G + transpose(G)) / 2, CanonicalBasis{3, Float64}())))
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "best_sym_tens — cheap path (no orientation search)" begin
        # ── ISO detection is always cheap, always succeeds
        Iso = TensISO{3}(2.0, 3.0)
        _, _, _, sym = best_sym_tens(Iso)
        @test sym === :ISO

        # ── TI axis = e₃: candidate axis matches, cheap path succeeds
        C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n_e3)
        _, _, drel, sym = best_sym_tens(C)
        @test sym === :TI
        @test drel < 1.0e-10

        # ── TI axis = (1,1,1)/√3: KM eigendecomposition recovers the axis
        n_tilt = [1.0, 1.0, 1.0] ./ sqrt(3.0)
        Ct = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n_tilt)
        _, _, drel_t, sym_t = best_sym_tens(Ct)
        @test sym_t === :TI
        @test drel_t < 1.0e-8

        # ── ORTHO in a non-canonical frame: KM eigendecomposition recovers frame
        ϕ = π / 6
        R = [cos(ϕ) -sin(ϕ) 0.0; sin(ϕ) cos(ϕ) 0.0; 0.0 0.0 1.0]
        rotframe = RotatedBasis(R)
        Orot = TensOrtho(10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5, rotframe)
        _, _, drel_o, sym_o = best_sym_tens(Orot)
        @test sym_o ∈ (:TI, :ORTHO)
        @test drel_o < 1.0e-8

        # ── Truly anisotropic: no erroneous match
        aniso_KM = Float64[
            10 3 2 1 0 0
            3 8 1 0 1 0
            2 1 12 0 0 1
            1 0 0 4 0 0
            0 1 0 0 5 0
            0 0 1 0 0 6
        ]
        aniso_arr = frommandel(SymmetricTensor{4, 3}, aniso_KM)
        _, _, _, sym_a = best_sym_tens(Tens(Array(aniso_arr)))
        @test sym_a === :ANISO
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "best_sym_tens — fixed-axis/frame path" begin
        # Given axis, TI projection must be exact for a TI tensor
        C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, n_e3)
        _, _, drel, sym = best_sym_tens(C, n_e3; proj = (:ISO, :TI))
        @test sym === :TI
        @test drel < 1.0e-12

        # Given frame, ORTHO round-trip on an Ortho tensor
        O = TensOrtho(10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5, frame_canon)
        _, _, drel_o, sym_o = best_sym_tens(O, frame_canon; proj = (:ISO, :ORTHO))
        @test sym_o === :ORTHO
        @test drel_o < 1.0e-12
    end

    # ═══════════════════════════════════════════════════════════════════════════
    @testsection "best_sym_tens — a tensor of no class" begin
        # The default call on a tensor of no symmetry class returns it as
        # `:ANISO` rather than raising.
        aniso_KM = Float64[
            10 3 2 1 0 0
            3 8 1 0 1 0
            2 1 12 0 0 1
            1 0 0 4 0 0
            0 1 0 0 5 0
            0 0 1 0 0 6
        ]
        aniso = Tens(Array(frommandel(SymmetricTensor{4, 3}, aniso_KM)))
        # Must succeed — returns :ANISO without raising.
        res = best_sym_tens(aniso)
        @test res isa Tuple
        @test res[end] === :ANISO
    end

    @testsection "best_sym_tens — the candidate axis and frame carry derivatives" begin
        # The candidates came from LAPACK, for `AbstractFloat` only: a `Dual`
        # tensor fell back to the axis e₃ and the canonical frame, so a TI or
        # orthotropic tensor about any other axis was reported `:ANISO` under
        # automatic differentiation, and returned unprojected. The candidates
        # now carry the derivative of the eigenvectors they are built from.
        n(p) = [sin(p), 0.0, cos(p)]
        ti(p) = TensTI{4}(30.0 * (1 + p), 9.0, 7.0, 6.0, 4.0, n(p))
        ortho(p) = TensOrtho(30.0 * (1 + p), 25.0, 20.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, RotatedBasis(p, 0.7, 1.1))
        # `proj` restricted to the class at stake: the default list would
        # compile every projection for every number type, for nothing more.
        for (mk, sym) in ((ti, :TI), (ortho, :ORTHO))
            plain(p) = Tens(Array(canonical_components(mk(p))))
            p = 0.4
            @test best_sym_tens(plain(p); proj = (sym,))[4] === sym
            # The class must be found under differentiation too — the old
            # candidates returned `:ANISO` there, and the unprojected tensor has
            # the right derivative, so the check is made inside. The projection
            # of a tensor of the class is the tensor itself, so the derivative
            # of the projection is that of the structured tensor, which owes
            # nothing to the eigenvectors.
            function proj(p)
                t, _, _, found = best_sym_tens(plain(p); proj = (sym,))
                found === sym || error("$found found under differentiation")
                return Array(canonical_components(t))
            end
            ref(p) = Array(canonical_components(mk(p)))
            @test ForwardDiff.derivative(proj, p) ≈ ForwardDiff.derivative(ref, p) atol = 1.0e-9
        end

        # The decomposition itself: d·V = V·Λ and VᵀV = 𝟏 hold in the first
        # and the second derivatives, the nesting the candidates rest on.
        D(x) = [4.0 + x 1.0 0.5; 1.0 3.0 0.2 * x; 0.5 0.2 * x 1.0]
        e = ForwardDiff.Dual{:outer}(ForwardDiff.Dual{:inner}(0.3, 1.0), ForwardDiff.Dual{:inner}(1.0, 0.0))
        λ, V = TensND._sym_eigen(D(e))
        flat(x) = (
            v = ForwardDiff.value(x); p = ForwardDiff.partials(x, 1);
            (ForwardDiff.value(v), ForwardDiff.partials(v, 1), ForwardDiff.value(p), ForwardDiff.partials(p, 1))
        )
        for r in (D(e) * V - V * Diagonal(λ), V' * V - I)
            @test maximum(x -> maximum(abs, flat(x)), r) < 1.0e-12
        end

        # The optimized projections refuse duals by name rather than with a
        # `MethodError`: the orientation they find carries no derivative.
        Ad = Array(canonical_components(ti(ForwardDiff.Dual(0.4, 1.0))))
        for S in (:TI, :ORTHO, :CUBIC)
            @test_throws ArgumentError project(Ad, Val(S))
        end
        @test_throws ArgumentError project(Ad[:, :, 1, 1], Val(:TI))
        @test project(Ad[:, :, 1, 1], Val(:CUBIC))[1] isa TensISO   # no orientation at order 2
    end

end

@testsection "project of a null tensor, and istransverselyisotropic with the axis searched" begin
    frame = CanonicalBasis{3, Float64}()
    n = (0.0, 0.0, 1.0)
    # A null tensor projects onto the null tensor of each class, at distance 0.
    B4, d4, r4 = project(zeros(3, 3, 3, 3), :TI, n)
    @test B4 isa TensTI{4} && iszero(components(B4)) && d4 == 0 && r4 == 0
    B2, d2, r2 = project(zeros(3, 3), :TI, n)
    @test B2 isa TensTI{2} && iszero(components(B2)) && d2 == 0 && r2 == 0
    O4, e4, s4 = project(zeros(3, 3, 3, 3), :ORTHO, frame)
    @test O4 isa TensOrtho && iszero(components(O4)) && e4 == 0 && s4 == 0
    O2, e2, s2 = project(zeros(3, 3), :ORTHO, frame)
    @test iszero(O2) && e2 == 0 && s2 == 0
    I4, f4, t4 = project(zeros(3, 3, 3, 3), :ISO)
    @test iszero(I4) && f4 == 0 && t4 == 0
    # The axis search finds the axis of a TI tensor off the frame, and no axis
    # makes an orthotropic tensor with three distinct axial moduli TI.
    W = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, (0.6, 0.0, 0.8))
    @test istransverselyisotropic(components(W); optimize_angles = true)
    O = TensOrtho(10.0, 8.0, 12.0, 3.0, 2.5, 1.5, 2.0, 3.0, 3.5, frame)
    @test !istransverselyisotropic(components(O); optimize_angles = true)
end

@testsection "Second-order projections: symbols are not conjugated, frames read exactly" begin
    # A symbol of unknown realness: `'` would turn it into `conjugate(a)`.
    @syms a b
    n = (0.0, 0.0, 1.0)
    P, _, _ = project(Sym[a b 0; b a 0; 0 0 a], :TI, n)
    @test !occursin("conjugate", string(coefficients(P)))
    B, _, _ = project(Sym[a b 0; b a 0; 0 0 a], :ORTHO, CanonicalBasis{3, Sym}())
    @test !occursin("conjugate", string(B))
    @test B == Sym[a 0 0; 0 a 0; 0 0 a]
    # The ORTHO projection reads the frame's matrix: a derivative through it at
    # the canonical frame (gimbal lock for Euler angles) is finite and exact.
    A = [5.0 1.0 0.5; 1.0 8.0 2.0; 0.5 2.0 12.0]
    d = ForwardDiff.derivative(x -> project(x * A, :ORTHO, CanonicalBasis{3, Float64}())[1], 1.0)
    @test d ≈ Diagonal(diag(A))
    R = Matrix(qr(randn(Xoshiro(3), 3, 3)).Q); det(R) < 0 && (R[:, 1] .*= -1)
    Br, _, _ = project(A, :ORTHO, RotatedBasis(R))
    @test Br ≈ R * Diagonal(diag(transpose(R) * A * R)) * transpose(R)
end
