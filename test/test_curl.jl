# The curl and the skew gradient on the exact and the pointwise charts.
#
# References, all independent of the formula of `curl`: the classical formulas
# of the cylindrical and spherical systems; the Cartesian curl of a field given
# by its Cartesian components, carried through every chart (the field written in
# the canonical basis, as a function of the chart's coordinates, so that the
# result is in the canonical basis too); the identities of the operators; and
# `−ε ⊡ skew(grad v)` with the Levi-Civita tensor in the canonical basis.

@testsection "Curl" begin
    # A symbolic expression at a point, as a `Float64`.
    ev(x, pt) = Float64(SymPyPythonCall.N(subs(x, pt...)))
    ev(x::AbstractArray, pt) = [ev(xᵢ, pt) for xᵢ in x]
    ε = Tens(levi_civita(Sym))

    @testsection "Rigid rotation and the classical formulas" begin
        # ω 𝐞₃ × x: its curl is 2ω 𝐞₃ in every chart.
        ω = symbols("ω", real = true)
        Cyl = coorsys_cylindrical()
        r, θ, z = coordinates(Cyl)
        𝐞ʳ, 𝐞ᶿ, 𝐞ᶻ = unit_vectors(Cyl)
        c = curl(ω * r * 𝐞ᶿ, Cyl)
        @test c isa AbstractTens{1, 3}
        @test basis(c) == normalized_basis(Cyl)
        @test tsimplify.(components(c)) == [0, 0, 2ω]
        Sph = coorsys_spherical()
        ϑ, φ, ρ = coordinates(Sph)
        @test tsimplify.(components(curl(ω * ρ * sin(ϑ) * unit_vectors(Sph, 2), Sph))) == [-2ω * sin(ϑ), 0, 2ω * cos(ϑ)]

        vʳ, vᶿ, vᶻ = (SymFunction(n, real = true)(r, θ, z) for n in ("vʳ", "vᶿ", "vᶻ"))
        c = curl(vʳ * 𝐞ʳ + vᶿ * 𝐞ᶿ + vᶻ * 𝐞ᶻ, Cyl)
        ref = [diff(vᶻ, θ) / r - diff(vᶿ, z), diff(vʳ, z) - diff(vᶻ, r), (diff(r * vᶿ, r) - diff(vʳ, θ)) / r]
        @test all(iszero, tsimplify.(components(c) - ref))
        wᶿ, wᵠ, wʳ = (SymFunction(n, real = true)(ϑ, φ, ρ) for n in ("wᶿ", "wᵠ", "wʳ"))
        𝐰 = wᶿ * unit_vectors(Sph, 1) + wᵠ * unit_vectors(Sph, 2) + wʳ * unit_vectors(Sph, 3)
        c = curl(𝐰, Sph)
        ref = [
            (diff(wʳ, φ) / sin(ϑ) - diff(ρ * wᵠ, ρ)) / ρ,
            (diff(ρ * wᶿ, ρ) - diff(wʳ, ϑ)) / ρ,
            (diff(sin(ϑ) * wᵠ, ϑ) - diff(wᶿ, φ)) / (ρ * sin(ϑ)),
        ]
        @test all(iszero, tsimplify.(components(c) - ref))
        # The definition: −ε : ∇𝐰 = −ε : skew(∇𝐰).
        @test all(iszero, tsimplify.(components(express(-(ε ⊡ skew(grad(𝐰, Sph))) - c, normalized_basis(Sph)))))
    end

    @testsection "Any chart, against the Cartesian curl" begin
        # F(x) and its curl in Cartesian components.
        F(x) = [x[2] * x[3]^2, x[1]^3 - x[3], x[1] * x[2]^2]
        curlF(x) = [2 * x[1] * x[2] + 1, 2 * x[2] * x[3] - x[2]^2, 3 * x[1]^2 - x[3]^2]
        u, v, w = symbols("u v w", real = true)
        c₀ = symbols("c", positive = true)
        h₂, h₃ = symbols("h₂ h₃", positive = true)
        a₀ = symbols("a", positive = true)
        cases = [
            (coorsys_cartesian(), (0.3, -0.7, 0.4), ()),
            (coorsys_cylindrical(), (1.3, 0.7, -0.4), ()),
            (coorsys_spherical(), (0.7, 0.3, 1.9), ()),
            (CoordinateSystem(Tens([u + v^2, v, w + u]), (u, v, w)), (0.3, -0.5, 0.8), ()),   # not orthogonal
            (coorsys_spheroidal(), (0.4, 0.3, 1.7), (c₀ => 1.2,)),
            (coorsys_spheroidal_oblate(), (0.4, 0.3, 0.6), (c₀ => 1.2,)),
            (coorsys_toroidal(), (0.4, 0.9, 0.7), (a₀ => 1.5,)),
            (coorsys_ellipsoidal(), (2.5, 1.5, 0.5), (h₂ => 2.0, h₃ => 1.0)),     # left-handed
        ]
        for (CS, q₀, params) in cases
            pt = (Pair.(coordinates(CS), q₀)..., params...)
            X = canonical_components(TensND.only_coords(CS, position_vector(CS)))
            x₀ = ev(X, pt)
            t = Tens(Vec{3}(Tuple(F(X))))              # canonical basis, chart coordinates
            c = curl(t, CS)
            @test basis(c) == basis(t)
            @test ev(components(c), pt) ≈ curlF(x₀) rtol = 1.0e-12
            # The same field in the normalized basis: the result there.
            tn = express(t, normalized_basis(CS))
            cn = curl(tn, CS)
            @test basis(cn) == normalized_basis(CS)
            @test ev(canonical_components(cn), pt) ≈ curlF(x₀) rtol = 1.0e-12
            # The signed volume given by the system is that of its natural basis.
            @test ev(TensND._jacobian(CS), pt) ≈ ev(TensND._volume_form(natural_basis(CS)), pt) rtol = 1.0e-12
        end
    end

    @testsection "The identities" begin
        u, v, w = symbols("u v w", real = true)
        for CS in (coorsys_cartesian(), coorsys_spherical(), CoordinateSystem(Tens([u + v^2, v, w + u]), (u, v, w)))
            q = coordinates(CS)
            f = SymFunction("f", real = true)(q...)
            g = SymFunction("g", real = true)(q...)
            𝐯 = sum(SymFunction("v$i", real = true)(q...) * unit_vectors(CS, i) for i in 1:3)
            zero_vec(t) = all(iszero, tsimplify.(components(express(t, normalized_basis(CS)))))
            @test zero_vec(curl(grad(f, CS), CS))
            @test iszero(tsimplify(divergence(curl(𝐯, CS), CS)))
            @test zero_vec(curl(f * 𝐯, CS) - (grad(f, CS) × 𝐯 + f * curl(𝐯, CS)))
            @test zero_vec(curl(g * grad(f, CS), CS) - grad(g, CS) × grad(f, CS))
            @test all(iszero, tsimplify.(components(express(symgrad(𝐯, CS) + skewgrad(𝐯, CS) - grad(𝐯, CS), normalized_basis(CS)))))
            # The skew gradient acts as half the curl; checked at a point on a
            # field of known components, since SymPy leaves the trigonometric
            # and radical forms of the residual unsimplified.
            𝐰 = q[3]^2 * cos(q[2]) * unit_vectors(CS, 1) + sin(q[1]) * q[3] * unit_vectors(CS, 2) + q[1] * q[2] * unit_vectors(CS, 3)
            𝐛 = q[2] * unit_vectors(CS, 1) - q[3] * unit_vectors(CS, 2) + q[1]^2 * unit_vectors(CS, 3)
            res = components(express(skewgrad(𝐰, CS) ⋅ 𝐛 - curl(𝐰, CS) × 𝐛 / 2, normalized_basis(CS)))
            @test maximum(abs, ev(res, Pair.(q, (0.7, 0.3, 1.9)))) < 1.0e-12
        end
        Sph = coorsys_spherical()
        q = coordinates(Sph)
        𝐯 = sum(SymFunction("v$i", real = true)(q...) * unit_vectors(Sph, i) for i in 1:3)
        @test all(
            iszero, tsimplify.(components(curl(curl(𝐯, Sph), Sph) - (grad(divergence(𝐯, Sph), Sph) - laplacian(𝐯, Sph))))
        )
    end

    @testsection "The plane" begin
        Polar = coorsys_polar()
        r, θ = coordinates(Polar)
        vʳ, vᶿ = (SymFunction(n, real = true)(r, θ) for n in ("vʳ", "vᶿ"))
        c = curl(vʳ * unit_vectors(Polar, 1) + vᶿ * unit_vectors(Polar, 2), Polar)
        @test iszero(tsimplify(c - (diff(r * vᶿ, r) - diff(vʳ, θ)) / r))
        Plane = coorsys_cartesian(Val(2))
        x, y = coordinates(Plane)
        @test curl(Tens(Vec{2}((x * y^2, x^3))), Plane) == 3x^2 - 2x * y
        # A skew chart of the plane, against the Cartesian value.
        u, v = symbols("u v", real = true)
        Skew = CoordinateSystem(Tens([u + v^2, v]), (u, v))
        X = canonical_components(position_vector(Skew))
        c = curl(Tens(Vec{2}((X[1] * X[2]^2, X[1]^3))), Skew)
        @test iszero(tsimplify(c - (3X[1]^2 - 2X[1] * X[2])))
        @test iszero(tsimplify(curl(grad(SymFunction("f", real = true)(u, v), Skew), Skew)))
        # The definition, −ε : skew(grad 𝐯), with the Levi-Civita tensor of the plane
        # in the canonical basis (ε₁₂ = −ε₂₁ = 1).
        ε₂ = Tens(Sym[0 1; -1 0])
        for (CS, 𝐯) in (
                (Polar, vʳ * unit_vectors(Polar, 1) + vᶿ * unit_vectors(Polar, 2)),
                (Skew, Tens(Vec{2}((X[1] * X[2]^2, X[1]^3)))),
            )
            @test iszero(tsimplify(curl(𝐯, CS) + ε₂ ⊡ skewgrad(𝐯, CS)))
        end
    end

    @testsection "Symbolics" begin
        Sph = coorsys_spherical(TensND.Symbolics.Num)
        θn, ϕn, rn = coordinates(Sph)
        c = curl(rn * sin(θn) * unit_vectors(Sph, 2), Sph)
        @test c isa AbstractTens{1, 3, TensND.Symbolics.Num}
        @test all(isequal.(TensND.Symbolics.simplify.(components(c)), [-2sin(θn), 0, 2cos(θn)]))
        Cart = coorsys_cartesian(TensND.Symbolics.Num)
        x, y, z = coordinates(Cart)
        c = curl(Tens(Vec{3}((y * z^2, x^3 - z, x * y^2))), Cart)
        @test all(isequal.(TensND.Symbolics.expand.(components(c)), TensND.Symbolics.expand.([2x * y + 1, 2y * z - y^2, 3x^2 - z^2])))
    end

    @testsection "The default chart and the refusals" begin
        Cyl = coorsys_cylindrical()
        r, θ, z = coordinates(Cyl)
        𝐯 = r^2 * unit_vectors(Cyl, 2)
        set_coorsys!(Cyl)
        @test curl(𝐯) == curl(𝐯, Cyl)
        @test skewgrad(𝐯) == skewgrad(𝐯, Cyl)
        unset_coorsys!()
        @test_throws ArgumentError curl(𝐯 ⊗ 𝐯, Cyl)
        @test_throws ArgumentError curl(Tens(collect(coordinates(coorsys_cartesian(Val(4))))), coorsys_cartesian(Val(4)))
        @test_throws ArgumentError curl(𝐯, coorsys_cylindrical(PointwiseGeometry))
        @test_throws ArgumentError curl(x -> x, coorsys_cartesian(PointwiseGeometry, Val(4)))
    end

    @testsection "Pointwise" begin
        F(x) = [x[3]^2 * cos(x[2]), sin(x[1]) * x[3], x[1] * x[2]]     # (vᶿ, vᵠ, vʳ) at (θ, ϕ, r)
        x₀ = [0.7, 0.3, 1.9]
        Sp = coorsys_spherical(PointwiseGeometry)
        cp = curl(F, Sp)(x₀)
        @test basis(cp) == normalized_basis(Sp, x₀)
        Se = coorsys_spherical()
        θ, ϕ, r = coordinates(Se)
        ce = curl(sum(F((θ, ϕ, r))[i] * unit_vectors(Se, i) for i in 1:3), Se)
        @test components(cp) ≈ ev(components(ce), (θ => 0.7, ϕ => 0.3, r => 1.9)) rtol = 1.0e-12
        # The left-handed ellipsoidal frame.
        G(x) = [x[2], x[3] * x[1], x[1]^2]
        Ep = coorsys_ellipsoidal(PointwiseGeometry, 2.0, 1.0)
        Ee = coorsys_ellipsoidal()
        ρ, μ, ν = coordinates(Ee)
        h₂, h₃ = symbols("h₂ h₃", positive = true)
        ce = curl(sum(G((ρ, μ, ν))[i] * unit_vectors(Ee, i) for i in 1:3), Ee)
        @test components(curl(G, Ep)([2.5, 1.5, 0.5])) ≈
            ev(components(ce), (ρ => 2.5, μ => 1.5, ν => 0.5, h₂ => 2.0, h₃ => 1.0)) rtol = 1.0e-12
        # A parameter of the field, once and nested.
        c₃(p) = components(curl(x -> p^2 .* F(x), Sp)(x₀))[3]
        @test ForwardDiff.derivative(c₃, 1.5) ≈ 2 * 1.5 * components(cp)[3] rtol = 1.0e-12
        @test ForwardDiff.derivative(p -> ForwardDiff.derivative(c₃, p), 1.5) ≈ 2 * components(cp)[3] rtol = 1.0e-12
        # The plane, and the skew gradient.
        Pp = coorsys_polar(PointwiseGeometry)
        @test curl(x -> [x[1] * sin(x[2]), x[1]^2], Pp)([1.3, 0.4]) ≈ (3 * 1.3^2 - 1.3 * cos(0.4)) / 1.3 rtol = 1.0e-12
        @test (@inferred curl(x -> [x[1] * sin(x[2]), x[1]^2], Pp)([1.3, 0.4])) isa Float64
        W = skewgrad(F, Sp)(x₀)
        a = Tens(Vec{3}((0.2, -0.4, 0.9)), normalized_basis(Sp, x₀))
        @test components(W ⋅ a) ≈ components(cp × a) / 2 rtol = 1.0e-12
    end
end
