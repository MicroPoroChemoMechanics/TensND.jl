# Coordinate systems whose natural vectors are not orthogonal: oblique Cartesian
# coordinates (exact geometry) and a curved oblique chart (pointwise geometry).
#
# The references are independent of the operators tested: a field is given in
# Cartesian coordinates, so that its gradient, Laplacian, divergence, curl and
# Hessian are those of Cartesian calculus at the image point; a field given in
# the coordinates is checked against the Voss–Weyl formula
# Δh = (1/√g) ∂ᵢ(√g gⁱʲ ∂ⱼh), computed from the metric by nested ForwardDiff.
# docs/src/theory/curvilinear.md, section "Oblique Cartesian coordinates".

import Symbolics

@testsection "Oblique coordinates" begin

    cc(t) = canonical_components(t)
    # The unit vectors of a chart at a point, and the components of a Cartesian
    # vector or order-2 tensor on them, contravariant: what a field of the
    # pointwise geometry returns.
    unit_frame(OM, q) = (J = ForwardDiff.jacobian(OM, q); J ./ sqrt.(sum(abs2, J; dims = 1)))
    on_frame(OM, V) = q -> unit_frame(OM, q) \ V(OM(q))
    on_frame2(OM, S) = q -> (Ei = inv(unit_frame(OM, q)); Ei * S(OM(q)) * transpose(Ei))

    @testset "oblique Cartesian coordinates, exact geometry" begin
        x = SymPyPythonCall.symbols("x1 x2 x3", real = true)
        A = SymPyPythonCall.Sym[1 1 // 2 0; 0 1 1 // 3; 0 0 2]     # columns: the axes aᵢ
        Obl = CoordinateSystem(sum(x[i] * Tens(A[:, i]) for i in 1:3), x)
        @test all(iszero, christoffel(Obl))
        @test basis_vectors(natural_basis(Obl)) == A
        g, gi = transpose(A) * A, inv(transpose(A) * A)
        @test metric(natural_basis(Obl), :cov) == g
        f = SymPyPythonCall.SymFunction("f", real = true)(x...)
        lap = sum(gi[i, j] * SymPyPythonCall.diff(f, x[i], x[j]) for i in 1:3, j in 1:3)
        @test SymPyPythonCall.simplify(laplacian(f, Obl) - lap) == 0
        ∂f = [SymPyPythonCall.diff(f, xi) for xi in x]
        @test all(iszero, SymPyPythonCall.simplify.(components(grad(f, Obl), natural_basis(Obl), (:cov,)) - ∂f))
        v = [SymPyPythonCall.SymFunction("v$i", real = true)(x...) for i in 1:3]
        V = sum(v[i] * Tens(A[:, i]) for i in 1:3)
        @test SymPyPythonCall.simplify(divergence(V, Obl) - sum(SymPyPythonCall.diff(v[i], x[i]) for i in 1:3)) == 0

        # Symbolics, in the plane: the components of a symbolic tensor in a
        # non-orthogonal basis (the change of basis compared its matrix with
        # the identity, which a symbolic matrix cannot answer)
        Symbolics.@variables z1 z2
        An = [2 1; 0 1]
        P = CoordinateSystem(z1 * Tens(Symbolics.Num.(An[:, 1])) + z2 * Tens(Symbolics.Num.(An[:, 2])), (z1, z2))
        q = z1^3 * z2 + z2^2
        Hq = Symbolics.hessian(q, [z1, z2])
        pt = Dict(z1 => 0.3, z2 => -0.7)
        ev(e) = Float64(Symbolics.value(Symbolics.substitute(e, pt; fold = Val(true))))
        @test ev(laplacian(q, P)) ≈ sum(inv(transpose(An) * An) .* ev.(Hq))
        s = Symbolics.@variables(s)[1]
        u = Tens(Symbolics.Num[1, s])
        Bs = Basis(Symbolics.Num[1 s; 0 2])
        @test ev.(Symbolics.substitute.(components(u, Bs, (:cov,)), Ref(Dict(s => 0.4)))) ≈
            components(Tens([1.0, 0.4]), Basis([1 0.4; 0 2]), (:cov,))
        # an order 3, between two rotated bases of a symbolic angle (a change
        # of basis between orthonormal bases took the same shortcut)
        θ = Symbolics.@variables(θ)[1]
        a3 = rand(3, 3, 3)
        c3 = components(Tens(Symbolics.Num.(a3), RotatedBasis(θ, 0, 0)), RotatedBasis(0, θ, 0))
        c3f = components(Tens(a3, RotatedBasis(0.3, 0, 0)), RotatedBasis(0, 0.3, 0))
        @test Float64.(Symbolics.value.(Symbolics.substitute.(c3, Ref(Dict(θ => 0.3)); fold = Val(true)))) ≈ c3f
    end

    @testset "curved oblique chart, pointwise geometry" begin
        OM(q) = [q[1] * cos(q[2]), q[1] * sin(q[2]) + 0.3 * q[3], q[3] + 0.4 * q[1] * q[2]]
        CS = CoordinateSystem(OM, 3)
        q0 = [1.3, 0.7, -0.4]
        X0 = OM(q0)
        J = ForwardDiff.jacobian(OM, q0)
        F(X) = sin(X[1]) * X[2]^2 + X[3] * X[1]
        V(X) = [X[1] * X[2] * X[3], X[1]^2, sin(X[1] * X[2]) + X[3]^2]
        S(X) = [X[1] X[2] X[3]; X[2]^2 X[3] 1.0; X[1] * X[3] 0.0 X[2]]
        f(q) = F(OM(q))
        v, s = on_frame(OM, V), on_frame2(OM, S)
        ∇V = ForwardDiff.jacobian(V, X0)
        ∇S = reshape(ForwardDiff.jacobian(X -> vec(S(X)), X0), 3, 3, 3)

        @test normalized_basis(CS, q0) isa Basis
        @test basis_vectors(normalized_basis(CS, q0)) ≈ unit_frame(OM, q0)
        @test basis_vectors(natural_basis(CS, q0)) ≈ J
        for i in 1:3
            @test cc(natural_vectors(CS, q0, i, :cov)) ≈ J[:, i]
            @test cc(natural_vectors(CS, q0, i, :cont)) ≈ transpose(inv(J))[:, i]
            @test cc(unit_vectors(CS, q0, i)) ≈ unit_frame(OM, q0)[:, i]
        end
        @test cc(grad(f, CS)(q0)) ≈ ForwardDiff.gradient(F, X0)
        @test laplacian(f, CS)(q0) ≈ tr(ForwardDiff.hessian(F, X0))
        @test cc(hess(f, CS)(q0)) ≈ ForwardDiff.hessian(F, X0)
        @test cc(grad(v, CS)(q0)) ≈ ∇V
        @test divergence(v, CS)(q0) ≈ tr(∇V)
        @test cc(symgrad(v, CS)(q0)) ≈ (∇V + transpose(∇V)) / 2
        @test cc(skewgrad(v, CS)(q0)) ≈ (∇V - transpose(∇V)) / 2
        @test cc(curl(v, CS)(q0)) ≈ [∇V[3, 2] - ∇V[2, 3], ∇V[1, 3] - ∇V[3, 1], ∇V[2, 1] - ∇V[1, 2]]
        @test cc(divergence(s, CS)(q0)) ≈ [sum(∇S[i, j, j] for j in 1:3) for i in 1:3]

        # Voss–Weyl, with a parameter of the chart carried as a dual
        h(q) = q[1]^2 * q[2] + cos(q[3])
        chart(c) = p -> [p[1] * cos(p[2]), p[1] * sin(p[2]) + c * p[3], p[3] + 0.4 * p[1] * p[2]]
        function voss_weyl(c, q)
            G(p) = (Jp = ForwardDiff.jacobian(chart(c), p); transpose(Jp) * Jp)
            flux(p) = sqrt(det(G(p))) * (G(p) \ ForwardDiff.gradient(h, p))
            return tr(ForwardDiff.jacobian(flux, q)) / sqrt(det(G(q)))
        end
        lap(c) = laplacian(h, CoordinateSystem(chart(c), 3))(q0)
        @test lap(0.3) ≈ voss_weyl(0.3, q0)
        @test ForwardDiff.derivative(lap, 0.3) ≈ ForwardDiff.derivative(c -> voss_weyl(c, q0), 0.3)
    end

    @testset "plane: pointwise against exact" begin
        OM2(q) = [q[1] + q[2] / 2, q[2] * (1 + q[1] / 5)]
        P = CoordinateSystem(OM2, 2)
        p0 = [0.4, 1.2]
        F2(X) = X[1]^3 * X[2]
        V2(X) = [X[2]^2, X[1] * X[2]]
        D = ForwardDiff.jacobian(V2, OM2(p0))
        v2 = on_frame(OM2, V2)
        @test laplacian(q -> F2(OM2(q)), P)(p0) ≈ tr(ForwardDiff.hessian(F2, OM2(p0)))
        @test curl(v2, P)(p0) ≈ D[2, 1] - D[1, 2]
        @test divergence(v2, P)(p0) ≈ tr(D)
        # the exact geometry of the same chart
        y = SymPyPythonCall.symbols("y1 y2", real = true)
        Pe = CoordinateSystem(Tens(OM2(collect(y))), y)
        h = y[1]^2 * y[2]^3
        at = Dict(y[1] => p0[1], y[2] => p0[2])
        @test Float64(SymPyPythonCall.N(SymPyPythonCall.subs(laplacian(h, Pe), at...))) ≈
            laplacian(q -> q[1]^2 * q[2]^3, P)(p0)
    end
end
