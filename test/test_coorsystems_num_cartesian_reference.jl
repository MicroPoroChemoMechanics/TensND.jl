# Pointwise differential operators against Cartesian references.
#
# A field is given by its Cartesian components as a function of the Cartesian
# point; its operators there are plain derivatives, taken by ForwardDiff. The
# same field is handed to the pointwise operators by its components in the
# normalized basis of a chart, as a function of the coordinates: the result,
# brought back to the canonical basis by the frame of the chart at the point,
# must be the Cartesian one. The frame is read from the Jacobian of the chart,
# not from its closed form.
@testsection "Pointwise operators against Cartesian references" begin

    # Columns: the unit tangent vectors of the coordinate lines.
    function frame(OM, x)
        J = ForwardDiff.jacobian(OM, x)
        return J ./ sqrt.(sum(abs2, J; dims = 1))
    end

    # Cartesian fields of space, none of them harmonic nor divergence-free.
    Φ(X) = X[1]^2 * X[2] + sin(X[3]) * X[1] + X[2]^3
    V(X) = [X[1] * X[2] + X[3]^2, sin(X[1]) + X[2] * X[3], X[1]^2 - X[2]^2 + X[3]^3]
    T(X) = [
        X[1]^2 + X[2]   X[2] * X[3]      sin(X[1])
        X[3]^2          X[1] * X[2]^2    X[2] + X[3]
        X[1] * X[3]     cos(X[2])        X[3]^3 + X[1]
    ]
    # The same in the plane.
    Φ₂(X) = X[1]^2 * X[2] + X[2]^3
    V₂(X) = [X[1] * X[2] + X[2]^2, sin(X[1]) + X[2]^3]

    ∇(F, X) = ForwardDiff.jacobian(F, X)                       # [a, i] = ∂ᵢFₐ
    Δ(F, X) = [tr(ForwardDiff.hessian(Y -> F(Y)[a], X)) for a in eachindex(F(X))]
    ∇T(X) = reshape(ForwardDiff.jacobian(Y -> vec(T(Y)), X), 3, 3, 3)   # [a, b, i] = ∂ᵢT_ab

    function check_space(CS, OM, x₀; rtol = 1.0e-10)
        X₀ = OM(x₀)
        R = frame(OM, x₀)
        local_frame(x) = frame(OM, x)
        φ(x) = Φ(OM(x))
        v(x) = transpose(local_frame(x)) * V(OM(x))
        t(x) = (Q = local_frame(x); transpose(Q) * T(OM(x)) * Q)

        # Scalar field: gradient, Hessian, Laplacian.
        @test R * Array(grad(φ, CS)(x₀)) ≈ ForwardDiff.gradient(Φ, X₀) rtol = rtol
        @test R * Array(hess(φ, CS)(x₀)) * transpose(R) ≈ ForwardDiff.hessian(Φ, X₀) rtol = rtol
        @test laplacian(φ, CS)(x₀) ≈ tr(ForwardDiff.hessian(Φ, X₀)) rtol = rtol

        # Vector field: gradient and its parts, divergence, Laplacian.
        G = R * Array(grad(v, CS)(x₀)) * transpose(R)
        @test G ≈ ∇(V, X₀) rtol = rtol
        @test R * Array(symgrad(v, CS)(x₀)) * transpose(R) ≈ (∇(V, X₀) + transpose(∇(V, X₀))) / 2 rtol = rtol
        @test R * Array(skewgrad(v, CS)(x₀)) * transpose(R) ≈ (∇(V, X₀) - transpose(∇(V, X₀))) / 2 rtol = rtol
        @test divergence(v, CS)(x₀) ≈ tr(∇(V, X₀)) rtol = rtol
        @test R * Array(laplacian(v, CS)(x₀)) ≈ Δ(V, X₀) rtol = rtol

        # The covariant derivative with respect to the coordinate i is the
        # derivative along e_i times the Lamé coefficient χᵢ: R ⋅ ∂ᵢv = χᵢ (∇V) ⋅ e_i.
        χ = lame_coefficients(CS, x₀)
        for i in 1:3
            @test R * Array(∂(v, i, CS, x₀)) ≈ χ[i] * ∇(V, X₀) * R[:, i] rtol = rtol
            @test ∂(φ, i, CS, x₀) ≈ χ[i] * dot(ForwardDiff.gradient(Φ, X₀), R[:, i]) rtol = rtol
        end

        # Field of order 2, not symmetric: gradient and divergence.
        ∇t = Array(grad(t, CS)(x₀))
        ∇t_canonical = [sum(R[a, p] * R[b, q] * R[i, s] * ∇t[p, q, s] for p in 1:3, q in 1:3, s in 1:3) for a in 1:3, b in 1:3, i in 1:3]
        @test ∇t_canonical ≈ ∇T(X₀) rtol = rtol
        @test R * Array(divergence(t, CS)(x₀)) ≈ [sum(∇T(X₀)[a, i, i] for i in 1:3) for a in 1:3] rtol = rtol
        return nothing
    end

    @testsection "charts of space" begin
        charts = (
            (coorsys_spherical(PointwiseGeometry), SphericalChart(), [0.9, 0.7, 1.8]),
            (coorsys_cylindrical(PointwiseGeometry), CylindricalChart(), [1.4, 0.6, -0.5]),
            (coorsys_spheroidal(PointwiseGeometry, 1.3), ProlateSpheroidalChart(1.3), [0.8, 0.4, 1.7]),
            (coorsys_spheroidal_oblate(PointwiseGeometry, 0.7), OblateSpheroidalChart(0.7), [0.8, 0.4, 1.1]),
        )
        for (CS, chart, x₀) in charts
            check_space(CS, x -> collect(coords_to_cartesian(chart, x)), x₀)
        end
    end

    @testsection "system given by its position vector" begin
        # Parabolic cylinder coordinates: orthogonal, no chart of the package.
        OM(x) = [(x[1]^2 - x[2]^2) / 2, x[1] * x[2], x[3]]
        check_space(CoordinateSystem(OM, 3), OM, [1.2, 0.7, 0.4])
    end

    @testsection "polar chart of the plane" begin
        CS = coorsys_polar(PointwiseGeometry)
        OM(x) = collect(coords_to_cartesian(PolarChart(), x))
        x₀ = [1.6, 0.9]
        X₀ = OM(x₀)
        R = frame(OM, x₀)
        φ(x) = Φ₂(OM(x))
        v(x) = transpose(frame(OM, x)) * V₂(OM(x))
        @test R * Array(grad(φ, CS)(x₀)) ≈ ForwardDiff.gradient(Φ₂, X₀) rtol = 1.0e-10
        @test R * Array(hess(φ, CS)(x₀)) * transpose(R) ≈ ForwardDiff.hessian(Φ₂, X₀) rtol = 1.0e-10
        @test R * Array(grad(v, CS)(x₀)) * transpose(R) ≈ ∇(V₂, X₀) rtol = 1.0e-10
        @test divergence(v, CS)(x₀) ≈ tr(∇(V₂, X₀)) rtol = 1.0e-10
        @test R * Array(laplacian(v, CS)(x₀)) ≈ Δ(V₂, X₀) rtol = 1.0e-10
    end

    @testsection "Hessian on the sphere in closed form" begin
        # ∇∇(r²) = 2·𝟏, and ∇∇(r) = (𝟏 − e_r ⊗ e_r) / r.
        CS = coorsys_spherical(PointwiseGeometry)
        x₀ = [π / 3, π / 4, 2.0]
        @test Array(hess(x -> x[3]^2, CS)(x₀)) ≈ 2 * Matrix(I, 3, 3) atol = 1.0e-12
        @test Array(hess(x -> x[3], CS)(x₀)) ≈ Diagonal([1, 1, 0]) / x₀[3] atol = 1.0e-12
    end
end
