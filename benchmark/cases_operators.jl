# =============================================================================
#  cases_operators.jl: the differential operators evaluated at a point.
#
#  A pointwise system differentiates a field by ForwardDiff in its coordinates
#  and corrects with its Christoffel symbols. The cases cover a chart with
#  closed-form Lamé coefficients (spherical, spheroidal), a system known by its
#  position vector alone, and a surface.
# =============================================================================

const X_SPH = [π / 3, π / 4, 2.0]
const X_PRO = [0.3, 0.4, 1.7]

scalar_field(x) = x[3]^2 * sin(x[1]) + cos(x[2])
vector_field(x) = [x[3] * cos(x[1]), sin(x[2]) * x[3]^2, x[3]^3]
tensor_field(x) = [x[3] sin(x[1]) 0.0; sin(x[1]) x[3]^2 cos(x[2]); 0.0 cos(x[2]) x[3]^3]
position_spherical(x) = x[3] * [sin(x[1]) * cos(x[2]), sin(x[1]) * sin(x[2]), cos(x[1])]

for (name, system, x) in (
        ("spherical", () -> coorsys_spherical(PointwiseGeometry), X_SPH),
        ("spheroidal", () -> coorsys_spheroidal(PointwiseGeometry, 1.5), X_PRO),
        ("position", () -> CoordinateSystem(position_spherical, 3), X_SPH),
    )
    bcase("operators/$name.christoffel"; group = :operators, tags = [:geometry], setup = system, body = CS -> christoffel(CS, x))
    bcase("operators/$name.basis"; group = :operators, tags = [:geometry], setup = system, body = CS -> normalized_basis(CS, x))
    bcase("operators/$name.grad.scalar"; group = :operators, tags = [:grad], setup = system, body = CS -> grad(scalar_field, CS)(x))
    bcase("operators/$name.grad.vector"; group = :operators, tags = [:grad], setup = system, body = CS -> grad(vector_field, CS)(x))
    bcase("operators/$name.symgrad.vector"; group = :operators, tags = [:grad], setup = system, body = CS -> symgrad(vector_field, CS)(x))
    bcase("operators/$name.div.vector"; group = :operators, tags = [:div], setup = system, body = CS -> divergence(vector_field, CS)(x))
    bcase("operators/$name.div.tensor"; group = :operators, tags = [:div], setup = system, body = CS -> divergence(tensor_field, CS)(x))
    bcase("operators/$name.laplacian.scalar"; group = :operators, tags = [:laplacian], setup = system, body = CS -> laplacian(scalar_field, CS)(x))
    bcase("operators/$name.hess.scalar"; group = :operators, tags = [:hess], setup = system, body = CS -> hess(scalar_field, CS)(x))
    bcase("operators/$name.curl.vector"; group = :operators, tags = [:curl], setup = system, body = CS -> curl(vector_field, CS)(x))
end

# A sphere of radius 2 as a surface: its geometry and the operators on it.
let u = [π / 3, π / 4], sphere = () -> Submanifold(v -> 2.0 * [sin(v[1]) * cos(v[2]), sin(v[1]) * sin(v[2]), cos(v[1])], 3)
    bcase("operators/surface.christoffel"; group = :operators, tags = [:surface, :geometry], setup = sphere, body = S -> christoffel(S, u))
    bcase("operators/surface.curvature"; group = :operators, tags = [:surface, :geometry], setup = sphere, body = S -> curvature(S, u))
    bcase("operators/surface.grad.scalar"; group = :operators, tags = [:surface, :grad], setup = sphere, body = S -> grad(v -> cos(v[1]) * sin(v[2]), S)(u))
    bcase("operators/surface.laplacian.scalar"; group = :operators, tags = [:surface, :laplacian], setup = sphere, body = S -> laplacian(v -> cos(v[1]) * sin(v[2]), S)(u))
end
