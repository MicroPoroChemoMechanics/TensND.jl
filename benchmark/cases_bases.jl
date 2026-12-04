# =============================================================================
#  cases_bases.jl: building a basis, and expressing a tensor in another one.
#
#  A rotated basis is built at every point by the pointwise operators and by
#  every rotated inclusion of a client package; a change of basis sits under
#  every binary operation between tensors of different bases.
# =============================================================================

bcase("bases/rotated.from_angles"; group = :bases, tags = [:construction], setup = () -> (0.7, 0.4, 0.2), body = a -> RotatedBasis(a...))
bcase(
    "bases/rotated.from_matrix"; group = :bases, tags = [:construction],
    setup = () -> Matrix(basis_vectors(rotated(), :cov)), body = RotatedBasis,
)
bcase("bases/oblique.from_matrix"; group = :bases, tags = [:construction], setup = () -> [1.0 0.2 0.1; 0.0 1.1 0.3; 0.0 0.0 0.9], body = Basis)

for (name, tensor) in (("order2", sym2), ("order4", gen4), ("iso4", iso4), ("ti4", ti4), ("ortho4", ortho4))
    bcase(
        "bases/express.$name.rotated"; group = :bases, tags = [:change_of_basis],
        setup = () -> (tensor(), rotated()), body = ctx -> express(ctx[1], ctx[2]),
    )
end
bcase(
    "bases/express.order4.oblique"; group = :bases, tags = [:change_of_basis],
    setup = () -> (gen4(), oblique()), body = ctx -> express(ctx[1], ctx[2]),
)
bcase(
    "bases/canonical.order4.rotated"; group = :bases, tags = [:change_of_basis],
    setup = () -> express(gen4(), rotated()), body = canonical_components,
)

# Variance change on an orthogonal basis, and on a general one.
bcase(
    "bases/components.orthogonal.cov"; group = :bases, tags = [:variance],
    setup = () -> (ℬ = orthogonal(); (Tens(components(gen4()), ℬ), ℬ)),
    body = ctx -> components(ctx[1], ctx[2], (:cov, :cov, :cov, :cov)),
)
bcase(
    "bases/components.oblique.mixed"; group = :bases, tags = [:variance],
    setup = () -> (ℬ = oblique(); (Tens(components(sym2()), ℬ), ℬ)),
    body = ctx -> components(ctx[1], ctx[2], (:cont, :cov)),
)

# Tensors of two different rotated bases: the operation expresses one in the
# basis of the other first.
bcase(
    "bases/dcontract.two_frames"; group = :bases, tags = [:change_of_basis, :contraction],
    setup = () -> (express(gen4(), rotated()), express(gen4(), RotatedBasis(0.2, 1.1, 0.5))),
    body = ctx -> ctx[1] ⊡ ctx[2],
)
bcase(
    "bases/dcontract.ortho_frames"; group = :bases, tags = [:change_of_basis, :contraction],
    setup = () -> (ortho4(rotated()), ortho4(RotatedBasis(0.2, 1.1, 0.5))), body = ctx -> ctx[1] ⊡ ctx[2],
)
bcase("bases/components.ortho.rotated"; group = :bases, tags = [:components], setup = () -> ortho4(rotated()), body = components)
bcase("bases/inv.ortho.rotated"; group = :bases, tags = [:inverse], setup = () -> ortho4(rotated()), body = inv)
