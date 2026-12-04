# =============================================================================
#  cases_algebra.jl: components, contractions and inverses of the tensor types.
#
#  The closed forms of the structured types (isotropic, transversely isotropic,
#  orthotropic) against the dense path of a generic tensor, in space and in the
#  plane. The isotropic cases are the controls: they run on two stored
#  coefficients and no planned change reaches them.
# =============================================================================

for (name, tensor, control) in (("iso", iso4, true), ("ti", ti4, false), ("ortho", ortho4, false), ("gen", gen4, false))
    bcase(
        "algebra/getindex.$name"; group = :algebra, tags = [:components], control, setup = tensor,
        body = t -> t[1, 1, 1, 1] + t[1, 2, 1, 2] + t[3, 3, 3, 3], checksum = r -> Float64[r],
    )
    bcase("algebra/components.$name"; group = :algebra, tags = [:components], setup = tensor, body = components)
    bcase("algebra/mandel.$name"; group = :algebra, tags = [:components, :km], setup = tensor, body = mandel)
    bcase("algebra/inv.$name"; group = :algebra, tags = [:inverse], control, setup = tensor, body = inv)
end

for (name, a, b, control) in (
        ("iso_iso", iso4, iso4, true), ("ti_ti", ti4, ti4, false), ("ortho_ortho", ortho4, ortho4, false),
        ("iso_ortho", iso4, ortho4, false), ("iso_ti", iso4, ti4, false), ("ti_gen", ti4, gen4, false),
        ("gen_gen", gen4, gen4, false),
    )
    bcase(
        "algebra/dcontract.$name"; group = :algebra, tags = [:contraction], control,
        setup = () -> (a(), b()), body = ctx -> ctx[1] ⊡ ctx[2],
    )
end

# The chain of a dilute concentration tensor, ℂ₁ ⊡ (𝕀 + ℙ ⊡ δℂ)⁻¹.
for (name, a) in (("iso", iso4), ("ti", ti4), ("gen", gen4))
    bcase(
        "algebra/concentration.$name"; group = :algebra, tags = [:contraction, :inverse],
        setup = () -> (inv(a()) / 3, a() - iso4(), one(a())),
        body = ctx -> inv(ctx[3] + ctx[1] ⊡ (ctx[2])),
    )
end

bcase("algebra/from_mandel.gen"; group = :algebra, tags = [:km], setup = () -> KM_TRI, body = M -> from_mandel(M, CB3))
bcase(
    "algebra/contract.order2_order4"; group = :algebra, tags = [:contraction],
    setup = () -> (gen4(), sym2()), body = ctx -> ctx[1] ⊡ ctx[2],
)
bcase(
    "algebra/otimes.order2"; group = :algebra, tags = [:product],
    setup = () -> (sym2(), sym2()), body = ctx -> ctx[1] ⊗ ctx[2],
)
bcase("algebra/norm.gen"; group = :algebra, tags = [:components], setup = gen4, body = norm, checksum = r -> Float64[r])

# The plane: the same algebra on tensors of dimension 2.
let iso2 = () -> TensISO{2}(40.0, 24.0), gen2 = () -> from_mandel([210.0 80.0 5.0; 80.0 195.0 -2.0; 5.0 -2.0 60.0])
    bcase("algebra/plane.inv.iso"; group = :algebra, tags = [:plane, :inverse], setup = iso2, body = inv)
    bcase("algebra/plane.inv.gen"; group = :algebra, tags = [:plane, :inverse], setup = gen2, body = inv)
    bcase(
        "algebra/plane.dcontract.gen_gen"; group = :algebra, tags = [:plane, :contraction],
        setup = () -> (gen2(), gen2()), body = ctx -> ctx[1] ⊡ ctx[2],
    )
end
