# =============================================================================
#  cases_fields.jl: plane waves of an elastic medium, and harmonic functions.
# =============================================================================

let direction = [0.3, 0.5, 0.8] / norm([0.3, 0.5, 0.8])
    bcase(
        "fields/acoustic_tensor.gen"; group = :fields, tags = [:waves],
        setup = gen4, body = C -> acoustic_tensor(C, direction),
    )
    for (name, tensor) in (("ti", ti4), ("gen", gen4))
        bcase(
            "fields/plane_waves.$name"; group = :fields, tags = [:waves], setup = tensor,
            body = C -> plane_waves(C, 2.7, direction), checksum = w -> default_checksum(w.velocity),
        )
    end
    bcase(
        "fields/acoustic_components.pernode"; group = :fields, tags = [:waves, :pernode],
        setup = () -> canonical_components(gen4()), body = C -> sym3_inv(acoustic_components(C, direction)...),
    )
end

let x = [0.3, -0.4, 0.5]
    bcase("fields/solid_harmonics.regular.n8"; group = :fields, tags = [:harmonics], setup = () -> x, body = y -> regular_solid_harmonics(y, 8))
    bcase("fields/solid_harmonics.irregular.n8"; group = :fields, tags = [:harmonics], setup = () -> x, body = y -> irregular_solid_harmonics(y, 8))
    bcase(
        "fields/lattice_harmonics.n4"; group = :fields, tags = [:harmonics, :lattice],
        setup = () -> x, body = y -> lattice_solid_harmonics(y, (1.0, 1.2, 0.9), 4),
    )
end
