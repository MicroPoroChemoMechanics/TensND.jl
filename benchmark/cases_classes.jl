# =============================================================================
#  cases_classes.jl: symmetry classes of a tensor.
#
#  Projection onto a class with a given or a searched orientation, the averages
#  over the rotations, the functions of a tensor and the distances built on
#  them.
# =============================================================================

const AXIS = (0.0, 0.0, 1.0)

bcase("classes/isotropify.gen"; group = :classes, tags = [:average], setup = gen4, body = isotropify)
bcase("classes/transverse_isotropify.gen"; group = :classes, tags = [:average], setup = gen4, body = t -> transverse_isotropify(t, AXIS))
bcase("classes/ti_average_mandel"; group = :classes, tags = [:average], setup = () -> KM_TRI, body = M -> ti_average_mandel(M, AXIS))
bcase(
    "classes/ti_average_matrix"; group = :classes, tags = [:average],
    setup = () -> [3.0 0.5 0.3; 0.5 2.0 0.2; 0.3 0.2 1.5], body = M -> ti_average_matrix(M, AXIS),
)

for class in (:ISO, :TI, :ORTHO, :CUBIC)
    bcase(
        "classes/project.$class.given"; group = :classes, tags = [:projection],
        setup = gen4, body = t -> class === :ISO ? project(t, class) : class === :TI ? project(t, class, [0.0, 0.0, 1.0]) : project(t, class, CB3),
        checksum = r -> default_checksum((r[1], r[2])),
    )
end
for class in (:TI, :ORTHO, :CUBIC)
    bcase(
        "classes/project.$class.searched"; group = :classes, tags = [:projection, :search],
        setup = () -> express(gen4(), rotated()), body = t -> project(t, class), checksum = r -> default_checksum((r[1], r[2])),
    )
end
bcase(
    "classes/best_sym_tens"; group = :classes, tags = [:projection, :search],
    setup = () -> express(ti4(), rotated()), body = best_sym_tens, checksum = r -> default_checksum(r isa Tuple ? first(r) : r),
)

for (name, tensor) in (("iso", iso4), ("ti", ti4), ("gen", gen4))
    bcase("classes/tensor_function.log.$name"; group = :classes, tags = [:function], setup = tensor, body = t -> tensor_function(log, t))
end
bcase(
    "classes/distance.log_euclidean"; group = :classes, tags = [:function, :distance],
    setup = () -> (gen4(), from_mandel(KM_TRI + 5I, CB3)), body = ctx -> tensor_distance(ctx[1], ctx[2], LogEuclideanDistance()),
    checksum = r -> Float64[r],
)
