# Changelog

## v0.23.1 — complex scalars: the Hermitian inner product and parts, inferred rebuilt tensors

### Added

- `inner(t1, t2)`, the Hermitian inner product of two tensors of the same order:
  the full contraction of the conjugate of `t1` with `t2`, so that complex
  tensors have a sesquilinear form beside the bilinear contractions `⋅`, `⊡`,
  `⊙`, which are unchanged. On real components it is the plain contraction.
- `hermitianpart` (a method of `LinearAlgebra.hermitianpart`) and
  `skewhermitianpart` for tensors of order 2 and 4, in the symmetry class of the
  tensor: the Hermitian part of a complex modulus `ℂ′ + i ℂ″` is `ℂ′`, its
  skew-Hermitian part `i ℂ″`. On real components they are the symmetric and
  skew parts (major at order 4).
- The theory page on bases and variance states what complex scalars mean in
  `TensND`: the complexified space with the bilinear extension of the scalar
  product, what positivity no longer gives (isotropic vectors, normalization),
  and why the Hermitian form is not the scalar product of the space.

### Fixed

- The adjoint `A'` of an isotropic or cubic tensor with complex coefficients
  returned the tensor itself; it is now its conjugate. Real tensors are
  unchanged.
- A tensor rebuilt from an array in a basis known by its type (the result of
  `conj`, `transpose`, `+`, `/`, `symmetric`, `majorsymmetric` and the
  other operations that compute canonical components) had a type Julia could
  not infer, because the dimension was read from the array at run time; it is
  now taken from the basis type, and these operations are inferred up to the
  choice between symmetric and full storage, which depends on the values. The
  stored components and that choice are unchanged.

### Performance

- A tensor built from an array in a given basis stores its components at the
  dimension of the basis type, without the dynamic dispatch the run-time
  dimension cost: measured on one machine, in one process, from a 3×3 matrix
  370–440 ns before and 12–15 ns after, from a 3×3×3×3 array 503 ns and
  107 ns, from a vector 1008 ns and 5 ns. Results are bit for bit those of
  0.23.0 on the benchmark suite.

### Documentation

- The transpose is written after the tensor, `a^{\!T}`, `𝕋^{\!T}`, as in
  MeanFieldHomogenization, on every page and in every docstring; the
  nomenclature test refuses the other spellings.
- The operators of orthogonal coordinate systems (gradient, divergence,
  Laplacian, curl) are proved on the curvilinear theory page, in folded proofs:
  the divergence through the Voss–Weyl formula, itself from Jacobi's formula.

## v0.23.0 — oblique charts in the pointwise geometry, symbolic components in a non-orthogonal basis

### Breaking changes

- A pointwise system built from its position vector,
  `CoordinateSystem(OM_func, dim)`, now accepts any chart, orthogonal or not,
  and its normalized basis is a general `Basis` at every point, where it was a
  `RotatedBasis`. On an orthogonal chart the operators give the same values up
  to rounding; code that relied on the type of `normalized_basis(CS, x)` for
  such a system must accept a `Basis`. The predefined pointwise systems and the
  pointwise `Submanifold` keep their `RotatedBasis` and their results.
- The pointwise operators (`grad`, `divergence`, `laplacian`, `hess`,
  `symgrad`, `skewgrad`, `curl`, `∂`), and `OM_func` for a system or a
  pointwise `Submanifold` built from its position vector, receive the
  coordinates as a static vector (`SVector`) rather than a `Vector`: a field
  that indexes its argument or computes with it is unaffected, one that
  requires a `Vector` must accept any `AbstractVector`.
- The normalized basis of a predefined orthogonal pointwise system is a
  `RotatedBasis` at every point, including the points where it is the
  identity, where it was a `CanonicalBasis`; the Cartesian pointwise system
  keeps its `CanonicalBasis`. The values are unchanged.
- `PointwiseGeometry` has a fourth type parameter, which says whether the unit
  vectors are orthogonal; the three-argument constructor still builds an
  orthogonal geometry.

### Performance

- The pointwise operators are inferred: the point enters ForwardDiff as a
  static vector, so that the chunk is the number of coordinates, and every
  result is built at the dimension and order its type carries. Against 0.22.1,
  on the predefined systems, the pointwise submanifold and a system built from
  its position vector, `laplacian` takes 73 % to 83 % less time, `divergence`
  64 % to 82 %, `hess` 65 %, `grad` 34 % to 64 % and a derivative of the
  Laplacian with respect to the point 78 %; `curl` and `normalized_basis` are
  unchanged on the predefined systems.
- A system built from its position vector evaluates the Jacobian of `OM_func`
  once per point and reads the Lamé coefficients, the metric and the volume
  factor from it: its `curl` takes 72 % less time.

### Fixed

- The operators of `CoordinateSystem(OM_func, dim)` on a chart whose natural
  vectors are not orthogonal were wrong without warning: the gradient returned
  covariant components on the unit vectors as if they were contravariant ones,
  so that the gradient, the Laplacian, the Hessian and `symgrad` were wrong, and
  `curl` lowered the field without the metric. The gradient now raises its last
  index with the metric of the normalized basis and `curl` lowers the field with
  it; the divergence and the covariant derivative `∂` were already right. On an
  orthogonal chart the metric is the identity.
- `natural_vectors` and `unit_vectors` of a pointwise system declared the
  variance of their components the wrong way round (`𝐚ᵢ` and `𝐞ᵢ` covariant,
  `𝐚ⁱ` contravariant); this was invisible on an orthonormal frame and is
  corrected for an oblique one.
- The components of a `Symbolics.Num` tensor in a basis that is not
  orthogonal, and those of a tensor of order other than 1, 2 or 4 between two
  orthonormal bases of symbolic entries, failed: the change of basis compared
  its matrix with the identity, which a symbolic matrix cannot answer. The
  comparison is now exact (`isone`), which also requires the derivatives of a
  ForwardDiff matrix to vanish before the change is skipped. Values are
  unchanged for numbers.

### Documentation

- *Bases and variance* starts from linear forms and the dual space, then uses
  the scalar product to identify the dual with the space: the metric is the
  matrix of that identification and the dual basis its image. The tensor
  product of vectors and the representations of a tensor are defined before
  they are used. *Tensor algebra* defines the contraction of a tensor and the
  contracted products before the box products that use them, and states the
  two conventions of the double contraction and the precautions they call for.
  The order follows Salençon (2001), Appendix I.
- *Curvilinear differential calculus* has a section on oblique coordinates:
  oblique Cartesian axes, then curved oblique charts, with the divergence and
  the Laplacian in Voss–Weyl form, and how the pointwise geometry handles them.
  A new tutorial, *Oblique coordinates*, checks the formulas symbolically for
  any angle and numerically on a curved oblique chart.
- The docstring of `contract` says what it computes.

## v0.22.1 — the frame of the spheroidal charts under a derivative of the azimuth, box products on a general basis

### Fixed

- `unit_vectors` of `ProlateSpheroidalChart` and `OblateSpheroidalChart` took
  the element type of the frame from the two meridian coordinates only: an
  azimuth carrying a ForwardDiff derivative, with the other coordinates plain
  numbers, failed to convert to `Float64`. The frame now takes the type of an
  entry that reads the three coordinates, and its derivative along any one of
  them is that of the frame with all three promoted. Values are unchanged.
- `otimesl` and `⊠ˢ` (`otimesul`) on a basis that is not orthonormal declared
  index levels that did not follow the arrays they computed, so that their
  canonical components were wrong as soon as the operands mixed covariant and
  contravariant indices. The levels now follow the placement of the indices.
  Orthonormal bases are not affected.
- `a ⊠ˢ b` is the half-sum `(a_ik b_jl + a_il b_jk)/2` on every storage, the
  definition the documentation states, whose action on an order-2 tensor `x`
  is that of `a ⊠ b` on the symmetric part of `x`. On operands stored as
  `Tensors` second-order tensors (a canonical `Tens` of a dense matrix among
  them) it returned the part of `a ⊠ b` symmetric in both pairs. The results
  change for `a ≠ b` taken alone; `a ⊠ˢ a` (so `𝕀 = 𝟏 ⊠ˢ 𝟏` and
  `rotation_tensor4`) and the sums `a ⊠ˢ b + b ⊠ˢ a` are unchanged.

### Documentation

- The theory of tensor algebra follows the page on bases and variance: each
  product is defined by its action, then in components of any variance; the
  box products by their action on an order-2 tensor as well as by their
  components.
- The docstring of `AbstractTens` names `order(t)` as the order of a tensor
  (`ndims(t)`, as for any array).

## v0.22.0 — one transpose at order 4, permutation of the indices, means over the directions

The transpose of a fourth-order tensor had two meanings: the minor one,
`Tᵢⱼₖₗ ↦ Tⱼᵢₗₖ`, on a full tensor, and the major one, `Tᵢⱼₖₗ ↦ Tₖₗᵢⱼ`, on the
structured classes. It now has one, the major transpose, on every type: the
transpose of the linear map `ε ↦ T ⊡ ε` and of its Kelvin–Mandel matrix. The
indices of a tensor can be permuted, a function of the direction is averaged
over the circle or the sphere by a public quadrature, and the norm, the order
and the principal invariants are available at any order or dimension.

### Breaking

- `transpose(t)` of a **full** fourth-order tensor (`Tens` of order 4, in any
  basis) returns the major transpose `Tₖₗᵢⱼ` instead of the minor one `Tⱼᵢₗₖ`,
  and `t'` its conjugate. The structured classes (`TensISO`, `TensCubic`,
  `TensTI`, `TensOrtho`, the lazy tensors) already answered the major
  transpose and are unchanged. This differs from Tensors.jl, whose `transpose`
  of a fourth-order tensor is the minor one: the former result is
  `minortranspose(t)`. A tensor that has the minor symmetries, as a stiffness
  or a compliance, is its own minor transpose, so code that transposed such
  tensors to exchange the two pairs was getting the tensor back unchanged.
- The compat bound: below 1.0 a minor bump is breaking for the resolver, so a
  package with `TensND = "0.21"` must widen it to accept `0.22`.

### Added

- `majortranspose` and `minortranspose`, exported, on every tensor type; the
  minor transpose of a class that has the minor symmetries is the tensor
  itself.
- `permutedims(t, perm)` on a tensor of any order: index `k` of the result is
  index `perm[k]` of `t`, the basis is kept and the variances follow. A
  structured tensor stays structured when the permutation preserves its
  symmetries (within a pair, or the exchange of the two pairs) and becomes a
  full tensor otherwise.
- `circle_mean(f)` and `sphere_mean(f)`: the mean of a function of the unit
  vector over the circle and over the sphere, by a Gauss–Legendre rule in the
  cosine of the polar angle and the trapezoidal rule in the azimuth. `f`
  receives a unit `Tens` of order 1 and returns a number or a tensor; the
  nodes are computed in the floating-point type asked (`T = BigFloat` for a
  reference), and `even = true` halves the work for an even function.
- `norm` and `sqnorm` at any order (orders 1, 2 and 4 keep their values).
- `order(t)`, the number of indices of a tensor or of a tensor type.
- `invariants(t)`, the principal invariants of a second-order tensor in any
  dimension, exact on integers and symbols.
- `semiaxes(chart, ξ)`, the semi-axes of the confocal quadric of a spheroidal
  or ellipsoidal chart through a radial coordinate, and `spheroidal_chart(a,
  b)`, the prolate or oblate chart, with its radial coordinate, of a spheroid
  given by its semi-axes.

## v0.21.0 — harmonics from one center to another, three ways; Lamé functions with derivatives and in extended precision

A decaying solid harmonic about one center was already expanded on the regular
ones about another. The two other expansions are added, for the scalar
harmonics and for the solutions of the Lamé equation: a regular field on the
regular ones, a finite and exact sum, and a decaying field on the decaying
ones, a series that holds away from the two centers. With them a field given
by its series about one center is carried to a second center on either side of
it, which is what a body bounded by two spheres of different centers asks.

The Lamé functions of an ellipsoidal chart were computed in `Float64` whatever
the chart. They now take its number type: a dual number in a semi-focal
distance gives the derivatives of the ellipsoidal harmonics with respect to
the semi-axes of an ellipsoid, and a chart in `BigFloat` gives the functions
to the rounding of its precision.

### Breaking

- `LameFunction` has a type parameter: `LameFunction{T}`, with `p::T` and
  `coefficients::Vector{T}`, `T` the floating-point type of the chart. The
  field names and their meaning are unchanged. `Vector{LameFunction}` is now a
  vector of an abstract element type: write `Vector{LameFunction{Float64}}`,
  or the parameter of the chart. A constructor call `LameFunction(n, a, b, p,
  c)` still works when `p` and `c` have the same number type.
- `lame_functions` follows the number type of the chart instead of answering
  in `Float64`: a chart in `Float32` gives `LameFunction{Float32}`, a chart of
  dual numbers functions that carry the derivatives (their values are those of
  the chart without derivatives, to the bit), a chart in `BigFloat` functions
  in `BigFloat`. Integers are floated as before. A symbolic chart is refused
  with an `ArgumentError` naming the reason (eigenvalues are sorted by value).
- The default quadrature of `lame_second_kind` is in the floating-point type
  under `ρ`, the chart and the function: `Float32` data are integrated with a
  `Float32` rule of fewer nodes. Results on `Float64` data are unchanged.
- Results on `Float64` charts are unchanged to the bit (`lame_functions`,
  `lame_value`, `lame_second_kind`, `ellipsoidal_signed_coordinates`: 9545
  values compared on six charts, degrees 0 to 14), and the timings are the
  same within the 3 % noise of the measurement.

### Added

- `solid_harmonic_translation(kind, n′, n, m′, m, h)`: the coefficient of the
  harmonic of degree `n` and order `m` about a second center in the expansion
  of the harmonic `(n′, m′)` about a first one, sign included, from the table
  `h` of the harmonics of the vector joining the centers. `kind` is one of
  three singletons, subtypes of `SolidHarmonicTranslation`:
  `IrregularToRegular()` (``\|r\| < \|R\|``), `RegularToRegular()` (finite sum,
  no condition) and `IrregularToIrregular()` (``\|r\| > \|R\|``).
- `lame_solution_translation(kind, i, j, n′, n, m′, m, h, R)`: the same for the
  solutions of the Lamé equation, as the two parts `(a, b)` of the coefficient
  `a + 4(1-ν) b`, sign included. The form without a kind is unchanged: it is
  the `IrregularToRegular` coefficient without its sign, on which the lattice
  sums act.
- The coefficients accept `Float64`, `BigFloat`, ForwardDiff duals (nested) and
  symbols in the position of the second center. Against the direct evaluation
  of the translated fields, the finite sum is exact to rounding (relative
  error 4e-15 on the Lamé solutions up to the degree 6) and the series
  converge geometrically: with ``\|R\|/\|r\| = 0.17`` the decaying-to-decaying
  one is at 2e-10 at the degree 20 and at 5e-15 at the degree 30.

- A table of harmonics that stops below the degree a coefficient reads is
  refused by the two functions above with an `ArgumentError`, instead of being
  read as zero.
- `lame_functions(chart, n)` in the number type of the chart. The separation
  constants are still computed and sorted on the values by LAPACK; each pair
  of a separation constant and its coefficients is then refined by Newton's
  method in the type of the chart. In `BigFloat` the iteration runs to the
  rounding: on the ellipsoid of semi-axes (1.3, 0.9, 0.5), three steps at 256
  bits up to the degree 20 and four at the degree 30, where the pair of LAPACK
  is exact to 5e-10 only; the result agrees with that of 512 bits to 1e-76 at
  the degree 5, 4e-74 at the degree 12 and 1e-68 at the degree 30 (relative
  error of the worst coefficient). An iteration that has not converged in 12 steps, or two
  pairs that end on the same separation constant, raise an error instead of
  returning a value.
- Derivatives with respect to the semi-focal distances, by the
  implicit-function theorem: one Newton step per level of dual numbers from
  the converged pair. First and second derivatives of the separation
  constants, of the coefficients and of the functions of both kinds agree with
  centered differences taken in `BigFloat` to 2e-14, and the Lamé equation
  holds in every channel of derivative. The step keeps the levels apart, so
  that `ForwardDiff.hessian`, whose two levels bear one tag, is exact.
- `lame_second_kind` accepts duals and `BigFloat` in the chart as well as in
  `ρ`. Its default Gauss–Legendre rule is computed in the floating-point type
  under the data, with a number of nodes in proportion to the precision
  (`n + 24` at 53 bits, `n + 116` at 256): at the surface of the ellipsoids
  (1.3, 0.9, 0.5) and (1.5, 1, 0.5) the functions of the degrees 1, 4 and 8
  are then exact to 2e-62 at 256 bits, as they are to 2e-14 in `Float64`; a
  caller that needs the last digits passes more nodes.
- `solid_harmonic_norm(T, n, m)`: the factor ``\sqrt{(n-m)!\,(n+m)!}`` in the
  real number type `T`, from the exact product of the factorials, hence to the
  precision of a `BigFloat`. `solid_harmonic_norm(n, m)` is unchanged: `Float64`
  from the logarithms of the factorials, which was the only form and capped an
  expansion normalized with it at 1e-16.

### Fixed

- `regular_vector_harmonic`, `irregular_vector_harmonic`, the Lamé solutions
  built on them and `lame_solution_translation` formed ratios of their integer
  indices in `Float64`, which capped the accuracy of the second and third
  families at 1e-16 on `BigFloat` points. The ratios are now taken in the
  number type of the table. Results on `Float64` are unchanged to the bit.

### Documentation

- The theory page of the ellipsoidal harmonics has a section on the number
  types: the Newton iteration on a pair, why its Jacobian is invertible, the
  derivatives by the implicit-function theorem, the quadrature rule. The
  manual shows a derivative with respect to a semi-focal distance against the
  closed form of the degree 2, a chart in `BigFloat`, and the digits the
  separation constants lose in `Float64` at the degree 12 (5e-12), which the
  `BigFloat` chart measures.
- The theory page of the solid harmonics states the three translations
  together and derives them: the ladders of the gradient for the two series, a
  generating function for the finite sum, and, for the vector harmonics, the
  collection of the components in the complex basis, which gives the three
  sets of coefficients as one expression of two indices.

## v0.20.0 — accessors named as nouns, pointwise operators computed once per point, four corrections

A release that renames the accessors and adds one function,
`canonical_vector`. An accessor is now a noun, without `get_` and without an
abbreviation, as `size`, `axes` and `eltype` are in Base. The pointwise differential operators
recomputed the Jacobian of the field and the Christoffel symbols for each
direction of derivation; they are now taken once per point. Four defects found
by reading the sources are corrected, each with the test that shows it. The
package gains a benchmark against its own previous states (`benchmark/`), which
measured every figure below on one machine (EPYC-Milan, Julia 1.13.4, one
thread) with results compared bit for bit.

### Breaking

The former names are removed, not deprecated: replace them word for word.

| 0.19 | 0.20 |
|---|---|
| `get_array(t)` | `components(t)`, which already returned the same array |
| `get_data(t)` | `coefficients(t)` |
| `get_basis(t)` | `basis(t)` |
| `get_var(t)` | `variance(t)` |
| `get_order(t)` | `ndims(t)`, of Base: a tensor is an array of that many indices |
| `get_dim(x)` | `dimension(x)`, for a tensor, a basis or a coordinate system |
| `get_coords(CS)` | `coordinates(CS)` |
| `vecbasis(ℬ, …)` | `basis_vectors(ℬ, …)` |
| `natvec(CS, …)` | `natural_vectors(CS, …)` |
| `unitvec(CS, …)` | `unit_vectors(CS, …)`, the name the charts already had |

The arguments and the results are unchanged. A local variable named `basis`,
`components`, `coordinates` or `dimension` hides the function of the same name
in its scope: rename the variable, or call `TensND.basis(t)`.

Below 1.0 the resolver treats a minor release as breaking: a package whose
compat bound is `TensND = "0.19"` must widen it to install this one.

### Added

- `canonical_vector(v)` returns the components in the canonical basis of a
  vector of space given as an order-1 tensor in any basis, a `Vec`, a tuple or
  an array, with its element type kept. The structured tensors read their axis
  and their frame through it; it is exported so that a client package does not
  reach for an internal name.

### Fixed

- `canonical_eltype(Symbolics.Num)` returned `Float64`, against its docstring
  (`Num <: Real`): `euler_basis` of symbolic zero angles is now a
  `CanonicalBasis` of the symbolic type.
- `christoffel` of a coordinate system given by its position vector threw a
  `MethodError` when the position captured a `ForwardDiff` dual parameter: the
  array took the element type of the point instead of that of the metric.
- `tensor_function` of a `TensTI{4}` returned `NaN` derivatives when the two
  eigenvalues of its coupled block met. The mean and the slope are even in the
  half-gap, and are taken near zero by their expansion in its square.
- `rand(Tens{3, 3})`, `rand(TensOrtho)` and the like recursed without end; they
  throw an `ArgumentError`.
- Four docstrings that a comment or a blank line had detached are attached
  again: `inv(::TensTI{2})`, `get_array(::TensOrtho{4})`,
  `dcontract(::TensOrtho{4}, ::TensOrtho{4})` and `otimesu`.

### Performance

Results bit-identical unless stated.

- `grad`, `symgrad`, `divergence`, `laplacian` and `hess` of a pointwise system
  compute one Jacobian and one set of Christoffel symbols per point: 55 to 66 %
  faster on the spherical and spheroidal charts and on a surface, 76 to 82 % on
  a system given by its position vector, whose `christoffel` goes from 15.3 to
  4.4 µs.
- `normalized_basis` of a pointwise system is 39 % faster (hence `curl` 43 %),
  the geometry and the operators of a numerical `Submanifold` 24 %.
- `components(t, var)` on an orthogonal basis: 24.6 to 8.0 µs on an order-4
  tensor.
- `RotatedBasis(R)` from a matrix of dimension 2 or 3 no longer dispatches on
  the size at run time: 676 to 482 ns.
- `from_vector` and `rebuild` from a vector of one concrete element type are
  inferred for `TensISO` and `TensCubic`; a vector of the wrong length throws a
  `DimensionMismatch` (it was a `MethodError`). The differential scheme of
  MeanFieldHomogenization, which rebuilds its state at each step, goes from 172
  to 40 µs on a two-phase isotropic cell.
- The orientation searches of `project` and `best_sym_tens` (TI, orthotropic,
  cubic) are 35 to 40 % faster, with 45 times fewer allocations. The objective
  is bit-identical; its gradient and Hessian differ in their last bits, so the
  searched orthotropic and cubic projections move by 3e-10 in relative value,
  below what the convergence test of the search resolves. The TI search is
  bit-identical.

### Development

- `benchmark/` holds the cases, a command line with three levels (results only,
  a selected group, everything), and a history per machine
  (`benchmark/README.md`). MeanFieldHomogenization builds its own suite on the
  same harness.

## v0.19.0 — the curl, and tensors that stay tensors

The differential operators of TensND had no curl, and the skew part of a
tensor could only be reached through `(g - g')/2`, which returned a `Matrix`
read in the tensor's own basis. This release adds the curl on any chart, exact
or pointwise, the skew parts of tensors of order 2 and 4, the cross product of
d − 1 vectors of dimension d in any basis with the mixed product and the Gram
determinant, and keeps the adjoint a tensor.

### Breaking changes

- `t'` of an order-2 tensor returns a tensor in the basis and the variances of
  `t` (the transpose of its conjugate), where it returned a `LinearAlgebra`
  wrapper of the components in the tensor's own basis. Code that indexed the
  wrapper as a matrix should call `get_array` or `components` on the result.
- `u × v` (`cross`) of two vectors of space returns a tensor in the basis of its
  operands, computed with the volume form of that basis, where it returned a
  `Vector` of components read in their own bases: the old result was wrong for
  operands in different, non-orthonormal or inverse bases. `cross` of vectors
  of another dimension takes d − 1 of them instead of throwing.
- `ExactGeometry` has a sixth type parameter, the type of its new `jacobian`
  field. Code that spells its type parameters out must add one.
- `skew`, `majorskew`, `minorskew`, `symmetric`, `majorsymmetric`,
  `minorsymmetric`, `curl`, `cross`, `×`, `∧`, `mixed_product`, `gram_matrix`
  and `gram_determinant` are exported (`skew`, `symmetric`, `curl`, … are the
  functions of Tensors.jl, `cross` and `×` that of LinearAlgebra, `∧` that of
  SymPyCore, each extended): a package that defines a function of one of these
  names alongside `using TensND` must qualify it.

### Added

- `curl(v, CS)` of a vector field on any coordinate system of dimension 3, a
  vector returned in the basis and with the variance of `v`, and in the plane,
  a number. It is computed from the covariant components of `v` and the signed
  volume `J` of the natural basis, `(curl v)ᵖ = ε̄ₚᵢₖ ∂ᵢvₖ / J`, without
  Christoffel symbols: on a symbolic field of the ellipsoidal system it takes
  0.2 s against 37 s for `−ε ⊡ skew(grad v)` (spherical: 0.03 s against
  2.9 s). The predefined systems carry `J` in closed form (negative for the
  ellipsoidal one, whose frame is inverse); a system built from its
  position vector computes it, or takes it from the new keyword `jacobian`.
  The pointwise systems take a field as a function and return a function, with
  derivatives by ForwardDiff (nested duals included). Elsewhere `curl` refuses
  and points to `skewgrad`.
- `cross(u₁, …, u_{d-1})`, the cross product of d − 1 vectors of dimension d,
  defined by `[u₁, …, u_{d-1}, x] = cross(u₁, …, u_{d-1}) ⋅ x` for every `x`:
  `u × v`, also written `u ∧ v`, in dimension 3, `u` turned by π/2 in the
  plane. `mixed_product(u₁, …, u_d)`, the bracket, and `gram_matrix`,
  `gram_determinant` of k vectors, the squared volume they span (`‖u × v‖²`,
  `[u, v, w]²`), with the metric of their bases.
- `skewgrad(v, CS)`, the skew part of the gradient (the tensor of infinitesimal
  rotation), exact and pointwise, in any dimension.
- `skew(t)` of an order-2 tensor; `majorskew(t)`, `minorsymmetric(t, Val(p))`
  and `minorskew(t, Val(p))` of an order-4 tensor, on one pair of indices or
  (`minorskew(t)`) on both, so that the four parts symmetric or skew in each
  pair sum to `t`. A structured tensor keeps its class; its minor skew parts
  are zero.
- The coordinates of every predefined system may be given by keyword,
  `coorsys_cartesian(coords = symbols("x y z", real = true))`, as the
  documentation wrote them; likewise the other `coorsys_*` and `init_*`
  constructors.

### Fixed

- The volume of a basis of symbols of dimension 4 or more, and the normal of a
  submanifold of such a dimension, were computed by a determinant with
  pivoting, which compares magnitudes: an error on `Num`, a silently arbitrary
  choice on `Sym`. Exact numbers and symbols now go through a cofactor
  expansion, which compares nothing; floating-point numbers and duals keep the
  pivoted determinant.

### Documentation

- Theory: the curl derived from the skew part of the gradient, its
  Christoffel-free formula on any chart, its orthogonal form and its plane
  case; the symmetric and skew parts of tensors of order 2 and 4; the cross
  product in dimension d, the mixed product, the volume form of a basis and
  the Gram determinant, with the proofs of its two identities.
- Manual and tutorials: the curl in the symbolic and numerical systems, in the
  plane and its absence in dimension 4; its identities on a non-orthogonal
  chart, with those of the products of two fields (`div(u × v)`,
  `curl(u × v)`, `grad(u ⋅ v)`, `curl curl v = grad div v − Δv`) checked
  symbolically on three charts; its classical cylindrical and spherical formulas; the relations
  `curl Y⁽³⁾ = Y⁽²⁾` and the Lamé equation of the vector solid harmonics of
  Kushch (2013) checked by the pointwise operators.
- The tutorial of the identities reported the Hessian of a field on a
  non-orthogonal chart as not symmetric: it compared the array of its mixed
  components, which is not symmetric in a skew basis. It compares the
  canonical components now; `hess` was right.
- The signatures in the docstrings of the constructors (`coorsys_*`, `init_*`,
  `tens_Id2`, …) are written as the methods accept them.

## v0.18.1

### Added

- `thomsen_parameters`, `anellipticity`, `weak_wave_modes` and
  `squared_moveout_velocities` take any stiffness that is transversely
  isotropic, not only a `TensTI`: an isotropic one (about any axis, given by the
  keyword `axis`; its ``ε``, ``δ``, ``γ`` vanish, symbols included) and a tensor
  of another type that belongs to the class about the axis given or, for
  numbers, found. A stiffness of another class is refused with a pointer to
  `generalized_thomsen_parameters`, which holds for any symmetry.

### Documentation

- The two-index (Voigt) and Kelvin–Mandel matrices of a stiffness are written
  in full, and every page of the waves that writes ``C_{11}``, ``C_{44}``, …
  states that these are the two-index components and points there.
- The group velocity is derived by differentiating the dispersion relation with
  respect to the wave vector in full: the terms of the polarization vanish by
  the eigenvalue equation and the norm of the polarization, those of the wave
  vector inside the acoustic tensor give the velocity.

### Fixed

- The sum or difference of two transversely isotropic tensors of complex
  components (a viscoelastic or a frequency-domain stiffness) whose axes are
  orthogonal or opposite threw a `MethodError`: the frame of the result was
  built in the complex type in which the axis is stored, and its angles were
  sought by comparing complex numbers. The axis, a direction, is now read on its
  real part, a nonzero imaginary part being refused. Results on real numbers are
  unchanged to the bit. This is what a Mori-Tanaka estimate meets with two
  families of complex moduli on orthogonal axes.

## v0.18.0 — elastic waves

A stiffness and a density define the waves of a medium; TensND had the
acoustic tensor and nothing that turned it into velocities. This release adds
the plane waves of any stiffness, their description in the weakly anisotropic
case, the waves at a plane interface and the effect of a stress on the
velocities, with a Theory chapter, a Manual chapter and five tutorials built on
data of the literature. Existing results are unchanged.

### Added: plane waves

- `plane_waves(ℂ, ρ, n)` solves the Christoffel problem for any stiffness:
  phase velocities sorted qP, qS1, qS2, polarizations and group velocities
  (`PlaneWaves`); `phase_velocities`, `slowness`, `christoffel_invariants`.
  Numbers and dual numbers, the derivatives of the polarizations included.
- `wave_modes` gives the closed forms of the isotropic and transversely
  isotropic classes mode by mode, without any comparison, so that they hold for
  symbols.

### Added: Thomsen's parameters and weak anisotropy

- `thomsen_parameters`, and the form `:thomsen` of `ti_from_constants` and
  `ti_constants` with the keyword `density`; `anellipticity`;
  `weak_wave_modes`, the first-order velocities; `squared_moveout_velocities`,
  exact, returned as squares because the qSV one is negative in many rocks.
- `weak_plane_waves`, the first-order velocities of a stiffness of any symmetry,
  independent of a reference medium; `generalized_thomsen_parameters`, the
  parameters of Mensch and Rasolofosaon; `shear_splitting`.

### Added: interfaces

- `interface_waves(ℂ, ρ, ν, sₜ)`: the six waves of a tangential slowness,
  homogeneous or evanescent, sorted by the direction of their energy flux
  (`InterfaceWave`).
- `reflection_transmission`: amplitudes and energy fractions of the reflected
  and transmitted waves at a welded interface or a linear-slip one
  (`slip = ωZ`). Dual numbers through the derivative of each root, the two
  coinciding shear waves of an isotropic medium included; their polarizations
  are chosen so that the energy fluxes add.
- `free_surface_reflection`: the waves reflected at a free surface.
- `weak_contrast_reflection`: the reflection coefficients to first order in
  the contrast between two media, for any anisotropy, from the waves of the
  first medium only (derived on the Theory page). An isotropic stiffness with
  symbols (`Symbolics`) has its interface waves in closed form, so that these
  coefficients are formulas: the classical linearized P-P coefficient is
  recovered.
- `characteristic_pair`, `characteristic_roots` and `engineering_compliances`
  for a stiffness of the plane: the characteristic roots of plane anisotropic
  elasticity (Lekhnitskii), the static limit of the interface problem. They
  come from MeanFieldHomogenization, where they served the elliptic hole in an
  anisotropic plane.

### Added: third-order elasticity

- `ThirdOrderIsotropic(λ, μ, l, m, n)`, a solid isotropic at orders two and
  three (Murnaghan): `strain_energy`, `cauchy_stress`, `tangent_stiffness`,
  `third_order_constants` (two-index and Landau notations).
- `acoustoelastic_tensor` and `prestressed_waves`: the tensor seen by a small
  wave on a deformed solid and its natural velocities;
  `strain_stiffening`, the change of stiffness that a strain brings about
  through the third-order constants, which added to the stiffness at rest of
  an anisotropic rock is the model of Prioul, Bakulin and Bakulin;
  `third_order_from_constants`, the solid from the constants of the two-index
  notation;
  `acoustoelastic_coefficients`, the closed-form effect of a uniaxial or
  hydrostatic stress (Hughes and Kelly, as given by Johnson and
  Rasolofosaon) and the coefficients of the induced
  anisotropy.

### Added: notations

- `voigt_stiffness`, `voigt_compliance`, `stiffness_from_voigt`,
  `compliance_from_voigt`: the two-index matrices of the literature.
- `direction_from_angles`, the unit vector of a colatitude and a longitude.
- `ortho_from_constants`, `ortho_constants`: an orthotropic tensor of space or
  of the plane from its engineering constants, as a compliance or a stiffness.

### Fixed

- A tensor built from dual numbers that is minor-symmetric in value but not in
  its derivatives was stored in symmetric form, and its derivatives were
  symmetrized without a word: the derivative of a computation through such a
  tensor at a symmetric point was wrong. The storage is now decided on the
  value, then on the derivatives judged together against the largest of them
  (a derivative that vanishes in exact arithmetic carries the round-off of the
  others, which differs from one processor to another), nested duals included.
  Results on numbers are unchanged.

### Documentation

- Theory chapter *Elastic waves*: plane waves and group velocity, Thomsen's
  parameters and the moveout velocity, weak anisotropy of any symmetry and
  splitting, waves at an interface and the characteristic roots of a plane
  stiffness, third-order elasticity.
- Manual chapter *Elastic waves*; the two-index matrix in *Tensors*; the
  orthotropic engineering constants in *Parametrizations*.
- Tutorials: slowness and wave surfaces (interactive 3-D scenes), Thomsen's
  parameters on his table of rocks, the generalized parameters of two triclinic
  rocks, reflection and transmission, stress-induced anisotropy. Their data
  (`thomsenGEO1986`, `menschGJI1997`, `johnsonJGR1996`,
  `rasolofosaonOGST1998`, `prioulGEO2004`) are in
  `data/literature/`.

## v0.17.0 — the plane and any dimension

TensND is written for tensors of any dimension, and most of it worked in
dimension 3 only. This release says what holds where and fills the gaps: the
algebra, the Kelvin–Mandel notation, the isotropic class and the Cartesian
system hold in any dimension; the plane has its symmetry classes, its moduli
and its projections. Results in dimension 3 are unchanged, to the last bit.

### Breaking

- **`TensOrtho{order, dim, T, N, B}` and `TensCubic{dim, T, B}` carry their
  dimension** as a type parameter, the second of `TensOrtho` and the first of
  `TensCubic`, as `TensISO{order, dim, T, N}` does. Code that names these
  parameters changes: `TensOrtho{4, T, 9}` becomes `TensOrtho{4, 3, T, 9}`,
  `TensCubic{T}` becomes `TensCubic{3, T}`. `TensOrtho{4}`, `TensOrtho{2}` and
  `TensCubic` alone now cover both dimensions: a method written for space takes
  `TensOrtho{4, 3}` and `TensCubic{3}`. The constructors called with their
  coefficients and a frame are unchanged, and `rand(TensOrtho{4})`,
  `rand(TensCubic)` keep drawing in dimension 3.
- `mandel_rotation(R)` refuses a plain matrix that is not 3×3, where it read it
  out of bounds; the dimension of a static matrix is read on its type, and
  `mandel_rotation(R, Val(d))` gives it for a plain one.

### Added: any dimension

- **Kelvin–Mandel notation**: `mandel` and `from_mandel` for every dimension
  (they were limited to 2 and 3), with the inverse of a tensor of order 4, its
  display and the functions of a tensor that rest on them. `mandel_pairs`,
  `mandel_length`, `mandel_dimension`, `mandel_weights` and
  `identity_mandel(Val(d))` give the bookkeeping of a dimension;
  `mandel_rotation` the rotation matrix of the notation in dimension `d`, from
  one angle in the plane.
- **Bases and rotations**: a rotated basis from an orthogonal matrix of any
  size; `random_rotation`, `random_axis` and `random_basis` with `Val(d)`, the
  Haar measure of SO(d).
- **Algebra beyond dimension 3**, where plain arrays hold the components:
  transposes of order 2 and 4, products with an isotropic tensor (a product
  `TensISO ⊡ Tens` of order 2 returned a bare matrix in dimension 4), the
  isotropic symmetry basis, random generic tensors, the vectors of the
  canonical basis, `init_cartesian(d)`, and the Cartesian coordinate system,
  symbolic (`coorsys_cartesian(Val(d))`) and pointwise
  (`coorsys_cartesian(PointwiseGeometry, Val(d))`), the plane included.
- **Isotropic moduli** with `Val(d)` in every builder and reader:
  ``\mathbb{C} = d\,k\,\mathbb{J} + 2\mu\,\mathbb{K}``, with Young's modulus
  and Poisson's ratio of the medium of dimension ``d``.

### Added: the plane

- **Two conventions for the moduli of a tensor of the plane**, by the keyword
  `convention`: `:plane_strain`, the default and the behavior so far, the
  moduli of the 3-D material in plane strain; `:intrinsic`, those of the plane
  medium, ``E_2 = 4k\mu/(k+\mu)`` and ``\nu_2 = (k-\mu)/(k+\mu)``.
- **The orthotropic and the square classes**: `TensOrtho` with four constants
  (five without the major symmetry) and two at order 2, `TensCubic` with three,
  built by the existing constructors with a frame of the plane (`Basis(θ)`).
  Every operation of the classes holds in the plane: components, Kelvin–Mandel
  matrices, inverses, sums and products on a shared frame, on frames equal up
  to a quarter turn and on unrelated ones, promotions from the isotropic
  class, symmetry blocks, random draws, symbols and dual numbers.
- **From space to the plane and back**: `plane_strain_stiffness` and
  `plane_stress_stiffness` of an orthotropic tensor in one of its planes of
  symmetry, of a cubic one in a face of its cube, of a transversely isotropic
  one in a plane that contains its axis (`Val(:axial)`); `plane_block` and
  `plane_stress_block` for any tensor and any coordinate plane;
  `space_embedding`, the tensor of space of a tensor of the plane.
- **Projections**: `project`, `best_fit_ortho`, `best_fit_cubic`,
  `best_sym_tens`, `isorthotropic` and `iscubic` take tensors of the plane.
  With the frame free there is no search: the frame of the closest square
  tensor is in closed form, that of the closest orthotropic one a root of a
  quartic, an exact global minimum. `transverse_isotropify` of a tensor of the
  plane is its average over the rotations of the plane. The plane has no
  transversely isotropic class: `project(t, :TI)` and
  `istransverselyisotropic` of a tensor of the plane throw an `ArgumentError`
  that names the classes of the plane.

### Added: utilities shared with client packages

Helpers that MeanFieldHomogenization wrote for itself, some of them several
times, have one definition here: `operator_matrix` and `from_operator_matrix`
(the matrix of the linear map a tensor is), `definiteness`, `major_asymmetry`,
`iso_average_mandel` in any dimension, `static_tens` and `symmetric_tens`
(constructors whose type is known from their arguments), `project_exact` (a
tensor written in a class when it belongs to it), `hill_moduli(t, Val(6))` and
the six-constant forms of `ti_from_constants` for a transversely isotropic
tensor without the major symmetry, the acoustic tensor of the plane,
`sym2_inv` and `sym3_adj`.

### Documentation

- The presentation of the package, the home page and the first steps say at
  once what is supported in which dimension, with a table.
- A Theory page, *Tensors of the plane, of space and of any dimension*: the
  Kelvin–Mandel notation and the isotropic moduli in dimension ``d``, the two
  conventions of the plane, the symmetry classes of the plane and why it has
  no transversely isotropic one, the restriction of a tensor of space to a
  plane, the projections in closed form and the average over the rotations.
- The Manual page *Two dimensions, and any dimension* gives every call, and
  each page of the Manual and of the Theory concerned has a section *In two
  dimensions*.
- The tutorial on the elastic Green functions checks the equilibrium of the
  Kelvin solution and recovers the unit force, in the plane and in space, and
  adds the Green functions of conduction and an orthotropic plane. A new
  tutorial, *The symmetry classes of a plane section*, cuts a measured
  stiffness by its coordinate planes and finds the class and the frame of each
  section.

## v0.16.4 — the Walpole coefficients as a form of the five constants

A patch release: one form and one method added, nothing existing changes.

### Added

- **`form = :walpole`** in `ti_from_constants` and `ti_constants`: the five
  coefficients `(ℓ₁, ℓ₂, ℓ₃, ℓ₅, ℓ₆)` of a major-symmetric transversely
  isotropic tensor on the Walpole basis. The four other forms (components,
  Hill's moduli, engineering constants, Hoenig's parameters) went through these
  two functions, and the Walpole coefficients did not: they were given to the
  constructor `TensTI{4}` and read by `walpole_coeffs`, which returns six of
  them. A conversion to or from the Walpole coefficients is now written as
  every other one. `radial_ti`, whose default was already `form = :walpole`,
  reads its constants through `ti_from_constants` for every form.
- **`walpole_coeffs(t, Val(5))`** returns those five coefficients, next to the
  six of `walpole_coeffs(t)` and the eight of `walpole_coeffs(t, Val(8))`. The
  length asked for does not depend on the number of coefficients the tensor is
  stored on: a product of two tensors, stored on six, has five when it is
  major-symmetric, and is refused otherwise, as in `ti_constants`.
  `walpole_coeffs(t)` keeps its six coefficients: they are those on which the
  products of the class are written, where `ℓ₃ ≠ ℓ₄` in general.

### Documentation

- The pages on the transversely isotropic parametrizations list five forms, and
  the manual says which of the three lengths of `walpole_coeffs` serves what,
  with warnings on the order of each form, on the factors the Walpole
  coefficients carry and on five coefficients against six.
- A manual page, *Symbolic tensors of a material symmetry*, builds an
  isotropic, a cubic, a transversely isotropic and an orthotropic tensor with
  symbols, in each notation, and shows each one as its Kelvin–Mandel matrix:
  what a constructor takes, in which order, and whether it builds a stiffness
  or a compliance (`role`), with a tensor read under the wrong role, a tilted
  axis, and the passage to numbers and to derivatives.

## v0.16.3 — Hill's moduli of a transversely isotropic tensor

A patch release: one form and one function added, nothing existing changes.

### Added

- **`form = :hill`: Hill's moduli `(k, l, m, n, p)`**, in `ti_from_constants`,
  `ti_constants` and `radial_ti`, next to the components, the engineering
  constants and Hoenig's parameters. With the axis along `𝐞₃`,
  `k = (C₁₁₁₁ + C₁₁₂₂)/2`, `l = C₁₁₃₃`, `m = (C₁₁₁₁ − C₁₁₂₂)/2`, `n = C₃₃₃₃` and
  `p = C₂₃₂₃`: the notation of fiber composites and of layered cylinders and
  spheres, which was written by hand as `ti_from_constants(k + m, k - m, l, n,
  p, axis)` wherever it was needed. The moduli are the Walpole coefficients up
  to a factor (`ℓ₁ = n`, `ℓ₂ = 2k`, `ℓ₃ = √2 l`, `ℓ₅ = 2m`, `ℓ₆ = 2p`), so the
  round trip is exact. Like the components, they are those of the tensor given:
  `role` has no effect on them.
- **`hill_moduli(t)`** reads them by name, `(; k, l, m, n, p)`, from a
  transversely isotropic tensor, from an isotropic one (about any axis) and
  from a field `ChartTens` (about the direction its frame carries: the radius
  for a field of `radial_ti`). A tensor that is not major-symmetric is refused,
  as in `ti_constants`.
- Converting between the four forms is building with one and reading with
  another, for instance
  `ti_constants(ti_from_constants(k, l, m, n, p, axis; form = :hill); form = :engineering, role = :stiffness)`.
  Numbers, dual numbers and symbols (SymPy, Symbolics).

### Documentation

- The page *Transversely isotropic parametrizations* gains the Hill form: the
  law it writes, the loading each modulus measures, and its relations with the
  Walpole coefficients, the components, the engineering constants, Hoenig's
  parameters and the isotropic moduli, each one checked on symbols by the page.
  The manual page *Parametrizations and conversions* shows the conversions.

## v0.16.2 — the usual notations of a transversely isotropic material for `radial_ti`

A patch release: one keyword added, nothing existing changes.

### Added

- **`radial_ti(chart, c₁, c₂, c₃, c₄, c₅; form, role)`** reads the five
  constants of a field transversely isotropic about the radius as
  `ti_from_constants` reads those of a tensor, the radial direction being its
  axis 3: `form = :components` takes `(C_tttt, C_ttt't', C_ttrr, C_rrrr,
  C_trtr)`, `:engineering` the engineering constants `(E_t, E_r, ν_tt', ν_rt,
  G_rt)` and `:hoenig` Hoenig's parameters, as a compliance or, with
  `role = :stiffness`, as the stiffness of the same material. Until now the
  field was entered by its Walpole coefficients or by Hill's moduli only,
  whereas a wound or a deposited material is usually known by its Young's
  moduli and Poisson's ratios along the radius and across it. `form = :walpole`,
  the default, is the existing method. Numbers, dual numbers and symbols.

## v0.16.1 — tensor fields in the frame of a chart

A patch release that adds one type and three functions; nothing existing
changes.

### Added

- **`ChartTens(pattern, chart)`: a tensor field whose components are constant
  in the local frame of a chart**, the unit vectors of a curvilinear system. A
  material deposited on a sphere or wound around an axis has such a tensor of
  properties, the same at every point in a frame that turns with the point; it
  could be written with symbols, in an exact coordinate system, and not with
  numbers. The pattern is any tensor (isotropic, transversely isotropic,
  orthotropic, of no class), read in the frame of `unit_vectors(chart, ξ)`.
  `tensor_at(F, x)` is the tensor at a point, with numbers, dual numbers or
  symbolic coefficients, a transversely isotropic pattern keeping its class;
  `tensor_at(F, CS)` is the field in an exact coordinate system, on which the
  differential operators act. Fields of the same chart add, and a field is
  multiplied by a number and inverted.

- **`radial_ti(chart, …)` and `radial_axis(chart)`**: the fields transversely
  isotropic about the radial direction of a spherical or a cylindrical chart,
  from the Walpole coefficients, from Hill's moduli `(n, l, k, m, p)` about the
  radius, from the two coefficients of an order-2 tensor, or from an isotropic
  tensor.

## v0.16.0 — a pointwise submanifold, the default element type, the blocks of the plane

A minor release that adds functions and methods. With SymPyPythonCall loaded,
existing code gives the same results.

A surface embedded in the space was exact only, derived symbolically, while the
coordinate systems of the whole space had a pointwise form computed by
automatic differentiation. The surface has it now. The constructors called
without an element type needed SymPyPythonCall and failed without it; they now
return numbers then. The blocks of the symmetry classes, on which a relaxation
operator of aging viscoelasticity is stored, existed in three dimensions only.

### Breaking changes

None in the API or the behavior. Being a minor release below 1.0, it is not
accepted by a `[compat]` bound `TensND = "0.15"`: dependents widen it to
`"0.15, 0.16"` or raise it to `"0.16"`.

### Added

- `Submanifold(OM_func, dim)`: a hypersurface given by a function of its
  `dim-1` coordinates, whose tangent frame, unit normal, fundamental forms and
  Gauss–Weingarten coefficients are computed at a point by automatic
  differentiation. The operators of the pointwise coordinate systems apply to
  it along the surface (`grad` is the surface gradient, `laplacian` the
  Laplace–Beltrami operator), and `normal`, `submetric`, `curvature`,
  `connection` are read at a point. Orthogonal parametrizations; duals pass,
  including for a parameter of the surface.
- `symmetry_basis` and `symmetry_layout` for `TensISO{4,2}` and `TensISO{2,2}`:
  the spherical direction, the normal deviator and the shear of the plane; the
  block ``(\beta)`` on the last two.
- `symmetry_blocks(A, M)` and `symmetry_matrix(A, b)` take the size of the
  matrix from the order and the dimension of `A`: ``3\times3`` Kelvin-Mandel
  matrices for a fourth-order tensor of the plane, ``2\times2`` for a
  second-order one.

- `default_number_type()`: the element type of what is built without one
  (`tens_Id2()`, `tens_Id4()`, `tens_J4()`, `tens_K4()`, `iso_projectors()`,
  `𝐞(i)`, `levi_civita()`, `CanonicalBasis()`). It is the concrete type of
  SymPy's symbols once SymPyPythonCall is loaded, as before, and `Float64`
  otherwise: these calls failed in a session without Python, and now return
  numbers. With SymPyPythonCall loaded nothing changes. Code that needs a
  given type, or type stability, passes it: `tens_J4(3, Float64)`.

### Fixed

- The examples of the docstrings are executed by the documentation build
  (`jldoctest`): several showed constructors that do not exist (`t𝕁()`,
  `t𝕂()`, `t𝕀()`, `t𝟏()`), outputs of former versions, or a `display` whose
  output was never printed. They are rewritten with the functions of the
  package and their actual outputs.

### Documentation

- New manual page *Charts, coordinate systems and surfaces*: which of the three
  objects to take, exact or pointwise, with an example of each.
- New tutorial *An insulating torus in a uniform flux*: the ring-shaped pore
  under a gradient along its axis, solved in the toroidal chart by a series of
  toroidal functions and a tridiagonal system, checked by automatic
  differentiation.

## v0.15.0 — distances between elasticity tensors, plane states of a transversely isotropic material

A minor release that adds functions and methods; nothing changes for existing
code.

The Euclidean distance between two stiffnesses is not the one between their
compliances, and the isotropic tensor closest to a stiffness is not the inverse
of the one closest to its compliance. The package had that distance only. It
now has the distances that treat a stiffness and its compliance alike, and the
closest tensor of a symmetry class in the sense of each.

A transversely isotropic material is isotropic in the plane normal to its
axis, so that a 2-D computation in that plane is that of an isotropic material,
in plane strain or in plane stress. The conversions existed for an isotropic
material only, and nothing went from a 2-D stiffness back to a 3-D one.

### Breaking changes

None in the API or the behavior. Being a minor release below 1.0, it is not
accepted by a `[compat]` bound `TensND = "0.14"`: dependents widen it to
`"0.14, 0.15"` or raise it to `"0.15"`.

### Added

- `tensor_function(f, t)`: the function `f` of a symmetric tensor of order 2 or
  4, taken on its eigenvalues: `tensor_function(log, ℂ)` is the logarithm of a
  stiffness. On a `TensISO`, a `TensCubic` or a `TensTI` it acts on the
  coefficients, keeps the class and accepts symbols; on a general tensor it
  goes through the eigenvalues of the Kelvin-Mandel matrix, with numbers or
  duals, whose derivative is exact where eigenvalues meet too.
- `tensor_distance(A, B, d)`, with `EuclideanDistance()` (the default),
  `LogEuclideanDistance()`, `RiemannianDistance()`, and the distances built on
  a function with a gauge, `FunctionEuclideanDistance(f, f⁻¹, E₀)`, of which
  `ArctanEuclideanDistance(E₀)` and `PowerEuclideanDistance(n, E₀)` are two.
  All but the first are invariant under inversion.
- `closest_tensor(A, class, [axis or frame]; distance)`: the tensor of the
  class `:ISO`, `:TI`, `:CUBIC` or `:ORTHO` closest to `A` in the sense of the
  distance, and that distance. In closed form for the distances built on a
  function, by an iteration for the Riemannian one. With the default distance
  it is the result of `project`, which is unchanged.
- `plane_strain_stiffness(ℂ::TensTI{4})` and `plane_stress_stiffness(ℂ::TensTI{4})`:
  the `TensISO{4,2}` of the plane of isotropy, of bulk modulus
  `(C₁₁₁₁ + C₁₁₂₂)/2` in plane strain and `(C₁₁₁₁ + C₁₁₂₂)/2 − C₁₁₃₃²/C₃₃₃₃`
  in plane stress, and of shear modulus `(C₁₁₁₁ − C₁₁₂₂)/2` in both.
- `iso_from_plane_strain(t)` and `iso_from_plane_stress(t)`: the isotropic 3-D
  stiffness whose plane-strain, or plane-stress, stiffness is the
  `TensISO{4,2}` `t`.

### Documentation

- New theory page *Distances between elasticity tensors*, manual page
  *Distances and closest tensors*, and tutorial *The isotropic tensor closest
  to a measured stiffness*, on a stiffness identified by ultrasonic
  measurements: the two Euclidean answers, the log-Euclidean and the Riemannian
  ones, the effect of the gauge of the others.
- The manual page *Elastic moduli* gains the plane states of a transversely
  isotropic material and the return to three dimensions.

## v0.14.0 — toroidal coordinates and toroidal functions

A minor release that adds a coordinate system and its special functions;
nothing breaks for existing code. A ring-shaped inclusion or a toroidal pore is
bounded by a coordinate surface of the toroidal system, in which the Laplace
equation separates once a factor is taken out: the system was missing, and so
were the Legendre functions of half-integer degree its harmonic functions are
built on.

### Breaking changes

None in the API or the behavior. Being a minor release below 1.0, it is not
accepted by a `[compat]` bound `TensND = "0.13"`: dependents widen it to
`"0.13, 0.14"` or raise it to `"0.14"`.

### Added

- `ToroidalChart(a)`, the toroidal coordinates `(ϕ, α, β)` of focal radius `a`
  as a map between coordinates and points, and `ToroidalChart(R, r)` for the
  chart of which the torus of radii `R` and `r` is a coordinate surface. Like
  the other charts it gives the Cartesian components of a point, its
  coordinates back (in closed form, accurate next to the axis and next to the
  focal circle), the Lamé coefficients and the unit vectors, on numbers, duals
  and symbols.
- `coorsys_toroidal`, the same system as a coordinate system: exact, with SymPy
  or Symbolics, and pointwise (`coorsys_toroidal(PointwiseGeometry, a)`), with
  the differential operators of both.
- `toroidal_P`, `toroidal_Q`, `toroidal_dP` and `toroidal_dQ`: the Legendre
  functions of degree `n - 1/2`, of both kinds and of any integer order, at
  `cosh α`, and their derivatives with respect to `α`, for all the degrees up
  to `N` at once. The function of the second kind is the minimal solution of
  the recurrence in the degree: it is computed upward where that is accurate
  and from the ratios of consecutive degrees elsewhere, so that the result is
  accurate to rounding at every degree. Numbers and duals (nested included);
  symbols are refused, the evaluation being an iteration that stops on a value.
- Documentation: the theory pages *Toroidal coordinates* (the system built from
  the bipolar coordinates of a meridian plane, its operators, the separation of
  the Laplace equation, the torus as a surface) and *Toroidal functions*, a
  manual page, an interactive figure of the frame and a drawing of the meridian
  plane.

## v0.13.0 — harmonics of every kind; the zero tensor and the multiples of the identity; the frame of a chart

A minor release, by the extent of what it adds: nothing breaks for existing
code. The harmonic functions an expansion about an inclusion needs lived partly
here (the spheroidal ones) and partly in MeanFieldHomogenization (the solid,
vector, ellipsoidal and periodic ones, and a second implementation of the
Legendre functions); they all live here now, with one implementation each. The
zero tensor and the multiples of the identity had to be formed as isotropic
tensors, and every operation on them went through their coefficients; they are
now lazy tensors whose operations reduce to their result. The unit vectors of a
chart at a point were reachable only through a pointwise coordinate system,
which allocates a basis at each call.

### Breaking changes

None in the API or the behavior. Being a minor release below 1.0, it is not
accepted by a `[compat]` bound `TensND = "0.12"`: dependents widen it to
`"0.12, 0.13"` or raise it to `"0.13"`.

### Added

- The complex solid harmonics in the normalization of Kushch (2013), in which a
  decaying harmonic translates to another center with decaying harmonics as
  its only coefficients: `regular_solid_harmonics`, `irregular_solid_harmonics`
  (a `SolidHarmonicTable` of every degree and order at a point, by recurrences
  on the Cartesian components, valid at the origin and for duals and symbols)
  and `solid_harmonic_norm`.
- The three families of vector harmonics (`regular_vector_harmonic`,
  `irregular_vector_harmonic`), the regular and decaying solutions of the Lamé
  equation of an isotropic solid built on them (`regular_lame_solution`,
  `irregular_lame_solution`, the third family in the Papkovich–Neuber form) and
  the coefficients that translate them to another center
  (`lame_solution_translation`), affine in `4(1-ν)`.
- The sums of the decaying harmonics and of their biharmonic counterparts over a
  periodic orthogonal array, by Ewald's splitting, with images left out on
  demand (`lattice_solid_harmonics`, `lattice_solid_biharmonics`); the cutoff and
  the factorials follow the precision of the number type, `BigFloat` included.
- The Lamé functions of the ellipsoidal chart (`LameFunction`, `lame_functions`,
  `lame_value`), the coordinates with the roots signed by octant that make the
  ellipsoidal harmonics hold in the whole space (`ellipsoidal_signed_coordinates`)
  and the functions of the second kind (`lame_second_kind`).
- The derivatives of the Legendre functions, `legendre_dP`, `radial_dP` and
  `radial_dQ`, from their three-term identities.
- `radial_Q` on a symbol, which had no route: the recurrence runs upward, from
  `arccoth q` or `arccot τ` and the raising of the order. Numbers take that route
  too close to the focal set, where the downward one grows as `1/ξ`.

- `TensZero{order, dim, T}()`, the zero tensor, which stores nothing, and
  `TensIdentity{order, dim}(λ)`, λ 𝟏 at the order 2 and λ 𝕀 at the order 4
  (𝕀 the symmetric identity of `tens_Id4`), which stores λ alone. They carry
  the whole tensor interface, and the operations that involve them return
  their result without forming any component: the zero tensor is neutral for
  the sums and gives the zero of the order of the result in every product and
  contraction, without allocation; `λ𝟏 ⋅ A = λA`; `λ𝟏 ⊡ A` contracts the first
  pair of `A`; `λ𝕀 ⊡ A = λA` for a tensor whose type carries the symmetry of
  that pair, its symmetric part otherwise; inverses, powers and products of
  identities remain identities.
- `TensIdentity{4, dim}(λ, Val(:full))`, λ 𝕀ᶠ, the identity on all the tensors
  of order 2 (`𝕀ᶠᵢⱼₖₗ = δᵢₖδⱼₗ`), which has the major symmetry and not the
  minor ones: `λ𝕀ᶠ ⊡ A = λA` for any `A`. The kind of an order-4 identity is
  the last type parameter of `TensIdentity`, `:sym` (𝕀, the default) or
  `:full`; the product of two identities is 𝕀 as soon as one of them is 𝕀.
- `TensZero(t)` and `TensIdentity(t)` (`TensIdentity(t, Val(:full))`): the
  lazy zero and identity of the order, the dimension and the element type of
  `t`. `zero(t)` and `one(t)` keep the type of `t`, as Julia's conventions
  require, so that an accumulator or an array of tensors keeps its type.
- `unit_vectors(chart, ξ)` and `lame_coefficients(chart, ξ)`: the unit vectors
  and the Lamé coefficients of every chart at the point of coordinates `ξ`, in
  closed form and in static arrays. The pointwise polar, cylindrical and
  spherical systems are now built from their charts, as the confocal ones were.

### Changed

- `radial_Q` and `exterior_harmonics` on the oblate side accept `τ = 0`, the focal
  disk, on which `𝒬_n^m` is finite; they threw a `DomainError` there. The
  exterior harmonics take on the disk the values of its two faces, those of a
  penny-shaped crack.
- SpecialFunctions becomes a direct dependency (`erfc`, `loggamma`); it was
  already loaded through ForwardDiff.

### Fixed

- **`cartesian_to_coords(::OblateSpheroidalChart)` had a derivative `NaN` on the
  equatorial plane**, contrary to its docstring: `p` was formed as the root of
  `p²`. Beyond the sphere of radius `c` it is now `z/(c τ)`, smooth there; the
  values are unchanged.

## v0.12.1 — confocal coordinate systems: oblate spheroidal, ellipsoidal, and the harmonics that go with them

A patch release: everything is added, nothing changes for existing code. The
prolate spheroidal system was the only confocal one; a penny-shaped crack, an
oblate pore or a triaxial inclusion had to be described by hand. The oblate
spheroidal and the ellipsoidal systems are now predefined, in exact and
pointwise form. A coordinate system can also be used as a map between numbers,
from the coordinates to the point and back, and a spheroidal harmonic of one
system can be expressed in the harmonics of a coaxial system of another
semi-focal distance, which is what two non-confocal spheroidal surfaces
require.

### Added

- `coorsys_spheroidal_oblate`, the oblate spheroidal system `(ϕ, p, τ)`, and
  `coorsys_ellipsoidal`, the ellipsoidal system `(ρ, μ, ν)` of semi-focal
  distances `h₂ > h₃`, with SymPy or Symbolics symbols. Their pointwise forms,
  and that of the prolate system, are `coorsys_spheroidal(PointwiseGeometry, c)`,
  `coorsys_spheroidal_oblate(PointwiseGeometry, c)` and
  `coorsys_ellipsoidal(PointwiseGeometry, h₂, h₃)`.
- Charts: `PolarChart`, `CylindricalChart`, `SphericalChart`,
  `ProlateSpheroidalChart`, `OblateSpheroidalChart`, `EllipsoidalChart`, with
  `coords_to_cartesian`, `cartesian_to_coords` and `change_coords`. The
  inversions are in closed form, written without differences of close numbers
  (the roots of the ellipsoidal cubic in trigonometric form, the smallest one
  from their product), and differentiable by ForwardDiff with respect to the
  point and to the parameters of the chart.
- Spheroidal harmonics: `legendre_P`, `radial_P`, `radial_Q` (the functions of
  the second kind by a downward recurrence, accurate at every degree),
  `interior_harmonics`, `exterior_harmonics`, and their re-expansion from one
  chart to another, `interior_reexpansion`, `exterior_reexpansion`,
  `reexpansion_polynomials` and `reexpansion_bound`, for prolate, oblate and
  spherical charts in any combination. Checked against the identities
  themselves to rounding, in double and in 256-bit arithmetic.
- Documentation: the Theory, the Manual and the Tutorials are divided into
  chapters; new pages on the classical, spheroidal and ellipsoidal systems, on
  the changes of coordinates and on the spheroidal harmonics, with the
  differential operators written out, an interactive figure of the ellipsoidal
  system, and tutorials that replay the spheroidal appendix of Barthélémy and
  Bignonnet (2020), surface operators included.

### Changed

- An operator on an exact system no longer rebuilds and simplifies the metric
  of the normalized basis each time it removes the auxiliary symbols of a
  tensor: a substitution keeps an orthonormal basis orthonormal. The operators
  of the ellipsoidal system with Symbolics complete, where that simplification
  did not end.

### Fixed

- Documentation: the two marker lines around each "See also" block, and the
  formulas written in five admonition titles, were printed as raw text.

## v0.12.0 — each symmetry class as a sum of small matrices

A minor release for one new exported pair of functions. Inside a symmetry class,
in one frame, the double contraction and the inverse reduce to products and
inverses of a few small matrices: a 2×2 block and two scalars for transverse
isotropy, a 3×3 block and three scalars for orthotropy, two or three scalars for
isotropy and cubic symmetry, scalars at order 2. `symmetry_blocks(A)` reads them
and `from_symmetry_blocks(A, blocks)` builds the tensor back, in the class and
frame of `A`. They exist for the computations that carry a whole family of
tensors of one class, such as the relaxation operators of aging
viscoelasticity in MeanFieldHomogenization, where one tensor per pair of
instants turns into one matrix per block instead of a 6n×6n matrix.

### Added

- `symmetry_blocks` and `from_symmetry_blocks` for `TensISO` (orders 2 and 4),
  `TensCubic`, `TensTI` (orders 2 and 4, symmetric or not) and `TensOrtho`
  (orders 2 and 4, nine or twelve constants). The orthotropic shear blocks are
  ``2C_{44}``, ``2C_{55}``, ``2C_{66}``, as in the Kelvin-Mandel matrix. Duals
  and symbols go through; tested against the products and inverses of the same
  tensors in generic form, in a random frame. A manual section explains them.
- The same blocks on a matrix: `symmetry_blocks(A, M)` reads them on a 6×6
  Kelvin-Mandel matrix (order 4) or a 3×3 matrix of components (order 2) in the
  class and frame of `A`, and `symmetry_matrix(A, blocks)` builds the matrix
  back; `symmetry_basis(A)` and `symmetry_layout(A)` are the adapted orthonormal
  basis and the place of each block in it. Any axis or frame, no allocation,
  about 0.1 µs per conversion.

### Changed

- The frame matrix of a transversely isotropic axis, and of an orthotropic or
  cubic frame, read internally by the projections and averages, is a static
  matrix rather than a heap copy.

### Breaking changes

- None in the API. Below 1.0 a minor release is breaking for the resolver: a
  compat entry `TensND = "0.11"` does not accept 0.12.0.

## v0.11.2 — the inverse of a symbolic fourth-order tensor

A patch release. `inv` of a fourth-order tensor stored in full or symmetric form
(a product, a sum, a change of basis lands there) threw on `Symbolics.Num`
components and could take a wrong pivot on `SymPy.Sym` ones: Tensors.jl
factorizes with pivoting, which compares them. Such a tensor is now inverted by
the inverse of its Mandel (or Voigt) matrix, which the symbolic packages compute
by elimination without pivot. The choice is made on the type: numbers, duals
included, keep the inverse of Tensors.jl, bit for bit.

### Changed

- The inverse of a fourth-order three-dimensional `Float64` tensor, in symmetric
  or full storage, is compiled into the package image: its first call in a new
  process took about 2 s (the inference of the static 6×6 or 9×9 LU of
  Tensors.jl), now under a millisecond. In MeanFieldHomogenization the first
  Mori-Tanaka estimate with a crack family goes from 2.2 to 0.4 s. The cost is
  paid once, at installation: 3 s more precompilation and 4.8 MB more image;
  loading time and results are unchanged.

### Fixed

- `inv(t)` for a fourth-order `Tens` of symbolic components, in symmetric or full
  storage, with Symbolics and with SymPy; tested against the inverse of the same
  tensor at numbers.

## v0.11.1 — elastic moduli on a stiffness or a compliance, each read on its own

A patch release: nothing that worked changes, nothing is renamed. A compliance is
now read and built as directly as a stiffness, and each modulus is computed on
its own instead of as half of a pair.

### Added

- `role = :stiffness` (the default) or `role = :compliance` on every reader of
  the isotropic moduli (`young_modulus`, `poisson_ratio`, …, `young_poisson`,
  `k_μ`, …): on a compliance ``a\,\mathbb{J} + b\,\mathbb{K}`` each modulus has its
  own formula on `(a, b)` (``E = 3/(a + 2b)``, ``\nu = (b - a)/(a + 2b)``, …, and
  their plane-strain forms), never through the inverse tensor.
- `iso_compliance` and `iso_compliance_<pair>` for the fifteen pairs, with the
  aliases of the stiffness builders (`iso_compliance_E_ν`, `iso_compliance_λ_μ`,
  …) and `Val(2)` for plane strain: the compliance written directly, as
  ``(1 - 2\nu)/E\;\mathbb{J} + (1 + \nu)/E\;\mathbb{K}`` from ``(E, \nu)``.
- `role` on `ti_constants` and `ti_from_constants` for the engineering and
  Hoenig forms, defined on the compliance (still the default): with
  `role = :stiffness`, the constants of a stiffness, and the stiffness of the
  constants, in closed form (``E_3 = C_{3333} - 2C_{1133}^2/(C_{1111} + C_{1122})``,
  …), without inverting.

- `Tensors.minorsymmetric` on TensND tensors, the companion of
  `majorsymmetric`: a structured tensor is its own minor-symmetric part, a
  general one stays in its basis, stored symmetric.

### Changed

- Each single reader computes its own modulus: `young_modulus` no longer
  computes Poisson's ratio, nor `poisson_ratio` Young's modulus. The pair
  readers are made of the single ones. On a stiffness, every result keeps the
  bits of 0.11.0.
- A fourth-order `Tensor` handed to `Tens` (a product, a contraction, a change
  of basis) is checked for its minor symmetries in 18 ns instead of 8.4 µs: the
  search stops at the first pair that differs, where nested generators
  allocated 155 kB per tensor. `Tens(::Tensor{4})` goes from 8.9 µs to 42 ns (94 ns for a tensor without them),
  with the same storage decisions.
- The Hill integrand as it is written, `y ⊗ˢ inv(y ⋅ ℂ ⋅ y) ⊗ˢ y`, in 82 ns
  without allocation instead of about 11 µs, faster than the half sum of two
  symmetrized box products: `a ⊗ˢ N` is computed on static arrays and its
  symmetry in the first two indices is in its type (`SymmetricFirstPair`), so
  that `⊗ˢ` with a vector next gives a `SymmetricTensor{4}`, with the bits of the
  general method; `y ⋅ ℂ` and its contraction with a vector are computed on
  static arrays too (`y ⋅ ℂ ⋅ y` in 39 ns instead of 773), the sums in index
  order where the general method called BLAS, so that the last bit may differ.
- Every constructor of a tensor builds its type from the stored array, once its
  storage (symmetric or full) is decided, through a second method: about 100 ns
  less on every construction, the same tensors.

### Documentation

- The Theory, the Manual and the Tutorials link to one another: every page
  opens with a "See also" block naming the pages of the other parts that treat
  its subjects. The subjects are listed once, in `docs/crosslinks.toml`, and
  `.github/scripts/crosslinks.py` writes the blocks (into the tutorial scripts
  too); its `--check` runs in the pre-push hook and before the documentation
  build, so that a page moved or added cannot leave its links behind. Every
  tutorial has an `@id`.
- *Elastic moduli* and *Parametrizations and conversions* document the roles,
  the compliance builders and every direct formula.

## v0.11.0 — one name per operation, symmetries kept through a change of basis, Kelvin–Mandel vectors

A minor release. Its fixes: a tensor stored with its symmetries, written in
another basis, could come back in full storage: from a non-orthonormal basis
the round-off of its new components grows with the conditioning of the basis,
beyond the tolerance with which the storage is decided. A minor-symmetric
fourth-order tensor in full storage is singular as a 9×9 matrix, so that `inv`
failed, or inverted round-off, on tensors that were perfectly invertible: in
MeanFieldHomogenization, the dilute localization `inv(𝕀 + ℙ : δℂ)` of a matrix
written in a random non-orthonormal basis failed in 2 cases of 200. Its
additions: the tensor operations MeanFieldHomogenization kept for itself, so
that a tensor computation has one home. And its names: each operation now has
one name, which says what it does (`express` a tensor in a basis, `project` it
on a class, `ti_constants` of a transversely isotropic tensor), where 0.10 had
several (`mandel`, `mandel66`, `mandel66_minor`, `mandel33_minor` for one
matrix) or abbreviations (`rot6`, `get_ℓ8`, `arg_cubic`). The former names are
removed rather than deprecated, together with those 0.8 had deprecated, so
that the package and its documentation show only one vocabulary.

### Breaking changes

- Renamed, the former names removed:

  | 0.10 | 0.11 |
  | :--- | :--- |
  | `change_tens(t, ℬ[, var])`, `change_tens(t, var)` | `express(t, ℬ[, var])`, `express(t, var)` |
  | `change_tens_canon(t)`, `components_canon(t)` | `canonical(t)`, `canonical_components(t)` |
  | `mandel66_minor(A)`, `mandel33_minor(A)`, `mandel66(A)` | `mandel(A; symmetrize = true)` |
  | `array_from_mandel66(M)`, `array_from_mandel33(M)` | `from_mandel(M)`, a tensor (`get_array` for its components) |
  | `tens_ti(C…, n)`, `ti_args(t)` | `ti_from_constants(C…, n)`, `ti_constants(t)` |
  | `tens_ti_eng`, `ti_args_eng` | `ti_from_constants(…; form = :engineering)`, `ti_constants(t; form = :engineering)` |
  | `tens_ti_hoenig`, `ti_args_hoenig` | `ti_from_constants(…; form = :hoenig)`, `ti_constants(t; form = :hoenig)` |
  | `tens_cubic`, `arg_cubic` | `cubic_from_constants`, `cubic_constants` |
  | `get_ℓ(t)`, `get_ℓ8(t)` | `walpole_coeffs(t)`, `walpole_coeffs(t, Val(8))` |
  | `getcoords` | `get_coords` |
  | `rot2(θ)`, `rot3(θ, ϕ, ψ)`, `rot6(θ, ϕ, ψ)` | `rotation_matrix(θ)`, `rotation_matrix(θ, ϕ, ψ)`, `rotation_tensor4(θ, ϕ, ψ)` |
  | `proj_tens(:TI, A, n)` | `project(A, :TI, n)`: the tensor first, as in every other function |
  | `ti_average_mandel66`, `iso_average_mandel66`, `ti_average_mat33` | `ti_average_mandel`, `iso_average_mandel`, `ti_average_matrix` |

  `rot3(θ)` with one angle was a 3D rotation; `rotation_matrix(θ)` is the 2D
  one, so the 3D rotation takes at least two angles. The moduli keep their
  symbols as exact aliases (`E_nu`, `k_mu`, `mu_nu`, `iso_stiffness_E_nu`).
- Removed, deprecated since 0.8: `KM`, `inv_KM`, `KM_material`, `KM_rotation`,
  `KM_IP`, `KM_OP`, the `*_from_KM` and `KM_from_*` parameter forms, the
  `km_*` blocks, `is_ISO`, `is_TI`, `is_ORTHO`, `is_CUBIC`, `tens_TI`,
  `tens_TI_eng`, `tens_TI_Hoenig`, `arg_TI`, `arg_TI_eng`, `arg_TI_Hoenig`,
  `fromISO`, `ISO`, `Walpole`, `LeviCivita`, `Christoffel`, `Lame`, `getOM`,
  `GRAD`, `SYMGRAD`, `DIV`, `LAPLACE`, `HESS`, `CoorSystemSym`, `CoorSystemNum`,
  `SubManifoldSym`, `coorsys_*_num`, the fields `χ_func`, `R_func`, `Γ_func` of
  a pointwise system (`CS.geometry.χ_func`, …), `intrinsic`, `print_tensor` and
  `Riemann`; the 0.8 and 0.3 sections of this file give their successors.
- As for any minor release before 1.0, a `[compat]` entry `TensND = "0.10"`
  does not accept 0.11: dependents widen it.

### Added

- Symmetric tensors as Kelvin–Mandel vectors, the representation constitutive
  laws are written on: `Mandel{T}` (an `SVector{6, T}`), `identity_mandel`,
  `trace_mandel`, `deviator`, `sqnorm_deviator` (the squared norm of the
  deviator, exactly zero for a change of volume), `von_mises`,
  `equivalent_strain`. Moved from MeanFieldHomogenization with the same
  arithmetic, so that its results keep their bits.
- `inv3`, the inverse of a 3×3 matrix by cofactors (the one `km_blocks` used
  privately, which MeanFieldHomogenization had a copy of), `sym3_inv`, its
  symmetric case from six entries, and `acoustic_components`, the six entries
  of the acoustic tensor of a component array along a direction of any length:
  the kernels of the integrals over directions of MeanFieldHomogenization's
  anisotropic Hill tensors, moved here.

- The isotropic elastic moduli, all of them: the stiffness from any of the
  fifteen pairs of the bulk modulus `k`, Young's modulus `E`, Lamé's `λ`, the
  shear modulus `μ`, Poisson's ratio `ν` and the P-wave modulus `M`
  (`iso_stiffness_bulk_young`, …, `iso_stiffness_poisson_pwave`), each modulus
  read from a stiffness (`bulk_modulus`, `young_modulus`, `lame_lambda`,
  `shear_modulus`, `poisson_ratio`, `pwave_modulus`) and each pair
  (`young_shear`, `lame_poisson`, …), so that any conversion is one composition.
  The builders take `Val(2)` for the plane-strain stiffness, with the in-plane
  bulk modulus as `bulk_shear` reads it. The pairs without `M` have the short
  names of their symbols, in ASCII and in Greek letters (`k_mu` and `k_μ`,
  `E_nu` and `E_ν`, `λ_μ`, `iso_stiffness_E_ν`, …), the former ones kept. No
  formula branches on a value: symbols and dual numbers go through.
- `plane_strain_stiffness` and `plane_stress_stiffness`, the in-plane stiffness
  of an isotropic material under either hypothesis, and
  `plane_stress_to_plane_strain`, `plane_strain_to_plane_stress`, the moduli
  with which one is computed as the other. A manual page, *Elastic moduli*,
  gives the formulas of every conversion.
- `mandel(t; symmetrize = true)`, on a tensor, a Tensors.jl tensor or a
  component array, of order 2 or 4, in 3D or 2D: the Kelvin–Mandel form of the
  minor-symmetric part of the components, whatever their storage, with no
  assumption of major symmetry, read exactly (to the last bit) where the
  components have the minor symmetries.

### Fixed

- `express` (formerly `change_tens`) keeps the symmetries of a tensor stored symmetric when both
  indices of each symmetric pair keep the same variance: the new components
  are symmetrized as the constructor symmetrizes those that pass its test, but
  unconditionally. Where the old components passed the test, the bits are
  unchanged. Floating-point and dual numbers only; exact element types are
  exact already.
- `inv` of a fourth-order tensor in full storage whose components have the
  minor symmetries inverts it on the symmetric tensors (its Kelvin–Mandel
  matrix), as if it had been stored symmetric; derivatives included.

## v0.10.0 — random tensors through `rand`

A minor release that gives random tensors the name Julia gives every random
draw. Drawing a tensor was `random_tens(rng, class)`, a name of its own where
Julia's standard library, and Tensors.jl beside it, write `rand(rng, T)`.
Code that already draws numbers with `rand` now draws tensors the same way, and
gets the forms of `rand` it knows: without a generator, with a size, `rand!`.

### Breaking changes

- **`random_tens` is removed**; it is now `rand`, with the same arguments and
  keywords: `rand(rng, TensCubic; definite = true)`,
  `rand(rng, TensTI{4}; axis = (0.0, 0.0, 1.0))`, `rand(TensOrtho{4})`. The
  laws of the draws are unchanged, so a seeded draw gives the same tensor as
  before. No package of the organization called `random_tens`.
- As for any minor release before 1.0, a `[compat]` entry `TensND = "0.9"`
  does not accept 0.10: dependents widen it to `"0.9, 0.10"` (nothing else to
  change unless they called `random_tens`).

### Added

- `rand(rng, class, dims...)` and `rand!(rng, A)`: an array of tensors, each
  from the default law of the class, from the same stream as the scalar form.
  With keywords, an array is a comprehension.

## v0.9.0 — SymPy as an extension, Julia 1.13

A minor release, whose aim is a lighter load: two thirds of the time of
`using TensND` went to loading and compiling PythonCall, the bridge to Python
under SymPyPythonCall, for users who never wrote a SymPy symbol.

### Breaking changes

- **SymPyPythonCall is an optional dependency.** TensND still dispatches on
  SymPy's `Sym` (through SymPyCore, pure Julia and light), but everything that
  calls Python is in the extension `TensNDSymPyPythonCallExt`, which
  `using SymPyPythonCall` activates: the symbolic operations on a `Sym`
  (`tsimplify`, `tfactor`, `tsubs`, `tdiff`, `ttrigsimp`, `texpand_trig`,
  `tlimit`), the default coordinates of the coordinate systems and of their
  bases (`coorsys_cartesian()`, `coorsys_polar()`, `coorsys_cylindrical()`,
  `coorsys_spherical()`, `coorsys_spheroidal()`, `init_cartesian()`,
  `init_polar()`, `init_cylindrical()`, `init_spherical()`, `init_rotated()`,
  and their `Val(Sym)` forms), and the conversion of a Julia matrix of `Sym`
  to a `sympy.Matrix`. Code that writes SymPy symbols already loaded
  SymPyPythonCall to get `symbols` and `@syms`, and runs unchanged; code that
  called a coordinate system without coordinates and without loading
  SymPyPythonCall now gets a `MethodError` whose message says to load it.
- **Julia 1.13 or later** (`julia = "1.13"`): 1.12 is no longer tested.
- Under SemVer below 1.0, a minor release is breaking whatever the API did:
  dependents bounded at `TensND = "0.8"` must widen their bound to accept 0.9.

### Measured

`using TensND` in a fresh process: 1.45 s against 4.3 s for 0.8.5, the same
machine, three pairs of runs (PythonCall is no longer loaded). Every package
built on TensND starts that much sooner.

### Documentation

The installation page and the page on symbolic and numeric element types say,
in a table, which package to load for which symbols; the page on coordinate
systems says what the default coordinates need.

## v0.8.5 — sums of structured tensors on different references, random tensors

A patch release, additive. The sum or the difference of two structured tensors whose
references do not match (two cubic tensors on different cubes, two orthotropic
tensors on different frames, a cubic or a transversely isotropic tensor with an
orthotropic one off its frame) threw an `ArgumentError`, although the rule
stated for the cross-type operations, and followed by the transversely
isotropic ones, is to fall back to the generic tensor. They now return the
exact result, and keep a structured class whenever the two references share
the symmetries of one:

- orthotropic tensors on frames equal up to a signed permutation of the axes,
  and a cubic tensor with an orthotropic one on such a frame: orthotropic, the
  second operand's coefficients permuted onto the first's frame;
- transversely isotropic tensors about opposite axes (or equal within 1e-10):
  transversely isotropic, the terms odd in the axis of the `SO(2)` shapes
  changing sign; about orthogonal axes: orthotropic on the frame of the two;
- a cubic tensor with a transversely isotropic one about an axis of the cube:
  orthotropic on the frame of the cube.

Otherwise the result is the general tensor of canonical components the sums of
those of the operands, formed from their canonical Kelvin–Mandel matrices in
closed form: 163 ns against 10 µs through their 81 components, measured for two
cubic tensors. Every branch returns a concrete type, so that callers split the
small union of the result without allocating. Measured against 0.8.4 in a
compiled caller, sums on shared references are no slower but for two
orthotropic tensors on one frame (+0.8 ns, the union of the result), and two
cubic tensors on one cube add six times faster without allocating (11 ns
against 70 ns and 144 bytes).

A new test sums and subtracts every pair of structured classes at orders 2 and
4, on frames and axes drawn at random, against their canonical components,
with dual coefficients, and with symbolic ones; it requires the structured
class in every configuration listed above, and compares the generic route with
the sum of the 81 components. None of these pairs was tested before.

`random_tens` draws a tensor of any class (isotropic, transversely isotropic,
orthotropic, cubic, generic, every shape of each) with random coefficients and,
for a class with a direction, a uniformly random axis or frame, which a keyword
fixes; `definite = true` makes it positive definite. `random_rotation`,
`random_axis` and `random_basis` draw the orientations alone. Tests drew their
frames from uniform Euler angles, which favor the poles (the mean square height
of the axis is 1/2 instead of 1/3): the orientations now follow the Haar
measure of SO(3), and the coefficients follow laws invariant under rotations, the
Kelvin–Mandel blocks of each class drawn from the Gaussian orthogonal ensemble.
A test checks the Haar moments and the law of the angle of a rotation, the
uniformity of an axis, the isotropic projection as the mean of a crystal over
random frames, and the invariance of the coefficient laws. The manual has a
page on them, and the theory of rotations a section on the uniform law.

Three operations no longer go through the 81 components of a minor-symmetric
generic tensor to check its symmetries back at run time: the sum, the
difference and the double contraction of an isotropic tensor with one stored
as such in an orthonormal basis now stay in that storage, and so does the
negation of any tensor, which went through a broadcast. Measured in
MeanFieldHomogenization, these checks took most of a Mori–Tanaka step with a
crack: with its own change, the step goes from 96 µs to 1.5 µs. The result is
the same tensor, in the same basis and storage, to rounding.
`compliance_op_block(X)` reads both triangles of `X`, so that it is
`n ⊗ˢ X ⊗ˢ n` for an `X` without symmetry too; for a symmetric `X` it is
unchanged.

## v0.8.4 — the inverse of a Kelvin-Mandel matrix on the deviators

A patch release, adding one function. `deviatoric_pinv(M)` is the
pseudo-inverse of a 6×6 Kelvin-Mandel matrix that acts on the deviators only:
its inverse there, zero on volume changes. The deviatoric stiffness of an
incompressible medium has no inverse, and its compliance on the deviators is
what the self-consistent schemes of viscoplastic polycrystals need, with an
anisotropic matrix, in MeanFieldHomogenization. The function writes it
`(M + 𝕁)⁻¹ − 𝕁` and inverts by blocks with `mandel_inv_schur`, without an SVD
or pivoting, so that dual numbers and symbols go through; it is checked by the
four Moore–Penrose conditions, against `pinv`, by its derivative and in symbols.
Nothing that existed changes.

## v0.8.3 — permuted bases built with their dimension known

A patch release, for speed. `permute_basis` and the conversion of a rotated
basis to another element type built the result from a matrix whose size, hence
the dimension of the basis, was read at run time. The basis they returned was
therefore not inferred, and neither was anything built on it: in
MeanFieldHomogenization, an ellipsoid whose semi-axes have to be sorted, a
prolate spheroid for one, is built on a permuted basis, and every computation on
it started with a dynamic dispatch. `RotatedBasis` now has a constructor taking
the dimension as a type parameter, which the matrix constructor forwards to, and
both functions pass the dimension of the basis they start from: the result is a
union of the canonical and the rotated basis of that dimension, concrete for
inference.

The vectors of an orthonormal basis, permuted and signed, are orthonormal, so
`permute_basis` no longer checks the orthogonality of the result when the basis
it starts from is orthonormal by type; a general `Basis` is still checked and
refused when it is not orthonormal. A permutation of the canonical basis falls
from 0.72 to 0.17 µs, and the basis it returns is the same as before, matrix,
angles and type, to the bit.

## v0.8.2 — structured tensors in the type their components need

A patch release, a fix. The components of the structured tensors carry 1/2 and
1/3 (the isotropic and cubic projectors, the Walpole tensors 𝕎₂ and 𝕎₅) or 1/√2
(𝕎₃ and 𝕎₄), but their coefficients were stored in the type they were given.
Integer coefficients thus made tensors whose components could not be formed:
`walpole_basis((0, 0, 1))`, `TensTI{4}(1, 2, 0, 1, 1, (0, 0, 1))`,
`TensISO{3}(3, 2)` or a `TensCubic` on an integer frame threw an `InexactError`
as soon as they were displayed, read with `get_array` or multiplied, and the
inverse of an integer `TensTI{2}` did too. Rational coefficients were worse, as
nothing failed: the components 1/√2 of a `TensTI{4}` came out as the rational
nearest the floating-point value, silently.

A structured tensor now takes, when it is built, the element type its
components need: that of 1/√2 for a fourth-order `TensTI`, that of 1/2 for a
fourth-order `TensISO` and for `TensCubic`. Integers become floats, `BigInt`
becomes `BigFloat`, rationals stay exact where the components are rational
(`TensISO`, `TensCubic`) and become floats for a `TensTI` of order 4; floats of
every precision, complex numbers, dual numbers and symbolic types are kept as
they are. The typed constructors (`TensTI{4, Int, 5}(…)`, `TensISO{4, 3, Int}()`,
`TensCubic{Int, B}(…)`) refuse a type that cannot hold the components, with the
type to use. Tensors whose components are integers when their coefficients are
(`TensISO` and `TensTI` of order 2, `TensOrtho`) keep their integer type, and
their inverse is in the type of the reciprocal, as `inv` of an integer matrix
is. A tensor built from floating-point coefficients is unchanged, and so is the
cost of building it.

## v0.8.1 — basis vectors built with their static size

A patch release, for speed. `tens_basis(ℬ, i)` built the components of a basis
vector as a `Vector`, whose length is a run-time value, so the type of every
basis vector was decided at run time: each call cost a type instantiation and a
dynamic dispatch, about 0.8 µs for a vector of three numbers. The components are
now built with their static size, in the same storage as before (a `Vec` up to
dimension 3), and the call is inferred: 1.3 ns. Code that asks a basis for its
axes on a hot path gains in proportion. In MeanFieldHomogenization, the Hill
tensor of a spheroid in a transversely isotropic medium, which checks that the
two axes are parallel, falls from 2.56 to 1.66 µs, and a self-consistent
estimate on prolate spheroids from 88 to 68 µs. Nothing else changes: the same
vectors, of the same type, with the same components.

## v0.8.0 — orthotropic tensors of order 2 and without major symmetry

A minor release. The product of two orthotropic tensors on the same frame is
orthotropic on that frame, but not major-symmetric: in the material frame the
Kelvin-Mandel matrix is still a 3×3 normal block plus three shear moduli, and
the product of two symmetric blocks is symmetric only when they commute. With no
container for it, `TensOrtho ⊡ TensOrtho` returned a generic `TensCanonical`,
and so did every product an orthotropic tensor entered (with an isotropic,
cubic or transversely isotropic one): the class was lost at the first product,
and with it the closed-form inverse, sums and products of everything computed
after. `TensOrtho` is now parametrized as `TensTI` is, by its order and the
number of its coefficients: `TensOrtho{4, T, 9}` is the major-symmetric tensor
it always was, `TensOrtho{4, T, 12}` the general one (the counterpart of
`TensTI{4, T, 6}`), and `TensOrtho{2, T, 3}` the order-2 tensor diagonal in its
frame (the counterpart of `TensTI{2, T, 2}`). Products stay in the class.

### Breaking changes

- The minor version: `TensND = "0.7"` does not accept 0.8, downstream packages
  widen their bound.
- `TensOrtho{T, B}` becomes `TensOrtho{order, T, N, B}`, as `TensTI{order, T, N}`:
  `TensOrtho{Float64}` now reads `Float64` as the order and is an error, and
  `t isa TensOrtho{Float64}` must become `t isa TensOrtho{4, Float64}`. The
  constructors `TensOrtho(C₁₁, …, C₆₆, frame)` and `TensOrtho(KM, frame)` are
  unchanged and return `TensOrtho{4, T, 9}`. Methods that read nine
  coefficients from `get_data(::TensOrtho)` must restrict themselves to
  `TensOrtho{4, <:Any, 9}` or handle the other shapes: reading only the first
  nine coefficients of a twelve-constant tensor silently drops `C₂₁, C₃₁, C₃₂`.
- `A ⊡ B` returns a `TensOrtho{4, T, 12}` instead of a `TensCanonical` when `A`
  and `B` are orthotropic on the same frame, or one is isotropic, cubic on the
  same frame, or transversely isotropic about one of the frame axes. Its
  components are those of the old result up to rounding. On different frames the
  generic route is kept, so the product is inferred as a two-member union.
- The order-2 orthotropic projection (`proj_tens(:ORTHO, A, frame)` on a 3×3
  array or tensor, `best_fit_ortho` of an order-2 tensor) returns a
  `TensOrtho{2}` instead of a `Matrix`, as the TI projection returns a
  `TensTI{2}`; `get_array` of it is the former matrix.

- Functions are named as Julia names them, lowercase, a proper name included
  (as `cholesky` in LinearAlgebra); types keep their capitals. `KM` → `mandel`,
  `inv_KM` → `from_mandel`, and the whole `KM_*`/`*_from_KM`/`km_*` family →
  `mandel_*`/`*_from_mandel` (the constants `KM_IP`, `KM_OP` → `MANDEL_IP`,
  `MANDEL_OP`); `is_ISO`, `is_TI`, `is_ORTHO`, `is_CUBIC` → `isisotropic`,
  `istransverselyisotropic`, `isorthotropic`, `iscubic`; `tens_TI*` → `tens_ti*`,
  `arg_TI*` → `ti_args*`, `fromISO` → `iso_to_ti`; `ISO` → `iso_projectors`,
  `Walpole` → `walpole_basis`; `LeviCivita` → `levi_civita`; `Christoffel` →
  `christoffel`, `Lame` → `lame_coefficients`, `getOM` → `position_vector`;
  `GRAD`, `SYMGRAD`, `DIV`, `LAPLACE`, `HESS` → `grad`, `symgrad`, `divergence`,
  `laplacian`, `hess`. The former names still work with a deprecation warning
  naming their successor, and will be removed in a later minor release (the
  table is in the API overview). `divergence` is Tensors.jl's function, extended:
  `using TensND, Tensors` leaves one `divergence`. The Hessian is `hess`, since
  SymPy exports a `hessian` of its own. `E_nu`, `k_mu`, `mu_nu` and
  `iso_stiffness_E_nu` are now aliases of `young_poisson`, `bulk_shear`,
  `shear_poisson` and `iso_stiffness_young_poisson`, without a warning.
- The coordinate systems are one type, `CoordinateSystem{dim, T, G}`, of two
  geometries: `ExactGeometry` (closed-form expressions of SymPy or Symbolics
  coordinates, what `CoorSystemSym` was) and `PointwiseGeometry` (functions of
  the point, by automatic differentiation, what `CoorSystemNum` was). The
  pointwise predefined systems are the exact ones' constructors with
  `PointwiseGeometry` first: `coorsys_polar(PointwiseGeometry)` for
  `coorsys_polar_num()`, `coorsys_spherical(PointwiseGeometry, Float32)` for
  `coorsys_spherical_num(Float32)`, and `CoordinateSystem(OM_func, dim)` for
  `CoorSystemNum(OM_func, dim)`. `SubManifoldSym` is `Submanifold`. The former
  types and constructors still work, with a deprecation warning; the operators,
  accessors and results are unchanged. The exact and pointwise operators keep
  their two implementations, chosen by the geometry: the exact ones work on
  expressions of the coordinate symbols, the pointwise ones on functions of the
  point, and one implementation for both would have imposed one form on the
  other.

- Symbolic tensors go through **SymPyPythonCall** instead of SymPy.jl: SymPy is
  reached through PythonCall, and CondaPkg installs the Python module `sympy`
  itself, in an environment of its own, on first load. SymPy.jl reached Python
  through PyCall, which configures itself on whatever Python it finds: where that
  Python had no `sympy`, `using TensND` failed (the General registry's AutoMerge
  check stopped loading TensND, v0.7.0 included). Code that writes `using SymPy`
  must write `using SymPyPythonCall`: the symbols of SymPy.jl (`Sym{PyObject}`)
  are another type than TensND's (`Sym{Py}`). To use a Python of one's own (with
  `sympy`), set `JULIA_CONDAPKG_BACKEND = "Null"` and `JULIA_PYTHONCALL_EXE`
  before loading TensND. PyCall is no longer a dependency, of the package, its
  tests or its documentation.

### Added

- `TensOrtho{4, T, 12}`: `TensOrtho{4}(C₁₁, …, C₆₆, C₂₁, C₃₁, C₃₂, frame)` or
  `TensOrtho(KM, frame, Val(12))`. Closed forms on the blocks: components,
  `KM_material`, `KM`, change of basis, `+`, `-`, scalar products, `⊡`, `inv`,
  `transpose` (the normal block transposed), `adjoint`,
  `Tensors.majorsymmetric` (the nine-constant symmetric part),
  `issymmetric`/`ismajorsymmetric` (exact, as for the six-parameter `TensTI`),
  display. A nine-constant operand meets a twelve-constant one in the general
  form.
- `TensOrtho{2, T, 3}`: `TensOrtho{2}(a₁, a₂, a₃, frame)`, `a₁P₁ + a₂P₂ + a₃P₃`.
  Sums, products (`⋅`), inverse, trace, `transpose`, change of basis and
  display in closed form; with `TensISO{2}` and a coaxial `TensTI{2,T,2}`
  (`iso_to_ortho`, `walpole_to_ortho`); `⋅` with a vector; `⊡` with an order-4
  orthotropic, isotropic, cubic or coaxial TI tensor, which stays a
  `TensOrtho{2}`; `⊗` of two of them, a `TensOrtho{4}` (nine constants for a
  self product, twelve otherwise).
- `walpole_to_ortho` of a six-parameter `TensTI{4}`, onto the twelve-constant
  form, and with it `TensTI{4, T, 6} ± TensOrtho{4}` about a frame axis.
- `TensTI{4} ⊡ TensOrtho{4}` and `TensOrtho{4} ⊡ TensTI{4}` (five or six
  parameters) in closed form when the axis is one of the frame axes, generic
  otherwise.
- `transpose` and `adjoint` of every `TensTI` shape: `ℓ₃ ↔ ℓ₄` and
  `ℓ₇, ℓ₈ → −ℓ₇, −ℓ₈` at order 4, `c → −c` at order 2.

### Fixed

- Julia 1.14 (LLVM 23) crashed with a segmentation fault in its register
  coalescer while compiling the inverse of a fourth-order tensor of
  `ForwardDiff.Dual` numbers on processors with AVX-512 (the Intel runners of
  GitHub Actions among them): the inverse factorized the Kelvin-Mandel (or
  Voigt) matrix of duals itself, which unrolls StaticArrays' LU over the dual
  type, and any derivative taken through it could take the process down, as
  MeanFieldHomogenization's concentration tensors did. `inv` of a generic
  4th-order tensor with dual components now inverts the matrix of the values
  once and propagates each partial by the implicit-function theorem,
  d(M⁻¹) = -M⁻¹ dM M⁻¹, recursively for nested duals: the values are bitwise
  those of the previous route, the partials agree to 1e-16 on a 6×6 Mandel
  matrix, no LU is compiled over duals, and the inverse is 1.4 times faster
  (572 → 399 ns, one partial).

### Changed

- `test/test_tens_anisotropic.jl` is a sequence of top-level test sections
  instead of one enclosing section: a top-level block holding loops is compiled
  as one function, and the file took more than 3 GB to compile as one block
  (killed at a 3 GB cap), against 0.93 GB section by section. No assertion is
  dropped.

## v0.7.0 — tensors read in the basis they are written in

A minor release. Several routines read the components of a tensor in its own
basis (`get_array`, `t[i, j, …]`) as if they were canonical, which is right for
the structured types and for a tensor in the canonical basis, and wrong for any
tensor written in a rotated basis: projections about a canonical axis or frame,
symmetry search, rotational averages, `dotdot`. They now work in the basis the
tensor is written in, bringing the cheap object (an axis, a frame, a 3×3
rotation) into it rather than the components out of it, so a tensor in the
canonical basis pays nothing. Comparisons follow the same rule. Every check runs
with each operand in its own random basis, rotated or not orthonormal.

The release also gathers here the generic tensor code MeanFieldHomogenization
carried (isotropic moduli, coefficient vectors, dual-number helpers, frames, the
Kelvin-Mandel block algebra about a normal, the Tensors.jl bridge and Voigt
forms), stops redefining Tensors.jl's symmetry predicates, makes the change of
basis and the Kelvin-Mandel matrices of the structured classes several times
faster and type-stable, and keeps Julia's development version (1.15-DEV) from
crashing on SymPy matrices.

### Breaking changes

- The minor version: `TensND = "0.6"` does not accept 0.7, downstream packages
  widen their bound.
- Results change for tensors written in a rotated basis, where they were wrong:
  `proj_tens`, `is_ISO`/`is_TI`/`is_ORTHO`/`is_CUBIC`, `best_fit_*`,
  `best_sym_tens`, `isotropify` (non-orthonormal bases), `transverse_isotropify`,
  `dotdot`, and `(α𝕁 + β𝕂) ⊡ B` for a non-symmetric `B`.
- `RotatedBasis(R)` refuses a matrix that is not orthogonal (comparable element
  types); `Basis(R)` is the general basis.
- `isapprox` between tensors compares in their common basis instead of the
  canonical one: same verdict for orthonormal bases, the tolerance applies to the
  components in that basis.
- TensND no longer redefines Tensors.jl's `issymmetric`, `isminorsymmetric`,
  `ismajorsymmetric` and `majortranspose` on Tensors.jl's own types (type
  piracy). Loading TensND used to make them tolerant to round-off for everyone;
  they are exact again, as Tensors.jl defines them. The methods on TensND's own
  tensors are unchanged.
- `arg_TI` of a six- or eight-parameter `TensTI` is refused unless the tensor is
  major-symmetric (see *Fixed*).
- `change_tens_canon` of a `TensISO`, `TensTI`, `TensOrtho` or `TensCubic`
  returns it as it is (its components are canonical already) instead of a
  generic `Tens`; use `generic_tens` for the generic form.
- `norm` of a tensor with complex components is now real (Hermitian); it was the
  complex square root of the self-contraction.
- Rich display goes through `show(io, ::MIME"text/plain", x)`: a tensor or a
  basis printed into a buffer, a file or an `IOContext` is printed there, where
  it used to go to `stdout` whatever the stream.

### Fixed

- **Projections and symmetry search of a tensor in a rotated basis** projected
  about a canonical axis or frame the components of another frame. The golden
  case `gen_rot/best_fit_ti` moved accordingly: the old projection was 21.95 away
  from the tensor, the new one 15.16.
- **The TI, ORTHO and CUBIC projections, and the second-order ones,** went
  through the Euler angles of the axis or frame, whose derivative is infinite at
  e₃ and at the canonical frame (NaN under ForwardDiff), and conjugated a SymPy
  symbol not declared real (`'`); they use the 6×6 congruence of the frame
  matrix.
- **`coorsys_spherical_num`**: the second component of 𝐞ᶿ was `sin θ cos ϕ`
  instead of `cos θ sin ϕ`, so the "normalized" basis was not normed and every
  tensor written in it was wrong.
- **`dotdot`** left one operand in another basis than the others, and threw on a
  structured tensor (it read its coefficient tuple as components).
- **`(α𝕁 + β𝕂) ⊡ B`** took β B instead of β sym(B).
- **`_KM_of_array`** returned a 9×9 matrix for an array slightly off minor
  symmetry, which broke the projections.
- **`_extract_vec`** of a vector tensor (an axis given as a `Vec`) read its own
  basis.
- The change of basis of components used `'`, which conjugates complex and
  non-real symbolic bases; `transpose` now.
- **`arg_TI` of a six- or eight-parameter `TensTI`** ignored ℓ₄, ℓ₇ and ℓ₈, so a
  tensor that is not major-symmetric got five constants that were not its own
  (and so did `arg_TI_eng`, `arg_TI_Hoenig`).
- **`dcontract`, `qcontract` and `scontract` of plain arrays conjugated** their
  first argument (they went through `dot`, the Hermitian product): wrong on
  complex components, and `conjugate(a)` on a SymPy symbol not declared real.
  The tensor route (`⊡` on TensND tensors) was not affected.
- **`norm` of a complex tensor** returned a complex number; it is now the
  Hermitian norm (`sqnorm` gives its square).
- **Julia 1.15-DEV (and 1.14 once JuliaLang/julia#63672 is backported) crashed**
  with a segmentation fault as soon as SymPy converted a matrix of `Sym`
  (`transpose`, `inv`, `det`, `norm`, …): the compiler fails on SymPyCore's
  one-piece conversion. The `sympy.Matrix` is now assembled row by row; SymPy
  receives the same object and every result is unchanged.

### Added

Most of these were MeanFieldHomogenization's, and are of use to any user of
TensND.

- Isotropic moduli: `iso_stiffness(k, μ)`, `iso_stiffness_E_nu`, `k_mu`, `E_nu`
  (3-D, and plane strain for a `TensISO{4,2}`), `poisson_ratio`, `mu_nu`.
- Coefficients: `rebuild`, `param_norms`, `to_vector`, `from_vector`, `sqnorm`,
  `generic_tens`; `real`, `imag` and `conj` of a tensor in its class.
- Bases: `frame_from_axis(n; in_plane, T)`, `permute_basis(ℬ, σ; negate)`,
  `euler_basis(angles; T)`, `canonical_eltype`; `KM_rotation(R)` (formerly the
  private `_KM_rotation`), the 6×6 Kelvin-Mandel matrix of a rotation.
- Dual numbers and element types: `primal`, `carries_partials`, `primal_type`,
  `dual_depth`, `dual_channels`, `float_like`; `isparallel(a, b; rtol)`, by a
  relative tolerance on comparable numbers and an exact structural test on
  symbolic ones.
- Transverse isotropy: `proj_tens(Val(:TI6), …)`, `dot(::TensTI{2}, vector)`,
  `ti2_params_from_matrix`, `ti_average_mat33`.
- The Kelvin-Mandel block algebra about a normal: `KM_IP`, `KM_OP`,
  `km_ip_block`, `km_op_block`, `km_ip_embed`, `km_op_embed`, `km_from_blocks`,
  `km_inv_schur`, `plane_pinv`, `plane_pinv2`, `acoustic_tensor`,
  `compliance_op_block`, written without pivoting so that duals and symbols go
  through; `mandel66`, `mandel33_minor`, `array_from_mandel33`.
- The Tensors.jl bridge and the Voigt forms: `to_tensors`, `from_tensors`,
  `voigt_stress`, `voigt_strain`, `stress_from_voigt`, `strain_from_voigt`,
  canonical components whatever the basis.
- `Tensors.majorsymmetric` and `Tensors.symmetric` on TensND tensors, keeping
  the symmetry class (a six- or eight-parameter `TensTI` gives its
  five-parameter form).

### Changed

- `KM` and `change_tens` of a `TensTI{4}`, `TensOrtho` or `TensCubic` no longer
  go through the 81 canonical components: `KM` evaluates its 36 entries (or,
  for `TensOrtho` and `TensCubic`, the congruence of the material-frame matrix),
  and `change_tens` into an orthonormal basis writes the axis or frame in that
  basis. `KM` is 4 to 30 times faster (1.4 µs → 86 ns for an orthotropic
  tensor), `change_tens` 6 to 15 times faster and allocation-free; results agree
  with the former route to one ulp, symbolic expressions are unchanged for `KM`.
- A change between orthonormal bases uses Tensors.jl's static operations
  instead of four index contractions of an array: `change_tens` of a symmetric
  fourth-order tensor is twelve times faster (2.05 µs → 171 ns), and products,
  sums and changes of basis of tensors written in rotated bases are now
  type-stable (they were inferred as `Any`). `components` still returns an
  `Array`.
- The product, sum and difference of an isotropic and a transversely isotropic
  tensor are inferred as a `TensTI`: the isotropic operand is lifted onto the
  other's axis, so the run-time axis comparison and its generic fallback are
  skipped. Without it, a chain such as `C₁ ⊡ inv(𝕀 + ℙ ⊡ δℂ)` with a TI `ℙ` was
  inferred as `Any`. An isotropic tensor added to or contracted with a generic
  one gives a result at the static dimension of the types.
- `get_array` of `TensOrtho` and `TensCubic` is exactly minor-symmetric and a
  third faster; `ti_average_mandel66` and `transverse_isotropify` rotate in
  Kelvin-Mandel space (3.4 and 1.6 times faster).
- An isotropic tensor changes orthonormal basis without rotating its components,
  whatever the element type of the basis.

## v0.6.2 — no tie with Symbolics, LinearAlgebra or MutableArithmetics

A patch release. Thirteen pairs of methods, each made of a method of TensND and
a method of a package it loads, matched the same calls equally well, and Julia
refused those calls as ambiguous. The most visible was the division of a tensor
by a `Symbolics.Num`, which MeanFieldHomogenization makes when it closes an
average by a symbolic volume fraction. Each call now returns what TensND
returns for any other number or array, and Aqua's ambiguity check runs with no
function excluded.

### Fixed

- **A tensor divided by a `Symbolics.Num` threw an ambiguity error** as soon as
  its entries were real, symbolic ones included, since `Num <: Real`: Symbolics
  divides any real array by a `Num`, and the division of TensND matched as
  well. The division is restated on the intersection of the two signatures for
  `TensISO`, `TensTI`, `TensOrtho`, `TensCubic` and any other tensor, and keeps
  the structure of the tensor.
- **`dot(::TensISO{2}, ::Diagonal)` and its mirror** tied with the `dot` of
  LinearAlgebra on a `Diagonal`; they contract, as with any other matrix.
- **`dot` between a `TensISO{2}` and an array of MutableArithmetics numbers**,
  a package Symbolics loads, tied with the `dot` of MutableArithmetics. The
  methods of `dot` on plain arrays now require numeric entries, as the entries
  of a tensor are: an array whose element type is not a `Number`, such as a
  `Vector{Any}`, no longer contracts with an isotropic tensor through `⋅` and
  must be converted first.
- **`normalize(ℬ::AbstractBasis, var)`** tied with the
  `normalize(::AbstractArray, ::Real)` of LinearAlgebra. `var` is now a `Symbol`,
  as documented, and `normalize(ℬ, p::Real)` is the p-norm normalization of the
  basis matrix by LinearAlgebra.

### Tests

- Aqua's ambiguity check runs without exclusions, and a new test file checks
  what the formerly ambiguous calls return.

## v0.6.1 — matrix expressions written as matrices

### Changed

- **The transversely isotropic tensors were assembled entry by entry**, with
  the Levi-Civita symbol rewritten in each function as a closure that tested
  whether the index triple belonged to one of two tuples. `get_array` of the
  order-2 tensors now states the closed form, `a(𝟏 − n⊗n) + b n⊗n + c[n]ₓ`, in
  static algebra copied once into the result, and a single helper builds the
  cross-product matrix `[n]ₓ` for the order-2 and order-4 tensors and their
  `getindex`. Against v0.6.0 on the same machine, `get_array` is 2 % to 28 %
  faster and `getindex` 5 % to 17 % faster with indices known at run time;
  every value of the golden lock is equal to the bit. Kept as loops, because
  every matrix or broadcast form measured slower: `KM` of an isotropic tensor,
  the quadratic form of `transverse_isotropify`, the partial trace of the
  symmetry search and the scaled bases.

### Fixed

- `𝐞(i, dim, T)`, the form its docstring documents, threw a `MethodError`: the
  integer form forwarded the dimension and the element type unchanged to the
  method that expects them as `Val`s, so only `𝐞(i)` worked.

### Tests and documentation

- Tensors are compared through `≈` and `norm`, no longer by differences of
  component arrays: `get_array` returns the components in each tensor's own
  basis, so such a difference is wrong as soon as the two bases differ.
  Symmetry gaps use `permutedims`; the numerical-operators tutorial writes
  Hooke's law as `λ tr(ε) 𝟏 + 2μ ε`; the Gram matrix of the Walpole basis uses
  `⊙`. Index comprehensions that are the independent reference of a test (a
  tensor product checked component by component, a rotation by its 3⁸-term
  definition) are kept: replaced by the operation under test, the test would
  be circular.

## v0.6.0 — no OMEinsum, no NLopt, and every number type through the algebra

An audit of the whole package for speed, for the number types it must carry
(integers, rationals, `ForwardDiff` duals at any nesting, SymPy and Symbolics),
and for correctness. Every step was held against a bitwise lock of the tensor
algebra recorded on the code of v0.5.1 (`test/test_golden.jl`, 83 cases): no
value moved except where a defect is listed below.

The two dependencies that did the heavy lifting are gone. Changes of basis and
contractions now go through direct kernels (`src/contraction_kernels.jl`),
written for any order and any mix of covariant and contravariant indices, and
as fast as `einsum` or faster on every case measured. The free-orientation
projections no longer need `using NLopt`: the orientation is found by a
screening of fixed orientations followed by Newton's method with the exact
Hessian, and in closed form at order 2. On 561 test tensors the new search is
never worse than the NLopt one, and better on 8 transversely isotropic cases,
where NLopt stopped at a local minimum.

### Breaking changes

- Below 1.0 a minor release is breaking for the resolver: packages with
  `TensND = "0.5"` must widen their bound to accept 0.6.
- `isequal` is structural — same basis, same components, same variances outside
  orthonormal bases — and `hash` agrees with it. It used to compare two tensors
  after writing them in a common basis, as `==` does, while `hash` hashed the
  components in each tensor's own basis: two `isequal` tensors could hash
  differently, which `Dict` and `Set` rely on never happening. `==` still
  compares the mathematical objects, whatever their bases.
- `KM(t, b, var; kwargs...)`: the keyword arguments were trailing positional
  ones, so none could be passed.
- `Tens`, `TensRotated` and `TensOrthogonal` take their basis as a fifth type
  parameter. Code that names the four-parameter types keeps working, those
  names being the union over all bases.
- `OrthogonalBasis` takes the type of the orthonormal basis it scales as a third
  type parameter, so that this field is concrete. `OrthogonalBasis{dim, T}`
  keeps naming every orthogonal basis of that dimension and element type.
- Arguments are validated by exceptions rather than `@assert`, which may be
  compiled out: mismatched axes or frames in structured sums throw
  `ArgumentError`, a non-square basis matrix `DimensionMismatch`, an invalid
  variance `ArgumentError`.
- TensND no longer redefines the display of a Tensors.jl fourth-order tensor
  for every session that loads it.
- `unset_coorsys!` also forgets the letter and the coordinate names that the
  default chart gave to `pprint`.
- The free-orientation projections (`proj_tens(sym, A)`,
  `best_sym_tens(t; optimize_angles = true)`) refuse `ForwardDiff` duals with an
  `ArgumentError` pointing to a given axis or frame, since the orientation
  they find carries no derivative; they raised `MethodError`. Their results can
  change where NLopt had stopped at a local minimum (see above).

### Fixed

- `sotimes` of two second-order tensors raised `UndefVarError`, so did
  `S ⊗ˢ S` for every order-2 `Tens`.
- `t ⊗ t` raised `MethodError` for a non-symmetric second-order tensor: the
  short cut for a product of a tensor with itself assumed symmetric storage.
- A tensor of dimension 4 or more raised at construction (`Tens([1, 2, 3, 4])`):
  Tensors.jl has no type there. Its components now stay a plain array.
- A rotation by a dual angle at zero collapsed to the canonical basis, which
  zeroed every derivative with respect to the angle for |θ| below about 1e-8:
  `isidentity` and `isdiagonal` compared values only. They now also require
  the derivatives to vanish. `isdiagonal` threw on integer and rational bases.
- A `Float64` tensor written in a basis of duals or symbols raised
  `MethodError`, and so did `scontract` of a `Float64` tensor with a dual one,
  or an orthogonal basis with dual scale factors: the components were converted
  back to the element type of the tensor. They now take the type that holds
  both.
- Under automatic differentiation the symmetry candidates of `best_sym_tens`,
  `is_TI` and `is_ORTHO` fell back to `e₃` and the canonical frame, so a TI or
  orthotropic tensor about any other axis was reported `:ANISO`. The
  eigendecomposition now takes duals (values from LAPACK, derivatives from
  first-order perturbation theory, level by level).
- `KM` of an isotropic tensor with integer moduli threw `InexactError`;
  `isotropify` turned rational and symbolic moduli into floats; the azimuthal
  averages threw on an integer axis; `RotatedBasis` threw on integer angles.
- The order-2 cubic projection, which is the isotropic one, takes any element
  type.
- `natvec` of a numerical chart took any variance but `:cov` for `:cont`. A
  variance given as a `Symbol` is now read the same way everywhere (`Basis`,
  `natvec`, `tens_basis`, `strvecbasis`): anything but `:cov` or `:cont` throws
  `ArgumentError`, where it used to fail to find a method.

### Performance

Same machine, v0.5.1 against v0.6.0, values equal:

- change of basis ×17–27, contractions ×5–40, closed-form `isotropify` ×37,
  `KM` of dual tensors ×21, `best_sym_tens` 20 % faster;
- orientation search ×1.9 (TI), ×3.5 (orthotropic), ×3.7 (cubic), ×75–178 at
  order 2;
- the scaling between orthogonal and orthonormal components ×3–8;
- `KM` of a `TensTI` ×2.9 and of a `TensOrtho` ×2.1, the product of two TI
  tensors about different axes ×1.7 and their sum ×1.4;
- the product of a dual tensor with a plain one, both canonical, from 361 ns
  to 19 ns with no allocation (the TI case about different axes ×1.6): the
  two canonical bases of different element types were found equal only at run
  time, which left every such product with a dynamic dispatch;
- `inv_KM` of a static array: the size of the array gives the tensor type by
  dispatch, so the result is inferred.

The structural reasons: concrete type parameters instead of abstract fields
(the basis of a tensor, the functions of a numerical chart), variances
dispatched without a run-time `Val`, the dimension read from the type (also
where a structured tensor is turned into a Tensors.jl array), dispatch instead
of a run-time test wherever the type holds the answer (the class of a tensor in
the symmetry search, `hasmethod` gone; the orthonormality of a scaled basis;
number against array in the numerical charts), no `Dict` or temporary array in
the loops, `Base.@pure` removed. The paths that are
type-stable by construction are now held to it by tests of inference and
allocations (`test/test_hot_paths.jl`).

### Internals

- `src/tens.jl` split by subject: storage, display, components, Kelvin-Mandel,
  algebra, symmetry search, orientation search.
- The lock compares to the bit with `TENSND_GOLDEN_BITWISE=true` and to 8 ulps
  of each case otherwise: BLAS reductions differ in their last bit from one
  machine to another.
- Patch coverage 100 %.

## v0.5.1 — `dotdot` is exported

### Fixed

- `dotdot` is now exported. Its docstring shows `dotdot(n, ℂ, n)` computing the
  acoustic tensor after a plain `using TensND`, but the name was only reachable
  as `Tensors.dotdot`, or after `using Tensors`, so the example failed as
  written. The test suite loads Tensors itself, which is why nothing noticed.
  The exported name is the same function as `Tensors.dotdot`, so loading both
  packages raises no conflict. Its docstring is now on the API page of the
  symbolic helpers and array algebra, which the documentation build requires
  of every exported name.

### Documentation

- The README now lists `TensCubic` among the structured tensors and the cubic
  class among the symmetry projections, both released in v0.5.0 and until now
  named only in the manual.
- Citations are author-year, as in MeanFieldHomogenization and ChemistryLab: a
  `[3]` told the reader nothing without a trip to the References page. A
  citation that is the subject of a sentence or follows a preposition reads
  "Walpole (1984)", the others "(Walpole, 1984)". Hovering a citation shows the
  full entry.
- A **Nomenclature** page lists the symbols that recur in the formulas, grouped
  by subject, and hovering an equation shows the symbols it holds with their
  meaning on that page. Both read `docs/nomenclature.toml`; a symbol with
  several meanings is explained only on the pages where each holds. The test
  suite checks the nomenclature and the typography of the formulas of the pages
  and of the docstrings.
- Two pages wrote `LinearAlgebra.normalize(ℬ)` as a broken code span, and one
  said that normalizing a basis makes it orthogonal; it makes its vectors unit
  vectors, and the basis orthonormal only if it was orthogonal.

## v0.5.0 — cubic symmetry as a first-class class

`TensND` could store an isotropic tensor in 2 scalars, a transversely isotropic
one in 5, an orthotropic one in 9 — and had nothing for the class every
cube-symmetric object lands in. A cubic crystal, a cubic array of inclusions, a
supersphere: all have **three** independent constants, and until now went
through the 21-component generic route.

`TensCubic` fills that gap with the same surface as the other three: storage,
constructors, accessors, closed-form algebra, mixed-class promotions,
projection, exact rotation-group average, symbolic and `ForwardDiff` support,
documentation and tests.

### The class is the one that is *closed*

It is worth stating what is different about it, because it is not merely "one
more class".

Under the octahedral group the Kelvin-Mandel space splits as
`A1g + Eg + T2g`, dimensions `1 + 2 + 3`, three inequivalent irreducible
representations each of **multiplicity one**. The commutant is therefore
spanned by three mutually orthogonal projectors, and the algebra is
componentwise:

    C = α J + β E + γ T ,   C⁻¹ = α⁻¹J + β⁻¹E + γ⁻¹T ,
    A : B = α_A α_B J + β_A β_B E + γ_A γ_B T .

Two consequences no other class here enjoys:

- **the product of two cubic tensors is cubic**, where `TensTI{4,T,5} ⊡
  TensTI{4,T,5}` widens to `N=6` and `TensOrtho ⊡ TensOrtho` leaves its class
  entirely. Cubic symmetry is a genuine commutative subalgebra;
- **major symmetry is automatic**, the three projectors being symmetric. A
  strain localization tensor, which in general has none, recovers it as soon as
  the morphology is cube-symmetric.

The geometry, by contrast, is orthotropy's: unlike an isotropic tensor, a cubic
one is only cubic relative to its cube axes, so the type carries a frame. With
one difference that is specific to the class and is implemented rather than
merely noted: the three projectors are invariant under the *whole* octahedral
group, so two frames related by a **signed permutation** of the axes describe
the same tensor with the same coefficients, and binary operations accept them.
Permuting the axes of an orthotropic tensor permutes `C₁₁, C₂₂, C₃₃`; permuting
those of a cubic one changes nothing. The test is "`ᵗF_A F_B` is a signed
permutation matrix", nine comparisons rather than enumerating 24 rotations.

### At order two, cubic *is* isotropic

The octahedral group leaves no second-order tensor invariant but a multiple of
the identity, so there is no `TensCubic` at order 2 and
`proj_tens(Val(:CUBIC), ::AbstractArray{T,2}, frame)` returns the isotropic
projection.

Not a technicality: it is why a cube-symmetric pore has a single **scalar**
resistivity contribution while its compliance contribution needs three
constants — and therefore why a conduction computation on such a morphology
carries no anisotropy signal at all, whatever the shape does in elasticity.

### Added

- `TensCubic`, `tens_cubic(C₁₁, C₁₂, C₄₄, frame)`, `arg_cubic`,
  `cubic_anisotropy` (the Zener-type departure from isotropy), `is_CUBIC`.
- `KM` and `KM_material`, `get_array` and a closed-form `getindex`, `inv`,
  `one`, `zero`, `literal_pow`, `transpose`, the symmetry predicates,
  `symmetry` (`:CUBIC`), `reference`, `show` and `pprint`, and the
  `change_tens` / `components` trio every structured type carries — the
  coefficients are stored with a canonical `get_basis` and the cube frame kept
  separately, so another basis needs the components *rotated*, not relabeled.
- Exact promotions `iso_to_cubic` and `cubic_to_ortho`, completing the lattice
  `TensISO ⊂ TensCubic ⊂ TensOrtho`, with the mixed arithmetic that keeps
  `TensISO ± TensCubic` and `TensISO ⊡ TensCubic` in the cubic class and
  `TensCubic ± TensOrtho` in the orthotropic one. `TensCubic` and `TensTI` are
  **incomparable** — their intersection is the isotropic class — so their sum
  falls through to the unstructured route on purpose.
- `proj_tens(Val(:CUBIC), A, frame)` at a fixed cube frame and
  `proj_tens(Val(:CUBIC), A)` optimizing the orientation, the second through
  `TensNDNLoptExt` exactly as the TI and orthotropic searches; `best_fit_cubic`;
  the value-level predicates `is_CUBIC(A, frame)` and `is_CUBIC(A)` alongside
  the type-level one; and the Kelvin-Mandel block helpers
  `cubic_params_from_KM` / `KM_from_cubic_params`.
- `best_sym_tens` now considers the class: the default cascade is
  `(:ISO, :CUBIC, :TI, :ORTHO)`, ordered by **number of constants** — 2, 3, 5,
  9 — and not by inclusion, which it cannot be, `:CUBIC` and `:TI` being
  incomparable. A tensor satisfying both is reported cubic, having the fewer
  constants. Its fixed-orientation variant takes one argument for two kinds of
  orientation, so the classes that argument cannot serve are now **dropped**
  rather than reaching `proj_tens` and raising a `MethodError` — which is what
  already happened whenever `:ORTHO` was reached with an axis.
- A closed-form `isotropify(::TensCubic) = α J + ((2β + 3γ)/5) K`, the weights
  being the dimensions of `Eg` and `T2g`. Exact, and it avoids expanding 81
  components — which on a symbolic element type is the difference between an
  answer and an expression swell.

### The one place cubic is *less* well served, and why

The transversely isotropic and orthotropic searches each start from an
eigenstructure candidate, exact whenever the tensor really has the symmetry
sought. Cubic symmetry admits none, and the reason is not numerical:
**every second-order contraction of a cubic tensor is isotropic.** Measured on
`tens_cubic(10, 4, 2, frame)`, in any frame, `C_iikl = 18 δ_kl` and
`C_ikil = 14 δ_kl`, so no eigenframe carries any information about where the
cube points — the cube axes are a genuinely fourth-order feature. Handing the
orthotropic candidate a cubic tensor returns an arbitrary frame, at a relative
residual of 0.099 against 3.5e-16 for the true one.

So the free-orientation search starts from the angular grid alone, which
contains the canonical frame; and a *rotated* cubic tensor handed over as a bare
array is not recognized on `best_sym_tens`'s cheap path — it needs
`optimize_angles = true`, or the frame. Both facts are stated in the theory page
and pinned by tests rather than left to be discovered.

### Documentation

- A theory page, `theory/cubic.md`, at the same depth as `theory/orthotropy.md`:
  where the three constants come from, why the algebra is closed, the frame
  subtlety, order two, the rotational average, and the class lattice.
- An API page, `api/cubic.md`; the projection family is listed with its
  siblings on `api/projection.md`.
- `manual/structured_tensors.md` extended throughout — storage, constructors,
  accessors, the closure table (with the `CUBIC ⊡ CUBIC → CUBIC` entry
  explained), the promotions, the frame rule and the "when to use which" table.
- `theory/orthotropy.md` now says why *it* loses closure where cubic keeps it,
  which is the same fact seen from the other side, and its lattice diagram
  includes the new class.

### Tests

161 new assertions in `test_tens_cubic.jl` and 27 more in
`test_nlopt_ext.jl`, in the shape of the existing ones: construction and traits,
the two Kelvin-Mandel forms and their congruence, automatic major symmetry on
several frames and coefficient sets, the componentwise algebra with `C ⊡ C⁻¹`
against the identity, closure of the product and its agreement with the dense
route, frames describing the same cube accepted and a general rotation refused,
every promotion, an orthogonal and idempotent projection with its residual
orthogonal to the class, the rotational average against the generic route and
its invariance under rotating the cube, `ForwardDiff` through the inverse, the
product, the projection and the average, and a symbolic element type.


## v0.4.1 — Aqua.jl, and the dispatch defects it found

TensND is now checked by [Aqua.jl](https://github.com/JuliaTesting/Aqua.jl) on
every run of the test suite. Aqua audits properties no functional test looks
at: method ambiguities, type parameters bound by nothing, undefined exports,
dead dependencies, missing `[compat]` bounds, and type piracy. The audit found
real defects, and this release fixes them. Nothing in the exported API changes
name or meaning.

### Bug fixes

- **Seventeen method ambiguities.** Each was a pair of signatures where neither
  is more specific than the other, so the call raised an ambiguity
  `MethodError` instead of running. They came from `AbstractTens` being an
  `AbstractMatrix` (`Basis(ℬ, :cov)`, `is_ORTHO(t, frame)`), from
  zero-dimensional arrays reaching the `Tens` constructors, and from the
  isotropic contraction pair. Every one of them now dispatches.

- **Contracting two isotropic tensors of different dimension** produced an
  ambiguity error the caller could do nothing with. It now throws a
  `DimensionMismatch` naming both dimensions.

- **Five signatures had a type parameter bound by nothing** — `NTuple{N, T}`
  also matches the empty tuple, which leaves `T` undetermined, and
  `Union{T, AbstractTens{order, dim}} where {T <: SymType}` leaves `T`
  undetermined for a tensor argument and `order`/`dim` undetermined for a
  scalar one. `GRAD`, `SYMGRAD`, `LAPLACE` and `HESS` are now two methods each
  instead of one union; `CoorSystemSym`, `coorsys_cartesian`, `TensISO` and
  `eltype_of` now require at least one element, which is what they always
  meant. Both argument types every one of these accepted before are still
  accepted.

### Dependencies

- **`TimerOutputs` moved from `[deps]` to `[extras]`.** It was used only by the
  test suite, never by `src/` or `ext/`, so installing TensND was pulling in a
  package it never loaded.

- **`[compat]` bounds added for `LinearAlgebra`, `Random` and `Test`.** Standard
  libraries need a bound like anything else.


## v0.4.0 — the symmetry-average layer moves in, and `tlimit`

Three groups of functions that had grown up inside
`MeanFieldHomogenization.jl` are pure tensor algebra with nothing
homogenization-specific about them, and they belong here: the exact
rotation-group averages, the Kelvin-Mandel helpers they are built on, and the
best-fit projections. Moving them removes an awkward seam — `MeanFieldHomogenization`
had to `import TensND: isotropify` to avoid two rival bindings of the same
name reaching its top level — and puts the *average* and the *projection* side
by side, where the difference between them can be stated once instead of being
re-explained at every call site.

### Breaking changes

Nothing in the public API was removed or changed in meaning. The bump is a
minor one because the exported surface grows substantially, and because under
1.0 Julia's resolver treats a minor bump as breaking: a downstream package
pinned to `TensND = "0.3"` must widen its bound to `"0.4"`.

One behavior *does* change, and it is the bug fix below: code that called
`tsimplify` / `tsubs` / `tdiff` on a `TensISO`, a `TensTI` or a `TensOrtho`
with symbolic entries used to get its input back unchanged and now gets the
operation actually applied.

### Bug fixes

- **`tsimplify`, `tfactor`, `tsubs`, `tdiff`, `ttrigsimp` and `texpand_trig`
  were silent no-ops on every structured tensor type.** `structured_tens_ops.jl`
  implements the whole family as `_rebuild(A, OP(get_data(A)))`, and `get_data`
  returns an `NTuple`. A `Tuple` is not an `AbstractArray`, so the elementwise
  methods never matched and the generic identity fallback `OP(x, args...) = x`
  caught the call: `tsimplify(::TensISO{4,3,Sym})` returned the tensor
  untouched and reported success. Only the generic `Tens`, whose data is an
  `Array`, ever simplified.

  ```julia
  t = TensISO{3}(sin(a)^2 + cos(a)^2, 2b)
  get_data(tsimplify(t))     # before: (sin(a)^2 + cos(a)^2, 2b)   after: (1, 2b)
  ```

  `Tuple` methods are now defined for the whole family.

- **Every symmetry predicate answered `false` on a `Symbolics.Num` tensor**, and
  `ismajorsymmetric` threw outright. `iszero(a - b)` is not an equality test on
  a `Num`: Symbolics folds `x - x` to zero only when `x` is an *atom*, so two
  components built from the same expression — `(3k − 2μ)/3` against
  `(3k − 2μ)/3` — left an unsimplified sum and `iszero` said `false`.
  `ismajorsymmetric` was worse still, testing `a - b == zero(Num)`, which builds
  a symbolic *equation* and made `!(…)` throw `TypeError: non-boolean (Num) used
  in boolean context`.

  The consequence was not local, and it is the exact Symbolics analog of the
  `ForwardDiff.Dual` breakage v0.3.6 cured: `_store_symmetric` kept the full 9×9
  form for a `Num` fourth-order tensor where a `Float64` one gets 6×6, so every
  consumer expecting the Kelvin-Mandel form of a minor-symmetric tensor was
  handed the wrong shape.

  The three predicates now go through `_num_equal`, which tries SymbolicUtils'
  *structural* equality first — exact, cheap, and decisive for the case that
  matters — and falls back to `iszero`. Neither calls `simplify`: this runs on
  every tensor construction.

- **`KM` of an isotropic tensor threw on symbolic entries**, and so did
  displaying one. `KM(::TensISO)` went through
  `tomandel(SymmetricTensor{order,dim}(A))`, and building a `SymmetricTensor`
  from a full component array makes `Tensors` validate the symmetry — a check
  that concluded "not symmetric" for the reason above and raised an
  `InexactError`. `show` goes through `KM`, so a Documenter `@example` block
  that merely *displayed* a symbolic isotropic tensor failed the whole
  documentation build.

  `KM(::TensISO)` is now closed form at both orders — `λ𝟏` is the vector whose
  first `dim` entries are `λ`, and `α𝕁 + β𝕂` is
  `β I_m + ((α−β)/dim) E` with `E` the leading `dim × dim` block of ones — so
  nothing is materialized at order `dim^4` and no symmetry has to be re-proved.
  Verified identical to the previous path on `Float64` at both orders and both
  dimensions, and still `ForwardDiff`-traversable.

- The new test suite's rotation oracle built its rotation matrix as
  `I(3) .+ sin(φ) .* K .+ …`. On Julia 1.14-DEV a broadcast against
  `I(3)::Diagonal{Bool}` **preserves the `Diagonal` structure and silently
  drops every off-diagonal entry**, so the "rotation" came back diagonal
  (`det = 0.596`) and the oracle disagreed with a correct answer by 0.6. The
  library itself was never affected — every intermediate of
  `transverse_isotropify` is bit-identical across 1.12, 1.13 and 1.14-DEV —
  but the trap is worth recording: use `Matrix(1.0I, n, n) + …`, not a
  broadcast against `I(n)`, whenever the result must be dense.

### Exact rotation-group averages (new here, moved from `MeanFieldHomogenization`)

`isotropify(t)` and `transverse_isotropify(t, n)` are the *exact* averages of a
minor-symmetric tensor over SO(3) and over the rotations about `n`. They assume
no major symmetry, which is what makes them the right operators on a
concentration or contribution tensor: the azimuthal average returns the full
eight-coefficient `TensTI{4,T,8}`, preserving `ℓ₃ ≠ ℓ₄` and the antisymmetric
couplings `ℓ₇`, `ℓ₈` that a symmetric TI parametrization drops silently. At
order 2 the antisymmetric in-plane part is likewise kept (`TensTI{2,T,3}`).

`isotropify` already existed here as a Frobenius projection on a raw array; the
new `AbstractTens` method coincides with it exactly on minor-symmetric input.

Two closed-form fast paths come with them, both new:

- `isotropify(::TensTI{4})` reads the two invariants off the Walpole
  coefficients — `T_iijj = ℓ₁ + 2ℓ₂ + √2(ℓ₃+ℓ₄)`, `T_ijij = ℓ₁ + ℓ₂ + 2ℓ₅ + 2ℓ₆`
  — instead of materializing 81 components. On a symbolic element type that is
  the difference between an expression one can read and one that fills a
  screen; on a numeric polycrystal self-consistent iteration it removes an
  array contraction per phase per iteration.
- `isotropify(::TensTI{2})` and `isotropify(::TensISO)`, same idea.

Also moved, and now public rather than internal:

| Name | Role |
| :--- | :--- |
| `mandel66_minor(arr)` / `array_from_mandel66(M)` | 6×6 Kelvin-Mandel ↔ 3×3×3×3, minor-symmetrizing on read, no major symmetry assumed |
| `ti8_params_from_KM(M)` / `KM_from_ti8_params(p)` | the eight coefficients of an axially-invariant tensor about `e₃` — the non-major-symmetric counterpart of `ti_params_from_KM`, which *projects* onto the five-coefficient span and would discard `ℓ₃ ≠ ℓ₄` |
| `ti_average_mandel66(M, n)` / `iso_average_mandel66(M)` | the same averages on a 6×6 block rather than on a tensor |

`ti8_params_from_KM` doubles as an exact **read-off** whenever the matrix is
already axially invariant, which is how a laminate recovers the symmetry class
of its localization tensors.

The in-plane reference of `_axis_frame` is now chosen structurally when the
axis is not comparable, so an azimuthal average about a symbolic axis no longer
runs into `argmin`.

### Best-fit projections (new here, moved from `MeanFieldHomogenization`)

`best_fit_iso(t)`, `best_fit_ti(t, axis)` and `best_fit_ortho(t, frame)` return
the projection alone, where `proj_tens` returns `(projection, distance,
relative distance)`. They sit next to `proj_tens` and the `*_params_from_KM`
conversions, and their docstrings state the one thing not to get wrong: a
projection is a least-squares fit and drops whatever does not fit, an average
is exact and lossless on the invariant subspace. Use the averages inside a
computation and the fits only to report parameters.

### `tlimit` — the limit passage, keeping the symmetry class

```julia
tlimit(x, s, v)          # limit as the symbol `s` tends to `v`
tlimit(x, s, v, "+")     # one-sided
```

The pass that was missing from the `tsimplify` / `tsubs` / `tdiff` family. Like
its siblings it is the identity on numeric types — a number has no free symbol
to send anywhere — and, applied to a structured tensor, it takes the limit of
the few canonical coefficients and rebuilds the same type rather than going
through `dim^order` components.

That is what makes a degenerate limit of a closed form practical: a vanishing
regularization, an incompressible phase (`k => oo`), a flat inclusion. There is
deliberately no `Symbolics.Num` method — Symbolics has no limit, and returning
the input unchanged would be a silent wrong answer, so a `Num` raises instead.

### `is_hard_numeric` (new here, moved from `MeanFieldHomogenization.Elliptic`)

Whether comparisons on a scalar type yield an honest `Bool`, so a value may
drive an `if`, an `&&` or a tolerance test. `T <: Real` is **not** that
predicate: `Symbolics.Num <: Real` yet answers no comparison, and
`ForwardDiff.Dual <: Real` and does. It is the companion of `ApproxType`, which
this package already owned — `ApproxType` says *use a tolerance rather than
exact equality*, `is_hard_numeric` says *a comparison is allowed at all* — so
the two now live in the same file.

## v0.3.6 — the round-off tolerance now covers `ForwardDiff.Dual`

### Bug fixes

- **Automatic differentiation was impossible through any structured tensor
  written about a non-canonical axis.** `KM` of a `Dual`-valued `TensISO` in a
  `RotatedBasis` returned a **9×9** matrix where the very same tensor in
  `Float64` returned a 6×6 one, so every downstream consumer that expects the
  Kelvin-Mandel form of a minor-symmetric tensor failed with a
  `DimensionMismatch` — and `inv` of the full form solves a 9×9 system whose
  three minor-antisymmetric directions are null.

  This is the case v0.3.2 left behind. That release made the storage decision
  relative to the tensor's own scale instead of exact, precisely because writing
  a structured tensor about a non-canonical axis leaves minor-antisymmetric
  residue of order `1e-16` — but it keyed the tolerant method on
  `AbstractFloat`, and its note justified the exact branch by "there is no
  round-off to absorb there". That is true of a symbolic or rational element
  type. It is **false of a `ForwardDiff.Dual`**, which subtypes `Real` without
  subtyping `AbstractFloat` and carries exactly the round-off of the float it is
  built on.

  `_store_symmetric` now keys on `ApproxType` — the union this package already
  defined for this very distinction (`array_utils.jl`), whose own comment
  describes the symptom — so a `Dual` is treated like the float underneath it.
  `Complex{<:AbstractFloat}`, also in that union, joins the tolerant side at the
  same time; its tolerance goes through the new internal `_approx_eps`, since
  `eps` is defined on a `Dual` type but not on a `Complex` one.

  Concretely, this is what makes `ForwardDiff` reach through a rotation:

  ```julia
  ℬʳ = RotatedBasis(0.3, 0.4, 0.1)
  f(x) = Matrix(KM(TensISO{3}(6.0, 2x), ℬʳ))[4, 4]
  ForwardDiff.derivative(f, 0.8)        # used to throw; now returns 2.0
  ```

  A tensor whose minor antisymmetry is genuine — above the threshold — is stored
  as before. Symbolic and rational element types are untouched: they keep the
  exact comparison, where they belong.

## v0.3.3 — the outer products no longer go through a contraction engine

### Performance

- **`otimes`, `otimesu`, `otimesl` and `sotimes` were 20–55× slower than the
  products they compute.** Each built an `EinCode` and called `einsum` — a
  contraction engine — for operations that contract nothing: their output
  indices are the union of the input indices, one multiplication per element
  and no summation anywhere. `otimesu` and `otimesl` merely *interleave* the
  two operands' indices; `sotimes` is the average of `otimes` and `otimesu`.

  The time was machinery — `EinCode` construction, code selection, dispatch —
  not arithmetic.

  All four are now a single broadcast. Both index lists are increasing, so
  neither operand needs its axes permuted: giving each one singleton axes where
  the other's indices sit places every element correctly. `sotimes` fuses its
  two terms into one broadcast, turning three allocations into one.

  | case | before | after |
  | :--- | ---: | ---: |
  | `otimes(3×3, 3×3)` | 3517 ns / 4144 B | **163 ns / 864 B** |
  | `otimes(3, 3)` | 3240 ns / 3200 B | **50.7 ns / 240 B** |
  | `otimesu(3×3, 3×3)` | 8337 ns / 7680 B | **158 ns / 864 B** |
  | `otimesl(3×3, 3×3)` | 8180 ns / 7632 B | **159 ns / 864 B** |
  | `sotimes(3×3, 3×3)` | 8810 ns / 10016 B | **307 ns / 992 B** |

  Verified **bit-for-bit against the einsum implementations they replace**, on
  nine shape combinations per function — including non-square, order-3 and
  mixed-order operands, and a first-order second operand — with `===` element
  equality, the `ForwardDiff.Dual` element type preserved, and the full test
  suite green. No behavior changes.

  Broadcasting also keeps these generic over `Dual` and symbolic element types,
  where BLAS could not have been used. `sotimes` deliberately keeps its
  division by 2 rather than a multiplication by `0.5`: the two are bit-identical
  in binary floating point but render differently for symbolic elements.

  Note for anyone reading an intermediate commit: a first draft of `otimes`
  used `vec(t1) .* transpose(vec(t2))`, which is the same layout and faster on
  plain arrays, but **raises on a first-order `Tensors` operand** — `transpose`
  of a `Tensors.Vec` is deliberately discontinued upstream. Singleton axes
  transpose nothing and have no such restriction; the slightly slower figure
  above is that correction.

- **`best_sym_tens` derived candidates it never read.** The transversely
  isotropic axis and the orthotropic frame were both computed on every call —
  each from its own fresh `Array(get_array(t))`, so the array was materialized
  three times — even when `proj` asked for neither. Both are now derived only
  when `proj` names the symmetry that reads them, and from the array already
  materialized.

  | case | before | after |
  | :--- | ---: | ---: |
  | `best_sym_tens(C; proj = (:ISO,))` | 11.3 µs / 14016 B | **7.1 µs / 7568 B** |
  | `best_sym_tens(C)` (all three) | 17.6 µs / 22640 B | **17.3 µs / 21168 B** |

  The full call gains only the duplicate materializations, since it genuinely
  needs both candidates; a restricted `proj` gains the eigen-decomposition it
  was never going to use.

### Tests

- New `test/test_tensor_products.jl` pins the four outer products against three
  independent references — the definition as explicit loops, the `einsum` form
  they replaced, and the algebraic identities they must satisfy — across
  shapes, element types (`Rational`, `Int`, `Dual`, symbolic) and, in
  particular, the `Tensors` types the callers actually pass.

  Because this is an N-dimensional package, the generic case is covered rather
  than assumed. **There is no order limit in the code** — `ntuple(…, Val(n))`
  and singleton axes are generic, and the products were checked by hand up to
  9 ⊗ 9 (order 18, 262144 elements). What the tests bound is their own run
  time, not the implementation: every order pair up to 5 ⊗ 3 at dim 3, a few
  lopsided splits up to 9 ⊗ 1 at dim 2, and — since it costs nothing and is a
  statement about index arithmetic alone — the property the broadcast rests on
  checked up to order 20 on each side: that both index lists are increasing, so
  neither operand's axes need reordering, and that together they cover the
  output positions exactly once. **Variance** is
  checked on a deliberately non-orthonormal basis, where co- and contravariant
  components differ: the variance tuple must be carried in index order, and
  `⊠` must interleave it exactly as it interleaves the indices. The invariant
  used is basis-independent — the canonical components of a product are the
  product of the canonical components.

  The contraction paths (`contract`, `dcontract`, `dotdot`, `qcontract`) still
  go through `einsum` and are deliberately unchanged; they are exercised at
  arbitrary orders too, so a future attempt to give them the same treatment
  cannot land unnoticed.

  Mutation-checked, three ways: swapping two index lists, reinstating the
  `transpose` draft, and hard-coding the output order to 4 (correct at 2 ⊗ 2,
  wrong above) each fail the suite. Also pins that restricting `proj` in
  `best_sym_tens` does not change the numbers reported for a given symmetry.

## v0.3.2 — minor symmetry is decided by the type, not by round-off

### Bug fixes

- **`inv` could throw `SingularException` on a well-posed problem.** Whether a
  fourth-order tensor was stored as a 36-component `SymmetricTensor` or an
  81-component `Tensor` was decided by `Tensors.issymmetric`, an exact
  comparison. Writing a structured tensor about a non-canonical axis leaves
  minor-antisymmetric residue of order `1e-16`, so a tensor whose components
  are of size 30 landed on the full form where the same tensor written about
  `e₃` landed on the symmetric one — and the full form inverts through a 9×9
  system whose three minor-antisymmetric directions are null.

  Two stiffnesses that were **equal to the last bit** therefore behaved
  differently: `inv(𝕀 + ℙ : δℂ)` returned a localization tensor for one and
  raised for the other. The symmetry test is now relative to the tensor's own
  scale (`16 eps` of its largest component), and the symmetric branch stores
  `Tensors.symmetric(t)` rather than a bare `convert`, so the residue is
  cleaned instead of carried. Non-float element types (symbolic, rational)
  keep the exact comparison: there is no round-off to absorb there.

  A tensor whose minor antisymmetry is genuine — above that threshold — is
  stored as before. Code that dispatched on the *storage* of a tensor
  antisymmetric at round-off level may now see `SymmetricTensor` where it saw
  `Tensor`; both remain `<: AbstractTens`, and the values agree.

### Internal

- `src/tens_walpole.jl` → **`src/tens_anisotropic.jl`** (and its test file with
  it). The name had outgrown its contents: the file holds `TensTI` *and*
  `TensOrtho`, and only the former is expressed in a Walpole basis. It is now
  the counterpart of `tens_isotropic.jl` — the structured anisotropic types.
  No code moved; nothing exported changed.

## v0.3.1 — `print_tensor` renamed to `pprint`

### Deprecations

Nothing breaks on upgrade: `print_tensor` and `intrinsic` are still exported and
still forward, so this is a patch release, not a minor one.

- `print_tensor(t)` → **`pprint(t)`** (v0.3.0's own rename of `intrinsic`, so a
  short-lived name). Two reasons. Its **fallback method accepts anything**, and
  a scalar field is the common case — `LAPLACE(f(r)) |> print_tensor` printed a
  scalar under a name promising a tensor. And `pprint` is the name already used
  across MPCM for a generic pretty-printer: `ChemistryLab.pprint` has methods on
  `Formula`, `Species`, `Reaction` and on a plain `AbstractMatrix`, so it is not
  a domain-specific name.

  Note that `pprint` is therefore exported by two MPCM packages with no
  dependency between them: in a session doing `using MeanFieldHomogenization, ChemistryLab`
  the unqualified `pprint` is ambiguous and must be written `TensND.pprint` or
  `ChemistryLab.pprint`.

### Bug fixes

- The docstring example printed its terms in the wrong order: spherical
  coordinates are ordered `(θ, ϕ, r)`, so `𝐞ʳ⊗𝐞ʳ + 2 𝐞ᶿ⊗𝐞ᶿ` displays as
  `(2)𝐞ᶿ⊗𝐞ᶿ + 𝐞ʳ⊗𝐞ʳ`. The block is ```` ```julia ````, hence not executed by
  Documenter, which is why nothing caught it.

### Additions

- `test/test_tens.jl` gains a `pprint` testset: the expanded layout, the
  omission of zero components, the `0` of a vanishing tensor, the `vec`/`coords`
  keywords, the variance deciding sub- or superscript, and both deprecated
  aliases resolving.

### Internal

- The formatting half of `pprint` is split into `_pprint_string`, so the layout
  is testable against a string instead of requiring `stdout` capture.

## v0.3.0 — non-orthogonal charts fixed, documentation overhaul, two renames

Minor bump rather than patch: two public names change (both keep deprecated
aliases) and `@set_coorsys` no longer defines methods, which is observable.

### Breaking changes

- `Riemann(SM)` → **`connection(SM)`**. It returns the connection coefficients
  (Christoffel symbols) of the induced metric — never a Riemann curvature
  tensor.
- `intrinsic(t)` → **`print_tensor(t)`**. What it prints is explicitly *basis
  dependent*, which is the opposite of intrinsic.

  Both old names still work and forward, with a deprecation warning.

- **`@set_coorsys` no longer `@eval`s methods into the module**; it stores the
  default chart, alongside the new `set_coorsys!` / `default_coorsys` /
  `unset_coorsys!`. The single-argument operator methods are defined once,
  unconditionally. The observable consequence: `∂(t, x)` now always means the
  plain derivative with respect to the symbol `x`, and the covariant derivative
  is spelled `∂(t, x, CS)`.

  This was also a bug fix. The `@eval`ed `∂(t, x)` method was more specific than
  the plain-derivative fallback, and since `CoorSystemSym` and `SubManifoldSym`
  both differentiate a position vector *while being built*, that method captured
  the call, failed to find the coordinate among *its own*, returned `zero(t)`,
  and left the frame matrix singular — `NonInvertibleMatrixError` on every chart
  constructed after a `@set_coorsys`.

- `arraytype` is no longer exported. It was exported but never defined anywhere,
  so `using TensND; arraytype` has always been an `UndefVarError`; removing the
  export cannot break working code.

### Bug fixes

- **Non-orthogonal coordinate systems were silently wrong.**
  `_build_basis_vectors` exchanged the `:cov` and `:cont` variances, so
  `natvec(CS, i, :cov)` returned the *dual* vector `𝐚ⁱ` instead of `∂OM/∂qⁱ`,
  and `unitvec` likewise. On an orthogonal chart the two coincide, which is why
  all five predefined systems and the whole test suite hid it; on `x = u+v²,
  y = v` the Laplacian of a harmonic function came out nonzero. Charts really
  are arbitrary now. Pinned by the `non-orthogonal charts` testset.

- **Automatic differentiation through `proj_tens` was impossible.**
  `ForwardDiff.Dual <: Real` but not `<: AbstractFloat`, so the tolerant
  symmetry predicates never applied to it; a few ulp of round-off made a
  `Dual`-valued tensor look non-minor-symmetric, `_KM_of_array` built a `9×9`
  matrix instead of a `6×6` one, and every call died with a
  `DimensionMismatch`. Predicates now dispatch on `ApproxType`, which includes
  `Dual`.

- **`proj_tens(:ORTHO, A, frame)` returned `NaN` derivatives.** The material
  frame was converted to the *field's* element type, so a `Float64` frame became
  a `Dual` one with zero partials and `angles` evaluated its inverse
  trigonometry at the gimbal-lock point of the canonical frame. The frame keeps
  its own type.

- **`CoorSystemNum` could not be differentiated with respect to a field
  parameter.** The internal buffers took their element type from the Lamé
  coefficients alone; they now promote with the field value.

- **`show(::MIME"text/latex", ::AbstractTens{4})` threw for numeric tensors**
  in any front-end requesting `text/latex` (Documenter, Jupyter). Restricted to
  symbolic element types, which is what it was written for.

- **`DIV(𝟏, CS)` was a `MethodError`**: `tens_Id2(Val(3), Val(Sym))` carries the
  abstract `Sym` while a chart carries `Sym{PyCall.PyObject}`, and the operator
  signatures forced the two to be identical. The field's element type and the
  chart's are now independent.

- `SubManifoldSym` carried a verbatim copy of the `CoorSystemSym` docstring, and
  the `Tens` and `coorsys_cartesian` examples referenced undefined names.

### Additions

- `set_coorsys!`, `default_coorsys`, `unset_coorsys!`, `nderiv`.
- Documentation rebuilt on the MeanFieldHomogenization model: 14 Theory pages, 11 Manual
  pages, 16 Literate tutorials (each also a notebook and a standalone script),
  3 Developer pages and 12 curated API pages, with `checkdocs = :exports` as a
  guard. Bibliography expanded from 4 to 14 entries, every one verified against
  Crossref — the previous `hoenig1979` DOI did not resolve. Surface indices
  (`1 … dim-1`) are written `α, β, γ` throughout, ambient indices `i, j, k`.
- Three chapters with no counterpart in the Echoes manual: bases and variance,
  curvilinear differential calculus, submanifolds. A fourth, the
  eight-dimensional axially invariant space behind `TensTI{4,T,8}`, appears in
  no reference we know of.
- `test/test_conventions.jl`: pins every convention the documentation asserts —
  the Walpole identities (the widely repeated `𝕀 = Σᵢ𝕎ᵢ` and `𝕁 = 𝕎₁+𝕎₂` are
  **false**), the Kelvin–Mandel congruence on a *rotated* frame, the operator
  index placement, `GRAD(𝐧) = −𝐛`, and the classical operator identities on four
  charts including a deliberately skew one.
- `test/test_special_tens.jl` filled out: Levi-Civita, the `𝐞ᵖ/𝐞ᶜ/𝐞ˢ` frames,
  every `init_*`, `rot2`/`rot3`/`rot6`.

### Internal

- The symbolic `∂` and the five differential operators are defined **once**,
  over `AbstractCoorSystem`, parametrized by the new `nderiv` trait (`dim` for a
  chart, `dim-1` for a submanifold). `submanifold.jl` used to duplicate all six
  definitions verbatim.
- `CoorSystemSym` and `SubManifoldSym` now share one internal `ChartCore` block
  instead of declaring the same fourteen fields twice.

## v0.2.6 — TensOrtho closed forms, basis-comparison fix, generic-conversion fix

### Added

- **Closed-form `dcontract(::TensOrtho, ::TensOrtho)`** (and
  `TensISO{4,3} ⊡ TensOrtho`, promoted onto the material frame). Double
  contraction *is* the matrix product in Kelvin-Mandel, and in a shared material
  frame both operands are block-diagonal — `[3×3 sym] ⊕ diag(2C₄₄,2C₅₅,2C₆₆)` —
  so the product is one 3×3 product plus three scalar products instead of two
  dense 81-component expansions. Different material frames still fall back to
  the generic route, bit for bit, since the product is then generally fully
  anisotropic.

  **The result is deliberately not a `TensOrtho`.** The product of two symmetric
  3×3 Kelvin-Mandel blocks is not symmetric unless they commute, so `A ⊡ B` is
  orthotropic *without major symmetry*: 12 independent constants where
  `TensOrtho` stores 9. This is the same widening that already makes
  `dcontract(::TensTI{4}, ::TensTI{4})` return N=6 rather than N=5. Rather than
  introduce a 12-parameter container, the method returns the very
  `TensCanonical` the generic route produced, agreeing with it to 6.2e-16.

- **`_km_congruence`**, the 6×6 Kelvin-Mandel congruence of a material frame,
  built straight from the frame vectors (no angle recovery). It is what relates
  the two Kelvin-Mandel views of a `TensOrtho`:

      KM(t) == Q * KM_material(t) * transpose(Q)

  `Q` is the Kelvin-Mandel representation of `R ⊠ˢ R`, i.e. `KM(rot6(θ,ϕ,ψ))`,
  and it is **orthogonal** — that is precisely what Kelvin-Mandel buys over
  Voigt, where the analogous matrix is not. The identity is pinned in
  `test/test_tens_walpole.jl` on rotated frames, because in the canonical frame
  `Q == I` and every convention error hides.

  `KM_material` now returns an `SMatrix`.

### Performance

- **`getindex(::TensOrtho, i,j,k,l)` was `get_array(t)[i,j,k,l]`** — an
  `Array{T,4}` allocation plus an 81-iteration loop (~40 multiplications each)
  **per scalar access**. Since `TensOrtho <: AbstractArray`, every generic
  algorithm (`Array(t)`, `norm`, broadcasting, `show`, `tomandel`, …) walks the
  tensor element by element, so an O(81) traversal cost O(81²) and 81
  allocations. `TensOrtho` was the last structured type still on the dense
  path; `TensISO` and `TensTI` already had closed forms.

  The per-entry expression is now factored into `_ortho_entry`, shared by
  `get_array` (loop) and `getindex` (single entry), so there is one source of
  truth for the formula. Measured, values bitwise identical:

  | | before | after |
  |---|---|---|
  | `getindex` | 2792 ns / 2304 B | **5 ns / 96 B** |
  | `Array(t)` (81 accesses) | 48 810 ns / 60 448 B | **2240 ns / 832 B** |
  | `get_array` | 575 ns | **311 ns** |

- **`tensor_or_array` built a non-concrete type.** `dim = size(tab, 1)` is a
  *runtime* value, so `Tensor{order, dim}(tab)` was constructed dynamically:
  3147 ns and 3120 bytes for an 81-element array, against 311 ns to produce
  that array in the first place. Every structured tensor reaches the generic
  route through this function (`change_tens` → `same_basis` → every binary
  operation), so the cost was paid twice per `⊡` between structured operands.
  The runtime `dim` is now funnelled through `Val` so each branch constructs a
  concrete type (2 and 3 specialized; anything else keeps the old path).

  `tensor_or_array` 3147 → **393 ns**; `TensOrtho ⊡ TensOrtho`
  10 240 → **4541 ns** (−56 %), 8976 → 4816 B.

- **Comparing two bases cost more than the tensor algebra it guarded.**
  `AbstractBasis <: AbstractMatrix`, and its `getindex` reached the stored
  matrix through `vecbasis(ℬ, :cov)` — the `Symbol` overload, which builds
  `Val(var)` from a *runtime* value, so reading one entry went through a
  dynamic dispatch (67 ns). The `AbstractArray` fallback for `==` then did
  `2·dim²` of them: **1117 ns to compare two 3×3 bases**, which dominated every
  `_check_same_reference` and therefore every binary operation on `TensOrtho`.

  `getindex` now names `Val(:cov)` literally, and `==` compares the primal
  bases in one shot. Semantics are unchanged — still an elementwise comparison,
  so a `RotatedBasis` holding the identity still equals a `CanonicalBasis`.

  Basis `==` 1117 → **162 ns**. Combined with the closed form above,
  `TensOrtho ⊡ TensOrtho` 4541 → **164 ns / 304 B**, i.e. **−98.8 %** against
  the 13 860 ns / 9136 B this contraction cost before v0.2.6.

- **`inv_KM` inferred as `Any`.** The shape-to-type mapping went through
  `select_type_KM[size(v)]`; indexing a `Dict{…, UnionAll}` yields a type as a
  runtime *value*, so `frommandel` was reached by dynamic dispatch. Each shape
  now names its tensor type literally at its own call site, so every branch is
  concrete. (Returning the type from a helper would not work — the union would
  then be over `UnionAll` values, which carries no type information.)
  `select_type_KM` is kept as the documented table.

  `inv_KM` on a 6×6: 228 → **37.5 ns**; inferred return type `Any` →
  `TensCanonical{4,dim,Float64}`. Round-trips for all eight shapes (orders 2
  and 4, symmetric and not, dims 2 and 3) are covered by tests.

### Fixed

- **`proj_tens(:TI, A)` and `proj_tens(:ORTHO, A)` were nondeterministic, and
  intermittently wrong.** The NLopt extension opened with `GD_MLSL`, a
  *stochastic* global optimizer whose generator NLopt seeds from the clock. Two
  calls on the same array returned different angles, and roughly 1 call in 200
  returned a spurious local minimum: on a tensor that is exactly orthotropic
  about the frame `Basis(0.3, 0.7, 0.2)`, `drel ≈ 0.4389` instead of `≈ 1e-13`.
  This surfaced as a CI failure on a single matrix entry, but had nothing to do
  with the platform or the Julia version — it would eventually hit any of them.

  `GD_MLSL` is replaced by a deterministic multi-start. The starting points are
  the eigenstructure candidate (`_candidate_TI_axis` / `_candidate_ORTHO_frame`,
  which are *exact* whenever the tensor genuinely has the symmetry being
  projected onto — the failing case above is one, and they return it to 1.5e-15
  with no optimization at all) followed by a fixed angular grid containing the
  canonical axes and the canonical frame. Each start is refined with
  `LD_TNEWTON`, and the objective is evaluated at every start *and* every refined
  start, so the answer is never worse than the best start.

  A challenger has to beat the incumbent by more than the objective's own
  evaluation noise (`1e-14`) to displace it, and the exact candidate is scanned
  first. Without that floor the fix would have been half a fix: `j = 1 − ‖B‖²/‖C‖²`
  is a difference of O(1) quantities, so near an exact symmetry it lands anywhere
  in ±1e-16 and a refined point could displace the exact candidate by "improving"
  purely in rounding. Visible on a symmetric 3×3, whose eigenframe *is* its
  orthotropic projection: the candidate gives `drel = 4e-16`, the noise-level
  winner `drel ≈ 1e-8` — the angular resolution of the refinement.

  Two properties now hold that did not before, and both are pinned in
  `test/test_nlopt_ext.jl`:

  - repeated calls on the same array return bit-identical results;
  - the optimized projection is never worse than the fixed-axis / fixed-frame
    projection along any grid point — a guarantee by construction, not a
    property of the optimizer's luck.

  Measured against the old strategy over 150 random anisotropic tensors, the
  multi-start never returned a worse objective (0/150) and ran 3-8× faster
  (ORTHO 6.5 → 2.3 ms, TI 8.3 → 1.0 ms), the global pass having been the bulk of
  the cost.

- **Corrupted `rot6` docstring** — stray text (`cde Liv Lehn ϕ`) had replaced
  `cϕ` in one entry of the displayed matrix.

- **`TensTI` could not be built with `Dual` coefficients and a real axis.** The
  inner constructor `TensTI{order,T,N}(::NTuple{N,T}, ::NTuple{3,T})` demanded a
  single element type for both the Walpole coefficients and the symmetry axis.
  But the axis is *geometry* — routinely a literal `(0.0, 0.0, 1.0)` — while the
  coefficients get promoted, most importantly to `ForwardDiff.Dual` whenever a
  homogenization scheme is differentiated with respect to a modulus. Every such
  call failed with

  ```
  MethodError: no method matching TensTI{4, Dual{…}, 5}(::NTuple{5, Dual{…}}, ::Tuple{Float64, Float64, Float64})
  ```

  which made `ForwardDiff` unusable through any scheme carrying a `TensTI` phase
  property. Fixed by an outer constructor that converts both tuples to `T`.


## v0.2.4 — TensOrtho: concrete frame field, closed-form inverse

### Fixed

- **Regression from v0.2.3**: decoupling the material frame's element type from
  the data element type was done by erasing the field to the abstract
  `frame::OrthonormalBasis{3}` (a `Union{CanonicalBasis{3,T},RotatedBasis{3,T}}
  where T`), which made the field non-concrete. Every access boxed and
  dispatched dynamically: `get_array(::TensOrtho)` and a single
  `getindex(::TensOrtho, i,j,k,l)` each allocated **283 264 bytes** (≈440× the
  81-`Float64` array actually needed), even behind a function barrier. Fixed by
  making the frame a genuine type parameter — `TensOrtho{T, B<:OrthonormalBasis{3}}`
  — which keeps `B` independent of `T` (preserving the v0.2.3 ForwardDiff fix)
  while restoring concreteness: `get_array`/`getindex` now allocate ~736 bytes
  (~385× reduction), matching the necessary 81-`Float64` array.

### Changed

- `inv(::TensOrtho)` now uses a closed-form inverse of the documented block
  structure — the upper 3×3 symmetric block via scalar adjugate/determinant,
  and each shear term as `Cₘₘ' = 1/(4Cₘₘ)` — instead of a dense 6×6
  `Matrix`-allocating LU factorization. Verified against the previous dense
  inverse to machine precision (`< 1e-10` on the Kelvin-Mandel matrix), and
  still `ForwardDiff`-compatible (verified against finite differences).

## v0.2.3 — TensOrtho ForwardDiff compatibility

### Fixed

- `TensOrtho` is now `ForwardDiff`-compatible: the material frame's element
  type is decoupled from the data element type (`frame::OrthonormalBasis{3}`
  instead of `{3, T}`), so differentiating w.r.t. the nine elastic constants
  (data `T = ForwardDiff.Dual`) no longer requires — and no longer fails to
  build — a Dual-typed geometric frame.

## v0.2.2 — Full axially-invariant TI algebra (additive)

### Added

- `TensTI{4, T, 8}` — the FULL 8-dimensional space of minor-symmetric
  4th-order tensors invariant under rotations about an axis (the commutant of
  the SO(2) action on Kelvin-Mandel space): the six Walpole coefficients plus
  two antisymmetric azimuthal generators `W₇` (m=1) and `W₈` (m=2). Closed
  under double contraction and inversion via a 2×2 block product and two
  complex products; `get_ℓ8`, `tens_W7`, `tens_W8` accessors; lifts from
  `N=5`/`N=6`. This is what an EXACT azimuthal average of a (generally
  non-major-symmetric) concentration tensor lives in — `ℓ₃ ≠ ℓ₄` and the
  antisymmetric couplings are no longer forced to zero.
- `TensTI{2, T, 3}` — 2nd-order axially-invariant tensor `a·nT + b·nₙ + c·w`
  (`w` the in-plane rotation generator), preserving the antisymmetric in-plane
  part; closed `dot`/`inv` (complex-number algebra in the plane ⊕ scalar on
  the axis).

### Changed

- Binary `±` and `dcontract`/`dot` between two structured TI tensors with
  DIFFERENT axes now fall back to a generic `Tens` result instead of throwing
  an axis-mismatch assertion. This enables accumulation of differently-axed TI
  contributions (e.g. multi-orientation self-consistent estimates). Same-axis
  behavior is unchanged.

## v0.2.1 — Maintenance

- `[compat]` upper bound for `TimerOutputs` raised to `"0.5, 1"`.
- CI badge restored; Runic badge; DOI badge switched to shields.io with the
  concept DOI (was pointing to a stale per-version DOI).
- Installation instructions updated for registration in Julia's General
  registry (no registry to add beforehand).
- Confirmed each GitHub Release keeps archiving automatically to Zenodo's
  existing concept DOI `10.5281/zenodo.17985768` via the native
  GitHub↔Zenodo integration (no workflow or token needed).

## v0.2.0 — API unification & TI type fusion (breaking)

### Breaking changes

#### Type fusion: `TensWalpole` removed, merged into `TensTI{4, T, N}`

The historical `TensWalpole{T, N}` has been absorbed into the parametric
`TensTI{order, T, N}` family.  One single type now covers all TI tensors:

| Was                           | Now                          |
|-------------------------------|------------------------------|
| `TensTI{2, T, 2}`             | unchanged                    |
| `TensWalpole{T, 5}`           | `TensTI{4, T, 5}`            |
| `TensWalpole{T, 6}`           | `TensTI{4, T, 6}`            |
| `TensWalpole(ℓ₁,…,ℓ₅,  n)`    | `tens_TI(…)` or `TensTI{4}(ℓ₁,…,ℓ₅, n)` |
| `TensWalpole(ℓ₁,…,ℓ₆, n)`     | `TensTI{4}(ℓ₁,…,ℓ₆, n)`      |

All methods previously dispatched on `::TensWalpole` now dispatch on
`::TensTI{4}` (or `::TensTI{4, <:Any, N}` when the N matters).

#### Naming policy: hybrid `snake_case + UPPERCASE` acronyms

| Was            | Now             |
|----------------|------------------|
| `isISO`        | `is_ISO`        |
| `isTI`         | `is_TI`         |
| `isOrtho`      | `is_ORTHO`      |
| `getaxis`      | `axis`          |
| `getframe`     | `frame`         |
| `getdata`      | `get_data`      |
| `getarray`     | `get_array`     |
| `getbasis`     | `get_basis`     |
| `getvar`       | `get_var`       |
| `getdim`       | `get_dim`       |
| `getorder`     | `get_order`     |
| `tensId2`      | `tens_Id2`      |
| `tensId4`      | `tens_Id4`      |
| `tensJ4`       | `tens_J4`       |
| `tensK4`       | `tens_K4`       |
| `tensTI`       | `tens_TI`       |
| `argTI`        | `arg_TI`        |
| `tensTI_eng`   | `tens_TI_eng`   |
| `argTI_eng`    | `arg_TI_eng`    |
| `tensTI_Hoenig`| `tens_TI_Hoenig`|
| `argTI_Hoenig` | `arg_TI_Hoenig` |
| `tensW1`…`tensW6` | `tens_W1`…`tens_W6` |
| `tensbasis`    | `tens_basis`    |
| `invKM`        | `inv_KM`        |

Type names (`TensISO`, `TensTI`, `TensOrtho`, `Tens`, etc.) follow Julia's
standard `PascalCase` convention and are unchanged.

#### `Walpole(n; sym = true)` split into two functions

To make the return arity predictable from the name, `Walpole(n)` has been
split into:

- `walpole_basis(n)` → `(W₁, W₂, W₃, W₄, W₅, W₆)` (6-tuple, general)
- `walpole_basis_sym(n)` → `(W₁ˢ, W₂ˢ, W₃ˢ, W₄ˢ, W₅ˢ)` (5-tuple, major-sym)

The old `Walpole(n; sym::Bool = false)` is kept as a dispatching alias for
backward compatibility.

#### `ISO()` → `iso_projectors()`

`iso_projectors(Val(dim), Val(T))` returns the `(𝕀, 𝕁, 𝕂)` triple.
`ISO(args...)` is kept as a legacy alias.

### Additions

- **`symmetry(t) :: Symbol`** — single-call query of the material symmetry
  class imposed by the container type (`:ISO`, `:TI`, `:ORTHO`, `:ANISO`).
- **`reference(t)`** — unified accessor that returns `axis(t)` for TI-family,
  `frame(t)` for Ortho, or `nothing` for ISO / unstructured tensors.
- Value-level predicates `is_ISO(A::AbstractArray; ε)`, `is_TI(A, n; ε)`,
  `is_ORTHO(A, frame; ε)` with optional `optimize_angles` kwarg for
  `is_TI` / `is_ORTHO` without reference argument.
- `best_sym_tens(t; …, optimize_angles = false)` — no longer requires NLopt
  by default; the cheap path derives axis/frame candidates from the
  Kelvin-Mandel eigenstructure of the trace tensor.
- Cross-type dispatch extensions (`TensISO ⊡ TensTI{2}`, `TensTI{4} ⊡ TensTI{2}`,
  `dot(TensTI{2}, TensTI{2})`, `TensISO + TensTI{2}`, `TensWalpole{N=5} ±
  TensOrtho` with aligned axis, etc.).

### Migration guide

1. Run `sed -i -E 's/\b(isISO|getaxis|getframe|tensId2|tensId4|tensJ4|tensK4|tensTI|argTI|tensbasis|invKM)\b/.../'`
   on user code with the table above.
2. Replace any explicit `TensWalpole{T, N}` type annotations with
   `TensTI{4, T, N}`; bare `TensWalpole` usages with `TensTI{4}`.
3. `Walpole(n)` → `walpole_basis(n)`; `Walpole(n; sym = true)` →
   `walpole_basis_sym(n)` (or keep the alias — the old signature still works).
4. `ISO(...)` still works; prefer `iso_projectors(...)` in new code.
