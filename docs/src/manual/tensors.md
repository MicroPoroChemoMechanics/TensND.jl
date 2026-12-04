# [Tensors](@id man-tensors)

!!! tip "See also"
    **Theory**: [Bases and variance](@ref th-bases-variance) · [Notation and conventions](@ref th-notation) · [Tensor algebra](@ref th-tensor-algebra) · [Kelvin–Mandel representation](@ref th-kelvin-mandel) · [Rotations and Euler angles](@ref th-rotations)

    **Manual**: [Bases](@ref man-bases) · [Random tensors](@ref man-random-tensors)

    **Tutorials**: [Bases, variance and the metric](@ref tut-bases-variance) · [Tensor products, contractions and their identities](@ref tut-tensor-algebra) · [Performance of the structured types](@ref tut-performance) · [A two-point Green tensor between offset frames](@ref tut-cluster)

Building tensors, moving their components between bases and variances, and
reading them back. The underlying notions are on
[Bases and variance](@ref th-bases-variance) and
[Tensor algebra](@ref th-tensor-algebra).

## Construction

A tensor is an array, a basis and a variance tuple. Supplying fewer arguments
fills in the defaults — the canonical basis and fully contravariant variance.

```@example tens
using TensND, SymPyPythonCall, Tensors

V = Tens(Tensor{1, 3}(i -> symbols("v$i", real = true)))
T = Tens(Tensor{2, 3}((i, j) -> symbols("t$i$j", real = true)))
typeof(V), typeof(T)
```

The type follows the **basis**: a tensor on a canonical basis is a
`TensCanonical`, on a rotated one a `TensRotated`, on an orthogonal one a
`TensOrthogonal`, and only the general case is a `Tens`. Only the last two carry
a variance tuple, because on an orthonormal basis the distinction collapses.

```@example tens
ℬ = Basis(Sym[1 0 0; 0 1 0; 0 1 1])
typeof(Tens(components(T), ℬ, (:cov, :cov)))
```

Data may come from a plain `Array`, or from a `Tensors.jl` container
(`Tensor`, `SymmetricTensor`, `Vec`), in which case the symmetry is preserved.

`Tens(a, ℬ)` reads the dimension on the size of `a`, at run time.
[`static_tens`](@ref)`(a, ℬ)` builds the same tensor with the dimension read on
the type of the basis, so that the result is inferred, and
[`symmetric_tens`](@ref)`(a, ℬ)` stores the mean of `a` over its index
symmetries (the transpose at order 2, the two minor symmetries at order 4), for
an array symmetric by construction:

```@example tens
ℬ₂ = Basis(π / 6)
a₂ = [1.0 2.0; 0.0 3.0]
static_tens(a₂, ℬ₂) == Tens(a₂, ℬ₂), components(symmetric_tens(a₂, ℬ₂))
```

## In two dimensions

A tensor has the dimension of its array of components: a vector of two
components, a ``2\times2`` matrix or a ``2\times2\times2\times2`` array is a
tensor of the plane, of order 1, 2 or 4, and every operation of this page
applies to it.

```@example tens
ε₂ = Tens([1.0 0.2; 0.2 -0.5])
ndims(ε₂), dimension(ε₂), tr(ε₂)
```

Its Kelvin–Mandel vector has the three components ``(11, 22, \sqrt2\,12)``, and
the matrix of a tensor of order 4 of the plane is ``3\times3``
([Kelvin–Mandel](@ref man-tensors-km) below):

```@example tens
mandel(ε₂)
```

Beyond dimension 3 the components are held in a plain array, and the same
operations apply. See [Two dimensions, and any dimension](@ref man-dimensions)
for the whole of what is built in the plane and beyond.

## Components

| Call | Returns |
| :--- | :--- |
| [`components`](@ref)`(t, ℬ, var)` | components on `ℬ` with variance `var` |
| [`components`](@ref)`(t, var)` | components on the tensor's own basis |
| [`components`](@ref)`(t, ℬ)` | keeps the tensor's variance |
| [`canonical_components`](@ref)`(t)` | components in the canonical basis |
| [`components`](@ref)`(t)` | the **stored** array, as is |

```@example tens
components(V, ℬ, (:cont,))
```

```@example tens
components(V, ℬ, (:cov,))
```

!!! warning "`components` is not `components`"
    [`components`](@ref) returns the array **as stored**, in the tensor's own
    basis and variance. Two tensors that are mathematically equal can have
    completely different component arrays. Comparing raw arrays is therefore
    meaningless unless both tensors are known to share a basis *and* a variance —
    bring them to a common one with [`components`](@ref) or
    [`express`](@ref) first. This is a real source of bugs; a worked
    example is on [Submanifolds](@ref th-submanifolds).

    Indexing, `t[i, j, …]`, reads the same stored array. The structured types
    (`TensISO`, `TensTI`, `TensOrtho`, `TensCubic`) store their coefficients and
    answer in the canonical basis, while a plain `Tens` answers in its own: code
    tried only on structured or canonical tensors looks right, and is wrong for a
    tensor written in a rotated basis. Test such code with tensors written in
    bases drawn at random, each operand in its own.

    `==` and `≈` compare tensors, not arrays: in the basis the two share, with no
    change at all when they are written in the same basis with the same
    variances, and otherwise in the common basis `same_basis_same_var` chooses.

## Changing basis

[`express`](@ref) returns a *tensor* re-expressed on another basis, where
[`components`](@ref) returns a bare array:

```@example tens
𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ = init_spherical()[2]
ℬˢ = init_spherical()[3]
a = Tens(Vec{3}((i,) -> symbols("a$i", real = true)))
A = Tens(rotation_matrix(symbols("θ", real = true), symbols("ϕ", real = true)) * components(a))
simplify(express(A, ℬˢ))
```

[`canonical`](@ref) is the shorthand for the canonical basis.

## Accessors

| Function | Returns |
| :--- | :--- |
| `ndims` (of Base) | the order |
| [`dimension`](@ref) | the dimension |
| [`basis`](@ref) | the basis |
| [`variance`](@ref) | the variance tuple |
| [`coefficients`](@ref) | the stored data (coefficients, for structured types) |
| [`components`](@ref) | the full component array |

## Products

The full table, with index formulas, is on
[Tensor algebra](@ref th-tensor-algebra). In practice:

```@example tens2
using TensND, SymPyPythonCall, Tensors, LinearAlgebra

𝟏 = tens_Id2(Val(3), Val(Sym))
𝕀, 𝕁, 𝕂 = iso_projectors(Val(3), Val(Sym))
𝕀 == 𝟏 ⊠ˢ 𝟏, 𝕁 == (𝟏 ⊗ 𝟏) / 3
```

```@example tens2
a = Tens(Vec{3}((i,) -> symbols("a$i", real = true)))
b = Tens(Vec{3}((i,) -> symbols("b$i", real = true)))
components(a ⊗ˢ b)
```

| Julia | Function | Contracted indices |
| :--- | :--- | :--- |
| `⊗` | `otimes` | none |
| `⊗ˢ` | `sotimes` | none, symmetrized |
| `⊠` | `otimesu` | none |
| `⊠ˢ` | `otimesul` | none, symmetrized |
| `⋅` | `dot` | 1 |
| `⊡` | `dcontract` | 2 |
| `⊙` | `qcontract` | 4 |

The cross product of two vectors of space, `u × v` or `u ∧ v`, is a vector in
the basis of its operands, computed with the volume form of that basis
([Cross product and orientation](@ref th-cross-product)), so that it holds in a
basis that is neither orthonormal nor direct:

```@example tens2
ℬ = Basis(Sym[1 1 0; 0 1 1; 0 0 1])          # columns: the vectors of the basis
c = express(a, ℬ) × express(b, ℬ)
basis(c) == ℬ, simplify.(canonical_components(c) - cross(components(a), components(b)))
```

In dimension ``d`` the cross product takes ``d-1`` vectors, `cross(u₁, …, u_{d-1})`,
the vector ``\underline{c}`` such that
``[\underline{u}_1,\ldots,\underline{u}_{d-1},\underline{x}]=\underline{c}\cdot\underline{x}``
for every ``\underline{x}``, where [`mixed_product`](@ref) is the bracket; in the
plane, `cross(u)` is ``\underline{u}`` turned by ``\pi/2``. Its squared norm is the
[`gram_determinant`](@ref) of its factors:

```@example tens2
e = ntuple(i -> Tens(Sym[j == i ? 1 : 0 for j in 1:4]), 4)
x = Tens([symbols("x$i", real = true) for i in 1:4])
c = cross(e[1] + e[2], e[2] - e[3], e[4])
simplify(c ⋅ x - mixed_product(e[1] + e[2], e[2] - e[3], e[4], x)), c ⋅ c, gram_determinant(e[1] + e[2], e[2] - e[3], e[4])
```

```@example tens2
cross(Tens([1, 2]))                                   # turned by π/2
```

[`levi_civita`](@ref) returns the permutation symbol ``\bar{\varepsilon}_{ijk}``,
an array of numbers. Taken as the components of a tensor in the canonical
basis, orthonormal and direct, it gives the Levi-Civita tensor
``\boldsymbol{\varepsilon}``
([The permutation symbol and the Levi-Civita tensor](@ref th-levi-civita)); in a
basis of volume ``V``, here an inverse one with ``V=-2``, its components are
``V\bar{\varepsilon}_{ijk}`` and ``\bar{\varepsilon}_{ijk}/V``:

```@example tens2
ε = Tens(levi_civita(Sym))
ℬ′ = Basis(Sym[1 1 0; 0 1 1; 0 0 -2])
V = det(basis_vectors(ℬ′, :cov))
εℬ = express(ε, ℬ′)
V, components(εℬ, ℬ′, (:cov, :cov, :cov)) == V * levi_civita(Sym),
components(εℬ, ℬ′, (:cont, :cont, :cont)) == levi_civita(Sym) / V
```

The products of two Levi-Civita tensors
([Products of two Levi-Civita tensors](@ref th-levi-civita-products)) and the
cross product as ``\boldsymbol{\varepsilon}:(\underline{a}\otimes\underline{b})``
hold in this basis as in the canonical one:

```@example tens2
εℬ ⋅ εℬ == 2 * (𝟏 ⊠ 𝟏 - 𝕀), εℬ ⊡ εℬ == 2𝟏,
simplify.(canonical_components(εℬ ⊡ (express(a, ℬ′) ⊗ express(b, ℬ′)) - a × b))
```

## Transpose, symmetric and skew parts

`transpose(t)` and the adjoint `t'` of a tensor of order 2 are tensors, in its
basis; so are its symmetric and skew parts, `symmetric(t) + skew(t) == t`
([Symmetric and skew parts](@ref th-tensor-algebra)):

```@example tens2
g = a ⊗ b
components(skew(g)), skew(g) == (g - transpose(g)) / 2
```

The adjoint conjugates the components: on a symbolic tensor whose reality
SymPy cannot decide (the derivative of a real function, say), `transpose` and
`skew` give the expected expression where `t'` keeps `conjugate(…)`.

At order 4 the major parts exchange the pairs ``ij`` and ``kl``, the minor parts
the two indices of one pair (`Val(1)` for ``ij``, `Val(2)` for ``kl``, both
without it), and the four parts symmetric or skew in each pair sum to the
tensor:

```@example tens2
using Random
𝔸 = Tens(randn(Xoshiro(1), 3, 3, 3, 3))
𝔸 ≈ majorsymmetric(𝔸) + majorskew(𝔸)
```

```@example tens2
parts = (
    minorsymmetric(𝔸),
    minorskew(minorsymmetric(𝔸, Val(1)), Val(2)),
    minorsymmetric(minorskew(𝔸, Val(1)), Val(2)),
    minorskew(𝔸),
)
𝔸 ≈ sum(parts)
```

A structured tensor ([Structured tensors](@ref man-structured)) has the minor
symmetries by construction: its minor skew parts are zero, and its other parts
keep its class.

## Display

[`pprint`](@ref) prints a tensor **expanded on its basis** — as a sum of
basis products rather than as a component array, which is far more readable for
symbolic results:

```@example tens2
Spherical = coorsys_spherical()
𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ = unit_vectors(Spherical)
pprint(𝐞ʳ ⊗ 𝐞ʳ + 2 * 𝐞ᶿ ⊗ 𝐞ᶿ, Spherical)
```

Applied to a scalar it falls back to the rich `text/plain` display, so a
symbolic expression comes out in SymPy's two-dimensional form:

```@example tens2
laplacian(1 / coordinates(Spherical)[3], Spherical) |> pprint
```

Structured types print in their compact algebraic form instead — see
[Structured tensors](@ref man-structured).

## [Kelvin–Mandel](@id man-tensors-km)

In dimension ``d``, [`mandel`](@ref) maps a symmetric order-2 tensor to a vector
of ``n = d(d+1)/2`` components and a minor-symmetric order-4 tensor to an
``n\times n`` matrix: 6 in space, 3 in the plane; [`from_mandel`](@ref) inverts
it. The convention and its consequences are on
[Kelvin–Mandel representation](@ref th-kelvin-mandel).

```@example tens2
C = ti_from_constants(10.0, 3.0, 2.5, 12.0, 2.0, [0.0, 0.0, 1.0])
mandel(C)
```

The bookkeeping of the notation is public: the size ``n`` of a dimension and
back, the index pair of each slot, its weight, ``1`` on the diagonal and
``\sqrt2`` off it, and the components of the identity.

| Call | Returns |
| :--- | :--- |
| [`mandel_length`](@ref)`(d)` | ``n = d(d+1)/2`` |
| [`mandel_dimension`](@ref)`(n)` | ``d``, refused for a size of no dimension |
| [`mandel_pairs`](@ref)`(Val(d))` | the pair ``(i, j)`` of each slot, the diagonal first |
| [`mandel_weights`](@ref)`(Val(d))` | the weight of each slot |
| [`identity_mandel`](@ref)`(Val(d))` | the Kelvin–Mandel vector of ``\boldsymbol{1}`` |
| [`mandel_rotation`](@ref)`(R)` | the ``n\times n`` matrix of the rotation of columns `R` |

```@example tens2
mandel_length(2), mandel_dimension(10), mandel_pairs(Val(3))
```

```@example tens2
mandel_weights(Val(2)), identity_mandel(Val(2))
```

### The matrix of a linear map

A tensor of order 4 with the minor symmetries maps a symmetric tensor of order
2 onto another by double contraction; [`operator_matrix`](@ref) is the matrix of
that map on the Kelvin–Mandel components, in the canonical basis or in a basis
given (of the minor-symmetric part, whatever the storage), and
[`from_operator_matrix`](@ref) builds the tensor back. At order 2 the matrix is
that of the components.

```@example tens2
ℂ₂ = iso_stiffness(Val(2), 3.0, 1.0)
M₂ = operator_matrix(ℂ₂)
```

```@example tens2
mandel(from_operator_matrix(M₂, Val(4))) ≈ M₂
```

[`definiteness`](@ref) reads the sign of the quadratic form
``\boldsymbol{\varepsilon}:\mathbb{C}:\boldsymbol{\varepsilon}`` on the
eigenvalues of the symmetric part of that matrix, and
[`major_asymmetry`](@ref) the relative norm of its skew part, zero for a
major-symmetric tensor:

```@example tens2
𝔾₂ = TensOrtho(10.0, 6.0, 3.0, 2.0, 2.5, Basis(0.3))      # C₂₁ ≠ C₁₂
definiteness(ℂ₂), definiteness(TensISO{2}(3.0, -1.0)), major_asymmetry(𝔾₂)
```

## The two-index (Voigt) matrix

Papers and data sets give a stiffness ``\mathbb{C}`` or a compliance
``\mathbb{S}`` as a ``6\times6`` matrix in the two-index notation: the pairs
``11, 22, 33, 23, 13, 12`` are numbered ``1`` to ``6``, the stresses are plain
and the shear strains are engineering ones,

```math
\sigma_I = C_{IJ}\,\varepsilon_J, \qquad \varepsilon_I = S_{IJ}\,\sigma_J,
\qquad \varepsilon_4 = 2\varepsilon_{23},\ \varepsilon_5 = 2\varepsilon_{13},\ \varepsilon_6 = 2\varepsilon_{12} .
```

The stiffness matrix is then ``C_{IJ} = C_{ijkl}``, and the compliance matrix
``S_{IJ} = S_{ijkl}`` times 1, 2 or 4 according to the number of shear pairs
among ``I`` and ``J``. The two matrices are inverses of each other when the
tensors are ([The two-index notation](@ref th-voigt)).
[`voigt_stiffness`](@ref) and [`voigt_compliance`](@ref) read them, in the
canonical basis:

```@example voigt
using TensND, LinearAlgebra

ℂ = ti_from_constants(52.9, 15.7, 21.8, 47.8, 16.4, [0.0, 0.0, 1.0])
C = voigt_stiffness(ℂ)
```

```@example voigt
S = voigt_compliance(inv(ℂ))
S ≈ inv(C)
```

The order of the pairs is that of the Kelvin–Mandel matrix of
[`mandel`](@ref); only the weights differ, ``1``, ``\sqrt2`` and ``2`` there.
Unlike the Kelvin–Mandel matrix, the two-index matrices are not the matrices of
the tensors in an orthonormal basis, and the factors depend on the role, not on
the tensor:

```@example voigt
(C[4, 4], mandel(ℂ)[4, 4]), (S[4, 4], mandel(inv(ℂ))[4, 4])
```

[`stiffness_from_voigt`](@ref) and [`compliance_from_voigt`](@ref) build the
tensor back from a matrix in this notation, as a tensor of the canonical basis:

```@example voigt
mandel(stiffness_from_voigt(C)) ≈ mandel(ℂ), mandel(compliance_from_voigt(S)) ≈ mandel(inv(ℂ))
```

The Voigt vectors of [`voigt_stress`](@ref) and [`voigt_strain`](@ref) serve
finite-element interfaces and order the shears ``12, 13, 23``: they are not
these matrices.

A direction of space given by its angle ``\theta`` to ``\underline{e}_3`` and its
azimuth ``\phi`` about it is the unit vector of
[`direction_from_angles`](@ref), ``(\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta)``;
in the plane, ``(\cos\theta, \sin\theta)``. [`angles`](@ref) reads the angles
back:

```@example voigt
n = direction_from_angles(π / 3, π / 4)
n, angles(Vector(n))
```

## Symmetry predicates

`issymmetric`, `isminorsymmetric` and `ismajorsymmetric` test the index
symmetries; [`isisotropic`](@ref), [`istransverselyisotropic`](@ref), [`isorthotropic`](@ref) test the
**material** symmetry class and are documented under
[Projection](@ref man-projection).
