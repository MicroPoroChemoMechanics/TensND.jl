# [Bases and variance](@id th-bases-variance)

!!! tip "See also"
    **Theory**: [Notation and conventions](@ref th-notation) · [Curvilinear differential calculus](@ref th-curvilinear)

    **Manual**: [Bases](@ref man-bases) · [Tensors](@ref man-tensors) · [Coordinate systems (symbolic)](@ref man-coorsystems) · [Coordinate systems (numerical)](@ref man-coorsystems-num)

    **Tutorials**: [Bases, variance and the metric](@ref tut-bases-variance) · [Oblique coordinates](@ref tut-oblique-coordinates)

This is the one chapter with no counterpart in the
[Echoes manual](https://jfbarthelemy.github.io/echoes/), which works exclusively
in an orthonormal frame and states outright that "introducing the notion of
tensor variance is useless here". `TensND` does not make that assumption: a
tensor carries a basis, which may be arbitrary, and a **variance** tuple saying
how each of its indices transforms. This page builds the objects behind that
tuple in the order of [Salencon2001](@citet), Appendix I: linear forms and the
dual space first, then the scalar product that identifies the dual with the
space itself, then tensors and their components. Everything below matches
`src/bases.jl` and `src/tens.jl`.

## Linear forms and the dual space

Let ``E`` be a vector space of dimension ``d`` (``\mathbb{R}^d`` in `TensND`,
complexified as in the last section when the components are complex)
and ``(\underline{e}_i)_{i=1..d}`` a basis of it, not necessarily orthogonal or
normalized. A **linear form** on ``E`` is a linear map from ``E`` to the
scalars. The linear forms make up a vector space of dimension ``d``, the
**dual** ``E^*`` of ``E``; the value of a form ``\varphi`` on a vector
``\underline{u}`` is written as a bracket,

```math
\langle\varphi,\underline{u}\rangle=\varphi(\underline{u}) .
```

A linear form is known once its values on the basis are known. The ``d`` forms
``e^{*i}`` that read the components of a vector,

```math
\langle e^{*i},\underline{e}_j\rangle=\delta^i_j ,
\qquad\text{so that}\qquad
\langle e^{*i},\underline{u}\rangle=u^i
\quad\text{for}\quad
\underline{u}=u^j\,\underline{e}_j ,
```

form a basis of ``E^*``, the **dual basis**: every form is
``\varphi=\varphi_i\,e^{*i}`` with ``\varphi_i=\langle\varphi,\underline{e}_i\rangle``,
and ``\langle\varphi,\underline{u}\rangle=\varphi_i\,u^i``. The index of a
vector component is up, that of a form component down, and a sum always pairs an
upper index with a lower one.

Nothing so far needs lengths or angles: the dual space exists for any vector
space, and it is not ``E``. A force and a velocity live in ``E``, the work rate
``\langle\varphi,\underline{u}\rangle`` pairs a form with a vector; without more
structure, a vector cannot be paired with a vector.

## The scalar product identifies the dual with the space

`TensND` works in a Euclidean space: ``E`` carries a scalar product
``\underline{u}\cdot\underline{v}``, symmetric and positive definite. Each
vector ``\underline{a}`` then defines a linear form, the one that takes the
scalar product with it,

```math
\gamma(\underline{a})=\underline{a}\cdot(\;) ,
\qquad
\langle\gamma(\underline{a}),\underline{u}\rangle=\underline{a}\cdot\underline{u} .
```

The map ``\gamma`` from ``E`` to ``E^*`` is linear, and it is one-to-one since
``\underline{a}\cdot\underline{a}>0`` for ``\underline{a}\ne\underline{0}``:
the two spaces having the same dimension, ``\gamma`` is an isomorphism. Every
linear form is therefore the scalar product with exactly one vector, and from
now on a form is identified with that vector. This is the step that lets the
whole documentation write only vectors and tensors of ``E``.

In the basis, ``\gamma`` has the matrix of the scalar products of the basis
vectors, the covariant **metric** ``g_{ij}``:

```math
\gamma(\underline{e}_j)=g_{ij}\,e^{*i},
\qquad
g_{ij}=\underline{e}_i\cdot\underline{e}_j .
```

The dual basis of ``E^*``, brought back into ``E`` by ``\gamma^{-1}``, is a
second basis of ``E``, the **dual** (or reciprocal) basis
``(\underline{e}^i)`` that `TensND` stores with every basis:

```math
\underline{e}^i=\gamma^{-1}(e^{*i}),
\qquad\text{that is}\qquad
\underline{e}^i\cdot\underline{e}_j=\delta^i_j :
```

``\underline{e}^i`` is orthogonal to every ``\underline{e}_j`` but
``\underline{e}_i``, with which its scalar product is ``1``. The two **metric**
matrices are the Gram matrices of the two bases,

```math
g_{ij}=\underline{e}_i\cdot\underline{e}_j,
\qquad
g^{ij}=\underline{e}^i\cdot\underline{e}^j,
\qquad\text{and consequently}\qquad
g^{ik}g_{kj}=\delta^i_j ,
```

so that ``[g^{ij}]=[g_{ij}]^{-1}``. They convert between the two bases,

```math
\underline{e}^i=g^{ij}\underline{e}_j,
\qquad
\underline{e}_i=g_{ij}\underline{e}^j .
```

For an orthonormal basis ``g_{ij}=\delta_{ij}``, and the dual basis is the
basis itself.

## Variance of components

A vector has two equally legitimate sets of components,

```math
\underline{u}=u^i\,\underline{e}_i=u_i\,\underline{e}^i,
\qquad
u^i=\underline{u}\cdot\underline{e}^i,
\quad
u_i=\underline{u}\cdot\underline{e}_i,
\qquad
u^i=g^{ij}u_j .
```

``u^i`` are the **contravariant** components (`:cont`, the default in `TensND`)
and ``u_i`` the **covariant** ones (`:cov`). The covariant components are those
of the form ``\gamma(\underline{u})`` in the dual basis of ``E^*``, which is
where their name comes from, as the change of basis below shows. In
a basis of unit vectors, ``u^i`` are the oblique coordinates of
``\underline{u}`` along the axes and ``u_i`` the lengths of its orthogonal
projections on them. Either set gives the scalar product,

```math
\underline{u}\cdot\underline{v}=g_{ij}\,u^i v^j=u^i v_i=u_i v^i .
```

## Tensors and the tensor product of vectors

A tensor of order ``p`` is a ``p``-linear form: a map that takes ``p`` vectors
and returns a scalar, linear in each of them. The simplest are built from
vectors. The **tensor product** ``\underline{u}\otimes\underline{v}`` of two
vectors is the bilinear form

```math
(\underline{u}\otimes\underline{v})(\underline{x},\underline{y})
=(\underline{u}\cdot\underline{x})\,(\underline{v}\cdot\underline{y}) ,
```

and in the same way ``\underline{u}_1\otimes\ldots\otimes\underline{u}_p`` is the
product of the ``p`` scalar products. Before the identification of the previous
section a slot of a tensor takes either a vector or a form, and the tensor has a
type; after it, the two are the same and only the order remains.

The products of basis vectors form a basis of the order-``p`` tensors, and the
scalars in front of them are the **components**. Since
``\underline{e}^i\cdot\underline{e}_j=\delta^i_j``, the value of
``\underline{e}^k\otimes\underline{e}^l`` on ``(\underline{e}_i,\underline{e}_j)``
is ``\delta^k_i\delta^l_j``: the value of a bilinear form on two basis vectors
is its coefficient on the product of the two dual vectors. An order-2 tensor
``\boldsymbol{a}`` thus has four sets of components, one per choice of basis in
each slot:

```math
\boldsymbol{a}
= a^{ij}\,\underline{e}_i\otimes\underline{e}_j
= a_{ij}\,\underline{e}^i\otimes\underline{e}^j
= a^{i}{}_{j}\,\underline{e}_i\otimes\underline{e}^j
= a_{i}{}^{j}\,\underline{e}^i\otimes\underline{e}_j ,
\qquad
a_{ij}=\boldsymbol{a}(\underline{e}_i,\underline{e}_j),
\quad
a^{ij}=\boldsymbol{a}(\underline{e}^i,\underline{e}^j),
```

related by the metric, ``a^{ij}=g^{ik}g^{jl}a_{kl}`` and so on. They are four
**representations of one tensor**, not four tensors. An order-``p`` tensor has
one such choice per index, which is the **variance** tuple of length ``p`` that
a `Tens` carries with its array of components. In `TensND` the conversion from
one representation to another is [`components`](@ref)`(t, var)`, or
[`express`](@ref)`(t, ℬ, var)` when the basis changes too.

!!! note "Why an identity looks like a metric"
    Storing the covariant metric ``g_{ij}`` as a twice-covariant tensor and
    asking for its mixed components necessarily returns the identity, because
    ``g^{ik}g_{kj}=\delta^i_j``. That round trip is the example in the
    [`Tens`](@ref) docstring and the cheapest check on a basis.

The products and contractions of [Tensor algebra](@ref th-tensor-algebra) are
written with these index positions in any basis: each index of a product keeps
its level, and a contracted index is upper in one factor and lower in the other.

## Change of basis

If ``\underline{e}'_j=P^i{}_j\,\underline{e}_i`` — that is, ``P`` has the new
basis vectors as **columns** in the old basis — then the dual vectors transform
with ``P^{-1}``, ``\underline{e}'^j=(P^{-1})^j{}_i\,\underline{e}^i``, as
``\underline{e}'^j\cdot\underline{e}'_k=\delta^j_k`` requires. Components
therefore transform *oppositely* to basis vectors for a contravariant index and
*with* them for a covariant one:

```math
u'^j=(P^{-1})^j{}_i\,u^i,
\qquad
u'_j=P^i{}_j\,u_i .
```

This contravariance/covariance split is exactly what the words name. A tensor
takes one factor per index, ``P^{-1}`` for each upper index and ``P`` for each
lower one, for example

```math
a'^{i}{}_{j}=(P^{-1})^i{}_k\,P^l{}_j\;a^{k}{}_{l} .
```

The distinction vanishes for an orthonormal basis, where
``P^{-1}=P^{\!T}`` and ``g_{ij}=g^{ij}=\delta_{ij}``.

## The four matrices of a `Basis`

`TensND` stores all four objects rather than recomputing them, because every
component conversion needs one of them:

| Stored matrix | Symbol | Meaning |
| :------------ | :----- | :------ |
| `basis_vectors(ℬ, :cov)` | ``[\underline{e}_i]`` | columns = basis vectors in the canonical basis |
| `basis_vectors(ℬ, :cont)` | ``[\underline{e}^i]`` | columns = dual basis vectors |
| `metric(ℬ, :cov)` | ``[g_{ij}]`` | covariant metric |
| `metric(ℬ, :cont)` | ``[g^{ij}]`` | contravariant metric, ``=[g_{ij}]^{-1}`` |

## The basis hierarchy

The more structure a basis has, the less of the above needs to be computed — so
the type of the basis fixes the cost of every operation on tensors expressed in
it, and the constructor [`Basis`](@ref) automatically returns the most specific
type that applies.

```mermaid
%%{init: {"flowchart": {"useMaxWidth": false}}}%%
flowchart TB
    B["<b>Basis</b><br/>arbitrary<br/>g<sub>ij</sub> full, dense"]
    O["<b>OrthogonalBasis</b><br/>orthogonal, scaled<br/>g<sub>ij</sub> diagonal"]
    R["<b>RotatedBasis</b><br/>orthonormal, rotated<br/>g<sub>ij</sub> = δ<sub>ij</sub>"]
    C["<b>CanonicalBasis</b><br/>the reference frame<br/>e<sub>i</sub> = δ<sub>i</sub>"]
    B --> O --> R --> C
    C -.->|"variance is irrelevant<br/>from here down"| R
```

| Type | Metric | Dual basis | Variance matters? |
| :--- | :----- | :--------- | :---------------- |
| [`CanonicalBasis`](@ref) | ``\boldsymbol{1}`` | itself | no |
| [`RotatedBasis`](@ref) | ``\boldsymbol{1}`` | itself | no |
| [`OrthogonalBasis`](@ref) | ``\mathrm{diag}(\chi_i^2)`` | ``\underline{e}^i=\underline{e}_i/\chi_i^2`` | yes, but diagonally |
| [`Basis`](@ref) | full | ``[g^{ij}][\underline{e}_j]`` | yes |

`RotatedBasis` is built from one angle in 2-D or three Euler angles in 3-D (see
[Rotations](@ref th-rotations)); `OrthogonalBasis` from an orthonormal basis and
a tuple of scaling factors ``\chi_i``. Those ``\chi_i`` are precisely the **Lamé
coefficients** when the basis is the natural basis of a curvilinear coordinate
system — the link is made on
[Curvilinear differential calculus](@ref th-curvilinear).

Correspondingly, a tensor's type follows its basis' type: `Tens`,
`TensOrthogonal`, `TensRotated`, `TensCanonical`. Only the first two carry a
variance tuple.

## Normalization

Dividing each vector of a basis by its norm produces a basis of unit vectors,
an orthonormal one if the original was orthogonal. This is
`LinearAlgebra.normalize(ℬ)` and it is what relates the **natural**
basis of a coordinate system to its **normalized** basis — the distinction that
makes ``\mathrm{d}s = \chi_i\,\mathrm{d}q^i`` rather than ``\mathrm{d}q^i``, and
the source of every Lamé coefficient in
[Curvilinear differential calculus](@ref th-curvilinear).

For a general (non-orthogonal) basis, normalizing removes the scaling but not
the obliquity: the metric becomes a correlation matrix with unit diagonal, and
variance still matters.

## [Complex scalars](@id th-complex-scalars)

The construction above uses the real numbers in one place only: the positivity
of the scalar product, which makes ``\gamma`` one-to-one. Components and basis
vectors may be complex. `TensND` then works in the complexified space
``E_{\mathbb{C}}=\mathbb{C}\otimes E``, whose vectors are
``\underline{u}=\underline{a}+\mathrm{i}\,\underline{b}`` with
``\underline{a},\underline{b}\in E``, and extends the scalar product
**bilinearly**:

```math
\underline{u}\cdot\underline{v}=u^i\,g_{ij}\,v^j,
\qquad
(\lambda\underline{u})\cdot\underline{v}=\underline{u}\cdot(\lambda\underline{v})
=\lambda\,(\underline{u}\cdot\underline{v}),
\quad\lambda\in\mathbb{C}.
```

This form is symmetric and nondegenerate: ``[g_{ij}]`` is invertible, so
``\gamma`` is still an isomorphism from ``E_{\mathbb{C}}`` onto its dual, and
the dual basis, the variance and every formula of this page hold as written.
For a basis of complex vectors with components ``\mathsf{V}`` (one vector per
column), ``g_{ij}=\underline{e}_i\cdot\underline{e}_j`` is computed without
conjugation, ``[g_{ij}]=\mathsf{V}^{\!T}\mathsf{V}``. What is lost is
positivity. There are nonzero **isotropic** vectors,

```math
\underline{w}=\underline{e}_1+\mathrm{i}\,\underline{e}_2,
\qquad
\underline{w}\cdot\underline{w}=1-1=0,
```

the form defines no length, and a basis of complex vectors cannot always be
normalized, since ``\underline{e}_i\cdot\underline{e}_i`` may vanish.

The bilinear extension is the one that mechanics with complex scalars needs. A
complex modulus, from a Laplace–Carson transform or in the harmonic regime,
keeps the major symmetry ``C_{ijkl}=C_{klij}``, a symmetry of the bilinear form
``\boldsymbol{\varepsilon}:\mathbb{C}:\boldsymbol{\varepsilon}'``, not of a
Hermitian one; the complex wave vectors and polarizations of evanescent or
damped waves enter the propagation condition bilinearly. Accordingly,
`transpose` does not conjugate, and `adjoint` is the conjugate of the transpose.

The Hermitian form is available beside it. On two tensors of the same order it
is the full contraction of the conjugate of the first with the second,

```math
\langle\underline{u},\underline{v}\rangle=\overline{u^i}\,h_{ij}\,v^j,
\qquad
h_{ij}=\overline{\underline{e}_i}\cdot\underline{e}_j,
```

with ``h_{ij}=g_{ij}`` in a real basis; the norm is
``\lVert\boldsymbol{t}\rVert=\sqrt{\langle\boldsymbol{t},\boldsymbol{t}\rangle}``,
and the Hermitian and skew-Hermitian parts of a tensor of order 2 are
``\tfrac12(\boldsymbol{t}\pm\bar{\boldsymbol{t}}^{\!T})`` (the major
transpose at order 4). A complex modulus ``\mathbb{C}'+\mathrm{i}\,\mathbb{C}''``
with ``\mathbb{C}'`` and ``\mathbb{C}''`` real and major-symmetric has the
Hermitian part ``\mathbb{C}'`` and the skew-Hermitian part
``\mathrm{i}\,\mathbb{C}''``.

Taking the Hermitian form as *the* scalar product of the space would change the
second section: ``\gamma`` would become antilinear,
``\gamma(\lambda\underline{a})=\bar\lambda\,\gamma(\underline{a})``, raising or
lowering an index would conjugate, and a consistent bookkeeping would need four
kinds of indices (those of ``E``, of ``E^*`` and of their complex conjugates)
instead of two. `TensND` keeps the bilinear structure; the syntax is in
[Tensors](@ref man-tensors).

The tensor product of tensors of any order, the contraction and the products
built from them follow on [Tensor algebra](@ref th-tensor-algebra).
