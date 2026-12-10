# [Tensor algebra](@id th-tensor-algebra)

!!! tip "See also"
    **Theory**: [Notation and conventions](@ref th-notation) · [Isotropic tensors](@ref th-isotropic)

    **Manual**: [Tensors](@ref man-tensors) · [Means over directions](@ref man-direction-means) · [Projection and symmetry detection](@ref man-projection)

    **Tutorials**: [Tensor products, contractions and their identities](@ref tut-tensor-algebra)

Definitions and identities of the products `TensND` implements. Index formulas
are those of the contractions in `src/contraction_kernels.jl` and
`src/array_utils.jl`; the
algebraic identities follow the
[Echoes manual](https://jfbarthelemy.github.io/echoes/) appendix on tensor
algebra.

Each product is defined first intrinsically, by what it does to vectors and
order-2 tensors, without reference to a basis, then by its components in an
arbitrary basis ``(\underline{e}_i)`` of dual basis ``(\underline{e}^i)``: an
upper index is contravariant, a lower one covariant, as on
[Bases and variance](@ref th-bases-variance). In an orthonormal frame the dual
basis is the basis itself and ``g_{ij}=\delta_{ij}``, so that upper and lower
positions coincide; this all-subscript form is the one most formulas of the
other pages use. A relation that only permutes indices, such as a transpose,
holds as written in any basis provided each index stays at the same level on
both sides.

`TensND` computes a product of two tensors by first writing both in one basis
chosen from the two (`choose_best_basis` and `same_basis` in
`src/tens_components.jl`). A contraction then writes the right operand so that
each contracted index is lower where its partner on the left is upper, and
conversely (`dot`, `dcontract` and `qcontract` in `src/tens_algebra.jl`), after
which the arrays are contracted with no metric (`src/contraction_kernels.jl`).
Between tensors of orthonormal bases the levels are not converted.

## Tensor products

An order-``p`` tensor ``\mathcal{T}`` is also the ``p``-linear form obtained by
contracting it with ``p`` vectors,
``\mathcal{T}(\underline{x}_1,\ldots,\underline{x}_p)=\mathcal{T}_{i_1\ldots i_p}\,x_1^{i_1}\cdots x_p^{i_p}``.
For ``\mathcal{T}'`` of order ``q``, the tensor product
``\mathcal{T}\otimes\mathcal{T}'`` is the order-``(p+q)`` tensor whose form is
the product of the two forms,

```math
(\mathcal{T}\otimes\mathcal{T}')(\underline{x}_1,\ldots,\underline{x}_{p+q})
=\mathcal{T}(\underline{x}_1,\ldots,\underline{x}_p)\,
\mathcal{T}'(\underline{x}_{p+1},\ldots,\underline{x}_{p+q}) .
```

For vectors and order-2 tensors, contracted on the right,

```math
(\underline{u}\otimes\underline{v})\cdot\underline{w}=(\underline{v}\cdot\underline{w})\,\underline{u},
\qquad
(\boldsymbol{a}\otimes\boldsymbol{b}):\boldsymbol{x}=(\boldsymbol{b}:\boldsymbol{x})\,\boldsymbol{a} .
```

The covariant components of ``\mathcal{T}\otimes\mathcal{T}'`` are its values on
the basis vectors, ``\mathcal{T}_{i_1\ldots i_p}\,\mathcal{T}'_{i_{p+1}\ldots i_{p+q}}``,
and raising an index with the metric acts on the one factor that carries it, so
that

```math
\mathcal{T}\otimes\mathcal{T}'
= \mathcal{T}^{i_1\ldots i_p}\,{\mathcal{T}'}^{i_{p+1}\ldots i_{p+q}}\;
\underline{e}_{i_1}\otimes\ldots\otimes\underline{e}_{i_{p+q}} ,
```

and likewise for any other levels: each index of the product keeps the level it
has in its factor, and the variance of ``\mathcal{T}\otimes\mathcal{T}'`` is that
of ``\mathcal{T}`` followed by that of ``\mathcal{T}'`` (`otimes` in
`src/tens_algebra.jl`). The two contractions above read
``u^i\,v_k\,w^k`` and ``a^{ij}\,b_{kl}\,x^{kl}``.

The **symmetrized** tensor product ``\stackrel{s}{\otimes}`` symmetrizes
``\mathcal{T}\otimes\mathcal{T}'`` over its indices ``p`` and ``p+1``, the last
index of ``\mathcal{T}`` and the first of ``\mathcal{T}'``:

```math
(\mathcal{T}\stackrel{s}{\otimes}\mathcal{T}')(\ldots,\underline{x}_p,\underline{x}_{p+1},\ldots)
=\frac{(\mathcal{T}\otimes\mathcal{T}')(\ldots,\underline{x}_p,\underline{x}_{p+1},\ldots)
+(\mathcal{T}\otimes\mathcal{T}')(\ldots,\underline{x}_{p+1},\underline{x}_p,\ldots)}{2} ,
```

that is

```math
\mathcal{T}\stackrel{s}{\otimes}\mathcal{T}'
= \frac{\mathcal{T}^{i_1\ldots i_p}{\mathcal{T}'}^{i_{p+1}\ldots i_{p+q}}
      + \mathcal{T}^{i_1\ldots i_{p-1}i_{p+1}}{\mathcal{T}'}^{i_p i_{p+2}\ldots i_{p+q}}}{2}\;
\underline{e}_{i_1}\otimes\ldots\otimes\underline{e}_{i_{p+q}} ,
```

so that for two vectors

```math
\underline{u}\stackrel{s}{\otimes}\underline{v}
= \frac{\underline{u}\otimes\underline{v}+\underline{v}\otimes\underline{u}}{2} .
```

The indices ``i_p`` and ``i_{p+1}`` change factor between the two terms, so in
components of mixed variance they must be at the same level: `sotimes` writes
the first index of ``\mathcal{T}'`` at the level of the last index of
``\mathcal{T}`` before forming the half-sum (`src/tens_algebra.jl`).

## Box products

Two order-2 tensors combine into an order-4 tensor in two further ways, which
are what make the order-4 identity and the deviatoric projector expressible in
closed form. Their components define them:

```math
(\boldsymbol{a}\boxtimes\boldsymbol{b})^{ijkl}=a^{ik}\,b^{jl},
\qquad
(\boldsymbol{a}\stackrel{s}{\boxtimes}\boldsymbol{b})^{ijkl}
=\frac{a^{ik}b^{jl}+a^{il}b^{jk}}{2} ,
```

each index keeping the level it has in its factor, as for ``\otimes``:
``(\boldsymbol{a}\boxtimes\boldsymbol{b})^{ij}{}_{kl}=a^{i}{}_{k}\,b^{j}{}_{l}``,
and so on. `TensND` also exposes the intermediate `otimesl`, with
``(\boldsymbol{a}\boxtimes_{\!l}\boldsymbol{b})^{ijkl}=a^{il}b^{jk}``, from
which ``\stackrel{s}{\boxtimes}`` is the half-sum.

Their action on an order-2 tensor ``\boldsymbol{x}``, of transpose
``({}^{t}\boldsymbol{x})^{ij}=x^{ji}``, is the intrinsic form of these
definitions:

```math
(\boldsymbol{a}\boxtimes\boldsymbol{b}):\boldsymbol{x}
=\boldsymbol{a}\cdot\boldsymbol{x}\cdot{}^{t}\boldsymbol{b},
\qquad
(\boldsymbol{a}\boxtimes_{\!l}\boldsymbol{b}):\boldsymbol{x}
=\boldsymbol{a}\cdot{}^{t}\boldsymbol{x}\cdot{}^{t}\boldsymbol{b},
```

```math
(\boldsymbol{a}\stackrel{s}{\boxtimes}\boldsymbol{b}):\boldsymbol{x}
=\frac{\boldsymbol{a}\cdot\boldsymbol{x}\cdot{}^{t}\boldsymbol{b}
+\boldsymbol{a}\cdot{}^{t}\boldsymbol{x}\cdot{}^{t}\boldsymbol{b}}{2}
=\boldsymbol{a}\cdot(\mathrm{sym}\,\boldsymbol{x})\cdot{}^{t}\boldsymbol{b},
\qquad
\mathrm{sym}\,\boldsymbol{x}=\tfrac12\bigl(\boldsymbol{x}+{}^{t}\boldsymbol{x}\bigr) .
```

Index by index, the double contraction consuming the last two indices of the
box product against ``x^{kl}``, with ``({}^{t}\boldsymbol{b})_{l}{}^{j}=b^{j}{}_{l}``:

```math
\begin{aligned}
\bigl((\boldsymbol{a}\boxtimes\boldsymbol{b}):\boldsymbol{x}\bigr)^{ij}
&=a^{i}{}_{k}\,b^{j}{}_{l}\,x^{kl}
=a^{i}{}_{k}\,x^{kl}\,({}^{t}\boldsymbol{b})_{l}{}^{j}
=(\boldsymbol{a}\cdot\boldsymbol{x}\cdot{}^{t}\boldsymbol{b})^{ij},\\
\bigl((\boldsymbol{a}\boxtimes_{\!l}\boldsymbol{b}):\boldsymbol{x}\bigr)^{ij}
&=a^{i}{}_{l}\,b^{j}{}_{k}\,x^{kl}
=a^{i}{}_{l}\,({}^{t}\boldsymbol{x})^{lk}\,({}^{t}\boldsymbol{b})_{k}{}^{j}
=(\boldsymbol{a}\cdot{}^{t}\boldsymbol{x}\cdot{}^{t}\boldsymbol{b})^{ij} ,
\end{aligned}
```

and the action of ``\stackrel{s}{\boxtimes}`` is the half-sum of the two. An
order-4 tensor is determined by its action on every order-2 tensor, so these
actions characterize the box products without any basis.

``\boldsymbol{a}\stackrel{s}{\boxtimes}\boldsymbol{b}`` is symmetric in its
last two indices, since it acts on ``\boldsymbol{x}`` through
``\mathrm{sym}\,\boldsymbol{x}`` only. Exchanging its first two indices gives
``\boldsymbol{b}\stackrel{s}{\boxtimes}\boldsymbol{a}``, so that it has both
minor symmetries when the two coincide, ``\boldsymbol{b}=\boldsymbol{a}`` in
particular, and that
``\tfrac12\bigl(\boldsymbol{a}\stackrel{s}{\boxtimes}\boldsymbol{b}+\boldsymbol{b}\stackrel{s}{\boxtimes}\boldsymbol{a}\bigr)``
always has them; it is the form in which a symmetric ``\boldsymbol{b}`` enters a
compliance or a stiffness.

`otimesu` accepts operands of any orders: the last index of ``\mathcal{T}`` and
the first of ``\mathcal{T}'`` exchange places,

```math
(\mathcal{T}\boxtimes\mathcal{T}')^{i_1\ldots i_{p+q}}
=\mathcal{T}^{i_1\ldots i_{p-1}i_{p+1}}\,{\mathcal{T}'}^{i_p i_{p+2}\ldots i_{p+q}} ,
```

which is ``a^{ik}b^{jl}`` for two order-2 tensors. It is the second term of the
symmetrized tensor product,
``\mathcal{T}\stackrel{s}{\otimes}\mathcal{T}'=\tfrac12\bigl(\mathcal{T}\otimes\mathcal{T}'+\mathcal{T}\boxtimes\mathcal{T}'\bigr)``,
which is how `sotimes` computes it (`src/array_utils.jl`).

With ``\boldsymbol{1}`` the order-2 identity, the two order-4 identities are

```math
\mathbb{1}=\boldsymbol{1}\boxtimes\boldsymbol{1},
\qquad
\mathbb{I}=\boldsymbol{1}\stackrel{s}{\boxtimes}\boldsymbol{1} .
```

```@raw html
<div class="index-form">
```

```math
\begin{aligned}
&\mathbb{1}^{ij}{}_{kl}=\delta^i_k\,\delta^j_l,
&&\mathbb{I}^{ij}{}_{kl}=\tfrac{\delta^i_k\delta^j_l+\delta^i_l\delta^j_k}{2},\\
&\mathbb{1}_{ijkl}=\delta_{ik}\delta_{jl},
&&\mathbb{I}_{ijkl}=\tfrac{\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}}{2}
\quad\text{(orthonormal frame)} .
\end{aligned}
```

```@raw html
</div>
```

Their actions, ``\mathbb{1}:\boldsymbol{x}=\boldsymbol{x}`` and
``\mathbb{I}:\boldsymbol{x}=\mathrm{sym}\,\boldsymbol{x}``, say which is which:
``\mathbb{1}`` is the identity of the space of *all* order-2 tensors,
``\mathbb{I}`` that of the **symmetric** ones — which is the one
[`tens_Id4`](@ref) returns, since every symmetry class in this library lives in
the minor-symmetric subspace.

## Contractions

For ``\mathcal{T}`` of order ``p`` and ``\mathcal{T}'`` of order ``q``:

| Operation | Definition | Resulting order |
| :-------- | :--------- | :-------------- |
| ``\mathcal{T}\cdot\mathcal{T}'`` | ``\mathcal{T}^{i_1\ldots i_{p-1}k}\,{\mathcal{T}'}_{k}{}^{j_2\ldots j_q}`` | ``p+q-2`` |
| ``\mathcal{T}:\mathcal{T}'`` | ``\mathcal{T}^{i_1\ldots i_{p-2}kl}\,{\mathcal{T}'}_{kl}{}^{j_3\ldots j_q}`` | ``p+q-4`` |
| ``\mathcal{T}::\mathcal{T}'`` | ``\mathcal{T}^{i_1\ldots i_{p-4}klmn}\,{\mathcal{T}'}_{klmn}{}^{j_5\ldots j_q}`` | ``p+q-8`` |

Each consumes the *last* indices of the left operand against the *first* of the
right one — see the warning on [Notation](@ref th-notation) about the competing
double-contraction convention. A contracted index is upper in one factor and
lower in the other; with both upper, the metric pairs them,
``\mathcal{T}^{i_1\ldots i_{p-1}k}\,{\mathcal{T}'}^{m\,j_2\ldots j_q}\,g_{km}``
for the simple contraction, and in an orthonormal frame the definition reads
``\mathcal{T}_{i_1\ldots i_{p-1}k}\,\mathcal{T}'_{k\,j_2\ldots j_q}``.

Between two order-4 tensors, ``::`` is the **Frobenius scalar product**

```math
\langle\mathbb{T},\mathbb{T}'\rangle=\mathbb{T}::\mathbb{T}' ,
\qquad
\|\mathbb{T}\|^2=\mathbb{T}::\mathbb{T} ,
```

```@raw html
<div class="index-form">
```

```math
\langle\mathbb{T},\mathbb{T}'\rangle=T^{ijkl}\,T'_{ijkl} ,
\qquad
\|\mathbb{T}\|^2=T^{ijkl}\,T_{ijkl} ;
\qquad
\langle\mathbb{T},\mathbb{T}'\rangle=T_{ijkl}\,T'_{ijkl} ,
\quad
\|\mathbb{T}\|^2=T_{ijkl}\,T_{ijkl}
\quad\text{(orthonormal frame)} ,
```

```@raw html
</div>
```

and it is this scalar product that every projection in
[Projection onto a symmetry class](@ref th-projection) minimizes against.

## Transpose of an order-4 tensor

Consistently with the pair-wise double contraction, the transpose exchanges the
two index pairs:

```math
{}^{t}\mathbb{T}:\boldsymbol{a}=\boldsymbol{a}:\mathbb{T}
\quad\Longleftrightarrow\quad
({}^{t}\mathbb{T})_{ijkl}=\mathbb{T}_{klij} .
```

`transpose` and [`majortranspose`](@ref) return it on every tensor type; the
exchange inside each of the two pairs, ``\mathbb{T}_{jilk}``, is
[`minortranspose`](@ref) ([Tensors](@ref man-tensors) for the syntax).

A tensor with ``\mathbb{T}={}^{t}\mathbb{T}`` is **major-symmetric**; one with
``T_{ijkl}=T_{jikl}=T_{ijlk}`` is **minor-symmetric**. The two are independent,
and the distinction decides how many coefficients a symmetry class needs — five
against six for transverse isotropy ([Walpole basis](@ref th-walpole)), nine
against twelve for orthotropy ([Orthotropy](@ref th-orthotropy)).

## Symmetric and skew parts

An order-2 tensor splits into a symmetric part and a skew part,

```math
\boldsymbol{a}=\underbrace{\tfrac12\bigl(\boldsymbol{a}+{}^{t}\boldsymbol{a}\bigr)}_{\mathrm{sym}\,\boldsymbol{a}}
+\underbrace{\tfrac12\bigl(\boldsymbol{a}-{}^{t}\boldsymbol{a}\bigr)}_{\mathrm{skw}\,\boldsymbol{a}},
\qquad
({}^{t}\boldsymbol{a})_{ij}=a_{ji} ,
```

the two parts being orthogonal for the scalar product
``\boldsymbol{a}:\boldsymbol{b}``. With complex components the **adjoint**
``\boldsymbol{a}^{*}={}^{t}\bar{\boldsymbol{a}}`` conjugates them as well; it
reduces to the transpose for real ones.

An order-4 tensor has two transpositions of the same kind: the exchange of the
two pairs, ``\mathbb{T}_{klij}``, and the exchange inside one pair,
``\mathbb{T}_{jikl}`` (first pair) or ``\mathbb{T}_{ijlk}`` (second pair). Each is
an involution, hence splits ``\mathbb{T}`` into a symmetric and a skew part:

```math
\mathbb{T}=\tfrac12\bigl(\mathbb{T}+{}^{t}\mathbb{T}\bigr)
+\tfrac12\bigl(\mathbb{T}-{}^{t}\mathbb{T}\bigr)
\quad\text{(major parts)},
```

```@raw html
<div class="index-form">
```

```math
\mathbb{T}_{ijkl}=\tfrac12\bigl(\mathbb{T}_{ijkl}+\mathbb{T}_{klij}\bigr)
+\tfrac12\bigl(\mathbb{T}_{ijkl}-\mathbb{T}_{klij}\bigr)
\quad\text{(major parts)},
```

```@raw html
</div>
```

```math
\mathbb{T}_{ijkl}=\tfrac12\bigl(\mathbb{T}_{ijkl}+\mathbb{T}_{jikl}\bigr)
+\tfrac12\bigl(\mathbb{T}_{ijkl}-\mathbb{T}_{jikl}\bigr)
\quad\text{(first pair)},
```

and likewise on the second pair. The two minor exchanges commute, so applying
both splits gives four parts, symmetric or skew in each pair, which sum to
``\mathbb{T}``. The part that is symmetric in both pairs is the one
[`minorsymmetric`](@ref) returns, the part skew in both pairs is
[`minorskew`](@ref); the structured classes, minor-symmetric by construction,
have a zero skew part in each pair.

## [Cross product and orientation](@id th-cross-product)

Mixed products, cross products and the curl measure oriented volumes. They all
rest on one tensor, the Levi-Civita tensor, whose components in a direct
orthonormal frame form the permutation symbol. The symbol and the tensor are
two different objects, and this section keeps them apart.

### [The permutation symbol and the Levi-Civita tensor](@id th-levi-civita)

The **permutation symbol** ``\bar{\varepsilon}_{i_1\ldots i_d}`` is ``1`` when
``(i_1,\ldots,i_d)`` is an even permutation of ``(1,\ldots,d)``, ``-1`` when it is
an odd one, ``0`` when two indices coincide. Writing ``\underline{\delta}_i`` for
the column of ``\mathbb{R}^d`` with a ``1`` in row ``i``, it is a determinant:

```math
\bar{\varepsilon}_{i_1\ldots i_d}
=\det\bigl[\underline{\delta}_{i_1}\ \cdots\ \underline{\delta}_{i_d}\bigr] ,
```

since permuting the columns of the identity matrix multiplies its determinant
by the sign of the permutation, and a repeated column makes it vanish. The
symbol is a table of numbers, the same in every basis. It is **not a tensor**:
the components of a tensor change with the basis they are read in, and the
symbol does not.

The tensor is defined once an orientation of space is chosen; `TensND` takes
the canonical frame ``(\underline{e}_i)`` as direct. The **Levi-Civita tensor**
``\boldsymbol{\varepsilon}`` is the order-``d`` tensor that maps ``d`` vectors to
the determinant of their canonical components, their **mixed product**:

```math
\boldsymbol{\varepsilon}(\underline{u}_1,\ldots,\underline{u}_d)
=[\underline{u}_1,\ldots,\underline{u}_d]
=\det\bigl[\underline{u}_1\ \cdots\ \underline{u}_d\bigr] ,
```

the signed volume of the parallelotope the vectors span. It is linear in each
vector, hence a tensor. Any direct orthonormal frame gives the same map, since
two such frames differ by a rotation, of determinant ``1``. The tensor is also
called the alternating or permutation tensor, or the volume form.

In a basis ``(\underline{g}_i)`` of dual basis ``(\underline{g}^i)``, the
components of ``\boldsymbol{\varepsilon}`` are its values on the basis vectors:

```math
\varepsilon_{i_1\ldots i_d}=V\,\bar{\varepsilon}_{i_1\ldots i_d},
\qquad
\varepsilon^{i_1\ldots i_d}=\frac{\bar{\varepsilon}_{i_1\ldots i_d}}{V},
\qquad
V=\det\bigl[\underline{g}_1\ \cdots\ \underline{g}_d\bigr] .
```

``V``, the determinant of the canonical components of the basis vectors, is the
signed volume of the basis: positive for a direct basis, negative for an
inverse one, ``\pm1`` for an orthonormal one.

```@raw html
<details class="proof"><summary>Proof</summary>
```

Let ``\boldsymbol{E}`` be the matrix whose columns are the canonical components
of ``\underline{g}_1,\ldots,\underline{g}_d``, so that ``V=\det\boldsymbol{E}``.
The column of ``\underline{g}_i`` is ``\boldsymbol{E}\,\underline{\delta}_i``, hence

```math
\varepsilon_{i_1\ldots i_d}
=\det\bigl[\boldsymbol{E}\underline{\delta}_{i_1}\ \cdots\ \boldsymbol{E}\underline{\delta}_{i_d}\bigr]
=\det\boldsymbol{E}\,\det\bigl[\underline{\delta}_{i_1}\ \cdots\ \underline{\delta}_{i_d}\bigr]
=V\,\bar{\varepsilon}_{i_1\ldots i_d} .
```

The dual vectors satisfy ``\underline{g}^i\cdot\underline{g}_j=\delta^i_j``, so
their columns form ``{}^{t}\boldsymbol{E}^{-1}``, of determinant ``1/V``, and the
same computation gives ``\varepsilon^{i_1\ldots i_d}=\bar{\varepsilon}_{i_1\ldots i_d}/V``.

```@raw html
</details>
```

The components equal the symbol only in the bases of volume ``1``, the direct
orthonormal frames among them; in an inverse orthonormal frame
``\varepsilon_{123}=-1``. Under a change of basis of matrix ``\boldsymbol{P}``,
``V`` becomes ``V\det\boldsymbol{P}``: this factor is what makes the components
transform as those of a tensor, and the symbol alone, which ignores it, does not.

The tensor depends on the orientation chosen: reversing it changes
``\boldsymbol{\varepsilon}`` into ``-\boldsymbol{\varepsilon}`` and every cross
product into its opposite. This is the sense in which physics texts call
``\boldsymbol{\varepsilon}`` a pseudotensor and the cross product an axial vector;
once the orientation is fixed, as here, they are an ordinary tensor and an
ordinary vector, and every formula below holds in any basis.

The mixed product of vectors given by their contravariant components is
``[\underline{u}_1,\ldots,\underline{u}_d]=\varepsilon_{i_1\ldots i_d}\,u_1^{i_1}\cdots u_d^{i_d}=V\det\bigl[u_k^{\,i}\bigr]``,
which is how [`mixed_product`](@ref api-cross) computes it.

### The cross product of ``d-1`` vectors

For ``d-1`` vectors, ``\underline{x}\mapsto[\underline{u}_1,\ldots,\underline{u}_{d-1},\underline{x}]``
is a linear form, represented through the scalar product by a single vector,
their cross product ``\underline{c}=\times(\underline{u}_1,\ldots,\underline{u}_{d-1})``:

```math
[\underline{u}_1,\ldots,\underline{u}_{d-1},\underline{x}]
=\underline{c}\cdot\underline{x}
\quad\forall\,\underline{x},
```

```math
c_i=\varepsilon_{j_1\ldots j_{d-1}i}\,u_1^{j_1}\cdots u_{d-1}^{j_{d-1}}
=V\,\bar{\varepsilon}_{j_1\ldots j_{d-1}i}\,u_1^{j_1}\cdots u_{d-1}^{j_{d-1}} .
```

Its covariant components are ``V`` times the cofactors of the last column of
``[u_1^{\,\cdot}\ \cdots\ u_{d-1}^{\,\cdot}\ \underline{x}]``. A mixed product with a
repeated vector vanishes, so ``\underline{c}`` is orthogonal to every
``\underline{u}_k``; ``[\underline{u}_1,\ldots,\underline{u}_{d-1},\underline{c}]=\underline{c}\cdot\underline{c}\ge0``,
so the family completed by ``\underline{c}`` is direct.

In dimension 3 it is the usual product of two vectors, written
``\underline{u}\times\underline{v}`` or ``\underline{u}\wedge\underline{v}``,

```math
\underline{u}\times\underline{v}=\boldsymbol{\varepsilon}:(\underline{u}\otimes\underline{v}),
\qquad
[\underline{u},\underline{v},\underline{w}]=(\underline{u}\times\underline{v})\cdot\underline{w} .
```

```@raw html
<div class="index-form">
```

```math
(\underline{u}\times\underline{v})_i=\varepsilon_{ijk}\,u^j\,v^k ,
\qquad
[\underline{u},\underline{v},\underline{w}]=\varepsilon_{ijk}\,u^j\,v^k\,w^i .
```

```@raw html
</div>
```

In the plane it takes a single vector, ``c_1=-V\,u^2``, ``c_2=V\,u^1``: in an
orthonormal direct frame, ``\underline{u}`` turned by ``\pi/2``. There
``\boldsymbol{\varepsilon}`` is of order 2, ``\varepsilon_{ij}=V\,\bar{\varepsilon}_{ij}``,
and it is the one the curl of a plane field contracts with
([The curl](@ref th-curl)).

### [Products of two Levi-Civita tensors](@id th-levi-civita-products)

Every identity on cross products follows from one formula, which gives the
product of the covariant and the contravariant components of
``\boldsymbol{\varepsilon}`` as a determinant of Kronecker symbols. In
dimension 3,

```math
\varepsilon_{ijk}\,\varepsilon^{lmn}
=\det\begin{bmatrix}
\delta_i^l & \delta_i^m & \delta_i^n\\
\delta_j^l & \delta_j^m & \delta_j^n\\
\delta_k^l & \delta_k^m & \delta_k^n
\end{bmatrix} .
\tag{$\varepsilon$1}
```

Summing over one, two and three pairs of indices then gives

```math
\varepsilon_{ijk}\,\varepsilon^{imn}=\delta_j^m\,\delta_k^n-\delta_j^n\,\delta_k^m ,
\qquad
\varepsilon_{ijk}\,\varepsilon^{ijn}=2\,\delta_k^n ,
\qquad
\varepsilon_{ijk}\,\varepsilon^{ijk}=6 .
\tag{$\varepsilon$2}
```

``V`` cancels in the product, so these hold in any basis, and the permutation
symbol satisfies them too:
``\bar{\varepsilon}_{ijk}\,\bar{\varepsilon}_{lmn}=\varepsilon_{ijk}\,\varepsilon^{lmn}``.
In tensor form, the first two of (ε2) read
``\boldsymbol{\varepsilon}\cdot\boldsymbol{\varepsilon}=2\,(\boldsymbol{1}\boxtimes\boldsymbol{1}-\mathbb{I})``
and ``\boldsymbol{\varepsilon}:\boldsymbol{\varepsilon}=2\,\boldsymbol{1}``, with
``\mathbb{I}=\boldsymbol{1}\stackrel{s}{\boxtimes}\boldsymbol{1}``.

```@raw html
<details class="proof"><summary>Proof</summary>
```

With ``\boldsymbol{E}`` the matrix of the canonical components of the basis, as
above, the columns of ``\boldsymbol{A}=[\underline{g}_i\ \underline{g}_j\ \underline{g}_k]``
and ``\boldsymbol{B}=[\underline{g}^l\ \underline{g}^m\ \underline{g}^n]`` are
canonical components, and by definition of ``\boldsymbol{\varepsilon}``,
``\varepsilon_{ijk}=\det\boldsymbol{A}`` and ``\varepsilon^{lmn}=\det\boldsymbol{B}``.
A matrix and its transpose have the same determinant, and the determinant of a
product is the product of the determinants:

```math
\varepsilon_{ijk}\,\varepsilon^{lmn}
=\det{}^{t}\!\boldsymbol{A}\,\det\boldsymbol{B}
=\det\bigl({}^{t}\!\boldsymbol{A}\,\boldsymbol{B}\bigr) .
```

The entries of ``{}^{t}\!\boldsymbol{A}\,\boldsymbol{B}`` are scalar products of
a basis vector and a dual vector, such as
``\underline{g}_i\cdot\underline{g}^l=\delta_i^l``: this is (ε1).

For (ε2), set ``l=i`` and expand the determinant along its first row, with
``\delta_i^i=3`` and ``\delta_i^m\,\delta_j^i=\delta_j^m``:

```math
\begin{aligned}
\varepsilon_{ijk}\,\varepsilon^{imn}
&=\delta_i^i\bigl(\delta_j^m\delta_k^n-\delta_j^n\delta_k^m\bigr)
-\delta_i^m\bigl(\delta_j^i\delta_k^n-\delta_j^n\delta_k^i\bigr)
+\delta_i^n\bigl(\delta_j^i\delta_k^m-\delta_j^m\delta_k^i\bigr)\\
&=3\bigl(\delta_j^m\delta_k^n-\delta_j^n\delta_k^m\bigr)
-\bigl(\delta_j^m\delta_k^n-\delta_j^n\delta_k^m\bigr)
-\bigl(\delta_j^m\delta_k^n-\delta_j^n\delta_k^m\bigr)
=\delta_j^m\delta_k^n-\delta_j^n\delta_k^m .
\end{aligned}
```

Setting then ``m=j`` gives ``3\,\delta_k^n-\delta_k^n=2\,\delta_k^n``, and
``n=k`` gives ``2\times3=6``.

```@raw html
</details>
```

The same proof holds in any dimension: ``\varepsilon_{i_1\ldots i_d}\,\varepsilon^{j_1\ldots j_d}``
is the ``d\times d`` determinant of the ``\delta_{i_a}^{j_b}``. Expanding along a
row as above, the ``s``-th summation over a pair of indices multiplies by ``s``
and removes one row and one column, so that summing over ``k`` pairs leaves
``k!`` times the determinant of the ``\delta`` of the ``d-k`` remaining pairs. In the plane,
``\varepsilon_{ij}\,\varepsilon^{kl}=\delta_i^k\delta_j^l-\delta_i^l\delta_j^k``,
``\varepsilon_{ij}\,\varepsilon^{il}=\delta_j^l`` and
``\varepsilon_{ij}\,\varepsilon^{ij}=2``.

From (ε2) follow, in dimension 3, the identities used throughout: the double
cross product, the Binet–Cauchy identity, and the relation between a skew
tensor ``\boldsymbol{w}`` and its axial vector ``\underline{\omega}``,

```math
\begin{aligned}
\underline{u}\times(\underline{v}\times\underline{w})
&=(\underline{u}\cdot\underline{w})\,\underline{v}-(\underline{u}\cdot\underline{v})\,\underline{w},\\
(\underline{u}\times\underline{v})\cdot(\underline{w}\times\underline{x})
&=(\underline{u}\cdot\underline{w})(\underline{v}\cdot\underline{x})
-(\underline{u}\cdot\underline{x})(\underline{v}\cdot\underline{w}),\\
\boldsymbol{w}\cdot\underline{a}=\underline{\omega}\times\underline{a}\ \ \forall\,\underline{a}
&\iff\boldsymbol{w}=-\boldsymbol{\varepsilon}\cdot\underline{\omega}
\iff\underline{\omega}=-\tfrac12\,\boldsymbol{\varepsilon}:\boldsymbol{w},
\end{aligned}
```

where ``(\boldsymbol{\varepsilon}\cdot\underline{\omega})_{ik}=\varepsilon_{ikj}\,\omega^j``,
``(\boldsymbol{\varepsilon}:\boldsymbol{w})_p=\varepsilon_{pik}\,w^{ik}`` and
``\boldsymbol{w}`` is skew. With ``\underline{w}=\underline{u}``,
``\underline{x}=\underline{v}``, Binet–Cauchy is Lagrange's identity,
``\|\underline{u}\times\underline{v}\|^2=\|\underline{u}\|^2\|\underline{v}\|^2-(\underline{u}\cdot\underline{v})^2``.

```@raw html
<details class="proof"><summary>Proof</summary>
```

*Double cross product.* The contravariant components of
``\underline{v}\times\underline{w}`` are ``\varepsilon^{klm}\,v_l\,w_m``, and
``\varepsilon_{ijk}=\varepsilon_{kij}`` (a circular permutation is even), so by (ε2)

```math
\bigl(\underline{u}\times(\underline{v}\times\underline{w})\bigr)_i
=\varepsilon_{kij}\,\varepsilon^{klm}\,u^j\,v_l\,w_m
=\bigl(\delta_i^l\delta_j^m-\delta_i^m\delta_j^l\bigr)u^j\,v_l\,w_m
=(u^j w_j)\,v_i-(u^j v_j)\,w_i .
```

*Binet–Cauchy.* In the same way,

```math
(\underline{u}\times\underline{v})\cdot(\underline{w}\times\underline{x})
=\varepsilon_{ijk}\,u^j v^k\,\varepsilon^{ilm}\,w_l\,x_m
=\bigl(\delta_j^l\delta_k^m-\delta_j^m\delta_k^l\bigr)u^j v^k\,w_l\,x_m
=(u^l w_l)(v^m x_m)-(u^m x_m)(v^l w_l) .
```

*Skew tensor.* ``(\underline{\omega}\times\underline{a})_i=\varepsilon_{ijk}\,\omega^j a^k=-\varepsilon_{ikj}\,\omega^j a^k``
for every ``\underline{a}`` means ``w_{ik}=-\varepsilon_{ikj}\,\omega^j``, that is
``\boldsymbol{w}=-\boldsymbol{\varepsilon}\cdot\underline{\omega}``, which is skew.
Conversely, with ``w^{ik}=-\varepsilon^{ikj}\,\omega_j`` and (ε2),
``\varepsilon_{pik}\,w^{ik}=-\varepsilon_{ikp}\,\varepsilon^{ikj}\,\omega_j=-2\,\delta_p^j\,\omega_j=-2\,\omega_p``.
A skew ``\boldsymbol{w}`` has three independent components, as many as
``\underline{\omega}``, so every skew tensor is of this form.

```@raw html
</details>
```

### The Gram determinant

The Gram matrix of ``k`` vectors is that of their scalar products,
``G_{ij}=\underline{u}_i\cdot\underline{u}_j``, and its determinant is the square
of the ``k``-dimensional volume they span. For ``k=d``, with ``U=[u_k^{\,i}]`` the
matrix of the contravariant components and ``\boldsymbol{g}`` the metric of the
basis, ``G={}^{t}U\,\boldsymbol{g}\,U``; the metric is ``{}^{t}E\,E``, ``E`` the
matrix of the canonical components of the basis vectors, of determinant ``V``, so

```math
\det G=V^2\,(\det U)^2=[\underline{u}_1,\ldots,\underline{u}_d]^2 .
```

For ``k=d-1``, the family ``(\underline{u}_1,\ldots,\underline{u}_{d-1},\underline{c})``
has the Gram matrix of the ``\underline{u}_k`` bordered by ``\underline{c}\cdot\underline{c}``,
``\underline{c}`` being orthogonal to them, and the mixed product
``\underline{c}\cdot\underline{c}``; the case ``k=d`` gives
``\det G\;(\underline{c}\cdot\underline{c})=(\underline{c}\cdot\underline{c})^2``, hence

```math
\|\times(\underline{u}_1,\ldots,\underline{u}_{d-1})\|^2=\det\bigl[\underline{u}_i\cdot\underline{u}_j\bigr]_{i,j<d}
```

when ``\underline{c}\ne\underline{0}``, both sides vanishing otherwise (the
``\underline{u}_k`` are then dependent). In dimension 3 it is Lagrange's identity,
``\|\underline{u}\times\underline{v}\|^2=\|\underline{u}\|^2\|\underline{v}\|^2-(\underline{u}\cdot\underline{v})^2``.
[`gram_determinant`](@ref api-cross) computes ``\det G`` for any ``k``.

## Identities

The following hold for order-2 ``\boldsymbol{a},\boldsymbol{b},\boldsymbol{c},\boldsymbol{d}``
and are what allow the structured types to compute products and inverses in
closed form rather than by expanding 81 components:

```math
\begin{aligned}
&(\boldsymbol{a}\boxtimes\boldsymbol{b}):(\boldsymbol{c}\boxtimes\boldsymbol{d})
 =(\boldsymbol{a}\cdot\boldsymbol{c})\boxtimes(\boldsymbol{b}\cdot\boldsymbol{d})
 &&\text{(a)}\\[2pt]
&(\boldsymbol{a}\boxtimes\boldsymbol{b}):\boldsymbol{c}
 =\boldsymbol{a}\cdot\boldsymbol{c}\cdot{}^{t}\boldsymbol{b}
 &&\text{(b)}\\[2pt]
&(\boldsymbol{a}\stackrel{s}{\boxtimes}\boldsymbol{b}):\boldsymbol{c}
 =\frac{\boldsymbol{a}\cdot\boldsymbol{c}\cdot{}^{t}\boldsymbol{b}
       +\boldsymbol{a}\cdot{}^{t}\boldsymbol{c}\cdot{}^{t}\boldsymbol{b}}{2}
 &&\text{(c)}\\[2pt]
&(\boldsymbol{a}\otimes\boldsymbol{b}):(\boldsymbol{c}\otimes\boldsymbol{d})
 =(\boldsymbol{b}:\boldsymbol{c})\;\boldsymbol{a}\otimes\boldsymbol{d}
 &&\text{(d)}\\[2pt]
&(\boldsymbol{a}\boxtimes\boldsymbol{b})^{-1}
 =\boldsymbol{a}^{-1}\boxtimes\boldsymbol{b}^{-1}
 &&\text{(e)}
\end{aligned}
```

(b) and (c) are the actions that define the box products above. (a) follows
from them, since
``\bigl((\boldsymbol{a}\boxtimes\boldsymbol{b}):(\boldsymbol{c}\boxtimes\boldsymbol{d})\bigr):\boldsymbol{x}=\boldsymbol{a}\cdot\boldsymbol{c}\cdot\boldsymbol{x}\cdot{}^{t}\boldsymbol{d}\cdot{}^{t}\boldsymbol{b}=\boldsymbol{a}\cdot\boldsymbol{c}\cdot\boldsymbol{x}\cdot{}^{t}(\boldsymbol{b}\cdot\boldsymbol{d})``
for every ``\boldsymbol{x}``, and (e) from (a) with
``\boldsymbol{c}=\boldsymbol{a}^{-1}``, ``\boldsymbol{d}=\boldsymbol{b}^{-1}``,
which gives ``\boldsymbol{1}\boxtimes\boldsymbol{1}=\mathbb{1}``. (d) reads
``a^{ij}\,b_{kl}\,c^{kl}\,d^{mn}`` in components.

!!! warning "The symmetrized box product does not invert termwise"
    Identity (e) has **no counterpart** for ``\stackrel{s}{\boxtimes}``:

    ```math
    (\boldsymbol{a}\stackrel{s}{\boxtimes}\boldsymbol{b})^{-1}
    \neq\boldsymbol{a}^{-1}\stackrel{s}{\boxtimes}\boldsymbol{b}^{-1}
    \quad\text{in general.}
    ```

    Equality requires ``\boldsymbol{a}`` and ``\boldsymbol{b}`` to be
    **proportional**, ``\boldsymbol{b}=\alpha\,\boldsymbol{a}``, in which case
    the scalar cancels between the two factors. Commuting is *not* enough: two
    distinct diagonal tensors commute, yet their symmetrized box product still
    fails to invert termwise. Nor does taking ``\boldsymbol{b}=\boldsymbol{1}``
    help.

    This is why inversion is implemented per symmetry class — closed forms on
    the ``(\alpha,\beta)`` pair, on the Walpole triplet, or on the orthotropic
    block — rather than through one generic formula.

Note also that ``\mathbb{I}`` inverts and acts as an identity only on
**symmetric** order-2 tensors: ``\mathbb{I}:\boldsymbol{a}`` is the symmetric
part of ``\boldsymbol{a}``, whereas ``\mathbb{1}:\boldsymbol{a}=\boldsymbol{a}``
for every ``\boldsymbol{a}``.

## Symbolic and numerical evaluation

All of the above is implemented once, generically, on `AbstractArray`s of any
order, and therefore applies unchanged to `Float64`,
`ForwardDiff.Dual`, `SymPyPythonCall.Sym` and `Symbolics.Num` element types. The
structured types ([`TensISO`](@ref), [`TensTI`](@ref), [`TensOrtho`](@ref))
override the generic method with closed forms whenever the result stays in the
class — see [Structured tensors](@ref man-structured).
