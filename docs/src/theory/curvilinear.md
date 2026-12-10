# [Curvilinear differential calculus](@id th-curvilinear)

!!! tip "See also"
    **Theory**: [Classical coordinate systems](@ref th-predefined-systems) · [Bases and variance](@ref th-bases-variance) · [Spheroidal coordinates](@ref th-spheroidal) · [Ellipsoidal coordinates](@ref th-ellipsoidal) · [Toroidal coordinates](@ref th-toroidal) · [Toroidal functions](@ref th-toroidal-harmonics)

    **Manual**: [Charts, coordinate systems and surfaces](@ref man-coordinates-overview) · [Coordinate systems (symbolic)](@ref man-coorsystems) · [Coordinate systems (numerical)](@ref man-coorsystems-num) · [Charts and coordinate conversions](@ref man-charts) · [Toroidal functions](@ref man-toroidal-harmonics)

    **Tutorials**: [Differential operators, symbolically](@ref tut-symbolic-operators) · [Christoffel symbols](@ref tut-christoffel) · [Differential operators, numerically](@ref tut-numerical-operators) · [Classical identities of the differential operators](@ref tut-operator-identities) · [The operators in the classical systems](@ref tut-operators-catalog) · [Oblique coordinates](@ref tut-oblique-coordinates) · [Bases, variance and the metric](@ref tut-bases-variance) · [The spheroid in spheroidal coordinates](@ref tut-spheroidal-appendix) · [Ellipsoidal coordinates](@ref tut-ellipsoidal) · [An insulating torus in a uniform flux](@ref tut-insulating-torus)

A coordinate system is built in four steps: a position vector as a function of
the coordinates, its derivatives (the natural basis), their norms and
directions (the Lamé coefficients and the normalized basis), and the rate at
which the basis turns (the Christoffel symbols). The differential operators
follow. This page defines each step and says how `TensND` carries it out,
symbolically (`src/coorsystems.jl`) or by automatic differentiation
(`src/coorsystems_num.jl`); the systems it predefines are on the next three
pages, [Classical coordinate systems](@ref th-predefined-systems),
[Spheroidal coordinates](@ref th-spheroidal) and
[Ellipsoidal coordinates](@ref th-ellipsoidal). A classical treatment of the
underlying tensor analysis is [simmonds1994](@citet).

## Chart, natural basis, metric

A coordinate system is a map ``\underline{OM}(q^1,\ldots,q^d)`` from a chart onto
``\mathbb{R}^d``. Its **natural basis** is the coordinate frame

```math
\underline{a}_i=\frac{\partial\underline{OM}}{\partial q^i},
```

with the dual basis ``\underline{a}^i`` and the metric
``g_{ij}=\underline{a}_i\cdot\underline{a}_j`` of
[Bases and variance](@ref th-bases-variance). Everything on that page applies
here verbatim; a coordinate system is a basis that varies from point to point.

## Lamé coefficients and the normalized basis

The natural vectors are generally neither unit nor orthogonal. Their norms are
the **Lamé coefficients**

```math
\chi_i=\|\underline{a}_i\|,
\qquad
\underline{e}_i=\frac{\underline{a}_i}{\chi_i}
\quad\text{(no summation)},
```

and ``(\underline{e}_i)`` is the **normalized basis** — the frame in which
physical components are read. For an *orthogonal* system the metric is
``g_{ij}=\mathrm{diag}(\chi_i^2)``, the dual vectors are
``\underline{a}^i=\underline{a}_i/\chi_i^2``, and the line element is

```math
\mathrm{d}s^2=\sum_i\chi_i^2\,(\mathrm{d}q^i)^2 .
```

`TensND` stores both bases: [`natural_basis`](@ref) and
[`normalized_basis`](@ref), with [`natural_vectors`](@ref) and [`unit_vectors`](@ref) for
individual vectors and [`lame_coefficients`](@ref) for the ``\chi_i``.

## Christoffel symbols

The natural basis varies, and the rate at which it does is the connection:

```math
\frac{\partial\underline{a}_j}{\partial q^i}
=\Gamma^k_{ij}\,\underline{a}_k
\qquad\Longleftrightarrow\qquad
\Gamma^k_{ij}=\frac{\partial\underline{a}_j}{\partial q^i}\cdot\underline{a}^k .
```

They are symmetric in ``(i,j)`` because
``\partial_i\partial_j\underline{OM}=\partial_j\partial_i\underline{OM}``. The
**covariant derivative** of a vector field follows,

```math
\nabla_i v^k=\partial_i v^k+\Gamma^k_{ij}v^j ,
```

and it is the ``\Gamma`` terms — not the partial derivatives — that make a
divergence in spherical coordinates differ from a sum of derivatives.

The symbols of the classical systems are listed in
[Classical coordinate systems](@ref th-predefined-systems); all those of the
Cartesian system vanish, which is the definition of a Cartesian chart.

!!! note "Storage convention"
    [`christoffel`](@ref) returns a ``d\times d\times d`` array indexed
    ``\Gamma[i,j,k]=\Gamma^k_{ij}``: the **contravariant index is last**. The
    same convention is used by the `Γ_func` closure of
    the pointwise [`CoordinateSystem`](@ref).

## The operators

`TensND` defines the differential operators intrinsically, as sums over the
chart directions:

| Operator | Definition | Order |
| :------- | :--------- | :---- |
| [`grad`](@ref) | ``\displaystyle\sum_i\partial_i t\otimes\underline{a}^i`` | ``+1`` |
| [`symgrad`](@ref) | ``\displaystyle\sum_i\partial_i t\stackrel{s}{\otimes}\underline{a}^i`` | ``+1`` |
| [`skewgrad`](@ref) | ``\tfrac12\bigl(\mathrm{grad}\,\underline{v}-(\mathrm{grad}\,\underline{v})^{\!T}\bigr)`` | ``+1`` |
| [`divergence`](@ref) | ``\displaystyle\sum_i\partial_i t\cdot\underline{a}^i`` | ``-1`` |
| [`curl`](@ref) | ``-\boldsymbol{\varepsilon}:\mathrm{grad}\,\underline{v}`` | ``0`` (``-1`` in the plane) |
| [`laplacian`](@ref) | ``\mathrm{div}\circ\mathrm{grad}`` | ``0`` |
| [`hess`](@ref) | ``\mathrm{grad}\circ\mathrm{grad}`` | ``+2`` |

Here ``\partial_i t`` is the *full* derivative of the tensor field, basis
included — which is where the Christoffel symbols enter.

!!! warning "Index placement is a convention, and this is the one"
    ``\underline{a}^i`` is appended **on the right**, so for a vector field

    ```math
    (\mathrm{grad}\,\underline{v})_{ij}=\partial_j v_i ,
    ```

    and `divergence` contracts the **last** index,

    ```math
    (\mathrm{div}\,\boldsymbol{\sigma})_i=\partial_j\sigma_{ij} .
    ```

    A library using the opposite convention differs by a transpose. The choice
    here is what makes ``\Delta=\mathrm{div}\circ\mathrm{grad}``
    correct as written. For a symmetric field the distinction is immaterial; for
    a general order-2 field it is not, and it is pinned by a test
    ([Testing and conventions](@ref dev-testing)).

Note also that `symgrad` is a primitive, not `(grad + transpose)/2` — applied to
a displacement field it is directly the linearized strain tensor. Its
complement `skewgrad`, the skew part of the gradient, is the tensor of
infinitesimal rotation, and the curl, defined from it below, is the vector of
that rotation.

## [The curl](@id th-curl)

The curl is defined from the skew part of the gradient of a vector field
``\underline{v}``,

```math
\boldsymbol{w}=\tfrac12\bigl(\mathrm{grad}\,\underline{v}-(\mathrm{grad}\,\underline{v})^{\!T}\bigr) .
```

```@raw html
<div class="index-form">
```

```math
w_{ij}=\tfrac12\bigl(\partial_jv_i-\partial_iv_j\bigr)
\quad\text{(orthonormal basis)} .
```

```@raw html
</div>
```

In dimension 3, a skew tensor has three independent components and acts as a
cross product: there is a single vector ``\underline{\omega}`` such that
``\boldsymbol{w}\cdot\underline{a}=\underline{\omega}\times\underline{a}``
for every ``\underline{a}``, its **axial vector**,
``\underline{\omega}=-\tfrac12\,\boldsymbol{\varepsilon}:\boldsymbol{w}``, where
``\boldsymbol{\varepsilon}`` is the Levi-Civita tensor and
``(\boldsymbol{\varepsilon}:\boldsymbol{w})_p=\varepsilon_{pik}\,w^{ik}``
([Products of two Levi-Civita tensors](@ref th-levi-civita-products) gives the
proof). The curl is twice this vector; since ``\boldsymbol{\varepsilon}``
contracts to zero with a symmetric tensor, the symmetric part of the gradient
may be kept:

```math
\underline{\mathrm{curl}}\,\underline{v}
=2\,\underline{\omega}
=-\boldsymbol{\varepsilon}:\mathrm{grad}\,\underline{v},
\qquad
\bigl(\mathrm{grad}\,\underline{v}-(\mathrm{grad}\,\underline{v})^{\!T}\bigr)\cdot\underline{a}
=\underline{\mathrm{curl}}\,\underline{v}\times\underline{a} .
```

In an orthonormal direct basis it reads
``(\underline{\mathrm{curl}}\,\underline{v})_p=\varepsilon_{pki}\,\partial_kv_i``,
that is ``(\partial_2v_3-\partial_3v_2,\ \partial_3v_1-\partial_1v_3,\ \partial_1v_2-\partial_2v_1)``.

### [Identities of the curl](@id th-curl-identities)

For scalar fields ``\varphi``, ``\psi`` and vector fields ``\underline{u}``,
``\underline{v}`` of the space of dimension 3,

```math
\begin{aligned}
&\underline{\mathrm{curl}}\,\underline{\mathrm{grad}}\,\psi=\underline{0},
\qquad
\mathrm{div}\,\underline{\mathrm{curl}}\,\underline{v}=0,
&&\text{(c1)}\\[2pt]
&\underline{\mathrm{curl}}(\varphi\,\underline{u})
=\underline{\mathrm{grad}}\,\varphi\times\underline{u}+\varphi\,\underline{\mathrm{curl}}\,\underline{u},
&&\text{(c2)}\\
&\underline{\mathrm{curl}}(\varphi\,\underline{\mathrm{grad}}\,\psi)
=\underline{\mathrm{grad}}\,\varphi\times\underline{\mathrm{grad}}\,\psi,
&&\\[2pt]
&\underline{\mathrm{curl}}\,\underline{\mathrm{curl}}\,\underline{v}
=\underline{\mathrm{grad}}\,\mathrm{div}\,\underline{v}-\Delta\underline{v},
&&\text{(c3)}\\[2pt]
&\mathrm{div}(\underline{u}\times\underline{v})
=\underline{v}\cdot\underline{\mathrm{curl}}\,\underline{u}-\underline{u}\cdot\underline{\mathrm{curl}}\,\underline{v},
&&\text{(c4)}\\[2pt]
&\underline{\mathrm{curl}}(\underline{u}\times\underline{v})
=\underline{u}\,\mathrm{div}\,\underline{v}-\underline{v}\,\mathrm{div}\,\underline{u}
&&\text{(c5)}\\
&\qquad+\mathrm{grad}\,\underline{u}\cdot\underline{v}-\mathrm{grad}\,\underline{v}\cdot\underline{u},
&&\\[2pt]
&\underline{\mathrm{grad}}(\underline{u}\cdot\underline{v})
=(\mathrm{grad}\,\underline{u})^{\!T}\cdot\underline{v}+(\mathrm{grad}\,\underline{v})^{\!T}\cdot\underline{u}
&&\text{(c6)}\\
&\qquad=\underline{u}\times\underline{\mathrm{curl}}\,\underline{v}+\underline{v}\times\underline{\mathrm{curl}}\,\underline{u}
+\mathrm{grad}\,\underline{u}\cdot\underline{v}+\mathrm{grad}\,\underline{v}\cdot\underline{u},
&&
\end{aligned}
```

``\Delta\underline{v}=\mathrm{div}\,\mathrm{grad}\,\underline{v}`` being the
Laplacian of a vector field. (c3) is the form of the Laplacian that splits a
field into an irrotational and a solenoidal part; (c2) is what the next
subsection uses to compute the curl on any chart. The tutorial
[Classical identities of the differential operators](@ref tut-operator-identities)
checks each of them symbolically on cylindrical, spherical and non-orthogonal
charts.

```@raw html
<details class="proof"><summary>Proof</summary>
```

Both sides of each identity are fields defined without reference to a basis,
so it is enough to prove it in one frame. In a Cartesian frame, orthonormal
and direct, the basis does not vary: the components of a derivative are the
derivatives of the components, upper and lower indices coincide, and
``\varepsilon_{ijk}=\bar{\varepsilon}_{ijk}`` is constant
([The permutation symbol and the Levi-Civita tensor](@ref th-levi-civita)).
There ``(\underline{a}\times\underline{b})_p=\varepsilon_{pki}\,a_k\,b_i``,
``(\underline{\mathrm{curl}}\,\underline{v})_p=\varepsilon_{pki}\,\partial_kv_i``,
``(\mathrm{grad}\,\underline{u}\cdot\underline{v})_p=v_n\,\partial_nu_p``, and the
products of two ``\varepsilon`` reduce by (ε2) of
[Products of two Levi-Civita tensors](@ref th-levi-civita-products).

*(c1).* ``\varepsilon_{pki}\,\partial_k\partial_i\psi`` and
``\partial_p(\varepsilon_{pki}\,\partial_kv_i)=\varepsilon_{pki}\,\partial_p\partial_kv_i``
contract ``\varepsilon``, skew in two indices, with second derivatives,
symmetric in the same two: both vanish.

*(c2).* ``\varepsilon_{pki}\,\partial_k(\varphi\,u_i)=\varepsilon_{pki}\,(\partial_k\varphi)\,u_i+\varphi\,\varepsilon_{pki}\,\partial_ku_i``;
the second form follows with ``\underline{u}=\underline{\mathrm{grad}}\,\psi`` and (c1).

*(c3).* With ``\varepsilon_{pki}=\varepsilon_{ipk}``,

```math
\varepsilon_{pki}\,\partial_k\bigl(\varepsilon_{imn}\,\partial_mv_n\bigr)
=\bigl(\delta_{pm}\delta_{kn}-\delta_{pn}\delta_{km}\bigr)\partial_k\partial_mv_n
=\partial_p\partial_kv_k-\partial_k\partial_kv_p .
```

*(c4).* ``\partial_i(\varepsilon_{ijk}\,u_jv_k)=v_k\,\varepsilon_{kij}\,\partial_iu_j-u_j\,\varepsilon_{jik}\,\partial_iv_k``,
the second term by the exchange of ``i`` and ``j`` in ``\varepsilon``.

*(c5).* As for (c3),

```math
\varepsilon_{pki}\,\partial_k\bigl(\varepsilon_{imn}\,u_mv_n\bigr)
=\partial_n(u_pv_n)-\partial_m(u_mv_p)
=u_p\,\partial_nv_n+v_n\,\partial_nu_p-v_p\,\partial_mu_m-u_m\,\partial_mv_p .
```

*(c6).* ``\partial_p(u_qv_q)=v_q\,\partial_pu_q+u_q\,\partial_pv_q`` is the first
form. For the second,

```math
\begin{aligned}
(\underline{v}\times\underline{\mathrm{curl}}\,\underline{u})_p
&=\varepsilon_{rpq}\,\varepsilon_{rkl}\,v_q\,\partial_ku_l\\
&=\bigl(\delta_{pk}\delta_{ql}-\delta_{pl}\delta_{qk}\bigr)v_q\,\partial_ku_l
=v_q\,\partial_pu_q-v_q\,\partial_qu_p ,
\end{aligned}
```

that is ``(\mathrm{grad}\,\underline{u})^{\!T}\cdot\underline{v}=\underline{v}\times\underline{\mathrm{curl}}\,\underline{u}+\mathrm{grad}\,\underline{u}\cdot\underline{v}``,
and likewise with ``\underline{u}`` and ``\underline{v}`` exchanged.

```@raw html
</details>
```

### [On a chart, without the Christoffel symbols](@id th-curl-on-a-chart)

The dual vectors are the gradients of the coordinates,
``\underline{a}^k=\underline{\mathrm{grad}}\,q^k``, since
``\underline{a}_i\cdot\underline{\mathrm{grad}}\,q^k=\partial q^k/\partial q^i=\delta_i^k``.
Written with its covariant components ``v_k=\underline{v}\cdot\underline{a}_k``,
``\underline{v}=v_k\,\underline{\mathrm{grad}}\,q^k`` is a sum of fields of the
second form of (c2), so

```math
\underline{\mathrm{curl}}\,\underline{v}
=\underline{\mathrm{grad}}\,v_k\times\underline{a}^k
=\partial_iv_k\;\underline{a}^i\times\underline{a}^k .
```

In the natural basis the Levi-Civita tensor has the contravariant components
``\varepsilon^{ikp}=\bar{\varepsilon}_{ikp}/J``, where ``\bar{\varepsilon}`` is the
permutation symbol and

```math
J=\det\bigl[\underline{a}_1\ \underline{a}_2\ \underline{a}_3\bigr]
```

the signed volume of the natural basis, so that
``\underline{a}^i\times\underline{a}^k=\varepsilon^{ikp}\,\underline{a}_p`` and

```math
(\underline{\mathrm{curl}}\,\underline{v})^p
=\frac{1}{J}\,\bar{\varepsilon}_{pik}\,\partial_iv_k .
```

Only plain derivatives of the covariant components enter: no Christoffel
symbol, whatever the chart, orthogonal or not. This is how [`curl`](@ref)
computes it, then writes the result in the basis and with the variance of the
field it was given. ``J`` is positive for a direct frame and negative for an
inverse one: the predefined systems carry it in closed form
(``J=\chi_1\chi_2\chi_3`` for all but the ellipsoidal system, whose frame
``(\underline{e}_\rho,\underline{e}_\mu,\underline{e}_\nu)`` is inverse, so that
``J=-\chi_1\chi_2\chi_3``); for a system built from its position vector it is the
determinant of the natural basis. The pointwise systems take
``J=\det\boldsymbol{R}\,\chi_1\chi_2\chi_3``, ``\boldsymbol{R}`` the matrix of the
normalized basis at the point.

### In the plane

In dimension 2, ``\boldsymbol{\varepsilon}`` has two indices,
``\bar{\varepsilon}_{12}=-\bar{\varepsilon}_{21}=1``, and the same definition gives a
number, the component normal to the plane of the curl of the field extended
independently of ``x_3``:

```math
\mathrm{curl}\underline{v}=-\boldsymbol{\varepsilon}:\mathrm{grad}\,\underline{v}
=\frac{1}{J}\bigl(\partial_1v_2-\partial_2v_1\bigr),
\qquad
J=\det\bigl[\underline{a}_1\ \underline{a}_2\bigr] .
```

Beyond dimension 3 a skew tensor has more components than a vector, and the
curl is not a vector: `curl` refuses, while [`skewgrad`](@ref) holds in any
dimension.

## [Orthogonal systems](@id th-orthogonal-operators)

When the natural vectors are mutually orthogonal, as in every predefined
system, the operators only involve the Lamé coefficients. For a scalar field
``f`` and a vector field ``\underline{v}=\sum_iv_{\langle i\rangle}\,\underline{e}_i``
of physical components ``v_{\langle i\rangle}``,

```math
\underline{\mathrm{grad}}\,f=\sum_i\frac{1}{\chi_i}\,\frac{\partial f}{\partial q^i}\,\underline{e}_i,
\qquad
\mathrm{div}\,\underline{v}=\frac{1}{J}\sum_i\frac{\partial}{\partial q^i}\Bigl(\frac{J}{\chi_i}\,v_{\langle i\rangle}\Bigr),
\qquad
\Delta f=\frac{1}{J}\sum_i\frac{\partial}{\partial q^i}\Bigl(\frac{J}{\chi_i^2}\,\frac{\partial f}{\partial q^i}\Bigr),
```

where ``J=\prod_i\chi_i`` is the Jacobian of the chart, so that the volume
element is ``\mathrm{d}\Omega=J\,\mathrm{d}q^1\cdots\mathrm{d}q^d``.

```@raw html
<details class="proof"><summary>Proof</summary>
```

*Gradient.* The metric is ``g_{ij}=\mathrm{diag}(\chi_i^2)``, so
``\underline{a}^i=\underline{a}_i/\chi_i^2=\underline{e}_i/\chi_i``, and the
definition ``\underline{\mathrm{grad}}\,f=\partial_if\;\underline{a}^i`` in the
table of the operators above is the first formula.

*Divergence, on any chart.* Write the field with its contravariant
components, ``\underline{v}=v^k\,\underline{a}_k``. By the definition of the
Christoffel symbols,

```math
\partial_i\underline{v}=\partial_iv^k\,\underline{a}_k+v^j\,\partial_i\underline{a}_j
=\bigl(\partial_iv^k+\Gamma^k_{ij}\,v^j\bigr)\,\underline{a}_k ,
\qquad
\mathrm{div}\,\underline{v}=\partial_i\underline{v}\cdot\underline{a}^i
=\partial_kv^k+\Gamma^k_{kj}\,v^j .
```

The contracted symbol is a derivative of ``g=\det[g_{ij}]``. Differentiating
``g_{kl}=\underline{a}_k\cdot\underline{a}_l``,

```math
\partial_jg_{kl}=\partial_j\underline{a}_k\cdot\underline{a}_l+\underline{a}_k\cdot\partial_j\underline{a}_l
=\Gamma^m_{jk}\,g_{ml}+\Gamma^m_{jl}\,g_{km} ,
```

and the derivative of a determinant, ``\partial_j\ln g=g^{kl}\,\partial_jg_{kl}``
(Jacobi's formula), gives
``\partial_j\ln g=\Gamma^m_{jk}\,\delta_m^k+\Gamma^m_{jl}\,\delta_m^l=2\,\Gamma^k_{jk}``.
With the symmetry ``\Gamma^k_{kj}=\Gamma^k_{jk}``,
``\Gamma^k_{kj}=\partial_j\ln\sqrt{g}``, hence

```math
\mathrm{div}\,\underline{v}=\partial_kv^k+v^j\,\partial_j\ln\sqrt{g}
=\frac{1}{\sqrt{g}}\,\partial_k\bigl(\sqrt{g}\,v^k\bigr) .
```

*Divergence, orthogonal chart.* There ``\sqrt{g}=\prod_i\chi_i=J`` and
``v^k\,\underline{a}_k=v^k\chi_k\,\underline{e}_k``, so that
``v^k=v_{\langle k\rangle}/\chi_k``: this is the second formula.

*Laplacian.* ``\Delta f=\mathrm{div}(\underline{\mathrm{grad}}\,f)``, and the
physical components of ``\underline{\mathrm{grad}}\,f`` are
``\chi_i^{-1}\,\partial_if``: the divergence formula with
``v_{\langle i\rangle}=\chi_i^{-1}\,\partial_if`` is the third.

```@raw html
</details>
```

The divergence formula also reads as a balance on the cell
``\mathrm{d}q^1\cdots\mathrm{d}q^d``: the face normal to ``\underline{e}_i`` has
the area ``(J/\chi_i)\prod_{j\ne i}\mathrm{d}q^j``, the flux of
``\underline{v}`` through the faces is its divergence times the volume of the
cell. The pages on the predefined systems write these three formulas out.

In dimension 3, with ``J=s\,\chi_1\chi_2\chi_3`` (``s=\pm1`` the orientation of
the frame), the curl of [The curl](@ref th-curl) has the physical components

```math
(\underline{\mathrm{curl}}\,\underline{v})_{\langle 1\rangle}
=\frac{s}{\chi_2\chi_3}\Bigl(\frac{\partial(\chi_3v_{\langle 3\rangle})}{\partial q^2}
-\frac{\partial(\chi_2v_{\langle 2\rangle})}{\partial q^3}\Bigr)
```

and the two others by circular permutation of ``(1,2,3)``.

```@raw html
<details class="proof"><summary>Proof</summary>
```

[On a chart, without the Christoffel symbols](@ref th-curl-on-a-chart) gives,
on any chart, ``(\underline{\mathrm{curl}}\,\underline{v})^p
=J^{-1}\,\bar{\varepsilon}_{pik}\,\partial_iv_k`` with the covariant components
``v_k=\underline{v}\cdot\underline{a}_k`` and
``J=\det[\underline{a}_1\ \underline{a}_2\ \underline{a}_3]``. On an orthogonal
chart ``\underline{a}_k=\chi_k\,\underline{e}_k``, so
``J=\det[\underline{e}_1\ \underline{e}_2\ \underline{e}_3]\,\chi_1\chi_2\chi_3=s\,\chi_1\chi_2\chi_3``
and ``v_k=\chi_k\,v_{\langle k\rangle}``; a physical component is
``\chi_p`` times the contravariant one. For ``p=1``,

```math
(\underline{\mathrm{curl}}\,\underline{v})_{\langle 1\rangle}
=\chi_1\,(\underline{\mathrm{curl}}\,\underline{v})^1
=\frac{\chi_1}{s\,\chi_1\chi_2\chi_3}\,\bigl(\partial_2v_3-\partial_3v_2\bigr) ,
```

which is the formula, since ``1/s=s``. The divergence and the Laplacian do not
see ``s``: ``J`` enters them as a ratio.

```@raw html
</details>
```

## [Oblique coordinates](@id th-oblique-coordinates)

When the natural vectors are not orthogonal, the dual vectors are no longer
proportional to them, and the operators involve the full metric. The
definitions of the table above do not change; what changes is how they are
written in components.

### Oblique Cartesian coordinates

Take ``d`` constant vectors ``\underline{a}_i``, independent but not orthogonal,
and the coordinates ``x^i`` of a point along them,

```math
\underline{OM}=x^i\,\underline{a}_i ,
\qquad
g_{ij}=\underline{a}_i\cdot\underline{a}_j ,
\qquad
\underline{a}^i=g^{ij}\,\underline{a}_j .
```

The natural basis is ``(\underline{a}_i)`` at every point: the Christoffel
symbols vanish, the chart is Cartesian in the sense above, and only the metric
distinguishes it from an orthonormal frame. With a field written in the natural
basis, ``\underline{v}=v^i\,\underline{a}_i`` and
``\boldsymbol{\sigma}=\sigma^{ij}\,\underline{a}_i\otimes\underline{a}_j``, the
table gives

```math
\underline{\mathrm{grad}}\,f=\partial_if\;\underline{a}^i ,
\qquad
\mathrm{grad}\,\underline{v}=\partial_jv^i\;\underline{a}_i\otimes\underline{a}^j ,
\qquad
\mathrm{div}\,\underline{v}=\partial_iv^i ,
\qquad
\underline{\mathrm{div}}\,\boldsymbol{\sigma}=\partial_j\sigma^{ij}\;\underline{a}_i ,
```

and, since ``\underline{a}^j\cdot\underline{a}^i=g^{ij}``,

```math
\Delta f=\mathrm{div}\bigl(\partial_jf\;\underline{a}^j\bigr)
=\partial_i\partial_jf\;\underline{a}^j\cdot\underline{a}^i
=g^{ij}\,\partial_i\partial_jf .
```

The covariant components of the gradient are the plain derivatives
``\partial_if``, its contravariant ones ``g^{ij}\partial_jf``: the two differ as
soon as the axes are oblique. In dimension 3 the curl is that of
[On a chart, without the Christoffel symbols](@ref th-curl-on-a-chart),
``(\underline{\mathrm{curl}}\,\underline{v})^p=\bar{\varepsilon}_{pik}\,\partial_iv_k/J``,
with the covariant components ``v_k=g_{kj}v^j`` and the constant
``J=\det[\underline{a}_1\ \underline{a}_2\ \underline{a}_3]``. The gradients,
the divergences and the Laplacian above are those that
[Salencon2001](@citet) lists for general Cartesian coordinates (Appendix II,
§2, pp. 744–745). `CoordinateSystem(OM, coords)` builds the system from
``\underline{OM}`` alone, as for any chart; the tutorial
[Oblique coordinates](@ref tut-oblique-coordinates) checks each formula.

### Curved oblique charts

On a chart whose natural vectors are neither constant nor orthogonal, the
Christoffel symbols are those of the metric,

```math
\Gamma^k_{ij}=\tfrac12\,g^{kl}\bigl(\partial_ig_{jl}+\partial_jg_{il}-\partial_lg_{ij}\bigr) ,
```

as follows from ``\partial_ig_{jl}=\partial_i\underline{a}_j\cdot\underline{a}_l
+\underline{a}_j\cdot\partial_i\underline{a}_l`` and the symmetry
``\partial_i\underline{a}_j=\partial_j\underline{a}_i``. Contracting ``k`` with
``i`` leaves ``\Gamma^i_{ik}=\tfrac12\,g^{il}\partial_kg_{il}``, which is
``\tfrac12\,\partial_k\ln\det[g_{ij}]`` by the derivative of a determinant,
``\partial\ln\det g=g^{il}\,\partial g_{il}``. Since ``\det[g_{ij}]=J^2``, with
``J=\det[\underline{a}_1\cdots\underline{a}_d]``,

```math
\mathrm{div}\,\underline{v}=\partial_iv^i+\Gamma^i_{ik}\,v^k
=\frac{1}{J}\,\partial_i\bigl(J\,v^i\bigr),
\qquad
\Delta f=\frac{1}{J}\,\partial_i\bigl(J\,g^{ij}\,\partial_jf\bigr),
```

the second being the first applied to ``v^i=g^{ij}\partial_jf``. These reduce
to the formulas of [Orthogonal systems](@ref th-orthogonal-operators) when
``g^{ij}=\delta^{ij}/\chi_i^2`` and ``v^i=v_{\langle i\rangle}/\chi_i``.

Both geometries of `TensND` handle such a chart. The exact one works in the
natural basis with the metric it computes. The pointwise one reads and returns
the components of a field on the unit vectors ``\underline{e}_i``, contravariant,
``v^{\langle i\rangle}=\chi_i\,v^i``. The derivative ``\nabla_jv^i`` gives the
components ``\chi_i\nabla_jv^i/\chi_j`` of the gradient on
``\underline{e}_i\otimes\underline{e}^j``, covariant in their last index, since
the dual vectors of the normalized basis are
``\underline{e}^j=\chi_j\,\underline{a}^j``; the last index is then raised with
the metric ``\hat{g}^{jk}=\underline{e}^j\cdot\underline{e}^k`` of that basis,
so that every operator returns contravariant components again. On an orthogonal
chart ``\hat{g}^{jk}=\delta^{jk}`` and the step is skipped: the predefined
systems keep their orthonormal frame, a system built by
`CoordinateSystem(OM_func, dim)` takes the general one.

## Building a coordinate system

`TensND` builds a system from what is known about it, by one of four routes.

| Given | Constructor | Computed |
| :---- | :---------- | :------- |
| nothing: a predefined system | [`coorsys_spherical`](@ref)`()`, [`coorsys_spheroidal`](@ref)`()`, [`coorsys_ellipsoidal`](@ref)`()`, … | — |
| ``\underline{OM}``, the normalized basis and the ``\chi_i`` in closed form | `CoordinateSystem(OM, coords, ℬ, χ)` | ``\Gamma`` |
| ``\underline{OM}`` alone, as an expression | `CoordinateSystem(OM, coords)` | ``\underline{a}_i``, ``\chi_i``, ``\underline{e}_i``, ``\Gamma`` |
| ``\underline{OM}`` alone, as a function | `CoordinateSystem(OM_func, dim)` | the same, at each point, by automatic differentiation, for an orthogonal chart or not |

The first three return an exact system, whose operators return expressions;
the last one a pointwise system, whose operators return functions of the
point. The predefined systems use the second route, since their bases and Lamé
coefficients are known in a simpler form than a computer algebra system would
find. [Coordinate systems (symbolic)](@ref man-coorsystems) and
[Coordinate systems (numerical)](@ref man-coorsystems-num) show each route.

## Two implementations, one interface

The operators have the same names and meaning whether the derivatives are taken
symbolically or by automatic differentiation.

| | [`CoordinateSystem`](@ref) | the pointwise [`CoordinateSystem`](@ref) |
| :--- | :--- | :--- |
| derivatives | SymPy / Symbolics, exact | `ForwardDiff`, machine precision |
| stores | ``\underline{OM}``, bases, ``\chi_i``, ``\Gamma`` as **expressions** | ``\chi``, ``R``, ``\Gamma`` as **closures**, evaluated pointwise |
| result | a formula, valid everywhere | a number, at one point |
| cost | grows with expression size | constant per point |
| needs | a symbolic ``\underline{OM}`` | any differentiable `OM(x)` |
| best for | deriving and simplifying closed forms | evaluating fields, sweeps, gradients |

A [`PointwiseGeometry`](@ref) stores the geometry as three closures — `χ_func` (Lamé),
`R_func` (the unit vectors of the normalized frame, a rotation on an orthogonal chart) and `Γ_func` (Christoffel, with
the ``\Gamma[i,j,k]=\Gamma^k_{ij}`` convention) — so a custom system needs only a
differentiable position map, with no symbolic setup at all.

Because everything downstream is generic in the element type,
`ForwardDiff.Dual` numbers flow through the operators in **both** directions: an
operator result can be differentiated again with respect to the evaluation
point, and with respect to a parameter carried by the field itself. The internal
buffers promote the element type of the geometry (the Lamé coefficients) with
that of the field value, so a `Dual`-valued field evaluated on a `Float64`
coordinate system is handled correctly.

## Simplification machinery

Non-trivial symbolic charts — the spheroidal and the ellipsoidal ones are the
standard examples — produce metric expressions that SymPy will not reduce on
its own. The exact `CoordinateSystem`
therefore accepts:

| Argument | Role |
| :------- | :--- |
| `tmp_coords` | auxiliary variables standing for compound expressions |
| `params` | constants appearing in ``\underline{OM}`` |
| `rules` | rewrite rules applied after each simplification |
| `tmp_var` | substitutions replacing expressions by temporary variables |
| `to_coords` | how to eliminate the temporaries before differentiating |

The spheroidal systems name ``\bar{p}=\sqrt{1-p^2}`` and
``\bar{q}=\sqrt{q^2-1}``, the ellipsoidal one its six square roots: the
position vector is written with these symbols, and `to_coords` restores the
square roots before a derivative is taken. Their use is shown in
[Christoffel symbols](@ref tut-christoffel) among the tutorials.
