# [Coordinate systems (symbolic)](@id api-coorsystems)

Symbolic differential calculus on a curvilinear chart. Theory:
[Curvilinear differential calculus](@ref th-curvilinear); usage:
[Coordinate systems](@ref man-coorsystems).

```@docs
CoordinateSystem
AbstractGeometry
ExactGeometry
@set_coorsys
set_coorsys!
default_coorsys
unset_coorsys!
grad
symgrad
skewgrad
divergence
curl
laplacian
hess
∂
coordinates
position_vector
unit_vectors(::TensND.AbstractCoorSystem)
unit_vectors(::TensND._PointwiseSystem{dim, T}, ::AbstractVector, ::Integer) where {dim, T}
natural_vectors
normalized_basis
natural_basis
lame_coefficients(::TensND.AbstractCoorSystem)
christoffel
nderiv
coorsys_cartesian
coorsys_polar
coorsys_cylindrical
coorsys_spherical
coorsys_spheroidal
coorsys_spheroidal_oblate
coorsys_ellipsoidal
coorsys_toroidal
```
