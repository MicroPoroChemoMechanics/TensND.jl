abstract type AbstractCoorSystem{dim, T <: Number} <: Any end

"""
    AbstractGeometry

What a [`CoordinateSystem`](@ref) knows of its chart, and so how its differential
operators work: [`ExactGeometry`](@ref) holds closed-form expressions of the
coordinate symbols, [`PointwiseGeometry`](@ref) functions of the point.
"""
abstract type AbstractGeometry end


# Build the canonical basis vectors (eᵢ), natural covariant (aᵢ) and
# contravariant (aⁱ) vectors from the normalized basis and Lamé coefficients.
function _build_basis_vectors(normalized_basis::AbstractBasis{dim, T}, χᵢ::NTuple{dim}) where {dim, T}
    # Variances matter here, and only on a NON-orthogonal chart: components
    # `(0,…,1,…,0)` with variance `:cont` expand on the basis vectors 𝐞ᵢ, with
    # `:cov` on the *dual* vectors 𝐞ⁱ. The two coincide when the normalized
    # basis is orthonormal — which every predefined system is — so a swap here
    # is invisible until someone builds a skew chart, and then it silently
    # returns the dual frame and every differential operator is wrong.
    eᵢ = ntuple(
        i -> Tens(_vector_storage(j -> j == i ? one(T) : zero(T), Val(dim), T), normalized_basis, (:cont,)),
        dim,
    )
    aᵢ = ntuple(
        i -> Tens(_vector_storage(j -> j == i ? χᵢ[i] : zero(T), Val(dim), T), normalized_basis, (:cont,)),
        dim,
    )
    aⁱ = ntuple(
        i -> Tens(_vector_storage(j -> j == i ? inv(χᵢ[i]) : zero(T), Val(dim), T), normalized_basis, (:cov,)),
        dim,
    )
    return eᵢ, aᵢ, aⁱ
end

"""
    ExactGeometry{dim,T,VEC,BNORM,BNAT,JAC} <: AbstractGeometry

The geometry of a chart in closed form, as expressions of its coordinate symbols
(SymPy's `Sym` or Symbolics' `Num`): the position vector, the coordinates, the
two bases, the natural and dual frames, the Lamé coefficients, the connection
array, the symbolic-simplification settings and, when it is known, the signed
volume `J = det[𝐚₁ ⋯ 𝐚_d]` of the natural basis (`nothing` otherwise, to be
computed when an operator needs it). Differential operators on it take and
return expressions.

Held by both a [`CoordinateSystem`](@ref) and a [`Submanifold`](@ref) — which
differ only in what they *add* to it (a submanifold adds the two fundamental
forms) and in how many directions they differentiate along ([`nderiv`](@ref)).
Declaring the block once keeps the two in step: a fix to one is a fix to
the other.

Reached through `core` (internal); user code should go through the accessors
([`coordinates`](@ref), [`lame_coefficients`](@ref), [`christoffel`](@ref), …) instead.
"""
struct ExactGeometry{dim, T, VEC, BNORM, BNAT, JAC} <: AbstractGeometry
    OM::VEC
    coords::NTuple
    normalized_basis::BNORM
    natural_basis::BNAT
    aᵢ::NTuple{dim}
    χᵢ::NTuple{dim}
    aⁱ::NTuple{dim}
    eᵢ::NTuple{dim}
    Γ::Array{T, 3}
    tmp_coords::NTuple
    params::NTuple
    rules::Dict
    tmp_var::Dict
    to_coords::Dict
    # The signed volume of the natural basis, or `nothing`; read by `curl`
    # through `_jacobian`, which computes it in the second case.
    jacobian::JAC
end

"""
    core(CS::AbstractCoorSystem) → ExactGeometry

The closed-form geometry of `CS`. Internal: prefer the named accessors.
"""
core(CS::AbstractCoorSystem) = CS.geometry

"""
    CoordinateSystem{dim,T,G<:AbstractGeometry} <: AbstractCoorSystem{dim,T}

Curvilinear coordinate system of the `dim`-dimensional space, of one of two
geometries:

| Geometry | Fields | Operators |
|:--|:--|:--|
| [`ExactGeometry`](@ref) | expressions of the coordinate symbols (`Sym` or `Num`) | take and return expressions, closed-form results valid everywhere |
| [`PointwiseGeometry`](@ref) | functions of the point | take a function of the point, return one, by automatic differentiation |

The differential operators [`grad`](@ref), [`symgrad`](@ref), [`skewgrad`](@ref),
[`divergence`](@ref), [`curl`](@ref), [`laplacian`](@ref) and [`hess`](@ref) have
the same names and meaning on both.

Predefined systems: [`coorsys_cartesian`](@ref), [`coorsys_polar`](@ref),
[`coorsys_cylindrical`](@ref), [`coorsys_spherical`](@ref),
[`coorsys_spheroidal`](@ref), [`coorsys_spheroidal_oblate`](@ref),
[`coorsys_ellipsoidal`](@ref), [`coorsys_toroidal`](@ref) — exact by default, pointwise with
`PointwiseGeometry` as first argument (e.g. `coorsys_polar(PointwiseGeometry)`).
[`@set_coorsys`](@ref) makes an exact one the default so the operators take a
single argument.

# Construction

    CoordinateSystem(OM, coords, tmp_coords = (), params = ();
                     rules = Dict(), tmp_var = Dict(), to_coords = Dict())
    CoordinateSystem(OM, coords, bnorm, χᵢ, tmp_coords = (), params = (); jacobian = nothing, ...)
    CoordinateSystem(OM_func::Function, dim::Integer, T::Type = Float64)

The first two build an exact system from the position vector `OM`, an
expression of the coordinate symbols `coords`. The first derives the natural
basis from `𝐚ᵢ = ∂ᵢOM`; the second takes the normalized basis and the Lamé
coefficients directly, which is much faster when they are known in closed form.
The third builds a pointwise system from `OM_func`, a function of the point
returning its Cartesian components, by automatic differentiation.

The optional arguments of the exact forms drive symbolic simplification,
without which a non-trivial chart produces correct but unusable nested radicals:

| Argument | Role |
|:--|:--|
| `tmp_coords` | auxiliary symbols standing for compound expressions |
| `params` | constants appearing in `OM` |
| `tmp_var` | substitutions replacing expressions by those symbols |
| `to_coords` | how to eliminate them again before differentiating |
| `rules` | rewrite rules applied after each simplification |
| `jacobian` | the signed volume `det[𝐚₁ ⋯ 𝐚_d]` of the natural basis, when known in closed form |

`jacobian` serves [`curl`](@ref) only; left out, `curl` computes it at each
call, as the simplified determinant of the natural basis.

See [Adding a coordinate system](@ref dev-adding-coorsystem) for the procedure and
[`coorsys_spheroidal`](@ref) for a worked example.

The symbolic and the pointwise numerical systems are the two geometries of this
one type.
"""
struct CoordinateSystem{dim, T <: Number, G <: AbstractGeometry} <: AbstractCoorSystem{dim, T}
    geometry::G
end

# The exact systems: a closed-form geometry, built by the two constructors below.
const _ExactSystem{dim, T} = CoordinateSystem{dim, T, <:ExactGeometry}
_exact_system(g::ExactGeometry{dim, T}) where {dim, T} = CoordinateSystem{dim, T, typeof(g)}(g)

function CoordinateSystem(
        OM::VEC,
        coords::NTuple{dim, T},
        normalized_basis::AbstractBasis{dim, T},
        χᵢ::NTuple{dim},
        tmp_coords::NTuple = (),
        params::NTuple = ();
        rules::Dict = Dict(),
        tmp_var::Dict = Dict(),
        to_coords::Dict = Dict(),
        jacobian = nothing
    ) where {dim, T, VEC}
    simp(t) = length(rules) > 0 ? tsimplify(tsubs(tsimplify(t), rules...)) : tsimplify(t)
    eᵢ, aᵢ, aⁱ = _build_basis_vectors(normalized_basis, χᵢ)
    Γ = simp(
        compute_Christoffel(
            coords,
            χᵢ,
            metric(normalized_basis, :cov),
            metric(normalized_basis, :cont),
        )
    )
    natural_basis = Basis(normalized_basis, χᵢ)
    return _exact_system(
        ExactGeometry{dim, T, VEC, typeof(normalized_basis), typeof(natural_basis), typeof(jacobian)}(
            OM, coords, normalized_basis, natural_basis, aᵢ, χᵢ, aⁱ, eᵢ, Γ,
            tmp_coords, params, rules, tmp_var, to_coords, jacobian,
        )
    )
end

# `Tuple{T, Vararg{T, M}}` rather than `NTuple{dim, T}`: a coordinate system
# with no coordinate is not a thing, and the empty tuple the latter also
# accepts leaves `T` bound by nothing.
function CoordinateSystem(
        OM::VEC,
        coords::Tuple{T, Vararg{T, M}},
        tmp_coords::NTuple = (),
        params::NTuple = ();
        rules::Dict = Dict(),
        tmp_var::Dict = Dict(),
        to_coords::Dict = Dict()
    ) where {T, M, VEC}
    dim = M + 1
    simp(t) = length(rules) > 0 ? tsimplify(tsubs(t, rules...)) : tsimplify(t)
    chvar(t, d) = length(d) > 0 ? tsubs(t, d...) : t
    OMc = chvar(OM, to_coords)
    # Plain componentwise derivative of the position vector — deliberately
    # NOT the two-argument `∂`.
    #
    # The natural vectors are the derivatives of the canonical components
    # of the position vector, taken here directly: what they are must not
    # depend on any method a chart adds to `∂`. `Submanifold` does the same.
    ∂coord(t, xᵢ) = express(Tens(tdiff(canonical_components(t), xᵢ)), basis(t), variance(t))
    aᵢ = ntuple(i -> simp(chvar(∂coord(OMc, coords[i]), tmp_var)), dim)
    χᵢ = ntuple(i -> simp(norm(aᵢ[i])), dim)
    eᵢ = ntuple(i -> simp(aᵢ[i] / χᵢ[i]), dim)
    χᵢ = ntuple(i -> simp(chvar(χᵢ[i], to_coords)), dim)
    eᵢ = ntuple(i -> simp(chvar(eᵢ[i], to_coords)), dim)
    normalized_basis = Basis(tsimplify(hcat(canonical_components.(eᵢ)...)))
    eᵢ, aᵢ, aⁱ = _build_basis_vectors(normalized_basis, χᵢ)
    Γ = compute_Christoffel(
        coords,
        χᵢ,
        metric(normalized_basis, :cov),
        metric(normalized_basis, :cont),
    )
    natural_basis = Basis(normalized_basis, χᵢ)
    return _exact_system(
        ExactGeometry{dim, T, VEC, typeof(normalized_basis), typeof(natural_basis), Nothing}(
            OMc, coords, normalized_basis, natural_basis, aᵢ, χᵢ, aⁱ, eᵢ, Γ,
            tmp_coords, params, rules, tmp_var, to_coords, nothing,
        )
    )
end

# On `AbstractCoorSystem`, like every accessor below: `Submanifold` carries
# the same fields, and `∂`/`grad`/`divergence`/`laplacian`/`hess` on a submanifold reach
# `only_coords`.
only_coords(CS::AbstractCoorSystem, t) = length(core(CS).to_coords) > 0 ? tsubs(t, core(CS).to_coords...) : t

"""
    coordinates(CS::AbstractCoorSystem) → NTuple
    coordinates(CS::AbstractCoorSystem, i::Integer)

Coordinate symbols of `CS`, or the `i`-th one.

Note the ordering of the spherical system, `(θ, ϕ, r)` and not `(r, θ, ϕ)`, so
that `θ = ϕ = 0` reproduces the canonical basis in the canonical order.
"""
coordinates(CS::AbstractCoorSystem) = core(CS).coords
coordinates(CS::AbstractCoorSystem, i::Integer) = coordinates(CS)[i]

dimension(::AbstractCoorSystem{dim}) where {dim} = dim

"""
    nderiv(CS::AbstractCoorSystem) → Int

Number of independent differentiation directions of `CS`.

`dim` for a chart of the whole space, `dim-1` for a [`Submanifold`](@ref),
which differentiates along its surface coordinates only. Every differential
operator loops to `nderiv(CS)`, which is what lets a single implementation serve
both.
"""
nderiv(::AbstractCoorSystem{dim}) where {dim} = dim

"""
    position_vector(CS::AbstractCoorSystem) → AbstractTens{1}

Position vector of `CS` as a function of its coordinates — the map the natural
basis, the Lamé coefficients and the Christoffel symbols are all derived from.
"""
position_vector(CS::AbstractCoorSystem) = core(CS).OM

normalized_basis(CS::AbstractCoorSystem) = core(CS).normalized_basis
natural_basis(CS::AbstractCoorSystem) = core(CS).natural_basis

"""
    lame_coefficients(CS::AbstractCoorSystem) → NTuple
    lame_coefficients(CS::CoordinateSystem{dim,T,<:PointwiseGeometry}, x₀::AbstractVector) → Vector

Lamé coefficients `χᵢ = ‖𝐚ᵢ‖`, the norms of the natural basis vectors.

They relate the natural and normalized bases, `𝐞ᵢ = 𝐚ᵢ/χᵢ`, and for an
orthogonal system give the line element `ds² = Σᵢ χᵢ² (dqⁱ)²`. Symbolic systems
return expressions; a [`PointwiseGeometry`](@ref) evaluates them at a point.

`lame_coefficients(coorsys_spherical())` is `(r, r sin(θ), 1)`.

See also [Curvilinear differential calculus](@ref th-curvilinear).
"""
lame_coefficients(CS::AbstractCoorSystem) = core(CS).χᵢ
"""
    christoffel(CS::AbstractCoorSystem) → Array{T,3}
    christoffel(CS::CoordinateSystem{dim,T,<:PointwiseGeometry}, x₀::AbstractVector) → Array{T,3}

Christoffel symbols of `CS`, `Γᵏᵢⱼ = ∂ᵢ𝐚ⱼ ⋅ 𝐚ᵏ`, symmetric in `(i,j)`.

!!! note "Storage convention"
    The array is indexed `Γ[i,j,k]` `= Γᵏᵢⱼ` — the **contravariant index last**.
    The same convention is used by the `Γ_func` closure of
    [`PointwiseGeometry`](@ref).

They are what distinguishes a derivative on a curvilinear chart from a plain
partial derivative; every one of them vanishes exactly for a Cartesian chart.

See also [`lame_coefficients`](@ref), [Curvilinear differential calculus](@ref th-curvilinear).
"""
christoffel(CS::AbstractCoorSystem) = core(CS).Γ
simprules(t, CS::AbstractCoorSystem) = length(core(CS).rules) > 0 ? tsubs(t, core(CS).rules...) : t

"""
    natural_vectors(CS::AbstractCoorSystem, var = :cov)
    natural_vectors(CS::AbstractCoorSystem, i::Integer, var = :cov)

Vectors of the natural basis of `CS`, tangent to its coordinate lines
(`var = :cov`), or of its dual basis (`var = :cont`): all of them, or the
`i`-th.

See also [`unit_vectors`](@ref), [`natural_basis`](@ref).
"""
natural_vectors(CS::AbstractCoorSystem, ::Val{:cov}) = core(CS).aᵢ
natural_vectors(CS::AbstractCoorSystem, ::Val{:cont}) = core(CS).aⁱ
natural_vectors(CS::AbstractCoorSystem, var::Symbol = :cov) = _by_variance(natural_vectors, var, CS)
natural_vectors(CS::AbstractCoorSystem, i::Integer, var = :cov) = natural_vectors(CS, var)[i]

"""
    unit_vectors(CS::AbstractCoorSystem)
    unit_vectors(CS::AbstractCoorSystem, i::Integer)

Unit vectors of the normalized basis of `CS`: all of them, or the `i`-th.

See also [`natural_vectors`](@ref), [`normalized_basis`](@ref).
"""
unit_vectors(CS::AbstractCoorSystem) = core(CS).eᵢ
unit_vectors(CS::AbstractCoorSystem, i::Integer) = unit_vectors(CS)[i]

function compute_Christoffel(coords, χ, γ, invγ)
    dim = length(coords)
    gᵢⱼ = [γ[i, j] * χ[i] * χ[j] for i in 1:dim, j in 1:dim]
    gⁱʲ = [invγ[i, j] / (χ[i] * χ[j]) for i in 1:dim, j in 1:dim]
    ∂g = [tdiff(gᵢⱼ[i, j], coords[k]) for i in 1:dim, j in 1:dim, k in 1:dim]
    Γᵢⱼₖ =
        [(∂g[i, k, j] + ∂g[j, k, i] - ∂g[i, j, k]) / 2 for i in 1:dim, j in 1:dim, k in 1:dim]
    # Γᵢⱼᵏ = Γᵢⱼₗ gˡᵏ: the last index raised by the inverse metric.
    return _contract_trailing(Γᵢⱼₖ, gⁱʲ, Val(1))
end

"""
    ∂(t::AbstractTens{order,dim,T,A},xᵢ::T)

Return the derivative of the tensor `t` with respect to the variable `x_i`

# Examples
```jldoctest
julia> (θ, ϕ, r), (𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ), ℬˢ = init_spherical() ;

julia> ∂(𝐞ʳ, ϕ) == sin(θ) * 𝐞ᵠ
true

julia> ∂(𝐞ʳ ⊗ 𝐞ʳ,θ)
TensND.TensRotated{2, 3, Sym{PythonCall.Py}, SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}, RotatedBasis{3, Sym{PythonCall.Py}}}
→ array: 3×3 SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}:
 (-(-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*sin(θ) + 2*sin(θ)*sin(ϕ)^3*cos(θ)^2 + 2*sin(θ)*sin(ϕ)*cos(θ)^2*cos(ϕ)^2)*sin(ϕ)*cos(θ) + (-(-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*sin(θ) + 2*sin(θ)*sin(ϕ)^2*cos(θ)^2*cos(ϕ) + 2*sin(θ)*cos(θ)^2*cos(ϕ)^3)*cos(θ)*cos(ϕ) - ((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*sin(ϕ)*cos(θ) + (-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*cos(θ)*cos(ϕ) + 2*sin(θ)^2*cos(θ))*sin(θ)  …  ((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*cos(θ) + 2*sin(θ)^2*sin(ϕ)^3*cos(θ) + 2*sin(θ)^2*sin(ϕ)*cos(θ)*cos(ϕ)^2)*sin(ϕ)*cos(θ) + ((-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*cos(θ) + 2*sin(θ)^2*sin(ϕ)^2*cos(θ)*cos(ϕ) + 2*sin(θ)^2*cos(θ)*cos(ϕ)^3)*cos(θ)*cos(ϕ) - ((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*sin(θ)*sin(ϕ) + (-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*sin(θ)*cos(ϕ) - 2*sin(θ)*cos(θ)^2)*sin(θ)
                                                                                                                                                                                                                                                                                                  -((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*cos(ϕ) - (-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*sin(ϕ))*sin(θ)                                                                                                                                                          ((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*cos(θ) + 2*sin(θ)^2*sin(ϕ)^3*cos(θ) + 2*sin(θ)^2*sin(ϕ)*cos(θ)*cos(ϕ)^2)*cos(ϕ) - ((-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*cos(θ) + 2*sin(θ)^2*sin(ϕ)^2*cos(θ)*cos(ϕ) + 2*sin(θ)^2*cos(θ)*cos(ϕ)^3)*sin(ϕ)
   ((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*cos(θ) + 2*sin(θ)^2*sin(ϕ)^3*cos(θ) + 2*sin(θ)^2*sin(ϕ)*cos(θ)*cos(ϕ)^2)*sin(ϕ)*cos(θ) + ((-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*cos(θ) + 2*sin(θ)^2*sin(ϕ)^2*cos(θ)*cos(ϕ) + 2*sin(θ)^2*cos(θ)*cos(ϕ)^3)*cos(θ)*cos(ϕ) - ((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*sin(θ)*sin(ϕ) + (-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*sin(θ)*cos(ϕ) - 2*sin(θ)*cos(θ)^2)*sin(θ)     ((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*cos(θ) + 2*sin(θ)^2*sin(ϕ)^3*cos(θ) + 2*sin(θ)^2*sin(ϕ)*cos(θ)*cos(ϕ)^2)*sin(θ)*sin(ϕ) + ((-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*cos(θ) + 2*sin(θ)^2*sin(ϕ)^2*cos(θ)*cos(ϕ) + 2*sin(θ)^2*cos(θ)*cos(ϕ)^3)*sin(θ)*cos(ϕ) + ((-sin(θ)^2*sin(ϕ) + sin(ϕ)*cos(θ)^2)*sin(θ)*sin(ϕ) + (-sin(θ)^2*cos(ϕ) + cos(θ)^2*cos(ϕ))*sin(θ)*cos(ϕ) - 2*sin(θ)*cos(θ)^2)*cos(θ)
→ basis: 3×3 Matrix{Sym{PythonCall.Py}}:
 cos(θ)⋅cos(ϕ)  -sin(ϕ)  sin(θ)⋅cos(ϕ)
 sin(ϕ)⋅cos(θ)   cos(ϕ)  sin(θ)⋅sin(ϕ)
       -sin(θ)        0         cos(θ)
```
"""
∂(t::AbstractTens{order, dim, T}, xᵢ...) where {order, dim, T <: SymType} =
    express(Tens(tdiff(canonical_components(t), xᵢ...)), basis(t), variance(t))

∂(t::SymType, xᵢ...) = tdiff(t, xᵢ...)

function ∂(
        t::AbstractTens{order, dim, T},
        i::Integer,
        CS::AbstractCoorSystem{dim},
    ) where {order, dim, T <: SymType}
    t = only_coords(CS, t)
    ℬ = natural_basis(CS)
    var = ntuple(_ -> :cont, order)
    t = Array(components(t, ℬ, var))
    Γ = christoffel(CS)
    data = tdiff(t, coordinates(CS, i))
    for o in 1:order
        data += _contract_index(t, view(Γ, i, :, :), o)
    end
    return express(Tens(simprules(data, CS), ℬ, var), normalized_basis(CS), var)
end

∂(t::T, i::Integer, CS::AbstractCoorSystem{dim}) where {dim, T <: SymType} =
    tdiff(only_coords(CS, t), coordinates(CS, i))

# `T` stays coupled to the tensor here, unlike the other operators: loosening it
# to `AbstractTens{order,dim}` makes this method ambiguous with the variadic
# plain-derivative fallback `∂(t::AbstractTens{order,dim,T}, xᵢ...)`, which can
# absorb `(x, CS)` as its trailing arguments.
function ∂(
        t::AbstractTens{order, dim, T},
        x::T,
        CS::AbstractCoorSystem{dim},
    ) where {order, dim, T <: SymType}
    ind = findfirst(i -> i == x, coordinates(CS))
    return ind === nothing ? zero(t) : ∂(t, ind, CS)
end

function ∂(
        t::T,
        x::T,
        CS::AbstractCoorSystem{dim},
    ) where {dim, T <: SymType}
    ind = findfirst(i -> i == x, coordinates(CS))
    return ind === nothing ? zero(t) : ∂(t, ind, CS)
end

# Two methods, not one union. `Union{SymType, AbstractTens{order, dim}}` leaves
# `order` and `dim` bound by nothing when the argument is a `Num` or a `Sym`,
# and spelling the union the other way round, `Union{T, AbstractTens}`, leaves
# `T` unbound when it is a tensor. Split, each signature binds what it names.
"""
    grad(t::Union{T,AbstractTens{order,dim,T}}, CS::CoordinateSystem{dim,T,<:ExactGeometry}) where {order,dim,T<:SymType}

Gradient of the scalar or tensor field `t` with respect to the coordinate
system `CS`, raising the order by one:

    grad(t) = Σᵢ ∂ᵢt ⊗ 𝐚ⁱ

!!! note "The derivative index comes last"
    The dual natural vector `𝐚ⁱ` is appended **on the right**, so for a vector
    field `𝐯` the components of `grad(𝐯)` are `(∇𝐯)ᵢⱼ = ∂ⱼvᵢ`. This is the
    convention that makes [`divergence`](@ref) the contraction of the *last* index and
    `laplacian = divergence ∘ grad` come out right; a library using the opposite
    convention differs by a transpose.

If `CS` has been made the default with [`@set_coorsys`](@ref), the second
argument may be omitted.

# Examples
```jldoctest
julia> Spherical = coorsys_spherical() ; θ, ϕ, r = coordinates(Spherical) ;

julia> @set_coorsys Spherical ;

julia> grad(r)          # = 𝐞ʳ
TensND.TensRotated{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}, RotatedBasis{3, Sym{PythonCall.Py}}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
 0
 0
 1
→ basis: 3×3 Matrix{Sym{PythonCall.Py}}:
 cos(θ)⋅cos(ϕ)  -sin(ϕ)  sin(θ)⋅cos(ϕ)
 sin(ϕ)⋅cos(θ)   cos(ϕ)  sin(θ)⋅sin(ϕ)
       -sin(θ)        0         cos(θ)

julia> 𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ = unit_vectors(Spherical) ; grad(𝐞ʳ)   # = (𝐞ᶿ⊗𝐞ᶿ + 𝐞ᵠ⊗𝐞ᵠ)/r
TensND.TensRotated{2, 3, Sym{PythonCall.Py}, SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}, RotatedBasis{3, Sym{PythonCall.Py}}}
→ array: 3×3 SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}:
 1/r    0  0
   0  1/r  0
   0    0  0
→ basis: 3×3 Matrix{Sym{PythonCall.Py}}:
 cos(θ)⋅cos(ϕ)  -sin(ϕ)  sin(θ)⋅cos(ϕ)
 sin(ϕ)⋅cos(θ)   cos(ϕ)  sin(θ)⋅sin(ϕ)
       -sin(θ)        0         cos(θ)
```

See also [`symgrad`](@ref), [`skewgrad`](@ref), [`divergence`](@ref), [`curl`](@ref), [`laplacian`](@ref), [`hess`](@ref).
"""
grad(t::AbstractTens{order, dim}, CS::AbstractCoorSystem{dim}) where {order, dim} =
    sum([∂(t, i, CS) ⊗ natural_vectors(CS, i, :cont) for i in 1:nderiv(CS)])
grad(t::SymType, CS::AbstractCoorSystem) =
    sum([∂(t, i, CS) ⊗ natural_vectors(CS, i, :cont) for i in 1:nderiv(CS)])


# Two methods, not one union. `Union{SymType, AbstractTens{order, dim}}` leaves
# `order` and `dim` bound by nothing when the argument is a `Num` or a `Sym`,
# and spelling the union the other way round, `Union{T, AbstractTens}`, leaves
# `T` unbound when it is a tensor. Split, each signature binds what it names.
"""
    symgrad(t::Union{T,AbstractTens{order,dim,T}}, CS::CoordinateSystem{dim,T,<:ExactGeometry}) where {order,dim,T<:SymType}

Symmetrized gradient of `t` with respect to the coordinate system `CS`:

    symgrad(t) = Σᵢ ∂ᵢt ⊗ˢ 𝐚ⁱ

Applied to a displacement field this is the linearized strain tensor,
`𝛆 = (∇𝛏 + ᵗ∇𝛏)/2`, which is why it is a primitive rather than a composition of
[`grad`](@ref) and a transpose.

If `CS` has been made the default with [`@set_coorsys`](@ref), the second
argument may be omitted.

# Examples
```jldoctest
julia> Cylindrical = coorsys_cylindrical() ; r, θ, z = coordinates(Cylindrical) ;

julia> 𝐞ʳ, 𝐞ᶿ, 𝐞ᶻ = unit_vectors(Cylindrical) ; @set_coorsys Cylindrical ;

julia> 𝛏 = SymFunction("ξʳ", real = true)(r, z) * 𝐞ʳ + SymFunction("ξᶻ", real = true)(r, z) * 𝐞ᶻ ;

julia> symgrad(𝛏)       # axisymmetric strain tensor, with εᶿᶿ = ξʳ/r
TensND.TensRotated{2, 3, Sym{PythonCall.Py}, SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}, RotatedBasis{3, Sym{PythonCall.Py}}}
→ array: 3×3 SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}:
                               Derivative(ξʳ(r, z), r)  …  Derivative(ξʳ(r, z), z)/2 + Derivative(ξᶻ(r, z), r)/2
                                                     0                                                         0
 Derivative(ξʳ(r, z), z)/2 + Derivative(ξᶻ(r, z), r)/2                                   Derivative(ξᶻ(r, z), z)
→ basis: 3×3 Matrix{Sym{PythonCall.Py}}:
 cos(θ)  -sin(θ)  0
 sin(θ)   cos(θ)  0
      0        0  1
```

See also [`grad`](@ref), [`divergence`](@ref).
"""
symgrad(t::AbstractTens{order, dim}, CS::AbstractCoorSystem{dim}) where {order, dim} =
    sum([∂(t, i, CS) ⊗ˢ natural_vectors(CS, i, :cont) for i in 1:nderiv(CS)])
symgrad(t::SymType, CS::AbstractCoorSystem) =
    sum([∂(t, i, CS) ⊗ˢ natural_vectors(CS, i, :cont) for i in 1:nderiv(CS)])


"""
    divergence(t::AbstractTens{order,dim,T}, CS::CoordinateSystem{dim,T,<:ExactGeometry}) where {order,dim,T<:SymType}

Divergence of the tensor field `t` (of order ≥ 1) with respect to the coordinate
system `CS`, lowering the order by one:

    divergence(t) = Σᵢ ∂ᵢt ⋅ 𝐚ⁱ

!!! note "The contracted index is the last one"
    Consistently with [`grad`](@ref), the contraction acts on the **last** index
    of `t`: for an order-2 field, `divergence(𝛔)ᵢ = ∂ⱼσᵢⱼ`. For a symmetric field such
    as a stress tensor the distinction is immaterial, but it is not for a general
    order-2 field.

If `CS` has been made the default with [`@set_coorsys`](@ref), the second
argument may be omitted.

# Examples
```jldoctest
julia> Spherical = coorsys_spherical() ; θ, ϕ, r = coordinates(Spherical) ;

julia> 𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ = unit_vectors(Spherical) ; @set_coorsys Spherical ;

julia> divergence(𝐞ʳ)          # = 2/r
2
─
r

julia> 𝛔 = SymFunction("σʳʳ", real = true)(r) * 𝐞ʳ ⊗ 𝐞ʳ ;

julia> simplify(divergence(𝛔)) # radial equilibrium operator
TensND.TensRotated{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}, RotatedBasis{3, Sym{PythonCall.Py}}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
                                  0
                                  0
 Derivative(σʳʳ(r), r) + 2*σʳʳ(r)/r
→ basis: 3×3 Matrix{Sym{PythonCall.Py}}:
 cos(θ)⋅cos(ϕ)  -sin(ϕ)  sin(θ)⋅cos(ϕ)
 sin(ϕ)⋅cos(θ)   cos(ϕ)  sin(θ)⋅sin(ϕ)
       -sin(θ)        0         cos(θ)
```

See also [`grad`](@ref), [`laplacian`](@ref).
"""
divergence(t::AbstractTens{order, dim, T}, CS::AbstractCoorSystem{dim}) where {order, dim, T <: SymType} =
    sum([∂(t, i, CS) ⋅ natural_vectors(CS, i, :cont) for i in 1:nderiv(CS)])


# Two methods, not one union. `Union{SymType, AbstractTens{order, dim}}` leaves
# `order` and `dim` bound by nothing when the argument is a `Num` or a `Sym`,
# and spelling the union the other way round, `Union{T, AbstractTens}`, leaves
# `T` unbound when it is a tensor. Split, each signature binds what it names.
"""
    laplacian(t::Union{T,AbstractTens{order,dim,T}}, CS::CoordinateSystem{dim,T,<:ExactGeometry}) where {order,dim,T<:SymType}

Laplacian of the scalar or tensor field `t`, defined as the composition

    laplacian(t) = divergence(grad(t))

and therefore preserving the order of `t`.

If `CS` has been made the default with [`@set_coorsys`](@ref), the second
argument may be omitted.

# Examples
```jldoctest
julia> Polar = coorsys_polar() ; r, θ = coordinates(Polar) ; @set_coorsys Polar ;

julia> f = SymFunction("f", real = true)(r, θ) ;

julia> simplify(laplacian(f) - (diff(f, r, 2) + diff(f, r) / r + diff(f, θ, 2) / r^2))   # the polar Laplacian
0

julia> n = symbols("n", integer = true) ; simplify(laplacian(r^n * cos(n*θ)))   # = 0
0
```

See also [`grad`](@ref), [`divergence`](@ref), [`curl`](@ref), [`hess`](@ref).
"""
laplacian(t::AbstractTens{order, dim}, CS::AbstractCoorSystem{dim}) where {order, dim} =
    divergence(grad(t, CS), CS)
laplacian(t::SymType, CS::AbstractCoorSystem) = divergence(grad(t, CS), CS)

# Two methods, not one union. `Union{SymType, AbstractTens{order, dim}}` leaves
# `order` and `dim` bound by nothing when the argument is a `Num` or a `Sym`,
# and spelling the union the other way round, `Union{T, AbstractTens}`, leaves
# `T` unbound when it is a tensor. Split, each signature binds what it names.
"""
    hess(t::Union{T,AbstractTens{order,dim,T}}, CS::CoordinateSystem{dim,T,<:ExactGeometry}) where {order,dim,T<:SymType}

Hessian of `t`, defined as the second gradient

    hess(t) = grad(grad(t))

and therefore raising the order of `t` by two. For a scalar field the trace of
`hess(t)` is [`laplacian`](@ref)`(t)`.

If `CS` has been made the default with [`@set_coorsys`](@ref), the second
argument may be omitted.

# Examples
```jldoctest
julia> Spherical = coorsys_spherical() ; θ, ϕ, r = coordinates(Spherical) ;

julia> @set_coorsys Spherical ;

julia> simplify(hess(1/r))    # the kernel of the 3-D Laplace equation
TensND.TensRotated{2, 3, Sym{PythonCall.Py}, SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}, RotatedBasis{3, Sym{PythonCall.Py}}}
→ array: 3×3 SymmetricTensor{2, 3, Sym{PythonCall.Py}, 6}:
 -1/r^3       0      0
      0  -1/r^3      0
      0       0  2/r^3
→ basis: 3×3 Matrix{Sym{PythonCall.Py}}:
 cos(θ)⋅cos(ϕ)  -sin(ϕ)  sin(θ)⋅cos(ϕ)
 sin(ϕ)⋅cos(θ)   cos(ϕ)  sin(θ)⋅sin(ϕ)
       -sin(θ)        0         cos(θ)
```

See also [`grad`](@ref), [`laplacian`](@ref).
"""
hess(t::AbstractTens{order, dim}, CS::AbstractCoorSystem{dim}) where {order, dim} =
    grad(grad(t, CS), CS)
hess(t::SymType, CS::AbstractCoorSystem) = grad(grad(t, CS), CS)

"""
    skewgrad(t::AbstractTens{1,dim,T}, CS::CoordinateSystem{dim,T,<:ExactGeometry}) where {dim,T<:SymType}

Skew part of the gradient of the vector field `t`,

    skewgrad(t) = (∇t − ᵗ∇t)/2 ,

the companion of [`symgrad`](@ref): applied to a displacement field it is the
tensor of infinitesimal rotation, and `t`'s gradient is
`symgrad(t) + skewgrad(t)`. In dimension 3 it acts as half the [`curl`](@ref):
`skewgrad(t) ⋅ a == curl(t) × a / 2` for every vector `a`.

If `CS` has been made the default with [`@set_coorsys`](@ref), the second
argument may be omitted.

See also [`symgrad`](@ref), [`curl`](@ref), `Tensors.skew`.
"""
skewgrad(t::AbstractTens{1, dim}, CS::AbstractCoorSystem{dim}) where {dim} = Tensors.skew(grad(t, CS))

# The element type bounded, not left free as in `_ExactSystem{3}`: an unbounded
# type variable makes the signature less specific than the refusal that follows, which
# would then be called instead.
"""
    curl(t::AbstractTens{1,3,T}, CS::CoordinateSystem{3,T,<:ExactGeometry}) where {T<:SymType} → AbstractTens{1,3}
    curl(t::AbstractTens{1,2,T}, CS::CoordinateSystem{2,T,<:ExactGeometry}) where {T<:SymType} → T

Curl of the vector field `t`, defined intrinsically from the skew part of its
gradient: `curl(t) = −ε : ∇t`, the vector `𝐰` such that
`(∇t − ᵗ∇t) ⋅ 𝐚 = 𝐰 × 𝐚` for every `𝐚`, `ε` being the Levi-Civita tensor.

It is computed from the covariant components `vₖ = t ⋅ 𝐚ₖ`, whose plain
derivatives give it with no Christoffel symbol (see
[The curl](@ref th-curl)):

    curl(t) = Σₚ (1/J) ε̄ₚᵢₖ ∂ᵢvₖ 𝐚ₚ ,

`J = det[𝐚₁ 𝐚₂ 𝐚₃]` the signed volume of the natural basis and `ε̄` the
permutation symbol. The result is written in the basis and with the variance of
`t`. In the plane the curl is the number `(∂₁v₂ − ∂₂v₁)/J`, the component
normal to the plane.

If `CS` has been made the default with [`@set_coorsys`](@ref), the second
argument may be omitted. Other orders and dimensions are refused: the skew part
of the gradient, [`skewgrad`](@ref), is defined in any case.

# Examples
```jldoctest
julia> Spherical = coorsys_spherical() ; θ, ϕ, r = coordinates(Spherical) ;

julia> 𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ = unit_vectors(Spherical) ;

julia> components(curl(r * sin(θ) * 𝐞ᵠ, Spherical))   # a rigid rotation about 𝐞₃: twice the axis
3-element Vec{3, Sym{PythonCall.Py}}:
 -2⋅sin(θ)
         0
  2⋅cos(θ)
```

See also [`skewgrad`](@ref), [`grad`](@ref), [`divergence`](@ref).
"""
curl(t::AbstractTens{1, 3}, CS::CoordinateSystem{3, <:Number, <:ExactGeometry}) = _curl(t, CS)
curl(t::AbstractTens{1, 2}, CS::CoordinateSystem{2, <:Number, <:ExactGeometry}) = _curl(t, CS)
function curl(t::AbstractTens{order, dim}, CS::AbstractCoorSystem) where {order, dim}
    throw(
        ArgumentError(
            "curl: a vector field of dimension 2 or 3 on a coordinate system of the whole space is needed, " *
                "got a field of order $order and dimension $dim on a $(nameof(typeof(CS))) of dimension $(dimension(CS)) (an exact chart takes a tensor, a pointwise one a function); " *
                "the skew part of the gradient, `skewgrad(t, CS)` or `skew(grad(t, CS))`, is defined in any case."
        )
    )
end

function _curl(t::AbstractTens{1, dim}, CS::AbstractCoorSystem{dim}) where {dim}
    t = only_coords(CS, t)
    q = coordinates(CS)
    # vₖ = t ⋅ 𝐚ₖ; t = Σₖ vₖ grad qᵏ and curl(φ grad ψ) = grad φ × grad ψ.
    v = components(t, natural_basis(CS), (:cov,))
    J = _jacobian(CS)
    # The factor inside: a static vector of `Num` divided by a `Num` is ambiguous
    # between Tensors.jl and Symbolics.
    c = _epsilon_contraction((i, k) -> tdiff(v[k], q[i]) / J, Val(dim))
    return _curl_value(simprules(c, CS), t, CS)
end

# The contravariant components in the natural basis, written in the basis and
# with the variance of the field; in the plane, the normal component itself.
_curl_value(c, t, CS::AbstractCoorSystem{3}) =
    express(Tens(c, natural_basis(CS), (:cont,)), basis(t), variance(t))
_curl_value(c, t, ::AbstractCoorSystem{2}) = c

_jacobian(CS::AbstractCoorSystem) = _jacobian(core(CS).jacobian, CS)
_jacobian(J, ::AbstractCoorSystem) = J
_jacobian(::Nothing, CS::AbstractCoorSystem) = _volume_form(natural_basis(CS))

# `Tuple{T, Vararg{T, M}}`: at least one coordinate, which also binds `T` —
# `NTuple{dim, T}` accepts the empty tuple and leaves it bound by nothing.
"""
    coorsys_cartesian(; coords = symbols("x y z", real = true))
    coorsys_cartesian(coords)
    coorsys_cartesian(Val(dim))
    coorsys_cartesian(T; coords)

Return the Cartesian coordinate system, in which the natural and normalized
bases both coincide with the canonical one and all Christoffel symbols vanish.
Its dimension is the number of coordinates, whatever it is; `Val(dim)` takes
the default SymPy coordinates of [`init_cartesian`](@ref)`(dim)`. The
coordinates are given as a keyword or positionally; the type form, `T = Sym`
or `T = Num`, takes the default symbols of that type.

# Examples

The divergence of a general symmetric order-2 field, which in cartesian
coordinates reduces to the plain sum of partial derivatives:

```jldoctest
julia> Cartesian = coorsys_cartesian() ; 𝐗 = coordinates(Cartesian) ;

julia> ℬ = normalized_basis(Cartesian) ;

julia> 𝛔 = Tens(SymmetricTensor{2,3}((i, j) -> SymFunction(string("σ", i, j), real = true)(𝐗...))) ;

julia> components(divergence(𝛔, Cartesian))
3-element Vec{3, Sym{PythonCall.Py}}:
 Derivative(σ11(x, y, z), x) + Derivative(σ21(x, y, z), y) + Derivative(σ31(x, y, z), z)
 Derivative(σ21(x, y, z), x) + Derivative(σ22(x, y, z), y) + Derivative(σ32(x, y, z), z)
 Derivative(σ31(x, y, z), x) + Derivative(σ32(x, y, z), y) + Derivative(σ33(x, y, z), z)
```

which is `divergence(𝛔)ᵢ = ∂ⱼσᵢⱼ`.

See also [`coorsys_polar`](@ref), [`coorsys_cylindrical`](@ref),
[`coorsys_spherical`](@ref), [`@set_coorsys`](@ref).
"""
function coorsys_cartesian(coords::Tuple{T, Vararg{T, M}}) where {T <: SymType, M}
    dim = M + 1
    𝐗, 𝐄, ℬ = init_cartesian(coords)
    OM = sum([𝐗[i] * 𝐄[i] for i in 1:dim])
    χᵢ = ntuple(_ -> one(eltype(coords)), dim)
    return CoordinateSystem(OM, coords, ℬ, χᵢ; jacobian = one(eltype(coords)))
end
coorsys_cartesian(::Val{<:Sym}, coords) = coorsys_cartesian(coords)
coorsys_cartesian(::Val{Num}, coords) = coorsys_cartesian(coords)
coorsys_cartesian(::Val{Num}; coords = Tuple(@variables x y z)) = coorsys_cartesian(coords)


"""
    coorsys_polar(; coords = (symbols("r", positive = true), symbols("θ", real = true)), canonical = false)
    coorsys_polar(coords; canonical = false)
    coorsys_polar(T; coords, canonical = false)

Return the polar coordinate system, of coordinates given as a keyword or
positionally, or the default symbols of the type `T` (`Sym` or `Num`).

# Examples
```jldoctest
julia> Polar = coorsys_polar() ; r, θ = coordinates(Polar) ; 𝐞ʳ, 𝐞ᶿ = unit_vectors(Polar) ;

julia> f = SymFunction("f", real = true)(r, θ) ;

julia> simplify(laplacian(f, Polar) - (diff(f, r, 2) + diff(f, r) / r + diff(f, θ, 2) / r^2))
0
``` 
"""
function coorsys_polar(coords::NTuple{2, T}; canonical = false) where {T <: SymType}
    (r, θ), (𝐞ʳ, 𝐞ᶿ), ℬᵖ = init_polar(coords, canonical = canonical)
    OM = r * 𝐞ʳ
    return CoordinateSystem(OM, coords, ℬᵖ, (one(eltype(coords)), r); jacobian = r)
end
coorsys_polar(::Val{<:Sym}, coords; canonical = false) = coorsys_polar(coords; canonical = canonical)
coorsys_polar(::Val{Num}, coords; canonical = false) = coorsys_polar(coords; canonical = canonical)
coorsys_polar(::Val{Num}; coords = Tuple(@variables r θ), canonical = false) = coorsys_polar(coords; canonical = canonical)


"""
    coorsys_cylindrical(; coords = (symbols("r", positive = true), symbols("θ", real = true), symbols("z", real = true)), canonical = false)
    coorsys_cylindrical(coords; canonical = false)
    coorsys_cylindrical(T; coords, canonical = false)

Return the cylindrical coordinate system, of coordinates given as a keyword or
positionally, or the default symbols of the type `T` (`Sym` or `Num`).

# Examples
```jldoctest
julia> Cylindrical = coorsys_cylindrical() ; r, θ, z = coordinates(Cylindrical) ; ℬᶜ = normalized_basis(Cylindrical) ;

julia> vʳ, vᶿ, vᶻ = (SymFunction(name, real = true)(r, θ, z) for name in ("vʳ", "vᶿ", "vᶻ")) ;

julia> 𝐯 = Tens(Vec{3}((vʳ, vᶿ, vᶻ)), ℬᶜ) ;

julia> simplify(divergence(𝐯, Cylindrical) - (diff(vʳ, r) + vʳ / r + diff(vᶿ, θ) / r + diff(vᶻ, z)))
0
``` 
"""
function coorsys_cylindrical(coords::NTuple{3, T}; canonical = false) where {T <: SymType}
    (r, θ, z), (𝐞ʳ, 𝐞ᶿ, 𝐞ᶻ), ℬᶜ = init_cylindrical(coords, canonical = canonical)
    OM = r * 𝐞ʳ + z * 𝐞ᶻ

    return CoordinateSystem(OM, coords, ℬᶜ, (one(eltype(coords)), r, one(eltype(coords))); jacobian = r)
end
coorsys_cylindrical(::Val{<:Sym}, coords; canonical = false) = coorsys_cylindrical(coords; canonical = canonical)
coorsys_cylindrical(::Val{Num}, coords; canonical = false) = coorsys_cylindrical(coords; canonical = canonical)
coorsys_cylindrical(::Val{Num}; coords = Tuple(@variables r θ z), canonical = false) = coorsys_cylindrical(coords; canonical = canonical)


"""
    coorsys_spherical(; coords = (symbols("θ", real = true), symbols("ϕ", real = true), symbols("r", positive = true)), canonical = false)
    coorsys_spherical(coords; canonical = false)
    coorsys_spherical(T; coords, canonical = false)

Return the spherical coordinate system, of coordinates given as a keyword or
positionally, or the default symbols of the type `T` (`Sym` or `Num`).

# Examples
```jldoctest
julia> Spherical = coorsys_spherical() ; θ, ϕ, r = coordinates(Spherical) ; 𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ = unit_vectors(Spherical) ;

julia> σʳʳ, σᶿᶿ, σᵠᵠ = (SymFunction(name, real = true)(r) for name in ("σʳʳ", "σᶿᶿ", "σᵠᵠ")) ;

julia> 𝛔 = σʳʳ * 𝐞ʳ ⊗ 𝐞ʳ + σᶿᶿ * 𝐞ᶿ ⊗ 𝐞ᶿ + σᵠᵠ * 𝐞ᵠ ⊗ 𝐞ᵠ ;

julia> div𝛔 = divergence(𝛔, Spherical)
TensND.TensRotated{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}, RotatedBasis{3, Sym{PythonCall.Py}}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
 r*(-σᵠᵠ(r)*sin(2*θ)/(2*r^2*sin(θ)^2) + σᶿᶿ(r)/(r^2*tan(θ)))
                                                           0
    Derivative(σʳʳ(r), r) + 2*σʳʳ(r)/r - σᵠᵠ(r)/r - σᶿᶿ(r)/r
→ basis: 3×3 Matrix{Sym{PythonCall.Py}}:
 cos(θ)⋅cos(ϕ)  -sin(ϕ)  sin(θ)⋅cos(ϕ)
 sin(ϕ)⋅cos(θ)   cos(ϕ)  sin(θ)⋅sin(ϕ)
       -sin(θ)        0         cos(θ)

julia> simplify(div𝛔 ⋅ 𝐞ʳ - (diff(σʳʳ, r) + (2σʳʳ - σᶿᶿ - σᵠᵠ) / r))   # the radial equilibrium
0
``` 
"""
function coorsys_spherical(coords::NTuple{3, T}; canonical = false) where {T <: SymType}
    (θ, ϕ, r), (𝐞ᶿ, 𝐞ᵠ, 𝐞ʳ), ℬˢ = init_spherical(coords, canonical = canonical)
    OM = r * 𝐞ʳ
    rules = Dict(abs(sin(θ)) => sin(θ), transpose(tan(θ)) => tan(θ), 1 // 1 => 1, 2 // 1 => 2)
    return CoordinateSystem(OM, coords, ℬˢ, (r, r * sin(θ), one(eltype(coords))); rules = rules, jacobian = r^2 * sin(θ))
end
coorsys_spherical(::Val{<:Sym}, coords; canonical = false) = coorsys_spherical(coords; canonical = canonical)
coorsys_spherical(::Val{Num}, coords; canonical = false) = coorsys_spherical(coords; canonical = canonical)
coorsys_spherical(::Val{Num}; coords = Tuple(@variables θ ϕ r), canonical = false) = coorsys_spherical(coords; canonical = canonical)

"""
    coorsys_spheroidal(; coords = (ϕ, p, q), c = c, tmp_coords = (p̄, q̄))
    coorsys_spheroidal(coords, c = c, tmp_coords = (p̄, q̄))
    coorsys_spheroidal(T; coords, c, tmp_coords)

Return the prolate spheroidal coordinate system of axis `𝐞₃` and semi-focal
distance `c` (see [`ProlateSpheroidalChart`](@ref)), with coordinates
`(ϕ, p, q)`, `-1 ≤ p ≤ 1`, `q ≥ 1`. The position vector is written with the
auxiliary symbols `p̄ = √(1-p²)` and `q̄ = √(q²-1)`, which the derivatives
replace by their expressions.

The default symbols (`ϕ`, `p` real, `q`, `c`, `p̄`, `q̄` positive) are SymPy's
and need `SymPyPythonCall`.

# Examples
```jldoctest
julia> Spheroidal = coorsys_spheroidal() ; OM = position_vector(Spheroidal)
TensND.TensCanonical{1, 3, Sym{PythonCall.Py}, Vec{3, Sym{PythonCall.Py}}}
→ array: 3-element Vec{3, Sym{PythonCall.Py}}:
 c⋅p̄⋅q̄⋅cos(ϕ)
 c⋅p̄⋅q̄⋅sin(ϕ)
        c⋅p⋅q
→ basis: 3×3 TensND.Id2{3, Sym{PythonCall.Py}}:
 1  ⋅  ⋅
 ⋅  1  ⋅
 ⋅  ⋅  1

julia> simplify(laplacian(OM[1]^2, Spheroidal))   # the Laplacian of x₁²
2
```

See also [`coorsys_spheroidal_oblate`](@ref), [`coorsys_ellipsoidal`](@ref).
"""
coorsys_spheroidal(coords::NTuple{3, T}, c, tmp_coords) where {T <: SymType} =
    _coorsys_spheroidal(ProlateSpheroidalChart(c), coords, tmp_coords)
coorsys_spheroidal(::Val{<:Sym}, coords, c, tmp_coords) = coorsys_spheroidal(coords, c, tmp_coords)
coorsys_spheroidal(::Val{Num}, coords, c = (@variables c)[1], tmp_coords = Tuple(@variables p̄ q̄)) =
    coorsys_spheroidal(coords, c, tmp_coords)
coorsys_spheroidal(
    ::Val{Num}; coords = Tuple(@variables ϕ p q),
    c = (@variables c)[1], tmp_coords = Tuple(@variables p̄ q̄)
) = coorsys_spheroidal(coords, c, tmp_coords)

"""
    coorsys_spheroidal_oblate(; coords = (ϕ, p, τ), c = c, tmp_coords = (p̄, τ̄))
    coorsys_spheroidal_oblate(coords, c = c, tmp_coords = (p̄, τ̄))
    coorsys_spheroidal_oblate(T; coords, c, tmp_coords)

Return the oblate spheroidal coordinate system of axis `𝐞₃` and semi-focal
distance `c` (see [`OblateSpheroidalChart`](@ref)), with coordinates
`(ϕ, p, τ)`, `-1 ≤ p ≤ 1`, `τ ≥ 0`. The position vector is written with the
auxiliary symbols `p̄ = √(1-p²)` and `τ̄ = √(τ²+1)`.

# Examples
```jldoctest
julia> Oblate = coorsys_spheroidal_oblate() ; lame_coefficients(Oblate)
(c*sqrt(1 - p^2)*sqrt(τ^2 + 1), c*sqrt(p^2 + τ^2)/sqrt(1 - p^2), c*sqrt(p^2 + τ^2)/sqrt(τ^2 + 1))
```

See also [`coorsys_spheroidal`](@ref), [`coorsys_ellipsoidal`](@ref).
"""
coorsys_spheroidal_oblate(coords::NTuple{3, T}, c, tmp_coords) where {T <: SymType} =
    _coorsys_spheroidal(OblateSpheroidalChart(c), coords, tmp_coords)
coorsys_spheroidal_oblate(::Val{<:Sym}, coords, c, tmp_coords) = coorsys_spheroidal_oblate(coords, c, tmp_coords)
coorsys_spheroidal_oblate(::Val{Num}, coords, c = (@variables c)[1], tmp_coords = Tuple(@variables p̄ τ̄)) =
    coorsys_spheroidal_oblate(coords, c, tmp_coords)
coorsys_spheroidal_oblate(
    ::Val{Num}; coords = Tuple(@variables ϕ p τ),
    c = (@variables c)[1], tmp_coords = Tuple(@variables p̄ τ̄)
) = coorsys_spheroidal_oblate(coords, c, tmp_coords)

# Both spheroidal systems: the Lamé coefficients and the unit vectors are the
# closed forms of the chart, evaluated on the symbols.
function _coorsys_spheroidal(chart::_SpheroidalChart, coords::NTuple{3, T}, tmp_coords) where {T <: SymType}
    ϕ, p, q = coords
    p̄, q̄ = tmp_coords
    c, s = chart.c, _spheroidal_sign(chart)
    OM = Tens(c * [p̄ * q̄ * cos(ϕ), p̄ * q̄ * sin(ϕ), p * q])
    ℬ = RotatedBasis(Matrix{T}(_frame(chart, coords)))
    tmp_var = Dict(1 - p^2 => p̄^2, q^2 - s => q̄^2)
    to_coords = Dict(p̄ => sqrt(1 - p^2), q̄ => sqrt(q^2 - s))
    χ = _lame(chart, coords)
    # A right-handed frame: the signed volume of the natural basis is Πχᵢ.
    return CoordinateSystem(
        OM, coords, ℬ, χ, tmp_coords, (c,);
        tmp_var = tmp_var, to_coords = to_coords, jacobian = prod(χ)
    )
end

"""
    coorsys_ellipsoidal(; coords = (ρ, μ, ν), h = (h₂, h₃), tmp_coords = (ρ̄₂, ρ̄₃, μ̄₂, μ̄₃, ν̄₂, ν̄₃))
    coorsys_ellipsoidal(coords, h = (h₂, h₃), tmp_coords = (ρ̄₂, ρ̄₃, μ̄₂, μ̄₃, ν̄₂, ν̄₃))
    coorsys_ellipsoidal(T; coords, h, tmp_coords)

Return the ellipsoidal coordinate system of semi-focal distances `h₂ > h₃ > 0`
(see [`EllipsoidalChart`](@ref)), with coordinates `(ρ, μ, ν)`,
`ν² ≤ h₃² ≤ μ² ≤ h₂² ≤ ρ²`. The position vector is written with the auxiliary
symbols

    ρ̄₂ = √(ρ²-h₂²), ρ̄₃ = √(ρ²-h₃²), μ̄₂ = √(h₂²-μ²), μ̄₃ = √(μ²-h₃²), ν̄₂ = √(h₂²-ν²), ν̄₃ = √(h₃²-ν²),

which the derivatives replace by their expressions.

# Examples
```jldoctest
julia> Ellipsoidal = coorsys_ellipsoidal() ; x₁, x₂, x₃ = position_vector(Ellipsoidal) ;

julia> tsimplify(laplacian(x₁^2 - x₃^2, Ellipsoidal))
0
```

See also [`coorsys_spheroidal`](@ref), [`coorsys_spheroidal_oblate`](@ref).
"""
function coorsys_ellipsoidal(coords::NTuple{3, T}, h::NTuple{2}, tmp_coords::NTuple{6}) where {T <: SymType}
    ρ, μ, ν = coords
    h₂, h₃ = h
    ρ̄₂, ρ̄₃, μ̄₂, μ̄₃, ν̄₂, ν̄₃ = tmp_coords
    chart = EllipsoidalChart(h₂, h₃)
    h₁ = sqrt(h₂^2 - h₃^2)
    OM = Tens([ρ * μ * ν / (h₂ * h₃), ρ̄₃ * μ̄₃ * ν̄₃ / (h₁ * h₃), ρ̄₂ * μ̄₂ * ν̄₂ / (h₁ * h₂)])
    # The triad is orthonormal and left-handed in the order (ρ, μ, ν).
    ℬ = RotatedBasis(Matrix{T}(_frame(chart, coords)), Val(3), false)
    tmp_var = Dict(
        ρ^2 - h₂^2 => ρ̄₂^2, ρ^2 - h₃^2 => ρ̄₃^2, h₂^2 - μ^2 => μ̄₂^2,
        μ^2 - h₃^2 => μ̄₃^2, h₂^2 - ν^2 => ν̄₂^2, h₃^2 - ν^2 => ν̄₃^2,
    )
    to_coords = Dict(
        ρ̄₂ => sqrt(ρ^2 - h₂^2), ρ̄₃ => sqrt(ρ^2 - h₃^2), μ̄₂ => sqrt(h₂^2 - μ^2),
        μ̄₃ => sqrt(μ^2 - h₃^2), ν̄₂ => sqrt(h₂^2 - ν^2), ν̄₃ => sqrt(h₃^2 - ν^2),
    )
    χ = _lame(chart, coords)
    # Left-handed: the signed volume of the natural basis is −Πχᵢ.
    return CoordinateSystem(
        OM, coords, ℬ, χ, tmp_coords, (h₂, h₃);
        tmp_var = tmp_var, to_coords = to_coords, jacobian = -prod(χ)
    )
end
coorsys_ellipsoidal(::Val{<:Sym}, coords, h, tmp_coords) = coorsys_ellipsoidal(coords, h, tmp_coords)
coorsys_ellipsoidal(::Val{Num}, coords, h = Tuple(@variables h₂ h₃), tmp_coords = Tuple(@variables ρ̄₂ ρ̄₃ μ̄₂ μ̄₃ ν̄₂ ν̄₃)) =
    coorsys_ellipsoidal(coords, h, tmp_coords)
coorsys_ellipsoidal(
    ::Val{Num}; coords = Tuple(@variables ρ μ ν),
    h = Tuple(@variables h₂ h₃), tmp_coords = Tuple(@variables ρ̄₂ ρ̄₃ μ̄₂ μ̄₃ ν̄₂ ν̄₃)
) = coorsys_ellipsoidal(coords, h, tmp_coords)

"""
    coorsys_toroidal(; coords = (ϕ, α, β), a = a, tmp_coords = (d̄,))
    coorsys_toroidal(coords, a = a, tmp_coords = (d̄,))
    coorsys_toroidal(T; coords, a, tmp_coords)

Return the toroidal coordinate system of axis `𝐞₃` and focal radius `a` (see
[`ToroidalChart`](@ref)), with coordinates `(ϕ, α, β)`, `α ≥ 0`,
`-π < β ≤ π`. The position vector is written with the auxiliary symbol
`d̄ = cosh α - cos β`, which the derivatives replace by its expression.

The default symbols (`ϕ`, `β` real, `α`, `a`, `d̄` positive) are SymPy's and need
`SymPyPythonCall`.

# Examples
```jldoctest
julia> Toroidal = coorsys_toroidal() ; lame_coefficients(Toroidal)
(a*sinh(α)/(-cos(β) + cosh(α)), a/(-cos(β) + cosh(α)), a/(-cos(β) + cosh(α)))
```

See also [`coorsys_spheroidal`](@ref), [`coorsys_ellipsoidal`](@ref).
"""
function coorsys_toroidal(coords::NTuple{3, T}, a, tmp_coords::NTuple{1}) where {T <: SymType}
    ϕ, α, β = coords
    d̄ = tmp_coords[1]
    chart = ToroidalChart(a)
    OM = Tens(a * [sinh(α) * cos(ϕ) / d̄, sinh(α) * sin(ϕ) / d̄, sin(β) / d̄])
    ℬ = RotatedBasis(Matrix{T}(_frame(chart, coords)))
    tmp_var = Dict(cosh(α) - cos(β) => d̄)
    to_coords = Dict(d̄ => cosh(α) - cos(β))
    χ = _lame(chart, coords)
    # A right-handed frame: the signed volume of the natural basis is Πχᵢ.
    return CoordinateSystem(
        OM, coords, ℬ, χ, tmp_coords, (a,);
        tmp_var = tmp_var, to_coords = to_coords, jacobian = prod(χ)
    )
end
coorsys_toroidal(::Val{<:Sym}, coords, a, tmp_coords) = coorsys_toroidal(coords, a, tmp_coords)
coorsys_toroidal(::Val{Num}, coords, a = (@variables a)[1], tmp_coords = Tuple(@variables d̄)) =
    coorsys_toroidal(coords, a, tmp_coords)
coorsys_toroidal(
    ::Val{Num}; coords = Tuple(@variables ϕ α β),
    a = (@variables a)[1], tmp_coords = Tuple(@variables d̄)
) = coorsys_toroidal(coords, a, tmp_coords)


for cs in (
        :coorsys_cartesian, :coorsys_polar, :coorsys_cylindrical, :coorsys_spherical,
        :coorsys_spheroidal, :coorsys_spheroidal_oblate, :coorsys_ellipsoidal,
        :coorsys_toroidal,
    )
    @eval $cs(T::Type, args...; kwargs...) = $cs(Val(T), args...; kwargs...)
end


# ── The default coordinate system ────────────────────────────────────────────
#
# The default chart is data held in a reference, and the single-argument forms
# of `grad`, `divergence`, … are ordinary methods defined once, below. Methods
# evaluated into the module by `@set_coorsys` would mutate the method table
# globally — invalidating compiled code, invisibly at the call site — and a
# default-chart `∂(t, x)` would be more specific than the plain derivative with
# respect to the symbol `x` and silently turn it into a covariant derivative.
# `∂` therefore has **no** default-chart method: it keeps its one meaning.

# One reference holds the whole default — the chart, the letter of its vectors
# and the names of its coordinates — so that a reader never sees parts of two
# different `set_coorsys!` calls.
const _DEFAULT_COORSYS = Ref{Any}(nothing)      # `nothing` or `(; CS, vec, coords)`

"""
    set_coorsys!(CS; vec = '𝐞', coords = nothing) → CS

Make `CS` the default coordinate system, so that [`grad`](@ref),
[`symgrad`](@ref), [`skewgrad`](@ref), [`divergence`](@ref), [`curl`](@ref),
[`laplacian`](@ref), [`hess`](@ref) and [`pprint`](@ref) may be called with a single argument.

`vec` and `coords` control how [`pprint`](@ref) names the basis vectors.
The macro [`@set_coorsys`](@ref) is a thin wrapper over this function.

!!! note "`∂` is deliberately not affected"
    `∂(t, x)` always means the plain derivative of `t` with respect to the
    symbol `x`, whether or not a default chart is set. For the covariant
    derivative, pass the system explicitly: `∂(t, x, CS)`.

See also [`default_coorsys`](@ref), [`unset_coorsys!`](@ref).
"""
function set_coorsys!(CS::AbstractCoorSystem; vec::Char = '𝐞', coords = nothing)
    _DEFAULT_COORSYS[] = (; CS, vec, coords)
    return CS
end

"""
    default_coorsys() → AbstractCoorSystem

The coordinate system installed by [`set_coorsys!`](@ref) or
[`@set_coorsys`](@ref). Throws if none has been set.
"""
function default_coorsys()
    d = _DEFAULT_COORSYS[]
    d === nothing && error(
        "no default coordinate system is set: call `set_coorsys!(CS)` " *
            "(or `@set_coorsys CS`), or pass the system explicitly as the last argument."
    )
    return d.CS
end

"""
    unset_coorsys!()

Forget the default coordinate system installed by [`set_coorsys!`](@ref), with
the letter and the coordinate names it gave [`pprint`](@ref).
"""
function unset_coorsys!()
    _DEFAULT_COORSYS[] = nothing
    return nothing
end

# Single-argument forms, defined once and for all.
#
# One method per kind of argument: a single `Union{T, AbstractTens} where
# {T <: SymType}` would bind `T` to nothing for an `AbstractTens`, a signature
# Julia accepts and can never dispatch on.
for OP in (:grad, :symgrad, :laplacian, :hess)
    @eval $OP(t::AbstractTens) = $OP(t, default_coorsys())
    @eval $OP(t::T) where {T <: SymType} = $OP(t, default_coorsys())
end
divergence(t::AbstractTens) = divergence(t, default_coorsys())
skewgrad(t::AbstractTens) = skewgrad(t, default_coorsys())
curl(t::AbstractTens) = curl(t, default_coorsys())

"""
    @set_coorsys CS [vec] [coords]

Make `CS` the default coordinate system for the differential operators, so they
can be called with one argument.

Equivalent to [`set_coorsys!`](@ref)`(CS; vec, coords)`; kept as a macro for
familiarity. It does not define any method, it only
stores the system, and it leaves the meaning of `∂(t, x)` untouched.

# Examples
```jldoctest
julia> Spherical = coorsys_spherical() ; θ, ϕ, r = coordinates(Spherical) ;

julia> @set_coorsys Spherical ;

julia> laplacian(1 / r)      # one argument
0
```

See also [`set_coorsys!`](@ref), [`default_coorsys`](@ref),
[`unset_coorsys!`](@ref).
"""
macro set_coorsys(CS = coorsys_cartesian(), vec = '𝐞', coords = nothing)
    m = @__MODULE__
    return quote
        $m.set_coorsys!($(esc(CS)); vec = $(esc(vec)), coords = $(esc(coords)))
    end
end

# One-argument `pprint` uses the default chart when one is set, so that a
# result prints with the chart's own coordinate names (`𝐞ʳ`, `𝐞ᶿ`, …) rather
# than with numbered basis vectors. Without a default it falls through to the
# generic method in `tens.jl`.
function pprint(t::AbstractTens{order, dim, T}) where {order, dim, T <: SymType}
    d = _DEFAULT_COORSYS[]
    d === nothing && return pprint(t; vec = '𝐞', coords = ntuple(i -> i, dim))
    dimension(d.CS) != dim && return pprint(t; vec = d.vec, coords = ntuple(i -> i, dim))
    coords = d.coords === nothing ? string.(coordinates(d.CS)) : d.coords
    length(coords) == dim - 1 && (coords = (coords..., dim))
    return pprint(express(t, normalized_basis(d.CS)); vec = d.vec, coords = coords)
end

function pprint(t::AbstractTens{order, dim, T}, CS::AbstractCoorSystem; vec = '𝐞') where {order, dim, T}
    coords = string.(coordinates(CS))
    ℬ = normalized_basis(CS)
    return pprint(express(t, ℬ); vec = vec, coords = coords)
end

export ∂, AbstractGeometry, ExactGeometry, PointwiseGeometry, CoordinateSystem, lame_coefficients, christoffel, nderiv
export grad, symgrad, skewgrad, divergence, curl, laplacian, hess
export normalized_basis, natural_basis, natural_vectors, unit_vectors, coordinates, position_vector
export coorsys_cartesian, coorsys_polar, coorsys_cylindrical, coorsys_spherical
export coorsys_spheroidal, coorsys_spheroidal_oblate, coorsys_ellipsoidal, coorsys_toroidal
export @set_coorsys, set_coorsys!, default_coorsys, unset_coorsys!
