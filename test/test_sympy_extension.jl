# SymPyPythonCall is a weak dependency: `using TensND` loads neither it nor
# PythonCall, and what calls Python lives in `TensNDSymPyPythonCallExt`. With it
# loaded, the constructors called without coordinates build the same SymPy
# symbols as before (their names and assumptions); without it, they say what to
# load, and a cartesian frame of an unsupported dimension says why it has no
# default.

@testsection "SymPyPythonCall as an extension" begin
    ext = Base.get_extension(TensND, :TensNDSymPyPythonCallExt)
    @test ext isa Module

    # The default coordinates, against the symbols written out.
    x, y, z = symbols("x y z", real = true)
    r, θ, ϕ = symbols("r", positive = true), symbols("θ", real = true), symbols("ϕ", real = true)
    @test coordinates(coorsys_cartesian()) == (x, y, z)
    @test coordinates(coorsys_cartesian(Val(Sym))) == (x, y, z)
    @test coordinates(coorsys_polar()) == (r, θ)
    @test coordinates(coorsys_polar(Val(Sym); canonical = true)) == (r, θ)
    @test coordinates(coorsys_cylindrical()) == (r, θ, symbols("z", real = true))
    @test coordinates(coorsys_cylindrical(Val(Sym))) == coordinates(coorsys_cylindrical())
    @test coordinates(coorsys_spherical()) == (θ, ϕ, r)
    @test coordinates(coorsys_spherical(Val(Sym))) == (θ, ϕ, r)
    spheroidal = (symbols("ϕ", real = true), symbols("p", real = true), symbols("q", positive = true))
    @test coordinates(coorsys_spheroidal()) == spheroidal
    @test coordinates(coorsys_spheroidal(spheroidal)) == spheroidal
    @test coordinates(coorsys_spheroidal(Val(Sym))) == spheroidal
    # The oblate and ellipsoidal systems: coordinates and focal distances.
    oblate = (symbols("ϕ", real = true), symbols("p", real = true), symbols("τ", positive = true))
    @test coordinates(coorsys_spheroidal_oblate()) == oblate
    @test coordinates(coorsys_spheroidal_oblate(oblate)) == oblate
    @test coordinates(coorsys_spheroidal_oblate(Val(Sym))) == oblate
    @test TensND.core(coorsys_spheroidal_oblate()).params == (symbols("c", positive = true),)
    @test TensND.core(coorsys_spheroidal_oblate()).tmp_coords == symbols("p̄ τ̄", positive = true)
    ellipsoidal = (symbols("ρ", positive = true), symbols("μ", positive = true), symbols("ν", real = true))
    @test coordinates(coorsys_ellipsoidal()) == ellipsoidal
    @test coordinates(coorsys_ellipsoidal(ellipsoidal)) == ellipsoidal
    @test coordinates(coorsys_ellipsoidal(Val(Sym))) == ellipsoidal
    @test TensND.core(coorsys_ellipsoidal()).params == symbols("h₂ h₃", positive = true)
    @test TensND.core(coorsys_ellipsoidal(Val(Sym))).params == symbols("h₂ h₃", positive = true)
    # The toroidal system: coordinates, focal radius and auxiliary symbol.
    toroidal = (symbols("ϕ", real = true), symbols("α", positive = true), symbols("β", real = true))
    @test coordinates(coorsys_toroidal()) == toroidal
    @test coordinates(coorsys_toroidal(toroidal)) == toroidal
    @test coordinates(coorsys_toroidal(Val(Sym))) == toroidal
    @test TensND.core(coorsys_toroidal()).params == (symbols("a", positive = true),)
    @test TensND.core(coorsys_toroidal(Val(Sym))).tmp_coords == (symbols("d̄", positive = true),)
    @test first(init_cartesian()) == (x, y, z)
    @test first(init_cartesian(2)) == symbols("x y", real = true)
    @test first(init_polar()) == symbols("r θ", real = true)
    @test first(init_cylindrical()) == (r, symbols("θ z", real = true)...)
    @test first(init_spherical()) == (symbols("θ ϕ", real = true)..., r)
    @test first(init_rotated()) == symbols("θ ϕ ψ", real = true)
    @test first(init_cartesian(4)) == symbols("x1 x2 x3 x4", real = true)   # beyond dimension 3

    # Loaded, the extension adds nothing to a `MethodError`.
    @test sprint(TensND._sympy_defaults_hint, MethodError(coorsys_polar, ()), Any[], Any[]) == ""

    # Without SymPyPythonCall, in a process of its own.
    code = """
    using TensND
    print(any(m -> nameof(m) == :PythonCall, values(Base.loaded_modules)), " ")
    try
        coorsys_spherical()
    catch err
        print(sprint(showerror, err))
    end
    """
    out = read(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`, String)
    @test startswith(out, "false ")
    @test occursin("using SymPyPythonCall", out)
end

# The coordinates and the constants of a constructor are positional or keywords:
# `coorsys_cartesian(coords = …)` is what the docstrings show.
@testsection "Coordinates as keywords" begin
    X = symbols("a b c", real = true)
    @test coordinates(coorsys_cartesian(coords = X)) == X
    @test coordinates(coorsys_cartesian(Sym; coords = X)) == X
    @test coordinates(coorsys_polar(coords = X[1:2], canonical = true)) == X[1:2]
    @test coordinates(coorsys_cylindrical(Sym; coords = X)) == X
    @test coordinates(coorsys_spherical(coords = X)) == X
    k = symbols("k", positive = true)
    for f in (coorsys_spheroidal, coorsys_spheroidal_oblate)
        @test coordinates(f(coords = X)) == X
        @test TensND.core(f(c = k)).params == (k,)
        @test TensND.core(f(Sym; c = k)).params == (k,)
        @test coordinates(f(Val(Sym), X)) == X
    end
    @test TensND.core(coorsys_ellipsoidal(h = (k, 2k))).params == (k, 2k)
    @test coordinates(coorsys_ellipsoidal(Sym; coords = X)) == X
    @test coordinates(coorsys_ellipsoidal(Val(Sym), X)) == X
    @test TensND.core(coorsys_toroidal(a = k)).params == (k,)
    @test TensND.core(coorsys_toroidal(Sym; a = k)).params == (k,)
    @test coordinates(coorsys_toroidal(Val(Sym), X)) == X
    @test init_cartesian(coords = X)[1] == X
    @test init_polar(coords = X[1:2])[1] == X[1:2]
    @test init_cylindrical(coords = X)[1] == X
    @test init_spherical(coords = X)[1] == X
    @test init_rotated(coords = X)[1] == X
    Num = TensND.Symbolics.Num
    Y = Tuple(TensND.Symbolics.@variables p q s)
    for f in (coorsys_cartesian, coorsys_cylindrical, coorsys_spherical)
        @test isequal(coordinates(f(Num; coords = Y)), Y)
        @test isequal(coordinates(f(Num, Y)), Y)
    end
    @test isequal(coordinates(coorsys_polar(Num; coords = Y[1:2])), Y[1:2])
    @test isequal(coordinates(coorsys_polar(Num, Y[1:2])), Y[1:2])
    for f in (coorsys_spheroidal, coorsys_spheroidal_oblate, coorsys_ellipsoidal, coorsys_toroidal)
        @test isequal(coordinates(f(Num; coords = Y)), Y)
        @test isequal(coordinates(f(Num, Y)), Y)
    end
end
