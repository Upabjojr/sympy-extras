"""Vector calculus in orthogonal coordinates: the tables of the
textbooks, the identities curl grad = 0 and div curl = 0, the Laplacian
against the Laplace-Beltrami operator of the metric, and the operators
computed in Cartesian coordinates through the change of variables."""
from __future__ import annotations

import pytest
import sympy

from sympy_extras.core import Function, Integer, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.diffgeom import Metric
from sympy_extras.functions import cos, exp, sin, sqrt
from sympy_extras.interop import sympy_expr, to_sympy
from sympy_extras.simplify.normalform import normal_form
from sympy_extras.vector import OrthogonalCoordinates, cartesian, cylindrical, spherical

x, y, z, r, theta, phi, rho, u, v = (Symbol(s) for s in ['x', 'y', 'z', 'r', 'theta', 'phi', 'rho', 'u', 'v'])


def test_tables() -> None:
    S = spherical(r, theta, phi)
    f = Function('f')(r, theta, phi)
    # Arfken, Weber, Harris, eqs. (3.156)-(3.158)
    assert S.gradient(f) == [f.diff(r), f.diff(theta)/r, f.diff(phi)/(r*sin(theta))]
    expected = (f.diff(r, 2) + 2*f.diff(r)/r + f.diff(theta, 2)/r**2 + cos(theta)*f.diff(theta)/(r**2*sin(theta))
                + f.diff(phi, 2)/(r**2*sin(theta)**2))
    assert normal_form(S.laplacian(f) - expected) == 0
    Fr, Ft, Fp = (Function(name)(r, theta, phi) for name in ['Fr', 'Ft', 'Fp'])
    divergence = (r**2*Fr).diff(r)/r**2 + (sin(theta)*Ft).diff(theta)/(r*sin(theta)) + Fp.diff(phi)/(r*sin(theta))
    assert normal_form(S.divergence([Fr, Ft, Fp]) - divergence) == 0
    curl = S.curl([Fr, Ft, Fp])
    assert normal_form(curl[0] - ((sin(theta)*Fp).diff(theta) - Ft.diff(phi))/(r*sin(theta))) == 0
    assert normal_form(curl[1] - (Fr.diff(phi)/sin(theta) - (r*Fp).diff(r))/r) == 0
    assert normal_form(curl[2] - ((r*Ft).diff(r) - Fr.diff(theta))/r) == 0
    C = cylindrical(rho, phi, z)
    g = Function('g')(rho, phi, z)
    assert normal_form(C.laplacian(g) - ((rho*g.diff(rho)).diff(rho)/rho + g.diff(phi, 2)/rho**2 + g.diff(z, 2))) == 0
    assert C.volume_element() == rho and S.volume_element() == r**2*sin(theta)
    assert cartesian(x, y, z).laplacian(x**2*y + z**3) == 2*y + 6*z


def test_identities() -> None:
    systems = [spherical(r, theta, phi), cylindrical(rho, phi, z),
               OrthogonalCoordinates.from_transformation([u, v, z], [(u**2 - v**2)/2, u*v, z])]
    for system in systems:
        a, b, c = system.coordinates
        scalar = a**2*sin(b) + c*a + exp(c)*b
        field: list[Expr] = [a*b, sin(b)*c + a**2, a*c**2 + b]
        assert system.curl(system.gradient(scalar)) == [0, 0, 0]
        assert system.divergence(system.curl(field)) == 0
        assert normal_form(system.laplacian(scalar) - system.divergence(system.gradient(scalar))) == 0
        # the Laplace-Beltrami operator of the metric diag(h_i**2) is an independent computation
        h = system.scale_factors
        metric = Metric([[h[i]**2 if i == j else Integer(0) for j in range(3)] for i in range(3)], [a, b, c])
        assert normal_form(system.laplacian(scalar) - metric.laplacian(scalar)) == 0
        # and the divergence is that of the contravariant components F_i/h_i
        assert normal_form(system.divergence(field) - metric.divergence([field[i]/h[i] for i in range(3)])) == 0


def test_against_cartesian_coordinates() -> None:
    # f = x**2 y + z in spherical coordinates: its Laplacian 2 y, and the norm of its gradient, are scalars
    sx, sy, sz = sympy.symbols('x y z')
    sr, st, sp = sympy.symbols('r theta phi')
    change = {sx: sr*sympy.sin(st)*sympy.cos(sp), sy: sr*sympy.sin(st)*sympy.sin(sp), sz: sr*sympy.cos(st)}
    cartesian_f = sx**2*sy + sz
    S = spherical(r, theta, phi)
    f = (r*sin(theta)*cos(phi))**2*(r*sin(theta)*sin(phi)) + r*cos(theta)
    laplacian = sympy_expr(to_sympy(S.laplacian(f)))
    assert sympy.simplify(laplacian - (2*sy).subs(change)) == 0
    norm2 = sum((sympy_expr(to_sympy(c))**2 for c in S.gradient(f)), sympy.Integer(0))
    expected = sum((sympy.diff(cartesian_f, s)**2 for s in (sx, sy, sz)), sympy.Integer(0)).subs(change)
    assert sympy.simplify(norm2 - expected) == 0
    # the field (-y, x, 0) = rho e_phi has the curl (0, 0, 2) = 2 e_z
    assert cylindrical(rho, phi, z).curl([0, rho, 0]) == [0, 0, 2]
    # the vector Laplacian of a field with harmonic Cartesian components vanishes: (x, y, z) = r e_r
    assert S.vector_laplacian([r, 0, 0]) == [0, 0, 0]


def test_transformations() -> None:
    S = OrthogonalCoordinates.from_transformation([r, theta, phi], [r*sin(theta)*cos(phi), r*sin(theta)*sin(phi), r*cos(theta)])
    assert S.scale_factors[0] == 1 and normal_form(S.scale_factors[1]**2 - r**2) == 0
    assert normal_form(S.scale_factors[2]**2 - r**2*sin(theta)**2) == 0
    # harmonic in the plane: Re and Im of (u + i v)**3 in parabolic coordinates
    parabolic = OrthogonalCoordinates.from_transformation([u, v], [(u**2 - v**2)/2, u*v])
    assert parabolic.laplacian(u**3 - 3*u*v**2) == 0
    with pytest.raises(ValueError):
        OrthogonalCoordinates.from_transformation([u, v], [u + v, v])
    with pytest.raises(ValueError):
        OrthogonalCoordinates([u, v], [1])
    with pytest.raises(ValueError):
        OrthogonalCoordinates([u, u], [1, 1])
    with pytest.raises(ValueError):
        parabolic.curl([1, 0])
    with pytest.raises(ValueError):
        parabolic.divergence([1, 0, 0])


def test_curl_in_left_handed_coordinates() -> None:
    # the curl formula is that of a right-handed system: in coordinates ordered left-handedly it
    # came out with the opposite sign (the rigid rotation about z had the curl -2 e_z)
    swapped = OrthogonalCoordinates.from_transformation([x, y, z], [y, x, z])
    # the rotation (-Y, X, 0) of the Cartesian X = y, Y = x: components along e_1 = Y-hat, e_2 = X-hat
    assert swapped.curl([y, -x, 0]) == [0, 0, 2]
    assert swapped.orientation == -1
    # spherical coordinates in the order (r, phi, theta): the curl of the rotation is
    # 2 e_z = 2 cos(theta) e_r - 2 sin(theta) e_theta, whatever the sign of sin(theta); the unit
    # vector e_phi is sign(sin(theta)) times the usual one (the scale factor is r*|sin(theta)|)
    rp = Symbol('r', positive=True)
    S = OrthogonalCoordinates.from_transformation([rp, phi, theta],
                                                  [rp*sin(theta)*cos(phi), rp*sin(theta)*sin(phi), rp*cos(theta)])
    curl = S.curl([0, rp*sin(theta)**2/sqrt(sin(theta)**2), 0])
    for value in (Integer(1), Integer(4)):              # sin(4) < 0
        assert [normal_form(c.xreplace({theta: value})) for c in curl] == [2*cos(value), 0, -2*sin(value)]
    # right-handed systems keep their orientation
    assert cylindrical(rho, phi, z).orientation == 1
    right = OrthogonalCoordinates.from_transformation([u, v, z], [(u**2 - v**2)/2, u*v, z])
    assert right.orientation == 1 and right.curl([-u*v, (u**2 - v**2)/2, 0])[2] != 0


def test_zero_tangent_vector_rejected() -> None:
    # sympy/sympy#32050 VC14: SymPy's orthogonality check meant to reject a zero tangent vector; ours
    # did not check it at all, and the scale factor 0 of (u, v, 0) gave gradient(w) = [0, 0, zoo]
    w = Symbol('w')
    with pytest.raises(ValueError, match='tangent vector of w is zero'):
        OrthogonalCoordinates.from_transformation([u, v, w], [u, v, 0])
    with pytest.raises(ValueError, match='tangent vector of v is zero'):
        OrthogonalCoordinates.from_transformation([u, v, w], [u*(cos(v)**2 + sin(v)**2 - 1) + u, w, 1])
    # fewer Cartesian coordinates than coordinates (was: ValueError 'a 3 x 2 matrix is not square')
    with pytest.raises(ValueError, match='2 Cartesian coordinates for 3 coordinates'):
        OrthogonalCoordinates.from_transformation([u, v, w], [u, v])
    with pytest.raises(ValueError, match='scale factor of v is zero'):
        OrthogonalCoordinates([u, v, w], [1, 0, 1])
    # a tangent vector vanishing at isolated points only (polar coordinates at the origin) is accepted
    polar = OrthogonalCoordinates.from_transformation([rho, phi, z], [rho*cos(phi), rho*sin(phi), z])
    assert polar.scale_factors == (1, sqrt(rho**2), 1)


def test_sympy_32050_vector_items() -> None:
    # sympy/sympy#32050 VC14: orthogonal maps whose tangent vectors have components summing to 0
    assert OrthogonalCoordinates.from_transformation([x, y, z], [x - y, x + y, z]).scale_factors == (sqrt(2), sqrt(2), 1)
    rotation = OrthogonalCoordinates.from_transformation([x, y, z], [(x - y)/sqrt(2), (x + y)/sqrt(2), z])
    assert rotation.scale_factors == (1, 1, 1) and rotation.orientation == 1
    assert OrthogonalCoordinates.from_transformation([x, y, z], [2*x + y, x - 2*y, z]).orientation == -1
    # VC3: a constant stretch x = 2 u keeps unit vectors: grad(x/2) = i/2, div((x/2) i) = 1/2, curl((x/2) j) = k/2
    w = Symbol('w')
    stretch = OrthogonalCoordinates.from_transformation([u, v, w], [2*u, v, w])
    assert stretch.scale_factors == (2, 1, 1)
    assert stretch.gradient(u) == [Integer(1)/2, 0, 0]
    assert stretch.divergence([u, 0, 0]) == Integer(1)/2
    assert stretch.curl([0, u, 0]) == [0, 0, Integer(1)/2]
    # VC4: the left-handed system x = u sin(v), y = u cos(v) of SymPy's documentation; u**2 e_v is u*(y, -x, 0)
    # in Cartesian components, whose curl is -3*sqrt(x**2 + y**2) e_z (computed with SymPy below)
    up = Symbol('u', positive=True)
    D = OrthogonalCoordinates.from_transformation([up, v, w], [up*sin(v), up*cos(v), w])
    assert D.orientation == -1 and D.curl([0, up**2, 0]) == [0, 0, -3*up]
    sx, sy = sympy.symbols('x y', real=True)
    s_u = sympy.sqrt(sx**2 + sy**2)
    assert sympy.simplify(sympy.diff(-s_u*sx, sx) - sympy.diff(s_u*sy, sy) + 3*s_u) == 0
    L = OrthogonalCoordinates.from_transformation([phi, up, z], [up*cos(phi), up*sin(phi), z])
    assert L.orientation == -1 and L.curl([up**2, 0, 0]) == [0, 0, 3*up]
    # VC22: the Laplacian of a constant
    assert spherical(r, theta, phi).laplacian(5) == 0 and spherical(r, theta, phi).gradient(5) == [0, 0, 0]
