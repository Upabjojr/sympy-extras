"""Conics and quadrics: one equation of each type in canonical form, the
invariance of the type under affine changes of coordinates and of the
metric data under rigid motions."""
from __future__ import annotations

import random

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.functions import sqrt
from sympy_extras.geometry.quadrics import classify_conic, classify_quadric, quadric_matrices
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.linalg import det, normal

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')

CONICS: list[tuple[Expr, str]] = [
    (x**2/4 + y**2/9 - 1, 'ellipse'), (x**2 + y**2 - 4, 'circle'), (x**2 - y**2 - 1, 'hyperbola'), (y**2 - x, 'parabola'),
    (x**2 - y**2, 'two intersecting lines'), (x**2 - 1, 'two parallel lines'), (x**2, 'double line'),
    (x + y - 1, 'line'), (x**2 + y**2, 'point'), (x**2 + y**2 + 1, 'empty set'), (x**2 + 1, 'empty set'),
    (Integer(1) + 0*x, 'empty set'), (Integer(0)*x, 'plane'),
]

QUADRICS: list[tuple[Expr, str]] = [
    (x**2 + y**2/4 + z**2/9 - 1, 'ellipsoid'), (x**2 + y**2 + z**2 + 1, 'empty set'),
    (x**2 + y**2 - z**2 - 1, 'hyperboloid of one sheet'), (x**2 + y**2 - z**2 + 1, 'hyperboloid of two sheets'),
    (x**2 + y**2 - z, 'elliptic paraboloid'), (x**2 - y**2 - z, 'hyperbolic paraboloid'),
    (x**2 + y**2 - z**2, 'cone'), (x**2 + y**2 + z**2, 'point'),
    (x**2 + y**2 - 1, 'elliptic cylinder'), (x**2 + y**2 + 1, 'empty set'), (x**2 - y**2 - 1, 'hyperbolic cylinder'),
    (x**2 - y, 'parabolic cylinder'), (x**2 - y**2, 'two intersecting planes'), (x**2 + y**2, 'line'),
    (x**2 - 1, 'two parallel planes'), (x**2 + 1, 'empty set'), (x**2, 'double plane'), (x + y + z - 1, 'plane'),
    (Integer(2) + 0*x, 'empty set'), (Integer(0)*x, 'space'),
]


def _affine(rnd: random.Random, n: int) -> tuple[list[list[int]], list[int]]:
    while True:
        rows = [[rnd.randint(-2, 2) for _ in range(n)] for _ in range(n)]
        if det(ExprMatrix.from_rows(rows)) != 0:
            return rows, [rnd.randint(-2, 2) for _ in range(n)]


def _transformed(e: Expr, variables: list[Symbol], rows: list[list[int]], shift: list[int]) -> Expr:
    fresh = [Symbol('u%d' % i) for i in range(len(variables))]
    images = [sum((Integer(rows[i][j])*fresh[j] for j in range(len(variables))), Integer(shift[i])) for i in range(len(variables))]
    result = e
    for v, image in zip(variables, images):
        result = result.subs(v, image)
    for v, w in zip(fresh, variables):
        result = result.subs(v, w)
    return result.expand()


def test_canonical_conics_and_affine_invariance() -> None:
    rnd = random.Random(141)
    for equation, kind in CONICS:
        assert classify_conic(equation, x, y).kind == kind, equation
        assert classify_conic(-2*equation, x, y).kind == kind
        for _ in range(3):
            rows, shift = _affine(rnd, 2)
            image = classify_conic(_transformed(equation, [x, y], rows, shift), x, y).kind
            # a circle is an ellipse for the affine group
            assert image == kind or {image, kind} == {'circle', 'ellipse'}, (equation, rows, shift)


def test_canonical_quadrics_and_affine_invariance() -> None:
    rnd = random.Random(142)
    for equation, kind in QUADRICS:
        assert classify_quadric(equation, x, y, z).kind == kind, equation
        assert classify_quadric(-3*equation, x, y, z).kind == kind
        for _ in range(2):
            rows, shift = _affine(rnd, 3)
            assert classify_quadric(_transformed(equation, [x, y, z], rows, shift), x, y, z).kind == kind, (equation, rows, shift)


def test_metric_data_under_rigid_motions() -> None:
    # the rotation with cos = 3/5, sin = 4/5 and a translation
    c, s = Rational(3, 5), Rational(4, 5)

    def moved(e: Expr, p: int, q: int) -> Expr:
        u, v = Symbol('u'), Symbol('v')
        result = e.subs(x, c*u - s*v + p).subs(y, s*u + c*v + q)
        return result.subs(u, x).subs(v, y).expand()

    ellipse = classify_conic(moved(x**2/25 + y**2/9 - 1, 2, -1), x, y)
    assert ellipse.kind == 'ellipse' and ellipse.semi_axes == (5, 3) and ellipse.eccentricity == Rational(4, 5)
    # the centre: the origin goes to the solution of the motion, (u, v) with x = y = 0
    assert ellipse.center is not None
    cx, cy = ellipse.center
    assert normal(c*cx - s*cy + 2) == 0 and normal(s*cx + c*cy - 1) == 0
    hyperbola = classify_conic(moved(x**2/16 - y**2/9 - 1, 1, 3), x, y)
    assert hyperbola.kind == 'hyperbola' and hyperbola.semi_axes == (4, 3) and hyperbola.eccentricity == Rational(5, 4)
    conjugate = classify_conic(moved(y**2/16 - x**2/9 - 1, 0, 0), x, y)
    assert conjugate.semi_axes == (4, 3)
    parabola = classify_conic(moved(y**2 - 6*x, -2, 5), x, y)
    assert parabola.kind == 'parabola' and parabola.parameter == 3 and parabola.center is None
    circle = classify_conic(moved(x**2 + y**2 - 7, 1, 1), x, y)
    assert circle.kind == 'circle' and circle.semi_axes == (sqrt(Integer(7)), sqrt(Integer(7))) and circle.eccentricity == 0


def test_known_examples_and_rejections() -> None:
    # Korn and Korn 2.4-8: 5 x**2 + 4 x y + 8 y**2 = 36 has the principal form X**2/9 + Y**2/4 = 1
    conic = classify_conic(5*x**2 + 4*x*y + 8*y**2 - 36, x, y)
    assert conic.semi_axes == (3, 2) and conic.canonical == (4, 9, -36)
    assert classify_conic(x*y - 1, x, y).semi_axes == (sqrt(Integer(2)), sqrt(Integer(2)))       # the equilateral hyperbola
    assert classify_quadric(x*y + y*z + z*x - 1, x, y, z).kind == 'hyperboloid of two sheets'
    assert classify_quadric(x*y - z, x, y, z).center is None
    assert quadric_matrices(x*y + 2*z, [x, y, z])[1] == ExprMatrix.from_rows(
        [[0, Rational(1, 2), 0, 0], [Rational(1, 2), 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    # parameters with known signs, and without
    a, b = Symbol('a', positive=True), Symbol('b', positive=True)
    with_parameters = classify_conic(x**2/a**2 + y**2/b**2 - 1, x, y)
    assert with_parameters.kind == 'ellipse' and with_parameters.center == (0, 0)
    assert classify_conic(x**2/a - y**2/b - 1, x, y).kind == 'hyperbola'
    k = Symbol('k')
    with pytest.raises(ValueError):
        classify_conic(x**2 + k*y**2 - 1, x, y)
    with pytest.raises(ValueError):
        classify_conic(x**3 + y, x, y)
    with pytest.raises(ValueError):
        classify_conic(1/x + y, x, y)


def test_axes_of_negated_symbolic_conics() -> None:
    # the equation multiplied by -1 with positive symbols: the semi-axes were ordered by the sign of
    # square roots the core cannot decide, giving (b, a) and an imaginary eccentricity for the ellipse
    # and the imaginary semi-axes (2*I, 3*I) for the hyperbola; the signs come from the inertia now
    a, b = Symbol('a', positive=True), Symbol('b', positive=True)
    def at(e: Expr) -> Expr:
        return normal(e.subs(a, Integer(3)).subs(b, Integer(2)))

    ellipse = classify_conic(1 - x**2/a**2 - y**2/b**2, x, y)
    assert ellipse.kind == 'ellipse' and ellipse.semi_axes is not None and ellipse.eccentricity is not None
    assert [at(s) for s in ellipse.semi_axes] == [3, 2]
    assert at(ellipse.eccentricity) == sqrt(5)/3
    hyperbola = classify_conic(1 - x**2/a**2 + y**2/b**2, x, y)
    assert hyperbola.kind == 'hyperbola' and hyperbola.semi_axes is not None and hyperbola.eccentricity is not None
    assert [at(s) for s in hyperbola.semi_axes] == [3, 2]
    assert at(hyperbola.eccentricity) == sqrt(13)/3
    # the transverse axis along y, the equation negated
    turned = classify_conic(1 + x**2/a**2 - y**2/b**2, x, y)
    assert turned.semi_axes is not None and turned.eccentricity is not None
    assert [at(s) for s in turned.semi_axes] == [2, 3]
    assert at(turned.eccentricity) == sqrt(13)/2


def test_rotated_conics_and_quadrics_with_parameters() -> None:
    # the bug: classify_conic and classify_quadric raised ValueError "the sign of 9*a/25 - 16*b/25 is
    # not known" for about a third of the rotated and translated conics with positive parameters (all
    # the hyperbolas, some ellipses), the pivots of the congruence (inertia) not having a known sign;
    # the inertia comes from the characteristic polynomial (Descartes' rule of signs), the Schur
    # complement det M/det A and a sample point now. Checked: the kind, the centre, and the semi-axes
    # at sample values of a and b against those of the canonical equation
    a, b, c = Symbol('a', positive=True), Symbol('b', positive=True), Symbol('c', positive=True)
    cosine, sine, t1, t2 = Rational(3, 5), Rational(4, 5), Rational(2, 3), Integer(-1)
    X = cosine*(x - t1) + sine*(y - t2)
    Y = -sine*(x - t1) + cosine*(y - t2)
    cases: list[tuple[Expr, str, list[Expr]]] = [
        (a*X**2 - b*Y**2 - 1, 'hyperbola', [1/sqrt(a), 1/sqrt(b)]),
        (-a*X**2 + b*Y**2 - 1, 'hyperbola', [1/sqrt(b), 1/sqrt(a)]),
        (X**2/a**2 - Y**2/b**2 - 1, 'hyperbola', [a, b]),
        (2 - 2*X**2/a**2 + 2*Y**2/b**2, 'hyperbola', [a, b]),
        (X**2/a**2 + Y**2/b**2 - 1, 'ellipse', [a, b]),
        (a*X**2 + b*Y**2 - a*b, 'ellipse', [sqrt(b), sqrt(a)])]
    for equation, kind, axes in cases:
        conic = classify_conic(expand(equation), x, y)
        assert conic.kind == kind and conic.center == (t1, t2) and conic.semi_axes is not None
        for va, vb in ((Integer(3), Integer(2)), (Rational(1, 3), Integer(5))):
            got = [normal(s.subs(a, va).subs(b, vb)) for s in conic.semi_axes]
            want = [normal(s.subs(a, va).subs(b, vb)) for s in axes]
            if kind == 'ellipse':
                want = sorted(want, key=lambda e: float(e), reverse=True)        # the major axis first
            assert all(abs(float(g - w)) < 1e-12 for g, w in zip(got, want))
    assert classify_conic(expand(Y**2 - a*X), x, y).kind == 'parabola'
    assert classify_conic(expand(a*X**2 - b*Y**2), x, y).kind == 'two intersecting lines'
    # a rotation of space: the hyperboloids, the cone and the paraboloids raised ValueError the same way
    Q = [[Rational(2, 3), Rational(-1, 3), Rational(2, 3)], [Rational(2, 3), Rational(2, 3), Rational(-1, 3)],
         [Rational(-1, 3), Rational(2, 3), Rational(2, 3)]]
    shifted: list[Expr] = [x - 1, y + Rational(1, 2), z - 2]
    U, V, W = [Q[i][0]*shifted[0] + Q[i][1]*shifted[1] + Q[i][2]*shifted[2] for i in range(3)]
    for equation, kind in ((a*U**2 + b*V**2 - c*W**2 - 1, 'hyperboloid of one sheet'),
                           (a*U**2 - b*V**2 - c*W**2 - 1, 'hyperboloid of two sheets'),
                           (a*U**2 - b*V**2 - c*W**2, 'cone'), (a*U**2 - b*V**2 - W, 'hyperbolic paraboloid'),
                           (a*U**2 + b*V**2 - W, 'elliptic paraboloid'), (a*U**2 - b*V**2 - 1, 'hyperbolic cylinder')):
        assert classify_quadric(expand(equation), x, y, z).kind == kind
    # a real parameter of unknown sign still decides nothing
    k = Symbol('k', real=True)
    with pytest.raises(ValueError):
        classify_conic(x**2 + k*y**2 - 1, x, y)


def test_complex_coefficients_are_rejected() -> None:
    # the bug: equations with non-real coefficients were classified by the shortcuts of the
    # characteristic polynomial and of the Schur complement det M/det A: x**2 + y**2 + 2*I*x - 2 was a
    # 'circle' of centre (-I, 0) (its real points are (0, sqrt(2)) and (0, -sqrt(2))), x**2 + I*x*y +
    # y**2 - 1 an 'ellipse' with complex semi-axes, and (x - t)**2 + y**2 - 1 with t complex a circle
    t = Symbol('t')
    for equation in (x**2 + y**2 + 2*I*x - 2, x**2 + I*x*y + y**2 - 1, x**2 + 2*I*y, (x - t)**2 + y**2 - 1):
        with pytest.raises(ValueError):
            classify_conic(equation, x, y)
    for equation in (x**2 + y**2 + z**2 + 2*I*x - 2, x**2 + y**2 - z**2 + 2*I*z, (x - t)**2 + y**2 + z**2 - 1):
        with pytest.raises(ValueError):
            classify_quadric(equation, x, y, z)
    # a real parameter of any sign is still fine where the kind does not depend on it
    k = Symbol('k', real=True)
    circle = classify_conic((x - k)**2 + y**2 - 1, x, y)
    assert circle.kind == 'circle' and circle.center == (k, 0)
    assert classify_quadric((x - k)**2 + y**2 + z**2 - 1, x, y, z).kind == 'ellipsoid'
