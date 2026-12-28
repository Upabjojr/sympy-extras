"""Regression tests of the known bugs of batch 32 in the polynomials:
``Eq(CRootOf(p, k), z)`` decided exactly for an algebraic number ``z``
(SymPy issue 32061, FR2). The answers are checked independently: the
value of the polynomial at ``z`` is computed with exact arithmetic, and
the roots with mpmath's ``polyroots``."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, eq, ne, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.relational import Eq
from sympy_extras.polys.complexrootof import ComplexRootOf, exact_algebraic
from sympy_extras.sets import FiniteSet

x = Symbol('x')
R = Rational


def test_crootof_equation_with_an_algebraic_number() -> None:
    # Eq(CRootOf(x**3 - 2, 1), -5/8 - I) stayed unevaluated (SymPy: True,
    # the number lies in the isolating rectangle), though p(-5/8 - I) != 0
    cases: list[tuple[Expr, int, Expr]] = [
        (x**3 - 2, 1, -R(5, 8) - I), (x**5 - x - 1, 3, R(3, 16) - R(17, 16)*I),
        (x**3 - x - 1, 1, -R(5, 8) - sqrt(Integer(5))*I/4), (x**3 - 2, 1, -R(3, 4) - R(5, 4)*I)]
    for p, k, z in cases:
        assert expand(p.xreplace({x: z})) != 0
        r = ComplexRootOf(p, k)
        assert eq(r, z) == False and eq(z, r) == False and ne(r, z) == True
        assert FiniteSet(r).contains(z) == False
        r.evalf(30)
        assert eq(r, z) == False
        assert Eq(r, z).doit() == False


def test_crootof_equation_with_its_value_in_radicals() -> None:
    # the root itself, written in radicals, is equal; its conjugate is not
    r = ComplexRootOf(x**3 - 2, 1)
    cbrt2 = 2**R(1, 3)
    below, above = -cbrt2/2 - cbrt2*sqrt(Integer(3))*I/2, -cbrt2/2 + cbrt2*sqrt(Integer(3))*I/2
    # the independent check: mpmath's roots of x**3 - 2
    roots = [complex(z) for z in mpmath.polyroots([1, 0, 0, -2])]
    value = complex(r.evalf(20))
    assert min(abs(value - z) for z in roots) < 1e-15
    assert abs(value - complex(below.evalf(20))) < 1e-15
    assert eq(r, below) == True and eq(r, above) == False
    assert eq(ComplexRootOf(x**2 + 1, 1), I) == True and eq(ComplexRootOf(x**2 + 1, 0), I) == False
    assert eq(ComplexRootOf(x**3 - 2, 0), cbrt2) == True
    assert eq(ComplexRootOf(x**3 - 2, 0), R(5, 4)) == False
    assert eq(ComplexRootOf(x**4 + 1, 0), ComplexRootOf(x**4 + 1, 1)) == False


def test_exact_algebraic() -> None:
    r = ComplexRootOf(x**3 - 2, 1)
    value = exact_algebraic(r**3 + sqrt(Integer(2)))
    assert value is not None and value.minpoly == [1, -4, 2]
    # a float or a transcendental number: not decided here
    assert exact_algebraic(R(1, 3) + 0.5) is None
    assert exact_algebraic(r + Symbol('y')) is None
    assert isinstance(eq(r, r.evalf(30)), Eq)
