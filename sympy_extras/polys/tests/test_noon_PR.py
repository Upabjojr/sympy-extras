"""Noon round, task PR: polynomials whose coefficients are ``CRootOf``
numbers (the number field of the root, exact zero tests over ``EX``,
the roots of such polynomials)."""
from fractions import Fraction

import mpmath
import sympy
from sympy.testing.pytest import raises

from sympy_extras.core import I, Integer, Symbol, eq, expand, pi, sqrt, true
from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.interop import to_sympy
from sympy_extras.polys.complexrootof import ComplexRootOf, all_roots, real_roots, root_count, rootof
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.euclidtools import dup_prs_resultant, dup_resultant
from sympy_extras.polys.numberfieldpolys import NumberField
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, _decompose_with_gens, cancel, factor, gcd

x, y = Symbol('x'), Symbol('y')
#: the real root of y**3 - y - 1 (the plastic number) and a complex one
r = ComplexRootOf(y**3 - y - 1, 0)
c = ComplexRootOf(y**3 - y - 1, 1)
#: 50 digits
_PREC = 170


def test_ex_gcd_sees_the_hidden_zero() -> None:
    # was Poly(1, x, domain='EX'): the remainder r**3 - r - 1 of the PRS
    # was not recognised as zero (SymPy gives x - r)
    g = Poly(x**3 - x - 1, x).gcd(Poly(x - r, x))
    assert g.degree() == 1
    assert (g.as_expr() - (x - r)).expand() == 0
    g = Poly(x**3 - x - 1, x).gcd(Poly(x - c, x))
    assert g.degree() == 1


def test_ex_division_remainder_is_zero() -> None:
    # the remainder was the nonzero looking -r - 1 + r**3, which is 0
    q, rem = Poly(x**3 - x - 1, x).div(Poly(x - r, x))
    assert rem.is_zero
    assert q.degree() == 2


def test_ex_hidden_zero_coefficient_dropped() -> None:
    # Poly(x - r - 1 + r**3, x) kept its constant term, which is 0 (SymPy drops it)
    p = Poly(r**3 - r - 1 + x, x)
    assert p.as_expr() == x
    p = Poly((r**3 - r - 1)*x**2 + x, x)
    assert p.degree() == 1


def _numeric(e: Expr) -> mpmath.mpc:
    value = numeric_value(e, _PREC)
    assert value is not None, e
    return value


def _reference_roots(f: Expr) -> list[mpmath.mpc]:
    """The roots of ``f`` in ``x`` by mpmath at 50 digits, its coefficients
    evaluated (an independent reference)."""
    terms = _decompose_with_gens(f, [x])
    n = max(m[0] for m in terms)
    zero = numeric_value(Integer(0), _PREC)
    assert zero is not None
    coefficients = [_numeric(add(*terms[(k,)])) if (k,) in terms else zero for k in range(n, -1, -1)]
    with working_precision(_PREC):
        found: list[mpmath.mpc] = mpmath.polyroots(coefficients, maxsteps=400, extraprec=600)
    return found


def _close(a: mpmath.mpc, b: mpmath.mpc, digits: int = 40) -> bool:
    """``a`` and ``b`` agree to ``digits`` digits (computed at 50)."""
    with working_precision(_PREC):
        return bool(abs(a - b) <= mpmath.mpf(10)**-digits*(1 + abs(b)))


def _same_multiset(found: list[mpmath.mpc], expected: list[mpmath.mpc]) -> bool:
    """The same numbers with the same multiplicities, to 20 digits (mpmath's
    double roots have half of the 50 digits)."""
    left = list(expected)
    for z in found:
        if not left:
            return False
        with working_precision(_PREC):
            k = min(range(len(left)), key=lambda i: abs(left[i] - z))
        if not _close(z, left[k], 20):
            return False
        left.pop(k)
    return not left


def test_extension_with_crootof() -> None:
    # extension=r was an OptionError: the field QQ<r>, the node its generator
    p = Poly(x**2 - r, x, extension=r)
    assert p.domain == 'QQ<CRootOf(y**3 - y - 1, 0)>'
    assert Poly(x**2 - r, x, extension=True).domain == p.domain
    assert factor(x**3 - x - 1, extension=r) == (x - r)*(x**2 + r*x + r**2 - 1)
    assert factor(x**2 - r**2, extension=True) == (x - r)*(x + r)
    assert gcd(x**3 - x - 1, x - r, extension=True) == x - r
    assert gcd(x**3 - x - 1, x - c, x) == x - c
    assert cancel((x**3 - x - 1)/(x - r), extension=True) == x**2 + r*x + r**2 - 1
    # two atoms: the powers of the root are reduced below its degree
    e = factor(x**3 - x - 1, extension=[r, sqrt(2)])
    assert e == (x - r)*(x**2 + r*x + r**2 - 1)


def test_roots_with_crootof_coefficients() -> None:
    assert roots(x**2 - r**2, x) == {r: 1, -r: 1}
    # roots_binomial expanded the node with complex=True, which rewrote its
    # bound polynomial (ValueError; SymPy raises PolynomialError)
    found = roots(x**3 - r, x)
    assert isinstance(found, dict) and sum(found.values()) == 3
    for z in found:
        with working_precision(_PREC):
            cube = _numeric(z)**3
        assert _close(cube, _numeric(r))
    assert expand(r, complex=True) == r


def test_roots_hidden_zero_leading_coefficient() -> None:
    # the leading coefficient r**3 - r - 1 is zero: roots was {nan: 2}
    z = r**3 - r - 1
    assert roots(z*x**2 + x - 1, x) == {Integer(1): 1}
    # and a CoercionFailed
    assert roots(z*x**3 + x**2 - 1, x) == {Integer(1): 1, Integer(-1): 1}
    assert all_roots(z*x**2 + x - 1, x) == [Integer(1)]


#: SymPy 1.14's Poly(f, x, extension=True).all_roots() (10 to 40 seconds each there)
_SYMPY_ALL_ROOTS: list[tuple[Expr, list[Expr]]] = [
    (x**2 - r, [ComplexRootOf(x**6 - x**2 - 1, 0), ComplexRootOf(x**6 - x**2 - 1, 1)]),
    (x**2 - c, [ComplexRootOf(x**6 - x**2 - 1, 3), ComplexRootOf(x**6 - x**2 - 1, 4)]),
    (x**3 - x - r, [ComplexRootOf(x**9 - 3*x**7 + 3*x**5 - 2*x**3 + x - 1, k) for k in (0, 3, 4)]),
    (x**2 + x - r, [ComplexRootOf(x**3 + 2*x**2 + x + 1, 0), ComplexRootOf(x**3 + x**2 - 1, 0)]),
    (x**2 - r - sqrt(2), [ComplexRootOf(x**12 - 8*x**8 - 2*x**6 + 13*x**4 - 10*x**2 - 1, k) for k in (0, 1)]),
    (expand((x**2 - r)**2*(x - 1)), [ComplexRootOf(x**6 - x**2 - 1, 0), ComplexRootOf(x**6 - x**2 - 1, 0), Integer(1),
                                     ComplexRootOf(x**6 - x**2 - 1, 1), ComplexRootOf(x**6 - x**2 - 1, 1)]),
]


def test_all_roots_of_algebraic_coefficients_as_sympy() -> None:
    # was NotImplementedError: CRootOf is not supported over EX
    for f, expected in _SYMPY_ALL_ROOTS:
        assert all_roots(f, x) == expected, f


def test_roots_of_algebraic_coefficients_numerically() -> None:
    q = ComplexRootOf(y**4 + y + 1, 2)
    polys = [x**2 - r, x**2 - c, x**3 - r, x - r, expand((x - r)**2), r*x**2 - 1, x**4 - r*x - c,
             expand((x - r)*(x - c)*(x - ComplexRootOf(y**3 - y - 1, 2))), x**2 + 1 - I*r, x**2 - q,
             c*x**2 + x + ComplexRootOf(y**3 - y - 1, 2), x**3 - sqrt(2)*r, x**2 - 4*r, 7*x**2 - r, x**2 - I]
    for f in polys:
        found = all_roots(f, x)
        values = [_numeric(z) for z in found]
        assert _same_multiset(values, _reference_roots(f)), f
        real = real_roots(f, x)
        assert real == [z for z in found if z.is_real is True], f
        assert root_count(f, x) == (len(real), len(found))
        # the reals first, increasing; each node and rootof is that root
        reals = [v.real for v, z in zip(values, found) if z.is_real]
        assert reals == sorted(reals)
        for k, v in enumerate(values):
            node = ComplexRootOf(f, k)
            assert _close(_numeric(node), v)
            assert _close(_numeric(rootof(f, k, radicals=False)), v)
            assert node.is_real == found[k].is_real


def test_node_with_algebraic_coefficients() -> None:
    s = ComplexRootOf(x**2 - r, 1)
    assert s.args == (x**2 - r, Integer(1)) and not s.has_rational_coefficients
    assert s == ComplexRootOf(y**2 - r, 1) and s != ComplexRootOf(x**2 - r, 0)
    assert s.is_positive is True and ComplexRootOf(x**2 - r, 0).is_negative is True
    assert s.polynomial_root() == (Poly(x**6 - x**2 - 1, x), 1)
    assert s.degree == 2 and s.ground_coefficients == (Integer(1), Integer(0), -r)
    # equality is exact: s**2 is r
    assert eq(s**2, r) is true and eq(s, ComplexRootOf(x**6 - x**2 - 1, 1)) is true
    assert s._evaluated(s.args) == ComplexRootOf(x**6 - x**2 - 1, 1)
    # a coefficient which is not an algebraic number is still refused
    raises(NotImplementedError, lambda: ComplexRootOf(x**2 - pi, 0))
    # the conversion to SymPy: the CRootOf of the minimal polynomial
    converted = to_sympy(s)
    assert converted == sympy.CRootOf(sympy.Symbol('x')**6 - sympy.Symbol('x')**2 - 1, 1)


def test_real_roots_against_sympy() -> None:
    X = sympy.Symbol('x')
    R = sympy.CRootOf(sympy.Symbol('y')**3 - sympy.Symbol('y') - 1, 0)
    for f, F in [(x**2 - r, X**2 - R), (x**3 - 2*r*x + 1, X**3 - 2*R*X + 1)]:
        expected = sympy.Poly(F, X, extension=True).real_roots()
        assert [to_sympy(z) for z in real_roots(f, x)] == expected


def test_resultant_over_a_field_without_growth() -> None:
    # the pseudo-remainders of dup_resultant over QQ grew exponentially
    # (content 1 over a field): this norm in a field of degree 15 took
    # minutes, the roots of x**2 - r*s never came
    s = ComplexRootOf(y**5 - y - 1, 0)
    F = NumberField([r, s])
    K = F.field
    assert K.degree == 15
    a = K.add(K.from_int(3), K.mul(F.forms[r], F.forms[s]))
    assert K.norm(a) == dup_prs_resultant(K.minpoly, a, QQ)
    # the value: the product of 3 + r_i*s_j over the conjugates
    assert K.norm(a) == 14285704
    f = [Fraction(1, 2), Fraction(-3), Fraction(0), Fraction(5, 7)]
    g = [Fraction(2), Fraction(1, 3), Fraction(-1)]
    for u, v in [(f, g), (g, f), (f, f), (g, [Fraction(4)])]:
        assert dup_resultant(u, v, QQ) == dup_prs_resultant(u, v, QQ)
