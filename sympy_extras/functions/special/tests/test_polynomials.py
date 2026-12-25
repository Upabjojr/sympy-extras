"""The typed orthogonal polynomials against SymPy (the oracle), compared
without letting SymPy re-evaluate the results."""
from __future__ import annotations

import itertools
from typing import Callable

import mpmath
import pytest
import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo, zoo
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.functions import (AssocLegendre, Conjugate, assoc_laguerre, assoc_legendre, chebyshevt, chebyshevu,
                                    conjugate, hermite, laguerre, legendre)

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
n = Symbol('n', integer=True)
m = Symbol('m', integer=True, positive=True)
s = Symbol('s')

FUNCTIONS: list[tuple[Callable[[Expr, Expr], Expr], Callable[[sympy.Expr, sympy.Expr], sympy.Expr]]] = [
    (legendre, sympy.legendre), (chebyshevt, sympy.chebyshevt), (chebyshevu, sympy.chebyshevu),
    (hermite, sympy.hermite), (laguerre, sympy.laguerre)]


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def same(ours: Expr, theirs: sympy.Basic) -> bool:
    return str(to_sympy(ours, evaluate=False)) == str(theirs)


def kept_at_infinity(ours: Expr, theirs: sympy.Basic) -> bool:
    """sympy/sympy#31275 (V108): SymPy gives ``f(n, oo) = oo`` (``(-1)**n*oo`` for ``laguerre``) for any
    symbolic order, the order 0 for which the polynomial is 1 included; the node is kept here unless the
    order is known to be positive."""
    text, expected = str(ours), str(theirs)
    return (', oo)' in text or ', -oo)' in text) and 'oo' in expected and 'oo)' not in expected


def reflected_by_sympy_only(ours: Expr, theirs: sympy.Basic) -> bool:
    """SymPy reflects ``f(s, -x)`` to ``(-1)**s*f(s, x)`` for the symbol ``s`` of no assumption:
    the functions of a noninteger degree have no parity, the node is kept here
    (test_sympy_issues_second_pass.test_reflection_of_the_polynomials_for_an_integer_degree_only)."""
    return '(-1)**s' in str(theirs) and '(-1)**s' not in str(ours) and ('(s, ' in str(ours))


def test_values_match_sympy() -> None:
    orders: list[Expr] = [Integer(k) for k in range(-4, 8)] + [n, -n, m, -m, -n - 1, -m - 2, s]
    points: list[Expr] = [x, -x, x + 1, 2*y, Integer(0), Integer(1), Integer(-1), Rational(1, 2), oo, -oo, I]
    different = []
    for order, z in itertools.product(orders, points):
        so, sz = sympy_value(order), sympy_value(z)
        for f, g in FUNCTIONS:
            try:
                theirs = g(so, sz)
            except ValueError:
                # hermite of a negative degree is left (sympy/sympy#31281, G19 and G20)
                assert f is hermite and str(f(order, z)) == 'hermite(%s, %s)' % (order, z), (f, order, z)
                continue
            if z in (oo, -oo) and kept_at_infinity(f(order, z), theirs):
                assert order.is_positive is not True, (f.__name__, order, z)
                continue
            if f is laguerre and z == -oo and str(theirs) == 'nan' and ', -oo)' in str(f(order, z)):
                continue  # exp(x)*laguerre(-n - 1, -x) at -oo is 0*oo for SymPy; the node is kept here
            if reflected_by_sympy_only(f(order, z), theirs):
                continue
            if not same(f(order, z), theirs):
                different.append((f.__name__, str(order), str(z), str(f(order, z)), str(theirs)))
    for k in range(5):
        for alpha in [a, Integer(0), Integer(2), Rational(1, 2)]:
            for z in [x, Integer(0), x + 1]:
                ours, theirs = assoc_laguerre(k, alpha, z), sympy.assoc_laguerre(k, sympy_value(alpha), sympy_value(z))
                if not same(ours, theirs):
                    different.append(('assoc_laguerre', str(k), str((alpha, z)), str(ours), str(theirs)))
    for z in [Integer(0), oo, -oo, x]:
        ours, theirs = assoc_laguerre(m, a, z), sympy.assoc_laguerre(sympy_value(m), sympy_value(a), sympy_value(z))
        if z == 0:
            # equal but for a negative integer a (sympy/sympy#31281, G6: SymPy has binomial(a + m, a))
            assert str(ours) == 'binomial(a + m, m)'
        elif not same(ours, theirs):
            different.append(('assoc_laguerre', 'm', str(z), str(ours), str(theirs)))
    assert not different, different[:20]


def test_symbolic_order_at_infinity() -> None:
    # sympy/sympy#31275 (V108): oo for a positive order only; the polynomials of order 0 are 1
    from sympy_extras.functions import hermite_prob
    positive, k = Symbol('p', positive=True), Symbol('k', integer=True, positive=True)
    for f in (legendre, chebyshevt, chebyshevu, hermite, hermite_prob):
        assert f(positive, oo) == oo and f(k, oo) == oo, f
        assert ', oo)' in str(f(s, oo)) and ', oo)' in str(f(n, oo)), f
        assert f(Integer(0), oo) == 1, f
    assert laguerre(k, oo) == (-1)**k*oo and laguerre(k, -oo) == oo and laguerre(positive, -oo) == oo
    assert ', oo)' in str(laguerre(positive, oo)) and ', oo)' in str(laguerre(s, oo))
    assert ', -oo)' in str(laguerre(s, -oo)) and laguerre(Integer(0), oo) == 1


def test_laguerre_of_a_negated_order_is_not_reflected_at_infinity() -> None:
    # sympy/sympy#31275 (V108): laguerre(-s, x) is exp(x)*laguerre(s - 1, -x), a product without a value at
    # x = oo, -oo (oo*0 or the oo of any order of SymPy's rule): the node is kept there
    from sympy_extras.functions import Laguerre, exp
    positive = Symbol('p', positive=True)
    assert laguerre(-s, x) == exp(x)*laguerre(s - 1, -x)
    for order in (-s, -positive):
        for point in (oo, -oo):
            assert laguerre(order, point) == Laguerre(order, point), (order, point)


def test_gegenbauer_at_minus_one() -> None:
    # sympy/sympy#31275 (V107): the pole at x = -1 for re(a) > 1/2 is that of the noninteger orders;
    # C_n^a(-1) = (-1)**n*gamma(2*a + n)/(gamma(2*a)*n!) for the polynomials
    from sympy_extras.functions import Gegenbauer, gegenbauer
    k, q = Symbol('k', integer=True, nonnegative=True), Symbol('q', noninteger=True)
    three_quarters = Rational(3, 4)
    assert gegenbauer(s, three_quarters, Integer(-1)) == Gegenbauer(s, three_quarters, Integer(-1))
    assert gegenbauer(q, three_quarters, Integer(-1)) == zoo
    value = gegenbauer(k, three_quarters, Integer(-1))
    for order, expected in ((2, Rational(15, 8)), (3, Rational(-35, 16))):
        assert gegenbauer(Integer(order), three_quarters, Integer(-1)) == expected
        assert abs(complex(value.subs(k, Integer(order)).evalf(20)) - complex(expected.evalf(20))) < 1e-15
        assert abs(mpmath.gegenbauer(order, 0.75, -1) - float(expected.p)/expected.q) < 1e-12


def test_gegenbauer_where_twice_the_parameter_is_a_nonpositive_integer() -> None:
    # gegenbauer(n, -1, x) was 0 for every n (SymPy's rule): the generating function (1 - 2*x*t + t**2)**(-a) is
    # 1 - 2*x*t + t**2 at a = -1, so C_0 = 1, C_1 = -2*x, C_2 = 1 and 0 from the degree 3 on. With a symbolic n
    # the closed forms at x = 1, -1, 0 were 0 or nan for 2*a = 0, -1, -2, ... (gamma functions at their poles)
    from sympy_extras.core import expand
    from sympy_extras.functions import Gegenbauer, gegenbauer
    t = Symbol('t')
    for parameter in (Integer(-1), Integer(-2), Integer(0), Integer(-3)):
        generating = expand((1 - 2*x*t + t**2)**(-parameter))
        for order in range(8):
            assert expand(gegenbauer(Integer(order), parameter, x) - generating.coeff(t, order)) == 0, (parameter, order)
    assert gegenbauer(Integer(1), Integer(-1), x) == -2*x and gegenbauer(Integer(2), Integer(-1), x) == 1
    k = Symbol('k', integer=True, nonnegative=True)
    degenerate: list[Rational] = [Integer(-1), Integer(-2), Integer(0), Rational(-1, 2), Rational(-3, 2)]
    for twice in degenerate:
        for point in (x, Integer(1), Integer(0)):
            assert gegenbauer(k, twice, point) == Gegenbauer(k, twice, point), (twice, point)
            assert point == 0 or gegenbauer(k, twice, -point) == (-1)**k*Gegenbauer(k, twice, point), (twice, point)
            assert gegenbauer(s, twice, point) == Gegenbauer(s, twice, point), (twice, point)
    # the polynomial is 0 where the degree is known to be above -2*a (an integer a)
    big = Symbol('big', integer=True, positive=True)
    assert gegenbauer(big + 2, Integer(-1), x) == 0 and gegenbauer(big, Integer(0), x) == 0
    assert gegenbauer(big + 1, Integer(-1), x) == Gegenbauer(big + 1, Integer(-1), x)
    # the numeric value of the node is the polynomial's (mpmath.gegenbauer(1, -1, 0.3) is 0)
    assert abs(complex(Gegenbauer(Integer(1), Integer(-1), Rational(3, 10)).evalf(20)) + 0.6) < 1e-15
    assert abs(complex(Gegenbauer(Integer(2), Integer(-2), Rational(3, 10)).evalf(20)) - 2.36) < 1e-15
    assert abs(complex(Gegenbauer(Integer(4), Rational(3, 4), Rational(3, 10)).evalf(20)) - complex(mpmath.gegenbauer(4, 0.75, 0.3))) < 1e-14
    # a negative degree which is not an integer is not a zero polynomial (it was 0)
    assert gegenbauer(Rational(-1, 2), a, x) == Gegenbauer(Rational(-1, 2), a, x) and gegenbauer(Integer(-2), a, x) == 0
    assert abs(mpmath.gegenbauer(-0.5, 0.7, 0.3)) > 0.5


def test_hermite_prob_at_zero() -> None:
    # sympy/sympy#31275 (V110): He_n(0) = 2**(n/2)*sqrt(pi)/gamma((1 - n)/2); SymPy has no 2**(n/2)
    from sympy_extras.functions import hermite_prob
    value = hermite_prob(s, Integer(0))
    for order in range(7):
        assert abs(complex(value.subs(s, Integer(order)).evalf(20)) - complex(hermite_prob(Integer(order), Integer(0)))) < 1e-15
    at = complex(value.subs(s, Rational(7, 10)).evalf(20))
    assert abs(at - complex(mpmath.hermite(0.7, 0)*mpmath.mpf(2)**-0.35)) < 1e-12


def test_derivatives_conjugates_numbers() -> None:
    sx, sn = sympy.Symbol('x'), sympy.Symbol('n', integer=True)
    for f, g in FUNCTIONS:
        assert same(f(n, x**2).diff(x), g(sn, sx**2).diff(sx)), f
        assert same(conjugate(f(n, x)), sympy.conjugate(g(sn, sx))), f
        ours = complex(sympy_value(f(n, x).subs(n, Integer(5)).subs(x, Rational(1, 3)).evalf(20)))
        assert abs(ours - complex(sympy.N(g(sympy.Integer(5), sympy.Rational(1, 3)), 20))) < 1e-14, f
    sa = sympy.Symbol('a')
    assert same(assoc_laguerre(n, a, x).diff(x), sympy.assoc_laguerre(sn, sa, sx).diff(sx))


def test_jacobi_gegenbauer_assoc_legendre_hermite_prob_match_sympy() -> None:
    from sympy_extras.functions import assoc_legendre, gegenbauer, hermite_prob, jacobi
    b = Symbol('b')
    p = Symbol('p', positive=True)
    parameters: list[Expr] = [Integer(0), Integer(1), Integer(-1), Rational(1, 2), Rational(-1, 2), a, -a, b, Integer(3)]
    points: list[Expr] = [x, -x, Integer(0), Integer(1), Integer(-1), oo, x + 1]
    orders: list[Expr] = [Integer(k) for k in range(0, 4)] + [n, m, -m, s]
    different = []

    def check(name: str, ours: Callable[[], Expr], theirs: Callable[[], sympy.Basic]) -> None:
        try:
            expected = theirs()
        except ValueError as error:
            if name == 'jacobi' and 'a + b + 2*n' in str(error):
                # sympy/sympy#31281 (G16): oo, or the node where the leading coefficient may vanish
                assert ours() == oo or 'jacobi(' in str(ours()) or not ours().has(oo), str(ours())
                return
            if name == 'assoc_legendre' and "'2nd index'" in str(error):
                # G19, see test_sympy_issue_31281.test_assoc_legendre_with_an_order_beyond_the_degree
                return
            with pytest.raises(ValueError):
                ours()
            return
        value = ours()
        if kept_at_infinity(value, expected) or value == oo and str(expected).startswith('oo*RisingFactorial('):
            return
        if name == 'assoc_legendre' and expected is sympy.nan:
            return  # see test_sympy_issue_31281.test_assoc_legendre_with_an_order_beyond_the_degree
        if 'zoo' in str(expected) and ('gegenbauer(' in str(value) or '(-1)**' in str(value)) and value != zoo:
            return  # sympy/sympy#31275 (V107), see test_gegenbauer_at_minus_one
        if name == 'hermite_prob' and 'sqrt(pi)/gamma' in str(expected) and '2**' in str(value):
            return  # sympy/sympy#31275 (V110), see test_hermite_prob_at_zero
        if reflected_by_sympy_only(value, expected):
            return
        if not same(value, expected):
            different.append((name, str(value), str(expected)))

    for order, alpha, z in itertools.product(orders, parameters, points):
        so, sa, sz = sympy_value(order), sympy_value(alpha), sympy_value(z)
        degenerate = alpha in (Integer(0), Integer(-1), Rational(-1, 2)) and (alpha == -1 or not order.is_Number)
        if not degenerate:
            # (2*a a nonpositive integer: SymPy's 0 for a = -1 and its quotients of gamma functions at their poles
            # are not the polynomials, see test_gegenbauer_where_twice_the_parameter_is_a_nonpositive_integer)
            check('gegenbauer', lambda: gegenbauer(order, alpha, z), lambda: sympy.gegenbauer(so, sa, sz))
        for beta in [alpha, -alpha, b, Integer(2)]:
            sbeta = sympy_value(beta)
            if beta == alpha and alpha in (Integer(-1), Rational(-1, 2)) and not order.is_Number:
                continue  # the gegenbauer polynomials of the parameter -1/2 or 0, as above
            if beta == alpha and alpha == -1 and order.is_Number and order.is_nonnegative:
                # SymPy's rf(0, n)/rf(-1, n)*gegenbauer(...) is nan: the polynomial here, see
                # test_jacobi_with_parameters_at_the_poles_of_the_gamma_functions
                continue
            if beta == -alpha and alpha != 0:
                # SymPy's form in assoc_legendre, reflected also for an order which may be no integer (G1 of
                # sympy/sympy#31281); see test_jacobi_of_opposite_parameters and
                # test_sympy_issue_31281.test_jacobi_of_opposite_symbolic_parameters
                continue
            check('jacobi', lambda: jacobi(order, alpha, beta, z), lambda: sympy.jacobi(so, sa, sbeta, sz))
    for degree, order2, z in itertools.product(orders, [Integer(k) for k in range(-3, 4)] + [m, -m, p], points):
        sd, so2, sz = sympy_value(degree), sympy_value(order2), sympy_value(z)
        check('assoc_legendre', lambda: assoc_legendre(degree, order2, z), lambda: sympy.assoc_legendre(sd, so2, sz))
    for order, z in itertools.product(orders + [Integer(-2)], points):
        so, sz = sympy_value(order), sympy_value(z)
        check('hermite_prob', lambda: hermite_prob(order, z), lambda: sympy.hermite_prob(so, sz))
    assert not different, different[:20]
    sx, sn, sa, sb = sympy.Symbol('x'), sympy.Symbol('n', integer=True), sympy.Symbol('a'), sympy.Symbol('b')
    for ours, theirs in [(jacobi(n, a, b, x), sympy.jacobi(sn, sa, sb, sx)), (gegenbauer(n, a, x), sympy.gegenbauer(sn, sa, sx)),
                         (assoc_legendre(n, m, x), sympy.assoc_legendre(sn, sympy_value(m), sx)),
                         (hermite_prob(n, x), sympy.hermite_prob(sn, sx))]:
        assert same(ours.diff(x), theirs.diff(sx)), ours
        if isinstance(ours, AssocLegendre):
            # SymPy conjugates on the cuts x < -1 and x > 1 of (1 - x**2)**(m/2), see
            # test_conjugates_of_the_associated_functions
            assert str(conjugate(ours)) == 'conjugate(assoc_legendre(n, m, x))'
            continue
        assert same(conjugate(ours), sympy.conjugate(theirs)), ours


def test_conjugates_of_the_associated_functions() -> None:
    # audit of 2026-12-19 (SymPy too): conjugate(assoc_laguerre(n, a, x)) kept the degree, conjugate(assoc_legendre(n,
    # m, x)) kept the degree and conjugated on the cuts of (1 - x**2)**(m/2): conjugate(assoc_legendre(1, 1, x)) at
    # x = 2, I*sqrt(3), was -I*sqrt(3)
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import AssocLaguerre
    u, v, z = Symbol('u'), Symbol('v'), Symbol('z')
    conjugated = conjugate(AssocLaguerre(u, v, z))
    for point in ({u: 1 + I, v: Integer(2), z: Rational(1, 3)}, {u: Rational(1, 2) - 2*I, v: I, z: -3 + I}):
        value = to_complex(AssocLaguerre(u, v, z).xreplace(point)).conjugate()
        assert abs(to_complex(conjugated.xreplace(point)) - value) < 1e-12*(1 + abs(value))
    assert conjugate(AssocLegendre(u, v, z)) == Conjugate(AssocLegendre(u, v, z))
    assert conjugate(assoc_legendre(u, Integer(1), Integer(2))) == Conjugate(AssocLegendre(u, Integer(1), Integer(2)))
    assert abs(to_complex(conjugate(assoc_legendre(Integer(1), Integer(1), Integer(2)))) - complex(0, 3**0.5)) < 1e-12
    k = Symbol('k', integer=True, nonnegative=True)
    # a polynomial (an even order), an argument in [-1, 1], or off the real axis
    assert conjugate(assoc_legendre(k, Integer(2), z)) == assoc_legendre(k, Integer(2), conjugate(z))
    half = Rational(1, 2)
    assert conjugate(AssocLegendre(u, v, half)) == AssocLegendre(conjugate(u), conjugate(v), half)
    for point in ({u: Rational(1, 2), v: Rational(1, 3), z: Rational(-1, 3) + I}, {u: 1 + I, v: Integer(1), z: Rational(1, 2)}):
        value = to_complex(AssocLegendre(u, v, z).xreplace(point)).conjugate()
        conjugated_node = AssocLegendre(*[conjugate(a.xreplace(point)) for a in (u, v, z)])
        assert abs(to_complex(conjugated_node) - value) < 1e-12*(1 + abs(value))
    # the numerical value of an order 1 + 0*I (mpmath compared it, a TypeError)
    assert abs(to_complex(AssocLegendre(Integer(1), Integer(1), Integer(2))) - complex(0, -3**0.5)) < 1e-12


def test_hermite_functions_of_an_argument_which_is_not_meromorphic() -> None:
    # hermite(m, sqrt(x)) was expanded by its derivatives in x, whose values at 0 (zoo*m*hermite(m - 1, 0),
    # not known to be infinite for a symbol m) were taken for coefficients: the limit of exp(-s*t)*hermite(m,
    # sqrt(t))/sqrt(t) at 0 took 19 s (Gruntz's algorithm asked for the orders up to 129) and came out as
    # oo*(zoo*2**m*m/gamma(1 - m/2) + ...). The function is entire in its argument: its Taylor series there
    from sympy_extras._numeric import reliable_complex
    from sympy_extras._timeout import clock
    from sympy_extras.core import sqrt
    from sympy_extras.core.limits import Limit, limit
    from sympy_extras.functions import exp, gamma, hermite_prob, sign
    t, order = Symbol('t'), Symbol('m')
    started = clock()
    found = Limit(exp(-s*t)*hermite(order, sqrt(t))/sqrt(t), t, 0, '+').doit()
    assert clock() - started < 5
    assert not found.has(zoo) and found == oo*sign(2**order/gamma(Rational(1, 2) - order/2))
    assert limit(hermite(Rational(1, 3), sqrt(t))/sqrt(t), t, 0, '+') == oo
    assert mpmath.hermite(mpmath.mpf(1)/3, 0) > 0
    for function, exact in ((hermite, lambda v, z: mpmath.hermite(v, z)),
                            (hermite_prob, lambda v, z: 2**(-v/2)*mpmath.hermite(v, z/mpmath.sqrt(2)))):
        for degree, shift in ((Rational(1, 3), 0), (Rational(-7, 3), 1)):
            series = function(degree, shift + sqrt(x)).series(x, 0, 2)
            assert not series.has(zoo)
            for small in (Rational(1, 100), Rational(1, 10000)):
                value = reliable_complex(series.removeO(), 30, {x: small})
                near = exact(mpmath.mpf(degree.p)/degree.q, shift + mpmath.sqrt(mpmath.mpf(small.p)/small.q))
                assert value is not None and abs(value - complex(near)) < 20*float(small)**2
    # (a meromorphic argument: the generic expansion, as before)
    series = hermite(order, x).series(x, 0, 2).removeO()
    value = reliable_complex(series, 30, {x: Rational(1, 1000), order: Rational(1, 3)})
    assert value is not None and abs(value - complex(mpmath.hermite(mpmath.mpf(1)/3, 0.001))) < 1e-5


def test_jacobi_with_parameters_at_the_poles_of_the_gamma_functions() -> None:
    # audit of 2026-12-19: jacobi(3, -1, -1, 11) was nan (rf(0, 3)/rf(-1, 3) times a Gegenbauer polynomial, SymPy
    # too), the polynomial sum(binomial(n + a, n - k)*binomial(n + b, k)*((x - 1)/2)**k*((x + 1)/2)**(n - k)) is 660;
    # the numerical value of the node Jacobi(7, -7, -12, -7) was nan (mpmath's), it is 5406720
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import Jacobi, jacobi

    def polynomial(n: int, a: int, b: int, z: int) -> Expr:
        total: Expr = Rational(0)
        for k in range(n + 1):
            total += binomial_of_integers(n + a, n - k)*binomial_of_integers(n + b, k)*Rational(z - 1, 2)**k*Rational(z + 1, 2)**(n - k)
        return total

    for n, a, b, z in [(3, -1, -1, 11), (4, -1, -1, 11), (6, -2, -2, 11), (2, -1, -1, -3), (7, -7, -12, -7)]:
        expected = polynomial(n, a, b, z)
        assert jacobi(Integer(n), Integer(a), Integer(b), Integer(z)) == expected, (n, a, b, z)
        assert abs(to_complex(Jacobi(Integer(n), Integer(a), Integer(b), Integer(z))) - complex(expected)) < 1e-9, (n, a, b)
    assert jacobi(Integer(3), Integer(-1), Integer(-1), x).subs(x, Integer(11)) == 660


def binomial_of_integers(n: int, k: int) -> Expr:
    # the binomial coefficient of an integer n of any sign (n*(n - 1)*...*(n - k + 1)/k!)
    if k < 0:
        return Rational(0)
    value: Expr = Rational(1)
    for j in range(k):
        value = value*(n - j)/(j + 1)
    return value


def test_aseries_with_the_degree_going_to_zero_of_issue_78() -> None:
    # the order term of a factor free of x was 0: TypeError
    from sympy_extras.core.order import Order
    for f, reference in [(chebyshevt, mpmath.chebyt), (chebyshevu, mpmath.chebyu)]:
        e = f(1/x, a).aseries(x)
        assert isinstance(e.getO(), Order)
        series = e.removeO()
        assert series.coeff(x, 0) == 1
        # the coefficients are the derivatives in the degree at 0
        g: Callable[[mpmath.mpf], mpmath.mpf] = lambda n: reference(n, 3)
        h = mpmath.mpf('0.1')
        value = sum(mpmath.diff(g, 0, k)/mpmath.factorial(k)*h**k for k in range(6))
        assert abs(value - g(h)) < 1e-7
