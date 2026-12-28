"""Task SF of the summation round: the sums of q-hypergeometric terms by
``Sum.doit`` (q-Gosper, q-Zeilberger, the summation theorems of basic
hypergeometric series), and the fixes of :mod:`sympy_extras.concrete.qhyper`
they needed. Every closed form is checked here against the sums of its
terms: exactly at the first values of the upper limit, and by the partial
sums at real and complex points for the infinite sums."""
from __future__ import annotations

import time
from typing import Callable

import mpmath

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.qhyper import QPochhammer, qbinomial, qpochhammer, qzeilberger
from sympy_extras.concrete.qsums import q_bases, q_infinite_sum, q_normal, q_product, q_sum, qzeilberger_sum
from sympy_extras.core import Basic, Expr, I, Integer, Rational, Symbol, add, oo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.relational import Eq
from sympy_extras.functions import Piecewise
from sympy_extras.functions.elementary.complexes import Abs
from sympy_extras.polys.polytools import cancel

q, x, z, a, b, c = (Symbol(s) for s in 'qxzabc')
k = Symbol('k', integer=True)
n = Symbol('n', integer=True, nonnegative=True)
m = Symbol('m', integer=True, nonnegative=True)
N = Symbol('N', integer=True, nonnegative=True)
P = QPochhammer


def _ex(e: Basic) -> Expr:
    assert isinstance(e, Expr), e
    return e


def _at(e: Expr, point: dict[Basic, Basic]) -> Expr:
    """``e`` at ``point``, the q-Pochhammer symbols of integer length
    multiplied out."""
    return _ex(_ex(e.subs(point)).doit())


#: the rational points of the parameters at which the finite closed forms are checked (``q`` kept: the
#: cancellation in all the parameters took minutes)
POINTS: list[dict[Basic, Basic]] = [
    {a: Rational(2, 13), b: Rational(3, 7), c: Rational(-5, 11), x: Rational(7, 5)},
    {a: Integer(-3), b: Rational(5, 2), c: Rational(4, 9), x: Rational(-2, 3)}]


def _finite_check(term: Expr, hi: Expr, var: Symbol, value: Expr, values: range = range(0, 6),
                  points: list[dict[Basic, Basic]] = POINTS) -> None:
    """``value`` is the sum of ``term`` from 0 to ``hi`` at ``var`` in
    ``values``: exactly, as rational functions of ``q``, the other
    parameters at the ``points``."""
    for point in points:
        at: dict[Basic, Basic] = dict(point)
        for v in values:
            at[var] = Integer(v)
            top = _ex(hi.subs(var, Integer(v)))
            assert isinstance(top, Integer)
            direct = add(*[_at(_ex(term.subs(k, Integer(j))), at) for j in range(0, top.p + 1)])
            assert cancel(_at(value, at) - direct) == 0, (v, point, value)


#: a term of an infinite sum written in mpmath: its value at ``k`` and at the point (the values by name)
MpTerm = Callable[[int, dict[str, mpmath.mpc]], mpmath.mpc]


def _infinite_check(term: MpTerm, lo: int, value: Expr, point: dict[Symbol, Expr], terms: int = 150) -> None:
    """``value`` is the sum from ``lo`` to infinity of the term at
    ``point`` (written in mpmath, independently: 40 digits)."""
    with mpmath.workprec(200):
        expected = numeric_value(_ex(value.subs(dict(point))), 200)
        assert expected is not None
        at: dict[str, mpmath.mpc] = {}
        for s, v in point.items():
            number = numeric_value(v, 200)
            assert number is not None
            at[s.name] = number
        total = mpmath.fsum(term(j, at) for j in range(lo, lo + terms))
        assert abs(total - expected) < mpmath.mpf(10)**-40*max(1, abs(expected)), (total, expected)


def _qp(a: mpmath.mpc, q: mpmath.mpc, j: int) -> mpmath.mpc:
    return mpmath.mpc(mpmath.fprod([1 - a*q**i for i in range(j)]))


def _closed(e: Expr) -> tuple[Expr, Basic]:
    """The value and the condition of ``Piecewise((value, condition),
    (Sum(...), True))``."""
    assert isinstance(e, Piecewise), e
    assert len(e.args) == 2 and isinstance(e.args[1].expr, Sum), e
    return _ex(e.args[0].expr), e.args[0].cond


# ---------------------------------------------------------------------
# finite sums


def test_q_binomial_theorem_finite() -> None:
    term = q**(k*(k - 1)/2)*qbinomial(n, k, q)*x**k
    value = _ex(Sum(term, (k, 0, n)).doit())
    assert value == P(-x, q, n)
    _finite_check(term, n, n, value)


def test_sum_of_squares_of_q_binomials() -> None:
    # needed q**n and q**(n - 1) combined in the ratio of the q-Zeilberger algorithm
    term = qbinomial(n, k, q)**2*q**(k**2)
    value = _ex(Sum(term, (k, 0, n)).doit())
    assert value == P(q, q, 2*n)/P(q, q, n)**2
    _finite_check(term, n, n, value)


def test_q_chu_vandermonde() -> None:
    term = qpochhammer(q**(-n), q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*q**k
    value = qzeilberger_sum(term, (k, 0, n), q)
    assert value == b**n*P(c/b, q, n)/P(c, q, n)
    _finite_check(term, n, n, value)
    # the other form: the power (c*q**n/b)**k was not q-hypergeometric in n
    term = qpochhammer(q**(-n), q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*(c*q**n/b)**k
    value = _ex(Sum(term, (k, 0, n)).doit())
    assert value == P(c/b, q, n)/P(c, q, n)
    _finite_check(term, n, n, value)


def test_q_chu_vandermonde_doit() -> None:
    term = qpochhammer(q**(-n), q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*q**k
    value = _ex(Sum(term, (k, 0, n)).doit())
    assert isinstance(value, Piecewise) and value.args[-1].expr == b**n*P(c/b, q, n)/P(c, q, n)
    # the cases of eval_sum at b = 0 and c = 0 hold too
    zeros: list[dict[Basic, Basic]] = [{b: Integer(0)}, {c: Integer(0)}, {b: Integer(0), c: Integer(0)}]
    for zero in zeros:
        points = [{**point, **zero} for point in POINTS]
        _finite_check(term, n, n, _ex(value.subs(zero)), range(0, 4), points)


def test_q_pfaff_saalschutz() -> None:
    term = qpochhammer(q**(-n), q, k)*qpochhammer(a, q, k)*qpochhammer(b, q, k)/(
        qpochhammer(q, q, k)*qpochhammer(c, q, k)*qpochhammer(a*b*q**(1 - n)/c, q, k))*q**k
    value = qzeilberger_sum(term, (k, 0, n), q)
    assert value == P(c/a, q, n)*P(c/b, q, n)/(P(c, q, n)*P(c/(a*b), q, n))
    _finite_check(term, n, n, value, range(0, 4))


def test_q_vandermonde_in_q_binomials() -> None:
    term = qbinomial(m, k, q)*qbinomial(n, N - k, q)*q**((m - k)*(N - k))
    value = _ex(Sum(term, (k, 0, N)).doit())
    # the q-binomial coefficient [m + n, N] (the symbol (q**(-m - n); q)_N reflected)
    assert value == P(q, q, m + n)/(P(q, q, N)*P(q, q, m + n - N))
    for mv, nv in ((2, 3), (4, 1)):
        point: dict[Basic, Basic] = {m: Integer(mv), n: Integer(nv)}
        _finite_check(_ex(term.subs(point)), N, N, _ex(value.subs(point)), range(0, 7))


def test_q_hockey_stick() -> None:
    term = q**k*qbinomial(m + k, k, q)
    value = _ex(Sum(term, (k, 0, n)).doit())
    assert value == P(q, q, m + n + 1)/(P(q, q, n)*P(q, q, m + 1))
    for mv in (0, 2, 3):
        _finite_check(_ex(term.subs(m, Integer(mv))), n, n, _ex(value.subs(m, Integer(mv))))


def test_alternating_sum_of_q_binomials() -> None:
    # the certificate has a pole at n = 0: the closed form holds from n = 1
    term = (-1)**k*qbinomial(n, k, q)*q**(k*(k - 1)/2)
    value = _ex(Sum(term, (k, 0, n)).doit())
    assert value == Piecewise((1, Eq(n, 0)), (0, True))
    _finite_check(term, n, n, value)


def test_q_telescoping_sum() -> None:
    # q-Gosper on a rational function of q**k: q**k/((1 - q**k)*(1 - q**(k + 1)))
    term = q**k/((1 - q**k)*(1 - q**(k + 1)))
    value = _ex(Sum(term, (k, 1, n)).doit())
    assert not value.has(Sum)
    generic = _ex(value.args[-1].expr) if isinstance(value, Piecewise) else value
    assert cancel(generic - q*(q**n - 1)/((q - 1)**2*(q**(n + 1) - 1))) == 0
    for v in range(1, 6):
        direct = add(*[_ex(term.subs(k, Integer(j))) for j in range(1, v + 1)])
        assert cancel(_ex(generic.subs(n, Integer(v))) - direct) == 0


def test_no_closed_form_stays_unevaluated() -> None:
    # the sum of the q-binomial coefficients (the Galois numbers) has no closed form
    start = time.time()
    s = Sum(qbinomial(n, k, q), (k, 0, n))
    assert s.doit().has(Sum)
    assert time.time() - start < 60


def test_q_bases_cheap_refusal() -> None:
    assert q_bases(qbinomial(n, k, q)*x**k, k) == [q]
    assert q_bases(q**k/(1 - q**k), k) == [q]
    assert q_bases(z**k/qpochhammer(q**2, q**2, k), k) == [q]
    # products of powers x**k and polynomials have no base: the other methods sum them
    assert q_bases(k*x**k, k) == []
    assert q_bases(x**k/(k + 1), k) == []
    # a base which is in the limits is not constant
    assert q_sum(q**(k**2), k, Integer(0), q) is None
    # the sums of q**k and k*q**k keep their case at q = 1 (SymPy's methods)
    assert Sum(q**k, (k, 0, n)).doit() == Piecewise((n + 1, Eq(q, 1)), ((1 - q**(n + 1))/(1 - q), True))


def test_q_product_and_normal_form() -> None:
    assert q_product(1 + x*q**n, n, q) == P(-x, q, n)
    assert q_product((1 - a*q**n)/(1 - c*q**n), n, q, 1) == P(a*q, q, n - 1)/P(c*q, q, n - 1)
    assert q_product(2*q**n, n, q) == 2**n*q**(n*(n - 1)/2)
    assert q_normal(P(a, q, n + 1) - (1 - a*q**n)*P(a, q, n), q) == 0
    # the triangular powers and powers of other bases at shifted exponents
    assert q_normal(q**(n*(n + 1)/2) - q**n*q**(n*(n - 1)/2), q) == 0
    assert q_normal(x**(n + 1) - x*x**n, q) == 0


def test_qzeilberger_fixes() -> None:
    # sum of the squares: the recurrence of order one (no recurrence before)
    Z = qzeilberger(qbinomial(n, k, q)**2*q**(k**2), n, k, q, max_order=1)
    assert Z is not None and Z.order == 1
    assert cancel(Z.coefficients[0]/Z.coefficients[1] + (1 + q**(n + 1))*(1 - q**(2*n + 1))/(1 - q**(n + 1))) == 0
    # the power (c*q**n/b)**k: a ValueError before
    term = qpochhammer(q**(-n), q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*(c*q**n/b)**k
    Z = qzeilberger(term, n, k, q, max_order=1)
    assert Z is not None and Z.order == 1
    assert cancel(Z.coefficients[0]/Z.coefficients[1] - (b - c*q**n)/(b*(c*q**n - 1))) == 0


# ---------------------------------------------------------------------
# infinite sums


def test_q_binomial_theorem_infinite() -> None:
    term = qpochhammer(a, q, k)/qpochhammer(q, q, k)*z**k
    value, condition = _closed(_ex(Sum(term, (k, 0, oo)).doit()))
    assert value == P(a*z, q, oo)/P(z, q, oo)
    assert condition == ((Abs(q) < 1) & (Abs(z) < 1))
    def mp(j: int, p: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return _qp(p['a'], p['q'], j)/_qp(p['q'], p['q'], j)*p['z']**j

    _infinite_check(mp, 0, value, {q: Rational(3, 10), a: Rational(5, 2), z: Rational(-2, 5)})
    _infinite_check(mp, 0, value, {q: Rational(1, 3) + I/4, a: 2 - I, z: Rational(1, 4) + I/3})
    # from k = 2: the first terms taken off
    value, condition = _closed(_ex(Sum(term, (k, 2, oo)).doit()))
    _infinite_check(mp, 2, value, {q: Rational(-1, 4), a: Rational(7, 3), z: Rational(1, 3)})


def test_euler_identities() -> None:
    term = z**k/qpochhammer(q, q, k)
    value, condition = _closed(_ex(Sum(term, (k, 0, oo)).doit()))
    assert value == 1/P(z, q, oo)
    assert condition == ((Abs(q) < 1) & (Abs(z) < 1))
    _infinite_check(lambda j, p: p['z']**j/_qp(p['q'], p['q'], j), 0, value,
                    {q: Rational(1, 3) - I/5, z: Rational(-1, 2) + I/4}, 300)
    term = q**(k*(k - 1)/2)*z**k/qpochhammer(q, q, k)
    value, condition = _closed(_ex(Sum(term, (k, 0, oo)).doit()))
    assert value == P(-z, q, oo)
    assert condition == (Abs(q) < 1)
    # no condition on z
    _infinite_check(lambda j, p: p['q']**(j*(j - 1)//2)*p['z']**j/_qp(p['q'], p['q'], j), 0, value,
                    {q: Rational(1, 3) - I/5, z: 3 + 2*I}, 120)


def test_q_gauss() -> None:
    term = qpochhammer(a, q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*(c/(a*b))**k
    value, condition = _closed(_ex(Sum(term, (k, 0, oo)).doit()))
    assert value == P(c/a, q, oo)*P(c/b, q, oo)/(P(c, q, oo)*P(c/(a*b), q, oo))
    assert condition == ((Abs(q) < 1) & (Abs(c/(a*b)) < 1))
    def mp(j: int, p: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return (_qp(p['a'], p['q'], j)*_qp(p['b'], p['q'], j)/(_qp(p['q'], p['q'], j)*_qp(p['c'], p['q'], j))
                * (p['c']/(p['a']*p['b']))**j)

    _infinite_check(mp, 0, value, {q: Rational(2, 5), a: Rational(-7, 3), b: Rational(5, 2), c: Rational(3, 4)})
    _infinite_check(mp, 0, value, {q: Rational(1, 4) + I/3, a: 2 + I, b: -3*I, c: 1 - I})


def test_q_kummer() -> None:
    term = qpochhammer(a, q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(a*q/b, q, k))*(-q/b)**k
    value, condition = _closed(_ex(Sum(term, (k, 0, oo)).doit()))
    assert value == (P(-q, q, oo)*P(a*q, q**2, oo)*P(a*q**2/b**2, q**2, oo)/(P(a*q/b, q, oo)*P(-q/b, q, oo)))
    assert condition == ((Abs(q) < 1) & (Abs(q/b) < 1))
    def mp(j: int, p: dict[str, mpmath.mpc]) -> mpmath.mpc:
        a_, b_, q_ = p['a'], p['b'], p['q']
        return _qp(a_, q_, j)*_qp(b_, q_, j)/(_qp(q_, q_, j)*_qp(a_*q_/b_, q_, j))*(-q_/b_)**j

    _infinite_check(mp, 0, value, {q: Rational(3, 10), a: Rational(2, 3), b: Rational(-5, 7)})
    _infinite_check(mp, 0, value, {q: Rational(1, 3) + I/4, a: Rational(1, 2) - I, b: -2 + I})


def test_one_phi_one() -> None:
    term = qpochhammer(a, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*(-1)**k*q**(k*(k - 1)/2)*(c/a)**k
    value, condition = _closed(_ex(Sum(term, (k, 0, oo)).doit()))
    assert value == P(c/a, q, oo)/P(c, q, oo)
    assert condition == (Abs(q) < 1)
    def mp(j: int, p: dict[str, mpmath.mpc]) -> mpmath.mpc:
        a_, c_, q_ = p['a'], p['c'], p['q']
        return _qp(a_, q_, j)/(_qp(q_, q_, j)*_qp(c_, q_, j))*(-1)**j*q_**(j*(j - 1)//2)*(c_/a_)**j

    _infinite_check(mp, 0, value, {q: Rational(-2, 5), a: Rational(1, 7), c: Rational(9, 4)}, 120)
    _infinite_check(mp, 0, value, {q: Rational(1, 2) + I/3, a: 2 - I, c: 3 + I}, 120)


def test_rogers_ramanujan() -> None:
    value, condition = _closed(_ex(Sum(q**(k**2)/qpochhammer(q, q, k), (k, 0, oo)).doit()))
    assert value == 1/(P(q, q**5, oo)*P(q**4, q**5, oo)) and condition == (Abs(q) < 1)
    _infinite_check(lambda j, p: p['q']**(j*j)/_qp(p['q'], p['q'], j), 0, value, {q: Rational(1, 2) - I/3}, 60)
    value, condition = _closed(_ex(Sum(q**(k**2 + k)/qpochhammer(q, q, k), (k, 0, oo)).doit()))
    assert value == 1/(P(q**2, q**5, oo)*P(q**3, q**5, oo)) and condition == (Abs(q) < 1)
    _infinite_check(lambda j, p: p['q']**(j*j + j)/_qp(p['q'], p['q'], j), 0, value, {q: Rational(-3, 5)}, 60)


def test_q_infinite_sum_refuses_other_series() -> None:
    # 2phi1 at another argument: no theorem
    term = qpochhammer(a, q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*z**k
    assert q_infinite_sum(term, (k, 0, oo), q) is None


def test_qpochhammer_numeric_values() -> None:
    # the infinite product and the lengths which are not integers, by mpmath's qp
    assert abs(numeric_value(QPochhammer(Rational(1, 2), Rational(1, 3), oo), 60)
               - mpmath.qp(mpmath.mpf(1)/2, mpmath.mpf(1)/3)) < mpmath.mpf(10)**-15
    value = numeric_value(QPochhammer(Rational(1, 2), Rational(1, 3), Rational(5, 2)), 60)
    with mpmath.workprec(60):
        half, third = mpmath.mpf(1)/2, mpmath.mpf(1)/3
        expected = mpmath.qp(half, third)/mpmath.qp(half*third**mpmath.mpf(2.5), third)
    assert value is not None and abs(value - expected) < mpmath.mpf(10)**-15
    # negative lengths: (a; q)_{-2} = 1/((1 - a/q)*(1 - a/q**2))
    assert abs(numeric_value(QPochhammer(Rational(1, 2), Rational(1, 3), -2), 60) - mpmath.mpf(4)/7) < mpmath.mpf(10)**-15
    # no value for |q| >= 1
    assert numeric_value(QPochhammer(Rational(1, 2), Integer(3), oo), 60) is None
