"""Regression tests of the open bugs of group G on limits and series
(older SymPy bug reports which were left unevaluated)."""
from sympy_extras.core import I, Integer, Rational, Symbol, oo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import Limit, limit
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.functions import Piecewise, log


def test_limit_of_partial_sums_sympy_6491() -> None:
    # Limit(Sum(c/(1 + r)**t, (t, 1, n)), n, oo) raised NotImplementedError (no mrv set for a Sum); the limit
    # of the partial sums is the series
    t, n, c = Symbol('t'), Symbol('n'), Symbol('c')
    r = Symbol('r', positive=True)
    value = limit(Sum(c/(1 + r)**t, (t, 1, n)), n, oo)
    assert (value - c/r).cancel() == 0
    k = Symbol('k')
    assert limit(Sum(1/k, (k, 1, n)), n, oo) == oo
    assert limit(Sum(1/k, (k, 1, n)) - Sum(1/k, (k, 1, 2*n)), n, oo) == -log(2)
    # r of unknown sign: the series where it converges, the limit unevaluated elsewhere
    s = Symbol('s')
    generic = limit(Sum(c/(1 + s)**t, (t, 1, n)), n, oo)
    assert isinstance(generic, Piecewise) and isinstance(generic.args[-1].args[0], Limit)


def test_series_with_a_symbolic_power_sympy_6235_6236() -> None:
    # the series at 0 of ((N - 1)**D + 1)/(N**D - 1) and (N - 1)**D/(N**D - 1) were the expressions themselves:
    # (N - 1)**D raised PoleError (the leading term I*pi*D of D*log(N - 1) has is_infinite None), and
    # 1/(N**D - 1) has no expansion with a fixed number of terms; it is now a coefficient, bounded for
    # re(D) != 0
    N, D = Symbol('N'), Symbol('D')
    assert ((N - 1)**D).series(N, 0, 3).removeO().subs(D, 2).expand() == ((N - 1)**2).expand()
    for e in (((N - 1)**D + 1)/(N**D - 1), (N - 1)**D/(N**D - 1)):
        s = e.series(N, 0, 3)
        assert s.getO() is not None
        for d in (Rational(1, 2), Rational(-1, 2), Integer(-3), 1 + I, Rational(-2, 3) + I/2):
            far = numeric_value((e - s.removeO()).subs({D: d, N: Rational(1, 100)}), 120)
            near = numeric_value((e - s.removeO()).subs({D: d, N: Rational(1, 1000)}), 120)
            assert far is not None and near is not None
            # the remainder is O(N**3)
            assert abs(complex(near)) < 2e-3*abs(complex(far))
