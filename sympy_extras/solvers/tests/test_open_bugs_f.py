"""Regression tests of the open bugs of group F on recurrences."""
from sympy_extras.core import Eq, Function, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Piecewise
from sympy_extras.polys.polytools import cancel
from sympy_extras.solvers.recurr import rsolve_linear


def test_recurrence_with_coefficients_in_c_to_the_n_v309() -> None:
    # open bugs, group F, item 4 (V309 of the SymPy test dump, test_wester.py test_Z4): coefficients rational
    # in c**n raised ValueError "the coefficients must be rational functions of n"; the solution, checked
    # against Mathematica's RSolve and by iterating the recurrence, is
    # (c**(2n+2) - 2c**(n+1) - 2c**(n+2) + (n+1)c**2 + 2c - n)/((c - 1)**2 (c + 1) (c**n - 1))
    n, c = Symbol('n'), Symbol('c')
    r = Function('r')
    equation = Eq(r(n), (1 + c - c**(n - 1) - c**(n + 1))/(1 - c**n)*r(n - 1)
                  - c*(1 - c**(n - 2))/(1 - c**(n - 1))*r(n - 2) + 1)
    solution = rsolve_linear(equation, r(n), {r(1): Integer(1), r(2): (2 + 2*c + c**2)/(1 + c)})
    assert isinstance(solution, Piecewise)
    general = solution.args[-1].expr
    expected = (c**(2*n + 2) - 2*c**(n + 1) - 2*c**(n + 2) + (n + 1)*c**2 + 2*c - n)/((c - 1)**2*(c + 1)*(c**n - 1))
    for cv in (Integer(5), Rational(-3, 2), Rational(1, 7)):
        values: dict[int, Expr] = {1: Integer(1), 2: (2 + 2*cv + cv**2)/(1 + cv)}
        for k in range(3, 9):
            values[k] = cancel((1 + cv - cv**(k - 1) - cv**(k + 1))/(1 - cv**k)*values[k - 1]
                               - cv*(1 - cv**(k - 2))/(1 - cv**(k - 1))*values[k - 2] + 1)
        for k in range(1, 9):
            assert cancel(general.subs(c, cv).subs(n, k) - values[k]) == 0
            assert cancel(expected.subs(c, cv).subs(n, k) - values[k]) == 0


def test_q_recurrences_solved_or_refused() -> None:
    # open bugs, group F, item 4: other coefficients in c**n, solved, or refused with None (not ValueError)
    n, c = Symbol('n'), Symbol('c')
    y = Function('y')
    # y = C0*(2**n + 1)
    found = rsolve_linear((2**n + 1)*y(n + 1) - (2**(n + 1) + 1)*y(n), y(n))
    assert found is not None and cancel(found/(2**n + 1)) == Symbol('C0')
    # (c**(n + 1) - 1)*y(n + 1) - (c**n - 1)*y(n) = n: y(n) = n*(n - 1)/(2*(c**n - 1)) for n >= 1, y(0) free
    found = rsolve_linear((c**(n + 1) - 1)*y(n + 1) - (c**n - 1)*y(n) - n, y(n))
    assert isinstance(found, Piecewise)
    assert cancel(found.args[-1].expr - n*(n - 1)/(2*(c**n - 1))) == 0
    # no solution rational in c**n (y(n + 1) = c**n*y(n): c**(n*(n - 1)/2)), and coefficients mixing n and
    # c**n: None here once, solved since task RE (solvers/qrecurr.py, tests in test_qrecurr.py)
    assert rsolve_linear(y(n + 1) - c**n*y(n), y(n)) == Symbol('C0')*c**(n*(n - 1)/2)
    found = rsolve_linear(y(n + 1) - (n + c**n)*y(n), y(n))
    assert found is not None
    for k in range(4):
        assert cancel((found.subs(n, k + 1) - (k + c**k)*found.subs(n, k)).doit()) == 0
