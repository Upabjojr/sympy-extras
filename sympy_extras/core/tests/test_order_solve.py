"""The point of an Order moved to infinity is solved by the native
solveset (it went to SymPy's solveset through the bridge); its first
solution is SymPy's, up to the form."""
from __future__ import annotations

import sympy

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Rational, Symbol
from sympy_extras.core.order import _solveset_first
from sympy_extras.interop import SymPyBridge, expr_from_sympy


def test_first_solution_matches_sympy() -> None:
    sk, sd = sympy.symbols('k d')
    k, d = Symbol('k'), Symbol('d')
    equations = [sk - sympy.exp(-sd), sk - 2*sympy.exp(3*sd), sympy.exp(sd) - 5, sympy.log(sd) - sk,
                 sympy.exp(1/sd) - sk]
    at = {k: Rational(3, 7)}
    native = 0
    for e in equations:
        ours = expr_from_sympy(e)
        solved, first = _solveset_first(ours, d)
        theirs = SymPyBridge().solve_first(ours, d)
        if not solved:
            # log(d) - k: the native solveset gives a ConditionSet, the
            # bridge's is asked
            continue
        native += 1
        if theirs is None:
            # SymPy's solveset gives a ConditionSet (exp(1/d) - k): the
            # native solution is checked by substitution
            assert first is not None
            residual = reliable_complex(ours.subs(d, first), 20, at)
            assert residual is not None and abs(residual) < 1e-15, (e, first)
            continue
        assert first is not None, e
        value = reliable_complex(first - theirs, 20, at)
        assert value is not None and abs(value) < 1e-15, (e, first, theirs)
    assert native == 4
    # an equation without solution, and one whose solutions are a union
    # (left to the bridge, which gives none)
    assert _solveset_first(expr_from_sympy(sympy.exp(sd)), d) == (True, None)
    assert _solveset_first(expr_from_sympy(sk - sympy.sin(sd)), d)[0] is False


def test_first_solution_under_a_condition_on_the_parameters() -> None:
    # (False, None) before for k - exp(-d): solveset puts the images under Ne(k, 0) (no solution at
    # k = 0), and the first solution of the generic values was not taken; log(1/k) came from solve
    from sympy_extras.core.order import _solve_for
    from sympy_extras.functions import exp, log
    k, d = Symbol('k'), Symbol('d')
    assert _solveset_first(k - exp(-d), d) == (True, -log(k))
    assert _solve_for(k - exp(-d), d) == -log(k)
    solved, first = _solveset_first(k - 2*exp(3*d), d)
    assert solved and first is not None
    residual = reliable_complex((k - 2*exp(3*d)).subs(d, first), 20, {k: Rational(3, 7)})
    assert residual is not None and abs(residual) < 1e-15
    # d*exp(d) = k: the case Eq(k, 0) is no generic solution
    assert _solveset_first(d*exp(d) - k, d)[0] is True
