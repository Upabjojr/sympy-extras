"""sympy/sympy#32193 RD5: the tower exp -> log -> exp given up with
``handle_first='log'`` because of a stale flag of the exponentials."""
from __future__ import annotations

from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import exp, log
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate

x = Symbol('x')


def test_rd5_exponential_of_a_logarithm_of_an_exponential() -> None:
    # the logarithms come first (the default) and give a new extension, so the exponentials are not looked at in
    # that pass: the flag of an earlier pass said "no new exponential" and the tower was given up with
    # NotImplementedError ("Couldn't find an elementary transcendental extension"); handle_first='exp' always
    # worked. exp(L**2) and exp(x*L) with L = log(exp(x) + 1) are not elementary (Liouville: no logarithmic part, and
    # the exponential part would need y' + 2*L*L'*y = 1 in the tower, which has no solution; the same verdicts as
    # handle_first='exp')
    L = log(exp(x) + 1)
    for f in (exp(L**2), exp(x*L), exp(x)*exp(L**2)*L):
        found = risch_integrate(f, x)
        assert isinstance(found, NonElementaryIntegral), (f, found)
        assert isinstance(risch_integrate(f, x, handle_first='exp'), NonElementaryIntegral), f
    # an elementary one in the same tower: d/dx exp(L**2)/2 = exp(L**2)*L*exp(x)/(exp(x) + 1)
    f = exp(x)*exp(L**2)*L/(exp(x) + 1)
    found = risch_integrate(f, x)
    assert (found.diff(x) - f).simplify() == 0
    assert found == exp(L**2)/2
