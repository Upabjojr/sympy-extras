"""Regression tests of the known bugs of batch 32 in the core:
``rewrite`` with an evaluating function of :mod:`sympy_extras.functions`
as its target."""
from __future__ import annotations

import sympy
from sympy.testing.pytest import raises

from sympy_extras._testing import untyped
from sympy_extras.core import Integer, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.functions import (Abs, Exp, FallingFactorial, Gamma, Log, Sin, Tanh, abs_, atan, cos, exp, factorial,
                                    ff, gamma, log, piecewise, polarify, sin, sqrt, tanh)

x = Symbol('x')
r = Symbol('r', real=True)
k = Symbol('k')


def test_rewrite_with_an_evaluating_function() -> None:
    # sin(x).rewrite(exp), exp the evaluating function (not the class Exp),
    # was sin(x) unchanged: the target was taken for a foreign object
    assert sin(x).rewrite(exp) == sin(x).rewrite(Exp) != sin(x)
    assert tanh(x).rewrite(exp) == tanh(x).rewrite(Exp) != tanh(x)
    assert atan(x).rewrite(log) == atan(x).rewrite(Log) != atan(x)
    assert factorial(x).rewrite(gamma) == factorial(x).rewrite(Gamma) != factorial(x)
    assert abs_(r).rewrite(piecewise) != abs_(r)
    assert sin(x).rewrite(sqrt) == sin(x).rewrite('sqrt')
    # the patterns too: only the sine of sin(x) + tanh(x) rewritten
    both = sin(x) + tanh(x)
    assert both.rewrite(sin, exp) == sin(x).rewrite(Exp) + tanh(x)
    assert both.rewrite(sin, exp) == both.rewrite(Sin, Exp)
    assert both.rewrite(tanh, exp) == both.rewrite(Tanh, Exp)


def test_rewrite_target_which_is_no_class_raises() -> None:
    # a function which names no class (a lambda, polarify) returned the
    # expression unchanged, hiding the mistake
    raises(TypeError, lambda: untyped(Basic.rewrite)(sin(x), lambda t: t))
    raises(TypeError, lambda: untyped(Basic.rewrite)(sin(x), polarify))
    raises(TypeError, lambda: untyped(Basic.rewrite)(sin(x), 3))
    raises(TypeError, lambda: sin(x).rewrite('sin', exp))
    # a pattern which is a function without a class
    raises(TypeError, lambda: untyped(Basic.rewrite)(sin(x), polarify, exp))


def test_rewrite_keeps_the_other_targets() -> None:
    # the classes, the names, the classes of SymPy and the functions of
    # SymPy (by their names, SymPy's rule) still work
    assert cos(x).rewrite(sympy.exp) == cos(x).rewrite(Exp)
    assert cos(x).rewrite(sympy.sqrt) == cos(x).rewrite('sqrt')
    assert ff(x, k).rewrite(gamma) == ff(x, k).rewrite(Gamma) != ff(x, k)
    assert Integer(3).rewrite(exp) == Integer(3)
    assert abs_(r).rewrite(piecewise) == Abs(r).rewrite('Piecewise')
    assert isinstance(ff(x, k), FallingFactorial)
