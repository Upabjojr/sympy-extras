"""Regression tests of sympy/sympy#32180, group A (``trigsimp`` and ``fu``).

The noncommutative symbols stand for matrices: every result is compared
with its input at random complex 2x2 matrices (the matrix functions through
``mpmath.expm``), so that a rule which needs commuting factors shows.
"""
from __future__ import annotations

import random
from typing import Callable

import mpmath

from sympy_extras._testing import untyped
from sympy_extras.core import Integer, Symbol, Tuple
from sympy_extras.core.add import Add
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Lambda
from sympy_extras.core.mul import Mul
from sympy_extras.core._precision import working_digits
from sympy_extras.core.numbers import ImaginaryUnit, Pi, Rational
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq
from sympy_extras.functions import cos, cosh, exp, sin, sinh, tan
from sympy_extras.functions.elementary.exponential import Exp
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh, Tanh
from sympy_extras.functions.elementary.trigonometric import Cos, Sin, Tan
from sympy_extras.simplify.fu import TR2i, TR8, TR9, TR10i, TR14, TRmorrie, fu, hyper_as_trig
from sympy_extras.simplify.simplify import simplify
from sympy_extras.simplify.trigsimp import exptrigsimp, futrig, trigsimp

x = Symbol('x')
a, b = Symbol('a', commutative=False), Symbol('b', commutative=False)

Env = dict[Expr, 'mpmath.matrix']
Simplifier = Callable[[Expr], Expr]


def _value(e: Expr, env: Env) -> 'mpmath.matrix':
    """``e`` at the matrices of ``env`` (a number is a multiple of the identity)."""
    if e in env:
        return env[e]
    if isinstance(e, Add):
        total = mpmath.zeros(2)
        for t in e.args:
            assert isinstance(t, Expr)
            total = total + _value(t, env)
        return total
    if isinstance(e, Mul):
        product = mpmath.eye(2)
        for t in e.args:
            assert isinstance(t, Expr)
            product = product * _value(t, env)
        return product
    if isinstance(e, Pow):
        assert isinstance(e.exp, Integer)
        base = _value(e.base, env)
        n = e.exp.p
        return base ** n if n >= 0 else mpmath.inverse(base) ** (-n)
    if isinstance(e, Rational):
        return mpmath.eye(2) * mpmath.mpf(e.p) / e.q
    if isinstance(e, ImaginaryUnit):
        return mpmath.eye(2) * mpmath.mpc(0, 1)
    if isinstance(e, Pi):
        return mpmath.eye(2) * mpmath.pi
    arg = e.args[0]
    assert isinstance(arg, Expr)
    m = _value(arg, env)
    if isinstance(e, Exp):
        return mpmath.expm(m)
    j = mpmath.mpc(0, 1)
    if isinstance(e, (Sin, Cos, Tan)):
        p, q = mpmath.expm(j * m), mpmath.expm(-j * m)
        s, c = (p - q) / (2 * j), (p + q) / 2
    else:
        p, q = mpmath.expm(m), mpmath.expm(-m)
        s, c = (p - q) / 2, (p + q) / 2
    if isinstance(e, (Sin, Sinh)):
        return s
    if isinstance(e, (Cos, Cosh)):
        return c
    assert isinstance(e, (Tan, Tanh)), e
    return s * mpmath.inverse(c)


def _same_value(e1: Expr, e2: Expr) -> bool:
    """Whether ``e1`` and ``e2`` agree at three random choices of matrices
    for ``a`` and ``b`` and of a number for ``x``."""
    rnd = random.Random(1)
    with working_digits(30):
        for _ in range(3):
            def entry() -> 'mpmath.mpc':
                return mpmath.mpc(rnd.uniform(-0.8, 0.8), rnd.uniform(-0.3, 0.3))
            env: Env = {a: mpmath.matrix([[entry(), entry()], [entry(), entry()]]),
                        b: mpmath.matrix([[entry(), entry()], [entry(), entry()]]),
                        x: mpmath.eye(2) * entry()}
            d = _value(e1, env) - _value(e2, env)
            if max(abs(d[i, k]) for i in range(2) for k in range(2)) > mpmath.mpf(10) ** -20:
                return False
    return True


def test_oracle_sees_noncommuting_matrices() -> None:
    # the oracle tells the addition theorem of noncommuting matrices from a false one
    assert not _same_value(sin(a)*cos(b) + cos(a)*sin(b), sin(a + b))
    assert _same_value(sin(a)*cos(x) + cos(a)*sin(x), sin(a + x))


def test_ST2_no_addition_theorems_for_noncommuting_arguments() -> None:
    # sympy/sympy#32180 ST2: trigsimp and simplify gave sin(a + b) and sinh(a + b), true only when a and b commute
    for e in (sin(a)*cos(b) + cos(a)*sin(b), sinh(a)*cosh(b) + cosh(a)*sinh(b)):
        functions: tuple[Simplifier, ...] = (trigsimp, simplify, fu, TR10i)
        for f in functions:
            r = f(e)
            assert _same_value(r, e), (f, e, r)
    assert trigsimp(sin(a)*cos(b) + cos(a)*sin(b)) == sin(a)*cos(b) + cos(a)*sin(b)
    # the sums with one noncommutative symbol still combine: its functions commute
    assert trigsimp(sin(a)*cos(x) + cos(a)*sin(x)) == sin(a + x)


def test_ST2_noncommutative_factors_stay_in_place() -> None:
    # sympy/sympy#32180 ST2: (cos(a) + 1)*b*(cos(a) - 1) was -b*sin(a)**2 (TR14 put b in front)
    e = (cos(a) + 1)*b*(cos(a) - 1)
    functions: tuple[Simplifier, ...] = (trigsimp, simplify, fu, TR14)
    for f in functions:
        assert _same_value(f(e), e), f
    # TR2i added the exponents of a*b*a: tan(x)*a**2*b (the default trigsimp was right)
    e = sin(x)*a*b*a/cos(x)
    others: tuple[Simplifier, ...] = (TR2i, fu, exptrigsimp, trigsimp, simplify)
    for f in others:
        assert f(e) == tan(x)*a*b*a, f
    assert trigsimp(e, method='fu') == tan(x)*a*b*a
    # TRmorrie moved b out of cos(a)*b*cos(2*a): sin(4*a)*sin(a)**(-1)*b/4
    e = cos(a)*b*cos(2*a)
    assert TRmorrie(e) == e
    # TR9 and TR8 combined functions of noncommuting arguments
    assert TR9(sin(a) + sin(b)) == sin(a) + sin(b)
    assert TR8(cos(a)*cos(b)) == cos(a)*cos(b)
    # the split of the trigonometric factors in futrig: b*cos(a)*b was b**2*cos(a)
    assert trigsimp(b*cos(a)*b) == b*cos(a)*b


def test_ST2_masked_functions_keep_their_place() -> None:
    # sympy/sympy#32180 ST2 (found by the matrix check): hyper_as_trig masked the
    # noncommutative sin(b) by a commutative Dummy, which went to the front:
    # (b + cosh(a - b)**2)*sin(b)**2 became sin(b)**2*(b + cosh(a - b)**2)
    for e in ((b + cosh(b - a)**2)*sin(b)**2, x*cosh(x + a)**2 + sinh(a/2)*tan(b - a),
              (exp(3*a/2) - exp(a + b)*cos(2*a))*cosh(x + a), sinh(a + b)**2*cos(a)):
        functions: tuple[Simplifier, ...] = (trigsimp, exptrigsimp, simplify)
        for f in functions:
            r = f(e)
            assert _same_value(r, e), (f, e, r)
    trig_form, back = hyper_as_trig(sinh(a + b)**2*cos(a))
    assert back(trig_form) == sinh(a + b)**2*cos(a)


def test_ST2_valid_identities_of_one_matrix_are_kept() -> None:
    # the functions of one matrix commute: these simplifications are right and stay
    assert trigsimp(sin(a)**2 + cos(a)**2) == 1
    assert fu(sin(a + b)**2 + cos(a + b)**2) == 1
    assert trigsimp(sin(a)*cos(a)*b) == sin(2*a)*b/2
    assert trigsimp(sin(x)**2*a*b + cos(x)**2*a*b) == a*b
    for e in (sin(a)*cos(a)*b, cos(a)*cos(2*a)*cos(4*a)):
        functions: tuple[Simplifier, ...] = (trigsimp, fu)
        for f in functions:
            assert _same_value(f(e), e), (f, e)


def test_ST5_negated_noncommutative_arguments() -> None:
    # sympy/sympy#32180 ST5: SymPy raises RecursionError on sin(1 - a) and on simplify(exp(-a)*b)
    assert sin(1 - a).args[0] == 1 - a and tan(1 - a).args[0] == 1 - a and sinh(1 - a).args[0] == 1 - a
    assert _same_value(sin(3 - a), sin(-a + 3)) and _same_value(cos(Rational(1, 2) - x*a), cos(x*a - Rational(1, 2)))
    assert exptrigsimp(exp(-a)*b) == exp(-a)*b and trigsimp(exp(-a)*b) == exp(-a)*b


def test_ST10_tuples_relations_and_lambdas() -> None:
    # sympy/sympy#32180 ST10: SymPy raises AttributeError on a hyperbolic function in a Tuple or a relation;
    # here they raised TypeError (an expression was expected)
    assert trigsimp(Tuple(cosh(x)**2 - sinh(x)**2, 1)) == Tuple(Integer(1), Integer(1))
    assert trigsimp(Tuple(sin(x)**2 + cos(x)**2, 1)) == Tuple(Integer(1), Integer(1))
    assert futrig(Tuple(cosh(x)**2 - sinh(x)**2, x)) == Tuple(Integer(1), x)
    assert exptrigsimp(Eq(exp(x) + exp(-x), 1)) == Eq(2*cosh(x), 1)
    assert trigsimp(Eq(sin(x)**2 + cos(x)**2, x)) == Eq(1, x)
    # (ST8 of the same issue reaches it with a Lambda)
    assert trigsimp(Lambda(x, sin(x)**2 + cos(x)**2)) == Lambda(x, Integer(1))


def test_ST12_unconverted_arguments() -> None:
    # sympy/sympy#32180 ST12: SymPy's exptrigsimp(1) raises AttributeError and fu of a string TypeError
    assert exptrigsimp(1) == 1 and fu(1) == 1 and trigsimp(1) == 1
    assert untyped(fu)('sin(x)**2 + cos(x)**2') == 1
