"""SymPy's ``solve`` of one equation in one unknown, and of a polynomial
system, on the objects of the core.

:func:`solve_equation` returns the solutions of ``f = 0`` for ``x`` as
SymPy's ``solve(f, x)`` lists them (a finite list over the complex
numbers, the principal branches of the inverse functions), or ``None``
when no method applies. The steps of SymPy's ``_solve`` are kept:

* a product is solved factor by factor;
* an ``f`` with a ``Piecewise`` of ``x`` is solved branch by branch
  (:func:`_piecewise_roots`, SymPy's branch of ``_solve``): the roots of
  each expression where its condition holds and no earlier one does, a
  root whose region depends on the parameters as the case
  ``Piecewise((root, region), (nan, True))``; a branch which vanishes on
  an interval gives ``None`` (no list holds its roots);
* the numerator of ``f`` is a polynomial in ``x``: its roots
  (:func:`~sympy_extras.polys.polyroots.roots`, the formulas over ``EX`` of
  :func:`~sympy_extras.polys.polyroots.ex_roots`, the complex roots of
  :mod:`~sympy_extras.polys.complexrootof` for a polynomial with rational
  coefficients not solvable otherwise);
* the numerator is a polynomial in one generator ``g(x)`` (``exp(x)``,
  ``log(x)``, ``x**(1/3)``, the rational powers of a common base, an
  applied function): the roots ``t`` in the generator, then the
  equations ``g(x) = t``;
* radicals of one base removed (SymPy's ``unrad`` for one radical): the
  resultant of the polynomial in the radical with its defining
  equation; radicals of several bases (with rational coefficients and no
  parameter) by iterated resultants, each root of the eliminant kept where
  the principal branch of the powers is proved to vanish
  (:func:`_unrad_several`, original code, not SymPy's ``unrad``); the
  others (parameters, nested radicals, the radicals left by
  :func:`_unrad_several`) by the tower of
  :mod:`~sympy_extras.solvers.radical_equations`: the roots of the
  factors of degree at most two of the eliminant, each under the
  condition that the values of the radicals there are principal
  (:func:`radical_condition`), with the cases of the isolated values of
  the parameters where a factor drops its degree
  (:func:`radical_degree_values`; original code, gaps round, task SR);
* the transcendental equations (SymPy's ``_tsolve``): the inversion of
  the outer functions (:func:`invert`, SymPy's ``_invert``), a factored
  or log-combined left side, and the Lambert W forms of
  :mod:`sympy_extras.solvers.bivariate`.

Every candidate is checked as SymPy's ``checksol`` does: it is dropped
when it makes a denominator zero, or when the residual is provably not
zero (by the assumptions with the symbols positive, as ``checksol`` with
``posify``, and by reliable numerical values when it is a number); a
candidate which cannot be decided is kept.

A root with parameters which holds for some values of the parameters
only is returned as the case ``Piecewise((root, condition), (nan,
True))``. Inverting a logarithm, an inverse trigonometric or hyperbolic
function, Lambert's function, an absolute value or a power with an
exponent which is no integer is no equivalence: ``exp(a)`` solves
``log(x) = a`` where ``-pi < im(a) <= pi``, ``tan(a)`` solves ``atan(x) =
a`` in the range of the arctangent, ``a**2`` solves ``sqrt(x) = a``
where ``sqrt(a**2) = a`` (``a`` is zero or ``-pi/2 < arg(a) <= pi/2``;
``a >= 0`` for a real ``a``). SymPy's ``solve`` gives these roots without
their conditions. For an equation with one of these functions of the
unknown:

* the condition is derived exactly from the residual, where it has the
  form of an inverse function applied to its function (``log(exp(u))``,
  ``asin(sin(u))``, ``sqrt(u**2)``, ``Abs(u)``): the principal range of
  the inverse function, in a natural form (``a >= 0``) or, where none is
  written here, as the statement itself (``Eq((a**(1/b))**b, a)``); it
  is dropped when the assumptions prove it (``exp(r)`` for a real
  ``r``);
* the condition derived is sufficient. It is the condition of the case
  as it is where it is **proved** to be necessary too: the residual
  vanishes only where the inverse function has the value replaced (it
  is an injective function of it: ``log(exp(a)) - a``,
  ``asin(log(exp(sin(a)))) - a``), or the values replaced are all the
  values (``sqrt(a**2)`` is ``a`` or ``-a``) and what each leaves is
  decided. Where this is not proved (``log(x)**2 = a``: the square
  undoes a sign, and ``exp(-sqrt(a))`` is a root at ``a = -pi**2``, off
  the range), the statement ``Eq(residual, 0)`` stands beside it as an
  alternative, ``condition | Eq(residual, 0)``;
* a root whose residual is not proved to be zero and for which no
  condition is derived has the condition ``Eq(residual, 0)``.

**Nothing is decided at sample values of the parameters**, and nothing
here depends on ``settings.numerical_checks``. (The module used to try
each such root at twenty values: a condition which they agreed with was
taken for the exact one, and a root which none refuted came without a
condition.)

A candidate which ``checksol`` refutes with the symbols made positive
(SymPy's ``posify``) may be a root for other values: ``a**2`` solves
``sqrt(x) + a = 0`` at ``a = -1``, and SymPy's ``solve`` gives no root.
Such a candidate is returned as a case too, with its condition derived
as above (``a`` is zero or ``-pi/2 < arg(-a) <= pi/2``; ``r <= 0`` for a
real ``r``), unless its residual is proved not to vanish.

The equations without these functions of the unknown (polynomials and
rational functions of ``x``, of ``exp(x)``, of a trigonometric or
hyperbolic function) are not looked at: their roots hold wherever they
are defined. A root which is not defined at isolated values of the
parameters (``log(b)/log(a)`` at ``a = 1``) gets no case here.

:func:`solve_system` solves a system of equations for some unknowns by
substitution (the method of SymPy's ``nonlinsolve`` for the systems which
are not linear): an equation polynomial in an unknown is solved for it,
the values are substituted into the others, and the branches where the
leading coefficient vanishes are followed too; the unknowns left free
stand for themselves, as in SymPy's ``solve(..., dict=True)``.

The module imports no SymPy. It is a port of parts of SymPy's
``sympy/solvers/solvers.py``.

Examples
========

>>> from sympy_extras.core import symbols, sqrt
>>> from sympy_extras.functions import exp, log
>>> from sympy_extras.solvers.solvers import solve_equation, solve_system
>>> x, y, a = symbols('x y a')
>>> solve_equation(x**2 - a, x)
[-sqrt(a), sqrt(a)]
>>> solve_equation(log(y) - a*x - 1, y, cases=False)
[exp(a*x + 1)]
>>> solve_equation(sqrt(x) + 1, x)
[]
>>> solve_equation(x*exp(x) - 1, x)
[LambertW(1)]
>>> solve_system([x + y - 2, x - y], [x, y])
[{x: 1, y: 1}]
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/solvers.py (_solve, _tsolve, _invert,
# checksol, _vsolve) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing, one equation in one unknown; None instead of
# NotImplementedError; unrad for radicals of one base only (several bases
# by original code); the checks by the native assumptions and reliable
# numerical values.
# ---------------------------------------------------------------------
from __future__ import annotations

import math
from typing import Callable, Final, Optional, Sequence

import mpmath

from sympy_extras._numeric import vanishes
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Application, expand
from sympy_extras.core.assumptions import Truth
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, false, or_, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Float, Integer, Rational, number_from_fraction
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.relational import Ne, eq, ne
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, LambertW, Log, exp, log
from sympy_extras.polys.polytools import Poly
from sympy_extras.settings import settings

from .radical_equations import Elimination, eliminate, radical_tower, radical_values

__all__ = ['solve_equation', 'solve_system', 'invert', 'checksol', 'zero_truth', 'real_condition', 'radical_real_condition',
           'root_equation', 'contained_family', 'poles_as_zeros', 'radical_condition', 'radical_degree_values']

#: the depth of the recursive calls (equations for the generators, the
#: inverse functions, the Lambert forms) after which a solve gives up
_MAX_DEPTH = 12

_ZERO = Integer(0)
_ONE = Integer(1)


def _expr(b: Basic) -> Expr:
    return as_expr(b)


def _subs(e: Expr, old: Expr, new: Expr) -> Expr:
    return _expr(e.subs(old, new))


# ---------------------------------------------------------------------------
# the checks

def _numeric_truth(value: Expr) -> Optional[bool]:
    """Whether a number is zero by a reliable
    evaluation: ``True`` (zero to the precision), ``False`` (clearly not
    zero), ``None`` (not told, or no numerical checks)."""
    if not settings.numerical_checks:
        return None
    from sympy_extras._numeric import reliable_value
    digits = settings.precision
    found = attempt(lambda: reliable_value(value, digits), settings.timeout, native=True)
    if found is None or not found.is_number:
        return None
    try:
        size = abs(complex(found))
    except (TypeError, ValueError, OverflowError):
        return None
    if size > 10.0**(-(digits*2//3)):
        return False
    return True


# PORTED FROM SYMPY: sympy/solvers/solvers.py:checksol
def checksol(f: Expr, x: Symbol, v: Expr, positive: bool = True) -> Optional[bool]:
    """Whether ``x = v`` solves ``f = 0``: ``True`` when the residual is
    zero, ``False`` when it is provably not (by the assumptions with the
    symbols made positive, or by a reliable value for a number),
    ``None`` when this is not decided. Without ``positive`` the symbols
    keep their assumptions: ``False`` then holds for every value of the
    parameters."""
    try:
        value = _subs(f, x, v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if x in value.free_symbols:
        return None
    return zero_truth(value, positive)


def zero_truth(value: Expr, positive: bool = True) -> Optional[bool]:
    """Whether an expression is zero: ``True`` when it is, structurally
    or after ``cancel``, ``False`` when it is provably not (see
    :func:`checksol`), ``None`` when this is not decided."""
    from sympy_extras.polys.polytools import cancel
    from sympy_extras.simplify.simplify import posify
    if value == _ZERO:
        return True
    if value.is_infinite is True:
        return False
    if value.is_number:
        if value.is_zero is not None:
            return value.is_zero is True
        return _numeric_truth(value)
    try:
        cancelled = attempt(lambda: cancel(value), settings.timeout, native=True)
    except (TypeError, ValueError, ZeroDivisionError):
        cancelled = None
    if cancelled is not None and cancelled == _ZERO:
        return True
    if not positive:
        return False if value.is_zero is False else None
    # as checksol with posify: a residual which is not zero for positive
    # values of the symbols refutes the candidate
    made_positive, _ = posify(value)
    if made_positive.is_zero is False:
        return False
    return None


def _zeroes_denominator(denominator: Expr, x: Symbol, v: Expr) -> bool:
    """Whether ``v`` makes the denominator zero (proved)."""
    if not denominator.has(x):
        return False
    return checksol(denominator, x, v) is True


def _pole_value(e: Basic) -> bool:
    """Whether ``e`` is ``nan`` or an infinity."""
    from sympy_extras.core.numbers import ComplexInfinity, Infinity, NaN, NegativeInfinity
    return isinstance(e, (ComplexInfinity, Infinity, NegativeInfinity, NaN))


def _pole_at(e: Expr, x: Symbol, v: Expr) -> bool:
    """Whether ``e`` at ``x = v`` evaluates exactly to an infinity or to
    ``nan`` (``cot(x)`` at ``0``)."""
    try:
        value = e._xreplace_evaluated({x: v})
    except (ArithmeticError, TypeError, ValueError):
        return False
    return _pole_value(value)


# ---------------------------------------------------------------------------
# polynomials

def _coefficients(e: Expr, v: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of ``e`` as a polynomial in ``v`` (by degree),
    ``None`` when it is not one."""
    ex = expand(e)
    gathered: dict[int, list[Expr]] = {}
    for t in (ex.args if isinstance(ex, Add) else (ex,)):
        term = _expr(t)
        c, k = term.as_coeff_exponent(v)
        if c.has(v) or not isinstance(k, Integer) or k.p < 0:
            return None
        gathered.setdefault(int(k.p), []).append(c)
    result: dict[int, Expr] = {}
    for degree, cs in gathered.items():
        coefficient = add(*cs)
        # (a coefficient which is zero without being written 0 is none: sin(1)**2 + cos(1)**2 - 1 was the
        # leading coefficient of a linear equation, whose root was zoo, sympy/sympy#32176 SL5)
        if coefficient != _ZERO and (coefficient.has(v) or vanishes(coefficient) is not True):
            result[degree] = coefficient
    return result


def _polynomial_roots(e: Expr, x: Symbol, degree: int) -> Optional[list[Expr]]:
    """All the roots of a polynomial in ``x`` (without multiplicities), or
    ``None`` when they are not all found."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polyroots import ex_roots, generic_roots
    try:
        # (SymPy's roots, but for a cubic whose depressed coefficient is zero without being written 0, which
        # Cardano's formula made nan everywhere: (x - a - 1)**3 = 2)
        found = generic_roots(e, x)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        found = None
    if isinstance(found, dict):
        if sum(found.values()) == degree:
            return [r for r in found if isinstance(r, Expr)]
        if all(c.is_rational is True for c in e.free_symbols) and not (e.free_symbols - {x}):
            from sympy_extras.polys.complexrootof import all_roots
            listed = attempt(lambda: all_roots(e, x), settings.timeout, native=True)
            if listed is not None and len(listed) == degree:
                distinct: list[Expr] = []
                for r in listed:
                    if r not in distinct:
                        distinct.append(r)
                return distinct
        return None
    try:
        listed_ex = ex_roots(expand(e), x)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        decomposed = _roots_in_power(e, x)
        if decomposed is None:
            return None
        listed_ex = decomposed
    if len(listed_ex) != degree:
        return None
    result: list[Expr] = []
    for r in listed_ex:
        if r not in result:
            result.append(r)
    return result


def _roots_in_power(e: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The roots, with repetitions, of a polynomial in ``x**g`` (``g``
    the gcd of the exponents, at least two): the roots ``s`` of the
    polynomial in ``y = x**g``, then the ``g``-th roots of each."""
    coefficients = _coefficients(e, x)
    if coefficients is None:
        return None
    g = 0
    for k in coefficients:
        g = math.gcd(g, k)
    if g < 2:
        return None
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polyroots import ex_roots, roots
    y = Dummy('y')
    reduced = add(*[c*pow(y, Integer(k//g)) for k, c in coefficients.items()])
    try:
        inner = ex_roots(expand(reduced), y)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    w = Dummy('w')
    unity = roots(pow(w, Integer(g)) - 1, w, multiple=True)
    if not isinstance(unity, list) or len(unity) != g:
        return None
    result: list[Expr] = []
    for value in inner:
        principal = pow(value, Rational(1, g))
        result.extend(principal*u for u in unity)
    return result


# ---------------------------------------------------------------------------
# the inversion of the outer functions

# PORTED FROM SYMPY: sympy/solvers/solvers.py:_invert
def invert(f: Expr, x: Symbol, rhs: Expr = _ZERO) -> tuple[Expr, Expr]:
    """``(r, g)`` with ``f = rhs`` equivalent (on the principal branches)
    to ``g = r``, the terms and factors free of ``x`` and the outer
    invertible functions moved to the right (SymPy's ``_invert``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.solvers.solvers import invert
    >>> x, y = symbols('x y')
    >>> invert(2*exp(x + 1) - y, x)
    (log(y/2) - 1, x)
    >>> invert(log(x)*x - 1, x)
    (1, x*log(x))
    """
    lhs, r = f, rhs
    for _ in range(100):
        if lhs == x or not lhs.has(x):
            break
        if isinstance(lhs, Add):
            independent, dependent = lhs.as_independent(x, as_Add=True)
            if independent != _ZERO:
                lhs, r = dependent, r - independent
                continue
            break
        if isinstance(lhs, Mul):
            independent, dependent = lhs.as_independent(x, as_Add=False)
            if independent != _ONE:
                lhs, r = dependent, r/independent
                continue
            break
        if isinstance(lhs, Pow):
            base, e = lhs.base, lhs.exp
            if isinstance(base, Expr) and isinstance(e, Expr):
                if not e.has(x):
                    if isinstance(e, Integer) and r != _ZERO:
                        break   # several roots: the polynomial solver takes them
                    lhs, r = base, pow(r, _ONE/e)
                    continue
                if not base.has(x):
                    lhs, r = e, log(r)/log(base)
                    continue
            break
        if isinstance(lhs, Exp):
            lhs, r = _expr(lhs.args[0]), log(r)
            continue
        if isinstance(lhs, Log):
            lhs, r = _expr(lhs.args[0]), exp(r)
            continue
        if isinstance(lhs, LambertW) and len(lhs.args) == 1:
            lhs, r = _expr(lhs.args[0]), r*exp(r)
            continue
        inverse = _inverse(lhs)
        if inverse is not None and len(lhs.args) == 1:
            lhs, r = _expr(lhs.args[0]), inverse(r)
            continue
        break
    return r, lhs


def _inverse(f: Expr) -> Optional[Callable[[Expr], Expr]]:
    """The inverse function of a trigonometric or hyperbolic function or
    of an inverse one (SymPy's ``inverse()``: the principal branch); the
    sine and the cosine have two inverses (:func:`_multi_inverses`)."""
    from sympy_extras.functions.elementary import hyperbolic as h
    from sympy_extras.functions.elementary import trigonometric as t
    table: list[tuple[type[Expr], Callable[[Expr], Expr]]] = [
        (t.Tan, t.atan), (t.Cot, t.acot), (t.Sec, t.asec), (t.Csc, t.acsc),
        (t.Asin, t.sin), (t.Acos, t.cos), (t.Atan, t.tan), (t.Acot, t.cot), (t.Asec, t.sec), (t.Acsc, t.csc),
        (h.Sinh, h.asinh), (h.Cosh, h.acosh), (h.Tanh, h.atanh), (h.Coth, h.acoth), (h.Sech, h.asech),
        (h.Csch, h.acsch), (h.Asinh, h.sinh), (h.Acosh, h.cosh), (h.Atanh, h.tanh), (h.Acoth, h.coth),
        (h.Asech, h.sech), (h.Acsch, h.csch)]
    for cls, function in table:
        if isinstance(f, cls):
            return function
    return None


def _pole_functions() -> list[tuple[type[Expr], Callable[[Expr], Expr], Callable[[Expr], Expr]]]:
    """The trigonometric and hyperbolic functions with poles, each with its
    reciprocal and its quotient of sines and cosines (or of their
    hyperbolic counterparts)."""
    from sympy_extras.functions.elementary import hyperbolic as h
    from sympy_extras.functions.elementary import trigonometric as t
    return [
        (t.Tan, t.cot, lambda u: t.sin(u)/t.cos(u)), (t.Cot, t.tan, lambda u: t.cos(u)/t.sin(u)),
        (t.Sec, t.cos, lambda u: 1/t.cos(u)), (t.Csc, t.sin, lambda u: 1/t.sin(u)),
        (h.Tanh, h.coth, lambda u: h.sinh(u)/h.cosh(u)), (h.Coth, h.tanh, lambda u: h.cosh(u)/h.sinh(u)),
        (h.Sech, h.cosh, lambda u: 1/h.cosh(u)), (h.Csch, h.sinh, lambda u: 1/h.sinh(u))]


def poles_as_zeros(f: Expr, unknowns: Sequence[Symbol]) -> Expr:
    """``f`` with the functions of the ``unknowns`` which have poles written so that the zeros
    of ``f`` at those poles are zeros of a numerator: ``1/tan(u)**k`` is
    ``cot(u)**k`` (and ``1/sec(u)`` is ``cos(u)``, ...), and such a function
    inside another denominator is its quotient of sines and cosines
    (``1/(tan(u) + 1)`` is ``cos(u)/(sin(u) + cos(u))``). An identity of the
    extended functions (``1/tan(pi/2) = 0 = cot(pi/2)``); the zeros were lost,
    the numerator of ``1/tan(c)`` being ``1`` (found by the initial value
    problems: ``1/tan(c) = 0`` had no solution).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import tan
    >>> from sympy_extras.solvers.solvers import poles_as_zeros
    >>> x, y = symbols('x y')
    >>> poles_as_zeros(x/tan(x*y), [x, y])
    x*cot(x*y)
    """
    table = _pole_functions()
    if not unknowns:
        return f
    rule: dict[Basic, Basic] = {}
    for p in f.atoms(Pow):
        if not isinstance(p, Pow) or not isinstance(p.base, Expr) or not isinstance(p.exp, Integer) \
                or p.exp.is_negative is not True or not p.base.has(*unknowns):
            continue
        base = p.base
        replaced: Optional[Expr] = None
        for cls, reciprocal, _ in table:
            if isinstance(base, cls):
                replaced = pow(reciprocal(as_expr(base.args[0])), -p.exp)
                break
        if replaced is None:
            inner: dict[Basic, Basic] = {}
            for g in base.atoms(*[cls for cls, _, _ in table]):
                for cls, _, quotient in table:
                    if isinstance(g, cls) and g.has(*unknowns):
                        inner[g] = quotient(as_expr(g.args[0]))
            if not inner:
                continue
            replaced = pow(as_expr(base._xreplace_evaluated(inner)), p.exp)
        rule[p] = replaced
    if not rule:
        return f
    return as_expr(f._xreplace_evaluated(rule))


# ---------------------------------------------------------------------------
# generators

def _as_base_q(g: Expr) -> tuple[Expr, int]:
    """``(b**e, q)`` for ``g = b**(p*e/q)`` with ``p/q`` the leading
    rational of the exponent (SymPy's ``_as_base_q``): ``exp(-2*x/3)``
    gives ``(exp(x), 3)``."""
    if isinstance(g, Exp):
        argument = _expr(g.args[0])
        c, rest = argument.as_coeff_Mul()
        if isinstance(c, Rational) and c != _ONE:
            return exp(rest), int(c.q)
        return g, 1
    if isinstance(g, Pow):
        base, e = g.base, g.exp
        if isinstance(base, Expr) and isinstance(e, Expr):
            if isinstance(e, Rational):
                return base, int(e.q)
            c, rest = e.as_coeff_Mul()
            if isinstance(c, Rational) and c != _ONE:
                return pow(base, rest), int(c.q)
    return g, 1


def _generators(e: Expr, x: Symbol) -> list[Expr]:
    """The generators of ``e`` as a polynomial which contain ``x``: ``x``
    itself, powers with a non-integer exponent or an exponent in ``x``,
    and applications of functions."""
    found: list[Expr] = []

    def visit(a: Basic) -> None:
        if not a.has(x):
            return
        if a == x:
            if x not in found:
                found.append(x)
            return
        if isinstance(a, (Add, Mul)):
            for b in a.args:
                visit(b)
            return
        if isinstance(a, Pow):
            base, k = a.base, a.exp
            if isinstance(k, Integer):
                visit(base)
                return
        if isinstance(a, Expr) and a not in found:
            found.append(a)

    visit(e)
    return found


def _exponent_in(g: Expr, base: Expr, q: int) -> Optional[int]:
    """``k`` with ``g = t**k`` for ``t = base**(1/q)`` (``base`` an
    exponential ``exp(u)`` or a power ``b**e``)."""
    if isinstance(base, Exp) and isinstance(g, Exp):
        ratio = _expr(g.args[0])/_expr(base.args[0])
        from sympy_extras.polys.polytools import cancel
        r = cancel(ratio)
        k_ = r*q
        return int(k_.p) if isinstance(r, Rational) and isinstance(k_, Integer) else None
    b, e = g.as_base_exp()
    bb, be = base.as_base_exp()
    if b != bb:
        return None
    from sympy_extras.polys.polytools import cancel
    r = cancel(e/be)
    if isinstance(r, Rational):
        k = r*q
        if isinstance(k, Integer):
            return int(k.p)
    return None


def _by_generator(numerator: Expr, x: Symbol, depth: int, keep: bool = False) -> Optional[list[Expr]]:
    """The solutions when the numerator is a polynomial (or a rational
    function) in one generator ``t = g(x)``: the roots in ``t``, then the
    equations ``g(x) = t``."""
    gens = _generators(numerator, x)
    if not gens or gens == [x]:
        return None
    pairs = [_as_base_q(g) for g in gens]
    bases: list[Expr] = []
    for b, _ in pairs:
        if b not in bases:
            bases.append(b)
    if len(gens) == 1 and not isinstance(gens[0], (Application, Pow, Symbol)):
        # a node which is not a function, such as an integral with the
        # unknown in its limits (a SymPy object wrapped by the interop), is
        # not inverted: SymPy's solve gives no solution ([] for
        # Integral(g(y), (y, f)) - c)
        return []
    t = Dummy('t')
    if len(bases) == 1 and bases[0] != x:
        base = bases[0]
        q = 1
        for _, qi in pairs:
            q = math.lcm(q, qi)
        rule: dict[Basic, Basic] = {}
        for g in gens:
            k = _exponent_in(g, base, q)
            if k is None:
                return None
            rule[g] = pow(t, Integer(k))
        replaced = _expr(numerator.xreplace(rule))
        if replaced.has(x):
            return None
        generator = base if q == 1 else (exp(_expr(base.args[0])/q) if isinstance(base, Exp)
                                         else pow(base, Rational(1, q)))
    else:
        # the shallowest function whose replacement leaves no x
        functions = [g for g in gens if isinstance(g, Application)]
        functions.sort(key=lambda g: (g.count(Application), default_sort_key(g)))
        if not functions:
            return None
        generator = functions[0]
        replaced = _subs(numerator, generator, t)
        if replaced.has(x):
            return None
    values = _solve(replaced, t, depth + 1, keep)
    if values is None:
        return None
    result: list[Expr] = []
    for value in values:
        found = _solve(generator - value, x, depth + 1, keep)
        if found is None:
            return None
        result.extend(found)
    return result


# ---------------------------------------------------------------------------
# radicals

# PORTED FROM SYMPY: sympy/solvers/solvers.py:unrad (one radical base)
def _unrad(numerator: Expr, x: Symbol, depth: int, keep: bool = False) -> Optional[list[Expr]]:
    """The candidates when ``x`` occurs in polynomials and in rational
    powers of one base ``b = n/d`` rational in ``x``: the numerator is a
    polynomial ``P(r)`` in ``r = b**(1/q)`` with coefficients polynomial in
    ``x``, and the resultant of ``P(t)`` and ``d*t**q - n`` in ``t`` is a polynomial in
    ``x`` whose roots contain the solutions (to be checked)."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import resultant
    gens = [g for g in _generators(numerator, x) if g != x]
    if not gens:
        return None
    bases: list[Expr] = []
    q = 1
    for g in gens:
        if not isinstance(g, Pow) or not isinstance(g.exp, Rational) or isinstance(g.exp, Integer):
            return None
        b = g.base
        if not isinstance(b, Expr):
            return None
        if b.is_rational_function(x) is not True:
            # a radical of a radical (sqrt(x + sqrt(x)) = 2), by the tower of the radicals (gaps round, task SR)
            return _unrad_tower(numerator, x, depth, keep)
        if b not in bases:
            bases.append(b)
        q = math.lcm(q, int(g.exp.q))
    if len(bases) != 1:
        several = _unrad_several(numerator, x, gens)
        # (with parameters, or a root which the branches did not decide: by the tower of the radicals, the
        # candidates under the conditions of radical_condition; sqrt(x) + sqrt(x + a) = 1 was left unsolved)
        return several if several is not None else _unrad_tower(numerator, x, depth, keep)
    base = bases[0]
    t = Dummy('t')
    rule: dict[Basic, Basic] = {}
    for g in gens:
        assert isinstance(g, Pow) and isinstance(g.exp, Rational)
        k = g.exp*q
        if not isinstance(k, Integer):
            return None
        rule[g] = pow(t, k)
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    # the powers of t in denominators cleared (t is not zero where b is not)
    polynomial = fraction(together(_expr(numerator.xreplace(rule))))[0]
    base_numerator, base_denominator = fraction(together(base))
    if polynomial.is_polynomial(t, x) is not True:
        return None
    defining = base_denominator*pow(t, Integer(q)) - base_numerator
    eliminated: Optional[Expr] = None
    if q == 2:
        eliminated = _square_eliminated(polynomial, t, base_numerator, base_denominator)
    if eliminated is None:
        try:
            eliminated = attempt(lambda: resultant(expand(polynomial), expand(defining), t), settings.timeout,
                                 native=True)
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
    if eliminated is None:
        return None
    if not eliminated.has(x):
        # a nonzero constant: no solution (x - sqrt(x**2 - 1) = 0); one
        # which vanishes for some values of the parameters leaves the
        # equation unsolved (the bug: sqrt(x**2 + a) - x = 0 had no
        # solution, and at a = 0 every x >= 0 is one)
        return [] if eliminated.is_zero is False else None
    candidates = _solve(eliminated, x, depth + 1, keep)
    if candidates is None or eliminated.free_symbols != {x}:
        return candidates
    return _checked_by_roots(numerator, x, candidates, eliminated)


def _checked_by_roots(numerator: Expr, x: Symbol, candidates: list[Expr], eliminated: Expr) -> list[Expr]:
    """The candidates (roots in radicals of a polynomial with rational
    coefficients) which do not provably fail, each checked at the exact
    complex root it stands for: Cardano's radicals of three real roots
    have imaginary parts which are exactly zero, and their values tell
    nothing (sympy-extras#65), those of the isolated roots do."""
    from sympy_extras.polys.complexrootof import all_roots
    proxies = attempt(lambda: all_roots(eliminated, x, radicals=False), settings.timeout, native=True)
    if proxies is None:
        return candidates
    values: list[Optional[complex]] = []
    for p in proxies:
        try:
            values.append(complex(p.evalf(30)))
        except (TypeError, ValueError):
            values.append(None)
    kept: list[Expr] = []
    for c in candidates:
        if checksol(numerator, x, c) is not None or not c.is_number:
            kept.append(c)
            continue
        try:
            value = complex(c.evalf(30))
        except (TypeError, ValueError):
            kept.append(c)
            continue
        near = [p for p, w in zip(proxies, values) if w is not None and abs(w - value) < 1e-12*max(1.0, abs(value))]
        if len(near) == 1 and checksol(numerator, x, near[0]) is False:
            continue
        kept.append(c)
    return kept


def _square_eliminated(polynomial: Expr, t: Symbol, n: Expr, d: Expr) -> Optional[Expr]:
    """The resultant of ``P(t)`` and ``d*t**2 - n`` in ``t`` for any
    coefficients (the domains of the native resultant take no ``EX``):
    ``P = A + B*t`` modulo ``t**2 = n/d`` and ``d**k*(A**2 - B**2*n/d)``."""
    coefficients = _coefficients(polynomial, t)
    if coefficients is None:
        return None
    even: list[Expr] = []
    odd: list[Expr] = []
    top = max(coefficients) if coefficients else 0
    k = top//2
    for degree, c in coefficients.items():
        # t**degree = (n/d)**(degree//2) * t**(degree % 2), times d**k
        term = c*pow(n, Integer(degree//2))*pow(d, Integer(k - degree//2))
        (odd if degree % 2 else even).append(term)
    A, B = add(*even), add(*odd)
    return expand(d*A**2 - n*B**2)


# ---------------------------------------------------------------------------
# radicals of several bases

#: the most radical bases which :func:`_unrad_several` eliminates, and the
#: largest number of the branches of their powers (the product of the
#: indices)
_MAX_RADICAL_BASES = 4
_MAX_BRANCHES = 64

#: the working precision (bits) of the branch verdicts of
#: :func:`_unrad_several`; each is computed again at twice this precision
_BRANCH_PRECISION = 256


class _Radicals:
    """The numerator ``N`` of an equation in ``x`` written with one
    variable ``t_i = b_i**(1/q_i)`` per base ``b_i = n_i/d_i`` (a rational
    function of ``x`` with rational coefficients) of its rational powers:
    ``N = F(x, t)/(D(x)*t**a)``, ``F`` (:attr:`polynomial`) and ``D``
    (:attr:`cleared`) polynomials with rational coefficients, ``a``
    (:attr:`pole_powers`) the powers of the ``t_i`` which were cleared."""

    def __init__(self, x: Symbol, variables: Sequence[Dummy], indices: Sequence[int],
                 bases: Sequence[tuple[Poly, Poly]], polynomial: Poly, cleared: Poly,
                 pole_powers: Sequence[int]) -> None:
        self.x: Final[Symbol] = x
        self.variables: Final[tuple[Dummy, ...]] = tuple(variables)
        self.indices: Final[tuple[int, ...]] = tuple(indices)
        self.bases: Final[tuple[tuple[Poly, Poly], ...]] = tuple(bases)
        self.polynomial: Final[Poly] = polynomial
        self.cleared: Final[Poly] = cleared
        self.pole_powers: Final[tuple[int, ...]] = tuple(pole_powers)


def _radicals_of(numerator: Expr, x: Symbol, gens: Sequence[Expr]) -> Optional[_Radicals]:
    """The numerator written with one variable per base of its rational
    powers (:class:`_Radicals`), ``None`` when it has parameters, other
    coefficients than rational numbers, other generators, fewer than two
    bases or too many branches."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    if numerator.free_symbols != {x}:
        return None
    bases: list[Expr] = []
    indices: list[int] = []
    for g in gens:
        if not isinstance(g, Pow) or not isinstance(g.exp, Rational) or isinstance(g.exp, Integer) \
                or not isinstance(g.base, Expr):
            return None
        if g.base in bases:
            i = bases.index(g.base)
            indices[i] = math.lcm(indices[i], int(g.exp.q))
        else:
            bases.append(g.base)
            indices.append(int(g.exp.q))
    if not 2 <= len(bases) <= _MAX_RADICAL_BASES or math.prod(indices) > _MAX_BRANCHES:
        return None
    variables = [Dummy('t%d' % i) for i in range(len(bases))]
    rule: dict[Basic, Basic] = {}
    for g in gens:
        if not isinstance(g, Pow) or not isinstance(g.exp, Rational):
            return None
        i = bases.index(_expr(g.base))
        k = g.exp*indices[i]
        if not isinstance(k, Integer):
            return None
        rule[g] = pow(variables[i], k)
    top, bottom = fraction(together(_expr(numerator.xreplace(rule))))
    generators: list[Expr] = [x, *variables]
    try:
        polynomial = Poly(expand(top), *generators)
        cleared = Poly(expand(bottom), *generators)
        base_polys: list[tuple[Poly, Poly]] = []
        for b in bases:
            n, d = fraction(together(b))
            base_polys.append((Poly(expand(n), x), Poly(expand(d), x)))
    except (BasePolynomialError, ValueError, TypeError):
        return None
    if any(p.domain not in ('ZZ', 'QQ') for p in [polynomial, cleared] + [p for pair in base_polys for p in pair]):
        return None
    if any(n.degree() < 1 for n, _ in base_polys):
        return None
    # D(x)*t**a: one monomial in the t_i
    powers = {m[1:] for m, _ in cleared.terms()}
    if len(powers) != 1:
        return None
    pole_powers = powers.pop()
    cleared_x = Poly(add(*[c*pow(x, Integer(m[0])) for m, c in cleared.terms()]), x)
    return _Radicals(x, variables, indices, base_polys, polynomial, cleared_x, pole_powers)


def _unrad_several(numerator: Expr, x: Symbol, gens: Sequence[Expr]) -> Optional[list[Expr]]:
    """The solutions of ``numerator = 0`` when ``x`` occurs in polynomials
    and in rational powers of several bases ``b_i = n_i/d_i``, rational
    functions of ``x`` with rational coefficients (``sqrt(2*x + 3) -
    sqrt(x + 1) - 1``), the powers taking their principal values; ``None``
    when they are not all found and decided.

    With ``t_i = b_i**(1/q_i)`` the numerator is ``F(x, t)/(D(x)*t**a)``
    with ``F`` a polynomial (:func:`_radicals_of`). The iterated resultant
    ``R(x)`` of ``F`` and the polynomials ``d_i*t_i**q_i - n_i`` in the
    ``t_i`` is, up to powers of the ``d_i``, the product of ``F(x, t)`` over
    all the branches ``t`` of the powers (the resultant as a norm,
    Poisson's formula, the defining polynomials keeping their degree
    ``q_i`` where ``d_i`` is not zero): a solution is a root of ``R``, and a
    root ``x0`` of ``R`` is one exactly when the principal branch is one at
    which ``F`` vanishes. For each irreducible factor of ``R`` and each of
    its roots, ``F`` is evaluated at every branch
    (:func:`_principal_branch_vanishes`): the root is no solution when the
    value at the principal branch is clearly not zero, and it is one when
    the values at all the other branches are clearly not zero (``R(x0) =
    0`` leaves the principal branch alone to vanish). A root not decided so
    leaves the equation unsolved (``None``), and so do ``R = 0``,
    parameters, coefficients which are not rational numbers and more than
    :data:`_MAX_RADICAL_BASES` bases. The numerical checks are needed
    (``settings.numerical_checks``).

    The roots of the quadratic and binomial factors are written in
    radicals, the others as ``CRootOf`` (:func:`_exact_roots`). A factor which divides the
    denominator of a base or of the numerator (a pole) gives no solution;
    at the roots of a factor which divides the numerator of a base, the
    power of that base is zero on every branch.

    References
    ==========

    .. [1] H. Cohen, A Course in Computational Algebraic Number Theory,
       Springer, 1993, section 3.3.2 (the resultant as a product over the
       roots).
    """
    from functools import partial
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly, factor_list, resultant
    if not settings.numerical_checks:
        return None
    radicals = _radicals_of(numerator, x, gens)
    if radicals is None:
        return None
    eliminated = radicals.polynomial.as_expr()
    for t, (n, d), q in zip(radicals.variables, radicals.bases, radicals.indices):
        defining = expand(d.as_expr()*pow(t, Integer(q)) - n.as_expr())
        try:
            found = attempt(partial(resultant, eliminated, defining, t), settings.timeout, native=True)
        except (BasePolynomialError, ValueError, TypeError):
            return None
        if found is None:
            return None
        eliminated = expand(found)
    if eliminated == _ZERO or eliminated.free_symbols - {x}:
        # (a branch vanishes everywhere: no finite set of candidates)
        return None
    if not eliminated.has(x):
        return []
    try:
        _, factors = factor_list(eliminated, x)
    except (BasePolynomialError, ValueError, TypeError):
        return None
    solutions: list[Expr] = []
    for factor_, _ in factors:
        q_ = Poly(factor_, x)
        if q_.degree() < 1:
            continue
        if radicals.cleared.rem(q_).is_zero or any(d.rem(q_).is_zero for _, d in radicals.bases):
            continue   # poles
        zero = [n.rem(q_).is_zero for n, _ in radicals.bases]
        if any(z and a > 0 for z, a in zip(zero, radicals.pole_powers)):
            continue   # a power of a base which vanishes there in a denominator
        roots = _exact_roots(factor_, x)
        if roots is None:
            return None
        for proxy, root in roots:
            verdict = _principal_branch_vanishes(radicals, zero, proxy)
            if verdict is None:
                return None
            if verdict:
                solutions.append(root)
    return solutions


# ---------------------------------------------------------------------------
# towers of radicals (gaps round, task SR)

#: the eliminations of the towers of radicals of the last equations (the
#: candidates and then the condition of each take the same one)
_ELIMINATIONS: dict[tuple[Expr, Symbol], Optional[Elimination]] = {}

#: the highest degree in the unknown of a factor of an eliminant with
#: parameters whose roots :func:`_unrad_tower` gives (in radicals)
_MAX_PARAMETRIC_DEGREE = 2


def _elimination_of(f: Expr, x: Symbol) -> Optional[Elimination]:
    """The elimination of the tower of the radicals of ``f`` in ``x``
    (:func:`~sympy_extras.solvers.radical_equations.eliminate`), kept for
    the next calls on the same equation."""
    key = (f, x)
    if key in _ELIMINATIONS:
        return _ELIMINATIONS[key]
    tower = radical_tower(f, x)
    found = None if tower is None else eliminate(tower)
    if len(_ELIMINATIONS) >= 64:
        _ELIMINATIONS.clear()
    _ELIMINATIONS[key] = found
    return found


def _unrad_tower(numerator: Expr, x: Symbol, depth: int, keep: bool = False) -> Optional[list[Expr]]:
    """The candidates of an equation whose unknown occurs in radicals of
    rational functions of ``x``, of the parameters and of other radicals
    (several bases, nested radicals): the roots of the eliminant of the
    tower of the radicals (:mod:`~sympy_extras.solvers.radical_equations`).

    With parameters, the roots of the factors of the eliminant, each of
    degree at most :data:`_MAX_PARAMETRIC_DEGREE` in ``x`` (``None``
    otherwise), are the candidates, and :func:`radical_condition` gives
    the exact condition under which each solves the equation
    (:func:`solve_equation` makes it its case). Without parameters, each
    root is kept or dropped by its residual (:func:`checksol`, reliable
    values), and a root which this does not decide leaves the equation
    unsolved (``None``)."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import factor_list
    elimination = _elimination_of(numerator, x)
    if elimination is None:
        return None
    eliminant = elimination.eliminant
    if not eliminant.has(x):
        # (a constant: no solution where it is not zero; one which vanishes for some values of the parameters
        # leaves every x to them, which no list holds)
        return [] if not eliminant.free_symbols and eliminant.is_zero is False else None
    try:
        _, factors = factor_list(eliminant, x)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    candidates: list[Expr] = []
    if eliminant.free_symbols - {x}:
        for factor_, _ in factors:
            coefficients = _coefficients(factor_, x)
            if coefficients is None:
                return None
            if not coefficients or max(coefficients) == 0:
                continue
            if max(coefficients) > _MAX_PARAMETRIC_DEGREE:
                return None
            roots = _solve(factor_, x, depth + 1, keep)
            if roots is None:
                return None
            candidates.extend(roots)
        return _distinct(candidates)
    for factor_, _ in factors:
        if not factor_.has(x):
            continue
        if all(c.is_rational is True for c in Poly(factor_, x).all_coeffs()):
            pairs = _exact_roots(factor_, x)
        else:
            written = _solve(factor_, x, depth + 1, keep)
            pairs = None if written is None else [(r, r) for r in written]
        if pairs is None:
            return None
        for proxy, root in pairs:
            verdict = checksol(numerator, x, proxy, positive=False)
            if verdict is None:
                return None
            if verdict:
                candidates.append(root)
    return _distinct(candidates)


def _undefined_where_zero(e: Expr, v: Expr) -> bool:
    """Whether ``v`` is undefined wherever ``e`` is zero: every factor of
    the numerator of ``e`` divides the denominator of ``v`` (polynomials in
    the parameters)."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import factor_list
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator = fraction(together(e))[0]
    denominator = fraction(together(v))[1]
    symbols = sorted((s for s in numerator.free_symbols | denominator.free_symbols if isinstance(s, Symbol)),
                     key=default_sort_key)
    if not symbols or not numerator.free_symbols or numerator.is_polynomial(*symbols) is not True \
            or denominator.is_polynomial(*symbols) is not True:
        return False
    try:
        _, factors = factor_list(numerator, *symbols)
        bottom = Poly(expand(denominator), *symbols)
        for g, _ in factors:
            if g.free_symbols and not bottom.rem(Poly(g, *symbols)).is_zero:
                return False
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return False
    return True


def _nonzero_statement(e: Expr) -> Boolean:
    """``Ne(numerator, 0)`` for the numerator of ``e`` without its rational
    factor."""
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator = fraction(together(e))[0]
    c, rest = numerator.as_coeff_Mul()
    return ne(rest if c != _ZERO and rest.free_symbols else numerator, _ZERO)


def radical_condition(f: Expr, x: Symbol, v: Expr, real: bool = False) -> Optional[Boolean]:
    """The exact condition on the parameters under which ``x = v`` solves
    ``f = 0``, for an equation whose unknown occurs in radicals (of several
    bases, nested) and a root ``v`` of the eliminant of their tower
    (:mod:`~sympy_extras.solvers.radical_equations`): each radical at
    ``v`` is the principal root (``t = 0`` or ``-pi/q < arg(t) <= pi/q``;
    ``t >= 0`` for a real ``t``), the values of the radicals are the only
    solution of the system there (the subresultants do not vanish) and
    ``v`` is no pole. A requirement that something does not vanish is
    left out where ``v`` is not defined anyway. ``None`` when ``f`` has
    no such tower, when ``v`` is not proved to be a root of its
    eliminant, or when the values are not unique for any value of the
    parameters; the callers then derive the condition from the residual.

    With ``real=True`` it is the condition of a real solution, the powers
    taken as real functions (over the reals the power of a negative
    number is no real number): ``v`` is real and each radical is a
    nonnegative real number (:func:`sign_statement`, exact also for
    parameters which are not known to be real).

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.solvers.solvers import radical_condition
    >>> x, a = symbols('x a')
    >>> radical_condition(sqrt(x) + sqrt(x + a) - 1, x, (a - 1)**2/4)
    (Eq(a + 1, 0) | ((arg(a + 1) <= pi/2) & (-pi/2 < arg(a + 1)))) & (Eq(1 - a, 0) | ((arg(1 - a) <= pi/2) & (-pi/2 < arg(1 - a))))
    >>> r = symbols('r', real=True)
    >>> radical_condition(sqrt(x) + sqrt(x + r) - 1, x, (r - 1)**2/4)
    (r + 1 >= 0) & (1 - r >= 0)
    """
    from sympy_extras.core.logic import false
    elimination = _elimination_of(f, x)
    if elimination is None:
        return None
    try:
        at_root = _subs(elimination.eliminant, x, v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if zero_truth(at_root, positive=False) is not True:
        return None
    found = radical_values(elimination, v)
    if found is None:
        return None
    conditions: list[Boolean] = []
    for e, pole in [(s, False) for s in found.subresultants] + [(d, True) for d in found.poles]:
        verdict = zero_truth(e, positive=False)
        if verdict is True:
            return false if pole else None
        if verdict is None and not _undefined_where_zero(e, v):
            conditions.append(_nonzero_statement(e))
    if real:
        conditions.append(sign_statement(v, 'real'))
        for value, base, principal in zip(found.values, found.bases, found.principal):
            conditions.append(sign_statement(base if principal else value, '>='))
        return and_(*conditions)
    for value, q, principal in zip(found.values, elimination.tower.indices, found.principal):
        if principal:
            continue
        # (the sector of a positive multiple: Eq(a + 1, 0) rather than Eq(a/2 + 1/2, 0))
        content, primitive = value.as_content_primitive()
        u = primitive if content.is_positive is True else value
        if u.is_real is not True and _real_quotient(u) is not None:
            # a quotient of real expressions is real where it is defined, in the sector where it is
            # nonnegative: (a**2 - 1)/a >= 0 for a real a, not -pi/2 < arg((a**2 - 1)/a) <= pi/2
            conditions.append(sign_statement(u, '>='))
        else:
            conditions.append(_radical_sector(u, q))
    return and_(*conditions)


def _radical_sector(u: Expr, q: int) -> Boolean:
    """The condition that ``u`` is a principal ``q``-th root
    (:func:`_principal_sector`), its zero written on the radicand where
    ``u`` is a number plus a multiple of a root (:func:`root_equation`:
    ``Eq(a, 0)`` for ``1 - sqrt(4*a + 1)``, nothing for ``1 + sqrt(4*a +
    1)``)."""
    from sympy_extras.core.numbers import pi
    from sympy_extras.functions.elementary.complexes import arg
    c, rest = u.as_coeff_Mul()
    w = rest if c.is_positive is True else u
    zero = None if w.is_real is True or not w.free_symbols else root_equation(w)
    if zero is None:
        return _principal_sector(u, q)
    bound = pi/q
    return or_(zero, and_(-bound < arg(w), arg(w) <= bound))


def _exact_roots(factor_: Expr, x: Symbol) -> Optional[list[tuple[Expr, Expr]]]:
    """The roots of an irreducible polynomial with rational coefficients,
    each as a ``CRootOf`` (to evaluate) and in the form to return, both in
    SymPy's order: in radicals for a quadratic or a binomial, the
    ``CRootOf`` itself otherwise (:func:`~sympy_extras.polys.complexrootof.all_roots`).

    The roots of the cubic and quartic factors are not written with the
    formulas of Cardano and Ferrari: the nested roots of complex numbers
    they give for ``sqrt(x) + sqrt(x + 7) + sqrt(x + 15) = 8`` took the
    zero tests of the callers (minimal polynomials) over two minutes,
    against three seconds for the ``CRootOf``."""
    from sympy_extras.polys.complexrootof import all_roots
    proxies = attempt(lambda: all_roots(factor_, x, radicals=False), settings.timeout, native=True)
    written = attempt(lambda: all_roots(factor_, x), settings.timeout, native=True)
    if proxies is None or written is None or len(proxies) != len(written):
        return None
    return list(zip(proxies, written))


def _principal_branch_vanishes(radicals: _Radicals, zero: Sequence[bool], proxy: Expr) -> Optional[bool]:
    """Whether ``F`` vanishes at the principal branch of the powers at the
    root ``proxy`` of the resultant (see :func:`_unrad_several`), from the
    values at every branch, at two precisions which must agree; ``None``
    when this is not decided."""
    first = _branch_verdict(radicals, zero, proxy, _BRANCH_PRECISION)
    if first is None:
        return None
    second = _branch_verdict(radicals, zero, proxy, 2*_BRANCH_PRECISION)
    return first if first == second else None


def _poly_value(p: Poly, point: mpmath.mpc) -> mpmath.mpc:
    """The value of a polynomial in one variable with rational coefficients
    at a point, at the working precision."""
    total = mpmath.mpc(0)
    for c in p.all_coeffs():
        if not isinstance(c, Rational):
            raise TypeError("a rational coefficient is expected, got %s" % (c,))
        total = total*point + mpmath.mpf(c.p)/c.q
    return total


def _branch_verdict(radicals: _Radicals, zero: Sequence[bool], proxy: Expr, precision: int) -> Optional[bool]:
    """The verdict of :func:`_principal_branch_vanishes` at a working
    precision (bits): a value is clearly not zero when it exceeds the sum
    of the absolute values of its terms times ``2**(-precision/2)``. The
    principal power of a base on the negative real axis is that of
    ``arg = pi``; a base which is not proved real (the root is not real)
    and which is near the axis leaves the verdict undecided."""
    from itertools import product
    from sympy_extras.core._precision import working_precision
    from sympy_extras.core.evalf import numeric_value
    with working_precision(precision):
        found = numeric_value(proxy, precision + 32)
        if found is None:
            return None
        real = proxy.is_real is True
        point = mpmath.mpc(found.real, 0) if real else mpmath.mpc(found)
        tolerance = mpmath.ldexp(mpmath.mpf(1), -(precision//2))
        principal: list[mpmath.mpc] = []
        units: list[mpmath.mpc] = []
        for (n, d), q, z in zip(radicals.bases, radicals.indices, zero):
            units.append(mpmath.exp(mpmath.mpc(0, 2*mpmath.pi/q)))
            if z:
                principal.append(mpmath.mpc(0))
                continue
            b = _poly_value(n, point)/_poly_value(d, point)
            if real:
                b = mpmath.mpc(b.real, 0)
            elif b.real < 0 and abs(b.imag) <= tolerance*abs(b):
                return None
            principal.append(mpmath.exp(mpmath.log(b)/q))
        terms: list[tuple[tuple[int, ...], mpmath.mpf]] = []
        for monomial, c in radicals.polynomial.terms():
            if not isinstance(c, Rational):
                return None
            terms.append((tuple(monomial), mpmath.mpf(c.p)/c.q))
        # the branches at which the monomials of F take their values at another branch times one root of
        # unity are one class, F being that root of unity times its value there: t1*t2 - 1 at (t1, t2) and
        # (-t1, -t2), t1 - t2 at (t1, t2) and (-t1, -t2); their F vanish together
        lcm = math.lcm(*radicals.indices)
        classes: dict[tuple[int, ...], tuple[int, ...]] = {}
        for choice in product(*[range(1) if z else range(q) for q, z in zip(radicals.indices, zero)]):
            turns = [sum(j*k*(lcm//q) for j, k, q in zip(choice, monomial[1:], radicals.indices))
                     for monomial, _ in terms]
            classes.setdefault(tuple((turn - turns[0]) % lcm for turn in turns), choice)
        principal_zero: Optional[bool] = None
        others_nonzero = True
        for choice in classes.values():
            values = [p*u**j for p, u, j in zip(principal, units, choice)]
            total = mpmath.mpc(0)
            scale = mpmath.mpf(0)
            for monomial, c in terms:
                term = c*point**monomial[0]
                for v, k in zip(values, monomial[1:]):
                    term = term*v**k
                total += term
                scale += abs(term)
            nonzero = abs(total) > tolerance*scale
            if not any(choice):
                principal_zero = not nonzero
            elif not nonzero:
                others_nonzero = False
    if principal_zero is None:
        return None
    if not principal_zero:
        return False
    return True if others_nonzero else None


# ---------------------------------------------------------------------------
# the transcendental equations

# PORTED FROM SYMPY: sympy/solvers/solvers.py:_tsolve
def _tsolve(numerator: Expr, x: Symbol, depth: int, keep: bool = False) -> Optional[list[Expr]]:
    from sympy_extras.polys.polytools import factor
    from sympy_extras.simplify.powsimp import powdenest
    from sympy_extras.simplify.simplify import logcombine
    rhs, lhs = invert(numerator, x)
    if lhs == x:
        return [rhs]
    if isinstance(lhs, Add):
        factored = attempt(lambda: factor(powdenest(lhs - rhs)), settings.timeout, native=True)
        if isinstance(factored, Mul) and sum(1 for m in factored.args if m.has(x)) > 1:
            return _solve(factored, x, depth + 1, keep)
        if rhs != _ZERO:
            combined = logcombine(lhs, force=True)
            if combined.count(Log) != lhs.count(Log):
                if isinstance(combined, Log):
                    return _solve(_expr(combined.args[0]) - exp(rhs), x, depth + 1, keep)
                return _solve(combined - rhs, x, depth + 1, keep)
    elif isinstance(lhs, Pow):
        base, e = lhs.base, lhs.exp
        if isinstance(base, Expr) and isinstance(e, Expr):
            if isinstance(e, Integer) and e.p >= 2 and rhs != _ZERO and not rhs.has(x):
                # base**n = r: base is one of the n-th roots of r
                return _nth_roots(base, rhs, int(e.p), x, depth, keep)
            if isinstance(e, Integer) and lhs - rhs != numerator:
                return _solve(lhs - rhs, x, depth + 1, keep)
            if rhs == _ZERO and e.has(x) and base.has(x):
                found = _solve(base, x, depth + 1, keep)
                if found is None:
                    return None
                return [s for s in found if _subs(e, x, s) != _ZERO]
            if base.has(x) and e.has(x):
                return _solve(e*log(base) - log(rhs), x, depth + 1, keep)
    elif isinstance(lhs, (Exp, Log)) or (isinstance(lhs, LambertW) and len(lhs.args) == 1):
        return _solve(lhs - rhs, x, depth + 1, keep)
    inverses = _multi_inverses(lhs, rhs)
    if inverses is not None:
        argument = _expr(lhs.args[0])
        result: list[Expr] = []
        for value in inverses:
            found = _solve(argument - value, x, depth + 1, keep)
            if found is None:
                return None
            result.extend(found)
        return _distinct(result)
    from .bivariate import solve_lambert
    return solve_lambert(lhs - rhs, x)


# PORTED FROM SYMPY: sympy/solvers/solvers.py:multi_inverses
def _multi_inverses(f: Expr, r: Expr) -> Optional[list[Expr]]:
    """The two values of the argument of ``sin(u) = r`` (``asin(r)``,
    ``pi - asin(r)``) and of ``cos(u) = r`` (``acos(r)``, ``2*pi - acos(r)``);
    those of ``Abs(u) = r`` for a real ``u`` (``r`` and ``-r``, which are
    solutions where ``r >= 0``: see :func:`_under_its_condition`)."""
    from sympy_extras.core.numbers import pi
    from sympy_extras.functions.elementary import trigonometric as t
    from sympy_extras.functions.elementary.complexes import Abs
    if isinstance(f, Abs) and _expr(f.args[0]).is_real is True:
        return [r, -r]
    if isinstance(f, t.Sin) and len(f.args) == 1:
        return [t.asin(r), pi - t.asin(r)]
    if isinstance(f, t.Cos) and len(f.args) == 1:
        return [t.acos(r), 2*pi - t.acos(r)]
    return None


def _nth_roots(base: Expr, r: Expr, n: int, x: Symbol, depth: int, keep: bool = False) -> Optional[list[Expr]]:
    """The solutions of ``base**n = r``: ``base = r**(1/n)*w`` for the
    ``n``-th roots of unity ``w``."""
    from sympy_extras.polys.polyroots import roots
    w = Dummy('w')
    unity = roots(pow(w, Integer(n)) - 1, w, multiple=True)
    if not isinstance(unity, list) or len(unity) != n:
        return None
    principal = _principal_root(r, n)
    from sympy_extras.core.function import diff
    slope = diff(base, x)
    linear = slope != _ZERO and not slope.has(x)
    offset = _subs(base, x, _ZERO) if linear else _ZERO
    result: list[Expr] = []
    for u in unity:
        if linear:
            # a*x + b = r**(1/n)*w kept in SymPy's form k*w*r**(1/n) - b: a
            # residual with the root of unity distributed takes the
            # assumptions seconds to decide at each solution
            result.append((principal*u - offset)/slope if slope != _ONE else principal*u - offset)
            continue
        found = _solve(base - principal*u, x, depth + 1, keep)
        if found is None:
            return None
        result.extend(found)
    return result


def _principal_root(r: Expr, n: int) -> Expr:
    """``r**(1/n)`` with the positive factors of a product taken out
    (``(k**3*c)**(1/3)`` is ``k*c**(1/3)`` for a positive ``k``), as SymPy's
    ``Pow`` writes it."""
    if not isinstance(r, Mul):
        return pow(r, Rational(1, n))
    outside: list[Expr] = []
    inside: list[Expr] = []
    for f in r.args:
        factor_ = _expr(f)
        (outside if factor_.is_positive is True else inside).append(factor_)
    if not outside:
        return pow(r, Rational(1, n))
    return mul(*[pow(f, Rational(1, n)) for f in outside]) * pow(mul(*inside), Rational(1, n))


# ---------------------------------------------------------------------------
# the solver

def _distinct(values: list[Expr]) -> list[Expr]:
    result: list[Expr] = []
    for v in values:
        if v not in result:
            result.append(v)
    return result


def _simplified(v: Expr) -> Expr:
    from sympy_extras.simplify.simplify import simplify
    found = attempt(lambda: simplify(v), settings.timeout, native=True)
    return found if found is not None else v


def _has_piecewise_of(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` has a ``Piecewise`` in which ``x`` occurs."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.functions.elementary.piecewise import Piecewise
    return any(isinstance(node, Piecewise) and x in node.free_symbols for node in preorder_traversal(f))


# PORTED FROM SYMPY: sympy/solvers/solvers.py:_solve (the branch of a Piecewise)
def _piecewise_roots(f: Expr, x: Symbol, depth: int, keep: bool) -> Optional[list[Expr]]:
    """The roots of ``f = 0`` for an ``f`` with a ``Piecewise`` of ``x``,
    branch by branch, as SymPy's ``_solve`` has them: the roots of the
    expression of each branch where its condition holds and none before
    it does. A root is kept where that region holds at it, dropped where
    it fails, and a root whose region depends on the parameters is the
    case ``Piecewise((root, region), (nan, True))``; ``nan`` branches have
    no root. ``None`` when a branch is not solved, or vanishes on its
    region (a whole interval of roots, which a list does not hold).

    (The bug, sympy/sympy#32181 PI6: the ``Piecewise`` was a node which is
    not inverted, and ``Piecewise((x, x < 0), (x**2, True)) - 1`` had no
    root, so that every system with such an equation had no solution.)"""
    from sympy_extras.core.logic import not_
    from sympy_extras.core.numbers import NaN, nan
    from sympy_extras.core.relational import Eq
    from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise, piecewise_fold
    folded = piecewise_fold(f)
    if not isinstance(folded, Piecewise):
        return None
    result: list[Expr] = []
    earlier: list[Boolean] = []
    for pair in folded.args:
        if not isinstance(pair, ExprCondPair):
            return None
        expr, cond = pair.expr, pair.cond
        region = and_(cond, *[not_(c) for c in earlier])
        earlier.append(cond)
        if isinstance(region, BooleanFalse) or isinstance(expr, NaN):
            continue
        if _has_piecewise_of(expr, x):
            return None
        roots: Optional[list[Expr]]
        if not expr.has(x):
            zero = vanishes(expr)
            if zero is None:
                return None
            if not zero:
                continue
            # a branch which is zero: its whole region, unless that is a point
            if not isinstance(region, Eq):
                return None
            roots = _solve(_expr(add(region.lhs, mul(Integer(-1), region.rhs))), x, depth + 1, keep)
        else:
            roots = _solve(expr, x, depth + 1, keep)
        if roots is None:
            return None
        for v in roots:
            try:
                holds = region.subs(x, v)
            except (TypeError, ValueError, ZeroDivisionError):
                # (a comparison of a root which is not real: the branch does not hold there)
                continue
            if not isinstance(holds, Boolean) or isinstance(holds, BooleanFalse):
                continue
            result.append(v if isinstance(holds, BooleanTrue) else Piecewise((v, holds), (nan, true)))
    return _distinct(result)


def _solve(f: Expr, x: Symbol, depth: int, keep: bool = False) -> Optional[list[Expr]]:
    """The solutions of ``f = 0`` (``None``: no method), unchecked except
    for the denominators. With ``keep``, a candidate with parameters is
    dropped only when its residual is not zero whatever the parameters:
    one which positive values of the symbols refute (the check of
    ``checksol`` with ``posify``) may hold for other values, and stays
    for its condition (``a**2`` for ``sqrt(x) + a = 0``)."""
    if depth > _MAX_DEPTH:
        return None
    if not f.has(x):
        return []
    if f == x:
        return [_ZERO]
    if _has_piecewise_of(f, x):
        return _piecewise_roots(f, x, depth, keep)
    if isinstance(f, Mul):
        found: list[Expr] = []
        for m in f.args:
            factor_ = _expr(m)
            if not factor_.has(x):
                if factor_.is_infinite is True:
                    return []
                zero = vanishes(factor_)
                if zero is None:
                    return None
                if zero:
                    # f is 0 without being written 0: no solution as for 0 = 0, SymPy's convention (the roots
                    # of the other factors were the solutions: 0 for ((a + 1)**2 - a**2 - 2*a - 1)*x,
                    # sympy/sympy#32176 SL3)
                    return []
                continue
            if isinstance(factor_, Pow) and isinstance(factor_.exp, Expr) and factor_.exp.is_negative is True \
                    and not factor_.exp.has(x):
                continue   # a denominator: no root
            solved = _solve(factor_, x, depth + 1, keep)
            if solved is None:
                return None
            found.extend(solved)
        # SymPy's checkdens: no root of a denominator
        denominators = [_expr(m.base) for m in f.args if isinstance(m, Pow) and isinstance(m.exp, Expr)
                        and m.exp.is_negative is True and isinstance(m.base, Expr) and m.base.has(x)]
        # nor a root of a factor at a pole of another one: 0*cot(0) is nan (x*cot(x) had the root 0, and
        # sin(x)*cot(x) the roots 0 and pi)
        factors = [_expr(m) for m in f.args if _expr(m).has(x)]
        return [v for v in _distinct(found) if not any(_zeroes_denominator(d, x, v) for d in denominators)
                and not any(_pole_at(m, x, v) for m in factors)]
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator, denominator = fraction(together(f))
    if not numerator.has(x):
        return []
    candidates: Optional[list[Expr]] = None
    coefficients = _coefficients(numerator, x)
    checked = True
    if coefficients is not None and not any(c.has(x) for c in coefficients.values()):
        if not coefficients:
            return []   # every coefficient is zero without being written 0: as for 0 = 0
        degree = max(coefficients)
        if degree == 0:
            return []
        if vanishes(coefficients[degree]) is None:
            return None   # a leading coefficient which may be zero: no root is told
        candidates = _polynomial_roots(_expr(add(*[c*pow(x, Integer(k)) for k, c in coefficients.items()])), x,
                                       degree)
        checked = candidates is None
    if candidates is None:
        candidates = _by_generator(numerator, x, depth, keep)
    if candidates is None:
        candidates = _unrad(numerator, x, depth, keep)
    if candidates is None:
        candidates = _tsolve(numerator, x, depth, keep)
    if candidates is None:
        return None
    result: list[Expr] = []
    for v in _distinct(candidates):
        if x in v.free_symbols:
            continue
        if _zeroes_denominator(denominator, x, v):
            continue
        if checked and checksol(numerator, x, v, positive=not (keep and bool(v.free_symbols))) is False:
            continue
        result.append(v)
    return result


def solve_equation(f: Expr, x: Symbol, cases: bool = True, lead_cases: bool = True,
                   every_branch: bool = False) -> Optional[list[Expr]]:
    """The solutions of ``f = 0`` for ``x`` (SymPy's ``solve(f, x)``), in
    the order of :func:`~sympy_extras.core.sorting.default_sort_key`;
    ``None`` when no method applies (see the module), and for symbols
    which do not commute.

    Two solutions or fewer are simplified, as SymPy's ``solve`` does; the
    solutions contradicting the assumptions of ``x`` (an integer ``x``)
    are dropped, as with SymPy's ``check_assumptions``. A root which
    holds for some values of the parameters only (the unknown under a
    logarithm, an inverse function, a radical, a symbolic power, an
    absolute value) is a ``Piecewise`` with its condition, derived
    exactly from the residual, with the statement ``Eq(residual, 0)``
    where the condition derived is not proved to be the exact one or
    none is derived (see the module: no sample value of the parameters
    decides anything); with ``cases=False`` every root is returned as SymPy's
    ``solve`` returns it, without its condition: a candidate, for a
    caller which verifies what it makes of the roots (the complete
    integrals of ``charpit``) or wants every branch (the explicit
    solutions of a differential equation). SymPy's ``solve`` drops a root
    which positive values of the parameters refute (``a**2`` for
    ``sqrt(x) + a = 0``, a root where ``a = 0`` or ``-pi/2 < arg(-a) <=
    pi/2``), and so does ``cases=False``; ``every_branch=True`` adds those
    roots too, without their condition (for the initial value problems,
    whose constants are found from such equations and checked).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers.solvers import solve_equation
    >>> x, a = symbols('x a')
    >>> solve_equation(exp(2*x) - 3*exp(x) + 2, x)
    [0, log(2)]
    >>> solve_equation(x**3 - 1, x)
    [1, -1/2 - sqrt(3)*I/2, -1/2 + sqrt(3)*I/2]
    >>> from sympy_extras.core import sqrt
    >>> solve_equation(sqrt(x) - a, x)
    [Piecewise((a**2, Eq(a, 0) | ((arg(a) <= pi/2) & (-pi/2 < arg(a)))), (nan, True))]
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import log
    >>> r = Symbol('r', real=True)
    >>> solve_equation(sqrt(x) - r, x), solve_equation(log(x) - r, x)
    ([Piecewise((r**2, r >= 0), (nan, True))], [exp(r)])
    >>> solve_equation(log(x) - a, x)
    [Piecewise((exp(a), (im(a) <= pi) & (-pi < im(a))), (nan, True))]
    >>> solve_equation(log(x) - a, x, cases=False)
    [exp(a)]
    >>> solve_equation(sqrt(x) + a, x, cases=False), solve_equation(sqrt(x) + a, x, cases=False, every_branch=True)
    ([], [a**2])

    The roots of a polynomial whose leading coefficient vanishes for some
    values of the parameters come with the cases of those values, where
    the degree drops and the roots are those of the polynomial of lower
    degree (``lead_cases=False``, for the callers which take the generic
    roots only, leaves them out):

    >>> solve_equation(a*x**2 + x + 1, x)[1]
    Piecewise((-1, Eq(a, 0)), ((-sqrt(1 - 4*a) - 1)/(2*a), Ne(a, 0)), (nan, True))
    """
    from sympy_extras.core.assumptions import check_assumptions
    if f.is_commutative is not True or x.is_commutative is not True:
        # (no method for non-commutative symbols: they were collected as numbers and failed,
        # sympy/sympy#32176 SL8)
        return None
    digits = _float_digits([f])
    if digits is not None and set(x.given_assumptions) - {'commutative'}:
        # a float is the rational number it stores: the flags of the unknown are checked at the exact roots,
        # which are then written with floats (the root 4.0 of p**2 = 16.0 was not told not to be prime, and was
        # kept for a prime p, sympy/sympy#32176 SP8)
        exact = solve_equation(_without_floats(f), x, cases, lead_cases, every_branch)
        return None if exact is None else sorted([v.evalf(digits) for v in exact], key=default_sort_key)
    f = poles_as_zeros(f, [x])
    solved = _solve(f, x, 0)
    if solved is None:
        return None
    found = solved
    if len(found) <= 2:
        found = _distinct([_simplified(v) for v in found])
    found = [v for v in found if check_assumptions(v, x) is not False]
    if cases:
        candidates = found
        found = _distinct([w for w in [_under_its_condition(f, x, v) for v in found] if w is not None])
        if f.free_symbols - {x} and _has_branch_of(f, x):
            # the candidates which positive values of the symbols refute, and which hold for other values
            # of the parameters: sqrt(x) + a = 0 had no root, and a**2 is one at a = -1
            kept = _solve(f, x, 0, True)
            if kept is not None:
                kept = [v for v in kept if v not in solved]
                if len(kept) <= 2:
                    kept = _distinct([_simplified(v) for v in kept])
                for v in kept:
                    if v in candidates or not v.free_symbols or check_assumptions(v, x) is False:
                        continue
                    recovered = _under_its_condition(f, x, v, True)
                    if recovered is not None and recovered not in found:
                        found.append(recovered)
        if lead_cases:
            found = _with_degree_cases(f, x, found)
            found = _with_radical_degree_cases(f, x, found)
    elif every_branch and f.free_symbols - {x} and _has_branch_of(f, x):
        # (the same roots as above, without their conditions: -sqrt(2*C1) - c = 0 had no root, and c**2/2 is
        # one where c <= 0)
        kept = _solve(f, x, 0, True)
        if kept is not None:
            kept = [v for v in kept if v not in solved]
            if len(kept) <= 2:
                kept = _distinct([_simplified(v) for v in kept])
            for v in kept:
                if v in found or not v.free_symbols or check_assumptions(v, x) is False:
                    continue
                if _under_its_condition(f, x, v, True) is not None:
                    found.append(v)
    return sorted(found, key=default_sort_key)


def _case_pairs(v: Expr, condition: Boolean) -> list[tuple[Expr, Boolean]]:
    """The pairs of a root under ``condition``: those of a root by cases
    (without its ``nan``), each with ``condition`` added."""
    from sympy_extras.core.numbers import NaN
    from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
    if not isinstance(v, Piecewise):
        return [(v, condition)]
    pairs: list[tuple[Expr, Boolean]] = []
    for pair in v.args:
        if not isinstance(pair, ExprCondPair) or isinstance(pair.expr, NaN):
            continue
        both = and_(condition, pair.cond)
        if not isinstance(both, BooleanFalse):
            pairs.append((pair.expr, both))
    return pairs


def _with_degree_cases(f: Expr, x: Symbol, found: list[Expr], inner: bool = False) -> list[Expr]:
    """The roots ``found`` of ``f = 0`` with the cases of the values of
    the parameters at which the leading coefficient of its numerator, a
    polynomial in ``x``, vanishes: the degree drops there and the roots
    are those of the polynomial of lower degree, solved with the value of
    a parameter substituted where the coefficient is linear in it with a
    numerical root (``Eq(a, 0)``), under ``Eq(lead, 0)`` otherwise. The
    ``k``-th root is ``Piecewise((k-th generic root, Ne(lead, 0)),
    (k-th root of lower degree, Eq(lead, 0)), (nan, True))``. (The bug:
    the roots of ``a*x**2 + b*x + c`` were ``(-b +- sqrt(b**2 -
    4*a*c))/(2*a)``, ``nan`` at ``a = 0``, where ``-c/b`` is one; those of
    ``a*x**3 + x + 1``, Cardano's, ``nan`` or infinite at ``a = 0``, where
    ``-1`` is one.) The solveset port does the same
    (:func:`~sympy_extras.solvers.solveset._with_vanishing_lead`). The
    roots are left alone where the polynomial of lower degree has none
    (they are no numbers there either), but for the roots of a
    polynomial of lower degree (``inner``), which take the cases of
    their own leading coefficient."""
    from sympy_extras.core.numbers import nan
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator, denominator = fraction(together(f))
    coefficients = _coefficients(numerator, x)
    if coefficients is None or not coefficients or any(c.has(x) for c in coefficients.values()):
        return found
    degree = max(coefficients)
    lead = coefficients[degree]
    if degree < 1 or not lead.free_symbols or lead.is_zero is False:
        return found
    lower = expand(add(numerator, mul(Integer(-1), lead, pow(x, Integer(degree)))))
    parameters = sorted((s for s in lead.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)
    linear = _coefficients(lead, parameters[0]) if len(parameters) == 1 else None
    case: Boolean
    if linear is not None and max(linear, default=0) == 1 \
            and not mul(Integer(-1), linear.get(0, _ZERO), pow(linear[1], Integer(-1))).free_symbols:
        p, value = parameters[0], mul(Integer(-1), linear.get(0, _ZERO), pow(linear[1], Integer(-1)))
        case = eq(p, value)
        lower = _expr(lower._xreplace_evaluated({p: value}))
        denominator = _expr(denominator._xreplace_evaluated({p: value}))
    else:
        case = eq(lead.primitive()[1].as_coeff_Mul()[1], _ZERO)
    if isinstance(case, BooleanFalse):
        return found
    if denominator == _ZERO:
        return found
    reduced = mul(lower, pow(denominator, Integer(-1)))
    lower_roots: Optional[list[Expr]] = solve_equation(reduced, x, lead_cases=False) if reduced.has(x) else []
    if lower_roots is None:
        return found
    lower_roots = _with_degree_cases(reduced, x, lower_roots, True)
    if not lower_roots and not inner:
        # (no root of lower degree: the generic roots, a division by the leading coefficient, are no
        # numbers there either, as SymPy's solve has them: -v*y**3/(v*y + 1) for -p/(p*y + y**3) - v)
        return found
    nonzero = to_boolean(Ne(lead.primitive()[1].as_coeff_Mul()[1], _ZERO))
    result: list[Expr] = []
    for k in range(max(len(found), len(lower_roots))):
        pairs: list[tuple[Expr, Boolean]] = []
        if k < len(lower_roots):
            pairs.extend(_case_pairs(lower_roots[k], case))
        if k < len(found):
            pairs.extend(_case_pairs(found[k], nonzero))
        if pairs:
            result.append(Piecewise(*pairs, (nan, true)))
    return result


def _isolated_values(e: Expr) -> list[tuple[Symbol, Expr]]:
    """The values of the parameter of ``e``, when it has one, at which
    ``e`` vanishes: numbers, the roots of a polynomial in it; none for
    another ``e``."""
    symbols_ = [s for s in e.free_symbols if isinstance(s, Symbol)]
    if len(symbols_) != 1 or e.is_polynomial(symbols_[0]) is not True:
        return []
    p = symbols_[0]
    roots = solve_equation(e, p, cases=False, lead_cases=False)
    return [(p, r) for r in roots or [] if not r.free_symbols]


def radical_degree_values(f: Expr, x: Symbol) -> list[tuple[Symbol, Expr]]:
    """The isolated values of the parameters of an equation with radicals
    at which a factor of the eliminant of its radicals
    (:mod:`~sympy_extras.solvers.radical_equations`) drops its degree in
    ``x``: the generic roots may not be defined there (the quadratic
    formula at a vanishing leading coefficient), and the roots there are
    found by solving the equation at the value. Each is a pair of a
    parameter and a number, for a leading coefficient which is a
    polynomial in one parameter; none for the other equations.

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.solvers.solvers import radical_degree_values
    >>> x, a = symbols('x a')
    >>> radical_degree_values(sqrt(x) - a*x - 1, x)
    [(a, 0)]
    """
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import factor_list
    if not f.free_symbols - {x} or not _has_branch_of(f, x):
        return []
    elimination = _elimination_of(f, x)
    if elimination is None or not elimination.eliminant.free_symbols - {x}:
        return []
    try:
        _, factors = factor_list(elimination.eliminant, x)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return []
    values: list[tuple[Symbol, Expr]] = []
    for factor_, _ in factors:
        coefficients = _coefficients(factor_, x)
        if not coefficients or max(coefficients) == 0:
            continue
        for pair in _isolated_values(coefficients[max(coefficients)]):
            if pair not in values and _defined_at(f, *pair):
                values.append(pair)
    return values


def _defined_at(f: Expr, p: Symbol, value: Expr) -> bool:
    """Whether the equation ``f = 0`` is defined at ``p = value`` for a
    generic unknown: no base of a negative power becomes zero (``1/(u*a)``
    at ``a = 0``, which an isolated value of :func:`radical_degree_values`
    was: its cases had ``zoo`` in them), and no ``zoo`` or ``nan`` appears."""
    from sympy_extras.core.numbers import ComplexInfinity, NaN
    try:
        specialized = _subs(f, p, value)
        if specialized.has(ComplexInfinity) or specialized.has(NaN):
            return False
        for q in f.atoms(Pow):
            if isinstance(q, Pow) and q.exp.is_negative is True and expand(_subs(q.base, p, value)) == 0:
                return False
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    return True


def _with_radical_degree_cases(f: Expr, x: Symbol, found: list[Expr]) -> list[Expr]:
    """The roots ``found`` of an equation with radicals and parameters,
    with the roots at the isolated values of a parameter where a factor of
    the eliminant of the radicals drops its degree
    (:func:`radical_degree_values`): the roots of the equation at each
    such value, as the cases ``Piecewise((root, Eq(p, value) & condition),
    (nan, True))``, but for those which a root found gives there (the
    isolated values of the parameters get their own cases,
    docs/conventions.md). (The bug: ``sqrt(x) = a*x + 1`` had the roots
    ``(1 - 2*a +- sqrt(1 - 4*a))/(2*a**2)``, which are not defined at ``a
    = 0``, where ``x = 1`` is one.) The roots at a value are left out when
    the equation there is not solved."""
    from sympy_extras.core.numbers import nan
    from sympy_extras.functions.elementary.piecewise import Piecewise
    result = list(found)
    for p, value in radical_degree_values(f, x):
        try:
            specialized = _subs(f, p, value)
            there = [_expr(v.subs(p, value)) for v in found]
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        roots = solve_equation(specialized, x)
        if roots is None:
            continue
        for w in roots:
            for root, condition in _case_pairs(w, eq(p, value)):
                if root in there:
                    continue
                case = Piecewise((root, condition), (nan, true))
                if case not in result:
                    result.append(case)
    return result


def _inverse_pairs() -> list[tuple[type[Expr], type[Expr], str]]:
    """The inverse trigonometric and hyperbolic functions, each with the
    function it inverts and its name."""
    from sympy_extras.functions.elementary import hyperbolic as h
    from sympy_extras.functions.elementary import trigonometric as t
    return [
        (t.Asin, t.Sin, 'asin'), (t.Acos, t.Cos, 'acos'), (t.Atan, t.Tan, 'atan'), (t.Acot, t.Cot, 'acot'),
        (t.Asec, t.Sec, 'asec'), (t.Acsc, t.Csc, 'acsc'), (h.Asinh, h.Sinh, 'asinh'), (h.Acosh, h.Cosh, 'acosh'),
        (h.Atanh, h.Tanh, 'atanh'), (h.Acoth, h.Coth, 'acoth'), (h.Asech, h.Sech, 'asech'),
        (h.Acsch, h.Csch, 'acsch')]


def _inverted_function(node: Basic) -> Optional[tuple[type[Expr], str]]:
    """For an inverse trigonometric or hyperbolic function, the class of
    the function it inverts and its name."""
    for outer, inner, name in _inverse_pairs():
        if isinstance(node, outer):
            return inner, name
    return None


def _has_branch_of(f: Expr, x: Symbol) -> bool:
    """Whether ``x`` occurs in ``f`` under a function whose inversion is
    no equivalence: a logarithm, an inverse trigonometric or hyperbolic
    function, Lambert's function, an absolute value, or a power with an
    exponent which is no integer. The roots of the other equations
    (polynomials and rational functions of ``x``, of ``exp``, of a
    trigonometric or hyperbolic function) hold for every value of the
    parameters at which they are defined."""
    from sympy_extras.functions.elementary.complexes import Abs
    for power in f.atoms(Pow):
        if isinstance(power, Pow) and power.base.has(x) and not isinstance(power.exp, Integer):
            return True
    for node in f.atoms(Application):
        if node.has(x) and (isinstance(node, (Log, LambertW, Abs)) or _inverted_function(node) is not None):
            return True
    return False


def _part(u: Expr, imaginary: bool) -> Expr:
    """``re(u)`` or ``im(u)``, left unevaluated when its expansion goes
    through the polar form of ``u``."""
    from sympy_extras.functions.elementary.complexes import Abs, Atan2, Im, Re, im, re
    expanded = im(u) if imaginary else re(u)
    if expanded.has(Atan2) or expanded.has(Abs):
        return Im(u) if imaginary else Re(u)
    return expanded


def _principal_range(name: str, u: Expr) -> Optional[Boolean]:
    """The condition on ``u`` of ``inverse(function(u)) = u`` for the
    inverse function ``name``: the principal range of the inverse
    function, with the part of its border which belongs to it. ``None``
    for a range which is not written here (those of ``acot``, ``asec``,
    ``acsc``, ``acoth``, ``asech`` and ``acsch`` off the real line)."""
    from sympy_extras.core.numbers import pi
    half = pi/2
    if u.is_real is True:
        if name in ('asinh', 'atanh', 'acoth', 'acsch'):
            return true
        if name in ('asin', 'acsc'):
            return and_(-half <= u, u <= half)
        if name in ('acos', 'asec'):
            return and_(u >= _ZERO, u <= pi)
        if name == 'atan':
            return and_(-half < u, u < half)
        if name == 'acot':
            return and_(-half < u, u <= half)
        if name in ('acosh', 'asech'):
            return _nonnegative(u)
        return None
    r, j = _part(u, False), _part(u, True)
    if name == 'asin':
        return or_(and_(-half < r, r < half), and_(eq(r, half), j <= _ZERO), and_(eq(r, -half), j >= _ZERO))
    if name == 'acos':
        return or_(and_(_ZERO < r, r < pi), and_(eq(r, _ZERO), j >= _ZERO), and_(eq(r, pi), j <= _ZERO))
    if name == 'atan':
        return or_(and_(-half < r, r < half), and_(eq(r, half), j > _ZERO), and_(eq(r, -half), j < _ZERO))
    if name == 'asinh':
        return or_(and_(-half < j, j < half), and_(eq(j, half), r >= _ZERO), and_(eq(j, -half), r <= _ZERO))
    if name == 'acosh':
        return or_(and_(r > _ZERO, -pi < j, j <= pi), and_(eq(r, _ZERO), j >= _ZERO, j <= pi))
    if name == 'atanh':
        return or_(and_(-half < j, j < half), and_(eq(j, half), r < _ZERO), and_(eq(j, -half), r > _ZERO))
    return None


def _nonnegative(u: Expr) -> Boolean:
    """``u >= 0`` for a real ``u``, written on what a rational factor
    multiplies and on the base of a reciprocal (``s > 0`` for ``2/s``)."""
    c, rest = u.as_coeff_Mul()
    negative = c.is_negative is True
    if isinstance(rest, Pow) and isinstance(rest.exp, Integer) and rest.exp.p < 0 and rest.exp.p % 2 == 1 \
            and isinstance(rest.base, Expr):
        return rest.base < _ZERO if negative else rest.base > _ZERO
    return rest <= _ZERO if negative else rest >= _ZERO


def radical_real_condition(v: Expr) -> Optional[Boolean]:
    """The exact condition on the parameters under which ``v`` is a real
    number, where the assumptions or one root tell it: ``true`` or
    ``false`` by the assumptions, ``b >= 0`` for a sum of real terms and
    of one rational multiple of a root ``b**(p/q)`` with ``|p/q| < 1``
    (the principal root of a number off the positive half-line is not
    real; ``b > 0`` for a negative exponent, and ``im(b) = 0`` with it
    for a ``b`` which is not known to be real); ``None`` otherwise."""
    from sympy_extras.core.logic import false
    if v.is_real is True:
        return true
    if v.is_real is False:
        return false
    others = [t for t in (v.args if isinstance(v, Add) else (v,)) if isinstance(t, Expr) and t.is_real is not True]
    if len(others) == 1:
        c, rest = others[0].as_coeff_Mul()
        scaled = _without_real_factor(others[0])
        if scaled is not None:
            # (a real number which is not rational as the factor: sqrt(2)*sqrt(a))
            c, rest = _ONE, scaled[1]
        if c != _ZERO and isinstance(rest, Pow) and isinstance(rest.exp, Rational) and rest.exp.q > 1 \
                and abs(rest.exp.p) < rest.exp.q and isinstance(rest.base, Expr):
            base, positive = rest.base, rest.exp.p > 0
            if base.is_real is True:
                return _nonnegative(base) if positive else base > _ZERO
            r, j = _part(base, False), _part(base, True)
            return and_(eq(j, _ZERO), r >= _ZERO if positive else r > _ZERO)
    return None


def real_condition(v: Expr) -> Boolean:
    """The condition on the parameters under which ``v`` is a real
    number, exact wherever ``v`` is defined: the one of
    :func:`radical_real_condition` where it gives one, ``Eq(im(v), 0)``
    otherwise.

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.solvers.solvers import real_condition
    >>> a, r = Symbol('a'), Symbol('r', real=True)
    >>> real_condition(a), real_condition(1 - sqrt(r)), real_condition(sqrt(a))
    (Eq(im(a), 0), r >= 0, Eq(im(a), 0) & (re(a) >= 0))
    """
    found = radical_real_condition(v)
    return found if found is not None else eq(_part(v, True), _ZERO)


def _compared(op: str, e: Expr) -> Boolean:
    zero = _ZERO
    return to_boolean({'>': e > zero, '>=': e >= zero, '<': e < zero, '<=': e <= zero}[op])


def sign_statement(e: Expr, op: str) -> Boolean:
    """``e op 0`` for ``op`` among ``>``, ``>=``, ``<``, ``<=``, or "``e``
    is a real number" for ``'real'``, as a statement which is exact for
    parameters which are not known to be real, and which no value of
    them makes an error of the core (``I > 0`` is one): ``Eq(im(a), 0) &
    (re(a) > 0)`` for ``a > 0``. A rational factor, a reciprocal and a
    principal root are taken off first: ``sqrt(w) > 0`` is ``w > 0``
    (the principal root of a number off the positive half-line is not
    real), ``-sqrt(w) > 0`` is false, ``1/w > 0`` is ``w > 0``."""
    zero = _ZERO
    if e.is_real is True:
        if op == 'nonzero':
            return to_boolean(Ne(e, zero)) if e.is_zero is None else (false if e.is_zero else true)
        if op == 'real':
            return true
        # (sqrt(p) - 1 > 0 for a positive p as p - 1 > 0)
        compared = _square_root_compared(e, op)
        return _compared(op, e) if compared is None else compared
    if e.is_extended_real is False:
        return false
    scaled = _without_real_factor(e)
    if scaled is not None:
        # a real number which is not zero as a factor (not only a rational one: sqrt(2)*sqrt(a) >= 0 was
        # written on atan2(im(a), re(a))/2, which is not a number at a = 0, and the solution 0 of
        # x**2 = 2*a under x >= 0 was lost there)
        if scaled[0] and op in ('>', '>=', '<', '<='):
            op = {'>': '<', '>=': '<=', '<': '>', '<=': '>='}[op]
        return sign_statement(scaled[1], op)
    c, rest = e.as_coeff_Mul()
    if c != 0 and isinstance(rest, Pow) and isinstance(rest.exp, Rational) and isinstance(rest.base, Expr):
        w, p = rest.base, rest.exp
        if p == -1:
            if op in ('real', 'nonzero'):
                return sign_statement(w, 'nonzero')
            return sign_statement(w, '>' if op in ('>', '>=') else '<')
        if p.q > 1 and abs(p.p) < p.q:
            # a principal root: a real number for w >= 0 only (w > 0 under a negative exponent), and
            # not a negative one
            defined = sign_statement(w, '>=' if p.p > 0 else '>')
            if op in ('real', '>='):
                return defined
            if op in ('>', 'nonzero'):
                return sign_statement(w, '>')
            if op == '<=' and p.p > 0:
                return eq(w, zero)
            return false
    logarithm = _log_compared(e, op) if c == 1 else None
    if logarithm is not None:
        # real terms and one logarithm of a real expression (the bound log(r) of a statement on the
        # unknown): 1 - log(r) > 0 was written Eq(-arg(r), 0) & (re(1 - log(r)) > 0)
        return logarithm
    quotient = _real_quotient(rest)
    if quotient is not None:
        # a quotient of real expressions: a number where the denominator is not zero, with the sign of
        # the product there ((a > 0) & (1/a - 1 < 0) was an error of the core at a = 0: zoo < 0)
        numerator, denominator = quotient
        defined = to_boolean(Ne(denominator, zero))
        if op == 'real':
            return defined
        if op == 'nonzero':
            return and_(defined, to_boolean(Ne(numerator, zero)))
        product = _compared(op, numerator*denominator)
        return product if op in ('>', '<') else and_(defined, product)
    radical = radical_real_condition(e) if c == 1 else None
    if radical is not None:
        # real terms and one root: a real number where the root is one, a nonnegative number then
        if radical is false or op == 'real':
            return radical
        decided = _sign_beside_a_root(e, op)
        if decided is not None:
            return radical if decided else false
        compared = _square_root_compared(e, op)
        if compared is not None:
            return compared
        r = _part(e, False)
        return and_(radical, Ne(r, zero) if op == 'nonzero' else _compared(op, r))
    two_roots = _square_root_compared(e, op) if c == 1 else None
    if two_roots is not None:
        # (two roots of real bases: sqrt(r) - sqrt(r + 1) < 0, of the ends of two intervals)
        return two_roots
    over = _over_real_denominator(rest) if c == 1 else None
    if over is not None:
        # an expression which is not known to be real over a real denominator (the root (-b + sqrt(d))/(2*a)
        # of a quadratic with the parameter in its leading coefficient, compared with the end of a
        # region): a number where the denominator is not zero, with the sign of the numerator where the
        # denominator is positive and the opposite one where it is negative (it was written on the real
        # and imaginary parts of the quotient)
        numerator, denominator = over
        defined = to_boolean(Ne(denominator, zero))
        if op in ('real', 'nonzero'):
            return and_(defined, sign_statement(numerator, op))
        turned = {'>': '<', '>=': '<=', '<': '>', '<=': '>='}[op]
        return or_(and_(_compared('>', denominator), sign_statement(numerator, op)),
                   and_(_compared('<', denominator), sign_statement(numerator, turned)))
    real = eq(_part(rest, True), zero)
    if op == 'real':
        return real
    return and_(real, Ne(rest, zero) if op == 'nonzero' else _compared(op, _part(rest, False)))


def root_equation(e: Expr) -> Optional[Boolean]:
    """``e = 0`` for ``e = k*w**(1/n) + d`` with real numbers ``k != 0``
    and ``d`` and a principal root of an expression ``w`` in the
    parameters, as an equation on ``w``: the principal root is the
    number ``t = -d/k`` exactly where ``t >= 0`` and ``w = t**n`` (it is
    no negative number), and the equation is written for the parameter
    where ``w`` is linear in one symbol with numbers for coefficients:
    ``Eq(a, 10 - 6*sqrt(3))`` for ``(-a)**(1/3) - (-1 + sqrt(3))``
    (the exceptional point of a value written with the cube root was
    left as ``Ne((-a)**(1/3), -1 + sqrt(3))``). ``None`` for another
    expression, or where the sign of ``t`` is not known.

    >>> from sympy_extras.core import Rational, Symbol, sqrt
    >>> from sympy_extras.solvers.solvers import root_equation
    >>> a = Symbol('a')
    >>> root_equation((-a)**Rational(1, 3) + 1 - sqrt(3))
    Eq(a, 10 - 6*sqrt(3))
    >>> root_equation(sqrt(a) + 1)
    False
    """
    terms = [_expr(t) for t in (e.args if isinstance(e, Add) else (e,))]
    roots = [(t, _root_term(t)) for t in terms]
    found = [(t, term) for t, term in roots if term is not None]
    if len(found) != 1:
        return None
    term, (_, k, w, n) = found[0]
    d = add(*[t for t in terms if t is not term])
    if d.free_symbols or d.is_real is not True:
        return None
    t = expand(-d/k)
    if t.is_negative is True:
        return false
    if t.is_nonnegative is not True:
        return None
    power = expand(pow(t, Integer(n)))
    symbols = [symbol for symbol in w.free_symbols if isinstance(symbol, Symbol)]
    if len(symbols) == 1 and len(w.free_symbols) == 1:
        coefficients = _coefficients(w, symbols[0])
        if coefficients is not None and not set(coefficients) - {0, 1} and 1 in coefficients \
                and not coefficients[1].free_symbols and not coefficients.get(0, _ZERO).free_symbols:
            return eq(symbols[0], expand((power - coefficients.get(0, _ZERO))/coefficients[1]))
    return eq(w, power)


def _log_compared(e: Expr, op: str) -> Optional[Boolean]:
    """``k*log(w) + d op 0`` (or "it is a real number", or "it is not
    zero") for a real number ``k`` of known sign, a real expression
    ``w`` and a real ``d``, as a statement on ``w``: the logarithm of a
    real number is a real number for ``w > 0`` only, and grows with
    ``w`` there, so that ``log(w) > t`` is ``w > exp(t)`` and ``log(w)
    < t`` is ``0 < w < exp(t)``; no value of the parameters makes an
    error of the core of these (``1 - log(r) > 0`` is one at a negative
    ``r``). ``None`` for another expression."""
    terms = [_expr(t) for t in (e.args if isinstance(e, Add) else (e,))]
    others = [t for t in terms if t.is_real is not True]
    if len(others) != 1:
        return None
    term = others[0]
    scaled = _without_real_factor(term)
    logarithm = term if scaled is None else scaled[1]
    if not isinstance(logarithm, Log):
        return None
    w = _expr(logarithm.args[0])
    rule: dict[Basic, Basic] = {logarithm: _ONE}
    k = _expr(term.xreplace(rule))
    negative = _known_sign(k)
    d = add(*[t for t in terms if t is not term])
    if w.is_real is not True or negative is None or term != k*logarithm or d.is_real is not True:
        return None
    positive = sign_statement(w, '>')
    if op == 'real':
        return positive
    bound = exp(expand(-d/k))
    if bound.is_real is not True:
        return None
    if op == 'nonzero':
        return and_(positive, to_boolean(Ne(w, bound)))
    if negative:
        op = {'>': '<', '>=': '<=', '<': '>', '<=': '>='}[op]
    compared = sign_statement(w - bound, op)
    return compared if op in ('>', '>=') else and_(positive, compared)


def _known_sign(c: Expr) -> Optional[bool]:
    """Whether the number ``c`` is negative, for a real number which the
    core knows to be positive or negative; ``None`` for another
    expression."""
    if c.free_symbols or c.is_real is not True:
        return None
    if c.is_positive is True:
        return False
    if c.is_negative is True:
        return True
    return None


def _without_real_factor(e: Expr) -> Optional[tuple[bool, Expr]]:
    """A product without its factors which are real numbers of a known
    sign, and whether their product is negative; ``None`` when there is
    no such factor (or nothing else)."""
    if not isinstance(e, Mul):
        return None
    negative = False
    rest: list[Expr] = []
    for factor_ in e.args:
        sign = _known_sign(_expr(factor_))
        if sign is None:
            rest.append(_expr(factor_))
        elif sign:
            negative = not negative
    if not rest or len(rest) == len(e.args):
        return None
    return negative, mul(*rest)


def _real_quotient(e: Expr) -> Optional[tuple[Expr, Expr]]:
    """The numerator and the denominator of ``e`` over a common
    denominator, when both are real for every value of their symbols
    and the denominator is not a number; ``None`` otherwise."""
    if not e.free_symbols or any(symbol.is_real is not True for symbol in e.free_symbols):
        return None
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator, denominator = fraction(together(e))
    if not denominator.free_symbols or numerator.is_real is not True or denominator.is_real is not True:
        return None
    return numerator, denominator


def _over_real_denominator(e: Expr) -> Optional[tuple[Expr, Expr]]:
    """The numerator and the denominator of ``e`` over a common
    denominator, for a denominator which is a polynomial in real symbols
    (not a number) and a numerator without a denominator of its own;
    ``None`` otherwise."""
    if not e.free_symbols or any(symbol.is_real is not True for symbol in e.free_symbols):
        return None
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator, denominator = fraction(together(e))
    symbols = sorted(denominator.free_symbols, key=lambda symbol: symbol.name)
    if not symbols or denominator.is_real is not True or not denominator.is_polynomial(*symbols):
        return None
    if fraction(together(numerator))[1] != _ONE:
        return None
    return numerator, denominator


def _root_term(term: Expr) -> Optional[tuple[bool, Expr, Expr, int]]:
    """A real number of known sign times a principal root ``w**(1/n)``:
    whether the number is negative, the number, ``w`` and ``n``;
    ``None`` for another term."""
    scaled = _without_real_factor(term)
    root = term if scaled is None else scaled[1]
    if not (isinstance(root, Pow) and isinstance(root.exp, Rational) and root.exp.p == 1 and root.exp.q > 1
            and isinstance(root.base, Expr) and root.free_symbols):
        return None
    rule: dict[Basic, Basic] = {root: _ONE}
    c = _expr(term.xreplace(rule))
    negative = _known_sign(c)
    if negative is None or term != c*root:
        return None
    return negative, c, root.base, root.exp.q


def _square_root_compared(e: Expr, op: str) -> Optional[Boolean]:
    """``c*w**(1/n) + d op 0`` for a real number ``c`` of known sign, a
    principal root (``sqrt(w)``, the cube root, ...) and a real ``d``
    (a number of known sign, or an expression in real parameters), as a
    statement on ``w``: the root is compared with ``t = -d/c``, and a
    principal root which is a real number is not negative (it is one
    for ``w >= 0`` only) and grows with ``w`` there, so that ``w**(1/n)
    > t`` is ``w >= 0`` for a negative ``t`` and ``w > t**n`` otherwise,
    and ``w**(1/n) < t`` is false for ``t <= 0`` and ``0 <= w < t**n``
    otherwise. Two roots of the same order with real bases, ``c*u**(1/n)
    + k*v**(1/n) op 0``, are compared by their ``n``-th powers where
    both are real numbers (and the sum is zero where both bases are
    negative and the terms cancel). ``None`` for another expression or
    another ``op``."""
    if not isinstance(e, Add) or op not in ('>', '>=', '<', '<='):
        return None
    flipped = {'>': '<', '>=': '<=', '<': '>', '<=': '>='}
    terms = [_expr(t) for t in e.args]
    # (the root beside a sum of several terms too: -sqrt(a) - a + 1 < 0, of the candidate -sqrt(a) under
    # the statement x < a - 1, was written on atan2(im(a), re(a))/2)
    roots = [(_root_term(t), add(*[o for o in terms if o is not t])) for t in terms]
    found = [(term, other) for term, other in roots if term is not None]
    if not found or len(found) > 2 or (len(found) == 2 and len(terms) != 2):
        return None
    if len(found) == 2:
        (negative, c, u, n), other = found[0]
        beside = found[1][0]
        v = beside[2]
        if beside[3] != n or u.is_real is not True or v.is_real is not True:
            return None
        if negative:
            op = flipped[op]
        k = beside[1]
        defined = and_(sign_statement(u, '>='), sign_statement(v, '>='))
        if not beside[0] ^ negative:
            # two terms of the same sign: a sum which is not negative
            if op == '>=':
                return defined
            if op == '>':
                return and_(defined, or_(sign_statement(u, '>'), sign_statement(v, '>')))
            if op == '<=':
                return and_(eq(u, _ZERO), eq(v, _ZERO))
            return false
        difference = expand(pow(c, Integer(n))*u - pow(-k if n % 2 else k, Integer(n))*v) if not negative \
            else expand(pow(-c if n % 2 else c, Integer(n))*u - pow(k, Integer(n))*v)
        compared = and_(defined, sign_statement(difference, op))
        if op in ('>=', '<=') and n == 2:
            # (two imaginary numbers which cancel)
            compared = or_(compared, and_(sign_statement(u, '<'), sign_statement(v, '<'), eq(difference, _ZERO)))
        elif op in ('>=', '<='):
            return None
        return compared
    (turned, c, w, n), d = found[0]
    if d.is_real is not True:
        return None
    if turned:
        op = flipped[op]
    t = expand(-d/c)
    power = expand(pow(t, Integer(n)))
    defined = sign_statement(w, '>=')
    if d.free_symbols:
        if t.is_real is not True:
            return None
        # (the sign of t = -d/c on d itself, of which the coefficients are those of the statement: a < 0
        # for sqrt(2)*a/2 < 0, which the conditions on one parameter with rational coefficients read)
        side = d if turned else -d
        if op in ('>', '>='):
            return and_(defined, or_(sign_statement(side, '<' if op == '>' else '<='), sign_statement(w - power, op)))
        return and_(defined, sign_statement(side, '>' if op == '<' else '>='), sign_statement(w - power, op))
    below = _known_sign(d)
    if below is None:
        return None
    # t = -d/c, of the sign opposite to that of d*c
    negative = below == turned
    if op in ('>', '>='):
        if negative:
            return defined
        return sign_statement(w - power, op)
    if negative:
        return false
    return and_(defined, sign_statement(w - power, op))


def real_root_form(v: Expr) -> Optional[tuple[Boolean, Expr]]:
    """Where a number times a principal root is a real number, and what
    it is there: for ``v = z*w**(1/n)`` with a number ``z`` which is not
    real and of which the ``n``-th power is a real number ``c`` (a root
    of unity times a real number: the candidates of ``x**n = w``), the
    condition on ``w`` under which ``v`` is real and ``v`` written in
    real terms under it.

    ``v**n = c*w`` is real for a real ``v``, so that ``w`` is real, and
    it is not positive (``w**(1/n)`` is positive for a positive ``w``
    and ``z`` is not real). For a negative ``w`` the principal root is
    ``(-w)**(1/n)*exp(I*pi/n)``, and ``u = z*exp(I*pi/n)`` is an
    ``n``-th root of the real number ``-c``: these have arguments which
    are multiples of ``pi/n``, so that a numerical value tells for sure
    whether ``u`` is real, and with which sign. The answer is ``(w <=
    0, s*abs(c)**(1/n)*(-w)**(1/n))`` when it is (``s`` the sign of
    ``u``), ``(Eq(w, 0), 0)`` otherwise. ``None`` for another form, or
    when ``z**n`` is not proved real.

    >>> from sympy_extras.core import I, Rational, Symbol, sqrt
    >>> from sympy_extras.solvers.solvers import real_root_form
    >>> a = Symbol('a', real=True)
    >>> real_root_form(-a**Rational(1, 3)/2 + sqrt(3)*I*a**Rational(1, 3)/2)
    (a <= 0, -(-a)**(1/3))
    >>> real_root_form(-a**Rational(1, 3)/2 - sqrt(3)*I*a**Rational(1, 3)/2)
    (Eq(a, 0), 0)
    """
    from sympy_extras._numeric import proved_zero, reliable_complex
    from sympy_extras.core.numbers import I, pi
    from sympy_extras.functions.elementary.complexes import im, re
    roots = [p for p in v.atoms(Pow)
             if isinstance(p, Pow) and isinstance(p.exp, Rational) and p.exp.q > 1 and p.free_symbols]
    if len(roots) != 1:
        return None
    root = roots[0]
    exponent, w = root.exp, root.base
    if not isinstance(exponent, Rational) or exponent.p != 1 or not isinstance(w, Expr):
        return None
    n = exponent.q
    rule: dict[Basic, Basic] = {root: _ONE}
    z = expand(_expr(v.xreplace(rule)))
    if z.free_symbols or z.is_real is True or expand(v - z*root) != _ZERO:
        return None
    c = expand(pow(z, Integer(n)))
    if c.is_real is not True:
        # (the fifth roots of unity in radicals: the power expands into nested roots)
        imaginary = expand(im(c))
        if not proved_zero(imaginary):
            return None
        c = expand(re(c))
    if c.is_real is not True or c.is_zero is not False:
        return None
    digits = 30
    turned = reliable_complex(z*exp(I*pi/n), digits)
    plain = reliable_complex(z, digits)
    if turned is None or plain is None or abs(plain) == 0:
        return None
    # the arguments of the n-th roots of a real number are multiples of pi/n
    gap = abs(plain)*math.sin(math.pi/n)/4
    if abs(plain.imag) < gap:
        # z is real, in a form which does not show it
        return None
    if abs(turned.imag) > gap:
        return eq(w, _ZERO), _ZERO
    modulus = pow(c if c.is_positive is True else -c, Rational(1, n))
    if c.is_positive is not True and c.is_negative is not True:
        return None
    return sign_statement(w, '<='), (modulus if turned.real > 0 else -modulus)*pow(-w, Rational(1, n))


def _sign_beside_a_root(e: Expr, op: str) -> Truth:
    """Whether ``e op 0`` for a sum ``e`` of real terms and of a
    rational multiple of one root, where the root is a real number: it
    is a nonnegative one then (positive under a negative exponent), and
    the core decides with a symbol of that sign in its place; ``None``
    when it does not."""
    rule: dict[Basic, Basic] = {}
    for term in (e.args if isinstance(e, Add) else (e,)):
        if not isinstance(term, Expr) or term.is_real is True:
            continue
        rest = term.as_coeff_Mul()[1]
        scaled = _without_real_factor(term)
        if scaled is not None:
            rest = scaled[1]
        if not isinstance(rest, Pow) or not isinstance(rest.exp, Rational) or rule:
            return None
        rule[rest] = Dummy('root', nonnegative=True) if rest.exp.p > 0 else Dummy('root', positive=True)
    if not rule:
        return None
    signed = as_expr(e._xreplace_evaluated(rule))
    return {'>': signed.is_positive, '>=': signed.is_nonnegative, '<': signed.is_negative,
            '<=': signed.is_nonpositive, 'nonzero': signed.is_nonzero}[op]


def _principal_sector(u: Expr, m: int) -> Boolean:
    """The condition on ``u`` of ``(u**m)**(1/m) = u``: ``u`` is zero or
    ``-pi/m < arg(u) <= pi/m`` (``u >= 0`` for a real ``u``), written on
    what a positive factor multiplies and on the base of a reciprocal."""
    from sympy_extras.core.numbers import pi
    from sympy_extras.functions.elementary.complexes import arg
    if u.is_real is True:
        return _nonnegative(u)
    c, rest = u.as_coeff_Mul()
    bound = pi/m
    if isinstance(rest, Pow) and rest.exp == Integer(-1) and isinstance(rest.base, Expr):
        # c/s is not zero, and its argument is the opposite of that of s/c off the negative numbers
        s = rest.base if c.is_positive is True else -rest.base
        return and_(-bound <= arg(s), arg(s) < bound)
    if c.is_positive is True:
        u = rest
    return or_(eq(rest, _ZERO), and_(-bound < arg(u), arg(u) <= bound))


def _structural_root(base: Expr, m: int) -> Optional[Expr]:
    """``u`` with ``base = u**m`` read on the form of ``base``: a power
    with an exponent which ``m`` divides, a rational number which is an
    ``m``-th power, a product of them."""
    if isinstance(base, Pow) and isinstance(base.exp, Integer) and base.exp.p % m == 0 \
            and isinstance(base.base, Expr):
        return pow(base.base, Integer(base.exp.p//m))
    if isinstance(base, Rational):
        if base.is_positive is True:
            root = pow(base, Rational(1, m))
            return root if isinstance(root, Rational) else None
        if base.is_negative is True and m % 2 == 1:
            root = pow(-base, Rational(1, m))
            return -root if isinstance(root, Rational) else None
        return None
    if isinstance(base, Mul):
        roots: list[Expr] = []
        for factor_ in base.args:
            root_ = _structural_root(_expr(factor_), m)
            if root_ is None:
                return None
            roots.append(root_)
        return mul(*roots)
    return None


def _lambert_argument(argument: Expr) -> Optional[Expr]:
    """``u`` with ``argument = u*exp(u)``."""
    if not isinstance(argument, Mul):
        return None
    for m in argument.args:
        if isinstance(m, Exp):
            u = _expr(m.args[0])
            if argument/m == u:
                return u
    return None


#: a value which a node ``g(h(u))`` takes, with the condition under which it takes it
Collapse = tuple[Expr, Boolean]


def _collapses(node: Expr) -> tuple[list[Collapse], bool]:
    """The values of an inverse function applied to its function, each
    with the condition under which the node has this value:
    ``log(exp(u))`` is ``u`` for ``-pi < im(u) <= pi``, ``asin(sin(u))``
    is ``u`` in the range of the arcsine, ``sqrt(u**2)`` is ``u`` or
    ``-u``, ``Abs(u)`` is ``u`` or ``-u``; none for another node. A
    condition which is not written in a natural form is the statement
    itself, ``Eq(node, u)`` (``(u**(1/p))**p = u``).

    The second item tells whether the values are all the values of the
    node: one of the conditions holds at every value of the parameters
    (``sqrt(u**2)`` is ``u`` or ``-u``; ``log(exp(u))`` is ``u`` or
    another number, which is not listed)."""
    from sympy_extras.functions.elementary.complexes import Abs
    if isinstance(node, Log) and len(node.args) == 1:
        inner = node.args[0]
        if isinstance(inner, Exp):
            u = _expr(inner.args[0])
            if _in_the_strip(u):
                # (the values of the logarithm and of the principal branch of W are in the strip)
                return [(u, true)], True
            from sympy_extras.core.numbers import pi
            j = _part(u, True)
            return [(u, and_(-pi < j, j <= pi))], False
        return [], False
    if len(node.args) == 1:
        # a function of its inverse function is the argument, wherever it is defined
        argument = node.args[0]
        for outer, function, _ in _inverse_pairs():
            if isinstance(node, function) and isinstance(argument, outer) and len(argument.args) == 1:
                return [(_expr(argument.args[0]), true)], True
    if isinstance(node, LambertW):
        if len(node.args) != 1:
            return [], False
        u_ = _lambert_argument(_expr(node.args[0]))
        if u_ is None:
            return [], False
        return [(u_, u_ >= -_ONE if u_.is_real is True else eq(node, u_))], False
    if isinstance(node, Mul):
        # W(z)*exp(W(z)) is z
        for lambert in node.args:
            if isinstance(lambert, LambertW) and len(lambert.args) == 1 and Exp(lambert) in node.args:
                rest = [_expr(t) for t in node.args if t != lambert and t != Exp(lambert)]
                if len(rest) == len(node.args) - 2:
                    return [(mul(_expr(lambert.args[0]), *rest), true)], True
        return [], False
    if isinstance(node, Abs):
        u = _expr(node.args[0])
        if u.is_real is True:
            return [(u, u >= _ZERO), (-u, u <= _ZERO)], True
        r, j = _part(u, False), _part(u, True)
        return [(u, and_(eq(j, _ZERO), r >= _ZERO)), (-u, and_(eq(j, _ZERO), r <= _ZERO))], False
    inverted = _inverted_function(node)
    if inverted is not None:
        if len(node.args) != 1:
            return [], False
        inside = node.args[0]
        if isinstance(inside, inverted[0]) and len(inside.args) == 1:
            u = _expr(inside.args[0])
            written = _principal_range(inverted[1], u)
            values_: list[Collapse] = [(u, written if written is not None else eq(node, u))]
            if inverted[1] in ('acos', 'asec', 'acosh', 'asech'):
                # an even function: its inverse gives -u where -u is in the range
                opposite = _principal_range(inverted[1], -u)
                values_.append((-u, opposite if opposite is not None else eq(node, -u)))
            return values_, False
        if isinstance(inside, Add):
            # the argument written as the function it is: atan(sqrt(3)*(-sqrt(3)*tan(u) - 1)/3 + sqrt(3)/3)
            expanded = expand(inside)
            if expanded != inside and not isinstance(expanded, Add):
                return [(_expr(node._xreplace_evaluated({inside: expanded})), true)], True
        return [], False
    if isinstance(node, Pow) and isinstance(node.base, Expr) and isinstance(node.exp, Expr):
        base, e = node.base, node.exp
        if isinstance(e, Integer):
            return [], False
        if isinstance(base, Exp) and _in_the_strip(_expr(base.args[0])):
            # exp(u)**e is exp(e*log(exp(u))), and log(exp(u)) is u for a u in the strip
            return [(exp(_expr(base.args[0])*e), true)], True
        if isinstance(e, Rational):
            m = int(e.q)
            root = _structural_root(base, m)
            if root is None:
                return [], False
            values: list[Collapse] = [(pow(root, Integer(e.p)), _principal_sector(root, m))]
            if m % 2 == 0:
                values.append((pow(-root, Integer(e.p)), _principal_sector(-root, m)))
            # (a square root of u**2 is u or -u; a fourth root of u**4 may be I*u too)
            return values, m == 2
        if isinstance(base, Pow) and isinstance(base.base, Expr) and isinstance(base.exp, Expr):
            # (u**q)**(k/q) is u**k for an integer k where (u**q)**(1/q) is u
            k = base.exp*e
            if isinstance(k, Integer) and k != _ZERO:
                return [(pow(base.base, k), eq(pow(base, _ONE/base.exp), base.base))], False
        exponent = e*log(base)
        if isinstance(exponent, Log) and e.has(Log):
            # b**(log(z)/log(b)) is z
            return [(_expr(exponent.args[0]), true)], True
    return [], False


def _in_the_strip(u: Expr) -> bool:
    """Whether ``u`` is a value of the logarithm or of the principal
    branch of Lambert's function: ``-pi < im(u) <= pi``, and
    ``log(exp(u))`` is ``u``."""
    return isinstance(u, Log) or (isinstance(u, LambertW) and len(u.args) == 1)


def _innermost_collapse(e: Basic) -> Optional[tuple[Expr, list[Collapse], bool]]:
    """The first node of ``e``, the arguments before the node, which
    :func:`_collapses` gives values for, with them."""
    for a in e.args:
        found = _innermost_collapse(a)
        if found is not None:
            return found
    if isinstance(e, Expr):
        values, exhaustive = _collapses(e)
        if values:
            return e, values, exhaustive
    return None


def _forced_value(residual: Expr, w: Symbol) -> Optional[Expr]:
    """``E`` such that ``residual = 0`` implies ``w = E``, for a
    residual which is an injective function of ``w``: ``w`` under sums
    and products with terms and nonzero numbers free of it, under
    reciprocals and roots, logarithms, inverse trigonometric and
    hyperbolic functions and Lambert's function, each of which a
    function undoes (``sin(asin(z))`` is ``z`` for every ``z``); a factor
    with parameters is divided by where the other side is not zero.
    ``None`` for another residual (``w**2 - a``: two values of ``w``)."""
    lhs: Expr = residual
    r: Expr = _ZERO
    for _ in range(50):
        if lhs == w:
            return r
        if isinstance(lhs, Add):
            independent, dependent = lhs.as_independent(w, as_Add=True)
            if independent == _ZERO:
                return None
            lhs, r = dependent, r - independent
            continue
        if isinstance(lhs, Mul):
            independent, dependent = lhs.as_independent(w, as_Add=False)
            if independent == _ONE:
                return None
            # (a product which is not zero has no zero factor: a*w = 1 gives w = 1/a)
            if r.is_zero is not False and (not independent.is_number or independent.is_zero is not False
                                           or independent.is_finite is not True):
                return None
            lhs, r = dependent, r/independent
            continue
        if isinstance(lhs, Pow) and isinstance(lhs.base, Expr) and isinstance(lhs.exp, Rational):
            e = lhs.exp
            if abs(e.p) != 1 or (e.q == 1 and e.p == 1):
                return None
            # w**(1/n) = r gives w = r**n, and 1/w = r gives w = 1/r
            lhs, r = lhs.base, pow(r, _ONE/e)
            continue
        if isinstance(lhs, Log) and len(lhs.args) == 1:
            lhs, r = _expr(lhs.args[0]), exp(r)
            continue
        if isinstance(lhs, LambertW) and len(lhs.args) == 1:
            lhs, r = _expr(lhs.args[0]), r*exp(r)
            continue
        if _inverted_function(lhs) is not None and len(lhs.args) == 1:
            function = _inverse(lhs)
            if function is None:
                return None
            lhs, r = _expr(lhs.args[0]), function(r)
            continue
        return None
    return None


def _proved_zero(residual: Expr) -> bool:
    """Whether the residual is zero for every value of its symbols:
    structurally, after ``cancel`` or after ``simplify``."""
    if zero_truth(residual) is True:
        return True
    from sympy_extras.simplify.simplify import simplify
    try:
        simplified = attempt(lambda: simplify(residual), settings.timeout, native=True)
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    return simplified is not None and simplified == _ZERO


def _vanishing(residual: Expr) -> Boolean:
    """The exact statement that the residual vanishes, where it is
    defined: ``false`` for a numerator which is a number or which the
    assumptions prove not to be zero, ``Eq(s, 0)`` for a numerator which
    is a number times powers of symbols, ``Eq(numerator, 0)`` otherwise."""
    from sympy_extras.core.logic import false
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    try:
        numerator = fraction(together(residual))[0]
    except (TypeError, ValueError, ZeroDivisionError):
        return eq(residual, _ZERO)
    if numerator == _ZERO:
        return true
    if numerator.is_zero is False:
        return false
    c, rest = numerator.as_coeff_Mul()
    symbols: list[Symbol] = []
    for factor_ in (rest.args if isinstance(rest, Mul) else (rest,)):
        base = factor_.base if isinstance(factor_, Pow) and isinstance(factor_.exp, Integer) \
            and factor_.exp.p > 0 else factor_
        if not isinstance(base, Symbol):
            return eq(rest, _ZERO)
        symbols.append(base)
    return or_(*[eq(t, _ZERO) for t in symbols])


def _at_isolated_zero(disjunct: Boolean, statement: Boolean, others: Boolean, root: Optional[Expr]) -> Boolean:
    """The disjunct ``condition & Eq(s, 0)`` of a zero condition at the
    isolated value ``s = 0`` of a parameter: ``false`` where the other
    disjuncts hold at ``s = 0`` already, where the condition fails there
    or where the root is not defined there; the disjunct otherwise."""
    from sympy_extras.core.logic import false
    from sympy_extras.core.numbers import nan
    from sympy_extras.core.relational import Eq
    if not isinstance(statement, Eq) or not isinstance(statement.lhs, Symbol) or statement.rhs != _ZERO:
        return disjunct
    point: dict[Basic, Basic] = {statement.lhs: _ZERO}
    if root is not None:
        try:
            at_zero = _expr(root.subs(point))
        except (TypeError, ValueError, ZeroDivisionError):
            return false
        if at_zero.is_finite is False or at_zero == nan:
            return false
    try:
        if isinstance(others.subs(point), BooleanTrue) or isinstance(disjunct.subs(point), BooleanFalse):
            return false
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return disjunct


def _zero_condition(residual: Expr, depth: int = 0, root: Optional[Expr] = None) -> Optional[tuple[Boolean, bool]]:
    """A condition on the parameters under which ``residual`` is zero,
    derived exactly, and whether it is the exact one: the inverse
    functions applied to their functions are replaced by their values
    (:func:`_collapses`), innermost first, and the conditions of the
    replacements which leave a zero are gathered. ``None`` when no
    replacement leaves a zero.

    The condition is sufficient. It is proved to be necessary too (the
    second item) in two cases, at each replaced node: the residual is an
    injective function of the node which vanishes only at the value
    replaced (:func:`_forced_value`: ``log(exp(a)) - a`` vanishes only
    where ``log(exp(a))`` is ``a``); or the values replaced are all the
    values of the node (``sqrt(a**2)`` is ``a`` or ``-a``), and the
    residual left by each of them is decided, the statement that it
    vanishes added where it is not identically zero (``-2*a`` at
    ``a = 0``). Otherwise the residual may vanish at more values (an
    inner function off its range which an outer one undoes), and the
    caller adds the statement of the residual itself. ``root`` is the
    root the residual is that of: no isolated value at which it is not
    defined is added."""
    from sympy_extras.core.logic import false
    if residual == _ZERO:
        return true, True
    if depth > 6:
        return None
    found = _innermost_collapse(residual)
    if found is None:
        if _proved_zero(residual):
            return true, True
        if residual.is_zero is False:
            return false, True
        return None
    node, values, exhaustive = found
    replaced: list[tuple[Expr, Boolean, Optional[Expr], Optional[tuple[Boolean, bool]]]] = []
    for value, condition in values:
        if isinstance(condition, BooleanFalse):
            continue
        try:
            left: Optional[Expr] = _expr(residual._xreplace_evaluated({node: value}))
        except (TypeError, ValueError, ZeroDivisionError):
            left = None
        replaced.append((value, condition, left, None if left is None else _zero_condition(left, depth + 1, root)))
    w = Dummy('w')
    try:
        forced = _forced_value(_expr(residual._xreplace_evaluated({node: w})), w)
    except (TypeError, ValueError, ZeroDivisionError):
        forced = None
    if forced is not None:
        for value, condition, left, rest in replaced:
            if rest is not None and not isinstance(rest[0], BooleanFalse) and zero_truth(forced - value) is True:
                # the residual vanishes only where the node has this value
                return and_(condition, rest[0]), rest[1]
    alternatives: list[Boolean] = []
    isolated: list[tuple[Boolean, Boolean]] = []
    exact = exhaustive
    for value, condition, left, rest in replaced:
        if rest is None:
            if left is None:
                exact = False
            elif exhaustive:
                statement = _vanishing(left)
                if not isinstance(statement, BooleanFalse):
                    isolated.append((and_(condition, statement), statement))
            continue
        if isinstance(rest[0], BooleanFalse):
            exact = exact and rest[1]
            continue
        alternatives.append(and_(condition, rest[0]))
        exact = exact and rest[1]
    others = or_(*alternatives) if alternatives else false
    for disjunct, statement in isolated:
        kept = _at_isolated_zero(disjunct, statement, others, root)
        if not isinstance(kept, BooleanFalse):
            alternatives.append(kept)
    if not alternatives:
        return (false, True) if exact else None
    return or_(*alternatives), exact


def _strict_where_undefined(condition: Boolean, v: Expr) -> Boolean:
    """The condition with ``s >= 0`` and ``s <= 0`` made strict for a
    symbol ``s`` at whose zero the root ``v`` is not defined (``r > 0``
    for the root ``r**(-2)``: at ``r = 0`` there is none)."""
    from sympy_extras.core.numbers import nan
    from sympy_extras.core.relational import Ge, Le, Relational
    rule: dict[Basic, Basic] = {}
    for relation in condition.atoms(Relational):
        if not isinstance(relation, (Ge, Le)) or relation.rhs != _ZERO or not isinstance(relation.lhs, Symbol):
            continue
        try:
            at_zero = _subs(v, relation.lhs, _ZERO)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if at_zero.is_finite is False or at_zero == nan:
            rule[relation] = relation.lhs > _ZERO if isinstance(relation, Ge) else relation.lhs < _ZERO
    if not rule:
        return condition
    return to_boolean(condition._xreplace_evaluated(rule))


def _residual_statement(residual: Expr) -> Boolean:
    """``Eq(residual, 0)`` without the denominator and the rational
    factor of the residual."""
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator = fraction(together(residual))[0]
    c, rest = numerator.as_coeff_Mul()
    return eq(rest if c != _ZERO and rest.free_symbols else numerator, _ZERO)


def _under_its_condition(f: Expr, x: Symbol, v: Expr, recovered: bool = False) -> Optional[Expr]:
    """A root with parameters which is a root for some values of the
    parameters only, as the case ``Piecewise((v, condition), (nan,
    True))``; the root itself when it is proved to hold for every value,
    ``None`` when its condition is false. ``recovered`` is for a
    candidate which positive values of the symbols refute: it is
    returned as a case only (``None`` otherwise).

    Inverting ``log``, an inverse trigonometric or hyperbolic function,
    Lambert's function, an absolute value or a power with an exponent
    which is no integer is no equivalence: ``exp(a)`` solves ``log(x) =
    a`` where ``log(exp(a)) = a`` only, ``a**(-2)`` solves ``1 -
    a*sqrt(x) = 0`` where ``a*sqrt(a**(-2)) = 1`` only, and SymPy's
    ``checksol`` with ``posify`` keeps them for every ``a``
    (sympy/sympy#31275 V261). The equations without these functions of
    the unknown are not looked at (:func:`_has_branch_of`).

    Nothing is decided by values of the parameters: the condition is the
    one derived from the residual (:func:`_zero_condition`) where it is
    proved to be the exact one; where it is only sufficient, the
    statement ``Eq(residual, 0)`` is added to it as an alternative; and
    a root whose residual is neither proved zero nor given a condition
    holds where ``Eq(residual, 0)`` does, which is what its case says.
    (Sample values of the parameters used to decide these: a root which
    none of twenty refuted came without a condition, a condition which
    they agreed with came as the exact one, and a recovered candidate
    which none satisfied was dropped, as ``x + (x**(1/3) + x)**(5/2)``
    for ``sqrt(x**(1/3) + x) + (x - y)**(1/5) = 0``, a root at
    ``x = 0``.)"""
    from sympy_extras.core.numbers import nan
    from sympy_extras.functions.elementary.piecewise import Piecewise
    unconditional = None if recovered else v
    if not v.free_symbols or v.has(Piecewise) or not _has_branch_of(f, x):
        return unconditional
    try:
        residual = _subs(f, x, v)
    except (TypeError, ValueError, ZeroDivisionError):
        return unconditional
    if x in residual.free_symbols or zero_truth(residual) is True:
        return unconditional
    # radicals: the values of the radicals at the root, each the principal one (exact; gaps round, task SR:
    # sqrt(x) - x + a had the residual itself for the condition of its roots)
    radical = radical_condition(f, x, v)
    derived = (radical, True) if radical is not None else _zero_condition(residual, 0, v)
    condition: Boolean
    if derived is None:
        condition = _residual_statement(residual)
    elif derived[1] or isinstance(derived[0], BooleanTrue):
        condition = derived[0]
    else:
        # (sufficient only: the root may hold at more values, which the residual states)
        statement = _residual_statement(residual)
        condition = statement if isinstance(derived[0], BooleanFalse) else or_(derived[0], statement)
    if isinstance(condition, BooleanTrue):
        return unconditional
    if isinstance(condition, BooleanFalse):
        return None
    return Piecewise((v, _strict_where_undefined(condition, v)), (nan, True))


# ---------------------------------------------------------------------------
# systems

Solution = dict[Symbol, Expr]


def _unknowns_in(e: Expr, unknowns: Sequence[Symbol]) -> list[Symbol]:
    return [u for u in unknowns if e.has(u)]


def _choice(equations: list[Expr], unknowns: list[Symbol]) -> Optional[tuple[int, Symbol, dict[int, Expr]]]:
    """The equation and the unknown to solve for: an equation polynomial
    in an unknown of the lowest degree, the leading coefficients free of
    the other unknowns preferred."""
    best: Optional[tuple[tuple[int, int, int], int, Symbol, dict[int, Expr]]] = None
    for i, e in enumerate(equations):
        present = _unknowns_in(e, unknowns)
        for u in present:
            coefficients = _coefficients(e, u)
            if not coefficients or any(c.has(u) for c in coefficients.values()):
                continue
            degree = max(coefficients)
            if degree < 1:
                continue
            lead = coefficients[degree]
            if not _unknowns_in(lead, unknowns) and vanishes(lead) is None:
                # (a leading coefficient which may be zero: no division by it, sympy/sympy#32176 SL5)
                continue
            constrained = 1 if any(lead.has(v) for v in present) else 0
            key = (constrained, degree, len(present))
            if best is None or key < best[0]:
                best = (key, i, u, coefficients)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _numerators(equations: Sequence[Expr]) -> list[Expr]:
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    result: list[Expr] = []
    for e in equations:
        e = poles_as_zeros(e, [x for x in e.free_symbols if isinstance(x, Symbol)])
        n = expand(fraction(together(e))[0])
        if n != _ZERO and n not in result:
            result.append(n)
    return result


def _float_digits(equations: Sequence[Expr]) -> Optional[int]:
    """The largest precision, in decimal digits, of the floats of the
    equations, ``None`` without floats."""
    digits: Optional[int] = None
    for e in equations:
        for atom in e.atoms(Float):
            if isinstance(atom, Float) and (digits is None or atom.dps > digits):
                digits = atom.dps
    return digits


def _without_floats(e: Expr) -> Expr:
    """The expression with every float replaced by the rational number it
    stores."""
    rule: dict[Basic, Basic] = {atom: number_from_fraction(atom.as_fraction())
                                for atom in e.atoms(Float) if isinstance(atom, Float)}
    return _expr(e.xreplace(rule)) if rule else e


def _nonzero_constant(e: Expr, unknowns: Sequence[Symbol]) -> bool:
    return not _unknowns_in(e, unknowns) and e != _ZERO


def _nested_root(e: Expr) -> bool:
    """Whether ``e`` has a rational power of a base with a rational power."""
    return any(isinstance(p, Pow) and isinstance(p.exp, Rational) and not isinstance(p.exp, Integer)
               and any(isinstance(q, Pow) and isinstance(q.exp, Rational) and not isinstance(q.exp, Integer)
                       for q in p.base.atoms(Pow))
               for p in e.atoms(Pow))


def _denested(v: Expr) -> Expr:
    """A number with nested square roots, which a value of an unknown of a
    system becomes by substitution, denested where this removes every
    nesting (``1 - sqrt(3/2 - sqrt(5)/2)`` is ``3/2 - sqrt(5)/2``, gaps
    round, task SR: the roots of nested radical equations made the
    substitution method solve ``[sqrt(x) + y - 1, sqrt(y) + x - 1]`` with
    that form); ``v`` otherwise."""
    if v.free_symbols or not _nested_root(v):
        return v
    from sympy_extras.simplify.sqrtdenest import sqrtdenest
    w = attempt(lambda: expand(sqrtdenest(v)), settings.timeout, native=True)
    return w if w is not None and not _nested_root(w) and vanishes(w - v) is True else v


def _substitute(equations: list[Expr], u: Symbol, value: Expr) -> list[Expr]:
    from sympy_extras.polys.polytools import cancel
    replaced: list[Expr] = []
    for e in equations:
        r = _subs(e, u, value)
        r = cancel(r) if not r.has(Application) else r
        replaced.append(r)
    return _numerators(replaced)


def _without_vanishing_terms(e: Expr, unknowns: Sequence[Symbol]) -> Expr:
    """``e`` without its terms in the unknowns whose coefficients are zero
    without being written 0 (:func:`~sympy_extras._numeric.vanishes`):
    ``(2*sin(1)*cos(1) - sin(2))*y + 1 - sin(1)`` is ``1 - sin(1)``, an
    equation without solution, and ``(sin(a)**2 + cos(a)**2 - 1)*y`` is
    ``0``, which holds for every ``y`` (sympy/sympy#32176 SL5: these were
    solved for ``y``, dividing by zero)."""
    for u in unknowns:
        if not e.has(u):
            continue
        coefficients = _coefficients(e, u)
        if coefficients is None:
            continue
        rebuilt = add(*[c*pow(u, Integer(k)) for k, c in coefficients.items()])
        if rebuilt != e:
            e = _expr(expand(rebuilt))
    return e


def _branches(equations: list[Expr], unknowns: list[Symbol], depth: int, out: list[Solution],
              principal: bool = False) -> bool:
    """Solve by substitution, appending the solutions (in the unknowns
    solved, in terms of the free ones) to ``out``; ``False`` when an
    equation cannot be solved."""
    if depth > 3*len(unknowns) + 6 or len(out) > 200:
        return False
    if any(_pole_value(e) for e in equations):
        return True    # inconsistent: an equation is nan or infinite after the substitution
    equations = [_without_vanishing_terms(e, unknowns) for e in _numerators(equations)]
    # an equation left without unknowns is a number which no expansion may write 0 (a cube root of a
    # radical substituted into the remaining equation of a triangular system); the zero test decides:
    # refuted, the branch is inconsistent, otherwise the equation holds or is left to the final check.
    # One with parameters holds for some values of them only: inconsistent for generic ones, unless it is
    # zero for every value of them without being written 0 (sin(a)**2 + cos(a)**2 - 1, sympy/sympy#32176
    # SL5: it holds), or this is not told (then the system is not solved)
    for e in equations:
        if not _nonzero_constant(e, unknowns):
            continue
        zero = zero_truth(e) if e.is_number else vanishes(e)
        if zero is False:
            return True    # inconsistent
        if zero is None and not e.is_number:
            return False
    equations = [e for e in equations if _unknowns_in(e, unknowns)]
    if not equations:
        out.append({})
        return True
    choice = _choice(equations, unknowns)
    if choice is None:
        if any(_coefficients(e, u) is not None for e in equations for u in _unknowns_in(e, unknowns)):
            return False   # (polynomial in an unknown, with a leading coefficient which may be zero)
        return _transcendental_branches(equations, unknowns, depth, out, principal)
    index, u, coefficients = choice
    e = equations[index]
    others = equations[:index] + equations[index + 1:]
    degree = max(coefficients)
    lead = coefficients[degree]
    remaining = [v for v in unknowns if v != u]
    values = solve_equation(e, u, lead_cases=False) if degree > 2 or lead.has(Application) else _solve_low(coefficients, u)
    if values is None:
        return False
    complete = True
    for value in values:
        sub: list[Solution] = []
        if not _branches(_substitute(others, u, value), remaining, depth + 1, sub, principal):
            complete = False
            continue
        for s in sub:
            v = value
            for w, wv in s.items():
                v = _subs(v, w, wv)
            from sympy_extras.polys.polytools import cancel
            v = cancel(v) if not v.has(Application) else v
            v = _denested(v) if s else v
            solution = dict(s)
            solution[u] = v
            out.append(solution)
    if _unknowns_in(lead, unknowns):
        # the branch where the leading coefficient vanishes
        sub_: list[Solution] = []
        if _branches(others + [lead, add(*[c*pow(u, Integer(k)) for k, c in coefficients.items() if k != degree])],
                     unknowns, depth + 1, sub_, principal):
            out.extend(sub_)
        else:
            complete = False
    return complete


def _transcendental_branches(equations: list[Expr], unknowns: list[Symbol], depth: int, out: list[Solution],
                             principal: bool) -> bool:
    """Solve by substitution when no equation is a polynomial in an
    unknown: an equation in one unknown whose solutions over the complex
    numbers are a finite set (all of them, by ``solveset``), or, with
    ``principal``, an equation solved for one of its unknowns by
    :func:`solve_equation` (the principal values only). ``False`` when no
    equation is solved."""
    from sympy_extras.polys.polytools import cancel
    from sympy_extras.sets.fancysets import Complexes
    from sympy_extras.sets.sets import EmptySetClass, FiniteSet
    from .solveset import solveset
    order = sorted(range(len(equations)), key=lambda i: len(_unknowns_in(equations[i], unknowns)))
    for index in order:
        e = equations[index]
        present = _unknowns_in(e, unknowns)
        for u in present:
            values: Optional[list[Expr]] = None
            if len(present) == 1:
                found = attempt(lambda: solveset(e, u, Complexes), settings.timeout, native=True)
                if isinstance(found, FiniteSet):
                    values = list(found.elements)
                elif isinstance(found, EmptySetClass) and e.free_symbols == {u}:
                    values = []
            if values is None and principal:
                values = attempt(lambda: solve_equation(e, u, cases=False, lead_cases=False), settings.timeout,
                                 native=True)
                if values is not None and (not values or any(v.has(u) for v in values)):
                    values = None
            if values is None:
                continue
            others = equations[:index] + equations[index + 1:]
            remaining = [v for v in unknowns if v != u]
            complete = True
            for value in values:
                sub: list[Solution] = []
                if not _branches(_substitute(others, u, value), remaining, depth + 1, sub, principal):
                    complete = False
                    continue
                for solved in sub:
                    v = value
                    for w, wv in solved.items():
                        v = _subs(v, w, wv)
                    solution = dict(solved)
                    solution[u] = cancel(v) if not v.has(Application) else v
                    out.append(solution)
            return complete
    return False


def _solve_low(coefficients: dict[int, Expr], u: Symbol) -> Optional[list[Expr]]:
    """The roots of a polynomial of degree one or two with the leading
    coefficient assumed nonzero."""
    from sympy_extras.core.power import sqrt
    from sympy_extras.polys.polytools import cancel
    degree = max(coefficients)
    c = [coefficients.get(k, _ZERO) for k in range(degree, -1, -1)]
    if degree == 1:
        return [cancel(-c[1]/c[0])]
    if degree == 2:
        a, b, c0 = c
        if b == _ZERO:
            r = sqrt(cancel(-c0/a))
            return _distinct([-r, r])
        d = sqrt(cancel(b**2 - 4*a*c0))
        return _distinct([cancel(-b/(2*a)) - d/(2*a), cancel(-b/(2*a)) + d/(2*a)])
    return solve_equation(add(*[ci*pow(u, Integer(k)) for k, ci in coefficients.items()]), u, lead_cases=False)


def _verified(solution: Solution, equations: Sequence[Expr]) -> bool:
    """Whether a solution is not refuted by substitution into the
    equations."""
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    rule: dict[Basic, Basic] = {k: v for k, v in solution.items()}
    for e in equations:
        if zero_truth(_expr(e.subs(rule))) is False:
            return False
        # a point where a denominator vanishes is no solution, even when the numerator does too
        # ((2, -2) of (-2*x*y - 4*x)/(x - 2) = 0)
        denominator = fraction(together(e))[1]
        if denominator.free_symbols and zero_truth(_expr(denominator.subs(rule))) is True:
            return False
    return True


def _has_denominator(e: Expr) -> bool:
    """Whether ``e`` has a denominator with symbols."""
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    return bool(fraction(together(e))[1].free_symbols)


def _groebner(equations: list[Expr], unknowns: list[Symbol]) -> Optional[list[Expr]]:
    """The reduced lexicographic Gröbner basis of polynomial equations
    with rational coefficients and no other symbol (as SymPy's ``solve``
    computes for a polynomial system), ``None`` for the other systems or
    when it is not computed in time."""
    from fractions import Fraction
    from sympy_extras.polys.domains import QQ
    from sympy_extras.polys.ideals import Ideal
    from sympy_extras.polys.orderings import grevlex, lex
    if not equations or any(e.free_symbols - set(unknowns) for e in equations):
        return None
    if any(e.is_polynomial(*unknowns) is not True for e in equations):
        return None

    def basis() -> list[Expr]:
        ideal: Ideal[Fraction] = Ideal(equations, *unknowns, domain=QQ, order=lex)
        # the inconsistent systems by the cheaper graded basis first
        graded = ideal.groebner_basis(grevlex)
        if any(not any(g.LM) for g in graded):
            return [Integer(1)]
        return [ideal.to_expr(g) for g in ideal.groebner_basis()]
    return attempt(basis, settings.timeout, native=True)


def _shape_solutions(basis: list[Expr], unknowns: list[Symbol]) -> Optional[list[Solution]]:
    """The solutions of a reduced lexicographic Gröbner basis with
    rational coefficients in shape position, ``[u_1 - p_1(v), ...,
    u_k - p_k(v), q(v)]`` with ``v`` the last unknown, when ``q`` has an
    irreducible factor of degree three or more: for each root ``r`` of
    each irreducible factor ``q_j`` of ``q``, ``v = r`` and ``u_i`` the
    remainder of ``p_i`` by ``q_j`` at ``r``, a polynomial of degree less
    than that of ``q_j`` in ``r`` (the shape lemma). These are the
    solutions, each once, by construction: nothing is substituted back
    and nothing checked (the bug: the general system of two quadrics
    ``[3*x**2 + 4*x*y - 3*x - 5*y**2 + 2, 4*x**2 - 5*x*y + 4*x + 5*y**2 +
    5*y + 2]`` took more than ten minutes, all of them in the
    cancellation of the quartic's roots in radicals substituted into the
    cubic ``p_1``, which the substitution and the zero tests of the
    solutions repeated). ``None`` for a basis of another form, or one
    whose univariate polynomial has factors of degree one and two only
    (solved by substitution as before), or when a factor's roots are not
    all found."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly
    if len(unknowns) < 2 or len(basis) != len(unknowns):
        return None
    last = unknowns[-1]
    univariate: Optional[Expr] = None
    lines: dict[Symbol, Expr] = {}
    for g in basis:
        present = _unknowns_in(g, unknowns)
        if present == [last]:
            if univariate is not None:
                return None
            univariate = g
            continue
        others = [u for u in present if u != last]
        if len(others) != 1 or others[0] in lines:
            return None
        u = others[0]
        coefficients = _coefficients(g, u)
        if coefficients is None or max(coefficients) != 1 or coefficients[1].free_symbols:
            return None
        lines[u] = -coefficients.get(0, _ZERO) / coefficients[1]
    if univariate is None or len(lines) != len(unknowns) - 1:
        return None
    try:
        _, factors = Poly(univariate, last).factor_list()
        tails = {u: Poly(value, last) for u, value in lines.items()}
    except (BasePolynomialError, TypeError, ValueError):
        return None
    if max(f.degree() for f, _ in factors) < 3:
        return None
    solutions: list[Solution] = []
    for f, _ in factors:
        found = solve_equation(f.as_expr(), last, lead_cases=False)
        if found is None or len(found) != f.degree():
            return None
        remainders = {u: tail.rem(f).all_coeffs() for u, tail in tails.items()}
        for r in found:
            solution: Solution = {last: r}
            for u, coefficients_ in remainders.items():
                n = len(coefficients_) - 1
                solution[u] = add(*[c * pow(r, Integer(n - k)) for k, c in enumerate(coefficients_)
                                    if c != _ZERO])
            solutions.append(solution)
    return solutions


def _logarithms_of_binomials(equations: Sequence[Expr], unknowns: Sequence[Symbol]) -> Optional[list[Expr]]:
    """The linear equations ``log(k_1/k_2) + u_1 - u_2 = 0`` of a system of
    equations ``k_1*exp(u_1) - k_2*exp(u_2) = 0`` in unknowns which are
    real by their flags, ``k_i`` positive numbers and ``u_i`` linear, the
    powers of positive numbers among the exponentials (``2**m =
    2**(2*n)``, ``4*2**m = 2**(4*n)``, sympy/sympy#31275 V277). ``None``
    for another system: over the complex numbers the logarithms have
    their multiples of ``2*pi*I``."""
    from sympy_extras.functions.elementary.exponential import Exp, log
    if not unknowns or any(u.is_extended_real is not True for u in unknowns):
        return None
    found: list[Expr] = []
    transcendental = False
    for equation in equations:
        terms = [as_expr(term) for term in Add.make_args(equation)]
        if len(terms) != 2:
            return None
        logarithms: list[Expr] = []
        signs: list[bool] = []
        for term in terms:
            coefficient: Expr = Integer(1)
            exponent: Expr = Integer(0)
            for factor in Mul.make_args(term):
                if not factor.free_symbols:
                    coefficient = coefficient*as_expr(factor)
                elif isinstance(factor, Exp):
                    exponent = exponent + as_expr(factor.args[0])
                elif isinstance(factor, Pow) and factor.base.is_number and factor.base.is_positive is True:
                    exponent = exponent + factor.exp*log(factor.base)
                else:
                    return None
            if coefficient.is_positive is None or coefficient.is_zero is not False or coefficient.is_real is not True:
                return None
            if any(exponent.diff(u).free_symbols for u in unknowns) or exponent.free_symbols - set(unknowns):
                return None
            transcendental = transcendental or bool(exponent.free_symbols)
            signs.append(coefficient.is_positive is True)
            logarithms.append(log(coefficient if signs[-1] else -coefficient) + exponent)
        if signs[0] == signs[1]:
            # a sum of two terms of one sign: no solution
            return [Integer(1)]
        found.append(as_expr(expand(logarithms[0] - logarithms[1])))
    return found if transcendental else None


def solve_system(equations: Sequence[Expr], unknowns: Sequence[Symbol],
                 principal: bool = False) -> Optional[list[Solution]]:
    """The solutions of the equations (each ``= 0``) for the unknowns, as
    SymPy's ``solve(equations, unknowns, dict=True)``: a list of
    dictionaries, the unknowns missing from one free; ``None`` when an
    equation met cannot be solved (see the module), and for symbols which
    do not commute. As SymPy's ``solve`` does, a solution contradicting the
    assumptions of an unknown (``Symbol('p', prime=True)``) is dropped.
    A value proved zero is written ``0``, and a point is given once, in
    the first of its forms.

    An equation which is no polynomial in any unknown is solved when it
    has one unknown and finitely many solutions, all of them
    (``log(-x) - log(1 - x) + log(2) = 0``: ``x = -1``); the answers are
    complete except for the generic values of the parameters, and the front
    end ``solve`` relies on that. With ``principal=True`` such an equation
    is also solved for one of its unknowns by
    :func:`solve_equation` (``cases=False``), whose roots are the principal
    values of the periodic inverses, as SymPy's ``solve`` gives them: a
    subset of the solutions, for a caller which wants some (the constants
    of an initial value problem). ``cot(x*y) = 0`` gives ``x =
    pi/(2*y)``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.solvers import solve_system
    >>> x, y, a = symbols('x y a')
    >>> solve_system([x*y - 1, x - y], [x, y])
    [{x: -1, y: -1}, {x: 1, y: 1}]
    >>> solve_system([x + y - a], [x, y])
    [{x: a - y}]
    >>> solve_system([x**2 + 1, x - 1], [x])
    []
    >>> from sympy_extras.functions import sin, tan
    >>> solve_system([-x/tan(x*y), x**2/sin(x*y)**2 - 1], [x, y], principal=True)
    [{x: -1, y: -pi/2}, {x: 1, y: pi/2}]
    """
    if any(e.is_commutative is not True for e in equations) or any(u.is_commutative is not True for u in unknowns):
        return None   # (non-commutative symbols, sympy/sympy#32176 SL8)
    digits = _float_digits(equations)
    if digits is not None:
        # a float is the rational number it stores (the policy of the matrices): the exact system is
        # solved and checked, the solutions are written with floats. A float root substituted into the
        # equations leaves a rounding error, and every solution of [y**2 - 2.0, x] was refuted
        # (sympy/sympy#31275 V254)
        exact = solve_system([_without_floats(e) for e in equations], unknowns, principal)
        if exact is None:
            return None
        return [{u: v.evalf(digits) for u, v in s.items()} for s in exact]
    unknowns_ = list(unknowns)
    if any(_pole_value(e) for e in equations):
        # (an equation which is nan holds nowhere: [nan] had the solution {}, every point, and [nan, x - 1]
        # the solution x = 1; the initial value problems substitute values which make an equation nan)
        return []
    logarithmic = _logarithms_of_binomials(equations, unknowns_)
    if logarithmic is not None:
        return solve_system(logarithmic, unknowns_, principal)
    system = _numerators(equations)
    basis = _groebner(system, unknowns_)
    shaped: Optional[list[Solution]] = None
    if basis is not None:
        if any(_nonzero_constant(g, unknowns_) for g in basis):
            return []
        system = basis
        shaped = _shape_solutions(basis, unknowns_)
    out: list[Solution] = []
    if shaped is not None:
        out = shaped
    elif not _branches(system, unknowns_, 0, out, principal):
        return None
    # the solutions of a basis in shape position are those of the numerators by construction: only a
    # vanishing denominator is left to check
    by_construction = shaped is not None and not any(_has_denominator(e) for e in equations)
    result: list[Solution] = []
    keys: list[str] = []
    from sympy_extras.core.assumptions import check_assumptions
    for s in out:
        if not by_construction and not _verified(s, equations):
            continue
        if any(check_assumptions(v, u) is False for u, v in s.items()):
            # (as SymPy's solve: p = 4 for a prime p was a solution of p**2 = 16, sympy/sympy#32176 SP8)
            continue
        key = str(sorted((str(k), str(v)) for k, v in s.items()))
        if key in keys:
            continue
        keys.append(key)
        result.append({u: s[u] for u in unknowns_ if u in s})
    result = _distinct_points(result)
    result.sort(key=lambda s: [default_sort_key(s.get(u, u)) for u in unknowns_])
    # (a family inside another one: {x: 1, y: 0} beside {x: 1} for [y*(x - 1), z*(x - 1)])
    points = [[s.get(u, u) for u in unknowns_] for s in result]
    return [s for i, s in enumerate(result)
            if not any(j != i and contained_family(points[i], points[j], unknowns_) for j in range(len(points)))]


def _distinct_points(solutions: list[Solution]) -> list[Solution]:
    """``solutions`` with a value which is zero written ``0``, and without
    a point given again in another form. The points of
    ``[(y**3 - 3*y + 1)*(y**3 - 4*y + 1), (y**3 - 4*y + 1)*(x**2 - 1),
    (y**3 - 3*y + 1)*x, x*(x**2 - 1)]`` with ``x = 0`` came twice, as
    ``x = sqrt(h)`` and ``x = -sqrt(h)`` for ``h`` a polynomial in a
    Cardano root which vanishes (sympy/sympy#32176 SP1). A value is zero,
    and two solutions are the same point, when it is so to 6 digits (the
    value of a zero under a root is the root of the noise) and proved
    (:func:`~sympy_extras._numeric.vanishes`); otherwise the values and
    the solutions are kept as they are."""
    from sympy_extras.core.evalf import numeric_value
    tolerance = mpmath.mpf(10)**-6
    points: list[Solution] = []
    values: list[dict[Symbol, Optional[mpmath.mpc]]] = []
    for solution in solutions:
        point: Solution = {}
        found: dict[Symbol, Optional[mpmath.mpc]] = {}
        for u, v in solution.items():
            value = numeric_value(v, 100) if v.is_number else None
            if value is not None and v != _ZERO and abs(value) <= tolerance and vanishes(v) is True:
                v, value = _ZERO, mpmath.mpc(0)
            point[u] = v
            found[u] = value
        points.append(point)
        values.append(found)

    def same(i: int, j: int) -> bool:
        s, t = points[i], points[j]
        if s.keys() != t.keys():
            return False
        for u, v in s.items():
            if v == t[u]:
                continue
            a, b = values[i][u], values[j][u]
            if a is None or b is None or abs(a - b) > tolerance*(1 + abs(a)):
                return False
        return all(v == t[u] or vanishes(_expr(v - t[u])) is True for u, v in s.items())

    kept: list[int] = []
    for i in range(len(points)):
        if not any(same(i, j) for j in kept):
            kept.append(i)
    return [points[i] for i in kept]


def contained_family(p: Sequence[Expr], q: Sequence[Expr], unknowns: Sequence[Symbol]) -> bool:
    """Whether the points ``p`` (coordinates of the ``unknowns``, an unknown
    standing for itself is free, as in the answers of ``nonlinsolve``) are
    all points of the family ``q``, which differs from ``p``: ``q`` with its
    free unknowns given the coordinates of ``p`` is ``p``, exactly (the
    differences cancel to zero). ``(1, 0, z)`` is in ``(1, y, z)``, ``(0, y)``
    is not in ``(x, 1/x)``. A family without a free unknown is a point, and
    contains nothing else (two spellings of one point are not compared).

    >>> from sympy_extras.core import Integer, symbols
    >>> from sympy_extras.solvers.solvers import contained_family
    >>> x, y, z = symbols('x y z')
    >>> one, zero = Integer(1), Integer(0)
    >>> contained_family([one, zero, z], [one, y, z], [x, y, z])
    True
    >>> contained_family([one, y, z], [one, zero, z], [x, y, z])
    False
    """
    from sympy_extras.polys.polytools import cancel
    if list(p) == list(q):
        return False
    free = [u for u, c in zip(unknowns, q) if c == u]
    # (a point contains no other point: the differences of two solutions in radicals are not expanded, which
    # took minutes for the four solutions of two quadrics)
    if not free or any(c.free_symbols & (set(unknowns) - set(free)) for c in q):
        return False
    given: dict[Basic, Basic] = {u: p[i] for i, u in enumerate(unknowns) if u in free}
    for cp, cq in zip(p, q):
        try:
            difference = attempt(lambda: cancel(expand(_expr(cq._xreplace_evaluated(given)) - cp)), settings.timeout,
                                 native=True)
        except (TypeError, ValueError, ZeroDivisionError):
            return False
        if difference is None or difference != _ZERO:
            return False
    return True
