"""Transcendental equations and inequalities in one real unknown, reduced
to polynomial problems.

A formula in which the unknown `x` occurs only inside applications of
elementary functions to one argument `u(x)` — such as
`e^{2x} - 3 e^{x} + 2 = 0` or `\\sin^2 x - \\sin x > 0` — is rewritten as a
polynomial formula in a **kernel** variable which stands for the
transcendental part, together with the *side conditions* the kernel
satisfies (`t = e^{u} > 0`; `w = \\tan(u/2)` with
`\\cos u = (1 - w^2)/(1 + w^2)`, `\\sin u = 2w/(1 + w^2)`; `y = u^{1/q} \\ge 0`
with `u \\ge 0`). The functional relations of the elementary functions
(`e^{2x} = (e^{x})^2`, `\\sin 2x = 2 \\sin x \\cos x`, `\\sinh x =
(e^x - e^{-x})/2`, `2^x = e^{x \\log 2}`) bring the occurrences with
proportional arguments to a single kernel. The polynomial formula is
solved exactly by the cylindrical algebraic decomposition, and the
solutions are pulled back through a database of **inverse images** of the
kernels (`e^{u} = v \\iff u = \\log v` for `v > 0`, `\\tan(u/2) = v \\iff
u \\in 2 \\arctan v + 2\\pi\\mathbb{Z}`, ...), recursively when the argument
`u` is not the unknown itself. Absolute values of polynomials are removed
by case distinctions. A kernel takes real values only: a solution of the
polynomial formula which is not known to be real (with a parameter) has
an inverse image under the condition that it is, ``im(a) = 0`` for
``log(x) = a``.

An equation which is not reduced so, of the form ``f(u(x)) = c`` with
``c`` free of the unknown, is solved by the range of ``f``: ``u = sin(c)``
for ``asin(u) = c`` where ``-pi/2 <= c <= pi/2`` (the principal range of
the inverse trigonometric and hyperbolic functions), ``u = c`` or ``-c``
for ``Abs(u) = c`` where ``c >= 0``, ``u = c*exp(c)`` for
``LambertW(u) = c`` where ``c >= -1`` (``c <= -1`` on the branch -1),
the images of the integers for ``sin(u) = c`` and ``cos(u) = c`` where
``-1 <= c <= 1`` and for ``tan(u) = c``, and ``u**b = c`` with a real
exponent ``b`` by the sign of ``u`` (with an exponent which is not real,
by the multiples of ``pi`` at which the principal power is real); the
other branches of Lambert's function are real nowhere on the real line,
and the equation has no solution; then the equations ``u(x) = v`` are
solved in their turn. The conditions are kept in a ``ConditionSet`` on
the parameters, with ``im(c) = 0`` for a ``c`` which is not known to be
real: the functions are the real ones, and a value which is not real is
no value of them (``acosh(x) = I*pi/3`` has no solution here, though the
principal value of ``acosh(1/2)`` is ``I*pi/3``).

A formula with functions defined by cases on the sign of real
expressions (``Abs``, ``sign``, ``Max``, ``Min``, ``Heaviside``,
``Piecewise``) and the unknown beside them, which is not polynomial
with rational coefficients after the case distinctions (a parameter:
``Abs(x) + x = c``, ``x*Abs(x) = c``), is solved on each region of the
real line where these functions are one expression, each solution under
the condition on the parameters that it lies in its region:
``ConditionSet(x, r >= 0, {r/2})`` and ``ConditionSet(x, Eq(r, 0),
Interval.open(-oo, 0))`` for ``Abs(x) + x = r``.

The reduction is for the real numbers. The formulas, the unknowns and the
solution sets are objects of the core (:mod:`sympy_extras.core`,
:mod:`sympy_extras.sets`) and the module imports no SymPy: the
cylindrical algebraic decomposition (:mod:`sympy_extras.polys.cad.qe`),
the radical forms of its roots (:mod:`sympy_extras.polys.roots`) and the
relations linear in the unknown with real coefficients are native, and
so are the Lambert W candidates (the native port of SymPy's ``solve``,
:mod:`sympy_extras.solvers.solvers` and :mod:`sympy_extras.solvers.bivariate`)
and the reliable numerical values of :mod:`sympy_extras._numeric` which
check them, and the other relations polynomial in the unknown with
transcendental or symbolic coefficients, when no solver is given, are
solved by the native port of SymPy's ``solveset``
(:mod:`sympy_extras.solvers.solveset`).
:mod:`sympy_extras.solvers.transcendental_sympy` is its face on SymPy
objects.

Examples
========

>>> from sympy_extras.core import Symbol, Eq
>>> from sympy_extras.functions import exp, sin, cos
>>> from sympy_extras.solvers.transcendental import solve_transcendental
>>> x = Symbol('x')
>>> solve_transcendental(Eq(exp(2*x) - 3*exp(x) + 2, 0), x)
{0, log(2)}
>>> solve_transcendental(exp(x) + exp(-x) > 3, x)
Union(Interval.open(-oo, log(3/2 - sqrt(5)/2)), Interval.open(log(sqrt(5)/2 + 3/2), oo))
>>> solve_transcendental(Eq(sin(x) + cos(x), 1), x)
Union(ImageSet(Lambda(_k, 2*_k*pi), Integers), ImageSet(Lambda(_k, 2*_k*pi + pi/2), Integers))
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable, Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.assumptions import Truth
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import count_ops, expand, expand_log, expand_trig
from sympy_extras.core.logic import (ITE, And, Boolean, BooleanFalse, BooleanTrue, Equivalent, Implies, Not, Or,
    Xor, and_, false, or_, true)
from sympy_extras.core.mod import mod
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Float, I, Integer, NegativeInfinity, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.relational import Relational, eq, ge, gt, le, lt, ne
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Abs, Arg, Atan2, Im, Re, Sign, abs_
from sympy_extras.functions.elementary.integers import ceiling, floor
from sympy_extras.functions.elementary.exponential import Exp, LambertW, Log, exp, lambertw, log
from sympy_extras.functions.elementary.hyperbolic import (Acosh, Acoth, Acsch, Asech, Asinh, Atanh, Cosh, Coth, Csch,
    Sech, Sinh, Tanh, acosh, acoth, asinh, atanh, cosh, coth, csch, sech, sinh, tanh)
from sympy_extras.functions.elementary.miscellaneous import Max, Min
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
from sympy_extras.functions.elementary.trigonometric import (Acos, Acot, Acsc, Asec, Asin, Atan, Cos, Cot, Csc, Sec, Sin,
    Tan, acos, acot, asin, atan, cos, cot, csc, sec, sin, tan)
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.polys.cad.qe import solution_set
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.roots import in_radicals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.fancysets import ImageSet, Integers, Naturals, Naturals0, image_set
from sympy_extras.sets.sets import (Contains, EmptySet, EmptySetClass, FiniteSet, Intersection, Interval,
    Reals, RealsClass, Set, Union as SetUnion, complement, contains, finite_set, intersection, interval, union)
from sympy_extras.settings import settings
from sympy_extras.solvers.inequalities import denominators
from sympy_extras.solvers.domainrule import DomainRule, pieces_by_domain_rule

__all__ = ['solve_transcendental', 'polynomialize', 'Reduction', 'Solver', 'Decider', 'interval_cases',
           'restricted_to', 'truth_alone', 'alternatives', 'parameter_condition', 'solve_complex_exponential',
           'merged_families']

#: solves a formula, polynomial in the given variable, for it (``None``
#: when it cannot)
Solver = Callable[[Boolean, Symbol], Optional[Set]]
#: decides a condition on the parameters (``True``, ``False`` or ``None``)
Decider = Callable[[Boolean], Truth]

_COMPOUND = (And, Or, Not, Implies, Equivalent, Xor, ITE)


class Reduction:
    """A formula in the kernel variable equivalent to a transcendental
    formula in ``x``, with the way back.

    Attributes
    ==========

    formula : Boolean
        The polynomial formula in ``variable``.
    variable : Symbol
        The kernel variable.
    argument : Expr
        The argument ``u`` of the kernel, an expression in ``x``.
    family : str
        ``'exp'`` (``variable = exp(u)``), ``'trig'`` (``variable =
        tan(u/2)``), ``'log'`` (``variable = log(u)``) or ``'root'``
        (``variable = u**(1/q)``).
    order : int
        ``q`` for the root family.
    special : Boolean
        For the trig family, whether the formula holds at the points
        ``u = pi (mod 2 pi)`` missed by the half-angle substitution.
    """

    def __init__(self, formula: Boolean, variable: Symbol, argument: Expr, family: str,
                 order: int = 1, special: Boolean = false) -> None:
        self.formula: Final[Boolean] = formula
        self.variable: Final[Symbol] = variable
        self.argument: Final[Expr] = argument
        self.family: Final[str] = family
        self.order: Final[int] = order
        self.special: Final[Boolean] = special

    def __repr__(self) -> str:
        return "Reduction(%s, %s = %s)" % (self.formula, self.variable, self.kernel())

    def kernel(self) -> Expr:
        """The transcendental expression the variable stands for."""
        u = self.argument
        if self.family == 'exp':
            return exp(u)
        if self.family == 'trig':
            return tan(u/2)
        if self.family == 'log':
            return log(u)
        return pow(u, Rational(1, self.order))


# ---------------------------------------------------------------------------
# helpers on the core

def _boolean(b: Basic) -> Boolean:
    if not isinstance(b, Boolean):
        raise TypeError("expected a condition, got %s" % (b,))
    return b


def _set(b: Basic) -> Set:
    if not isinstance(b, Set):
        raise TypeError("expected a set, got %s" % (b,))
    return b


def _xreplace(b: Boolean, rule: dict[Basic, Basic]) -> Boolean:
    """SymPy's ``xreplace`` of a formula: the rebuilt nodes evaluated."""
    return _boolean(b._xreplace_evaluated(rule))


def _relation(op: str, lhs: Expr, rhs: Expr) -> Boolean:
    """SymPy's ``atom.func(lhs, rhs)``: the relation, evaluated."""
    return {'<': lt, '<=': le, '>': gt, '>=': ge, '==': eq, '!=': ne}[op](lhs, rhs)


def _coefficients(e: Expr, v: Symbol) -> Optional[dict[int, Expr]]:
    """The nonzero coefficients of ``e`` as a polynomial in ``v`` (by
    degree), ``None`` when it is not one (SymPy's ``Poly(e, v)``, the
    transcendental coefficients expanded as expressions rather than over
    ``EX`` or ``ZZ[exp(y)]``)."""
    ex = expand(e)
    gathered: dict[int, list[Expr]] = {}
    for t in (ex.args if isinstance(ex, Add) else (ex,)):
        term = as_expr(t)
        c, k = term.as_coeff_exponent(v)
        if c.has(v) or not isinstance(k, Integer) or k.p < 0:
            return None
        gathered.setdefault(int(k.p), []).append(c)
    result: dict[int, Expr] = {}
    for degree, cs in gathered.items():
        coefficient = add(*cs)
        if coefficient != 0:
            result[degree] = coefficient
    return result


def _polynomial_expr(coefficients: dict[int, Expr], v: Symbol) -> Expr:
    """SymPy's ``Poly.as_expr``."""
    return add(*[mul(c, pow(v, k)) for k, c in coefficients.items()])


def _operations(e: Expr) -> int:
    count = count_ops(e)
    if not isinstance(count, Integer):
        raise TypeError("expected a count, got %s" % (count,))
    return int(count.p)


# ---------------------------------------------------------------------------
# rewriting with the functional relations

def _rewrite(e: Expr, x: Symbol) -> Expr:
    """Hyperbolic functions and general powers as exponentials, the
    remaining trigonometric functions as sines and cosines, and the
    exponentials of sums expanded."""
    def hyperbolic(a: Basic) -> bool:
        return isinstance(a, (Sinh, Cosh, Tanh, Coth)) and a.has(x)

    def general_power(a: Basic) -> bool:
        # a negative base is not exp(u*log(b)) with a real logarithm:
        # (-1)**x is 1 at every even integer, not only at 0
        return isinstance(a, Pow) and a.exp.has(x) and not a.base.has(x) and a.base.is_positive is True

    def as_exponential(a: Basic) -> Basic:
        if not isinstance(a, Pow):
            raise TypeError("expected a power, got %s" % (a,))
        return exp(a.exp*log(a.base))

    def argument(a: Basic) -> Expr:
        return as_expr(a.args[0])

    def in_exponentials(a: Basic) -> Expr:
        # the function alone, not the powers in its argument (the bug: the
        # rewritten x**2 of sinh(x**2) = 2 was exp(2*log(x)), defined for
        # x > 0 only, and the negative solution was lost)
        t = Dummy('t')
        alone = as_expr(a.func(t)).rewrite(Exp)
        return as_expr(alone._xreplace_evaluated({t: argument(a)}))

    e = as_expr(e.replace(hyperbolic, in_exponentials))
    e = as_expr(e.replace(general_power, as_exponential))
    e = as_expr(e.replace(lambda a: isinstance(a, Tan) and a.has(x),
                          lambda a: sin(argument(a))/cos(argument(a))))
    e = as_expr(e.replace(lambda a: isinstance(a, Cot) and a.has(x),
                          lambda a: cos(argument(a))/sin(argument(a))))
    e = as_expr(e.replace(lambda a: isinstance(a, Sec) and a.has(x), lambda a: 1/cos(argument(a))))
    e = as_expr(e.replace(lambda a: isinstance(a, Csc) and a.has(x), lambda a: 1/sin(argument(a))))
    return expand(e, power_exp=True, power_base=False, mul=False, multinomial=False, log=False)


def _atoms(formula: Boolean) -> list[Relational]:
    return [a for a in formula.atoms(Relational) if isinstance(a, Relational)]


def _map_atoms(formula: Boolean, f: Callable[[Relational], Boolean]) -> Boolean:
    if isinstance(formula, Relational):
        return f(formula)
    if isinstance(formula, _COMPOUND):
        return _boolean(formula._evaluated(tuple(_map_atoms(_boolean(a), f) for a in formula.args)))
    return formula


def _kernels(e: Expr, x: Symbol) -> list[Expr]:
    """The maximal transcendental subexpressions containing ``x``:
    exponentials, logarithms, sines and cosines, and rational powers."""
    found: list[Expr] = []

    def visit(a: Basic) -> None:
        if not a.has(x):
            return
        if isinstance(a, (Exp, Log, Sin, Cos)) or \
                (isinstance(a, Pow) and isinstance(a.exp, Rational) and not a.exp.is_integer):
            if a not in found:
                found.append(as_expr(a))
            return
        for b in a.args:
            visit(b)

    visit(e)
    return found


def _lcm(values: list[int]) -> int:
    result = 1
    for v in values:
        result = math.lcm(result, v)
    return result


def _ratio(a: Expr, b: Expr) -> Optional[Rational]:
    r = cancel(a/b)
    return r if isinstance(r, Rational) else None


def _common_argument(arguments: list[Expr]) -> Optional[tuple[Expr, list[Rational]]]:
    """``u`` and the rationals ``r_i`` with ``arguments[i] == r_i*u``, all
    ``r_i`` integers, if the arguments are proportional."""
    first = arguments[0]
    ratios: list[Rational] = []
    for a in arguments:
        r = _ratio(a, first)
        if r is None:
            return None
        ratios.append(r)
    d = _lcm([int(r.q) for r in ratios])
    u = first/d
    return u, [Rational(r.p*d, r.q) for r in ratios]


def polynomialize(formula: Boolean, x: Symbol) -> Optional[Reduction]:
    """Rewrite a formula in ``x`` as a polynomial formula in a kernel
    variable, if ``x`` occurs only inside elementary functions of one
    family with proportional arguments.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Eq
    >>> from sympy_extras.functions import exp, sin, cos
    >>> from sympy_extras.solvers.transcendental import polynomialize
    >>> x = Symbol('x')
    >>> polynomialize(Eq(exp(2*x) - 3*exp(x) + 2, 0), x)
    Reduction(Eq(_t**2 - 3*_t + 2, 0), _t = exp(x))
    >>> polynomialize(Eq(sin(x) + cos(x), 1), x)
    Reduction(Eq(-2*_w**2 + 2*_w, 0), _w = tan(x/2))
    """
    if any(p.has(x) for p in formula.atoms(Piecewise)):
        # (a pair is the value where its condition holds only: the root of x in Piecewise((sqrt(x), x > -1),
        # (x, True)) < 1, x = _y**2, lost the solutions x <= -1; the cases are solved one by one)
        return None
    rewritten = _map_atoms(formula, lambda a: _relation(a.rel_op, _rewrite(a.lhs, x), _rewrite(a.rhs, x)))
    kernels: list[Expr] = []
    for atom in _atoms(rewritten):
        for k in _kernels(atom.lhs - atom.rhs, x):
            if k not in kernels:
                kernels.append(k)
    if not kernels:
        return None
    families = set('exp' if isinstance(k, Exp) else 'log' if isinstance(k, Log)
                   else 'trig' if isinstance(k, (Sin, Cos)) else 'root' for k in kernels)
    if len(families) != 1:
        return None
    family = families.pop()
    if family == 'root':
        return _polynomialize_roots(rewritten, kernels, x)
    if family == 'log':
        arguments = [as_expr(k.args[0]) for k in kernels]
        if any(a != arguments[0] for a in arguments):
            return None
        u = arguments[0]
        variable = Dummy('l', real=True)
        reduced = _xreplace(rewritten, {k: variable for k in kernels})
        if reduced.has(x):
            return None
        return Reduction(reduced, variable, u, 'log')
    common = _common_argument([as_expr(k.args[0]) for k in kernels])
    if common is None:
        if family == 'trig':
            # (cos(x/2)*cos(x + pi/4)*cot(x/2) < 2 was a ConditionSet, sympy/sympy#32063 IT15)
            shifted = _shifts_expanded(rewritten, kernels, x)
            if shifted is not None:
                return polynomialize(shifted, x)
        if family == 'exp':
            # (several bases, 4**x + 6**x = 9**x: left unsolved)
            return _divided_by_exponential(rewritten, kernels, x)
        return None
    u, multiples = common
    if family == 'exp':
        t = Dummy('t', positive=True)
        replacements: dict[Basic, Basic] = {k: pow(t, int(m.p)) for k, m in zip(kernels, multiples)}
        reduced = _xreplace(rewritten, replacements)
        if reduced.has(x):
            return None
        return _clear(reduced, t, 'exp', u)
    # sines and cosines of integer multiples of u, in terms of those of u,
    # then the half-angle substitution
    w = Dummy('w', real=True)
    c, s = Dummy('c'), Dummy('s')
    # the multiple angle is expanded around a stand-in for u: expanding
    # k.func(m*u) with u = 2x turns sin(2x) into 2 sin(x) cos(x), which the
    # kernel then never matches (sympy-extras#36)
    v = Dummy('v')
    reduced = rewritten
    for k, m in zip(kernels, multiples):
        multiple = int(m.p)*v
        image = expand_trig(sin(multiple) if isinstance(k, Sin) else cos(multiple))
        image = as_expr(image._xreplace_evaluated({cos(v): c, sin(v): s}))
        reduced = _xreplace(reduced, {k: image})
    if reduced.has(x):
        return None
    # (a condition on the parameters at the points missed, -b = c for a*sin(x) + b*cos(x) = c: that formula was
    # left unsolved)
    special = _xreplace(reduced, {c: Integer(-1), s: Integer(0)})
    if not isinstance(special, (BooleanTrue, BooleanFalse)):
        if special.has(zoo, nan, oo, NegativeInfinity()):
            # (undefined at these points: a*cot(x) = b at x = pi)
            special = false
        elif special.has(c, s):
            return None
    reduced = _xreplace(reduced, {c: (1 - w**2)/(1 + w**2), s: 2*w/(1 + w**2)})
    return _clear(reduced, w, 'trig', u, special=special)


def _prime_logarithms(e: Expr) -> Expr:
    """``e`` with the logarithms of positive rational numbers written with
    those of primes (``log(6)`` as ``log(2) + log(3)``), so that the
    exponents of ``4**x``, ``6**x`` and ``9**x`` are combinations of
    ``log(2)`` and ``log(3)``."""
    from sympy_extras.ntheory.factor_ import factorint

    def rational(a: Basic) -> bool:
        if not isinstance(a, Log) or not isinstance(a.args[0], Rational):
            return False
        r = a.args[0]
        return isinstance(r, Rational) and r.p > 0 and r != 1 and max(abs(r.p), r.q) < 10**12

    def split(a: Basic) -> Expr:
        r = a.args[0]
        if not isinstance(r, Rational):
            raise TypeError("expected a rational number, got %s" % (r,))
        terms: list[Expr] = []
        for n, sign in ((int(r.p), 1), (int(r.q), -1)):
            if n > 1:
                terms.extend(Integer(sign*m)*log(Integer(p)) for p, m in factorint(n).items())
        return add(*terms)

    return expand(as_expr(e.replace(rational, split)))


def _divided_by_exponential(formula: Boolean, kernels: list[Expr], x: Symbol) -> Optional[Reduction]:
    """The reduction of a formula whose relations are sums of terms with
    one exponential ``exp(u_i)`` each, divided by one of them,
    ``exp(u_r)`` (positive), when the differences ``u_i - u_r`` are
    integer multiples ``m_i*u`` of one ``u``: ``4**x + 6**x - 9**x`` is
    ``9**x*(t**2 + t - 1)`` with ``t = exp(x*(log(2) - log(3)))``.
    ``None`` when no exponential gives such differences, or a term has no
    exponential."""
    if len(kernels) < 2:
        return None
    arguments = [_prime_logarithms(as_expr(k.args[0])) for k in kernels]
    E = Dummy('E', positive=True)
    t = Dummy('t', positive=True)
    for r in range(len(kernels)):
        differences = [expand(u - arguments[r]) for u in arguments]
        nonzero = [d for d in differences if d != 0]
        common = _common_argument(nonzero) if nonzero else None
        if common is None:
            continue
        u, _ = common
        rule: dict[Basic, Basic] = {}
        for k, d in zip(kernels, differences):
            m = _ratio(d, u) if d != 0 else Integer(0)
            if not isinstance(m, Integer):
                break
            rule[k] = pow(t, int(m.p))*E
        else:
            def divided(atom: Relational) -> Boolean:
                g = expand(as_expr((atom.lhs - atom.rhs)._xreplace_evaluated(rule)))
                coefficients = _coefficients(g, E)
                if coefficients is None or set(coefficients) - {1}:
                    raise _NotPolynomial()
                return _relation(atom.rel_op, coefficients.get(1, Integer(0)), Integer(0))

            try:
                reduced = _map_atoms(formula, divided)
            except _NotPolynomial:
                continue
            if reduced.has(x):
                continue
            return _clear(reduced, t, 'exp', u)
    return None


def _shifts_expanded(formula: Boolean, kernels: list[Expr], x: Symbol) -> Optional[Boolean]:
    """The sines and cosines of ``q*x + c``, with ``c`` a rational multiple
    of ``pi`` whose sine and cosine are written in radicals, expanded into
    those of ``q*x`` (``cos(x + pi/4)`` is ``sqrt(2)*(cos(x) - sin(x))/2``),
    so that their arguments become proportional; ``None`` when there is no
    such shift, or another one."""
    rule: dict[Basic, Basic] = {}
    for k in kernels:
        line = _coefficients(as_expr(k.args[0]), x)
        if line is None or set(line) - {0, 1} or 1 not in line:
            return None
        shift = line.get(0, Integer(0))
        if shift == 0:
            continue
        if not isinstance(cancel(shift/pi), Rational):
            return None
        c, s = cos(shift), sin(shift)
        if c.has(Sin, Cos) or s.has(Sin, Cos):
            return None
        angle = line[1]*x
        rule[k] = sin(angle)*c + cos(angle)*s if isinstance(k, Sin) else cos(angle)*c - sin(angle)*s
    if not rule:
        return None
    return _xreplace(formula, rule)


def _polynomialize_roots(formula: Boolean, kernels: list[Expr], x: Symbol) -> Optional[Reduction]:
    bases: list[Expr] = []
    orders: list[int] = []
    for k in kernels:
        if not isinstance(k, Pow) or not isinstance(k.exp, Rational):
            return None
        bases.append(k.base)
        orders.append(int(k.exp.q))
    if any(b != bases[0] for b in bases):
        return None
    u = bases[0]
    q = _lcm(orders)
    y = Dummy('y', nonnegative=True)
    replacements: dict[Basic, Basic] = {}
    for k in kernels:
        if isinstance(k, Pow) and isinstance(k.exp, Rational):
            replacements[k] = pow(y, int(k.exp.p)*q//int(k.exp.q))
    reduced = _xreplace(formula, replacements)
    if reduced.has(x):
        # x outside the roots of a linear u = a*x + b (x - sqrt(x)) is
        # (y**q - b)/a
        linear = _coefficients(u, x)
        if linear is None or set(linear) != {0, 1} and set(linear) != {1} or \
                not all(isinstance(c, Rational) for c in linear.values()):
            return None
        a, b = linear[1], linear.get(0, Integer(0))
        reduced = _xreplace(reduced, {x: (pow(y, q) - b)/a})
        if reduced.has(x):
            return None
    return _clear(reduced, y, 'root', u, order=q)


class _NotPolynomial(Exception):
    pass


def _clear(formula: Boolean, variable: Symbol, family: str, u: Expr, order: int = 1,
           special: Boolean = false) -> Optional[Reduction]:
    """Clear the denominators of the atoms: divided out when positive
    (powers of ``1 + w**2`` or polynomials with nonnegative coefficients
    in the positive kernel), otherwise by a case distinction on their
    sign. The atoms must be polynomial with rational coefficients."""
    def polynomial(e: Expr) -> Expr:
        coefficients = _coefficients(e, variable)
        if coefficients is None:
            raise _NotPolynomial()
        return _polynomial_expr(coefficients, variable)

    def clear(atom: Relational) -> Boolean:
        e = cancel(atom.lhs - atom.rhs)
        numerator, denominator = e.as_numer_denom()
        f = polynomial(numerator)
        op = atom.rel_op
        if _positive_denominator(denominator, variable, family):
            cleared_atom = _relation(op, f, Integer(0))
            if family == 'root' and denominator.has(variable) \
                    and as_expr(denominator.subs(variable, Integer(0))).is_positive is not True:
                # the kernel of a root is nonnegative, not positive: the
                # relation is not defined where the denominator vanishes
                # (1/sqrt(x) > 1 does not hold at 0)
                return and_(cleared_atom, variable > 0)
            return cleared_atom
        g = polynomial(denominator)
        if op == '==':
            return and_(eq(f, 0), ne(g, 0))
        if op == '!=':
            return and_(ne(f, 0), ne(g, 0))
        return or_(and_(_relation(op, f, Integer(0)), g > 0), and_(_relation(op, -f, Integer(0)), g < 0))

    try:
        cleared = _map_atoms(formula, clear)
    except _NotPolynomial:
        return None
    return Reduction(cleared, variable, u, family, order, special)


def _positive_denominator(d: Expr, variable: Symbol, family: str) -> bool:
    """Whether the denominator is a positive constant times a power of
    ``1 + w**2`` (trig) or of the positive kernel variable (exp, root)."""
    if not d.has(variable):
        return d.is_positive is True
    coefficients = _coefficients(d, variable)
    if coefficients is None:
        return False
    if family == 'trig':
        # the remainders of the divisions by 1 + w**2 must vanish
        degree = max(coefficients)
        dense = [coefficients.get(k, Integer(0)) for k in range(degree + 1)]
        while degree > 0:
            if degree == 1:
                return False
            quotient: list[Expr] = [Integer(0)]*(degree - 1)
            for k in range(degree, 1, -1):
                quotient[k - 2] = dense[k]
                dense[k - 2] = expand(dense[k - 2] - dense[k])
            if dense[0] != 0 or dense[1] != 0:
                return False
            dense = quotient
            degree = len(dense) - 1
        return dense[0].is_positive is True
    if family in ('exp', 'root'):
        # positive on the positive reals
        values = list(coefficients.values())
        return all(c.is_nonnegative is True for c in values) and any(c.is_positive is True for c in values)
    return False


# ---------------------------------------------------------------------------
# inverse images

class _Context:
    def __init__(self, solver: Optional[Solver], decide: Optional[Decider], depth: int, lambert: bool = True) -> None:
        self.solver: Final[Optional[Solver]] = solver
        self.decide: Final[Optional[Decider]] = decide
        self.depth: Final[int] = depth
        self.lambert: Final[bool] = lambert

    def truth(self, condition: Boolean) -> Truth:
        if isinstance(condition, BooleanTrue):
            return True
        if isinstance(condition, BooleanFalse):
            return False
        if self.decide is not None:
            return self.decide(condition)
        return None

    def deeper(self) -> _Context:
        return _Context(self.solver, self.decide, self.depth + 1, self.lambert)


#: a set of values together with the condition under which they are
#: solutions
Conditioned = tuple[Set, Boolean]


def _integer(name: str) -> Symbol:
    return Dummy(name, integer=True)


def _image(expr: Expr, k: Symbol) -> Set:
    return image_set(Tuple(k), expr, Integers)


def _simplify(e: Expr) -> Expr:
    """``log(8)/log(2)`` as ``3`` (when expanding the logarithms makes
    the expression smaller)."""
    candidate = cancel(expand_log(e, force=True))
    return candidate if _operations(candidate) < _operations(e) else e


def _real_value(v: Expr, ctx: _Context) -> Boolean:
    """The condition under which a value of a kernel is a real number:
    decided by the assumptions or by the context, written in a natural
    form otherwise (``Eq(im(a), 0)``, ``a >= 0`` for ``sqrt(a)``). The
    kernels are real functions of a real argument: ``log(u) = a`` has no
    real solution for an ``a`` which is not real, and ``exp(a)`` was
    given as one."""
    if v.is_real is True:
        return true
    if v.is_real is False:
        return false
    truth = ctx.truth(Contains(v, Reals))
    if truth is not None:
        return true if truth else false
    from .solvers import real_condition
    return real_condition(v)


def _kernel_preimage(reduction: Reduction, values: Set, ctx: _Context) -> Optional[list[Conditioned]]:
    """The values of the argument ``u`` at which the kernel takes a value
    of the set, with the conditions on the parameters under which they
    are real (a value of the kernel which is not known to be real has
    an inverse image where it is real only)."""
    family = reduction.family
    if family == 'trig':
        k = _integer('k')
        result = _trig_preimage(values, ctx)
        if result is None:
            return None
        if reduction.special is not false:
            result.append((_image(pi + 2*pi*k, k), reduction.special))
        return result
    if isinstance(values, EmptySetClass):
        return []
    if isinstance(values, SetUnion):
        parts: list[Conditioned] = []
        for a in values.args:
            part = _kernel_preimage(reduction, _set(a), ctx)
            if part is None:
                return None
            parts.extend(part)
        return parts
    if isinstance(values, Intersection):
        return _intersected([_kernel_preimage(reduction, _set(a), ctx) for a in values.args
                             if not isinstance(a, RealsClass)])
    if isinstance(values, ConditionSet):
        return _under_condition(values, _kernel_preimage(reduction, values.base_set, ctx))
    if family == 'log':
        if isinstance(values, FiniteSet):
            return _conditioned_values([(exp(as_expr(v)), _real_value(as_expr(v), ctx)) for v in values.args])
        if isinstance(values, Interval):
            # (an end sqrt(a) is a real number for some values of the parameter only)
            real = and_(*[_real_value(end, ctx) for end in (values.start, values.end) if end.is_infinite is not True])
            if real is false:
                return []
            return [(interval(exp(values.start), exp(values.end), values.left_open, values.right_open), real)]
        return None
    # exp is increasing onto the positive reals, the root onto the
    # nonnegative reals
    lower: Expr = Integer(0)
    if family == 'exp':
        inverse: Callable[[Expr], Expr] = log
        strict = True
    else:
        q = reduction.order
        inverse = lambda v: pow(v, q)
        strict = False
    if isinstance(values, FiniteSet):
        conditioned: list[Conditioned] = []
        for v in values.args:
            v_ = as_expr(v)
            if v_.is_real is False:
                continue
            if v_.is_real is True:
                condition: Boolean = v_ > lower if strict else v_ >= lower
            else:
                # (an inequality of a number which is not real is an error of the core: the value is
                # real first)
                condition = _sign_condition(v_, strict, ctx)
            truth = ctx.truth(condition)
            if truth is False:
                continue
            conditioned.append((finite_set(inverse(v_)), true if truth is True else condition))
        return conditioned
    if isinstance(values, Interval):
        return _cut_preimage(values, inverse, family == 'exp', ctx)
    return None


def _cut_preimage(values: Interval, inverse: Callable[[Expr], Expr], strict: bool, ctx: _Context) -> list[Conditioned]:
    """The inverse image of an interval under an increasing function
    onto the positive numbers (``strict``: the exponential) or onto the
    nonnegative ones (a root): the interval is cut at 0, by cases on the
    parameters where the signs of its ends are not decided. ``exp(x) >
    a`` is ``x > log(a)`` for ``a > 0`` and holds everywhere for ``a <=
    0``, ``sqrt(x) > a`` is ``x > a**2`` for ``a >= 0`` and ``x >= 0``
    for ``a < 0`` (these were left unsolved)."""
    start, end, zero = values.start, values.end, Integer(0)
    # the lower end: the one of the values where it is in the range, the end of the range otherwise
    lowers: list[tuple[Boolean, Expr, bool]] = []
    bottom: Expr = NegativeInfinity() if strict else zero
    if start == zero:
        lowers.append((true, bottom, strict or values.left_open))
    elif start.is_infinite is True:
        lowers.append((true, bottom, strict))
    else:
        inside = ctx.truth(start > zero) if start.is_real is True else None
        if inside is None:
            within = _sign_condition(start, strict, ctx)
            decided = ctx.truth(within)
            if decided is not False:
                lowers.append((true if decided is True else within, inverse(start), values.left_open))
            if decided is not True:
                lowers.append((_complementary_sign(start, strict, ctx), bottom, strict))
        elif inside:
            lowers.append((true, inverse(start), values.left_open))
        else:
            lowers.append((true, bottom, strict))
    # the upper end: nothing where it is below the range
    reached: Boolean = true
    if end.is_infinite is not True:
        strictly = strict or values.right_open
        reached = (end > zero if strictly else end >= zero) if end.is_real is True \
            else _sign_condition(end, strictly, ctx)
        truth = ctx.truth(reached)
        if truth is False:
            return []
        if truth is True:
            reached = true
    top = end if end.is_infinite is True else inverse(end)
    found: list[Conditioned] = []
    for condition, low, left_open in lowers:
        both = and_(condition, reached)
        if both is not false:
            found.append((interval(low, top, left_open, values.right_open), both))
    return found


def _complementary_sign(v: Expr, strict: bool, ctx: _Context) -> Boolean:
    """``v <= 0`` (``v < 0`` when not ``strict``), where
    :func:`_sign_condition` is ``v > 0`` (``v >= 0``): the values at
    which the number ``v`` is real and that fails."""
    opposite = _sign_condition(-v, not strict, ctx)
    return _map_atoms(opposite, lambda a: _relation(_FLIPPED[a.rel_op], -a.lhs, a.rhs)
                      if a.rel_op in _FLIPPED and a.rhs == 0 and a.lhs.could_extract_minus_sign() else a)


def _sign_condition(v: Expr, strict: bool, ctx: _Context) -> Boolean:
    """``v > 0`` (``v >= 0``) for a value which is not known to be real:
    the inequality itself where the symbols of the value are real, or
    the context says that the value is real or decides the inequality
    (which does not remain in the result then), and ``im(v) = 0`` with
    the inequality on ``re(v)`` otherwise (the inequality of a number
    which is not real is an error of the core, not a false statement:
    ``a > 0`` could not be substituted at ``a = I``)."""
    relation: Boolean = v > 0 if strict else v >= 0
    if all(s.is_real is True for s in v.free_symbols) or ctx.truth(Contains(v, Reals)) is True:
        return relation
    if ctx.decide is not None and ctx.truth(relation) is not None:
        return relation
    from .solvers import _part, real_condition
    r = _part(v, False)
    return and_(real_condition(v), r > 0 if strict else r >= 0)


def _conditioned_values(found: list[tuple[Expr, Boolean]]) -> list[Conditioned]:
    """The values which hold unconditionally as one set, the others as
    one set for each condition; none for a false condition."""
    result: list[Conditioned] = []
    conditions: list[Boolean] = []
    for _, c in found:
        if c is not false and c not in conditions:
            conditions.append(c)
    for condition in sorted(conditions, key=lambda c: c is not true):
        result.append((finite_set(*[v for v, c in found if c == condition]), condition))
    return result


def _under_condition(values: ConditionSet, inner: Optional[list[Conditioned]]) -> Optional[list[Conditioned]]:
    """The inverse image of values which hold under a condition on the
    parameters (``ConditionSet(t, a >= 0, {-sqrt(a), sqrt(a)})``): that
    of the values, under the condition too; ``None`` for a condition on
    the variable."""
    if inner is None or values.sym in values.condition.free_symbols:
        return None
    return [(found, and_(values.condition, condition)) for found, condition in inner]


def _real_under(e: Expr, condition: Boolean) -> bool:
    """Whether ``e`` is a real number wherever the condition holds, by
    the signs which its conjuncts ``w > 0``, ``w >= 0``, ``w < 0``,
    ``w <= 0`` give to the subexpressions ``w`` of ``e``."""
    if e.is_real is True:
        return True
    rule: dict[Basic, Basic] = {}
    conjuncts = condition.args if isinstance(condition, And) else (condition,)
    # (Eq(im(a), 0) & (re(a) > 0), the form of a sign for an a which is not known to be real)
    real = [c.lhs.args[0] for c in conjuncts
            if isinstance(c, Relational) and c.rel_op == '==' and c.rhs == 0 and isinstance(c.lhs, Im)]
    for c in conjuncts:
        if not isinstance(c, Relational) or c.rel_op not in ('>', '>=', '<', '<='):
            continue
        if c.rhs == 0:
            w, op = c.lhs, c.rel_op
        elif c.lhs == 0:
            w, op = c.rhs, {'>': '<', '>=': '<=', '<': '>', '<=': '>='}[c.rel_op]
        else:
            continue
        if w.is_number:
            continue
        if isinstance(w, Re):
            if w.args[0] not in real:
                continue
            w = as_expr(w.args[0])
        rule[w] = {'>': Dummy('w', positive=True), '>=': Dummy('w', nonnegative=True),
                   '<': Dummy('w', negative=True), '<=': Dummy('w', nonpositive=True)}[op]
    for w_ in real:
        if w_ not in rule:
            rule[w_] = Dummy('w', real=True)
    if not rule:
        return False
    return as_expr(e._xreplace_evaluated(rule)).is_real is True


def _without_reals(result: Set, condition: Boolean) -> Set:
    """``Intersection({e, ...}, Reals)`` as ``{e, ...}`` where the
    condition the set holds under makes the elements real:
    ``log(a)/log(2)`` under ``a > 0``."""
    if isinstance(result, Intersection) and len(result.args) == 2 and Reals in result.args:
        other = _set([a for a in result.args if a != Reals][0])
        if isinstance(other, FiniteSet) and all(_real_under(as_expr(e), condition) for e in other.args):
            return other
    return result


def _intersected(members: list[Optional[list[Conditioned]]]) -> Optional[list[Conditioned]]:
    """The inverse image of an intersection, the intersection of the
    inverse images: of members with one conditioned set each (the reals
    among the members are left out by the callers: the values of a
    kernel are real, and each finite set carries the condition that its
    values are)."""
    if not members:
        return None
    if len(members) == 1:
        return members[0]
    sets: list[Set] = []
    conditions: list[Boolean] = []
    for member in members:
        if member is None:
            return None
        if not member:
            return []
        if len(member) != 1:
            return None
        sets.append(member[0][0])
        conditions.append(member[0][1])
    return [(sets[0] if len(sets) == 1 else intersection(*sets), and_(*conditions))]


def _trig_preimage(values: Set, ctx: _Context) -> Optional[list[Conditioned]]:
    """``tan(u/2) = v  <=>  u = 2 atan(v) + 2 pi k`` for a real ``v``."""
    if isinstance(values, EmptySetClass):
        return []
    if isinstance(values, SetUnion):
        parts: list[Conditioned] = []
        for a in values.args:
            part = _trig_preimage(_set(a), ctx)
            if part is None:
                return None
            parts.extend(part)
        return parts
    if isinstance(values, Intersection):
        return _intersected([_trig_preimage(_set(a), ctx) for a in values.args if not isinstance(a, RealsClass)])
    if isinstance(values, ConditionSet):
        return _under_condition(values, _trig_preimage(values.base_set, ctx))
    if isinstance(values, RealsClass):
        # every value of tan(u/2): every u but the odd multiples of pi (a*sin(x) + b*cos(x) = c at a = b = c = 0)
        k = _integer('k')
        return [(complement(Reals, _image(pi + 2*pi*k, k)), true)]
    if isinstance(values, FiniteSet):
        k = _integer('k')
        found = [(as_expr(v), _real_value(as_expr(v), ctx)) for v in values.args]
        certain: list[Set] = [_image(2*atan(v) + 2*pi*k, k) for v, c in found if c is true]
        result: list[Conditioned] = [(union(*certain), true)] if certain else []
        for v, c in found:
            if c is not true and c is not false:
                result.append((_image(2*atan(v) + 2*pi*k, k), c))
        return result
    return None


def _membership_condition(d: Expr, values: Set) -> Optional[Boolean]:
    """The condition on the parameters under which the real number ``d``
    is one of the values: a finite set, or the images ``p*k + q`` of the
    integers ``k``; ``None`` for other sets."""
    if isinstance(values, FiniteSet):
        return or_(*[_relation('==', d, as_expr(v)) for v in values.args])
    if isinstance(values, ImageSet):
        variables, image = values.variables, values.image
        if len(variables) != 1 or values.base_sets != (Integers,) or not isinstance(image, Expr):
            return None
        line = _coefficients(image, variables[0])
        if line is None or set(line) != {0, 1} and set(line) != {1}:
            return None
        p, q = line[1], line.get(0, Integer(0))
        if p.is_number is not True or p.is_zero is not False:
            return None
        return contains(cancel((d - q)/p), Integers)
    return None


def _vanishing_slope(u: Expr, x: Symbol, values: Set, ctx: _Context) -> Optional[Set]:
    """The ``x`` at which ``u = s*x + d`` takes one of the values (a finite
    set or the images of the integers), for a real slope ``s`` with
    parameters which may vanish: ``(v - d)/s`` where ``s != 0``, and every
    real ``x`` where ``s = 0`` and ``d`` is one of the values. (The bug:
    the real solutions of ``sin(a*x) = 0`` were the images ``pi*k/a``
    alone, without the whole real line at ``a = 0``.) ``None`` for another
    argument, or a slope which is a number or not real."""
    line = _coefficients(u, x)
    if line is None or set(line) - {0, 1} or 1 not in line:
        return None
    s, d = line[1], line.get(0, Integer(0))
    if s.is_number or s.is_real is not True or d.is_real is not True:
        return None
    nonzero = ctx.truth(ne(s, 0))
    if nonzero is True:
        return None
    if isinstance(values, FiniteSet):
        generic: Set = finite_set(*[_simplify(cancel((as_expr(v) - d)/s)) for v in values.args])
    elif isinstance(values, ImageSet) and len(values.variables) == 1 and values.base_sets == (Integers,) \
            and isinstance(values.image, Expr):
        k = values.variables[0]
        generic = image_set(Tuple(k), cancel((values.image - d)/s), Integers)
    else:
        return None
    member = _membership_condition(d, values)
    if member is None:
        return None
    pieces: list[Set] = []
    if nonzero is None:
        pieces.append(condition_set(x, ne(s, 0), generic))
    at_zero = and_(eq(s, 0), member)
    if ctx.truth(at_zero) is not False and at_zero is not false:
        pieces.append(condition_set(x, at_zero, Reals))
    return union(*pieces) if pieces else EmptySet


def _argument_preimage(u: Expr, x: Symbol, values: Set, ctx: _Context) -> Optional[Set]:
    """The set of ``x`` with ``u(x)`` in the set of values."""
    if u == x:
        if isinstance(values, FiniteSet):
            return finite_set(*[_simplify(as_expr(v)) for v in values.args])
        return values
    if isinstance(values, EmptySetClass):
        return EmptySet
    if isinstance(values, (FiniteSet, ImageSet)):
        sloped = _vanishing_slope(u, x, values, ctx)
        if sloped is not None:
            return sloped
    if isinstance(values, (SetUnion, Intersection)):
        members: list[Set] = []
        for a in values.args:
            member = _argument_preimage(u, x, _set(a), ctx)
            if member is None:
                return None
            members.append(member)
        return union(*members) if isinstance(values, SetUnion) else intersection(*members)
    if isinstance(values, FiniteSet):
        pieces: list[Set] = []
        for v in values.args:
            relation = eq(u, as_expr(v))
            # (sin(x) = log(2) for exp(sin(x)) = 2 by asin, not by the arctangent of half the angle)
            piece = _inverse_function(relation, x, ctx) if isinstance(u, (Sin, Cos, Tan, Cot)) else None
            if piece is None:
                piece = _solve_real(relation, x, ctx)
            if piece is None:
                return None
            if isinstance(piece, FiniteSet):
                piece = finite_set(*[_simplify(as_expr(e)) for e in piece.args])
            pieces.append(piece)
        return union(*pieces) if pieces else EmptySet
    if isinstance(values, Interval):
        conditions: list[Boolean] = []
        if values.start != NegativeInfinity():
            conditions.append(u > values.start if values.left_open else u >= values.start)
        if values.end != oo:
            conditions.append(u < values.end if values.right_open else u <= values.end)
        if not conditions:
            return _where_real(u, x, ctx)
        return _solve_real(and_(*conditions), x, ctx)
    if isinstance(values, RealsClass):
        return _where_real(u, x, ctx)
    if isinstance(values, ImageSet):
        variables, image = values.variables, values.image
        if len(variables) != 1 or values.base_sets != (Integers,) or not isinstance(image, Expr):
            return None
        k = variables[0]
        inner = _solve_real(eq(u, image), x, ctx)
        if inner is None:
            return None
        return _parametric_union(inner, k)
    return None


def _where_real(u: Expr, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real ``x`` at which the argument of a kernel is a real number
    (``[0, oo)`` for ``sqrt(x)``: ``exp(sqrt(x)) > -1`` was the whole
    real line)."""
    real: dict[Basic, Basic] = {s: Dummy(s.name, real=True) for s in (x,) if s.is_real is not True}
    if as_expr(u._xreplace_evaluated(real)).is_real is True:
        return Reals
    parts = [_solve_real(relation, x, ctx) for relation in (u >= 0, u < 0)]
    found = [part for part in parts if part is not None]
    return union(*found) if len(found) == len(parts) else None


def _real_condition(e: Expr, k: Symbol) -> Boolean:
    """A condition on ``k`` for ``e`` to be real: ``b >= 0`` for a real
    nonzero number times the square root of ``b`` (``-sqrt(2)*sqrt(k)*sqrt(pi)``:
    its condition was written ``-oo < -sqrt(2)*sqrt(k)*sqrt(pi) < oo``, which
    is no condition on a number which is not real)."""
    base, power = e.as_base_exp()
    if e.could_extract_minus_sign():
        base, power = (-e).as_base_exp()
    if isinstance(power, Rational) and power.q == 2 and not base.has(I):
        return base >= 0
    factor, dependent = e.as_independent(k, as_Add=False)
    if factor.is_number and factor.is_real is True and factor.is_zero is False and dependent != e:
        return _real_condition(dependent, k)
    return contains(e, Reals)


def _integer_bounds(condition: Boolean, k: Symbol) -> Optional[tuple[Optional[int], Optional[int]]]:
    """The least and the greatest integer ``k`` at which a conjunction of
    inequalities linear in ``k`` with real numbers for coefficients holds
    (``None`` for no bound); ``None`` for another condition."""
    low: Optional[int] = None
    high: Optional[int] = None
    for c in (condition.args if isinstance(condition, And) else (condition,)):
        if not isinstance(c, Relational) or c.rel_op not in ('<', '<=', '>', '>=') or c.free_symbols != {k}:
            return None
        line = _coefficients(c.lhs - c.rhs, k)
        if line is None or set(line) - {0, 1} or 1 not in line:
            return None
        p, q = line[1], line.get(0, Integer(0))
        if not (p.is_number and q.is_number and p.is_real is True and q.is_real is True) or p.is_zero is not False:
            return None
        op = c.rel_op if p.is_positive is True else _FLIPPED[c.rel_op]
        bound = -q/p
        rounded = floor(bound) if op in ('>', '<=') else ceiling(bound)
        if not isinstance(rounded, Integer):
            return None
        value = int(rounded.p)
        if op == '>':
            low = value + 1 if low is None else max(low, value + 1)
        elif op == '>=':
            low = value if low is None else max(low, value)
        elif op == '<':
            high = value - 1 if high is None else min(high, value - 1)
        else:
            high = value if high is None else min(high, value)
    return low, high


def _integer_images(image: Expr, k: Symbol, condition: Boolean) -> Set:
    """The images of the integers ``k`` at which the condition holds: a
    half-line of them as the natural numbers (``log(2*pi*k)`` for ``k >=
    1`` over ``Naturals``, shifted otherwise), a bounded range as a finite
    set, ``ConditionSet(k, condition, Integers)`` for another condition."""
    if condition is true:
        return image_set(Tuple(k), image, Integers)
    if condition is false:
        return EmptySet
    bounds = _integer_bounds(condition, k)
    if bounds is None:
        return image_set(Tuple(k), image, condition_set(k, condition, Integers))
    low, high = bounds
    if low is not None and high is not None:
        if high < low:
            return EmptySet
        if high - low <= 32:
            return finite_set(*[as_expr(image._xreplace_evaluated({k: Integer(i)})) for i in range(low, high + 1)])
        return image_set(Tuple(k), image, condition_set(k, condition, Integers))
    if low is not None:
        if low in (0, 1):
            return image_set(Tuple(k), image, Naturals0 if low == 0 else Naturals)
        return image_set(Tuple(k), as_expr(image._xreplace_evaluated({k: k + low})), Naturals0)
    if high is not None:
        return image_set(Tuple(k), as_expr(image._xreplace_evaluated({k: high - k})), Naturals0)
    return image_set(Tuple(k), image, Integers)


def _parametric_union(solutions: Set, k: Symbol) -> Optional[Set]:
    """The union over the integers ``k`` of a set depending on ``k``."""
    if isinstance(solutions, FiniteSet):
        return union(*[_image(as_expr(e), k) for e in solutions.args])
    if isinstance(solutions, EmptySetClass):
        return solutions
    if isinstance(solutions, SetUnion):
        members: list[Set] = []
        for a in solutions.args:
            member = _parametric_union(_set(a), k)
            if member is None:
                return None
            members.append(member)
        return union(*members)
    if isinstance(solutions, ConditionSet) and solutions.condition.free_symbols <= {k} \
            and isinstance(solutions.base_set, FiniteSet):
        # (the values for some integers only: exp(x) = 2*pi*k for k > 0, for sin(exp(x)) = 0, which was
        # left unsolved)
        condition = solutions.condition
        return union(*[_integer_images(as_expr(e), k, condition) for e in solutions.base_set.args])
    if isinstance(solutions, Intersection) and len(solutions.args) == 2 and Reals in solutions.args:
        other = _set([a for a in solutions.args if a != Reals][0])
        if isinstance(other, FiniteSet):
            # the members which are real: for the integers satisfying a condition
            images: list[Set] = []
            for e in other.args:
                e_ = as_expr(e)
                images.append(_integer_images(e_, k, _real_condition(e_, k)))
            return union(*images)
    return None


def _polynomial(formula: Boolean, x: Symbol) -> bool:
    """Polynomial in ``x`` with rational coefficients."""
    for atom in _atoms(formula):
        coefficients = _coefficients(atom.lhs - atom.rhs, x)
        if coefficients is None or not all(c.is_rational is True for c in coefficients.values()):
            return False
    return True


def _cad_set(formula: Boolean, x: Symbol) -> Set:
    """The solution set by the CAD of a formula which is polynomial in
    ``x`` with rational coefficients once the sides of its relations are
    subtracted and expanded (:func:`_polynomial`): its relations as
    ``lhs - rhs op 0``, expanded. The CAD reads the sides as they are
    written, and refuses ``1/x < 1 + 1/x``, whose difference is a number
    (sympy/sympy#32063 IT2); the domain of the sides is the caller's
    (:func:`_where_defined`, the conditions of the domain rule)."""
    def difference(atom: Relational) -> Boolean:
        coefficients = _coefficients(atom.lhs - atom.rhs, x)
        if coefficients is None:
            return atom
        return _relation(atom.rel_op, _polynomial_expr(coefficients, x), Integer(0))

    return solution_set(_map_atoms(formula, difference), x)


def _linear_solution(relation: Relational, x: Symbol) -> Optional[Set]:
    """The real solutions of a relation linear in ``x``, the leading
    coefficient a real number of known sign, the other one real (SymPy's
    ``solveset`` of one, natively), ``None`` for the others."""
    coefficients = _coefficients(relation.lhs - relation.rhs, x)
    if coefficients is None or set(coefficients) - {0, 1} or 1 not in coefficients:
        return None
    # the constant term unexpanded: expanding writes log(4) as 2*log(2)
    a, b = coefficients[1], as_expr((relation.lhs - relation.rhs).subs(x, Integer(0)))
    if not (a.is_number and a.is_real is True and b.is_real is True):
        return None
    if a.is_positive is True:
        op = relation.rel_op
    elif a.is_negative is True:
        op = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}[relation.rel_op]
    else:
        return None
    root = -b/a
    if op == '==':
        return finite_set(root)
    if op == '!=':
        return union(interval(NegativeInfinity(), root, True, True), interval(root, oo, True, True))
    if op in ('>', '>='):
        return interval(root, oo, op == '>', True)
    return interval(NegativeInfinity(), root, True, op == '<')


def _polynomial_square_root(d: Expr) -> Optional[Expr]:
    """``q`` with ``d = q**2`` for a polynomial ``d`` in its symbols
    with rational coefficients which is a square of one (``r - 1`` for
    ``r**2 - 2*r + 1``); ``None`` otherwise."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import factor_list
    if not d.free_symbols or not d.is_polynomial(*sorted(d.free_symbols, key=lambda s: s.name)):
        return None
    try:
        constant, factors = factor_list(d)
    except (BasePolynomialError, NotImplementedError, TypeError, ValueError):
        return None
    if not isinstance(constant, Rational) or constant.is_positive is not True:
        return None
    root = pow(constant, Rational(1, 2))
    if not isinstance(root, Rational):
        return None
    found: Expr = root
    for base, multiplicity in factors:
        if not isinstance(multiplicity, Integer) or multiplicity.p % 2:
            return None
        found = found*pow(base, Integer(multiplicity.p//2))
    return expand(found)


def _quadratic_inequality(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an inequality which is quadratic in ``x``
    with real parameters in the other coefficients and a number of known
    sign for the leading one, by cases on the sign of the discriminant:
    for ``x**2 + b*x + c`` and ``d = b**2/4 - c``, the polynomial is
    negative between the roots ``-b/2 - sqrt(d)`` and ``-b/2 + sqrt(d)``
    where ``d > 0`` and nowhere otherwise, and it vanishes at the roots
    where ``d >= 0``. Where ``d`` is the square of a polynomial ``q`` in
    the parameters the roots are ``-b/2 - q`` and ``-b/2 + q``, in this
    order for ``q > 0`` and in the other for ``q < 0``. ``None`` for
    another formula. (These inequalities were left unsolved: ``x**2 - 1
    < r`` was ``ConditionSet(x, r > x**2 - 1, Reals)``.)"""
    if not isinstance(formula, Relational) or formula.rel_op not in ('<', '<=', '>', '>='):
        return None
    coefficients = _coefficients(formula.lhs - formula.rhs, x)
    if coefficients is None or set(coefficients) - {0, 1, 2} or 2 not in coefficients:
        return None
    lead = coefficients[2]
    if lead.free_symbols or lead.is_real is not True:
        return None
    op = formula.rel_op
    if lead.is_negative is True:
        op = {'<': '>', '<=': '>=', '>': '<', '>=': '<='}[op]
    elif lead.is_positive is not True:
        return None
    zero = Integer(0)
    b, c = expand(coefficients.get(1, zero)/lead), expand(coefficients.get(0, zero)/lead)
    if not (b.free_symbols or c.free_symbols) or b.is_real is not True or c.is_real is not True:
        return None
    middle, quarter = expand(-b/2), expand(b**2/4 - c)

    def statement(op_: str, e: Expr) -> Boolean:
        return _tidy(_parameter_statement(_relation(op_, e, zero)))

    # the conditions under which there are two roots, with the roots in their order; one root; none
    two: list[tuple[Boolean, Expr, Expr]]
    double: Boolean = false
    none: Boolean = false
    q = _polynomial_square_root(quarter)
    if not quarter.free_symbols:
        if quarter.is_positive is not True:
            # (no real root, or a double one, for every value of the parameters: left to the others)
            return None
        root = pow(quarter, Rational(1, 2))
        two = [(true, expand(middle - root), expand(middle + root))]
    elif q is not None:
        two = [(statement('>', q), expand(middle - q), expand(middle + q)),
               (statement('<', q), expand(middle + q), expand(middle - q))]
        double = statement('==', q)
    else:
        root = pow(quarter, Rational(1, 2))
        two = [(statement('>', quarter), middle - root, middle + root)]
        double, none = statement('==', quarter), statement('<', quarter)
    below, above = NegativeInfinity(), oo
    pieces: list[tuple[Boolean, Set]] = []
    try:
        for condition, low, high in two:
            if op == '<':
                pieces.append((condition, interval(low, high, True, True)))
            elif op == '<=':
                pieces.append((condition, interval(low, high)))
            elif op == '>':
                pieces.append((condition, union(interval(below, low, True, True), interval(high, above, True, True))))
            else:
                pieces.append((condition, union(interval(below, low, True, False), interval(high, above, False, True))))
        if op == '<=':
            pieces.append((double, finite_set(middle)))
        elif op == '>':
            pieces.append((double, union(interval(below, middle, True, True), interval(middle, above, True, True))))
            pieces.append((none, Reals))
        elif op == '>=':
            pieces.append((_tidy(or_(double, none)) if q is not None or not quarter.free_symbols
                           else statement('<=', quarter), Reals))
    except ValueError:
        return None
    found: list[Set] = []
    for whole, members in pieces:
        # (a condition which is a union of intervals of the parameter, r**2/4 - 1 > 0, one by one)
        for condition in alternatives(whole):
            truth = ctx.truth(condition)
            if truth is False or isinstance(members, EmptySetClass):
                continue
            found.append(members if truth is True else condition_set(x, condition, members))
    return union(*found) if found else EmptySet


_FLIPPED: Final[dict[str, str]] = {'<': '>', '<=': '>=', '>': '<', '>=': '<='}


def _half_line(op: str, bound: Expr) -> Set:
    """The real ``x`` with ``x op bound``."""
    if op in ('>', '>='):
        return interval(bound, oo, op == '>', True)
    return interval(NegativeInfinity(), bound, True, op == '<')


def alternatives(condition: Boolean) -> list[Boolean]:
    """The conditions of which a condition on the parameters is the
    disjunction: each is a condition of its own in the answers (``r >
    2`` and ``r < -2`` for ``(r > 2) | (r < -2)``)."""
    return [_boolean(c) for c in condition.args] if isinstance(condition, Or) else [condition]


def _parameter_on_the_left(condition: Boolean) -> Boolean:
    """``r >= 2`` for ``2 <= r``."""
    turned = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}
    return _map_atoms(condition, lambda a: _relation(turned[a.rel_op], a.rhs, a.lhs)
                      if a.lhs.is_number and not a.rhs.is_number else a)


@lru_cache(maxsize=2048)
def _solved_condition(condition: Boolean, parameter: Symbol) -> Set:
    """The solution set in the real parameter of a condition made of
    polynomial relations with rational coefficients in it, in radicals
    (kept: the same conditions are met again and again, in the cases of
    one inequality and from one inequality to the next)."""
    return in_radicals(_cad_set(condition, parameter))


def truth_alone(condition: Boolean) -> tuple[bool, Truth]:
    """Whether a condition on the parameters is decided by solving it
    (polynomial relations with rational coefficients in one parameter,
    a real symbol without another flag, and bounds of it by real
    algebraic numbers: :func:`_tidy`), and then whether it holds:
    ``True`` or ``False`` for every value of the parameter, ``None``
    when it holds at some values and fails at others. No assumption on
    the parameter is read: for the conditions which the assumptions say
    nothing about, which were asked of them at 0.1 s each."""
    if isinstance(condition, BooleanTrue):
        return True, True
    if isinstance(condition, BooleanFalse):
        return True, False
    symbols = condition.free_symbols
    if len(symbols) != 1 or not _relations_only(condition):
        return False, None
    parameter = next(iter(symbols))
    if parameter.is_real is not True or set(parameter.given_assumptions) - {'real', 'commutative'}:
        return False, None
    # (with the bounds which are not rational numbers, the ends of the conditions tidied before)
    tidied = _tidy(condition)
    if isinstance(tidied, BooleanTrue):
        return True, True
    if isinstance(tidied, BooleanFalse):
        return True, False
    if tidied is condition:
        return False, None
    return True, None


def _condition_parts(condition: Boolean) -> list[Boolean]:
    """A condition on the parameters as conditions which exclude each
    other and whose disjunction it is: for polynomial relations with
    rational coefficients in one real parameter, the relations of the
    intervals and the equations of the points of its solution set
    (``[r < -2, r > 2]`` for ``r**2 - 4 > 0``, ``[]`` for a
    contradiction); the condition itself otherwise."""
    if isinstance(condition, BooleanTrue):
        return [true]
    if isinstance(condition, BooleanFalse):
        return []
    symbols = condition.free_symbols
    if len(symbols) != 1 or not _relations_only(condition):
        return [condition]
    parameter = next(iter(symbols))
    if parameter.is_real is not True or not _polynomial(condition, parameter):
        return [condition]
    solved = _solved_condition(condition, parameter)
    parts: list[Boolean] = []
    for member in (solved.args if isinstance(solved, SetUnion) else (solved,)):
        if isinstance(member, EmptySetClass):
            continue
        if isinstance(member, RealsClass):
            parts.append(true)
        elif isinstance(member, FiniteSet):
            parts.extend(eq(parameter, as_expr(e)) for e in member.args)
        elif isinstance(member, Interval):
            parts.append(_parameter_on_the_left(member.as_relational(parameter)))
        else:
            return [condition]
    return parts


def _sign_parts(op: str, e: Expr) -> list[Boolean]:
    """The parts (:func:`_condition_parts`) of the condition ``e op 0``
    on the parameters."""
    return _condition_parts(_parameter_statement(_relation(op, e, Integer(0))))


def _both(first: Boolean, second: Boolean) -> list[Boolean]:
    """The parts of a conjunction of two conditions on the parameters."""
    if isinstance(first, BooleanTrue):
        return _condition_parts(second)
    if isinstance(second, BooleanTrue):
        return _condition_parts(first)
    return _condition_parts(and_(first, second))


def _real_zeros(e: Expr) -> Optional[tuple[Symbol, list[Expr]]]:
    """The parameter and its real values at which ``e`` vanishes, for a
    polynomial with rational coefficients in one real parameter whose
    real roots are written in radicals; ``None`` for another
    expression."""
    symbols = e.free_symbols
    if len(symbols) != 1:
        return None
    parameter = next(iter(symbols))
    equation = eq(e, Integer(0))
    if parameter.is_real is not True or not isinstance(equation, Relational) or not _polynomial(equation, parameter):
        return None
    solved = in_radicals(_cad_set(equation, parameter))
    if isinstance(solved, EmptySetClass):
        return parameter, []
    if not isinstance(solved, FiniteSet):
        return None
    zeros = [as_expr(v) for v in solved.args]
    if any(v.free_symbols or v.is_real is not True or not v.is_algebraic for v in zeros):
        return None
    return parameter, zeros


def _at_zeros(e: Expr, others: list[Expr]) -> Optional[list[tuple[Boolean, list[Expr]]]]:
    """The cases in which ``e`` vanishes with the other expressions
    there: at each real zero ``v`` of ``e`` in its one parameter ``p``
    the condition ``Eq(p, v)`` and the others at ``p = v``
    (:func:`_real_zeros`); the condition ``Eq(e, 0)`` and the others as
    they are otherwise. ``None`` when a value there is not a real
    number."""
    zeros = _real_zeros(e)
    if zeros is None:
        vanishing = _parameter_statement(_relation('==', e, Integer(0)))
        return [(vanishing, others)] if vanishing is not false else []
    parameter, values = zeros
    cases: list[tuple[Boolean, list[Expr]]] = []
    for value in values:
        try:
            there = [as_expr(o.subs(parameter, value)) for o in others]
        except (TypeError, ValueError):
            return None
        if any(o.is_real is not True for o in there):
            return None
        cases.append((eq(parameter, value), there))
    return cases


def _linear_pieces(b: Expr, c: Expr, op: str, under: Boolean) -> Optional[list[tuple[Boolean, Set]]]:
    """The real ``x`` with ``b*x + c op 0`` as sets under conditions on
    the parameters which exclude each other, each joined with the
    condition ``under``: the half-line from ``-c/b`` on the side which
    the sign of ``b`` tells, and where ``b = 0`` the real line under
    ``c op 0``."""
    pieces: list[tuple[Boolean, Set]] = []
    if b != 0:
        bound = cancel(-c/b)
        for positive in _sign_parts('>', b):
            pieces.extend((where, _half_line(op, bound)) for where in _both(under, positive))
        for negative in _sign_parts('<', b):
            pieces.extend((where, _half_line(_FLIPPED[op], bound)) for where in _both(under, negative))
    at_zero = _at_zeros(b, [c])
    if at_zero is None:
        return None
    for vanishing, there in at_zero:
        for where in _both(under, vanishing):
            for holds in _sign_parts(op, there[0]):
                pieces.extend((both, Reals) for both in _both(where, holds))
    return pieces


def _quadratic_pieces(a: Expr, b: Expr, c: Expr, op: str) -> Optional[list[tuple[Boolean, Set]]]:
    """The real ``x`` with ``a*x**2 + b*x + c op 0`` as sets under
    conditions on the parameters which exclude each other, by cases on
    the signs of ``a`` and of the discriminant ``d = b**2 - 4*a*c``:
    where ``a > 0`` the polynomial is negative between the roots ``(-b
    - sqrt(d))/(2*a)`` and ``(-b + sqrt(d))/(2*a)`` for ``d > 0`` and
    nowhere otherwise, and vanishes at ``-b/(2*a)`` for ``d = 0``;
    where ``a < 0`` the roots are in the other order and the polynomial
    is positive between them; where ``a = 0`` the inequality is linear
    (:func:`_linear_pieces`). A discriminant which is the square of a
    polynomial ``q`` gives the roots ``(-b - q)/(2*a)`` and ``(-b +
    q)/(2*a)``, ordered by the signs of ``q`` and ``a``."""
    two, half = Integer(2), Rational(1, 2)
    d = expand(b**2 - 4*a*c)
    parameters = sorted(a.free_symbols | b.free_symbols | c.free_symbols, key=lambda s: s.name)
    q = _polynomial_square_root(d)
    # the conditions under which there are two roots, with the nonnegative root of the discriminant
    roots: list[tuple[Boolean, Expr]]
    double: list[Boolean]
    none: list[Boolean]
    if q is not None:
        roots = [(where, q) for where in _sign_parts('>', q)] + [(where, -q) for where in _sign_parts('<', q)]
        double, none = _sign_parts('==', q), []
    else:
        roots = [(where, pow(d, half)) for where in _sign_parts('>', d)]
        double, none = _sign_parts('==', d), _sign_parts('<', d)
    below, above = NegativeInfinity(), oo
    middle = cancel(-b/(two*a))
    pieces: list[tuple[Boolean, Set]] = []
    for positive in (True, False):
        # (a*x**2 + b*x + c op 0 is x**2 + (b/a)*x + c/a op 0 with the inequality turned for a < 0)
        turned = op if positive else _FLIPPED[op]
        for lead in _sign_parts('>' if positive else '<', a):
            for where, root in roots:
                if positive:
                    low, high = (-b - root)/(two*a), (-b + root)/(two*a)
                else:
                    low, high = (-b + root)/(two*a), (-b - root)/(two*a)
                if root.is_polynomial(*parameters):
                    low, high = cancel(low), cancel(high)
                members: Set
                if turned == '<':
                    members = interval(low, high, True, True)
                elif turned == '<=':
                    members = interval(low, high)
                elif turned == '>':
                    members = union(interval(below, low, True, True), interval(high, above, True, True))
                else:
                    members = union(interval(below, low, True, False), interval(high, above, False, True))
                pieces.extend((both, members) for both in _both(lead, where))
            for where in double:
                if turned == '<=':
                    members = finite_set(middle)
                elif turned == '>':
                    members = union(interval(below, middle, True, True), interval(middle, above, True, True))
                elif turned == '>=':
                    members = Reals
                else:
                    continue
                pieces.extend((both, members) for both in _both(lead, where))
            if turned in ('>', '>='):
                for where in none:
                    pieces.extend((both, Reals) for both in _both(lead, where))
    at_zero = _at_zeros(a, [b, c])
    if at_zero is None:
        return None
    for vanishing, there in at_zero:
        linear = _linear_pieces(there[0], there[1], op, vanishing)
        if linear is None:
            return None
        pieces.extend(linear)
    return pieces


def _merged_pieces(pieces: list[tuple[Boolean, Set]]) -> list[tuple[Boolean, Set]]:
    """Sets under conditions on the parameters which exclude each
    other, those under ``Eq(parameter, value)`` written at that value,
    and the conditions of equal sets joined where their disjunction is
    one interval of the parameter (the real line under ``r <= 0`` for
    the real line under ``r < 0`` and under ``Eq(r, 0)``)."""
    written: list[tuple[Boolean, Set]] = []
    for condition, members in pieces:
        at_value = _parameter_value(condition)
        if at_value is not None:
            try:
                members = _set(members.subs(at_value[0], at_value[1]))
            except (TypeError, ValueError):
                pass
        # (the intervals of a union one by one: one of them may be the same under several conditions)
        for part in (members.args if isinstance(members, SetUnion) else (members,)):
            if not isinstance(part, EmptySetClass):
                written.append((condition, _set(part)))
    merged: list[tuple[Boolean, Set]] = []
    while written:
        condition, members = written.pop(0)
        changed = True
        while changed:
            changed = False
            for index, (other, others) in enumerate(written):
                if others != members:
                    continue
                joined = _condition_parts(or_(condition, other))
                if len(joined) == 1 and not isinstance(joined[0], Or):
                    condition = joined[0]
                    del written[index]
                    changed = True
                    break
        merged.append((condition, members))
    return merged


def _parametric_inequality(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an inequality which is linear or quadratic
    in ``x`` with a leading coefficient which depends on the
    parameters, the coefficients polynomials in real parameters: by
    cases on the sign of the leading coefficient (where it vanishes the
    inequality of the lower degree is solved, at each value of the
    parameter when it is one parameter) and of the discriminant, each
    boundary a case of its own (:func:`_quadratic_pieces`,
    :func:`_linear_pieces`); so is one with a number for leading
    coefficient and parameters in the others which
    :func:`_quadratic_inequality` leaves. ``None`` for another formula. (These were
    left unsolved: ``r*x < 1`` was ``ConditionSet(x, r*x < 1, Reals)``,
    and so were ``r*x**2 - 1 < 0`` and ``(r - 1)*x**2 + r*x + 1 >
    0``.)"""
    if not isinstance(formula, Relational) or formula.rel_op not in ('<', '<=', '>', '>='):
        return None
    coefficients = _coefficients(formula.lhs - formula.rhs, x)
    if coefficients is None or set(coefficients) - {0, 1, 2} or not (set(coefficients) & {1, 2}):
        return None
    degree = max(coefficients)
    zero = Integer(0)
    a, b, c = coefficients.get(2, zero), coefficients.get(1, zero), coefficients.get(0, zero)
    parameters = sorted(a.free_symbols | b.free_symbols | c.free_symbols, key=lambda s: s.name)
    # (a leading coefficient which is a number too, where the inequality is not solved before: x > r**2
    # beside a statement on the unknown, (x + r)**2 > 0, of which the discriminant is zero for every r)
    if not parameters or any(e.is_real is not True or not e.is_polynomial(*parameters) for e in (a, b, c)):
        return None
    try:
        pieces = _quadratic_pieces(a, b, c, formula.rel_op) if degree == 2 \
            else _linear_pieces(b, c, formula.rel_op, true)
    except ValueError:
        return None
    if pieces is None:
        return None
    found: list[Set] = []
    for condition, members in _merged_pieces(pieces):
        truth = ctx.truth(condition)
        if truth is False:
            continue
        found.append(members if truth is True else condition_set(x, condition, members))
    return union(*found) if found else EmptySet


def _monotone_inequality(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an inequality ``q(x) + c op 0`` with ``q``
    a polynomial of odd degree at least 3 with rational coefficients
    which is monotone on the real line (its derivative has one sign: no
    real number satisfies ``q'(x) < 0``, or none ``q'(x) > 0``, which
    the cylindrical decomposition decides) and ``c`` a real expression
    in the parameters: the half-line from the one real root of ``q(x) +
    c``, on the side which the direction of ``q`` tells. The root is
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`,
    its only real root, for every value of the parameters (a binomial is
    solved in radicals before, by :func:`_binomial_inequality`).
    ``None`` for another formula. (These were left unsolved:
    ``ConditionSet(x, r - x**3 - x < 0, Reals)`` for ``x**3 + x - r >
    0``.)"""
    if not isinstance(formula, Relational) or formula.rel_op not in ('<', '<=', '>', '>='):
        return None
    coefficients = _coefficients(formula.lhs - formula.rhs, x)
    if coefficients is None:
        return None
    degree = max(coefficients) if coefficients else 0
    if degree < 3 or degree % 2 == 0:
        return None
    constant = coefficients.get(0, Integer(0))
    powers = {k: c for k, c in coefficients.items() if k != 0}
    if not constant.free_symbols or constant.is_real is not True or any(not isinstance(c, Rational) for c in powers.values()):
        return None
    derivative = add(*[mul(Integer(k), c, pow(x, k - 1)) for k, c in powers.items()])
    if isinstance(solution_set(lt(derivative, 0), x), EmptySetClass):
        op = formula.rel_op
    elif isinstance(solution_set(gt(derivative, 0), x), EmptySetClass):
        op = _FLIPPED[formula.rel_op]
    else:
        return None
    from sympy_extras.polys.cad.indexedroot import indexed_root
    return _half_line(op, indexed_root(_polynomial_expr(coefficients, x), x, 0))


def _binomial_inequality(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an inequality ``k*x**n + c op 0`` with ``n
    >= 3`` and real expressions ``k`` and ``c`` in the parameters, by
    cases on the sign of ``k`` and of ``t = -c/k``, with which ``x**n``
    is compared. For an odd ``n`` they are the half-line from the real
    ``n``-th root of ``t``, written as the roots of the equation are
    (``t**(1/n)`` under ``t >= 0``, ``-(-t)**(1/n)`` under ``t < 0``:
    the principal root of a negative number is not real); for an even
    ``n`` the interval between ``-t**(1/n)`` and ``t**(1/n)``, or the
    two half-lines outside it, where ``t > 0``, the point 0 or the line
    without it at ``t = 0``, and nothing or the real line where ``t <
    0``. Where ``k = 0`` they are the real line under ``c op 0``.
    ``None`` for another formula. (``x**4 - r > 0`` and ``r*x**3 - 1 >
    0`` were left unsolved: ``ConditionSet(x, r*x**3 - 1 > 0,
    Reals)``.)"""
    if not isinstance(formula, Relational) or formula.rel_op not in ('<', '<=', '>', '>='):
        return None
    coefficients = _coefficients(formula.lhs - formula.rhs, x)
    if not coefficients or max(coefficients) < 3 or set(coefficients) - {0, max(coefficients)}:
        return None
    degree = max(coefficients)
    k, c = coefficients[degree], coefficients.get(0, Integer(0))
    if not (k.free_symbols or c.free_symbols) or k.is_real is not True or c.is_real is not True:
        return None
    t, exponent, zero = cancel(-c/k), Rational(1, degree), Integer(0)
    below, above = NegativeInfinity(), oo
    pieces: list[tuple[Boolean, Set]] = []
    try:
        for positive in (True, False):
            # (k*x**n + c op 0 is x**n op t, with the inequality turned for k < 0)
            op = formula.rel_op if positive else _FLIPPED[formula.rel_op]
            # the sign of t under that of k
            sign = t if not k.free_symbols else expand(-c if positive else c)
            for lead in _sign_parts('>' if positive else '<', k):
                found: list[tuple[str, Set]]
                if degree % 2:
                    found = [('>=', _half_line(op, pow(t, exponent))), ('<', _half_line(op, -pow(-t, exponent)))]
                else:
                    root = pow(t, exponent)
                    if op in ('<', '<='):
                        found = [('>', interval(-root, root, op == '<', op == '<'))]
                        if op == '<=':
                            found.append(('==', finite_set(zero)))
                    else:
                        found = [('>', union(interval(below, -root, True, op == '>'),
                                             interval(root, above, op == '>', True)))]
                        if op == '>':
                            found.append(('==', union(interval(below, zero, True, True),
                                                      interval(zero, above, True, True))))
                        found.append(('<' if op == '>' else '<=', Reals))
                for side, members in found:
                    for where in _sign_parts(side, sign):
                        pieces.extend((both, members) for both in _both(lead, where))
    except ValueError:
        return None
    at_zero = _at_zeros(k, [c]) if k.free_symbols else []
    if at_zero is None:
        return None
    for vanishing, there in at_zero:
        for holds in _sign_parts(formula.rel_op, there[0]):
            pieces.extend((both, Reals) for both in _both(vanishing, holds))
    return _decided_pieces(_merged_pieces(pieces), x, ctx)


def _decided_pieces(pieces: list[tuple[Boolean, Set]], x: Symbol, ctx: _Context) -> Set:
    """The union of sets under conditions on the parameters, without
    those whose condition fails and with those whose condition holds for
    every value of the parameters under no condition."""
    found: list[Set] = []
    for whole, members in pieces:
        for condition in alternatives(whole):
            truth = ctx.truth(condition)
            if truth is False or isinstance(members, EmptySetClass):
                continue
            found.append(members if truth is True else condition_set(x, condition, members))
    return union(*found) if found else EmptySet


#: the part of the time limit which the cylindrical decomposition of an inequality with parameters may take
DECOMPOSITION_SHARE: Final[int] = 3


def _decomposed_inequality(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an inequality of degree at least 3 in ``x``
    whose coefficients are polynomials with rational coefficients in
    real parameters, by the cases of the cylindrical decomposition with
    the parameters first
    (:func:`~sympy_extras.polys.cad.cylindrical.cylindrical_cases`, as
    ``cases=True`` writes them): the roots are indexed real roots, whose
    number is constant in each case (one or three for ``x**3 - x - r``,
    by the side of ``2*sqrt(3)/9`` on which ``Abs(r)`` is), and the
    values of the parameter at which two roots meet are cases of their
    own. ``None`` for another formula, or where the decomposition takes
    more than a part of the time limit. (``x**3 - x - r > 0`` was left
    unsolved: ``ConditionSet(x, r - x**3 + x < 0, Reals)``.)"""
    if not isinstance(formula, Relational) or formula.rel_op not in ('<', '<=', '>', '>='):
        return None
    difference = formula.lhs - formula.rhs
    coefficients = _coefficients(difference, x)
    if not coefficients or max(coefficients) < 3:
        return None
    parameters = sorted(difference.free_symbols - {x}, key=lambda s: s.name)
    if not parameters or any(parameter.is_real is not True for parameter in parameters):
        return None
    zero = Integer(0)
    for c in coefficients.values():
        numbers = Poly(c, *parameters).coeffs() if c.free_symbols and c.is_polynomial(*parameters) else [c]
        if any(not isinstance(number, Rational) for number in numbers):
            return None
    from sympy_extras.polys.cad.cylindrical import cylindrical_cases
    relation = _relation(formula.rel_op, _polynomial_expr(coefficients, x), zero)
    limit = None if settings.timeout is None else settings.timeout/DECOMPOSITION_SHARE
    cases = attempt(lambda: cylindrical_cases(relation, parameters, [x]), limit, native=True)
    if cases is None:
        return None
    return _decided_pieces([(condition, members) for condition, members in cases], x, ctx)


def _higher_inequality(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of a polynomial inequality of degree at least
    3 with parameters: a binomial in radicals, a monotone polynomial by
    its one real root, another one by the cases of the cylindrical
    decomposition."""
    for method in (_binomial_inequality, _monotone_inequality, _decomposed_inequality):
        found = method(formula, x, ctx)
        if found is not None:
            return found
    return None


def _with_vanishing_lead(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of a polynomial equation in ``x`` whose leading
    coefficient has parameters and may vanish: those of the solver of the
    context where it does not, and those of the equation of the lower
    degree where it does, down to an equation free of ``x`` (every real
    ``x`` where its coefficients vanish). The solver of the context gives
    the generic solutions only: the kernel equation ``(b + c)*w**2 -
    2*a*w + c - b = 0`` of ``a*sin(x) + b*cos(x) = c`` lost the cases
    ``b + c = 0``. ``None`` for another formula, or a leading coefficient
    which is not zero."""
    if not isinstance(formula, Relational) or formula.rel_op != '==' or ctx.solver is None:
        return None
    coefficients = _coefficients(formula.lhs - formula.rhs, x)
    if not coefficients or max(coefficients) == 0:
        return None
    degree = max(coefficients)
    lead = coefficients[degree]
    if lead.is_number or lead.is_real is not True or ctx.truth(ne(lead, 0)) is True:
        return None
    lower = {d: c for d, c in coefficients.items() if d != degree}
    generic = ctx.solver(formula, x)
    if generic is None:
        return None
    pieces: list[Set] = [condition_set(x, ne(lead, 0), generic)]
    vanishing = eq(lead, 0)
    if ctx.truth(vanishing) is not False:
        rest: Optional[Set]
        if not lower or max(lower) == 0:
            constant = lower.get(0, Integer(0))
            rest = condition_set(x, eq(constant, 0), Reals) if constant != 0 else Reals
        else:
            relation = eq(_polynomial_expr(lower, x), 0)
            rest = _with_vanishing_lead(relation, x, ctx) if isinstance(relation, Relational) else None
            if rest is None:
                rest = _solve_real(relation, x, ctx)
        if rest is None:
            return None
        pieces.append(condition_set(x, vanishing, rest))
    return union(*pieces)


def _solve_real(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of a formula in ``x``: by the cylindrical
    algebraic decomposition when polynomial with rational coefficients,
    by the solver of the context (or the native port of SymPy's
    ``solveset``) when polynomial with other constant coefficients, through
    the kernels otherwise."""
    if isinstance(formula, BooleanTrue):
        return Reals
    if isinstance(formula, BooleanFalse):
        return EmptySet
    if not formula.has(x):
        return None
    if _polynomial(formula, x):
        return in_radicals(_cad_set(formula, x))
    if all((a.lhs - a.rhs).is_polynomial(x) for a in _atoms(formula)):
        # polynomial in x with transcendental constants or parameters
        quadratic = _quadratic_inequality(formula, x, ctx)
        if quadratic is not None:
            return quadratic
        parametric = _parametric_inequality(formula, x, ctx)
        if parametric is not None:
            return parametric
        higher = _higher_inequality(formula, x, ctx)
        if higher is not None:
            return higher
        if ctx.solver is not None:
            vanishing = _with_vanishing_lead(formula, x, ctx)
            if vanishing is not None:
                return vanishing
            return ctx.solver(formula, x)
        if isinstance(formula, Relational):
            linear = _linear_solution(formula, x)
            if linear is not None:
                return linear
            from .solveset import solveset
            return solveset(formula, x, Reals)
        if isinstance(formula, (And, Or)):
            parts: list[Set] = []
            for a in formula.args:
                part = _solve_real(_boolean(a), x, ctx)
                if part is None:
                    return None
                parts.append(part)
            return intersection(*parts) if isinstance(formula, And) else union(*parts)
        return None
    if ctx.depth > 3:
        return None
    return _solve_transcendental(formula, x, ctx.deeper())


#: the functions which :func:`_composed` takes for the variable of a formula
_COMPOSED = (Sin, Cos, Tan, Cot, Sinh, Cosh, Tanh, Coth, Asin, Acos, Atan, Acot, Asinh, Acosh, Atanh, Acoth, Asec, Acsc,
             Asech, Acsch)

#: a piece of the real domain of a real inverse function on which it is
#: monotone: the ends of the piece and whether they belong to it, the ends
#: of the range on the piece and whether they are taken, and whether the
#: function increases there
_MonotonePiece = tuple[Expr, Expr, bool, bool, Expr, Expr, bool, bool, bool]


def _monotone_pieces(g: Expr) -> Optional[tuple[Callable[[Expr], Expr], list[_MonotonePiece]]]:
    """The inverse of the real inverse trigonometric or hyperbolic function
    of ``g`` and the pieces of its real domain on which it is monotone.
    The ends at which the function is infinite are no points of the
    domain (``acoth(1)``, ``atanh(-1)`` and ``asech(0)`` are infinite:
    SymPy's ``solve_univariate_inequality`` gave them as solutions,
    sympy/sympy#32063 IT3); ``acot(0) = pi/2``, ``asec(1) = 0`` and
    ``acsc(-1) = -pi/2`` are taken, as SymPy defines them."""
    half, zero, one, minus_one = pi/2, Integer(0), Integer(1), Integer(-1)
    minus_oo = NegativeInfinity()
    if isinstance(g, Asin):
        return sin, [(minus_one, one, False, False, -half, half, False, False, True)]
    if isinstance(g, Acos):
        return cos, [(minus_one, one, False, False, zero, pi, False, False, False)]
    if isinstance(g, Atan):
        return tan, [(minus_oo, oo, True, True, -half, half, True, True, True)]
    if isinstance(g, Acot):
        return cot, [(zero, oo, False, True, zero, half, True, False, False),
                     (minus_oo, zero, True, True, -half, zero, True, True, False)]
    if isinstance(g, Asec):
        return sec, [(one, oo, False, True, zero, half, False, True, True),
                     (minus_oo, minus_one, True, False, half, pi, True, False, True)]
    if isinstance(g, Acsc):
        return csc, [(one, oo, False, True, zero, half, True, False, False),
                     (minus_oo, minus_one, True, False, -half, zero, False, True, False)]
    if isinstance(g, Asinh):
        return sinh, [(minus_oo, oo, True, True, minus_oo, oo, True, True, True)]
    if isinstance(g, Acosh):
        return cosh, [(one, oo, False, True, zero, oo, False, True, True)]
    if isinstance(g, Atanh):
        return tanh, [(minus_one, one, True, True, minus_oo, oo, True, True, True)]
    if isinstance(g, Acoth):
        return coth, [(one, oo, True, True, zero, oo, True, True, False),
                      (minus_oo, minus_one, True, True, minus_oo, zero, True, True, False)]
    if isinstance(g, Asech):
        return sech, [(zero, one, True, False, zero, oo, False, True, False)]
    if isinstance(g, Acsch):
        return csch, [(zero, oo, True, True, zero, oo, True, True, False),
                      (minus_oo, zero, True, True, minus_oo, zero, True, True, False)]
    return None


def _monotone_preimage(g: Expr, values: Interval) -> Optional[Set]:
    """The real ``u`` at which ``g = f(u)``, a real inverse trigonometric
    or hyperbolic function, takes a value in the interval: on each piece
    of its real domain where ``f`` is monotone, the values in its range
    there, mapped back by the inverse of ``f`` (the ends swapped where
    ``f`` decreases), an end of the range to the end of the piece where
    ``f`` takes it (``acoth(u) > 0`` at ``u > 1``: ``acoth(1)`` is
    infinite). ``None`` when an intersection is not decided (an end with
    a parameter)."""
    found = _monotone_pieces(g)
    if found is None:
        return None
    inverse, pieces = found
    members: list[Set] = []
    for low, high, low_open, high_open, bottom, top, bottom_open, top_open, increasing in pieces:
        met = intersection(values, interval(bottom, top, bottom_open, top_open))
        if isinstance(met, EmptySetClass):
            continue
        if isinstance(met, FiniteSet) and len(met.args) == 1:
            start, end, start_open, end_open = as_expr(met.args[0]), as_expr(met.args[0]), False, False
        elif isinstance(met, Interval):
            start, end, start_open, end_open = met.start, met.end, met.left_open, met.right_open
        else:
            return None
        # the ends of the values mapped back: an end of the range to the end of the piece where f takes it
        at_start = (low if increasing else high) if start == bottom else inverse(start)
        at_end = (high if increasing else low) if end == top else inverse(end)
        if increasing:
            members.append(interval(at_start, at_end, start_open, end_open))
        else:
            members.append(interval(at_end, at_start, end_open, start_open))
    return union(*members) if members else EmptySet


def _taken_at(g: Expr, v: Expr) -> list[Boolean]:
    """The relations ``g = v`` for a real value ``v``, whose disjunction it
    is: a power with a positive integer exponent by its base, ``+-v**(1/n)``
    where the sign of ``v`` is known."""
    if isinstance(g, Pow) and isinstance(g.exp, Integer) and g.exp.p > 1:
        if v.is_zero is True:
            return [_relation('==', g.base, v)]
        root = Rational(1, g.exp.p)
        if v.is_positive is True:
            u = pow(v, root)
            values = [u, -u] if g.exp.p % 2 == 0 else [u]
            return [_relation('==', g.base, w) for w in values]
        if v.is_negative is True:
            return [] if g.exp.p % 2 == 0 else [_relation('==', g.base, -pow(-v, root))]
    return [_relation('==', g, v)]


def _one_trigonometric_kernel(formula: Boolean, x: Symbol) -> bool:
    """Whether ``formula`` is an equation with parameters in which ``x``
    occurs only in one sine, cosine, tangent or cotangent ``g(u)``
    (``sin(x)**2 = a``), or hyperbolic one (``cosh(x) = a``): solved for
    ``g`` first by :func:`_composed`, and then ``g(u) = v`` by the inverse
    function (``acosh(a)`` rather than ``log(a + sqrt(a**2 - 1))`` under
    ``a + sqrt((a - 1)*(a + 1)) > 0``)."""
    if not isinstance(formula, Relational) or formula.rel_op != '==' or not formula.free_symbols - {x}:
        return False
    kernels = [a for a in formula.atoms(Sin, Cos, Tan, Cot, Sinh, Cosh, Tanh, Coth) if a.has(x)]
    if len(kernels) != 1:
        return False
    outer = _xreplace(formula, {kernels[0]: Dummy('t')})
    return isinstance(outer, Relational) and not outer.has(x)


def _composed(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """A formula in which ``x`` occurs only in one trigonometric or
    hyperbolic function ``g(x)`` (or an inverse one), not polynomial in it
    (``sin(x) + log(sin(x)) = 0``): solved for the real value ``t`` of
    ``g``, then ``g(x) = t`` (``g(x)`` in an interval) for ``x``. (The bug:
    the principal inverses alone, ``asin(LambertW(1))`` and ``pi -
    asin(LambertW(1))`` without their periods, were all the real
    solutions given.) Beside an exponential or a logarithm, ``g`` may be a
    power with an integer exponent too (``x**4*exp(x**4) = 1``: the
    logarithm of the power is that of its positive base only)."""
    if ctx.depth > 3:
        return None
    kernels = [as_expr(a) for a in formula.atoms(*_COMPOSED) if a.has(x)]
    if any(e.has(x) for e in formula.atoms(Exp, Log)):
        # (an exponential or logarithm of x, not a constant: exp(-x**2) > 1/2 has exp(-log(2)) among its
        # relations, and the powers of x taken for kernels looped until the time limit; found by task IN)
        kernels.extend(p for p in formula.atoms(Pow) if isinstance(p, Pow) and p.base.has(x)
                       and isinstance(p.exp, Integer) and p.exp.p > 1)
    for g in sorted(kernels, key=lambda a: (-_operations(a), str(a))):
        t = Dummy('t', real=True)
        outer = _xreplace(formula, {g: t})
        if outer.has(x):
            continue
        values = _solve_real(outer, t, ctx.deeper())
        if values is None:
            return None
        pieces: list[Set] = []
        conditioned: list[tuple[Set, Boolean]] = []
        for member in (values.args if isinstance(values, SetUnion) else (values,)):
            # (the values of g under conditions on the parameters: t**2 = a for sin(x)**2 = a)
            condition: Boolean = true
            while isinstance(member, ConditionSet):
                if member.sym != t or t in member.condition.free_symbols:
                    return None
                condition = and_(condition, member.condition)
                member = member.base_set
            for inner in (member.args if isinstance(member, SetUnion) else (member,)):
                conditioned.append((_set(inner), condition))
        for piece, condition in conditioned:
            found = _composed_piece(g, t, piece, x, ctx)
            if found is None:
                return None
            pieces.append(found if condition is true else condition_set(x, condition, found))
        return union(*pieces)
    return None


def _composed_piece(g: Expr, t: Symbol, piece: Set, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real ``x`` at which ``g(x)`` takes a value of the piece (a
    finite set or an interval) of the solutions in ``t`` of
    :func:`_composed`."""
    relations: list[Boolean]
    if isinstance(piece, EmptySetClass):
        return EmptySet
    if isinstance(piece, FiniteSet):
        relations = []
        for v in piece.args:
            relations.extend(_taken_at(g, as_expr(v)))
    elif isinstance(piece, Interval):
        # a monotone inverse function: its argument in an interval (acoth(x) > 0 at x > 1)
        arguments = _monotone_preimage(g, piece)
        if arguments is not None:
            return _pulled_back(as_expr(g.args[0]), x, [(arguments, true)], ctx.deeper())
        relations = [_xreplace(piece.as_relational(t), {t: g})]
    else:
        return None
    pieces: list[Set] = []
    for relation in relations:
        if isinstance(relation, BooleanFalse):
            continue
        # (asin(v) rather than the arctangent of half the angle)
        found = _inverse_function(relation, x, ctx.deeper())
        if found is None:
            found = _solve_real(relation, x, ctx.deeper())
        if found is None:
            return None
        pieces.append(found)
    return union(*pieces) if pieces else EmptySet


def _lambert(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """Equations ``x`` appears in both inside and outside an exponential
    or logarithm (``x*exp(x) = 1``, ``x + log(x) = 2``): the Lambert W
    patterns of the native port of SymPy's ``solve``; its candidates are
    checked on the equation and kept only when real."""
    if not ctx.lambert or not isinstance(formula, Relational) or formula.rel_op != '==':
        return None
    e = formula.lhs - formula.rhs
    if e.free_symbols - {x}:
        return None
    exponentials = [p for p in e.atoms(Pow) if isinstance(p, Pow) and p.exp.has(x)]
    if any(p.base.has(x) or p.base.is_positive is not True for p in exponentials):
        # (a power of a negative base is real at integers only: (-1)**x = 1 is no Lambert equation, and
        # its candidate 0 alone was the answer)
        return None
    if not (e.has(Exp) or e.has(Log) or exponentials):
        return None
    if any(a.has(x) for a in e.atoms(*_COMPOSED)):
        # (the candidates invert these on their principal range only)
        return None
    from .solvers import solve_equation
    found = attempt(lambda: solve_equation(e, x, lead_cases=False), settings.timeout, native=True)
    if not found:
        return None
    candidates: list[Expr] = []
    for v in found:
        if v.has(x):
            continue
        if not v.has(LambertW):
            # (a root without Lambert's function, exactly a root: 2 of x = 2**(x/2), whose other root
            # -2*LambertW(-log(2)/2, -1)/log(2) alone was one fewer than the isolated ones)
            if _vanishes(as_expr(e._xreplace_evaluated({x: v}))) is True and v not in candidates:
                candidates.append(v)
            continue
        # SymPy returns the principal branch only; the branch -1 is real
        # too for arguments in [-1/e, 0) and gives the second real root
        for candidate in _lambert_branches(v):
            if _real_root(e, x, candidate) is not False:
                # (LambertW(-log(2)/2, -1) is -2*log(2): the roots of 2**t = t + 1 are 0 and 1, and the
                # Lambert form left contains(1) undecided)
                candidate = _exact_lambert(candidate)
                if candidate not in candidates:
                    candidates.append(candidate)
    from .isolation import isolate_real_roots
    if not candidates:
        # (no real root, when the isolation proves it: x = exp(x/2), one of the two equations of
        # x**2 = exp(x), was left unsolved)
        none = attempt(lambda: isolate_real_roots(e, x), settings.timeout, native=True)
        return EmptySet if none is not None and len(none) == 0 else None
    # the patterns take logarithms of powers and invert on principal
    # branches: the candidates are all the real roots when the isolation
    # finds no other one (the bug: (x - 1)**4*exp((x - 1)**4) = 1 had the
    # root 1 + exp(-LambertW(1)/4) only)
    isolated = attempt(lambda: isolate_real_roots(e, x), settings.timeout, native=True)
    if isolated is not None and len(isolated) > len(candidates):
        return None
    return finite_set(*candidates)


def _parametric_lambert(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of ``(p*x + q)*exp(r*x + s) = c``, or of
    ``c*exp(r*x + s) + p*x + q = 0`` (multiplied by ``exp(-r*x - s)``),
    with real parameters in ``q``, ``s``, ``c`` and nonzero real numbers
    ``p``, ``r``: with ``t = r*x + r*q/p`` it is ``t*exp(t) = z``, ``z =
    c*r/p*exp(r*q/p - s)``, whose real solutions are ``W(z)`` for ``z >=
    -1/e`` and ``W(z, -1)`` for ``-1/e <= z < 0`` (the two branches agree
    at ``-1/e``). The numerical candidates of :func:`_lambert` take no
    parameters (``x*exp(x) = a`` was the real members of the images
    ``LambertW(a, n)`` of the integers)."""
    if not ctx.lambert or not isinstance(formula, Relational) or formula.rel_op != '==':
        return None
    f = as_expr(formula.lhs - formula.rhs)
    parameters = f.free_symbols - {x}
    if not parameters or any(p.is_real is not True for p in parameters):
        return None
    form = _product_form(f, x)
    g = f if form is None else form
    exponentials = [a for a in g.atoms(Exp) if a.has(x)]
    if len(exponentials) != 1:
        return None
    E = as_expr(exponentials[0])
    T = Dummy('T')
    split = _coefficients(as_expr(g._xreplace_evaluated({E: T})), T)
    if split is None or set(split) != {0, 1}:
        return None
    A, C = split[1], split[0]
    line, exponent = _coefficients(A, x), _coefficients(as_expr(E.args[0]), x)
    if C.has(x) or line is None or exponent is None or set(line) - {0, 1} or set(exponent) - {0, 1} \
            or 1 not in line or 1 not in exponent:
        return None
    p_, q = line[1], line.get(0, Integer(0))
    r, s_ = exponent[1], exponent.get(0, Integer(0))
    if not all(v.is_number and v.is_real is True and v.is_zero is False for v in (p_, r)):
        return None
    z = cancel(-C*r/p_*exp(r*q/p_ - s_))
    shift = r*q/p_
    floor_ = -exp(Integer(-1))
    found: list[Conditioned] = [
        (finite_set((lambertw(z) - shift)/r), z >= floor_),
        (finite_set((lambertw(z, Integer(-1)) - shift)/r), and_(z >= floor_, z < 0)),
    ]
    pieces: list[Set] = []
    for values, condition in _decided([(v, c) for v, c in found if c is not false], ctx):
        pieces.append(values if condition is true else condition_set(x, condition, values))
    return union(*pieces) if pieces else EmptySet


def _lambert_value(w: LambertW) -> Optional[Expr]:
    """The exact value of ``LambertW(z, k)``, for a real number ``z`` and
    the branch 0 or -1, when it is ``z/R`` for a rational ``R`` with
    ``exp(z/R) = R`` (``LambertW(-log(2)/2, -1)`` is ``-2*log(2)``,
    ``LambertW(5*log(5/6)/6)`` is ``log(5/6)``): then ``(z/R)*exp(z/R)`` is
    ``z``, and ``z/R`` is the value of the branch when it is at least -1
    (branch 0) or at most -1 (branch -1), decided by interval arithmetic.
    ``R`` is guessed from a numerical value of the function and then
    checked exactly. ``None`` for another value."""
    from fractions import Fraction
    from sympy_extras._numeric import reliable_value
    from sympy_extras.core.function import expand_log
    z = as_expr(w.args[0])
    k = as_expr(w.args[1]) if len(w.args) > 1 else Integer(0)
    if not z.is_number or z.free_symbols or k not in (Integer(0), Integer(-1)) or z.is_real is not True:
        return None
    value, argument = reliable_value(as_expr(w), 40), reliable_value(z, 40)
    if not isinstance(value, Float) or not isinstance(argument, Float) or value == 0:
        return None
    guess = (argument.as_fraction()/value.as_fraction()).limit_denominator(10**4)
    if guess <= 0 or abs(Fraction(guess) - argument.as_fraction()/value.as_fraction()) > Fraction(1, 10**20):
        return None
    R = Rational(guess.numerator, guess.denominator)
    if any(as_expr(a.args[0]).is_positive is not True for a in z.atoms(Log)):
        # (the logarithms are split only where their arguments are positive)
        return None
    candidate = expand(_prime_logarithms(expand_log(z, force=True))/R)
    if cancel(as_expr(exp(candidate)) - R) != 0:
        return None
    side = _interval_sign(candidate + 1)
    if side is None:
        return None
    if (k == 0 and side < 0) or (k == -1 and side > 0):
        return None
    return candidate


def _interval_sign(e: Expr) -> Optional[int]:
    """The sign of a constant by interval arithmetic (a proof), or
    ``None``; 0 for an expression which is exactly zero."""
    from sympy_extras.assumptions.intervals import evaluate, interval_sign
    from sympy_extras.core._precision import interval_digits
    if e == 0:
        return 0
    with interval_digits(60):
        enclosure = evaluate(e, {})
    if enclosure is None:
        return None
    sign = interval_sign(enclosure)
    return sign if sign != 0 else None


def _exact_lambert(e: Expr) -> Expr:
    """``e`` with its values of Lambert's function written exactly where
    :func:`_lambert_value` finds them."""
    rule: dict[Basic, Basic] = {}
    for w in e.atoms(LambertW):
        if isinstance(w, LambertW):
            value = _lambert_value(w)
            if value is not None:
                rule[w] = value
    if not rule:
        return e
    found = as_expr(e._xreplace_evaluated(rule))
    # (6*log(5/6)/(5*log(5/6)) is 6/5 once the logarithms of rationals are those of primes)
    simpler = cancel(_prime_logarithms(found))
    return simpler if _operations(simpler) < _operations(found) else found


def _lambert_enclosure(w: LambertW) -> Optional[tuple[Rational, Rational]]:
    """Rational bounds of the real number ``LambertW(z, k)`` (``z`` a
    number, ``k`` 0 or -1), proved by interval arithmetic: ``t*exp(t) - z``
    changes sign between them on the part of the real line where the
    branch is the inverse of the monotone ``t*exp(t)`` (increasing from -1
    on for the branch 0, decreasing up to -1 for the branch -1)."""
    from fractions import Fraction
    from sympy_extras._numeric import reliable_value
    z = as_expr(w.args[0])
    k = as_expr(w.args[1]) if len(w.args) > 1 else Integer(0)
    if not z.is_number or z.free_symbols or k not in (Integer(0), Integer(-1)):
        return None
    value = reliable_value(as_expr(w), 40)
    if not isinstance(value, Float):
        return None
    v = value.as_fraction()
    margin = max(abs(v), Fraction(1))/10**25
    lo, hi = v - margin, v + margin
    low, high = Rational(lo.numerator, lo.denominator), Rational(hi.numerator, hi.denominator)
    if k == 0 and not low > -1:
        return None
    if k == -1 and not high < -1:
        return None
    at_low, at_high = _interval_sign(low*exp(low) - z), _interval_sign(high*exp(high) - z)
    if at_low is None or at_high is None:
        return None
    expected = (-1, 1) if k == 0 else (1, -1)
    return (low, high) if (at_low, at_high) == expected else None


def _lambert_sign(e: Expr) -> Optional[int]:
    """The sign of a real constant with values of Lambert's function at
    numbers, proved: the values enclosed by :func:`_lambert_enclosure`,
    then the expression by interval arithmetic on those enclosures; the
    numerical sign of a value of Lambert's function is no proof (the
    signs of the real roots of ``x**(6/5) = (6/5)**x`` were undecided).
    ``None`` when undecided."""
    from sympy_extras.assumptions.intervals import evaluate, interval_sign
    from sympy_extras.core._precision import interval_digits
    if e.free_symbols:
        return None
    box: dict[Symbol, tuple[Expr, Expr]] = {}
    rule: dict[Basic, Basic] = {}
    for w in e.atoms(LambertW):
        if not isinstance(w, LambertW):
            return None
        bounds = _lambert_enclosure(w)
        if bounds is None:
            return None
        stand = Dummy('w', real=True)
        rule[w] = stand
        box[stand] = bounds
    with interval_digits(60):
        enclosure = evaluate(as_expr(e._xreplace_evaluated(rule)), box)
    if enclosure is None:
        return None
    sign = interval_sign(enclosure)
    return sign if sign != 0 else None


def _lambert_branches(v: Expr) -> list[Expr]:
    result = [v]
    for w in v.atoms(LambertW):
        if len(w.args) != 1:
            continue
        argument = as_expr(w.args[0])
        if argument.is_number and argument.is_real and \
                (argument < 0) is true and (argument >= -exp(Integer(-1))) is true:
            result.append(as_expr(v._xreplace_evaluated({w: lambertw(argument, -1)})))
    return result


def _real_root(e: Expr, x: Symbol, v: Expr) -> Truth:
    """Whether the candidate is a real root of ``e``: ``False`` when it is
    not real or the residual is clearly nonzero (with the numerical
    checks), ``None`` when this cannot be told."""
    # the sums which are exactly zero are written 0 first: SymPy's is_real
    # of log(-2*sqrt(2) - 2*sqrt(z)) - I*pi, with z such a sum, is True in
    # some runs and False in others (sympy-extras#25), and a value whose
    # branch a rounding error chooses tells nothing (the bug: this root of
    # x - log(2*sqrt(2)) was refused in some runs)
    from sympy_extras._numeric import reliable_form, reliable_value
    if settings.numerical_checks:
        form = reliable_form(v, settings.precision)
        if form is None:
            return None
        v = form
    real = v.is_real
    if real is None and settings.numerical_checks:
        value = reliable_value(v, settings.precision)
        real = value.is_real is True if value is not None else None
    if real is False:
        return False
    if not settings.numerical_checks:
        return None
    residual = reliable_value(as_expr(e.subs(x, v)), settings.precision)
    if residual is not None:
        if (abs_(residual) > Rational(1, 10)**(settings.precision*2//3)) is true:
            return False
        return True
    return None


def _without_abs(formula: Boolean, x: Symbol) -> Boolean:
    """Absolute values of expressions in ``x`` removed by case
    distinctions."""
    while True:
        found = [a for a in formula.atoms(Abs) if a.has(x)]
        if not found:
            return formula
        a = as_expr(found[0])
        inner = as_expr(a.args[0])
        formula = or_(and_(inner >= 0, _replaced_where_defined(formula, a, inner, x)),
                      and_(inner < 0, _replaced_where_defined(formula, a, -inner, x)))


def _replaced_where_defined(formula: Boolean, atom: Expr, value: Expr, x: Symbol) -> Boolean:
    """``formula`` with ``value`` for ``atom``, each relation with the
    inequations of its denominators in ``x`` which the replacement
    cancels: the relation is not defined where they vanish (``x/Abs(x)``
    is ``1`` with ``x`` for ``Abs(x)``, ``Abs(x - 1)/(x - 1)`` is ``1``
    with ``x - 1``), and the other relations of a disjunction still hold
    there."""
    rule: dict[Basic, Basic] = {atom: value}

    def replaced(relation: Relational) -> Boolean:
        result = _xreplace(relation, rule)
        if not relation.has(atom):
            return result
        before = {as_expr(d._xreplace_evaluated(rule)) for d in denominators(relation) if d.has(x)}
        lost = before - denominators(result)
        return and_(*[ne(d, 0) for d in sorted(lost, key=str) if d.has(x)], result)

    return _map_atoms(formula, replaced)


def _complex_exponential(formula: Boolean, x: Symbol) -> bool:
    """Whether ``formula`` has an exponential of ``x`` whose argument is not
    known to be real for a real ``x``."""
    from sympy_extras.functions.elementary.exponential import Exp
    real = Dummy('x', real=True)
    return any(isinstance(a, Exp) and a.has(x) and a.args[0].has(I)
               and as_expr(a.args[0]._xreplace_evaluated({x: real})).is_extended_real is not True
               for a in formula.atoms(Exp))


#: the trigonometric and hyperbolic functions, whose argument :func:`_complex_argument` looks at
_PERIODIC_FUNCTIONS: Final = (Sin, Cos, Tan, Cot, Sec, Csc, Sinh, Cosh, Tanh, Coth, Sech, Csch)


def _complex_argument(formula: Boolean, x: Symbol) -> bool:
    """Whether ``formula`` has a trigonometric or hyperbolic function of
    ``x`` whose argument is not known to be real for a real ``x``
    (``cos(x + I)``)."""
    real = Dummy('x', real=True)
    return any(isinstance(a, _PERIODIC_FUNCTIONS) and a.has(x) and a.args[0].has(I)
               and as_expr(a.args[0]._xreplace_evaluated({x: real})).is_extended_real is not True
               for a in formula.atoms(*_PERIODIC_FUNCTIONS))


def _by_real_and_imaginary_parts(formula: Boolean, x: Symbol, solver: Optional[Solver], decide: Optional[Decider],
                                 lambert: bool) -> Optional[Set]:
    """The real solutions of an equation with functions of arguments which
    are not real for a real ``x``: those of its real and imaginary parts
    together (``cos(x + I) = cosh(1)`` is ``cos(x)*cosh(1) = cosh(1)`` and
    ``sin(x)*sinh(1) = 0``); ``None`` for an inequality, which compares
    numbers that are not real, or when the parts are not written without
    ``re`` and ``im``."""
    if not isinstance(formula, Relational) or formula.rel_op != '==':
        return None
    real = Dummy(x.name, real=True)
    difference = expand(as_expr((formula.lhs - formula.rhs)._xreplace_evaluated({x: real})))
    parts = difference.as_real_imag()
    if any(part.has(Re, Im, Arg) or part.free_symbols - {real} for part in parts):
        return None
    found = solve_transcendental(and_(*[eq(part, 0) for part in parts]), real, solver, decide, lambert,
                                 domain_rule=None)
    return None if found is None else _set(found._xreplace_evaluated({real: x}))


def solve_transcendental(formula: Boolean, x: Symbol, solver: Optional[Solver] = None,
                         decide: Optional[Decider] = None, lambert: bool = True,
                         domain_rule: Optional[DomainRule] = 'formula') -> Optional[Set]:
    """The real solutions of a transcendental formula in ``x``, or
    ``None`` when the formula is not reducible to a polynomial one.

    Parameters
    ==========

    formula : Boolean
        A Boolean combination of relations in ``x`` (and parameters).
    x : Symbol
        The real unknown.
    solver : callable, optional
        Solves a formula polynomial in a variable (with parameters or
        transcendental constants) for it; the native port of SymPy's
        ``solveset`` (:func:`~sympy_extras.solvers.solveset.solveset`) by
        default.
        The formulas with rational coefficients and no parameters are
        always solved by the cylindrical algebraic decomposition.
    decide : callable, optional
        Decides the conditions on the parameters met when inverting the
        kernels (``v > 0`` for ``exp(u) = v``); undecided conditions are
        kept in :class:`~sympy_extras.sets.conditionset.ConditionSet`.
    lambert : bool, optional
        Whether the equations with the unknown inside and outside an
        exponential or a logarithm are tried with the Lambert W candidates
        of the native port of SymPy's ``solve``; ``False`` gives ``None``
        for them.
    domain_rule : 'formula' or 'branch', optional
        Where a Boolean combination holds when one of its relations is
        undefined (a division by zero, a root of a negative number, ...):
        ``'formula'`` (the default, as Mathematica's ``Reduce`` over the
        reals) makes such a point no solution, ``'branch'`` makes the
        relation false there and keeps the point when another alternative
        holds (:mod:`sympy_extras.solvers.domainrule`; the parameters
        are taken for real numbers where their flags say so); ``None``
        takes the formula as it is.

    The zeros of an equation at its poles are no solutions (``(1 -
    cos(x)**2)/sin(x) = 0`` has none, ``0/0`` being undefined); an
    equation in a periodic or hyperbolic function of an argument which is
    not real for real ``x`` (``cos(x + I) = cos(I)``) is solved by its real
    and imaginary parts, and an inequality in one is not solved
    (sympy/sympy#32176 SS2, SS3; docs/conventions.md, "Systems and single
    equations (SymPy #32176, group B)").

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Eq, Rational, sqrt, cbrt
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.solvers.transcendental import solve_transcendental
    >>> x = Symbol('x')
    >>> solve_transcendental(Eq(log(x)**2, 3*log(x) - 2), x)
    {E, exp(2)}
    >>> solve_transcendental(Eq(sqrt(x + 1) + cbrt(x + 1), 2), x)
    {0}
    >>> solve_transcendental(exp(x) < 2, x)
    Interval.open(-oo, log(2))
    >>> solve_transcendental((log(x) < 0) | (x < -1), x)
    Interval.open(0, 1)
    >>> solve_transcendental((log(x) < 0) | (x < -1), x, domain_rule='branch')
    Union(Interval.open(-oo, -1), Interval.open(0, 1))
    """
    if _complex_exponential(formula, x):
        # (an exponential of an argument not real for real x, exp(I*x): periodic along the real line, where the
        # kernels here are taken for real exponentials, which lost the solutions 2*pi/3 + 2*pi*n and
        # -2*pi/3 + 2*pi*n of exp(I*x) + 1 + exp(-I*x) = 0)
        return None
    if _complex_argument(formula, x):
        # (cos(x + I) = cos(I) was solved as if x + I were real: EmptySet, for the solutions 2*pi*k,
        # sympy/sympy#32176 SS3)
        return _by_real_and_imaginary_parts(formula, x, solver, decide, lambert)
    real = {x} | {s for s in formula.free_symbols if isinstance(s, Symbol) and s.is_extended_real is True}
    pieces = pieces_by_domain_rule(formula, domain_rule, real)
    if pieces is not None:
        # (the alternatives one by one, each read the same way by every path)
        parts: list[Set] = []
        for piece in pieces:
            part = solve_transcendental(piece, x, solver, decide, lambert, domain_rule=None)
            if part is None:
                return None
            parts.append(part)
        return union(*parts)
    ctx = _Context(solver, decide, 0, lambert)
    found = _with_real_sides(formula, x, ctx)
    if found is None:
        found = _solve_transcendental(formula, x, ctx)
    # (2*pi*k and 2*pi*k + pi as pi*k)
    return None if found is None else _merged_deep(found)


def _merged_deep(s: Set) -> Set:
    """:func:`merged_families` of a union and of the sets under the
    conditions of its members."""
    if isinstance(s, ConditionSet):
        return condition_set(s.sym, s.condition, _merged_deep(s.base_set))
    if isinstance(s, SetUnion):
        return merged_families(union(*[_merged_deep(_set(a)) for a in s.args]))
    return s


def _with_real_sides(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of inequalities with expressions in real
    parameters which are real numbers for some of their values only.

    One side of ``sqrt(x) > log(a)``, ``log(x) < log(a)``, ``sin(x) >
    sqrt(a)``: no ``x`` solves them where it is not real, and where it is
    it stands for any real number, for which the inequality is solved by
    cases. The cases are written on the parameters (``log(a) >= 0`` is
    ``a >= 1``). A term beside the unknown, as in ``sqrt(x) - log(a) >
    0``: the same where it is real, and where it is not the ``x`` at which
    the imaginary parts cancel (:func:`_where_imaginary_parts_cancel`:
    ``log(x) - log(a) < 0`` holds at ``x = -1``, ``a = -2``). ``None`` for
    another formula: a conjunction of relations has to hold altogether, a
    disjunction holds beside a side which is not real."""
    relations = [_boolean(c) for c in formula.args] if isinstance(formula, And) else [formula]
    stand_ins: dict[Expr, Symbol] = {}
    replaced: list[Boolean] = []
    mixed = False

    def standing(e: Expr) -> Expr:
        if e.free_symbols and e.is_real is None and e.is_infinite is not True \
                and all(s.is_real is True for s in e.free_symbols):
            return stand_ins.setdefault(e, Dummy('side', real=True))
        return e

    for relation in relations:
        if not isinstance(relation, Relational):
            return None
        sides = [relation.lhs, relation.rhs]
        if relation.rel_op in _FLIPPED and sides[0].has(x) != sides[1].has(x):
            index = 1 if sides[0].has(x) else 0
            sides[index] = standing(sides[index])
            beside, of_x = sides[1 - index].as_independent(x, as_Add=True)
            term = standing(beside)
            if term != beside:
                sides[1 - index] = of_x + term
                mixed = mixed or as_expr(of_x._xreplace_evaluated({x: Dummy('x', real=True)})).is_real is not True
        replaced.append(_relation(relation.rel_op, sides[0], sides[1]))
    if not stand_ins or (mixed and len(relations) > 1):
        return None
    pieces: list[tuple[Boolean, Set]] = []
    if mixed:
        cancelling = _where_imaginary_parts_cancel(relations[0], x, ctx)
        if cancelling is None:
            return None
        pieces.extend(cancelling)
    solved = _solve_transcendental(and_(*replaced), x, ctx)
    if solved is None:
        return None
    back: dict[Basic, Basic] = {symbol: side for side, symbol in stand_ins.items()}
    found = _pieces_at_values(solved, x, back, and_(*[_real_where(side) for side in stand_ins]))
    if found is None:
        return None
    return _assembled(_merged_pieces(found + pieces), x, ctx)


def _pieces_at_values(solved: Set, x: Symbol, back: dict[Basic, Basic],
                      under: Boolean) -> Optional[list[tuple[Boolean, Set]]]:
    """A set solved with real symbols for functions of the parameters as
    sets under conditions on the parameters, the symbols replaced by their
    values ``back``, which are real numbers ``under`` a condition."""
    pieces: list[tuple[Boolean, Set]] = []
    try:
        for member in (solved.args if isinstance(solved, SetUnion) else (solved,)):
            members = _set(member)
            on_parameters: list[Boolean] = []
            of_x: list[Boolean] = []
            if isinstance(members, ConditionSet) and members.sym == x:
                for c in (members.condition.args if isinstance(members.condition, And) else (members.condition,)):
                    (of_x if x in c.free_symbols else on_parameters).append(_boolean(c))
                members = members.base_set
            if members.has(ConditionSet) or any(isinstance(c, Or) for c in of_x):
                return None
            # (the order of the ends while they are real symbols: (-oo, 0) and (-exp(s), oo))
            for where, part in (interval_cases(members) if isinstance(members, Intersection) else [(true, members)]):
                statements = [_value_statement(_boolean(c), back, under)
                              for c in on_parameters + list(where.args if isinstance(where, And) else (where,))]
                # (real numbers where the condition holds: sqrt(a) - log(1 - a) > 0 under (a >= 0) & (a < 1) as it
                # is, and not with the real and imaginary parts of its terms)
                kept = [] if under.has(Re, Im, Arg, Atan2) else \
                    [c for c in statements if parameter_condition(c).has(Re, Im, Arg, Atan2)]
                condition = parameter_condition(and_(under, *[c for c in statements if c not in kept]))
                part = _set(part._xreplace_evaluated(back))
                if of_x:
                    # (the arcs of a periodic inequality)
                    part = condition_set(x, and_(*[_xreplace(c, back) for c in of_x]), part)
                pieces.extend((and_(c, *kept), part) for c in alternatives(condition) if c is not false)
    except TypeError:
        # (an inequality of a number which is not real)
        return None
    return pieces


def _value_statement(condition: Boolean, back: dict[Basic, Basic], under: Boolean) -> Boolean:
    """A condition on real symbols at their values: ``s >= 0`` for ``s =
    sqrt(a) + log(a)``, which increases on ``a > 0``, is ``a >=
    exp(-2*LambertW(1/2))`` (it was written with ``atan2(im(a), re(a))``)."""
    def statement(c: Relational) -> Boolean:
        at = _relation(c.rel_op, as_expr(c.lhs._xreplace_evaluated(back)), as_expr(c.rhs._xreplace_evaluated(back)))
        if isinstance(at, Relational) and at.rel_op in _FLIPPED:
            monotone = _monotone_statement(at, under)
            if monotone is not None:
                return monotone
        return at
    return _map_atoms(condition, statement)


def _monotone_statement(relation: Relational, under: Boolean) -> Optional[Boolean]:
    """An inequality between a sum of at least two logarithms, roots and
    multiples of one real parameter, all increasing or all decreasing in
    it, and a number, as a bound of the parameter: the one zero of the
    difference. ``None`` for another one, or where the zero is not found
    or is not in the region ``under``, where the terms are real."""
    from sympy_extras._numeric import reliable_value
    difference = expand(relation.lhs - relation.rhs)
    symbols = [s for s in difference.free_symbols if isinstance(s, Symbol)]
    if len(symbols) != 1 or symbols[0].is_real is not True:
        return None
    parameter = symbols[0]
    directions: list[bool] = []
    for term in Add.make_args(difference):
        if not term.has(parameter):
            if term.is_real is not True:
                return None
            continue
        factor, kernel = term.as_independent(parameter, as_Add=False)
        argument, rising = kernel, True
        if isinstance(kernel, Log):
            argument = as_expr(kernel.args[0])
        elif isinstance(kernel, Pow) and isinstance(kernel.exp, Rational) and not kernel.exp.is_integer:
            argument, rising = as_expr(kernel.base), kernel.exp.p > 0
        slope = as_expr(argument.diff(parameter))
        if slope.has(parameter) or slope.is_real is not True or factor.is_real is not True \
                or slope.is_zero is not False or factor.is_zero is not False:
            return None
        directions.append((slope.is_positive is True) == (factor.is_positive is True) == rising)
        if slope.is_positive is None or factor.is_positive is None:
            return None
    if len(directions) < 2 or len(set(directions)) != 1:
        return None
    zeros = attempt(lambda: _solve_transcendental(eq(difference, Integer(0)), parameter, _Context(None, None, 0)),
                    settings.timeout, native=True)
    if not isinstance(zeros, FiniteSet) or len(zeros.args) != 1:
        return None
    zero = as_expr(zeros.args[0])
    value = reliable_value(zero, 30)
    if zero.free_symbols or value is None or value.is_real is not True \
            or not isinstance(under._xreplace_evaluated({parameter: value}), BooleanTrue):
        return None
    return _relation(relation.rel_op if directions[0] else _FLIPPED[relation.rel_op], parameter, zero)


#: an expression in real parameters on a region of them: the region, its real and its imaginary part there
_Parts = tuple[Boolean, list[tuple[Expr, Expr]]]


def _real_and_imaginary_parts(expressions: list[Expr]) -> Optional[list[_Parts]]:
    """The real and imaginary parts of expressions which are polynomials
    in the logarithms and roots of real expressions ``w`` in the
    parameters, on the regions given by the signs of the ``w``: ``log(w)``
    is ``log(-w) + I*pi`` and ``w**p`` is ``(-w)**p*(cos(pi*p) +
    I*sin(pi*p))`` for ``w < 0``. ``None`` for other expressions."""
    kernels: list[Expr] = []
    for e in expressions:
        for node in sorted(e.atoms(Log, Pow), key=str):
            if isinstance(node, (Log, Pow)) and node.free_symbols and node not in kernels \
                    and (isinstance(node, Log) or not node.exp.is_integer):
                kernels.append(node)
    arguments: list[Expr] = []
    for kernel in kernels:
        argument = as_expr(kernel.args[0])
        if argument.is_real is not True or (isinstance(kernel, Pow) and not isinstance(kernel.exp, Rational)):
            return None
        if argument not in arguments:
            arguments.append(argument)
    if not kernels or len(arguments) > 3:
        return None
    symbols: dict[Basic, Basic] = {kernel: Dummy('kernel', real=True) for kernel in kernels}
    abstracted = [as_expr(e._xreplace_evaluated(symbols)) for e in expressions]
    plain = [v for v in symbols.values() if isinstance(v, Symbol)]
    if any(e.is_real is not True or not e.is_polynomial(*plain) for e in abstracted):
        return None
    found: list[_Parts] = []
    for number in range(2**len(arguments)):
        negative = [bool(number >> index & 1) for index in range(len(arguments))]
        signs: list[Boolean] = []
        real: dict[Basic, Basic] = {}
        imaginary: dict[Basic, Basic] = {}
        for argument, below in zip(arguments, negative):
            signs.append(argument < 0 if below else argument > 0 if any(
                isinstance(k, Log) or (isinstance(k, Pow) and k.exp.is_negative is True)
                for k in kernels if k.args[0] == argument) else argument >= 0)
        for kernel in kernels:
            symbol, argument = symbols[kernel], as_expr(kernel.args[0])
            if not negative[arguments.index(argument)]:
                real[symbol], imaginary[symbol] = kernel, Integer(0)
            elif isinstance(kernel, Pow):
                size = pow(-argument, kernel.exp)
                real[symbol], imaginary[symbol] = size*cos(pi*kernel.exp), size*sin(pi*kernel.exp)
            else:
                real[symbol], imaginary[symbol] = log(-argument), pi
        region = and_(*signs)
        if region is false:
            continue
        both: list[tuple[Expr, Expr]] = []
        for e in abstracted:
            first: dict[Basic, Basic] = {s: Dummy('re', real=True) for s in plain}
            second: dict[Basic, Basic] = {s: Dummy('im', real=True) for s in plain}
            whole = expand(as_expr(e._xreplace_evaluated({s: as_expr(first[s]) + I*as_expr(second[s]) for s in plain})))
            of_i = whole.coeff(I)
            values: dict[Basic, Basic] = {}
            for s in plain:
                values[first[s]], values[second[s]] = real[s], imaginary[s]
            both.append((as_expr(expand(whole - I*of_i)._xreplace_evaluated(values)),
                         as_expr(of_i._xreplace_evaluated(values))))
        found.append((region, both))
    return found


def _vanishing(e: Expr, region: Boolean) -> Optional[Boolean]:
    """The condition on one real parameter that ``e`` is 0 in a
    ``region``, where the logarithms and roots in it are real: ``false``
    where its terms have one sign, the values of the parameter otherwise;
    ``None`` when they are not found."""
    if e == 0:
        return region
    if not e.free_symbols:
        return false if e.is_zero is False else None
    positive: dict[Basic, Basic] = {root: Dummy('root', positive=True) for root in e.atoms(Pow)
                                    if isinstance(root, Pow) and root.free_symbols and not root.exp.is_integer}
    if as_expr(e._xreplace_evaluated(positive)).is_zero is False:
        return false
    symbols = [s for s in e.free_symbols if isinstance(s, Symbol)]
    if len(symbols) != 1 or symbols[0].is_real is not True:
        return None
    solved = attempt(lambda: _solve_transcendental(and_(region, eq(e, Integer(0))), symbols[0], _Context(None, None, 0)),
                     settings.timeout, native=True)
    if solved is None:
        solved = attempt(lambda: _solve_transcendental(eq(e, Integer(0)), symbols[0], _Context(None, None, 0)),
                         settings.timeout, native=True)
    if isinstance(solved, EmptySetClass):
        return false
    if not isinstance(solved, FiniteSet):
        return None
    return or_(*[and_(_boolean(region._xreplace_evaluated({symbols[0]: value})), eq(symbols[0], as_expr(value)))
                 for value in solved.args])


def _real_where(e: Expr) -> Boolean:
    """The condition on real parameters that ``e`` is a real number: for
    several logarithms and roots by the regions where the imaginary parts
    vanish (``a > 0`` for ``sqrt(a) + log(a)``, which is ``log(-a) +
    I*(pi + sqrt(-a))`` for ``a < 0``)."""
    from .solvers import sign_statement
    stated = sign_statement(e, 'real')
    if not (stated.has(Re) or stated.has(Im) or stated.has(Arg)):
        return stated
    cases = _real_and_imaginary_parts([e])
    if cases is None:
        return stated
    found: list[Boolean] = []
    for region, parts in cases:
        where = _vanishing(parts[0][1], region)
        if where is None:
            return stated
        found.append(where)
    return parameter_condition(or_(*found))


def _where_imaginary_parts_cancel(relation: Boolean, x: Symbol, ctx: _Context) -> Optional[list[tuple[Boolean, Set]]]:
    """The real ``x`` at which an inequality ``k*f(u) + g op h`` holds,
    ``f`` a logarithm or a root of ``u`` linear in ``x`` and ``g``, ``h``
    expressions in real parameters, where ``f(u)`` and ``g`` are not real
    and their sum is: ``log(x) - log(a) < 0`` is ``log(-x) < log(-a)`` for
    ``x < 0``, ``a < 0``; ``sqrt(x) - log(a) > 0`` has the solution ``x =
    -pi**2`` for ``-1 < a < 0``. ``None`` for another inequality."""
    from .solvers import sign_statement
    if not isinstance(relation, Relational):
        return None
    lhs, rhs, op = relation.lhs, relation.rhs, relation.rel_op
    if rhs.has(x):
        lhs, rhs, op = rhs, lhs, _FLIPPED[op]
    if rhs.has(x):
        return None
    beside, of_x = lhs.as_independent(x, as_Add=True)
    factor, kernel = of_x.as_independent(x, as_Add=False)
    if not factor.is_number or factor.is_real is not True or factor.is_zero is not False \
            or not isinstance(kernel, (Log, Pow)):
        return None
    if isinstance(kernel, Pow) and (not isinstance(kernel.exp, Rational) or kernel.exp.is_integer):
        return None
    u = as_expr(kernel.args[0])
    line = _coefficients(u, x)
    if line is None or set(line) - {0, 1} or 1 not in line or not line[1].is_number \
            or line[1].is_real is not True or line.get(0, Integer(0)).is_real is not True:
        return None
    cases = _real_and_imaginary_parts([beside, rhs])
    if cases is None:
        return None
    found: list[tuple[Boolean, Set]] = []
    for region, ((real, imaginary), (real_side, imaginary_side)) in cases:
        # (f(u) has an imaginary part which is not 0 for every u < 0)
        where = _vanishing(imaginary_side, region)
        if where is None:
            return None
        if where is false or imaginary == 0:
            continue
        rest = real - real_side
        if isinstance(kernel, Log):
            cancelled = _vanishing(factor*pi + imaginary, region)
            if cancelled is None:
                return None
            where = and_(where, cancelled)
            if where is false:
                continue
            stand_in = Dummy('side', real=True) if rest.free_symbols else None
            solved = _solve_transcendental(_relation(op, factor*log(-u) + (rest if stand_in is None else stand_in),
                                                     Integer(0)), x, ctx.deeper())
            if solved is None:
                return None
            pieces = _pieces_at_values(solved, x, {} if stand_in is None else {stand_in: rest}, where)
            if pieces is None:
                return None
            found.extend(pieces)
            continue
        size = -imaginary/(factor*sin(pi*kernel.exp))  # (-u)**p
        point = as_expr(expand((-pow(size, 1/kernel.exp) - line.get(0, Integer(0)))/line[1]))
        condition = parameter_condition(and_(where, sign_statement(size, '>'),
                                             sign_statement(expand(factor*size*cos(pi*kernel.exp) + rest), op)))
        found.extend((c, finite_set(point)) for c in alternatives(condition) if c is not false)
    return found


def _trigonometric_inequality(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an inequality between a sine, a cosine, a
    tangent or a cotangent of ``m*x + b`` and a real expression ``c`` in
    the parameters: an arc of the period, between the two angles at which
    the function is ``c``, for the ``c`` in its range, everything or
    nothing for the others. The arc is written with the residue of ``x``
    from its beginning (``0 < Mod(x - asin(c), 2*pi) < pi - 2*asin(c)``
    for ``sin(x) > c``, ``-1 <= c < 1``). ``None`` for another formula.
    (``sin(x) > r`` was ``ConditionSet(x, r < sin(x), Reals)``.)"""
    if not isinstance(formula, Relational) or formula.rel_op not in _FLIPPED:
        return None
    difference = formula.lhs - formula.rhs
    functions = [f for f in difference.atoms(Sin, Cos, Tan, Cot) if f.has(x)]
    if len(functions) != 1:
        return None
    function, t = as_expr(functions[0]), Dummy('t', real=True)
    coefficients = _coefficients(as_expr(difference._xreplace_evaluated({function: t})), t)
    line = _coefficients(as_expr(function.args[0]), x)
    if coefficients is None or set(coefficients) != {0, 1} or line is None or set(line) - {0, 1} or 1 not in line:
        return None
    factor, slope, shift = coefficients[1], line[1], line.get(0, Integer(0))
    if not factor.is_number or factor.is_real is not True or not slope.is_number or slope.is_real is not True \
            or factor.is_zero is not False or slope.is_zero is not False or shift.is_real is not True:
        return None
    c = expand(-coefficients[0]/factor)
    if not c.free_symbols or c.has(x) or c.is_real is not True:
        return None
    op = formula.rel_op if factor.is_positive is True else _FLIPPED[formula.rel_op]
    above, strict = op in ('>', '>='), op in ('<', '>')
    period: Expr = 2*pi if isinstance(function, (Sin, Cos)) else pi
    start: Expr
    length: Expr
    left_open, right_open = strict, strict
    pieces: list[tuple[Boolean, Set]] = []
    arc: Boolean = true
    if isinstance(function, (Sin, Cos)):
        if isinstance(function, Sin):
            start, length = (asin(c), pi - 2*asin(c)) if above else (pi - asin(c), pi + 2*asin(c))
        else:
            start, length = (-acos(c), 2*acos(c)) if above else (acos(c), 2*pi - 2*acos(c))
        low, high = Integer(-1), Integer(1)
        # (the end of the range at which the inequality holds at one angle, or everywhere but there)
        if above:
            everywhere = c < low if strict else c <= low
            arc = and_(c >= low, c < high) if strict else and_(c > low, c <= high)
        else:
            everywhere = c > high if strict else c >= high
            arc = and_(c > low, c <= high) if strict else and_(c >= low, c < high)
        pieces.append((everywhere, Reals))
    elif isinstance(function, Tan):
        start, length = (atan(c), pi/2 - atan(c)) if above else (pi/2, atan(c) + pi/2)
        left_open, right_open = (strict, True) if above else (True, strict)
    else:
        start, length = (Integer(0), pi/2 - atan(c)) if above else (pi/2 - atan(c), atan(c) + pi/2)
        left_open, right_open = (True, strict) if above else (strict, True)
    residue = as_expr(function.args[0]) - start
    if slope.is_positive is True:
        residue, period, length = x + expand((shift - start)/slope), period/slope, expand(length/slope)
    within = contains(mod(residue, period), interval(Integer(0), length, left_open, right_open))
    pieces.append((arc, condition_set(x, within, Reals)))
    return _decided_pieces([(parameter_condition(condition), members) for condition, members in pieces], x, ctx)


def _cleared(formula: Boolean, x: Symbol) -> Optional[Boolean]:
    """A formula rational in ``x`` with rational coefficients as a
    polynomial one: each relation ``p/q op 0`` as ``p*q op 0`` with
    ``q != 0``; ``None`` when an atom is not rational so."""
    from sympy_extras.polys.rationaltools import together

    def rational(e: Expr) -> bool:
        coefficients = _coefficients(e, x)
        return coefficients is not None and all(c.is_rational is True for c in coefficients.values())

    cleared: dict[Basic, Basic] = {}
    for atom in _atoms(formula):
        difference = atom.lhs - atom.rhs
        numerator, denominator = together(difference).as_numer_denom()
        if not rational(numerator) or not rational(denominator):
            return None
        relation = _relation(atom.rel_op, expand(numerator*denominator), Integer(0))
        # the denominators which together cancelled (x - 1 in (2*x - 2)/(x - 1)) vanish where the relation is
        # not defined, and so does the one left
        lost = [d for d in denominators(difference) if d.has(x)]
        if not all(rational(d) for d in lost):
            return None
        kept = [ne(d, 0) for d in lost + ([denominator] if denominator.has(x) else [])]
        cleared[atom] = and_(relation, *kept)
    return _xreplace(formula, cleared)


def _sample_point(piece: Interval) -> Optional[Expr]:
    """A rational point inside an interval with exact ends."""
    start, end = piece.start, piece.end
    if start.is_infinite is True and end.is_infinite is True:
        return Integer(0)
    from sympy_extras.solvers.isolation import point_between
    if start.is_infinite is True:
        return as_expr(floor(end) - 1)
    if end.is_infinite is True:
        return as_expr(ceiling(start) + 1)
    return point_between(start, end)


def _vanishes(value: Expr) -> Truth:
    """Whether the number is zero: proved zero, or of a certified sign."""
    from sympy_extras._numeric import proved_zero
    from sympy_extras.assumptions.analysis import certified_sign
    if proved_zero(value):
        return True
    sign = certified_sign(value)
    if sign is None:
        return None
    return sign == 0


def _constant_function(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an equation ``f = 0`` without parameters
    whose derivative is zero (``asin(x) + acos(x) = pi/2``: left unsolved):
    ``f`` is constant on each interval of its domain, so that the
    solutions are the intervals at a point of which ``f`` is zero (its
    value decided exactly), and the ends of the domain which belong to it
    where ``f`` is zero there. ``None`` for another equation, or when a
    value is not decided."""
    from sympy_extras.polys.rationaltools import together
    if not isinstance(formula, Relational) or formula.rel_op != '==' or formula.free_symbols != {x}:
        return None
    f = as_expr(formula.lhs - formula.rhs)
    derivative = f.diff(x)
    if derivative != 0 and cancel(together(expand(derivative))) != 0:
        return None
    domain = _where_defined(Reals, formula, x, ctx)
    if domain is None:
        return None
    pieces = domain.args if isinstance(domain, SetUnion) else (domain,)
    members: list[Set] = []
    for piece in pieces:
        if isinstance(piece, FiniteSet):
            points = [as_expr(p) for p in piece.args]
            kept: list[Expr] = []
            for point in points:
                zero = _vanishes(as_expr(f._xreplace_evaluated({x: point})))
                if zero is None:
                    return None
                if zero:
                    kept.append(point)
            members.append(finite_set(*kept))
            continue
        if not isinstance(piece, Interval):
            return None
        sample = _sample_point(piece)
        if sample is None:
            return None
        zero = _vanishes(as_expr(f._xreplace_evaluated({x: sample})))
        if zero is None:
            return None
        if zero:
            members.append(piece)
    return union(*members) if members else EmptySet


def _inverse_trigonometric(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of ``f = 0`` for an ``f`` without parameters
    which is a sum of integer multiples of inverse sines, cosines,
    tangents and cotangents of algebraic functions of ``x`` and a
    constant (``atan(x) + atan(2*x) = pi/4``: a numerical root): ``f`` is
    an integer multiple of ``pi`` where ``sin(f)``, an algebraic function
    of ``x`` by the addition formulas, is zero, and that multiple is 0
    where a numerical value of ``f`` is less than ``pi/2`` (a rounding
    error cannot change an integer multiple of ``pi`` so). ``None`` for
    another equation, when ``sin(f) = 0`` is not solved in finitely many
    points, or when a value is not decided."""
    from sympy_extras._numeric import reliable_value
    from sympy_extras.core.function import expand_trig
    if not isinstance(formula, Relational) or formula.rel_op != '==' or ctx.depth > 3 \
            or formula.free_symbols != {x}:
        return None
    f = as_expr(formula.lhs - formula.rhs)
    kernels = [a for a in f.atoms(Asin, Acos, Atan, Acot) if a.has(x)]
    if not kernels or any(not as_expr(k.args[0]).is_algebraic_expr(x) for k in kernels):
        return None
    stands = [Dummy('t') for _ in kernels]
    linear = _coefficients(as_expr(f._xreplace_evaluated(dict(zip(kernels, stands)))), *stands) \
        if len(stands) == 1 else None
    if len(stands) > 1:
        g = as_expr(f._xreplace_evaluated(dict(zip(kernels, stands))))
        if g.has(x) or not all(_is_integer_linear(g, t) for t in stands):
            return None
    elif linear is None or set(linear) - {0, 1} or linear.get(0, Integer(0)).has(x) \
            or not isinstance(linear.get(1, Integer(0)), Integer):
        return None
    sine = cancel(expand_trig(sin(f)))
    if sine.has(Sin, Cos, Tan, Cot, Asin, Acos, Atan, Acot):
        return None
    candidates = _solve_real(eq(sine, 0), x, ctx.deeper())
    exact = True
    if not isinstance(candidates, FiniteSet):
        # (the zeros of sin(f) among those of a polynomial without the square roots, then checked:
        # asin(2*x) = acos(x))
        norm = _radical_norm(sine, x)
        if norm is None or norm == 0:
            return None
        candidates = _solve_real(eq(norm, 0), x, ctx.deeper())
        if not isinstance(candidates, FiniteSet):
            return None
        exact = False
    roots: list[Expr] = []
    for c in candidates.args:
        if not exact:
            # outside the domain, or a zero of a conjugate only
            at = as_expr(sine._xreplace_evaluated({x: as_expr(c)}))
            if at.is_real is False or _vanishes(at) is not True:
                continue
        value = reliable_value(as_expr(f._xreplace_evaluated({x: as_expr(c)})), 30)
        if value is None or not value.is_number or value.is_real is not True:
            return None
        if (abs_(value) < Rational(3, 2)) is true:
            roots.append(as_expr(c))
        elif (abs_(value) > Rational(3, 2)) is not true:
            return None
    return _where_defined(finite_set(*roots), formula, x, ctx)


def _radical_norm(e: Expr, x: Symbol) -> Optional[Expr]:
    """A polynomial in ``x`` which is zero where the rational function
    ``e`` of ``x`` and square roots ``sqrt(R)`` of polynomials is: the
    resultants of its numerator with ``s**2 - R`` in the symbols ``s``
    standing for the roots. ``None`` for another expression."""
    from sympy_extras.polys.polytools import resultant
    from sympy_extras.polys.rationaltools import together
    bases: list[Expr] = []
    for p in e.atoms(Pow):
        if isinstance(p, Pow) and p.has(x) and isinstance(p.exp, Rational) and p.exp.q == 2 and p.base not in bases:
            bases.append(as_expr(p.base))
    if not bases or len(bases) > 4 or any(b.is_polynomial(x) is not True for b in bases):
        return None
    stands = [Dummy('s') for _ in bases]

    def standing(p: Basic) -> bool:
        return isinstance(p, Pow) and p.base in bases and isinstance(p.exp, Rational) and p.exp.q == 2

    def replaced(p: Basic) -> Expr:
        if not isinstance(p, Pow) or not isinstance(p.exp, Rational):
            raise TypeError("expected a power, got %s" % (p,))
        return pow(stands[bases.index(as_expr(p.base))], int(p.exp.p))

    numerator, _ = together(as_expr(e.replace(standing, replaced))).as_numer_denom()
    norm = expand(numerator)
    if norm.is_polynomial(x, *stands) is not True:
        return None
    for s_, b in zip(stands, bases):
        if norm.has(s_):
            norm = expand(resultant(norm, s_**2 - b, s_))
    return None if norm.has(*stands) else norm


def _is_integer_linear(g: Expr, t: Symbol) -> bool:
    """Whether ``g`` is ``m*t + r`` with an integer ``m``."""
    line = _coefficients(g, t)
    return line is not None and not set(line) - {0, 1} and isinstance(line.get(1, Integer(0)), Integer)


def _logarithm_of_sides(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an equation ``A = B`` between products of
    positive numbers and powers ``u**v`` of bases ``u`` positive where the
    equation is defined, one of them with ``x`` in the base and the
    exponent (``x**log(x) = x**2``, ``x**x = x**2``: left unsolved): the
    equation of the logarithms, ``log(x)**2 = 2*log(x)``. A power with
    ``x`` in its exponent is defined at a positive base only
    (:func:`~sympy_extras.solvers.domainrule.defined_where`), which the
    caller keeps. ``None`` for another equation, or when that one is not
    solved."""
    from sympy_extras.solvers.domainrule import defined_where
    if not isinstance(formula, Relational) or formula.rel_op != '==' or ctx.depth > 3:
        return None
    real = {x} | {s for s in formula.free_symbols if isinstance(s, Symbol) and s.is_extended_real is True}
    positive: list[Expr] = []
    for c in defined_where(as_expr(formula.lhs - formula.rhs), real):
        if isinstance(c, Relational) and c.rel_op == '>' and c.rhs == 0 and c.lhs.has(x):
            positive.append(as_expr(c.lhs))
    if not positive:
        return None
    both = [False]
    at = Dummy('p', positive=True)

    def real_exponent(v: Expr) -> bool:
        # (real at a positive x: log(x), sqrt(x); where it is not, neither is the power, nor its logarithm)
        return v.is_real is True or as_expr(v._xreplace_evaluated({x: at})).is_real is True

    def logarithm(side: Expr) -> Optional[Expr]:
        terms: list[Expr] = []
        for m in (side.args if isinstance(side, Mul) else (side,)):
            factor = as_expr(m)
            if not factor.has(x):
                if not (factor.is_number and factor.is_positive is True):
                    return None
                terms.append(log(factor))
            elif isinstance(factor, Exp):
                terms.append(as_expr(factor.args[0]))
            elif isinstance(factor, Pow) and factor.base in positive and real_exponent(as_expr(factor.exp)):
                terms.append(factor.exp*log(factor.base))
                if factor.exp.has(x):
                    both[0] = True
            elif factor in positive:
                terms.append(log(factor))
            else:
                return None
        return add(*terms)

    lhs, rhs = _two_sides(formula)
    left, right = logarithm(lhs), logarithm(rhs)
    if left is None or right is None or not both[0]:
        return None
    return _solve_real(eq(left, right), x, ctx.deeper())


def _two_sides(formula: Relational) -> tuple[Expr, Expr]:
    """The sides of an equation, those of ``A - B = 0`` as ``A`` and ``B``
    for a difference of two terms."""
    lhs, rhs = as_expr(formula.lhs), as_expr(formula.rhs)
    if rhs == 0 and isinstance(lhs, Add) and len(lhs.args) == 2:
        first, second = lhs.args
        return as_expr(first), -as_expr(second)
    if lhs == 0 and isinstance(rhs, Add) and len(rhs.args) == 2:
        first, second = rhs.args
        return as_expr(first), -as_expr(second)
    return lhs, rhs


def _positive_root(e: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """The positive ``n``-th root of a product ``e`` of positive numbers,
    exponentials and powers of positive numbers with ``x`` in their
    exponents (``2**(x/2)`` for ``2**x`` and ``n = 2``), ``None`` for
    another expression."""
    factors: list[Expr] = []
    for m in (e.args if isinstance(e, Mul) else (e,)):
        factor = as_expr(m)
        if not factor.has(x):
            if not (factor.is_number and factor.is_positive is True):
                return None
            factors.append(pow(factor, Rational(1, n)))
        elif isinstance(factor, Exp) and as_expr(factor.args[0]).is_polynomial(x) is True:
            factors.append(exp(as_expr(factor.args[0])/n))
        elif isinstance(factor, Pow) and not factor.base.has(x) and factor.base.is_positive is True \
                and factor.exp.is_polynomial(x) is True:
            factors.append(pow(factor.base, factor.exp/n))
        else:
            return None
    return mul(*factors)


def _even_power_roots(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of ``u**n = B`` for an even ``n`` and a positive
    ``B`` made of exponentials (``x**2 = 2**x``: the negative root was a
    numerical root): those of ``u = B**(1/n)`` and ``u = -B**(1/n)``, each
    in closed form by Lambert's function. ``None`` for another equation,
    or when one of the two is not solved."""
    if not isinstance(formula, Relational) or formula.rel_op != '==' or ctx.depth > 3:
        return None
    lhs, rhs = _two_sides(formula)
    for power, other in ((lhs, rhs), (rhs, lhs)):
        if not (isinstance(power, Pow) and isinstance(power.exp, Integer) and power.exp.p >= 2
                and power.exp.p % 2 == 0 and power.base.has(x) and other.has(x)):
            continue
        root = _positive_root(other, int(power.exp.p), x)
        if root is None:
            continue
        parts: list[Set] = []
        for sign in (1, -1):
            part = _solve_real(eq(power.base, sign*root), x, ctx.deeper())
            if part is None:
                return None
            parts.append(part)
        return union(*parts)
    return None


def _by_factors(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real zeros of the factors of the numerator of an equation
    ``p/q = 0`` with more than one factor in ``x`` or a denominator with
    ``x``, each factor solved on its own (``sin(x)/x = 0``, ``x*sin(x) =
    0``: left unsolved); the caller removes the points where the equation
    is not defined. ``None`` for another formula, or when a factor is not
    solved."""
    from sympy_extras.polys.rationaltools import together
    if not isinstance(formula, Relational) or formula.rel_op != '==' or ctx.depth > 3:
        return None
    numerator, denominator = together(formula.lhs - formula.rhs).as_numer_denom()
    factors: list[Expr] = []
    for m in (numerator.args if isinstance(numerator, Mul) else (numerator,)):
        factor = as_expr(m)
        if isinstance(factor, Pow) and isinstance(factor.exp, Integer) and factor.exp.p > 0:
            factor = factor.base
        if not factor.has(x) and ctx.truth(ne(factor, 0)) is not True:
            # (a*x*sin(x) = 0 holds everywhere at a = 0: left to the other methods)
            return None
        if factor.has(x) and factor not in factors:
            factors.append(factor)
    if not factors or (len(factors) < 2 and not denominator.has(x)):
        return None
    parts: list[Set] = []
    for factor in factors:
        part = _solve_real(eq(factor, 0), x, ctx.deeper())
        if part is None:
            return None
        parts.append(part)
    return union(*parts)


def _solve_transcendental(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    found = _quadratic_inequality(formula, x, ctx)
    if found is None:
        found = _parametric_inequality(formula, x, ctx)
    if found is None:
        found = _higher_inequality(formula, x, ctx)
    if found is None:
        found = _trigonometric_inequality(formula, x, ctx)
    if found is None:
        found = _solve_reduced(formula, x, ctx)
    if found is None:
        # one function of the unknown equal to a value free of it: asin(u) = c, Abs(u) = c, u**b = c
        found = _inverse_function(formula, x, ctx)
    if found is None:
        # functions defined by cases beside the unknown: Abs(x) + x = c, x*Abs(x) = c
        found = _by_cases(formula, x, ctx)
    return found


def _where_defined(found: Set, original: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """``found`` met with the real ``x`` at which every relation of
    ``original`` is defined (:func:`~sympy_extras.solvers.domainrule.
    defined_where`), for a formula which became polynomial once expanded:
    ``log(x) - log(2*x) + log(2)`` expands to 0, but it is undefined at
    ``x <= 0`` over the reals (sympy/sympy#31254: the whole real line was
    returned, and ``{-1}`` for ``log(2*x) - log(x) - log(2) + x + 1``).
    ``None`` when the set where it is defined is not found."""
    from sympy_extras.solvers.domainrule import defined_where
    real = {x} | {s for s in original.free_symbols if isinstance(s, Symbol) and s.is_extended_real is True}
    conditions: list[Boolean] = []
    for atom in _atoms(original):
        for c in defined_where(as_expr(atom.lhs - atom.rhs), real):
            if c.has(x) and c not in conditions:
                conditions.append(c)
    if not conditions or isinstance(found, EmptySetClass):
        return found
    # (the zeros of a denominator removed from the solutions: pi*k for k != 0 for sin(x)/x = 0, rather than
    # the families met with (-oo, 0) and (0, oo))
    others: list[Boolean] = []
    for c in conditions:
        if isinstance(c, Relational) and c.rel_op == '!=' and not found.free_symbols - {x}:
            zeros = _solve_real(eq(c.lhs - c.rhs, 0), x, ctx)
            removed = None if zeros is None else _without(found, zeros)
            if removed is not None:
                found = removed
                continue
        others.append(c)
    if not others:
        return found
    where = _solve_transcendental(and_(*others), x, ctx)
    if where is None:
        return None
    met = intersection(found, where)
    if isinstance(met, Intersection) and isinstance(found, FiniteSet):
        # (the members whose signs the core does not know, the values of Lambert's function: the real
        # roots of x**(6/5) = (6/5)**x were met with [0, oo), unevaluated)
        decided = _members_in(found, where)
        if decided is not None:
            return decided
    return met


def _proved_sign(d: Expr) -> Optional[int]:
    """The sign of a real constant, proved: by interval arithmetic, with
    the values of Lambert's function enclosed (:func:`_lambert_sign`)."""
    if d.free_symbols:
        return None
    if d == 0:
        return 0
    return _lambert_sign(d) if d.has(LambertW) else _interval_sign(d)


def _in_interval(e: Expr, piece: Interval) -> Truth:
    """Whether the real number ``e`` is in the interval, by proved signs."""
    for bound, side, open_ in ((piece.start, 1, piece.left_open), (piece.end, -1, piece.right_open)):
        if bound.is_infinite is True:
            continue
        sign = _proved_sign(as_expr(e - bound))
        if sign is None:
            return None
        if sign == -side or (sign == 0 and open_):
            return False
    return True


def _members_in(found: FiniteSet, where: Set) -> Optional[Set]:
    """The members of a finite set of numbers in a union of intervals and
    finite sets, decided by proved signs where the core does not decide
    them; ``None`` when one is undecided."""
    pieces = [_set(a) for a in where.args] if isinstance(where, SetUnion) else [where]
    kept: list[Expr] = []
    for member in found.args:
        e = as_expr(member)
        if e.free_symbols:
            return None
        inside = contains(e, where)
        if inside is true or inside is false:
            if inside is true:
                kept.append(e)
            continue
        verdicts: list[Truth] = []
        for piece in pieces:
            if isinstance(piece, Interval):
                verdicts.append(_in_interval(e, piece))
            elif isinstance(piece, FiniteSet):
                verdicts.append(_member_of(e, piece))
            else:
                verdicts.append(None)
        if True in verdicts:
            kept.append(e)
        elif None in verdicts:
            return None
    return finite_set(*kept)


def _without_poles(found: Set, original: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """``found`` without the zeros of the denominators of ``original`` (the
    conditions ``d != 0`` of :func:`~sympy_extras.solvers.domainrule.
    defined_where`), which a kernel may have cancelled; ``None`` when they
    are not taken out. The reciprocals of the functions with poles are
    the functions which vanish there (:func:`~sympy_extras.solvers.solvers.
    poles_as_zeros`): ``1/tan(x)`` is ``0`` at ``pi/2``, where ``tan`` has a
    pole, and ``1/(tan(x) + 1)`` is ``cos(x)/(sin(x) + cos(x))`` (docs/
    conventions.md, "Zeros at the poles of a denominator")."""
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.solvers.domainrule import defined_where
    from sympy_extras.solvers.solvers import poles_as_zeros
    real = {x} | {s for s in original.free_symbols if isinstance(s, Symbol) and s.is_extended_real is True}
    for atom in _atoms(original):
        for c in defined_where(together(poles_as_zeros(as_expr(atom.lhs - atom.rhs), [x])), real):
            if not (isinstance(c, Relational) and c.rel_op == '!=' and c.has(x)) \
                    or isinstance(found, EmptySetClass):
                continue
            zeros = _solve_real(eq(c.lhs - c.rhs, 0), x, ctx)
            removed = None if zeros is None or found.free_symbols - {x} else _without(found, zeros)
            if removed is None:
                where = _solve_transcendental(c, x, ctx)
                if where is None:
                    return None
                removed = intersection(found, where)
            found = removed
    return found


def _differ(u: Expr, v: Expr) -> Truth:
    """Whether the numbers ``u`` and ``v`` differ, exactly."""
    d = cancel(expand(u - v))
    if d == 0:
        return False
    if d.is_number and d.is_zero is False:
        return True
    return None


def _without(found: Set, removed: Set) -> Optional[Set]:
    """``found`` (finite sets and images ``p*k + q`` of the integers,
    without parameters) without the points of ``removed``: a point which
    is the image of ``k = m`` takes ``m`` out of the integers. ``None`` when
    the difference is not decided so."""
    if isinstance(removed, EmptySetClass) or isinstance(found, EmptySetClass):
        return found
    if isinstance(found, SetUnion):
        members: list[Set] = []
        for a in found.args:
            member = _without(_set(a), removed)
            if member is None:
                return None
            members.append(member)
        return union(*members)
    if not isinstance(removed, FiniteSet):
        if isinstance(removed, (ImageSet, SetUnion)) and isinstance(found, ImageSet):
            return _family_without(found, removed)
        if isinstance(removed, (ImageSet, SetUnion)) and isinstance(found, FiniteSet):
            kept: list[Expr] = []
            for e in found.args:
                inside = _member_of(as_expr(e), removed)
                if inside is None:
                    return None
                if not inside:
                    kept.append(as_expr(e))
            return finite_set(*kept)
        return None
    points = [as_expr(v) for v in removed.args]
    if isinstance(found, FiniteSet):
        kept_: list[Expr] = []
        for e in found.args:
            verdicts = [_differ(as_expr(e), v) for v in points]
            if None in verdicts:
                return None
            if all(verdicts):
                kept_.append(as_expr(e))
        return finite_set(*kept_)
    if isinstance(found, ImageSet) and len(found.variables) == 1 and found.base_sets == (Integers,) \
            and isinstance(found.image, Expr):
        k = found.variables[0]
        line = _coefficients(found.image, k)
        if line is None or set(line) - {0, 1} or 1 not in line:
            return None
        p, q = line[1], line.get(0, Integer(0))
        indices: list[Expr] = []
        for v in points:
            m = cancel((v - q)/p)
            if isinstance(m, Integer):
                indices.append(m)
            elif not (m.is_number and m.is_integer is False):
                return None
        if not indices:
            return found
        return image_set(Tuple(k), found.image, complement(Integers, finite_set(*indices)))
    return None


#: the largest common period, in steps of a family, of the families :func:`_family_without` takes out of it
_MAX_RESIDUES = 360


def _family_without(found: ImageSet, removed: Set) -> Optional[Set]:
    """The image ``p*k + q`` of the integers without the points of
    ``removed``, a union of points and images ``p'*m + q'`` of the integers
    whose ratios ``p/p'`` and ``(q - q')/p'`` are rational: the ``k`` taken
    out are whole residue classes, and the rest is a union of images of
    the integers (``2*k*pi`` without ``pi*m`` is empty, ``pi*k/2`` without
    ``pi*m`` is ``pi*j + pi/2``); ``None`` for other sets."""
    from math import lcm
    if len(found.variables) != 1 or found.base_sets != (Integers,) or not isinstance(found.image, Expr):
        return None
    k = found.variables[0]
    line = _coefficients(found.image, k)
    if line is None or set(line) - {0, 1} or 1 not in line:
        return None
    p, q = line[1], line.get(0, Integer(0))
    classes: list[tuple[int, set[int]]] = []
    points: list[Expr] = []
    for part in (removed.args if isinstance(removed, SetUnion) else (removed,)):
        if isinstance(part, FiniteSet):
            points.extend(as_expr(v) for v in part.args)
            continue
        if not isinstance(part, ImageSet) or len(part.variables) != 1 or part.base_sets != (Integers,) \
                or not isinstance(part.image, Expr):
            return None
        other = _coefficients(part.image, part.variables[0])
        if other is None or set(other) - {0, 1} or 1 not in other:
            return None
        r, s = cancel(p/other[1]), cancel((q - other.get(0, Integer(0)))/other[1])
        if not isinstance(r, Rational):
            return None
        if not isinstance(s, Rational):
            # r*k + s ranges over s + Z/d (r = c/d in lowest terms), which meets the integers only when d*s is
            # an integer: a number d*s certified away from the integers takes out no k (the family 4*pi*k +
            # 4*atan(w), w a root of a polynomial of degree 16, against the poles 2*pi*m of cot(x/2) was
            # given up, and the equation cos(x/2)*cos(x + pi/4)*cot(x/2) = 2 left unsolved)
            if _away_from_the_integers(Integer(int(r.q))*s):
                continue
            return None
        d = int(r.q)
        classes.append((d, {k0 for k0 in range(d) if isinstance(r*k0 + s, Integer)}))
    period = 1
    for d, _ in classes:
        period = lcm(period, d)
    if period > _MAX_RESIDUES:
        return None
    indices: list[int] = []
    for v in points:
        m = cancel((v - q)/p)
        if isinstance(m, Integer):
            indices.append(int(m))
        elif not (m.is_number and (m.is_integer is False or _away_from_the_integers(m))):
            return None
    j = Dummy(k.name)
    pieces: list[Set] = []
    for k0 in range(period):
        if any(k0 % d in residues for d, residues in classes):
            continue
        excluded = [Integer((m - k0)//period) for m in indices if (m - k0) % period == 0]
        image = expand(as_expr(found.image._xreplace_evaluated({k: Integer(period)*j + Integer(k0)})))
        pieces.append(image_set(Tuple(j), image, complement(Integers, finite_set(*excluded)) if excluded
                                else Integers))
    return union(*pieces) if pieces else EmptySet


def _away_from_the_integers(e: Expr) -> bool:
    """Whether the number ``e`` is certified not to be an integer: its
    value to 15 reliable digits (:func:`~sympy_extras._numeric.
    reliable_complex`) has an imaginary part, or a real part farther from
    the nearest integer than its error; ``False`` when not decided."""
    from sympy_extras._numeric import reliable_complex
    if not e.is_number:
        return False
    z = reliable_complex(e, 15)
    if z is None:
        return False
    scale = max(1.0, abs(z))
    return abs(z.imag) > 1e-12*scale or abs(z.real - round(z.real)) > 1e-12*scale


def _member_of(e: Expr, s: Set) -> Truth:
    """Whether the number ``e`` is a member of a union of finite sets and
    images ``p*k + q`` of the integers, exactly."""
    if isinstance(s, SetUnion):
        verdicts = [_member_of(e, _set(a)) for a in s.args]
        if True in verdicts:
            return True
        return None if None in verdicts else False
    if isinstance(s, FiniteSet):
        verdicts_ = [_differ(e, as_expr(v)) for v in s.args]
        if False in verdicts_:
            return True
        return None if None in verdicts_ else False
    if isinstance(s, ImageSet):
        condition = _membership_condition(e, s)
        if isinstance(condition, BooleanTrue):
            return True
        if isinstance(condition, BooleanFalse):
            return False
    return None


def _solve_reduced(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    original = formula
    formula = _without_abs(formula, x)
    # the relations evaluated: Eq(exp(x) + 2, 0) is False for a real x
    formula = _map_atoms(formula, lambda a: _relation(a.rel_op, a.lhs, a.rhs))
    if isinstance(formula, BooleanFalse):
        return EmptySet
    if isinstance(formula, BooleanTrue):
        return _where_defined(Reals, original, x, ctx)
    if _polynomial(formula, x):
        # (polynomial once expanded: the logarithms of log(2*x) - log(x) - log(2) + x + 1 cancel)
        return _where_defined(in_radicals(_cad_set(formula, x)), original, x, ctx)
    rational = _cleared(formula, x)
    if rational is not None and _polynomial(rational, x):
        # a rational formula (after the absolute values): 1/c > 1
        return _where_defined(in_radicals(_cad_set(rational, x)), original, x, ctx)
    rewritten = _map_atoms(formula, lambda a: _relation(a.rel_op, _rewrite(a.lhs, x), _rewrite(a.rhs, x)))
    if isinstance(rewritten, BooleanFalse):
        # (decided once the functions are exponentials: sinh(x) = cosh(x) is -exp(-x) = 0, left unsolved)
        return EmptySet
    if isinstance(rewritten, BooleanTrue):
        return _where_defined(Reals, original, x, ctx)
    if _one_trigonometric_kernel(formula, x):
        # (an equation in sin(x) alone with a parameter, sin(x)**2 = a: the kernel tan(x/2) gave a quartic,
        # whose roots in radicals with a parameter lost the solutions pi/2 + pi*k at a = 1)
        composed = _composed(formula, x, ctx)
        if composed is not None:
            return composed
    reduction = polynomialize(formula, x)
    if reduction is None:
        factored = _by_factors(formula, x, ctx)
        if factored is not None:
            return _where_defined(factored, original, x, ctx)
        composed = _composed(formula, x, ctx)
        if composed is not None:
            return composed
        constant = _constant_function(formula, x, ctx)
        if constant is not None:
            return constant
        inverse = _inverse_trigonometric(formula, x, ctx)
        if inverse is not None:
            return inverse
        logarithms = _logarithm_of_sides(formula, x, ctx)
        if logarithms is not None:
            return _where_defined(logarithms, original, x, ctx)
        roots = _even_power_roots(formula, x, ctx)
        if roots is not None:
            return roots
        lambert = _lambert(formula, x, ctx)
        return lambert if lambert is not None else _parametric_lambert(formula, x, ctx)
    side: Boolean = true
    if reduction.family == 'exp':
        side = reduction.variable > 0
    elif reduction.family == 'root':
        side = reduction.variable >= 0
    values = _solve_real(and_(reduction.formula, side), x=reduction.variable, ctx=ctx)
    if values is None:
        return None
    conditioned = _kernel_preimage(reduction, values, ctx)
    if conditioned is None:
        return None
    if any(condition is not true for _, condition in conditioned) \
            and any(a.rel_op != '==' for a in _atoms(reduction.formula)):
        return _pulled_back_by_cases(reduction.argument, x, conditioned, ctx)
    pulled = _pulled_back(reduction.argument, x, conditioned, ctx)
    if pulled is not None and all(a.rel_op == '==' for a in _atoms(original)):
        # (the zeros of a denominator which the kernel cancelled: (1 - cos(x)**2)/sin(x) = 0 is 2*w/(1 + w**2) = 0
        # in w = tan(x/2), and its poles 2*pi*k were its solutions, sympy/sympy#32176 SS2)
        return _without_poles(pulled, original, x, ctx)
    return pulled


def _pulled_back_by_cases(u: Expr, x: Symbol, conditioned: list[Conditioned], ctx: _Context) -> Optional[Set]:
    """:func:`_pulled_back` for the solutions of an inequality by cases
    on the parameters: the conditions are written on the parameters
    (``a <= 0`` for ``a*exp(-1) <= 0``), the cases with one set are
    joined, and an end which is a real number under its condition
    (``log(a)`` under ``a > 0``) is one while the argument is inverted:
    ``-2*x > log(a)`` was left unsolved."""
    back: dict[Basic, Basic] = {}
    stand_ins: dict[Expr, Symbol] = {}

    def standing(end: Expr, condition: Boolean) -> Expr:
        if end.is_infinite is True or end.is_real is True or not _real_under(end, condition):
            return end
        if end not in stand_ins:
            stand_ins[end] = Dummy('end', real=True)
            back[stand_ins[end]] = end
        return stand_ins[end]

    pieces: list[tuple[Boolean, Set]] = []
    for members, condition in conditioned:
        if isinstance(members, Interval):
            members = interval(standing(members.start, condition), standing(members.end, condition),
                               members.left_open, members.right_open)
        pulled = _pulled_back(u, x, [(members, true)], ctx)
        if pulled is None and not back:
            pulled = _pulled_back(u, x, [(members, condition)], ctx)
        if pulled is None:
            return None
        for part in (pulled.args if isinstance(pulled, SetUnion) else (pulled,)):
            member, where = _set(part), condition
            if isinstance(member, ConditionSet) and member.sym == x:
                if x in member.condition.free_symbols:
                    return None
                where, member = and_(condition, _xreplace(member.condition, back)), member.base_set
            member = _set(member._xreplace_evaluated(back))
            if isinstance(member, Interval) and member.start.is_infinite is True and member.end.is_infinite is True:
                member = Reals
            try:
                tidied = parameter_condition(where)
            except TypeError:
                tidied = where
            pieces.extend((c, member) for c in alternatives(tidied) if c is not false)
    return _assembled(_merged_pieces(pieces), x, ctx)


def _pulled_back(u: Expr, x: Symbol, conditioned: list[Conditioned], ctx: _Context) -> Optional[Set]:
    """The ``x`` at which the argument ``u`` takes the values, each set
    of values under its condition on the parameters."""
    results: list[Set] = []
    for argument_values, condition in conditioned:
        result = _argument_preimage(u, x, argument_values, ctx)
        if result is not None and condition is not true:
            result = _without_reals(result, condition)
        if u != x and condition is not true \
                and (result is None or result.has(ConditionSet) or result.has(Intersection)):
            # the parameters which the condition makes real are real symbols while the argument is
            # inverted: asin(x) = exp(a) under Eq(im(a), 0) asks for exp(a) <= pi/2 only
            real = _with_real_parameters(u, x, argument_values, condition, ctx)
            if real is not None:
                result = real
        if result is None:
            return None
        results.append(result if condition is true else condition_set(x, condition, result))
    return union(*results) if results else EmptySet


def _with_real_parameters(u: Expr, x: Symbol, values: Set, condition: Boolean, ctx: _Context) -> Optional[Set]:
    """The inverse image of the values under the argument with the
    symbols ``a`` of which the condition says ``Eq(im(a), 0)`` taken for
    real numbers; they are written ``re(a)`` in the conditions of the
    result (an inequality of a number which is not real is an error of
    the core, and the conditions of a set are evaluated together) and
    ``a`` in its elements. ``None`` when the condition says so of no
    symbol."""
    forward: dict[Basic, Basic] = {}
    elements: dict[Basic, Basic] = {}
    conditions: dict[Basic, Basic] = {}
    for c in (condition.args if isinstance(condition, And) else (condition,)):
        if isinstance(c, Relational) and c.rel_op == '==' and c.rhs == 0 and isinstance(c.lhs, Im):
            symbol = c.lhs.args[0]
            if isinstance(symbol, Symbol) and symbol not in forward and symbol != x:
                dummy = Dummy(symbol.name, real=True)
                forward[symbol] = dummy
                elements[dummy] = symbol
                conditions[dummy] = Re(symbol)
    if not forward:
        return None
    found = _argument_preimage(as_expr(u._xreplace_evaluated(forward)), x,
                               _set(values._xreplace_evaluated(forward)), ctx)
    return None if found is None else _restored(found, elements, conditions)


def _restored(s: Set, elements: dict[Basic, Basic], conditions: dict[Basic, Basic]) -> Set:
    if isinstance(s, ConditionSet):
        return condition_set(s.sym, _xreplace(s.condition, conditions), _restored(s.base_set, elements, conditions))
    if isinstance(s, (SetUnion, Intersection)):
        members = [_restored(_set(a), elements, conditions) for a in s.args]
        return union(*members) if isinstance(s, SetUnion) else intersection(*members)
    return _set(s._xreplace_evaluated(elements))


# ---------------------------------------------------------------------------
# one function of the unknown equal to a value

def _peeled(f: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(g, c)`` with ``f = 0`` equivalent to ``g = c``: the terms free
    of ``x`` moved to the right, the factors free of ``x`` which are
    nonzero numbers divided out."""
    lhs: Expr = f
    c: Expr = Integer(0)
    for _ in range(20):
        if isinstance(lhs, Add):
            independent, dependent = lhs.as_independent(x, as_Add=True)
            if independent == 0:
                break
            lhs, c = dependent, c - independent
            continue
        if isinstance(lhs, Mul):
            independent, dependent = lhs.as_independent(x, as_Add=False)
            if independent == 1 or not independent.is_number or independent.is_zero is not False:
                break
            lhs, c = dependent, c/independent
            continue
        break
    return lhs, c


def _in_range(v: Expr, ctx: _Context, within: Callable[[Expr], Boolean]) -> Boolean:
    """The condition under which the value ``v`` is a real number in a
    range, ``within`` writing the range of a real number: with
    ``Eq(im(v), 0)`` and the range of ``re(v)`` for a value which is not
    known to be real (an inequality of a number which is not real is an
    error of the core)."""
    real = _real_value(v, ctx)
    if real is false:
        return false
    if real is true:
        return within(v)
    from .solvers import _part
    return and_(real, within(_part(v, False)))


class _StandIns:
    """Real symbols standing for the values ``f(c)`` of the argument
    while it is inverted: the values are real under the condition they
    come with (``asin(c)`` for ``-1 <= c <= 1``), which the solvers of
    the inner equation do not know. Afterwards the symbols are replaced
    by the values in the elements, and by the values at ``re(c)`` in
    the conditions for a ``c`` which is not known to be real (the
    conditions of a set are evaluated together, and an inequality of a
    number which is not real is an error of the core)."""

    def __init__(self, c: Expr, ctx: _Context) -> None:
        from .solvers import _part
        self.c: Final[Expr] = c
        self.real_c: Final[Expr] = c if _real_value(c, ctx) is true else _part(c, False)
        self.elements: Final[dict[Basic, Basic]] = {}
        self.conditions: Final[dict[Basic, Basic]] = {}

    def value(self, make: Callable[[Expr], Expr]) -> Expr:
        e = make(self.c)
        if e.is_real is True and self.real_c == self.c:
            return e
        symbol = Dummy('v', real=True)
        self.elements[symbol] = e
        self.conditions[symbol] = make(self.real_c)
        return symbol

    def restored(self, found: Set) -> Set:
        return _restored(found, self.elements, self.conditions) if self.elements else found


def _function_values(g: Expr, c: Expr, x: Symbol, ctx: _Context,
                     stand: _StandIns) -> Optional[tuple[Expr, list[Conditioned]]]:
    """For ``g = f(u)`` with a function ``f`` written here, the argument
    ``u`` and its real values at which ``f(u) = c`` for a real ``u``,
    with the conditions on ``c``: the principal range of an inverse
    function (``asin(u) = c`` at ``u = sin(c)`` for ``-pi/2 <= c <=
    pi/2`` only: ``asin(sin(2))`` is ``pi - 2``), the range of the
    function (``sin(u) = c`` for ``-1 <= c <= 1``, ``Abs(u) = c`` for
    ``c >= 0``), the ranges of the two real branches of Lambert's
    function (no value for another branch, an integer which is not 0 or
    -1). The functions are the real ones: a ``c`` which is not real
    is no value of them."""
    half = pi/2
    zero = Integer(0)
    always: Callable[[Expr], Boolean] = lambda t: true
    unit: Callable[[Expr], Boolean] = lambda t: and_(-1 <= t, t <= 1)
    within: Callable[[Expr], Boolean]
    if isinstance(g, Pow):
        if not g.base.has(x) and g.exp.has(x):
            return _exponential_values(g, c, ctx)
        return _power_values(g, c, x, ctx, stand)
    if not isinstance(g, (Asin, Acos, Atan, Acot, Asec, Acsc, Asinh, Acosh, Atanh, Acoth, Asech, Acsch, Abs,
                          LambertW, Sin, Cos, Tan, Cot, Sinh, Cosh, Tanh, Coth)):
        return None
    u = as_expr(g.args[0])
    k = _integer('k')
    inverse: Callable[[Expr], Expr]
    values: Optional[Set] = None
    if isinstance(g, Asin):
        inverse, within = sin, lambda t: and_(-half <= t, t <= half)
    elif isinstance(g, Acos):
        inverse, within = cos, lambda t: and_(t >= 0, t <= pi)
    elif isinstance(g, Atan):
        inverse, within = tan, lambda t: and_(-half < t, t < half)
    elif isinstance(g, Acot):
        # acot(0) is pi/2, and acot takes the value 0 nowhere
        inverse, within = cot, lambda t: and_(-half < t, t <= half, ne(t, 0))
    elif isinstance(g, Asec):
        inverse, within = sec, lambda t: and_(t >= 0, t <= pi, ne(t, half))
    elif isinstance(g, Acsc):
        inverse, within = csc, lambda t: and_(-half <= t, t <= half, ne(t, 0))
    elif isinstance(g, Asinh):
        inverse, within = sinh, always
    elif isinstance(g, Acosh):
        inverse, within = cosh, lambda t: t >= 0
    elif isinstance(g, Atanh):
        inverse, within = tanh, always
    elif isinstance(g, Acoth):
        inverse, within = coth, lambda t: ne(t, 0)
    elif isinstance(g, Asech):
        inverse, within = sech, lambda t: t >= 0
    elif isinstance(g, Acsch):
        inverse, within = csch, lambda t: ne(t, 0)
    elif isinstance(g, Abs):
        inverse, within = lambda t: t, lambda t: t >= 0
        value = stand.value(inverse)
        values = finite_set(value, -value)
    elif isinstance(g, LambertW):
        # the principal branch is real from -1/e on, with the values from -1 on; the branch -1 is real
        # on [-1/e, 0), with the values up to -1; no other branch is real at a real number
        branch = as_expr(g.args[1]) if len(g.args) == 2 else zero
        inverse = lambda t: t*exp(t)
        if branch == 0:
            within = lambda t: t >= -1
        elif branch == -1:
            within = lambda t: t <= -1
        elif branch.is_integer is True and (branch.is_positive is True or (branch + 1).is_negative is True):
            # the other branches take no real value at a real number (the imaginary part of W_k is
            # between (2*k - 2)*pi and (2*k + 1)*pi for k > 0, and W_(-k) is its conjugate off the
            # negative numbers, where the branch -1 alone is real): the equation was left unsolved
            return u, []
        else:
            return None
    elif isinstance(g, Sin):
        inverse, within = asin, unit
        angle = stand.value(inverse)
        values = union(_image(angle + 2*pi*k, k), _image(pi - angle + 2*pi*k, k))
    elif isinstance(g, Cos):
        inverse, within = acos, unit
        angle = stand.value(inverse)
        values = union(_image(angle + 2*pi*k, k), _image(-angle + 2*pi*k, k))
    elif isinstance(g, Tan):
        inverse, within = atan, always
        values = _image(stand.value(inverse) + pi*k, k)
    elif isinstance(g, Sinh):
        inverse, within = asinh, always
    elif isinstance(g, Cosh):
        # (the two values +-acosh(c), one at c = 1)
        inverse, within = acosh, lambda t: t >= 1
        value = stand.value(inverse)
        values = finite_set(value, -value)
    elif isinstance(g, Tanh):
        inverse, within = atanh, lambda t: and_(-1 < t, t < 1)
    elif isinstance(g, Coth):
        inverse, within = acoth, lambda t: or_(t < -1, t > 1)
    else:
        inverse, within = acot, always
        values = _image(stand.value(inverse) + pi*k, k)
    if values is None:
        values = finite_set(stand.value(inverse))
    return u, _decided([(values, _in_range(c, ctx, within))], ctx)


def _decided(found: list[Conditioned], ctx: _Context) -> list[Conditioned]:
    """The sets of values whose conditions the context does not refute,
    without the conditions it proves."""
    result: list[Conditioned] = []
    for values, condition in found:
        truth = ctx.truth(condition)
        if truth is not False:
            result.append((values, true if truth is True else condition))
    return result


def _exponential_values(g: Pow, c: Expr, ctx: _Context) -> Optional[tuple[Expr, list[Conditioned]]]:
    """``a**u = c`` for a real base ``a`` with parameters (``a**x = b``:
    left unsolved) and a real ``c``: the real ``u`` by the sign of ``a``.
    For ``a > 0``, ``a != 1``: ``u = log(c)/log(a)`` where ``c > 0``; for
    ``a = 1`` every ``u`` where ``c = 1``. For ``a = 0``: ``0**u`` is ``0``
    for ``u > 0``, ``1`` at ``u = 0`` and not a number for ``u < 0``. For
    ``a < 0`` the principal power ``|a|**u*exp(I*pi*u)`` is real at the
    integers ``u`` only, where it is ``(-1)**u*|a|**u``: ``u =
    log(|c|)/log(-a)`` when it is an integer, even for ``c > 0`` and odd
    for ``c < 0`` (``a != -1``); the even integers for ``a = -1``,
    ``c = 1``, the odd ones for ``c = -1``. Mathematica's ``Reduce`` over
    the reals takes the same real powers."""
    a, u = g.base, g.exp
    if a.is_real is not True or c.is_real is not True or a.is_positive is True:
        return None
    k = _integer('k')
    zero, one = Integer(0), Integer(1)

    def ratio(e: Expr) -> Expr:
        # (log(4)/(2*log(2)) is 1 with the logarithms of primes: the condition is decided at numbers)
        return cancel(_prime_logarithms(e)) if e.is_number else e

    found: list[Conditioned] = [
        (finite_set(ratio(log(c)/log(a))), and_(a > 0, ne(a, 1), c > 0)),
        (Reals, and_(eq(a, 1), eq(c, 1))),
        (interval(zero, oo, True, True), and_(eq(a, 0), eq(c, 0))),
        (finite_set(zero), and_(eq(a, 0), eq(c, 1))),
        (finite_set(ratio(log(c)/log(-a))),
         and_(a < 0, ne(a, -1), c > 0, contains(ratio(log(c)/(2*log(-a))), Integers))),
        (finite_set(ratio(log(-c)/log(-a))),
         and_(a < 0, ne(a, -1), c < 0, contains(ratio((log(-c)/log(-a) - one)/2), Integers))),
        (_image(2*k, k), and_(eq(a, -1), eq(c, 1))),
        (_image(2*k + 1, k), and_(eq(a, -1), eq(c, -1))),
    ]
    return u, _decided([(values, condition) for values, condition in found if condition is not false], ctx)


def _power_values(g: Pow, c: Expr, x: Symbol, ctx: _Context,
                  stand: _StandIns) -> Optional[tuple[Expr, list[Conditioned]]]:
    """``u**b = c`` for a real exponent ``b`` free of ``x`` which is no
    rational number: the real ``u`` by its sign. A positive ``u`` is
    ``c**(1/b)`` for ``c > 0`` and ``b != 0``. A negative one, ``-t``,
    has the power ``t**b*exp(I*pi*b)``, a real number for an integer
    ``b`` only: ``u = -c**(1/b)`` for an even ``b`` and ``c > 0``,
    ``u = -(-c)**(1/b)`` for an odd ``b`` and ``c < 0``. ``u = 0`` for
    ``c = 0`` and ``b > 0``, and every ``u`` for ``b = 0`` and ``c = 1``.
    As for the other functions, a ``c`` which is not real is no value
    of the power (the principal power of a negative ``u`` with an
    exponent which is no integer is not a real function). An exponent
    which is not known to be real: :func:`_complex_power_values`."""
    u, b = g.base, g.exp
    if not u.has(x) or b.has(x) or isinstance(b, Rational):
        return None
    if b.is_real is not True:
        return _complex_power_values(u, b, c, x, ctx, stand)
    if b.is_zero is not False and u.is_polynomial(x) is not True:
        # (at b = 0 every x at which u is defined: not written here)
        return None
    nonzero_exponent = ne(b, 0)
    found: list[Conditioned] = [
        (finite_set(stand.value(lambda t: pow(t, 1/b))), and_(_in_range(c, ctx, lambda t: t > 0), nonzero_exponent))]
    found.append((finite_set(-stand.value(lambda t: pow(t, 1/b))),
                  and_(_in_range(c, ctx, lambda t: t > 0), contains(b/2, Integers), nonzero_exponent)))
    found.append((finite_set(-stand.value(lambda t: pow(-t, 1/b))),
                  and_(_in_range(c, ctx, lambda t: t < 0), contains((b - 1)/2, Integers))))
    found.append((finite_set(Integer(0)), and_(eq(c, 0), b > 0)))
    found.append((Reals, and_(eq(b, 0), eq(c, 1))))
    return u, _decided([(values, condition) for values, condition in found if condition is not false], ctx)


def _complex_power_values(u: Expr, b: Expr, c: Expr, x: Symbol, ctx: _Context,
                          stand: _StandIns) -> Optional[tuple[Expr, list[Conditioned]]]:
    """``u**b = c`` for an exponent ``b`` free of ``x`` which is not
    known to be real, ``A = re(b)`` and ``B = im(b)``: the solutions of
    a real exponent (:func:`_power_values`) under ``B = 0``, and under
    ``B != 0`` the real ``u`` at which the principal power
    ``exp(b*log(u))`` is the real number ``c``. For ``u > 0`` and ``L =
    log(u)`` the power is ``exp(A*L)*exp(I*B*L)``, a real number for
    ``B*L = k*pi`` with an integer ``k``, and then it is
    ``(-1)**k*exp(A*L)``: ``u = |c|**(1/A)`` where ``k = B*log|c|/(A*pi)``
    is an integer of the parity of the sign of ``c`` (``A != 0``), and
    for ``A = 0`` every ``u = exp(k*pi/B)`` with ``k`` of that parity
    where ``|c| = 1``. For ``u = -t < 0`` and ``L = log(t)`` the power
    is ``exp(A*L - B*pi)*exp(I*(B*L + A*pi))``, a real number for ``B*L +
    A*pi = k*pi``, and then it is ``(-1)**k*exp(A*L - B*pi)``: ``u =
    -exp((log|c| + B*pi)/A)`` where ``k = A + B*(log|c| + B*pi)/(A*pi)``
    is an integer of the parity of the sign of ``c``, and for ``A = 0``
    every ``u = -exp(k*pi/B)`` with ``k`` of that parity where ``|c| =
    exp(-B*pi)``. ``u = 0`` for ``c = 0`` and ``A > 0``. Under ``B !=
    0`` the power is no real function, and a ``c`` which is not known
    to be real is a value of it as well (``x = E`` solves ``x**I =
    exp(I)``): the same with its argument ``t`` in the place of ``0``
    and ``pi``, ``B*L = t`` and ``B*L + A*pi = t`` up to multiples of
    ``2*pi``. (The equation was left unsolved.)"""
    if u.is_polynomial(x) is not True:
        return None
    found: list[Conditioned] = []
    A, B = Re(b).doit(), Im(b).doit()
    if not (isinstance(A, Expr) and isinstance(B, Expr)) or A.has(Abs) or B.has(Abs):
        return None
    if b.is_real is None:
        # the real exponent: a real symbol in its place, the exponent in the elements and its real
        # part in the conditions afterwards
        exponent = Dummy('b', real=True)
        real = _power_values(Pow(u, exponent), c, x, ctx, stand)
        if real is None:
            return None
        in_elements: dict[Basic, Basic] = {exponent: b}
        in_conditions: dict[Basic, Basic] = {exponent: A}
        for symbol in list(stand.elements):
            stand.elements[symbol] = stand.elements[symbol].xreplace(in_elements)
            stand.conditions[symbol] = stand.conditions[symbol].xreplace(in_conditions)
        stand.elements[exponent] = b
        stand.conditions[exponent] = A
        found.extend((values, and_(eq(B, 0), condition)) for values, condition in real[1])
    k = _integer('k')
    off = ne(B, 0)
    if _real_value(c, ctx) is not true:
        # a value which is not known to be real, by its modulus and its argument t: for u > 0 the power
        # is c for A*L = log|c| and B*L = t (mod 2*pi); for u < 0, A*L - B*pi = log|c| and
        # B*L + A*pi = t (mod 2*pi)
        from sympy_extras.functions.elementary.complexes import arg
        size_c, angle = log(Abs(c)), arg(c)
        if A.is_zero is not True:
            found.append((finite_set(exp(size_c/A)),
                          and_(off, ne(A, 0), ne(c, 0), contains((B*size_c/A - angle)/(2*pi), Integers))))
            found.append((finite_set(-exp((size_c + B*pi)/A)),
                          and_(off, ne(A, 0), ne(c, 0),
                               contains((B*(size_c + B*pi)/A + A*pi - angle)/(2*pi), Integers))))
        if A.is_zero is not False:
            found.append((_image(exp((angle + 2*k*pi)/B), k), and_(off, eq(A, 0), eq(Abs(c), 1))))
            found.append((_image(-exp((angle + 2*k*pi)/B), k), and_(off, eq(A, 0), eq(Abs(c), exp(-B*pi)))))
        found.append((finite_set(Integer(0)), and_(off, eq(c, 0), A > 0)))
        return u, _decided([(values, condition) for values, condition in found if condition is not false], ctx)
    for sign, of_sign in ((1, c > 0), (-1, c < 0)):
        if of_sign is false:
            continue
        shift = Integer(0) if sign == 1 else Rational(1, 2)
        size = log(c) if sign == 1 else log(-c)
        if A.is_zero is not True:
            found.append((finite_set(exp(size/A)),
                          and_(off, ne(A, 0), of_sign, contains(B*size/(2*A*pi) - shift, Integers))))
            found.append((finite_set(-exp((size + B*pi)/A)),
                          and_(off, ne(A, 0), of_sign,
                               contains((A + B*(size + B*pi)/(A*pi))/2 - shift, Integers))))
        if A.is_zero is not False:
            step = 2*k*pi/B if sign == 1 else (2*k + 1)*pi/B
            found.append((_image(exp(step), k), and_(off, eq(A, 0), eq(c, sign))))
            found.append((_image(-exp(step), k), and_(off, eq(A, 0), eq(c, sign*exp(-B*pi)))))
    found.append((finite_set(Integer(0)), and_(off, eq(c, 0), A > 0)))
    return u, _decided([(values, condition) for values, condition in found if condition is not false], ctx)


# ---------------------------------------------------------------------------
# functions defined by cases

#: the most cases of one formula
_MAX_CASES = 48


def _real_valued(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is a real number at every real ``x``, by the
    assumptions of its other symbols."""
    return as_expr(e._xreplace_evaluated({x: Dummy(x.name, real=True)})).is_real is True


def _cases_of(atom: Expr, x: Symbol) -> Optional[list[tuple[Boolean, Expr]]]:
    """The cases of a function defined by cases on the sign of real
    arguments: the conditions on the unknown, which exclude each other,
    with the values. ``None`` when an argument is not known to be real
    at the real ``x``."""
    zero = Integer(0)
    arguments = [as_expr(a) for a in atom.args if isinstance(a, Expr)]
    cases: list[tuple[Boolean, Expr]]
    if isinstance(atom, (Abs, Sign)) or (isinstance(atom, Heaviside) and len(arguments) == 2):
        u = arguments[0]
        if not _real_valued(u, x):
            return None
        if isinstance(atom, Abs):
            return [(u >= zero, u), (u < zero, -u)]
        if isinstance(atom, Sign):
            return [(u > zero, Integer(1)), (u < zero, Integer(-1)), (eq(u, zero), zero)]
        cases = [(u > zero, Integer(1)), (u < zero, zero)]
        if arguments[1].is_finite is True or arguments[1].free_symbols:
            cases.append((eq(u, zero), arguments[1]))
        return cases
    if isinstance(atom, (Max, Min)):
        if len(arguments) != len(atom.args) or not all(_real_valued(u, x) for u in arguments):
            return None
        largest = isinstance(atom, Max)
        cases = []
        for i, u in enumerate(arguments):
            # the first of the arguments which are the largest (the smallest)
            before: list[Boolean] = [(u > v if largest else u < v) for v in arguments[:i]]
            after: list[Boolean] = [(u >= v if largest else u <= v) for v in arguments[i + 1:]]
            cases.append((and_(*before, *after), u))
        return cases
    if isinstance(atom, Piecewise):
        cases = []
        earlier: list[Boolean] = []
        for pair in atom.args:
            if not isinstance(pair, ExprCondPair):
                return None
            condition = pair.cond
            if not _relations_only(condition):
                return None
            for relation in _atoms(condition):
                if not (_real_valued(relation.lhs, x) and _real_valued(relation.rhs, x)):
                    return None
            cases.append((and_(*earlier, condition), pair.expr))
            earlier.append(_negated(condition))
        return cases
    return None


def _relations_only(b: Boolean) -> bool:
    """Whether a condition is made of relations by ``And``, ``Or`` and
    ``Not`` only."""
    if isinstance(b, (Relational, BooleanTrue, BooleanFalse)):
        return True
    if isinstance(b, (And, Or, Not)):
        return all(isinstance(a, Boolean) and _relations_only(a) for a in b.args)
    return False


def _negated(b: Boolean) -> Boolean:
    """The negation of a condition made of relations, with no ``Not``
    in it: the opposite relations (the sides are real numbers)."""
    if isinstance(b, BooleanTrue):
        return false
    if isinstance(b, BooleanFalse):
        return true
    if isinstance(b, Relational):
        opposite = {'<': '>=', '<=': '>', '>': '<=', '>=': '<', '==': '!=', '!=': '=='}[b.rel_op]
        return _relation(opposite, b.lhs, b.rhs)
    if isinstance(b, Not):
        return _boolean(b.args[0])
    if isinstance(b, And):
        return or_(*[_negated(_boolean(a)) for a in b.args])
    if isinstance(b, Or):
        return and_(*[_negated(_boolean(a)) for a in b.args])
    raise TypeError("expected a condition made of relations, got %s" % (b,))


def _case_function(formula: Boolean, x: Symbol) -> Optional[Expr]:
    """A function of ``x`` defined by cases in the formula, none other
    inside it."""
    found = [as_expr(a) for a in formula.atoms(Abs, Sign, Max, Min, Heaviside, Piecewise) if a.has(x)]
    found.sort(key=_operations)
    for a in found:
        if not any(o != a and a.has(o) for o in found):
            return a
    return None


def _empty_region(region: Boolean, x: Symbol) -> bool:
    """Whether a region of the real line given by polynomial relations
    with rational coefficients is empty."""
    if isinstance(region, BooleanFalse):
        return True
    if isinstance(region, BooleanTrue) or not _relations_only(region) or region.free_symbols != {x} \
            or not _polynomial(region, x):
        return False
    return isinstance(_cad_set(region, x), EmptySetClass)


def _leaves(formula: Boolean, x: Symbol) -> Optional[list[tuple[Boolean, Boolean]]]:
    """The formula on each region of the real line where its functions
    defined by cases are one expression: the pairs of the region (a
    condition on ``x``) and of the formula without these functions
    there. ``None`` without such a function, when one is not written by
    cases here, or beyond :data:`_MAX_CASES` cases."""
    if _case_function(formula, x) is None:
        return None
    pending: list[tuple[Boolean, Boolean]] = [(true, formula)]
    leaves: list[tuple[Boolean, Boolean]] = []
    while pending:
        region, current = pending.pop()
        atom = _case_function(current, x)
        if atom is None:
            leaves.append((region, current))
            continue
        cases = _cases_of(atom, x)
        if cases is None:
            return None
        for condition, value in cases:
            inside = and_(region, condition)
            if _empty_region(inside, x):
                continue
            there = _replaced_where_defined(current, atom, value, x)
            there = _map_atoms(there, lambda a: _relation(a.rel_op, a.lhs, a.rhs))
            if isinstance(there, BooleanFalse):
                continue
            pending.append((inside, there))
        if len(pending) + len(leaves) > _MAX_CASES:
            return None
    return leaves


def _without_positive_factors(e: Expr) -> Expr:
    """A product without its factors which are positive numbers and not
    rational (``a`` for ``a*exp(-1)``): it has the same sign."""
    if not isinstance(e, Mul):
        return e
    kept = [as_expr(f) for f in e.args if isinstance(f, Rational) or not (f.is_number and f.is_positive is True)]
    return mul(*kept) if len(kept) < len(e.args) else e


def _parameter_statement(formula: Boolean) -> Boolean:
    """A formula free of the unknown as a condition on the parameters
    which no value of them makes an error of the core: the inequalities
    by :func:`~sympy_extras.solvers.solvers.sign_statement`."""
    from .solvers import root_equation, sign_statement

    def statement(a: Relational) -> Boolean:
        if a.rel_op in ('<', '<=', '>', '>='):
            return sign_statement(_without_positive_factors(as_expr(a.lhs - a.rhs)), a.rel_op)
        if a.rel_op == '==' and isinstance(a.lhs, Log) and a.rhs.is_number and a.rhs.is_real is True:
            # (Eq(a, 1) for Eq(log(a), 0))
            return eq(as_expr(a.lhs.args[0]), exp(a.rhs))
        if a.rel_op in ('==', '!='):
            # (a principal root equal to a number, as the value of the parameter)
            solved = root_equation(as_expr(a.lhs - a.rhs))
            if solved is not None:
                if a.rel_op == '==':
                    return solved
                if isinstance(solved, Relational):
                    return ne(solved.lhs, solved.rhs)
                return true if isinstance(solved, BooleanFalse) else false
        return a

    return _map_atoms(formula, statement)


def parameter_condition(condition: Boolean) -> Boolean:
    """A condition on the parameters written on the parameters
    themselves: the inequalities as statements which no value of the
    parameters makes an error of the core, an equation or an inequation
    between a principal root and a number as the value of the parameter,
    the relations on one real parameter as the intervals and points of
    their solution set.

    >>> from sympy_extras.core import Ne, Rational, Symbol, sqrt
    >>> from sympy_extras.solvers.transcendental import parameter_condition
    >>> a, r = Symbol('a'), Symbol('r', real=True)
    >>> parameter_condition(Ne((-a)**Rational(1, 3), -1 + sqrt(3)))
    Ne(a, 10 - 6*sqrt(3))
    >>> parameter_condition((r > 0) & (sqrt(r) < 2))
    (r > 0) & (r < 4)
    """
    return _tidy(_parameter_statement(condition))


def _region_cases(region: Boolean, x: Symbol, ctx: _Context) -> Optional[list[tuple[Boolean, Set]]]:
    """The real ``x`` of a region as sets under conditions on the
    parameters (a region with a parameter, ``x**2 - r >= 0`` for
    ``Abs(x**2 - r)``, is the real line for ``r <= 0`` and two
    half-lines for ``r > 0``); ``None`` when it is not solved."""
    found = _solve_real(region, x, ctx)
    if found is None:
        return None
    cases: list[tuple[Boolean, Set]] = []
    for member in (found.args if isinstance(found, SetUnion) else (found,)):
        part = _set(member)
        condition: Boolean = true
        if isinstance(part, ConditionSet) and part.sym == x and x not in part.condition.free_symbols:
            condition, part = part.condition, part.base_set
        if part.has(ConditionSet):
            return None
        cases.append((condition, part))
    return cases


def _at_element(region: Boolean, x: Symbol, e: Expr, real: bool) -> Boolean:
    """The condition on the parameters under which the value ``e`` of
    ``x`` is in the region (and is a real number, when this is not
    known)."""
    from .solvers import sign_statement

    def statement(a: Relational) -> Boolean:
        if a.lhs.is_infinite is True or a.rhs.is_infinite is True:
            # x < oo, of the relations of an unbounded interval: a real number is finite
            below = a.lhs if a.rel_op in ('<', '<=') else a.rhs
            above = a.rhs if a.rel_op in ('<', '<=') else a.lhs
            if a.rel_op in ('<', '<=', '>', '>=') and (below == NegativeInfinity() or above == oo) \
                    and below != oo and above != NegativeInfinity():
                return true
            return false
        difference = as_expr((a.lhs - a.rhs).subs(x, e))
        if a.rel_op in ('<', '<=', '>', '>='):
            return sign_statement(difference, a.rel_op)
        return _relation(a.rel_op, difference, Integer(0))

    def linear(a: Relational) -> Boolean:
        # a polynomial relation of a higher degree as the relations of its solution set, which
        # compare the unknown with numbers: x**2 - 1 >= 0 as (x <= -1) | (x >= 1)
        coefficients = _coefficients(a.lhs - a.rhs, x)
        if a.free_symbols != {x} or coefficients is None or max(coefficients) < 2 or not _polynomial(a, x):
            return a
        solved = in_radicals(_cad_set(a, x))
        if isinstance(solved, EmptySetClass):
            return false
        if isinstance(solved, RealsClass):
            return true
        if isinstance(solved, (Interval, FiniteSet, SetUnion)) and not solved.has(ConditionSet):
            written = solved.as_relational(x)
            if _relations_only(written):
                return written
        return a

    inside = _map_atoms(_map_atoms(region, linear), statement)
    return and_(sign_statement(e, 'real'), inside) if real else inside


def _bound_interval(c: Basic, parameter: Symbol) -> Optional[Set]:
    """The half-line (or the point) of a relation between the parameter
    and a real number which is not a rational one, the relation linear
    in the parameter with a rational coefficient (``r > 3/2 -
    sqrt(17)/2``, ``r - IndexedRoot(r**3 - r - 1, r, 0) >= 0``);
    ``None`` for another relation."""
    if not isinstance(c, Relational) or c.rel_op not in ('<', '<=', '>', '>=', '=='):
        return None
    coefficients = _coefficients(c.lhs - c.rhs, parameter)
    if coefficients is None or set(coefficients) - {0, 1} or 1 not in coefficients:
        return None
    slope, constant = coefficients[1], coefficients.get(0, Integer(0))
    if not isinstance(slope, Rational) or constant.free_symbols or constant.is_real is not True \
            or constant.is_rational is True:
        return None
    bound = -constant/slope
    if c.rel_op == '==':
        return finite_set(bound)
    return _half_line(c.rel_op if slope.is_positive is True else _FLIPPED[c.rel_op], bound)


def _condition_set(condition: Boolean, parameter: Symbol) -> Optional[Set]:
    """The set of the real values of the parameter at which a condition
    holds: for polynomial relations with rational coefficients their
    solution set, for a bound by a real number which is not rational its
    half-line (:func:`_bound_interval`: the ends of conditions solved
    before), for conjunctions and disjunctions of these the intersection
    and the union. ``None`` for another condition, or where the ends
    are not compared."""
    if isinstance(condition, BooleanTrue):
        return Reals
    if isinstance(condition, BooleanFalse):
        return EmptySet
    if _polynomial(condition, parameter):
        return _solved_condition(condition, parameter)
    found: Optional[Set]
    if isinstance(condition, (And, Or)):
        members: list[Set] = []
        for c in condition.args:
            member = _condition_set(_boolean(c), parameter)
            if member is None:
                return None
            members.append(member)
        found = intersection(*members) if isinstance(condition, And) else union(*members)
    else:
        found = _bound_interval(condition, parameter)
        if found is None:
            found = _solved_relation(condition, parameter)
    if found is None or found.has(Intersection) or found.has(ConditionSet):
        return None
    return found


@lru_cache(maxsize=2048)
def _solved_relation(condition: Boolean, parameter: Symbol) -> Optional[Set]:
    """The set of the real values of the parameter at which a relation
    which is not polynomial in it holds (``1 - exp(r) > 0``, ``Abs(r) <
    1``, of a statement on the unknown whose bound is a function of the
    parameter), for a relation between real expressions with no other
    symbol: by the real solver, where it gives intervals and points with
    real numbers for ends; ``None`` otherwise."""
    if not isinstance(condition, Relational) or condition.free_symbols != {parameter} \
            or parameter.is_real is not True or (condition.lhs - condition.rhs).is_real is not True:
        return None
    solved = attempt(lambda: _solve_transcendental(condition, parameter, _Context(None, None, 0, False)),
                     settings.timeout, native=True)
    if solved is None:
        return None
    for member in (solved.args if isinstance(solved, SetUnion) else (solved,)):
        if isinstance(member, (EmptySetClass, RealsClass)):
            continue
        if isinstance(member, Interval):
            ends = [member.start, member.end]
        elif isinstance(member, FiniteSet):
            ends = [as_expr(e) for e in member.args]
        else:
            return None
        # (the ends of the real solver are real numbers: tan(1), which the core does not know to be one)
        if any(end.free_symbols or end.is_extended_real is False for end in ends):
            return None
    return solved


def _tidy(condition: Boolean) -> Boolean:
    """A condition on one real parameter made of polynomial relations
    with rational coefficients as the relations of its solution set
    (``r >= 2`` for ``(r/2 - 1 >= 0) & (r/2 + 1 >= 0)``); the same on
    ``re(a)`` beside ``Eq(im(a), 0)``. Another condition as it is."""
    parts = [_boolean(c) for c in (condition.args if isinstance(condition, And) else (condition,))]
    real: list[Boolean] = []
    of_real: list[Symbol] = []
    for c in parts:
        if isinstance(c, Relational) and c.rel_op == '==' and c.rhs == 0 and isinstance(c.lhs, Im):
            symbol = c.lhs.args[0]
            if isinstance(symbol, Symbol):
                real.append(c)
                of_real.append(symbol)
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    if len(of_real) == 1:
        dummy = Dummy('t', real=True)
        forward[Re(of_real[0])] = dummy
        back[dummy] = Re(of_real[0])
    elif of_real:
        return condition
    rest = and_(*[c for c in parts if c not in real])
    if forward:
        rest = _boolean(rest.xreplace(forward))
    symbols = rest.free_symbols
    if len(symbols) != 1 or not _relations_only(rest):
        return condition
    parameter = next(iter(symbols))
    if parameter.is_real is not True:
        return condition
    # (with the bounds which are not rational numbers, the ends of conditions tidied before: (r > -3) &
    # (r > 3/2 - sqrt(17)/2) was left so)
    found = _condition_set(rest, parameter)
    if found is None:
        return condition
    solved = found
    if isinstance(solved, EmptySetClass):
        return false
    # (a union of intervals and points as the disjunction of their relations: Eq(a, 0) | (a >= 1) for
    # (a >= 0) & (-a**2 + a <= 0), which was left as it was)
    members: list[Boolean] = []
    pieces = [_set(member) for member in (solved.args if isinstance(solved, SetUnion) else (solved,))]
    index = 0
    while index < len(pieces):
        member = pieces[index]
        index += 1
        if isinstance(member, RealsClass):
            members.append(true)
        elif isinstance(member, Interval):
            # (intervals which meet at an end which neither holds are one interval without the point:
            # Ne(a, 0) for (a < 0) | (a > 0))
            start, left_open, end, right_open = member.start, member.left_open, member.end, member.right_open
            holes: list[Expr] = []
            while index < len(pieces) and right_open:
                following = pieces[index]
                if not isinstance(following, Interval) or following.start != end or not following.left_open:
                    break
                holes.append(end)
                end, right_open = following.end, following.right_open
                index += 1
            whole = interval(start, end, left_open, right_open)
            members.append(and_(true if isinstance(whole, RealsClass) else whole.as_relational(parameter),
                                *[ne(parameter, hole) for hole in holes]))
        elif isinstance(member, FiniteSet):
            members.append(member.as_relational(parameter))
        else:
            return condition
    # the parameter on the left: r >= 2 for 2 <= r
    tidied = _parameter_on_the_left(or_(*members))
    return and_(*real, _boolean(tidied.xreplace(back)))


def _within(solved: Set, region: Boolean, x: Symbol, ctx: _Context) -> Optional[list[tuple[Boolean, Set]]]:
    """The part of a solution set inside a region of the real line, as
    sets under conditions on the parameters: the elements of a finite
    set at which the region holds (:func:`_at_element`), another set
    met with the solved region. ``None`` when this is not written."""
    if isinstance(solved, EmptySetClass):
        return []
    if isinstance(solved, SetUnion):
        parts: list[tuple[Boolean, Set]] = []
        for member in solved.args:
            part = _within(_set(member), region, x, ctx)
            if part is None:
                return None
            parts.extend(part)
        return parts
    if isinstance(solved, ConditionSet):
        if solved.sym != x or x in solved.condition.free_symbols:
            return None
        inner = _within(solved.base_set, region, x, ctx)
        if inner is None:
            return None
        return [(and_(solved.condition, condition), members) for condition, members in inner]
    real = False
    if isinstance(solved, Intersection) and len(solved.args) == 2 and Reals in solved.args:
        other = _set([a for a in solved.args if a != Reals][0])
        if isinstance(other, FiniteSet):
            solved, real = other, True
    if isinstance(solved, FiniteSet):
        if solved.has(Piecewise):
            # (roots which are cases themselves: not written under one condition)
            return None
        return [(_at_element(region, x, as_expr(e), real), finite_set(as_expr(e))) for e in solved.args]
    if solved.has(ConditionSet):
        return None
    if isinstance(region, BooleanTrue):
        return [(true, solved)]
    regions = _region_cases(region, x, ctx)
    if regions is None:
        return None
    return [(and_(where, condition), members) for where, inside in regions
            for condition, members in interval_cases(intersection(solved, inside))]


def _winning_end(first: Expr, first_open: bool, second: Expr, second_open: bool,
                 lower: bool) -> list[tuple[Boolean, Expr, bool]]:
    """The lower (upper) end of the intersection of two intervals from
    their lower (upper) ends: the larger (smaller) one, an open one when
    they are equal; by cases on the parameters when the order of the
    ends is not known."""
    if first == second:
        return [(true, first, first_open or second_open)]
    # an infinite end beside another one (the ends with parameters are real numbers where their sets are
    # kept: sqrt(r + 1) < oo was asked as the sign of sqrt(r + 1) - oo, and was false)
    unbounded = NegativeInfinity() if lower else oo
    if second == unbounded:
        return [(true, first, first_open)]
    if first == unbounded:
        return [(true, second, second_open)]
    difference = as_expr(first - second) if lower else as_expr(second - first)
    if difference.is_extended_positive is True:
        return [(true, first, first_open)]
    if difference.is_extended_negative is True:
        return [(true, second, second_open)]
    # at equal ends the open one is the end
    at_equality = first_open or not second_open
    if lower:
        wins = _relation('>=' if at_equality else '>', first, second)
        loses = _relation('<' if at_equality else '<=', first, second)
    else:
        wins = _relation('<=' if at_equality else '<', first, second)
        loses = _relation('>' if at_equality else '>=', first, second)
    return [(_order_statement(wins), first, first_open), (_order_statement(loses), second, second_open)]


def _order_statement(relation: Boolean) -> Boolean:
    """The order of two ends of intervals as a condition on the
    parameters (:func:`_parameter_statement`). The sign of a difference
    of two roots of real parameters, ``(-b)**(1/3) - sqrt(2 - a)``, is
    written there on its real and imaginary parts, with
    ``atan2(0, -b)``, which is no number at ``b = 0``: the end ``0`` was
    lost there (``solve(x**3 + b <= 0, x, x**2 < 2 - a, domain=Reals)``
    was empty at ``a = 1``, ``b = 0``). The ends are real numbers where
    their sets are kept: such an order is the relation itself, beside
    the statements that the two ends are real numbers."""
    written = _parameter_statement(relation)
    if not isinstance(relation, Relational) or not _on_parts(written):
        return written
    from .solvers import sign_statement
    real = and_(sign_statement(relation.lhs, 'real'), sign_statement(relation.rhs, 'real'))
    return written if _on_parts(real) else and_(real, relation)


def _on_parts(condition: Boolean) -> bool:
    """Whether a condition is written on the real and imaginary parts of
    an expression."""
    return any(condition.has(part) for part in (Re, Im, Arg, Atan2))


def interval_cases(s: Set) -> list[tuple[Boolean, Set]]:
    """A set as sets under conditions on the parameters, with every
    intersection of intervals with symbolic ends written as one
    interval by cases on the order of the ends: ``Interval.open(a, oo)``
    under ``a >= 0`` and ``Interval(0, oo)`` under ``a < 0`` for
    ``Intersection(Interval(0, oo), Interval.open(a, oo))`` (an interval
    whose lower end is above its upper end at some values of the
    parameters is empty there). The members of a union separately;
    another set as it is, under ``true``.

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.sets.sets import Intersection, Interval
    >>> from sympy_extras.solvers.transcendental import interval_cases
    >>> a = Symbol('a', real=True)
    >>> interval_cases(Intersection(Interval(0, oo), Interval(a, oo, True, True)))
    [(a < 0, Interval(0, oo)), (a >= 0, Interval.open(a, oo))]
    """
    if isinstance(s, SetUnion):
        parts: list[tuple[Boolean, Set]] = []
        for member in s.args:
            parts.extend(interval_cases(_set(member)))
        return parts
    if not isinstance(s, Intersection) or not all(isinstance(member, Interval) for member in s.args):
        return [(true, s)]
    intervals = [member for member in s.args if isinstance(member, Interval)]
    cases: list[tuple[Boolean, Expr, bool, Expr, bool]] = [
        (true, intervals[0].start, intervals[0].left_open, intervals[0].end, intervals[0].right_open)]
    for other in intervals[1:]:
        met: list[tuple[Boolean, Expr, bool, Expr, bool]] = []
        for condition, start, left_open, end, right_open in cases:
            for below, low, low_open in _winning_end(start, left_open, other.start, other.left_open, True):
                for above, high, high_open in _winning_end(end, right_open, other.end, other.right_open, False):
                    both = and_(condition, below, above)
                    if both is not false:
                        met.append((both, low, low_open, high, high_open))
        cases = met
    found: list[tuple[Boolean, Set]] = []
    for condition, start, left_open, end, right_open in cases:
        try:
            members = interval(start, end, left_open, right_open)
        except ValueError:
            return [(true, s)]
        if isinstance(members, EmptySetClass):
            continue
        for alternative in alternatives(_tidy(condition)):
            if alternative is false:
                continue
            for nonempty in alternatives(_where_not_empty(alternative, members)):
                if nonempty is not false:
                    found.append((nonempty, members))
    return found


def _where_not_empty(condition: Boolean, members: Set) -> Boolean:
    """A condition on the parameters joined with the statement that the
    interval ``members`` is not empty, where the two together are a
    plain condition on the parameter (``r > 0`` for ``[1, sqrt(r + 1))``
    under ``r >= -1``; ``false`` for an interval which is empty wherever
    its condition holds, ``(1, -a)`` under ``a > 0``). The condition
    itself for another set, for an interval with an infinite end or
    without a condition, and where the two are not written so."""
    if not isinstance(members, Interval) or isinstance(condition, (BooleanTrue, BooleanFalse)):
        return condition
    start, end = members.start, members.end
    if start.is_infinite is True or end.is_infinite is True or not (start.free_symbols or end.free_symbols):
        return condition
    ordered = _relation('<=' if not (members.left_open or members.right_open) else '<', start, end)
    conjunction = and_(condition, _parameter_statement(ordered))
    nonempty = _tidy(conjunction)
    if nonempty is false:
        return false
    return condition if nonempty is conjunction else nonempty


def _parameter_value(condition: Boolean) -> Optional[tuple[Symbol, Expr]]:
    """The parameter and its value for a condition ``Eq(parameter,
    value)``."""
    if isinstance(condition, Relational) and condition.rel_op == '==' and isinstance(condition.lhs, Symbol) \
            and not condition.rhs.free_symbols:
        return condition.lhs, condition.rhs
    return None


def _by_cases(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of a formula with functions defined by cases
    on the sign of real expressions (``Abs``, ``sign``, ``Max``, ``Min``,
    ``Heaviside``, ``Piecewise``) and the unknown beside them, as
    ``Abs(x) + x = c``, ``Abs(x - 1) + Abs(x + 1) = c``, ``x*Abs(x) =
    c``: the formula is solved on each region of the real line where
    these functions are one expression (:func:`_leaves`), and a solution
    is kept under the condition on the parameters that it is in the
    region; where the formula is free of the unknown on a region, the
    region under the formula as a condition. ``None`` when a case is
    not solved. (These equations were left unsolved with a parameter.)"""
    if ctx.depth > 3:
        return None
    leaves = _leaves(formula, x)
    if leaves is None:
        return None
    found: list[tuple[Boolean, Set]] = []
    for region, there in leaves:
        if not there.has(x):
            regions = _region_cases(region, x, ctx)
            if regions is None:
                return None
            found.extend([(and_(_parameter_statement(there), where), members) for where, members in regions])
            continue
        solved = _solve_real(there, x, ctx.deeper())
        if solved is None:
            return None
        inside = _within(solved, region, x, ctx)
        if inside is None:
            return None
        found.extend(inside)
    return _assembled(found, x, ctx)


def _assembled(found: list[tuple[Boolean, Set]], x: Symbol, ctx: _Context) -> Set:
    """The union of sets under conditions on the parameters: the
    conditions tidied and decided, a set under ``Eq(parameter, value)``
    written at that value, each interval under the condition that it is
    not empty, the sets of one condition together."""
    kept: list[tuple[Boolean, Set]] = []

    def keep(condition: Boolean, members: Set) -> None:
        at_value = _parameter_value(condition)
        if at_value is not None:
            try:
                members = _set(members.subs(at_value[0], at_value[1]))
            except (TypeError, ValueError):
                pass
        if not isinstance(members, EmptySetClass):
            kept.append((condition, members))

    for whole, members in found:
        if isinstance(members, EmptySetClass):
            continue
        tidied = _tidy(whole)
        # (the intervals and the points of a condition which is a union of them one by one)
        for alternative in alternatives(tidied):
            condition = alternative
            truth = ctx.truth(condition)
            if truth is False:
                continue
            if truth is True:
                condition = true
            # (each interval under the condition that it is not empty, where this is a plain one: [0, 1/2
            # - sqrt(a + 1/4)) under (a > -1/4) & (a < 0), which was left under a > -1/4, empty for a >= 0)
            for part in (members.args if isinstance(members, SetUnion) else (members,)):
                where = _where_not_empty(condition, _set(part))
                for nonempty in alternatives(where):
                    if nonempty is not false:
                        keep(nonempty, _set(part))
    # a solution at one value of a parameter which another one gives there too: -sqrt(r) at r = 0
    # beside sqrt(r) for r >= 0
    results = [(condition, members) for index, (condition, members) in enumerate(kept)
               if not _repeated(condition, members, kept[:index] + kept[index + 1:])]
    conditions: list[Boolean] = []
    for condition, _ in results:
        if condition not in conditions:
            conditions.append(condition)
    return union(*[condition_set(x, condition, union(*[members for c, members in results if c == condition]))
                   for condition in conditions]) if conditions else EmptySet


def restricted_to(solved: Set, regions: list[Boolean], x: Symbol, solver: Optional[Solver] = None,
                  decide: Optional[Decider] = None) -> Optional[Set]:
    """The part of a set of real solutions inside regions of the real
    line which depend on the parameters (the statements ``x > a``, ``x
    <= 2*a`` on the unknown beside an inequality), as sets under
    conditions on the parameters: an element of a finite set under the
    condition that it is in each region, an interval met with each
    region by cases on the order of the ends. ``None`` when a region is
    not solved or a part is not written so. (An inequality under such a
    statement was left unsolved: ``solve(x**2 < 4, x, x < r,
    domain=Reals)`` was ``ConditionSet(x, (r > x) & (x**2 < 4),
    Reals)``.)

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.sets.sets import Interval
    >>> from sympy_extras.solvers.transcendental import restricted_to
    >>> x, r = Symbol('x'), Symbol('r', real=True)
    >>> restricted_to(Interval(-2, 2), [x < r], x)
    Union(ConditionSet(x, (r <= 2) & (r > -2), Interval.Ropen(-2, r)), ConditionSet(x, r > 2, Interval(-2, 2)))
    """
    from .solvers import sign_statement
    ctx = _Context(solver, decide, 0)
    # a bound which is a real number at some values of the parameters only (log(r), sqrt(r)): a real
    # symbol stands for it while the sets are met, and the conditions are written on the parameters
    # afterwards, with the condition that the bound is a real number (solve(x**2 < 4, x, x < log(r),
    # domain=Reals) was ConditionSet(x, x < log(r), Interval.open(-2, 2)))
    back: dict[Basic, Basic] = {}
    defined: list[Boolean] = []
    standing: list[Boolean] = []
    for region in regions:
        bound = _region_bound(region, x)
        if bound is not None and bound.is_real is not True and bound not in back.values():
            real = sign_statement(bound, 'real')
            if not (real.has(Re) or real.has(Im)):
                stand_in = Dummy('bound', real=True)
                back[stand_in] = bound
                defined.append(real)
        forward: dict[Basic, Basic] = {bound: stand_in for stand_in, bound in back.items()}
        standing.append(_xreplace(region, forward) if forward else region)
    pieces: list[tuple[Boolean, Set]] = [(true, solved)]
    for region in standing:
        inside: list[tuple[Boolean, Set]] = []
        for condition, members in pieces:
            within = _within(members, region, x, ctx)
            if within is None:
                return None
            inside.extend((and_(condition, where), part) for where, part in within)
        pieces = inside
    assembled = _assembled(pieces, x, ctx)
    if not back:
        return assembled
    written: list[tuple[Boolean, Set]] = []
    for member in (assembled.args if isinstance(assembled, SetUnion) else (assembled,)):
        part = _set(member)
        where: Boolean = true
        if isinstance(part, ConditionSet) and part.sym == x and x not in part.condition.free_symbols:
            where, part = part.condition, part.base_set
        if isinstance(part, EmptySetClass):
            continue
        try:
            where = and_(*defined, _parameter_statement(_xreplace(where, back)))
        except TypeError:
            return None
        written.append((where, _set(part.xreplace(back))))
    return _assembled(written, x, ctx)


def _region_bound(region: Boolean, x: Symbol) -> Optional[Expr]:
    """The bound ``b`` of a region ``x op b`` or ``b op x`` (an
    inequality with the unknown alone on one side and an expression free
    of it on the other); ``None`` for another region."""
    if not isinstance(region, Relational) or region.rel_op not in ('<', '<=', '>', '>='):
        return None
    if region.lhs == x and x not in region.rhs.free_symbols:
        return region.rhs
    if region.rhs == x and x not in region.lhs.free_symbols:
        return region.lhs
    return None


def _repeated(condition: Boolean, members: Set, others: list[tuple[Boolean, Set]]) -> bool:
    """Whether the finite members under ``Eq(parameter, value)`` are
    members of another set of the list at that value, which holds
    there under a condition which is not such an equation."""
    at_value = _parameter_value(condition)
    if at_value is None or not isinstance(members, FiniteSet):
        return False
    for other_condition, other_members in others:
        if _parameter_value(other_condition) is not None:
            continue
        try:
            holds = other_condition.subs(at_value[0], at_value[1])
            there = other_members.subs(at_value[0], at_value[1])
        except (TypeError, ValueError):
            continue
        if holds is true and isinstance(there, FiniteSet) and all(e in there.args for e in members.args):
            return True
    return False


def _inverse_function(formula: Boolean, x: Symbol, ctx: _Context) -> Optional[Set]:
    """The real solutions of an equation ``f(u(x)) = c`` with ``c`` free
    of ``x`` and ``f`` an inverse trigonometric or hyperbolic function,
    the absolute value, a real branch of Lambert's function, a sine, a
    cosine, a tangent or a cotangent, or a power with a real exponent:
    the values of ``u`` under the exact conditions on ``c``
    (:func:`_function_values`), then the ``x`` at which ``u`` takes
    them."""
    if not isinstance(formula, Relational) or formula.rel_op != '==' or ctx.depth > 3:
        return None
    g, c = _peeled(formula.lhs - formula.rhs, x)
    if c.has(x) or not g.has(x):
        return None
    stand = _StandIns(c, ctx)
    found = _function_values(g, c, x, ctx, stand)
    if found is None:
        return None
    u, conditioned = found
    solutions = _pulled_back(u, x, conditioned, ctx.deeper())
    return None if solutions is None else stand.restored(solutions)


# ---------------------------------------------------------------------------
# the complex solutions of exponential polynomials in disguise

#: the trigonometric and hyperbolic functions written with exponentials by
#: :func:`solve_complex_exponential`
_EXPONENTIAL_FAMILY = (Sin, Cos, Tan, Cot, Sec, Csc, Sinh, Cosh, Tanh, Coth, Sech, Csch)


def _in_exponentials(f: Expr, x: Symbol) -> Expr:
    """``f`` with its trigonometric and hyperbolic functions of ``x``
    written with exponentials (the functions alone, not their arguments)."""
    def applied(a: Basic) -> bool:
        return isinstance(a, _EXPONENTIAL_FAMILY) and a.has(x)

    def rewritten(a: Basic) -> Expr:
        t = Dummy('t')
        alone = as_expr(as_expr(a.func(t)).rewrite(Exp))
        return as_expr(alone._xreplace_evaluated({t: as_expr(a.args[0])}))

    return as_expr(f.replace(applied, rewritten))


def _product_form(f: Expr, x: Symbol) -> Optional[Expr]:
    """``f = c*exp(u) + p`` with one exponential ``exp(u)``, ``c`` free of
    ``x`` and ``p`` a polynomial of degree one in ``x``, as ``c + p*exp(-u)``
    (the same zeros: an exponential is never zero), Lambert's form
    ``(a*x + b)*exp(c*x + d) + e`` (``exp(x) = x + 2``); ``None`` for
    another ``f``."""
    exponentials = [a for a in f.atoms(Exp) if a.has(x)]
    if len(exponentials) != 1:
        return None
    e = as_expr(exponentials[0])
    T = Dummy('T')
    g = as_expr(f._xreplace_evaluated({e: T}))
    if g.has(x) is False:
        return None
    coefficients = _coefficients(g, T)
    if coefficients is None or set(coefficients) != {0, 1}:
        return None
    c, p = coefficients[1], coefficients[0]
    if c.has(x) or c.is_zero is not False:
        return None
    line = _coefficients(p, x)
    if line is None or set(line) - {0, 1} or 1 not in line:
        return None
    return as_expr(c + p*exp(-as_expr(e.args[0])))


def solve_complex_exponential(f: Expr, x: Symbol) -> Optional[Set]:
    """The complex solutions of ``f = 0`` for ``f`` rational in
    trigonometric and hyperbolic functions and exponentials of arguments
    linear in ``x`` (``sin(x) + cos(x) = 1``, ``cos(x) = cos(2*x)``,
    ``sin(x)**2 = -1``), or of the form ``c*exp(u) + a*x + b``
    (``exp(x) = x + 2``); ``None`` for another ``f`` or when it is not
    solved.

    The functions are written with exponentials, so that ``f`` is rational
    in ``t = exp(s*x)`` for the common measure ``s`` of the slopes of the
    exponents, and the native ``solveset`` over the complex numbers
    (:func:`~sympy_extras.solvers.solveset.solveset`) solves it: every root
    ``r`` of the rational equation in ``t`` gives the images ``(log(r) +
    2*pi*I*n)/s`` of the integers, and the poles of ``f`` (the zeros of
    the denominator in ``t``) are no solutions. An equation
    ``c*exp(u) = -(a*x + b)`` is multiplied by ``exp(-u)``, which has no
    zeros, into Lambert's form ``(a*x + b)*exp(-u) + c = 0``, whose
    solutions are the values of every branch of Lambert's function.
    ``solveset`` over the complex numbers does not rewrite the
    trigonometric functions of a sum (the hook which calls this function
    is in :func:`~sympy_extras.solvers.solveset.solveset`'s complex
    solver).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import sin, cos, exp
    >>> from sympy_extras.solvers.transcendental import solve_complex_exponential
    >>> x = Symbol('x')
    >>> solve_complex_exponential(sin(x) - cos(x), x)
    ImageSet(Lambda(_n, _n*pi + pi/4), Integers)
    >>> solve_complex_exponential(exp(x) - x - 2, x)
    ImageSet(Lambda(_n, -LambertW(-exp(-2), _n) - 2), Integers)
    """
    from .solveset import solveset
    from sympy_extras.sets.fancysets import Complexes
    if not f.has(x):
        return None
    g: Optional[Expr]
    if any(a.has(x) for a in f.atoms(*_EXPONENTIAL_FAMILY)):
        rewritten = _in_exponentials(f, x)
        # (exp(x) + sinh(x) = x + 2 is Lambert's form once rewritten)
        lambert = _product_form(rewritten, x)
        g = rewritten if lambert is None else lambert
    else:
        g = _product_form(f, x)
    if g is None:
        return None
    candidate = g
    found = attempt(lambda: solveset(eq(candidate, 0), x, Complexes), settings.timeout, native=True)
    if found is None or any(isinstance(c, ConditionSet) and x in c.condition.free_symbols
                            for c in found.atoms(ConditionSet)):
        return None
    return _merged_deep(found)


# ---------------------------------------------------------------------------
# families of solutions joined

#: a family ``step*k + offset`` of the integers ``k``: the symbol, the step and the offset
_Family = tuple[Symbol, Expr, Expr]


def _family(s: Set) -> Optional[_Family]:
    """``(k, p, q)`` for the images ``p*k + q`` of the integers with real
    numbers ``p != 0`` and ``q``."""
    if not isinstance(s, ImageSet) or len(s.variables) != 1 or s.base_sets != (Integers,) \
            or not isinstance(s.image, Expr):
        return None
    k = s.variables[0]
    line = _coefficients(s.image, k)
    if line is None or set(line) - {0, 1} or 1 not in line:
        return None
    p, q = line[1], line.get(0, Integer(0))
    if not (p.is_number and q.is_number and p.is_real is True and q.is_real is True and p.is_zero is False):
        return None
    if p.is_negative is True:
        p = -p
    return k, p, q


def _reduced_offset(q: Expr, p: Expr) -> Optional[Expr]:
    """``q`` modulo ``p > 0``, in ``[0, p)``."""
    n = floor(q/p)
    if not isinstance(n, Integer):
        return None
    return expand(q - n*p)


def merged_families(s: Set) -> Set:
    """The images ``p*k + q`` of the integers in a union joined into fewer
    families with a smaller step where their offsets make up the residues
    of one: ``2*pi*k`` and ``2*pi*k + pi`` are ``pi*k``, the four families
    ``2*pi*k + pi/4 + j*pi/2`` are ``pi*k/2 + pi/4`` (with a positive step
    and the offset reduced into ``[0, step)``). The points of a finite set
    without parameters which are in a family are left out of it; the
    other members are left as they are.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Tuple, pi
    >>> from sympy_extras.sets import Integers, image_set, union
    >>> from sympy_extras.solvers.transcendental import merged_families
    >>> k = Symbol('k', integer=True)
    >>> merged_families(union(image_set(Tuple(k), 2*k*pi, Integers), image_set(Tuple(k), 2*k*pi + pi, Integers)))
    ImageSet(Lambda(k, pi*k), Integers)
    """
    if not isinstance(s, SetUnion):
        return s
    groups: list[tuple[Expr, Symbol, list[Expr]]] = []
    others: list[Set] = []
    for a in s.args:
        member = _set(a)
        family = _family(member)
        if family is None:
            others.append(member)
            continue
        k, p, q = family
        reduced = _reduced_offset(q, p)
        if reduced is None:
            others.append(member)
            continue
        for step, _, offsets in groups:
            if step == p:
                if all(_differ(reduced, o) is True for o in offsets):
                    offsets.append(reduced)
                break
        else:
            groups.append((p, k, [reduced]))
    members: list[Set] = []
    for step, k, offsets in groups:
        left = list(offsets)
        families: list[tuple[Expr, Expr]] = []
        for n in range(len(left), 1, -1):
            sub = step/n
            i = 0
            while i < len(left):
                q0 = left[i]
                cosets: list[Expr] = []
                for j in range(1, n):
                    target = _reduced_offset(q0 + j*sub, step)
                    match = None if target is None else next((o for o in left if _differ(o, target) is False), None)
                    if match is None:
                        break
                    cosets.append(match)
                else:
                    for o in cosets:
                        left.remove(o)
                    left.remove(q0)
                    offset = _reduced_offset(q0, sub)
                    families.append((sub, q0 if offset is None else offset))
                    continue
                i += 1
        families.extend((step, q) for q in left)
        members.extend(image_set(Tuple(k), cancel(p_*k) + q_, Integers) for p_, q_ in families)
    if members:
        # (the points of a finite set which a family has: 0 of {0} and pi*k)
        joined = union(*members)
        kept: list[Set] = []
        for other in others:
            if isinstance(other, FiniteSet) and not other.free_symbols:
                outside = _without(other, joined)
                kept.append(other if outside is None else outside)
            else:
                kept.append(other)
        others = kept
    return union(*(members + others))
