"""
The Risch Algorithm for transcendental function integration, on the typed
core.

The core algorithms for the Risch algorithm are here.  The subproblem
algorithms are in the rde.py and prde.py files for the Risch
Differential Equation solver and the parametric problems solvers,
respectively.  All important information concerning the differential extension
for an integrand is stored in a DifferentialExtension object, which in the code
is usually called DE.  Throughout the code and Inside the DifferentialExtension
object, the conventions/attribute names are that the base domain is QQ and each
differential extension is x, t0, t1, ..., tn-1 = DE.t. DE.x is the variable of
integration (Dx == 1), DE.D is a list of the derivatives of
x, t1, t2, ..., tn-1 = t, DE.T is the list [x, t1, t2, ..., tn-1], DE.t is the
outer-most variable of the differential extension at the given level (the level
can be adjusted using DE.increment_level() and DE.decrement_level()),
k is the field C(x, t0, ..., tn-2), where C is the constant field.  The
numerator of a fraction is denoted by a and the denominator by
d.  If the fraction is named f, fa == numer(f) and fd == denom(f).
Fractions are returned as tuples (fa, fd).  DE.d and DE.t are used to
represent the topmost derivation and extension variable, respectively.
The docstring of a function signifies whether an argument is in k[t], in
which case it will just return a TowerPoly in t, or in k(t), in which case it
will return the fraction (fa, fd). Other variable names probably come
from the names used in Bronstein's book.

Ported from SymPy's ``sympy.integrals.risch`` (in the version of Aaron
Meurer's pull requests, see the notice below). The polynomials of the
tower are :class:`~sympy_extras.integrals.risch.tower.TowerPoly` (in one
generator over the field of the lower levels) and their coefficients
:class:`~sympy_extras.integrals.risch.tower.RationalFunction` (SymPy's
``ZZ(x, t0)``, ``QQ_I(x)`` and ``EX``); the expressions are those of the
typed core, and the face :mod:`sympy_extras.integrals.risch.risch_sympy`
converts SymPy's.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import exp, log
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> x = symbols('x')
>>> risch_integrate(exp(x)*exp(exp(x)), x)
exp(exp(x))
>>> risch_integrate(exp(-x**2), x)
Integral(exp(-x**2), x)

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/integrals/risch.py, sympy/integrals/integrals.py (Integral._eval_nseries) (SymPy 1.14 and Aaron Meurer's pull requests)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: the typed core and the polynomials of integrals.risch.tower
# (TowerPoly over RationalFunction) instead of SymPy's Poly and domains;
# NonElementaryIntegral as a node of the core; typed DifferentialExtension.
# ---------------------------------------------------------------------
# Ported from SymPy (sympy.integrals.risch) and from Aaron Meurer's pull
# requests to SymPy: sympy/sympy#30180 and #30221 ("Risch: Implement most
# remaining exp-log cases from Bronstein", branch risch-rde-cancellation
# @d7dafa43) and #30292 ("Hypertangent cases in the Risch algorithm", branch
# risch-hypertangent @66bc72d6, the version taken here), by Claude Fable 5.1
# for sympy-extras; rewritten on the typed core by Claude Opus 5.5. The
# algorithm is Bronstein's (Symbolic Integration I: Transcendental Functions,
# 2nd edition, Springer 2005) as implemented by Aaron Meurer. SymPy's licence
# (BSD 3-clause, copyright the SymPy Development Team) applies to this file:
# see LICENSE-SymPy in this directory.
from __future__ import annotations

from fractions import Fraction
from itertools import count
from math import lcm as integer_lcm
from types import TracebackType
from typing import Callable, Final, Iterable, Iterator, Literal, Optional, Sequence, TypeVar, Union

from sympy_extras.settings import settings
from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, NodePrinter
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Lambda, count_ops, expand, expand_trig
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Float, I, Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.relational import ne
from sympy_extras.core.sorting import default_sort_key, ordered
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Acoth, Atanh, Cosh, Coth, Sinh, Tanh, acoth, atanh
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.elementary.trigonometric import (Acos, Acot, Asin, Atan, Cos, Cot, Csc, Sec, Sin, Tan,
                                                             atan, cos, sin, tan)
from sympy_extras.polys.polyerrors import PolynomialError
from sympy_extras.polys.rings import PolyElement, PolyRing
from .hyperbolic import HYPERBOLIC, exp_to_hyperbolic, hyperbolic_exp_form
from .tower import TOWER, RationalFunction, TowerPoly, UnsupportedConstant

__all__ = ['DifferentialExtension', 'DecrementLevel', 'NonElementaryIntegral', 'NonElementaryIntegralException',
           'LaurentPolynomial', 'risch_integrate', 'integer_powers', 'gcdex_diophantine', 'frac_in', 'as_poly_1t',
           'derivation', 'derivation_element', 'get_case', 'splitfactor', 'splitfactor_sqf',
           'canonical_representation', 'hermite_reduce', 'polynomial_reduce', 'laurent_series',
           'recognize_derivative', 'recognize_log_derivative', 'residue_reduce', 'residue_reduce_to_basic',
           'residue_reduce_derivation', 'integrate_primitive_polynomial', 'integrate_primitive',
           'integrate_hyperexponential_polynomial', 'integrate_hyperexponential',
           'integrate_hypertangent_polynomial', 'integrate_hypertangent_reduced', 'integrate_hypertangent',
           'integrate_nonlinear_no_specials', 'unique_dummy', 'risch_integrate_partial']

#: the type of an extension of the tower, exts[i] describing T[i + 1]
Extension = Literal['exp', 'log', 'tan', 'atan']
#: the case of a derivation, as classified by get_case()
Case = Literal['base', 'primitive', 'exp', 'tan', 'other_linear', 'other_nonlinear']
#: an element of k(t): an expression, an element of the field, a polynomial or a fraction (fa, fd)
FractionLike = Union[Expr, RationalFunction, TowerPoly, tuple[TowerPoly, TowerPoly]]
#: the functions of the generators of the tower (for the back substitution)
TFunc = Callable[[Expr], Expr]
#: the back substitutions (old, new)
Substitutions = list[tuple[Expr, Expr]]

_T = TypeVar('_T')

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

_DUMMIES: Iterator[int] = count()


def unique_dummy(name: str) -> Dummy:
    """A dummy with a name of its own (``name_n``): the typed polynomials
    of :mod:`sympy_extras.polys` identify their symbols by name."""
    return Dummy('%s_%d' % (name, next(_DUMMIES)))


def _arg(e: Basic) -> Expr:
    """The (first) argument of the function application ``e``."""
    return as_expr(e.args[0])


def _expr(b: Basic) -> Expr:
    return as_expr(b)


def _xrep(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``xreplace`` with the rebuilt nodes evaluated (SymPy's)."""
    return as_expr(e._xreplace_evaluated(rule))


def _subs(e: Expr, pairs: Sequence[tuple[Expr, Expr]]) -> Expr:
    """``e.subs(pairs)`` (in sequence)."""
    if not pairs:
        return e
    return e.subs([(a, b) for a, b in pairs])


def _element(e: Expr) -> RationalFunction:
    return RationalFunction.from_expr(e)


def _is_rational_function(e: Expr, T: Sequence[Symbol]) -> bool:
    return e.is_rational_function(*T) is True


def _has(e: Expr, T: Sequence[Expr]) -> bool:
    return any(e.has(v) for v in T)


def _ratio(a: Expr, b: Expr) -> Optional[Fraction]:
    """``a/b`` when it is a rational number (SymPy's
    ``cancel(a/b).is_Rational``)."""
    try:
        q = _element(a) / _element(b)
    except (UnsupportedConstant, ZeroDivisionError):
        return None
    return q.as_fraction()


def _fraction_of(e: Expr) -> Fraction:
    if isinstance(e, Rational):
        return Fraction(e.p, e.q)
    raise TypeError('a rational number is expected, got %s' % (e,))


def _number(q: Fraction) -> Expr:
    if q.denominator == 1:
        return Integer(q.numerator)
    return Rational(q.numerator, q.denominator)


def integer_powers(exprs: Iterable[Expr]) -> list[tuple[Expr, list[tuple[Expr, Expr]]]]:
    """
    Rewrites a list of expressions as integer multiples of each other.

    Explanation
    ===========

    For example, if you have [x, x/2, x**2 + 1, 2*x/3], then you can rewrite
    this as [(x/6) * 6, (x/6) * 3, (x**2 + 1) * 1, (x/6) * 4]. This is useful
    in the Risch integration algorithm, where we must write exp(x) + exp(x/2)
    as (exp(x/2))**2 + exp(x/2), but not as exp(x) + sqrt(exp(x)) (this is
    because only the transcendental case is implemented and we therefore cannot
    integrate algebraic extensions). The integer multiples returned by this
    function for each term are the smallest possible (their content equals 1).

    Returns a list of tuples where the first element is the base term and the
    second element is a list of `(item, factor)` terms, where `factor` is the
    integer multiplicative factor that must multiply the base term to obtain
    the original item.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import integer_powers
    >>> x = symbols('x')
    >>> integer_powers([x, x/2, x**2 + 1, 2*x/3])
    [(x/6, [(x, 6), (x/2, 3), (2*x/3, 4)]), (x**2 + 1, [(x**2 + 1, 1)])]
    """
    terms: dict[Expr, list[tuple[Expr, Expr]]] = {}
    for term in exprs:
        for trm, trm_list in terms.items():
            a = _ratio(term, trm)
            if a is not None:
                trm_list.append((term, _number(a)))
                break
        else:
            terms[term] = [(term, _ONE)]

    newterms: dict[Expr, list[tuple[Expr, Expr]]] = {}
    for term, term_list in terms.items():
        common_denom = 1
        for _, i in term_list:
            if isinstance(i, Rational):
                common_denom = integer_lcm(common_denom, i.q)
        newterm = mul(term, Rational(1, common_denom))
        newmults = [(i, _number(_fraction_of(j) * common_denom)) for i, j in term_list]
        newterms[newterm] = newmults

    return sorted(newterms.items(), key=lambda item: item[0].sort_key())


# ---------------------------------------------------------------------
# the half-angle tangents back to sines and cosines

def _poly_in(e: Expr, gen: Expr) -> TowerPoly:
    return TowerPoly.from_expr(e, gen)


def _bivariate(e: Expr, s: Symbol, c: Symbol, R: PolyRing[RationalFunction]) -> PolyElement[RationalFunction]:
    """The polynomial ``e`` in ``s`` and ``c`` with coefficients in the
    field of the other generators."""
    terms: dict[tuple[int, ...], RationalFunction] = {}
    p = _poly_in(e, s)
    for i, cs in p.terms():
        q = TowerPoly.from_element_strict(cs, c)
        for j, cc in q.terms():
            terms[(i, j)] = cc
    return R.from_dict(terms)


def _bivariate_expr(f: PolyElement[RationalFunction], s: Symbol, c: Symbol) -> Expr:
    return add(*[mul(v.as_expr(), pow(s, Integer(m[0])), pow(c, Integer(m[1]))) for m, v in f.terms.items()])


def _half_angle_to_sincos(expr: Expr, tang: Expr, theta: Expr,
        x: Optional[Symbol] = None) -> Expr:
    """
    Rewrite the rational functions of ``tang`` == tan(theta/2) in ``expr``
    as rational functions of sin(theta) and cos(theta).

    Explanation
    ===========

    tan(theta/2) == sin(theta)/(1 + cos(theta)), so a rational function of
    the half-angle tangent is a rational function of s = sin(theta) and
    c = cos(theta), and the two agree as meromorphic functions: the
    rewriting is exact, also inside the arguments of other functions.
    Modulo s**2 + c**2 == 1, the numerator and the denominator are each
    reduced to be linear in s (or in c), and the denominator is optionally
    made free of s (or of c) by multiplying with its conjugate.  Of those
    four forms, the one with the fewest operations is used, unless the
    tangent form has fewer still.

    Each maximal rational subexpression is rewritten as a whole
    (rational terms of a sum, rational factors of a product), except
    for the argument of an arc-tangent that is a polynomial in ``tang``:
    atan(c*tan(theta/2) + d) is the conventional form, and the one
    whose spurious discontinuities are removed by Integral.doit().

    If ``x`` is given, ``expr`` is an antiderivative with respect to x,
    and its presentation may change by a locally constant function:
    additive constants are dropped from its rational part, and its
    logarithmic terms with polynomial arguments in ``tang`` and
    commensurable constant coefficients are combined into a single
    logarithm, constant factors being dropped from its argument, whenever
    that is shorter (e.g. log(tan(x/2)**2 + 1) - log(tan(x/2)**2 + 3)
    becomes -log(cos(x) + 2)).
    """
    T, s, c = unique_dummy('T'), unique_dummy('s'), unique_dummy('c')
    sincos: dict[Basic, Basic] = {s: sin(theta), c: cos(theta)}
    R: PolyRing[RationalFunction] = PolyRing(TOWER, ['s', 'c'])

    def ops(e: Expr) -> int:
        n = count_ops(e)
        return n.p if isinstance(n, Integer) else 0

    def dropconst(e: Expr) -> Expr:
        if x is None:
            return e
        return add(*[i for i in Add.make_args(e) if i.has(x)])

    def forms(e: Expr, top: bool = False) -> list[Expr]:
        # The candidate forms of the rational function e of T: the
        # sine/cosine forms, then the tangent form
        fe = _element(e)
        n0 = _poly_in(fe.numerator().as_expr(), T)
        d0 = _poly_in(fe.denominator().as_expr(), T)
        m = max(n0.degree(), d0.degree())
        # t == s/(1 + c), with the powers of 1 + c cleared
        n, d = [add(*[mul(coeff.as_expr(), pow(s, Integer(k)), pow(add(_ONE, c), Integer(m - k)))
            for k, coeff in p.terms()]) for p in (n0, d0)]
        cands: list[Expr] = []
        for lin, other in ((s, c), (c, s)):
            G = _poly_in(add(pow(lin, Integer(2)), pow(other, Integer(2)), Integer(-1)), lin)
            nl = _poly_in(n, lin).rem(G)
            dl = _poly_in(d, lin).rem(G)
            cands.append(mul(nl.as_expr(), pow(dl.as_expr(), Integer(-1))))
            if dl.degree(lin) == 1:
                d1, d0_ = dl.nth(1), dl.nth(0)
                conj = add(d0_.as_expr(), mul(Integer(-1), d1.as_expr(), lin))
                nl = _poly_in(mul(nl.as_expr(), conj), lin).rem(G)
                dl = _poly_in(mul(dl.as_expr(), conj), lin).rem(G)
                cands.append(mul(nl.as_expr(), pow(dl.as_expr(), Integer(-1))))
        out: list[Expr] = []
        for i in cands:
            fi = _element(i)
            ni, di = fi.numerator(), fi.denominator()
            if not di.has(s, c):
                i = expand(fi.as_expr())
            elif top:
                # Split off the polynomial part, so that the constant
                # term can be dropped
                Pn = _bivariate(ni.as_expr(), s, c, R)
                Pd = _bivariate(di.as_expr(), s, c, R)
                (q,), r = Pn.div([Pd])
                i = add(expand(_bivariate_expr(q, s, c)), mul(_bivariate_expr(r, s, c), pow(di.as_expr(), Integer(-1))))
            else:
                i = mul(ni.as_expr(), pow(di.as_expr(), Integer(-1)))
            i = _xrep(i, sincos)
            if top:
                i = dropconst(i)
            out.append(i)
        out.append(_xrep(e, {T: tang}))
        return out

    def pick(cands: Sequence[_T], key: Callable[[_T], int]) -> _T:
        # The first shortest sine/cosine form, unless the tangent form is
        # strictly shorter
        best = min(cands[:-1], key=key)
        if key(cands[-1]) < key(best):
            return cands[-1]
        return best

    def rational(e: Expr, top: bool = False) -> Expr:
        return pick(forms(e, top), ops)

    def logterm(coeff: Expr, p: Expr) -> Expr:
        # coeff*log(p) up to a constant: a constant factor and a constant
        # numerator are pulled out of p
        def strip(q: Expr) -> tuple[Expr, Expr]:
            n, d = [i.primitive()[1] for i in q.as_numer_denom()]
            if x is not None:
                from sympy_extras.core.exprtools import factor_terms
                n = factor_terms(n).as_independent(x, as_Add=False)[1]
                d = factor_terms(d).as_independent(x, as_Add=False)[1]
            if x is not None and not n.has(x):
                return (Integer(-1), d)
            return (_ONE, mul(n, pow(d, Integer(-1))))
        sgn, stripped = pick([strip(q) for q in forms(p)], lambda i: ops(i[1]))
        return mul(sgn, coeff, log(stripped))

    def rw(e: Expr) -> Expr:
        if not e.has(T):
            return e
        if _is_rational_function(e, [T]):
            return rational(e)
        if isinstance(e, (Add, Mul)):
            args = [as_expr(i) for i in e.args]
            rat: list[Expr] = []
            rest: list[Expr] = []
            for i in args:
                if i.has(T) and _is_rational_function(i, [T]):
                    rat.append(i)
                else:
                    rest.append(rw(i))
            if rat:
                rest.append(rational(add(*rat) if isinstance(e, Add) else mul(*rat)))
            return add(*rest) if isinstance(e, Add) else mul(*rest)
        if isinstance(e, Atan) and _arg(e).is_polynomial(T) is True:
            return _xrep(e, {T: tang})
        return _expr(e._evaluated(tuple(rw_arg(i) for i in e.args)))

    def rw_arg(b: Basic) -> Basic:
        # A RootSum carries its summand as a Lambda, not an Expr: rewrite
        # inside its body
        if isinstance(b, Lambda):
            return Lambda(b.variables, rw(b.expr))
        if isinstance(b, Expr):
            return rw(b)
        return b

    def top_level(e: Expr) -> Expr:
        rat: list[Expr] = []
        logs: list[tuple[Expr, Expr]] = []
        rest: list[Expr] = []
        for i in Add.make_args(e):
            coeff, l = i.as_independent(T)
            if not i.has(T):
                rest.append(i)
            elif _is_rational_function(i, [T]):
                rat.append(i)
            elif (isinstance(l, Log) and _arg(l).is_polynomial(T) is True and
                    x is not None and not coeff.has(x)):
                logs.append((coeff, _arg(l)))
            else:
                rest.append(rw(i))
        if rat:
            rest.append(rational(add(*rat), top=True))
        # Group the logarithms by commensurable coefficients
        groups: list[tuple[Expr, list[tuple[Expr, Expr]]]] = []
        for coeff, p in logs:
            for group in groups:
                ratio = _ratio(coeff, group[0])
                if ratio is not None:
                    group[1].append((_number(ratio), p))
                    break
            else:
                if coeff.could_extract_minus_sign():
                    groups.append((mul(Integer(-1), coeff), [(Integer(-1), p)]))
                else:
                    groups.append((coeff, [(_ONE, p)]))
        for r, items in groups:
            separate = add(*[logterm(mul(r, n), p) for n, p in items])
            l_ = 1
            for n, _ in items:
                if isinstance(n, Rational):
                    l_ = integer_lcm(l_, n.q)
            combined = logterm(mul(r, Rational(1, l_)), mul(*[pow(p, mul(n, Integer(l_))) for n, p in items]))
            if ops(combined) <= ops(separate):
                rest.append(combined)
            else:
                rest.append(separate)
        return add(*rest)

    expr = _xrep(expr, {tang: T})
    try:
        if x is None:
            return rw(expr)
        return top_level(expr)
    except (UnsupportedConstant, PolynomialError, ZeroDivisionError):
        return _xrep(expr, {T: tang})


# ---------------------------------------------------------------------
# the rewriting of the trigonometric functions through tangents

def _tan_form(e: Expr) -> Expr:
    """SymPy's ``rewrite(tan)`` of ``sin``, ``cos``, ``sec``, ``csc``
    (through the tangent of the half angle) and ``cot``."""
    u = _arg(e)
    if isinstance(e, Cot):
        return pow(tan(u), Integer(-1))
    h = tan(mul(Rational(1, 2), u))
    h2 = pow(h, Integer(2))
    if isinstance(e, Sin):
        return mul(Integer(2), h, pow(add(h2, _ONE), Integer(-1)))
    if isinstance(e, Cos):
        return mul(add(_ONE, mul(Integer(-1), h2)), pow(add(h2, _ONE), Integer(-1)))
    if isinstance(e, Sec):
        return mul(add(h2, _ONE), pow(add(_ONE, mul(Integer(-1), h2)), Integer(-1)))
    return mul(add(h2, _ONE), pow(mul(Integer(2), h), Integer(-1)))


def _numbered_dummies(prefix: str) -> Iterator[Symbol]:
    for i in count():
        yield Dummy('%s%d' % (prefix, i))


def _numbered_symbols(prefix: str) -> Iterator[Symbol]:
    for i in count():
        yield Symbol('%s%d' % (prefix, i))


class DifferentialExtension:
    """
    A container for all the information relating to a differential extension.

    Explanation
    ===========

    The attributes of this object are (see also the docstring of __init__):

    - f: The original (Expr) integrand.
    - x: The variable of integration.
    - T: List of variables in the extension.
    - D: List of derivations in the extension; corresponds to the elements of T.
    - fa: TowerPoly of the numerator of the integrand.
    - fd: TowerPoly of the denominator of the integrand.
    - Tfuncs: Lambda() representations of each element of T (except for x).
      For back-substitution after integration.
    - backsubs: A (possibly empty) list of further substitutions to be made on
      the final integral to make it look more like the integrand.
    - sincos_args: The set of arguments of the sines, cosines, secants and
      cosecants that were rewritten through the tangent of the half angle
      to build the tower; restore_sincos() rewrites rational functions of
      those tangents back through them.
    - hyperbolic_args: The set of the arguments of the hyperbolic functions
      (sinh, cosh, tanh, coth, sech, csch) that were rewritten through
      exponentials to build the tower; restore_hyperbolic() rewrites the
      exponentials of their multiples back through them.
    - exts: The type ('exp', 'log', 'tan' or 'atan') of each extension;
      exts[i] describes T[i + 1] (T[0] == x is not an extension).
    - extargs: The argument of the exp, log, tan or atan of each
      extension, indexed like exts (i.e. T[i + 1] == exts[i](extargs[i])).
    - cases: List of string representations of the cases of T.
    - t: The top level extension variable, as defined by the current level
      (see level below).
    - d: The top level extension derivation, as defined by the current
      derivation (see level below).
    - case: The string representation of the case of self.d.
    (Note that self.T and self.D will always contain the complete extension,
    regardless of the level.  Therefore, you should ALWAYS use DE.t and DE.d
    instead of DE.T[-1] and DE.D[-1].  If you want to have a list of the
    derivations or variables only up to the current level, use
    DE.D[:len(DE.D) + DE.level + 1] and DE.T[:len(DE.T) + DE.level + 1].  Note
    that, in particular, the derivation() function does this.)

    The following are also attributes, but will probably not be useful other
    than in internal use:
    - newf: Expr form of fa/fd.
    - level: The number (between -1 and -len(self.T)) such that
      self.T[self.level] == self.t and self.D[self.level] == self.d.
      Use the methods self.increment_level() and self.decrement_level() to change
      the current level.

    A tower given by hand (for testing) is built by :meth:`manual`.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> x = symbols('x')
    >>> DE = DifferentialExtension(log(x) + exp(x), x, handle_first='exp')
    >>> DE.T, DE.D, DE.exts, DE.cases
    ([x, t0, t1], [TowerPoly(1, x), TowerPoly(t0, t0), TowerPoly(1/x, t1)], ['exp', 'log'], ['base', 'exp', 'primitive'])
    >>> DE.fa, DE.fd
    (TowerPoly(t0 + t1, t1), TowerPoly(1, t1))
    """
    f: Expr
    origf: Expr
    x: Symbol
    T: list[Symbol]
    D: list[TowerPoly]
    fa: TowerPoly
    fd: TowerPoly
    Tfuncs: list[TFunc]
    backsubs: Substitutions
    sincos_args: set[Expr]
    hyperbolic_args: set[Expr]
    exts: list[Optional[Extension]]
    extargs: list[Optional[Expr]]
    cases: list[Case]
    case: Case
    t: Symbol
    d: TowerPoly
    newf: Expr
    level: int
    ts: Iterator[Symbol]
    dummy: bool
    power_branches: list[Symbol]
    _elements: dict[int, RationalFunction]

    def __init__(self, f: Expr, x: Symbol, handle_first: str = 'log', dummy: bool = False,
            rewrite_complex: Optional[bool] = None) -> None:
        """
        Tries to build a transcendental extension tower from ``f`` with respect to ``x``.

        Explanation
        ===========

        If it is successful, creates a DifferentialExtension object with, among
        others, the attributes fa, fd, D, T, Tfuncs, and backsubs such that
        fa and fd are TowerPolys in T[-1] with rational coefficients in T[:-1],
        fa/fd == f, and D[i] is a TowerPoly in T[i] with rational coefficients in
        T[:i] representing the derivative of T[i] for each i from 1 to len(T).
        Tfuncs is a list of Lambda objects for back replacing the functions
        after integrating.  Lambda() is only used (instead of lambda) to make
        them easier to test and debug. Note that Tfuncs corresponds to the
        elements of T, except for T[0] == x, but they should be back-substituted
        in reverse order.  backsubs is a (possibly empty) back-substitution list
        that should be applied on the completed integral to make it look more
        like the original integrand.

        If it is unsuccessful, it raises NotImplementedError.
        """
        if handle_first not in ('log', 'exp'):
            raise ValueError("handle_first must be 'log' or 'exp', not %s." %
                str(handle_first))

        # f will be the original function, self.f might change if we reset
        # (e.g., we pull out a constant from an exponential); origf always
        # stays the expression the user handed in
        self.f = f
        self.origf = f
        self.x = x
        # setting the default value 'dummy'
        self.dummy = dummy
        self._elements = {}
        # Not cleared by reset(): the restarts below work on the
        # rewritten integrand, where the original functions are gone
        self.sincos_args = set()
        self.hyperbolic_args = set()
        self.reset()
        exp_new_extension: Optional[bool] = True
        log_new_extension = True

        # case of 'automatic' choosing
        if rewrite_complex is None:
            rewrite_complex = self.f.has(I)

        if rewrite_complex:
            # rewrite the trigonometric components (the hyperbolic ones
            # first, so that their arguments are recorded)
            self._rewrite_hyperbolic()
            self.newf = _expr(self.newf.rewrite(Sin, Cos, Cot, Tan, Sec, Csc, Sinh, Cosh, Coth, Tanh, Exp))
            self.newf = _expr(self.newf.rewrite(Asin, Acos, Acot, Atan, Log))
            self.newf = _cancel_expr(self.newf)
        else:
            if any(i.has(x) for i in self.f.atoms(Asin, Acos)):
                raise NotImplementedError("Arc-sine and arc-cosine "
                    "extensions are algebraic (their derivatives have "
                    "square roots); the tower cannot be built from them.")
            # sinh, cosh, tanh, coth, sech and csch as rational functions
            # of exponentials, exactly; atanh and acoth are logarithmic
            # generators of their own (_atanh_part)
            self._rewrite_hyperbolic()
            self._rewrite_trig()

        exps: list[Expr] = []
        pows: list[Expr] = []
        numpows: list[Expr] = []
        sympows: list[Expr] = []
        logs: list[Expr] = []
        symlogs: list[Expr] = []
        tans: list[Expr] = []
        atans: list[Expr] = []
        atanhs: list[Expr] = []
        tan_new_extension, atan_new_extension = True, True
        # A pass without a new extension may still have rewritten the
        # integrand (exp(2*atanh(x)) becomes (1 + x)/(1 - x) in _exp_part,
        # after the logarithms of the pass were collected): such a pass
        # is followed by another one, a bounded number of times
        rewritten_passes = 0
        last = self.newf

        while True:
            if _is_rational_function(self.newf, self.T):
                break

            if not (exp_new_extension or log_new_extension or
                    tan_new_extension or atan_new_extension):
                if self.newf != last and rewritten_passes < 8:
                    rewritten_passes += 1
                else:
                    # We couldn't find a new extension on the last pass, so
                    # I guess we can't do it.
                    raise NotImplementedError("Couldn't find an elementary "
                        "transcendental extension for %s.  Try using a " % str(f) +
                        "manual extension with the extension flag.")
            else:
                rewritten_passes = 0
            last = self.newf

            exps, pows, numpows, sympows, log_new_extension = \
                    self._rewrite_exps_pows(exps, pows, numpows, sympows, log_new_extension)

            logs, symlogs = self._rewrite_logs(logs, symlogs)

            if handle_first == 'exp' or not log_new_extension:
                exp_new_extension = self._exp_part(exps)
                if exp_new_extension is None:
                    # Reset and restart.  reset() clears backsubs, so any
                    # rewrite recorded there -- a branch-constant Dummy
                    # from _log_part(), a user radical's notation -- must
                    # first be folded back into newf, or the Dummy leaks
                    # into the final result as a free symbol and the
                    # original notation is never re-encountered by the
                    # rebuild.
                    self.newf = _subs(self.newf, self.backsubs)
                    self.f = self.newf
                    self.reset()
                    # The fold restores acot from its branch constant
                    self._rewrite_trig()
                    exp_new_extension = True
                    continue
            else:
                # the exponentials were not looked at in this pass (the
                # logarithms come first and gave a new extension): they may
                # still give one, so the flag of an earlier pass must not end
                # the tower (with handle_first='log', exp(log(exp(x) + 1)**2)
                # raised NotImplementedError, sympy/sympy#32193 RD5; SymPy's
                # DifferentialExtension has the same stale flag)
                exp_new_extension = True

            if handle_first == 'log' or not exp_new_extension:
                log_new_extension = self._log_part(logs)
                atanhs = update_sets(atanhs, self._atoms(Atanh, Acoth),
                    lambda i: _is_rational_function(_arg(i), self.T) and _has(_arg(i), self.T))
                if self._atanh_part(atanhs):
                    log_new_extension = True

            tans = update_sets(tans, self._atoms(Tan),
                lambda i: _is_rational_function(_arg(i), self.T) and _has(_arg(i), self.T))
            tan_new_extension = self._tan_part(tans)
            atans = update_sets(atans, self._atoms(Atan),
                lambda i: _is_rational_function(_arg(i), self.T) and _has(_arg(i), self.T))
            atan_new_extension = self._atan_part(atans)

        # the hidden relations between the constants of a rational
        # function (the golden ratio next to sqrt(5)), or of those which
        # the last pass took out of its functions (constants.py)
        self._normalize_constants()
        self.fa, self.fd = frac_in(self.newf, self.t)
        self._auto_attrs()

    @classmethod
    def manual(cls, D: Sequence[TowerPoly], exts: Optional[Sequence[Optional[Extension]]] = None,
               extargs: Optional[Sequence[Optional[Expr]]] = None, Tfuncs: Optional[Sequence[TFunc]] = None,
               backsubs: Optional[Substitutions] = None, x: Optional[Symbol] = None,
               T: Optional[Sequence[Symbol]] = None, fa: Optional[TowerPoly] = None,
               fd: Optional[TowerPoly] = None) -> DifferentialExtension:
        """A tower given by its derivations (SymPy's ``extension={'D': ...}``):
        ``D[i]`` the derivative of the generator ``T[i]`` (by default the
        generator of ``D[i]``). This does not check that the tower is
        valid (transcendental) or even self-consistent; it is meant for
        testing and debugging.

        >>> from sympy_extras.core import symbols
        >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
        >>> from sympy_extras.integrals.risch.tower import TowerPoly
        >>> x, t = symbols('x t')
        >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t, t)])
        >>> DE.t, DE.d, DE.case, DE.cases
        (t, TowerPoly(t, t), 'exp', ['base', 'exp'])
        """
        DE = cls.__new__(cls)
        DE.D = list(D)
        DE.T = list(T) if T is not None else [_symbol(d.gen) for d in DE.D]
        DE.x = x if x is not None else DE.T[0]
        DE.exts = list(exts) if exts is not None else []
        DE.extargs = list(extargs) if extargs is not None else []
        DE.Tfuncs = list(Tfuncs) if Tfuncs is not None else []
        DE.backsubs = list(backsubs) if backsubs is not None else []
        DE.f = _ZERO
        DE.origf = _ZERO
        DE.newf = _ZERO
        DE.sincos_args = set()
        DE.hyperbolic_args = set()
        DE.dummy = False
        DE.ts = _numbered_symbols('t')
        DE.power_branches = []
        DE._elements = {}
        DE.fa = fa if fa is not None else TowerPoly.zero(DE.T[-1])
        DE.fd = fd if fd is not None else TowerPoly.one(DE.T[-1])
        DE._auto_attrs()
        return DE

    def _atoms(self, *types: type) -> set[Expr]:
        return {_expr(a) for a in self.newf.atoms(*types)}

    def _rewrite_trig(self) -> None:
        """
        Rewrite the real trigonometric functions of x in terms of tan and
        atan, which are the functions the tower is built from.

        Explanation
        ===========

        sin, cos, sec and csc become rational functions of the tangent of
        the half angle, cot becomes 1/tan, and acot(u) becomes atan(1/u)
        plus an opaque constant that is restored on backsubstitution (the
        difference is locally constant wherever both are defined).
        Functions of constants are left alone.  The arguments of the
        rewritten sines, cosines, secants and cosecants are recorded in
        sincos_args for restore_sincos().
        """
        # xreplace() does not descend into the replacements, so nested
        # functions (e.g. acot(sin(x))) take several passes.
        acots: dict[Expr, Expr] = {}
        while True:
            reps: dict[Basic, Basic] = {}
            for i in self._atoms(Sin, Cos, Sec, Csc, Cot):
                if i.has(self.x):
                    reps[i] = _tan_form(i)
                    if not isinstance(i, Cot):
                        self.sincos_args.add(_arg(i))
            for i in self._atoms(Acot):
                if i.has(self.x):
                    if i not in acots:
                        branch_const = unique_dummy('acot_branch')
                        new = atan(pow(_arg(i), Integer(-1)))
                        self.backsubs.append((branch_const, add(i, mul(Integer(-1), new))))
                        acots[i] = add(new, branch_const)
                    reps[i] = acots[i]
            if not reps:
                return
            self.newf = _xrep(self.newf, reps)

    def _rewrite_hyperbolic(self) -> None:
        """
        Rewrite the hyperbolic functions of x (sinh, cosh, tanh, coth,
        sech and csch) as rational functions of exponentials.

        Explanation
        ===========

        sinh(u) == (exp(u) - exp(-u))/2, cosh(u) == (exp(u) + exp(-u))/2,
        and so on (:func:`~.hyperbolic.hyperbolic_exp_form`): identities
        between meromorphic functions, true at every complex point, so the
        tower built from the rewritten integrand is the one of the
        integrand.  Functions of constants are left alone.  The arguments
        are recorded in hyperbolic_args for restore_hyperbolic().
        """
        # xreplace() does not descend into the replacements, so nested
        # functions (e.g. sinh(cosh(x))) take several passes.
        while True:
            reps: dict[Basic, Basic] = {}
            for i in self._atoms(*HYPERBOLIC):
                if i.has(self.x):
                    reps[i] = hyperbolic_exp_form(i)
                    self.hyperbolic_args.add(_arg(i))
            if not reps:
                return
            self.newf = _xrep(self.newf, reps)

    def _rewrite_exps_pows(self, exps: list[Expr], pows: list[Expr],
            numpows: list[Expr], sympows: list[Expr], log_new_extension: bool
            ) -> tuple[list[Expr], list[Expr], list[Expr], list[Expr], bool]:
        """
        Rewrite exps/pows for better processing.
        """
        from .prde import is_deriv_k

        # Pre-preparsing.
        #################
        # Get all exp arguments, so we can avoid ahead of time doing
        # something like t1 = exp(x), t2 = exp(x/2) == sqrt(t1).

        # Things like sqrt(exp(x)) do not automatically simplify to
        # exp(x/2), so they will be viewed as algebraic.  The easiest way
        # to handle this is to convert all instances of exp(a)**Rational
        # to exp(Rational*a) before doing anything else.  Note that the
        # _exp_part code can generate terms of this form, so we do need to
        # do this at each pass (or else modify it to not do that).

        ratpows_repl: list[tuple[Pow, Expr]] = []
        for i in self._atoms(Pow):
            if not isinstance(i, Pow):
                continue
            base = i.base
            if isinstance(base, Exp) and isinstance(i.exp, Rational):
                ratpows_repl.append((i, exp(mul(i.exp, _arg(base)))))
        # exp(u)**q == exp(q*u) is exact for integer q, but for
        # fractional q the left side is a principal root that differs
        # from exp(q*u) by a locally constant root of unity off the real
        # line.  Radicals of exponentials also arise internally (the
        # radical case of _exp_part substitutes t**(p/n) and restarts);
        # those denote a root the construction is free to choose, so
        # folding them to exp(q*u) is exact, and rewriting the answer
        # back into principal-root notation is what turned correctly
        # integrated results into non-antiderivatives at complex points.
        # A fractional power the user wrote, however, means the
        # principal root specifically: fold it as ratio*exp(q*u) with an
        # opaque locally constant ratio (a root of unity on each
        # component), restored exactly on backsubstitution -- which also
        # keeps integrands mixing exp(u)**q with exp(q*u) itself
        # pointwise correct.
        subs_map: dict[Basic, Basic] = {}
        for i, j in ratpows_repl:
            if isinstance(i.exp, Integer):
                self.backsubs.append((j, i))
                subs_map[i] = j
            elif self.origf.has(i):
                ratio = unique_dummy('exp_branch')
                self.backsubs.append((ratio, mul(i, pow(j, Integer(-1)))))
                subs_map[i] = mul(ratio, j)
            else:
                subs_map[i] = j
        self.newf = _xrep(self.newf, subs_map)

        # the hidden relations between the numerical constants (E next to
        # exp(1/2), log(4) next to log(2)) removed before the field is built
        self._normalize_constants()

        # To make the process deterministic, the args are sorted
        # so that functions with smaller op-counts are processed first.
        # Ties are broken with the default_sort_key.

        exps = update_sets(exps, self._atoms(Exp),
            lambda i: _is_rational_function(_arg(i), self.T) and _has(_arg(i), self.T))
        pows = update_sets(pows, {p for p in self._atoms(Pow) if isinstance(p, Pow)},
            lambda i: isinstance(i, Pow) and _is_rational_function(i.exp, self.T) and _has(i.exp, self.T))
        numpows = update_sets(numpows, set(pows),
            lambda i: isinstance(i, Pow) and not _has(i.base, self.T))
        sympows = update_sets(sympows, set(pows) - set(numpows),
            lambda i: isinstance(i, Pow) and _is_rational_function(i.base, self.T) and
            not isinstance(i.exp, Integer))

        # The easiest way to deal with non-base E powers is to convert them
        # into base E, integrate, and then convert back.
        for i in [_expr(b) for b in ordered(pows)]:
            if not isinstance(i, Pow):
                continue
            old = i
            new = exp(mul(i.exp, log(i.base)))
            newterm: Expr
            # If exp is ever changed to automatically reduce exp(x*log(2))
            # to 2**x, then this will break.  The solution is to not change
            # exp to do that :)
            if i in sympows:
                if isinstance(i.exp, Rational):
                    raise NotImplementedError("Algebraic extensions are "
                        "not supported (%s)." % str(i))
                # We can add a**b only if log(a) in the extension, because
                # a**b == exp(b*log(a)).
                basea, based = frac_in(i.base, self.t)
                A = is_deriv_k(basea, based, self)
                if A is None:
                    # Nonelementary monomial (so far)

                    # TODO: Would there ever be any benefit from just
                    # adding log(base) as a new monomial?
                    # ANSWER: Yes, otherwise we can't integrate x**x (or
                    # rather prove that it has no elementary integral)
                    # without first manually rewriting it as exp(x*log(x))
                    self.newf = _xrep(self.newf, {old: new})
                    self.backsubs += [(new, old)]
                    log_new_extension = self._log_part([log(i.base)])
                    exps = update_sets(exps, self._atoms(Exp), lambda e:
                        _is_rational_function(_arg(e), self.T) and _has(_arg(e), self.T))
                    continue
                ans, u, const = A
                newterm = exp(mul(i.exp, add(log(const), u)))
                # Under the current implementation, exp kills terms
                # only if they are of the form a*log(x), where a is a
                # Number.  This case should have already been killed by the
                # above tests.  Again, if this changes to kill more than
                # that, this will break, which maybe is a sign that you
                # shouldn't be changing that.  Actually, if anything, this
                # auto-simplification should be removed.  See
                # https://groups.google.com/group/sympy/browse_thread/thread/a61d48235f16867f

                self.newf = _xrep(self.newf, {i: newterm})

            elif i not in numpows:
                continue
            else:
                # i in numpows
                newterm = new
            # TODO: Just put it in self.Tfuncs
            self.backsubs.append((new, old))
            self.newf = _xrep(self.newf, {old: newterm})
            exps.append(newterm)

        # Powers b**c of a function b of the tower with a constant exponent
        # c which is not a rational number (x**pi, x**log(2), x**sqrt(2),
        # (x + 1)**y): b**c == exp(c*log(b)), the definition of the
        # principal power, a hyperexponential monomial over the tower with
        # log(b) in it (built by _exp_part on the next pass, which decides
        # whether c is rational by the structure theorem)
        # (log(b**c) is left to _rewrite_logs, which writes it c*log(b))
        constpows = [p for p in smaller_first(self._atoms(Pow)) if self._constant_exponent(p)]
        for i in constpows:
            if not isinstance(i, Pow):
                continue
            if not self._outside_logs(i).has(i):
                continue
            newterm, added = self._power_through_log(i)
            if added:
                log_new_extension = True
            protected: dict[Basic, Basic] = {lg: unique_dummy('log_of_power') for lg in self._atoms(Log)
                                             if _arg(lg) == i}
            self.newf = _xrep(_xrep(_xrep(self.newf, protected), {i: newterm}),
                              {d: lg for lg, d in protected.items()})
        # (the logarithms of numbers made by the powers of numbers: 4**x
        # next to log(2))
        if self._normalize_constants() or constpows:
            exps = update_sets(exps, self._atoms(Exp), lambda e:
                _is_rational_function(_arg(e), self.T) and _has(_arg(e), self.T))

        return exps, pows, numpows, sympows, log_new_extension

    def _normalize_constants(self) -> bool:
        """
        Rewrite the numerical constants of the integrand, of the arguments
        and of the derivations of the tower so that the generators of the
        field have no hidden algebraic relation
        (:func:`~.constants.constant_relations`): related logarithms of
        rational numbers as sums of ``log(p)`` and ``I*pi``, related
        exponentials of algebraic numbers as products of powers of
        :class:`~.constants.ExponentialAtom`, restored on
        backsubstitution.  Whether anything was rewritten.
        """
        from .constants import ExponentialAtom, constant_relations
        exprs = [self.newf] + [a for a in self.extargs if a is not None]
        rule = constant_relations(exprs, [c for d in self.D for c in d.rep], self.T)
        if not rule:
            return False
        basic_rule: dict[Basic, Basic] = {k: v for k, v in rule.items()}
        element_rule = {k: _element(v) for k, v in rule.items()}
        self.newf = _xrep(self.newf, basic_rule)
        self.extargs = [None if a is None else _xrep(a, basic_rule) for a in self.extargs]
        self.D = [d.new([c.xreplace(element_rule) for c in d.rep]) for d in self.D]
        self._elements = {}
        known = {a for a, _ in self.backsubs}
        for value in rule.values():
            for s in sorted(value.free_symbols, key=str):
                if isinstance(s, ExponentialAtom) and s not in known:
                    known.add(s)
                    self.backsubs.append((s, exp(s.exponent)))
        return True

    def _outside_logs(self, p: Expr) -> Expr:
        """The integrand with the logarithms ``log(p)`` replaced by
        dummies."""
        return _xrep(self.newf, {lg: unique_dummy('log_of_power') for lg in self._atoms(Log) if _arg(lg) == p})

    def _constant_exponent(self, p: Expr) -> bool:
        """Whether ``p`` is a power ``b**c`` of a rational function ``b`` of
        the tower with a constant exponent ``c`` which is not a rational
        number (a rational exponent makes an algebraic function, which the
        transcendental tower does not represent), and which the field
        represents (no floating point number)."""
        if not isinstance(p, Pow) or isinstance(p.exp, Rational):
            return False
        if _has(p.exp, self.T) or not _has(p.base, self.T) or not _is_rational_function(p.base, self.T):
            return False
        if p.exp.has(Float):
            return False
        try:
            _element(p.exp)
        except UnsupportedConstant:
            return False
        return True

    def _power_through_log(self, i: Pow) -> tuple[Expr, bool]:
        """
        ``i == b**c`` (``c`` free of the tower) as ``exp(c*log(b))`` over
        the tower, with ``log(b)`` written in it, and whether a new
        logarithmic monomial was added for it.

        When ``Db/b`` is not the derivative of an element of the tower (the
        structure theorem, :func:`~.prde.is_deriv_k`), ``log(b)`` is a new
        logarithmic monomial ``t`` and ``b**c == exp(c*t)`` exactly.
        Otherwise ``log(b) == u + log(const)`` up to a locally constant term
        (``log(x**2) == 2*log(x)`` only where ``-pi/2 < arg(x) <= pi/2``):
        ``b**c == r*exp(c*(u + log(const)))`` with the ratio ``r`` an opaque
        constant, restored on backsubstitution, unless ``u`` is a logarithm
        of the tower with coefficient one and ``const > 0`` (then
        ``log(b) == log(const) + u`` everywhere, as in :meth:`_log_part`).
        """
        from .prde import is_deriv_k
        added = False
        basea, based = frac_in(i.base, self.t)
        A = is_deriv_k(basea, based, self)
        if A is None:
            # log(b) is a new logarithmic monomial (the logarithm of x**x,
            # of x**pi)
            added = self._log_part([log(i.base)])
            basea, based = frac_in(i.base, self.t)
            A = is_deriv_k(basea, based, self)
            if A is None:
                raise NotImplementedError("The logarithm of %s was not found in the tower." % (i.base,))
        _, u, const = A
        c = i.exp
        term = exp(mul(c, add(log(const), u)))
        exact = (isinstance(u, Symbol) and u != self.x and u in self.T and const.is_positive is True and
                 self.exts[self.T.index(u) - 1] == 'log' and
                 isinstance(self.Tfuncs[self.T.index(u) - 1](self.x), Log))
        concrete = list(zip(reversed(self.T), reversed([f(self.x) for f in self.Tfuncs])))
        original = _subs(_subs(i, concrete), self.backsubs)
        if exact:
            # (the notation of the integrand restored in the answer)
            self.backsubs.append((exp(mul(c, log(_subs(i.base, concrete)))), original))
            return term, added
        ratio = unique_dummy('pow_branch')
        self.backsubs.append((ratio, mul(original, pow(_subs(_subs(term, concrete), self.backsubs), Integer(-1)))))
        return mul(ratio, term), added

    def _rewrite_logs(self, logs: list[Expr], symlogs: list[Expr]
            ) -> tuple[list[Expr], list[Expr]]:
        """
        Rewrite logs for better processing.
        """
        atoms = self._atoms(Log)
        logs = update_sets(logs, atoms,
            lambda i: _is_rational_function(_arg(i), self.T) and _has(_arg(i), self.T))

        def symbolic_log(i: Expr) -> bool:
            a = _arg(i)
            return (_has(i, self.T) and isinstance(a, Pow) and _is_rational_function(a.base, self.T) and
                    not isinstance(a.exp, Integer))
        symlogs = update_sets(symlogs, atoms, symbolic_log)

        # We can handle things like log(x**y) by converting it to y*log(x)
        # This will fix not only symbolic exponents of the argument, but any
        # non-Integer exponent, like log(sqrt(x)).  The exponent can also
        # depend on x, like log(x**x).
        for i in [_expr(b) for b in ordered(symlogs)]:
            # Unlike in the exponential case above, we do not ever
            # potentially add new monomials (above we had to add log(a)).
            # Therefore, there is no need to run any is_deriv functions
            # here.  Just convert log(a**b) to b*log(a) and let
            # log_new_extension() handle it from there.
            a = _arg(i)
            if not isinstance(a, Pow):
                continue
            lbase = log(a.base)
            logs.append(lbase)
            new = mul(a.exp, lbase)
            if _exact_log_of_power(a.exp):
                self.newf = _xrep(self.newf, {i: new})
                self.backsubs.append((new, i))
                continue
            # log(a**b) == b*log(a) + 2*pi*I*k with k an integer which is
            # locally constant (sympy/sympy#32193 RR4: the rewrite without
            # it was wrong for negative x in log(x)*log(x**(3/2))): an opaque
            # constant in its place, restored exactly on backsubstitution
            # (through the functions of x, as in _log_part), where the
            # products in which it occurs are expanded
            # (substitute_back) so that the answer is written in log(a**b)
            branch = unique_dummy('log_power_branch')
            concrete = list(zip(reversed(self.T), reversed([f(self.x) for f in self.Tfuncs])))
            difference = _subs(_subs(add(i, mul(Integer(-1), new)), concrete), self.backsubs)
            self.backsubs.append((branch, difference))
            self.power_branches.append(branch)
            self.newf = _xrep(self.newf, {i: add(new, branch)})

        # remove any duplicates
        logs = sorted(set(logs), key=default_sort_key)

        return logs, symlogs

    def _auto_attrs(self) -> None:
        """
        Set attributes that are generated automatically.
        """
        # Dt = 1 above the base field is a primitive t = x + c, not the
        # base case t = x (whose integrands go to ratint in x)
        self.cases = [case if i == 0 or case != 'base' else 'primitive'
                      for i, case in enumerate(get_case(d, t) for d, t in zip(self.D, self.T))]
        self.level = -1
        self.t = self.T[self.level]
        self.d = self.D[self.level]
        self.case = self.cases[self.level]
        self._elements = {}

    def _darg(self, arga: TowerPoly, argd: TowerPoly) -> RationalFunction:
        """The derivative of ``arga/argd`` as an element."""
        darga = (argd*derivation(arga, self) - arga*derivation(argd, self))
        dargd = argd**2
        return darga.as_element() / dargd.as_element()

    def _exp_part(self, exps: list[Expr]) -> Optional[bool]:
        """
        Try to build an exponential extension.

        Returns
        =======

        Returns True if there was a new extension, False if there was no new
        extension but it was able to rewrite the given exponentials in terms
        of the existing extension, and None if the entire extension building
        process should be restarted.  If the process fails because there is no
        way around an algebraic extension (e.g., exp(log(x)/2)), it will raise
        NotImplementedError.
        """
        from .prde import exp_radical_tangents, is_log_deriv_k_t_radical
        new_extension = False
        restart = False
        expargs = [_arg(i) for i in exps]
        ip = integer_powers(expargs)
        for arg, others in ip:
            # Minimize potential problems with algebraic substitution
            others.sort(key=lambda i: _number_key(i[1]))

            arga, argd = frac_in(arg, self.t)
            A = is_log_deriv_k_t_radical(arga, argd, self)

            if A is not None:
                ans, u, n, const = A
                # if n is 1 or -1, it's algebraic, but we can handle it
                if n == -1:
                    # This probably will never happen, because
                    # Rational.as_numer_denom() returns the negative term in
                    # the numerator.  But in case that changes, reduce it to
                    # n == 1.
                    n = 1
                    u = pow(u, Integer(-1))
                    const = mul(Integer(-1), const)
                    ans = [(i, mul(Integer(-1), j)) for i, j in ans]

                if n == 1:
                    # Example: exp(x + x**2) over QQ(x, exp(x), exp(x**2))
                    self.newf = _xrep(self.newf, {exp(arg): mul(exp(const), *[
                        pow(u_, power) for u_, power in ans])})
                    # (exparg is p*arg; SymPy writes exp(p*exparg), and the
                    # product without the power p)
                    self.newf = _xrep(self.newf, {exp(exparg):
                        mul(exp(mul(const, p)), *[pow(u_, mul(power, p)) for u_, power in ans])
                        for exparg, p in others})
                    # TODO: Add something to backsubs to put exp(const*p)
                    # back together.

                    continue

                else:
                    # Bad news: we have an algebraic radical.  But maybe we
                    # could still avoid it by choosing a different extension.
                    # For example, integer_powers() won't handle exp(x/2 + 1)
                    # over QQ(x, exp(x)), but if we pull out the exp(1), it
                    # will.  Or maybe we have exp(x + x**2/2), over
                    # QQ(x, exp(x), exp(x**2)), which is exp(x)*sqrt(exp(x**2)),
                    # but if we use QQ(x, exp(x), exp(x**2/2)), then they will
                    # all work.
                    #
                    # So here is what we do: If there is a non-zero const, pull
                    # it out and retry.  Also, if len(ans) > 1, then rewrite
                    # exp(arg) as the product of exponentials from ans, and
                    # retry that.  If const == 0 and len(ans) == 1, then we
                    # assume that it would have been handled by either
                    # integer_powers() or n == 1 above if it could be handled,
                    # so we give up at that point.  For example, you can never
                    # handle exp(log(x)/2) because it equals sqrt(x).

                    divide = exp_radical_tangents(arga, argd, self)
                    if divide:
                        # a radical through the tangents of the tower
                        # (sqrt(-1) in the field): exp(2*I*a/m) is a
                        # rational function of tan(a/m), and tan(a) one of
                        # tan(a/m) (the multiple-angle formula); restart
                        # with tan(a/m) in the place of tan(a)
                        self.newf = _subs(self.newf, list(zip(reversed(self.T),
                            reversed([f(self.x) for f in self.Tfuncs]))))
                        y = unique_dummy('y')
                        reps: dict[Basic, Basic] = {}
                        for index, m in divide:
                            a = self.extargs[index - 1]
                            if a is None:
                                raise NotImplementedError("a tangent without argument")
                            reps[tan(a)] = _xrep(expand_trig(tan(mul(Integer(m), y))),
                                                 {tan(y): tan(mul(a, Rational(1, m)))})
                        self.newf = _xrep(self.newf, reps)
                        restart = True
                        break
                    if const != _ZERO or len(ans) > 1:
                        rad = mul(*[pow(term, mul(power, Rational(1, n))) for term, power in ans])
                        self.newf = _xrep(self.newf, {exp(exparg):
                            mul(exp(mul(const, p)), pow(rad, p)) for exparg, p in others})
                        # (from the top of the tower down, one after the
                        # other: exp(t0*x) stands for exp(x*log(x)); SymPy
                        # substitutes them at once and leaves t0)
                        self.newf = _subs(self.newf, list(zip(reversed(self.T),
                            reversed([f(self.x) for f in self.Tfuncs]))))
                        restart = True
                        break
                    else:
                        # TODO: give algebraic dependence in error string
                        raise NotImplementedError("Cannot integrate over "
                            "algebraic extensions.")

            else:
                arga, argd = frac_in(arg, self.t)
                darg = self._darg(arga, argd)
                t_new = next(self.ts)
                # the derivation in the new generator: darg*t
                D = TowerPoly.from_element_strict(darg, t_new) * TowerPoly.monomial(t_new, 1)
                self._push(arg, 'exp', D, t_new, exp)
                self.newf = _xrep(self.newf,
                        {exp(exparg): pow(self.t, p) for exparg, p in others})
                new_extension = True

        if restart:
            return None
        return new_extension

    def _push(self, arg: Expr, ext: Extension, D: TowerPoly, t_new: Symbol, func: Callable[[Expr], Expr],
              body: Optional[Expr] = None) -> None:
        """Push the generator ``t_new == func(arg)`` with the derivation
        ``D`` (``body``, if given, is the function of x the generator
        stands for, instead of ``func(arg)``)."""
        self.t = t_new
        self.T.append(t_new)
        self.extargs.append(arg)
        self.exts.append(ext)
        self.D.append(D)
        self._elements = {}
        i: Symbol
        if self.dummy:
            i = unique_dummy("i")
        else:
            i = Symbol('i')
        self.Tfuncs += [Lambda(i, func(arg.subs(self.x, i)) if body is None else body.subs(self.x, i))]

    def _log_part(self, logs: list[Expr]) -> bool:
        """
        Try to build a logarithmic extension.

        Returns
        =======

        Returns True if there was a new extension and False if there was no new
        extension but it was able to rewrite the given logarithms in terms
        of the existing extension.  Unlike with exponential extensions, there
        is no way that a logarithm is not transcendental over and cannot be
        rewritten in terms of an already existing extension in a non-algebraic
        way, so this function does not ever return None or raise
        NotImplementedError.
        """
        from .prde import is_deriv_k
        new_extension = False
        logargs = [_arg(i) for i in logs]
        for arg in [_expr(b) for b in ordered(logargs)]:
            # The log case is easier, because whenever a logarithm is algebraic
            # over the base field, it is of the form a1*t1 + ... an*tn + c,
            # which is a polynomial, so we can just replace it with that.
            # In other words, we don't have to worry about radicals.
            arga, argd = frac_in(arg, self.t)
            A = is_deriv_k(arga, argd, self)
            if A is not None:
                ans, u, const = A
                # u + log(const) equals log(arg) only up to a locally
                # constant branch term: log(const) is the principal-branch
                # choice, valid where every argument involved is positive
                # (e.g. log(-x**2) == 2*log(x) + I*pi only holds for
                # x > 0).  The one case where it is exact everywhere is a
                # single tower logarithm with coefficient one and a
                # positive constant: log(c*w) == log(c) + log(w) for
                # c > 0 on the whole complex plane.
                # (a generator 2*atanh(u) of _atanh_part() is labelled
                # 'log' but is not the logarithm of its argument)
                if (isinstance(u, Symbol) and u != self.x and u in self.T
                        and const.is_positive is True and
                        self.exts[self.T.index(u) - 1] == 'log' and
                        isinstance(self.Tfuncs[self.T.index(u) - 1](self.x), Log)):
                    self.newf = _xrep(self.newf, {log(arg): add(log(const), u)})
                    continue
                # Otherwise the difference log(arg) - u is locally
                # constant wherever the functions are defined, so
                # integrating with an opaque constant in its place and
                # restoring the exact difference on backsubstitution keeps
                # the answer, now expressed through the original
                # logarithm, correct on every connected component.
                branch_const = unique_dummy('log_branch')
                # arg and u may involve tower symbols; express the
                # difference through the concrete functions (and through
                # any originals recorded in backsubs so far, so that
                # e.g. x**x reappears as x**x rather than exp(x*log(x))).
                concrete = list(zip(reversed(self.T),
                    reversed([f(self.x) for f in self.Tfuncs])))
                diff_expr = _subs(add(log(_subs(arg, concrete)),
                    mul(Integer(-1), _subs(u, concrete))), self.backsubs)
                self.backsubs.append((branch_const, diff_expr))
                self.newf = _xrep(self.newf, {log(arg): add(branch_const, u)})
                continue

            else:
                arga, argd = frac_in(arg, self.t)
                darg = self._darg(arga, argd)
                t_new = next(self.ts)
                D = TowerPoly.from_element_strict(darg / _element(arg), t_new)
                self._push(arg, 'log', D, t_new, log)
                self.newf = _xrep(self.newf, {log(arg): self.t})
                new_extension = True

        return new_extension

    def _tan_part(self, tans: list[Expr]) -> bool:
        """
        Try to build a hypertangent extension.

        Returns
        =======

        Returns True if there was a new extension and False if there was no
        new extension but it was able to rewrite the given tangents in terms
        of the existing extension.  If a tangent is algebraic of degree
        greater than one over the existing extension (e.g. tan(atan(x)/2)
        over QQ(x, atan(x))), it raises NotImplementedError.
        """
        from .prde import tangent_terms
        new_extension = False
        # tan(n*g + c) is a rational function of tan(g) for any integer n
        # and constant c (multiple-angle and addition formulas), so the
        # arguments are split into a constant part and a part depending on
        # the tower, and the latter are grouped as integer multiples of a
        # common base with integer_powers(), as for exponentials.  Note
        # that, unlike the exponential case, the rewriting through tan(g)
        # is an exact identity wherever the functions are defined, so no
        # branch constants are needed.
        split: dict[Expr, list[tuple[Expr, Expr]]] = {}
        for ti in tans:
            c, g = _arg(ti).as_independent(*self.T, as_Add=True)
            split.setdefault(g, []).append((ti, c))
        for g, others in integer_powers(list(split)):
            ga, gd = frac_in(g, self.t)
            A = tangent_terms(ga, gd, self)
            tang: Expr
            if A is None:
                darg = self._darg(ga, gd)
                t_new = next(self.ts)
                D = TowerPoly.from_element_strict(darg, t_new) * \
                    TowerPoly.from_list([1, 0, 1], t_new)
                self._push(g, 'tan', D, t_new, tan)
                tang = self.t
                new_extension = True
            else:
                # tan(g) == tan(Sum(ri*theta_i) + const), where each
                # tan(theta_i) is in the field (a tangent generator, the
                # argument of an arc-tangent generator, or, with sqrt(-1) in
                # the field, -I*(u - 1)/(u + 1) for an exponential u)
                terms, const = A
                n = 1
                for _, r in terms:
                    n = integer_lcm(n, r.denominator)
                if n != 1:
                    raise NotImplementedError("Cannot integrate over "
                        "algebraic extensions (tan(%s) is algebraic of "
                        "degree %s over the tower)." % (g, n))
                tang = self._tan_combination([(value, Integer(r.numerator)) for value, r in terms], const)
            for gi, p in others:
                for tanatom, c in split[gi]:
                    self.newf = _xrep(self.newf,
                        {tanatom: self._tan_combination([(tang, p)], c)})

        return new_extension

    @staticmethod
    def _tan_combination(tanterms: list[tuple[Expr, Expr]], c: Expr) -> Expr:
        """
        tan(Sum(ri*ai) + c) as a rational function of the tan(ai), which
        are given as the list of tuples (tan(ai), ri) with integer ri.
        """
        ys = [unique_dummy('y') for _ in tanterms]
        cd = unique_dummy('c')
        arg = add(*[mul(r, y) for (_, r), y in zip(tanterms, ys)])
        if c != _ZERO:
            arg = add(arg, cd)
        new = expand_trig(tan(arg))
        reps: dict[Basic, Basic] = {tan(y): i for (i, _), y in zip(tanterms, ys)}
        reps[tan(cd)] = tan(c)
        return _xrep(new, reps)

    def _atan_part(self, atans: list[Expr]) -> bool:
        """
        Try to build an arc-tangent extension.

        Returns
        =======

        Returns True if there was a new extension and False if there was no
        new extension but it was able to rewrite the given arc-tangents in
        terms of the existing extension.  Like logarithms, an arc-tangent
        that is not transcendental over the existing extension is in it up
        to an additive constant, so this function never raises
        NotImplementedError.
        """
        from .prde import is_deriv_k_atan
        new_extension = False
        for arg in [_expr(b) for b in ordered({_arg(i) for i in atans})]:
            arga, argd = frac_in(arg, self.t)
            A = is_deriv_k_atan(arga, argd, self)
            if A is not None:
                ans, u = A
                # atan(arg) - u is locally constant wherever the functions
                # are defined, but only piecewise constant as a function
                # (e.g. atan(2*x/(1 - x**2)) - 2*atan(x) jumps at x == 1),
                # so, as for logarithms in _log_part(), integrate with an
                # opaque constant in its place and restore the exact
                # difference on backsubstitution.
                branch_const = unique_dummy('atan_branch')
                concrete = list(zip(reversed(self.T),
                    reversed([f(self.x) for f in self.Tfuncs])))
                diff_expr = _subs(add(atan(_subs(arg, concrete)),
                    mul(Integer(-1), _subs(u, concrete))), self.backsubs)
                self.backsubs.append((branch_const, diff_expr))
                self.newf = _xrep(self.newf, {atan(arg): add(branch_const, u)})
                continue

            darg = self._darg(arga, argd)
            t_new = next(self.ts)
            D = TowerPoly.from_element_strict(darg / (_element(arg)**2 + 1), t_new)
            self._push(arg, 'atan', D, t_new, atan)
            self.newf = _xrep(self.newf, {atan(arg): self.t})
            new_extension = True

        return new_extension

    def _atanh_part(self, atanhs: list[Expr]) -> bool:
        """
        Try to build the logarithmic extensions of the hyperbolic
        arc-tangents and arc-cotangents.

        Explanation
        ===========

        atanh(u) and acoth(u) have the derivative Du/(1 - u**2), half the
        logarithmic derivative of a == (1 + u)/(1 - u) (for acoth,
        a == (u + 1)/(u - 1)): 2*atanh(u) is a primitive over the tower
        with D(2*atanh(u)) == Da/a, a logarithmic monomial for the
        structure theorems (Bronstein, Theorem 9.3.1).  The new generator
        t stands for 2*atanh(u) (its Tfunc), with the argument a and the
        type 'log', and atanh(u) is replaced by t/2.  What the structure
        theorems use of a logarithm holds: exp(t) == a exactly (at every
        point where both sides are defined, 2*atanh(u) and log(a) differ
        by a multiple of 2*pi*I).  The equality t == log(a) itself holds
        only off the cuts of atanh (for real u < -1 they differ by
        2*pi*I), so it is not used: _log_part() does not identify a
        user's log(a) with t.  If 2*atanh(u) is already in the tower up to
        a constant (is_deriv_k), atanh(u) is replaced by half its
        expression there plus an opaque constant, restored exactly on
        backsubstitution, as for logarithms in _log_part().

        Returns
        =======

        Returns True if there was a new extension and False otherwise;
        like _log_part(), this function never raises NotImplementedError.
        """
        from .prde import is_deriv_k
        new_extension = False
        half = Rational(1, 2)
        for h in [_expr(b) for b in ordered(atanhs)]:
            if not self.newf.has(h):
                continue
            u = _arg(h)
            func: Callable[[Expr], Expr] = atanh if isinstance(h, Atanh) else acoth
            if isinstance(h, Atanh):
                arg = _cancel_expr(mul(add(_ONE, u), pow(add(_ONE, mul(Integer(-1), u)), Integer(-1))))
            else:
                arg = _cancel_expr(mul(add(u, _ONE), pow(add(u, Integer(-1)), Integer(-1))))
            arga, argd = frac_in(arg, self.t)
            A = is_deriv_k(arga, argd, self)
            if A is not None:
                _, v, _ = A
                # h - v/2 is locally constant wherever the functions are
                # defined: integrate with an opaque constant in its place
                branch_const = unique_dummy('atanh_branch')
                concrete = list(zip(reversed(self.T),
                    reversed([f(self.x) for f in self.Tfuncs])))
                diff_expr = _subs(add(func(_subs(u, concrete)),
                    mul(-half, _subs(v, concrete))), self.backsubs)
                self.backsubs.append((branch_const, diff_expr))
                self.newf = _xrep(self.newf, {h: add(mul(half, v), branch_const)})
                continue
            darg = self._darg(arga, argd)
            t_new = next(self.ts)
            D = TowerPoly.from_element_strict(darg / _element(arg), t_new)
            # the generator is 2*atanh(u), not log(arg)
            self._push(arg, 'log', D, t_new, log, mul(Integer(2), func(u)))
            self.newf = _xrep(self.newf, {h: mul(half, self.t)})
            new_extension = True

        return new_extension

    @property
    def _important_attrs(self) -> tuple[TowerPoly, TowerPoly, list[TowerPoly], list[Symbol],
            list[TFunc], Substitutions, list[Optional[Extension]], list[Optional[Expr]]]:
        """
        Returns some of the more important attributes of self.

        Explanation
        ===========

        Used for testing and debugging purposes.

        The attributes are (fa, fd, D, T, Tfuncs, backsubs,
        exts, extargs).
        """
        return (self.fa, self.fd, self.D, self.T, self.Tfuncs,
            self.backsubs, self.exts, self.extargs)

    def __repr__(self) -> str:
        return self.__class__.__name__ + '(fa=%s, fd=%s, D=%s, T=%s, exts=%s, extargs=%s, level=%s)' % (
            self.fa, self.fd, self.D, self.T, self.exts, self.extargs, self.level)

    # fancy printing of DifferentialExtension object
    def __str__(self) -> str:
        return (self.__class__.__name__ + '({fa=%s, fd=%s, D=%s})' %
                (self.fa, self.fd, self.D))

    def reset(self) -> None:
        """
        Reset self to an initial state.  Used by __init__.
        """
        self.t = self.x
        self.T = [self.x]
        self.D = [TowerPoly.one(self.x)]
        self.level = -1
        self.exts = []
        self.extargs = []
        if self.dummy:
            self.ts = _numbered_dummies('t')
        else:
            # For testing
            self.ts = _numbered_symbols('t')
        # For various things that we change to make things work that we need to
        # change back when we are done.
        self.backsubs = []
        # the branch constants log(a**b) - b*log(a) among them (_rewrite_logs)
        self.power_branches = []
        self.Tfuncs = []
        self.newf = self.f
        self._elements = {}

    def restore_sincos(self, expr: Expr, drop_constants: bool = False) -> Expr:
        """
        Rewrite the half-angle tangents that _rewrite_trig() introduced
        back through the sines and cosines of the original angles.

        Explanation
        ===========

        For each hypertangent generator tan(g) of the tower that was not
        written by the user as tan(g) or cot(g), but whose double angle 2*g
        is (up to a constant shift) the argument of a sine, cosine, secant
        or cosecant that _rewrite_trig() rewrote, the rational functions
        of tan(g) in ``expr`` are rewritten as rational functions of
        sin(2*g) and cos(2*g) by _half_angle_to_sincos(), which is exact.
        If ``drop_constants`` is True, ``expr`` is an antiderivative and
        additive terms that do not depend on x are dropped from it.

        ``expr`` must already be back-substituted (functions of x, not
        the tower variables).  Generators are processed from the bottom of
        the tower up, so that the argument of a nested generator (e.g.
        tan(sin(x)/2) for sin(sin(x))) has the same form as in ``expr``
        when its turn comes.  A double angle that the rewriting does not
        reproduce syntactically is not recognized, and its generator is
        left as a tangent.
        """
        if not self.sincos_args:
            return expr
        s = list(zip(reversed(self.T), reversed([f(self.x) for f in self.Tfuncs])))
        usertans = {_expr(a) for a in self.origf.atoms(Tan)} | {tan(_arg(i))
            for i in self.origf.atoms(Cot)}
        done: list[tuple[Expr, Expr]] = []
        for i in self.indices('tan'):
            extarg = self.extargs[i - 1]
            if extarg is None:
                continue
            g = _subs(extarg, s)
            for tang, theta in done:
                g = _half_angle_to_sincos(g, tang, theta)
            tang = tan(g)
            theta = mul(Integer(2), g)
            if tang in usertans or not any(
                    not expand(add(u, mul(Integer(-1), theta))).has(self.x)
                    for u in self.sincos_args):
                continue
            expr = _half_angle_to_sincos(expr, tang, theta,
                self.x if drop_constants else None)
            done.append((tang, theta))
        if drop_constants:
            expr = add(*[i for i in Add.make_args(expr) if i.has(self.x)])
        return expr

    def restore_hyperbolic(self, expr: Expr, drop_constants: bool = False) -> Expr:
        """
        Rewrite the exponentials that _rewrite_hyperbolic() introduced back
        through the hyperbolic functions of the original arguments.

        Explanation
        ===========

        The exponentials of the rational multiples of an argument of the
        user's sinh, cosh, tanh, coth, sech or csch are written through
        cosh, sinh and tanh by :func:`~.hyperbolic.exp_to_hyperbolic`
        wherever that is shorter (an identity).  If ``drop_constants`` is
        True, ``expr`` is an antiderivative: its additive constants are
        dropped, and its logarithms with constant coefficients are
        centred (log(exp(2*x) + 1) - x becomes log(cosh(x))), which
        changes it by a locally constant function.  ``expr`` must already
        be back-substituted.
        """
        if not self.hyperbolic_args:
            return expr
        return exp_to_hyperbolic(expr, self.hyperbolic_args, self.x, drop_constants)

    def indices(self, extension: Extension) -> list[int]:
        """
        Parameters
        ==========

        extension : str
            Represents a valid extension type.

        Returns
        =======

        list: A list of indices into T (and D) of the extensions of
            type 'extension'.  Note that self.exts[i] describes the
            extension T[i + 1], since T[0] == x is not an extension.

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> from sympy_extras.functions import exp, log
        >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
        >>> x = symbols('x')
        >>> DE = DifferentialExtension(log(x) + exp(x), x, handle_first='exp')
        >>> DE.indices('log')
        [2]
        >>> DE.indices('exp')
        [1]

        """
        return [i for i, ext in enumerate(self.exts, 1) if ext == extension]

    def increment_level(self) -> None:
        """
        Increment the level of self.

        Explanation
        ===========

        This makes the working differential extension larger.  self.level is
        given relative to the end of the list (-1, -2, etc.), so we do not need
        do worry about it when building the extension.
        """
        if self.level >= -1:
            raise ValueError("The level of the differential extension cannot "
                "be incremented any further.")

        self.level += 1
        self.t = self.T[self.level]
        self.d = self.D[self.level]
        self.case = self.cases[self.level]

    def decrement_level(self) -> None:
        """
        Decrease the level of self.

        Explanation
        ===========

        This makes the working differential extension smaller.  self.level is
        given relative to the end of the list (-1, -2, etc.), so we do not need
        do worry about it when building the extension.
        """
        if self.level <= -len(self.T):
            raise ValueError("The level of the differential extension cannot "
                "be decremented any further.")

        self.level -= 1
        self.t = self.T[self.level]
        self.d = self.D[self.level]
        self.case = self.cases[self.level]

    def set_level(self, level: int) -> None:
        """Move to the level ``level`` (between -1 and ``-len(self.T)``)."""
        while self.level < level:
            self.increment_level()
        while self.level > level:
            self.decrement_level()

    def derivation_of(self, i: int) -> RationalFunction:
        """The derivative of ``T[i]`` as an element of the field."""
        found = self._elements.get(i)
        if found is None:
            found = self.D[i].as_element()
            self._elements[i] = found
        return found

    def backsubstitutions(self) -> Substitutions:
        """The pairs ``(T[i], Tfuncs[i - 1](x))`` from the top of the tower
        down."""
        return list(zip(reversed(self.T), reversed([f(self.x) for f in self.Tfuncs])))

    def substitute_back(self, e: Expr) -> Expr:
        """``e`` with the substitutions ``backsubs`` made in sequence; the
        terms with a branch constant ``log(a**b) - b*log(a)`` of
        :meth:`_rewrite_logs` have their products expanded, when that makes
        the expression shorter, so that the ``b*log(a)`` of its value
        cancels against the other terms and the answer is written in the
        logarithm of the integrand:

        >>> from sympy_extras.core import symbols, Rational
        >>> from sympy_extras.functions import log
        >>> from sympy_extras.integrals.risch.risch import risch_integrate
        >>> x = symbols('x')
        >>> risch_integrate(log(x**Rational(3, 2))**2, x)
        x*log(x**(3/2))**2 - 3*x*log(x**(3/2)) + 9*x/2
        """
        for old, new in self.backsubs:
            plain = _subs(e, [(old, new)])
            if old in self.power_branches and e.has(old):
                terms = [_expr(a) for a in e.args] if isinstance(e, Add) else [e]
                expanded = add(*[_expand_products(_subs(term, [(old, new)])) if term.has(old) else term
                                 for term in terms])
                e = expanded if _ops(expanded) <= _ops(plain) else plain
            else:
                e = plain
        return e


def _exact_log_of_power(b: Expr) -> bool:
    """Whether ``log(a**b) == b*log(a)`` for every ``a`` where both sides
    are defined: for a rational ``b`` with ``-1 < b <= 1`` (``a**b`` is
    ``exp(b*log(a))`` and ``b*arg(a)`` stays in ``(-pi, pi]``), not for
    ``log(x**(3/2))`` at ``x == -1``."""
    return isinstance(b, Rational) and -1 < Fraction(b.p, b.q) <= 1


def _expand_products(e: Expr) -> Expr:
    """``e`` with its products and positive integer powers of sums
    distributed, without entering the arguments of functions."""
    if isinstance(e, Add):
        return add(*[_expand_products(_expr(a)) for a in e.args])
    if isinstance(e, Mul):
        return expand(mul(*[_expand_products(_expr(a)) for a in e.args]), deep=False, power_base=False,
                      power_exp=False, log=False)
    if isinstance(e, Pow) and isinstance(e.exp, Integer) and e.exp.p > 1:
        return expand(pow(_expand_products(e.base), e.exp), deep=False, power_base=False, power_exp=False,
                      log=False)
    return e


def _symbol(e: Expr) -> Symbol:
    if not isinstance(e, Symbol):
        raise TypeError('a symbol is expected, got %s' % (e,))
    return e


def _number_key(e: Expr) -> Fraction:
    if isinstance(e, Rational):
        return Fraction(e.p, e.q)
    return Fraction(0)


def update_sets(seq: Iterable[Expr], atoms: set[Expr], func: Callable[[Expr], bool]) -> list[Expr]:
    """The elements of ``seq`` still among ``atoms`` and the new atoms which
    satisfy ``func``, the smaller first: in the order of the set the tower of
    ``1/cosh(x)`` was built on ``exp(x)`` or on ``exp(-x)`` from one run to
    another, and the antiderivative was ``2*atan(exp(x))`` or
    ``-2*atan(exp(-x))``."""
    s = atoms.intersection(seq)
    s.update(filter(func, atoms - s))
    return smaller_first(s)


def smaller_first(nodes: Iterable[Expr]) -> list[Expr]:
    """``nodes`` by the number of operations, then by
    ``default_sort_key``: an order which does not depend on that of a set."""
    return sorted(nodes, key=lambda e: (_ops(e), default_sort_key(e)))


def _ops(e: Expr) -> int:
    count = count_ops(e)
    return count.p if isinstance(count, Integer) else 0


def _cancel_expr(e: Expr) -> Expr:
    """SymPy's ``cancel`` of the integrand: the canonical fraction of its
    kernels, or the native ``cancel`` when the field does not represent it."""
    try:
        return _element(e).as_expr()
    except UnsupportedConstant:
        from sympy_extras.polys.polytools import cancel
        return cancel(e)


class DecrementLevel:
    """
    A context manager for decrementing the level of a DifferentialExtension.
    """
    __slots__ = ('DE',)

    def __init__(self, DE: DifferentialExtension) -> None:
        self.DE: Final[DifferentialExtension] = DE

    def __enter__(self) -> None:
        self.DE.decrement_level()

    def __exit__(self, exc_type: Optional[type[BaseException]],
            exc_value: Optional[BaseException],
            traceback: Optional[TracebackType]) -> None:
        self.DE.increment_level()


class NonElementaryIntegralException(Exception):
    """
    Exception used by subroutines within the Risch algorithm to indicate to one
    another that the function being integrated does not have an elementary
    integral in the given differential field.
    """


def gcdex_diophantine(a: TowerPoly, b: TowerPoly, c: TowerPoly) -> tuple[TowerPoly, TowerPoly]:
    """
    Extended Euclidean Algorithm, Diophantine version.

    Explanation
    ===========

    Given ``a``, ``b`` in K[x] and ``c`` in (a, b), the ideal generated by ``a`` and
    ``b``, return (s, t) such that s*a + t*b == c and either s == 0 or s.degree()
    < b.degree().

    This is the Diophantine version of ``ExtendedEuclidean`` from Section
    1.3 of Bronstein's book.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import gcdex_diophantine
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x = symbols('x')
    >>> P = lambda e: TowerPoly.from_expr(e, x)
    >>> gcdex_diophantine(P(x**3 + 6*x + 7), P(x**2 + 3*x + 2), P(x + 1))
    (TowerPoly(1/13, x), TowerPoly(3/13 - x/13, x))
    """
    s, g = a.half_gcdex(b)
    s = s * c.exquo(g)  # Inexact division means c is not in (a, b)
    if s and s.degree() >= b.degree():
        _, s = s.div(b)
    t = (c - s*a).exquo(b)
    return (s, t)


def frac_in(f: FractionLike, t: Expr, *, cancel: bool = False) -> tuple[TowerPoly, TowerPoly]:
    """
    Returns the tuple (fa, fd), where fa and fd are TowerPolys in t.

    Explanation
    ===========

    This is a common idiom in the Risch Algorithm functions, so we abstract
    it out here. ``f`` should be a basic expression, an element of the
    field, a TowerPoly, or a tuple (fa, fd), where fa and fd are TowerPolys,
    and f == fa/fd. The fraction is in lowest terms; with ``cancel`` the
    denominator is monic.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import frac_in
    >>> x, t = symbols('x t')
    >>> frac_in((x + 1)/x*t, x)
    (TowerPoly(t*x + t, x), TowerPoly(x, x))
    """
    g: RationalFunction
    if isinstance(f, tuple):
        fa, fd = f
        g = fa.as_element() / fd.as_element()
    elif isinstance(f, TowerPoly):
        g = f.as_element()
    elif isinstance(f, RationalFunction):
        g = f
    else:
        try:
            g = _element(f)
        except UnsupportedConstant:
            raise
        if any(v != t and v.has(t) for v in g.gens):
            raise ValueError("Could not turn %s into a fraction in %s." % (f, t))
    fa_poly = TowerPoly.from_element(g.numerator(), t)
    fd_poly = TowerPoly.from_element(g.denominator(), t)
    if fa_poly is None or fd_poly is None:
        raise ValueError("Could not turn %s into a fraction in %s." % (f, t))
    if cancel:
        fa_poly, fd_poly = fa_poly.cancel(fd_poly, include=True)
    return (fa_poly, fd_poly)


class LaurentPolynomial:
    """An element ``sum c_i t**i`` of ``k[t, 1/t]``: the coefficients by
    their exponent (SymPy's ``Poly`` in ``t`` and ``z = 1/t`` of
    :func:`as_poly_1t`)."""

    __slots__ = ('coefficients', 'gen')

    def __init__(self, coefficients: dict[int, RationalFunction], gen: Expr) -> None:
        self.coefficients: Final[dict[int, RationalFunction]] = {i: c for i, c in coefficients.items() if c}
        self.gen: Final[Expr] = gen

    def nth(self, i: int) -> RationalFunction:
        """The coefficient of ``t**i``."""
        return self.coefficients.get(i, RationalFunction.from_int(0))

    @property
    def is_zero(self) -> bool:
        return not self.coefficients

    def degree(self) -> int:
        """The highest exponent (``0`` for zero)."""
        return max(self.coefficients, default=0)

    def low_degree(self) -> int:
        """The lowest exponent (``0`` for zero)."""
        return min(self.coefficients, default=0)

    def as_element(self) -> RationalFunction:
        t = RationalFunction.generator(self.gen)
        total = RationalFunction.from_int(0)
        for i, c in self.coefficients.items():
            total = total + c * t**i
        return total

    def as_expr(self) -> Expr:
        return self.as_element().as_expr()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LaurentPolynomial):
            return NotImplemented
        return self.gen == other.gen and self.coefficients == other.coefficients

    def __hash__(self) -> int:
        return hash((self.gen, tuple(sorted(self.coefficients.items(), key=lambda i: i[0]))))

    def __repr__(self) -> str:
        return 'LaurentPolynomial(%s, %s)' % (self.as_expr(), self.gen)


def as_poly_1t(p: Union[Expr, RationalFunction, TowerPoly], t: Expr, z: Optional[Expr] = None) -> LaurentPolynomial:
    """
    The element ``p`` of K[t, 1/t] as a Laurent polynomial (SymPy's
    ``Poly`` in ``t`` and ``z == 1/t``); ``PolynomialError`` when ``p`` is
    not in K[t, 1/t].

    See issue 5131.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import as_poly_1t
    >>> x, t = symbols('x t')
    >>> as_poly_1t(2/t + 3/t**2 + x*t, t).coefficients
    {1: x, -1: 2, -2: 3}
    """
    pa, pd = frac_in(p, t, cancel=True)
    if not pd.is_monomial:
        raise PolynomialError("%s is not an element of K[%s, 1/%s]." % (p, t, t))
    k = pd.degree()
    lc = pd.LC().invert()
    coefficients: dict[int, RationalFunction] = {}
    for i, c in pa.terms():
        coefficients[i - k] = c * lc
    return LaurentPolynomial(coefficients, t)


def derivation_element(a: RationalFunction, DE: DifferentialExtension, coefficientD: bool = False) -> RationalFunction:
    """The derivation ``Da`` of an element of the field: ``sum D(v) da/dv``
    over the generators ``v`` of the tower up to the current level (below it
    with ``coefficientD``, Definition 3.2.2 of Bronstein's book).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension, derivation_element
    >>> from sympy_extras.integrals.risch.tower import TowerPoly, RationalFunction
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1/x, t)])
    >>> derivation_element(RationalFunction.from_expr(t**2/x), DE)
    (-t**2 + 2*t)/x**2
    """
    top = len(DE.T) + DE.level + 1
    if coefficientD:
        top -= 1
    result = RationalFunction.from_int(0)
    for i in range(top):
        v = DE.T[i]
        if not a.has(v):
            continue
        result = result + DE.derivation_of(i) * a.diff(v)
    return result


def derivation(p: TowerPoly, DE: DifferentialExtension, coefficientD: bool = False) -> TowerPoly:
    """
    Computes Dp.

    Explanation
    ===========

    Given the derivation D with D = d/dx and p is a polynomial in t over
    K(x), return Dp.

    If coefficientD is True, it computes the derivation kD
    (kappaD), which is defined as kD(sum(ai*Xi**i, (i, 0, n))) ==
    sum(Dai*Xi**i, (i, 1, n)) (Definition 3.2.2).  X in this case is
    T[-1], so coefficientD computes the derivative just with respect to T[:-1],
    with T[-1] treated as a constant.

    The result is a polynomial in the generator of ``p`` (which needs not be
    a generator of the tower: the coefficients are differentiated). For
    the derivation of an element of the field, see
    :func:`derivation_element` (SymPy's ``basic=True``).

    See Definition 3.2.2 in Section 3.2 of Bronstein's book.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension, derivation
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t, t)])
    >>> derivation(TowerPoly.from_expr(x*t**2 + 1, t), DE)
    TowerPoly(t**2*(2*x + 1), t)
    """
    if coefficientD and DE.level <= -len(DE.T):
        # 'base' case, the answer is 0.
        return TowerPoly.zero(p.gen)
    top = len(DE.T) + DE.level + 1
    if coefficientD:
        top -= 1
    gen = p.gen
    rep = [derivation_element(c, DE, coefficientD) if c else c for c in p.rep]
    result = TowerPoly(rep, gen)
    if gen in DE.T[:top] and p.degree() > 0:
        i = DE.T.index(_symbol(gen))
        D = DE.D[i]
        if D.gen != gen:
            D = D.as_poly_strict(gen)
        result = result + p.diff() * D
    return result


def get_case(d: TowerPoly, t: Expr) -> Case:
    """
    Returns the type of the derivation d.

    Returns one of {'exp', 'tan', 'base', 'primitive', 'other_linear',
    'other_nonlinear'}: 'base' for Dt = 1 (t = x), 'primitive' for Dt in
    k, 'exp' for Dt = a*t with a in k (hyperexponential), 'tan' for
    Dt = a*(t**2 + 1) (hypertangent), 'other_linear' for Dt = a*t + b with
    b != 0 and 'other_nonlinear' for Dt of degree > 1 in t otherwise
    (Bronstein, Sections 5.1 and 5.10).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import get_case
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> get_case(TowerPoly.from_expr(t*x, t), t), get_case(TowerPoly.from_expr(t**2 + 1, t), t)
    ('exp', 'tan')
    >>> get_case(TowerPoly.from_expr(t**2, t), t), get_case(TowerPoly.from_expr(t*(t**2 + 1), t), t)
    ('other_nonlinear', 'other_nonlinear')
    """
    if not d.has(t):
        if d.is_one:
            return 'base'
        return 'primitive'
    if d.gen != t:
        d = d.as_poly_strict(t)
    # divisibility alone is not enough: t**2 is a multiple of t and
    # t*(t**2 + 1) of t**2 + 1 (they were 'exp' and 'tan')
    n = d.degree(t)
    if n == 1 and d.rem(TowerPoly.monomial(t, 1)).is_zero:
        return 'exp'
    if n == 2 and d.rem(TowerPoly.from_list([1, 0, 1], t)).is_zero:
        return 'tan'
    if n > 1:
        return 'other_nonlinear'
    return 'other_linear'


def _in_t(p: TowerPoly, DE: DifferentialExtension) -> TowerPoly:
    return p if p.gen == DE.t else p.as_poly_strict(DE.t)


def splitfactor(p: TowerPoly, DE: DifferentialExtension, coefficientD: bool = False,
        z: Optional[Symbol] = None) -> tuple[TowerPoly, TowerPoly]:
    """
    Splitting factorization.

    Explanation
    ===========

    Given a derivation D on k[t] and ``p`` in k[t], return (p_n, p_s) in
    k[t] x k[t] such that p = p_n*p_s, p_s is special, and each square
    factor of p_n is normal.

    This is ``SplitFactor`` from Section 3.5 of Bronstein's book.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension, splitfactor
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(-t**2 - 3/(2*x)*t + 1/(2*x), t)])
    >>> splitfactor(TowerPoly.from_expr(4*x**4*t**5 + (-4*x**3 - 4*x**4)*t**4 + (-3*x**2 + 2*x**3)*t**3 + (2*x + 7*x**2 + 2*x**3)*t**2 + (1 - 4*x - 4*x**2)*t - 1 + 2*x, t), DE)[1]
    TowerPoly(t**2 + t/x + (1 - 2*x)/(4*x**2), t)
    """
    if p.gen not in DE.T and not p.is_ground:
        # a polynomial in the variable z of a resultant: split in z
        gen = p.gen
    else:
        p = _in_t(p, DE)
        gen = DE.t
    One = TowerPoly.one(gen)
    if p.is_zero:
        return (p, One)

    if p.degree() <= 0:
        # p is a unit
        return (p, One)

    Dp = derivation(p, DE, coefficientD=coefficientD)
    if not Dp.is_zero:
        h = p.gcd(Dp)
        g = p.gcd(p.diff())
        s = h.exquo(g)

        if s.degree() == 0:
            return (p, One)

        q_split = splitfactor(p.exquo(s), DE, coefficientD=coefficientD)

        return (q_split[0], q_split[1]*s)
    else:
        return (p, One)


def splitfactor_sqf(p: TowerPoly, DE: DifferentialExtension, coefficientD: bool = False,
        z: Optional[Symbol] = None) -> tuple[tuple[tuple[TowerPoly, int], ...], tuple[tuple[TowerPoly, int], ...]]:
    """
    Splitting Square-free Factorization.

    Explanation
    ===========

    Given a derivation D on k[t] and ``p`` in k[t], returns (N1, ..., Nm)
    and (S1, ..., Sm) in k[t]^m such that p =
    (N1*N2**2*...*Nm**m)*(S1*S2**2*...*Sm**m) is a splitting
    factorization of ``p`` and the Ni and Si are square-free and coprime.

    The polynomial is in its own generator (``t``, or the variable ``z``
    of the resultants of :func:`residue_reduce`); the derivation is applied
    to its coefficients (and to the generator when it is ``t``).

    This is ``SplitSquarefreeFactor`` from Section 3.5 of Bronstein's book.
    """
    special: list[tuple[TowerPoly, int]] = []
    normal: list[tuple[TowerPoly, int]] = []
    if p.is_zero:
        return (((p, 1),), ())
    p_sqf = p.sqf_list_include()

    for pi, i in p_sqf:
        Si = pi.gcd(derivation(pi, DE, coefficientD=coefficientD))
        Ni = pi.exquo(Si)
        if not Si.is_one:
            special.append((Si, i))
        if not Ni.is_one:
            normal.append((Ni, i))

    return (tuple(normal), tuple(special))


def canonical_representation(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension
        ) -> tuple[TowerPoly, tuple[TowerPoly, TowerPoly], tuple[TowerPoly, TowerPoly]]:
    """
    Canonical Representation.

    Explanation
    ===========

    Given a derivation D on k[t] and f = a/d in k(t), return (f_p, f_s,
    f_n) in k[t] x k(t) x k(t) such that f = f_p + f_s + f_n is the
    canonical representation of f (f_p is a polynomial, f_s is reduced
    (has a special denominator), and f_n is simple (has a normal
    denominator).

    This is ``CanonicalRepresentation`` from Section 3.5 of Bronstein's
    book.
    """
    # Make d monic
    l = d.LC().invert()
    a, d = a.mul_ground(l), d.mul_ground(l)

    q, r = a.div(d)
    dn, ds = splitfactor(d, DE)

    b, c = gcdex_diophantine(_in_t(dn, DE), _in_t(ds, DE), _in_t(r, DE))

    return (q, (b, ds), (c, dn))


def hermite_reduce(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension
        ) -> tuple[tuple[TowerPoly, TowerPoly], tuple[TowerPoly, TowerPoly], tuple[TowerPoly, TowerPoly]]:
    """
    Hermite Reduction - Mack's Linear Version.

    Given a derivation D on k(t) and f = a/d in k(t), returns g, h, r in
    k(t) such that f = Dg + h + r, h is simple, and r is reduced.

    This is ``HermiteReduce`` (Mack's linear version) from Section 5.3 of
    Bronstein's book.
    """
    a, d = _in_t(a, DE), _in_t(d, DE)
    # Make d monic
    l = d.LC().invert()
    a, d = a.mul_ground(l), d.mul_ground(l)

    fp, fs, fn = canonical_representation(a, d, DE)
    a, d = fn
    l = d.LC().invert()
    a, d = a.mul_ground(l), d.mul_ground(l)

    ga = TowerPoly.zero(DE.t)
    gd = TowerPoly.one(DE.t)

    dd = derivation(d, DE)
    dm = d.gcd(dd)
    ds, _ = d.div(dm)

    while dm.degree(DE.t) > 0:

        ddm = derivation(dm, DE)
        dm2 = dm.gcd(ddm)
        dms, _ = dm.div(dm2)
        ds_ddm = ds.mul(ddm)
        ds_ddm_dm, _ = ds_ddm.div(dm)

        b, c = gcdex_diophantine(-ds_ddm_dm, dms, a)

        db = derivation(b, DE)
        ds_dms, _ = ds.div(dms)
        a = c - db.mul(ds_dms)

        ga = ga*dm + b*gd
        gd = gd*dm
        ga, gd = ga.cancel(gd, include=True)
        dm = dm2

    q, r = a.div(ds)
    ga, gd = ga.cancel(gd, include=True)

    r, d = r.cancel(ds, include=True)
    rra = q*fs[1] + fp*fs[1] + fs[0]
    rrd = fs[1]
    rra, rrd = rra.cancel(rrd, include=True)

    return ((ga, gd), (r, d), (rra, rrd))


def polynomial_reduce(p: TowerPoly, DE: DifferentialExtension) -> tuple[TowerPoly, TowerPoly]:
    """
    Polynomial Reduction.

    Explanation
    ===========

    Given a derivation D on k(t) and p in k[t] where t is a nonlinear
    monomial over k, return q, r in k[t] such that p = Dq  + r, and
    deg(r) < deg_t(Dt).

    This is ``PolynomialReduce`` from Section 5.4 of Bronstein's book.
    """
    p = _in_t(p, DE)
    q = TowerPoly.zero(DE.t)
    while p.degree(DE.t) >= DE.d.degree(DE.t):
        m = p.degree(DE.t) - DE.d.degree(DE.t) + 1
        q0 = TowerPoly.monomial(DE.t, m, p.LC() / (DE.d.LC() * m))
        q += q0
        p = p - derivation(q0, DE)

    return (q, p)


def _unique_symbols(name: str, n: int) -> list[Symbol]:
    return [unique_dummy('%s%d' % (name, i)) for i in range(n)]


def laurent_series(a: TowerPoly, d: TowerPoly, F: TowerPoly, n: int, DE: DifferentialExtension
        ) -> tuple[TowerPoly, TowerPoly, list[TowerPoly]]:
    """
    Contribution of ``F`` to the full partial fraction decomposition of A/D.

    Explanation
    ===========

    Given a field K of characteristic 0 and ``A``,``D``,``F`` in K[x] with D monic,
    nonzero, coprime with A, and ``F`` the factor of multiplicity n in the square-
    free factorization of D, return the principal parts of the Laurent series of
    A/D at all the zeros of ``F``.

    Here ``K`` is the field ``k`` below the top of the tower and ``x`` is
    ``t == DE.t``: the Laurent series are the expansions in powers of
    ``t - alpha`` at the zeros ``alpha`` of ``F`` (algebraic over ``k``),
    an algebraic notion in which the elements of ``k`` are constants. The
    derivative of the algorithm is therefore the formal derivative
    ``d/dt`` of ``k[t]``, not the derivation ``D`` of the tower, and the
    zeros of special polynomials (``t`` for ``t == exp(x)``, ``t**2 + 1``
    for ``t == tan(x)``) are treated as the others.

    Returns
    =======

    (delta_a, delta_d, H) : tuple
        ``delta_a`` and ``delta_d`` are TowerPolys in ``DE.t`` such that
        ``delta_a/delta_d`` is the sum of the principal parts of the
        Laurent series of A/D at all the zeros of ``F`` (the part
        ``B/F**n`` of the partial fraction decomposition
        ``A/D == B/F**n + C/E`` over ``k``, ``D == E*F**n``).  ``H`` is the
        list of TowerPolys ``[H_1, ..., H_n]`` from Theorem 2.7.1: at each
        zero ``alpha`` of ``F``, ``H_j(alpha)`` is the coefficient of
        ``1/(t - alpha)**(n - j + 1)`` in the principal part of A/D at
        ``alpha``; in particular, ``H[-1]`` evaluated at ``alpha`` is the
        residue of A/D at ``alpha``.  If ``F`` has degree 0 (and so has
        no zeros), ``(TowerPoly(0, DE.t), TowerPoly(1, DE.t), [])`` is returned.

    ``ValueError`` is raised when ``F`` is not square-free, or ``F**n``
    does not divide ``D`` exactly (``F`` must be coprime with ``D/F**n``).

    This is ``LaurentSeries`` from Section 2.7 of Bronstein's book, over the
    field ``k`` with the derivative ``d/dt``.  The book's version returns
    only the sum of the principal parts (so the degree 0 case returns the
    expression 0); ``H`` is additionally returned here.

    Examples
    ========

    Example 2.7.1 of Bronstein's book: the principal parts of
    ``36/((t - 2)*(t**2 - 1)**2)`` at the zeros of ``t**2 - 1`` are
    ``-9/(t - 1)**2 - 3/(t + 1)**2 - 4/(t + 1)``.  The derivation of the
    tower does not matter: here ``t == exp(x)``, for which ``t**2 - 1``
    is a normal polynomial, and the principal part at the special zero
    ``0`` of ``t`` of ``1/(t**2*(t - 1))`` is ``-1/t**2 - 1/t``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension, laurent_series
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> P = lambda e: TowerPoly.from_expr(e, t)
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(t)])
    >>> delta_a, delta_d, H = laurent_series(P(36), P((t - 2)*(t**2 - 1)**2), P(t**2 - 1), 2, DE)
    >>> delta_a, delta_d
    (TowerPoly(-4*t**3 - 8*t**2 - 8*t - 16, t), TowerPoly(t**4 - 2*t**2 + 1, t))
    >>> [(h.eval(1), h.eval(-1)) for h in H]
    [(-9, -3), (0, -4)]
    >>> laurent_series(P(1), P(t**3 - t**2), P(t), 2, DE)
    (TowerPoly(-t - 1, t), TowerPoly(t**2, t), [TowerPoly(-1, t), TowerPoly(-1, t)])
    """
    # The algorithm of the book over K == k, x == t, ' == d/dt: every
    # derivative below is the formal one (TowerPoly.diff), which treats
    # the coefficients in k as constants.
    a, d, F = _in_t(a, DE), _in_t(d, DE), _in_t(F, DE)
    if F.degree() == 0:
        return (TowerPoly.zero(DE.t), TowerPoly.one(DE.t), [])
    One = TowerPoly.one(DE.t)
    dF = F.diff()
    if F.gcd(dF).degree() > 0:
        raise ValueError("laurent_series() needs a square-free F, got %s." % (F,))
    Fn = F**n
    E, remainder = d.div(Fn)
    if not remainder.is_zero or E.gcd(F).degree() > 0:
        raise ValueError("%s is not the factor of multiplicity %d of %s." % (F, n, d))
    Z: list[Symbol] = _unique_symbols('z', n)
    z = unique_dummy('z')
    Z.insert(0, z)
    zf = RationalFunction.generator(z)

    # the whole principal part B/F**n: B*E + C*F**n == A, deg(B) < deg(F**n)
    delta_a, _ = gcdex_diophantine(E, Fn, a)

    ha, hd = (a, E.mul_ground(zf**n))
    B, _ = gcdex_diophantine(E, F, One)
    C, _ = gcdex_diophantine(dF, F, One)

    # initialization
    F_store = F
    V: list[RationalFunction] = []
    DE_D_list: list[TowerPoly] = []
    H_list: list[TowerPoly] = []

    for j in range(0, n):
    # jth derivative of z would be substituted with dfnth/(j+1) where dfnth =(d^n)f/(dx)^n
        F_store = F_store.diff()
        v = F_store.as_element() / (j + 1)
        V.append(v)
        DE_D_list.append(TowerPoly.ground(RationalFunction.generator(Z[j + 1]), Z[j]))

    DE_new = DifferentialExtension.manual(DE_D_list)  # a differential indeterminate
    for j in range(0, n):
        zEha = (E**(j + 1)*ha).mul_ground(zf**(n + j))
        zEhd = hd
        Pa, Pd = zEha.cancel(zEhd, include=True)
        Q = Pa.quo(Pd)
        for i in range(0, j + 1):
            Q = Q.subs(Z[i], V[i])
        # ha/hd == h**(j)/j!; differentiate once more (in t and the
        # differential indeterminate z) and divide by j + 1, using the
        # quotient rule: (ha/hd)' == (hd*ha' - ha*hd')/hd**2.
        Dha = (hd*ha.diff() - ha*hd.diff()
             + hd*derivation(ha, DE_new) - ha*derivation(hd, DE_new))
        Dhd = (hd**2).mul_ground(RationalFunction.from_int(j + 1))
        ha, hd = Dha, Dhd

        H_list.append(Q*B**(1 + j)*C**(n + j))

    delta_a, delta_d = delta_a.cancel(Fn, include=True)
    return (delta_a, delta_d, H_list)


def recognize_derivative(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension,
        z: Optional[Symbol] = None) -> bool:
    """
    Whether ``f == a/d`` is a derivative in ``k(t)`` up to a polynomial:
    whether there is ``g`` in ``k(t)`` with ``f - Dg`` in ``k[t]``.

    Explanation
    ===========

    For ``t == x`` over the constants (the ``'base'`` case) every
    polynomial is a derivative, and this is the derivative-recognition
    criterion of Section 2.9 of Bronstein's book: ``f`` is the derivative
    of a rational function if and only if all its residues vanish.  Over a
    monomial extension the polynomial part of ``f`` is not examined
    (deciding whether it is a derivative is the integration of a
    polynomial, Sections 5.8-5.11): ``tan(x)`` gives True.  The answer is a
    decision in both directions:

    1. Hermite reduction (Section 5.3) gives ``f == Dg + h + r`` with ``h``
       simple and ``r`` reduced.  If the proper part of ``h`` is not 0,
       ``f`` has a simple pole at a normal prime ``p`` and the answer is
       False: if ``w`` has a pole at a normal ``p``, ``Dw`` has a pole of
       order at least 2 there (``nu_p(Dw) == nu_p(w) - 1``, Section 4.4),
       which neither ``h`` nor ``r`` can cancel, and otherwise ``Dw`` has
       no pole at ``p``.  This covers the normal primes with constant or
       nonconstant zeros and poles of any order (the residues of the book
       are those of ``h``, the residues of the Rothstein-Trager resultant).

    2. The special part of ``r`` (its denominator is special) is decided
       prime by prime, from the highest order of the pole down.  At a
       special ``p`` the derivative keeps the order of a pole, so ``w``
       must have the order of ``r`` and the leading coefficient of ``w``
       solves a differential equation over ``k`` whose homogeneous
       equation only has the solution 0 (``t`` is transcendental over
       ``k``): its solution is unique, and when there is none ``f`` is not
       a derivative.  For ``t == exp`` (``Dt == eta*t``, the prime ``t``)
       the equations are the Risch differential equations
       ``Db - m*eta*b == a_m``; for ``t == tan`` (``Dt == eta*(t**2 + 1)``)
       with ``sqrt(-1)`` not in ``k`` they are the coupled differential
       systems of ``IntegrateHypertangentReduced`` (Section 5.10), and with
       ``sqrt(-1)`` in ``k`` the Risch differential equations
       ``Db - 2*m*beta*eta*b == a_m`` at the two primes ``t - beta``,
       ``beta == +-sqrt(-1)``.

    For the other monomials the special primes are those of
    :func:`~.specials.special_primes_and_others` (all of the first kind),
    with the Risch differential equations ``Db - m*u(beta)*b == a_m``, ``u
    == Dp/p``, at each ``p == t - beta``, and in the residue field at a
    special polynomial of higher degree with constant coefficients
    (``t**3 - 2``).
    ``NotImplementedError`` is raised when the special polynomials of the
    monomial are not known, and when the Risch differential equation solver
    raises it.  ``z`` is not used (SymPy's
    signature, whose version took the residues from the Laurent series of
    the factors with constant zeros only).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension, recognize_derivative
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> P = lambda e: TowerPoly.from_expr(e, t)

    ``D(1/(t + x)) == -(1 + 1/x)/(t + x)**2`` for ``t == log(x)``, a pole of
    order 2 at a prime with a nonconstant zero:

    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(1/x)])
    >>> recognize_derivative(P(-1 - 1/x), P((t + x)**2), DE)
    True
    >>> recognize_derivative(P(1), P((t + x)**2), DE)
    False

    At the special prime ``t`` of ``t == exp(x)``: ``1/t == D(-1/t)``, but
    ``1/(x*t)`` is not the derivative of an element of ``Q(x, t)``
    (``Db - b == 1/x`` has no solution in ``Q(x)``):

    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(t)])
    >>> recognize_derivative(P(1), P(t), DE), recognize_derivative(P(1), P(x*t), DE)
    (True, False)
    """
    a, d = _in_t(a, DE), _in_t(d, DE)
    a, d = a.cancel(d, include=True)
    _, (ha, _), (ra, rd) = hermite_reduce(a, d, DE)
    if not ha.is_zero:
        # a simple pole at a normal prime: see 1. above
        return False
    _, sa = ra.div(rd)
    return _special_part_is_derivative(sa, rd, DE)


def _special_part_is_derivative(sa: TowerPoly, sd: TowerPoly, DE: DifferentialExtension) -> bool:
    """Whether there is ``w`` in ``k(t)`` with ``sa/sd - Dw`` in ``k[t]``,
    for a proper ``sa/sd`` with a special denominator ``sd`` (step 2 of
    :func:`recognize_derivative`)."""
    if sa.is_zero:
        return True
    betas: list[RationalFunction]
    if DE.case == 'exp':
        if not (sd.monic() - TowerPoly.monomial(DE.t, sd.degree())).is_zero:
            # Sirr == {t} for a hyperexponential monomial (Theorem 5.1.2 of
            # Bronstein's book): another special factor t - beta, beta != 0,
            # has D(beta)/beta == Dt/t and makes t/beta a new constant
            raise ValueError("%s is a special polynomial of the hyperexponential monomial %s other than t: "
                             "%s is not a monomial" % (sd, DE.t, DE.t))
        betas = [RationalFunction.from_int(0)]
    elif DE.case == 'tan':
        if not _sqrt_minus_one_in_field(DE, sa, sd):
            # sqrt(-1) not in k: the coupled systems of Section 5.10, whose
            # solutions are unique (see recognize_derivative)
            _, _, b = integrate_hypertangent_reduced(sa, sd, DE)
            return b
        # sqrt(-1) in k: the special primes are t - I and t + I
        betas = [RationalFunction.from_expr(I), RationalFunction.from_expr(-I)]
    else:
        # the other monomials: Sirr, all of the first kind
        # (NotImplementedError when it is not known); those of degree 2 or
        # more with constant coefficients in their residue field
        from .nonlinear import _reduce_at_other_special
        from .specials import special_primes_and_others
        primes, others = special_primes_and_others(DE, sa, sd)
        betas = [prime.alpha for prime in primes]
        for other in others:
            reduced_other = _reduce_at_other_special(sa, sd, other, DE)
            if reduced_other is None:
                return False
            sa, sd, _ = reduced_other
    ra, rd = sa, sd
    for beta in betas:
        reduced = _reduce_at_linear_special_prime(ra, rd, beta, DE)
        if reduced is None:
            return False
        ra, rd, _ = reduced
    if not ra.rem(rd).is_zero:
        raise ValueError("%s/%s has poles at primes other than the special ones of %s" % (sa, sd, DE.t))
    return True


def _sqrt_minus_one_in_field(DE: DifferentialExtension, *polys: TowerPoly) -> bool:
    """Whether ``I`` is in the field generated by the coefficients of the
    derivations of the tower (up to the current level) and of ``polys``:
    the field ``k`` of the algorithms (the constants of the tower are
    those of the expressions it was made of)."""
    top = len(DE.T) + DE.level + 1
    return any(D.has(I) for D in DE.D[:top]) or any(p.has(I) for p in polys)


def _reduce_at_linear_special_prime(ra: TowerPoly, rd: TowerPoly, beta: RationalFunction, DE: DifferentialExtension
        ) -> Optional[tuple[TowerPoly, TowerPoly, RationalFunction]]:
    """``(qa, qd, w)`` with ``ra/rd - Dw == qa/qd`` without a pole at the
    special prime ``p == t - beta`` (``beta`` in ``k`` with ``D(beta) ==
    Dt(beta)``, so that ``Dp == u*p``), ``w`` a sum of terms ``b/p**m``
    with ``b`` in ``k``, or None when there is no such ``w`` (steps 2 of
    :func:`recognize_derivative` and of :func:`integrate_hypertangent_reduced`
    with ``sqrt(-1)`` in ``k``, step 3 of
    :func:`~.nonlinear.integrate_other_monomial`).

    ``D(b/p**m) == (Db - m*u*b)/p**m``, so the coefficient of ``p**-m`` of
    ``Dw`` at the highest order ``m`` of its pole is ``Db - m*u(beta)*b``:
    the Risch differential equation ``Db - m*u(beta)*b == c`` over ``k``
    for the coefficient ``c`` of ``ra/rd`` is solved for each order from
    the highest down.  Its homogeneous equation has only the solution 0
    when ``t`` is a monomial over ``k`` and ``beta`` is ``0`` for ``t ==
    exp`` (``Db/b == m*eta == D(t**m)/t**m``) or ``+-sqrt(-1)`` for ``t ==
    tan`` (``Db/b == 2*m*beta*eta == D(w**m)/w**m`` with ``w == (t -
    beta)/(t + beta)``): a solution ``b != 0`` would make ``t**m/b``, resp.
    ``w**m/b``, a constant, and ``t`` algebraic over ``k``. For the other
    monomials it has only 0 when ``p`` is of the first kind (no nonzero
    multiple of ``u(beta)`` is a logarithmic derivative in ``k``), which
    :func:`~.specials.degree_one_special_primes` guarantees.  So the
    solution is unique, and a missing one is conclusive: no ``w`` in
    ``k(t)`` (nor in ``K(t)``, ``K`` an algebraic extension of ``k`` by
    constants: the components of a solution in ``K`` over a basis of ``K``
    over ``k`` solve the equation too) makes ``ra/rd - Dw`` free of the
    pole at ``p``."""
    from .rde import rischDE
    p = TowerPoly.from_list([RationalFunction.from_int(1), -beta], DE.t)
    # Dp/p (Dp == Dt - D(beta)): beta is a constant or any element of k
    # with D(beta) == Dt(beta) (a special point of a Riccati monomial)
    u, remainder = derivation(p, DE).div(p)
    if not remainder.is_zero:
        raise ValueError("%s is not a special polynomial of %s" % (p, DE.t))
    u_beta = u.eval(beta)
    ra, rd = ra.cancel(rd, include=True)
    w = RationalFunction.from_int(0)
    while True:
        m = 0
        rest = rd
        while rest.degree() > 0:
            q, r = rest.div(p)
            if not r.is_zero:
                break
            rest, m = q, m + 1
        if m == 0:
            return (ra, rd, w)
        # the coefficient of p**-m in the expansion of ra/rd at beta (ra and p
        # are coprime)
        c = ra.eval(beta) / rest.eval(beta)
        with DecrementLevel(DE):
            fa, fd = frac_in(u_beta*(-m), DE.t, cancel=True)
            ga, gd = frac_in(c, DE.t, cancel=True)
            try:
                ba, bd = rischDE(fa, fd, ga, gd, DE)
            except NonElementaryIntegralException:
                return None
        # ra/rd -= D(b/p**m)
        ba = TowerPoly.ground(_quotient(ba, bd), DE.t)
        bd = p**m
        w = w + _quotient(ba, bd)
        dba = bd*derivation(ba, DE) - ba*derivation(bd, DE)
        dbd = bd**2
        ra, rd = (ra*dbd - dba*rd).cancel(rd*dbd, include=True)


def _hypertangent_reduced_split(pa: TowerPoly, pd: TowerPoly, DE: DifferentialExtension
        ) -> tuple[TowerPoly, TowerPoly, bool]:
    """:func:`integrate_hypertangent_reduced` when ``sqrt(-1)`` is in ``k``:
    ``t**2 + 1 == (t - I)*(t + I)`` splits into two special primes, and the
    principal part at each is removed by the Risch differential equations
    of :func:`_reduce_at_linear_special_prime` (the coupled systems of the
    book need ``sqrt(-1)`` not in ``k``).  When one of them has no
    solution, ``p - Dq`` has no elementary integral over ``k(t)``: by
    Liouville's theorem an elementary integral would write it ``Dv + sum
    c_j Du_j/u_j`` over ``K(t)``, ``K`` an algebraic extension of ``k`` by
    constants, where the logarithmic derivatives have no pole at a special
    prime, so ``v`` would remove the principal part there."""
    ra, rd = pa, pd
    q = RationalFunction.from_int(0)
    for beta in (RationalFunction.from_expr(I), RationalFunction.from_expr(-I)):
        reduced = _reduce_at_linear_special_prime(ra, rd, beta, DE)
        if reduced is None:
            qa, qd = frac_in(q, DE.t, cancel=True)
            return (qa, qd, False)
        ra, rd, w = reduced
        q = q + w
    if rd.degree() > 0:
        raise ValueError("%s/%s is not reduced (the denominator must divide a power of t**2 + 1)." % (pa, pd))
    qa, qd = frac_in(q, DE.t, cancel=True)
    return (qa, qd, True)


def recognize_log_derivative(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension,
        z: Optional[Symbol] = None) -> bool:
    """
    Whether f == a/d is Dv/v for some v in k(t)*: False is conclusive,
    True is in the cases listed below.

    Explanation
    ===========

    If f == Dv/v for v in k(t)*, then the proper part of f is simple
    (its denominator is normal) and all the roots of its
    Rothstein-Trager resultant are integers (Section 5.12 of
    Bronstein's book, the "Recognizing Logarithmic Derivatives"
    subsection; neither edition gives it as named pseudocode).  Then
    ``v == w*prod S_e**e*s`` with ``w`` in ``k*``, ``S_e == gcd(d, a -
    e*Dd)`` the factor of ``d`` where the residue is ``e``, and ``s`` a
    product of powers of special polynomials, so ``g == f - sum
    e*DS_e/S_e`` is a polynomial which must be ``Dw/w + Ds/s``:

    - ``t == x`` over the constants: ``g == 0``;
    - ``t`` primitive (no special polynomial): ``g`` in ``k`` and the
      logarithmic derivative of an element of ``k*`` (decided by the
      recursion into ``k``);
    - ``t`` hypertangent, sqrt(-1) not in ``k``: ``s == (t**2 + 1)**m``,
      ``g == 2*m*eta*t + Dw/w`` (``Dt == eta*(t**2 + 1)``), so the
      coefficient of ``t`` over ``2*eta`` must be an integer and the
      constant term a logarithmic derivative in ``k`` (the recursion);
    - ``t`` hyperexponential: ``g`` must be in ``k`` (``Dp/p`` has the
      polynomial part ``deg(p)*eta`` for a monic normal ``p``), and then
      ``g == Dw/w + m*eta`` is the parametric problem of Section 7.3, not
      decided here: True;
    - ``t`` hypertangent with sqrt(-1) in ``k``: ``g`` of degree at most 1
      with the coefficient of ``t`` an integer multiple of ``eta``, then
      the parametric problem: True;
    - other monomials: True after the residue conditions.

    The rest is True only when every level of the recursion it goes
    through is decided.  Used as a filter before the parametric problems
    (``special_denom``), where a True that is not conclusive costs time
    only.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension, recognize_log_derivative
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> P = lambda e: TowerPoly.from_expr(e, t)
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(t**2 + 1)])
    >>> recognize_log_derivative(P(2*t), P(1), DE), recognize_log_derivative(P(t), P(1), DE)
    (True, False)
    """
    z = z or unique_dummy('z')
    a, d = _in_t(a, DE), _in_t(d, DE)
    a, d = a.cancel(d, include=True)
    polynomial, a = a.div(d)

    pz = RationalFunction.generator(z)
    Dd = derivation(d, DE)
    if d.gcd(Dd).degree(DE.t) > 0:
        # If f == Dv/v, the denominator of the proper part of f is
        # normal (squarefree and coprime with its derivative), so a
        # non-normal denominator is conclusive.
        return False
    q = a - Dd.mul_ground(pz)
    res, _ = d.resultant_prs(q)
    r = TowerPoly.from_element_strict(res, z)
    Np, Sp = splitfactor_sqf(r, DE, coefficientD=True, z=z)

    if any(s.degree() > 0 for s, _ in Np):
        # The normal part of the splitting factorization contains the
        # factors of the resultant whose roots are not constants; such
        # roots cannot be integers, so f is not the logarithmic derivative
        # of a k(t)-radical.
        return False

    from .rde import _rational_roots
    residues: list[RationalFunction] = []
    for s, _ in Sp:
        # All roots of the resultant must be integers, which holds iff the
        # rational roots of s, counted with multiplicity, account for its
        # full degree (i.e., s splits into linear factors over QQ) and are
        # all integers.
        found = _rational_roots(s)
        if len(found) != s.degree() or not all(j.is_integer for j in found):
            return False
        residues.extend(found)

    # g == f - sum e*D(S_e)/S_e, a polynomial (the proper parts agree: they
    # are simple with the same residues)
    g = polynomial.as_element() + _quotient(a, d)
    for e in residues:
        S = d.gcd(a - Dd.mul_ground(e))
        if S.degree() > 0:
            g = g - _quotient(derivation(S, DE), S) * e
    found_p = TowerPoly.from_element(g, DE.t)
    if found_p is None:
        # not reached (see above); True is the safe answer of a filter
        return True
    p = found_p
    if DE.case == 'base':
        # v == w*prod S_e**e with w a constant: g == 0
        return p.is_zero
    if DE.case == 'primitive':
        if p.degree() > 0:
            return False
        return _log_derivative_below(p.nth(0), DE, z)
    if DE.case == 'exp':
        if p.degree() > 0:
            return False
        return True
    if DE.case == 'tan':
        if p.degree() > 1:
            return False
        eta = DE.d.exquo(TowerPoly.from_list([1, 0, 1], DE.t)).as_element()
        if _sqrt_minus_one_in_field(DE, a, d, polynomial):
            # g == (e1 + e2)*eta*t + sqrt(-1)*(e1 - e2)*eta + Dw/w
            sum_e = (p.nth(1) / eta).as_fraction()
            return sum_e is not None and sum_e.denominator == 1
        # g == 2*m*eta*t + Dw/w
        m = (p.nth(1) / (eta * 2)).as_fraction()
        if m is None or m.denominator != 1:
            return False
        return _log_derivative_below(p.nth(0), DE, z)
    return True


def _log_derivative_below(g: RationalFunction, DE: DifferentialExtension, z: Symbol) -> bool:
    """:func:`recognize_log_derivative` of ``g`` in the field ``k`` below
    the current level."""
    if not g:
        return True
    with DecrementLevel(DE):
        ga, gd = frac_in(g, DE.t, cancel=True)
        return recognize_log_derivative(ga, gd, DE, z)


def residue_reduce(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension,
        z: Optional[Symbol] = None, invert: bool = True
        ) -> tuple[list[tuple[TowerPoly, TowerPoly]], bool]:
    """
    Lazard-Rioboo-Rothstein-Trager resultant reduction.

    Explanation
    ===========

    Given a derivation ``D`` on k(t) and f in k(t) simple, return g
    elementary over k(t) and a Boolean b in {True, False} such that f -
    Dg in k[t] if b == True or f + h and f + h - Dg do not have an
    elementary integral over k(t) for any h in k<t> (reduced) if b ==
    False.

    Returns (G, b), where G is a tuple of tuples of the form (s_i, S_i),
    such that g = Add(*[RootSum(s_i, lambda z: z*log(S_i(z, t))) for
    S_i, s_i in G]). f - Dg is the remaining integral, which is elementary
    only if b == True, and hence the integral of f is elementary only if
    b == True. The s_i are polynomials in ``z``, the S_i polynomials in
    ``t`` with coefficients in ``k(z)``.

    f - Dg is not calculated in this function because that would require
    explicitly calculating the RootSum.  Use residue_reduce_derivation().

    This is ``ResidueReduce`` (the Lazard-Rioboo-Trager version) from
    Section 5.6 of Bronstein's book.
    """
    z = z or unique_dummy('z')
    a, d = _in_t(a, DE), _in_t(d, DE)
    a, d = a.cancel(d, include=True)
    lc = d.LC().invert()
    a, d = a.mul_ground(lc), d.mul_ground(lc)

    if a.is_zero:
        return ([], True)
    _, a = a.div(d)

    pz = RationalFunction.generator(z)

    Dd = derivation(d, DE)
    q = a - Dd.mul_ground(pz)

    R: list[TowerPoly]
    if Dd.degree(DE.t) <= d.degree(DE.t):
        res, R = d.resultant_prs(q)
    else:
        res, R = q.resultant_prs(d)

    R_map: dict[int, TowerPoly] = {}
    H: list[tuple[TowerPoly, TowerPoly]] = []
    for prs_element in R:
        R_map[prs_element.degree()] = prs_element

    r = TowerPoly.from_element_strict(res, z)
    Np, Sp = splitfactor_sqf(r, DE, coefficientD=True, z=z)

    for s, i in Sp:
        if i == d.degree(DE.t):
            s = s.monic()
            H.append((s, d))
        else:
            found = R_map.get(i)
            if found is None:
                continue
            h = found
            s = s.monic()
            h_lc = TowerPoly.from_element_strict(h.LC(), z)

            h_lc_sqf = h_lc.sqf_list_include()

            for a_, j in h_lc_sqf:
                g = a_.gcd(s)
                h = h.exquo(TowerPoly.ground(g.as_element()**j, DE.t))

            if invert:
                h_lc_z = TowerPoly.from_element_strict(h.LC(), z)
                inv = h_lc_z.invert(s)
                coeffs: list[RationalFunction] = [RationalFunction.from_int(1)]

                for coeff in h.rep[1:]:
                    if not coeff:
                        coeffs.append(coeff)
                        continue
                    coeffs.append(_mod(coeff, s, z, inv).as_element())

                h = TowerPoly(coeffs, DE.t)

            H.append((s, h))

    b = not any(i.has(DE.t, z) for i, _ in Np)

    return (H, b)


def _mod(e: RationalFunction, s: TowerPoly, z: Symbol, factor: Optional[TowerPoly] = None) -> TowerPoly:
    """``factor*e`` reduced modulo ``s`` in ``k[z]/(s)`` (the denominator
    of ``e`` inverted modulo ``s``)."""
    n, d = frac_in(e, z)
    value = n.mul_ground(d.LC().invert()) if d.is_ground else n * d.invert(s)
    if factor is not None:
        value = value * factor
    return value.rem(s)


def _lambda_variable() -> Symbol:
    return Dummy('i')


def residue_reduce_to_basic(H: list[tuple[TowerPoly, TowerPoly]], DE: DifferentialExtension,
        z: Symbol) -> Expr:
    """
    Converts the tuple returned by residue_reduce() into a Basic expression.

    Terms whose residues can all be computed explicitly are rewritten as
    real logarithms and arc-tangents using log_to_real() (Rioboo's
    algorithm from Section 2.8 of Bronstein's book, with the roots of
    each s_i as the residues and S_i in place of the Rothstein-Trager
    resultant's remainder); the remaining terms are returned as RootSums.
    log_to_real() is only valid over a real field, so it is not used when
    I appears in a term or in the extension tower.
    """
    from .rationaltools import log_to_real
    from sympy_extras.polys.rootoftools import root_sum
    i = _lambda_variable()
    s = DE.backsubstitutions()
    real_tower = not any(f(DE.x).has(I) for f in DE.Tfuncs)

    result: Expr = _ZERO
    for sa, h in H:
        real: Optional[Expr] = None
        if real_tower and not (sa.has(I) or h.has(I)):
            real = log_to_real(h.as_expr(), sa.as_expr(), DE.t, z)
        if real is not None:
            result = add(result, _subs(real, s))
        else:
            body = _subs(_xrep(mul(i, log(h.as_expr())), {z: i}), s)
            result = add(result, root_sum(sa.as_expr().subs(z, i), Lambda(i, body), i))

    return result


def residue_reduce_derivation(H: list[tuple[TowerPoly, TowerPoly]], DE: DifferentialExtension,
        z: Symbol) -> Expr:
    """
    Computes the derivation of an expression returned by residue_reduce().

    In general, this is a rational function in t, so this returns an
    as_expr() result.

    The derivative of ``RootSum(s, lambda a: a*log(S(a, t)))`` is the sum
    of ``a*DS(a, t)/S(a, t)`` over the roots of ``s`` only when these
    roots are constants, as those of residue_reduce() are (its ``s_i`` are
    the factors of the Rothstein-Trager resultant with constant
    coefficients): a pair ``(s, S)`` where ``s`` has a coefficient which is
    not a constant raises ``ValueError``.  For constant roots the summand
    has no pole at a root (see ``_trace``), so the sums are always defined.
    """
    from sympy_extras.polys.rootoftools import root_sum
    _check_constant_roots(H, DE)
    i = _lambda_variable()
    terms: list[Expr] = []
    for sa, h in H:
        body = mul(i, _xrep(mul(derivation(h, DE).as_expr(), pow(h.as_expr(), Integer(-1))), {z: i}))
        terms.append(root_sum(sa.as_expr().subs(z, i), Lambda(i, body), i))
    return add(*terms)


def _residue_derivation_element(H: list[tuple[TowerPoly, TowerPoly]], DE: DifferentialExtension,
        z: Symbol) -> RationalFunction:
    """:func:`residue_reduce_derivation` as an element of ``k(t)`` (the
    sums over the roots of the ``s_i`` are rational in the coefficients:
    the trace in ``k(z)/(s_i)``)."""
    _check_constant_roots(H, DE)
    total = RationalFunction.from_int(0)
    for sa, h in H:
        total = total + _trace(sa, derivation(h, DE), h, z, DE.t)
    return total


def _check_constant_roots(H: list[tuple[TowerPoly, TowerPoly]], DE: DifferentialExtension) -> None:
    """``ValueError`` unless the polynomials ``s_i`` of a result ``H`` of
    :func:`residue_reduce` have constant coefficients (once monic), that is
    constant roots: only then is ``D(a*log(S(a, t)))`` equal to
    ``a*DS(a, t)/S(a, t)`` at a root ``a``."""
    for sa, _ in H:
        s = sa.monic()
        if not derivation(s, DE).is_zero:
            raise ValueError("the roots of %s are not constants: %s is not a term of residue_reduce()" % (s, sa))


def _trace(sa: TowerPoly, num: TowerPoly, den: TowerPoly, z: Symbol, t: Expr) -> RationalFunction:
    """``sum_{s(a) = 0} a*num(a, t)/den(a, t)``, an element of ``k(t)``: the
    trace of ``z*num/den`` in ``k(t)[z]/(s)``, through the inverse of
    the denominator of ``z*num/den`` (in lowest terms) modulo ``s``.

    For a term ``(s, S)`` of :func:`residue_reduce` (``num == DS``, ``den
    == S``) the summand has no pole at a root ``a`` of ``s``: ``s`` has
    constant coefficients (checked by :func:`_check_constant_roots`), so
    a factor ``g(z)`` of ``s`` dividing the coefficients of ``S`` is a
    constant, ``D(g*S1)/(g*S1) == DS1/S1`` and the lowest terms cancel it,
    a factor of the content of ``S`` with nonconstant coefficients has no
    constant root, and what remains of ``S`` is not 0 at ``z == a`` (its
    content has no factor ``z - a``).  A pole means that ``(s, S)`` is not
    such a term: ``ValueError``."""
    s = sa.monic()
    n = s.degree()
    if n <= 0:
        return RationalFunction.from_int(0)
    zf = RationalFunction.generator(z)
    s_t = TowerPoly(s.rep, z)
    try:
        value = _mod(num.as_element() * zf / den.as_element(), s_t, z)
    except ValueError:
        raise ValueError('the sum over the roots of %s of %s has a pole at a root: (%s, %s) is not a term of '
                         'residue_reduce()' % (s, (num.as_element() * zf / den.as_element()).as_expr(), sa, den))
    # the trace of z**k by Newton's identities
    c = [s_t.nth(n - k) for k in range(n + 1)]  # c[0] = 1, s = sum c[k] z**(n - k)
    p: list[RationalFunction] = [RationalFunction.from_int(n)]
    for k in range(1, n):
        acc = c[k] * k
        for j in range(1, k):
            acc = acc + c[j] * p[k - j]
        p.append(-acc)
    total = RationalFunction.from_int(0)
    for k in range(min(n, value.degree() + 1)):
        total = total + value.nth(k) * p[k]
    return total


def integrate_primitive_polynomial(p: TowerPoly, DE: DifferentialExtension
        ) -> tuple[TowerPoly, TowerPoly, bool]:
    """
    Integration of primitive polynomials.

    Explanation
    ===========

    Given a primitive monomial t over k, and ``p`` in k[t], return q in k[t],
    r in k, and a bool b in {True, False} such that r = p - Dq is in k if b is
    True, or r = p - Dq does not have an elementary integral over k(t) if b is
    False.

    This is ``IntegratePrimitivePolynomial`` from Section 5.8 of
    Bronstein's book.
    """
    p = _in_t(p, DE)
    Zero = TowerPoly.zero(DE.t)
    q = TowerPoly.zero(DE.t)

    if not p.has(DE.t):
        return (Zero, p, True)

    from .prde import limited_integrate
    while True:
        if not p.has(DE.t):
            return (q, p, True)

        Dta, Dtb = frac_in(DE.d, DE.T[DE.level - 1])

        with DecrementLevel(DE):  # We had better be integrating the lowest extension (x)
                                  # with ratint().
            a = p.LC()
            aa, ad = frac_in(a, DE.t)

            try:
                rv = limited_integrate(aa, ad, [(Dta, Dtb)], DE)
                if rv is None:
                    raise NonElementaryIntegralException
                (ba, bd), c = rv
            except NonElementaryIntegralException:
                return (q, p, False)

        m = p.degree(DE.t)
        q0 = TowerPoly.monomial(DE.t, m + 1, c[0] / (m + 1)) + \
            TowerPoly.monomial(DE.t, m, ba.as_element() / bd.as_element())

        p = p - derivation(q0, DE)
        q = q + q0


def _back(e: RationalFunction, s: Substitutions) -> Expr:
    return _subs(e.as_expr(), s)


def _fraction_expr(a: TowerPoly, d: TowerPoly) -> Expr:
    """``a.as_expr()/d.as_expr()`` (SymPy's form of a fraction of the
    tower)."""
    if d.is_one:
        return a.as_expr()
    return mul(a.as_expr(), pow(d.as_expr(), Integer(-1)))


def _quotient(a: TowerPoly, d: TowerPoly) -> RationalFunction:
    return a.as_element() / d.as_element()


def _derivative_of_fraction(ga: TowerPoly, gd: TowerPoly, DE: DifferentialExtension) -> RationalFunction:
    """``D(ga/gd)``."""
    return (gd*derivation(ga, DE) - ga*derivation(gd, DE)).as_element() / (gd**2).as_element()


def integrate_primitive(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension,
        z: Optional[Symbol] = None) -> tuple[Expr, Expr, bool]:
    """
    Integration of primitive functions.

    Explanation
    ===========

    Given a primitive monomial t over k and f in k(t), return g elementary over
    k(t), i in k(t), and b in {True, False} such that i = f - Dg is in k if b
    is True or i = f - Dg does not have an elementary integral over k(t) if b
    is False.

    This function returns a Basic expression for the first argument.  If b is
    True, the second argument is Basic expression in k to recursively integrate.
    If b is False, the second argument is an unevaluated Integral, which has
    been proven to be nonelementary.

    This is ``IntegratePrimitive`` from Section 5.8 of Bronstein's book.
    """
    # XXX: a and d must be canceled, or this might return incorrect results
    z = z or unique_dummy("z")
    s = DE.backsubstitutions()

    g1, h, r = hermite_reduce(a, d, DE)
    g2, b = residue_reduce(h[0], h[1], DE, z=z)
    if not b:
        ie = _quotient(a, d) - _derivative_of_fraction(g1[0], g1[1], DE) - \
            _residue_derivation_element(g2, DE, z)
        i: Expr = NonElementaryIntegral(_back(ie, s), DE.x)
        return (add(_subs(_fraction_expr(g1[0], g1[1]), s),
            residue_reduce_to_basic(g2, DE, z)), i, b)

    # h - Dg2 + r
    pe = _quotient(h[0], h[1]) - _residue_derivation_element(g2, DE, z) + _quotient(r[0], r[1])
    p = TowerPoly.from_element_strict(pe, DE.t)

    q, ip, b = integrate_primitive_polynomial(p, DE)

    ret = add(_subs(add(_fraction_expr(g1[0], g1[1]), q.as_expr()), s),
        residue_reduce_to_basic(g2, DE, z))
    if not b:
        # i == p - Dq from integrate_primitive_polynomial(), which has been
        # proven to have no elementary integral over k(t), and ret contains
        # the partial q, so f == D(ret) + i holds for the returned values.
        i = NonElementaryIntegral(_back(ip.as_element(), s), DE.x)
    else:
        i = ip.as_element().as_expr()

    return (ret, i, b)


def integrate_hyperexponential_polynomial(p: LaurentPolynomial, DE: DifferentialExtension,
        z: Symbol) -> tuple[TowerPoly, TowerPoly, bool]:
    """
    Integration of hyperexponential polynomials.

    Explanation
    ===========

    Given a hyperexponential monomial t over k and ``p`` in k[t, 1/t], return q in
    k[t, 1/t] (as a fraction ``qa/qd`` in ``t``) and a bool b in {True, False}
    such that p - Dq in k if b is True, or p - Dq does not have an elementary
    integral over k(t) if b is False.

    This is ``IntegrateHyperexponentialPolynomial`` from Section 5.9 of
    Bronstein's book.
    """
    terms, b = _hyperexponential_terms(p, DE)
    q = RationalFunction.from_int(0)
    t1f = RationalFunction.generator(DE.t)
    for i, v in terms:
        q = q + v * t1f**i
    qa, qd = frac_in(q, DE.t)
    return (qa, qd, b)


def _hyperexponential_terms(p: LaurentPolynomial, DE: DifferentialExtension
        ) -> tuple[list[tuple[int, RationalFunction]], bool]:
    """The terms ``v_i t**i`` of the ``q`` of
    :func:`integrate_hyperexponential_polynomial`, and its ``b``."""
    dtt = DE.d.exquo(TowerPoly.monomial(DE.t, 1))
    terms: list[tuple[int, RationalFunction]] = []
    b = True

    if p.is_zero:
        return (terms, b)

    from .rde import rischDE

    with DecrementLevel(DE):
        for i in range(p.low_degree(), p.degree() + 1):
            if not i:
                continue
            a = p.nth(i)
            aa, ad = frac_in(a, DE.t, cancel=True)
            iDta, iDtd = frac_in(dtt.as_element() * i, DE.t, cancel=True)
            try:
                va, vd = rischDE(iDta, iDtd, aa, ad, DE)
            except NonElementaryIntegralException:
                b = False
            else:
                # q += v*t**i
                v = _quotient(va, vd)
                if v:
                    terms.append((i, v))
    return (terms, b)


def integrate_hyperexponential(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension,
        z: Optional[Symbol] = None, conds: str = 'piecewise') -> tuple[Expr, Expr, bool]:
    """
    Integration of hyperexponential functions.

    Explanation
    ===========

    Given a hyperexponential monomial t over k and f in k(t), return g
    elementary over k(t), i in k(t), and a bool b in {True, False} such that
    i = f - Dg is in k if b is True or i = f - Dg does not have an elementary
    integral over k(t) if b is False.

    This function returns a Basic expression for the first argument.  If b is
    True, the second argument is Basic expression in k to recursively integrate.
    If b is False, the second argument is an unevaluated Integral, which has
    been proven to be nonelementary.

    This is ``IntegrateHyperexponential`` from Section 5.9 of Bronstein's
    book.
    """
    # XXX: a and d must be canceled, or this might return incorrect results
    z = z or unique_dummy("z")
    s = DE.backsubstitutions()

    g1, h, r = hermite_reduce(a, d, DE)
    g2, b = residue_reduce(h[0], h[1], DE, z=z)
    if not b:
        ie = _quotient(a, d) - _derivative_of_fraction(g1[0], g1[1], DE) - \
            _residue_derivation_element(g2, DE, z)
        i: Expr = NonElementaryIntegral(_cancel_expr(_back(ie, s)), DE.x)
        return (add(_subs(_fraction_expr(g1[0], g1[1]), s),
            residue_reduce_to_basic(g2, DE, z)), i, b)

    # p should be a polynomial in t and 1/t, because Sirr == k[t, 1/t]
    # h - Dg2 + r
    pe = _quotient(h[0], h[1]) - _residue_derivation_element(g2, DE, z) + _quotient(r[0], r[1])
    pp = as_poly_1t(pe, DE.t, z)

    terms, b = _hyperexponential_terms(pp, DE)
    q = RationalFunction.from_int(0)
    t1f = RationalFunction.generator(DE.t)
    for k, v in terms:
        q = q + v * t1f**k
    qa, qd = frac_in(q, DE.t)

    i0 = pp.nth(0)

    ret = add(_subs(_fraction_expr(g1[0], g1[1]), s), residue_reduce_to_basic(g2, DE, z))

    # SymPy's form: the Laurent polynomial in t and 1/t over its common
    # denominator, both with the denominators of the coefficients cleared
    qexpr, qd_expr = _laurent_expr(terms, DE.t)
    qexpr = _subs(qexpr, s)
    qds = _subs(qd_expr, s)
    if (conds == 'piecewise' and DE.x not in qds.free_symbols and
            qds.is_zero is not False and _exponent_vanishes(qds, _subs(_dtt(DE).as_expr(), s))):
        # We have to be careful if the exponent is S.Zero!

        # XXX: Does qd = 0 always necessarily correspond to the exponential
        # equaling 1?
        inner = _subs((pe - i0).subs(DE.t, RationalFunction.from_int(1)).as_expr(), s)
        ret = add(ret, piecewise(
                (qexpr, ne(qds, 0)),
                (_integrate_in_k(inner, DE.x), True)
            ))
    else:
        ret = add(ret, qexpr)

    if not b:
        ie = pe - _derivative_of_fraction(qa, qd, DE)
        i = NonElementaryIntegral(_back(ie, s), DE.x)
    else:
        i = i0.as_expr()
    return (ret, i, b)


def _dtt(DE: DifferentialExtension) -> RationalFunction:
    """``Dt/t`` for the hyperexponential monomial ``t``, in the field below."""
    return DE.d.exquo(TowerPoly.monomial(DE.t, 1)).as_element()


def _exponent_vanishes(qds: Expr, dtt: Expr) -> bool:
    """Whether ``Dt/t`` vanishes wherever the denominator ``qds`` of the
    terms of :func:`integrate_hyperexponential` does: each irreducible
    factor of ``qds`` divides the numerator of ``Dt/t``. Only then is the
    exponential ``t`` (a constant) taken for ``1`` where ``qds`` is zero
    (``exp(a*x)`` at ``a = 0``); a denominator which vanishes for another
    reason (``exp(x)*exp(-a*x)``, ``t = exp(-a*x)`` over ``exp(x)``, with
    the denominator ``a - 1``, where ``t = exp(-x)``) gets no case here
    (the bug: the case ``exp(x)`` at ``a = 1``, where the antiderivative is
    ``x``)."""
    from sympy_extras.polys.polytools import cancel, factor_list
    from sympy_extras.simplify.radsimp import fraction
    numerator, _ = fraction(cancel(dtt))
    if numerator == 0:
        return True
    _, factors = factor_list(qds)
    for f, _ in factors:
        if not f.free_symbols:
            continue
        _, d = fraction(cancel(numerator/f))
        if d.free_symbols:
            return False
    return True


def _laurent_expr(terms: list[tuple[int, RationalFunction]], t: Expr) -> tuple[Expr, Expr]:
    """``(sum v_k t**k, d)`` as SymPy writes ``qa/qd`` (``qa`` in ``t`` and
    ``z == 1/t``): the common denominator ``d`` of the ``v_k`` cleared."""
    from .tower import integral_pair
    if not terms:
        return _ZERO, _ONE
    numerators, denominator = integral_pair([v for _, v in terms], [RationalFunction.from_int(1)])
    d = denominator[0]
    total = add(*[mul(n.as_expr(), pow(t, Integer(k))) for (k, _), n in zip(terms, numerators)])
    if d.is_one:
        return total, _ONE
    return mul(total, pow(d.as_expr(), Integer(-1))), d.as_expr()


def _integrate_in_k(e: Expr, x: Symbol) -> Expr:
    """SymPy's ``integrate`` of the second case of the Piecewise of
    :func:`integrate_hyperexponential` (an element of the lower field at
    an exponent zero): the Risch algorithm again."""
    return risch_integrate(e, x)


def integrate_hypertangent_polynomial(p: TowerPoly, DE: DifferentialExtension
        ) -> tuple[TowerPoly, TowerPoly]:
    """
    Integration of hypertangent polynomials.

    Explanation
    ===========

    Given a differential field k, a hypertangent monomial t over k, and p
    in k[t], return q in k[t] and c in k such that p - Dq - c*D(t**2 +
    1)/(t**2 + 1) is in k and p - Dq does not have an elementary integral
    over k(t) if Dc != 0.

    This is ``IntegrateHypertangentPolynomial`` from Section 5.10 of
    Bronstein's book, where k does not contain sqrt(-1).  Both claims
    hold when it does (``(x + I)*tan(x)``, whose ``c == (x + I)/2``
    is not a constant): with ``Dt == eta*(t**2 + 1)``, polynomial
    reduction leaves ``r == r1*t + r0`` and ``c == r1/(2*eta)``, so the
    first claim is an identity.  For the second, by Liouville's theorem an
    elementary integral of ``r`` over k(t) gives ``r == Dv + sum c_j
    Du_j/u_j`` over ``K(t)``, ``K`` an algebraic extension of k by
    constants.  The poles of ``v`` and of the ``u_j`` at normal primes
    cancel (``r`` has none), a pole of ``v`` at a special prime would
    stay a pole of ``Dv`` (the derivative keeps its order there) and
    ``deg(Dv) == deg(v) + 1`` for ``v`` of positive degree, so ``v`` is in
    ``K`` and the ``u_j`` are, up to factors in ``K``, powers of the
    special primes: ``t**2 + 1`` if sqrt(-1) is not in ``K``, ``t +
    sqrt(-1)`` and ``t - sqrt(-1)`` (with ``D(t -+ sqrt(-1))/(t -+
    sqrt(-1)) == eta*(t +- sqrt(-1))``) if it is.  The coefficients of
    ``t`` give ``r1 == 2*c_1*eta`` in the first case and ``r1 == (c_1 +
    c_2)*eta`` in the second, with constants ``c_1``, ``c_2``, so ``c`` is
    a constant.  In the second case ``r0 - (c_1 - c_2)*sqrt(-1)*eta``
    (not ``r0``) has an elementary integral over ``K``: the integral of
    ``p - Dq - c*D(t**2 + 1)/(t**2 + 1)`` over k, which
    :func:`integrate_hypertangent` computes next, decides the rest when
    ``eta`` has one too, as for ``t == tan(theta)`` with ``theta`` in k
    (``eta == D(theta)``, every tower :class:`DifferentialExtension`
    builds).
    """
    q, r = polynomial_reduce(p, DE)
    a = DE.d.exquo(TowerPoly.from_list([1, 0, 1], DE.t))
    c = TowerPoly.ground(r.nth(1) / (a.as_element() * 2), DE.t)
    return (q, c)


def integrate_hypertangent_reduced(pa: TowerPoly, pd: TowerPoly, DE: DifferentialExtension
        ) -> tuple[TowerPoly, TowerPoly, bool]:
    """
    Integration of hypertangent reduced elements.

    Explanation
    ===========

    Given a differential field k such that sqrt(-1) is not in k, a
    hypertangent monomial t over k, and p == pa/pd in k<t> (i.e. pd is a
    power of t**2 + 1 up to a unit), return (qa, qd, b) with q == qa/qd
    in k(t) and b in {True, False} such that p - Dq is in k[t] if b is
    True, or p - Dq does not have an elementary integral over k(t) if b
    is False.

    Each step removes the highest power of t**2 + 1 from the denominator
    by solving the coupled differential system (5.20) of Bronstein's
    book over k for the coefficients c, d of the numerator c*t + d of
    the candidate (c*t + d)/(t**2 + 1)**m.

    This is ``IntegrateHypertangentReduced`` from Section 5.10 of
    Bronstein's book.  When sqrt(-1) is in k (an integrand with ``I`` and
    ``rewrite_complex=False``), ``t**2 + 1`` splits and ``pd`` may be any
    product of powers of ``t - I`` and ``t + I``: the principal parts at
    the two primes are removed one at a time by Risch differential
    equations over k (``_hypertangent_reduced_split``; this raised
    ``ValueError``).
    """
    from .cde import coupled_DE_system
    from .rde import order_at
    h2 = TowerPoly.from_list([1, 0, 1], DE.t)
    eta = DE.d.exquo(h2).as_element()
    qa, qd = TowerPoly.zero(DE.t), TowerPoly.one(DE.t)
    pa, pd = _in_t(pa, DE), _in_t(pd, DE)
    pa, pd = pa.cancel(pd, include=True)
    if _sqrt_minus_one_in_field(DE, pa, pd):
        # t**2 + 1 splits: the primes t - I and t + I one at a time
        return _hypertangent_reduced_split(pa, pd, DE)
    tf = RationalFunction.generator(DE.t)
    while True:
        m = order_at(pd, h2, DE.t)
        if pd.degree(DE.t) != 2*m:
            raise ValueError("%s/%s is not reduced (the denominator must "
                "be a power of t**2 + 1)." % (pa, pd))
        if m <= 0:
            return (qa, qd, True)
        # h == p*(t**2 + 1)**m in k[t], h == (t**2 + 1)*q + a*t + b
        h = (pa*h2**m).exquo(pd)
        r = h.rem(h2)
        a, b = r.nth(1), r.nth(0)
        with DecrementLevel(DE):
            f2 = frac_in(eta * (2*m), DE.t)
            g1 = frac_in(a, DE.t)
            g2 = frac_in(b, DE.t)
            try:
                # Dc - 2*m*eta*d == a, Dd + 2*m*eta*c == b
                (ca, cd), (da, dd) = coupled_DE_system(
                    (TowerPoly.zero(DE.t), TowerPoly.one(DE.t)), f2, g1, g2, DE)
            except NonElementaryIntegralException:
                return (qa, qd, False)
        c = _quotient(ca, cd)
        d = _quotient(da, dd)
        q0a, q0d = frac_in((c*tf + d) / h2.as_element()**m, DE.t, cancel=True)
        # p -= Dq0, q += q0
        dq0a = q0d*derivation(q0a, DE) - q0a*derivation(q0d, DE)
        dq0d = q0d**2
        pa, pd = (pa*dq0d - dq0a*pd).cancel(pd*dq0d, include=True)
        qa, qd = (qa*q0d + q0a*qd).cancel(qd*q0d, include=True)


def integrate_hypertangent(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension,
        z: Optional[Symbol] = None) -> tuple[Expr, Expr, bool]:
    """
    Integration of hypertangent functions.

    Explanation
    ===========

    Given a differential field k such that sqrt(-1) is not in k, a
    hypertangent monomial t over k and f in k(t), return g elementary
    over k(t), i in k(t), and b in {True, False} such that i = f - Dg is
    in k if b is True or i = f - Dg does not have an elementary integral
    over k(t) if b is False.

    This function returns a Basic expression for the first argument.  If b is
    True, the second argument is Basic expression in k to recursively integrate.
    If b is False, the second argument is an unevaluated Integral, which has
    been proven to be nonelementary.

    This is ``IntegrateHypertangent`` from Section 5.10 of Bronstein's
    book.
    """
    # XXX: a and d must be canceled, or this might return incorrect results
    z = z or unique_dummy("z")
    s = DE.backsubstitutions()

    g1, h, r = hermite_reduce(a, d, DE)
    g2, b = residue_reduce(h[0], h[1], DE, z=z)
    if not b:
        ie = _quotient(a, d) - _derivative_of_fraction(g1[0], g1[1], DE) - \
            _residue_derivation_element(g2, DE, z)
        i: Expr = NonElementaryIntegral(_back(ie, s), DE.x)
        return (add(_subs(_fraction_expr(g1[0], g1[1]), s),
            residue_reduce_to_basic(g2, DE, z)), i, b)

    # p == h - Dg2 + r is reduced, since Sirr == {t**2 + 1}
    pe = _quotient(h[0], h[1]) - _residue_derivation_element(g2, DE, z) + _quotient(r[0], r[1])
    pa, pd = frac_in(pe, DE.t, cancel=True)
    q1a, q1d, b = integrate_hypertangent_reduced(pa, pd, DE)

    ret = add(_subs(add(_fraction_expr(g1[0], g1[1]), _fraction_expr(q1a, q1d)), s),
        residue_reduce_to_basic(g2, DE, z))
    pe = pe - _derivative_of_fraction(q1a, q1d, DE)
    if not b:
        i = NonElementaryIntegral(_back(pe, s), DE.x)
        return (ret, i, b)

    # p is now in k[t]
    pp = TowerPoly.from_element_strict(pe, DE.t)
    q2, c = integrate_hypertangent_polynomial(pp, DE)
    ret = add(ret, _subs(q2.as_expr(), s))
    p = pp - derivation(q2, DE)
    if derivation(c, DE).is_zero:
        # p - c*D(t**2 + 1)/(t**2 + 1) == p - 2*c*eta*t is in k
        c_elem = c.as_element()
        eta = DE.d.exquo(TowerPoly.from_list([1, 0, 1], DE.t)).as_element()
        ret = add(ret, mul(c_elem.as_expr(), _subs(log(add(pow(DE.t, Integer(2)), _ONE)), s)))
        i = (p.as_element() - c_elem*eta*RationalFunction.generator(DE.t)*2).as_expr()
        return (ret, i, True)
    i = NonElementaryIntegral(_back(p.as_element(), s), DE.x)
    return (ret, i, False)


def integrate_nonlinear_no_specials(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension,
        z: Optional[Symbol] = None) -> tuple[Expr, bool]:
    """
    Integration of nonlinear monomials with no specials.

    Explanation
    ===========

    Given a nonlinear monomial t over k such that Sirr ({p in k[t] | p is
    special, monic, and irreducible}) is empty, and f in k(t), returns g
    elementary over k(t) and a Boolean b in {True, False} such that f - Dg is
    in k if b == True, or f - Dg does not have an elementary integral over k(t)
    if b == False.

    This function is applicable to all nonlinear extensions, but in the case
    where it returns b == False, it will only have proven that the integral of
    f - Dg is nonelementary if Sirr is empty.

    This function returns a Basic expression.

    This is ``IntegrateNonLinearNoSpecial`` from Section 5.11 of
    Bronstein's book.
    """
    # TODO: Integral from k?
    # TODO: split out nonelementary integral
    # XXX: a and d must be canceled, or this might not return correct results
    z = z or unique_dummy("z")
    s = DE.backsubstitutions()

    g1, h, r = hermite_reduce(a, d, DE)
    g2, b = residue_reduce(h[0], h[1], DE, z=z)
    if not b:
        return (add(_subs(_fraction_expr(g1[0], g1[1]), s),
            residue_reduce_to_basic(g2, DE, z)), b)

    # Because f has no specials, this should be a polynomial in t, or else
    # there is a bug.
    pe = _quotient(h[0], h[1]) - _residue_derivation_element(g2, DE, z) + _quotient(r[0], r[1])
    p = TowerPoly.from_element_strict(pe, DE.t)
    q1, q2 = polynomial_reduce(p, DE)

    if q2.has(DE.t):
        b = False
    else:
        b = True

    ret = add(_back(_quotient(g1[0], g1[1]) + q1.as_element(), s),
        residue_reduce_to_basic(g2, DE, z))
    return (ret, b)


class NonElementaryIntegral(Expr):
    """
    Represents a nonelementary Integral.

    Explanation
    ===========

    If the result of :func:`risch_integrate` contains an instance of this
    class, the integral it stands for has been proven to be nonelementary.
    In some cases, the algorithm can split an integral into an elementary
    and nonelementary part, so that the result will be the sum of an
    elementary expression and a NonElementaryIntegral. The node does not
    evaluate; its derivative in its variable is its function.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.risch import risch_integrate, NonElementaryIntegral
    >>> x = symbols('x')
    >>> a = risch_integrate(exp(-x**2), x)
    >>> a, isinstance(a, NonElementaryIntegral), a.diff(x)
    (Integral(exp(-x**2), x), True, exp(-x**2))
    >>> risch_integrate((2*log(x)**2 - log(x) - x**2)/(log(x)**3 - x**2*log(x)), x)
    -log(-x + log(x))/2 + log(x + log(x))/2 + Integral(1/log(x), x)
    """

    __slots__ = ('_function', '_variable')

    def __init__(self, function: Expr, variable: Symbol) -> None:
        if not isinstance(function, Expr):
            raise TypeError("an expression is expected, got %s" % (function,))
        if not isinstance(variable, Symbol):
            raise TypeError("a symbol is expected, got %s" % (variable,))
        self._function: Final[Expr] = function
        self._variable: Final[Symbol] = variable
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._function, self._variable)

    @property
    def function(self) -> Expr:
        return self._function

    @property
    def variable(self) -> Symbol:
        return self._variable

    @property
    def free_symbols(self) -> set[Symbol]:
        # an indefinite integral depends on its variable (SymPy's)
        return self._function.free_symbols | {self._variable}

    @staticmethod
    def _checked(args: tuple[Basic, ...]) -> tuple[Expr, Symbol]:
        f, v = args
        if not (isinstance(f, Expr) and isinstance(v, Symbol)):
            raise TypeError("invalid arguments of an Integral: %s" % (args,))
        return f, v

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        f, v = self._checked(args)
        return NonElementaryIntegral(f, v)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return self._rebuild(args)

    def _subs(self, old: Basic, new: Basic) -> Basic:
        # the variable is the one of the integration (SymPy's Integral(f,
        # x).subs(x, y) is Integral(f, (x, y)), which is not kept here)
        if self == old:
            return new
        if old == self._variable:
            return self
        f = self._function._subs(old, new)
        if f is self._function:
            return self
        if not isinstance(f, Expr):
            raise TypeError("the substitution made %s a non-expression" % (self,))
        return NonElementaryIntegral(f, self._variable)

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        if s == self._variable:
            return self._function
        if s not in self._function.free_symbols:
            return _ZERO
        return None

    # PORTED FROM SYMPY: sympy/integrals/integrals.py:Integral._eval_nseries (SymPy's NonElementaryIntegral is an
    # Integral)
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.integrals.integral import integral_nseries
        return integral_nseries(self._function, self._variable, None, x, n, logx)

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'Integral(%s, %s)' % (printer.doprint(self._function), printer.doprint(self._variable))


def _rationalized(e: Expr) -> Expr:
    """``e`` with its floats replaced by their decimal values."""
    rule: dict[Basic, Basic] = {}
    for a in e.atoms(Float):
        if isinstance(a, Float):
            q = Fraction(str(a))
            rule[a] = Rational(q.numerator, q.denominator)
    return _xrep(e, rule)


def _floated(e: Expr) -> Expr:
    """The numeric coefficients of the terms of ``e`` as floats."""
    terms: list[Expr] = []
    for term in Add.make_args(e):
        c, rest = term.as_coeff_Mul()
        if isinstance(c, Rational):
            terms.append(mul(Float(Fraction(c.p, c.q)), rest))
        else:
            terms.append(term)
    return add(*terms)


@evaluating
def risch_integrate(f: Expr, x: Symbol, extension: Optional[DifferentialExtension] = None,
        handle_first: str = 'log', rewrite_complex: Optional[bool] = None,
        conds: str = 'piecewise') -> Expr:
    r"""
    The Risch Integration Algorithm.

    Explanation
    ===========

    Only transcendental functions are supported: exponentials, logarithms,
    tangents and arc-tangents (sin, cos, sec, csc and cot are rewritten
    through the tangent of the half angle, which the answer is rewritten
    back from, and acot through atan). Without ``rewrite_complex=True``:

    - sinh, cosh, tanh, coth, sech and csch are rewritten through
      exponentials of their arguments (exact identities); the answer is
      written back through cosh, sinh, tanh and coth where that is shorter
      (ties go to the hyperbolic form), up to an additive constant;
    - atanh(u) and acoth(u), u rational in the tower, become a logarithmic
      generator standing for 2*atanh(u) (resp. 2*acoth(u)), with derivative
      Da/a for a = (1 + u)/(1 - u) (resp. (u + 1)/(u - 1)); a logarithm of
      the user is never identified with it (they differ by 2*pi*I on a
      cut), but gets a branch constant;
    - asin, acos, asinh, acosh, asec, acsc, asech and acsch of one Moebius
      function v of x (up to sign) are integrated in the rational parameter
      p of their conic (:func:`~.arcs.integrate_by_conic`); square roots of
      the integrand must be the one of the conic. Other arguments, several
      conics and other square roots go to the polynomial reduction over the
      curve of the radicals (:mod:`~.algebraic_primitive`).

    If this function returns a :class:`NonElementaryIntegral` in the
    result, it means that it has proven that integral to be nonelementary.
    Any errors will result in raising NotImplementedError.

    Roots of functions of x (``sqrt(exp(x) + 1)``, ``sqrt(log(x))``) are
    removed by the changes of variable of :mod:`.algebraic`, which keep the
    tower transcendental, and algebraic functions go to Trager's algorithm.

    handle_first may be either 'exp' or 'log'.  This changes the order in
    which the extension is built, and may result in a different (but
    equivalent) solution (for an example of this, see issue 5109).  It is also
    possible that the integral may be computed with one but not the other,
    because not all cases have been implemented yet.  It defaults to 'log' so
    that the outer extension is exponential when possible, because more of the
    exponential case has been implemented.

    ``extension``, a :class:`DifferentialExtension` of ``f`` built by the
    caller, is used instead of a new one and left at the level it had (the
    integration walks down its levels; SymPy leaves it at the lowest one).

    A logarithm of a power, ``log(a**b)``, is ``b*log(a) + c`` in the
    tower with ``c`` a constant which is locally constant
    (``2*pi*I`` times an integer), restored exactly in the answer, except
    for a rational ``-1 < b <= 1`` where ``log(a**b) == b*log(a)``
    (``docs/conventions.md``, "The logarithm of a power in the Risch
    algorithm"): the verdict "nonelementary" is then the one for the
    regions where ``c != 0``.

    :func:`risch_integrate_separate` returns the elementary and the
    nonelementary parts apart.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.risch import risch_integrate
    >>> x = symbols('x')

    First, we try integrating exp(-x**2). Except for a constant factor of
    2/sqrt(pi), this is the famous error function.

    >>> risch_integrate(exp(-x**2), x)
    Integral(exp(-x**2), x)

    The unevaluated Integral in the result means that risch_integrate() has
    proven that exp(-x**2) does not have an elementary anti-derivative.

    >>> risch_integrate(exp(x)*exp(exp(x)), x)
    exp(exp(x))
    >>> risch_integrate(exp(exp(x)), x)
    Integral(exp(exp(x)), x)
    >>> risch_integrate(x*x**x*log(x) + x**x + x*x**x, x)
    x*x**x
    >>> risch_integrate(x**x, x)
    Integral(x**x, x)
    >>> risch_integrate(-1/(x*log(x)*log(log(x))**2), x)
    1/log(log(x))

    Hyperbolic and inverse functions:

    >>> from sympy_extras.functions import asin, atanh, sinh, tanh
    >>> risch_integrate(x*sinh(x), x)
    x*cosh(x) - sinh(x)
    >>> risch_integrate(tanh(x), x)
    log(cosh(x))
    >>> risch_integrate(atanh(x)/(1 - x**2), x)
    atanh(x)**2/2
    >>> risch_integrate(asin(x), x)
    x*asin(x) + sqrt(1 - x**2)
    >>> risch_integrate(sinh(x)/x, x)
    Integral(sinh(x)/x, x)

    This implements the integration procedure outlined in Section 5.2 of
    Bronstein's book (there is no single corresponding pseudocode
    function).
    """
    result, i = risch_integrate_separate(f, x, extension, handle_first, rewrite_complex, conds)
    return add(result, i)


def _joined_exponentials(f: Expr, x: Symbol) -> Expr:
    """``f`` with the exponentials and the powers ``b**u`` of a positive
    number ``b`` of each product joined into one exponential:
    ``2**x*exp(x)`` is ``exp(x*(1 + log(2)))``, one monomial, where the
    exponents ``x*log(2)`` and ``x`` are two whose ratio is not rational
    (not implemented)."""
    terms: list[Expr] = []
    for term in Add.make_args(expand(f)):
        exponents: list[Expr] = []
        others: list[Expr] = []
        for factor in Mul.make_args(term):
            if isinstance(factor, Exp) and factor.has(x):
                exponents.append(as_expr(factor.args[0]))
            elif isinstance(factor, Pow) and factor.exp.has(x) and factor.base.is_number \
                    and factor.base.is_positive is True:
                exponents.append(factor.exp*log(factor.base))
            else:
                others.append(as_expr(factor))
        if len(exponents) < 2:
            terms.append(as_expr(term))
            continue
        by_power = add(*exponents).expand().collect(x)
        terms.append(mul(*others, exp(as_expr(by_power))))
    return add(*terms)


def risch_integrate_separate(f: Expr, x: Symbol, extension: Optional[DifferentialExtension] = None,
        handle_first: str = 'log', rewrite_complex: Optional[bool] = None,
        conds: str = 'piecewise') -> tuple[Expr, Expr]:
    """:func:`risch_integrate` with ``separate_integral=True``: ``(ans, i)``
    with the integral ``ans + i``, ``ans`` elementary and ``i`` a
    :class:`NonElementaryIntegral` or ``0``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.risch.risch import risch_integrate_separate
    >>> x = symbols('x')
    >>> risch_integrate_separate((2*log(x)**2 - log(x) - x**2)/(log(x)**3 - x**2*log(x)), x)
    (-log(-x + log(x))/2 + log(x + log(x))/2, Integral(1/log(x), x))
    """
    if extension is not None:
        # the integration walks down the levels of the tower: the caller's
        # extension is left at its level, so that it can be used again
        # (sympy/sympy#32193 RR14: SymPy leaves it at the bottom, and a
        # second call fails)
        level = extension.level
        try:
            return _risch_integrate_separate(f, x, extension, handle_first, rewrite_complex, conds)
        finally:
            extension.set_level(level)
    if settings.assume_schanuel:
        # the antiderivatives found with Schanuel's conjecture are checked
        # by differentiation (constants.py): only the verdicts
        # "nonelementary" depend on it
        from . import constants
        uses = constants.schanuel_uses
        ans, rest = _risch_integrate_separate(f, x, extension, handle_first, rewrite_complex, conds)
        constants.check_under_schanuel(f, x, uses, ans, rest)
        return ans, rest
    return _risch_integrate_separate(f, x, extension, handle_first, rewrite_complex, conds)


def risch_integrate_partial(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """
    The part of the integral of ``f`` which the Risch algorithm finds
    elementary when the whole is not: ``(g, h)`` with ``f == D(g) + h``,
    ``g`` elementary and not 0, and ``h`` an integrand with no elementary
    integral, the parts of ``f`` at which the algorithm failed, level by
    level, in the tower of ``f`` (exponentials, logarithms, tangents and
    arc-tangents). ``None`` when the integral of ``f`` is elementary
    (:func:`risch_integrate` gives it), when no elementary part is split
    off, when the tower of ``f`` is not transcendental, or when the
    algorithm refuses.

    At each level whose integral is not elementary, the remainder is split
    into the part proved nonelementary there (non-constant residues, the
    coefficients ``p_i*t**i`` whose Risch differential equations have no
    solution, the leading coefficients of a primitive polynomial which
    fail the limited integration problem) and the part in the field below,
    which is integrated on (see :func:`_split_level`). Then ``h`` has no
    elementary integral, since ``f`` has none. The split is not canonical:
    ``h`` may take any derivative of the tower. ``g`` is checked by
    differentiation.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.risch import risch_integrate_partial
    >>> x = symbols('x')
    >>> risch_integrate_partial(exp(x)*log(x) + exp(x)/x + exp(exp(x**2)), x)
    (exp(x)*log(x), exp(exp(x**2)))
    >>> risch_integrate_partial(log(x) + exp(exp(x))/x, x)
    (x*log(x) - x, exp(exp(x))/x)
    >>> risch_integrate_partial(exp(x**2) + 2*x*exp(x**2), x)
    (exp(x**2), exp(x**2))
    >>> risch_integrate_partial(x*exp(x) + exp(x)/x, x)
    ((x - 1)*exp(x), exp(x)/x)
    >>> risch_integrate_partial(exp(x**2), x) is None, risch_integrate_partial(x*exp(x), x) is None
    (True, True)
    """
    from sympy_extras.integrals.indefinite import is_antiderivative
    try:
        DE = DifferentialExtension(f, x, dummy=True)
        ans, rest = _integrate_tower(f, x, DE, False, 'piecewise', True)
    except NotImplementedError:
        return None
    if not isinstance(rest, NonElementaryIntegral) or ans == _ZERO:
        return None
    h = rest.function
    if is_antiderivative(ans, add(f, mul(Integer(-1), h)), x) is not True:
        return None
    return (ans, h)


def _risch_integrate_separate(f: Expr, x: Symbol, extension: Optional[DifferentialExtension],
        handle_first: str, rewrite_complex: Optional[bool], conds: str) -> tuple[Expr, Expr]:
    if extension is None and f.has(Float):
        # SymPy's domain RR: the floats as their decimal rationals, the
        # coefficients of the answer as floats again
        exact, rest = risch_integrate_separate(_rationalized(f), x, None, handle_first, rewrite_complex, conds)
        if isinstance(rest, NonElementaryIntegral):
            rest = NonElementaryIntegral(f, x) if exact == _ZERO else \
                NonElementaryIntegral(_floated(rest.function), x)
        return (_floated(exact), rest)
    from .arcs import has_arcs, integrate_by_conic
    if extension is None and has_arcs(f, x):
        # asin, acos, asinh, acosh (asec, ...) have algebraic derivatives:
        # integrated in the parameter of their conic
        return integrate_by_conic(f, x, handle_first, rewrite_complex, conds)
    try:
        DE = extension or DifferentialExtension(f, x, handle_first=handle_first,
                dummy=True, rewrite_complex=rewrite_complex)
    except NotImplementedError:
        joined = _joined_exponentials(f, x)
        if joined == f:
            # exponentials and tangents of algebraic functions: the Risch
            # algorithm on the curve of the radicals (algebraic_exponential.py),
            # before the changes of variable for one plain radicand (a cheap
            # curve), after them otherwise
            from .algebraic_exponential import integrate_algebraic_exponential
            found = integrate_algebraic_exponential(f, x, 'first')
            if found is None:
                # roots of functions of x: a change of variable which makes the
                # tower transcendental, or Trager's algorithm (algebraic.py)
                from .algebraic import integrate_algebraic
                found = integrate_algebraic(f, x, handle_first, rewrite_complex, conds)
            if found is None:
                found = integrate_algebraic_exponential(f, x, 'last')
            if found is None:
                # polynomials in logarithms (arcs) of algebraic functions
                # over the curve of the radicals (algebraic_primitive.py)
                from .algebraic_primitive import integrate_primitive_over_curve
                found = integrate_primitive_over_curve(f, x, handle_first, conds)
            if found is None:
                raise
            return found
        return risch_integrate_separate(joined, x, extension, handle_first, rewrite_complex, conds)
    if extension is not None and not any(c in ('other_linear', 'other_nonlinear') for c in DE.cases):
        # a tower given by hand, with primitive, hyperexponential or
        # hypertangent monomials which are not labeled (nonelementary ones
        # such as erf or Ei): parametric.py; towers with monomials of other
        # kinds (Riccati, Airy) go to nonlinear.py through the loop below
        from .parametric import has_unlabeled_monomials, integrate_unlabeled
        if has_unlabeled_monomials(DE):
            return integrate_unlabeled(f, DE, conds)
    return _integrate_tower(f, x, DE, extension is not None, conds, False)


def _labeled_level(DE: DifferentialExtension) -> bool:
    """Whether the monomial of the current level is labeled in ``DE.exts``
    (the exponential, logarithm, tangent or arc-tangent of an element of
    the field below). Then by Liouville's theorem an integrand of ``k`` has
    an elementary integral over ``k(t)`` if and only if it has one over
    ``k``: the level may be skipped."""
    index = len(DE.T) + DE.level
    return 0 < index <= len(DE.exts) and DE.exts[index - 1] is not None


def _unlabeled_below(DE: DifferentialExtension) -> bool:
    """Whether the levels from the current one down are primitive,
    hyperexponential or hypertangent (no ``'other_linear'`` or
    ``'other_nonlinear'`` monomial) with one of them not labeled: the
    integration of :mod:`.parametric` applies to the rest of the tower,
    which finds the constants ``c`` of the terms ``c*Dt`` of the unlabeled
    monomials."""
    top = len(DE.T) + DE.level
    if any(case in ('other_linear', 'other_nonlinear') for case in DE.cases[1:top + 1]):
        return False
    return any(not (0 < i <= len(DE.exts) and DE.exts[i - 1] is not None) for i in range(1, top + 1))


def _integrate_tower(f: Expr, x: Symbol, DE: DifferentialExtension, manual: bool, conds: str,
                     partial: bool) -> tuple[Expr, Expr]:
    """The loop over the levels of :func:`risch_integrate_separate`, from
    the top down (Bronstein's Section 5.2). A level whose monomial does
    not appear in the integrand is skipped when that is exact: the labeled
    monomials (Liouville's theorem), the base field, and the
    ``'other_linear'`` and ``'other_nonlinear'`` monomials just above
    ``C(x)``, over which every integrand has an elementary integral. Above
    another field the integrand of ``k`` is integrated over ``k(t)`` all
    the same (:func:`~.nonlinear.integrate_other_monomial`), for the free
    directions of the monomial: ``exp(x**2)`` is ``D(exp(x**2)*t)`` with
    ``Dt == -2*x*t + 1``. In a tower given by hand, the levels below an
    ``'other_*'`` one go to :mod:`.parametric` when they are primitive,
    hyperexponential or hypertangent with one not labeled (whose constant
    ``c`` of ``c*Dt`` matters). A nonelementary verdict reached past a
    level which could not be decided so (an unlabeled monomial with an
    ``'other_*'`` one below it, an ``'other_*'`` one whose special
    polynomials are not known) proves nothing: ``NotImplementedError``.

    With ``partial`` the levels where the integral is proved not elementary
    are split (:func:`_split_level`): the part proved nonelementary is kept
    and the part in ``k`` integrated further down, so that the elementary
    part returned is as large as the algorithm finds; ``f`` is
    ``D(ans)`` plus the integrand of the nonelementary part either way."""
    from .specials import is_base_level
    fa, fd = DE.fa, DE.fd
    result: Expr = _ZERO
    # the parts of the integrand proved nonelementary at the levels above
    # (partial), in the functions of x
    kept: list[Expr] = []
    unproved: Optional[str] = None
    i: Expr = _ZERO
    for case in reversed(DE.cases):
        if manual and case != 'base' and kept == [] and _unlabeled_below(DE) and \
                any(c in ('other_linear', 'other_nonlinear') for c in DE.cases):
            # an 'other_*' monomial above unlabeled ones: the rest of the
            # tower by the parametric integration, which hands the
            # remainders down with the constants of the unlabeled monomials
            from .parametric import _integrate
            lower, i = _integrate(fa, fd, DE, conds)
            return _tower_answer(f, x, DE, add(result, lower), i, kept, unproved)
        others = case in ('other_linear', 'other_nonlinear')
        if not fa.has(DE.t) and not fd.has(DE.t) and not case == 'base':
            if not others or is_base_level(DE):
                if not _labeled_level(DE) and not others:
                    unproved = unproved or "the unlabeled monomial %s" % (DE.t,)
                DE.decrement_level()
                fa, fd = frac_in((fa, fd), DE.t)
                continue

        fa, fd = fa.cancel(fd, include=True)
        ans: Expr
        b: bool
        if case == 'exp':
            ans, i, b = integrate_hyperexponential(fa, fd, DE, conds=conds)
        elif case == 'primitive':
            ans, i, b = integrate_primitive(fa, fd, DE)
        elif case == 'tan':
            ans, i, b = integrate_hypertangent(fa, fd, DE)
        elif others:
            # the other monomials of manual towers (Section 5 of the
            # module nonlinear.py; NotImplementedError when their special
            # polynomials are not known)
            from .nonlinear import integrate_other_monomial
            if fa.has(DE.t) or fd.has(DE.t):
                ans, i, b = integrate_other_monomial(fa, fd, DE)
            else:
                try:
                    ans, i, b = integrate_other_monomial(fa, fd, DE)
                except NotImplementedError as error:
                    # the free directions of t are not known: the level is
                    # skipped, and a nonelementary verdict below proves
                    # nothing
                    unproved = unproved or str(error)
                    DE.decrement_level()
                    fa, fd = frac_in((fa, fd), DE.t)
                    continue
        elif case == 'base':
            # XXX: We can't call ratint() directly here because it doesn't
            # handle polynomials correctly.
            from .rationaltools import ratint
            ans = ratint((fa.as_expr(), fd.as_expr()), DE.x)
            b = False
            i = _ZERO
        else:
            raise NotImplementedError("Only exponential, logarithmic, "
            "hypertangent and primitive extensions are currently supported.")

        if not b and partial and isinstance(i, NonElementaryIntegral) and case in ('exp', 'primitive', 'tan'):
            split = _split_level(fa, fd, DE, conds)
            if split is not None:
                ans, nonelementary, below = split
                if nonelementary != _ZERO:
                    kept.append(nonelementary)
                b, i = True, below.as_expr()
        result = add(result, ans)
        if b:
            if case != 'base' and not _labeled_level(DE) and not others:
                # the remainder handed down past an unlabeled monomial
                # without its constant c of c*Dt (parametric.py)
                unproved = unproved or "the unlabeled monomial %s" % (DE.t,)
            DE.decrement_level()
            fa, fd = frac_in(i, DE.t)
        else:
            return _tower_answer(f, x, DE, result, i, kept, unproved)
    # Not reached: the cases end with the 'base' case, which returns
    raise NotImplementedError("The differential extension has no base case.")


def _split_level(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension, conds: str
                 ) -> Optional[tuple[Expr, Expr, RationalFunction]]:
    """
    For ``f == fa/fd`` in ``k(t)`` with no elementary integral over
    ``k(t)`` (``t`` primitive, hyperexponential or hypertangent), ``(ans, N,
    B)`` with ``f == D(ans) + N + B``, ``ans`` elementary, ``N`` (in the
    functions of x) a part of the remainder in which ``t`` appears, and
    ``B`` in ``k``, to be integrated over ``k``; ``None`` when the
    remainder is not split (the exponent of an exponential which may vanish
    for some value of a parameter). The steps of the integration over
    ``k(t)`` act on the parts of ``f`` separately (Bronstein, Chapter 5):

    * a simple part ``h`` whose residues are not all constants
      (:func:`residue_reduce` failing) has no elementary integral even
      after adding any reduced element (Theorem 5.6.1): ``h - Dg2`` is kept
      in ``N`` and the reduced part ``r`` integrated alone;
    * in the hyperexponential case each coefficient ``p_i*t**i`` (``i !=
      0``) of the Laurent polynomial left is ``D(v_i*t**i)`` for the
      solution ``v_i`` of its own Risch differential equation, or goes to
      ``N``; ``B`` is the coefficient of ``t**0`` (Section 5.9);
    * in the primitive case the leading coefficient whose limited
      integration problem has no solution goes to ``N`` with its power of
      ``t``, and the polynomial below it is integrated on (Section 5.8);
    * in the hypertangent case a reduced part left over by the coupled
      differential system goes to ``N`` (its polynomial part is integrated
      on), and of the polynomial ``r1*t + r0`` left, ``r1*t`` when ``r1/(2*eta)``
      is not a constant (Section 5.10).

    The split is not canonical (``N`` may take any derivative of ``k(t)``),
    but ``N + B`` is ``f - D(ans)`` and ``N`` keeps the terms which make the
    integral not elementary.
    """
    z = unique_dummy("z")
    s = DE.backsubstitutions()
    t = DE.t
    g1, h, r = hermite_reduce(fa, fd, DE)
    g2, ok = residue_reduce(h[0], h[1], DE, z=z)
    ans: Expr = add(_subs(_fraction_expr(g1[0], g1[1]), s), residue_reduce_to_basic(g2, DE, z))
    simple = _quotient(h[0], h[1]) - _residue_derivation_element(g2, DE, z)
    # the parts kept, in the symbols of the tower
    kept: list[Expr] = []
    if ok:
        pe = simple + _quotient(r[0], r[1])
    else:
        kept.append(simple.as_expr())
        pe = _quotient(r[0], r[1])
    below: RationalFunction
    if DE.case == 'exp':
        pp = as_poly_1t(pe, t, z)
        terms: list[tuple[int, RationalFunction]] = []
        dtt = DE.d.exquo(TowerPoly.monomial(t, 1))
        with DecrementLevel(DE):
            for n in range(pp.low_degree(), pp.degree() + 1):
                a = pp.nth(n)
                if not n or a.is_zero:
                    continue
                nDta, nDtd = frac_in(dtt.as_element()*n, DE.t, cancel=True)
                v, failed = _rde_pieces(nDta, nDtd, a, DE)
                kept.extend(mul(piece.as_expr(), pow(t, Integer(n))) for piece in failed)
                if v:
                    terms.append((n, v))
        qexpr, qd_expr = _laurent_expr(terms, t)
        qds = _subs(qd_expr, s)
        if conds == 'piecewise' and DE.x not in qds.free_symbols and qds.is_zero is not False and \
                _exponent_vanishes(qds, _subs(_dtt(DE).as_expr(), s)):
            return None
        ans = add(ans, _subs(qexpr, s))
        below = pp.nth(0)
    elif DE.case == 'primitive':
        p = TowerPoly.from_element_strict(pe, t)
        while True:
            q, p, done = integrate_primitive_polynomial(p, DE)
            ans = add(ans, _subs(q.as_expr(), s))
            if done:
                below = p.as_element()
                break
            top = TowerPoly.monomial(t, p.degree(), p.LC())
            kept.append(top.as_expr())
            p = p - top
    elif DE.case == 'tan':
        pa, pd = frac_in(pe, t, cancel=True)
        q1a, q1d, done = integrate_hypertangent_reduced(pa, pd, DE)
        if not done:
            # the coupled system of the whole reduced part has no solution:
            # it is not split (its parts mix sines and cosines)
            return None
        ans = add(ans, _subs(_fraction_expr(q1a, q1d), s))
        pe = pe - _derivative_of_fraction(q1a, q1d, DE)
        polynomial = TowerPoly.from_element_strict(pe, t)
        q2, c = integrate_hypertangent_polynomial(polynomial, DE)
        ans = add(ans, _subs(q2.as_expr(), s))
        p = polynomial - derivation(q2, DE)
        eta = DE.d.exquo(TowerPoly.from_list([1, 0, 1], t)).as_element()
        if derivation(c, DE).is_zero:
            c_elem = c.as_element()
            ans = add(ans, mul(c_elem.as_expr(), _subs(log(add(pow(t, Integer(2)), _ONE)), s)))
            below = p.as_element() - c_elem*eta*RationalFunction.generator(t)*2
        else:
            kept.append(TowerPoly.monomial(t, 1, p.nth(1)).as_expr())
            below = p.nth(0)
    else:
        return None
    if below.has(t):
        raise RuntimeError("_split_level(): the part handed down is not in k")
    return (ans, _subs(add(*kept), s) if kept else _ZERO, below)


def _rde_pieces(fa: TowerPoly, fd: TowerPoly, g: RationalFunction, DE: DifferentialExtension
                ) -> tuple[RationalFunction, list[RationalFunction]]:
    """``(v, failed)`` with ``Dv + f*v == g - Sum(failed)`` (``f ==
    fa/fd``), for :func:`_split_level`: ``failed == []`` when the Risch
    differential equation of ``g`` has a solution in ``k``; otherwise the
    equations of the terms of ``g`` (its expanded sum, at most eight terms)
    are solved one by one, ``failed`` lists those which have no solution,
    and is ``[g]`` when ``g`` has a single term or too many. The equation is
    linear, so the solutions add up; which terms fail depends on how ``g``
    is written, which is not canonical."""
    from .rde import rischDE

    def solve(e: RationalFunction) -> Optional[RationalFunction]:
        ga, gd = frac_in(e, DE.t, cancel=True)
        try:
            va, vd = rischDE(fa, fd, ga, gd, DE)
        except NonElementaryIntegralException:
            return None
        return _quotient(va, vd)

    zero = RationalFunction.from_int(0)
    whole = solve(g)
    if whole is not None:
        return (whole, [])
    pieces = Add.make_args(expand(g.as_expr()))
    if len(pieces) < 2 or len(pieces) > 8:
        return (zero, [g])
    v = zero
    failed: list[RationalFunction] = []
    for piece in pieces:
        e = RationalFunction.from_expr(as_expr(piece))
        found = solve(e)
        if found is None:
            failed.append(e)
        else:
            v = v + found
    if len(failed) == len(pieces):
        return (zero, [g])
    return (v, failed)


def _tower_answer(f: Expr, x: Symbol, DE: DifferentialExtension, result: Expr, i: Expr, kept: list[Expr],
                  unproved: Optional[str]) -> tuple[Expr, Expr]:
    """The answer ``(ans, i)`` of :func:`_integrate_tower`, written back in
    the functions of the integrand: ``i`` the nonelementary integral of the
    remainder and of the parts ``kept`` (or ``0``)."""
    if DE.Tfuncs:
        # the generators left by parametric.py (the integral of the
        # direction of an unlabeled monomial is the monomial itself)
        result = _subs(result, DE.backsubstitutions())
    result = DE.restore_hyperbolic(DE.restore_sincos(DE.substitute_back(result),
        drop_constants=True), drop_constants=True)
    rest: Expr = add(*kept) if kept else _ZERO
    if isinstance(i, NonElementaryIntegral):
        rest = add(rest, i.function)
    elif i != _ZERO:
        rest = add(rest, i)
    if rest == _ZERO:
        return (result, _ZERO)
    if unproved is not None:
        raise NotImplementedError("The integral of %s over the tower was not decided: a level was passed without "
                                  "the constants of its free directions (%s)." % (rest, unproved))
    if result == _ZERO and not kept:
        # Nothing was integrated, so i is f itself: show it as the user
        # wrote it
        return (result, NonElementaryIntegral(f, x))
    return (result, NonElementaryIntegral(DE.restore_hyperbolic(DE.restore_sincos(
        DE.substitute_back(rest))), x))
