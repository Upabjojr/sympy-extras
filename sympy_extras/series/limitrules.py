"""Rewritings with which the limits of the core are found, or get cases.

- :func:`with_cases_at_poles`: the limit of an expression with a gamma
  function whose argument tends to ``v``, a number which depends on a
  parameter. The generic formula takes ``gamma(v)`` for a number; where
  ``v`` is an integer ``-j <= 0`` the function is written without its pole,

  .. math::

      \\Gamma(d - j) = (-1)^j \\frac{\\Gamma(1 + d)\\,\\Gamma(1 - d)}{d\\,\\Gamma(1 + j - d)}

  (the reflection formula, https://dlmf.nist.gov/5.5.E3; the polygamma
  functions by https://dlmf.nist.gov/5.15.E6), and the limit is taken
  again. The limit of ``x*gamma(x - b)`` at 0 is ``(-1)**b/b!`` for the
  integers ``b >= 0``, not 0.
- :func:`equivalent_limit`: functions without a series at the point
  (``LambertW`` at ``oo``, https://dlmf.nist.gov/4.13.E10, ``factorial2``
  between its values at the even and at the odd numbers, ``Ei`` along a
  parallel to the imaginary axis, https://dlmf.nist.gov/6.12.E1) are
  replaced by asymptotic forms with a positive factor ``K`` in the term
  which is not exact: a limit which does not depend on ``K`` is that of
  the expression.
- :func:`modulus_limit`: a product with ``exp(w)``, ``w`` with an
  imaginary part which is not bounded, tends to 0 or to the complex
  infinity with its modulus.
- :func:`airy_ray_limit`: ``airyai`` and ``airyaiprime`` along a ray off
  the real axis tend to 0 or to the complex infinity with their modulus.

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import gamma, lambertw
>>> b = Symbol('b', integer=True, nonnegative=True)
>>> x = Symbol('x')
>>> with_cases_at_poles(x*gamma(x - b), x, Integer(0), '+')
(-1)**b/gamma(b + 1)
>>> equivalent_limit(lambertw(x)/x, x, oo, '-')
0
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.logic import BooleanFalse, BooleanTrue, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import (ComplexInfinity, EulerGamma, I, Infinity, Integer, NaN, NegativeInfinity, Rational, oo, pi,
                                       zoo)
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings

__all__ = ['with_cases_at_poles', 'equivalent_limit', 'modulus_limit', 'dominant_modulus_limit', 'limit_by_gammas', 'without_catalan',
           'airy_ray_limit']

#: the errors by which the search for a limit says that it fails
_FAILURES: Final = (NotImplementedError, ValueError, PoleError)

#: how many classes of poles are told apart in one limit
_MAX_POLES = 3


def _found(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit, ``None`` when it is not found."""
    try:
        value = limit(e, z, z0, dir)
    except _FAILURES:
        return None
    return None if isinstance(value, (Limit, NaN)) or value.has(z) or value.has(Limit) else value


def _catalan_by_gammas(n: Expr) -> Expr:
    from sympy_extras.functions.special.gamma_functions import gamma
    return Integer(4)**n*gamma(n + Rational(1, 2))/(sqrt(pi)*gamma(n + 2))


def without_catalan(e: Expr, z: Symbol, z0: Expr) -> Expr:
    """``e`` with the Catalan numbers whose index tends to infinity or to
    a number below 0 written with gamma functions: the series of
    ``catalan(x - 2)`` at 0 asked for this limit again."""
    from sympy_extras.functions.combinatorial.numbers import Catalan
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Catalan):
        n = as_expr(node.args[0])
        if not isinstance(node, Catalan) or not n.has(z):
            continue
        at = as_expr(n.subs(z, z0))
        if at.is_finite is True and (at.free_symbols or at.is_nonnegative is True):
            continue
        rules[node] = _catalan_by_gammas(n)
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _with_gammas(e: Expr, z: Symbol) -> Expr:
    """``e`` with the factorials, binomial coefficients, beta functions,
    Catalan and harmonic numbers of ``z`` written with gamma functions (a binomial coefficient with an
    integer below is a polynomial)."""
    from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial
    from sympy_extras.functions.special.beta_functions import Beta
    from sympy_extras.functions.combinatorial.numbers import Catalan, Harmonic
    from sympy_extras.functions.special.gamma_functions import gamma, polygamma
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Factorial, Binomial, Beta, Catalan, Harmonic):
        if not isinstance(node, (Factorial, Binomial, Beta, Catalan, Harmonic)) or not node.has(z):
            continue
        arguments = [as_expr(a) for a in node.args]
        if isinstance(node, Factorial):
            rules[node] = gamma(arguments[0] + 1)
        elif isinstance(node, Catalan):
            rules[node] = _catalan_by_gammas(arguments[0])
        elif isinstance(node, Harmonic) and len(arguments) == 1:
            rules[node] = polygamma(0, arguments[0] + 1) + EulerGamma
        elif isinstance(node, Binomial) and not isinstance(arguments[1], Integer):
            n, k = arguments
            rules[node] = gamma(n + 1)/(gamma(k + 1)*gamma(n - k + 1))
        elif isinstance(node, Beta) and len(arguments) == 2:
            p, q = arguments
            rules[node] = gamma(p)*gamma(q)/gamma(p + q)
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def limit_by_gammas(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``e`` with its factorials, binomial coefficients, beta
    functions, ... written with gamma functions; ``None`` when there are
    none, or no limit is found (``x*beta(x - 1, 5/2)`` at 0)."""
    written = _with_gammas(e, z)
    return _found(written, z, z0, dir) if written != e else None


def _end(u: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of the argument ``u`` when it is finite and has a
    parameter."""
    end = as_expr(u.subs(z, z0)) if z0.is_finite is True else None
    if end is None or end.has(NaN, ComplexInfinity, Infinity, NegativeInfinity):
        end = _found(u, z, z0, dir)
    if end is None or not end.free_symbols or end.has(NaN, ComplexInfinity, Infinity, NegativeInfinity):
        return None
    return end.expand()


def _regular(node: Expr, v: Expr, d: Expr) -> Optional[Expr]:
    """The gamma or polygamma function ``node`` at ``v + d``, ``v`` a
    nonpositive integer, by the reflection formula."""
    from sympy_extras.functions.elementary.trigonometric import cot
    from sympy_extras.functions.special.gamma_functions import Gamma, PolyGamma, gamma, polygamma
    if isinstance(node, Gamma):
        return Integer(-1)**(-v).expand()*gamma(1 + d)*gamma(1 - d)/(d*gamma((1 - v - d).expand()))
    if isinstance(node, PolyGamma) and isinstance(node.args[0], Integer) and node.args[0].p >= 0:
        order = node.args[0].p
        t = Dummy('t')
        cotangent: Expr = cot(pi*t)
        for _ in range(order):
            cotangent = cotangent.diff(t)
        return (-1)**order*polygamma(order, (1 - v - d).expand()) - pi*as_expr(cotangent.subs(t, d))
    return None


def _poles_written(e: Expr) -> Expr:
    """``e`` with the gamma functions of a symbolic nonpositive integer
    written ``zoo``."""
    from sympy_extras.functions.special.gamma_functions import Gamma, PolyGamma
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Gamma, PolyGamma):
        argument = as_expr(node.args[-1])
        if argument.is_integer is True and argument.is_nonpositive is True:
            rules[node] = zoo
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _solved(v: Expr, value: Expr) -> Optional[tuple[Symbol, Expr]]:
    """A symbol in which ``v`` is linear with a rational slope, and what
    it is where ``v = value``."""
    for s in sorted((s for s in v.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name):
        slope = v.diff(s)
        if isinstance(slope, Rational) and slope.p != 0:
            return s, ((value - as_expr(v.subs(s, 0)))/slope).expand()
    return None


def _same(first: Expr, second: Expr) -> bool:
    from sympy_extras.simplify.gammasimp import gammasimp
    if first == second:
        return True
    if not first.is_finite and not second.is_finite and (first.has(oo, zoo) or second.has(oo, zoo)):
        return False
    return gammasimp(first - second).expand() == 0


def with_cases_at_poles(e: Expr, z: Symbol, z0: Expr, dir: str, left: int = _MAX_POLES) -> Optional[Expr]:
    """The limit of ``e`` when the argument of a gamma or polygamma
    function of it (or of a zeta function, with its pole at 1) tends to a
    parameter: with the case of the poles where the generic limit hides
    them, or the limit at the poles when the parameter is known to be at
    one; ``None`` when there is no such function, or no limit.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import gamma
    >>> b, x = Symbol('b'), Symbol('x')
    >>> with_cases_at_poles(x*gamma(x + b), x, Integer(0), '+')
    Piecewise((1/((-1)**b*gamma(1 - b)), Contains(b, Integers) & (b <= 0)), (0, True))
    """
    from sympy_extras.concrete._sum_checks import integer_in_range
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.functions.special.gamma_functions import Gamma, PolyGamma
    from sympy_extras.functions.special.zeta_functions import Zeta
    if not e.free_symbols - {z}:
        return None
    written = _with_gammas(e, z)
    nodes = [node for node in sorted(written.atoms(Gamma, PolyGamma, Zeta), key=str)
             if isinstance(node, (Gamma, PolyGamma, Zeta)) and node.has(z)]
    if not nodes:
        return None
    # the functions known to be at a pole first
    known: dict[Basic, Basic] = {}
    open_: list[tuple[bool, Expr]] = []
    for node in nodes:
        u = as_expr(node.args[-1])
        if isinstance(node, Zeta) and len(node.args) != 1 or not u.has(z):
            continue
        v = _end(u, z, z0, dir)
        if v is None or v.is_integer is False or v.is_real is False:
            continue
        if isinstance(node, Zeta):
            open_.append((True, v - 1))
            continue
        if v.is_positive is True:
            continue
        if v.is_integer is True and v.is_nonpositive is True:
            regular = _regular(node, v, (u - v).expand())
            if regular is not None:
                known[node] = regular
            continue
        open_.append((False, v))
    if known:
        at_poles = as_expr(written._xreplace_evaluated(known))
        deeper = with_cases_at_poles(at_poles, z, z0, dir, left)
        return deeper if deeper is not None else _found(at_poles, z, z0, dir)
    generic: Optional[Expr] = None
    for single, v in open_:
        j = Dummy('j', integer=True, nonnegative=True)
        solution = _solved(v, Integer(0) if single else -j)
        if solution is None:
            continue
        parameter, at = solution
        condition = eq(parameter, at) if single else integer_in_range(-v, -v, Integer(0), oo)
        if isinstance(condition, BooleanFalse):
            continue
        if generic is None:
            generic = _found(e, z, z0, dir)
            if generic is None:
                return None
        there = _poles_written(as_expr(generic.subs(parameter, at)))
        if there.has(NaN, ComplexInfinity):
            continue  # (gamma(b), the limit of gamma(x + b), shows its poles)
        if left == 0:
            raise NotImplementedError("too many classes of poles in the parameters")
        instance = as_expr(written.subs(parameter, at))

        def at_point(instance: Expr = instance, single: bool = single) -> Optional[Expr]:
            found = with_cases_at_poles(instance, z, z0, dir, left - 1) if not single else None
            return found if found is not None else _found(instance, z, z0, dir)

        # (a budget of its own: with functions without a series there the search took 25 s)
        value = attempt(at_point, None if settings.timeout is None else settings.timeout/4, native=True)
        if value is not None and _same(value, there):
            continue
        if value is None:
            value = Limit(e, z, z0, dir)
        elif not single:
            value = as_expr(value.subs(j, -v))
        if isinstance(condition, BooleanTrue):
            return value
        generic = piecewise((value, condition), (generic, true))
    return generic


def _on_the_way(e: Expr, z: Symbol, z0: Expr, dir: str) -> tuple[Expr, Symbol, Expr]:
    """``e`` in a positive variable ``t``, ``t`` and the point it tends to."""
    t = Dummy('t', positive=True)
    if isinstance(z0, Infinity):
        return as_expr(e.subs(z, t)), t, oo
    if isinstance(z0, NegativeInfinity):
        return as_expr(e.subs(z, -t)), t, oo
    return as_expr(e.subs(z, z0 - t if dir == '-' else z0 + t)), t, Integer(0)


def _modulus(term: Expr, t: Symbol) -> Optional[tuple[Expr, bool]]:
    """The modulus of the product ``term``, and whether it has a factor
    ``exp(w)`` with ``w`` not real, or such a power; ``None`` when it is not found."""
    from sympy_extras.functions.elementary.complexes import Im, Re, abs_
    from sympy_extras.functions.elementary.exponential import Exp, exp
    factors: list[Expr] = []
    turns = False
    for factor in Mul.make_args(term):
        if isinstance(factor, Exp):
            real, imaginary = as_expr(factor.args[0]).as_real_imag()
            if real.has(Re, Im) or imaginary.has(Re, Im):
                return None
            turns = turns or imaginary != 0
            factors.append(exp(real))
        elif factor.is_extended_real is True:
            factors.append(abs_(factor))
        else:
            base, exponent = factor.as_base_exp()
            real, imaginary = base.as_real_imag()
            if exponent.is_real is not True or real.has(Re, Im) or imaginary.has(Re, Im):
                return None
            # (a power of a negative base with a moving exponent, (-t)**(-1/t), turns as exp(-I*pi/t) does)
            turns = turns or exponent.has(t)
            factors.append((real**2 + imaginary**2)**(exponent/2))
    return mul(*factors), turns


#: how far from the boundaries of the sectors of the Airy function the direction must be
_AIRY_MARGIN: Final = 1e-12


def airy_ray_limit(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``A*airyai(c*v)`` or ``A*airyaiprime(c*v)``, ``A`` and
    ``c`` nonzero numbers, ``c`` not real, ``v`` real tending to ``oo`` or
    ``-oo``: along the ray ``|arg(c*v)| = theta < pi``, ``airyai(w) ~
    exp(-zeta)/(2*sqrt(pi)*w**(1/4))`` and ``airyaiprime(w) ~
    -w**(1/4)*exp(-zeta)/(2*sqrt(pi))``, ``zeta = 2*w**(3/2)/3`` (DLMF
    9.7.5, 9.7.6), whose modulus tends to 0 for ``theta < pi/3`` and to
    infinity for ``pi/3 < theta < pi``, where the phase turns too
    (``theta != 2*pi/3``): the limit is ``zoo``, as that of ``exp(I*x)*
    exp(x)`` at ``oo`` (known bugs, batch 31: ``airyai(I*x)`` at ``oo``
    stayed unevaluated). ``None`` for another expression, and on the
    boundaries ``pi/3`` and ``2*pi/3``.

    >>> from sympy_extras.core import I, Symbol, oo, sqrt
    >>> from sympy_extras.functions import airyai, airyaiprime
    >>> x = Symbol('x')
    >>> airy_ray_limit(airyai(I*x), x, oo, '-'), airy_ray_limit(airyaiprime((2 + I)*x), x, oo, '-')
    (zoo, 0)
    """
    import cmath
    import math
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.functions.special.bessel import AiryAi, AiryAiPrime
    moved, t, point = _on_the_way(e, z, z0, dir)
    constant, node = moved.as_independent(t, as_Add=False)
    if not isinstance(node, (AiryAi, AiryAiPrime)) or not constant.is_number or constant.is_zero is not False:
        return None
    c, v = as_expr(node.args[0]).as_independent(t, as_Add=False)
    if not c.is_number or v.is_extended_real is not True:
        return None
    try:
        end = limit(v, t, point, '+') if point == 0 else limit(v, t, oo)
    except _FAILURES:
        return None
    if isinstance(end, NegativeInfinity):
        c = -c
    elif not isinstance(end, Infinity):
        return None
    direction = reliable_complex(c, 30)
    if direction is None or direction == 0:
        return None
    theta = abs(cmath.phase(direction))
    if theta < _AIRY_MARGIN or theta > math.pi - _AIRY_MARGIN:
        return None  # (on the real axis: the other rules)
    grows, turns = -math.cos(1.5*theta), math.sin(1.5*theta)
    if abs(grows) < _AIRY_MARGIN or abs(turns) < _AIRY_MARGIN:
        return None
    return Integer(0) if grows < 0 else zoo


def modulus_limit(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of a sum whose terms with ``exp(w)``, ``w`` not real,
    tend to 0 with their modulus and whose other terms have finite limits,
    or ``zoo`` when the modulus of one term tends to infinity and the
    others stay finite; ``None`` otherwise.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.functions import exp
    >>> x = Symbol('x')
    >>> modulus_limit(x*exp(1/sqrt(-x)), x, Integer(0), '+'), modulus_limit(exp(-1/sqrt(x))/x, x, Integer(0), '-')
    (0, zoo)
    """
    from sympy_extras.functions.elementary.exponential import Exp
    moved, t, point = _on_the_way(e, z, z0, dir)
    if not any(as_expr(node.args[0]).is_extended_real is not True for node in moved.atoms(Exp) if node.has(t)) \
            and not any(node.exp.has(t) and node.is_extended_real is not True for node in moved.atoms(Pow)
                        if isinstance(node, Pow)):
        return None
    value = _modulus_limit(Add.make_args(moved), t, point)
    expanded = moved.expand()
    return value if value is not None or expanded == moved else _modulus_limit(Add.make_args(expanded), t, point)


def _modulus_limit(terms: tuple[Expr, ...], t: Symbol, point: Expr) -> Optional[Expr]:
    """:func:`modulus_limit` of the sum of ``terms``."""
    moduli: list[tuple[Expr, Expr, bool]] = []
    total: list[Expr] = []
    for term in terms:
        if not term.has(t):
            total.append(term)
            continue
        split = _modulus(term, t)
        if split is None:
            return None
        moduli.append((term, split[0], split[1]))
    if not any(turns for _, _, turns in moduli):
        return None
    infinite = 0
    for term, modulus, turns in moduli:
        if not turns:
            value = _found(term, t, point, '+')
            if value is None or value.is_finite is not True:
                return None
            total.append(value)
            continue
        size = _found(modulus, t, point, '+')
        if size is None:
            return None
        if isinstance(size, Infinity):
            infinite += 1
        elif size != 0:
            return None
    if infinite > 1:
        return None
    return zoo if infinite else add(*total)


def dominant_modulus_limit(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of a product of powers of moduli ``Abs(F)`` and of other
    factors, each sum in ``F`` replaced by the modulus of its dominant term:
    ``|T + R| = |T|*|1 + R/T|`` and the second factor tends to 1 when the
    modulus of every other term is ``o(|T|)``. Gruntz's algorithm needs the
    signs of the exponents of its exponentials, which complex powers such as
    ``(3*I)**x`` have not (sympy/sympy#31871); ``None`` when no sum has one
    dominant term.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, I, oo
    >>> from sympy_extras.functions import abs_
    >>> x = Symbol('x')
    >>> dominant_modulus_limit(abs_((1 + (-2)**x)/(1 + (3*I)**x)), x, oo, '-')
    0
    """
    from sympy_extras.functions.elementary.complexes import Abs
    if not e.has(Abs):
        return None
    moved, t, point = _on_the_way(e, z, z0, dir)
    factors: list[Expr] = []
    replaced = False
    for factor in Mul.make_args(moved):
        base, exponent = factor.as_base_exp()
        if isinstance(base, Abs) and base.has(t) and not exponent.has(t) and exponent.is_real is True:
            inner = _dominant_modulus(as_expr(base.args[0]), t, point)
            if inner is None:
                return None
            factors.append(inner**exponent)
            replaced = True
        elif factor.has(Abs) and factor.has(t):
            return None
        else:
            factors.append(factor)
    if not replaced:
        return None
    return _found(mul(*factors), t, point, '+')


def _dominant_modulus(e: Expr, t: Symbol, point: Expr) -> Optional[Expr]:
    """An expression whose ratio to ``Abs(e)`` tends to 1, ``e`` a product
    of powers of sums; ``None`` when a sum has no dominant term."""
    from sympy_extras.functions.elementary.complexes import abs_
    moduli: list[Expr] = []
    for factor in Mul.make_args(e):
        base, exponent = factor.as_base_exp()
        if not base.has(t):
            moduli.append(abs_(factor))
            continue
        if exponent.has(t) or exponent.is_real is not True:
            return None
        if not isinstance(base, Add):
            split = _modulus(base, t)
            if split is None:
                return None
            moduli.append(split[0]**exponent)
            continue
        sizes: list[Expr] = []
        for term in base.args:
            split = _modulus(as_expr(term), t)
            if split is None:
                return None
            sizes.append(split[0])
        dominant: Optional[Expr] = None
        for i, size in enumerate(sizes):
            if all(j == i or _found(other/size, t, point, '+') == 0 for j, other in enumerate(sizes)):
                dominant = size
                break
        if dominant is None:
            return None
        moduli.append(dominant**exponent)
    return mul(*moduli)


def _lambertw_forms(node: Expr, z: Symbol, z0: Expr, dir: str, factor: Symbol) -> Optional[tuple[Expr, Expr]]:
    """Two asymptotic forms of ``LambertW(u)``, ``u -> oo``, and of
    ``LambertW(u, -1)``, ``u -> 0`` from below: ``L1 - K*L2`` and ``L1 -
    L2 + K*L2/L1`` with ``L1 = log(u)``, ``L2 = log(L1)`` (``log(-u)``
    and ``log(-L1)``)."""
    from sympy_extras.functions.elementary.exponential import log
    u = as_expr(node.args[0])
    end = _found(u, z, z0, dir)
    if len(node.args) == 1 and isinstance(end, Infinity):
        first = log(u)
        second = log(first)
    elif len(node.args) == 2 and node.args[1] == -1 and end == 0 and isinstance(_found(1/u, z, z0, dir), NegativeInfinity):
        first = log(-u)
        second = log(-first)
    else:
        return None
    return first - factor*second, first - second + factor*second/first


def equivalent_limit(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``e`` with its functions ``LambertW``, ``factorial2``
    and ``Ei`` replaced by asymptotic forms, when it does not depend on
    the factors which are not exact; ``None`` otherwise."""
    from sympy_extras.functions.combinatorial.factorials import Factorial2
    from sympy_extras.functions.elementary.complexes import Im, Re
    from sympy_extras.functions.elementary.exponential import LambertW, exp
    from sympy_extras.functions.special.error_functions import EiNode
    from sympy_extras.functions.special.gamma_functions import gamma
    nodes = [node for node in sorted(e.atoms(LambertW, Factorial2, EiNode), key=str)
             if isinstance(node, (LambertW, Factorial2, EiNode)) and node.has(z)]
    if not nodes:
        return None
    moved, t, point = _on_the_way(e, z, z0, dir)
    rough: dict[Basic, Basic] = {}
    fine: dict[Basic, Basic] = {}
    factors: set[Symbol] = set()
    for node in sorted(moved.atoms(LambertW, Factorial2, EiNode), key=str):
        if not isinstance(node, (LambertW, Factorial2, EiNode)) or not node.has(t):
            continue
        factor = Dummy('K', positive=True)
        u = as_expr(node.args[0])
        if isinstance(node, LambertW):
            forms = _lambertw_forms(node, t, point, '+', factor)
            if forms is None:
                continue
            rough[node], fine[node] = forms
        elif isinstance(node, Factorial2):
            if not isinstance(_found(u, t, point, '+'), Infinity):
                return None
            # K = 1 at the even numbers, sqrt(2/pi) at the odd ones
            rough[node] = fine[node] = factor*Integer(2)**(u/2)*gamma(u/2 + 1)
        else:
            real, imaginary = u.as_real_imag()
            if imaginary == 0 or real.has(Re, Im) or imaginary.has(Re, Im):
                continue
            height, abscissa = _found(imaginary, t, point, '+'), _found(real, t, point, '+')
            if not isinstance(height, (Infinity, NegativeInfinity)) or abscissa is None or isinstance(abscissa, Infinity):
                continue
            rough[node] = fine[node] = (1 if isinstance(height, Infinity) else -1)*I*pi + factor*exp(u)/u
        factors.add(factor)
    for rules in (rough, fine) if rough != fine else (rough,):
        if not rules:
            return None
        replaced = as_expr(moved._xreplace_evaluated(rules))
        value = _found(replaced, t, point, '+')
        if value is None:
            value = modulus_limit(replaced, t, point, '+')
        if value is not None and not value.free_symbols & (factors | {t}):
            return value
    return None
