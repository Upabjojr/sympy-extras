"""Solvers round, task TE: transcendental equations. Each solution set is
checked as a property, not by its printed form: at values of the
parameters the members which a point is expected in (or not) are found
numerically (an image ``p*k + q`` of the integers contains ``v`` when
``(v - q)/p`` is an integer), and the points of the families near zero
are substituted into the equation."""
from __future__ import annotations

from typing import Optional, Union as TUnion

from sympy_extras.core import Eq, I, Integer, Rational, Symbol, oo, pi
from sympy_extras._numeric import reliable_complex
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import N
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue, true
from sympy_extras.functions import (abs_, acos, acosh, asin, asinh, atan, cos, cosh, exp, lambertw, log, sin, sinh,
    sqrt, tan, tanh)
from sympy_extras.assumptions.solve import solve
from sympy_extras.sets import EmptySet, Integers, Naturals, Naturals0, Reals
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import (Complement, EmptySetClass, FiniteSet, Interval, RealsClass, Set, Union,
    finite_set)
from sympy_extras.solvers.isolation import isolate_real_roots
from sympy_extras.solvers.transcendental import merged_families, solve_complex_exponential

x = Symbol('x')
a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
#: values of the parameters
Values = dict[Symbol, TUnion[int, Expr]]


def _value(e: Basic) -> float:
    return float(N(as_expr(e), 30))


def _close(u: Expr, v: Expr) -> bool:
    return abs(_value(u) - _value(v)) < 1e-12


def _contains(s: Set, point: Expr) -> Optional[bool]:
    """Whether the real ``point`` is in ``s`` (parameters given values),
    numerically; ``None`` for a set which is not read here."""
    if isinstance(s, EmptySetClass):
        return False
    if isinstance(s, RealsClass):
        return True
    if isinstance(s, Union):
        found = [_contains(part, point) for part in s.args if isinstance(part, Set)]
        if True in found:
            return True
        return None if None in found else False
    if isinstance(s, FiniteSet):
        return any(_close(as_expr(e), point) for e in s.args)
    if isinstance(s, Interval):
        v, lo, hi = _value(point), _value(s.start), _value(s.end)
        return lo < v < hi or (v == lo and not s.left_open) or (v == hi and not s.right_open)
    if isinstance(s, Complement):
        first, second = s.args
        assert isinstance(first, Set) and isinstance(second, Set)
        inside, outside = _contains(first, point), _contains(second, point)
        if inside is None or outside is None:
            return None
        return inside and not outside
    if isinstance(s, ConditionSet):
        condition = s.condition
        if isinstance(condition, BooleanFalse):
            return False
        if isinstance(condition, BooleanTrue):
            return _contains(s.base_set, point)
        return None
    if isinstance(s, ImageSet) and len(s.variables) == 1:
        image = s.image
        assert isinstance(image, Expr)
        k = s.variables[0]
        q = as_expr(image.subs(k, Integer(0)))
        p = as_expr(image.subs(k, Integer(1))) - q
        ratio = (_value(point) - _value(q))/_value(p)
        if abs(ratio - round(ratio)) >= 1e-10:
            return False
        if s.base_sets == (Integers,):
            return True
        base = s.base_sets[0]
        if isinstance(base, Complement) and base.args[0] == Integers and isinstance(base.args[1], FiniteSet):
            return Integer(round(ratio)) not in base.args[1].args
        return None
    return None


def _points(s: Set) -> list[Expr]:
    """The points of the finite sets and of the images of the integers for
    k in -2..2, of a set without parameters."""
    if isinstance(s, Union):
        found: list[Expr] = []
        for part in s.args:
            assert isinstance(part, Set)
            found.extend(_points(part))
        return found
    if isinstance(s, FiniteSet):
        return [as_expr(e) for e in s.args]
    if isinstance(s, ConditionSet) and isinstance(s.condition, BooleanTrue):
        return _points(s.base_set)
    if isinstance(s, ImageSet) and len(s.variables) == 1:
        image = s.image
        assert isinstance(image, Expr)
        return [as_expr(image.subs(s.variables[0], Integer(n))) for n in range(-2, 3)]
    return []


def _roots(f: Expr, s: Set) -> bool:
    """Every point of ``_points(s)`` is a root of ``f`` (to 10**-20)."""
    for point in _points(s):
        assert (abs_(N(as_expr(f.subs(x, point)), 30)) < Rational(1, 10**20)) is true, (f, point)
    return True


def _at(result: Set, values: Values) -> Set:
    rule: dict[Basic, Basic] = {k: Integer(v) if isinstance(v, int) else v for k, v in values.items()}
    s = result.subs(rule)
    assert isinstance(s, Set)
    return s


def test_vanishing_slope_of_a_linear_argument() -> None:
    # sin(a*x) = 0 over the reals was the images pi*k/a alone: at a = 0 every real x is a solution
    result = solve(Eq(sin(a*x), 0), x, domain=Reals)
    assert _contains(_at(result, {a: 0}), Integer(1)) is True
    at_two = _at(result, {a: 2})
    assert _contains(at_two, pi/2) is True and _contains(at_two, Integer(1)) is False
    assert _roots(sin(2*x), at_two)
    # cos(a*x) = 1: every x at a = 0 too; cos(a*x) = 0 has no solution at a = 0
    result = solve(Eq(cos(a*x), 1), x, domain=Reals)
    assert _contains(_at(result, {a: 0}), Rational(1, 3)) is True
    result = solve(Eq(cos(a*x), 0), x, domain=Reals)
    assert _contains(_at(result, {a: 0}), Rational(1, 3)) is False
    assert _contains(_at(result, {a: 3}), pi/6) is True


def test_linear_combination_of_sine_and_cosine() -> None:
    # a*sin(x) + b*cos(x) = c was left unsolved (the half-angle substitution gave a condition on the
    # parameters at x = pi, and the solver of the kernel equation lost the cases b + c = 0)
    f = a*sin(x) + b*cos(x) - c
    result = solve(Eq(f, 0), x, domain=Reals)
    cases: list[tuple[Values, list[Expr], list[Expr]]] = [
        ({a: 3, b: 4, c: 5}, [atan(Rational(3, 4))], [Integer(0)]),
        ({a: 3, b: 4, c: 6}, [], [Integer(0), atan(Rational(3, 4))]),
        ({a: 0, b: 0, c: 0}, [Integer(1), pi], []),
        ({a: 0, b: 0, c: 1}, [], [Integer(1), pi]),
        ({a: 1, b: 1, c: -1}, [-pi/2, pi], [Integer(0)]),
        ({a: 0, b: 1, c: -1}, [pi, -pi], [Integer(1)]),
        ({a: 1, b: 0, c: 1}, [pi/2], [-pi/2]),
    ]
    for values, inside, outside in cases:
        at = _at(result, values)
        for point in inside:
            assert _contains(at, point) is True, (values, point, at)
        for point in outside:
            assert _contains(at, point) is False, (values, point, at)
        g = f.subs({k: Integer(v) if isinstance(v, int) else v for k, v in values.items()})
        assert isinstance(g, Expr)
        assert _roots(g, at)


def test_power_of_one_trigonometric_function_with_a_parameter() -> None:
    # sin(x)**2 = a was left unsolved; through tan(x/2) its quartic lost pi/2 + pi*k at a = 1
    result = solve(Eq(sin(x)**2, a), x, domain=Reals)
    at_one = _at(result, {a: 1})
    assert _contains(at_one, pi/2) is True and _contains(at_one, -pi/2) is True
    at_quarter = _at(result, {a: Rational(1, 4)})
    for point in (pi/6, -pi/6, 5*pi/6, 7*pi/6):
        assert _contains(at_quarter, point) is True
    assert _roots(sin(x)**2 - Rational(1, 4), at_quarter)
    assert _contains(_at(result, {a: 2}), pi/2) is False
    assert _contains(_at(result, {a: -1}), pi/2) is False


def test_sine_of_a_constant_by_its_inverse() -> None:
    # exp(sin(x)) = 2 gave 2*atan((1 - sqrt(1 - log(2)**2))/log(2)) for asin(log(2))
    from sympy_extras.functions import asin
    result = solve(Eq(exp(sin(x)), 2), x, domain=Reals)
    assert result.has(asin(log(2)))
    assert _contains(result, pi - asin(log(2))) is True
    assert _roots(exp(sin(x)) - 2, result)
    # sin(x) = a by asin(a), as before
    result = solve(Eq(sin(x), a), x, domain=Reals)
    assert result.has(asin(a))
    assert _contains(_at(result, {a: Rational(1, 2)}), 5*pi/6) is True
    assert _contains(_at(result, {a: 2}), pi/2) is False
    assert _contains(_at(result, {a: sqrt(2)/2}), pi/4) is True


def _natural_images(s: Set) -> list[tuple[ImageSet, int]]:
    """The images of the natural numbers in ``s`` and their first index."""
    found: list[tuple[ImageSet, int]] = []
    for part in (s.args if isinstance(s, Union) else (s,)):
        if isinstance(part, ImageSet) and part.base_sets in ((Naturals,), (Naturals0,)):
            found.append((part, 1 if part.base_sets == (Naturals,) else 0))
    return found


def test_family_of_the_integers_where_the_values_are_defined() -> None:
    # sin(exp(x)) = 0 was left unsolved: exp(x) = pi*k has a real solution for k > 0 only
    f = sin(exp(x))
    result = solve(Eq(f, 0), x, domain=Reals)
    images = _natural_images(result)
    assert len(images) == 2
    values: list[float] = []
    for image_set_, first in images:
        image = image_set_.image
        assert isinstance(image, Expr)
        for n in range(first, first + 4):
            point = as_expr(image.subs(image_set_.variables[0], Integer(n)))
            assert (abs_(N(as_expr(f.subs(x, point)), 30)) < Rational(1, 10**20)) is true
            values.append(_value(point))
    # the solutions log(pi), log(2*pi), ..., log(8*pi) all come, once each
    expected = [float(N(as_expr(log(Integer(m)*pi)), 20)) for m in range(1, 9)]
    assert sorted(round(v, 9) for v in values) == sorted(round(v, 9) for v in expected)
    # sin(x**2) = 0: the condition of the family -sqrt(2*pi*k) was -oo < -sqrt(2)*sqrt(k)*sqrt(pi) < oo,
    # no condition for a number which is not real; it is k >= 0
    result = solve(Eq(sin(x**2), 0), x, domain=Reals)
    assert len(_natural_images(result)) == 4 and not result.has(oo)


def _complex_value(e: Expr) -> complex:
    z = reliable_complex(e, 30)
    assert z is not None, e
    return z


def _complex_contains(s: Set, point: Expr) -> bool:
    """Whether the complex point is one of the images ``p*n + q`` of the
    integers (or a member of a finite set) of ``s``, numerically."""
    z = _complex_value(point)
    for part in (s.args if isinstance(s, Union) else (s,)):
        if isinstance(part, FiniteSet) and any(abs(_complex_value(as_expr(e)) - z) < 1e-12 for e in part.args):
            return True
        if isinstance(part, ImageSet) and part.base_sets == (Integers,) and len(part.variables) == 1:
            image = part.image
            assert isinstance(image, Expr)
            n = part.variables[0]
            q = _complex_value(as_expr(image.subs(n, Integer(0))))
            p = _complex_value(as_expr(image.subs(n, Integer(1)))) - q
            if abs(p) < 1e-14:
                continue
            ratio = (z - q)/p
            if abs(ratio.imag) < 1e-10 and abs(ratio.real - round(ratio.real)) < 1e-10:
                return True
    return False


def _complex_roots(f: Expr, s: Set) -> None:
    for part in (s.args if isinstance(s, Union) else (s,)):
        assert isinstance(part, (ImageSet, FiniteSet)), part
    for point in _points(s):
        value = reliable_complex(as_expr(f.subs(x, point)), 30)
        assert value is not None and abs(value) < 1e-20, (f, point, value)


def test_complex_sums_of_trigonometric_functions() -> None:
    # over the complex numbers solveset left these unsolved: the trigonometric functions of a sum are not
    # rewritten as exponentials there (solve_complex_exponential, for the hook in solveset)
    cases: list[tuple[Expr, list[Expr]]] = [
        (sin(x) + cos(x) - 1, [Integer(0), pi/2, 2*pi]),
        (sin(x) - cos(x), [pi/4, -3*pi/4, 5*pi/4]),
        (cos(x) - cos(2*x), [Integer(0), 2*pi/3, -2*pi/3]),
        (sin(x)*cos(x) - Rational(1, 4), [pi/12, 5*pi/12, 13*pi/12]),
        (sin(x)**2 + 1, [I*asinh(Integer(1)), pi - I*asinh(Integer(1)), -I*asinh(Integer(1)), pi + I*asinh(Integer(1))]),
        (tan(x) - sin(x), [Integer(0), pi]),
    ]
    for f, inside in cases:
        found = solve_complex_exponential(f, x)
        assert found is not None, f
        _complex_roots(f, found)
        for point in inside:
            assert _complex_contains(found, point), (f, point)
    # poles are no solutions: tan(x) = sin(x) holds nowhere where cos(x) = 0
    found = solve_complex_exponential(tan(x) - sin(x), x)
    assert found is not None and not _complex_contains(found, pi/2)
    # sinh(x) = cosh(x) has no complex solution (exp(-x) is never 0)
    assert solve_complex_exponential(sinh(x) - cosh(x), x) == EmptySet


def test_complex_lambert_sum() -> None:
    # exp(x) = x + 2 over the complex numbers: -2 - W_n(-exp(-2)) for every branch n (was unsolved)
    f = exp(x) - x - 2
    found = solve_complex_exponential(f, x)
    assert isinstance(found, ImageSet)
    image = found.image
    assert isinstance(image, Expr)
    for n in range(-3, 4):
        point = as_expr(image.subs(found.variables[0], Integer(n)))
        value = reliable_complex(as_expr(f.subs(x, point)), 30)
        assert value is not None and abs(value) < 1e-20
    # the two real roots are those of the branches 0 and -1
    for n in (0, -1):
        point = as_expr(image.subs(found.variables[0], Integer(n)))
        real = -2 - lambertw(-exp(Integer(-2)), Integer(n))
        assert abs(_complex_value(point) - _complex_value(real)) < 1e-20


def test_exponentials_of_several_bases() -> None:
    # 4**x + 6**x = 9**x and 2**x = 3**(x - 1) were left unsolved: divided by 9**x (by 3**x), they are
    # polynomials in (2/3)**x
    result = solve(Eq(4**x + 6**x, 9**x), x, domain=Reals)
    root = log((sqrt(5) - 1)/2)/log(Rational(2, 3))
    assert isinstance(result, FiniteSet) and len(result.args) == 1 and _close(as_expr(result.args[0]), root)
    result = solve(Eq(2**x, 3**(x - 1)), x, domain=Reals)
    assert isinstance(result, FiniteSet) and len(result.args) == 1
    assert _close(as_expr(result.args[0]), log(Integer(3))/log(Rational(3, 2)))
    result = solve(4**x + 6**x > 9**x, x, domain=Reals)
    assert isinstance(result, Interval) and result.start == -oo and _close(result.end, root)
    assert solve(Eq(2**x + 3**x, 2*6**(x/2)), x, domain=Reals) == finite_set(Integer(0))


def test_no_real_root_of_an_exponential_sum() -> None:
    # 2**x - 3**x = 1 has no real root; the isolation gave up on the derivatives, which keep two
    # exponentials each (f' - log(3)*f, the derivative of f/3**x, has one term fewer)
    assert isolate_real_roots(2**x - 3**x - 1, x) == []
    assert solve(Eq(2**x - 3**x, 1), x, domain=Reals) == EmptySet
    # exp(x/2) > x everywhere: one of the two equations of exp(x) = x**2
    assert solve(Eq(x, exp(x/2)), x, domain=Reals) == EmptySet


def test_decided_once_rewritten() -> None:
    # sinh(x) = cosh(x) is -exp(-x) = 0, false: it was left unsolved
    assert solve(Eq(sinh(x), cosh(x)), x, domain=Reals) == EmptySet
    assert solve(Eq(cosh(x)**2 - sinh(x)**2, 1), x, domain=Reals) == Reals


def test_zeros_of_a_quotient() -> None:
    # sin(x)/x = 0 was left unsolved: pi*k for k != 0
    result = solve(Eq(sin(x)/x, 0), x, domain=Reals)
    for point in (pi, -pi, 2*pi, -3*pi):
        assert _contains(result, point) is True, point
    assert _contains(result, Integer(0)) is False and _contains(result, Integer(1)) is False
    result = solve(Eq(sin(x)/(x - pi), 0), x, domain=Reals)
    assert _contains(result, pi) is False and _contains(result, Integer(0)) is True
    assert _contains(result, -pi) is True
    result = solve(Eq(x*sin(x), 0), x, domain=Reals)
    assert _contains(result, Integer(0)) is True and _contains(result, pi) is True
    # 0 is in the family pi*k: one family
    assert isinstance(solve(Eq(2*x*sin(x), 0), x, domain=Reals), ImageSet)


def test_constant_function_on_its_domain() -> None:
    # asin(x) + acos(x) = pi/2 was left unsolved: the derivative is zero, the sum is pi/2 on [-1, 1]
    assert solve(Eq(asin(x) + acos(x), pi/2), x, domain=Reals) == Interval(-1, 1)
    assert solve(Eq(asin(x) + acos(x), 1), x, domain=Reals) == EmptySet
    assert solve(Eq(atan(x) + atan(1/x), pi/2), x, domain=Reals) == Interval(0, oo, True, True)


def test_power_with_a_base_parameter() -> None:
    # a**x = b over the reals was left unsolved: the cases of the sign of a
    result = solve(Eq(a**x, b), x, domain=Reals)
    assert _contains(_at(result, {a: 2, b: 8}), Integer(3)) is True
    assert _contains(_at(result, {a: Rational(1, 2), b: 4}), Integer(-2)) is True
    assert _at(result, {a: 2, b: -8}) == EmptySet
    assert _at(result, {a: 1, b: 1}) == Reals
    assert _at(result, {a: 1, b: 2}) == EmptySet
    assert _at(result, {a: 0, b: 0}) == Interval(0, oo, True, True)
    assert _at(result, {a: 0, b: 1}) == finite_set(Integer(0))
    even, odd = _at(result, {a: -1, b: 1}), _at(result, {a: -1, b: -1})
    assert _contains(even, Integer(-4)) is True and _contains(even, Integer(3)) is False
    assert _contains(odd, Integer(-3)) is True and _contains(odd, Integer(2)) is False
    # (-2)**x = 4 at x = 2 and (-2)**x = -8 at x = 3, an integer x only: the condition on the integer
    cases: list[tuple[Values, int, bool]] = [({a: -2, b: 4}, 2, True), ({a: -2, b: -8}, 3, True),
                                             ({a: -2, b: 8}, 3, False)]
    for values, point, integral in cases:
        at = _at(result, values)
        if isinstance(at, ConditionSet):
            assert isinstance(at.base_set, FiniteSet)
            assert _close(as_expr(at.base_set.args[0]), Integer(point))
            condition = at.condition
            assert isinstance(condition, Basic) and condition.args[1] == Integers
            ratio = _value(as_expr(condition.args[0]))
            assert (abs(ratio - round(ratio)) < 1e-12) is integral
        else:
            # (the condition decided since the noon round, task ST: log(4)/(2*log(2)) is the integer 1,
            # log(8)/(2*log(2)) is 3/2)
            if integral:
                assert isinstance(at, FiniteSet) and _close(as_expr(at.args[0]), Integer(point))
            else:
                assert at == EmptySet


def test_lambert_with_a_parameter() -> None:
    # x*exp(x) = a was the real members of the images LambertW(a, n): the branches 0 and -1 by cases
    result = solve(Eq(x*exp(x), a), x, domain=Reals)
    assert _at(result, {a: Rational(-1, 4)}) == finite_set(lambertw(Rational(-1, 4)),
                                                           lambertw(Rational(-1, 4), Integer(-1)))
    assert _at(result, {a: 1}) == finite_set(lambertw(Integer(1)))
    assert _at(result, {a: -1}) == EmptySet
    assert _at(result, {a: -exp(Integer(-1))}) == finite_set(Integer(-1))


def test_families_merged() -> None:
    # 2*pi*k and 2*pi*k + pi are pi*k
    k = Symbol('k', integer=True)
    from sympy_extras.core import Tuple
    from sympy_extras.sets import image_set, union
    assert merged_families(union(image_set(Tuple(k), 2*k*pi, Integers), image_set(Tuple(k), 2*k*pi + pi, Integers))) \
        == image_set(Tuple(k), k*pi, Integers)
    result = solve(Eq(tan(x), sin(x)), x, domain=Reals)
    assert isinstance(result, ImageSet) and _contains(result, pi) is True and _contains(result, pi/2) is False
    result = solve(Eq(sin(x)**4 + cos(x)**4, Rational(1, 2)), x, domain=Reals)
    assert isinstance(result, ImageSet) and _contains(result, 3*pi/4) is True
    assert _roots(sin(x)**4 + cos(x)**4 - Rational(1, 2), result)


def test_hyperbolic_function_with_a_parameter() -> None:
    # sinh(x) = a was log(a + sqrt(a**2 + 1)) under a + sqrt(a**2 + 1) > 0, cosh(x) = a two logarithms
    # under conditions with square roots
    assert solve(Eq(sinh(x), a), x, domain=Reals) == finite_set(asinh(a))
    result = solve(Eq(cosh(x), a), x, domain=Reals)
    assert isinstance(result, ConditionSet) and result.base_set == finite_set(acosh(a), -acosh(a))
    assert _at(result, {a: 2}) == finite_set(acosh(Integer(2)), -acosh(Integer(2)))
    assert _at(result, {a: 0}) == EmptySet
    result = solve(Eq(tanh(x), a), x, domain=Reals)
    assert _at(result, {a: 2}) == EmptySet and _contains(_at(result, {a: Rational(1, 2)}), log(sqrt(3))) is True


def test_logarithm_of_both_sides() -> None:
    # x**log(x) = x**2 and x**x = x**2 were left unsolved (the powers are defined at x > 0)
    assert solve(Eq(x**log(x), x**2), x, domain=Reals) == finite_set(Integer(1), exp(Integer(2)))
    assert solve(Eq(x**x, x**2), x, domain=Reals) == finite_set(Integer(1), Integer(2))
    # and as a difference equal to zero
    assert solve(Eq(x**log(x) - x**2, 0), x, domain=Reals) == finite_set(Integer(1), exp(Integer(2)))


def test_even_power_by_lambert() -> None:
    # the negative root of 2**x = x**2 was a numerical root: -2*LambertW(log(2)/2)/log(2)
    result = solve(Eq(2**x, x**2), x, domain=Reals)
    assert isinstance(result, FiniteSet) and len(result.args) == 3
    assert _contains(result, -2*lambertw(log(Integer(2))/2)/log(Integer(2))) is True
    assert _contains(result, Integer(4)) is True and _contains(result, Integer(2)) is True
    assert all(as_expr(e).is_number and as_expr(e).free_symbols == set() and not
               type(e).__name__.startswith('Transcendental') for e in result.args)
    assert solve(Eq(exp(x), x**2), x, domain=Reals) == finite_set(-2*lambertw(Rational(1, 2)))
    assert solve(Eq(2**x - x**2, 0), x, domain=Reals) == result


def test_inverse_trigonometric_in_closed_form() -> None:
    # atan(x) + atan(2*x) = pi/4 and asin(2*x) = acos(x) were numerical roots
    assert solve(Eq(atan(x) + atan(2*x), pi/4), x, domain=Reals) == finite_set((sqrt(17) - 3)/4)
    assert solve(Eq(asin(2*x), acos(x)), x, domain=Reals) == finite_set(sqrt(5)/5)
    # 2*atan(x) = asin(x) at -1, 0, 1 only; asin(x) = acos(x) at sqrt(2)/2 (not at -sqrt(2)/2, where
    # the difference is -pi)
    assert solve(Eq(2*atan(x), asin(x)), x, domain=Reals) == finite_set(Integer(-1), Integer(0), Integer(1))
    assert solve(Eq(asin(x), acos(x)), x, domain=Reals) == finite_set(sqrt(2)/2)


def test_constant_exponentials_choose_no_kernel() -> None:
    # (found by task IN) a constant exp(...) or log(...) among the relations made _composed take the powers
    # of x for kernels, which looped until the time limit: 42-72 s each, now about a second
    import time
    from sympy_extras.settings import settings
    start = time.perf_counter()
    assert solve(log(x**2) < 2, x, domain=Reals) == Union(Interval(0, exp(Integer(1)), True, True),
                                                          Interval(-exp(Integer(1)), 0, True, True))
    assert solve(exp(-x**2) > Rational(1, 2), x, domain=Reals) == Interval(-sqrt(log(Integer(2))),
                                                                          sqrt(log(Integer(2))), True, True)
    assert time.perf_counter() - start < 10*settings.time_scale


def test_lambert_roots_of_two_to_the_sine_written_exactly() -> None:
    # (coordinator follow-up, test_known_bugs_solving.py::test_equations_in_the_cosine) 2**t = t + 1 has the roots
    # 0 and 1; the Lambert route gave -1 - LambertW(-log(2)/2, -1)/log(2) for 1, and the solutions of
    # 2**sin(x) = sin(x) + 1 had undecided conditions; LambertW(-log(2)/2, -1) is -2*log(2) exactly
    from sympy_extras.core import Tuple
    from sympy_extras.sets import image_set
    from sympy_extras.solvers.solveset import solveset
    from sympy_extras.solvers.transcendental import solve_transcendental
    t = Symbol('t')
    assert solve_transcendental(Eq(2**t, t + 1), t) == finite_set(Integer(0), Integer(1))
    found = solveset(Eq(2**sin(x), sin(x) + 1), x, Reals)
    assert found.contains(Integer(0)) is true and found.contains(pi/2) is true
    assert found.contains(Integer(1)) is not true
    # an image p*k + q of the integers decides its numbers (it was Contains(0, ImageSet(...)))
    k = Symbol('k', integer=True)
    family = image_set(Tuple(k), 2*k*pi + pi/2, Integers)
    assert family.contains(pi/2) is true and family.contains(-3*pi/2) is true
    assert family.contains(Integer(0)) is not true


def test_signs_of_lambert_roots_proved() -> None:
    # (coordinator follow-up, sweep v216-v311, V264) x**(6/5) = (6/5)**x over the reals was
    # Intersection({...LambertW...}, Interval(0, oo)): the signs of the values of Lambert's function are now
    # proved by interval arithmetic on enclosures checked by the sign of t*exp(t) - z; 6/5 is exact
    from sympy_extras.solvers.solveset import solveset
    base = Rational(6, 5)
    found = solveset(Eq(x**base - base**x, 0), x, Reals)
    assert isinstance(found, FiniteSet) and len(found.args) == 2 and Rational(6, 5) in found.args
    other = [as_expr(e) for e in found.args if e != Rational(6, 5)][0]
    assert abs(_value(other) - 19.5763172597577) < 1e-12
    assert abs(_value(other**base - base**other)) < 1e-20
