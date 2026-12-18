"""The native ask, refine, simplify and resolve on objects of the core,
checked against hand computations (the SymPy faces are tested in
test_ask.py, test_refine.py and test_resolve.py)."""
from __future__ import annotations

from sympy_extras.core import Eq, Integer, Ne, Q, Rational, Symbol, mod, pi, sqrt
from sympy_extras.core.logic import BooleanTrue, and_
from sympy_extras.core.relational import Gt, Relational
from sympy_extras.functions import abs_, atan, atan2, exp, floor, log, max_, piecewise, sign, sin
from sympy_extras.sets import Complexes, Integers, Interval, Reals
from sympy_extras.assumptions.facts import Facts, element
from sympy_extras.assumptions.quantifiers import Exists, ForAll
from sympy_extras.assumptions.ask import _clearly_not_zero, _linear_ask, ask
from sympy_extras.assumptions.refine import _Refiner, refine, simplify
from sympy_extras.assumptions.resolve import resolve

x, y, n = Symbol('x'), Symbol('y'), Symbol('n')


def test_native_ask() -> None:
    assert ask(x**3 > 0, x > 0) is True and ask(x*y > 0, (x > 0) & (y < 0)) is False
    # the decomposition: (x - 1)**2 >= 0, and x > 1 under x > 2
    assert ask(x**2 - 2*x + 1 >= 0, x > 0) is True and ask(x > 1, x > 2) is True and ask(x > 3, x > 2) is None
    assert ask(x**2 >= 0) is None and ask(x**2 >= 0, domain=Reals) is True
    assert ask(element(x + 1, Integers), element(x, Integers)) is True
    assert ask(element(x, Interval(0, 1)), (x > Rational(1, 4)) & (x < Rational(1, 2))) is True
    assert ask(Q.positive(x), Eq(x, 3)) is True
    # the reality of roots and logarithms is decided by the signs of the arguments
    assert ask(element(sqrt(x - 2), Reals), x > 3) is True and ask(element(sqrt(x - 2), Reals), x < 1) is False
    assert ask(element(log(x), Reals), x < 0) is False
    # calculus, and the structure theorem
    assert ask(sin(x) > 0, (x > 0) & (x < pi)) is True and ask(exp(x) > 1 + x, x > 0) is True
    assert ask(Eq(4*atan(Rational(1, 5)) - atan(Rational(1, 239)), pi/4)) is True
    assert ask(ForAll(x, x**2 + 2*x*y + y**2 >= 0), domain=Reals) is True
    assert ask(Exists(y, y**2 < x), x > 0) is True


def test_native_ask_helpers() -> None:
    assert _linear_ask(x + y < 3, and_(x < 1, y < 1), [x, y]) is True
    assert _linear_ask(x**2 + y < 3, and_(x < 1, y < 1), [x, y]) is None
    assert _clearly_not_zero(log(x) - 1, Facts([x > 0])) is True
    assert _clearly_not_zero(log(x**2) - 2*log(x), Facts([x > 0])) is False


def test_native_refine() -> None:
    assert refine(abs_(x - 1) + sqrt(x**2), x > 2) == 2*x - 1
    assert refine(sqrt(x**2 - 2*x + 1), x > 1) == x - 1
    assert refine(sign(x*y), (x > 0) & (y < 0)) == Integer(-1)
    assert refine(max_(x, x**2), (x > 0) & (x < 1)) == x
    assert refine(floor(n + 1), element(n, Integers)) == n + 1
    assert refine(atan2(y, x - 1), x > 1) == atan(y/(x - 1))
    assert refine(mod(n**2 + n, 2), element(n, Integers)) == Integer(0)
    assert refine(piecewise((x, x > 0), (-x, True)), x < -1) == -x
    # Booleans: decided atom by atom, the rest kept
    assert refine((x > 0) & (y > 0), x > 1) == Gt(y, 0)
    assert isinstance(refine(x*y > 0, (x > 0) & (y > 0)), BooleanTrue)
    assert isinstance(refine(ForAll(y, y**2 + x > 0), x > 0), BooleanTrue)
    # the dummies carry the facts as assumptions of the core
    d = _Refiner(Facts([x > 0])).dummy_for(x)
    assert d is not None and d.is_positive is True


def test_native_simplify() -> None:
    assert simplify((x**2 - 1)/(x - 1), x > 1) == x + 1
    assert simplify(log(x) + log(y), (x > 0) & (y > 0)) == log(x*y)
    assert simplify(Eq(x**2, 1), x > 0) == Eq(x, 1)
    assert simplify(atan(x) + atan(1/x), x > 0) == pi/2
    assert simplify(x + Integer(0), ratio=1) == x


def test_native_resolve() -> None:
    b, c = Symbol('b'), Symbol('c')
    assert resolve(ForAll(x, x**2 + b*x + c > 0)) == (b**2 < 4*c)
    assert isinstance(resolve(ForAll(x, Exists(y, y > x))), BooleanTrue)
    assert resolve(Exists(y, Eq(x**2 + y**2, 1))) == and_(x >= -1, x <= 1)
    assert str(resolve(Exists(x, Eq(2*x, y)), domain=Integers)) == 'Eq(Mod(y, 2), 0)'
    assert str(resolve(Exists(x, Eq(Symbol('a')*x, 1)), domain=Complexes)) == 'Ne(a, 0)'
    assert resolve(x > 2, assumptions=x > 1) == Gt(x, 2)


def test_native_simplification_of_a_relation() -> None:
    # SymPy's Relational._eval_simplify, ported (simplify_boolean_of_core
    # sent every relation to SymPy): solved for its symbol when linear,
    # the coefficients made coprime, decided when the sides are numbers
    from sympy_extras.assumptions.refine import simplify_relational
    from sympy_extras.core.logic import false
    from sympy_extras.core.relational import Lt
    a, p = Symbol('a'), Symbol('p')
    assert simplify_relational(Lt(2*a, 1), 1.7, False, False, True) == Lt(a, Rational(1, 2))
    assert simplify_relational(Eq(2*p, 1), 1.7, False, False, True) == Eq(p, Rational(1, 2))
    assert simplify_relational(Lt(3*x + 6*y, 3), 1.7, False, False, True) == Lt(x + 2*y, 1)
    assert simplify_relational(Lt(x**2 + 1, x**2), 1.7, False, False, True) is false
    # an unchanged relation stays as it is
    assert simplify_relational(Lt(sin(x), 0), 1.7, False, False, True) == Lt(sin(x), 0)


def test_simplification_of_a_relation_with_a_coefficient_of_unknown_sign() -> None:
    # r*y**2 > 0 was false for an imaginary y (it holds for r < 0), and
    # I*r*y > 0 was r > 0 (also SymPy's simplify), false for y = I
    from sympy_extras.assumptions.refine import simplify_relational
    from sympy_extras.core import I
    from sympy_extras.core.logic import false, true
    r, q, w = Symbol('r', real=True), Symbol('q', real=True), Symbol('w', imaginary=True)
    for relation in (r*w**2 > 0, I*r*w > 0, r*w**2 + 3 > 0, I*r*w + 2 <= 0, r**2*w**2 + r*w**2 < 3, I*r*w + I*q*w > 0,
                     2*r*w**2 + 4*q*w**2 < 6, Eq(r*w, 0), Eq(r*w + w, 0), Ne(2*r*w, 4*w)):
        assert isinstance(relation, Relational)
        found = simplify_relational(relation, 1.7, False, False, True)
        for value in (-2, -1, 0, 1, 2):
            for other in (I, -I, 2*I):
                rule = {r: Integer(value), q: Integer(1), w: other}
                assert relation.subs(rule) in (true, false) and found.subs(rule) == relation.subs(rule), (relation, found, rule)
    # an equation needs only a coefficient which is not zero
    assert simplify_relational(Eq(r*w, 0), 1.7, False, False, True) == Eq(r, 0)


def test_real_and_imaginary_parts() -> None:
    # sympy-extras#74: relations of complex variables decided by their real
    # and imaginary parts in real variables; every answer here was None,
    # and the undecided ones must stay None (checked at sample points in
    # the comments)
    from sympy_extras.functions import im, re
    z, w = Symbol('z'), Symbol('w')
    A = re(z)*im(z) > pi/2
    assert ask(Ne(log(exp(z**2)), z**2), A) is True
    assert ask(Eq(log(exp(z**2)), z**2), re(z)*im(z) < -pi/2) is False
    # re(z)*im(z) = pi/2 gives Im(z**2) = pi, where log(exp(z**2)) = z**2
    assert ask(Eq(log(exp(z**2)), z**2), re(z)*im(z) >= pi/2) is None
    # z = 1/2 + I/2: Im(z**2) = 1/2 and log(exp(z**2)) = z**2
    assert ask(Eq(log(exp(z**2)), z**2), re(z)*im(z) < pi/4) is None
    assert ask(Q.real(z), (re(z) > 0) & (im(z) > 1)) is False
    assert ask(Q.real(z), (re(z) > 0) & (im(z) >= 0)) is None     # z = 1
    assert ask(Q.real(z), re(z) > 0) is None                      # im(z) may be infinite
    assert ask(Eq(z**2, -1), (re(z) > 0) & (im(z) > 0)) is False
    assert ask(Eq(z**2, -1), (re(z) >= 0) & (im(z) > 0)) is None  # z = I
    assert ask(Eq(abs_(z), 1), re(z)**2 + im(z)**2 < Rational(1, 2)) is False
    assert ask(Eq(z*w, 1), (re(z) > 0) & (im(z) > 0)) is None     # w = 1/z


def test_issue_74_native() -> None:
    # sympy-extras#74: the reports on the SymPy face, here on the core
    from sympy_extras.core.logic import not_, or_
    from sympy_extras.functions import im, re, tan
    z = Symbol('z')
    # (1) the variables of an inequality met only inside re, im, Abs,
    # arg, conjugate are not real: z = 2 + I satisfies re(z)*im(z) > pi/2
    # and log(exp(z**2)) - z**2 is -2*I*pi there
    A = re(z)*im(z) > pi/2
    # and the two answers None before are False: the imaginary part of
    # z**2 is 2*re(z)*im(z) > pi, that of log(exp(z**2)) is in (-pi, pi]
    assert ask(Eq(log(exp(z**2)), z**2), A) is False
    assert ask(Q.real(z), A) is False and ask(Eq(im(z), 0), A) is False
    # the facts themselves, for each of the five functions: no variable under them is made real
    # (z = 2*I has arg(z) > 1, z = -I has im(conjugate(z)) > 0), the ones outside are
    from sympy_extras.functions import arg, conjugate
    for hidden in (A, arg(z) > 1, im(conjugate(z)) > 0, abs_(z) < 1):
        assert Facts(hidden).real == set(), hidden
        assert ask(Q.real(z), hidden) is not True, hidden
    assert Facts(x + abs_(z) > 0).real == {x}
    assert ask(Q.real(x), x + abs_(z) > 0) is True and ask(Q.real(z), x + abs_(z) > 0) is None
    assert ask(Q.real(z), abs_(z) < 1) is None
    assert ask(Q.real(x), x*y > 0) is True                # x appears algebraically
    # (2) p | ~p with a membership
    assert ask(or_(element(x, Reals), not_(element(x, Reals)))) is True
    assert ask(or_(element(x, Integers), not_(element(x, Integers)))) is True
    # (3) a product is zero when a factor is, also for complex factors,
    # and that does not make the factors real (x = I, y = 0)
    assert ask(Eq(x, 0) | Eq(y, 0), Eq(x*y, 0)) is True
    assert ask(element(x, Reals), Eq(x*y, 0)) is None
    # (5) poles and infinities are not real numbers
    xe = Symbol('xe', extended_real=True)
    assert ask(element(1/x, Reals), element(x, Reals)) is None
    assert ask(element(x**-2, Reals), element(x, Reals)) is None
    assert ask(element(tan(x), Reals), element(x, Reals)) is None
    assert ask(element(abs_(1/x), Reals), element(x, Reals)) is None
    assert ask(element(xe, Reals)) is None
    assert ask(element(1/x, Reals), element(x, Reals) & (x > 0)) is True
    assert ask(element(tan(x), Reals), (x > 0) & (x < 1)) is True
    assert ask(element(x**2, Reals), element(x, Reals)) is True
    assert ask(element(abs_(x), Reals), element(x, Reals)) is True


def test_an_inequality_whose_difference_is_a_number_needs_real_sides() -> None:
    from sympy_extras.core.relational import Le, Lt
    z = Symbol('z')
    # x <= x + 5 was True for a complex x (its difference -5 is negative), but an inequality states that its
    # sides are real: x = I does not satisfy it
    assert ask(Le(x, x + 5)) is None and ask(Lt(z, z + 5), Q.nonzero(y)) is None
    assert ask(and_(z > -1, Le(x, x + 5)), z > 0) is None
    # with real sides it holds
    assert ask(Le(x, x + 5), element(x, Reals)) is True and ask(Le(x, x + 5), x > 0) is True
    assert ask(and_(z > -1, Le(x, x + 5)), and_(z > 0, x < 3)) is True
    assert ask(abs_(z) >= 0) is True
