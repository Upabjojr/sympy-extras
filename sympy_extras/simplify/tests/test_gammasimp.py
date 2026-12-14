"""Oracle tests of gammasimp and combsimp against SymPy."""
import random

import sympy

from sympy_extras.interop import expr_from_sympy, to_sympy
from sympy_extras.simplify.gammasimp import combsimp, gammasimp

s = sympy
x, y = s.symbols('x y')
n, k = s.symbols('n k', integer=True)


def _ours(f: object, e: sympy.Expr) -> str:
    assert f is gammasimp or f is combsimp
    result = gammasimp(expr_from_sympy(e)) if f is gammasimp else combsimp(expr_from_sympy(e))
    return str(to_sympy(result, evaluate=False))


def test_gammasimp_identities() -> None:
    cases: list[sympy.Expr] = [
        s.gamma(x) / s.gamma(x - 3), s.gamma(x) * s.gamma(1 - x), s.gamma(x) * s.gamma(x + s.S.Half) / s.gamma(2 * x),
        s.gamma(x) * s.gamma(x + s.Rational(1, 3)) * s.gamma(x + s.Rational(2, 3)), s.gamma(s.Rational(7, 3)),
        x * s.gamma(x) / s.gamma(x + 1), s.beta(x, y), s.rf(x, 3) * s.gamma(x), s.gamma(x) * s.gamma(-x),
        s.exp(s.gamma(x + 1) / s.gamma(x)), (s.gamma(x + 2) - s.gamma(x)) / s.gamma(x)]
    for e in cases:
        assert _ours(gammasimp, e) == str(s.gammasimp(e)), e


def test_combsimp_identities() -> None:
    cases: list[sympy.Expr] = [
        s.factorial(n) / s.factorial(n - 3), s.binomial(n + 1, k + 1) / s.binomial(n, k),
        s.factorial(n + k) / (s.factorial(n) * s.factorial(k)), s.rf(n, 3) / s.factorial(n + 2),
        s.ff(n, k) / s.factorial(n), s.factorial(2 * n) / s.factorial(n)**2, s.binomial(n, k) / s.binomial(n, k - 1),
        s.gamma(x + 1) / s.gamma(x)]
    for e in cases:
        assert _ours(combsimp, e) == str(s.combsimp(e)), e


def test_gammasimp_random_products() -> None:
    rng = random.Random(1)
    shifts = [-2, -1, 0, 1, 2, s.S.Half, -s.S.Half, s.Rational(1, 3)]
    for _ in range(15):
        e: sympy.Expr = s.S.One
        for _ in range(rng.randint(2, 4)):
            e *= s.gamma(rng.choice([x, y, 2 * x, x + y]) + rng.choice(shifts))**rng.choice([1, -1, 2])
        assert _ours(gammasimp, e) == str(s.gammasimp(e)), e


def test_gammasimp_fractional_shift_differing_by_integers() -> None:
    # issue #25: SymPy leaves gamma(n + 3/2)/gamma(n + 1/2); it is n + 1/2
    from sympy_extras.core import Rational, Symbol
    from sympy_extras.functions import gamma
    m, z = Symbol('m', integer=True, nonnegative=True), Symbol('z')
    assert str(gammasimp(gamma(m + Rational(3, 2))/gamma(m + Rational(1, 2)))) == '(2*m + 1)/2'
    assert str(gammasimp(gamma(m + Rational(5, 4))/gamma(m + Rational(1, 4)))) == '(4*m + 1)/4'
    assert str(combsimp(gamma(z + Rational(7, 2))/gamma(z - Rational(3, 2)))) == \
        '(2*z - 3)*(2*z - 1)*(2*z + 1)*(2*z + 3)*(2*z + 5)/32'
    # a single gamma function is not rewritten
    assert gammasimp(gamma(z - Rational(1, 2))) == gamma(z - Rational(1, 2))


def test_rising_factorial_of_a_general_k_has_no_reflected_branch() -> None:
    # sympy/sympy#31275, V230: (-1)**k*gamma(1 - x)/gamma(1 - x - k) is rf(x, k) at the integers k
    # only; SymPy's rewrite gives it as the branch x <= 0 for every k
    import mpmath
    from sympy_extras.core import Rational, Symbol
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import RisingFactorial, FallingFactorial, binomial, ff, gamma, rf
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.functions.special.gamma_functions import Gamma
    z, n, k = Symbol('x'), Symbol('n'), Symbol('k')
    result = gammasimp(rf(z + n, k)*binomial(n, k))
    assert not result.has(Piecewise)
    assert result == gamma(n + 1)*gamma(k + n + z)/(gamma(k + 1)*gamma(n + z)*gamma(-k + n + 1))
    values = {z: Rational(-33, 10), n: Rational(11, 10), k: Rational(1, 2)}
    expected = mpmath.rf(-2.2, 0.5)*mpmath.binomial(1.1, 0.5)   # -1.5067...
    assert abs(to_complex(result.subs(values)) - complex(expected)) < 1e-12
    assert gammasimp(ff(z, k)) == gamma(z + 1)/gamma(z - k + 1)
    assert RisingFactorial(z, k).rewrite(Gamma) == gamma(z + k)/gamma(z)
    assert FallingFactorial(z, k).rewrite(Gamma) == gamma(z + 1)/gamma(z - k + 1)
    # at an integer k the two branches stay
    j = Symbol('j', integer=True)
    assert RisingFactorial(z, j).rewrite(Gamma).has(Piecewise) and FallingFactorial(z, j).rewrite(Gamma).has(Piecewise)


def test_removable_singularities_at_integer_points_are_cases() -> None:
    # sympy/sympy#31275 (combsimp/gammasimp at integer points), fifth pass: a seeded random search over
    # quotients of binomials, factorials and gamma functions of integer symbols (seeds 139, 532, 1196,
    # 1204 of 1500) found results which are 1/(0*zoo) = nan where the expression is finite: a polynomial
    # factor of a denominator beside the inverse of a gamma function at its pole,
    # 1/((k - n - 2)*gamma(k - n)*gamma(n - k + 1)) at k = n + 2
    from sympy_extras.core import Integer, Symbol, nan, oo, zoo
    from sympy_extras.core.expr import Expr
    from sympy_extras.functions import binomial, factorial, gamma
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.simplify.gammasimp import combsimp, gammasimp
    n, k = Symbol('n', integer=True), Symbol('k', integer=True)

    def value(e: Expr, N: int, K: int) -> Expr:
        at = e.subs({n: Integer(N), k: Integer(K)})
        return at.doit() if isinstance(at, Piecewise) else at

    cases = [1/(factorial(n - k + 2)*factorial(k - n - 2)), binomial(0, -n - 2)*factorial(n - k + 2),
             binomial(2, -k - n - 2)/factorial(k + n + 2), binomial(2, n - k - 2)*gamma(n + 1)*gamma(2*n - k - 1)]
    for e in cases:
        for simplified in (gammasimp(e), combsimp(e)):
            assert simplified != e
            compared = 0
            for N in range(-4, 5):
                for K in range(-4, 5):
                    expected = value(e, N, K)
                    if expected.has(zoo, nan, oo) or expected.is_finite is not True:
                        continue
                    compared += 1
                    assert value(simplified, N, K) == expected, (e, simplified, N, K)
            assert compared > 5
    first = gammasimp(cases[0])
    assert isinstance(first, Piecewise) and first.subs(k, n + 2) == 1
    # a root where the expression is not finite is no case, nor one of a symbol which is not an integer
    x = Symbol('x')
    assert gammasimp(gamma(n)/gamma(n + 1)) == 1/n and gammasimp(gamma(n + k)/gamma(n + k + 2)) == 1/((n + k)*(n + k + 1))
    assert not gammasimp(1/(gamma(1 + x)*gamma(1 - x))).has(Piecewise)
    # the identity of meromorphic functions is as before
    assert not gammasimp(cases[0], generic=True).has(Piecewise)


def test_removable_singularities_after_the_cases_of_the_binomials() -> None:
    # sympy/sympy#31275 (combsimp/gammasimp at integer points), sixth pass: a result which already had cases from
    # the check of the binomials did not get the cases of the roots of the denominators of its last branch.
    # gammasimp(binomial(p, q)/(binomial(p - 1, q)*factorial(n - k + 2)*factorial(k - n - 2))) was
    # Piecewise((..., Eq(p, 0)), (p/((p - q)*(k - n - 2)*gamma(k - n)*gamma(n - k + 1)), True)), 1/(0*zoo) at
    # k = n + 2, where the expression is binomial(p, q)/binomial(p - 1, q)
    from sympy_extras.core import Dummy, Integer, Rational, Symbol, nan, oo, zoo
    from sympy_extras.core.basic import Basic
    from sympy_extras.core.expr import Expr, as_expr
    from sympy_extras.core.function import Application
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import eq
    from sympy_extras.functions import binomial, factorial
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.simplify.gammasimp import combsimp, gammasimp
    n, k = Symbol('n', integer=True), Symbol('k', integer=True)
    p, q = Symbol('p', integer=True, nonnegative=True), Symbol('q', integer=True, nonnegative=True)

    def value(e: Expr, point: dict[Basic, Basic]) -> Expr:
        # every function evaluated on its own: 0*factorial(-4) is nan, not 0
        if isinstance(e, Piecewise):
            # the case of the point by the substitution of the core in the conditions (a symbol stands
            # for each case: the conditions were evaluated one by one by hand here before), every
            # condition decided
            markers = [Dummy('case') for _ in e.args]
            chosen = Piecewise(*[(marker, pair.cond) for marker, pair in zip(markers, e.args)]).subs(point)
            assert chosen == nan or chosen in markers, (e, point, chosen)
            for marker, pair in zip(markers, e.args):
                if chosen == marker:
                    return value(pair.expr, point)
            return nan
        rules: dict[Basic, Basic] = {f: f.subs(point) for f in e.atoms(Application)}
        return as_expr(as_expr(e._xreplace_evaluated(rules)).subs(point))

    e = binomial(p, q)/binomial(p - 1, q)/(factorial(n - k + 2)*factorial(k - n - 2))
    for simplified in (gammasimp(e), combsimp(e)):
        assert isinstance(simplified, Piecewise) and len(simplified.args) == 4
        assert simplified.subs(k, n + 2).subs(p, 5).subs(q, 2) == Rational(5, 3)
        compared = 0
        for P in range(3):
            for Q in range(3):
                for N in (-2, 0, 1):
                    for K in range(-1, 4):
                        point: dict[Basic, Basic] = {p: Integer(P), q: Integer(Q), n: Integer(N), k: Integer(K)}
                        expected = value(e, point)
                        if expected.has(zoo, nan, oo) or expected.is_finite is not True:
                            continue
                        compared += 1
                        assert value(simplified, point) == expected, (simplified, P, Q, N, K)
        assert compared > 20
    # the root p = q of the last branch p/(p - q) of the cases of the binomials alone: the expression there, as it
    # stands (it is not finite for q >= 1, which is not seen; p = q = 0 is the first case)
    alone = combsimp(binomial(p, q)/binomial(p - 1, q))
    assert isinstance(alone, Piecewise) and [pair.cond for pair in alone.args] == [eq(p, 0), eq(p, q), true]
    assert alone.args[-1].expr == p/(p - q) and alone.subs(p, 0).subs(q, 0) == 1
