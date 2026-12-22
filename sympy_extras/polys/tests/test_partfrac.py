"""The typed apart against SymPy (the oracle) on random rational
functions of x, with and without a parameter, compared through the
printed forms."""
from __future__ import annotations

import random

import sympy

from sympy_extras.interop import to_sympy
from sympy_extras.interop import expr_from_sympy
from sympy_extras.polys.partfrac import apart

sx, sa = sympy.symbols('x a')


def test_apart_matches_sympy() -> None:
    rng = random.Random(1)

    def factor_of(params: bool) -> sympy.Expr:
        choices: list[sympy.Expr] = [sx - rng.randint(-3, 3), 2 * sx + rng.choice([1, 3]), sx**2 + rng.randint(1, 3),
                                     sx**2 + sx + 1]
        if params:
            choices += [sx + sa, sx - sa, sx**2 + sa]
        return rng.choice(choices)

    def numerator(params: bool) -> sympy.Expr:
        return sympy.Add(*[rng.randint(-3, 3) * sympy.Rational(1, rng.choice([1, 2])) * sx**k
                           * (sa**rng.randint(0, 1) if params else 1) for k in range(rng.randint(1, 4))])

    different: list[tuple[str, str, str]] = []
    for _ in range(60):
        params = rng.random() < 0.4
        e = numerator(params) / sympy.Mul(*[factor_of(params)**rng.choice([1, 1, 2]) for _ in range(rng.randint(1, 3))])
        if e.has(sympy.zoo, sympy.nan) or e == 0:
            continue
        ours_in = expr_from_sympy(e)
        if str(to_sympy(ours_in, evaluate=False)) != str(e):
            continue
        ours = str(to_sympy(apart(ours_in, expr_from_sympy(sx)), evaluate=False))
        if ours != str(sympy.apart(e, sx)):
            different.append((str(e), ours, str(sympy.apart(e, sx))))
    assert not different, different[:2]


def test_full_partial_fractions() -> None:
    # apart(f, full=True) raised NotImplementedError (RootSum not ported); the decomposition is checked at
    # sample points, with its doit, against the rational function (exact arithmetic and 40-digit values)
    import mpmath
    from sympy_extras.core import Rational, Symbol
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.expr import Expr
    from sympy_extras.polys.rootoftools import RootSum
    x = Symbol('x')
    cases: list[Expr] = [1/(x**3 + x + 1), (x**2 + 3)/((x**3 + x + 1)**2*(x - 2)), 1/(x**5 + x + 1),
                         (x**4 + 1)/(x**2*(x**3 - 2)**3), x**7/(x**3 + x + 1)**2, 3/(2*x**2 + 1)]
    for f in cases:
        decomposed = apart(f, x, full=True)
        assert decomposed.has(RootSum)
        for form in (decomposed, decomposed.doit()):
            for v in (Rational(1, 3), Rational(7, 2), Rational(-5)):
                want, got = numeric_value(f.subs(x, v), 150), numeric_value(form.subs(x, v), 150)
                assert want is not None and got is not None
                assert abs(want - got) < mpmath.mpf(10)**-35 * max(1, abs(want)), (f, v)
    # the coefficients of SymPy's: RootSum(_w**3 + _w + 1, Lambda(_a, (6*_a**2/31 - 9*_a/31 + 4/31)/(-_a + x)))
    single = apart(1/(x**3 + x + 1), x, full=True)
    assert isinstance(single, RootSum) and single.degree == 3
    # linear factors are written with their roots, as by SymPy's RootSum
    assert apart(1/((x - 1)*(x + 2)), x, full=True) == apart(1/((x - 1)*(x + 2)), x)
    assert not apart(1/(x**2 - 1)**2, x, full=True).has(RootSum)


def test_full_partial_fractions_with_parameters_and_algebraic_coefficients() -> None:
    # apart(f, x, full=True) raised NotImplementedError for coefficients with parameters (QQ(a, b)) or
    # algebraic numbers (QQ(I), QQ(sqrt(2))); the decomposition, generic in the parameters as SymPy's, is
    # checked with its doit at sample values of the parameters and of x against the rational function
    # (40-digit values)
    import mpmath
    from sympy_extras.core import I, Rational, Symbol, sqrt
    from sympy_extras.core.basic import Basic
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.expr import Expr
    from sympy_extras.polys.rootoftools import RootSum
    x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
    cases: list[Expr] = [1/(x**2 + a), 1/((x - a)**2*(x**3 + x + a)), (x**4 + a)/(x**3 + b*x + 1),
                         1/((x**2 + a)**2*(x - 1)), 1/(a*x**3 + x + 1), 1/(x**3 + I*x + 1),
                         1/(x**3 + sqrt(2)*x + 1), x**5/((x - I)**2*(x**2 + 2)), 1/(x**4 + 3*a*x + b)**2]
    for f in cases:
        decomposed = apart(f, x, full=True)
        assert decomposed.has(RootSum), f
        for values in ({a: Rational(3, 2), b: Rational(-7, 3)}, {a: Rational(-5, 7), b: Rational(2)}):
            at: dict[Basic, Basic] = {s: v for s, v in values.items()}
            g = f._xreplace_evaluated(at)
            replaced = decomposed._xreplace_evaluated(at)
            assert isinstance(g, Expr) and isinstance(replaced, Expr)
            for form in (replaced, replaced.doit()):
                for v in (Rational(1, 3), Rational(7, 2) + I/5):
                    want, got = numeric_value(g.subs(x, v), 150), numeric_value(form.subs(x, v), 150)
                    assert want is not None and got is not None, (f, form)
                    assert abs(want - got) < mpmath.mpf(10)**-35 * max(1, abs(want)), (f, values, v)
