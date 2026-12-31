"""Oracle tests of the native Order and series machinery against SymPy."""
import random

import sympy

from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.interop import expr_from_sympy, to_sympy
from sympy_extras.core.order import Order, order
from sympy_extras.core.symbol import Symbol

s = sympy
x, y = s.symbols('x y')
X, Y = Symbol('x'), Symbol('y')
SPOINTS = {'0': s.Integer(0), '1': s.Integer(1), 'oo': s.oo}


def _ours(e: Basic) -> str:
    return str(to_sympy(e, evaluate=False))


SERIES_CASES = ['cos(x)', 'exp(x)', '1/(1-x)', '1/x', 'sin(x)/x', 'sqrt(1+x)', 'x**x', 'exp(x)/x', '1/(x**2+x)',
                '(1+x)**y', 'log(1+x)', 'tan(x)', 'x/(exp(x)-1)', '1/sin(x)', '(x+y)**3', 'sqrt(x+x**2)',
                'log(x)*x', '(exp(x)-1)/x', 'exp(1/x)*x', 'x**(1/3)+x', 'log(cos(x))', 'sqrt(1-x)/x**2',
                'log(sin(x))', 'exp(exp(x))', 'log(x**2+x)', 'exp(x*log(x)+x)', 'log(-x+x**2)', 'exp(-1/x)',
                'log(exp(x)-1)', 'x**y*log(x)', 'log(1-x)/x', 'exp(sqrt(x))', 'log(sqrt(x)+x)',
                'sec(x)', 'csc(x)', 'cot(x)', 'tan(x+1)', 'cosh(x)', 'tanh(x)', 'coth(x)', 'sech(x)', 'csch(x)',
                'tan(pi/2+x)', 'cot(pi+x)', 'sin(pi+x)', 'cos(pi/2+x)', 'sec(pi/2+x)', 'csc(pi+x)', 'tanh(sin(x))',
                'cos(log(x))*x', 'sin(sqrt(x))', 'asin(x)', 'acos(x)', 'atan(x)', 'acot(x)', 'atan(1/x)',
                'acot(x+x**2)', 'acos(2*x)', 'atan(x**2)', 'asin(x+1)', 'acos(x-1)', 'atan(x+I)',
                'asec(x)', 'acsc(x)', 'asinh(x)', 'acosh(x)', 'atanh(x)', 'acoth(x)', 'asech(x)', 'acsch(x)',
                'asinh(x+I)', 'acsch(x+I)', 'asech(x+2)', 'asec(x+1)', 'acosh(x+1)']


def _sympy_expr(text: str) -> sympy.Expr:
    e = s.sympify(text)
    assert isinstance(e, s.Expr)
    return e


def test_series_matches_sympy() -> None:
    for text in SERIES_CASES:
        e = _sympy_expr(text)
        for point, n in (('0', 6), ('1', 3)):
            try:
                want = str(e.series(x, SPOINTS[point], n))
            except Exception as error:
                want = type(error).__name__
            try:
                got = _ours(expr_from_sympy(e).series(X, expr_from_sympy(SPOINTS[point]), n))
            except Exception as error:
                got = type(error).__name__
            if (text, point) in (('asinh(x+I)', '0'), ('acsch(x+I)', '0')):
                # the same coefficients written otherwise (the expansion goes through asin at the branch
                # point: sympy/sympy#31281, H9)
                order = s.O(x**n)
                difference = (_sympy_expr(got) + order).removeO() - (_sympy_expr(want) + order).removeO()
                assert abs(complex(s.N(difference.subs(x, s.Rational(1, 3)), 30))) < 1e-25
                continue
            assert got == want, (text, point)


def test_as_leading_term_matches_sympy() -> None:
    for text in SERIES_CASES:
        e = _sympy_expr(text)
        try:
            want = str(e.as_leading_term(x))
        except Exception as error:
            want = type(error).__name__
        try:
            got = _ours(expr_from_sympy(e).as_leading_term(X))
        except Exception as error:
            got = type(error).__name__
        assert got == want, text


def test_order_matches_sympy() -> None:
    rng = random.Random(1)
    atoms: list[sympy.Expr] = [x, y, x**2, 1/x, s.log(x), s.exp(x), s.sin(x), s.sqrt(x), s.Integer(2),
                               s.Rational(1, 3), x*y]

    def rnd(d: int) -> sympy.Expr:
        if d == 0:
            return rng.choice(atoms)
        op = rng.choice('+*/^')
        a, b = rnd(d - 1), rnd(d - 1)
        if op == '+':
            return a + b
        if op == '*':
            return a * b
        if op == '/':
            return a / b if b != 0 else a
        return a ** rng.choice([s.Integer(2), s.Integer(-1), s.Rational(1, 2), s.Integer(3)])

    specs: list[list[tuple[str, str]]] = [[('x', '0')], [('x', 'oo')], [('x', '1')], [('x', '0'), ('y', '0')]]
    symbols = {'x': (x, X), 'y': (y, Y)}
    for _ in range(80):
        e = rnd(rng.randint(1, 3))
        spec = rng.choice(specs)
        try:
            want = str(s.Order(e, *[(symbols[v][0], SPOINTS[p]) for v, p in spec]))
        except Exception as error:
            want = type(error).__name__
        if 'AccumBounds' in want:
            continue  # (O(sqrt(sqrt(x)*AccumBounds(-oo, oo)), (x, oo)): no order term)
        try:
            got = _ours(order(expr_from_sympy(e), *[Tuple(symbols[v][1], expr_from_sympy(SPOINTS[p]))
                                                    for v, p in spec]))
        except Exception as error:
            got = type(error).__name__
        if want == 'O(x*(1 - log(1/x))/sqrt(x*y), (x, oo))':
            # (the variable at infinity is positive here: the same order without the factor 1/sqrt(y))
            want = 'O((1 - log(1/x))/sqrt(1/x), (x, oo))'
        assert got == want, (e, spec)


def test_order_arithmetic() -> None:
    o = order(X**2)
    assert _ours(X + o + X**2) == 'x + O(x**2)'
    assert _ours(1 + order(1, X)) == str(1 + s.Order(1, x))
    assert _ours(X * order(X)) == 'O(x**2)'
    assert _ours(-o) == 'O(x**2)'
    assert _ours(order(X).subs(X, X - 1)) == 'O(x - 1, (x, 1))'
    ox, ox2 = order(X), order(X**2)
    assert isinstance(ox, Order) and isinstance(ox2, Order)
    assert ox.contains(X**2) is True and ox2.contains(X) is False


def test_is_meromorphic_matches_sympy() -> None:
    rng = random.Random(3)
    atoms: list[sympy.Expr] = [x, x**2, 1/x, s.Integer(2), s.Rational(1, 2), s.pi, x - 1, s.zoo, s.oo]
    funcs = [s.sin, s.cos, s.exp, s.log, s.sqrt, s.atan, s.tan, s.sinh, s.asin, s.Abs, s.gamma, s.erf,
             lambda a: a**2, lambda a: 1/a, lambda a: a**s.Rational(1, 3), lambda a: 2**a, lambda a: a**x,
             s.LambertW, s.acot, s.re]

    def rnd(d: int) -> sympy.Expr:
        if d == 0:
            return rng.choice(atoms)
        k = rng.random()
        if k < 0.3:
            return rnd(d - 1) + rnd(d - 1)
        if k < 0.6:
            return rnd(d - 1) * rnd(d - 1)
        result = rng.choice(funcs)(rnd(d - 1))
        assert isinstance(result, s.Expr)
        return result

    points = [s.Integer(0), s.Integer(1), s.Integer(-1), s.oo, s.Integer(2), s.I, -1/s.E]
    for _ in range(200):
        e = rnd(rng.randint(1, 3))
        a = rng.choice(points)
        want = e.is_meromorphic(x, a)
        got = expr_from_sympy(e).is_meromorphic(X, expr_from_sympy(a))
        # our assumptions may know more (gamma(tan(exp(-2))) is finite): an
        # unknown answer of SymPy may be decided here, a decided one agrees
        assert want is None or got == want, (e, a)


def test_generic_function_series_matches_sympy() -> None:
    # SymPy's generic Function._eval_nseries, native for the functions it
    # expands (their Taylor terms or derivatives)
    import sympy
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import expr_from_sympy
    sx, sa = sympy.Symbol('x'), sympy.Symbol('a')
    cases = [f(ar) for f in (sympy.erf, sympy.erfi, sympy.erfc, sympy.fresnels, sympy.fresnelc)
             for ar in (sx, 2*sx, sx + 1, 3*sx**2, sx/2 - sx**2, 2*sx + 1)]
    cases += [sympy.erfinv(sx), sympy.erfinv(2*sx), sympy.erfinv(sx/2 - sx**2)]   # erfinv(1) is a pole
    cases += [sympy.digamma(sx + 1), sympy.harmonic(sx + 1), sympy.beta(sx + 1, 2), sympy.trigamma(sx + 2),
              sympy.Heaviside(sx + 1), sympy.re(sx), sympy.jacobi(2, sa, 1, sx), sympy.gegenbauer(3, sa, sx),
              sympy.assoc_laguerre(2, sa, sx), sympy.elliptic_f(sx, 2), sympy.multigamma(sx + 2, 2),
              sympy.airyaiprime(sx), sympy.airybiprime(2*sx)]
    from sympy_extras.interop import from_sympy
    from sympy_extras.core.symbol import Symbol as OurSymbol
    ox = from_sympy(sx)
    assert isinstance(ox, OurSymbol)
    for e in cases:
        got = expr_from_sympy(e).series(ox, 0, 5)
        assert str(to_sympy(got, evaluate=False)) == str(e.series(sx, 0, 5)), e


def test_generic_leading_terms_match_sympy() -> None:
    # SymPy's generic Function._eval_as_leading_term: the function itself, or
    # NotImplementedError when an argument vanishes (valid arities only)
    import sympy
    from sympy.core.function import Function as SympyFunction
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import _native_to_sympy, expr_from_sympy, from_sympy
    from sympy_extras.core.symbol import Symbol as OurSymbol
    sx = sympy.Symbol('x')
    ox = from_sympy(sx)
    assert isinstance(ox, OurSymbol)
    shapes = {1: [[sx], [2*sx + 1], [1/sx]], 2: [[1, sx], [sx, 2], [sx + 1, sx]], 3: [[2, sx, 1]]}
    checked = 0
    differences: dict[str, tuple[str, str]] = {}
    for native, theirs in _native_to_sympy().items():
        if theirs._eval_as_leading_term is not SympyFunction._eval_as_leading_term:
            continue
        if theirs is sympy.Abs:
            # Abs has a rule of its own here (Abs(2*x + 1) is 1, SymPy returns the function:
            # test_sympy_issues_second_pass.test_series_of_a_power_of_abs_from_the_left)
            continue
        for k in sorted(native.nargs):
            for args in shapes.get(k, []):
                try:
                    e = theirs(*args)
                    want = str(e.as_leading_term(sx))
                except (NotImplementedError, ValueError, TypeError, ZeroDivisionError) as exc:
                    want = 'ERR ' + type(exc).__name__
                    e = None
                if e is None or e.has(sympy.polygamma(0, sx)) or e == sympy.Li(2*sx + 1):
                    # (a pole of digamma, whose leading term is -1/x here: test_special_leading_terms_match_sympy;
                    # the logarithmic point of Li, li(2*x + 1) here: test_values_at_singular_points)
                    continue
                try:
                    got = str(to_sympy(expr_from_sympy(e).as_leading_term(ox), evaluate=False))
                except NotImplementedError:
                    got = 'ERR NotImplementedError'
                if got != want:
                    differences[str(e)] = (want, got)
                checked += 1
    assert checked > 100
    # the leading terms from the series where an argument vanishes, where the function is infinite and
    # where an argument goes to an infinity and the function has an asymptotic series (DLMF): SymPy has
    # NotImplementedError or the function itself (elliptic_k on the side of m below its cut, as mpmath; the
    # helper _erfs, 1/(sqrt(pi)*z) at an infinite z, limits round LA)
    assert differences == {
        '_erfs(1/x)': ('_erfs(1/x)', 'x/sqrt(pi)'),
        'airyai(1/x)': ('airyai(1/x)', 'x**(1/4)*exp(-2/(3*x**(3/2)))/(2*sqrt(pi))'),
        'airybi(1/x)': ('airybi(1/x)', 'x**(1/4)*exp(2/(3*x**(3/2)))/sqrt(pi)'),
        'elliptic_e(1/x)': ('elliptic_e(1/x)', 'I/sqrt(x)'),
        'elliptic_k(2*x + 1)': ('elliptic_k(2*x + 1)', '-log(x)/2 + 3*log(2)/2 - I*pi/2'),
        'li(2*x + 1)': ('li(2*x + 1)', 'log(x) + EulerGamma + log(2)'),
        'loggamma(1/x)': ('loggamma(1/x)', '(-log(x) - 1)/x')}, sorted(differences.items())


def test_special_leading_terms_match_sympy() -> None:
    # the class-specific _eval_as_leading_term rules of sympy_extras.functions._leading_terms
    import sympy
    from sympy.core.cache import clear_cache
    from sympy.core.function import PoleError as SympyPoleError
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import expr_from_sympy, from_sympy
    from sympy_extras.core.symbol import Symbol as OurSymbol
    sx = sympy.Symbol('x')
    ox = from_sympy(sx)
    assert isinstance(ox, OurSymbol)
    cases = [sympy.LambertW(sx), sympy.LambertW(2*sx + 1), sympy.LambertW(sx, 2), sympy.factorial(sx),
             sympy.factorial(sx + 3), sympy.factorial(1/sx), sympy.binomial(sx, 2), sympy.gamma(sx), sympy.gamma(sx - 2),
             sympy.gamma(sx + 3), sympy.gamma(1/sx), sympy.polygamma(0, 1/sx),
             sympy.polygamma(2, sx + 1), sympy.trigamma(sx + 1), sympy.zeta(sx),
             sympy.erf(sx), sympy.erf(1/sx), sympy.erfc(2*sx), sympy.erfi(sx), sympy.erfi(sx + 1),
             sympy.Ei(sx), sympy.Ei(sx + 1), sympy.Si(sx), sympy.Si(1/sx), sympy.Shi(2*sx),
             sympy.Ci(sx), sympy.Ci(sympy.sqrt(sx)), sympy.Chi(sx**2 + sx), sympy.Chi(sx + 3),
             sympy.fresnels(sx), sympy.fresnels(1/sx), sympy.fresnelc(sx), sympy.fresnelc(-1/sx), sympy.fresnelc(sx + 1)]
    # (not zeta(3, x): SymPy has no leading term where the second argument vanishes, ours is x**(-3),
    # DLMF 25.11.3)
    assert str(to_sympy(expr_from_sympy(sympy.zeta(3, sx)).as_leading_term(ox), evaluate=False)) == 'x**(-3)'
    # SymPy: zeta(2, 1/x) itself, a constant for the limits; zeta(2, a) is 1/a + O(1/a**2) at oo
    assert str(to_sympy(expr_from_sympy(sympy.zeta(2, 1/sx)).as_leading_term(ox), evaluate=False)) == 'x'
    # (nor digamma(x), where SymPy has the function itself, so that limit(gamma(2*x - 1)/digamma(-x - 2), x, 0) was 0;
    # nor Ei(-x), where it has I*pi more: the limit of log(x) + expint(1, x) at 0 was -EulerGamma - I*pi)
    # (nor digamma(-1/x), where SymPy has -log(x): digamma(-y) = digamma(1 + y) + pi*cot(pi*y) has poles at the
    # integers and no leading term, PoleError; series round, task AS1)
    try:
        expr_from_sympy(sympy.polygamma(0, -1/sx)).as_leading_term(ox)
        raise AssertionError('digamma(-1/x) has no leading term')
    except PoleError:
        pass
    for text, leading in ((sympy.digamma(sx), '-1/x'), (sympy.digamma(2*sx - 3), '-1/(2*x)'),
                          (sympy.polygamma(2, sx), '-2/x**3'), (sympy.Ei(-sx), 'log(x) + EulerGamma')):
        assert str(to_sympy(expr_from_sympy(text).as_leading_term(ox), evaluate=False)) == leading, text
    for e in cases:
        clear_cache()
        try:
            want = str(e.as_leading_term(sx))
        except (NotImplementedError, ValueError, SympyPoleError) as exc:
            want = 'ERR ' + type(exc).__name__
        if e == sympy.zeta(sx):
            # SymPy: NotImplementedError; the value at the point, zeta(0) = -1/2
            want = '-1/2'
        try:
            got = str(to_sympy(expr_from_sympy(e).as_leading_term(ox), evaluate=False))
        except (NotImplementedError, ValueError, PoleError) as exc:
            got = 'ERR ' + type(exc).__name__
        assert got == want, e


def test_more_leading_terms_match_sympy() -> None:
    # arg, floor, ceiling, frac, the Bessel functions, SingularityFunction,
    # and the nodes Derivative, Subs, Piecewise, hyper, meijerg
    import sympy
    from sympy.core.cache import clear_cache
    from sympy.core.function import PoleError as SympyPoleError
    from sympy_extras.interop import to_sympy
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.interop import expr_from_sympy, from_sympy
    from sympy_extras.core.function import Function as OurFunction
    from sympy_extras.core.symbol import Symbol as OurSymbol
    sx, sy = sympy.symbols('x y')
    ox = from_sympy(sx)
    assert isinstance(ox, OurSymbol)
    g = sympy.Function('f')
    half = sympy.Rational(1, 2)
    cases = [sympy.arg(sx), sympy.arg(-sx), sympy.arg(sx - 1), sympy.arg(sympy.I*sx),
             sympy.floor(sx), sympy.floor(-sx), sympy.floor(sx + half), sympy.floor(1/sx), sympy.floor(sympy.sin(1/sx)),
             sympy.ceiling(sx), sympy.ceiling(2 - sx), sympy.ceiling(-sx**2), sympy.frac(sx),
             sympy.frac(sx + 1), sympy.frac(1/sx),
             sympy.besselj(0, sx), sympy.besselj(half, 1/sx), sympy.besselj(2, sx + 1), sympy.bessely(0, sx),
             sympy.bessely(1, 2*sx), sympy.bessely(2, 1/sx), sympy.besseli(1, sx**2), sympy.besseli(0, 1/sx),
             sympy.besselk(0, sx), sympy.besselk(2, sx), sympy.besselk(1, 1/sx), sympy.besselk(half, sx + 1),
             sympy.SingularityFunction(sx, 0, 0), sympy.SingularityFunction(sx, -1, 2), sympy.SingularityFunction(sx, 1, 1),
             sympy.SingularityFunction(sx, 0, -1),
             sympy.Derivative(sympy.sin(sx)*sx, sx), sympy.Derivative(sympy.exp(sx)/sx, sx),
             sympy.Subs(g(sx), sx, 0),
             sympy.Piecewise((sx, sx > 1), (sx**2 + sx, True)), sympy.Piecewise((sx, sy > 0)),
             sympy.hyper([1], [2], sx), sympy.hyper([1, 2], [3], 2*sx + 3),
             sympy.meijerg([[], []], [[0], []], sx + 1), sympy.meijerg([[], []], [[0], [half]], sx**2)]
    # (frac(-x) is 1 - x for a small x > 0, SymPy has -x without a direction)
    assert expr_from_sympy(sympy.frac(-sx)).as_leading_term(ox) == 1
    # (the term of a Subs in its bound variable, f(y) and x*y in SymPy: sympy/sympy#31279, F6)
    f = OurFunction('f')
    assert expr_from_sympy(sympy.Subs(g(sy), sy, sx)).as_leading_term(ox) == f(ox)
    assert expr_from_sympy(sympy.Subs(sy*sx + sx**2, sy, 1)).as_leading_term(ox) == ox
    for e in cases:
        clear_cache()
        try:
            want = str(e.as_leading_term(sx))
        except (NotImplementedError, ValueError, SympyPoleError) as exc:
            want = 'ERR ' + type(exc).__name__
        clear_cache()
        try:
            got = str(to_sympy(expr_from_sympy(e).as_leading_term(ox), evaluate=False))
        except (NotImplementedError, ValueError, PoleError) as exc:
            got = 'ERR ' + type(exc).__name__
        assert got == want, e


def test_special_function_series_rules() -> None:
    # sympy_extras.functions._series_rules: SymPy's own _eval_nseries rules
    import sympy
    from sympy.core.cache import clear_cache
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import expr_from_sympy, from_sympy
    from sympy_extras.core.symbol import Symbol as OurSymbol
    sx = sympy.Symbol('x')
    ox = from_sympy(sx)
    assert isinstance(ox, OurSymbol)
    half = sympy.Rational(1, 2)
    S = sympy

    def ours(e: 'sympy.Expr', n: int) -> str:
        return str(to_sympy(expr_from_sympy(e).series(ox, 0, n), evaluate=False))

    cases = [S.LambertW(sx), S.LambertW(2*sx + sx**2), S.Abs(-sx + sx**2), S.Abs(S.sin(sx)),
             S.sign(-sx), S.sign(sx + 1), S.arg(-sx), S.sinc(sx), S.gamma(sx - 1), S.gamma(sx + half), S.gamma(2*sx - 2),
             S.loggamma(sx), S.loggamma(sx + 2), S.expint(1, sx), S.expint(half, sx), S.Ei(sx), S.Ei(-sx), S.Ei(sx + 1),
             S.Si(2*sx), S.Ci(sx**2), S.Shi(sx), S.Chi(sx), S.Ci(sx + 1),
             S.SingularityFunction(sx, 1, 2), S.SingularityFunction(sx, 0, 0), S.elliptic_k(2*sx), S.elliptic_e(sx**2),
             S.elliptic_e(sx, half),
             S.floor(-sx), S.floor(sx + half), S.floor(S.sin(sx)), S.ceiling(2 - sx), S.ceiling(sx), S.frac(-sx),
             S.frac(sx + half), S.frac(1/sx), S.frac(2*sx - 3), S.polylog(3, 2*sx), S.polylog(2, sx**2),
             S.polylog(sympy.Symbol('y'), sx), S.polylog(2, S.sqrt(sx)), S.polylog(2, S.sin(sx)), S.polylog(-1, sx),
             S.besselj(0, sx), S.besselj(2, sx**2), S.besselj(half, S.sqrt(sx)), S.besselj(3, 2*sx),
             S.besseli(1, 2*sx), S.besseli(sympy.Rational(1, 3), sx), S.bessely(0, sx), S.bessely(2, 2*sx),
             S.besselk(0, sx), S.besselk(1, S.sqrt(sx)), S.besselk(3, 2*sx), S.besselk(half, sx),
             S.besselk(sympy.Rational(1, 3), sx**2), S.besselj(1, sx + 1)]
    for e in cases:
        for n in (3, 6):
            clear_cache()
            want = str(e.series(sx, 0, n))
            clear_cache()
            assert ours(e, n) == want, (e, n)
    # where SymPy is wrong (sympy/sympy#31275, V98): the series of li in log(z), truncated, is an
    # expansion at z = 1 only; SymPy returns it at any point
    assert ours(S.li(sx + 2), 3) == 'li(2) + x/log(2) - x**2/(4*log(2)**2) + O(x**3)'
    assert ours(S.Li(sx + 3), 3) == 'li(3) - li(2) + x/log(3) - x**2/(6*log(3)**2) + O(x**3)'
    assert ours(S.li(sx + 1), 3) == 'EulerGamma + log(x) + x/2 - x**2/24 + O(x**3)'
    assert ours(S.li(sx), 3) == 'li(x)'
    # ... and the terms of bessely between the leading one and x**n (the square of the argument
    # was truncated at O(x**n) before it met the negative power)
    assert ours(S.bessely(3, sx**2), 3) == '-16/(pi*x**6) - 2/(pi*x**2) - x**2/(4*pi) + O(x**3*(-2*log(x) + log(2)))'
    # where SymPy is wrong (issue #25): sinc expands in x, SingularityFunction
    # to the order asked, expint(2, x) is real for x > 0
    assert ours(S.sinc(2*sx), 6) == '1 - 2*x**2/3 + 2*x**4/15 + O(x**6)'
    assert ours(S.expint(2, sx), 3) == '1 + x*(log(x) - 1 + EulerGamma) - x**2/2 + O(x**3)'
    # the branch of Ei at infinity (issue #25): SymPy's series of
    # expint(2, 1/x) is -I*pi/x + O(x**3), that of Ei(exp_polar(I*pi)/x)
    # misses its I*pi; the function is exponentially small
    sp = sympy.Symbol('x', positive=True)
    op = expr_from_sympy(sp)
    assert isinstance(op, Symbol)
    # (O(x**3) until the seventh pass, through the rewriting with Ei: the expansion of the class at an
    # argument going to infinity since, exp(-z)/z*(1 - 2/z + 6/z**2 + ...) with z = 1/x)
    assert str(to_sympy(expr_from_sympy(S.expint(2, 1/sp)).series(op, 0, 3), evaluate=False)) == \
        'x*(1 - 2*x + 6*x**2 + O(x**3))*exp(-1/x)'
    for side, branch in ((1, 'I*pi'), (-1, '-I*pi')):
        ei = to_sympy(expr_from_sympy(S.Ei(S.exp_polar(side*S.I*S.pi)/sp)).series(op, 0, 3), evaluate=False)
        assert str(ei) == '-x*(1 - x + 2*x**2 + O(x**3))*exp(-1/x) ' + ('+ I*pi' if side == 1 else '- I*pi'), branch
    got = expr_from_sympy(S.SingularityFunction(sx, -1, 2)).nseries(ox, n=6)
    assert str(to_sympy(got, evaluate=False)) == 'x**2 + 2*x + 1'


def test_series_of_lambertw_away_from_zero() -> None:
    # SymPy's series of LambertW(x + 1) is -x - x**2 + O(x**3), the powers of x + 1 in the series at 0
    import mpmath
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import exp, lambertw
    z = Symbol('z')
    for a, power in ((z + 1, 4), (2 - 3*z, 4), (z - exp(Integer(-1)), 4), (2*z + z**2 - exp(Integer(-1)), 3)):
        e = lambertw(a)
        rest = e - e.series(z, 0, power).removeO()
        errors = []
        for size in (1000, 100000):
            value = numeric_value(rest.subs(z, Rational(1, size)), 200)
            assert value is not None
            errors.append(abs(value)*mpmath.mpf(size)**power)
        assert errors[0] < 100 and errors[1] < 100, (a, errors)


def test_hyper_and_meijerg_series_match_sympy() -> None:
    # hyper._eval_nseries and the generic expansion of hyper and meijerg
    # (hyper((1,), (3,), x + 1) to order 5 took minutes before the sort
    # keys were cached per node)
    import sympy
    from sympy.core.cache import clear_cache
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import expr_from_sympy, from_sympy
    from sympy_extras.core.symbol import Symbol as OurSymbol
    sx, sy = sympy.symbols('x y')
    ox = from_sympy(sx)
    assert isinstance(ox, OurSymbol)
    half = sympy.Rational(1, 2)
    hy, mg = sympy.hyper, sympy.meijerg
    cases = [hy([1, 2], [3], sx), hy([sy], [2], sx), hy([1], [2], sx**2), hy([1], [3], sx + 1),
             hy([1, 1], [2], sympy.sin(sx)), hy([], [half], sx), sympy.elliptic_k(2*sx), sympy.elliptic_e(sx**2),
             mg([[], []], [[0], []], sx + 1)]
    # (SymPy: zoo*meijerg(..., 0) + ..., for the functions cos(2*x)/sqrt(pi) and 1 - exp(-x))
    cosine = expr_from_sympy(mg([[], []], [[0], [half]], sx**2)).series(ox, 0, 4)
    assert str(cosine) == '1/sqrt(pi) - 2*x**2/sqrt(pi) + O(x**4)'
    assert str(expr_from_sympy(mg([[1], []], [[1], [0]], sx)).series(ox, 0, 3)) == 'x - x**2/2 + O(x**3)'
    for e in cases:
        for n in (3, 5):
            clear_cache()
            want = str(e.series(sx, 0, n))
            clear_cache()
            assert str(to_sympy(expr_from_sympy(e).series(ox, 0, n), evaluate=False)) == want, (e, n)


def test_parameter_derivatives_and_generic_series_match_sympy() -> None:
    # meijerg._diff_wrt_parameter, the derivatives of lowergamma and
    # uppergamma in the first argument, the Taylor terms of airyai/airybi
    import sympy
    from sympy.core.cache import clear_cache
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import expr_from_sympy, from_sympy
    from sympy_extras.core.symbol import Symbol as OurSymbol
    sx, sa = sympy.symbols('x a')
    ox, oa = from_sympy(sx), from_sympy(sa)
    assert isinstance(ox, OurSymbol) and isinstance(oa, OurSymbol)
    mg = sympy.meijerg
    for e in [mg([], [1, 1], [0, 0, sa], [], sx), mg([sa], [], [sa + 1], [], sx), mg([], [sa], [sa - 2], [], sx),
              sympy.lowergamma(sa, sx), sympy.uppergamma(sa, 3)]:
        clear_cache()
        want = str(e.diff(sa))
        clear_cache()
        assert str(to_sympy(expr_from_sympy(e).diff(oa), evaluate=False)) == want, e
    for e in [sympy.airyai(sx), sympy.airybi(2*sx), sympy.lowergamma(sx + 2, 3), sympy.uppergamma(sx, 2),
              sympy.uppergamma(2, sx + 1)]:
        for n in (3, 5):
            clear_cache()
            want = str(e.series(sx, 0, n))
            clear_cache()
            assert str(to_sympy(expr_from_sympy(e).series(ox, 0, n), evaluate=False)) == want, (e, n)


def test_powers_of_order_terms_match_sympy() -> None:
    # Order._eval_power and Pow.__new__ with an order term, ported
    import sympy
    from sympy_extras.core.power import pow as native_pow
    from sympy_extras.interop import expr_from_sympy, to_sympy
    x, y = sympy.symbols('x y')
    O = sympy.O
    half = sympy.Rational(1, 2)
    for b, e in [(O(x), 2), (O(x), half), (O(x), -1), (O(x), y), (O(x**2, (x, sympy.oo)), 2), (x, O(x)), (2, O(x)),
                 (O(x), O(1)), (O(1), 2), (O(x), 0), (O(x*y, x, y), 2), (O(x), -half), (O(1, x), -1), (O(x**2), 3)]:
        want = sympy.srepr(sympy.Pow(b, e))
        got = native_pow(expr_from_sympy(sympy.sympify(b)), expr_from_sympy(sympy.sympify(e)))
        assert sympy.srepr(to_sympy(got, evaluate=False)) == want, (b, e)


def test_degree_with_any_coefficients_matches_sympy() -> None:
    # mul._degree_in_terms: SymPy's degree over the domain EX (coefficients
    # the typed Poly does not hold: rational functions of other symbols, functions)
    import sympy
    from sympy_extras.core.mul import _degree_in_terms
    from sympy_extras.core.symbol import Symbol as NativeSymbol
    from sympy_extras.interop import expr_from_sympy
    from sympy_extras.polys.polyerrors import PolynomialError
    k, x, y, t = sympy.symbols('k x y t')
    for e, v in [((k*x + 1)/x, k), (k + 1/x, k), (x/(y + 1), x), (-t*sympy.I/2, t), (sympy.sin(y)*x**3 + x, x),
                 ((x + 1/y)**3, x), (sympy.exp(y)*x**2 - x**2*sympy.exp(y), x), (sympy.sin(x), x), (1/x, x),
                 (sympy.sqrt(x), x), (y, x), ((x + y)**2 - x**2, x), (sympy.Integer(0), x), (sympy.cos(y)*(x + 1)**4, x)]:
        try:
            value = sympy.degree(e, v)
            want: object = int(value) if value.is_Integer else 'error'
        except sympy.PolynomialError:
            want = 'error'
        native_v = expr_from_sympy(v)
        assert isinstance(native_v, NativeSymbol)
        try:
            got: object = _degree_in_terms(expr_from_sympy(e), native_v)
        except PolynomialError:
            got = 'error'
        assert got == want, (e, v)


def test_loggamma_asymptotic_series_matches_sympy() -> None:
    # LogGamma._eval_aseries (Stirling) through the asymptotic branch of the
    # generic expansion
    import sympy
    from sympy_extras.core.symbol import Symbol as NativeSymbol
    from sympy_extras.interop import expr_from_sympy, to_sympy
    x = sympy.Symbol('x')
    nx = expr_from_sympy(x)
    assert isinstance(nx, NativeSymbol)
    for e in [sympy.loggamma(1/x), sympy.loggamma((x + 1)/x), sympy.loggamma(2/x), sympy.loggamma(1/x**2)]:
        for n in (2, 3, 4):
            got = to_sympy(expr_from_sympy(e).series(nx, 0, n), evaluate=False)
            assert str(got) == str(e.series(x, 0, n)), (e, n)


def test_is_meromorphic_of_special_functions_matches_sympy() -> None:
    # the rules of the incomplete gamma and Bessel functions are ported
    # (sympy_extras.functions._meromorphic; they were SymPy's, through the
    # bridge)
    funcs = [s.lowergamma, s.uppergamma, s.besselj, s.bessely, s.besseli, s.besselk, s.hankel1, s.hankel2, s.jn,
             s.yn, s.hn1, s.hn2]
    orders = [s.Integer(0), s.Integer(1), s.Integer(-2), s.Rational(1, 2), x, x + 1, s.Symbol('n', integer=True)]
    arguments = [x, x - 1, 1/x, s.Integer(2), x**2, s.sin(x)]
    points = [s.Integer(0), s.Integer(1), s.oo]
    checked = 0
    for f in funcs:
        for nu in orders:
            for z in arguments:
                e = f(nu, z, evaluate=False)
                for a in points:
                    want = e.is_meromorphic(x, a)
                    got = expr_from_sympy(e).is_meromorphic(X, expr_from_sympy(a))
                    if f in (s.bessely, s.besselk, s.hankel1, s.hankel2) and nu.is_integer and not nu.is_zero \
                            and z.subs(x, a) == 0:
                        # the logarithm at 0, which SymPy sees at the order 0 only (sympy/sympy#31281, J3)
                        assert want is True and got is False, (e, a, got, want)
                    else:
                        assert want is None or got == want, (e, a, got, want)
                    checked += 1
    assert checked == 12 * 7 * 6 * 3


def test_series_of_a_power_keeps_the_parameters_as_they_are() -> None:
    # SymPy denests the power with force=True before it expands it, which takes every symbol for
    # positive: re(a) becomes a, im(a) zero, Abs(a) and sqrt(a**2) a (found with sympy/sympy#31275,
    # V215). SymPy 1.14: ((x + re(a))**2).series(x, 0, 3) is a**2 + 2*a*x + x**2
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import abs_, im, re, sqrt
    a = Symbol('a')
    assert ((X + re(a))**2).series(X, 0, 3) == X**2 + 2*X*re(a) + re(a)**2
    assert ((X + im(a))**3).series(X, 0, 2).removeO() == im(a)**3 + 3*X*im(a)**2
    assert ((X + abs_(a))**2).series(X, 0, 3) == X**2 + 2*X*abs_(a) + abs_(a)**2
    root = sqrt(a**2 + X).series(X, 0, 2).removeO()
    assert abs(to_complex(root.subs({a: Integer(-2), X: Rational(1, 1000)})) - 2.00025) < 1e-6   # sqrt(4.001)


def test_series_of_the_absolute_value_of_a_complex_argument() -> None:
    # sympy/sympy#31275, V215: sign(1 - a)*(x - a) is Abs(x - a) for a real a only; SymPy gives it
    # for every a (at a = 2 + I, x = 11/10: -0.07 + 1.34*I for 1.34536...)
    from sympy_extras.core import I, Integer, Rational
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import abs_, sign, sqrt
    a, r = Symbol('a'), Symbol('r', real=True)
    found = abs_(X - a).series(X, 1, 3).removeO()
    value = to_complex(found.subs({a: Integer(2) + I, X: Rational(11, 10)}))
    assert abs(value - abs(1.1 - (2 + 1j))) < 1e-3 and abs(value.imag) < 1e-12
    assert abs_(X - I).series(X, 1, 2).removeO() == sqrt(2) + sqrt(2)*(X - 1)/2
    # a real argument as before
    assert abs_(X - r).series(X, 1, 3) == -r*sign(1 - r) + (X - 1)*sign(1 - r) + sign(1 - r)
    assert abs_(X).series(X, 0, 3) == X


def test_powers_with_a_positive_symbolic_exponent_are_kept() -> None:
    # x**a for a positive symbol a is exp(a*log(x)) with an exponent
    # going to -oo, which was taken to be smaller than every power: the
    # series of x**a + 1 came out as 1 + O(x**2), that of x**a as O(x**3)
    # (SymPy 1.14 does the same); exp(-1/x) is smaller than every power
    from sympy_extras.core import Integer
    from sympy_extras.functions import exp
    w, a = Symbol('w', positive=True), Symbol('a', positive=True)
    assert (w**a + 1).series(w, 0, 2) == w**a + 1
    assert (w**a + w).series(w, 0, 3) == w**a + w
    assert (w**a).series(w, 0, 3) == w**a
    assert (w**3 + 1).series(w, 0, 2) == 1 + order(w**2)
    assert exp(-1/w)._eval_nseries(w, 3, None, Integer(0)) == order(w**3)


def test_products_with_a_positive_symbolic_exponent() -> None:
    # (sympy/sympy#31017, the series of commit 98f9620) (w**a*exp(w)).series(w, 0, 3) raised
    # NotImplementedError("Not sure of sign of 3 - a"): whether O(w**3) contains w**a was asked of a
    # limit which raises on the sign of 3 - a. A sum keeps the terms which its order terms are not
    # known to contain, as the powers do (Order.contains itself still raises: Gruntz's algorithm
    # refuses log(n**a + n**b)/log(n) by it, test_exponentials_of_one_class_with_symbolic_ratio)
    from sympy_extras.core import Integer, Rational
    from sympy_extras.functions import exp, sin
    w, a = Symbol('w', positive=True), Symbol('a', positive=True)
    assert Order(w**3, w).contains(w**4) is True and Order(w**3, w).contains(w**2) is False
    assert (w**a*exp(w)).series(w, 0, 3) == w**a + w**(a + 1) + w**(a + 2)/2 + order(w**3)
    assert (w**a*(1 + w)).series(w, 0, 3) == w**a + w**(a + 1) + order(w**3)
    assert (w**a + exp(w)).series(w, 0, 3) == 1 + w + w**2/2 + w**a + order(w**3)
    assert (w**a*sin(w)).series(w, 0, 3) == w**(a + 1) + order(w**3)
    assert (w**3*w**a*exp(w)).series(w, 0, 3) == order(w**3)
    # numerically: the difference is O(w**3) for a > 0
    series = (w**a*exp(w)).series(w, 0, 3).removeO()
    for value in (Rational(1, 3), Rational(5, 2), Integer(4)):
        point = Rational(1, 100)
        difference = (w**a*exp(w) - series).subs({a: value, w: point}).evalf(20)
        assert abs(complex(difference)) < 2*float(point)**3
    # a negative power of unknown size has no number of terms below O(w**3) (NotImplementedError until
    # the seventh pass): the expansion to the order it reaches, test_expansions_which_depend_on_a_symbol
    assert (exp(w)/w**a).series(w, 0, 3).getO() == order(w**(3 - a), w)


def test_products_with_a_symbolic_exponent_of_unknown_sign() -> None:
    # sympy/sympy#31017 (the series with a symbolic exponent), sixth pass: (w**b*exp(w)).series(w, 0, 3) with
    # an unconstrained symbol b raised NotImplementedError("Not sure of sign of b"), from the comparison of
    # the order terms O(w**3) and O(w**(b + 3)) of the product. Neither is known to contain the other: both
    # are kept, with the terms neither is known to contain (SymPy 1.14 answers O(w**3), wrong for b <= 2)
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.add import Add
    from sympy_extras.functions import exp, log, sin
    w, b, r, x = Symbol('w', positive=True), Symbol('b'), Symbol('r', real=True), Symbol('x')
    both = order(w**3) + order(w**(b + 3), w)
    assert isinstance(both, Add) and len(both.args) == 2
    assert (w**b*exp(w)).series(w, 0, 3) == w**b + w**(b + 1) + w**(b + 2)/2 + both
    assert (w**r*exp(w)).series(w, 0, 3) == w**r + w**(r + 1) + w**(r + 2)/2 + order(w**3) + order(w**(r + 3), w)
    assert (x**b*exp(x)).series(x, 0, 3) == x**b + x**(b + 1) + x**(b + 2)/2 + order(x**3) + order(x**(b + 3), x)
    assert (w**b*sin(w)).series(w, 0, 3) == w**(b + 1) + both
    assert (w**3*w**b*exp(w)).series(w, 0, 3) == both
    assert (w**b*exp(w)*log(w)).series(w, 0, 2).removeO() == w**b*log(w) + w**(b + 1)*log(w)
    # the remainder is O(w**(b + 3)) whatever b is: O(w**3) alone would be wrong for a negative b
    series = (w**b*exp(w)).series(w, 0, 3).removeO()
    for value in (Rational(-5, 2), Integer(-1), Rational(1, 3), Integer(4)):
        point = Rational(1, 100)
        difference = (w**b*exp(w) - series).subs({b: value, w: point}).evalf(20)
        bound = float(point)**(float(value) + 3)
        assert bound/12 < abs(complex(difference)) < bound/2, value
    # a positive exponent as before: one order term
    a = Symbol('a', positive=True)
    assert (w**a*exp(w)).series(w, 0, 3) == w**a + w**(a + 1) + w**(a + 2)/2 + order(w**3)
    # (exp(w**b) and exp(w)/w**a raised NotImplementedError until the seventh pass:
    # test_expansions_which_depend_on_a_symbol)


def test_expansions_which_depend_on_a_symbol() -> None:
    # sympy/sympy#31017 (the series with a symbolic exponent), seventh pass. exp(w**b).series(w, 0, 3) with
    # an unconstrained b raised NotImplementedError('Not sure of sign of b'): it is 1 + w**b + ... for b > 0,
    # with a number of terms which grows as b decreases, and has an essential singularity for b < 0. No
    # expansion holds for all b: the expression itself comes back, without an order term (as exp(1/w) does)
    from sympy_extras.core import Integer, Rational, sqrt
    from sympy_extras.core.coreerrors import UnknownSignError
    from sympy_extras.functions import cos, exp, log, sin
    w, b, x = Symbol('w', positive=True), Symbol('b'), Symbol('x')
    for e in (exp(w**b), sin(w**b), exp(w + 2*w**b), log(1 + w**b), w + cos(w**b), exp(x**b)):
        assert e.series(next(iter(e.free_symbols - {b})), 0, 3) == e, e
    # with a positive b the number of terms is 3/b: a TypeError('the order 3/b is not a number') before
    a = Symbol('a', positive=True)
    assert exp(w**a).series(w, 0, 3) == exp(w**a)
    # a wrong series: 1/(1 - w**a) was 1 + O(w**3) (the binomial series stopped where the sign of a - 3
    # was not known), wrong for a < 3: at a = 1 it is 1 + w + w**2 + O(w**3). SymPy 1.14 answers
    # 1 + O(w**3) for exp(w**a)
    assert (1/(1 - w**a)).series(w, 0, 3) == 1/(1 - w**a)
    assert sqrt(1 + w**a).series(w, 0, 2) == sqrt(1 + w**a)
    # exponents which are numbers as before
    assert exp(w**2).series(w, 0, 3) == 1 + w**2 + order(w**3)
    assert (1/(1 - w**2)).series(w, 0, 3) == 1 + w**2 + order(w**3)
    # exp(w)/w**a: the terms below O(w**3) are those up to w**(k - a) with k < 3 + a. For a positive a
    # (NotImplementedError before) the expansion stops at the order it reaches, O(w**(3 - a)), which
    # contains O(w**3); for an unconstrained one both order terms, as for the products
    found = (exp(w)/w**a).series(w, 0, 3)
    assert found == w**(-a) + w**(1 - a) + w**(2 - a)/2 + order(w**(3 - a), w)
    series = found.removeO()
    for value in (Rational(1, 3), Rational(5, 2), Integer(4)):
        point = Rational(1, 100)
        difference = (exp(w)/w**a - series).subs({a: value, w: point}).evalf(20)
        bound = float(point)**(3 - float(value))
        assert bound/12 < abs(complex(difference)) < bound/2, value
    assert (exp(w)/w**b).series(w, 0, 3) == w**(-b) + w**(1 - b) + w**(2 - b)/2 + order(w**3) + order(w**(3 - b), w)
    # the limits and Gruntz's algorithm still refuse by an exception, a NotImplementedError
    assert issubclass(UnknownSignError, NotImplementedError)
    refused = False
    try:
        (w**b).limit(w, 0)
    except UnknownSignError:
        refused = True
    assert refused


def test_functions_of_a_logarithmic_argument() -> None:
    # the bug: atan(1/log(x)), sin(1/log(x)), tanh(1/log(x)) and atan(log(x)) had the series O(x**4) and
    # -pi/2 + O(x**4): 1/log(x) is of the order x**0, but the order of O(1/log(x)) was taken as -1 and the
    # Taylor terms of the function stopped at the first; log(1 + 1/log(x)) kept a dummy of its expansion,
    # log((log(_t) + 1)/log(_t)) (SymPy has both)
    from sympy_extras.core import Rational
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import atan, log, sin, sqrt, tanh
    x = Symbol('x')
    assert order(1/log(x), x).getn() == 0
    for e in (atan(1/log(x)), sin(1/log(x)), tanh(1/log(x)), atan(log(x)), atan(log(log(x))), atan(log(x) + x),
              atan(1/log(x) + x), sin(2 + 1/log(x) + sqrt(x)), log(1 + 1/log(x)), log(2 + 1/log(x) + x)):
        found = e.series(x, 0, 3)
        assert found.free_symbols == {x}, (e, found)
        series = found.removeO()
        for k in (10, 20):
            point = Rational(1, 10**k)
            difference = numeric_value((e - series).subs(x, point), 200)
            assert difference is not None and abs(difference) < 10.0**(-2.5*k), (e, k, found)


def test_exponential_of_a_logarithmic_argument() -> None:
    # the bug: exp(1/log(x)).series(x, 0, 3) never returned from the left and raised ValueError from the
    # right (SymPy hangs): exp took the Taylor terms in 1/log(x), whose remainder O(log(x)**-3) is not
    # O(x**3); x*exp(1/log(x)) was x + O(x**3), Mul's series taking the coefficient of the leading term of
    # exp(1/log(x)), 1, for the term; exp(x*log(x) + 1/log(x)) and atan(x*log(x)) had the order O(x**3) for
    # an error of the order of x**3*log(x)**3 (SymPy has the last)
    from sympy_extras.core import Rational
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import atan, exp, log
    x = Symbol('x')
    assert exp(1/log(x)).series(x, 0, 3) == exp(1/log(x)) + order(x**3, x)
    for e in (exp(1/log(x)), x*exp(1/log(x)), exp(x + 1/log(x)), exp(x*log(x) + 1/log(x)), atan(x*log(x)),
              exp(3 + 1/log(x) + x/log(x))):
        for sign, direction in ((1, '+'), (-1, '-')):
            found = e.series(x, 0, 3, dir=direction)
            o = found.getO()
            assert isinstance(o, Order), (e, found)
            series = found.removeO()
            for k in (10, 20):
                point = Rational(sign, 10**k)
                difference = numeric_value((e - series).subs(x, point), 200)
                bound = numeric_value(o.expr.subs(x, point), 200)
                assert difference is not None and bound is not None, (e, found)
                assert abs(difference) < 100*abs(bound), (e, direction, k, found)


def _assert_expansion(e: Basic, found: Basic, x: Symbol, points: list[Basic]) -> None:
    """``e - found.removeO()`` is within a bounded multiple of the order term
    of ``found`` at the points, which go to the point of the expansion."""
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.expr import Expr
    from sympy_extras.core.numbers import Integer
    assert isinstance(e, Expr) and isinstance(found, Expr)
    # (the order terms of an asymptotic series may sit in factors, (1/x + O(x**(-3), (x, oo)))*sin(x): their
    # cofactors are bounded here)
    orders = [o for o in found.atoms(Order) if isinstance(o, Order)]
    assert orders, (e, found)
    zeros: dict[Basic, Basic] = {o: Integer(0) for o in orders}
    series = found.xreplace(zeros)
    for point in points:
        difference = numeric_value((e - series).subs(x, point), 300)
        bounds = [numeric_value(o.expr.subs(x, point), 300) for o in orders]
        assert difference is not None and all(b is not None for b in bounds), (e, found)
        assert abs(difference) < 10*sum(abs(b) for b in bounds if b is not None), (e, point, found)


def test_order_term_does_not_contain_an_oscillating_term() -> None:
    # the bug: O(exp(-3*x), (x, oo)) contained sin(exp(x)), the ratio of the two accumulating on
    # AccumBounds(-oo, oo) (which is not 0), and the asymptotic series of Ci(x), on its way through
    # Ci(exp(x)), was O(x**(-3), (x, oo)); so was Ci(x) + cos(x/(x**2 + 1)) at oo
    from sympy_extras.core import Rational, oo
    from sympy_extras.functions import Ci, Si, cos, exp, sin
    x = Symbol('x')
    o = order(exp(-3*x), (x, oo))
    assert isinstance(o, Order)
    assert o.contains(sin(exp(x))) is not True
    assert o.contains(exp(-x)*sin(exp(x))) is not True
    assert o.contains(exp(-4*x)*sin(exp(x))) is True
    assert o + exp(-x)*sin(exp(x)) != o
    assert Ci(x).aseries(x, 3) == sin(x)/x - cos(x)/x**2 + order(x**-3, (x, oo))
    points: list[Basic] = [Rational(10**k) for k in (3, 4, 5)]
    for e in (Ci(x) + cos(x/(x**2 + 1)), Ci(x) + exp(x/(x**2 + 1))*cos(x/(x**2 + 1)), Si(x) + cos(1/x)):
        found = e.series(x, oo, 3)
        assert found.has(sin(x)) and found.has(cos(x)), (e, found)
        _assert_expansion(e, found, x, points)


def test_sine_of_an_argument_written_with_a_pole_at_zero() -> None:
    # the bug: cos(1/(x*(1 + x**(-2)))), which is cos(x/(x**2 + 1)), was a PoleError at 0, its argument
    # being nan there (SymPy has the same)
    from sympy_extras.core import Rational
    from sympy_extras.functions import cos, sin
    x = Symbol('x')
    assert cos(1/(x*(1 + x**-2))).series(x, 0, 3) == 1 - x**2/2 + order(x**3, x)
    assert sin(1/(x + 1/x)).series(x, 0, 4) == x - 7*x**3/6 + order(x**4, x)
    _assert_expansion(sin(1/(x + 1/x)), sin(1/(x + 1/x)).series(x, 0, 6), x, [Rational(1, 10**k) for k in (2, 3)])


def test_power_of_a_series_which_stops_short() -> None:
    # the bug: the series of Shi(sqrt(x)) to O(x**4) is sqrt(x) + x**(3/2)/18 + O(x**2), and Pow's series
    # dropped its order term: 1/Shi(sqrt(x)) was the geometric series of 1/(sqrt(x) + x**(3/2)/18),
    # 1/sqrt(x) - sqrt(x)/18 + x**(3/2)/324 + ..., and so was (gamma(x + 1/2)/gamma(x))/Shi(1/sqrt(x)) at oo
    from sympy_extras.core import Rational, oo
    from sympy_extras.functions import Shi, Si, gamma, sqrt
    x = Symbol('x')
    assert (1/Shi(sqrt(x))).series(x, 0, 3) == (1/sqrt(x) - sqrt(x)/18 + 23*x**Rational(3, 2)/16200
                                               - 209*x**Rational(5, 2)/14288400 + order(x**3, x))
    small: list[Basic] = [Rational(1, 10**k) for k in (4, 6, 8)]
    for e in (1/Shi(sqrt(x)), 1/Si(sqrt(x)), Shi(sqrt(x))**Rational(-3, 2), 1/Si(x**Rational(2, 3))):
        for n in (2, 3, 4):
            _assert_expansion(e, e.series(x, 0, n), x, small)
    e = gamma(x + Rational(1, 2))/gamma(x)/Shi(1/sqrt(x))
    _assert_expansion(e, e.series(x, oo, 3), x, [Rational(10**k) for k in (3, 4, 5)])


def test_function_of_an_argument_with_fractional_powers() -> None:
    # the bug: the Taylor series in x of f(a) needs an argument a with a power series in x; with
    # zeta(2 + x**(3/2)) to O(x**2) the first derivative was 0 at 0, the second (infinite) was not reached
    # and the series was pi**2/6 + O(x**2), sin(1 + x**(3/2)) was sin(1) + O(x**2), atan(1 + x**(3/2)) was
    # pi/4 + O(x**2) (SymPy has the same)
    from sympy_extras.core import Rational
    from sympy_extras.functions import atan, besselj, cos, erf, sin, zeta
    x = Symbol('x')
    t = x**Rational(3, 2)
    assert sin(1 + t).series(x, 0, 2) == sin(1) + t*cos(1) + order(x**2, x)
    assert atan(1 + t).series(x, 0, 2) == atan(1) + t/2 + order(x**2, x)
    assert zeta(2 + t).series(x, 0, 2) != zeta(2) + order(x**2, x)
    small: list[Basic] = [Rational(1, 10**k) for k in (4, 6, 8)]
    for e in (sin(1 + t), atan(1 + t), 1/(2 + sin(1 + t)), erf(1 + t + x**3), besselj(0, 1 + t)):
        for n in (2, 3):
            _assert_expansion(e, e.series(x, 0, n), x, small)


def test_leading_term_of_terms_which_cancel_on_the_side_only() -> None:
    # the bug: x**(-1/3) - (1/x)**(1/3) is 0 for x > 0 only, and the leading term of
    # (1/x + 1)**(1/3) - (1/x)**(1/3) was (x**(1/3)*(1/x)**(1/3) - 1)/x**(1/3), which is 0 for x > 0 and does
    # not tend to 0 for x < 0; that of sqrt(1/x**2 + 1/x) - 1/x was (x*sqrt(x**(-2)) - 1)/x (SymPy has the same)
    from sympy_extras.core import Rational
    from sympy_extras.functions import sqrt
    x = Symbol('x')
    assert ((1/x + 1)**Rational(1, 3) - (1/x)**Rational(1, 3)).as_leading_term(x) == x**Rational(2, 3)/3
    assert (sqrt(1/x**2 + 1/x) - 1/x).as_leading_term(x) == Rational(1, 2)


def test_function_of_an_argument_flat_at_zero() -> None:
    # the bug: the generic expansion took the function at x = 0 by substitution, and exp(-1/x) has no
    # value there: elliptic_k(exp(-1/x)).series(x, 0, 2) was elliptic_k(polar_lift(nan)) + O(x**2), and so
    # was elliptic_k(exp(-x)) at oo
    from sympy_extras.core import oo, pi
    from sympy_extras.functions import elliptic_e, elliptic_k, exp
    x = Symbol('x')
    assert elliptic_k(exp(-1/x)).series(x, 0, 2) == pi/2 + order(x**2, x)
    assert elliptic_k(exp(-x)).series(x, oo, 2) == pi/2 + order(x**-2, (x, oo))
    assert (elliptic_e(exp(-x))/x).series(x, oo, 3) == pi/(2*x) + order(x**-3, (x, oo))


def _assert_leading(e: Basic, lead: Basic, x: Symbol, points: list[Basic]) -> None:
    """``e/lead`` tends to 1 at the points, which go to the point of the
    leading term."""
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.expr import Expr
    assert isinstance(e, Expr) and isinstance(lead, Expr)
    deviations = []
    for point in points:
        ratio = numeric_value((e/lead).subs(x, point), 300)
        assert ratio is not None, (e, lead, point)
        deviations.append(abs(ratio - 1))
    assert deviations[-1] < 0.05 and deviations[-1] <= deviations[0], (e, lead, deviations)


def test_leading_terms_of_special_functions_from_their_series() -> None:
    # the bug: the leading terms of polylog(2, x), loggamma(x), lowergamma(a, x), expint(2, x),
    # elliptic_k(x) and airyai(x) at 0 raised NotImplementedError ("has no _eval_as_leading_term
    # routine"); those of elliptic_k(1 - x), loggamma(1/x), expint(2, 1/x) and airyai(1/x) were the
    # functions themselves, their singular or decaying terms lost
    from sympy_extras.core import Integer, Rational, pi
    from sympy_extras.functions import (airyai, airybi, elliptic_k, exp, expint, log, loggamma, lowergamma, polylog,
                                        uppergamma)
    x = Symbol('x')
    a = Symbol('a')
    assert polylog(2, x).as_leading_term(x) == x
    assert loggamma(x).as_leading_term(x) == -log(x)
    assert elliptic_k(x).as_leading_term(x) == pi/2
    assert lowergamma(a, x).as_leading_term(x) == x**a/a
    assert expint(2, x).as_leading_term(x) == 1
    small: list[Basic] = [Rational(1, 10**k) for k in (4, 8, 12)]
    for e in (polylog(2, x), polylog(3, x**2 + x), loggamma(x), lowergamma(Rational(1, 3), x),
              lowergamma(Rational(-1, 2), x**2), uppergamma(Integer(-2), x), uppergamma(Integer(0), x),
              expint(Rational(1, 3), x), elliptic_k(1 - x), airyai(x), airybi(2*x)):
        _assert_leading(e, e.as_leading_term(x), x, small)
    # at infinity, as the leading terms of f(1/x) at 0
    for e in (loggamma(1/x), expint(Integer(2), 1/x), airyai(1/x), airybi(1/x)):
        lead = e.as_leading_term(x)
        assert not isinstance(lead, type(e)), (e, lead)
        _assert_leading(e, lead, x, [Rational(1, 10), Rational(1, 100), Rational(1, 1000)])
    assert expint(Integer(2), 1/x).as_leading_term(x) == x*exp(-1/x)


def test_series_of_incomplete_gamma_functions_at_zero() -> None:
    # the bug: lowergamma(a, x) at 0 had the series 0**(a - 1)*x + ... (the generic expansion by
    # derivatives) and lowergamma(1/3, x), uppergamma(1/3, x) raised PoleError; expint(1/3, x) was
    # expint(1/3, 0) - x*expint(-2/3, 0) + ..., without the term gamma(2/3)/x**(2/3), and so was
    # expint(n, x) for a symbolic n
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.functions import expint, gamma, lowergamma, sin, uppergamma
    from sympy.testing.pytest import raises
    x = Symbol('x')
    small: list[Basic] = [Rational(1, 10**k) for k in (4, 6, 8)]
    for e in (lowergamma(Rational(1, 3), x), lowergamma(Rational(-1, 2), x**2), lowergamma(Rational(5, 2), sin(x)),
              uppergamma(Rational(1, 3), x), uppergamma(Integer(0), x), uppergamma(Integer(-2), x),
              uppergamma(Rational(5, 2), 2*x), expint(Rational(1, 3), x), expint(Rational(5, 2), x),
              expint(Rational(-1, 2), x**2)):
        for n in (2, 4):
            _assert_expansion(e, e.series(x, 0, n), x, small)
    a = Symbol('a')
    assert lowergamma(a, x).series(x, 0, 2).removeO() != 0
    # a symbolic order known to be no integer: the term gamma(1 - n)*x**(n - 1) is there
    nu = Symbol('nu', integer=False)
    found = expint(nu, x).series(x, 0, 3)
    assert found.has(gamma(1 - nu))
    third = found.subs(nu, Rational(1, 3))
    _assert_expansion(expint(Rational(1, 3), x), third, x, small)
    # an order which may be an integer: no series (it has a logarithm at x**(n - 1) then)
    raises(PoleError, lambda: expint(Symbol('k'), x).series(x, 0, 3))


def test_asymptotic_series_of_airy_functions() -> None:
    # the bug: airyai(x) and airybi(x) at oo and -oo raised PoleError ("Asymptotic expansion of AiryAi
    # around [oo] is not implemented"); DLMF 9.7.5, 9.7.7, 9.7.9, 9.7.11
    from sympy_extras.core import Integer, oo
    from sympy_extras.functions import airyai, airybi
    x = Symbol('x')
    from sympy_extras.core.evalf import numeric_value
    for f in (airyai, airybi):
        for e, n in ((f(x), 3), (f(x), 5), (f(x**2), 4)):
            # at oo the factor exp(-+2*x**(3/2)/3) of the series: the error relative to the function
            found = f(x).series(x, oo, n) if e == f(x) else e.series(x, oo, n)
            orders = [o for o in found.atoms(Order) if isinstance(o, Order)]
            assert len(orders) == 1, found
            zeros: dict[Basic, Basic] = {orders[0]: Integer(0)}
            series = found.xreplace(zeros)
            for point in (Integer(10), Integer(40), Integer(160)):
                relative = numeric_value(((e - series)/e).subs(x, point), 300)
                bound = numeric_value(orders[0].expr.subs(x, point), 300)
                assert relative is not None and bound is not None
                assert abs(relative) < 10*abs(bound), (e, point, found)
        for n in (3, 5):
            _assert_expansion(f(x), f(x).series(x, -oo, n), x, [Integer(-10), Integer(-40), Integer(-160)])


def test_no_leading_term_from_a_series_with_the_function_at_a_pole() -> None:
    # the generic series of lowergamma(x, 2) at x = 0 starts with lowergamma(0, 2), at the pole of the
    # function: no leading term (it was taken as one, and the Laplace transform of b/(t + a), whose
    # Mellin route takes the limit of a product with lowergamma(h*exp_polar(I*pi), a*s), was -oo)
    from sympy.testing.pytest import raises
    from sympy_extras.core import I, Integer, Symbol, pi
    from sympy_extras.functions import exp_polar, lowergamma
    x = Symbol('x')
    raises(NotImplementedError, lambda: lowergamma(x, Integer(2)).as_leading_term(x))
    raises(NotImplementedError, lambda: lowergamma(x*exp_polar(I*pi), Integer(2)).as_leading_term(x))


def test_functions_of_an_argument_flat_at_zero() -> None:
    # the bug: besselj(0, exp(-1/x)).series(x, 0, 3) and its leading term raised PoleError ("Cannot expand
    # exp(-1/x) around 0"), exp(-1/x) being smaller than every power of x, and the leading term of
    # gamma(1 + exp(-1/x)) was nan
    from sympy_extras.functions import besseli, besselj, erf, exp, gamma
    x = Symbol('x')
    assert besselj(0, exp(-1/x)).series(x, 0, 3) == 1 + order(x**3, x)
    assert besseli(0, exp(-1/x)).series(x, 0, 3) == 1 + order(x**3, x)
    assert besselj(0, exp(-1/x)).as_leading_term(x) == 1
    assert besselj(1, exp(-1/x)).as_leading_term(x) == exp(-1/x)/2
    assert erf(exp(-1/x)).series(x, 0, 2) == order(x**2, x)
    assert gamma(1 + exp(-1/x)).as_leading_term(x) == 1
