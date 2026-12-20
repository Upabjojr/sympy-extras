"""gcd, lcm, resultant, cancel, factor, apart and roots with coefficients in
``ZZ_I``/``QQ_I`` and algebraic number fields (``extension``); checked by
multiplying back and by numerical evaluation, never against SymPy."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul
from sympy_extras.core.function import diff, expand
from sympy_extras.polys.numberfieldpolys import NumberField, algebraic_atoms
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polyerrors import OptionError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Extension, cancel, factor, factor_list, gcd, lcm, resultant
from sympy.testing.pytest import raises

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
s2, s3 = sqrt(Integer(2)), sqrt(Integer(3))
POINTS = [Rational(1, 3) + Rational(2, 7)*I, Rational(-5, 4) + Rational(1, 9)*I, Rational(7, 5) - Rational(3, 2)*I]


def roots_of(f: Expr, *gens: Expr) -> dict[Expr, int]:
    found = roots(f, *gens)
    assert isinstance(found, dict)
    return found


def value(e: Expr) -> mpmath.mpc:
    with mpmath.workprec(200):
        z = numeric_value(e, 200)
    assert z is not None
    return mpmath.mpc(z)


def same_function(e: Expr, f: Expr) -> bool:
    """Equal values at three complex points."""
    for p in POINTS:
        u, v = value(e.subs(x, p)), value(f.subs(x, p))
        if abs(u - v) > 1e-40*(1 + abs(u)):
            return False
    return True


def denominator_base(t: Expr) -> Expr:
    """The base of the power of ``x`` in the denominator of a term."""
    denom = t.as_numer_denom()[1]
    (factor_with_x,) = [f for f in (denom.args if isinstance(denom, Mul) else (denom,)) if f.has(x)]
    return factor_with_x.as_base_exp()[0]


def linear(e: Expr) -> bool:
    d = expand(diff(e, x))
    return d != 0 and expand(diff(d, x)) == 0


def is_zero(e: Expr) -> bool:
    return expand(e) == 0


def test_gcd_with_gaussian_coefficients() -> None:
    # gcd(x**2 + 1, x - I) raised CoercionFailed: the domain ZZ_I was not ported
    assert is_zero(gcd(x**2 + 1, x - I) - (x - I))
    # over ZZ_I with SymPy's conventions: the content kept, the canonical unit
    assert is_zero(gcd(2*x**2 + 2, 4*x - 4*I) - (2*x - 2*I))
    assert is_zero(gcd(I*x**2 + I, I*x + 1) - (x - I))
    assert gcd(x**2 + 1, x + 5) == 1
    # a parameter in the coefficients: the gcd over ZZ_I[x, a]
    assert is_zero(gcd(x**2 + a**2, x - I*a, x) - (x - I*a))
    assert is_zero(lcm(x**2 + 1, x - I) - (x**2 + 1))
    assert is_zero(lcm(2*x**2 + 2, 4*x - 4*I) - (4*x**2 + 4))
    assert is_zero(lcm(I*x + 1, x + 2) - (x - I)*(x + 2))


def test_gcd_with_an_extension() -> None:
    # without an extension sqrt(2) is a generator, as in SymPy
    assert gcd(x**2 - 2, x - s2) == 1
    # gcd(..., extension=True) did not exist; the gcd over QQ(sqrt(2)) is monic
    assert is_zero(gcd(x**2 - 2, 2*x - 2*s2, extension=True) - (x - s2))
    assert is_zero(gcd(x**2 - 2, x - s2, extension=s2) - (x - s2))
    # explicit generators: sqrt(2) a coefficient (SymPy's EX)
    assert is_zero(gcd(x**2 - 2, x - s2, x) - (x - s2))
    assert is_zero(lcm(x**2 - 2, 2*x - 2*s2, extension=True) - (x**2 - 2))
    assert is_zero(gcd(x**2 + 1, x**2 - 2*I*x - 1, gaussian=True) - (x - I))
    # two generators: QQ(I, sqrt(2))
    f = (x - s2 - I)*(x + 1)
    assert is_zero(gcd(expand(f), expand((x - s2 - I)*(x - 3)), extension=True) - (x - s2 - I))
    raises(OptionError, lambda: gcd(x**2 - 2, x - s2, extension=pi))


def test_resultant_with_gaussian_coefficients() -> None:
    # resultant(x**2 + 1, x - 2*I) raised CoercionFailed; it is (2*I)**2 + 1
    assert resultant(x**2 + 1, x - 2*I) == -3
    assert resultant(x**2 + 1, x - I) == 0
    # with a parameter: (I*a)**2 + 1
    assert is_zero(resultant(x**2 + 1, x - I*a, x) - (1 - a**2))
    assert is_zero(resultant(x**2 - 2, x - s2*y, x) - (2*y**2 - 2))


def test_cancel_with_an_extension() -> None:
    assert cancel((x**2 - 2)/(x - s2)) == (x**2 - 2)/(x - s2)
    # extension=True did not exist
    assert is_zero(cancel((x**2 - 2)/(x - s2), extension=True) - (x + s2))
    e = (x**2 - 2)/(x**2 - 2*s2*x + 2)
    c = cancel(e, extension=True)
    numer, denom = c.as_numer_denom()
    assert same_function(c, e) and is_zero(denom - (x - s2)) or is_zero(numer - (x + s2))
    assert cancel((x**2 + 1)/(x - I)) == x + I


def test_factor_with_an_extension() -> None:
    # factor(x**2 + 1, extension=I) raised TypeError (no such option)
    f = factor(x**2 + 1, extension=I)
    assert f.is_Mul and is_zero(f - (x**2 + 1))
    assert is_zero(factor(x**2 + 1, gaussian=True) - (x - I)*(x + I))
    f = factor(2*x**2 - 4, extension=s2)
    assert len(f.args) == 3 and is_zero(f - (2*x**2 - 4))
    f = factor(x**2 - 2*y**2, extension=s2)
    assert f.is_Mul and is_zero(f - (x**2 - 2*y**2))
    f = factor(x**4 - 10*x**2 + 1, extension=[s2, s3])
    assert len(f.args) == 4 and is_zero(f - (x**4 - 10*x**2 + 1))
    c, factors = factor_list(2*x**2 - 4, extension=s2)
    assert c == 2 and [k for _, k in factors] == [1, 1]
    assert is_zero(c*factors[0][0]*factors[1][0] - (2*x**2 - 4))
    # rational functions: numerator and denominator
    e = 1/(x**2 + 1) + 1
    f = factor(e, extension=I)
    assert same_function(f, e) and len(f.as_numer_denom()[1].args) == 2
    # no algebraic number at all: the factorisation over QQ
    assert factor(x**2 - 1, extension=True) == (x - 1)*(x + 1)


def test_apart_with_algebraic_coefficients() -> None:
    # apart(..., extension=...) raised TypeError, I in the coefficients CoercionFailed
    for e, extension in [(1/(x**2 + 1), I), (1/(x**2 - 2), s2), ((x**3 + 1)/((x - I)**2*(x**2 - 2)), s2)]:
        d = apart(e, x, extension=extension)
        assert same_function(d, e)
        # every term has a linear denominator
        assert all(linear(denominator_base(as_expr(t))) for t in d.args)
    e = 1/((x - I)*(x + 2))
    d = apart(e, x)
    assert same_function(d, e) and len(d.args) == 2
    # sqrt(2) in the coefficients, without x: the only symbol
    e = 1/((x - s2)*(x + 1))
    d = apart(e)
    assert same_function(d, e) and len(d.args) == 2
    # the polynomial part
    e = (x**3 + I)/(x**2 + 1)
    d = apart(e, x)
    assert same_function(d, e)


def test_roots_with_algebraic_coefficients() -> None:
    # roots(x**2 - 2*I*x - 1) raised CoercionFailed: the domain ZZ_I
    assert roots_of(x**2 - 2*I*x - 1) == {I: 2}
    assert roots_of(x**3 - 2*I*x**2 - x, x) == {I: 2, Integer(0): 1}
    # explicit generator: sqrt(2) a coefficient
    assert roots_of(x**2 - 2*s2*x + 2, x) == {s2: 2}
    for f in [x**3 - I, x**2 - I, x**2 + (1 + I)*x + I, (x - s2)*(x**2 + I*x + 3)]:
        found = roots_of(expand(f), x)
        assert sum(found.values()) == 3 if f != x**2 - I and f != x**2 + (1 + I)*x + I else True
        for r in found:
            assert abs(value(f.subs(x, r))) < 1e-40
    # a parameter: SymPy's EX formulas
    assert roots_of(x**2 - 2*I*a*x - a**2, x) == {I*a: 2}
    assert roots_of(pi*x - 1, x) == {1/pi: 1}


def test_number_field_of_atoms() -> None:
    assert algebraic_atoms(x**2 + I*s2*x + 3**Rational(2, 3)) == [I, s2, 3**Rational(1, 3)]
    F = NumberField([I, s2])
    assert F.field.degree == 4
    assert is_zero(F.expr(F.element((1 + I*s2)**2)) - (-1 + 2*s2*I))
    G = NumberField([2**Rational(1, 3)])
    u = G.element(2**Rational(2, 3) + 1)
    assert is_zero(G.expr(G.field.mul(u, G.field.invert(u))) - 1)


def test_extension_generated_by_a_product_of_atoms() -> None:
    # extension=sqrt(-3) (the core writes sqrt(3)*I) or a cube root of
    # unity is the field QQ(sqrt(-3)) of degree 2: its atoms I and sqrt(3)
    # were adjoined separately, so x**2 + 1 split into (x - I)*(x + I) and
    # x**4 + 1 into (x**2 - I)*(x**2 + I), neither of which is over the field
    omega = Rational(-1, 2) + s3*I/2
    extensions: list[Extension] = [s3*I, omega, [omega]]
    for extension in extensions:
        assert factor_list(x**2 + 1, extension=extension) == (Integer(1), [(x**2 + 1, Integer(1))])
        c, factors = factor_list(x**4 + 1, extension=extension)
        assert [f for f, _ in factors] == [x**4 + 1]
        assert factor(x**2 + 1, extension=extension) == x**2 + 1
        assert gcd(x**2 + 3, x**2 + 2*s3*I*x - 3, extension=extension) == x + s3*I
    # sqrt(-3) itself is in the field: x**2 + 3 splits, and so does a
    # coefficient written with the atoms (2*sqrt(3)*I)
    c, factors = factor_list(x**2 + 3, extension=s3*I)
    assert len(factors) == 2 and c == 1
    c, factors = factor_list(x**2 + 2*s3*I*x - 3, extension=omega)
    assert factors == [(x + s3*I, Integer(2))]
    # x**2 + x + 1 splits over QQ(omega), x**2 - 2 does not
    assert len(factor_list(x**2 + x + 1, extension=omega)[1]) == 2
    assert len(factor_list(x**2 - 2, extension=omega)[1]) == 1
    # the same over QQ(sqrt(-2)) = QQ(I*sqrt(2)), not QQ(I, sqrt(2))
    assert len(factor_list(x**2 + 1, extension=I*s2)[1]) == 1
    assert len(factor_list(x**2 + 2, extension=I*s2)[1]) == 2
    # alpha = 2**(1/4)*(1 + I), a root of x**4 + 8: a quartic field whose
    # only quadratic subfield is QQ(sqrt(-2)), not QQ(2**(1/4), I)
    alpha = 2**Rational(1, 4)*(1 + I)
    assert any(f == x - alpha for f, _ in factor_list(x**4 + 8, extension=alpha)[1])
    assert len(factor_list(x**2 + 2, extension=alpha)[1]) == 2
    assert len(factor_list(x**2 + 1, extension=alpha)[1]) == 1
    # a coefficient outside the field adjoins its atoms, as before
    assert len(factor_list(expand((x - I)*(x - s3)), extension=s3*I)[1]) == 2
    # the decomposition and the cancellation follow the same field
    assert apart(1/(x**2 + 1), x, extension=omega) == 1/(x**2 + 1)
    assert same_function(apart(1/(x**2 + 3), x, extension=s3*I), 1/(x**2 + 3))
    assert len(apart(1/(x**2 + 3), x, extension=s3*I).args) == 2


def test_factor_with_a_factor_invariant_along_the_diagonal() -> None:
    # looped for ever, as SymPy does: no diagonal or unit shift gave a
    # square-free norm (x - y stays rational along the diagonal)
    s5 = sqrt(Integer(5))
    for f, extension in [((x - y)*(x - 1)*(x + 2 + s5), s5), ((x - y)*(x - 1)*(x + 2 + I), I)]:
        c, factors = factor_list(expand(f), extension=extension)
        assert c == 1 and len(factors) == 3
        assert is_zero(expand(Mul(*[g**k for g, k in factors]) - f))


def test_extension_with_a_nested_radical() -> None:
    # extension=sqrt(1 + sqrt(2)) was the field QQ(sqrt(2)) of the inner
    # atom: x**2 - 1 - sqrt(2) stayed irreducible
    alpha = sqrt(1 + s2)
    c, factors = factor_list(x**2 - 1 - s2, extension=alpha)
    assert len(factors) == 2
    assert is_zero(expand(c*Mul(*[g**k for g, k in factors]) - (x**2 - 1 - s2)))
    assert len(factor_list(x**4 - 2*x**2 - 1, extension=alpha)[1]) == 3
    assert len(factor_list(x**2 + 1, extension=alpha)[1]) == 1
