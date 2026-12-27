"""The Rust port against the Python on the round 27 of the Meijer G work:
the calls of the Python regression tests ``test_meijerg_MA.py`` (the new
table entries), ``test_meijerg_MD.py`` (series of exponentials),
``test_meijerg_ME.py`` (finite ranges, substitutions, cases of the
parameters), ``test_meijerg_MF.py`` (conditions of the theorems),
``test_meijerg_MH.py`` (branches, integration by parts),
``test_meijerg_MI.py`` (inversions and transforms) and
``test_meijerg_MJ.py`` (Fox H-functions). The Python tests compare the
values with quadratures; here the two must give the same expression."""
from __future__ import annotations

import re
from typing import Callable, Optional

import pytest

from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import E, Expr, Integer, Rational, Symbol, Tuple, oo, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.logic import true
from sympy_extras.core.parsing import parse
from sympy_extras.functions import atan, exp, factorial, meijerg
from sympy_extras.integrals import (foxh, meijer_branches, meijer_products, meijer_series, meijer_substitutions,
                                    meijer_transforms)
from sympy_extras.integrals.marichev import tidy
from sympy_extras.integrals.meijerint import (_find_splitting_points, meijerint_definite, meijerint_indefinite,
                                              meijerint_inversion, rewrite_single)
from sympy_extras.integrals.mellin import mellin_transform

from ..conftest import load

rc = load("sympy_extras_rs.core")

x, t = Symbol('x'), Symbol('t')
R = Rational

#: the symbols of the cases which are not plain ones
ASSUMED: dict[Basic, Basic] = {Symbol(name): Symbol(name, positive=True)
                               for name in ('a', 'b', 'c', 'w', 'r', 'k', 'nu', 'p', 'q')}
ASSUMED[Symbol('v')] = Symbol('v', real=True)
ASSUMED[Symbol('n')] = Symbol('n', integer=True, nonnegative=True)


def read(text: str) -> Expr:
    """The expression of a case, with the assumptions of its symbols."""
    found = parse(text).xreplace(ASSUMED)
    assert isinstance(found, Expr)
    return found


def symbol(e: Expr) -> Symbol:
    assert isinstance(e, Symbol)
    return e


def nested(r: object) -> object:
    """Tuples and lists as the nodes of the bridge."""
    if isinstance(r, (tuple, list)):
        return '(' + ', '.join(str(nested(u)) for u in r) + (',)' if len(r) == 1 else ')')
    return r


def outcome(f: Callable[[], object]) -> str:
    """The value printed, the numbers of the dummies left out."""
    try:
        r = f()
    except Exception as e:
        assert 'not ported' not in str(e), e
        return type(e).__name__
    if r is None or str(r) == 'NONE':
        return 'None'
    return re.sub(r'\b_?([a-zA-Z]+)_?\d+\b', r'\1', str(nested(r)))


def call(name: str, *args: Basic) -> object:
    return rc.logic_call('meijerint', [Symbol(name), *args])


def by_parts(f: Expr, v: Symbol) -> Optional[tuple[Expr, Basic]]:
    return meijer_products.integrate_by_parts(f, v, lambda g: meijerint_indefinite(g, v))


def python_call(name: str, a: list[Expr]) -> object:
    if name == 'definite':
        return meijerint_definite(a[0], symbol(a[1]), a[2], a[3])
    if name == 'definite_generic':
        return meijerint_definite(a[0], symbol(a[1]), a[2], a[3], cases=False)
    if name == 'indefinite':
        return meijerint_indefinite(a[0], symbol(a[1]))
    if name == 'inversion':
        return meijerint_inversion(a[0], symbol(a[1]), symbol(a[2]))
    if name == 'rewrite':
        return rewrite_single(a[0], symbol(a[1]), False)
    if name == 'series':
        return meijer_series.meijerint_series(a[0], symbol(a[1]))
    if name == 'zeta_mellin':
        return meijer_series.zeta_mellin_transform(a[0], symbol(a[1]), symbol(a[2]))
    if name == 'lerch_sum':
        return meijer_series.lerch_sum(a[0], a[1], a[2])
    if name == 'dirichlet_beta':
        return meijer_series.dirichlet_beta_value(a[0])
    if name == 'foxh':
        return foxh.foxh_integrate(a[0], symbol(a[1]))
    if name == 'mellin_foxh':
        return foxh.mellin_transform_foxh(a[0], symbol(a[1]), symbol(a[2]))
    if name == 'inverse_mellin':
        return meijer_transforms.inverse_mellin_transform(a[0], symbol(a[1]), symbol(a[2]), (a[3], a[4]))
    if name == 'hankel':
        return meijer_transforms.hankel_transform(a[0], symbol(a[1]), a[2], a[3])
    if name == 'inverse_hankel':
        return meijer_transforms.inverse_hankel_transform(a[0], symbol(a[1]), a[2], a[3])
    if name == 'sine':
        return meijer_transforms.sine_transform(a[0], symbol(a[1]), a[2])
    if name == 'cosine':
        return meijer_transforms.cosine_transform(a[0], symbol(a[1]), a[2])
    if name == 'rotate_bessel':
        return meijer_transforms.rotate_bessel(a[0])
    if name == 'continued':
        return meijer_branches.continued(a[0], symbol(a[1]))
    if name == 'constants':
        return meijer_branches.constants(a[0], symbol(a[1]))
    if name == 'in_integrand_terms':
        return meijer_branches.in_integrand_terms(a[0], a[1], symbol(a[2]))
    if name == 'candidates':
        return meijer_branches.candidates(a[0], a[1], symbol(a[2]))
    if name == 'expanded_terms':
        return meijer_products.expanded_terms(a[0], symbol(a[1]))
    if name == 'power_antiderivative':
        return meijer_products.power_antiderivative(a[0], symbol(a[1]))
    if name == 'integrate_by_parts':
        return by_parts(a[0], symbol(a[1]))
    if name == 'monomial_arguments':
        return meijer_substitutions.monomial_arguments(a[0], symbol(a[1]))
    if name == 'substitutions':
        return [(how, *((g.integrand, g.lower, g.upper) for g in pieces)) for how, pieces in
                meijer_substitutions.substitutions(a[0], symbol(a[1]), a[2], a[3])]
    raise ValueError(name)


CASES: list[tuple[str, ...]] = [
    ('definite', 'exp(-x**2)', 'x', '-oo', 'oo'),
    ('definite', 'exp(-x)*sin(x)', 'x', '0', 'oo'),
    ('definite', '(x+1)**3*exp(-x)', 'x', '0', 'oo'),
    ('definite', 'exp(-x**2)', 'x', '-1', '2'),
    ('definite', 'sin(sqrt(x**2+1))/sqrt(x**2+1)', 'x', '0', 'oo'),
    ('definite', '1/cosh(x)', 'x', '0', 'oo'),
    ('definite', '1/cosh(x)', 'x', '-oo', 'oo'),
    ('definite', 'sin(v*x)/x', 'x', '0', 'oo'),
    ('definite', 'sin(a*x)*cos(b*x)/x', 'x', '0', 'oo'),
    ('definite', 'elliptic_k(x**2)*x', 'x', '0', '1'),
    ('definite', 'elliptic_e(x**2)*x', 'x', '0', '1'),
    ('definite', 'elliptic_k(1/x**2)/x**3', 'x', '1', 'oo'),
    ('definite', 'x*exp(-sqrt(x**2+1))', 'x', '0', 'oo'),
    ('definite', 'exp(x-exp(x))', 'x', '-oo', 'oo'),
    ('definite', 'exp(-x)', 'x', '2', '0'),
    ('indefinite', 'erf(x**3)', 'x'),
    ('indefinite', 'Ei(-x)', 'x'),
    ('indefinite', 'x*Chi(x**2)', 'x'),
    ('indefinite', 'Ci(x**2)', 'x'),
    ('indefinite', '1/sqrt((x-I)**2-1)', 'x'),
    ('indefinite', 'Ei(x)', 'x'),
    ('indefinite', 'x*exp(-x**2)*erf(x)', 'x'),
    ('indefinite', 'exp(-x**2)*erf(x)', 'x'),
    ('indefinite', 'erf(x)**2', 'x'),
    ('indefinite', '(x+1)*sin(x)', 'x'),
    ('indefinite', 'x**m', 'x'),
    ('indefinite', 'x**m*erf(x)', 'x'),
    ('indefinite', 'sin(x)*besselj(0,x)', 'x'),
    ('indefinite', 'erf(p**3)', 'p'),
    ('indefinite', 'p*besselj(0,p)', 'p'),
    ('inversion', '1/(x**2+2*x+2)', 'x', 't'),
    ('inversion', 'gamma(x)/gamma(x+2)', 'x', 't'),
    ('inversion', 'gamma(x)/gamma(x+a)', 'x', 't'),
    ('inversion', '1/x**m', 'x', 't'),
    ('inversion', 'log(1+a/x)', 'x', 't'),
    ('inversion', 'log((x+a)/(x+b))', 'x', 't'),
    ('inversion', 'exp(2*x)/x', 'x', 't'),
    ('inversion', 'exp(-v*x)/x', 'x', 't'),
    ('inversion', '1/sqrt(x+a)', 'x', 't'),
    ('inversion', 'exp(-a/x)/x**nu', 'x', 't'),
    ('inversion', '(1-exp(-a*x))/x', 'x', 't'),
    ('inversion', '1/sqrt(x**2+2*x+5)', 'x', 't'),
    ('inversion', '(sqrt(x**2+a**2)-x)**nu/sqrt(x**2+a**2)', 'x', 't'),
    ('inversion', '(x+a)**(-b)', 'x', 't'),
    ('inverse_mellin', 'pi/sin(pi*s)', 's', 'x', '0', '1'),
    ('inverse_mellin', 'gamma(s)', 's', 'x', '-1', '0'),
    ('inverse_mellin', '1/s', 's', 'x', '0', 'oo'),
    ('inverse_mellin', '1/(s*(s+1))', 's', 'x', '0', 'oo'),
    ('hankel', 'exp(-r**2)', 'r', 'k', '0'),
    ('hankel', '1/(r**2+a**2)', 'r', 'k', '0'),
    ('sine', 'exp(-a*p)', 'p', 'w'),
    ('cosine', 'exp(-a*p)', 'p', 'w'),
    ('sine', '1/p', 'p', 'w'),
    ('series', 'p/sinh(p)', 'p'),
    ('series', 'p**(nu-1)/(exp(p)-1)', 'p'),
    ('series', 'p/(exp(p)+1)', 'p'),
    ('series', 'log(1-exp(-p))', 'p'),
    ('series', 'p**(nu-1)/(exp(p)+1)', 'p'),
    ('series', 'p**(nu-1)/cosh(p)', 'p'),
    ('series', '1/cosh(p)**2', 'p'),
    ('series', 'p**2/cosh(p)**2', 'p'),
    ('series', 'p**2/sinh(p)**2', 'p'),
    ('series', 'p**(nu-1)/(exp(p)-1)**2', 'p'),
    ('series', 'cos(b*p)/cosh(p)', 'p'),
    ('series', 'cosh(b*p)/cosh(p)', 'p'),
    ('series', 'sinh(b*p)/sinh(p)', 'p'),
    ('series', 'sin(b*p)/(exp(p)-1)', 'p'),
    ('series', 'sin(b*p)/(exp(p)+1)', 'p'),
    ('series', 'p**(nu-1)*exp(-a*p)/(1+exp(-p))', 'p'),
    ('series', 'p/(exp(a*p)+1)', 'p'),
    ('series', 'p*log(1-exp(-2*p))', 'p'),
    ('series', 'exp(-2*p)*log(exp(p)-1)', 'p'),
    ('series', 'polylog(2,-exp(-p))', 'p'),
    ('series', 'p/(exp(2*p)+exp(p)+1)', 'p'),
    ('series', 'p/(2*exp(p)-1)', 'p'),
    ('series', '1-tanh(p)', 'p'),
    ('series', 'p*exp(-p)*tanh(p)', 'p'),
    ('series', 'cosh(p/2)/cosh(p)', 'p'),
    ('series', 'Heaviside(2-p)/cosh(p)', 'p'),
    ('series', 'sin(1/p)/cosh(p)', 'p'),
    ('lerch_sum', '-1', '2', '1/2'),
    ('lerch_sum', '1/2', '2', '1'),
    ('lerch_sum', '-1', '1', '4/3'),
    ('lerch_sum', 'exp(2*I*pi/3)', '2', '1'),
    ('foxh', 'exp(-p)*besselj(0,p**sqrt(2))', 'p'),
    ('foxh', 'exp(-p)*besselj(0,p)', 'p'),
    ('foxh', 'exp(-p)*exp(-p**sqrt(2))', 'p'),
    ('foxh', 'exp(-p**sqrt(2))', 'p'),
    ('foxh', 'exp(-p)*exp(p**sqrt(2))', 'p'),
    ('foxh', 'exp(-p)*mittag_leffler(sqrt(2),1,-p)', 'p'),
    ('mellin_foxh', 'wright_phi(1/2,1,-p)', 'p', 's'),
    ('continued', 'lowergamma(2/3,x**6)', 'x'),
    ('continued', 'log(x**2)/2', 'x'),
    ('constants', 'Ei(x*exp_polar(I*pi))', 'x'),
    ('rewrite', 'polylog(2,-p)', 'p'),
    ('rewrite', 'laguerre(n,p)*exp(-p)', 'p'),
    ('rewrite', 'elliptic_k(-p)', 'p'),
    ('rewrite', 'legendre(n,1-2*p)*Heaviside(1-p)', 'p'),
    ('rewrite', 'besselj(a,p)*besselj(b,p)', 'p'),
    ('rewrite', 'airyai(p)', 'p'),
    ('rewrite', 'atan(p)', 'p'),
    ('rewrite', 'acot(2*p)', 'p'),
    ('rewrite', 'asinh(p)', 'p'),
    ('rewrite', 'acosh(p)*Heaviside(p-1)', 'p'),
    ('rewrite', 'acos(p)*Heaviside(1-p)', 'p'),
    ('rewrite', 'asin(p/2)*Heaviside(2-p)', 'p'),
    ('rewrite', 'acos(p**2)*Heaviside(1-p)', 'p'),
    ('rewrite', 'atan(a*p)', 'p'),
    ('rewrite', 'atan(m*p)', 'p'),
    ('rewrite', 'acos(p)*Heaviside(2-p)', 'p'),
    ('rewrite', 'airyaiprime(p)', 'p'),
    ('rewrite', 'airybi(p)', 'p'),
    ('rewrite', 'airybiprime(p)', 'p'),
    ('rewrite', 'polylog(3,-2*p)', 'p'),
    ('rewrite', 'polylog(2,p)', 'p'),
    ('rewrite', 'uppergamma(m,p)', 'p'),
    ('rewrite', 'lowergamma(m,p)', 'p'),
    ('rewrite', 'lowergamma(-2,p)', 'p'),
    ('rewrite', 'jn(1,p)', 'p'),
    ('rewrite', 'yn(2,3*p)', 'p'),
    ('rewrite', 'hankel1(m,p)', 'p'),
    ('rewrite', 'exp(-2*p)*assoc_laguerre(n,b,2*p)', 'p'),
    ('rewrite', 'exp(-p**2)*hermite(n,p)', 'p'),
    ('rewrite', '(1-p)**a*jacobi(n,a,b,2*p-1)*Heaviside(1-p)', 'p'),
    ('rewrite', 'legendre(n,p-1)*Heaviside(2-p)', 'p'),
    ('rewrite', 'elliptic_k(1-p)*Heaviside(1-p)', 'p'),
    ('rewrite', 'elliptic_e(1-p**2)*Heaviside(1-p)', 'p'),
    ('definite', 'airyai(p)', 'p', '0', 'oo'),
    ('definite', 'polylog(2,-p)/p**(3/2)', 'p', '0', 'oo'),
    ('definite', 'atan(p)/(p*(1+p**2))', 'p', '0', 'oo'),
    ('definite', 'uppergamma(a,p)*p', 'p', '0', 'oo'),
    ('definite', 'uppergamma(-3/2,p)*p', 'p', '0', 'oo'),
    ('definite', 'airyaiprime(p)*p', 'p', '0', 'oo'),
    ('definite', 'elliptic_k(x)', 'x', '0', '1'),
    ('definite', '1/(1+x**2)', 'x', '-1', '2'),
    ('definite', '(1+x**2)**(-3/2)', 'x', '1', '2'),
    ('definite', 'sqrt(1-x**2)', 'x', '-1', '1'),
    ('definite', 'exp(-a*x**2)', 'x', '-1', 'a'),
    ('definite', 'exp(-x**2)', 'x', '2', '-1'),
    ('definite', 'exp(-b*sqrt(x**2+a**2))', 'x', '0', 'oo'),
    ('definite', 'besselj(0,sqrt(x**2+1))*x*exp(-x**2)', 'x', '0', 'oo'),
    ('definite', 'exp(-a*x/(1+x))/(1+x)**2', 'x', '0', 'oo'),
    ('definite', 'exp(-a*x/(x-1))/(1-x)**2', 'x', '2', '5'),
    ('definite', 'exp(-v*x**2)', 'x', '0', 'oo'),
    ('definite', 'cos(v*x)*exp(-x)', 'x', '0', 'oo'),
    ('definite', 'x**2*exp(-x)*sin(x)', 'x', '0', 'oo'),
    ('definite', 'log(x)/(x**2+1)', 'x', '0', 'oo'),
    ('indefinite', 'x**2*Ei(-7*x/5)', 'x'),
    ('indefinite', 'Ei(-x/2)/sqrt(x)', 'x'),
    ('indefinite', 'x*besselj(1/3,x**2)', 'x'),
    ('indefinite', 'exp(-x**2)*erf(x)**2', 'x'),
    ('indefinite', 'sin(x)*Si(x)', 'x'),
    ('indefinite', 'x*erf(x)**2', 'x'),
    ('indefinite', 'exp(-x)*Ei(x)', 'x'),
    ('indefinite', '(x**2+2*x+3)*besselj(0,x)', 'x'),
    ('indefinite', '(x+1)**2*erf(x**3)', 'x'),
    ('indefinite', 'sin(x)+x*besselj(0,x)', 'x'),
    ('indefinite', '3', 'x'),
    ('indefinite', 'cos(x**m)/x**m', 'x'),
    ('inversion', 'exp(2*x)', 'x', 't'),
    ('inversion', 'exp(I*x)/x', 'x', 't'),
    ('inversion', 'exp(a*x)/(x+1)', 'x', 't'),
    ('inversion', 'exp(-c*x)/x', 'x', 't'),
    ('inversion', 'exp(-2*x)', 'x', 't'),
    ('inversion', 'exp(-a/x)/sqrt(x)', 'x', 't'),
    ('inversion', 'exp(a/x)/sqrt(x)', 'x', 't'),
    ('inversion', '(x+a)**(-nu)', 'x', 't'),
    ('inversion', 'exp(a/x)/x**nu', 'x', 't'),
    ('inversion', 'exp(-a*sqrt(x))/sqrt(x)', 'x', 't'),
    ('inversion', 'gamma(nu)*exp(-a*x)/x**nu', 'x', 't'),
    ('inversion', 'x**2', 'x', 't'),
    ('inversion', 'sqrt(x)', 'x', 't'),
    ('inversion', 'gamma(x)/gamma(x+1/2)', 'x', 't'),
    ('inversion', 'atan(1/x)', 'x', 't'),
    ('inversion', 'log(x)/x', 'x', 't'),
    ('inversion', 'x/(x**2+2*x+5)', 'x', 't'),
    ('inversion', 'exp(-x)/(x**2+2*x+2)', 'x', 't'),
    ('inverse_mellin', 'pi/(2*cos(pi*s/2))', 's', 'x', '-1', '1'),
    ('inverse_mellin', 'gamma(s)', 's', 'x', '-1/2', '1/2'),
    ('inverse_mellin', 'gamma(s)', 's', 'x', '0', 'oo'),
    ('hankel', 'exp(-a*r)', 'r', 'k', '0'),
    ('hankel', '1/r', 'r', 'k', '0'),
    ('hankel', 'exp(-a*r**2)', 'r', 'k', '0'),
    ('inverse_hankel', 'exp(-k**2/4)/2', 'k', 'r', '0'),
    ('sine', 'exp(-p**2)', 'p', 'w'),
    ('sine', 'p*exp(-p**2)', 'p', 'w'),
    ('cosine', 'exp(-p**2)', 'p', 'w'),
    ('cosine', '1/(p**2+1)', 'p', 'w'),
    ('zeta_mellin', '1/(exp(p)-1)', 'p', 's'),
    ('zeta_mellin', '1/sinh(p)', 'p', 's'),
    ('zeta_mellin', 'log(1+exp(-p))', 'p', 's'),
    ('dirichlet_beta', '1'),
    ('dirichlet_beta', '2'),
    ('dirichlet_beta', '3'),
    ('dirichlet_beta', '0'),
    ('dirichlet_beta', '-1'),
    ('dirichlet_beta', '-2'),
    ('dirichlet_beta', 's'),
    ('definite', 'sqrt(x)*exp(x)', 'x', '0', '1'),
    ('definite', 'exp(2*x)/sqrt(x)', 'x', '0', '1'),
    ('definite', 'besseli(0,x)*sqrt(1-x)', 'x', '0', '1'),
    ('definite', 'x*besseli(1,2*x)', 'x', '0', '1'),
    ('definite', 'cosh(x)/sqrt(1-x)', 'x', '0', '1'),
    ('definite', 'sinh(x)/x', 'x', '0', '1'),
    ('definite', 'sqrt(2-x)/sqrt(1-x)', 'x', '0', '1'),
    ('definite', '(1-x)**(3/2)*(2-x)**(1/3)', 'x', '0', '1'),
    ('definite', 'x*elliptic_k(x)', 'x', '0', '1'),
    ('definite', 'elliptic_k(x)/sqrt(1-x)', 'x', '0', '1'),
    ('definite', 'sqrt(x)*elliptic_e(x)', 'x', '0', '1'),
    ('definite', 'exp(x)*(1-x)**m', 'x', '0', '1'),
    ('definite', 'elliptic_k(x)*(1-x)**m', 'x', '0', '1'),
    ('definite', 'sqrt(x)*exp(x)', 'x', '0', '2'),
    ('definite', 'exp(-m*x)', 'x', '0', 'oo'),
    ('definite', 'sin(m*x)/x', 'x', '0', 'oo'),
    ('definite', 'x**(s-1)*besselj(z,x)', 'x', '0', 'oo'),
    ('definite', 'exp(-m*x)*sin(z*x)', 'x', '0', 'oo'),
    ('definite', 'exp(-sqrt(x**2+1))', 'x', '-oo', 'oo'),
    ('definite', 'exp(-a*x/(x-1))/(1-x)**2', 'x', '-2', '0'),
    ('definite', 'exp(-a*x/(x-1))/(1-x)**2', 'x', '-oo', '0'),
    ('definite_generic', 'sin(v*x)/x', 'x', '0', 'oo'),
    ('definite_generic', 'cos(v*x)*exp(-x)', 'x', '0', 'oo'),
    ('definite_generic', 'sin(a*x)*cos(b*x)/x', 'x', '0', 'oo'),
    ('continued', 'sqrt(x**2)', 'x'),
    ('continued', 'x**4*lowergamma(2/3,x**6)*(x**6)**(-2/3)', 'x'),
    ('constants', '(x**6)**(2/3)', 'x'),
    ('in_integrand_terms', 'x*log(x**4)/2', 'Ci(x**2)', 'x'),
    ('in_integrand_terms', '-x*expint(1,x)+exp(-x)', 'Ei(-x)', 'x'),
    ('candidates', 'x*log(x**4)/2', 'Ci(x**2)', 'x'),
    ('candidates', 'x*(x**6)**(2/3)', 'erf(x**3)', 'x'),
    ('expanded_terms', '(x+1)*sin(x)', 'x'),
    ('expanded_terms', '(x**2+2*x+3)*besselj(0,x)', 'x'),
    ('expanded_terms', 'sin(x)', 'x'),
    ('expanded_terms', '(x+1)**2*erf(x**3)', 'x'),
    ('power_antiderivative', 'x**m', 'x'),
    ('power_antiderivative', '3', 'x'),
    ('power_antiderivative', '1/x', 'x'),
    ('power_antiderivative', 'sin(x)', 'x'),
    ('integrate_by_parts', 'x**m*erf(x)', 'x'),
    ('integrate_by_parts', 'erf(x)**2', 'x'),
    ('integrate_by_parts', 'sin(x)*Si(x)', 'x'),
    ('monomial_arguments', 'exp(-x**2)*sin(x)', 'x'),
    ('monomial_arguments', 'sin(x+1)', 'x'),
    ('monomial_arguments', 'sqrt(x+1)', 'x'),
    ('substitutions', 'sin(sqrt(x**2+1))/sqrt(x**2+1)', 'x', '0', 'oo'),
    ('substitutions', 'exp(-a*x/(1+x))/(1+x)**2', 'x', '0', 'oo'),
    ('substitutions', 'exp(x-exp(x))', 'x', '-oo', 'oo'),
    ('rotate_bessel', 'besselj(0,I*p)'),
    ('rotate_bessel', 'exp(-p)'),
]


@pytest.mark.parametrize('case', CASES, ids=[' '.join(c)[:80] for c in CASES])
def test_agree(case: tuple[str, ...]) -> None:
    args = [read(text) for text in case[1:]]
    extra: list[Basic] = [Symbol('False')] if case[0] == 'rewrite' else []
    assert outcome(lambda: call(case[0], *args, *extra)) == outcome(lambda: python_call(case[0], args))


@pytest.mark.parametrize('text', ['acot(p)', 'asinh(p)', 'airyaiprime(p)', 'elliptic_k(-p)', 'jn(1,p)', 'uppergamma(2,p)',
                                  'acos(p)*Heaviside(1-p)', 'atan(p)', 'erfc(p)', 'besselj(1,p)*exp(-p)'])
def test_mellin_transforms(text: str) -> None:
    p, s = symbol(read('p')), Symbol('s')
    f = read(text)

    def python() -> object:
        found = mellin_transform(f, p, s)
        return None if found is None else (found.transform, found.strip[0], found.strip[1], found.condition)
    assert outcome(lambda: rc.logic_call('mellin', [Symbol('transform'), f, p, s])) == outcome(python)


def test_pairs_of_g_functions() -> None:
    # the cases of [P] 2.24.1 which were wrong or missing: a divergent
    # integral with a value, singular points outside the range and at the
    # same end
    pairs = [
        meijerg([], [R(-1, 2)], [0], [], 2*x)*meijerg([], [3], [0], [], x),
        meijerg([], [R(-1, 2)], [0], [], x)*meijerg([], [3], [0], [], 2*x),
        meijerg([], [2, R(3, 2)], [0, R(1, 3)], [], x)*meijerg([], [R(-5, 4)], [0], [], x),
        meijerg([], [1, R(3, 2)], [0, R(1, 3)], [], x)*meijerg([], [R(-5, 4)], [0], [], x)]
    for f in pairs:
        assert outcome(lambda: call('definite', f, x, Integer(0), oo)) == \
            outcome(lambda: meijerint_definite(f, x, Integer(0), oo)), f


def test_ranges_with_given_points() -> None:
    f, g = exp(-x**2), parse('elliptic_k(x**2)*x')
    half = parse('elliptic_k(1/x**2)/x**3')
    assert isinstance(g, Expr) and isinstance(half, Expr)
    zero: set[Expr] = {Integer(0)}
    for flag in (True, False):
        for integrand, upper in ((f, Integer(2)), (g, Integer(2)), (g, Integer(1))):
            assert outcome(lambda: call('up_to', integrand, x, upper, Symbol(str(flag)))) == \
                outcome(lambda: meijer_substitutions.integral_up_to(integrand, x, upper, flag)), (integrand, upper)
    assert outcome(lambda: call('finite', f, x, Integer(-1), Integer(2), Tuple(Integer(0)))) == \
        outcome(lambda: meijer_substitutions.finite_integral(f, x, Integer(-1), Integer(2), zero))
    assert outcome(lambda: call('half_line', half, x, Integer(1), Tuple(Integer(0)))) == \
        outcome(lambda: meijer_substitutions.half_line_integral(half, x, Integer(1), zero))


def test_constant_radicands_are_factored_by_tidy() -> None:
    value = -2*atan(sqrt(-2*E + 1 + exp(2))/(1 - E))
    # tidy(value, Tuple(facts), condition)
    assert outcome(lambda: rc.logic_call('marichev', [Symbol('tidy'), value, Tuple(), true])) == \
        outcome(lambda: tidy(value)) == 'pi/2'


def test_splitting_points() -> None:
    for text in ('exp(-(x-1)**2)', 'erf(2*x+3)*x', 'exp(-x**2)*sin(x-a)'):
        found = call('splitting_points', read(text), x)
        assert isinstance(found, Tuple)
        # (Python has a set)
        assert sorted(found.args, key=default_sort_key) == \
            sorted(_find_splitting_points(read(text), x), key=default_sort_key), text


def test_summations() -> None:
    c, j, k, n = Symbol('c'), Symbol('j', integer=True), Symbol('k', integer=True), Symbol('n', integer=True)
    term = factorial(j)/factorial(j + 1)**2
    for e in (Sum(c**(k**2/2 + k/2)/c**(k*(k + 1)/2), (k, 0, n - 1)),
              Sum(k*Sum(j*term, (j, 0, k - 1))/(k + 1), (k, 0, 0)),
              Sum(k*Sum(j*term, (j, 0, k - 1))/(k + 1), (k, 0, 2)),
              Sum(Sum(term, (j, 0, k - 1)), (k, 0, 1)),
              Sum(Sum(j, (j, 0, k)), (k, 0, 3)),
              Sum(Product(j + 1, (j, 0, k - 1)), (k, 0, 4))):
        assert outcome(lambda: rc.logic_call('sum_doit', [e])) == outcome(lambda: e.doit()), e
