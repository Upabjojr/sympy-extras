# Behaviour decisions and conventions

Some questions have more than one defensible answer: a relation at a point
where one of its sides is undefined, a limit at an exceptional value of a
parameter, the numbering of a sequence. This page lists the choices made
here, each with the reason and the way to get the other behaviour when there
is one. The examples are run by the tests, so the page cannot drift from the
code. A new decision of this kind is added here and in the docstring of the
function (see AGENTS.md).

| Question | Choice | The other behaviour |
| --- | --- | --- |
| [A disjunction with an undefined part, in `solve`](#a-disjunction-with-an-undefined-part) | the point is no solution | `domain_rule='branch'` |
| [A single relation with an undefined side](#a-relation-with-an-undefined-side) | it does not hold | substitute the point |
| [A disjunction with an undefined part, in `simplify`](#simplify-reads-each-relation-on-its-own) | each relation on its own | `solve` |
| [Isolated values of the parameters](#isolated-values-of-the-parameters) | cases in the answer | `special_values=False` (`indefinite_integral`) |
| [Parameters in limits](#limits-are-generic) | generic value | `cases=True` |
| [Limits under assumptions with no assumption on a parameter](#limits-under-assumptions-with-parameters-of-unknown-sign) | real parameters, cases of every sign and of the degenerate values | state the assumptions |
| [Powers of sines and cosines with symbolic exponents](#powers-of-sines-and-cosines-with-symbolic-exponents) | `2F1` in `sin(u)**2`, cases for negative odd exponents | none |
| [Limits of functions growing faster than their argument](#limits-of-functions-of-unknown-growth) | unevaluated | none |
| [Order terms at another point, in `gruntz`](#limits-of-functions-of-unknown-growth) | `NotImplementedError` | none |
| [Parameters in matrices](#matrices-are-generic) | generic value | `parametric_cases` |
| [First values of a recurrence](#the-first-values-of-a-recurrence) | free | none |
| [Satisfiable with nothing to assign](#satisfiable-with-nothing-to-assign) | `True` | none |
| [Sums over reversed ranges](#sums-over-reversed-ranges) | Karr's convention | none |
| [Divergent integrals](#divergent-integrals) | `oo` or `-oo` when of one sign | none |
| [Jumps of antiderivatives](#antiderivatives-may-jump) | allowed at poles of `tan` | the definite integral |
| [A delta at an end of the range](#a-delta-at-an-end-of-the-range) | half of it counts | move the end |
| [Decimals in a definite integral](#decimals-in-a-definite-integral) | integrated as the rationals written, a decimal value | `nsimplify` the result of a symbolic integral |
| [The quadrature of a delta function](#the-quadrature-of-a-delta-function) | no value | `doit` |
| [Powers of exponentials in antiderivatives](#powers-of-exponentials-in-antiderivatives) | checked for a complex variable (and the Meijer G antiderivatives for negative parameters) | a real variable, positive parameters |
| [Powers of exponentials in antiderivatives](#powers-of-exponentials-in-antiderivatives) | checked for a complex variable | a real variable |
| [Integrals over a set](#integrals-over-a-set) | Lebesgue measure: points weigh nothing, overlaps count once | `definite_integral` per interval |
| [A pole of a linear denominator in the range](#a-pole-of-a-linear-denominator-in-the-range) | no value, unless the numerator vanishes there | none |
| [The series of an indefinite integral](#the-series-of-an-indefinite-integral) | the terms integrated, no constant at the point | the series of `doit()` |
| [Antiderivatives off the real line](#antiderivatives-off-the-real-line) | right for complex `x`, or refused | a real variable |
| [Hyperbolic answers of `risch_integrate`](#hyperbolic-and-inverse-functions-in-the-risch-algorithm) | written through `cosh`, `sinh`, `tanh` when shorter, up to a constant | `rewrite_complex=True` |
| [Inverse functions with a square root in `risch_integrate`](#hyperbolic-and-inverse-functions-in-the-risch-algorithm) | the parameter of the conic, a case where the argument is constant | none |
| [The derivative with respect to `f(x)`](#the-derivative-with-respect-to-a-function) | `f(x)` is independent | none |
| [Special polynomials of other monomials, in the Risch algorithm](#special-polynomials-of-other-monomials) | computed for linear and some Riccati monomials, else `NotImplementedError` | none |
| [Which solution of a Risch differential equation](#which-solution-of-a-risch-differential-equation) | any one; `sqrt(-1)` in the field only when `I` is in the data | the parametric form for all of them |
| [Sums of extended real numbers](#sums-of-extended-real-numbers) | `ask` leaves them open | none |
| [Infinite and generic symbols](#infinite-and-generic-symbols) | a plain symbol is finite, `x - x` of an infinite one `nan` | declare the symbol |
| [The logarithm of a product with `zoo`](#the-logarithm-of-a-product-with-zoo) | not finite, `0*log(zoo*b)` is `nan` | none |
| [Numerical values which cancel to 0](#numerical-values-which-cancel-to-0) | proved, or 0 again at 1024 bits | none |
| [Series of undefined functions](#series-of-undefined-functions) | taken as analytic | none |
| [The derivative of a `Piecewise` at a point](#the-derivative-of-a-piecewise-at-a-point) | the derivative of the function there | none |
| [Polynomials in `f(x)` or `x + 1`](#polynomials-in-a-function) | the generator is a variable | none |
| [The numbering of `motzkin`](#the-numbering-of-motzkin) | `motzkin(n)` is `M_n` | none |
| [The Hurwitz zeta at `a = 0, -1, ...`](#the-hurwitz-zeta-at-nonpositive-integers) | the limit from the right in `a` | none |
| [The gamma form of `binomial`](#the-gamma-form-of-binomial) | generic, `nan` at its poles | evaluate `binomial` first |
| [Symbols and points](#symbols-and-points) | a symbol is no point | none |
| [The order in `srepr`](#the-order-in-srepr) | the printing order | none |
| [Only exact solutions](#only-exact-solutions) | `solve` returns no decimals | SymPy's `nsolve`, mpmath's `findroot` |
| [Infinitely many integer solutions](#infinitely-many-integer-solutions) | families in `k, p, q` | none |
| [The gcd with 0](#the-gcd-over-the-rationals) | not made monic | `Poly.gcd` |
| [The domain of a `Poly` with irrational coefficients](#the-domain-of-a-poly-with-irrational-coefficients) | SymPy's: `ZZ[pi]`, `EX` for algebraic numbers | `domain='EX'`; `extension=True` in `Poly`, `gcd`, `factor`, `cancel` |
| [A `Poly` over a number field](#a-poly-over-a-number-field) | equal to the same polynomial over `QQ`; another number joins the fields; a parameter gives `EX` | compare `domain` too; build the `Poly` with the `extension` wanted |
| [`expand` and `Piecewise`](#expand-and-piecewise) | branches left alone | none |
| [The derivative of a `RootSum` with moving roots](#the-derivative-of-a-rootsum-with-moving-roots) | through the simple roots; unevaluated for repeated ones | none |
| [Derivatives in a tower of the Risch algorithm](#derivatives-in-a-tower-of-the-risch-algorithm) | `recognize_derivative`: up to a polynomial in `t` | none |
| [Laurent series in a tower](#laurent-series-in-a-tower) | in powers of `t - alpha`, at all the zeros | none |
| [Undefined functions in definite integrals](#undefined-functions-in-definite-integrals) | smooth: `f(b) - f(a)` for `f'` | none |
| [Square roots of `A + A*sin(u)`](#square-roots-of-one-plus-a-sine) | continuous on the real line, with `floor(re(u)/pi)` | none |
| [Conditions `Eq(x, c)` in a definite integral](#conditions-of-measure-zero-in-a-definite-integral) | weigh nothing | none |
| [The limit of partial sums](#the-limit-of-partial-sums) | the series, unevaluated where it diverges | none |
| [A symbolic power in a series](#a-symbolic-power-in-a-series) | `1/(x**D - 1)` kept as a coefficient | none |
| [Parameters in the Risch algorithm](#parameters-in-the-risch-algorithm) | generic: transcendental over the rationals | substitute the value first |

## Undefined points

### A disjunction with an undefined part

Over the reals, a point where any part of the formula is undefined is no
solution, even if another alternative holds there. This is the rule of
Mathematica's `Reduce` over the reals: no answer rests on a formula which has
no meaning at the point. With `domain_rule='branch'` a relation is false
where it is undefined and the other alternatives still count. Details in
[solvers.md](solvers.md) and in `sympy_extras.solvers.domainrule`.

```python
>>> from sympy_extras.core import symbols, Eq, Ne, sqrt, oo
>>> from sympy_extras.sets import Reals
>>> from sympy_extras.assumptions.solve import solve
>>> x, y, a, b, n, k = symbols('x y a b n k')
>>> solve((sqrt(x) > 1) | (x < 0), x, domain=Reals)
Interval.open(1, oo)
>>> solve((sqrt(x) > 1) | (x < 0), x, domain=Reals, domain_rule='branch')
Union(Interval.open(-oo, 0), Interval.open(1, oo))

```

### A relation with an undefined side

A relation does not hold where one of its sides is undefined, and neither
does its negation: `Ne(1/x, -1)` excludes `x = 0`, in `solve` and in
`simplify`. Substituting 0 gives `True` instead, as in SymPy, because the
substitution compares the value `zoo` of `1/0` with -1.

```python
>>> from sympy_extras.assumptions.refine import simplify
>>> simplify(Ne(1/x, -1))
Ne(x, -1) & Ne(x, 0)
>>> Ne(1/x, -1).subs(x, 0)
True

```

### `simplify` reads each relation on its own

`simplify` rewrites the relations of a formula one by one, so in a
disjunction it keeps a point where one alternative is undefined and another
holds. That is the rule `'branch'` above, not the default of `solve`: solve
the original formula, not the simplified one, when such points matter. The
two were left different because the case is rare, and because the answer of
`simplify` agrees there with the substitution of the point.

```python
>>> f = Ne(1/x, -1) | Eq(x, 0)
>>> simplify(f, domain=Reals)
(x > -1) | (x < -1)
>>> f.subs(x, 0)
True
>>> solve(f, x, domain=Reals).contains(0)
False

```

## Parameters

### Isolated values of the parameters

Where a closed form fails at an isolated value of a parameter and the problem
does not, the value gets a case of its own; it is not left out "by
convention". This holds for integrals, sums, solutions of differential
equations and recurrences, and symbolic functions of matrices. The values
which are found, and those which are not, are described in
`sympy_extras/_special_values.py`.

```python
>>> from sympy_extras.functions import cos, exp
>>> from sympy_extras.integrals.definite import definite_integral
>>> from sympy_extras.concrete.summations import summation
>>> definite_integral(cos(a*x), (x, 0, 1))
Piecewise((1, Eq(a, 0)), (sin(a)/a, True))
>>> summation(a**k, (k, 0, n))
Piecewise((n + 1, Eq(a, 1)), ((1 - a**(n + 1))/(1 - a), True))

```

The powers `M**n` of a singular matrix follow the same rule at the small
values of `n`, which Mathematica leaves out.

The solutions of an equation are generic unless `cases=True` is given:

```python
>>> solve(a*x - b, x)
{b/a}
>>> solve(a*x - b, x, cases=True)
Union(ConditionSet(x, Eq(a, 0) & Eq(b, 0), Complexes), ConditionSet(x, Ne(a, 0), {b/a}))

```

### Limits are generic

`limit` gives the value for generic parameters, as SymPy and Mathematica do.
Cases by default would branch most limits with a parameter, and every
integral, sum and series built on them. `cases=True` adds them
([assumptions.md](assumptions.md)).

```python
>>> from sympy_extras.core.limits import limit
>>> limit(x/(x + b), x, 0), limit(x/(x + b), x, 0, cases=True)
(0, Piecewise((1, Eq(b, 0)), (0, True)))

```

### Limits under assumptions with parameters of unknown sign

`assumptions.limits.limit` takes the parameters as real numbers and splits
the answer into the sign cases the computation depends on. A value of a
parameter at which the generic value is not defined (a base of a power
which vanishes there), or at which the degree of a polynomial in the
variable drops (its leading coefficient vanishes), gets the cases of the
sign of that expression, not of the differences of the parameters
(sympy/sympy#5172: `r = -1` makes `n + r*(n - r + 1)` a constant). A
direction of an infinity which turns with a parameter, `oo*exp(I*pi*c)`,
is a value: the sign of its real factor is split, not that of the complex
number. The alternative, the generic value only, is `core.limits.limit`.

```python
>>> from sympy_extras.assumptions.limits import limit as limit_under
>>> c = symbols('c')
>>> e = ((-n*(n + 2))**c - 2*(-n*(n + 3)/2)**c - n)/(n**c - n)
>>> limit_under(e, n, oo, assumptions=c > 1)
(-oo)*exp(I*pi*(c - 1))

```

### Limits of functions of unknown growth

Gruntz's algorithm compares the growth of the parts of an expression. SymPy's
version puts every function in the growth class of its argument. That is
wrong for `bernoulli`, `euler`, `bell`, `genocchi`, `andre`, `partition`,
`motzkin`, `tribonacci`, `lucas` and `subfactorial`: they grow faster than
any power of their argument. Here, when the argument of one of these goes to
an infinity, the limit stays unevaluated. SymPy returns 0 for
`bernoulli(2*k)*(2*pi)**(2*k)/factorial(2*k)` (sympy/sympy#6909), and for
`bell(k)*exp(-k)`, whose limit is `oo`. `airyai` and `airybi` at an argument
going to `oo` are rewritten with the exponential factored out, so their
limits are found (sympy/sympy#10804). The other choice would be to write the
asymptotic forms of these functions as well; for most of them none is known
in closed form.

`gruntz` raises `NotImplementedError` for an Order term in the variable which
is not taken at the limit point, or which does not tend to 0 there.
`O(1/x, (x, oo))` says nothing about a function near 0, and `O(1)` is any
bounded function. SymPy drops the term and returns 0 (sympy/sympy#2865).
`limit` keeps SymPy's rule for an Order alone: the limit of `O(f)` is
`O(limit(f))`.

```python
>>> from sympy_extras.core import Symbol, oo, pi, Rational
>>> from sympy_extras.functions import airybi, bernoulli, exp, factorial
>>> k = Symbol('k')
>>> limit(bernoulli(2*k)*(2*pi)**(2*k)/factorial(2*k), k, oo)
Limit((2*pi)**(2*k)*bernoulli(2*k)/factorial(2*k), k, oo, dir='-')
>>> limit(airybi(x)*x**Rational(1, 4)*exp(-2*x**Rational(3, 2)/3), x, oo)
1/sqrt(pi)

```

### Matrices are generic

`rank`, `rref`, `linear_solve`, the decompositions and the eigenvalues give
the answer which holds where no pivot vanishes. Their return types (an
integer, a matrix) have no place for cases. `parametric_cases` gives the pairs
of conditions and answers ([matrices.md](matrices.md)).

```python
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.parametric import parametric_cases
>>> M = ExprMatrix.from_rows([[a, 1], [1, a]])
>>> M.rank(), parametric_cases(M, 'rank')
(2, [(Eq(a, -1), 1), (Eq(a, 1), 1), (Ne(a, -1) & Ne(a, 1), 2)])

```

### The limit of partial sums

The limit of a sum whose upper limit is the variable is the value of the
series. Where the series is known to converge under a condition only (a
geometric series in a parameter of unknown size), the other case is the
limit, unevaluated: a sum which diverges has no limit to give
(sympy/sympy#6491).

```python
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> r = Symbol('r', positive=True)
>>> limit(Sum(1/(1 + r)**k, (k, 1, n)), n, oo).cancel()
1/r

```

## Recurrences and sums

### The first values of a recurrence

The recurrences of `rsolve_linear` hold for `n >= 0` as they are written.
`y(n + 1) = 1` says nothing about `y(0)`, which is free: with `y(0) = 5` the
solution is 5 at `n = 0` and 1 afterwards. The equation is not shifted to
`y(n) = 1`, which would contradict the initial value.

### Sums over reversed ranges

A sum from `m` to `n` with `n < m - 1` is minus the sum over the terms in
between (Karr's convention, as in SymPy), so that sums over adjacent ranges
always add up; for `n = m - 1` it is 0. A numeric upper limit which is no
integer is taken in the closed form. A symbolic upper limit keeps the
reversed case: the sum of `KroneckerDelta(k, 1)` from 2 to `n` is `-1` for
`n <= 0` (sympy/sympy#31252).

```python
>>> summation(k, (k, 1, 0)), summation(k, (k, 5, 1))
(0, -9)
>>> from sympy_extras.functions import KroneckerDelta
>>> i = Symbol("i", integer=True)
>>> summation(KroneckerDelta(i, 1), (i, 2, Symbol("n", integer=True)))
Piecewise((-1, n <= 0), (0, True))
>>> from sympy_extras.core import Rational
>>> summation(1, (k, 0, Rational(1, 2)))
3/2

```

## Integrals

### Divergent integrals

An integral which diverges with one sign is `oo` or `-oo`. One with
infinities of both signs stays unevaluated: the principal value is not taken
silently.

```python
>>> definite_integral(1/x**2, (x, -1, 1)), definite_integral(1/x, (x, -1, 1))
(oo, Integral(1/x, (x, -1, 1)))

```

### Antiderivatives may jump

An antiderivative written with `tan(x/2)` jumps at the poles of the tangent,
although the integrand is continuous there. It is correct on every interval
between them. The definite integral cuts the range at the jumps.

```python
>>> from sympy_extras.core import pi
>>> from sympy_extras.integrals.indefinite import indefinite_integral
>>> indefinite_integral(1/(2 + cos(x)), x)
2*sqrt(3)*atan(sqrt(3)*tan(x/2)/3)/3
>>> definite_integral(1/(2 + cos(x)), (x, 0, 2*pi))
2*sqrt(3)*pi/3

```

An antiderivative is checked at points where the integrand is **real**. Where
the integrand is complex it may be wrong on one side of a branch cut. This is a
limit of the check, not a convention.

### A delta at an end of the range

Half of a `DiracDelta` at an end of the range counts, as `Heaviside(0)` is
`1/2`. So the Laplace integral of `DiracDelta(t)` is `1/2`, where the tables
of Laplace transforms, which start the range at `0-`, have 1. Move the end to
get the whole of it.

```python
>>> from sympy_extras.functions import dirac_delta
>>> from sympy_extras.integrals.definite import definite_integral
>>> definite_integral(dirac_delta(x), (x, 0, oo)), definite_integral(dirac_delta(x), (x, -1, oo))
(1/2, 1)

```

### Decimals in a definite integral

A definite integral without parameters whose integrand or bounds have
decimal numbers is computed with each decimal replaced by the rational number
it is written as (`0.5` by `1/2`), and the exact value is evaluated at the
precision of the decimals. Integrated with the decimals, the closed form
cancels its own digits: `v**2*exp(-1.0*v**2)` over `(10, oo)` was about
`-3.8e-14`, for `1.87e-43` (sympy/sympy#14637). When the exact integral is not
found the decimals are integrated as they are. An integral with parameters
keeps its decimals.

```python
>>> from sympy_extras.core import Float, Symbol, oo
>>> from sympy_extras.functions import exp
>>> v = Symbol('v')
>>> definite_integral(v**2*exp(Float(-1.0)*v**2), (v, 10, oo))
1.86929235766144e-43

```

### The quadrature of a delta function

`Integral.evalf` integrates numerically, and a `DiracDelta` (or a
`SingularityFunction` of negative order) of the variable is zero at every
point the quadrature sees: the integral is left unevaluated rather than
given the value `0` (sympy/sympy#17546). `doit` and `definite_integral`
integrate the delta.

```python
>>> from sympy_extras.functions import DiracDelta
>>> from sympy_extras.integrals.integral import Integral
>>> Integral(x**3*DiracDelta(x - 2), x, 0, 3).evalf()
Integral(x**3*DiracDelta(x - 2), (x, 0, 3.0))
>>> Integral(x**3*DiracDelta(x - 2), x, 0, 3).doit()
8

```

### Powers of exponentials in antiderivatives

For a complex `x`, `exp(x)**x` is `exp(x*log(exp(x)))`, and `log(exp(x))` is
`x` only for `|im(x)| < pi`. The algebraic methods take it for `x`, so an
antiderivative of an integrand with `exp(u)**v` or `log(exp(u))` is also
checked at complex points beyond that strip; `exp(x**2)/2` fails there for
`x*exp(x)**x`, which is left unevaluated (sympy/sympy#13280). The same holds
for a constant non-integer power: `sqrt(exp(x))` is `-exp(x/2)` for `pi <
im(x) < 3*pi`, so `Ei(-x/2)` is no antiderivative of `1/(x*sqrt(exp(x)))`
for a complex `x` (sympy/sympy#30495). A variable declared real gets the
antiderivative. In the same way `meijerint_indefinite`, whose expansions of
the G-functions are written for a positive variable and positive
parameters, checks its antiderivative at negative and complex points and
with negative parameters, and returns `None` when it is wrong there
(`erf(x**3)`, `(b + x)**(-a)`, sympy/sympy#30430); a positive variable
or parameter gets it.

```python
>>> from sympy_extras.core import Pow
>>> r = Symbol('r', real=True)
>>> indefinite_integral(x*Pow(exp(x), x), x)
Integral(x*exp(x)**x, x)
>>> indefinite_integral(r*Pow(exp(r), r), r)
exp(r**2)/2
>>> from sympy_extras.functions import sqrt
>>> indefinite_integral(1/(x*sqrt(exp(x))), x)
Integral(1/(x*sqrt(exp(x))), x)
>>> indefinite_integral(1/(r*sqrt(exp(r))), r)
Ei(-r/2)

```

### The condition number of a singular matrix

`ExprMatrix.condition_number()` is the largest singular value over the
smallest, and `oo` when the smallest is zero: the bound it stands for is
infinite. SymPy divides and gives `zoo` (or `nan` for the zero matrix). The
extreme singular values of a matrix of numbers are chosen by their numerical
order, SymPy's `Max` and `Min` of the radicals raise `ValueError`
(sympy/sympy#31979). The norms of order `-1` and `-oo` of a matrix are no
norms and raise `ValueError`, as in SymPy.

```python
>>> M = ExprMatrix.from_rows([[1, 2], [2, 4]])
>>> M.condition_number(), M.norm(-2), M.norm(2)
(oo, 0, 5)

```

### High derivatives of `exp(P)`

A derivative of order 3 or more of `exp(P)`, `P` a polynomial of degree 2 at
least in the variable, is `Q*exp(P)` with `Q` expanded: it comes from the
recurrence `Q' + Q*P'` on polynomials, which is fast at high orders
(sympy/sympy#31330: the 60th derivative of `exp(x**3 - 2*x)` took 4 s). The
orders 1 and 2 keep the shape of the chain rule, as before; the alternative,
`Q*exp(P)` at every order, would have changed the shape of the first two
derivatives that much code compares.

```python
>>> from sympy_extras.core import diff
>>> from sympy_extras.functions import exp
>>> diff(exp(x**3), x, 2), diff(exp(x**3), x, 3)
(9*x**4*exp(x**3) + 6*x*exp(x**3), (27*x**6 + 54*x**3 + 6)*exp(x**3))

```

A definite integral of such a power follows the principal branches along the
range: `exp(I*t)**I` is `exp(-t)` only for `-pi < t <= pi` and jumps by a
factor `exp(2*pi)` at each crossing of the cut, so over `(0, 4*pi)` it is not
`1 - exp(-4*pi)`.

```python
>>> from sympy_extras.core import I
>>> t = Symbol('t')
>>> definite_integral(Pow(exp(I*t), I), (t, 0, 4*pi))
4*sinh(pi)

```

### Integrals over a set

`set_integral(f, x, domain)` integrates over a union of intervals and points
with the Lebesgue measure: the union is formed first, so overlapping
intervals count once, and isolated points contribute nothing. A union whose
parts overlap in a way that is not known (symbolic ends) raises
`NotImplementedError`; integrate over each interval with
`definite_integral` instead.

```python
>>> from sympy_extras.sets import Interval, Union, FiniteSet
>>> from sympy_extras.integrals.definite import set_integral
>>> set_integral(x, x, Union(Interval(0, 2), Interval(1, 3), FiniteSet(7)))
9/2

```

### A pole of a linear denominator in the range

A trigonometric numerator over `a + b*x` integrates to sine and cosine
integrals under the condition that the pole `-a/b` is not in the range. With
the pole inside the integral diverges and stays unevaluated, except where the
numerator vanishes at the pole: there the singularity is removable and the
value is a case of its own (sympy/sympy#30448).

```python
>>> definite_integral(cos(x)/(x + a), (x, 0, pi))
Piecewise((-2*Si(pi/2), Eq(a + pi/2, 0)), ((I*(-Si(a) + Si(a + pi)) + (I*(Si(a) - Si(a + pi)) - Ci(a) + Ci(a + pi))*exp(2*I*a) - Ci(a) + Ci(a + pi))*exp(-I*a)/2, ~(Eq(im(a), 0) & (re(a) <= 0) & (re(a) >= -pi))), (Integral(cos(x)/(a + x), (x, 0, pi)), True))

```

### The series of an indefinite integral

`Integral(f, x).series(x, x0)` integrates the terms of the series of `f` at
`x0` one by one, without a constant: the antiderivative which vanishes at the
point when it is regular there (SymPy's convention; sympy/sympy#11394 asks
for a constant, sympy/sympy#11388 for unevaluated integrals as terms). An
indefinite integral has no constant of its own, and the integrator's
constant would depend on the method which found it; `doit()` first gives
the series of that antiderivative. The substitution of a function `g(u)` of
one symbol for the variable is the change of variable,
`Integral(f(g(u))*g'(u), u)`, an antiderivative at `g(u)` up to a constant.

```python
>>> from sympy_extras.core import oo
>>> from sympy_extras.integrals.integral import Integral
>>> Integral(exp(x), x).series(x, 0, 3), Integral(exp(x), x).doit().series(x, 0, 3)
(x + x**2/2 + O(x**3), 1 + x + x**2/2 + O(x**3))
>>> Integral(1/(1 + x**2), x).series(x, oo, 4)
1/(3*x**3) - 1/x + O(x**(-4), (x, oo))

```

### Antiderivatives off the real line

An antiderivative in a variable not declared real must have the integrand as
its derivative at complex points too, and on the negative real axis, where
the principal powers and logarithms are continuous from above. The Meijer
G-function route refuses its forms which hold on a part of the real line
only (SymPy's `lowergamma(2/3, x**6)` form for `erf(x**3)`, its
`log(1/x)` branch for `|x| > 1`, which is continuous from below on the
negative axis, is written `-log(x)`), and Trager's algorithm writes
`sqrt(d**2)/d`, not `sign(d)`, for the component of a radicand `d**2*c`
(`-sign(x)/x` for `1/(x*sqrt(x**2))` was wrong for complex `x`,
sympy/sympy#30236). A real variable gets the forms which hold on the line.

```python
>>> from sympy_extras.functions import log
>>> from sympy_extras.integrals.trager import trager_antiderivative
>>> from sympy_extras.integrals.meijerint import meijerint_indefinite
>>> trager_antiderivative(1/(x*sqrt(x**2)), x)
-sqrt(x**2)/x**2
>>> meijerint_indefinite(x*log(x), x)[0].has(log(1/x))
False

```

### Hyperbolic and inverse functions in the Risch algorithm

`risch_integrate` rewrites `sinh`, `cosh`, `tanh`, `coth`, `sech` and
`csch` through exponentials of their arguments (identities at every
complex point) and writes the answer back through `cosh`, `sinh`, `tanh`
and `coth` when that has fewer operations, ties going to the hyperbolic
form; an exponential of the user's integrand usually keeps the exponential
form. Constants are dropped and logarithms of exponential polynomials are
centred (`log(exp(2*x) + 1) - x` becomes `log(cosh(x))`): a locally
constant change, as an antiderivative may. `atanh(u)` and `acoth(u)` are a
logarithmic generator for `2*atanh(u)`, never identified with a logarithm
of the user's integrand (they differ by `2*pi*I` on a cut). `asin`, `acos`,
`asinh`, `acosh`, `asec`, `acsc`, `asech`, `acsch` of one Moebius function
of `x` are integrated in the rational parameter of their conic (the
module `sympy_extras.integrals.risch.arcs`); the answer is written
through `asin` unless the integrand has only `acos`, and other arguments,
two conics or another square root are refused with `NotImplementedError`.
The values of the parameters where the argument is constant are a case.

```python
>>> from sympy_extras.functions import asin, exp, cosh, sinh, tanh
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> risch_integrate(x*sinh(x), x), risch_integrate(tanh(x), x)
(x*cosh(x) - sinh(x), log(cosh(x)))
>>> risch_integrate(exp(x)*cosh(x), x)
x/2 + exp(2*x)/4
>>> risch_integrate(asin(a*x), x)
Piecewise((x*asin(a*x) + sqrt(-a**2*x**2 + 1)/a, Ne(a, 0)), (x*asin(a*x), True))

### Radicals in the Risch algorithm

`risch_integrate` removes a root of a function of `x` by a change of
variable (`integrals/risch/algebraic.py`). The choices, each of which has a
defensible alternative:

- **Which method.** A Möbius radicand (`sqrt(x + 1)`, `sqrt(exp(x) + 1)`,
  `log(x)**(1/3)`) is always removed by the substitution `u =` the root,
  whose answer is a polynomial in the powers of the root; a radicand without
  one (`sqrt(x**2 + 1)`, `sqrt(x**3 + 1)`) goes first to Trager's algorithm
  when the integrand is algebraic in its generator, whose answers are
  written with the root itself, and only then to Euler's substitution,
  whose answers are written with Euler's parameter
  (`log(sqrt(x**2 + 1) + x)`). Trager's algorithm first everywhere gave the
  shortest forms but took a minute on the nested `sqrt(1 + sqrt(x))`.
- **Complex forms.** Trager's answer for `sqrt(1 - x**2)` is the
  logarithm `I*log(-I*x + sqrt(1 - x**2))/2` rather than `asin(x)/2`; both
  are antiderivatives on the whole cut plane.
- **Parameters.** A radicand with parameters (`sqrt(a*x + b)`) is treated
  for generic values, as the transcendental towers are: the answer
  divides by `a`, and a `NonElementaryIntegral` is a proof for the generic
  value only (`sqrt(a*x + 1)*exp(x)` is elementary at `a = 0`).
  `indefinite_integral` adds the cases of the isolated values.
- **Branches.** The answer is written with the principal roots of the
  integrand, and for `exp(c*x)` and `tan(c*x + d)` with `x` itself where
  the integrand has `x` (never `log(exp(x))`), so that it holds at complex
  points too.

```python
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> risch_integrate(exp(x)*sqrt(exp(x) + 1), x)
2*(exp(x) + 1)**(3/2)/3
>>> risch_integrate(x/sqrt(x**4 + 1), x)
log(x**2 + sqrt(x**4 + 1))/2

```

### Powers of sines and cosines with symbolic exponents

`sin(u)**n*cos(u)**m` with integers `n`, `m` of which one at least is a
symbol is integrated by the Gauss hypergeometric function of `sin(u)**2`,
with the factor `cos(u)**(m + 1)*(cos(u)**2)**(-(m + 1)/2)`, of modulus 1
and locally constant, which makes it an antiderivative for every complex
`u` (sympy/sympy#29836; the incomplete beta function `B(sin(u)**2; (n +
1)/2, (m + 1)/2)/2` of the issue holds where `sin(u)` and `cos(u)` are
positive only). The form fails at the negative odd `n`, an infinite family
written with `Mod(n, 2)`: there the form in `cos(u)**2` is a case of its
own, and when `m` is a negative odd integer too, the finite sum in `tan(u)`.
A numeric odd exponent is left to the substitution `v = cos(u)` or
`v = sin(u)`, which gives an elementary form with cases at the isolated
values of the other exponent.

```python
>>> from sympy_extras.functions import sin
>>> from sympy_extras.integrals.trigonometric import symbolic_sin_cos_antiderivative
>>> p = symbols('p', integer=True)
>>> symbolic_sin_cos_antiderivative(sin(x)**p, x).args[-1].expr
sin(x)**(p + 1)*cos(x)*hyper((1/2, p/2 + 1/2), (p/2 + 3/2,), sin(x)**2)/((p + 1)*sqrt(cos(x)**2))

### Undefined functions in definite integrals

An undefined function `f(x)` is taken as smooth, as in the series (see
[Series of undefined functions](#series-of-undefined-functions)): the
integral of an expression of undefined functions which has an antiderivative
without singular functions is that antiderivative between the ends
(sympy/sympy#6407). A function which has a pole in the range would make the
value wrong; nothing in an undefined function says where it has one.

```python
>>> from sympy_extras.core import Function
>>> from sympy_extras.integrals.integral import Integral
>>> f, t = Function('f'), Symbol('t')
>>> Integral(f(t).diff(t), t, 0, x).doit()
-f(0) + f(x)

```

### Square roots of one plus a sine

`sqrt(A + A*sin(u))` and `sqrt(A - A*sin(u))`, `sqrt(A + A*cos(u))`,
`sqrt(A - A*cos(u))` with a linear `u` are `sqrt(2*A)*Abs(cos(v))` on the
real line, which has kinks; their antiderivative is written with
`k = floor(re(v)/pi)` so that it is continuous on the real line (the
antiderivative of a continuous function), and right at complex points off
the lines `re(v) = k*pi` (sympy/sympy#5677). `Abs(cos(v))` gives no
antiderivative for complex `x`; one without the floor jumps at every zero of
the radicand.

The kinks of such an integrand are nodes of the quadrature which checks a
definite value, found numerically when no exact point is known: the
integral over `(0, 2*pi)` is `8`.

```python
>>> from sympy_extras.functions import sin
>>> indefinite_integral(sqrt(2 + 2*sin(x)), x)
-4*cos(x/2 - pi*floor((re(x)/2 + pi/4)/pi) + pi/4) + 8*floor((re(x)/2 + pi/4)/pi)
>>> definite_integral(sqrt(2 + 2*sin(x)), (x, 0, 2*pi))
8

```

### Conditions of measure zero in a definite integral

A case `Eq(x, c)` of the integrand (from an inner integral, such as the case
`y = 0` of the integral of `sin(x*y*z)` in `x`) weighs nothing in the
integral over `x`, and is dropped before integrating; a `Ne(x, c)` holds.
A `DiracDelta` keeps them (sympy/sympy#5741).

```python
>>> from sympy_extras.functions import Piecewise
>>> definite_integral(Piecewise((1, Eq(x, 0)), (x, True)), (x, 0, 1))
1/2

```

### Derivatives in a tower of the Risch algorithm

`recognize_derivative(a, d, DE)` decides whether `f = a/d` in `k(t)` is a
derivative up to a polynomial: whether some `g` in `k(t)` has `f - Dg` in
`k[t]`. Over the rational functions (`t = x`) every polynomial is a
derivative and this is Bronstein's criterion of Section 2.9 (all the
residues vanish); in a tower the polynomial part is not examined, since
deciding it is the integration of a polynomial (`tan(x)` gives `True`
although its integral is a logarithm). The poles are decided completely:
those at normal primes by Hermite reduction, of any order and with constant
zeros or not, those at the special primes of `exp` and `tan` by the Risch
differential equations (or the coupled systems) of their principal parts,
whose solutions are unique; the special primes of other monomials raise
`NotImplementedError`.

```python
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension, recognize_derivative
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> t = symbols('t')
>>> P = lambda e: TowerPoly.from_expr(e, t)
>>> tangent = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(t**2 + 1)])
>>> recognize_derivative(P(t), P(1), tangent), recognize_derivative(P(1), P((t**2 + 1)**2), tangent)
(True, True)
>>> exponential = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(t)])
>>> recognize_derivative(P(1), P(x*t), exponential)
False

```

### Laurent series in a tower

`laurent_series(a, d, F, n, DE)` gives the principal parts of `a/d` at the
zeros of `F` as expansions in powers of `t - alpha`, an algebraic notion in
which the elements of `k` are constants: the derivative of Bronstein's
`LaurentSeries` (Section 2.7) is `d/dt`, whatever the derivation of the
tower, and a special `F` is treated as any other. The sum of the principal
parts covers all the zeros of `F`, irrational and complex ones included.

```python
>>> from sympy_extras.integrals.risch.risch import laurent_series
>>> logarithm = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(1/x)])
>>> laurent_series(P(t), P((t - 2)**2), P(t - 2), 2, logarithm)
(TowerPoly(t, t), TowerPoly(t**2 - 4*t + 4, t), [TowerPoly(t, t), TowerPoly(1, t)])
>>> laurent_series(P(1), P((t**2 - 2)*(t - 1)), P(t**2 - 2), 1, logarithm)[:2]
(TowerPoly(t + 1, t), TowerPoly(t**2 - 2, t))

```

### The derivative with respect to a function

`diff(e, f(x))` takes `f(x)` as an independent variable, as in the calculus
of variations: `f(x).diff(x)` does not depend on it. The derivative of an
integral or a sum over `x` which contains `f(x)` is a functional derivative,
and is refused.

```python
>>> from sympy_extras.core import Function
>>> f = Function('f')
>>> (a*f(x)**2 + f(x).diff(x)).diff(f(x))
2*a*f(x)

```

### Special polynomials of other monomials

The Risch differential equation over a monomial `t` needs every special
polynomial of `t` (a `p` dividing `Dp`): a solution may have any of them in
its denominator even when the equation has none. They are computed for the
linear monomials `Dt = eta*t + beta` (none, or the one `t - a0` with
`D(a0) = eta*a0 + beta`, found by a Risch differential equation over `k`)
and for the Riccati monomials (`deg(Dt) = 2`) which have one of degree one,
a rational root of `Dt` or, over `C(x)`, a rational solution of the Riccati
equation found by Kovacic's algorithm: one of them determines all the
others. For the other nonlinear monomials, and when a special polynomial is
of the second kind, the special part of the denominator raises
`NotImplementedError`. It is never assumed that there is none, as
Bronstein's `IntegrateNonLinearNoSpecial` does: its proofs of
nonelementarity hold only when that is true.

When the parametric logarithmic derivative problem answers `Q*f = m*w +
Dv/v` with `Q != 1`, the only integer `n` with `f - n*w` a logarithmic
derivative is `m/Q`. The bound uses `m/Q` even when it is not proved, which
makes the bound looser but still sound. A cancellation degree that depends
on a parameter is not an integer, so it is ignored. This is the generic value
of the parameter, as everywhere in the Risch algorithm. For a linear monomial
that is not Liouvillian, the degree bound of the limited integration problem
is that of the primitive case, `deg(hn) + deg(hs) + max(0, 1 - mu)`. This is
one more than needed when `t - a0` is hyperexponential, but it needs no
differential equation to be solved.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> from sympy_extras.integrals.risch.specials import degree_one_special_primes
>>> v, w = symbols('v w')
>>> tower = lambda d: DifferentialExtension.manual([TowerPoly.from_expr(1, v), TowerPoly.from_expr(d, w)])
>>> degree_one_special_primes(tower(w + 1)), degree_one_special_primes(tower(w + 1/v))
([SpecialPrime(TowerPoly(w + 1, w))], [])
>>> degree_one_special_primes(tower(1 - w**2))
[SpecialPrime(TowerPoly(w + 1, w)), SpecialPrime(TowerPoly(w - 1, w))]
>>> degree_one_special_primes(tower(w**2 + v))
Traceback (most recent call last):
...
NotImplementedError: The special polynomials of the Riccati monomial w with Dt == v + w**2 are not known: no special polynomial of degree one was found.

```

### Which solution of a Risch differential equation

A Risch differential equation `Dy + f*y == g` has either no solution in the
field or a whole line of them: two solutions differ by a solution of
`Dy + f*y == 0` (in an antiderivative `y*theta`, by a constant of
integration). `rischDE`, `solve_poly_rde` and the cancellation algorithms
return one of them, not a canonical one. The cancellation cases solved
through their parametric form (the hypertangent case with `sqrt(-1)` in the
field, the linear monomials other than `exp` and `log`, the nonlinear
monomials whose derivative has a constant root) take the first vector of
the nullspace with a nonzero coefficient of `g`. `param_rischDE` gives all of
them.

`sqrt(-1)` is in the field exactly when `I` appears in the equation or in
the derivations of the tower; then the constants are complex, and the
constants `ci` of the parametric problems range over the complex numbers.
Otherwise the constants are real, as Bronstein's hypertangent algorithms
require.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension, derivation
>>> from sympy_extras.integrals.risch.rde import cancel_tan
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> tan_t = Symbol('t')
>>> tan_tower = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(tan_t**2 + 1, tan_t)])
>>> rde_b, rde_q = TowerPoly.from_expr(I - tan_t, tan_t), TowerPoly.from_expr(I*tan_t + x, tan_t)
>>> cancel_tan(TowerPoly.from_expr(I, tan_t), derivation(rde_q, tan_tower) + rde_b*rde_q, 1, tan_tower)
TowerPoly(I*t/2 + x + 1/2, t)

```

Here `t = tan(x)`, and `I*t + x` solves the same equation: the difference is
`(I*t + 1)/2`, a solution of `Dy + (I - t)*y == 0`.

### Parameters in the Risch algorithm

`risch_integrate` decides for a generic value of the parameters: a
parameter `y` is transcendental over the rationals, so it is no integer and
no rational number. `x**y*exp(x)`, written `exp(x)*exp(y*log(x))`, has no
elementary integral although `x**n*exp(x)` has one for every integer
`n >= 0`: these values are infinitely many, not isolated ones which a case
could list. Substitute the value first to integrate at one of them.

```python
>>> from sympy_extras.functions import exp, log
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> risch_integrate(exp(x)*exp(y*log(x)), x)
Integral(exp(x)*exp(y*log(x)), x)
>>> risch_integrate(exp(x)*exp(2*log(x)), x)
(x**2 - 2*x + 2)*exp(x)
>>> risch_integrate(exp(x)*exp(y*log(x))*(x + y + 1), x)
x*exp(x)*exp(y*log(x))

```

The numerical constants are exact: `I` and the square roots of integers are
written in a basis over the rationals, and so is one transcendental constant
such as `pi` or `log(2)`. A question which needs two of them to be linearly
independent over the rationals (`log(2)` and `log(3)`, Schanuel's
conjecture) raises `NotImplementedError`.

## Logic and assumptions

### Satisfiable with nothing to assign

`satisfiable` answers with a model. For a formula which is always true the
model is empty, and an empty dictionary counts as false in Python, so `if
satisfiable(f)` would take the wrong branch. The native function returns
`True`; the SymPy face returns `{True: True}`, as SymPy does.

```python
>>> from sympy_extras.core import true
>>> from sympy_extras.assumptions.sat import satisfiable
>>> satisfiable(true)
True
>>> import sympy
>>> from sympy_extras.assumptions.sat_sympy import satisfiable as satisfiable_sympy
>>> satisfiable_sympy(sympy.true)
{True: True}

```

### Sums of extended real numbers

`oo - oo` is undefined, so `ask` does not say that the sum of two extended
real numbers is extended real. The attribute `is_extended_real` of the core
keeps SymPy's answer, `True`.

```python
>>> from sympy_extras.core import Q, Symbol
>>> from sympy_extras.assumptions.ask import ask
>>> print(ask(Q.extended_real(x + y), Q.extended_real(x) & Q.extended_real(y)))
None
>>> (Symbol('p', extended_real=True) + Symbol('q', extended_real=True)).is_extended_real
True

```

A power is different: `1**oo` is `nan`, so `(a**b).is_extended_real` of a
positive `a` and an extended real `b` is `None` (SymPy says `True`,
sympy/sympy#30619); it is `True` for a finite exponent, an infinite base or a
number other than 1 as base.

```python
>>> a_, b_ = Symbol('a', positive=True), Symbol('b', extended_real=True)
>>> (a_**b_).is_extended_real is None, (2**b_).is_extended_real
(True, True)

```

### Infinite and generic symbols

A symbol without assumptions stands for a finite number, as in Mathematica:
`x - x` is 0 and `ask(Q.eq(x, x + 1))` is `False` (sympy/sympy#29861 asks for
`None`, because `x` could be `oo`). A symbol declared infinite is not
cancelled against itself: `x - x` and `2*x - x` are `nan`, as `oo - oo`
(sympy/sympy#27881); `x + x` stays `2*x` and `x/x` stays 1, as in SymPy. To
keep a question open at the infinities, declare the symbol infinite or
extended real, or assume `~Q.finite(x)`.

```python
>>> from sympy_extras.core.ask import ask as core_ask
>>> xi = Symbol('x', infinite=True)
>>> core_ask(Q.eq(x, x + 1)), core_ask(Q.eq(x, x + 1), ~Q.finite(x)) is None
(False, True)
>>> xi - xi, 2*xi - xi, xi + xi
(nan, nan, 2*x)

```

### The logarithm of a product with `zoo`

`log(zoo*b)` is `zoo` for `b != 0` and `nan` at `b = 0`: it is never a finite
number, and its `is_finite` is `False`, so that `0*log(zoo*b)` is `nan` (in
SymPy 0, by the rule that 0 times a factor not known infinite is 0). The
value of `log(c/a**5)/log(a)` at `a = 0` is then `nan` whatever `c`, as it is
for a number `c` (sympy/sympy#17528); its limit at 0 is another question.

```python
>>> from sympy_extras.core import zoo, Integer
>>> from sympy_extras.functions import log
>>> log(zoo*b).is_finite, Integer(0)*log(zoo*b), (log(b/a**5)/log(a)).subs(a, 0)
(False, nan, nan)

```

### Numerical values which cancel to 0

`sympy_extras._numeric.reliable_value` evaluates at doubling precisions until
two values agree. Two values which are both exactly 0 do not agree by
themselves unless the expression is proved 0: every digit cancelled at both
precisions, and the true value may be tiny (`log(1 + 10**-100)` rounds its
argument to 1). The expression is evaluated again at 1024 bits at least
(four times the last precision): 0 there, or a value below `2**-512` there
and at twice that precision, is taken for 0 (the residuals of the numerical
checks which cancel), another value is kept when it is confirmed at twice
that precision, and the value is `None`, undecided, otherwise. Proved zeros are the core's, the algebraic numbers whose minimal
polynomial is `x`, and the sums of rational multiples of logarithms of
positive rationals whose exponents of each prime cancel (`log(3/7) - log(2)
- log(3/14)`). The alternative, a zero only when proved, left most residual
checks without a value. A sum with a term whose digits all cancel and another
with digits (`log(1 + 10**-100) - 10**-100`) still gets the value of the
second term.

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras._numeric import reliable_value
>>> reliable_value(log(1 + Rational(1, 10**100)), 15)
1.00000000000000e-100

```

### Series of undefined functions

An undefined function `f(x)` is taken as analytic: the series of an
expression of undefined functions, their derivatives and substitutions
which has no other expansion is its Taylor series from its derivatives
(`Subs(Derivative(f(x, y, z), x), y, g(x, z)).series(z)` was the `Subs`
itself, without an order term; sympy/sympy#21394).

```python
>>> from sympy_extras.core import Function, Subs, Derivative
>>> f, g = Function('f'), Function('g')
>>> z = Symbol('z')
>>> Subs(Derivative(f(x, z), x), x, g(z)).series(z, 0, 2).getO()
O(z**2)

```

### A symbolic power in a series

The series of a product of a function `h(x)` and a rational function
`u(x**D)` with a symbolic `D`, bounded at 0 and at infinity (`1/(x**D - 1)`),
is the series of `h` times `u(x**D)`, kept as a coefficient as `x**D` is
alone. The expansion of `u` has a number of terms below the order which
grows as `D` decreases, and none for all `D`. The order term is right for
`re(D) != 0`, where `x**D` tends to 0 or to infinity (sympy/sympy#6235,
sympy/sympy#6236).

```python
>>> N, D = symbols('N D')
>>> ((N - 1)**D/(N**D - 1)).series(N, 0, 2)
(-D*N*exp(I*pi*D) + exp(I*pi*D))/(N**D - 1) + O(N**2)

```

## Functions and polynomials

### The derivative of a `Piecewise` at a point

A branch which holds at a single point `x = c` (`Eq(x, c)`, or the last
branch after `Ne(x, c)`) is not differentiated as an expression: the
derivative there is the common limit of the derivatives of the branches
on both sides when the function is continuous at `c` (mean value theorem),
`nan` at a jump or a corner, and `Subs(Derivative(f, x), x, c)` for that
branch alone when a limit is not found. SymPy differentiates the constant of the point, which
gives 0 for the second derivative of `sinc` at 0 (sympy/sympy#11402). Branches
on intervals (`x < 0`) are still differentiated expression by expression.

```python
>>> from sympy_extras.functions import sin
>>> from sympy_extras.functions.elementary.piecewise import Piecewise
>>> Piecewise((sin(x)/x, Ne(x, 0)), (1, True)).diff(x, x).subs(x, 0)
-1/3
>>> Piecewise((x**2, Ne(x, 0)), (1, True)).diff(x)
Piecewise((2*x, Ne(x, 0)), (nan, True))

```

### Polynomials in a function

`is_polynomial`, `is_rational_function` and `is_algebraic_expr` accept a
generator which is not a symbol (`f(x)`, `x + 1`) and treat it as a variable,
as `Poly` does: an expression which depends on its symbols other than through
it is not a polynomial in it. SymPy looked at the free symbols only, and
`exp(f(x)).is_polynomial(f(x))` was `True` (sympy/sympy#20583).

```python
>>> from sympy_extras.core import Function
>>> from sympy_extras.functions import exp
>>> f = Function('f')
>>> exp(f(x)).is_polynomial(f(x)), (f(x)**2 + 1).is_polynomial(f(x)), x.is_polynomial(x + 1)
(False, True, False)

```

### The numbering of `motzkin`

`motzkin(n)` is the Motzkin number `M_n`, with `M_0 = M_1 = 1`. SymPy's
`motzkin(n)` is `M_(n - 1)`, against its own `find_first_n_motzkins`.

```python
>>> from sympy_extras.functions.combinatorial.numbers import motzkin
>>> [motzkin(i) for i in range(6)]
[1, 1, 2, 4, 9, 21]

```

### The Hurwitz zeta at nonpositive integers

At an integer `a <= 0` and `re(s) < 0`, `zeta(s, a)` is the sum of its terms
`(a + k)**(-s)` before `k = -a`, with principal powers, and `zeta(s)`: the
term `0**(-s)` is 0. This is its limit as `a` tends to the integer from the
right. mpmath gives `nan` there, and so did `evalf` before. `dirichlet_eta`
follows, and at `re(s) > 0` the term `0**(-s)` is infinite, as before.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import zeta
>>> zeta(-1 + I, 0).evalf(), zeta(-1 + I).evalf()
(0.0168761517881749 - 0.114156480432385*I, 0.0168761517881749 - 0.114156480432385*I)
>>> zeta(-1 + I, -1).evalf()
-23.1238164809911 - 0.114156480432385*I

```

### Hypergeometric series with a zero denominator

A lower parameter `-m` (a nonpositive integer) divides a coefficient of the
series by zero unless an upper parameter `-n` with `n <= m` ends the series
first. `hyperexpand` keeps such a function unevaluated: its series is
undefined for `z != 0` (DLMF 16.2.ii) and is 1 at `z = 0`. SymPy's
`hyperexpand` gives `oo`, which is neither; `zoo` would be wrong at
`z = 0`. With `n = m` the series ends at its term `z**m` (SymPy's
convention for `hyper([-1], [-1], z, evaluate=False)`, not the `exp(z)` of
cancelling the parameters), and `evalf` agrees with `hyperexpand`
(sympy/sympy#30708).

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import hyper
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> z = Symbol('z')
>>> hyperexpand(hyper([-2], [-1], z)), hyperexpand(hyper([-1], [-1], z))
(hyper((-2,), (-1,), z), z + 1)
>>> hyper([-1], [-1], z).subs(z, 2).evalf()
3.00000000000000

```

### The gamma form of `binomial`

`binomial(n, k).rewrite(Gamma)` is the formula with three gamma functions,
without cases: the code which works with products of gamma functions needs
one product. It is `nan` at a negative integer `n`, where the binomial is
finite. Substitute in `binomial` for the value.

```python
>>> from sympy_extras.functions import Gamma, binomial
>>> binomial(n, k).rewrite(Gamma).subs({n: -3, k: 2}), binomial(n, k).subs({n: -3, k: 2})
(nan, 6)

```

### Symbols and points

A symbol stands for a number, never for a tuple, so a set of points does not
contain it: the answer is `False`. SymPy leaves the question open.

```python
>>> from sympy_extras.sets import point_set
>>> from sympy_extras.core import Tuple
>>> point_set(Tuple(1, 2), Tuple(3, 4)).contains(x)
False

```

### The order in `srepr`

`srepr` lists the terms and the factors in the order in which they are
printed, as SymPy does. The constructors of the classes keep the order they
are given, so `eval(srepr(e))` may be a tree in another order than `e`: equal
to it after `doit`, not before.

```python
>>> from sympy_extras.core import srepr
>>> print(srepr(x + 1))
Add(Symbol('x'), Integer(1))

```

### The gcd over the rationals

The function `gcd` keeps SymPy's convention for the gcd with 0: the integer
content stays, as over the integers. `Poly.gcd` over `QQ` is monic.

```python
>>> from sympy_extras.polys.polytools import Poly, gcd
>>> gcd(2*x, 0)
2*x
>>> Poly(2*x, x, domain='QQ').gcd(Poly(0, x, domain='QQ')).as_expr()
x

```

### The domain of a `Poly` with irrational coefficients

`Poly` chooses its domain as SymPy's `construct_domain` does: numbers and
functions which are not algebraic numbers (`pi`, `E`, `sin(1)`, `exp(y)`,
`sqrt(y)`) are generators of a polynomial ring or fraction field
(`ZZ[pi]`, `QQ(exp(y))`); an algebraic number (`sqrt(2)`, a `CRootOf`), or
two generators which share a symbol (`y` and `sin(y)`), give the domain
`EX`, whose elements are expressions. Over `EX` an element is zero when its
normal form (`cancel`, then the products expanded) is zero: a relation
which that does not see, such as the minimal polynomial of a `CRootOf`, is
not used, and the gcd, the division and the degree are those of SymPy's
`EX`. The alternative, the number field of the algebraic coefficients
(SymPy's `extension=True`), has exact zero tests and is what the functions
`gcd`, `lcm` and `resultant` use first when the coefficients are algebraic
numbers; `factor` over `EX` leaves the polynomial as it is, as SymPy does.
`roots` of a polynomial over `EX` or over a domain such as `ZZ[pi]` uses the
formulas over `EX` (the number field of algebraic coefficients, simplified
roots) first, as before these domains were ported, and the composite
domain when those do not find every root: `roots(2*x + 1 - exp(3), x)` is
`-1/2 + exp(3)/2`, where SymPy factors the root of `ZZ[E]`, `(-1 +
E)*(1 + E + exp(2))/2`.

```python
>>> from sympy_extras.core import pi, sqrt
>>> Poly(x - pi, x), Poly(x**2 - sqrt(2), x)
(Poly(x - pi, x, domain='ZZ[pi]'), Poly(x**2 - sqrt(2), x, domain='EX'))
>>> Poly(x**2 - 2, x, domain='EX').gcd(Poly(x - sqrt(2), x))
Poly(x - sqrt(2), x, domain='EX')

```

### A `Poly` over a number field

`Poly(f, x, extension=...)` is over the number field `QQ<alpha>` which the
extension and the algebraic numbers of the coefficients generate (none:
`ZZ` or `QQ`, as SymPy). Three choices differ from SymPy. A polynomial over
`QQ` equals the same polynomial over `QQ<alpha>` (SymPy compares the
domains too and says no): `==` compares polynomials, not representations.
A number which is not in the field, in an operation with such a
polynomial, joins the fields (`QQ<sqrt(2)>` and `sqrt(3)` give `QQ<sqrt(2) +
sqrt(3)>`; SymPy goes to `EX`, which has no exact zero test). A parameter
`y` in a coefficient gives `EX` (SymPy: the polynomial ring
`QQ<sqrt(2)>[y]`, not ported here; the constructor refuses it with
`CoercionFailed`, as SymPy's does). The generator of a field of several
atoms is their sum with small multiples, named by its atoms: `sqrt(6)`
among the coefficients is an atom of its own (`QQ<sqrt(2) + sqrt(3) +
sqrt(6)>`, the same field as SymPy's `QQ<sqrt(2) + sqrt(3)>`).

```python
>>> p = Poly(x**2 - 2, x, extension=sqrt(2))
>>> p.factor_list()
(1, [(Poly(x - sqrt(2), x, domain='QQ<sqrt(2)>'), 1), (Poly(x + sqrt(2), x, domain='QQ<sqrt(2)>'), 1)])
>>> p == Poly(x**2 - 2, x), (p + sqrt(3)).domain
(True, 'QQ<sqrt(2) + sqrt(3)>')
>>> (p + Poly(y, x)).domain
EX

```

### The derivative of a `RootSum` with moving roots

When the polynomial of a `RootSum` depends on the variable, its roots move:
at a simple root `r` of `P(t, x)`, `r' = -P_x(r)/P_t(r)`, and the
derivative sums `f_x - f_t P_x/P_t`. SymPy differentiates the summand only,
which is wrong (sympy/sympy#31179). When `P` has a repeated root for every
`x` the roots need not be differentiable, so the derivative stays
unevaluated rather than taking a formula valid for simple roots only.

```python
>>> from sympy_extras.core import Lambda, Symbol
>>> from sympy_extras.polys.rootoftools import RootSum
>>> t = Symbol('t')
>>> RootSum(t**3 + x*t + 1, Lambda(t, t**4), t).diff(x)
4*x
>>> RootSum((t**2 + x)**2, Lambda(t, t**4), t).diff(x)
Derivative(RootSum((t**2 + x)**2, Lambda(t, t**4)), x)

```

### `expand` and `Piecewise`

`expand` does not go into the branches of a `Piecewise`; SymPy's does. Expand
the branches before building it.

```python
>>> from sympy_extras.core import expand
>>> from sympy_extras.functions import piecewise
>>> expand(piecewise((x*(x + 1), x > 0), (0, True)))
Piecewise((x*(x + 1), x > 0), (0, True))

```

### Only exact solutions

`solve` returns exact solutions only. When a solution has no known closed
form it gives no decimal approximation in its place, and it may leave the
whole problem unsolved even though numerical solutions exist: returning the
exact solutions alone would hide the others. The system `2**x + 2**y = 3`,
`4**x + 9**y = 5` has the solution `(1, 0)` and a second real one near
`(0.86599, 0.23561)`; it stays unsolved. Numerical roots are the job of a
numerical solver: SymPy's `nsolve`, or mpmath's `findroot`.

```python
>>> import mpmath
>>> root = mpmath.findroot([lambda u, v: 2**u + 2**v - 3, lambda u, v: 4**u + 9**v - 5], (0.9, 0.2))
>>> print(mpmath.nstr(root[0], 6), mpmath.nstr(root[1], 6))
0.865993 0.235613

```

### Infinitely many integer solutions

The integer solutions of a homogeneous quadratic equation in three unknowns
are written as families `k*(X(p, q), Y(p, q), Z(p, q))` over every integers
`k`, `p`, `q`: each family gives solutions only, and every solution is in
one of them. Several families may be needed, because a single one can miss
the solutions where the three values share a factor. When 0 is the only
solution the answer is `{(0, 0, 0)}`.

```python
>>> from sympy_extras.core import Eq, symbols
>>> from sympy_extras.sets import Integers
>>> from sympy_extras.assumptions.solve import solve
>>> x, y, z = symbols('x y z')
>>> for family in solve(Eq(2*x**2 + y**2, 2*z**2), [x, y, z], domain=Integers).args:
...     print(family)
ImageSet(Lambda((k, p, q), (k*(-p**2 + 2*q**2), 4*k*p*q, k*(p**2 + 2*q**2))), Integers, Integers, Integers)
ImageSet(Lambda((k, p, q), (k*(p**2 - 2*q**2), 4*k*p*q, k*(p**2 + 2*q**2))), Integers, Integers, Integers)
>>> solve(Eq(x**2 + y**2, 3*z**2), [x, y, z], domain=Integers)
{(0, 0, 0)}

```

## Sums, images of sets and simplification

### A sum over an interval

A limit `(k, interval)` of a sum or a product runs over the integers of the
interval: an open end is excluded and an end which is not an integer is
rounded inwards. SymPy took the two ends of the interval whether open or
not, so that the sum over `Interval.open(2, 5)` was the one from 2 to 5
(sympy/sympy#14587); the alternative, refusing intervals, loses a natural
notation.

```python
>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.sets import Interval
>>> from sympy_extras.concrete.summations import Sum, summation
>>> x = Symbol('x')
>>> Sum(x, (x, Interval(2, 5, True, True)))
Sum(x, (x, 3, 4))
>>> summation(x, (x, Interval(Rational(3, 2), Rational(11, 2))))
14

```

### A sum of finitely many nonzero terms to a symbolic limit

A summand which vanishes outside a finite range of integers
(`binomial(6, k)` outside `0 <= k <= 6`) summed to a symbolic limit `m` is
a `Piecewise` of the partial sums whose conditions compare `m` with
integers: for an `m` which is not an integer it is the sum over the
integers `k <= m`. The alternative, a condition that `m` is an integer,
would leave the sum unevaluated for a plain symbol, as SymPy does
(sympy/sympy#31943).

```python
>>> from sympy_extras.functions import binomial
>>> k, m = Symbol('k'), Symbol('m')
>>> summation(binomial(6, k), (k, 0, m))
Piecewise((0, m < 0), (1, m < 1), (7, m < 2), (22, m < 3), (42, m < 4), (57, m < 5), (63, m < 6), (64, True))

```

### The image of an interval with symbolic ends

The image of a closed interval, or of an intersection of closed intervals,
under a polynomial monotone on its numerical part is an interval between
the images of the greatest start `L` and the least end `U`. When the order
of `L` and `U` is not known, the interval is the base set of a
`ConditionSet` whose condition is `L <= U`: the interval of the images is
not empty when `L > U` for a decreasing function. SymPy leaves the image
unevaluated (sympy/sympy#31275 V224); a `Piecewise` of sets does not exist.

```python
>>> from sympy_extras.core import Tuple
>>> from sympy_extras.sets import image_set, intersection, interval
>>> t = Symbol('t')
>>> a, b = Symbol('a', real=True), Symbol('b', real=True)
>>> image_set(Tuple(t), t**2, intersection(interval(-2, 0), interval(a, b)))
ConditionSet(_t, Max(-2, a) <= Min(0, b), Interval(Min(0, b)**2, Max(-2, a)**2))
>>> image_set(Tuple(t), t**3, interval(a, b))
Interval(a**3, b**3)

```

### Floats in `apart`

A float is the rational number it stores, as in the matrices and in
`solve`: `apart` decomposes the exact rational function and writes the
numbers of the result back as floats of the largest precision of the
input. A denominator which is irreducible over the rationals stays whole;
the numerical factorisation over the reals (SymPy's `RR` domain, not
ported) is not done, because its factors depend on the rounding
(sympy/sympy#11795).

```python
>>> from sympy_extras.core import Float
>>> from sympy_extras.polys.partfrac import apart
>>> apart((Float('0.5')*x + 1)/(x**2 + Float('3.0')*x + Float('2.0')), x)
0.5/(x + 1.0)

```

### Exponentials of imaginary arguments in `trigsimp`

`trigsimp` first rewrites the exponentials of imaginary arguments as
trigonometric functions when this takes fewer operations, and `simplify`
does so before it distributes the products over the sums; SymPy's
`trigsimp` leaves them (sympy/sympy#30649). The exponentials of real
arguments stay: `exp(x) + exp(-x)` is not written `2*cosh(x)`.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import cos, exp
>>> from sympy_extras.simplify.trigsimp import trigsimp
>>> u, v = Symbol('u'), Symbol('v')
>>> trigsimp((exp(I*u)/2 + exp(-I*u)/2)*cos(v) + cos(u))
(cos(v) + 1)*cos(u)
>>> trigsimp(exp(x) + exp(-x))
exp(x) + exp(-x)

```

### `besselsimp` after the recurrence

When `besselsimp` has used the recurrence of three consecutive orders, the
result is collected by the Bessel functions, each coefficient factored;
SymPy factors the whole sum into one fraction (sympy/sympy#29905). The
orders are compared by their differences, so that symbolic orders `a`,
`a + 1`, `a + 2` are recognised.

```python
>>> from sympy_extras.functions import besselj
>>> from sympy_extras.simplify.simplify import besselsimp
>>> besselsimp(besselj(u, x) + besselj(u + 1, x) + besselj(u + 2, x))
(2*u + x + 2)*besselj(u + 1, x)/x

```
