# Definite integration

Module: `sympy_extras.integrals`

`definite_integral(f, (x, a, b), assumptions)` computes a definite integral
without computing an antiderivative: the value of an integral over an
infinite range, or with a singular integrand, or with parameters, is read
off the structure of the integrand, and the conditions on the parameters
under which it converges come out of the computation. This is how
Mathematica's `Integrate` and REDUCE's DEFINT package work, and what
SymPy's `integrate` lacks: `integrate` evaluates an antiderivative at the
endpoints, misses singularities in between (`integrate(1/(x*sqrt((x + 1)**2)),
(x, -oo, -2))` is left unevaluated, `integrate(1/x, (x, -1, 2))` is
`log(2) + I*pi`) and reports a condition from one endpoint only
(`integrate(x**k/(x + 3), (x, 0, oo))` is `-3**k*pi/sin(pi*k)` for
`k > -1`, though the integral diverges for `k >= 0`).

## The Marichev–Adamchik method

The Mellin transform of a function on `(0, oo)`,
`F(s) = Integral(x**(s - 1)*f(x), (x, 0, oo))`, converges in a vertical
strip of the complex plane and is, for the functions of mathematical
physics, a *gamma quotient*: a constant times powers `rho**(-s)` times a
quotient of products of `gamma(a + b*s)`. Such a quotient is the integrand
of the Mellin–Barnes integral defining a Meijer G-function, which is
Marichev's observation, made into an algorithm by Adamchik and Marichev
for REDUCE (and later Mathematica): the integral of a product of two such
functions is, by Parseval's formula for the Mellin transform, a G-function
evaluated at the ratio of the scales, and Slater's theorem writes the
G-function as a sum of hypergeometric series which `hyperexpand` reduces
to elementary and special functions.

The package implements the four pieces:

- `sympy_extras.integrals.mellin` (native, on the objects of the core;
  `sympy_extras.integrals.mellin_sympy` is its face on SymPy objects, which
  the other integrators use): the representation (`GammaQuotient`,
  with the strip and the conditions on the parameters), the table of
  transforms of the elementary and special functions (`exp`, powers of
  `1 + x`, `(1 - x)**b` on `(0, 1)`, `sin`, `cos`, `atan`, `log(1 + x)`,
  `erf`, `erfc`, `E1`, `E_n`, `Si`, `Ci`, the Bessel functions `J`, `Y`,
  `K` and `exp(-x)*I`, the step functions, `(-log(x))**k` on `(0, 1)`,
  `1/(exp(x) - 1)`, `1/(exp(x) + 1)`, `1/sinh`, `1/cosh`, the Airy
  function `Ai`, the polylogarithms `Li_n(-x)`, the Fresnel integrals `S`
  and `C`, `erfc(x)*exp(x**2)`, the products of two Bessel functions of
  one argument `J_mu*J_nu`, `K_mu*K_nu`, `I_mu*K_nu`, `J_nu*Y_nu`,
  `J_nu*K_nu` as one kernel each (so `exp(-a*x)*besselj(0, x)**2` is a
  product of two, `2*elliptic_k(-4/a**2)/(pi*a)`), and the differences
  `exp(-x) - 1`,
  `cos(x) - 1`, `sin(x) - x`, `atan(x) - pi/2` whose transforms continue
  the strips), and the matching of an integrand against it
  (`mellin_transform`, `mellin_kernel`);
- `sympy_extras.integrals.slater` (native; `slater_sympy` is its face on
  SymPy objects): the Mellin–Barnes integral of a quotient
  as a G-function (`mellin_barnes`, through Gauss's multiplication formula
  when the coefficients of `s` are not `±1`) and Slater's theorem
  (`slater_expansion`, `expand_meijerg`), with the case distinction
  `|z| < 1` or `|z| > 1` for `p = q` decided by the assumptions;
- `sympy_extras.integrals.marichev` (native; `marichev_sympy` is its face
  on SymPy objects): the integrals over `(0, oo)`,
  `(0, 1)` and `(1, oo)` (`mellin_integrate`): one factor is the transform
  at `s = alpha + 1`, two factors go through Parseval's formula and the
  G-function, and logarithms are derivatives with respect to the exponent;
- `sympy_extras.integrals.definite`: the driver, which cuts the range at
  the kinks (`Abs`, `sign`, `Heaviside`, `Max`, `Min`, `Piecewise`) and at
  the singularities of the integrand, maps every range onto the three
  canonical ones, changes variables (`x = log(u)`, `x = 1/u`,
  `x = asin(sqrt(u))` for trigonometric integrands over `(0, pi/2)`), and
  falls back to SymPy's `integrate` under the time limit, accepting its
  answer only when it passes a numerical check.

The strips of the transforms are the convergence conditions:

```python
>>> from sympy_extras.core import symbols, sqrt, oo, pi, S
>>> from sympy_extras.functions import exp, sin, log, Abs, cos
>>> from sympy_extras.integrals.definite import definite_integral
>>> from sympy_extras.integrals.mellin import mellin_transform
>>> x, k, s = symbols('x k s')
>>> a, b = symbols('a b', positive=True)
>>> mellin_transform(1/(1 + x), x, s)
MellinTransform(gamma(s)*gamma(1 - s), (0, 1))
>>> definite_integral(x**k/(x + 3), (x, 0, oo))
Piecewise((-3**k*pi/sin(pi*k), (k > -1) & (k < 0)), (Integral(x**k/(x + 3), (x, 0, oo)), True))
>>> definite_integral(x**k/(x + 3), (x, 0, oo), (k > -1) & (k < 0))
-3**k*pi/sin(pi*k)

```

Products of two functions of the table, over the canonical ranges or
ranges mapped onto them:

```python
>>> definite_integral(exp(-a*x)*sin(b*x)/x, (x, 0, oo))
atan(b/a)
>>> definite_integral(exp(-x)*log(x), (x, 0, oo))
-EulerGamma
>>> definite_integral(x**k*(1 - x)**k, (x, 0, 1), k > -1)
gamma(k + 1)**2/gamma(2*k + 2)
>>> definite_integral(log(1 + 7/x**2), (x, 1, oo))
-log(8) - 2*sqrt(7)*atan(sqrt(7)/7) + sqrt(7)*pi
>>> definite_integral(x*exp(x)*exp(k*x)/(exp(x) + 3), (x, -oo, oo), (k > -1) & (k < 0))
3**k*pi*(polygamma(0, -k) - polygamma(0, k + 1) - log(3))/sin(pi*k)

```

A trigonometric or hyperbolic factor next to two kernels is written as
exponentials with complex scales, `sin(b x)` as `(exp(I b x) -
exp(-I b x))/(2 I)`, and each term is a product of two kernels; the
condition on the argument of the complex scale, `Abs(arg(a + I b)) <
pi/2`, is decided by its real part. With `regularize=True` the strips of
convergence are dropped and the gamma quotient is continued analytically:
Hadamard's finite part of a divergent Mellin-type integral (Marichev's
regularisation).

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import besselj
>>> definite_integral(exp(-a*x)*sin(b*x)*besselj(0, x), (x, 0, oo))
I/(2*sqrt((a + I*b)**2 + 1)) - I/(2*sqrt((a - I*b)**2 + 1))
>>> definite_integral(exp(-2*x)*cos(x)*besselj(0, x), (x, 0, oo))
2**(3/4)*sqrt(5)*(sin(atan(1/7)/2) + 2*cos(atan(1/7)/2))/20
>>> definite_integral(x**(-S(3)/2)*exp(-x), (x, 0, oo))          # divergent
oo
>>> definite_integral(x**(-S(3)/2)*exp(-x), (x, 0, oo), regularize=True)
-2*sqrt(pi)

```

The integrand is also read in rewritten forms: products and powers of
`sin` and `cos` as sums, hyperbolic functions as exponentials, inverse
hyperbolic functions as logarithms, orthogonal polynomials expanded;
`log(1 - x)` on `(0, 1)` is a kernel of its own. With
`principal_value=True` a divergent integral with a simple pole inside the
range gets its Cauchy principal value, from the antiderivative with the
symmetric limits at the pole taken as one limit, and with
`finite_part=True` Hadamard's finite part (the divergent terms of the
excision dropped, so a double pole is regularised); symbolic endpoints go
through the antiderivative with limits under the assumptions.

```python
>>> from sympy_extras.functions import sinh, atanh
>>> definite_integral(exp(-a*x)*sinh(b*x), (x, 0, oo), a > b)
b/((a - b)*(a + b))
>>> definite_integral(x*atanh(x), (x, 0, 1))
1/2
>>> definite_integral(1/(x - 1), (x, 0, 3), principal_value=True)
log(2)
>>> definite_integral(1/x**2, (x, -1, 1), finite_part=True)
-2
>>> definite_integral(exp(-x), (x, a, b))
-exp(-b) + exp(-a)

```

Singular integrands and kinks:

```python
>>> definite_integral(Abs(x - 1)/sqrt(x), (x, 0, 2))
2*(4 - sqrt(2))/3
>>> definite_integral(1/(x*sqrt((x + 1)**2)), (x, -oo, -2))
-log(2)
>>> definite_integral(1/x, (x, -1, 2))
Integral(1/x, (x, -1, 2))
>>> definite_integral(sqrt(sin(x)), (x, 0, pi/2))
2*sqrt(pi)*gamma(3/4)/gamma(1/4)
>>> definite_integral(sqrt(1 - cos(x)), (x, 0, 2*pi))
4*sqrt(2)

```

When the endpoints, or the positions of the singularities and kinks of
the integrand, depend on parameters, the value holds under a condition
the assumptions may not settle: whether each such point lies below both
endpoints, above both, or between them (in either order of the
endpoints) becomes a case of the parameters, each integrated under its
condition and checked numerically at samples of the parameters within
it; the cases with the same value are joined, and the divergent and the
undecided ones are left to the unevaluated branch of the `Piecewise`.
The condition is dropped when the assumptions prove it, and the order
of the endpoints alone needs no case.

```python
>>> p, q, c = symbols('p q c')
>>> definite_integral(1/x, (x, p, q))
Piecewise((-log(p) + log(q), ((p > 0) & (q > 0)) | ((p < 0) & (q < 0))), (Integral(1/x, (x, p, q)), True))
>>> definite_integral(1/(x - c), (x, 0, 1))
Piecewise((-log(-c) + log(1 - c), (c > 1) | (c < 0)), (Integral(1/(-c + x), (x, 0, 1)), True))
>>> definite_integral(1/x, (x, p, q), (p > 0) & (q > p))
-log(p) + log(q)

```

With one real parameter in an integrand built from polynomials by
rational powers and logarithms, over a range with rational or infinite
ends, the cases are complete on the line of the parameter
(`sympy_extras.integrals.parameterline`). The singularities are zeros
of polynomials in the variable and the parameter, and their position
against the range changes only at the real roots in the parameter of
the values of these polynomials at the ends, of their discriminants and
leading coefficients and of their resultants: the *cuts* of the line.
Between two cuts one sample decides, in all of the cell, whether the
integral diverges (a singular point of the closed range at which the
integrand grows like a pole, an infinite end at which it decays no
faster than `1/x`). Each cell in which it converges is integrated under
its own condition (the antiderivative in a positive symbol on a
half-line, cut at the integrable singularities inside the range; the
values of the other cells; the methods on the whole line), every value
is compared with the quadrature at five samples of its cell, and a cut
gets the value of a neighbouring cell when it holds there, or a case of
its own; there is no case where the integral diverges.

```python
>>> r = symbols('r', real=True)
>>> definite_integral(1/(r*x - 1), (x, 0, 1))
Piecewise((log(1 - r)/r, (r < 0) | ((r > 0) & (r < 1))), (-1, Eq(r, 0)), (Integral(1/(r*x - 1), (x, 0, 1)), True))
>>> definite_integral(1/(x**2 - r), (x, 0, 1))
Piecewise((atan(1/sqrt(-r))/sqrt(-r), r < 0), ((log(sqrt(r) - 1) - log(sqrt(r) + 1))/(2*sqrt(r)), r > 1), (Integral(1/(-r + x**2), (x, 0, 1)), True))

```

With two or three real parameters the same polynomials cut the space of
the parameters (`sympy_extras.integrals.parameterspace`): a cylindrical
algebraic decomposition which is sign-invariant for their irreducible
factors gives the cells, those of full dimension with the same signs
form a *region*, written by these signs, and the integral is classified
at the rational sample of every cell of a region (when the samples of a
region disagree, the derivatives of the singular polynomials at the
finite ends are added to the walls, which separates its parts). Each
convergent region is integrated in the forms of its sample and checked
against the quadrature at the sample of every one of its cells; the
walls on which a parameter is a polynomial in the others are integrals
with one parameter less, and a value which holds on a wall between two
regions is not split there. A value of the methods on the whole space
is returned only in the regions where the quadrature confirms it. An
end of the range may be a polynomial in the parameters when the methods
on the range as it is given have no value: where a singularity crosses
such an end and where the two ends meet are walls too, and in a region
where the ends are the other way round the value is minus the integral
from the upper end (`1/(x**2 - u)` over `(0, v)` is
`atan(v/sqrt(-u))/sqrt(-u)` for `u < 0` or `u > v**2`, with `v != 0`;
for `v**2 >= u >= 0` the pole is in the range and there is no case).

```python
>>> u, v = symbols('u v', real=True)
>>> definite_integral(1/(u*x + v)**2, (x, 0, oo))
Piecewise((1/(u*v), ((u > 0) & (v > 0)) | ((u < 0) & (v < 0))), (Integral((u*x + v)**(-2), (x, 0, oo)), True))

```

All the walls between two regions with a value are computed, while they
take less than half of the time limit; the ones which are left are named
with the unevaluated integral. For the square root of a quadratic `Q`
beside a pair of poles `p +- I*q` the real part of `Q(p + I*q)` is a
factor of the space too, on which the real form of the value depends.

The walls and the points where they meet are cells of the same
decomposition, and a value holds on them when the quadrature confirms
it there: where a singularity is at an end and is integrable, the value
of the regions has no exception. A value which the methods give for
every value of the parameters of the ends is checked in each region
too, and gives way to the cases of the regions when one refutes it
(`log(x)` over `(0, v)` was the integral of `log(Abs(x))`, without
`I*pi*v` for `v < 0`).

```python
>>> definite_integral(1/sqrt(x - u), (x, 0, v))
2*(-sqrt(-u) + sqrt(-u + v))
>>> definite_integral(log(x), (x, 0, v))
Piecewise((0, Eq(v, 0)), (v*(log(v) - 1), True))

```

A pole inside the range may be removable on a curve of the space of
the parameters, where a logarithm of the integrand vanishes at it (the
zero set of the resultant of `P - 1` and the singular polynomial for a
factor `log(P)`, `parameterline.removable_polynomials`): the integral
converges there, and the curve gets a case, the continuation of the
value of a neighbouring region when the quadrature confirms it, or the
integral on the curve. `log(x**2 + u)/(x**2 + v)` over `(0, oo)`
diverges for `v < 0` except on the line `u = v + 1`, which has the case
`Eq(u, v + 1) & (v < 0)`; `log(x + r)/(x - 1)` over `(0, 2)` is
`pi**2/4` at `r = 0` alone, and `log(x**2 + r)/(x**2 - 1)` over `(0, 1)`
or `(0, oo)` is `pi**2/4` or `pi**2/2` at `r = 0` alone (elsewhere the
pole at 1 has the residue `log(r + 1)/2`). On a range of positive
numbers `log(x**n)` is `n*log(x)`; over `(0, oo)` an integrand with a
logarithm whose only zero of the denominator on the half-line is a
removable singularity at 1 is folded onto `(0, 1)` by `x = 1/u`
(`log(x)/(x**2 - 1)` is `2*log(u)/(u**2 - 1)` there, `pi**2/4`), not
cut at 1. A dilogarithm of a polar number in a value (`-polylog(2,
-a*exp_polar(I*pi))` for `log(1 - a*x)/x` over `(0, 1)`) is written on
the plane, `-polylog(2, a)`.

A cubic under a square root which has one real root for every value of
the parameter (`x**3 + x + r`: the root is not a rational function of
`r`) is integrated with that root as the parameter, a bijection of the
real line, and the value is written with the root as
`IndexedRoot(r + x**3 + x, x, 0)`; the cases on the line of the root
are intervals of the parameter (`r >= 0` and `r < 0` for
`1/sqrt(x**3 + x + r)` over `(0, oo)`). A value of the parameter
between two cases at which neither holds gets a case of its own from
the integral at that number (`x/sqrt(x**3 + x + r)` over `(0, 1)` at
`r = -2`, where the root is the end 1), and a value which holds off
isolated points of its case leaves them out of its condition.

A logarithm of a polynomial times a rational function with a rational
antiderivative is integrated by parts onto a rational integrand, the
parameters kept (`sympy_extras.integrals.logarithmic`), in the forms of
the cell of the parameters (an arctangent or two logarithms by the sign
of a discriminant at the sample of the cell), and the limits of these
antiderivatives are taken term by term, the logarithms cancelling:
`log(r*x**2 + 1)/(x + 1)**2` over `(0, oo)` is `(pi*sqrt(r) +
r*log(r))/(r + 1)` for `r > 0`.

The isolated values of the parameters at which the value found is
undefined get cases of their own, before the generic one
(`sympy_extras._special_values`): the zeros of the denominators, of the
arguments of the logarithms and of `s - 1` in `zeta(s)`, when they are
described by equations `Eq(p, v)` in one parameter each (a factor linear
in a parameter, `a - b` or `a*b - 1`, the real roots of a polynomial in
one parameter, the finite real solutions of a transcendental factor, `y =
1` for `log(y)`), and the branch taken there is undefined (`0/0`, a
division by zero, `log(0)`) or is the unevaluated integral between the
cases of a singularity. The integral is computed again at each such point,
with the point substituted: the value there is not always the limit of
the generic formula (`k/(k**2 + x**2)` over `(0, 1)` is `0` at `k = 0`,
where the limits are `pi/2` and `-pi/2`). The problem at the point has
fewer parameters and gets its own special values, so that the cases of
two parameters nest (`Eq(a, b)`, then `Eq(a, 0) & Eq(b, 0)` first). Values
excluded by the assumptions or the flags of the symbols, non-real values,
and sets of special values which are not of this form (`a**2 + b**2 = 0`,
the infinitely many zeros of `sin(a)` or the poles of `gamma`) get no
case, and neither do the points where the problem itself is not defined:
the integrand there must be a function of the variable on a set of
positive measure, which it is not when `nan` or `zoo` appears in it
(`log(0)`, a division by zero), when a power `0**e` stays unevaluated (the
sign of `e` unknown: `a**(b*x)` at `a = 0` is `0` or `zoo` according to the
sign of `b*x`) or when a `DiracDelta` of a constant remains
(`DiracDelta(a*u)` at `a = 0`). An unevaluated integral at a point where
the problem is defined is kept as its case, the honest value there. The
cases are an addition to a value already found and cost little: the
points are at most four per value, candidates which are a parameter or
linear in the parameters are read off without factorisation, and the
whole work has a budget of its own, a tenth of the time limit of the
settings and at most half of what is left of an enclosing time limit,
so that the cases never make a solved problem miss its time limit (the
points not reached in time get no case). `special_values=False` turns the cases off
(the region integrals do, their inner integrals being integrated over the
parameters). The numerical checks substitute each such point into the
value and the integrand, since no sample of a region falls on it.

```python
>>> y, k = symbols('y k')
>>> definite_integral(y**x, (x, 0, 2))
Piecewise((2, Eq(y, 1)), ((y**2 - 1)/log(y), True))
>>> definite_integral(exp(k*x), (x, 0, 1))
Piecewise((1, Eq(k, 0)), ((exp(k) - 1)/k, True))
>>> definite_integral(exp(k*x), (x, 0, 1), k > 0)
(exp(k) - 1)/k

```

Rational functions of `sin` and `cos` over whole periods go to the
residues inside the unit circle. With a single parameter and no
assumptions, the result is split into cases between the parameter values
where a pole can cross the circle:

```python
>>> from sympy_extras.core import Symbol, pi
>>> from sympy_extras.functions import cos
>>> from sympy_extras.integrals.residues import period_integral
>>> t, q = Symbol('t'), Symbol('q')
>>> period_integral(1/(q + cos(t)), t, 0, 2*pi).as_piecewise(0)
Piecewise((-2*pi/sqrt(q**2 - 1), q < -1), (2*pi/sqrt(q**2 - 1), q > 1), (0, True))

```

With two or more parameters the places of the poles are proved, or the
parameters are split by the signs of the linear factors of the
polynomials which vanish where a pole can cross the circle (the cells
are convex, so a place read at one point of a cell holds on all of it);
a place which only a sample gives is never kept:

```python
>>> p = Symbol('p')
>>> period_integral(1/(q + p*cos(t)), t, 0, 2*pi, [q > 1, p > 0])
ConditionalValue(2*pi/sqrt(-p**2 + q**2), p - q < 0)

```

Over a part of a period, with one real parameter, the value is written
in a real form with the cases of the parameter: the arctangent, the
logarithm of a positive quotient, and no case where a pole lies in the
range (the integral diverges there):

```python
>>> from sympy_extras.integrals.residues import partial_period_integral
>>> partial_period_integral(1/(q + cos(t)), t, 0, 1, q > 1)
ConditionalValue(2*atan((q - 1)*tan(1/2)/sqrt(q**2 - 1))/sqrt(q**2 - 1))
>>> partial_period_integral(1/(q + cos(t)), t, 0, 1, (q > -1) & (q < 1)).condition
(q < 1) & (q > -cos(1))

```

Over the real line, and over `(0, oo)` for an even integrand, a rational
function times a product of `exp(I*k*x + c)`, `sin` and `cos` of affine
arguments (and their powers) is a sum of exponentials, each closed in its
own half plane by Jordan's lemma. Real poles are allowed where the whole
integrand is regular: the line is indented above them, which makes every
term an ordinary contour integral (no principal values). A frequency of
undecided sign splits the value into its cases, joined into `sign` and
`Abs` when they allow it, and a parameter of a frequency which is not known
to be real gets the condition that it is (the integral diverges
otherwise). Rational functions whose poles move between the half planes
with the parameters (complex parameters included) get the cases of the
signs of the imaginary parts of the poles, and `log(x)**n` times a
rational function over `(0, oo)` is either `0` by the substitution
`x -> 1/x` or the keyhole with `log(z)**(n + 1)`:

```python
>>> from sympy_extras.core import I, Symbol, oo
>>> from sympy_extras.functions import exp, log, sin
>>> from sympy_extras.integrals.residues import residue_integral
>>> s, w, c = Symbol('s'), Symbol('w'), Symbol('c')
>>> residue_integral(exp(-I*s)*sin(s)/(s**2 + 1), s, -oo, oo)
ConditionalValue(I*pi*(1 - exp(2))*exp(-2)/2)
>>> residue_integral(sin(w*s)/s, s, 0, oo)
ConditionalValue(pi*sign(w)/2, Contains(w, Reals))
>>> residue_integral(1/(s**2 + w**2), s, -oo, oo)
ConditionalValue(Piecewise((pi/w, re(w) > 0), (-pi/w, re(w) < 0)), (re(w) > 0) | (re(w) < 0))
>>> residue_integral(log(s)/(s**2 - c*s + 1), s, 0, oo, [c > -2, c < 2])
ConditionalValue(0)

```

`floor`, `ceiling` and `frac` of a function of the variable are
integrated piece by piece between the points where their argument takes
an integer value.
A polynomial in the integer parts of one linear argument has a
closed form between symbolic real ends too:

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import floor
>>> from sympy_extras.integrals.definite import definite_integral
>>> u, n, r = Symbol('u'), Symbol('n', integer=True, positive=True), Symbol('r', real=True)
>>> definite_integral(floor(u), (u, 0, n))
n*(n - 1)/2
>>> definite_integral(floor(u), (u, 0, r))
(2*r - floor(r) - 1)*floor(r)/2

```

## The other methods

The driver tries, after the Mellin method and the residues:

- **Creative telescoping** (`sympy_extras.integrals.telescoping`): for a
  hyperexponential integrand `F(x, t)` (both logarithmic derivatives
  rational), the Almkvist–Zeilberger algorithm finds `a_0(t), ..., a_J(t)`
  and a rational certificate `R` with `sum(a_j * d^j F/dt^j) = d(R F)/dx`,
  so that the integral `I(t)` satisfies the linear ODE
  `sum(a_j I^(j)) = [R F]` between the bounds. `holonomic_ode` returns the
  equation, `holonomic_integral` solves it with the linear ODE solvers of
  `sympy_extras.solvers.linear_ode` (SymPy's `dsolve` when they leave it
  unsolved) and fixes the constants on each interval of the real
  parameter between the singular points of the equation, from the
  behaviour of the integral at the ends of the interval (dominated
  convergence, Laplace's method at infinity) and its values inside
  (`sympy_extras.integrals.holonomic_constants`; the convention is in
  `conventions.md`, "Constants of creative telescoping"). This is the continuous analogue of Zeilberger's algorithm of
  `sympy_extras.concrete.zeilberger`. `sympy_extras.integrals.reduction`
  finds the same telescopers by Hermite reduction (Bostan, Chen, Chyzak, Li
  and Xin): the reduced forms are canonical, so the order is minimal and no
  bound on the certificate is needed; it is tried first, the ansatz second.
  The three modules (and `dfinite` below) work on the objects of the core
  and import no SymPy; `telescoping_sympy`, `reduction_sympy` and
  `dfinite_sympy` are their interfaces on SymPy objects.
- **The rules of the Laplace transform** (`sympy_extras.integrals.laplace`):
  for `g(t)*exp(-s*t)` over `(0, oo)`, division by `t` (the transform
  integrated from `s` to `oo`), multiplication by `t**n` (derivatives of the
  transform), the shifts `Heaviside(t - a)` and `exp(c*t)`, periodic
  integrands (`Abs(sin(t))` gives `coth(pi*s/2)/(s**2 + 1)`) and
  convolutions `Integral(p(u)*q(t - u), (u, 0, t))` (the product of the
  transforms), each piece transformed by the other methods. The module
  is native, on the core; `sympy_extras.integrals.laplace_sympy` is its
  face on SymPy objects.
- **Families of symbolic order** (`sympy_extras.integrals.symbolic_order`):
  `C*x**beta*exp(-p*x)*F(x)` over `(0, oo)` for `F` a Hermite or Laguerre
  polynomial of symbolic degree (`hermite(2*n, sqrt(t))`, A&S 29.3.46), a
  Bessel function `J` or `I` of any order (A&S 29.3.50-29.3.53 with a
  symbolic order) or a product of two of one argument (DLMF 10.8.3,
  `besseli(1/2, t)**2`), a Bessel `Y` or `K` of order `n + 1/2` (`K` a
  terminating series in `1/x`), integrated termwise as a hypergeometric
  series and closed by `hyperexpand`; and `sin(a*t)**m`, `sinh`, `cos`, `cosh` with a
  symbolic integer `m >= 0`, a binomial sum of exponentials summed by the
  Chu–Vandermonde identity: `(2n)!/(4**n*s*rf(1 + I*s/(2*a), n)*rf(1 -
  I*s/(2*a), n))` for `sin(a*t)**(2*n)`. The conditions are those of
  convergence, the boundary of the half plane in `p` left out
  (`conventions.md`, "Laplace transforms of families of symbolic order").
  `elementary_bessel` writes the Bessel functions of half-odd-integer order
  as elementary functions on the principal branches. Native, on the core.
- **Plain parameters** (`sympy_extras.integrals.plainparameters`), tried
  by `conditional_integral` when a parameter not known to be real occurs
  in the exponents, the exact rules before the other methods and the
  continuation after them: sums of `x**alpha*log(x)**m*exp(beta*x)` over
  `(0, oo)` by `Gamma(alpha + 1)*(-beta)**(-alpha - 1)` and its derivatives
  in `alpha` (the terms which cancel at 0 expanded together, the limit at
  the poles of the gamma functions which cancel: Frullani's integrals),
  Gaussians times polynomials by completing the square, exponentials of
  exponentials by `w = exp(u)`, and other integrands `h*exp(p*g)` with `g`
  real by the value for a positive `p` continued analytically to the tube
  of the complex `p` where it is proved analytic (`exp(-t*cosh(x))` is
  `besselk(0, t)` for `re(t) > 0`). The condition is the open region of
  absolute convergence, written with `re` and `im` (`conventions.md`,
  "Plain parameters in the conditions of definite integrals"). The module
  is native.
- **Ends not known to be real** (`sympy_extras.integrals.segments`): the
  integral along the straight segment; rational integrands by partial
  fractions with the logarithms `log((b - r)/(a - r))`, right exactly where
  the segment avoids the pole `r`, and the values of the other methods
  under the condition that the segment avoids the singular points of the
  integrand, checked by quadrature along it (`conventions.md`, "Ends not
  known to be real"). The module is native.
- **More contours** (`sympy_extras.integrals.contours`): the rectangle of
  height `2*pi/c` for `x**n*exp(k*x)*R(exp(c*x))` over the real line
  (`x**2/cosh(x)` is `pi**3/4`, `exp(a*x)/(1 + exp(x))` is `pi/sin(pi*a)`),
  the sector of angle `2*pi/n` for `x**a/(b + c*x**n)` over `(0, oo)` with
  symbolic `a` and `n`, and the indented contour for `R(x)*sin(k*x)` with
  simple real poles cancelled by the sine. The module and the residue
  theorem integrators it builds on (`sympy_extras.integrals.residues`)
  are native, on the core; `contours_sympy` and `residues_sympy` are
  their faces on SymPy objects.
- **Cauchy principal values** (`sympy_extras.integrals.principalvalues`,
  `cauchy_principal_value`): the limit of the integral with symmetric holes
  around the poles inside the range, and over the real line the symmetric
  limit at infinity. Rational functions over any segment (complex and
  symbolic ends, the straight path), the line and half lines by their
  partial fractions and the half residues of the indented contour; sums of
  rational functions times `exp(I*k*x)` (sines, cosines) by Jordan's lemma,
  the even orders of the Laurent expansions checked to cancel between the
  terms (`sin(x)**2/x**2`, `exp(I*x)*sin(x)/x` is `pi/2`,
  `cos(a*x)/(b**2 - x**2)` is `pi*sin(a*b)/b`); an antiderivative with the
  symmetric limits; the poles subtracted and the regular part integrated
  by `definite_integral`. Opt-in: `definite_integral` leaves these
  integrals unevaluated (`docs/conventions.md`, "Principal values"). The
  module is native, on the core; `principalvalues_sympy` is its face on
  SymPy objects.
- **Frullani's theorem and Glasser's master theorem**
  (`sympy_extras.integrals.transformations`): `(f(a x) - f(b x))/x` over
  `(0, oo)` is `(f(0) - f(oo)) log(b/a)`, and `F(x - sum(a_i/(x - b_i)))`
  over the real line (or over `(0, oo)` for an even `F`, the
  Cauchy–Schlömilch transformation) integrates like `F` itself. The
  module is native, on the core; `sympy_extras.integrals.transformations_sympy`
  is its face on SymPy objects.
- **Trigonometric sums over powers of `x`** (`sympy_extras.integrals.dirichlet`):
  `g(x)/x**n` over `(0, oo)` or the real line for a trigonometric sum `g`
  (a product of sines and cosines is written as one by the product
  formulas) which vanishes to order `n` at 0 — the Dirichlet, Frullani
  and Borwein integrals. Integrating by parts `n - 1` times leaves
  `g^(n-1)(x)/x`, a sum without constant term, whose integral is
  `-sum(A_k log(w_k)) + pi/2 sum(B_k)` for the cosine and sine coefficients:
  `sin(x)**3/x**3` is `3 pi/8`, `(cos(x) - cos(2 x))/x` is `log(2)`, the
  product of the sinc functions of `x/(2k + 1)` up to `k = 6` is `pi/2` and
  the next one is not (`467807924713440738696537864469 pi/935615849440640907310521750000`),
  out of the computation and not of a table.
- **Powers and logarithms split by the signs of their factors** (in the
  driver): `(u v)**r = u**r v**r` and `log(u v) = log(u) + log(v)` for
  `u > 0`, so on a piece of the range where no factor of the radicand (or
  of the argument of the logarithm) changes sign, the factors of known
  sign come out one by one — the square roots of squares
  (`sqrt(x**2 + 2 x + 1)` is `x + 1` or `-x - 1`, `sqrt(x - 2 + 1/x)` on
  `(0, 1)` is `(1 - x)/sqrt(x)`), the trigonometric squares
  (`(1 - cos(x))**(3/2)` is `2 sqrt(2) sin(x/2)**3` on `(0, 2 pi)`,
  `sqrt(tan(x)**2 + 1)` is `1/cos(x)` on `(0, pi/3)`, the cardioid's
  `sqrt(a**2 (1 - cos(t))**2 + a**2 sin(t)**2)`), the logarithm of a
  product (`log(sin(x)/x)` on `(0, pi/2)`, `log(x**2)` as `2 log(-x)` on
  the negative axis), `(x - x**2)**k` as `x**k (1 - x)**k`. The squares
  are rewritten before the other methods, the rest after those which read
  a radicand whole (the radical table, the elliptic reductions).
- **Real parts, absolute values, principal branches and segments**
  (`sympy_extras.integrals.realparts`, native): an integrand with `re`,
  `im`, `conjugate`, `Abs`, `sign` or `arg` of a complex function, a
  principal power or logarithm of a negative or complex base, or an
  inverse trigonometric function of a trigonometric one, is rewritten on
  each piece of the range cut at the real zeros and poles of its real
  factors: each complex base is put in the polar form `c*prod(F_i**k_i)`
  with real `F_i` of constant sign, whose phase is then constant, so that
  `B**s = |c|**s*prod(|F_i|**(k_i*s))*exp(I*s*theta)` with `theta` in
  `(-pi, pi]` (DLMF 4.2), and `re`, `im`, `Abs`, ... of it are read off;
  the bases with no such form go through their real and imaginary parts.
  `acos(sin(2*x))`, `atan(tan(x))`, `atan(sin(x)/(cos(x) + 1))` are linear
  between the multiples of a quarter period, with the zeros of the
  trigonometric factors found exactly by the Weierstrass substitution.
  A periodic integrand times a decaying exponential over a half-line is
  `Integral(f, (x, a, a + T))/(1 - q)` with `f(x + T) = q*f(x)`. Complex
  ends are joined by the straight segment `x = a + (b - a)*t`. Every
  piece goes back to the definite integrator, and the value is checked
  against a quadrature split at the ends of the pieces.
- **The mean value of a periodic integrand** (`sympy_extras.integrals.periodic`):
  `Integral(f, (x, c, c + 2*pi*k))` is `2*pi*k` times the constant
  Laurent coefficient of `f` written in `z = exp(I*x)`, read off or summed
  from the Taylor coefficients of the factors (`exp(cos(x))*cos(sin(x))`
  gives `2*pi`, `exp(a*cos(x))*cos(n*x)` gives `2*pi*besseli(n, a)`);
  rational functions of `sin` and `cos` go to the residues instead. The
  module is native, on the core; `sympy_extras.integrals.periodic_sympy`
  is its face on SymPy objects.
- **A table** (`sympy_extras.integrals.tables`): seventy-six entries of
  Gradshteyn and Ryzhik, of Abramowitz and Stegun's Laplace transforms
  and of the literature which no algorithm here reproduces (the Poisson
  and Fejér kernels, `sin(a x)**3/x**3`, `x*log(sin(x))`, `log(gamma(x))`,
  products of Bessel functions, the transforms over `(k, oo)` of the
  Bessel functions of `sqrt(t**2 - k**2)`, Fresnel's integrals, Ahmed's
  integral, ...), matched with their conditions on the parameters and
  checked numerically at sample values in the tests; tried first because
  it is cheap, term by term for a sum. The table is native, on the core;
  `sympy_extras.integrals.tables_sympy` is its face on SymPy objects
  (the entries converted, `TableEntry.from_core`).
- **Elliptic integrals** (`sympy_extras.integrals.elliptic`): square roots
  of cubics and quartics with real roots, `R(x)/sqrt(P(x))` and
  `R(x)*sqrt(P(x))` over a cell between the roots, reduced by the
  substitutions of Byrd–Friedman to Legendre's `elliptic_k`, `elliptic_e`,
  `elliptic_pi` and the incomplete `elliptic_f` (SymPy's parameter
  `m = k**2`); `Integral(1/sqrt(1 - x**4), (x, 0, 1))` gives
  `elliptic_k(1/2)`, the lemniscate constant. Radicands with a pair of
  complex roots (Byrd–Friedman 240, 241) are mapped onto `cos(theta)` by
  the bilinear substitution, any polynomial or rational numerator is
  reduced by the recurrences 310-318 (incomplete powers, multiple poles),
  the organising principle being Carlson's symmetric `R_F` (DLMF 19.25,
  19.29): `Integral(1/sqrt(x**3 + 1), (x, 0, oo))` is
  `gamma(1/6)*gamma(1/3)/(3*sqrt(pi))`. Quartics with no real roots
  (Byrd–Friedman 267) go through the bilinear map sending both quadratic
  factors to `(A*t**2 + B)/(1 + t)**2` and `t = lambda*tan(theta)`:
  `Integral(1/sqrt((x**2 + 1)*(x**2 + 4)), (x, -oo, oo))` is
  `elliptic_k(3/4)`; the irrational quadratic factors of a numeric
  quartic (`x**4 + x - 1`) are built from its `CRootOf` roots, the
  algebraic numbers travelling as dummies decided numerically. The
  module is native, on the core; `sympy_extras.integrals.elliptic_sympy`
  is its face on SymPy objects, which `definite` uses. A function of
  `cos(x)` alone under a square root is reduced at the half angle
  (`1/sqrt(a - cos(x))` over `(0, pi)` is `2*elliptic_k(-2/(a -
  1))/sqrt(a - 1)` for `a > 1`), and with a real parameter the cells of
  its line try the reduction under their own relations
  (`1/sqrt((1 - x**2)*(1 - a*x**2))` over `(0, 1)` is `elliptic_k(a)`
  for `0 < a < 1`). A range on which the radicand is negative or changes
  its sign is cut at its real roots, the root of a negative radicand
  being the principal one; a function of `cos(x)` alone over a range
  within `[0, pi]` is the algebraic integral in `u = cos(x)`
  (`cosine_substitution`), which gives `1/sqrt(a - cos(x))` over `(0,
  pi)` its cases for `a <= 1` (`sqrt(2)*elliptic_k((1 + a)/2) -
  sqrt(2)*I*elliptic_k((1 - a)/2)` for `-1 < a < 1`, `oo` at `a = 1`);
  a cubic with a complex pair of roots and an end in a parameter is
  written with the amplitude `acos(...)` in `(0, pi)` (Byrd–Friedman
  240.00, 241.00), and a binomial cubic `x**3 - a` is reduced in each
  cell of the line of `a` at its real cube root. The constants of a
  reduction are elements of a typed field
  (`sympy_extras.integrals._ellipticfractions`: the rational numbers, a
  number field, the number field of the real root of an irreducible
  cubic, the rational functions of the parameters, with the square root
  of the cosine map adjoined), in which the partial fractions are
  computed: `sqrt(x**3 - 1/2)/(x + 2)**3` over `(1, oo)` takes seconds.
  With the real root `r` of the cubic as a parameter in an interval with
  rational ends, the positions of the poles and of the ends are decided
  by the real roots of polynomials in `r` (`sign_on_interval`), and a
  value which holds off isolated points comes with their condition:
  `sqrt((x - r)*(x**2 + r*x + r**2))/(x + 2)**3` over `(1, oo)` has one
  value for `0 < r < 1` and one for `-2 < r < 0` under `Ne(r, 1 -
  sqrt(3))`. A pole of the prefactor whose mirror image under the
  even-odd split lies in the range is not reduced (`r < -2` there).
- **Elliptic kernels** (`sympy_extras.integrals.elliptickernels`):
  `p(x)*elliptic_k(c*x) + q(x)*elliptic_e(c*x)` with polynomials `p` and
  `q` over a finite range, from the antiderivative `A*K + B*E` with
  polynomials `A` and `B` found by undetermined coefficients
  (Byrd–Friedman 610, 611: `x*elliptic_k(x)` over `(0, 1)` is `10/9`),
  and `x**(alpha - 1)*(1 - x)**(beta - 1)` times `K(x)` or `E(x)` over
  `(0, 1)` by the hypergeometric series of the kernel against the beta
  density, kept when the series at one has a closed form which agrees
  with the quadrature (`elliptic_e(x)/sqrt(1 - x)` is `pi**2/4`).
- **Substitutions of the definite driver**: `u = q(x)**(1/n)` for the
  radical `q(x)**(k/n)` of the integrand, `q` a polynomial of degree at
  most two, nonnegative and monotone on the range (`z*sqrt(sqrt(z**2 - 1) +
  1)` over `(1, sqrt(2))` is `u*sqrt(u + 1)` over `(0, 1)`; the ends of the
  range simplified through their square roots); `u = x + c` for a radical
  of `(x + c)**2 - d`; `t = tan(k*x)` on a range inside `(-pi/2, pi/2)/k`
  and Weierstrass's `t = tan(k*x/2)` inside `(-pi, pi)/k`, when the
  integrand becomes algebraic in `t` (`sqrt(tan(x))` over `(0, pi/2)`,
  `sqrt(tan(x) + sec(x))*sec(x)` over `(0, pi/4)`).
- **Euler-constant integrals**: a sum over `(0, oo)` whose terms diverge
  separately is integrated term by term with the Riesz regularisation of
  the Mellin method, or, where a term's transform has a pole at `s = 1`
  (`exp(-u)/u`, `1/(exp(u) - 1)`), as the limit at 1 of the transforms
  summed, `zeta` expanded about 1 through the Stieltjes constants:
  `1/(exp(x) - 1) - exp(-x)/x` over `(0, oo)` is `EulerGamma`; an integrand
  over `(0, 1)` with `log(x)` inside a function goes through `x = exp(-u)`
  first (Wester's `-log(log(1/t)) + 1/log(t) + 1/(1 - t)` is `2*EulerGamma`).
  The hyperbolic functions of a parameter of a rational function are made
  a positive symbol for the residues (`1/(x**4 + 2*x**2*cosh(2*a) + 1)`
  over `(0, oo)` is `pi/(4*cosh(a))`), and `atan(u) + atan(1/u)` is `pi/2`
  where `u` is positive on the range.
- **Algebraic integrands of genus zero** (`sympy_extras.integrals.algebraic`):
  Euler's substitutions for `R(x, sqrt(a*x**2 + b*x + c))`, `t**n = M(x)`
  for roots of a Möbius function, and Chebyshev's three integrable cases
  of the binomial differential `x**m*(a + b*x**n)**p`; the rational
  integral in the new variable goes back to the driver, and the
  indefinite driver reaches the last two through the substitutions of
  `sympy_extras.integrals.rewriting`, a polynomial radicand's factors of
  exponent beyond the index extracted with their sign, one region each
  (`((x - 1)**2*(x + 1))**(1/3)/x**2` is `(x - 1)*((x + 1)/(x - 1))**(1/3)/x**2`
  for `x > 1` and `(1 - x)*((x + 1)/(1 - x))**(1/3)/x**2` for `x < 1`, the
  antiderivative a `Piecewise`; a nested radical has its innermost root
  substituted first and the substitutions of the result composed with
  it). Trager's algorithm handles the general case of one square root.
  Both modules are native, on the core; `sympy_extras.integrals.algebraic_sympy`
  and `sympy_extras.integrals.rewriting_sympy` are their faces on SymPy
  objects (the rational integral of `algebraic` still comes from
  `definite`, through the face).
- **Series expansion and termwise integration**
  (`sympy_extras.integrals.series`, native on the core; the SymPy face
  `series_sympy`): one factor expanded in its formal
  power series (or a geometric series of exponentials), the moments of the
  rest integrated in closed form in the index, and the series summed by
  the native `summation`, the Zeilberger and polygamma-series algorithms of
  `sympy_extras.concrete`, or a hypergeometric closed form; the interchange
  is justified by absolute convergence or checked numerically.
  `Integral(log(x)*log(1 - x), (x, 0, 1))` gives `2 - pi**2/6`.
- **Convergent series as values** (`sympy_extras.integrals.series_values`,
  native): when no method has a closed form, the integrals whose series of
  integrated terms converges with a proof of the interchange are given as
  an unevaluated `Sum` (see `docs/conventions.md`): Bernoulli's
  `Integral(x**x, (x, 0, 1)) = Sum((-1)**(n + 1)*n**(-n), (n, 1, oo))` and
  the family `x**beta*log(x)**p*exp(c*x**alpha*log(x)**m)` over `(0, 1)`;
  `x**beta*exp(Q(x))` over the half lines and the line, the kernel
  `exp(c_d*x**d)` kept and the exponential of the lower terms expanded
  (one term, summed into hypergeometric functions by the residue classes
  of the index; a pair `p*x**i + q*x**(2*i)` by Hermite's generating
  function: `exp(-x**4 - (1 - x)**2)` over the line is
  `exp(-1)*Sum(hermite(2*n, 1)*gamma(n/2 + 1/4)/(2*(2*n)!))`).
- **Even Laurent polynomials times `exp(a*x**2 + b/x**2)`**
  (`sympy_extras.integrals.gaussian_laurent`, native): the antiderivative
  in `exp` and the two error functions `erf(alpha*x +- beta/x)`, `alpha**2
  = -a`, `beta**2 = -b`, the even powers reduced by parts to `x**0` and
  `x**(-2)`; definite integrals over ranges not containing `0`, with the
  limits at `0` and infinity (`x**2*exp(x**2 - 1/x**2)` over `(1/2, 1)`,
  Maxima's 0.1374323924182213). A coefficient `a` or `b` not known to be
  nonzero gets the case of its value `0` (`erf(beta/x)`, `erf(alpha*x)`,
  or the Laurent polynomial alone).
- **Chyzak's algorithm** (`sympy_extras.integrals.dfinite`): creative
  telescoping for D-finite integrands beyond the hyperexponential ones
  (Bessel functions, orthogonal polynomials, their products), by
  Koutschan's ansatz on the closure of the factors; `dfinite_ode` gives
  the equation of the parametric integral and `dfinite_integral` solves
  it (`exp(-t*x)*besselj(0, x)` over `(0, oo)` gives `1/sqrt(1 + t**2)`).
  Sines and cosines of `x` are first rewritten by `u = tan(x/2)`, and
  exponentials and hyperbolic functions of `x` by `u = exp(x)`
  (`substitutions`): `exp(t*cos(x))` over `(0, pi)` gives
  `pi*besseli(0, t)`, `cos(t*sin(x))` gives `pi*besselj(0, t)`. An
  integrand with the parameter in exponents only (`x**(t - 1)*g(x)`) goes
  to `shift_integral` of `sympy_extras.integrals.telescoping`: a
  recurrence in `t` solved by Gamma functions,
  `x**(t - 1)*(1 - x)**(t + 1)` over `(0, 1)` giving
  `gamma(t)*gamma(t + 2)/gamma(2*t + 2)`.
- **Differentiation under the integral sign**
  (`sympy_extras.integrals.parametric`): `I'(p)` is a simpler integral
  (a factor `1/x` disappears against `exp(-p x)`, a logarithm against
  `x**p`), integrated by the other methods, integrated back in `p`, with
  the constant fixed at `p = 0`, `1` or at infinity; the interchange is
  checked numerically when `settings.numerical_checks` is on. The
  module is native, on the core (its integrals are asked of a
  `ParametricIntegrator`, by default the integrator of `definite`);
  `sympy_extras.integrals.parametric_sympy` is its face on SymPy objects.
- **An antiderivative evaluated by one-sided limits**
  (`sympy_extras.integrals.antiderivative`): the range is cut at the
  singularities of the integrand *and* at the discontinuities of the
  antiderivative (the jumps of `atan` and `log` across branch cuts, which
  Rioboo's and Jeffrey–Rich's constructions repair for rational and
  trigonometric integrands), and the pieces are summed with one-sided
  limits under the assumptions; an infinite limit of one sign exposes a
  divergence, reported as `oo` or `-oo` (`1/x` over `(0, 1)`), while
  infinities of both signs and oscillations leave the integral unevaluated.
  The module is native, on the core (the antiderivative is a step of its
  own, by default the native radical table, the polynomials in
  elementary functions by the native `manualintegrate` and heuristics
  (`elementary_antiderivative`), and the verified methods of the native
  `indefinite`, whose last methods load SymPy);
  `sympy_extras.integrals.antiderivative_sympy` is its face on SymPy
  objects.
  The same verdict is read off the leading term of the integrand at an
  end of the range before any method runs (`c*(x - end)**p` with `p <= -1`
  and a real `c` of known sign: `-sin(x)*tan(x)*csc(x - 1)` over `(0, 1)`
  is `oo`), the other end integrable or divergent to the same infinity.
  The antiderivative comes from the verified methods of
  `sympy_extras.integrals.indefinite` (the radical table first, with the
  Euler substitutions for a rational function of `x` and `sqrt(Q)` of
  another shape; SymPy's `integrate` at once for a polynomial in
  elementary functions of linear arguments, and by parts for such a
  polynomial times `log(x)` or `erf(k*x)`), under the assumptions and an
  eighth of the time limit; its logarithms of real arguments are taken of
  the absolute values before the limits.

- **Ramanujan's master theorem and the method of brackets**
  (`sympy_extras.integrals.brackets`): for a factor outside the Mellin
  table, the coefficients of its Taylor series as a function of the index
  (from SymPy's formal power series) give the Mellin transform directly,
  `Integral(x**(s-1) f(x), (x, 0, oo)) = gamma(s) phi(-s)` for
  `f = sum(phi(k) (-x)**k/k!)`; for a product of two series the bracket
  rule of Gonzalez and Moll eliminates one index and the remaining series
  is summed. The theorem is checked against the table on the kernels both
  know; the method of brackets is a heuristic and is used only where its
  series converge.
- **Asymptotic expansions** (`sympy_extras.integrals.asymptotic` on the
  core, its SymPy face `sympy_extras.integrals.asymptotic_sympy`,
  `asymptotic_integral`): for a parametric integral without a closed form,
  the first terms as the parameter grows, by Watson's lemma
  (`exp(-t*x)*phi(x)`), Laplace's method (`phi*exp(t*h)` with the maxima
  inside or at the endpoints, of any order, several maxima of equal
  height added, to any number of terms), the stationary phase, the
  uniform Airy and error-function expansions of Chester–Friedman–Ursell
  for stationary points which coalesce (`asymptotic_integral(...,
  uniform=True)`; the Airy integral `cos(t*(x**3/3 - a*x))` gives
  `2*pi*t**(-1/3)*airyai(-a*t**(2/3))` exactly) and steepest descent
  through the complex saddle points of `exp(t*h)` when the deformation
  of the contour is justified (`steepest_descent`);
  (`phi*exp(I*t*h)`, leading term), with the order term.
- **Validated numerical integration** (`sympy_extras.integrals.validated`,
  `definite_integral(..., numeric=True)`): when no closed form is found and
  the integral has no parameters, a value with a proved error bound from
  composite Simpson's rule or the five-point Gauss–Legendre rule, whichever
  bound is smaller on each panel, the derivatives enclosed in interval
  arithmetic in centred form (the Taylor shift to the midpoint of the
  panel), panels refined where the bound is largest; algebraic and
  logarithmic endpoint singularities (`x**alpha` with `alpha > -1`,
  `log(x)`) bounded by their closed forms or transformed away by a power
  substitution, removable singularities (`sin(x)/x`) by the Taylor
  remainder, infinite ranges by the exponential or rational map, with
  oscillatory tails integrated by parts (Bonnet's bound). Thirty digits of
  the Gaussian on `(0, 1)`, twenty of `1/(1 + x**2)` on `(0, oo)`.
- **Summability of divergent oscillatory integrals**
  (`sympy_extras.integrals.summability`, `definite_integral(...,
  summability='abel')`, `'cesaro'`, `'gaussian'`): the Abel mean
  `lim Integral(f*exp(-eps*x))`, the Cesàro means `(C, k)` with the
  kernel `(1 - x/R)**k` and the Gaussian mean, each through the inner
  integral under `eps > 0` and the limit under the assumptions; a value
  is kept only when the limit is finite and free of the regulator, so
  `sin(x)**2` over `(0, oo)` has none, and a convergent integral keeps its
  value (Hardy, *Divergent series*, ch. 4-5). The module is native, on
  the core; `sympy_extras.integrals.summability_sympy` is its face on
  SymPy objects.
- **Proofs of divergence** (`sympy_extras.integrals.divergence`, native on
  the core, not a method of the driver: see `conventions.md`, "Proved
  divergence verdicts"): `integral_divergence(f, (x, a, b), assumptions)`
  proves that an integral diverges and says where and how (a
  `Divergence` with the point, the side, the kind `'singularity'`,
  `'growth'` or `'oscillation'`, the condition on the parameters and the
  leading behaviour), or gives `None`; it never calls a convergent integral
  divergent, `sin(x)/x` over `(0, oo)` included. Each end and each
  singularity inside the range is moved to a tail `Integral(g(u), (u, U,
  oo))`, `g` is written as a sum of `exp(lam*u)*R(u)` with `R` of leading
  term `c*u**alpha*log(u)**k`, and the integral diverges exactly when some
  term has `re(lam) > 0`, or `re(lam) = 0` and `(re(alpha), k) >= (0, 0)`,
  or `lam = 0` and `re(alpha) >= -1` (`alpha = -1` with `k >= -1`): the
  increments over `[X, X + t]` of the dominant terms do not tend to 0
  (Cauchy's criterion), the others converge (Dirichlet's test).
  `cos(x)`, `a*sin(x) + b*cos(x)` (unless `a = b = 0`), `x**2*sin(x)**2/(x**2
  + 1)`, `exp(-v*x)*cosh(7*x)` for `re(v) <= 7`, `1/(sin(z) - 1/2)` over
  `(0, 1)` and `exp(1/x)` near `0` diverge; periodic integrands which are
  not zero (`atan(tan(x))`) and comparisons with `1/u` and `1/(u*log(u))`
  by Gruntz's limits cover the rest. `divergences` lists every point,
  `divergence_condition` joins their conditions.
- **Radicals of quadratics** (`sympy_extras.integrals.radicals`, native on
  the core; its SymPy face `sympy_extras.integrals.radicals_sympy`): the
  real antiderivatives of `x**n * Q**(m/2)`, `Q` a quadratic and `m` odd,
  by the reduction formulas of Gradshteyn–Ryzhik 2.26, in arcsines and
  hyperbolic arcsines where SymPy writes complex logarithms (whose limits
  at an algebraic bound fail); tried first by the antiderivative route
  and early by the driver, since these are the integrands the cells of a
  region bounded by circles, spheres and cylinders leave:
  `Integral(2*sqrt(1 - y**2), (y, -sqrt(1 - x**2), x))` for
  `-sqrt(2)/2 < x < 0` is `asin(x) + asin(sqrt(1 - x**2))`.
- **Term by term**: a sum which defeats every method is integrated term
  by term, the value kept only when every term is finite (terms which
  diverge separately may cancel in the sum) and the total passes the
  numerical check; the difference of two circular arcs,
  `sqrt(x)*sqrt(2 - x) - sqrt(1 - x)*sqrt(x + 1)` on `(1/2, 1)`, whose
  antiderivative is a complex `Piecewise`, gives `sqrt(3)/4 - pi/12`, and
  with it the union of two overlapping discs in `IntegralByRanges`.
- **Symbolic-numeric recognition** (`sympy_extras.integrals.recognize`,
  native, with its SymPy face `recognize_sympy`;
  `definite_integral(..., recognize=True)`): a high-precision quadrature
  and an integer relation (PSLQ) with a basis of constants propose a
  closed form, re-checked at forty-five digits. A conjecture, not a proof:
  off by default.

```python
>>> from sympy_extras.functions import atan
>>> from sympy_extras.integrals.telescoping import holonomic_ode
>>> from sympy_extras.integrals.parametric import parametric_integral
>>> x = symbols('x')
>>> p, t = symbols('p t', positive=True)
>>> holonomic_ode(exp(-x**2)*cos(2*t*x), x, 0, oo, t)
Eq(2*t*I(t) + Derivative(I(t), t), 0)
>>> definite_integral(exp(-x**2)*cos(2*t*x), (x, 0, oo))
sqrt(pi)*exp(-t**2)/2
>>> from sympy_extras.functions import gamma
>>> definite_integral(exp(-t*x)*besselj(0, x), (x, 0, oo))
1/sqrt(t**2 + 1)
>>> definite_integral(log(gamma(x)), (x, 0, 1))
log(2*pi)/2
>>> definite_integral(1/sqrt(1 - x**4), (x, 0, 1))
sqrt(pi)*gamma(1/4)/(4*gamma(3/4))
>>> definite_integral(log(x)*log(1 - x), (x, 0, 1))
2 - pi**2/6
>>> definite_integral(sqrt(x)/(1 + x)**2, (x, 0, oo))
pi/2
>>> definite_integral(atan(p*x)/(x*(1 + x**2)), (x, 0, oo))
pi*log(p + 1)/2
>>> definite_integral((x**p - 1)/log(x), (x, 0, 1))
log(p + 1)
>>> definite_integral(1/(2 + cos(x)), (x, 0, 2*pi))
2*sqrt(3)*pi/3
>>> definite_integral(exp(cos(x))*cos(sin(x)), (x, 0, 2*pi))
2*pi
>>> definite_integral(exp(-(x - 1/x)**2), (x, 0, oo))
sqrt(pi)/2
>>> from sympy_extras.functions import cosh
>>> definite_integral(x**2/cosh(x), (x, -oo, oo))
pi**3/4
>>> s = symbols('s', positive=True)
>>> definite_integral(Abs(sin(x))*exp(-s*x), (x, 0, oo))
1/((s**2 + 1)*tanh(pi*s/2))
>>> n = symbols('n', positive=True)
>>> definite_integral(1/(1 + x**n), (x, 0, oo), n > 1)
pi/(n*sin(pi/n))
>>> from sympy_extras.integrals.brackets import ramanujan_master_theorem
>>> from sympy_extras.integrals.recognize import recognize_integral
>>> s = symbols('s')
>>> ramanujan_master_theorem(exp(-x**2), x, s)
MellinTransform(gamma(s/2)/2, (0, oo))
>>> recognize_integral(1/(x**3 + 1), (x, 0, 1))
log(2)/3 + sqrt(3)*pi/9
>>> from sympy_extras.integrals.asymptotic import asymptotic_integral
>>> asymptotic_integral(exp(-t*x)/(1 + x), x, 0, oo, t)
2/t**3 - 1/t**2 + 1/t + O(t**(-4), (t, oo))
>>> definite_integral(x**x, (x, 0, 1), numeric=True, digits=6)
0.783430391

```

## The Risch algorithm (`sympy_extras.integrals.risch`)

The transcendental Risch algorithm of SymPy, extended by Aaron Meurer's
unmerged pull requests: sympy/sympy#30180 and #30221 (the remaining
exp-log cases of Bronstein's book: the cancellation cases of the Risch
differential equation and the parametric problems), #30292 (the
hypertangent cases, with the coupled differential system of `cde.py`),
ported into `sympy_extras/integrals/risch/` with SymPy's BSD licence and
the attribution in every file; #30239 (radicals through the
transcendental algorithm, experimental) and #30282 (type annotations)
are documented there and not ported. The port is self-contained on
SymPy 1.14 and keeps the tests of the branches. `risch_antiderivative`
returns an antiderivative or `None` (nonelementary, or a case still
unimplemented); `is_nonelementary` is the decision. Parameters may
appear in the constant field: a symbolic coefficient in the solution of
a structure equation means a new monomial (`x**v` for a symbolic `v`),
and the rational roots of a polynomial with parameters in its
coefficients are found by `roots`. The modules are native on the typed core: the polynomials of the tower
are `TowerPoly` (`risch/tower.py`) over the field of `RationalFunction`
elements (exact canonical fractions over `ZZ` in the generators, with
`I` and the square roots of integers reduced and taken out of the
denominators), the matrices of the parametric problems `FieldMatrix`;
`risch/risch_sympy.py` is the face on SymPy objects
(`risch_integrate`, `risch_antiderivative`, `is_nonelementary`,
`rational_risch_de`). The native `risch_integrate` of `risch/risch.py`
returns the antiderivative, a proven nonelementary part being a
`NonElementaryIntegral` (the face's `risch_antiderivative` answers `None`
and `is_nonelementary` `True` then; they have no native counterpart).

```python
>>> from sympy_extras.functions import tan
>>> from sympy_extras.integrals.risch.risch import risch_integrate, NonElementaryIntegral
>>> x = symbols('x')
>>> risch_integrate(tan(x)**5, x)
log(tan(x)**2 + 1)/2 + tan(x)**4/4 - tan(x)**2/2
>>> risch_integrate(exp(x)/((exp(x) + 1)**2 + 1), x)
atan(exp(x) + 1)
>>> risch_integrate(1/(x*(log(x)**2 + 1)), x)
atan(log(x))
>>> isinstance(risch_integrate(exp(-x**2), x), NonElementaryIntegral)
True

```

When the integral is not elementary, `risch_integrate` leaves all of it
unevaluated; `risch_integrate_partial` (integration round 32) returns the
part which the algorithm integrates level by level and the rest, `f ==
D(g) + h` (see `docs/conventions.md`, "The elementary part of a
nonelementary integral"):

```python
>>> from sympy_extras.integrals.risch.risch import risch_integrate_partial
>>> risch_integrate_partial(log(x) + exp(exp(x))/x, x)
(x*log(x) - x, exp(exp(x))/x)

```

Radicals inside the tower (`risch/algebraic.py`, original): a root of a
Möbius function of `theta = x`, `exp(c*x)`, `log(a*x + b)`,
`atan(a*x + b)` or `tan(c*x + d)` (of any index), or the square root of a
quadratic in `theta` with a rational Euler substitution, is removed by the
change of variable `u =` the root (Euler's parameter), which leaves a
transcendental tower over `QQ(u)`. Since `D` and `D/Du` have the same
elementary extensions, the integral is elementary in `x` exactly when it is
in `u`, and a nonelementary verdict in `u` is one in `x`. For
`exp(c*x)` and `tan(c*x + d)`, `x` is a primitive over `QQ(u)`: it enters
the tower as `log(s(u))` (`atan(s(u))`), whose generator is mapped back to
`c*x` (`c*x + d`), not to `log(exp(c*x))`, so the answers hold at every
complex point. Integrands algebraic in `theta` go to Trager's algorithm.
One radical whose radicand mixes the generators of the tower
(`sqrt(x + exp(x))`, `(x + log(x))**(1/3)`; `risch/radical_tower.py`,
original) is not removed: the integrand is split into its components `g_j
y**j` in the powers of the radical, which the automorphism `y -> zeta*y`
keeps apart, so the integral is elementary exactly when each component's
is. A component is `h*y**j` with `Dh + (j/N)(Df/f)h = g_j` (a Risch
differential equation), plus, for square roots, the logarithms of the
residues at the normal places (`log((y - beta)/(y + beta))`) and of the
units above the special polynomials and infinity, found by the parametric
equation; without them, no solution proves the integral nonelementary
(the residues and the places which split completely are the only ones
which can carry a logarithm). Roots of any index take logarithms: the
units are found on one branch (those of the others are their conjugates),
so that no root of unity enters the field, and the logarithms of the
conjugates `zeta**k*w - p` are written in pairs as logarithms of real
quadratics and arc tangents. On a curve of positive genus over `QQ(x)`
the units above the special places and infinity are bounded by a theorem
when the radicand is of degree one in `x` (or in a lower monomial): they
are the factors `w - mu*h` of the fibres `x = c` of the pencil `f_0 +
c*f_1` which are `N'`-th powers (the surface is rational, its ring of
polynomials in `t` and `w` factorial), so that `exp(2*x)/sqrt(exp(4*x) +
x*exp(x) + 1)`, whose pencil `t**4 + c*t + 1` has no square, is proved
nonelementary; a radicand of a higher degree in every generator is refused
when its units are not found. What remains is the general case (the
torsion of such curves over `QQ(x)`, integral bases over `k[t]` for the
derivation and divisors on the curve); polynomials in `log(x)` over a
curve, such as `log(x)/sqrt(x**3 + 1)`, are decided by
`algebraic_primitive.py` (below).

```python
>>> risch_integrate(exp(x)*sqrt(exp(x) + 1), x)
2*(exp(x) + 1)**(3/2)/3
>>> risch_integrate(log(x)/sqrt(x), x)
2*sqrt(x)*log(x) - 4*sqrt(x)
>>> risch_integrate(x*exp(sqrt(x))/sqrt(x), x)
(-4*sqrt(x) + 2*x + 4)*exp(sqrt(x))
>>> [isinstance(risch_integrate(f, x), NonElementaryIntegral) for f in (exp(x)/sqrt(x), x*sqrt(1 + exp(x)))]
[True, True]
>>> risch_integrate((1 + exp(x))/sqrt(x + exp(x)), x)
2*sqrt(x + exp(x))
>>> risch_integrate((1 + x)/(x*sqrt(1 + x*exp(x))), x)
log((sqrt(x*exp(x) + 1) - 1)/(sqrt(x*exp(x) + 1) + 1))
>>> isinstance(risch_integrate(sqrt(x + exp(x)), x), NonElementaryIntegral)
True
>>> isinstance(risch_integrate(exp(2*x)/sqrt(exp(4*x) + x*exp(x) + 1), x), NonElementaryIntegral)
True

```

Several radicals over an exponential, and exponentials of a radical
(`risch/mixed_exponential.py`, original; reached from
`algebraic_exponential.py` when nothing before takes the integrand). With
radicals `y_i = B_i**(1/n_i)` of several radicands, one of which involves
the top `t = exp(u)` of the tower (`sqrt(exp(x) - x)*sqrt(exp(x) + x)`),
the integrand is a sum of components `g_a*z_a`, `z_a` the products
`y_1**a_1*...*y_r**a_r`; when the radicals are independent (no product is
in the field up to a constant, Kummer theory: a multiplicity prime to the
index) the automorphisms `y_i -> zeta_i*y_i` keep the components apart and
each is an integral over the field of the one radical `z_a`, decided by
`radical_tower.py`. An exponential `exp(v)` of a radical `v = r*y**s`
(`exp(sqrt(x + exp(x)))`) is a monomial over `L = QQ(x, t)(y)` when `v`
has a pole somewhere, and the integral of `sum a_m*exp(m*v)` is elementary
exactly when every `D(b) + m*D(v)*b = a_m` has a solution `b` in `L` and
the part without `exp(v)` has an elementary integral (Liouville, in the
form of Risch, 1969). The equation is solved in the components of `b` in
the powers of `y`: the orders of a solution at the places of `QQ(x)(t)`
are bounded (from those of `a_m` and `D(v)`; above `t = 0` and infinity
also by the one order at which the leading terms of `D(b)` and
`m*D(v)*b` can cancel, which needs `exp(mu*u/e - m*v(P))` algebraic,
`v(P)` the value of `v` there), and the coefficients of `b` in `QQ(x)`
solve a linear differential system, reduced by elimination to a Risch
differential equation over `QQ(x)`; no solution proves the integral
nonelementary.

```python
>>> from sympy_extras.core.function import diff
>>> risch_integrate(diff(sqrt(exp(x) + x)*sqrt(exp(x) - x)*exp(-x), x), x)
sqrt(-x + exp(x))*sqrt(x + exp(x))*exp(-x)
>>> isinstance(risch_integrate(sqrt(exp(x) - x)*sqrt(exp(x) + x), x), NonElementaryIntegral)
True
>>> risch_integrate((1 + exp(x))*exp(sqrt(x + exp(x)))/sqrt(x + exp(x)), x)
2*exp(sqrt(x + exp(x)))
>>> isinstance(risch_integrate(exp(sqrt(x + exp(x))), x), NonElementaryIntegral)
True

```

Exponentials and tangents of algebraic functions
(`risch/algebraic_exponential.py`, original): when the radicals are of
functions of `x` only, on a curve of any genus (`exp(sqrt(x**3 + 1))`,
`sin(sqrt(x**3 + 1))`, `tan(sqrt(x**3 + 1))`), the integrand is a Laurent
polynomial in the exponentials `exp(V)` (`sin`, `cos`, `sinh`, `cosh`
through `exp(±I*V)`), or a polynomial in one `tan(V)` over a power of
`1 + tan(V)**2`, with coefficients in the function field `E` of the curve.
Its integral is elementary exactly when each Risch differential equation
`b' + V' b = a_V` has a solution `b` in `E` and the part without
exponential has an elementary integral (Bronstein, sections 5.1 and 5.9);
the equation is solved by linear algebra in the space of its pole bounds
(an integral basis normal at infinity), so that no solution proves the
integral not elementary. For `tan(V)` the polynomial reduction leaves
`r1*tan(V) + r0`, elementary only when `r1/(2 V')` is a constant (the
term `log(tan(V)**2 + 1)`), and the poles at `tan(V) = ±I` need the
solutions of `c' - 2*I*j*V' c = alpha` (Bronstein, section 5.10).
Answers of real integrands are written with `cos` and `sin` (`cosh` and
`sinh`). `exp(k*atanh(u))`, `k` an integer, is the algebraic function
`(1 + u)**(k/2)*(1 - u)**(-k/2)` at every point and is integrated as such.
Parameters, logarithms and exponentials inside the radicals are not
handled here.

```python
>>> risch_integrate(3*x**2*exp(sqrt(x**3 + 1))/(2*sqrt(x**3 + 1)), x)
exp(sqrt(x**3 + 1))
>>> risch_integrate(x**2*sin(sqrt(x**3 + 1)), x)
-2*sqrt(x**3 + 1)*cos(sqrt(x**3 + 1))/3 + 2*sin(sqrt(x**3 + 1))/3
>>> risch_integrate(x**2*tan(sqrt(x**3 + 1))/sqrt(x**3 + 1), x)
log(tan(sqrt(x**3 + 1))**2 + 1)/3
>>> [isinstance(risch_integrate(f, x), NonElementaryIntegral) for f in (x*exp(sqrt(x**3 + 1)), tan(sqrt(x**3 + 1)))]
[True, True]

```

Primitive functions over a curve (`risch/algebraic_primitive.py`,
original): a polynomial in logarithms, arc-tangents and inverse
trigonometric or hyperbolic functions of algebraic functions of `x`, with
coefficients algebraic functions of `x` on a curve of any genus
(`log(x)/sqrt(x**3 + 1)`, `asin(x**2)`, `asin(x)*asinh(x)`,
`sqrt(x)*asin(x)`), is integrated by Bronstein's polynomial reduction in
a primitive monomial (Symbolic Integration I, section 5.8): each
coefficient but the last is a limited integration problem `g == b' +
c*eta` over the function field, decided by the part of `g` with at most
simple poles which the Hermite reduction on the curve leaves (unique: a
pole of order `k` of `w` gives `dw` one of order `k + 1`) and Trager's
criterion at infinity; the last coefficient is integrated on the curve.
Both the antiderivatives and the proofs of nonelementarity are exact. A
radical which is a product of the others (`sqrt(x**2 - 1)` next to the
`sqrt(x - 1)*sqrt(x + 1)` of `acosh(x)`, `cbrt(2*x**2 - 2)` next to
`cbrt(x**2 - 1)`) is written through their locally constant quotient, and
the irrational constants (`sqrt(2)`, `2**(1/3)`, `I`) split the integrand
into parts over the rationals. The Hermite reduction and the last
coefficient work on the isotypic components `c_K*y**K` of the integrand,
each on the cyclic curve of its monomial, so that fields of radicals of
degree 8 and more (`sqrt(x)*acosh(x**2)`, `x**(1/3)*acosh(x)`) take a
fraction of a second.
Derivatives with dependent radicals (`asin(x)*acosh(x**2)`: `sqrt(x**2 -
1)` is `sigma*sqrt(1 - x**2)`, `sigma**2 == -1` locally constant) are
integrated in the functions divided by the monomials of the symbols,
`acosh(x**2)/sigma` having the derivative of `-asin(x**2)` (round 32).
A function in a denominator with rational coefficients
(`risch/primitive_fractions.py`, round 32: `sqrt(x**3 + 1)/log(x)`,
`1/(x*sqrt(x**3 + 1)*(log(x)**2 + 1))`) goes through the Hermite reduction
in that function over the curve and the residue criterion (Symbolic
Integration I, theorem 5.6.1): a residue `R(c)/(eta*W'(c))` at a root of
the denominator which is not a constant proves the integral
nonelementary, constant ones give logarithms and arc-tangents of the
function; the polynomial part goes to the reduction above. Radicands which
mix `x` with the functions of one conic (`sqrt(x + asin(x))`) and square
roots dependent on the conic's through a locally constant sign
(`sqrt(x**2 - 1)` next to `acosh(x)`) are integrated in the conic's
parameter (`risch/mixed_primitive.py`, round 32), where the radical is one
over a transcendental tower (`radical_tower.py`).
Not done: algebraically dependent functions (`asin(x**2)*acos(x**2)`,
`asin(x)*acosh(x)`), denominators whose coefficients are not rational
numbers (`1/(x + log(x))` over a curve of positive genus) or with two
functions, parameters, constants other than radicals of rational numbers.

```python
>>> from sympy_extras.functions import asin, acosh
>>> from sympy_extras.integrals.risch.risch import risch_integrate_separate
>>> risch_integrate_separate(asin(x**2), x)
(x*asin(x**2), Integral(-2*x**2/sqrt(1 - x**4), x))
>>> isinstance(risch_integrate(log(x)/sqrt(x**3 + 1), x), NonElementaryIntegral)
True
>>> risch_integrate(acosh(x)/sqrt(x - 1), x)
2*sqrt(x - 1)*acosh(x) - 4*sqrt(x + 1)
>>> risch_integrate_separate(asin(x)*acosh(x**2), x)[0]
x*acosh(x**2)*asin(x) + sqrt(1 - x**2)*acosh(x**2)
>>> isinstance(risch_integrate(sqrt(x**3 + 1)/log(x), x), NonElementaryIntegral)
True
>>> risch_integrate(3*x**2/(2*sqrt(x**3 + 1)*log(x)) - sqrt(x**3 + 1)/(x*log(x)**2), x)
sqrt(x**3 + 1)/log(x)
>>> isinstance(risch_integrate(sqrt(x + asin(x)), x), NonElementaryIntegral)
True
>>> risch_integrate(1/(sqrt(x**2 - 1)*sqrt(acosh(x))), x)
2*sqrt(x**2 - 1)*sqrt(acosh(x))/(sqrt(x - 1)*sqrt(x + 1))

```

When the nonelementary remainder is an algebraic function (`asin(x**2)`,
`sqrt(x)*asin(x)`: the polynomial reduction is an integration by parts
which leaves the last coefficient), `integrals/primitive_parts.py`
(`primitive_by_parts`, round 32) adds its antiderivative by the binomial
(Gauss's hypergeometric function) or elliptic (Legendre's integrals)
methods to the elementary part, the form of Mathematica's
(`2*sqrt(x)*(3*x*asin(x) + 2*sqrt(1 - x**2) - 2*hyper((1/4, 1/2), (5/4,),
x**2))/9`); `indefinite_integral` checks the sum like any other answer.

```python
>>> from sympy_extras.integrals.primitive_parts import primitive_by_parts
>>> primitive_by_parts(asin(x**2), x)
-2*x**3*hyper((1/2, 3/4), (7/4,), x**4)/3 + x*asin(x**2)

```

Dilogarithms (`risch/polylogarithms.py`, original): Baddoura's
theorem, in the criterion of Kaur and Srinivasan (Theorem 1.1 of
arXiv:2104.12504), decides whether an integrand has an antiderivative in
elementary functions and dilogarithms. For a polynomial `f` in logarithms,
`atan`, `acot`, `atanh` and `acoth` of rational functions of `x` (their
derivatives linearly independent), such an antiderivative is `w +
Integral(Sum(t_k*G_k) + G_0)` with `w` a polynomial in the functions `t_k`
and `G_k`, `G_0` rational functions with simple poles: the coefficients of
degree at least 2 of `w'` must be derivatives of rational functions, a
linear condition on the constants of `w`, solved degree by degree from the
top. When it has no solution the integral is proved to need more (the
trilogarithm for `log(1 - x)**2/x`); otherwise every `t_k*G_k` is
integrated in `Li2` by partial fractions (`log(A)*G` with `G` a multiple
of `(A - c)'/(A - c)` for a constant `c > 0` is `-Li2(1 - A/c)` up to
`log(c)` times a logarithm: `-Li2(-x**2)/2` for `log(x**2 + 1)/x`).
`dilog_integrate` returns the decision (`expressible` `True`, `False` or
`None` outside the class, with the reason), `dilog_antiderivative` the
antiderivative or `None`. Not done: logarithms of logarithms, functions in
a denominator, exponentials and radicals, dependent logarithms
(`log(x)*log(2*x)`), and a proof with parameters or radicals in the
coefficients (generic only).

```python
>>> from sympy_extras.functions import atanh
>>> from sympy_extras.integrals.risch.polylogarithms import dilog_antiderivative, dilog_integrate
>>> dilog_antiderivative(log(x**2 + 1)/x, x)
-polylog(2, -x**2)/2
>>> dilog_antiderivative(atanh(x)/x, x)
-polylog(2, -x)/2 + polylog(2, x)/2
>>> dilog_antiderivative(log(x)**2/(x - 1)**2, x)
-log(x)**2 - 2*polylog(2, 1 - x) - log(x)**2/(x - 1)
>>> d = dilog_integrate(log(x)*log(1 - x)/x, x)
>>> d.expressible
False
>>> 'order 3' in d.reason
True

```

Polylogarithms of weight 3 and more (`risch/higher_polylogarithms.py`,
original, integration round 32): when the dilogarithm decision proves that
the weight 2 is not enough, or the integrand has polylogarithms itself
(`polylog(2, x)/(1 - x)`), the antiderivative is sought in logarithms and
`polylog(k, g)` of any order. A Hermite reduction by weight (logarithms
weigh 1, `polylog(k, h)` weighs `k`) leaves an elementary part with
rational coefficients and a pure part `Sum(T**m*B_m)`, `B_m` with simple
poles; the pure part is integrated in a free differential ring whose
generators are the logarithms of the integrand and of the letters (the
roots of the denominators and of the arguments), the logarithms `log(1 -
g)` as these very nodes and `polylog(k, g)` for the cross-ratios `g` of
the letters and of infinity (and for the arguments of the logarithms of
the integrand, `polylog(3, x**2 + 1)`): undetermined coefficients with an
integer matrix, weight by weight, the smaller ansatz first. No identity
between values of logarithms is used, so an answer is right on the whole
plane off its cuts. `polylog_integrate` (`risch/polylogarithms.py`) runs
the dilogarithm decision, then this search, and gives the weight of the
answer. No verdict beyond the weight 2: no Liouville theorem is known for
`Li_n`, `n >= 3`, over a tower of logarithms (Hebisch proves the principle
for the dilogarithm and the descent through exponentials only), so an
integrand not found (`log(x)*log(1 - x)*log(1 + x)/x`, which may need a
multiple polylogarithm) is left undecided.

```python
>>> from sympy_extras.functions import polylog
>>> from sympy_extras.integrals.risch.polylogarithms import polylog_integrate
>>> d = polylog_integrate(log(x)*log(1 - x)/x, x)
>>> d.dilogarithmic, d.weight, d.antiderivative
(False, 3, -log(x)*polylog(2, x) + polylog(3, x))
>>> polylog_integrate(log(1 - x)*polylog(2, x)/x, x).antiderivative
-polylog(2, x)**2/2
>>> polylog_integrate(log(x**2 + 1)**2/x, x).antiderivative
log(-x**2)*log(x**2 + 1)**2/2 + log(x**2 + 1)*polylog(2, x**2 + 1) - polylog(3, x**2 + 1)

```

## Indefinite integration (`sympy_extras.integrals.indefinite`)

`indefinite_integral(f, x)` is the antiderivative by the typed methods
of the package in turn, rational functions by Hermite reduction and the
Lazard–Rioboo–Trager logarithmic part, radicals of a quadratic by the
reduction formulas (negative powers of `x` too, the signs of the cases
decided under the assumptions), the transcendental Risch algorithm, the heuristic
Risch integrator, Trager's algorithm, and the rule-based
`manualintegrate` (native, `sympy_extras.integrals.manualintegrate`) and
SymPy's Meijer G route as the last resort; a candidate is returned only when it
checks as an antiderivative (`is_antiderivative`: `F' - f` cancels or
simplifies to zero, or vanishes at random points under the assumptions),
after a rewriting to a real form when it carries `I` for a real
integrand, and the `Integral` is returned unevaluated otherwise.
`verified_antiderivative` returns the antiderivative with the name of the
method which found it. The module is native, on the core (an integral
left undone is the node `sympy_extras.integrals.integral.Integral`), and
its native methods, checks and special values load no SymPy; SymPy's
heuristic Risch integrator, Meijer G route and `integrate` are the last
methods, reached through the face
`sympy_extras.integrals.indefinite_sympy` (the functions on SymPy objects),
so that SymPy loads only when every native method failed. Powers times exponentials of powers,
`x**(v - 1)*exp(a*x**n + b)` with a symbolic `v`, go through the
incomplete gamma function (`sympy_extras.integrals.exponential`, native,
with its SymPy face `exponential_sympy`), in the real form
`-(-a)**(-s)*uppergamma(s, -a*x**n)/n` for `a < 0` and the confluent
series `x**v*hyper((s,), (s + 1,), a*x**n)/v` otherwise, with the
elementary, `Ei` and error-function cases reduced to; polynomials times `exp(a*x**2 + b*x + c)` by the completed square; `(a*x + b)**w*exp(c*x + d)`
by the shift `t = a*x + b` (`exp(c*x)/(a*x + b)**k` is the exponential
integral `E_k`); rational functions and binomials of an exponential by
`u = exp(c*x)`; a nested power `(x**r)**p` in the exponent or the
prefactor (`exp(a*(x**r)**p)`, `exp(a*x)/sqrt(x**3)`) with the nested
power kept, `-x*V*u**(-s)*uppergamma(s, u)/d` for `u = -a*W`, `d` the
formal degree of `W` and `s = (q + 1)/d` for that of the prefactor `V`, an
identity everywhere where `x**(r*p)` holds on the positive axis only; a
rational function times `exp(c*x)` through `exp(c*r)*Ei(c*(x - r))` at
the simple roots `r` of its denominator, symbolic ones too; and
`exp(alpha*x**2 + beta/x**2)` through the pair `erf(A*x +- B/x)`. Before
SymPy's routes the typed methods are tried
again on the canonical forms of the integrand and on the integrands of
its substitutions (`sympy_extras.integrals.rewriting`): a power of a
base not known non-positive as an exponential (a real base is positive
wherever such a power is real on an interval), `exp(X)**v` as
`exp(v*X)`, `(x**r)**p` as `x**(r*p)`, hyperbolic functions as exponentials, inverse hyperbolic functions as logarithms,
each form valid where the integrand is real; `x = t**k` for fractional
powers of `x` or of a linear factor, `u = exp(c*x)` for rational
functions of an exponential, `x = exp(t)` for rational functions of a
logarithm; the heuristic Risch integrator comes to the forms only
after it failed on the integrand itself, except to the exponentials of
hyperbolic functions, which it tries after the substitutions. The trigonometric integrator
(`sympy_extras.integrals.trigonometric`, `trigonometric_antiderivative`, native
on the core; its SymPy face `sympy_extras.integrals.trigonometric_sympy`)
covers the products of powers of trigonometric and hyperbolic functions
by the raising and lowering formulas, rational functions of `sin` and
`cos` by `t = tan(x/2)` and of `sinh` and `cosh` by `u = exp(x)`
through the typed rational integrator, products with polynomials and
exponentials, and polynomials times inverse functions by parts:
`tan(x)/(1 + sin(x))`, which SymPy leaves unevaluated, and
`cos(x)**2/(1 + sin(x)**2)`, on which it spends its time limit, take a
second each. The heuristic Risch integrator
(`sympy_extras.integrals.heurisch`, `heurisch_antiderivative`, a typed
port of SymPy's with its candidate table always on) takes from the
differential tower the special functions Cherry's structure theorems
allow, their derivatives registered in terms of the components:
`Ei(k*(theta + c))` for a factor `alpha*theta + beta` of the denominator
under `exp(theta)` or `theta = log(h)` (`exp(x)/(x + 1)**2` is
`Ei(x + 1)` up to elementary terms, `x/(log(x) + 1)` is
`exp(-2)*Ei(2*log(x) + 2)`, the logarithmic integral), `erf(u)` and
`erfi(u)` for an exponent `-theta` or `theta` equal to `u**2 + c` with
`exp(c)` in the field (`erf(x + exp(x))`, `erf(exp(x))`), the
dilogarithm where `exp(theta) + 1` divides the denominator
(`x/(exp(x) + 1)`), besides `Si` and `Ci`; the components are
substituted from the largest to the smallest and each family of
rationally related exponentials is one base of which the others are
powers, so that `log(log(x))/x` and the nested exponentials integrate
where SymPy's method gives up. It verifies every result by
differentiation, refuses floating-point coefficients, and writes the
logarithms of conjugates as arctangents; `heurisch_cases`
splits the parameters as SymPy's wrapper does. Sixty-six integrands of
Gradshteyn–Ryzhik's chapter 2 families, rational to Lambert W, integrate
in twelve seconds together. The integrator is native: it works on the
core with the typed polynomials (the constants which the typed `Poly`
does not take as coefficients, `pi`, `exp(y)`, `sqrt(2)`, are
placeholder symbols, as SymPy's `ZZ(pi)` makes them generators) and
solves its linear systems over `QQ`, over the number field of the
algebraic constants (`I`, `sqrt(2)`: the arctangents of `1/(x**4 + 1)`
need `sqrt(2)**2 = 2`) and over the fractions of the parameters;
`sympy_extras.integrals.heurisch_sympy` is its face on SymPy objects.

A binomial differential `x**m*(a + b*x**n)**p` with rational exponents
whose integral Chebyshev's criterion proves non-elementary (none of
`p`, `(m + 1)/n`, `(m + 1)/n + p` an integer) gets the Gauss
hypergeometric closed form, right after Trager's algorithm. The
integrand may be any locally constant multiple of it, powers of products
and quotients of `x` and the binomial nested in any way
(`binomial_exponents`): `sqrt(x**7/(1 - 5*x**2))` is not
`x**(7/2)*(1 - 5*x**2)**(-1/2)` for `x < -1/sqrt(5)`, but has the same
logarithmic derivative, and the antiderivative is written `f*H` with
`H = x*(1 - z)**(-p)*2F1(-p, (m + 1)/n; (m + 1)/n + 1; z)/(m + 1)`,
`z = -b*x**n/a`, which holds for every branch of `f`; where `f` is real
on `z > 1`, the cut of `2F1`, a case in `1/z` gives the real form there.
`is_nonelementary_algebraic` decides these integrands by the same
criterion, both ways. The coefficients `a` and `b` may have parameters
(the exponents stay rational numbers): the case in `1/z` is then taken
under the condition `z > 1` itself, which covers every sign of the
parameters, and `a = 0`, where `z` is undefined and the integrand a
monomial, gets its own case. The definite integrator tries these
antiderivatives on the integrand as given, before its ranges are split
and mapped (which hide the binomial), cut where `z = 1`:
`sqrt(t**7/(1 - 5*t**2))` over `(-1, -1/2)` is
`(16*sqrt(5)*hyper((-7/4, 1/2), (-3/4,), 1/5) - sqrt(10)*hyper((-7/4,
1/2), (-3/4,), 4/5))/280 = 0.14558…`.

```python
>>> from sympy_extras.integrals.indefinite import indefinite_integral, verified_antiderivative
>>> x = symbols('x')
>>> indefinite_integral(sqrt(1 - x**2), x)
x*sqrt(1 - x**2)/2 + asin(x)/2
>>> indefinite_integral(1/(x*(log(x)**2 + 1)), x)
atan(log(x))
>>> verified_antiderivative(sqrt(x**2 + 1)/x, x)
(sqrt(x**2 + 1) - log((2*sqrt(x**2 + 1) + 2)/x), 'radicals')
>>> indefinite_integral(sqrt(1 + x**3), x)
x*hyper((-1/2, 1/3), (4/3,), -x**3)
>>> indefinite_integral(sqrt(x**7/(1 - 5*x**2)), x)
Piecewise((2*sqrt(5)*x*sqrt(x**7/(1 - 5*x**2))*sqrt(5 - 1/x**2)*hyper((-7/4, 1/2), (-3/4,), 1/(5*x**2))/35, x < -sqrt(5)/5), (2*x*sqrt(x**7/(1 - 5*x**2))*sqrt(1 - 5*x**2)*hyper((1/2, 9/4), (13/4,), 5*x**2)/9, True))
>>> from sympy_extras.core import Rational
>>> a = symbols('a')
>>> indefinite_integral((a + x**3)**Rational(-2, 3), x)
Piecewise((-x/(x**3)**(2/3), Eq(a, 0)), (-x*(a/x**3 + 1)**(2/3)*hyper((1/3, 2/3), (4/3,), -a/x**3)/(a + x**3)**(2/3), x**3/a < -1), (x*(1 + x**3/a)**(2/3)*hyper((1/3, 2/3), (4/3,), -x**3/a)/(a + x**3)**(2/3), True))

```

The isolated values of the parameters at which the antiderivative is
undefined get cases as in the definite integrals, written as SymPy's
`integrate` writes them: a single case as `Piecewise((generic, Ne(k,
0)), (special, True))`, several ones first, each under its equations.
A point whose antiderivative is not found gets no case: an unevaluated
`Integral` in a case would make the whole answer unevaluated for the
sake of one value of the parameters, and the generic antiderivative is
returned alone. `verified_antiderivative` returns the generic
antiderivative alone.

```python
>>> a, b, k = symbols('a b k')
>>> indefinite_integral(exp(k*x), x)
Piecewise((exp(k*x)/k, Ne(k, 0)), (x, True))
>>> indefinite_integral(a**(b*x)/x, x)
Piecewise((log(x), Eq(a, 1) | Eq(b, 0)), (Ei(b*x*log(a)), True))
>>> indefinite_integral(sin(a*x)*sin(b*x), x)
Piecewise((0, Eq(a, 0) & Eq(b, 0)), (-(b*x - sin(b*x)*cos(b*x))/(2*b), Eq(a, -b)), ((b*x - sin(b*x)*cos(b*x))/(2*b), Eq(a, b)), ((-sin(x*(a + b))/(a + b) + sin(x*(a - b))/(a - b))/2, True))

```

## Integration by hand, with the steps (`sympy_extras.integrals.manualintegrate`)

A native port of SymPy's `manualintegrate` (SymPy 1.14): the integrand is
matched against the table of a calculus course (powers, exponentials, the
trigonometric and hyperbolic functions, the special functions with
elementary derivatives) and transformed by substitution, integration by
parts (cyclic when the integral comes back), the trigonometric identities
and substitutions, completed squares and partial fractions.
`integral_steps(f, x)` is the tree of the rules applied, frozen
dataclasses whose `eval()` is the antiderivative, and `manualintegrate`
evaluates it; a part it cannot do stays an unevaluated `Integral`. The
rules are generators which yield the integrals they need to an
`IntegralSolver`, as in SymPy's development branch. It is the method
`'manual'` of the indefinite integration, and the first step of
`antiderivative.elementary_antiderivative`.

```python
>>> import sympy_extras.core as core, sympy_extras.functions as fn
>>> from sympy_extras.integrals.manualintegrate import integral_steps, manualintegrate
>>> tc = core.Symbol('t')
>>> manualintegrate(tc**2*fn.cos(3*tc - 1), tc)
t**2*sin(3*t - 1)/3 + 2*t*cos(3*t - 1)/9 - 2*sin(3*t - 1)/27
>>> type(integral_steps(fn.exp(tc)*fn.sin(tc), tc)).__name__
CyclicPartsRule

```

## Trager's algorithm (`sympy_extras.integrals.trager`)

`trager_antiderivative(f, x)` integrates a function rational in `x` and
in one square root `y = sqrt(P(x))`: the integrand is written
`A(x) + B(x)*y`, the rational part goes to the rational integration, and
the algebraic part through Trager's Hermite reduction with the integral
basis `{1, y/d}` (`d` the product of the repeated factors of `P`), which
leaves a remainder with simple poles only; the logarithmic part is found
from the Rothstein–Trager resultant of the residues, with a
logarithm `log(u + v*y)` of prescribed divisor built by Newton lifting
and a linear system, the torsion orders on a curve of genus one tried
up to Mazur's bound. Residues which are the roots of an irreducible
polynomial of degree three or more without short radicals are not written
in closed form: the logarithmic part of such a factor `T` is computed once
over the field `Q[t]/(T)` of a generic root (the class divisor of that
root, the function of prescribed divisor over that field) and written as
the sum over the roots, `RootSum(T(t), Lambda(t, t*log(v(t, x, y))/k))`
(module `sympy_extras.integrals.logsums`; the rule and the option
`rootsum=True/False` in docs/conventions.md); the explicit logarithms with
complex coefficients of a real integrand are written with real logarithms
and arctangents. `trager_reduce` returns the elementary part and the
remainder, `is_nonelementary_algebraic` decides the cases it can prove
(a nonzero remainder without residues is a differential of the first
kind). `definite_integral` uses the antiderivative through the
one-sided limits of the antiderivative route. Several square roots of
polynomials are combined into the root of the product of the radicands
when the integrand is rational in it, and the answer is written back in
the original roots (`y = sqrt(x + 1)*sqrt(x + 2)` satisfies `y**2 = P`
and `y' = P'/(2*y)` everywhere, whereas `sqrt(P)` is `-y` below `-2`);
a perfect-square radicand `sqrt(d**2)` is `d*sign(d)`, the antiderivative
of the rational integrand on each component, and a square root of a
rational function `P/Q` is `y/Q` with `y = Q*sqrt(P/Q)`, `y**2 = P*Q`.
The logarithmic part runs over the field of the parameters; residues
algebraic over them (`sqrt(b - 2*sqrt(a*c))/(4*sqrt(a*c))` for
`sqrt(a + b*x**2 + c*x**4)/(a - c*x**4)`) are made rational by
reparametrizing (`a = alpha**2`, `b` solved from `beta**2 = b -
2*sqrt(a*c)`), the algorithm rerun over the new parameters and the
answer written back. A root `y = P**(1/n)` of index three and more of a
squarefree polynomial integrates by components in the basis `1, y, ...,
y**(n - 1)`: the derivative of `R*y**k` stays in the component `y**k`, so
each is a Risch differential equation `R' + k*P'/(n*P)*R = A_k` over the
rational functions (`x**5*(x**3 + 1)**(2/3)`). A component without a
rational solution goes through Trager's three steps on the curve
`y**n = P` (over the rationals: the residues of a parametric integrand
would be algebraic over the parameters): the Hermite reduction with the
integral basis `1, y, ..., y**(n - 1)` (the multiple poles, the poles at
the ramified points, which carry no residue, and the polynomial part at
infinity), the residues at the places above the roots of the
denominator (the `n`-th roots of the roots of a resultant, the branch
of each place recovered from `y**k`) and at the points at infinity when
`n` divides `deg P`, and, for each orbit of places under `y -> zeta*y`, a
function `v` with divisor `m*(Q_0 - sum(Q_l)/n)` found by linear algebra
over the number field of the residues, the multiple `m` tried up to the
torsion bound; the orbit contributes `sum(rho_l/m*log(v(x, zeta**l*y)))`,
whose real part is the answer in logarithms and arctangents of the root
(Trager's general form over a rational basis of the residues is searched
when the orbits are not torsion by themselves). The differential minus
the logarithmic derivatives found must vanish exactly on the curve, and
the antiderivative is verified by differentiation; a component with a
pole of order two or more at infinity after the reduction, a
differential of the first kind, or a divisor not found torsion within
the bound is left undecided, never answered. A divisor is proved not
torsion by its reduction modulo a prime of residue degree one: its order
there (computed by Khuri-Makdisi's linear algebra on the divisor classes,
`superelliptic.ModularJacobian`) must divide the order of the Jacobian
over `GF(p)`, found from the numbers of points over the fields
`GF(p**i)`, or, at `p = 1 (mod n)`, from character sums over smaller
fields (`superelliptic.character_l_polynomial`):
`1/((x - 2)*(x**4 + 1)**(1/4))` is proved not elementary this way, on a
curve of genus three whose residues generate a field of degree eight.
When the field of all the residues is too large (degree above 12, or
norms which are the roots of a cubic), the logarithmic part is a sum over
the roots of each irreducible factor `h` of the polynomial of the
residues, `RootSum(h, Lambda(t, t/m*log(w(t, x, y))))`, with `w` found
over `QQ(t)` for the places of residue `t` alone (their divisor less its
degree spread over the points at infinity, of order `m`), the sum of the
logarithmic derivatives checked exactly through traces. The
module is native
(objects of the core, no SymPy imported: dense polynomials over `QQ`,
over the number field of a primitive element of the constants, over the
fields of rational functions of the parameters, or `EX`);
`sympy_extras.integrals.trager_sympy` is its face on SymPy objects,
which reaches the general curve through `curves_sympy` (the residues of a
field without radicals written with `CRootOf`); the examples below are
native. A perfect square under the root keeps its root
in the answer, `sqrt(x**2 + 2*x + 1)/(x + 1)` rather than `sign(x + 1)`,
which is wrong for a complex `x` (sympy/sympy#30236).

```python
>>> from sympy_extras.integrals.trager import trager_antiderivative, is_nonelementary_algebraic
>>> x = symbols('x')
>>> trager_antiderivative(x/sqrt(x**4 + 1), x)
log(x**2 + sqrt(x**4 + 1))/2
>>> trager_antiderivative(1/(x*sqrt(x**2 + 1)), x)
-log((sqrt(x**2 + 1) + 1)/x)
>>> trager_antiderivative(sqrt(x**2 + 2*x + 1)/(x + 3), x)
(x - 2*log(x + 3))*sqrt(x**2 + 2*x + 1)/(x + 1)
>>> a = symbols('a')
>>> trager_antiderivative(1/sqrt(x**2 + a), x)
log(x + sqrt(a + x**2))
>>> trager_antiderivative(x**5*(x**3 + 1)**Rational(2, 3), x)
(x**3 + 1)**(2/3)*(x**6/8 + x**3/20 - 3/40)
>>> trager_antiderivative(1/(x*(x**4 + 1)**Rational(1, 4)), x)
log((x**4 + 1)**(1/4) - 1)/4 - log((x**4 + 1)**(1/4) + 1)/4 + atan((x**4 + 1)**(1/4))/2
>>> trager_antiderivative(1/(x**3 + 1)**Rational(1, 3), x)
-log(x - (x**3 + 1)**(1/3))/3 + log(x**2 + x*(x**3 + 1)**(1/3) + (x**3 + 1)**(2/3))/6 + sqrt(3)*atan(sqrt(3)*(2*x + (x**3 + 1)**(1/3))/(3*(x**3 + 1)**(1/3)))/3
>>> trager_antiderivative(x/(x**3 + 1)**Rational(1, 3), x) is None
True
>>> is_nonelementary_algebraic(1/sqrt(x**3 + 1), x)
True
>>> is_nonelementary_algebraic(1/((x - 2)*(x**4 + 1)**Rational(1, 4)), x)
True
>>> f = (6*x**5 + 4*x**3 + 4*x)/(3*x**8 + 3*x**6 - 3*x**4 - 6*x**2 - 3)*(x**2 + 1)**Rational(1, 3)
>>> trager_antiderivative(f, x)
RootSum(27*_t**3 - 3*_t - 1, Lambda(_t, _t*log(-3*_t + (x**2 + 1)**(1/3)))) + RootSum(729*_t**6 + 81*_t**4 - 54*_t**3 + 9*_t**2 - 3*_t + 1, Lambda(_t, _t*log(-3*_t + (x**2 + 1)**(1/3))))
>>> definite_integral((x**2 - 1)/((x**2 + 1)*sqrt(x**4 + 1)), (x, 0, 1))
-sqrt(2)*pi/8

```

## Trager's algorithm on a general curve (`sympy_extras.integrals.curves`)

`curve_antiderivative(f, x)` integrates a function rational in `x` and
in any number of radicals of rational functions of `x`, nested or not,
of any index: `1/(sqrt(x + 1) + sqrt(x - 1))`, `cbrt(x**2*(x + 1))`
together with its powers, `sqrt(x + sqrt(x))`. The radicals `g_i` are
replaced by a primitive element `y = sum k_i g_i` (small integer weights,
the minimal polynomial `F` of `y` over `Q(x)` read off the powers of `y`
in the monomial basis of the radicals, its degree the product of the
indices when the radicals are independent, which is checked by its
irreducibility), and the integrand becomes
an element of the function field `Q(x)[y]/(F)` of
`sympy_extras.polys.functionfields` (`AlgebraicIntegrand`). Trager's
change of variable `x = N + 1/z`, with `N` an integer which is neither a
pole of the integrand nor a root of the discriminant, makes the places
above `z = oo` unramified with the integrand vanishing there twice, so
that his theorem applies: after the Hermite reduction in an integral
basis normal at infinity (the basis of `FunctionField.normal_basis`,
the reduction solving the congruence `b (U V M/e - (m - 1) U V' I) = A
mod V` of Bronstein's lazy Hermite reduction at each step), the integral
is elementary only if the remainder `h` satisfies `h z**2` integral at
infinity, read off from the degrees of its coordinates and the pole
orders of the basis; otherwise it is proved not elementary. The residues
of `h dz` are computed at the places above the roots of its denominator
from the Puiseux expansions of `sympy_extras.polys.puiseux` (one
representative of every class of conjugate places, the denominator
factored over the field of the residues once that field, the splitting
field of their minimal polynomials, is built exactly). A basis of the
residues over the rationals gives the divisors `delta_j`; for each, the
multiples `n delta_j` are tested for being the divisor of a function
`u = N/den` with `N` in the integral basis of bounded degrees, the
vanishing orders imposed on the Puiseux expansions as linear equations
over the rationals. The multiples tried are `1` and then the divisors
of a bound `B` on the order of the torsion of the Jacobian over the
field `K` of the residues, Trager's test by reduction modulo primes
(`sympy_extras.integrals.curves_torsion`): at a good prime `p` (larger
than the degree in `y`, the reduction of the same genus with the
constants `F_p`, a prime of degree one of `K` above `p`) the reduction is
injective on the torsion of order prime to `p` (Katz), so the order
divides `#J(F_p)`, the value at `1` of the numerator of the zeta function
of the reduced curve, counted from its places of degree one over
`F_p, ..., F_p**g` (the fibres of the integral closure above the
singular points); two or three good primes give `B`. A divisor none of
whose multiples up to `B` is principal is not torsion and the integral
is proved not elementary; without two good primes within the limits
(`p**g` at most 40000) the multiples up to twelve are tried and a failure
leaves the question open. The logarithms found must account for `h`
exactly in the field, else the integral is proved not elementary (what
is left is a differential of the first kind). The answer is written back in `x` and the original
radicals through the monomial basis of the radicals, and
`indefinite_integral` checks it by differentiation as every candidate.
`trager_antiderivative`, `trager_reduce` and `is_nonelementary_algebraic`
fall back to this route for the integrands beyond one radical. The
module is native (objects of the core, no SymPy imported);
`sympy_extras.integrals.curves_sympy` is its face on SymPy objects; the
examples below are native.

```python
>>> from sympy_extras.integrals.curves import curve_antiderivative, is_nonelementary_on_curve
>>> x = symbols('x')
>>> curve_antiderivative(1/(sqrt(x + 1) + sqrt(x - 1)), x)
-x*sqrt(x - 1)/3 + x*sqrt(x + 1)/3 + sqrt(x - 1)/3 + sqrt(x + 1)/3
>>> curve_antiderivative(1/(x*sqrt(1 - x**3)), x)
-log((x**3 - 2*sqrt(1 - x**3) - 2)/(2*x**3))/3
>>> is_nonelementary_on_curve(x/sqrt(1 - x**3), x)
True
>>> from sympy_extras.core import Rational
>>> is_nonelementary_on_curve(1/((x - 2)*(x**3 + 1)**Rational(1, 3)), x)
True

```

The last integral was undecided before the torsion test: the residue
divisors at the three places above `x = 2` live over `K = Q(zeta,
9**(1/3))`, the class numbers of `x**3 + y**3 = 1` modulo 61, 67 and 73
(63, 63, 81) bound the torsion of `J(K)` by 9, and neither the divisors
nor their multiples 3 and 9 are principal.

With parameters (symbols other than `x`) the curve is taken over the
field of the rational functions of the parameters
(`sympy_extras.integrals.curves_parametric`): the Hermite reduction,
Trager's criterion at infinity and the test for a differential of the
first kind give answers for generic values of the parameters, and so
does the logarithmic part (`sympy_extras.integrals.curves_parametric_logs`),
computed over the splitting field of the residues, which are algebraic
functions of the parameters; the torsion of the divisors is read at a
good specialisation of the parameters (`1/((x - a)*(x**3 + 1)**(1/3))`
is not elementary: its divisor at `a = 2` is not torsion). See
"Parameters on a general curve" in docs/conventions.md.

```python
>>> from sympy_extras.integrals.curves import curve_reduce
>>> a = symbols('a')
>>> is_nonelementary_on_curve((x**2 - a)**Rational(1, 3), x)
True
>>> is_nonelementary_on_curve(1/((x - a)*(x**3 + 1)**Rational(1, 3)), x)
True
>>> curve_antiderivative(x/((x**2 - a)*sqrt(x**4 + 1)), x)
log((a**2*x**2 - a*sqrt(a**2 + 1)*sqrt(x**4 + 1) + a)/(-a*sqrt(a**2 + 1) + x**2*sqrt(a**2 + 1)))/(2*sqrt(a**2 + 1))

```

Fields of degree eight (three square roots, a square root with a fourth
root) take seconds: the integral basis by Trager's algorithm with the
linear algebra modulo the square factors of the discriminant (a fraction
of a second), the arithmetic of the branches in number fields over the
integers. What stays slow is a field of residues of large degree, whose
norms of degree a hundred and more are factored over the rationals. When
the residues lie in a field of degree three or more, the logarithmic part
is written as a sum over the conjugates (`RootSum`).

## Elliptic integrals of trigonometric and hyperbolic functions (`sympy_extras.integrals.elliptic_trigonometric`)

`trigonometric_elliptic_antiderivative(f, x)` integrates a rational
function of `sin(u)`, `cos(u)` (or `sinh(u)`, `cosh(u)`), `u` linear in
`x`, and of one square root `sqrt(g)` whose radicand is
`p + q*sin(u)**2` (also written with `cos(u)**2`, `cos(2*u)`,
`sin(u)*cos(u)`), `p + q*cos(u) + r*sin(u)`, `p + q*sinh(u)**2`,
`p + q*cosh(u)**2` or `p + q*cosh(u)`, in Legendre's incomplete integrals
`elliptic_f(phi, m)`, `elliptic_e(phi, m)`, `elliptic_pi(n, phi, m)` and
elementary functions (Byrd–Friedman 280–290, DLMF 19.2, 19.7):

- the radicand becomes `A + B*sin(t)**2` by `t = u`, `t = u - pi/4`, the
  half angle `t = u/2` (after the rotation `u - atan2(r, q)` for a linear
  combination of `cos(u)` and `sin(u)`), or the Gudermannian `t =
  atan(sinh(u))` (`sinh(u) = tan(t)`, `cosh(u) = 1/cos(t)`, after the half
  angle for `cosh(u)`);
- with `s = sin(t)`, `c = cos(t)`, `D = sqrt(A + B*s**2)` the integrand is
  `R0(s, c) + T_e(s**2)/D + s*T_o(s**2)/D + c*T_1(s)/D`: the first and the
  odd parts are elementary (integrated in `x`, in `cos(t)`, `sin(t)` or
  `sin(t)**2` by the indefinite integration), and `T_e(s**2)/D dt` is
  `U(w) dw/(2*y)` on the curve `y**2 = w*(1 - w)*(1 - m*w)`, `w = s**2`,
  reduced by Hermite's method (`sine_reduction`: a pole of order `j + 1` at
  a point which is not a root of `h = w*(1 - w)*(1 - m*w)` lowered by
  `(w - r)**(-j)`, every pole at a root `0`, `1`, `1/m` removed, the powers
  of `w` above the first removed) to `s*c*sqrt(1 - m*s**2)*Q(s**2)` plus
  `F`, `E` and one `Pi(1/r)` for each simple pole `r` left; the poles are
  found over the rational numbers, the quadratic number field of the
  discriminant of a quadratic factor, or the rational functions of the
  parameters (the typed fields of `_ellipticfractions`);
- the answer is real where the integrand is: `m = -B/A` when the radicand
  is positive (`m < 0` kept, `elliptic_f(x, -3)` is real), the reciprocal
  modulus with the amplitude `asin(sqrt(m)*sin(t))` and the sign
  `cos(t)/sqrt(cos(t)**2)` when it is positive around `t = k*pi` only,
  the same after `t -> t + pi/2` when it is positive around `t = pi/2 +
  k*pi` only, a characteristic `n > 1` replaced by `m/n` with a logarithm
  of a square (DLMF 19.7.9); with parameters of unknown sign the form for
  `A > 0` with a factor constant where the integrand is analytic.

Every answer is checked by differentiation at real points before it is
returned; the tests also check it at complex points, against mpmath's
quadrature, against the closed forms of Gradshteyn–Ryzhik 3.621.1, and its
continuity across `pi/2 + k*pi` (see `docs/conventions.md`, *Amplitudes of
the trigonometric elliptic integrals*).

```python
>>> import sympy_extras.core as core, sympy_extras.functions as fn
>>> from sympy_extras.integrals.elliptic_trigonometric import trigonometric_elliptic_antiderivative
>>> xt = core.Symbol('x')
>>> trigonometric_elliptic_antiderivative(fn.sin(xt)**2/fn.sqrt(1 - fn.sin(xt)**2/3), xt)
-3*elliptic_e(x, 1/3) + 3*elliptic_f(x, 1/3)
>>> trigonometric_elliptic_antiderivative(1/((1 + fn.sin(xt)**2)*fn.sqrt(2 - fn.sin(xt)**2)), xt)
sqrt(2)*elliptic_pi(-1, x, 1/2)/2
>>> trigonometric_elliptic_antiderivative(1/fn.sqrt(fn.cos(xt)), xt)
sqrt(2)*cos(x/2)*elliptic_f(asin(sqrt(2)*sin(x/2)), 1/2)/sqrt(cos(x/2)**2)
>>> trigonometric_elliptic_antiderivative(fn.sqrt(fn.cosh(xt)), xt)
2*sqrt(cosh(x))*tanh(x/2) - 2*elliptic_e(atan(sinh(x/2)), -1) + 2*elliptic_f(atan(sinh(x/2)), -1)

```

Not done: a denominator whose roots in `sin(t)**2` lie in a field of
degree above two over the constants (`1 + sin(x)**2 + sin(x)**6`, and the
quartics of a factor `2 + sin(x)` after a rotation); the rotation of
`p + q*sin(u)**2 + r*sin(u)*cos(u)` with `q` and `r` both nonzero (a half
angle of an `atan2`); `sqrt(p + q*sinh(u))` (a cubic under the root, the
elliptic integrals of algebraic functions); the special characteristics
`n = +-sqrt(m)` and the other torsion points, for which `Pi(n)` is `F`
plus an elementary function, are left as `elliptic_pi`.

## Integrals over regions: `IntegralByRanges`

`IntegralByRanges(f, condition)` is the integral of `f` over the region of
the integration variables described by `condition`, a Boolean combination
of polynomial inequalities and equations, the counterpart of Mathematica's
`Integrate[f, {x, y} ∈ ImplicitRegion[...]]` or `Integrate[Boole[cond] f,
...]`. It is evaluated through the cylindrical algebraic decomposition of
`sympy_extras.polys.cad`: the cells of the decomposition adapted to the
polynomials of the condition are stacks of intervals whose endpoints are
algebraic functions of the earlier variables, so the integral over a
region is the sum over the full-dimensional cells where the condition
holds of iterated integrals with explicit bounds, computed innermost
first by `definite_integral`. Parameters of the condition come first in
the variable order and give a case distinction on their cells. Shortcuts come before the decomposition: a disc, annulus or ball (or an
ellipse, ellipsoid or shifted disc, scaled to one) with an integrand
depending on the distance from the centre only is integrated in polar or
spherical coordinates, a cylinder-like region (a disc condition in `x`, `y`
and bounds on `z` linear in `z`) in cylindrical coordinates, and a
condition whose relations are linear in the last variable (`y < exp(x)`,
`y*exp(x) < 1`, which the CAD cannot take) is integrated by Fubini's
theorem with the bounds solved for that variable, the crossings of the
bounds found by `solve`, and unbounded outer variables allowed.

The module `sympy_extras.integrals.regions` is native (core objects, no
SymPy); the one-dimensional integrals are a typed `Integrator` given as
`integrator=`, by default the native `definite_integral`. The
functions on SymPy objects are in `sympy_extras.integrals.regions_sympy`;
the examples below are native.

```python
>>> from sympy_extras.integrals.regions import IntegralByRanges, integrate_by_ranges
>>> x, y, z, r = symbols('x y z r')
>>> IntegralByRanges(1, x**2 + y**2 < 1).doit()
pi
>>> integrate_by_ranges(x*y, (x > 0) & (y > 0) & (x + y < 1))
1/24
>>> integrate_by_ranges(1, (0 < x) & (x < y) & (y < x**2) & (x < 2))
5/6
>>> integrate_by_ranges(1, x**2 + y**2 + z**2 < 1)
4*pi/3
>>> integrate_by_ranges(1, x**2 + y**2 < r**2, [x, y], r > 0)
pi*r**2
>>> integrate_by_ranges(exp(-x**2 - y**2), x**2 + y**2 < 1)
-pi*exp(-1) + pi
>>> integrate_by_ranges(1, (x > 0) & (x < 1) & (y > 0) & (y < exp(x)))
-1 + E
>>> integrate_by_ranges(1, x**2/4 + y**2/9 < 1)
6*pi
>>> integrate_by_ranges(1, (x**2 + y**2 < 1) & (z > x**2 + y**2) & (z < 1))
pi/2

```

With `measure='hausdorff'` the integral is taken with respect to the
`(n-1)`-dimensional Hausdorff measure on the hypersurface given by one
equation among the conditions (a curve in the plane, a surface in space):
the section of the decomposition is the explicit branch of the root, the
integrand is multiplied by the surface element `sqrt(1 + |grad phi|**2)`
and the remaining variables are integrated as before. Bounds which are
not polynomial but monotone in the last variable (`y**2 < exp(x)`) are
solved for it.

```python
>>> from sympy_extras.core import Eq
>>> integrate_by_ranges(1, Eq(x**2 + y**2, 1), measure='hausdorff')
2*pi
>>> integrate_by_ranges(y, Eq(x**2 + y**2, 1) & (y > 0), measure='hausdorff')
2
>>> integrate_by_ranges(1, Eq(z, x**2 + y**2) & (z < 1), measure='hausdorff')
pi*(-1 + 5*sqrt(5))/6
>>> integrate_by_ranges(1, (x > 0) & (x < 1) & (y > 0) & (y**2 < exp(x)))
-2 + 2*exp(1/2)

```

A region with a rotational symmetry, one whose relations and integrand
see a group of two or more variables only through the sum of their
squares, is reduced to its profile in the half-plane of the radius
(`sympy_extras.integrals.axisymmetric`, native on the core; the SymPy
face `axisymmetric_sympy`): the group becomes one variable
`rho > 0` with the weight `2*pi**(k/2)/gamma(k/2)*rho**(k - 1)`, the area
of the unit sphere `S**(k-1)`, and the profile, one dimension smaller and
bounded by conics, goes back to the decomposition. Invariance is decided
exactly by the infinitesimal rotations `u*dP/dv - v*dP/du = 0`. Two
balls, a ball cut by a paraboloid, a cylinder or a plane, their unions
and differences, and the same in four dimensions come out in a second
or two; with `measure='hausdorff'` the same weight gives the areas of
caps and of paraboloids and the lengths of circles of intersection. A
ball cut by planes with a common normal is a body of revolution about
that normal: the frame along it, scaled by the normal's length so that
the offsets stay rational, is a similarity, and the integral is that in
the new frame times `|a|**(-d)`, `d` the dimension of the measure:

```python
>>> ball = x**2 + y**2 + z**2 < 1
>>> integrate_by_ranges(1, ball & ((x - 1)**2 + y**2 + z**2 < 1))
5*pi/12
>>> integrate_by_ranges(1, ball & (z > x**2 + y**2))
5*pi*(3 - sqrt(5))/12
>>> integrate_by_ranges(1, Eq(x**2 + y**2 + z**2, 1) & (z > S(1)/2), measure='hausdorff')
pi
>>> integrate_by_ranges(1, Eq(x**2 + y**2 + z**2, 1) & Eq((x - 1)**2 + y**2 + z**2, 1), measure='hausdorff')
sqrt(3)*pi
>>> w = symbols('w')
>>> integrate_by_ranges(1, (x**2 + y**2 + z**2 + w**2 < 1) & ((x - 1)**2 + y**2 + z**2 + w**2 < 1))
pi*(-9*sqrt(3) + 8*pi)/24
>>> integrate_by_ranges(1, ball & (x + y + z > -1) & (x + y + z < 1))
16*sqrt(3)*pi/27
>>> integrate_by_ranges(1, Eq(x**2 + y**2 + z**2, 1) & Eq(x + y + z, 1), measure='hausdorff')
2*sqrt(6)*pi/3

```

A bounded polytope (linear inequalities with rational coefficients,
parameters allowed in the constant terms) with a polynomial integrand is
integrated exactly without the decomposition: the vertices are
enumerated from the facets, the polytope is triangulated by pulling, and
each simplex is mapped onto the standard simplex where the monomials
integrate by Dirichlet's formula. With `dimension=n`, `n` an integer or
a symbol, a radial integrand of the distance `r` integrates in `n`
dimensions through the area of the unit sphere:

```python
>>> integrate_by_ranges(x**2 + y**3, (x > 0) & (y > 0) & (x + y < 1) & (x + 2*y < S(3)/2) & (y - x < S(1)/2))
2521/25920
>>> n = symbols('n', positive=True, integer=True)
>>> integrate_by_ranges(1, r < 1, dimension=n)
pi**(n/2)/gamma(n/2 + 1)
>>> integrate_by_ranges(exp(-r**2), True, dimension=n)
pi**(n/2)

```

Several equations give curves (the Gram determinant of the graph
parametrisation is the line or surface element), and a cell bounded by
the root of a cubic gets the trigonometric or hyperbolic form of the root
when it is real, or the variables are reordered so that the bound is
explicit in another variable:

```python
>>> integrate_by_ranges(1, Eq(x**2 + y**2 + z**2, 1) & Eq(z, 0), measure='hausdorff')
2*pi
>>> integrate_by_ranges(1, Eq(y, x**2) & Eq(z, x) & (x > 0) & (x < 1), measure='hausdorff')
(asinh(sqrt(2)) + sqrt(6))/2
>>> integrate_by_ranges(1, (x > 0) & (y > 0) & (x**3 + y**3 < 1))
2**(1/3)*gamma(1/6)*gamma(1/3)/(12*sqrt(pi))

```

The Fourier series of the classical table (`log(sin(x))`, `log(cos(x))`,
`log(tan(x))`, `log(1 - cos(x))`, `x`, `x**2`, `Abs(sin(x))`, ...,
Gradshteyn–Ryzhik 1.441-1.444), the parametric entries `log(P + Q*cos(x))`
and `1/(P + Q*cos(x))` (the Poisson kernel, GR 1.447-1.448) and the
series computed for other factors (the coefficients as integrals with a
symbolic index, in the half-range or full orthogonal systems of `(a, b)`)
are integrated termwise over their ranges of validity, against each
other and against harmonics by orthogonality, and against another factor
through the moments of the harmonics (Parseval's theorem justifies the
interchange for two square-integrable factors):

```python
>>> definite_integral(log(sin(x)), (x, 0, pi))
-pi*log(2)
>>> definite_integral(x*log(sin(x)), (x, 0, pi/2))
-pi**2*log(2)/8 + 7*zeta(3)/16
>>> definite_integral(log(sin(x))*log(cos(x)), (x, 0, pi/2))
pi*(-pi**2 + 24*log(2)**2)/48
>>> from sympy_extras.integrals.series import fourier_integral
>>> a = symbols('a', positive=True)
>>> fourier_integral(x**2/(1 - 2*a*cos(x) + a**2), x, 0, pi, [a < 1]).value
pi*(-12*polylog(2, -a) - pi**2)/(3*(a**2 - 1))

```

The integration variables are those of the condition unless `variables`
lists them or `parameters` names the symbols to leave alone:
`integrate_by_ranges(1, x**2 + y**2 < a**2, parameters=[a])` is `pi*a**2`,
where the bare call integrates over `a` as well and finds the unbounded
solid infinite. The cases of the parameters come back as one expression
when their values agree (`pi*a**2` on both sides of `a = 0`, and `0`
there), as a `Piecewise` otherwise (`Piecewise((pi*a, a > 0), (0, True))`
for `x**2 + y**2 < a`).

Some conventions of the region integrals. Under the Lebesgue measure the
equations and non-equations in the integration variables are dropped
before any route runs (`Ne(p, 0)` holds and `Eq(p, 0)` fails up to a set
of measure zero), so a box cut along a curve costs what the box costs;
the Hausdorff measure keeps them, and takes the dimension of the variety
from the decomposition, so that dependent equations (`Eq(y, x) & Eq(x -
y, 0)`) describe the same curve as one of them. A bound solved for the
last variable restricts the others to where it is real: `y < log(x)`
means `x > 0`, `y > x**(1/3)` means `x >= 0` (SymPy's principal root). The
radial routes accept an integrand as a function of the distance only
when it agrees with its value on the axis at points of every orthant and
under finite rotations (`Heaviside(x)` is not radial). The cases of a
parameter are labelled by the roots of the projection polynomials in
explicit form (`a > sqrt(2)`), which tell the cells apart where the signs
of the polynomials do not. An unevaluated `IntegralByRanges` is an
ordinary expression: its integration variables are bound, and it can be
substituted, copied and pickled.

## Complex integrands over a real range (`sympy_extras.integrals.branchcuts`)

An antiderivative of an integrand with complex coefficients is in general
discontinuous on the real line: the argument of a logarithm or of a
fractional power crosses the negative axis, the argument of `atan` crosses
the imaginary axis above `I`. `continuous_definite_integral(f, x, a, b)`
evaluates the integral over a real range without parameters by Jeffrey's
rectification: the range is cut at the points where the antiderivative may
jump and the one-sided limits at the ends of the pieces are added. Only a
finite superset of the jumps is needed, since a point where the
antiderivative is continuous adds nothing.

- `cut_arguments(F, x)` reduces every function with a cut to a cut
  argument `u` whose cut is `u <= 0` (`log(v)`, `v**c`: `v`; `asin`, `acos`,
  `atanh`: `1 - v**2`; `atan`, `asinh`: `1 + v**2`; `acosh`: `v - 1`, ...),
  and lists the expressions whose zeros are poles.
- `cut_points(F, x, a, b)` finds the points exactly. For an algebraic `u`
  the radicals and `I` are eliminated by resultants into `S(x, T)` with
  `S(x, u(x)) = 0`; between the real roots of its leading coefficient, of
  `S(x, 0)` and of its discriminants, every root `T(x)` is analytic and
  either never real or real of one sign, so `u` stays off its cut. A
  transcendental `u` gives the zeros of its imaginary part by `solve`.
- `side_limit(F, x, c, side)` takes the limit node by node: a function
  continuous at the limit of its argument takes its value there, one whose
  cut argument tends to a point of the cut takes the value of the side it
  comes from, chosen among exact candidates (`P`, `conjugate(P)`,
  `P + 2*pi*I`, `P*exp(2*pi*I*c)`, ...) by the value next to the point.

Every limit is compared with the antiderivative next to its point and the
value with mpmath's quadrature over the pieces, when the numerical checks
are on. `complex_valued(f, x, a, b)` tells whether an integrand without
parameters takes values off the real line in the range (`I` in it, or
`acoth(x)` on `(0, 1)`): the integrals for which this method comes first.

```python
>>> from sympy_extras.core import I, S, Symbol
>>> from sympy_extras.functions import asinh, sqrt
>>> from sympy_extras.integrals.branchcuts import continuous_definite_integral, cut_points
>>> z = Symbol('z')
>>> cut_points(asinh(z - 2*I), z, -S.One, S.One)
[0]
>>> continuous_definite_integral(1/sqrt(1 - (I*z + 2)**2), z, -S.One, S.One)
-I*asin(2) + asinh(1 - 2*I) + asinh(1 + 2*I) + I*conjugate(asin(2))

```

## What is not done

Tracked in issue #53 of the repository, with the alternatives worth adding.

- Products of three or more functions of the table (a double
  Mellin–Barnes integral, not a G-function) unless one of them is
  trigonometric or hyperbolic, and functions outside the
  table (`sinh`, `cosh` and `besseli` without the exponential which makes
  them decay, inverse hyperbolic functions, `LambertW`, the Struve
  functions, which SymPy lacks, ...): the driver falls back to SymPy.
- A G-function on the unit circle `|z| = 1` (products of two kernels with
  equal scales, `airyai(x)**2`) whose Slater series diverge there: the
  analytic continuation of the sum is not attempted.
- The logarithmic cases of Slater's theorem (parameters of the G-function
  differing by integers) are computed as limits of the general case, which
  SymPy's `limit` does not always manage.
- Principal values of divergent integrals.
- Special values of the parameters which are not isolated values
  `Eq(p, v)` of the form above: a curve such as `a**2 + b**2 = 0` given
  by no equation linear in one parameter, the infinitely many poles of
  `gamma`, `tan` or of the parameters of a hypergeometric function, the
  complex zeros of a denominator; and values at which the generic formula
  is defined but wrong without a condition saying so (a coefficient of
  the integrand vanishing there).
- Complex parameters: the conditions are written for real parameters
  (an inequality on a parameter states that it is real); a parameter which
  may be complex gets a condition on its argument, `Abs(arg(a)) < pi/2`.
- Region integrals whose cell boundaries have no explicit form in any
  order of the variables (roots of polynomials of degree five or more
  with parametric coefficients), and regions described by non-polynomial
  conditions which are not monotone in the last variable.

## References

- O. I. Marichev, *Handbook of integral transforms of higher
  transcendental functions: theory and algorithmic tables*, Ellis Horwood,
  1983.
- V. S. Adamchik, O. I. Marichev, *The algorithm for calculating
  integrals of hypergeometric type functions and its realization in
  REDUCE system*, ISSAC 1990, pp. 212–224.
- L. J. Slater, *Generalized hypergeometric functions*, Cambridge
  University Press, 1966, section 5.2.
- A. Erdélyi et al., *Tables of integral transforms*, vol. I,
  McGraw-Hill, 1954, chapter VI (Mellin transforms).
- A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, *Integrals and
  series*, vol. 3, Gordon and Breach, 1990, chapters 2.24 and 8.4.
- NIST Digital Library of Mathematical Functions, chapter 16.17,
  https://dlmf.nist.gov/16.17.
- G. E. Collins, *Quantifier elimination for real closed fields by
  cylindrical algebraic decomposition*, 1975 (the CAD behind
  `IntegralByRanges`).
