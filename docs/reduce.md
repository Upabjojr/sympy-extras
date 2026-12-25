# Exact equation solving and reduction

Modules: `sympy_extras.assumptions.resolve`, `sympy_extras.assumptions.solve` (SymPy face `solve_sympy`),
`sympy_extras.polys.virtual_substitution` (SymPy face `virtual_substitution_sympy`), `sympy_extras.polys.comprehensive` (SymPy face `comprehensive_sympy`),
`sympy_extras.polys.roots`, `sympy_extras.solvers.integers`,
`sympy_extras.solvers.transcendental` (SymPy face `transcendental_sympy`).

Mathematica's notes on its internal implementation list the algorithms
behind `Solve`, `Reduce` and `Resolve` (and, further down, `DSolve`,
`Sum`, `Series` and `Limit`). The tables compare SymPy with what
sympy-extras added beyond it. They date from when sympy-extras extended
SymPy: a dash in its column means that the algorithm was then left to
SymPy. The native modules have since ported many of them, and
sympy-extras is becoming a standalone library.

| Algorithm (Mathematica) | SymPy | sympy-extras |
| --- | --- | --- |
| Linear equations: Gaussian elimination, sparse and modular methods | `linsolve`, `Matrix.rref`, `DomainMatrix` | — |
| Root objects: real roots by continued fractions (Vincent–Collins–Akritas), complex roots by Collins–Krandick, validated numerics | `CRootOf`, `Poly.intervals`, `real_roots` | radicals for the roots of decomposable polynomials (`polys.roots`) |
| Transcendental `Root` objects: exact exp-log root isolation over the reals | — | `solvers.isolation`: `TranscendentalRoot`, `isolate_real_roots` (Rolle recursion on the derivative, certified signs by interval arithmetic), used by `solve` when `solveset` gives a `ConditionSet` |
| Polynomial equations: explicit formulas to degree four, `Factor`, `Decompose`, cyclotomic and other special polynomials | `roots` (formulas, binomials, cyclotomic, quintics, functional decomposition), `factor` | — |
| Systems of polynomial equations: Gröbner bases | `groebner`, `solve_poly_system`, `nonlinsolve` | `Ideal` (elimination, saturation, radicals; `polys.ideals`) |
| Non-polynomial equations: change of variables and polynomial side conditions | `solveset` (`_transolve`, `_solve_trig`, `_solve_radical`) | `solvers.transcendental`: kernels with side conditions, inverse-image database, assumptions on parameters, Lambert W fallback (both real branches) |
| `Reduce` over the reals: cylindrical algebraic decomposition | — | `polys.cad`, `resolve`; the cylindrical output of `Reduce` and `CylindricalDecomposition` (bounds which are root functions, parametric `Root` objects): `cylindrical_formula`, `cylindrical_set`, `IndexedRoot`, and `solve` for systems of inequalities in several unknowns |
| `Reduce` over the complex numbers: Gröbner bases | — | `polys.comprehensive`: comprehensive Gröbner systems (Kapur–Sun–Wang), `resolve(domain=S.Complexes)`; the solutions with the cases of the parameters: `solvers.parametric.parametric_cases` (triangular decomposition with the parameters as the smallest variables), `solve(..., cases=True)` |
| Linear and quadratic quantifier elimination (Loos–Weispfenning and Weispfenning virtual substitution) | — | `polys.virtual_substitution` (linear and quadratic cases), used first by `resolve` |
| Linear Diophantine equations: Hermite normal form | `diophantine` (single equations), `hermite_normal_form` | `solvers.integers.linear_diophantine_system` (systems, with parameters) |
| Linear Diophantine inequalities: Contejean–Devie | — | `solvers.integers.hilbert_basis`, `minimal_nonnegative_solutions` |
| Presburger arithmetic (quantified linear integer formulas) | — | `solvers.integers.cooper`, `resolve(domain=S.Integers)` |
| Univariate polynomial equations over the integers: Cucker–Koiran–Smale | `solveset(..., S.Integers)`, `diophantine` (integer roots by factorisation) | — |
| Binary quadratic Diophantine equations: Hardy–Muskat–Williams, Gauss/Dirichlet/Lagrange (Pell) | `diophantine` (`diop_quadratic`, `diop_DN`) | — |
| Thue equations (Tzanakis–de Weger, Bilu–Hanrot) | — | `solvers.thue_equation`: units of the order by enumeration and saturation, Baker–Wüstholz bound, de Weger's LLL reduction, enumeration |
| Exponential Diophantine equations | — | `solvers.exponential_diophantine`: `pillai` (all the solutions of `r a**x - s b**y = c`: Baker–Wüstholz bound, continued fraction or Baker–Davenport reduction, search), `exponential_polynomial_roots` (the integer zeros of `sum p_i(n) a_i**n`); more than two exponentials: not yet |
| Assumptions in `Simplify`/`Refine`: CAD, simplex/Loos–Weispfenning, Gröbner bases | — | `ask`, `refine`, `simplify` with statement assumptions; linear formulas decided by Loos–Weispfenning virtual substitution before the CAD |
| Number theory rules for integer functions | `Q.even`/`Q.odd` handlers | residues of integer polynomials in `refine` (`(-1)**(n**2 + n)`, `Mod(n**3 - n, 6)`) |

## Differential equations, sums and products, series and limits

The same notes describe `DSolve`, `Sum`/`Product`, `Series` and `Limit`.
The sympy-extras column lists what was added beyond SymPy, as above.

| Algorithm (Mathematica) | SymPy | sympy-extras |
| --- | --- | --- |
| Linear ODE systems with constant coefficients: matrix exponentials | `dsolve` (`linodesolve`) | — |
| Second order linear ODEs: Kovacic's algorithm | rational Riccati solutions only (`riccati`) | `solvers.kovacic` (all three cases) |
| Higher order linear ODEs with rational coefficients: Abramov–Bronstein rational and exponential solutions, factorisation (Bronstein, van Hoeij), reduction of order | — | `solvers.linear_ode`: polynomial, rational and hyperexponential solutions (exponential parts at infinity from the Newton polygon, regular singular finite points), first order right factors, reduction of order |
| Linear ODEs solved by special functions through Mellin transforms | hints `2nd_hypergeometric`, Bessel, Airy | `solvers.special`: Bessel, Whittaker and hypergeometric equations recognised through the normal-form invariant |
| Linear ODE systems with rational coefficients: Abramov–Bronstein elimination | — | `solvers.linear_systems`: cyclic vector, `rational_system_solutions`, `dsolve_linear_system` |
| Nonlinear ODEs: Riccati, Bernoulli, Abel, Chini, Clairaut, d'Alembert, exact and integrating factors, Lie symmetries | `dsolve` hints (no Abel, Chini, d'Alembert) | Lie symmetries of any order (`solvers.ode`); Abel, Chini and d'Alembert–Lagrange equations (`solvers.first_order`); Abel invariants, equivalence classes and the AIR class (`solvers.abel`); Darboux polynomials, Darboux integrating factors and the Prelle–Singer procedure for `y' = P/Q` (`solvers.darboux`) |
| Second order equations: integrating factors, Bocharov's equivalence techniques | — | `solvers.second_order`: integrating factors `mu(x, y)` and `mu(y')`, Lie's linearisation test with the transformation to `u'' = 0`, rectification of two commuting symmetries |
| Differential-algebraic equations: singular parts isolated by core-nilpotent decomposition | — | `solvers.dae`: regular pencils with constant coefficients, `core_nilpotent_decomposition`, `dsolve_dae`, `dae_index` |
| PDEs: separation of variables and symmetry reduction (Göktaş), first order nonlinear complete integrals (Legendre, Euler transformations), Germundsson's trigonometric power methods | `pde_separate`, first order linear `pdsolve` | symmetry reductions (`solvers.pde`), complete integrals by Charpit's method (`solvers.charpit`) |
| Sums: rational, hypergeometric (Gosper, Zeilberger), q-rational, Adamchik's hypergeometric closed forms, polygamma series by integral representations, Dirichlet series by pattern matching | `summation` (polynomial, rational, Gosper, hypergeometric closed forms, `zeta` and Hurwitz `zeta`) | Abramov's rational decomposition (`concrete.rational`), Karr's algorithm (`concrete.karr`), Zeilberger's algorithm and WZ certificates (`concrete.zeilberger`), q-Gosper and q-Zeilberger (`concrete.qhyper`), Dirichlet series of the arithmetic functions by pattern matching (`concrete.dirichlet`), polygamma series (`concrete.eulersums`) |
| Polygamma series by integral representations | — | `concrete.eulersums`: Euler sums `S(p, q)` in zeta values (Euler, Borwein–Borwein–Girgensohn / Flajolet–Salvy), `polygamma_series`, the integral representation for a symbolic exponent |
| Convergence testing: d'Alembert and Raabe tests | `Sum.is_convergent` (no parameters) | `concrete.convergence`: `sum_convergence` and `product_convergence` with conditions on the parameters (ratio, Raabe, Bertrand, root, power comparison, Leibniz, Dirichlet, integral tests) |
| Products: polynomial, rational, q-rational, hypergeometric, periodic classes | `product` (polynomial, rational, hypergeometric) | convergence of infinite products (`product_convergence`); infinite products of rational terms as quotients of gamma functions of the roots (`concrete.products.infinite_rational_product`) |
| Series by recursive composition of expansions | `series`, `fps`, `ring_series` | — |
| Limits from series and other methods (exp-log, Gruntz) | `limit` (Gruntz), `limit_seq` | — |
| Assumptions in limits and series through `Refine`/`Simplify` | Symbol assumptions only | `assumptions.limit`, `assumptions.limit_seq`, `assumptions.series` with statement assumptions and case distinctions |

## Integration

Mathematica's notes on `Integrate`: "Many other definite integrals are
done using Marichev–Adamchik Mellin transform methods. The results are
often initially expressed in terms of Meijer G functions, which are
converted into hypergeometric functions using Slater's theorem and then
simplified."

| Algorithm (Mathematica) | SymPy | sympy-extras |
| --- | --- | --- |
| Indefinite integrals: Risch, heuristics, tables | `integrate` (Risch for exp-log, `heurisch`, `manualintegrate`, tables of Meijer G-functions) | — |
| Definite integrals with singularities: Marichev–Adamchik Mellin transform methods, Meijer G-functions converted by Slater's theorem | `meijerint_definite` (a table of G-function representations, conditions often unresolved, no splitting at singularities) | `integrals.mellin`, `integrals.slater`, `integrals.marichev`: Mellin transforms as gamma quotients with their strips (the convergence conditions), Parseval's formula, Slater's theorem with the assumptions deciding `\|z\| < 1`; `integrals.definite`: splitting at kinks and singularities, range mappings, changes of variable, the numerically checked last method, the native port of `meijerint` (`integrals.meijerint`) and an antiderivative at the endpoints |
| Contour integration: residues | `integrate` (rational functions over the real line) | `integrals.residues`: rational functions times powers, exponentials and trigonometric functions over `(0, oo)` and the real line, rational functions of `sin` and `cos` over a period |
| Integrals over regions (`Integrate[f, {x, y} ∈ region]`, `Boole`): cylindrical algebraic decomposition | — | `integrals.regions`: `IntegralByRanges`, the region decomposed into stacks of intervals by the CAD, parameters as a case distinction |

## Linear quantifier elimination

Variables which occur linearly in a formula are eliminated by virtual
substitution: `Exists(x, phi)` is the disjunction of `phi` at finitely many
test points (`-oo`, the roots of the atoms, and the roots shifted by an
infinitesimal), each substitution being replaced by the polynomial
condition describing the atom's truth there. No decomposition of the
space is needed, so parameters do not slow it down.

```python
>>> from sympy import Eq, symbols
>>> from sympy_extras.assumptions.resolve_sympy import resolve
>>> from sympy_extras.assumptions.quantifiers_sympy import Exists, ForAll
>>> from sympy_extras.polys.virtual_substitution_sympy import eliminate_linear
>>> a, b, x, y, z = symbols('a b x y z')
>>> eliminate_linear((x > y) & (x < 1), x)
y < 1
>>> resolve(Exists(y, Eq(a*y + b, 0) & (y > 0)))
(Eq(a, 0) & Eq(b, 0)) | ((a > 0) & (b < 0)) | ((b > 0) & (a < 0))
>>> resolve(Exists(x, (x**2 < y) & Exists(z, (z > x) & (z < 1))))
y > 0

```

`resolve` eliminates the linear and quadratic variables first (innermost
outwards) and leaves the others to the cylindrical algebraic
decomposition, which also simplifies the result when at most two free
variables remain.

```python
>>> from sympy.abc import c
>>> resolve(ForAll(x, x**2 + b*x + c > 0))
b**2 < 4*c
>>> from sympy_extras.polys.virtual_substitution_sympy import eliminate_quadratic
>>> eliminate_quadratic((x**2 < a) & (x > 1), x)
a > 1

```

## Reduction over the complex numbers

Over the complex numbers only equations and inequations make sense. A
system `f = 0, g != 0` in unknowns `x` with parameters `p` has solutions
exactly on a constructible set of parameters, found with a comprehensive
Gröbner system: branches covering the parameter space on each of which a
fixed set of polynomials specialises to a Gröbner basis (algorithm of
Kapur, Sun and Wang). Inequations become equations by Rabinowitsch's
trick, a universal quantifier is `not Exists not`, and quantifier-free
formulas are simplified with reduced Gröbner bases and radical
membership.

```python
>>> from sympy import S, Ne
>>> from sympy_extras.polys.comprehensive_sympy import comprehensive_groebner_system
>>> for branch in comprehensive_groebner_system([a*x - b], [x], [a, b]):
...     print(branch)
Branch([], [a], [a*x - b])
Branch([a], [b], [1])
Branch([a, b], [], [])
>>> resolve(Exists(x, Eq(a*x, 1)), domain=S.Complexes)
Ne(a, 0)
>>> resolve(Exists(x, Eq(x**2 + a*x + b, 0) & Eq(2*x + a, 0)), domain=S.Complexes)
Eq(a**2 - 4*b, 0)
>>> resolve(ForAll(x, Exists(y, Eq(y**2, x))), domain=S.Complexes)
True
>>> resolve(Eq(x**2, 0) & Ne(x, 0), domain=S.Complexes)
False

```

## Integers: linear systems, nonnegative solutions, Presburger arithmetic

```python
>>> from sympy import Mod
>>> from sympy_extras.assumptions.solve_sympy import solve
>>> from sympy_extras.solvers.integers_sympy import linear_diophantine_system, minimal_nonnegative_solutions, cooper
>>> linear_diophantine_system([Eq(3*x + 5*y, 7)], [x, y])
([14 - 5*t0, 3*t0 - 7], [t0])
>>> minimal_nonnegative_solutions([[3, -5]], [1])
([[2, 1]], [[5, 3]])
>>> solve(Eq(3*x + 5*y, 22), [x, y], (x >= 0) & (y >= 0), domain=S.Integers)
{(4, 2)}
>>> cooper((3*x > y) & (3*x < y + 3), x)
Eq(Mod(y + 1, 3), 0) | Eq(Mod(y + 2, 3), 0)
>>> resolve(ForAll(x, Exists(y, Eq(3*y, x) | Eq(3*y, x + 1) | Eq(3*y, x + 2))), domain=S.Integers)
True

```

The general solution of a linear system is computed from the column
Hermite normal form (with the unimodular transformation), the minimal
solutions in nonnegative integers by the completion procedure of
Contejean and Devie (a Hilbert basis of the homogeneous system), and
quantifiers over the integers are eliminated by Cooper's algorithm, with
divisibility conditions written `Eq(Mod(e, k), 0)`.

## Transcendental equations

A formula in which the unknown occurs only inside exponentials,
logarithms, trigonometric functions or roots of one argument is turned
into a polynomial formula in a kernel variable (`t = exp(u)` with
`t > 0`; `w = tan(u/2)`; `l = log(u)`; `y = u**(1/q)` with `y >= 0`) by
the functional relations of the functions, solved by the cylindrical
algebraic decomposition, and pulled back through the inverse images of
the kernel (recursively when the argument is not the unknown). With
parameters, the conditions met along the way (`v > 0` when inverting
`exp(u) = v`) are decided from the assumptions or kept in a
`ConditionSet`.

```python
>>> from sympy import exp, sin, cos, log, sqrt, cbrt
>>> solve(exp(2*x) - 3*exp(x) + 2, x, x > 0)
{log(2)}
>>> solve(Eq(sin(x) + cos(x), 1), x, (x > 0) & (x < 3))
{pi/2}
>>> solve(Eq(log(x) + log(x - 1), log(2)), x, domain=S.Reals)
{2}
>>> solve(Eq(exp(x), a), x, a > 0, domain=S.Reals)
{log(a)}
>>> solve(Eq(exp(x), a), x, domain=S.Reals)
ConditionSet(x, a > 0, {log(a)})
>>> solve(Eq(sqrt(x + 1) + cbrt(x + 1), 2), x, domain=S.Reals)
{0}

```

SymPy's `solveset` returns `{-1, 2}` for the third equation over the
reals, although the logarithms are not real at `-1`.

A **periodic inequality** is solved over one period and the solutions are
tiled over the region asked for: explicitly when the region meets a few
periods, and as a condition on `Mod(x, T)` when it meets infinitely many.

```python
>>> from sympy import Rational, Union, Interval, expand_trig
>>> solve(sin(x) > 0, x, (x > 0) & (x < 10))
Union(Interval.open(0, pi), Interval.open(2*pi, 3*pi))
>>> below = solve(cos(x) < Rational(1, 3), x, (x > 0) & (x < 2))
>>> below, expand_trig(cos(below.start))
(Interval.open(2*atan(sqrt(2)/2), 2), 1/3)
>>> solve(sin(x) > 0, x, domain=S.Reals)
ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi)), Reals)

```

SymPy's `solveset(sin(x) > 0, x, S.Reals)` is `Interval.open(0, pi)`: it
answers over one period, so that `-6` and `7`, which do satisfy the
inequality, are outside the set it returns.

## Transcendental root objects

An equation in one real unknown which neither `solveset` nor the kernel
reduction solves gets its real roots *isolated*: the roots of `f'` are
isolated first (recursively, down to a polynomial or to a function
`solveset` handles), `f` is strictly monotone between them, so the sign
of its values or limits at the ends of each piece tells whether a root
lies inside, and the root is bracketed by rational points and refined by
bisection with rigorous interval arithmetic. The result is a
`TranscendentalRoot`, a real number which evaluates to any precision and
prints with its function and isolating interval, the counterpart of
Mathematica's transcendental `Root` objects. Inequalities are solved
through the same roots and the signs between them.

```python
>>> from sympy import cos, exp
>>> from sympy_extras.solvers.isolation_sympy import isolate_real_roots
>>> isolate_real_roots(x - cos(x), x)
[TranscendentalRoot(x - cos(x), x, 5/8, 3/4)]
>>> solve(Eq(x, cos(x)), x, domain=S.Reals)
{TranscendentalRoot(x - cos(x), x, 5/8, 3/4)}
>>> solve(x**2 + cos(x) > 1, x, domain=S.Reals)
Union(Interval.open(-oo, 0), Interval.open(0, oo))
>>> solve(exp(x) - x - 2, x, domain=S.Reals)
{-2 - LambertW(-exp(-2)), -2 - LambertW(-exp(-2), -1)}
>>> _.args[1].evalf(20)
1.1461932206205825852

```

## Convergence of sums and products

`sum_convergence(term, n, assumptions)` is the counterpart of
Mathematica's `SumConvergence`: the condition on the parameters under
which the series converges, from the ratio test (d'Alembert), Raabe's and
Bertrand's tests on its boundary, the root test, the comparison with the
`p`-series, Leibniz's test for alternating series, Dirichlet's test for a
bounded oscillating factor and the integral test, with the boundary points
of a parametric ratio examined one by one.
`product_convergence` reduces an infinite product to the series of
`term - 1` or of `log(term)`. `limit_seq` takes the assumptions on the
parameters like `limit`.

```python
>>> from sympy import factorial, log
>>> from sympy.abc import n, p
>>> from sympy_extras.concrete.convergence_sympy import sum_convergence, product_convergence
>>> from sympy_extras.concrete.dirichlet import dirichlet_series
>>> from sympy_extras.assumptions.limits_sympy import limit_seq
>>> sum_convergence(x**n/n, n)
(x >= -1) & (x < 1)
>>> sum_convergence(1/n**p, n)
p > 1
>>> sum_convergence((-1)**n*n**p, n)
p < 0
>>> from sympy import sin
>>> sum_convergence(sin(n)/n, n)                # Dirichlet's test
True
>>> product_convergence(1 + x/n**2, n)
True
>>> limit_seq(a**n, n, assumptions=a > 0)
Piecewise((oo, a > 1), (1, Eq(a, 1)), (0, a < 1))
>>> from sympy_extras.core import Symbol as CoreSymbol
>>> from sympy_extras.functions import mobius
>>> n_, p_ = CoreSymbol('n'), CoreSymbol('p')
>>> dirichlet_series(mobius(n_)/n_**p_, n_)
(1/zeta(p), re(p) > 1)

```

## Verification

- `sympy_extras/polys/tests/test_virtual_substitution.py` checks every
  elimination against the CAD (`tautology(Equivalent(...))`), through
  the SymPy face; `test_virtual_substitution_native.py` checks the native
  functions on the objects of the core.
- `sympy_extras/polys/tests/test_comprehensive.py` checks the parameter
  conditions of `exists_complex` at random rational parameter values
  against Gröbner bases of the specialised systems.
- `sympy_extras/solvers/tests/test_integers.py` checks Cooper's algorithm
  against brute force on boxes of integers, and the Hilbert bases against
  enumeration.
- `sympy_extras/solvers/tests/test_transcendental.py` (on the face) and
  `test_transcendental_native.py` (on the core) check the solutions by
  membership tests and substitution.

## Thue equations

```python
>>> from sympy_extras.solvers.thue_equation_sympy import thue
>>> thue(x**3 - 2*y**3, 1, x, y)
[(-1, -1), (1, 0)]
>>> thue(x**3 + x**2*y - 2*x*y**2 - y**3, 1, x, y)
[(-9, 5), (-1, -1), (-1, 1), (-1, 2), (0, -1), (1, 0), (2, -1), (4, -9), (5, 4)]

```

The units of the order `Z[alpha]` are found by enumeration and saturated
with Friedman's lower bound on regulators, the elements of the right
norm are enumerated modulo the units, the linear form in logarithms of
Siegel's identity is bounded from below by the theorem of Baker and
Wüstholz, and de Weger's lattice reduction (with an exact LLL) brings the
bound on the exponents down to a few dozens before the enumeration.

## Polygamma series

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import harmonic, polygamma
>>> n = Symbol('n')
>>> from sympy_extras.concrete.eulersums import polygamma_series
>>> polygamma_series(harmonic(n)/n**2, n)
2*zeta(3)
>>> polygamma_series(polygamma(1, n)/n**2, n)
7*pi**4/360

```
