# Benchmarks

Drivers which run the algorithms of sympy-extras on external collections
with known answers. They are not part of the test suite: they take minutes
to hours and some download their data on first use into `benchmarks/.cache/`
(ignored by git; nothing of the downloaded files is stored in the
repository).

| Driver | Data | Checks |
|---|---|---|
| `pde_symmetries.py` | 12 classical PDEs with the dimension of their point symmetry algebra from Olver, Bluman-Kumei and Ibragimov's handbook | dimension of the algebra found with the stated ansatz; every symmetry verified by substitution |
| `kamke_odes.py` | the Kamke collection of first and second order ODEs (about 700 equations) as transcribed in the test suite of Maxima's `contrib_ode` (downloaded from SourceForge) | `dsolve` and, when it fails, `dsolve_lie`; every solution verified with `checkodesol` under a time limit |
| `solve_random.py` | random polynomial equations with sign assumptions; with `--transcendental N`, random equations in `exp`, `log`, `sin`, `cos`, `sqrt` on random intervals | `solve` against `Poly.real_roots`, or against sign changes on a fine grid refined with `nsolve`, and high-precision evaluation |
| `verify_random.py` | a random sample of the Kamke collection | `solve_ode` (`dsolve`, then the symmetry method); every solution verified with `checkodesol` and numerically (implicit solutions by implicit differentiation and `nsolve`); a solution failing the numerical check is reported as WRONG |
| `logic_random.py` | random Boolean combinations of polynomial relations in one or two real variables with random assumptions | `simplify`, `refine`, `ask`, `satisfiable` against evaluation at random points satisfying the assumptions; for one variable the CAD decides the equivalence of the simplified formula |
| `fuzz.py` | random inputs for one part of the package at a time (`convergence`, `parametric-convergence`, `sums`, `isolation`, `solve`, `ask`, `limits`, `thue`, `ode`, `darboux`, `refine`) | every answer against an oracle which shares no code with it: partial sums with mpmath, brute force enumeration, sign changes on a grid, sampling of the solution set, `checkodesol`, SymPy on a parameter-free instance of a parametric answer, or the known first integral a field was built from |
| `definite_integrals` (in [sympy-extras-benchmarks](https://github.com/Upabjojr/sympy-extras-benchmarks)) | the definite integrals of Maxima's test suite (`rtestint`, `rtest_integrate`, Wester, the Laplace transforms of `rtest_laplace` and `specint`), of REDUCE's DEFINT tests, of FriCAS's `mapleok` collection and of holpy's worked problems: 1141 integrals with the facts of each source | `definite_integral` with `--extras` (SymPy's `integrate` without it) against numerical quadrature at random values of the parameters, and Mathematica's `NIntegrate` (`--wolfram`) where the quadrature is not trusted |
| `parameter_cases.py` | a seeded family of 102 rational, logarithmic and radical kernels with one real parameter (`1/(t**2 - a)`, `log(t**2 - a)`, `1/sqrt(t**3 - a)`, ...) over `(0, 1)`, `(0, 2)`, `(1, oo)`, `(0, oo)`; the first thirteen are the integrals of sympy-extras#53 | `definite_integral` with a real parameter, its result evaluated at twenty values of the parameter on both sides of every boundary of the cases, against mpmath's quadrature cut at the singularities; the divergence at each value is decided by mpmath alone (growth like a pole at a real zero in the closed range, decay no faster than `1/t` at infinity); a finite value where the integral diverges, or one which differs from the quadrature, is reported as WRONG |
| `qf_nra.py` | SMT-LIB `QF_NRA`, Meti-Tarski family (7713 problems with `:status`, cloned sparsely from the `dreal/benchmarks` mirror on GitHub) | `satisfiable` against the status (models re-evaluated); `simplify` and `refine` over the reals against the status and random points |

## Results (SymPy 1.14, one core, 15 s per step)

`pde_symmetries.py`: 12 of 12 equations give the expected dimension and
all symmetries verify (about 10 s in total).

`kamke_odes.py --collections kamke1 --limit 60 --timeout 15` (the first
60 first order equations, mostly linear, Riccati and Abel equations):

| | verified | unverified | failed | timeout |
|---|---|---|---|---|
| `dsolve` | 23 | 9 | 15 | 13 |
| `dsolve` then `dsolve_lie` | 24 | 9 | 15 | 12 |

`dsolve_lie` alone on the 37 equations `dsolve` did not verify: 1
verified, 4 unverified (a solution which `checkodesol` could not confirm
within the limit), 30 failed, 2 timeouts.

`linear_odes.py --limit 60 --timeout 10` (the first 60 homogeneous linear
equations of the collections, 3 of first order and 57 of second order,
almost all with symbolic parameters), after adding Bessel/Whittaker/
hypergeometric recognition, exponential parts from the Newton polygon and
the numerical check of hypergeometric solutions:

| verified | verified numerically | partial | failed |
|---|---|---|---|
| 37 | 18 | 5 | 0 |

"Verified numerically" are solutions with `hyper` which `checkodesol`
cannot simplify (it even returns `False` for them: issue #25), checked at
three points with 20 digits; "partial" are the five equations where only
one solution of the basis was found (the second one needs a `log` term
or a `2F1` second solution at an integer exponent difference). Before the
special functions were added the same run gave 28 verified, 2 partial and
30 failed.

`kamke_odes.py --collections kamke1 --limit 60 --timeout 15` with the
Riccati/Abel/Chini/Lagrange solvers tried after `dsolve` ("extras"):
`dsolve` 23 verified; extras add 8 (7 Riccati equations linearised and
solved in Bessel or hypergeometric functions, one verified numerically,
and a Chini equation), `dsolve_lie` 1; combined 32 verified, 7
unverified, 12 failed, 9 timeouts (24 verified before the extras). What
remains are Abel equations without a constant invariant and equations
with arbitrary functions `f(x)`, `g(x)`.

The Prelle–Singer procedure (`prelle_singer`, tried by
`dsolve_first_order` after the Riccati, Abel and Chini classes) alone on
all 406 first order equations of `kamke1`, 15 s per step, 60 s per
equation, on a loaded machine: 158 equations are of the form `y' = P(x,
y)/Q(x, y)` with polynomial `P`, `Q` (the others have arbitrary
functions, radicals or exponentials); 115 of them get an implicit
solution `I(x, y) = C1`, every one confirmed by `checkodesol` (with
`solve_for_func=False`; none wrong), in 0.11 s median; the remaining 43
get nothing within the degree bound 4 and the time limit (Abel and
Riccati equations without Liouvillian first integrals, mostly).

`fuzz.py darboux --count 100` (2026-10-06): fields `y' = P/Q` built from
a random first integral of Darboux type (logarithms of random
polynomials of degree one or two, a quotient of two, or logarithms with
a rational exponential part), degrees up to five: 99 of 100 get a
first integral within the driver's 25 s, each annihilated by the field
and a function of the known one; the hundredth, a dicritical field of
degree five, gets its first integral in about 30 s (the Gröbner basis
of one leaf of the elimination, 11 equations of degree five in five
unknowns). The first run of the driver found two fields of degree five
without an answer: the elimination with the ten lower coefficients of
the cofactor as parameters did not finish, which is why the parameters
are now the smaller block of unknowns.

`kamke_odes.py --collections kamke2 --limit 40 --timeout 15` (the first 40
second order equations, almost all linear with special function
solutions):

| | verified | unverified | failed | timeout |
|---|---|---|---|---|
| `dsolve` | 11 | 16 | 12 | 1 |
| `dsolve` then `dsolve_lie` | 11 | 16 | 12 | 1 |

The polynomial ansatz finds no useful symmetry of a linear equation whose
symmetries involve its own solutions, which is what these are; the
symmetry method pays off on nonlinear equations (see the unit tests and
`docs/solvers.md`). "Unverified" means a solution was produced but
`checkodesol` did not confirm it within the time limit; it is not counted
as solved.

`solve_random.py --cases 150`: 150 of 150 agree with the oracle.

`verify_random.py --sample 24 --seed 7 --timeout 15`: 16 verified, 5
unverified, 3 failed, **0 wrong** solutions.

`solve_random.py --cases 100 --transcendental 40 --seed 11` and
`--cases 60 --transcendental 30 --seed 4`: 230 of 230 agree with the
oracles. (The first runs found mismatches: two bugs of the oracle, at an
open endpoint and at a root of even multiplicity, and an extraneous root
returned by SymPy's `solveset` for the radical equation
`2*x**2 + 3*sqrt(x + 6) - 1 = 0`, which `solve` now drops by checking every
candidate against the equation; complex candidates are dropped when real
solutions are wanted.)

`logic_random.py --cases 80 --seed 3` (one variable) and
`--cases 40 --seed 5 --variables 2`: 0 problems, 7 cases skipped (no
point satisfying the random assumption was found).
`logic_random.py --transcendental 40 --seed 9` (random expressions in
`exp`, `log`, `sin`, `cos`, `sqrt`, `atan` of one variable on random
intervals, `ask(f > 0)` and `refine(Abs(f))` against dense sampling):
0 wrong, 15 undecided (a sign change inside the interval, where `None` is
the right answer, or the zeros out of reach of `solveset`).
`logic_random.py --bivariate 30 --seed 21 --timeout 60` (random
expressions of two variables on random boxes, decided by interval branch
and bound, monotonicity at the corners, the range of an inner argument
and the polynomial bounds handed to the CAD): 0 wrong, 15 undecided.

`qf_nra.py --sample 20 --seed 2 --timeout 20 --max-variables 3`: no
wrong answer; `satisfiable` decided 8 of 20 (12 undecided within the
limit), `simplify` and `refine` finished 7 of 20 (13 timeouts). The
Meti-Tarski problems have 3 variables and coefficients with 7-8 digits,
which is where this CAD is slow (#10).

`fuzz.py` (2025-09, SymPy 1.14), several hundred cases per section over
the seeds 3, 5, 6, 11, 12, 21, 22, 31, 41, 51 and 61, found the bugs below, each
fixed with the regression test named next to it (the last two while
following up a case the driver reported):

| Section | Case | Bug | Test |
|---|---|---|---|
| `solve` | `solve(sin(x) > 0, x, domain=S.Reals)` gave `Interval.open(0, pi)` | SymPy's `solveset` answers a periodic inequality over one period only, and the answer was passed on; the solutions over one period are now tiled over the region | `test_solve_periodic_inequality` |
| `limits` | `limit(a**x, x, oo)` gave `0` for every `a < 1` | the sign of `log(a)` decides the limit only for `a > 0`; the case split now covers `a <= 0`, where the limit is `zoo` for `a < -1` and `nan` for `a = -1` | `test_limit_of_a_power_with_a_negative_base` |
| `convergence` | `sum_convergence(sin(n)/n, n)` gave `False` | the answer came from SymPy's `Sum(sin(n)/n, (n, 1, oo)).is_convergent()`, which is wrong; Dirichlet's test now decides it | `test_dirichlet_test` |
| `isolation`, `thue` | (earlier runs) the global precision of mpmath left raised by the Thue solver, and an enumeration without a budget | `at_precision`, `_ENUMERATION_BUDGET` | `test_precision_is_restored`, `test_short_vectors` |
| (follow-up) | `limit(sin(x)*x**a, x, oo)` raised `PolynomialError` | the sign of the bounds of an oscillating factor is not a case to split on | `test_limit_of_an_oscillating_expression` |
| (follow-up) | `to_polynomial(AccumBounds(-1, 1) > 0, {x})` was a polynomial relation | `Poly` turns an expression without free symbols which is not a number into a generator of its own | `test_only_rational_constants_are_polynomial` |

Four failures reported by the driver were bugs of the driver itself, not
of the package: a grid point landing exactly on a root counted as two sign
changes, `4**(-n)` evaluated in machine floats underflowing to zero (which
made the divergent `sum binomial(2*n, n)/4**n` look convergent), a Thue
solution outside the brute force box counted as spurious, and the
residual of a truncated power series solution of an ODE.

## Definite integrals (SymPy 1.14, 30 s per integral, 4 workers)

`python -m sympy_extras_benchmarks definite_integrals --extras --timeout 30
--wolfram ...` in sympy-extras-benchmarks, on the 1141 definite integrals of
the four datasets, sympy-extras at commit 43f2064 (the Mellin method,
residues, the mean value of periodic integrands, creative telescoping,
differentiation under the integral sign, the antiderivative with one-sided
limits through the Risch port, the region shortcuts) against SymPy 1.14's
`integrate` alone:

| | correct (quadrature) | correct (Mathematica) | wrong (Mathematica) | unevaluated | no answer in 30 s | crash |
|---|---|---|---|---|---|---|
| SymPy 1.14 `integrate` | 533 | 149 | 34 | 221 | 74 | 1 |
| `definite_integral` | 565 | 176 | 1 | 358 | 21 | 0 |

"Correct (Mathematica)" are the results the quadrature could not confirm
(oscillation, singularities) and Mathematica's `NIntegrate` did; "wrong"
are contradicted by it. SymPy's wrong answers are the branch cuts of its
antiderivatives on the complex-valued FriCAS integrands (`acoth(z)` on
`(0, 1)`, `log(z**I)`); `definite_integral` keeps an answer of `integrate`
only when the quadrature confirms it, which moves such cases to
"unevaluated". The one remaining wrong answer, `(z**(I/2))**I` over
`(0, 1)`, comes from SymPy combining the exponents of a positive base
(issue #25) and is refused by the commit after the run. By dataset
(`definite_integral` / `integrate`): Maxima 401 / 362 correct, REDUCE
67 / 72, FriCAS 55 / 43, holpy 218 / 205.

## Cases of a real parameter (`parameter_cases.py`)

`python benchmarks/parameter_cases.py` (six workers with `--chunk K 6`,
`SYMPY_EXTRAS_TIME_SCALE=2` on a loaded machine): 102 integrals at 20
values of the parameter each, before and after the cases of a real
parameter were completed on its line (sympy-extras#53,
`sympy_extras.integrals.parameterline`):

| | integrals complete and right at every value | values right | no finite value where divergent | missing (convergent, unevaluated) | wrong | quadrature not trusted | time (sum, median) |
|---|---|---|---|---|---|---|---|
| before (b0f9fad) | 47 | 583 | 838 | 614 | 0 | 5 | 2864 s, 20.1 s |
| after | 83 | 934 | 838 | 263 | 0 | 5 | 2349 s, 7.6 s |

The thirteen integrals of the issue are complete (`1/(t**2 - a)` over
`(0, 1)`: 8 values right and 7 missing before, 15 right after, in 1.3 s
for 16 s). What is missing after: `log(P)/(t + 1)**2` for most
polynomials `P`, the elliptic `1/sqrt(t**3 - a)` and `1/sqrt(t**4 - a)`
over `(1, oo)`, `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)`,
`1/((t**3 - a)*(t + 1))` and `1/((t**4 - a)*(t + 1))`,
`1/(t**2 - a*t + 1)**2` over `(1, oo)`, `sqrt(P)/(t + 2)**3` in the
cells where the radicand changes sign inside the range, and the value 0
of `log(a*t**2 + 1)` over `(1, oo)` at `a = 0`.
