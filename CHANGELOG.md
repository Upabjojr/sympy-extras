# Changelog

All notable changes to this project are documented in this file.

The project is at version 0.x: there is **no guarantee of backwards
compatibility** between releases yet, and any release may rename, move or
remove public functions. Breaking changes are listed here when they happen.

## Unreleased

### Integration round 31, task S1 (antiderivatives with error functions)

- New module `sympy_extras.integrals.risch.error_functions`: `erf_integral`
  (an `ErfIntegral` with the antiderivative, the verdict and its reason),
  `erf_antiderivative` and `is_erf_elementary` decide whether an integrand
  of the Risch algorithm has an antiderivative in terms of elementary
  functions and error functions (Cherry's algorithm, through the extension
  of Liouville's theorem of Singer, Saunders and Caviness and the
  parametric elementary integration of `risch/parametric.py`). Answers:
  `exp(-x**2 + x)`, `x**2*exp(-x**2)`, `exp(-x**2)/x**2`, `exp(-1/x**2)/x**2`
  (`erf`), `exp(x**2)` (`erfi`), `sin(x**2)`, `cos(x**2 + x)` (Fresnel `S`
  and `C`, real), error functions in the integrand (`exp(-x**2)*erf(x)`,
  `erf(x)**2`, `x*erf(x)`, `erfc(x)`), logarithms in the exponent
  (`exp(-log(x)**2)`, the lognormal distribution and its moments),
  rational powers of a linear function (`exp(-x)/sqrt(x)`,
  `cos(x)/sqrt(x)`). Proofs that there is none: `exp(-x**2)/x`,
  `exp(-x**2)*log(x)`, `exp(-x**2)/(exp(x) + 1)`, `erf(x)/x`, `erf(x)**3`,
  `exp(-2*x**2)*erf(x)`, `exp(-x**3)`, `exp(-x)/x**(1/3)`. Before, the Risch
  algorithm said "not elementary" only, and raised `NotImplementedError` on
  integrands with an error function. `indefinite_integral` does not call
  it yet. Undecided (`None`): logarithms in the exponent without an answer
  in the window of shifts (Knowles' theorems), two error functions in the
  integrand, normal denominators in the exponentials next to one,
  irrational values in the square completions, other radicals.
### Integration round 31, task S2 (logarithmic integrals)

- New module `integrals/risch/logarithmic_integrals.py`: `li_integrate(f,
  x)` decides whether `f`, in a tower of exponentials and logarithms over
  `C(x)` (trigonometric and hyperbolic functions through exponentials), has
  an antiderivative in elementary functions and logarithmic integrals, and
  `li_antiderivative(f, x)` returns it (`None` otherwise). Cherry's
  procedure on the theorem of Singer, Saunders and Caviness: the candidate
  arguments `z` of `Ei(z)` are found level by level (from the residues over
  a logarithm, from the zeros of `u + b` at the poles of the coefficients
  and at infinity over an exponential) and their coefficients by the
  parametric elementary integration of `parametric.py`. `exp(x)/x**2`,
  `1/log(x)**2`, `exp(x)*log(x)`, `exp(2*x)/(x + 1)`, `exp(1/x)`,
  `(x + 1)*exp(x)/(x + log(x))`, `log(log(x))`, `exp(x)/(x**3 + x + 1)`
  (a `RootSum`) integrate; `sin(x)/x`, `cos(x)**3/x`, `sin(x)/x**2`,
  `sinh(x)/x` give `Si`, `Ci`, `Shi`; `exp(x)/(x**2 + 1)` gives `Ei` of
  complex arguments (documented decision). Proved to have no such
  antiderivative: `exp(x)/log(x)`, `log(x)/(x + 1)`, `exp(x**2)`,
  `1/log(log(x))`, `tan(x)/x`. Over an exponential of a non-rational
  argument (`exp(exp(x))`, `x**x`) the candidates are not proved to be all
  and a failure is `'undecided'`; integrands with parameters are not
  decided. Every answer is checked by differentiation. Not yet called by
  `indefinite_integral`.

### Integration round 30, task C1 (constants in the Risch algorithm)

- `risch_integrate` builds powers with a constant irrational exponent as
  exponentials of the tower: `x**log(2)`, `x**pi`, `x**sqrt(2)*log(x)`,
  `(x**2 + 1)**pi*x`, `x**(log(4)/log(2))` (which is `x**2`) integrate,
  and `x**pi*exp(x)` is proved nonelementary (they raised
  `NotImplementedError`, "Couldn't find an elementary transcendental
  extension"). `b**c` is `exp(c*log(b))` on the principal branch; where
  `log(b)` is a sum of logarithms of the tower only up to a locally
  constant term (`(x**2)**pi`, `x**pi*(2*x)**pi`), the ratio is a constant
  of the computation, restored in the answer.
- New option `settings.assume_schanuel` (default `False`, also
  `configure(assume_schanuel=True)`): Schanuel's conjecture decides the
  linear independence of constants which no theorem covers (`pi` with `E`,
  `log(2)**2` with `log(3)`, `pi**x + E**x`), and Euler's and Catalan's
  constants are taken for independent transcendental numbers. Under it
  `exp(pi*x) + exp(E*x)`, `x**EulerGamma*log(x)` integrate, and a
  "nonelementary" verdict (`x**EulerGamma*exp(x)`) holds only if the
  conjecture does; `constants.schanuel_uses` counts its decisions and
  `constants.check_under_schanuel` checks the antiderivatives found with
  it by differentiation. `log(pi)` is a logarithmic atom of the normal
  form.
- Fixed: hidden relations between the constants of an integrand gave
  `nan` or `ValueError`: `exp(x)/((exp(x) - exp(1/2))*(exp(2*x) - E))`,
  `1/(x*(log(x) - log(4))*(log(x) - 2*log(2)))`,
  `log(4)/(x*(log(x) - log(4))*(log(x) - 2*log(2)))`,
  `1/(x*(log(4*x) - 2*log(2))*log(x))`,
  `exp(x)/((exp(x + 1/2) - E)*(exp(x) - exp(1/2)))`. The constants are
  normalized in the integrand, the arguments and the derivations of the
  tower (`constants.constant_relations`, `ExponentialAtom`), and in the
  in-field algorithms (`logderivative.normal_tower`; `irreducible_factors`
  keeps the normal form): `log_derivative_space` finds the solution of
  problems which mix `t - exp(1/2)` and `t**2 - E` (it answered `None`).
  `normalize_constants` writes the golden ratio as `(1 + sqrt(5))/2`.
### Integration round 30, task K1

- The Risch algorithm over towers given by hand decides more Riccati and
  other nonlinear monomials (`risch_integrate(..., extension=...)`,
  `risch_integrate_separate`). Over `QQ(x)` the special polynomials of a
  Riccati monomial come from Kovacic's cases 1 and 2, computed completely
  (new module `integrals/risch/riccati.py`): `Dt = t**2 - x**2` has none,
  so the integral of `t` is proved nonelementary; `Dt = t**2 + 2/x**2` has
  two conjugate over `QQ(sqrt(-7))`, and `t` integrates to `(1/2 +
  sqrt(7)*I/2)*log(x) + log((2*x*t + 1 + sqrt(7)*I)/(2*x))`; `Dt = t**2 -
  1/(4*x) + 3/(16*x**2)` has the special polynomial `q = t**2 + t/(2*x) +
  (1 - 4*x)/(16*x**2)`, irreducible over `Qbar(x)`, used in the
  integration (`t` integrates to `log(x)/4 + log(q)/2`, rational functions
  with `q` in the denominator are integrated) and in the Risch differential
  equations of the monomials above. All raised `NotImplementedError`.
- For `deg(Dt) >= 3` (new module `integrals/risch/algebraic_solutions.py`):
  the residue theorem on the curve of an algebraic solution of `theta' =
  Dt(theta)`, with the formal solutions at infinity, proves that there is
  none for `Dt = t**3 + x`, `t**4 + x`, `t**3 + t - x`; the integrals of
  `t`, `t**2`, `1/t` over `Dt = t**3 + x` are proved nonelementary and those
  of `t**3`, `3*t**2*(t**3 + x)/(t**3 + 1)` computed (they raised
  `NotImplementedError`).
- Over fields other than `C(x)`, the free constants of the logarithms of
  special polynomials (and of the polynomials `z` with `Dz` in `k` of a
  linear monomial) are chosen by the parametric elementary integration over
  `k`: with `u = exp(x**2)` and `Dt = u*(1 - t**2)`, `u*t + 2*u` integrates
  to `-3*log(t - 1)/2 + log(t + 1)/2`; with `Dt = -2*x*t + 1`, `-2*x*t +
  1 + u` to `t*u + t` (they raised `NotImplementedError`).
- Fixed: over a linear monomial without a special polynomial the
  polynomial part of an integral was assumed of degree at most that of the
  integrand: with `Dt = t/x + 1` (`t = x*log(x)`) the integral of
  `2*t/x**2`, `t**2/x**2`, was claimed nonelementary. Fixed: the part left
  in `k` by `integrate_other_monomial` was back-substituted, a
  `ValueError` at the next level down when it was not 0.
### Integration round 30, task X1

- Radicals over a tower (`integrals/risch/radical_tower.py`) decide more
  integrands that raised `NotImplementedError`:
  - logarithms for cube, fourth and sixth roots, as sums over the
    conjugates: the derivative of `log((x*log(x) + 3*x)**(1/3) - x)` is
    integrated back;
  - the units of constant residues searched among Hensel lifts and the
    truncations of the expansions at infinity and at `t = 0` (not only
    the reduced value), for any index;
  - every place which splits completely (`t = +-I` of a tangent included),
    with units compared by the eigencomponents of their divisors:
    `sqrt(tan(x))`, `x/sqrt(x**2*tan(x)**2 + x**2 + 1) + log(...)` and
    `sqrt(x**2 + tan(x)**2 + 1)`-type logarithms; square roots of Gaussian
    rationals (`sqrt(I)`) as constants;
  - when the units found on these places do not span the eigenspace (a
    curve of genus one over `QQ(x)`, `2**(1/3)` at `t = 0`), they are
    still tried: an answer is returned (checked exactly), no answer stays
    a refusal;
  - reducible radicands `c*Q**g`: `sqrt(log(x)**2)` gives
    `(x*log(x) - x)*sqrt(log(x)**2)/log(x)`, written with the locally
    constant `s = sqrt(log(x)**2)/log(x)`; with a content which is no
    power, `sqrt(x*log(x)**2)` is `s*log(x)*sqrt(x)`; a nonelementary part
    is a verdict on one branch at least (`docs/conventions.md`).
- Constant radicals of odd index next to the radical of the integrand
  (`integrals/risch/algebraic.py`): the integrand is split over `1,
  c**(1/n), ...`; `2**(1/3)*x*exp(x)` gives `2**(1/3)*(x - 1)*exp(x)`,
  `2**(1/3)*(x*tan(x))**(2/3)` is proved nonelementary (both raised
  `NotImplementedError`).
- Behaviour change: an elementary answer of `risch_integrate` for a radical
  with parameters gets a `Piecewise` case at an isolated value where the
  radicand degenerates and the generic answer is undefined:
  `risch_integrate(sqrt(a*exp(x) + b), x)` and `risch_integrate(sqrt(a*x +
  b), x)` now begin with `(sqrt(b)*x, Eq(a, 0))`; new
  `algebraic.parameter_cases`.
- Still refused: the place at infinity of a curve of positive genus
  which splits without a unit `w - p` (a divisor of infinite order),
  roots of leading coefficients outside the field of the tower (a cube
  root of 2 at `t = 0`), constant radicals of even index, of several bases
  or in a denominator, reducible radicands whose content is no power and
  which keep a radical in `t` (`(x*log(x)**2)**(1/4)`: two radicals).
### Integration round 30, task E1

Exponentials and tangents over an algebraic base
(`integrals/risch/algebraic_exponential.py`); each of these raised
`NotImplementedError` before:

- `exp(q*atanh(u))` and `exp(q*acoth(u))` for every rational `q`: with
  `u` rational the integrand is rational in a root `w` of `y**n = R`, `R =
  exp(2*atanh(u))`, integrated with the principal root and written back
  with `w` when `y**n - R` is irreducible (`exp(atanh(x)/2)` gives `(x -
  1)*exp(atanh(x)/2)` plus logarithms and arc tangents of
  `exp(atanh(x)/2)`), otherwise through principal powers of `1 + u` and
  `1 - u`. `tan(k*atan(u)/2)`, `k` odd, and `exp(I*k*atan(u))` are
  rewritten through `u/(1 + sqrt(1 + u**2))` and `(1 + I*u)/sqrt(1 +
  u**2)` (`tan(atan(x)/2)` gives `sqrt(x**2 + 1) - log(sqrt(x**2 + 1) +
  1)`).
- Rational functions of `tan(V)`, `V` algebraic, with any denominator, and
  `cot(V)`: Hermite reduction over the hypertangent monomial and the
  residue criterion (Rothstein–Trager, Bronstein Theorem 5.6.1) with the
  resultant over the function field of the radicals;
  `x**2*cot(sqrt(x**3 + 1))/sqrt(x**3 + 1)` gives `2*log(tan(...))/3 -
  log(tan(...)**2 + 1)/3`, `cot(sqrt(x**3 + 1))` and `1/(tan(sqrt(x**3 +
  1)) + 1)` are proved nonelementary. Residues which are constant but not
  rational are still refused.
- A tangent together with real exponentials: the Risch differential
  equation over `E[tan(V)]` (Bronstein section 6.5);
  `exp(x)*tan(sqrt(x**3 + 1))` is proved nonelementary.
- Exponentials with coefficients polynomial in independent logarithms of
  rational functions: `log(x)*exp(sqrt(x**3 + 1))` and
  `exp(x)*log(x)/sqrt(x**3 + 1)` are proved nonelementary, the derivative
  of `log(x)*sin(sqrt(x**3 + 1))` integrates back.
- Symbolic parameters in real exponentials over a curve, generic values
  (the field of constants `Q(a, ...)`): `x**2*exp(a*sqrt(x**3 +
  1))/sqrt(x**3 + 1)` gives `2*exp(a*sqrt(x**3 + 1))/(3*a)`,
  `exp(a*sqrt(x**3 + 1))` is proved nonelementary for generic `a`.
- `solve_rde_on_curve` takes any field of constants (it was over number
  fields only).
### Integration round 30, task B1

- Fixed: `risch_integrate_separate(sqrt(x**2 - 1)*acosh(x) +
  acosh(x)/(x**2 - 1)**2, x)` left the remainder
  `Integral(acosh(x)/((x - 1)*(x + 1)), x)`: the rewrite of the square
  roots which depend on others (`sqrt(x**2 - 1)` next to the `sqrt(x -
  1)*sqrt(x + 1)` of the derivative of `acosh(x)`) also rewrote the integer
  powers of the radicand, as if `(x**2 - 1)**(-2)` were `(x**2 -
  1)**(-2/2)`, so the two parts did not add up to the integrand. Only the
  half-odd powers are rewritten now: the remainder is
  `Integral(acosh(x)/(x**2 - 1)**2, x)`.
- The primitive monomials over an algebraic base
  (`integrals/risch/algebraic_primitive.py`) work on fields of radicals of
  any degree up to 256 (they refused those above degree 4,
  `MAX_DEGREE`): the Hermite reduction runs on the isotypic components
  `c_K*y**K` of the integrand, each on the cyclic curve of its monomial,
  and the linear algebra uses the monomial basis of the radicals instead
  of a primitive element. `sqrt(x)*acosh(x**2)` (degree 8) takes 0.2 s
  instead of 20 s, `x**(1/3)*acosh(x)` (degree 12) 0.5 s instead of more
  than 4 minutes, `sqrt(x)*sqrt(x + 1)*acosh(x**2)` (degree 16) 0.4 s
  instead of 22 s.
- Dependent radicals of any index and irrational constants: a radical
  which is a product of the others up to a rational function and a
  constant is written through the locally constant quotient
  (`cbrt(2*x**2 - 2)` next to `cbrt(x**2 - 1)` gives `2**(1/3)` times
  the latter; they were refused), a radical which is so only in part is
  split (`cbrt(1 - x**2)` next to `sqrt(1 - x**2)` and the `sqrt(x -
  1)*sqrt(x + 1)` of `acosh(x)`), and the constants `sqrt(2)`,
  `2**(1/3)`, `I` of an integrand split it into parts over the rationals
  (they were taken out only as a common factor). A remainder in several
  parts is proved nonelementary when the monomials in the constants are
  linearly independent over the rationals for all their values
  (`sqrt(2)*log(x)/sqrt(x**3 + 1) + x*log(x)/sqrt(x**3 + 1)`), or, for
  quotients which are rational multiples of roots of unity (`+-1`, the
  cube roots of unity of `cbrt((x - 1)**3)/(x - 1)`), for each of their
  values in turn (`(sqrt(x**2 - 1) + 2*sqrt(x - 1)*sqrt(x +
  1))*acosh(x)/x`); `(sqrt(x**2 - 1) + sqrt(x - 1)*sqrt(x +
  1))*acosh(x)/x`, zero for `x < -1`, is still refused.
- The last step over an algebraic base, the integral of an algebraic
  function, is split over independent irrational constants and by
  isotypic components too, each component on its cyclic curve:
  `x*atan(sqrt(x)) + sqrt(2*x + 2)*atan(x)` takes 0.2 s (more than two
  minutes before), `x*(1 - x**2)**(1/3)*asinh(x) + sqrt(2*x + 2)*asin(x)`
  1 s (more than two minutes), with simpler remainders.
- Fixed (refusals only): `_rewrite_radical` turned the `x**2` of
  `sqrt(x**2 - 1)` into `y**4` when `y == sqrt(x)`, so the coordinates of
  the integrand missed the radical `sqrt(x**2 - 1)`; the derivatives of
  the functions with dependent radicals (`asin(x)*acosh(x**2)`) are
  refused at once instead of after a minute.
### Integration round 30, task SF (factorisation speed for large norms)

- `dup_zz_van_hoeij` and the recombination of `dup_zz_factor` from ten
  modular factors on: van Hoeij's knapsack on the coefficients of the
  logarithmic derivatives `(f quo g_i) g_i'` of the lifted factors, with
  the bounds of Hart, van Hoeij and Novocin (which do not grow with the
  leading coefficient, unlike the scaled power sums of the roots used
  before), each coefficient fed a few bits at a time (gradual feeding) and
  the partition read from equal columns. The norm of degree 144 of the
  residues of `x/((x**3 + 2)*sqrt(x**2 + 3))` (a leading coefficient of
  516 bits, 24 factors modulo 13) factors in 0.7 s of processor time
  instead of more than six minutes; Swinnerton-Dyer polynomials of degree
  128 and 256 in 1 s and 11 s (2.3 s and 37 s before); a product of
  Swinnerton-Dyer polynomials of `a x + b` with leading coefficient of
  1589 bits in 0.5 s (more than two minutes before). The factorisations
  are unchanged (the same irreducible factors, in the same order).
- The Hensel steps reduce their divisions modulo the current power, the
  prime is chosen by counting the modular factors with the distinct-degree
  factorisation, the norms of `dup_ext_sqf_norm` are tested square-free
  through the integers, and the integral LLL of `polys.lattice` makes its
  size reductions and exchanges without element-by-element loops: same
  results, faster.
- `curve_antiderivative(x/((x**3 + 2)*sqrt(x**2 + 3)), x)` now ends in
  about 5 s (`None`: the field of the residues, of degree above 12, is too
  large for `curves._residue_field`) instead of more than six minutes.
### Integration round 30, task TG

- Fixed (wrong result): the Puiseux expansions of a deeper level of the
  Newton polygon dropped the scale of the parameter of that level
  (`polys/puiseux.py`), so two places of a curve could come out equal.
  `integrate_on_curve(1/(sqrt(x + 1) + x**(1/4)), x)` said "not
  elementary" with an elementary remainder; it is now elementary, `-4*x**(1/4)
  + 2*sqrt(x + 1) + 2*log(...) - 4*sqrt(3)*log(...)/3`, checked by
  differentiation (`curve_antiderivative`, `indefinite_integral`).
- `is_nonelementary_algebraic(1/((x**3 + x + 1)*sqrt(x**3 + 1)), x)` is
  `True` in under a second (it was `None` after a minute):
  `curves_torsion.torsion_bound` reduces at primes of any residue degree
  (`residue_degree` by Dedekind–Kummer, `jacobian_order` from the
  L-polynomial over the prime field) and adds primes while they lower the
  bound; Trager's algorithm for one square root tries the divisors of that
  bound (up to 144) and proves the verdict when the residue is outside the
  span of the others (`isolated_root`). New public helpers in
  `curves_torsion`: `jacobian_order`, `residue_degree`,
  `square_root_torsion_bound`, `isolated_root`, `torsion_divisors`,
  `normal_basis_of`. See "Torsion bounds for a square root over a number
  field" in `docs/conventions.md`.
- Faster general curves: the normal basis keeps its coordinates at infinity
  (2.2 s to 0.2 s for the curve of `sqrt(x + 1) + x**(1/4)`), the series
  of the basis are evaluated with the branch truncated to the order needed
  and kept per branch, the powers of `z` are computed once, and the
  multiplication tables over the prime fields use their symmetry.
  `integrate_on_curve(1/(sqrt(x + 1) + x**(1/4)), x)` takes about 7 s
  (12 s before, undecided).
### Integration round 30, task TP

- The logarithmic part of Trager's algorithm on a general curve with
  symbolic parameters (new module
  `integrals/curves_parametric_logs.py`, called by
  `integrate_on_parametric_curve`, so by `curve_antiderivative`,
  `curve_reduce` and `is_nonelementary_on_curve` with parameters): the
  residues are the eigenvalues of `A/D'` on `O/D O`, their splitting
  field over `Q(a, ...)` is built by primitive elements (factors over it
  by Trager's norms), the divisors of a rational basis of the residues
  come from idempotents lifted modulo `D**r`, the functions from linear
  algebra over that field, and the torsion order from a good
  specialisation of the parameters (with the linear algebra reduced
  modulo a prime there first). `1/((x - a)*sqrt(x**2 + 1))`,
  `x/((x**2 - a)*sqrt(x**4 + 1))`, `1/(x*(x**3 + a)**(1/3))`,
  `(x**3 + a)**(1/3)/x**2`, `sqrt(a*x**2 + x)`,
  `a/(x*(x**3 + 1)**(1/3))` and `1/((x - a)*sqrt(x**2 + b))` now have
  antiderivatives (they were undecided, `None`), and
  `1/((x - 1)*sqrt(x**3 + a))` is proved nonelementary for generic `a`
  (undecided before). The answers hold for generic values of the
  parameters, the coefficients and arguments of the logarithms written
  with radicals of the parameters. Undecided as before: a nonzero residue
  at a ramified pole, a field of the residues of degree above 12, no good
  specialisation; a field without a tower of binomials and quadratics
  gives the verdict without an antiderivative.
- Changed: `curve_reduce` with parameters returns the whole
  antiderivative and `0` when the integral is elementary (it returned
  the Hermite part and the integrand left);
  `ParametricCurveIntegral.hermite_part` and `hermite_remainder_expr`
  give the Hermite reduction alone.
### Integration round 30, task PR

- On a general curve (several or nested radicals, `curve_antiderivative`,
  `trager_antiderivative`) the logarithmic part is written per class of
  conjugate residues, Trager's form `RootSum(R(t), Lambda(t,
  t*log(v(t))/k))` with one function over the field of one root (new
  module `integrals/curves_logarithms.py`), instead of the mean over the
  conjugates of the generator of the field of all the residues: Kauers'
  `sqrt(x**2 + 1)/(x**4 + 1)` gives one logarithm over `128*t**4 +
  16*t**2 + 1` (two over a polynomial of degree eight before), and
  `rootsum=False` writes its roots in radicals (no answer before);
  `1/((x**2 + 1)*(sqrt(x + 1) + sqrt(x - 1)))` has one logarithm over
  `4096*t**8 + 384*t**4 + 1` (four before); `sqrt(1 - sqrt(x))/(x**2 -
  1)` gives an explicit logarithm and a sum over a quartic (a sum over a
  polynomial of degree eight whose derivative could not be written out).
  The roots of quadratics, binomials and even quartics of degree four are
  written in closed form.
- The logarithms with complex coefficients of a real integrand on a
  general curve are written in real form (logarithms of moduli and
  arctangents) when every radical is real and positive somewhere on the
  real line: `1/((x**2 + 1)*sqrt(x**2 + 2))` gives `atan(x*sqrt(x**2 +
  2))/2` on the curve (`I*log((x*sqrt(x**2 + 2) + I)/(x**2 + 1))/2`
  before), the derivative of `atan(sqrt(x) + sqrt(x + 1))` gives
  `-atan(1/sqrt(x))/2`, `1/(x*(x**3 + 1)**(1/3))` and `1/((x**3 -
  2)*(x**3 + 1)**(1/3))` have real logarithms and arctangents (complex
  cube roots of unity and powers of the generator of a field of degree
  six before). Each arctangent is the one of a few rotations of its
  argument which changes sign the fewest times on the real domain
  (`RealRadicals.arctangent`, read at sample points; the former test by
  the real solver took seconds and often did not decide).
- The SymPy face `curves_sympy` writes the logarithms as the native module
  does (a `RootSum`, radicals, real form); SymPy's `CRootOf` only when the
  explicit form is forced and none is found.
- New helpers in `integrals/logsums.py`: `normal_radicals`
  (`18**(1/3)` and `2**(1/3)*3**(2/3)` written alike), `RealRadicals`,
  `real_logarithm`.
### Integration round 30, task TS

- `is_nonelementary_algebraic` decides integrals on the curves `y**n = P`
  of large genus that were undecided: `1/((x - 2)*(x**4 + 1)**(1/4))`
  (after 280 s), `1/((x - 2)*(x**4 + 1)**(1/5))`, `1/((x - 2)*(x**4 +
  1)**(3/5))`, `1/(x*(x**4 + x + 1)**(1/5))` and `1/((x + 1)*(x**5 +
  2)**(1/5))` gave `None` and now `True` (in 0.1 to 22 s). Two new pieces
  in `integrals/superelliptic.py`: `character_l_polynomial` (the
  L-polynomial at `p = 1 (mod n)` as a product over the characters of
  order dividing `n`, from character sums over `GF(p**i)` with `i` up to
  half the degree of each factor, each factor completed by its functional
  equation; `l_polynomial` uses it, `counted_degree` and `is_countable`
  tell the fields counted) and `ModularJacobian` (the divisor classes of
  the curve over `GF(p)` by Khuri-Makdisi's linear algebra: sums,
  negatives, zero test and the order of a class); `trager` computes the
  order of the reduction of a residue divisor with it when the linear
  systems of the small orders do not decide, and a reduction whose order
  divides no possible order proves the divisor not torsion.
- `trager_antiderivative` integrates on `y**n = P` when the field of all
  the residues is too large (degree above 12, or norms which are the roots
  of a cubic), which gave `None` (and the verdict `None` after up to
  330 s): the logarithmic part is one `RootSum` for each irreducible
  factor of the polynomial of the residues, `RootSum(27*_t**3 - 3*_t - 1,
  Lambda(_t, _t*log(-3*_t + (x**2 + 1)**(1/3)))) + RootSum(...)` for
  `(6*x**5 + 4*x**3 + 4*x)*(x**2 + 1)**(1/3)/(3*x**8 + 3*x**6 - 3*x**4 -
  6*x**2 - 3)`, the residues at infinity, if any, by the orbit of the
  points at infinity; the quadratic factors with real roots are written
  explicitly. With `rootsum=False` these integrals stay `None`.
- The polynomial of the norms of the residues on `y**n = P` is the
  characteristic polynomial of a multiplication modulo the denominator
  (traces and Newton's identities) instead of a resultant over `QQ[z]`,
  which took 30 s for a denominator of degree 12.
- `trager_antiderivative` integrates on `y**n = P` with parameters whose
  residues are roots of a factor linear in a parameter: `1/(x*(x**3 + a +
  1)**(1/3))`, `1/(x*(x**4 + 2*a - 1)**(1/4))`, `1/(x*(x**5 + a +
  2)**(1/5))` gave `None` (and the verdict `None`); `u*a + v = delta**N`
  is taken as the new parameter, and the answer is written with
  `(u*a + v)**(1/N)` (`u*a + v = 0` excepted).

### Integration round, task A1

- `risch_integrate` decides integrands with one radical whose radicand
  mixes the generators of the tower (new module
  `integrals/risch/radical_tower.py`, called by `integrate_algebraic`
  when no change of variable removes the radical): `(1 + exp(x))/sqrt(x +
  exp(x))` gives `2*sqrt(x + exp(x))`, `(1 + x)/(x*sqrt(1 + x*exp(x)))`
  gives `log((sqrt(x*exp(x) + 1) - 1)/(sqrt(x*exp(x) + 1) + 1))`, and
  `sqrt(x + exp(x))`, `x*exp(x)/sqrt(1 + x*exp(x))`, `sqrt(x + log(x))`,
  `exp(x)*(x + exp(x))**(1/3)`, `sqrt(x + tan(x))`, `sqrt(x + sin(x))`
  are proved nonelementary (they raised `NotImplementedError`). The
  integrand is split into its components in the powers of the radical;
  each one is a Risch differential equation, with the logarithms of the
  residues at the normal places and of the units of the places above the
  special polynomials and infinity for square roots. Cube and higher
  roots with logarithms, the two places above `t = +-I` of a tangent
  (`sqrt(tan(x))` goes through the change of variable as before) and the
  logarithms which need another function of the divisor are still
  refused.
- Fixed: `risch_integrate(x*(1 + tan(x)**2)/sqrt(-tan(x)), x)` (a change
  of variable `u = sqrt(-tan(x))`) gave `-2*sqrt(-tan(x))*atan(tan(x)) +
  ...`, wrong off `|Re x| < pi/2`: the stand-in `atan(-u**2)` for `x`,
  which the core writes `-atan(u**2)`, was not recognised. It gives
  `-2*x*sqrt(-tan(x)) + ...`.

### Integration round, task A3

- `risch_integrate` integrates exponentials, sines, cosines, hyperbolic
  functions and tangents of algebraic functions on curves of any genus
  (new module `integrals/risch/algebraic_exponential.py`): the Risch
  differential equation `b' + V' b = a` is solved in the function field
  of the radicals, by linear algebra in the space of its pole bounds, so
  that no solution proves the integral not elementary (Liouville;
  Bronstein, sections 5.1, 5.9 and 5.10). `x**2*exp(sqrt(x**3 + 1))`,
  `x**2*sin(sqrt(x**3 + 1))`, `x**2*tan(sqrt(x**3 + 1))/sqrt(x**3 + 1)`
  and `x**2/(sqrt(x**3 + 1)*(tan(sqrt(x**3 + 1))**2 + 1))` are integrated,
  and `x*exp(sqrt(x**3 + 1))`, `exp(x)/sqrt(x**3 + 1)`,
  `exp(sqrt(x))/sqrt(x**3 + 1)` and `tan(sqrt(x**3 + 1))` are proved not
  elementary; they raised `NotImplementedError` ("Couldn't find an
  elementary transcendental extension"). On a conic the answer is written
  with the radical: `exp(sqrt(x**2 + 1))*x/sqrt(x**2 + 1)` gives
  `exp(sqrt(x**2 + 1))`, not the expression in Euler's parameter.
  `exp(atanh(x))`, `x*exp(atanh(x**2))` (an integer multiple of `atanh`)
  are integrated as the radicals `(1 + u)**(k/2)*(1 - u)**(-k/2)`; they
  raised `NotImplementedError` ("Cannot integrate over algebraic
  extensions"). Parameters, logarithms and radicals of transcendental
  functions are not handled by it.

### Integration round, task R1 (monomials of other kinds in the Risch algorithm)

- `risch_integrate` integrates over towers (given with `extension=`) with
  monomials that are neither primitive, hyperexponential nor hypertangent:
  linear ones (`Dt = eta*t + beta`) and nonlinear ones such as the Riccati
  monomials. With `t = Ai'(x)/Ai(x)` (`Dt = x - t**2`) and `u = Ai(x)`,
  `x*Ai(x)` gives `airyaiprime(x)` and `x**2*Ai(x)` gives `x*Ai'(x) - Ai(x)`,
  while `Ai(x)` is proved nonelementary; before, every such tower raised
  `NotImplementedError: Only exponential, logarithmic, hypertangent and
  primitive extensions are currently supported.`
- The special polynomials of a Riccati monomial over `C(x)` are proved
  absent when Kovacic's necessary conditions fail (`Dt = t**2 + x`), and
  those of `Dt = eta*P(t)` with constant coefficients (`t**3 - t`,
  `2*x*(t - 1)*(t**3 - 2)`) are its factors: `special_denom`,
  `recognize_derivative` and the integration use them instead of raising
  `NotImplementedError`; with parameters, `t**2 - a**2` has the special
  polynomials `t - a` and `t + a`. A cubic factor (`t**3 - 2`) or a
  quadratic one with parameters (`t**2 - a`) is handled in its residue
  field (special denominators, principal parts of integrals: the integral
  of `1/(t**3 - 2)` is `-x/3 - t/(6*(t**3 - 2))`), and its logarithms are
  found (the integral of `t` is `log(t**2 - a)/2` with `Dt = t**2 - a`).
- `solve_poly_rde` over a nonlinear monomial (the hypertangent too) with
  `b == 0` solves `Dq0 == c0` in `k` at the degree 0 instead of reporting
  no solution (Bronstein's `deg(b) != deg(c)` test): `Dq == x` over
  `Q(x, tan(x))` gives `x**2/2`.
- The cancellation case of the polynomial (parametric) Risch differential
  equation over a nonlinear monomial over `C(x)` without a constant root of
  `Dt` (`t**2 + x`, `t**3 - 2`, `t**2 - a`) is solved through the rational
  solutions of a linear differential equation for the leading coefficient
  (new module `risch/ratsols.py`, Abramov's algorithm, with parametric
  right hand sides); `NotImplementedError` before.
- The projection at a special point (`prde_cancel_special`) and the
  reduction at a special prime accept a nonconstant point `alpha` with
  `D(alpha) = Dt(alpha)` (`t - x` for `Dt = -t**2 + x**2 + 1`); a special
  factor other than `t` of a hyperexponential monomial raises `ValueError`
  (the tower is not transcendental) instead of `NotImplementedError`.

### Integration round, task R2

- `integrals/risch/constants.py` (new): the constants of the Risch
  algorithm in a normal form (`log(q)` over the primes and `I*pi`, the
  exponentials of algebraic numbers and of polynomials in the parameters on
  a lattice basis of their exponents) and their linear independence over
  the rationals decided by Baker's, Lindemann–Weierstrass' and
  Gelfond–Schneider's theorems: `risch_integrate(2**x + 3**x, x)` is
  `2**x/log(2) + 3**x/log(3)` (was `NotImplementedError`), and so are
  `exp(x*log(2)) + exp(I*pi*x)`, `exp(E*x) + exp(exp(1/2)*x)`,
  `exp(2**sqrt(2)*x) + exp(x)`, `exp(x*exp(y)) + exp(x)`. `pi` with `E`,
  Euler's constant and degree two in several logarithms keep raising
  `NotImplementedError`, with the reason. The structure theorems check
  their solutions with the constants normalized (`log(4) == 2*log(2)`
  failed the check).
- `integrals/risch/parametric.py` (new): `elementary_space` (the constants
  `c` for which `f - Sum(c_i*g_i)` has an elementary integral, over
  primitive, hyperexponential and hypertangent levels) and
  `integrate_unlabeled`, the Risch algorithm over a tower given by hand
  with nonelementary monomials (`erf`, `Ei`, `li`, `Si`, ...): the integral
  of `x*erf(x)` over `QQ(x, exp(-x**2), erf(x))` was a false
  `NonElementaryIntegral`, now `t1*x/4 + t2*x**2/2 - t2/4`; `exp(x)/x`
  over `QQ(x, exp(x), Ei(x))` is `Ei(x)`, `sin(x)/x` over
  `QQ(x, tan(x/2), Si(x))` is `Si(x)`. (`risch_integrate(f, x,
  extension=DE)` routes to it once the six-line hook of the round is
  applied in `risch_integrate_separate`.)
- The structure theorems (`is_deriv_k`, `is_log_deriv_k_t_radical`)
  accept monomials which are not labeled, or labeled without
  `DE.extargs`: exponentials and logarithms when their argument is found,
  left out when their derivative has no elementary integral (they raised
  `NotImplementedError`).
- With `sqrt(-1)` in the field, tangents through the exponentials:
  `risch_integrate(tan(x)*exp(I*x), x, rewrite_complex=False)` (was
  "Cannot integrate over algebraic extensions") and
  `is_log_deriv_k_t_radical_tan(x)` over `QQ(I)(x, exp(I*x))` (was
  `NotImplementedError`); new `tangent_terms` and `exp_radical_tangents`
  in `risch/prde.py`.
- `logderivative.field_factors` factors over the rationals when there is
  no algebraic number (it raised `NotImplementedError`).

### Integration round, task A2

- `risch_integrate` decides polynomials in logarithms, arc-tangents and
  inverse trigonometric or hyperbolic functions of algebraic functions of
  `x` with algebraic coefficients on a curve of any genus (new module
  `sympy_extras.integrals.risch.algebraic_primitive`: Bronstein's
  polynomial reduction in a primitive monomial, the limited integration
  problems decided by the part with simple poles of the Hermite reduction
  on the curve and Trager's criterion). They raised `NotImplementedError`:
  `asin(x**2)` is now `x*asin(x**2)` plus the integral of `-2*x**2/sqrt(1
  - x**4)`, proved nonelementary; `log(x)/sqrt(x**3 + 1)`,
  `asin(x)*asinh(x)` and `sqrt(x)*asin(x)` are proved nonelementary (with
  their elementary parts); `acosh(x)/sqrt(x - 1)` is `2*sqrt(x -
  1)*acosh(x) - 4*sqrt(x + 1)`; `x*asin(x**2)**2`, `x**3*asinh(x**2)` and
  the derivatives of products such as `log(x)*sqrt(x**3 + 1)` are
  integrated. A square root which depends on the others
  (`sqrt(x**2 - 1)*acosh(x)`, `x*acosh(x)/sqrt(x**2 - 1)`) is written
  through the locally constant `sqrt(x**2 - 1)/(sqrt(x - 1)*sqrt(x +
  1))`; constant factors (`I`, `pi`, `sqrt(2)`) are taken out first.
  `arcs.integrate_by_conic` falls back to it outside the conics. Fields
  of radicals of degree above 4 over `QQ(x)` (`sqrt(x)*acosh(x**2)`) and
  fields with irrational constants (`cbrt(2*x**2 - 2)` next to
  `cbrt(x**2 - 1)`) still raise `NotImplementedError`, at once. Public
  helpers: `integrate_primitive_over_curve`, `limited_integrate_on_curve`,
  `third_kind_part`.

### Integration round, task T4 (logarithmic parts of algebraic integrals)

- Trager's algorithm writes the logarithms of residues which are the roots
  of an irreducible polynomial of degree three or more as a sum over those
  roots, `RootSum(R(t), Lambda(t, t*log(v(t, x, y))/k))`, computed once
  over the field of a generic root (new module
  `sympy_extras.integrals.logsums`). `1/((x**3 + x + 1)*sqrt(x**2 + 1))`,
  `1/((x**3 - 2)*sqrt(x**2 + 1))`, `x/((x**4 - 2)*sqrt(x**2 + 1))` and
  `sqrt(x**2 + 1)/(x**4 + 1)` had no answer (30 to 60 s spent on closed
  forms of the residues) and are now integrated in a fraction of a
  second; `1/((x**2 - 2)*sqrt(x**2 + x + 1))` was written with nested
  square roots. Rational, quadratic, binomial and V4/C4 quartic residues
  stay explicit; `rootsum=True`/`False` on `trager_antiderivative`,
  `trager_reduce`, `curve_antiderivative` and `curve_reduce` (native and
  SymPy faces of the first two) forces either form (docs/conventions.md).
- The explicit logarithms with complex coefficients of real integrands are
  written in real form: `-I*log((-I*x + sqrt(x**4 + x**2 + 1))/(x**2 +
  1))/2` is now `-atan(x/sqrt(x**4 + x**2 + 1))/2`.
- On a general curve the logarithms over a field of residues of degree
  three or more without short radicals are written as their mean over the
  conjugates of its generator; a generator without expression (Kauers'
  example 2 on the curve, a field of degree eight) gave no answer and now
  gives that sum.
- `RootSum.diff` of a summand with algebraic functions of the variable
  (`sqrt(x**2 + 1)`) computes the trace over polynomials (fraction-free
  elimination) instead of an inverse over `EX`: more than five minutes to
  0.1 s for a sum over six roots.
### Integration round, task T2

- Trager's torsion test on a general curve: the multiples of a residue
  divisor tried by `integrate_on_curve` (`sympy_extras.integrals.curves`)
  are the divisors of a proved bound on the order of the torsion of the
  Jacobian over the field of the residues, instead of `1, ..., 12`. The
  bound comes from the reductions of the curve modulo two or three good
  primes (new module `sympy_extras.integrals.curves_torsion`: the number
  of points of the Jacobian over `F_p` from the zeta function of the
  reduced curve, its places counted over `F_p, ..., F_p**g` on the
  integral basis over `F_p`; the reduction is injective on the torsion
  prime to `p`). A divisor with no principal multiple up to the bound is
  not torsion, so `is_nonelementary_on_curve(1/((x - 2)*(x**3 +
  1)**Rational(1, 3)), x)` is now `True` (it was `None`, undecided after
  twelve multiples, in 5 s; now 1.5 s). The fixed search remains when no
  two good primes are found within the limits (`p**g <= 40000`).
- Parameters on a general curve: `curve_reduce`, `curve_antiderivative`
  and `is_nonelementary_on_curve` take integrands with symbols other than
  `x` (they returned `None`, "parameters are not supported on a general
  curve"), through the new module
  `sympy_extras.integrals.curves_parametric`: the Hermite reduction over
  `Q(a, b, ...)`, Trager's criterion at infinity and the test for a
  differential of the first kind (`A**n` in `D*O`), for generic values
  of the parameters (docs/conventions.md, "Parameters on a general
  curve"). `curve_antiderivative(1/(sqrt(x + a) + sqrt(x - a)), x)` is
  `((x + a)**(3/2) - (x - a)**(3/2))/(3*a)` and
  `is_nonelementary_on_curve((x**2 - a)**Rational(1, 3), x)` is `True`.
  On a curve without parameters (the parameters in the rational part
  only) with one pole moving with them, Trager's torsion test runs at a
  specialisation of the parameters: `is_nonelementary_on_curve(1/((x -
  a)*(x**3 + 1)**Rational(1, 3)), x)` is `True` (from `a = 2`). The
  logarithmic part is not computed with parameters: the other integrals
  with residues stay undecided (`None`), and `integrate_on_curve` still
  refuses parameters.

### Integration round, task T3 (the logarithmic part on `y**n = P`)

- New module `sympy_extras.integrals.superelliptic`: the numbers of points
  of the curve `y**n = P(x)` over the finite fields of `p**i` elements
  (in the logarithms of a primitive element), the L-polynomial of its
  zeta function, the orders of its Jacobian over `GF(p**f)`, and
  `torsion_bound`, a multiple of the order of every torsion point of the
  Jacobian over a number field from its reductions at two good primes or
  more (the reduction is injective on the torsion prime to the
  characteristic).
- The logarithmic part of `trager.py` on `y**n = P` (`n >= 3`) no longer
  stops its torsion search at `12*n` multiples: the order of each residue
  divisor is computed modulo primes of residue degree one of the field of
  the residues and tried alone over that field; a divisor whose reductions
  have orders no torsion point has, or which is not principal at that
  order, is proved not torsion. `is_nonelementary_algebraic` answers
  `True` for these integrals (`1/(x*(x**3 + x + 1)**(1/3))`,
  `1/((x - 2)*(x**3 + 1)**(1/3))`, `1/((x**2 + 1)*(x**3 + 1)**(1/3))`,
  `1/(x*(x**3 + x + 1)**(1/4))` were `None`, the last but one after 17 s;
  now `True` in under a second), and `risch_integrate` returns a
  `NonElementaryIntegral` for them. A component of `f = sum(A_k*y**k)`
  proved not elementary makes the integral of `f` not elementary.
- The reductions modulo primes decide without a small torsion bound too:
  a prime `p >= 3` unramified and of residue degree one in the field of the
  residues keeps the order of every torsion divisor (Katz), so the order
  found modulo `p` is the only one tried over the field (it was the
  divisors of the bound, and nothing beyond a bound of 144); the primes
  are now checked to be unramified.
- With symbolic parameters, the components on `y**n = P` are reduced by
  Hermite over the rational functions of the parameters and decided for
  their generic values (see `docs/conventions.md`, "Non-elementary
  integrals on a curve of index n"): `1/((x - a)*(x**3 + 1)**(1/3))`,
  `(x**3 + a)**(1/3)/(x - 1)`, `x/(x**3 + a)**(1/3)` were `None` for
  `is_nonelementary_algebraic`, now `True`.
- The logarithmic part with parameters: when the norms of the residues
  are rational functions of the parameters up to powers of a parameter,
  `a = delta**N` makes them rational and the logarithms are found over a
  number field extended by the `delta`, the orders of the residue
  divisors taken from a good specialization. `trager_antiderivative`
  finds `x/(x**3 - a)**(2/3)`, `1/(x*(x**3 + a)**(1/3))`,
  `(x**3 + a)**(-1/3)`, `x**3/(x**3 + a)**(1/3)`,
  `1/(x*(x**4 + a)**(1/4))`, `1/(x*(a*x**3 + b)**(1/3))` (all `None`
  before), with the principal roots `a**(1/N)`.
- A reduced differential without residues on `y**n = P` is of the first
  kind: `is_nonelementary_algebraic((x**3 + a)**(-2/3), x)` is `True`
  (was `None`).
- When the field of all the residues is beyond degree 12 or the norms of
  the residues are the roots of a cubic, one orbit of places whose
  residues are independent of the others (Kummer theory, checked modulo a
  prime that splits completely) is tested over its own field:
  `1/((x**2 - 2)*(x**3 + 1)**(1/3))`, `1/((x**2 + 2)*(x**3 + 1)**(1/3))`,
  `1/((x**3 + x + 1)*(x**3 + 2)**(1/3))` were `None` after 10-30 s, now
  `True` in under a second. Their antiderivatives, when elementary, are
  still not computed.

### Fixed (integration round, task T3)

- The residue at infinity of the logarithmic part on `y**n = P` took the
  series of `M/(D*P)` from the constant coefficients instead of the
  leading ones (right only for palindromic polynomials): the
  antiderivatives of `1/(x**3 + 2)**(1/3)`, `x**3/(x**3 + 2)**(1/3)`,
  `(2*x**3 + 3)**(-1/3)`, `x/(2*x**3 - 3)**(2/3)` were refused by
  `trager_antiderivative`; they are found. A logarithmic part which does
  not match is now called non-elementary only when the difference is a
  differential of the first kind.

### Changed (integration round, task T1: speed of function fields and number fields)

- Integral bases of algebraic function fields (`FunctionField.integral_basis`,
  `integral_basis`) by Trager's algorithm with the linear algebra modulo
  the square factors `Q` of the discriminant: Hermite normal forms modulo
  a polynomial (Domich–Kannan–Trotter), by Gaussian elimination over
  `K[x]/(Q)` with dynamic evaluation and the Chinese remainder theorem,
  instead of column echelon forms over `K[x]` by the Euclidean algorithm,
  whose rational coefficients swelled; the first order is `K[x][c y]` with
  the least `c` making `c y` integral, and a factor of the discriminant is
  dropped once a step does not enlarge the order there. The bases are the
  same (the Hermite normal form is unique): the curve of
  `sqrt(x) + sqrt(x + 1) + sqrt(x + 2)` takes 0.1 s (7 s before), the
  transformed degree-8 curves of the integration on curves 1–2 s (more
  than ten minutes before).
- Faster exact arithmetic in number fields, the same results:
  polynomials over an `AlgebraicField` multiplied by Kronecker's
  substitution (one product of integers, each coefficient reduced once:
  `AlgebraicField.dense_mul`, used by `dup_mul`), their gcd by a modular
  algorithm (Encarnación; Langemyr–McCallum) in the new module
  `sympy_extras.polys.numberfields.modgcd`, checked by trial division
  with the Euclidean algorithm as fallback, and over the rationals through
  `QQ`; Puiseux series multiplied and inverted over common denominators
  (Kronecker's substitution for long series), polynomials evaluated along
  a branch with the Horner steps truncated to the precision they keep and
  the Taylor shift over the integers; products and inverses in a
  function field over common denominators (fraction-free elimination);
  `dup_lcm` over a field skips the gcd with a constant or an equal
  polynomial.
- The norm of a polynomial over a number field (`dup_ext_norm`, the first
  step of the factorisation over the field) is interpolated from the norms
  of its values at integers (new module
  `sympy_extras.polys.numberfields.norms`) instead of a resultant over
  `QQ[x]` with rational coefficients: fifty times as fast, the same
  polynomial. The gcd over the integers (`dup_gcd` over `ZZ`, hence over
  `QQ` and in the square-free decompositions) is Brown's modular
  algorithm beyond degree two (`dup_zz_modular_gcd`), the same
  polynomial; a degree-60 polynomial and its derivative take a
  millisecond instead of a second. `curve_antiderivative(sqrt(x) + cbrt(x + 1), x)` takes 1 s
  (more than 15 minutes before), `1/(sqrt(x + 1) + x**(1/4))` 14 s (more
  than ten minutes before), `1/(sqrt(x) + sqrt(x + 1) + sqrt(x + 2))`
  2 s.

### Fixed (known bugs, batch 34)

- The native `solveset` takes a bare expression as the equation `expr =
  0`, as SymPy's does: `solveset(x**2 - 1, x, Reals)` raised `TypeError:
  expecting bool or Boolean` (a number is an equation without the
  unknown: `0` gives the domain, `1` the empty set). The other native
  solvers which SymPy lets take a bare expression (`dsolve`, `rsolve`,
  `eliminate`, the Lie symmetry and Diophantine solvers, `solve`) already
  did.
- `from_sympy` converts SymPy's finite sets of elements of several kinds
  (`FiniteSet(1, Tuple(1, 2))`) and of tuples with a tuple or a set as a
  coordinate to the native finite sets made in batch 33 (the union of a
  `FiniteSet`, a `PointSet` and a `SetOfSets`), and `to_sympy` makes such
  a union one `FiniteSet` again; they stayed foreign `SymPySetNode`
  objects. A SymPy `Contains` of a tuple is the native `Contains` (it was
  a foreign `SymPyBooleanNode`), and `normalize` of the assumptions keeps
  the membership of a tuple or of a set as an atom (it raised `TypeError:
  Contains takes an expression and a set`).
- The functions of the sets and the methods of `Set` take SymPy's other
  spellings of points and sets: a Python tuple is a point (`contains((1,
  2), A)`, `A.contains((1, 2))`, `point_set((1, 2))`, the unknowns
  `(x, y)` of `condition_set`, the variables and the image of
  `image_set`, which also takes a symbol for its variables), and a Python
  set or frozenset the finite set of its elements (`union({1, 2},
  Interval(0, 1))`, `intersection`, `complement`, `product_set`,
  `set_of_sets`, `contains`, the base sets of `image_set` and
  `condition_set`, `Set.union`, `intersect`, `complement`, `|`, `&`,
  `-`, an element of `finite_set`). They raised `TypeError` or
  `AttributeError`; `point_set` dropped a Python tuple. The unevaluated
  classes (`Union`, `Contains`, `ConditionSet`, `PowerSet`, ...) take no
  Python tuple or set: their counterparts are the functions.

### Fixed (known bugs, batch 33)

- `acot` and `acoth` take the minus sign (and `acoth` the factor `I`) out
  of an argument known not to be zero only: they are not odd at 0, where
  they are `pi/2` and `I*pi/2`. `acot(1 - 2*x)` was `-acot(2*x - 1)`,
  `-pi/2` at `x = 1/2`, and `solve(acot(1 - 2*x) > 0, x)` left out
  `x = 1/2`; `acoth(I*(1 - 2*x))` was `-I*acot(1 - 2*x)`. An argument which
  may be zero stays as it is (SymPy takes the sign out of any argument).
- Finite sets of tuples (Upabjojr/sympy-extras#75): `finite_set` takes
  tuples (`Tuple` or Python tuples) and sets as SymPy's `FiniteSet` does,
  building a `PointSet`, a `SetOfSets`, or the union of a set of each kind;
  `FiniteSet(Tuple(1, 2))` raises a `TypeError` naming `finite_set` (it
  raised "an expression is expected", and `PowerSet(FiniteSet((1, 2), (3,
  4)))` could not be written). A tuple is an element of a set:
  `Set.contains` and `Contains` take tuples (they raised `TypeError`),
  decided coordinate by coordinate for a set of points, factor by factor
  for a product of sets, false for the sets of numbers and of sets.
  Unions, intersections and complements of sets of points evaluate (they
  stayed unevaluated), as do the intersection of two products of sets and
  the subsets of products; a product of finite sets is iterable.
- `Poly.monic` over `ZZ[a]` with a numeric leading coefficient keeps the
  polynomial ring (`QQ[a]`), where SymPy goes to the fraction field
  `ZZ(a)`: documented in its docstring and in docs/conventions.md, and
  pinned by a test (Upabjojr/sympy-extras#75).
- `evalf` and `N` of a `Sum` without free symbols evaluate its closed form
  when `doit` finds one within a tenth of the time limit, and a value of
  Euler and Maclaurin's summation has no digit below its estimated error:
  it is summed again with the bits it lacks, and is `0` when it stays below
  the error. `Sum((k - 1)/2**k, (k, 0, oo)).evalf()` was
  `-6.70016296167952e-23` (the sum is 0; sympy/sympy#32058 SC1).
- The Riccati solver tries the integral of the second solution of a
  linear equation with a single hyperexponential solution for a tenth of
  the time limit when Risch's algorithm proves it not elementary: the test
  of sympy/sympy#32046 DR9 took 65 s under a limit of 10 s, it takes about
  6 s, with the same solution.

### Diophantine and recurrences, task RB

- `solvers/nonlinear_recurrences.py` (new): the nonlinear methods of `rsolve`
  (`rsolve_nonlinear`), `rsolve_multiplicative` and `rsolve_riccati` moved
  there from `solvers/rsolve.py` (still importable from it):
  - `rsolve_periodic`: autonomous rational recurrences all of whose
    solutions are periodic, found by iterating the map on symbols (Möbius
    maps of finite order, Lyness' `y(n + 2) = (y(n + 1) + 1)/y(n)`, Todd's
    recurrence), as a `Piecewise` in `Mod(n, p)`;
  - `rsolve_map`, `iterate_map`: `y(n + 1) = f(y(n))` with `f` rational of
    degree two or more conjugate to `z**k`, `z**(-k)` or a Chebyshev
    polynomial up to sign (exceptional points; the affine conjugacy of a
    polynomial computed from its coefficients): `y(n)**2 - 2`, `2*y(n)**2 -
    1`, `T_k`, the logistic map at `r = 4` (cosines) and `r = 2`, Newton's
    iteration for `sqrt(a)`; the initial values at which the closed form is
    undefined get cases `Eq(C0, value)`, the parameters cases of their own;
  - `rsolve_multiplicative`: coefficients `c(n)` depending on `n` (powers
    `b**g(n)` by linear recurrences of the exponents, other factors as
    products of powers, `y(n)*y(n + 1) = r(n)` by products over the even and
    the odd indices) and rational exponents (principal powers, only where
    they are right: first order with `|e| < 1`, or positive initial values);
  - `rsolve_riccati`: a solution free of `n` (the Bernoulli case `b = 0`)
    gives a first order linear recurrence, solved by products and sums when
    `rsolve_linear` does not (`2**n` coefficients); the first values up to a
    zero of `a*d - b*c` (or of `c`) are cases `Eq(n, k)` (the solution of
    `y(n + 1) = y(n)/(n*y(n) + 1)` had the constant `C1 = -y(0)/2` instead
    of `C0 = y(0)`); cases for the values of the parameters at which the
    map degenerates.
- `rsolve`: an equation which is linear once `y(n + m)` is written as one
  cancelled fraction goes to `rsolve_linear`; behaviour changes: periodic
  solutions are now `Piecewise` in `Mod(n, p)` (`y(n + 1) = -1/(y(n) + 1)`
  was a quotient of powers of cube roots of unity, `y(n + 1) = 1/y(n)` was
  `C0**((-1)**n)`), and an initial value at an index `>= m` gives `None`
  instead of being ignored. Conventions in `docs/conventions.md`.
- Merged onto master after the limits round: the cases of the parameters of
  a Riccati recurrence or a map give `None` when their time runs out before
  they are all decided, as `rsolve_linear` since the known bugs, batch 31
  (Newton's map `(y(n)**2 + a)/(2*y(n))` was returned without its case
  `Eq(a, 0)`, `0/0` there).

### Fixed (SymPy #32055, group F)

Limits at infinity, Gruntz's algorithm, `limit_seq` and limits at finite
points (items LG1-LG22, LF3-LF20 of sympy/sympy#32055); every value checked
with mpmath.

- Functions of `log(x)` at `oo` (LG1): the leading terms of `digamma`,
  `polygamma`, `harmonic`, `loggamma` and `_eis` of an argument whose
  leading term is in `logx` only are taken at it, and `Ei`/`li` of it are
  `x**k*exp(-k*logx)*Ei(...)`: `li(x)*log(x)/x - 1` at `oo` was -1, it is 0;
  `digamma(log(x)) - log(log(x))` was `oo`, it is 0; `harmonic(log(x)) -
  log(log(x))` is `EulerGamma`.
- Powers with exponents in `log(x)` (LG4): Gruntz's rewrite takes the
  logarithms of the rewritten exponentials apart, `exp(c*log(x) + r)` has the
  series `x**c*exp(r)` and that leading term: `x**(1 + 1/x) - x - log(x)` at
  `oo` was `-oo`, it is 0 (five such limits).
- `floor`/`ceiling`/`frac` (LF7, LF15, LF17, LG21): one-sided values at a
  symbolic point (`floor(x)` at `a` was `a`, it is `floor(a)`), the side of
  a flat or oscillating argument (`floor(exp(-x))` at `oo` did not return,
  `floor(x**x)` at 0 raised), `floor(sqrt(x))` at -1 from the right did not
  return. `Expr.dir` gives `nan` after `most` vanishing derivatives.
- `Mod(p, q)` has the leading term and series of `q*frac(p/q)`:
  `exp(Mod(x, 2))` at 2 from the left was 1, it is `exp(2)`; the leading
  term of `log` keeps the direction: `log(ceiling(x))` at 1 from the left was
  1, it is 0 (LF3).
- `sign` of an argument which is 0 next to the point is 0 (LF10):
  `sign(floor(x))` at 0 from the right and at 1/2 was 1.
- `0**g` (LF20): 0 or `zoo` by the real part of `g`, it was `nan`.
- An integer variable with integer parts of it and no limit leaves `limit`
  unevaluated (LG6: `2*floor(m/2) - m` raised), `Mod(m, 2)/m` at `oo` is 0
  and `limit_seq(Mod(n, 2)/n, n)` is 0; Gruntz's "no leading term" leaves
  the limit unevaluated (LG10); an expansion to a complex order raises
  `PoleError`, not `TypeError` (LG19); an imaginary leading coefficient in
  the variable gives `oo*I` with the sign of its real factor (LG8:
  `I*exp(x)*(1 - x)` at `oo` stayed unevaluated).

### Fixed (SymPy #32058, group H)

- Hypergeometric series past a zero term or a pole of the term ratio
  (SE2): the terms up to the last integer pole are added one by one, the
  series is summed after it. `Sum(k*2**k, (k, -oo, 3))` was 34 (32),
  `Sum(k*3**k, (k, -oo, 2))` 21 (81/4), `Sum(k**2*2**k, (k, -oo, 1))` 2
  (8); `Sum(k/2**k, (k, -2, oo))` (-8), `Sum(k*x**k, (k, -1, oo))` and
  `Sum(k/factorial(k + 3), (k, -3, oo))` (`-2*E`) were not evaluated.
- Limits which differ by no integer are no longer reversed back and forth
  (SE11): `Sum(k, (k, 5/2, 1))` raised `RecursionError`, now -7/8 by the
  closed form.
- `gosper_sum` at an end where the certificate has a pole (SE4, SE5): the
  sum of `binomial(n - k, 2)` from 0 to `n - 1` and of `binomial(-k, 2)`
  from 0 to `N` were 0, the alternating `(-1)**k*binomial(-k, 4)` -1/32;
  the certificate is cancelled first, and at a pole which holds for every
  parameter the term is moved by its ratio until the pole cancels.
- `Sum.evalf` of alternating series (SC2): the decay exponent took the
  sign of the numerator for positive; the divergent sum of
  `(-1)**k*(k + 3)/(k + 2)` was 1.30685281944005 (now "Sum diverges"), the
  convergent ones of `(-1)**k/(k - 1/2)` and `(-1)**k/(2*k - 5)` raised.
  Terms decaying like a fractional power get no value (Richardson's
  extrapolation gave wrong digits and its loop never ended).
- The derivative with respect to `f(2)` of a sum, product or substitution
  applying `f` to its bound variable (SC8): 0 for each; the terms are
  written out over at most 1000 integers (`Sum(f(k), (k, 1, 3)).diff(f(2))`
  is 1), a symbolic range is refused.
- `deltaproduct` (SP1, SP8, SP11): `Product(1 + x*(1 + KroneckerDelta(k,
  2)), (k, 1, 3))` was `4*x + 1`; reversed ranges were 1 (now Karr's
  reciprocal, a case `n >= a - 1` for a symbolic limit); a sum with a
  delta free of the index raised `AssertionError`.
- Products of factors which do not commute (SP3, SP14, SP4, SP5): `Product`
  took them apart as if they commuted (`Product(A**k*B, (k, 1, n))` was
  `B**n*A**(n**2/2 + n/2)`) and raised `PolynomialError` for `A*k`;
  `simplify` joined `Product(A, ...)*Product(B, ...)` into `(A*B)**n`; the
  derivative of `(A + x*B)**2` was `2*(x*B + A)*B`.

### Fixed (known bugs, batch 31)

- The algorithms called inside `with evaluate(False):` compute with
  evaluation on and return what they return outside the block
  (sympy/sympy#32043 GP17): about eighty public entry points (`simplify`,
  `factor`, `cancel`, `apart`, `expand`, `diff`, `limit`, `series`, `solve`,
  `solveset`, `dsolve`, `rsolve`, `summation`, `Sum.doit`, `integrate`,
  `definite_integral`, `limit_seq`, ...) carry the new decorator
  `sympy_extras.core.parameters.evaluating`, which turns `evaluate` and
  `distribute` on for the call and restores them afterwards. They gave
  unevaluated rebuilds, `ConditionSet`s of the written equation or never
  returned. Two wrong polynomials of expressions built in the block are fixed
  too: `Poly(x*x, x)` was `Poly(x)` and `2**(-1)` was taken for a generator
  (the gcd of `2*x**2 + 2*x + 3` and `x**2 + x + 3/2` was 1).
- `Sum(binomial(n - k, k), (k, 0, n)).doit()` is `fibonacci(n + 1)` (0 for
  `n <= -1`, Karr's convention); it stayed unevaluated. Zeilberger's
  recurrence is solved on the natural range of the summand when the
  right-hand side of the standard one is not defined, and `S(n + 2) = S(n +
  1) + S(n)` is written with Fibonacci or Lucas numbers. The terms of
  `binomial(u, s*k + m)` are seen to vanish below the range, and a branch
  which holds at every integer above the constant case ends the
  `Piecewise` (`summation(binomial(j, k)**2, (k, 0, j))` lost its
  unreachable `Sum`).
- `definite_integral(atan(1/(x - c)), (x, 0, 1))` for a real `c` has its
  value `pi/4 + log(2)/2` at `c = 0`, between the cases `c < 0` and `0 < c <
  1` (the ends of strict inequalities are candidates of the special values
  of a definite integral); it was the unevaluated integral. `atan(1/u)` is
  written `pi/2 - atan(u)` (or `-pi/2 - atan(u)`) where `u` keeps its sign
  on the range, and a polynomial plus a polynomial times `atan` of a linear
  argument has its antiderivative at once (`atan(1/x)` over `(0, 1)`: 10 s
  to 0.6 s).
- `limit(x*(Si(x) - pi/2) + cos(x), x, oo)` is 0 (it stayed unevaluated
  after 6 s): `Si(u)` and `Ci(u)` of a real argument going to `oo` are
  written in waves of `u` with the auxiliary functions cut where the
  remainder vanishes (`series.oscillation.sine_integrals_in_waves`).
- `limit(airyai(I*x), x, oo)` is `zoo`, as `exp(I*x)*exp(x)`: `airyai` and
  `airyaiprime` along a ray off the real axis tend to 0 or `zoo` with their
  modulus (`series.limitrules.airy_ray_limit`); it stayed unevaluated.
- `limit_seq(bell(n + 1)/bell(n), n)` is `oo` in 0.5 s (it gave `None`
  after 55 s): Bell numbers with indices which differ by integers are
  written with one of them, `bell(m + j) ~ bell(m)*(m/W(m))**j`.
- `limit(erfinv(x), x, 1, '-')` and `limit(erfinv(x), x, -1, '+')` were
  already `oo` and `-oo`; a regression test guards them.
- `rsolve_linear` returns `None` when the time of the cases of its
  parameters runs out before every special value is found and solved
  (`with_special_values(..., complete=True)` raises `CasesIncomplete`): the
  generic solution of `a*(a + n)*y(n) + (n - a + 2)*(n + a + 2)*y(n + 1) =
  2**n`, `y(0) = 1`, was returned with the case `a = -1` missing, `0*zoo`
  there, 0 from `n = 2` on. Creative telescoping in `Sum.doit` leaves the
  indefinite sums (a summand free of `n`, upper limit `n + c`) to Gosper's
  algorithm: it solved `S(n + 1) - S(n) = f(n)` again through
  `rsolve_linear`, whose closed form tries the sum, and made that
  recurrence twice as slow as on batch 29 (the case `a = -1` above was not
  reached in time).

### Fixed (SymPy #32047, group C)

- `holonomic_integral`, `reduction_integral`, `dfinite_integral` and their
  `*_ode` functions cut the range at the points inside it where the
  certificate may be discontinuous and take one-sided limits there: a
  divergent integral gives `None`, not a finite value (`t/(1 - x)**2` over
  `(0, 2)` was `-2*t`, `t/(1 - x)**3` was `0`, `exp(-t/x)/x**2` over
  `(-1, 1)` was `-2*sinh(t)/t`; `dfinite_ode(exp(t*x)/(1 - x)**2, x, 0, 2,
  t)` was an equation) (HA6).

### Added (limits round, task LA)

- Wrong limits fixed: `(x**x/gamma(x + 1))**(1/x)` at `oo` was `oo` and is
  `E`, `(gamma(2*x + 1)/(gamma(x + 1)*x**x))**(1/x)` was 0 and is `4/E`
  (a power of the expansion variable hidden in the leading coefficient,
  `exp(1 - x)`, is now folded into the exponent; `limit_seq((n**n/
  factorial(n))**(1/n), n)` is `E`); `zeta(x, 1/4)/4**x`,
  `(zeta(x, 1/4) - zeta(x, 3/4))/4**x` and `lerchphi(-1, x, 1/2)/2**x` were 0
  and are 1; `beta(x, x)*4**x*sqrt(x)` was `oo` and is `2*sqrt(pi)`;
  `Shi(x)*x*exp(-x)` was 0 and is 1/2; `struvel(0, x)*sqrt(x)*exp(-x)` was
  0 and is `1/sqrt(2*pi)`; `ber(0, x)*sqrt(x)*exp(-x/sqrt(2))` and
  `whitm(0, 1/2, x)*exp(-x/2)` were 0 and stay unevaluated (functions which
  are not in the growth class of their argument).
- New limits: `4**x*(zeta(2*x) - 1)` (1), the zeta, Hurwitz, Lerch, eta and
  polylog functions as the order goes to `oo`; `lowergamma(a, x)`,
  `uppergamma(a, x)*exp(x)/x**(a - 1)` and `expint` at `oo`; `Shi`, `Chi`;
  `struveh` and `struvel` at `oo`; `polylog(n, -x)` at `oo` beyond the
  leading term (`polylog(2, -x) + log(x)**2/2` is `-pi**2/6`);
  `Abs(gamma(I*x))*exp(pi*x/2)*sqrt(x)` (`sqrt(2*pi)`), `loggamma` and
  `polygamma` along rays off the negative axis; `gamma(I*x)` (0, was
  `gamma(oo*I)`); `erf` and `erfc` along complex rays; `limit_seq(Product(1 + 1/k**2,
  (k, 1, n)), n)` is `sinh(pi)/pi` (reflection formula on conjugate gamma
  pairs in results). The rules are in docs/conventions.md, "Limits of
  special functions".

### Added (limits round, task LC)

- `limit_seq` takes the bounds of the limit of a function of a real
  variable only when the oscillations of the sequence are dense at the
  integers (Weyl's theorem, slowly varying arguments). It splits into the
  classes of the index the trigonometric functions of a rational multiple
  of `pi` times a polynomial plus a remainder of lower growth, `floor`,
  `ceiling` and `frac` of rational multiples of `n`, `(-1)**p(n)`, and the
  Bernoulli, Euler and Genocchi numbers of an odd multiple of `n`
  (`sympy_extras.series.sequenceclasses`). Wrong bounds before:
  `sin(pi*sqrt(n**2 + 1))` tends to 0, not `AccumBounds(-1, 1)`;
  `frac(n/2)` has the bounds `AccumBounds(0, 1/2)`; `sin(2**n)` gives
  `None`.
- `sin` and `cos` of `pi` times a rational combination of `E`, `exp(-1)`,
  `sinh(1)`, `cosh(1)`, `sin(1)`, `cos(1)` times a factorial: the integer
  part of the series and its tail on the classes of the index.
  `n*sin(2*pi*E*factorial(n))` tends to `2*pi` (it was `AccumBounds(-oo,
  oo)`), `n*sin(pi*E*factorial(n))` has the bounds `AccumBounds(-pi, pi)`.
- The Lucas, Genocchi and Bernoulli numbers in exact forms, the Euler,
  Andre, Bell, tribonacci and partition numbers which are factors by
  asymptotic equivalents (`sympy_extras.series.sequencenumbers`):
  `limit_seq(bernoulli(2*n)*(2*pi)**(2*n)/(factorial(2*n)*(-1)**(n + 1)), n)`
  is 2 in 0.2 s (`None` after 38 s before).
- n-th roots of gamma functions by the quotients of consecutive terms:
  `(n**n/factorial(n))**(1/n)` tends to `E` (it was `oo`, Gruntz's
  algorithm on `exp(loggamma)`, SymPy too), `Product(1 + k/n, (k, 1,
  n))**(1/n)` to `4/E` (it was 0). Products over a range in `n` are taken
  in closed form first, rising and falling factorials as gamma functions.
- Limits which are numbers with `GoldenRatio`, `I` or gamma functions in
  their shortest simplified form: `sinh(pi)/pi` for `Product(1 + 1/k**2,
  (k, 1, n))`, `sqrt(5)` for `lucas(n)/fibonacci(n)`.
- Powers of negative numbers in the even and the odd terms with the
  positive base (`fibonacci(n)**(1/n)` tends to `GoldenRatio`; it was
  `None`).
- Products over `(k, a, u(n))`, `u` tending to infinity, without a closed
  form tend to the infinite product when the factors are positive and the
  sum of `f(k) - 1`, of one sign, converges (they are factors only):
  `Product(1 + 1/2**k, (k, 1, n))` gives `Product(1 + 1/2**k, (k, 1, oo))`.
- Sums of a polynomial in `frac(alpha*k + beta)` up to `n`: the mean over
  `[0, 1]` for an irrational `alpha` (Weyl), over a period for a rational
  one; `Sum(frac(k*sqrt(2)), (k, 1, n))/n` tends to 1/2.

### Fixed (limits round, task LC)

- `limit(m*sin(pi/m), m, oo)` for an integer `m` was 0 (it is `pi`), and
  `limit(sin(pi/(2*m)), m, oo)` for an odd `m` was `-I`: `1/m` was written
  in `m`, whose assumptions made `sin(pi*m)` 0 (`core/limits.py`; SymPy
  too).

### Added (limits round, task LB)

- `limit` evaluates unevaluated `Sum`, `Integral`, `Product` and `Limit`
  in its variable, with the variable taken with its sign next to the
  point, or takes a series, product or integral whose bound is the
  variable at `oo`: `Sum(x**k/k!, (k, 0, oo))` at 0 is 1,
  `Integral(sin(s)/s, (s, 0, x))` at `oo` is `pi/2`,
  `Product(1 + x/k**2, (k, 1, oo))` at 0 is 1, `Limit(sin(s*x)/x, x,
  0)/s` at `s = 0` is 1; these raised NotImplementedError. When no value
  is found the limit stays unevaluated instead of raising.
- `cases=True` splits by signs the limits whose generic value is a
  power of an infinity with a parameter exponent: `x**t` at `oo` is
  `Piecewise((oo, t > 0), (1, Eq(t, 0)), (0, t < 0))` (was `oo**t`),
  `p**x` at `oo` gets `p > 1`, `p = 1` and `p < 1`; `x**2*exp(t*x)` at
  `-oo` (it raised) is `Piecewise((0, t > 0), (oo, True))`; the
  coefficients of the terms of the sums are candidate isolated values
  (`exp(x)/(exp(x) + t)` at `-oo` has the case `t = 0`, value 1).
- `Piecewise` conditions with parameters next to the point: the piece
  which holds there, `UnknownSignError` when it depends on a sign of the
  parameters (`Piecewise((1, x < t), (2, True))` at `0+` was 2, wrong
  for `t > 0`; `cases=True` gives `Piecewise((1, t > 0), (2, True))`),
  and the `Piecewise` of the limits of the pieces when the conditions
  are in the parameters only (it stayed unevaluated); an invalid
  comparison of `zoo` at an infinite point is gone.
- `floor`, `ceiling` and `frac` at a point with parameters take the
  one-sided values: `floor(x + t)` at `0-` is `ceiling(t) - 1` (was
  `floor(t)`, wrong at integer `t`).
- Wrong values at branch cuts fixed: `log(t + I*x)`, `sqrt(t + I*x)`,
  `(t + I*x)**(1/3)` at `0-` and `asin`, `acos`, `atanh` of `t + I*x` at
  `0+` were the value at the point, from the other side of the cut for
  some real `t`. They raise `UnknownSignError` for the expression whose
  sign decides (new `series.branchcuts.undecided_cut`), `cases=True`
  splits them, and the limit stays unevaluated when the value is wrong
  for every sign.
- `x**(1 + I)` at 0 is 0 (it raised "Not sure of sign of 1 + I"), and a
  complex exponent with a negative real part gives `zoo`.
- The leading term of `sign` is the sign of the leading coefficient of
  its argument: `sign(exp(a/x) - 1)` at `oo` was 1 for a real `a`, it
  is `sign(a)`.
- `heuristics` at `oo` writes `1/z` in a new variable: for an integer
  `m`, `m*sin(pi/m)` gave 0 (`sin(pi*m)`), it gives `pi`.
- `assumptions.limits.limit` at a point with parameters computes the
  limit in the distance to the point (`x/(x - t)` at `t` kept
  unevaluated pieces), reads the dependency on the sign of `-sign(t)`,
  and skips candidate values which the assumptions of a parameter
  exclude.
- Bounds of oscillations are a limit only when they are the values the
  expression accumulates on: `x*(Si(x) - pi/2) + cos(x)` at `oo` was
  `AccumBounds(-2, 2)` (the bound of each oscillating part added; the
  limit is 0), it stays unevaluated; two arguments with bounds as limits
  are no longer combined by the heuristics, nor two terms with bounds as
  leading terms. A sum of oscillations written in one phase keeps its
  exact bounds, and a product of an infinity with an oscillation which
  takes both signs in every period is `AccumBounds(-oo, oo)` (new
  `series.oscillation.takes_both_signs`).
- A special function at an infinity off the real axis is no value:
  `airyai(I*x)` and `gamma(I*x)` at `oo` were `airyai(oo*I)` and
  `gamma(oo*I)`, they stay unevaluated.
- Behaviour in docs/conventions.md, *Limits with unevaluated objects,
  pieces and cuts*.
- Documentation: examples use the native API (README, docs and the docstrings of the native modules; SymPy only where the conversion or a face is the subject).

### Fixed (SymPy #32077-#32081, group K)

- `signed_permutations` (`solvers.diophantine`) yields each tuple once:
  `(1, -1)` gave 8 tuples of which 4 were repeated, and `(1, 1)` repeated
  too (#32079 UI5).
- `diffgeom.tensors.Tensor`: `contract`, `transpose`, `symmetrize` and
  `antisymmetrize` raise `IndexError` for an index outside `0, ...,
  rank - 1`; `contract(0, -1)` returned a tensor of rank 1 instead of the
  trace (#32077 TI3). Negative indices are refused in every method (see
  docs/conventions.md).
### Fixed (known bugs, batch 32)

- `rewrite` takes the evaluating functions of `sympy_extras.functions` as
  targets (`sin(x).rewrite(exp)` returned `sin(x)`: the target is the
  class `Exp`), SymPy's functions by their names, and raises `TypeError`
  for anything else (a lambda, `polarify`) instead of returning the
  expression unchanged.
- The trigonometric functions of `asin`, `acos`, `atan`, `acot`, `asec`,
  `acsc` and `atan2`, and the hyperbolic functions of the inverse
  hyperbolic ones, evaluate as in SymPy (`cos(atan(x))` is
  `1/sqrt(x**2 + 1)`; `expand_trig(cos(2*atan(sqrt(2)/2)))` is `1/3`);
  `sinh(acoth(x))` and `cosh(acoth(x))` are `1/(x*sqrt(1 - 1/x**2))` and
  `1/sqrt(1 - 1/x**2)`, right on the whole plane (SymPy's forms have the
  wrong sign for `-1 < x < 0`).
- `Eq(CRootOf(p, k), z).doit()` and `eq` are decided exactly when `z` is
  an algebraic number written with radicals or `CRootOf`
  (`Eq(CRootOf(x**3 - 2, 1), -5/8 - I)` stayed unevaluated) (#32061 FR2).
- Inequalities with inverse trigonometric and hyperbolic functions are
  solved on the pieces of the real line where the function is monotone,
  without the points where it is infinite: `acoth(x) > 0` is `(1, oo)`,
  `atanh(x**2 - 1) < 0` and `asech(Abs(x)) >= 5` were `ConditionSet`s
  (#32063 IT3).
- `cos(x/2)*cos(x + pi/4)*cot(x/2) < 2` is solved (the residues modulo
  `4*pi`, in about 2 s; it took 9-13 s to give a `ConditionSet`), and so
  are the equation `= 2` (a periodic family of
  `4*atan(IndexedRoot(...)) + 4*pi*k`) and the equation of the derivative
  on `[0, 4*pi]`: the sines and cosines of `q*x + c`, `c` a rational
  multiple of `pi`, are expanded, and the root isolation finds the roots
  of a rational function of sines and cosines exactly, through the
  half-angle substitution and the norm of a polynomial over a field of
  square roots (#32063 IT15).
- `rational_riccati((pi**2 - pi)/x**2, x)` finds `pi/x` and `(1 - pi)/x`:
  local exponents in the field of the constants are taken when the
  indicial polynomial factors over it (#32046 DR5).
- `riccati_ode` of an equation whose linear equation has a single
  hyperexponential solution gives the general solution with the
  unevaluated integral of the reduction of order when it has no closed
  form (`y' = y + 2*y**2 + c(x)` with the rational solution
  `-2*x - 2 - 1/(x - 2)` gave no solution after 274 s) (#32046 DR9).
- `integrate` of a series with an order term at 0 or at `oo`:
  `O(x**(n + 1))` for `O(x**n)` at 0 with `n > -1`,
  `O(x**(n + 1), (x, oo))` for `O(x**n, (x, oo))` with `n < -1`;
  unevaluated for any other order term (#32055 LO5).
- `docs/assumptions.md` describes the native engines (it still said that
  SymPy's `ask`, `refine`, SAT solver, `continuous_domain` and `solveset`
  did the work).

### Fixed (SymPy #32050, group D)

- `OrthogonalCoordinates.from_transformation` raises `ValueError` for a
  coordinate whose tangent vector is identically zero (`(u, v, 0)` in
  `u, v, w`: every operator gave `nan` or `zoo`) and for fewer Cartesian
  functions than coordinates; the constructor rejects a zero scale factor
  (VC14).
- `cone_point` raises `ValueError` for a form of determinant 0 (was
  `ZeroDivisionError`) (VI14), and decides the forms beyond Holzer's search
  by the Hilbert symbols and Lagrange's descent, ported from SymPy
  (`x**2 + y**2 = (1 + 10**-14)*z**2` was undecided) (VI10).
- `rational_parametrization` raises `ValueError` from a singular point of
  the quadric (it returned the constant point), checks the number of the
  parameters, and its default parameters `d_i` avoid the names of the
  unknowns (VI14, VI3).
- `integrate_by_ranges` gives `oo` or `-oo` for an integrand of one sign
  which is constant over an infinite range of a cell (the length of the
  line `x + y = 1` with `measure='hausdorff'` was left unevaluated), and
  leaves unevaluated a sum of infinities of both signs (VI6).
- `Metric.geodesic_equations` raises `ValueError` when the parameter is a
  coordinate or a symbol of the metric (the equations had `t(t)`).

### Fixed (SymPy #32051, group E)

- `sympify` of a string (the native parser, and SymPy's `parse_expr`
  behind the bridge for the rest): an imaginary literal is one number
  (`1/2j` was `I/2`, `2j**2` was `-2`, `2j!` was `2*factorial(I)`); `%`
  and `//` are read natively (`Mod`, `floor` of the quotient), so that under
  `evaluate(False)` `(x + x) % y` is `Mod(x + x, y)` (it was `Mod(2*x, y)`);
  repeated decimals are exact rationals (`1.5[0]` raised, `0.[3]` without
  evaluation was `0 + 0 + 1/3`); `evaluate(False)` reads with the native
  parser too (`-(-x)` was `x`, `x[0] = 5` was `5`, `x + x; y` was `x + x`,
  `'1\n2'` was `1`) and a chain of 500 terms is one `Add` (RecursionError);
  `sin(0, evaluate=False)` is read natively (`keyword argument repeated`
  without evaluation); `abs(x)` is `Abs(x)`, `max`/`min` are `Max`/`Min`
  and `pow(x, y)` is `x**y` (they were undefined functions named `abs`,
  `max`, `pow`), the other builtins called (`round(x)`) go to the bridge, and
  `id`, `sum` are symbols also without evaluation; behind the bridge the
  operand of `!` is the primary before it (`not pi!` was `factorial(False)`;
  `f(x)!`, `x.subs(x, 3)!`, `S.Half!`, `[3][0]!` are factorials), a
  `lambda` with a dict, slice or nested lambda in its body is refused
  (`lambda x: len({1: x})` was `Lambda(x, 2)`), statements are refused,
  matrix powers under `evaluate(False)` are refused (the scalar `Pow` of a
  `MatrixSymbol`), and any error of the evaluated code is a `SympifyError`
  (`AttributeError`, `NotImplementedError`, `RecursionError` escaped).
  New module `sympy_extras.interop.parsing` (`parse_with_sympy`). See
  docs/conventions.md, "Strings without evaluation, and Python's names".

### Fixed (SymPy #32046, group B)

- `solve_ode_system(..., ics=...)` applies initial and boundary
  conditions (new `apply_system_conditions`, `system_conditions` in
  `sympy_extras.solvers.ivp`): linear algebra with the cases of the
  parameters for families affine in their constants, the integrals made
  definite before the constants are solved for (SymPy's `dsolve` returns
  `x(0) = -1/2` for `x(0) = 0`, leaves constants or raises `NotAlgebraic`,
  DY1).
- `check_ode_system` checks every family of a list with several families
  (DY9: a wrong family after a right one passed), solves `Eq(2*x(t), ...)`
  for its function (DY16: `ValueError`), and answers `None` for a family
  which solves the system for `t > 0` only (DD10: `True`).
- `solve_ode` returns `[]` for an equation with the unknown at another
  argument (`y(1)`, `y(x - 1)`, `Subs(y', x, 0)`), which was taken for a
  constant (DD4); `pdsolve_lie` the same (DD5); the checkers substitute
  the solution at the other arguments. A derivative written as a `Subs` at
  `x` is done first (DD9: no solution).
- Initial conditions of nonlinear equations: the translates of a family by
  a period of the equation in `y` are tried (`y' = cos(y)**2`, `y(0) = pi`
  gives `pi + atan(x)`, was `[]`, DD17); an implicit solution with a hidden
  `log(0)` at the point is not used, and when the solution of the initial
  value problem is unique (Picard-Lindelöf) the constant or translated
  solution which satisfies the conditions is returned (`y' = y**2 - y - 1`,
  `y(0) = GoldenRatio` gave a relation with `log(0)` and
  `NotImplementedError` for `(1 + sqrt(5))/2`, DD18).

### Fixed (SymPy #32046, group A)

- `dsolve`: floats in an equation are the rational numbers they store,
  the solution written back with floats; `y'' + 2.0*y' + 1.0*y` has
  `C1*exp(-x) + C2*x*exp(-x)` (it had a family without `exp(-x)`, and the
  equations of order 3 and 4 had no solution; DH5).
- `dsolve`: the undetermined coefficients of a resonant right-hand side
  `exp(s*x)` with `s` a root written as `GoldenRatio`, `exp(2*I*pi/3)` or
  `1/(sqrt(2) - 1)` gave a division by a hidden zero; the zero is now
  proved and the term multiplied by `x` (DH11).
- `dsolve`: a product of factors gave the solutions of the factors it
  solved as the general solution; it is now `[]` unless every factor with
  a derivative is solved (DF8). The zeros of the factors without
  derivatives which are polynomials in `y` are solutions, not where the
  equation has a pole: `(x + y)*y'` has `y = -x` and `y = C1` (DF5, DF13).
- `dsolve`: an equation `M + N*y' = 0` which is exact after multiplying
  by a function of `x` or of `y` alone is solved
  (`cos(y)*y' + sin(y)/x + sin(x)`, which took minutes and gave nothing;
  DF1).
- `dsolve_lie`: an equation not linear in its leading derivative is solved
  branch by branch, `[]` unless every branch is solved: `y'**(3/2) + 1 = 0`
  has both families `C1 + x*(-1 -+ sqrt(3)*I)/2` (it had one; DF4).
- `dsolve_lie` (and so `solve_ode`): an integro-differential equation, with
  `y` inside an integral, gives `[]`; `y' = Integral(y, (x, 0, 1))` gave a
  relation taking the integral for a parameter (DF3).

### Added (ODE round, task OG)

- `series_solution` (new module `sympy_extras.solvers.series_ode`): the
  general solution of an ODE as a series at a point (a number, a
  parameter, `oo`, `-oo`) with its order term. Linear equations of any
  order, homogeneous or not: the Taylor series at ordinary points,
  Frobenius' method at regular singular points (exponents which coincide
  or differ by integers, logarithms where needed, a forcing term at an
  exponent), the formal series at irregular singular points
  (`complete=False`); the recurrence of the coefficients
  (`CoefficientRecurrence`) and, when it has two terms, the sum as
  hypergeometric functions expanded and checked numerically
  (`closed_form()`); cases for the isolated values of the parameters.
  Nonlinear equations: the Taylor series by the equation at ordinary
  points (one for each branch of the highest derivative), the power
  series solutions at singular points (Lane-Emden). Initial values.
  `classify_point` classifies a point. SymPy's power series hints drop
  terms, miss the logarithmic solutions, mistake the order of series in
  fractional powers and work at 0 for order 1 and 2 only.

### Added (ODE round, task OF)

- New module `sympy_extras.solvers.ode_systems` (native, face
  `ode_systems_sympy`): `solve_ode_system(equations, functions)` solves
  systems written as equations with SymPy's calling convention, which
  had no entry point: linear systems of any order and with any
  coefficients, not solved for the derivatives (row reduction of the
  leading matrix), differential-algebraic systems with variable
  coefficients (`x' = t*y, y = x`, which `dae_matrices` refused);
  nonlinear systems by strongly connected components (triangular systems,
  constants named apart), planar autonomous systems in polar coordinates
  or by their orbits and a quadrature (Duffing, the pendulum, Kepler's
  radial equation), first integrals (Lotka–Volterra) and the rigid body
  by its polynomial first integrals. The result is always a list of
  families; `[]` for a dependent system. New `check_ode_system` and
  `polynomial_first_integrals`.
- `dsolve_system` gives a real fundamental matrix and particular solution
  for a real system: `cos(t), sin(t)` where it gave `exp(I*t),
  exp(-I*t)` (also for parameters, `exp(I*k*t)`, and for Euler systems,
  `cos(log(t))`), and no `RootSum` of complex exponentials in the
  particular solution of `[[0, 1], [-1, 0]]` forced by `tan(t)`.
- `dsolve_system` solves systems whose coefficients are not rational
  functions, which raised `ValueError`: block triangular systems
  (`[[cos(t), 0], [1, 1]]`), and matrices commuting with their
  antiderivative (`[[0, cos(t)], [-cos(t), 0]]` gives `cos(sin(t))`,
  `sin(sin(t))`); `LinearSystemSolution.reduction` is then `None`.

### Added (ODE round, task OE)

- `solve_ode(ode, y, ics=...)` (and its SymPy face) solves initial and
  boundary value problems, with the conditions in the format of SymPy's
  `dsolve`: `{y(0): 1, y(x).diff(x).subs(x, 0): 0}`, at finite points or at
  `oo`; before, there was no way to give conditions. The new module
  `sympy_extras.solvers.ivp` (`apply_conditions`, `initial_conditions`,
  `Condition`) solves for the constants:
  - by linear algebra with the cases of the parameters when the solution
    is affine in its constants: the eigenvalues of `y'' + k**2*y = 0`,
    `y(0) = y(pi) = 0` are the case `Contains(k, Integers)` with the
    solutions `C1*sin(k*x)`, a case without solution is `nan`, and the
    constants left free stay;
  - at points where the solution is not defined and at infinity by limits
    (divergent parts compared by their orders of growth, periodic parts
    at infinity): `x*y' + y = cos(x)` with `y(0) = 1` is `sin(x)/x`, and
    with `y(0) = 2` has no solution (SymPy's `dsolve` gives `sin(x)/x`);
    `y'' + y = 0` with `y(oo) = 0` is `0` (SymPy: `C2*(cos(x) - sin(x))`);
  - for nonlinear solutions by the native `solve_system`, with several
    solutions when there are several, implicit solutions kept implicit,
    and the limits of a family and the constant solutions when no member
    fits (`y' = y**2`, `y(0) = 0`: `0`);
  - every case is checked against the conditions at a value of the
    parameters inside it; `NotImplementedError` when they cannot be
    applied.

### Added (ODE round, task OC)

- Linear ODEs with discontinuous or distributional right-hand sides:
  `Heaviside`, `DiracDelta` and its derivatives, `sign`, `Abs`, `Min`,
  `Max` and `Piecewise` with conditions in `x` (nested too:
  `Max(1 - Abs(x), 0)`). The quadratures of variation of parameters
  integrate them in the sense of distributions (new module
  `sympy_extras.solvers.distributional`: `step_form`, `StepForm`,
  `step_antiderivative`, `in_family`, `distributional_check`), so that
  `solve_ode` and `dsolve` give the solution on the whole line, Green's
  function for a delta (`y'' + y = DiracDelta(x - 1)` gives `sin(x -
  1)*Heaviside(x - 1)`), written in the family of the right-hand side:
  `y' = sign(x)` gives `C1 + Abs(x)`, `y' = Abs(x)` gives `C1 +
  x*Abs(x)/2`, `y'' - y = Abs(x)` has `sinh(Abs(x)) - Abs(x)`. These were
  unevaluated `Integral`s, or no solution for a `Heaviside` (47 equations
  of the round's probe: 4 solved before and 5 wrong, 47 solved after).
- Fixed: wrong solutions of equations with a `Piecewise` right-hand side,
  which jumped where the equation does not allow it (`y' + y =
  Piecewise((1, x < 1), (0, True))` gave `C1*exp(-x) + Piecewise((1, x <
  1), (0, True))`, and the same for second order equations):
  `check_ode_solution` checks a solution of an equation with steps across
  the jumps (the deltas of its derivatives), and `piecewise_fold` no
  longer takes a `Piecewise` out of an `Integral` of its variable (SymPy
  does, also out of a definite integral, whose value it changes).
- New module `sympy_extras.solvers.laplace_ode`: `dsolve_laplace`,
  `dsolve_laplace_system` (the Laplace transform method for linear
  equations and normal systems with constant coefficients, initial values
  at `0-`, the solution on `t > 0`), `laplace_transform_steps` (the
  transform of a right-hand side with steps as `sum exp(-a*s)*R_a(s)`),
  `inverse_laplace_rational`.
- The conventions (a real `x`, the family of the answer, the initial
  values at `0-`, `piecewise_fold` and bound variables) are in
  docs/conventions.md.

### Added (ODE round, task OA)

- `solve_ode` makes the implicit solutions of first order equations
  explicit when every branch solves the equation wherever it is real
  (new module `solvers.implicit_forms`): `y' = cos(y)**2` gives
  `atan(C1 + x)` (was `tan(y) = C1 + x`), `y' = 1 + y**2` gives `tan(C1 +
  x)`, `y' = y/(x*(1 + y))` both real branches of `LambertW(C1*x)`, the
  Riccati `y' = exp(-x)*y**2 + y + exp(x)` gives `exp(x)*tan(C1 + x)`, the
  homogeneous `x*y' = y + x*tan(y/x)` gives `x*asin(C1*x)` and `x*(pi -
  asin(C1*x))`. `asin(y) = C1 + x` from `y' = sqrt(1 - y**2)` stays
  implicit (`sin(C1 + x)` solves it only where `cos(C1 + x) >= 0`); see
  docs/conventions.md, "Implicit solutions made explicit".
- First order equations of higher degree in `y'`
  (`solvers.first_order.higher_degree_ode`): Clairaut's equation with its
  envelope (`clairaut_ode`; `y = x*y' + y'**2` gives `-x**2/4` besides the
  lines), d'Alembert-Lagrange equations as relations through the branches
  of `y'` with the lines `y = p0*x + G(p0)` (`dalembert_ode`; nothing was
  returned for `y = x*y'**2 + y'`), equations solvable for `y` or for `x`
  (`solvable_for_y_ode`, `solvable_for_x_ode`), and the singular
  solutions of the `p`-discriminant (`singular_solutions`: `y = 0` for
  `y'**2 = 4*y`, `y = 4*x**3/27` for `y'**3 - 4*x*y*y' + 8*y**2 = 0`).
- Bernoulli's equation with a fractional power is solved as the relation
  `y**(1 - n) = v` (`bernoulli_relation`; `y' + y = x*sqrt(y)` had no
  solution, as `y = v**2` holds only where `v >= 0`), and Riccati
  equations whose coefficients are rational in `exp(k*x)`, `sin(x)`,
  `cos(x)`, `tan(x)`, `log(x)` or `x**(1/q)` after division by its
  derivative (`riccati_by_substitution`: `y' + y**2*sin(x) =
  2*sin(x)/cos(x)**2` had no solution).

### Fixed (ODE round, task OA)

- The homogeneous `x*y' = y + sqrt(x**2 + y**2)` solution did not solve
  the equation at `x < 0` (`log(x)` of a negative `x`, multiplied by the
  sign of `x`, in the inversion of `dsolve`'s homogeneous hint).
- An implicit solution made explicit on the principal branch of
  `LambertW` alone, when the branch -1 was real at too few sample points
  to be checked, lost a family: `y + (x*log(y/x) - 2*x)*y' = 0` now has
  both branches (sympy/sympy#31275 V246), and a relation whose branch -1
  cannot be checked stays implicit. `solve_ode(..., explicit=False)`
  keeps the relations; `solve_ode_system` uses it for its orbits, so the
  Lotka–Volterra system has its first integral again instead of two
  LambertW families with a quadrature.

### Added (ODE round, task OD)

- `solve_ode` checks solutions with `hyper`, `meijerg`, Bessel,
  Whittaker, parabolic cylinder, orthogonal polynomial and complete
  elliptic functions through their own differential equations (the new
  `solvers.special_check`, called by `ode._checkodesol`): the solutions
  of Kummer's, Hermite's, Laguerre's, Gauss's, Gegenbauer's and Jacobi's
  equations were found by `dsolve_linear` and then dropped, unproved.
- `special_solutions` solves the general Legendre equation
  (`legendre(n, x)` and a `2F1` at infinity, of the other exponent there
  at `n = -1, -3/2, -2, ...`, where the first is undefined or the
  polynomial `legendre(n, x)`; it gave one solution), the
  equations of the complete elliptic integrals (`elliptic_k(x**2)`,
  `elliptic_k(1 - x**2)`, `elliptic_e(x**2)` and `K' - E'`; nothing
  before), Riemann's equation at any three points with a logarithmic
  point (the second solution at another point), an invariant symmetric
  about a point by `x -> (x - c)**2`, and the Whittaker equations with
  `2*mu` an integer (Kummer's with an integer `b`, Laguerre's, Coulomb's)
  with Whittaker's `W` as a Meijer G-function (`whittaker_w`) and the
  lattice of the other parameter as a case. Solutions are written with
  `hermite`, `legendre`, `assoc_legendre`, `chebyshevt`, `chebyshevu`,
  `gegenbauer`, `jacobi` and the elliptic integrals where they are such,
  preferred to Kovacic's Liouvillian forms; powers of `c - x` at the
  positive singular points, without `(x**2)**(3/4)/sqrt(x)` or `exp(-b*log(x)/2)`.
  The probe of 57 equations went from 24 solved to 57, none wrong.
- `dsolve_linear`: the second solution from a polynomial one comes from
  Hermite's reduction at its zeros (`(-x**2 + 8*x - 11)*exp(x) + (x**3 -
  9*x**2 + 18*x - 6)*Ei(x)` for Laguerre's equation of index 3, which
  took 190 s and gave `Ei` at the roots of the polynomial); two conjugate
  complex solutions of a real equation become `cos` and `sin` forms.
  See [the conventions](docs/conventions.md#special-function-solutions-of-linear-equations-ode-round-task-od).

### Added (ODE round, task OB)

- New module `sympy_extras.solvers.nonlinear_ode`: nonlinear equations of
  order two and more reduced by their form, tried by `solve_ode` after the
  first order solvers and before the point symmetries: the dependent
  variable missing (`p = y^(k)`); exact equations and integrating factors
  (the first integral built from the top derivative down,
  `total_antiderivative`; the multipliers `1/x, 1/x**2, x, 1/y**2,
  1/y'**2, ...` and the factors `mu(x, y)`, `mu(y')` of `second_order`,
  which cover Liouville's equations); the independent variable missing
  (`y' = p(y)` and the quadrature, inverted when the native `solve` can);
  the inversion `x = 1/t, y = u/t` when it makes the equation autonomous
  (`y'' = A*x**n*y**m` with `n + m + 3 = 0`); and scaling symmetries
  (`scaling_symmetry`: equidimensional equations, equations homogeneous in
  `y`, Emden–Fowler and Lane–Emden equations, `y -> y + c*log(x)` with
  `exp(y)`). `dsolve_nonlinear` runs them alone.
- `y*y'' + y'^2 - 1`, `y'' - y'^2 - 1`, `y*y''' + 3*y'*y''`, `y''' -
  y''^2`, the catenary `y*y'' - y'^2 - 1`, the circles `y'' = (1 +
  y'^2)**(3/2)` and Lane–Emden of index 5 had no solution; `y'' - y*y'`,
  `y'' = exp(y)`, `x**2*y'' + x*y' + x*y*y'` and others had an implicit
  `Piecewise` of logarithms and now have an explicit solution; `y'' =
  2*y**3`, `y'' = 6*y**2`, `y'' = y**2/x**5` and `y'' = y**3/x**6` get
  their implicit solution with an elliptic integral instead of running for
  more than 400 seconds. In the probe of the round (63 nonlinear equations
  of order two to four, `probe_OB.py` in the drafts of the round, each
  solution substituted at random points): 26 explicit solutions before, 50
  after; 4 runs over 400 seconds before, none after; none wrong before or
  after.
- A constant of an explicit solution which occurs in a root of constants
  alone (`sqrt(-1/C1)`) is renamed `-C1`, `C1**2` or `-C1**2`, one which
  occurs in exponentials only `log(C1)`, when the solution is shorter so
  (`docs/conventions.md`).

### Fixed (SymPy #32061, group I)

- `Poly.sqf_list` over `QQ[a]` gives factors whose product is the
  polynomial: the factors over `ZZ[a]` and the denominators in the constant
  (`Poly((x + 1)*(x - y)**2/2, x)`: `(1/2, [(x + 1, 1), (x - y, 2)])`, was
  `(1, [(x/2 + 1/2, 1), (x - y, 2)])`, half of it) (FZ1).
- `sqf_list` and `sqf` of a product split off a factor shared by two
  arguments: `(x**2 - 1)*(x - 1)` gives `(x + 1)*(x - 1)**2`, was the
  single factor `x**3 - x**2 - x + 1` of multiplicity 1 (FZ5); bases are
  merged only for an integer multiplicity: `sqf(sqrt(x - 1)*sqrt(x - 2))`
  is `sqrt(x - 2)*sqrt(x - 1)`, was `sqrt((x - 2)*(x - 1))`, wrong for
  `x < 1` (FZ2).
- `factor` of `(x - 131)*(x**2 - 2*x + y**2 + 2)` and similar products
  raised `RecursionError`: Wang's lifting prime keeps the univariate images
  of the factors coprime and of their degrees, and the points of a failed
  lifting are not tried again (FZ6).
- The heuristic gcd over `ZZ` has a positive leading coefficient in every
  order of the arguments (`gcd(-h, h*(x + 1))` was `-h`) (FE7).
- `gcd_list([a])` and `lcm_list([a])` are normalised as `gcd(a, a)`:
  `gcd_list([-2])` is 2, was -2 (FE8).
- `dup_count_real_roots(f, inf, sup)` is 0 for `inf >= sup` (an empty
  interval), was minus a count (FR6).
- `rootof` of a composite polynomial gives the root in the form of `rootof`
  of its irreducible factor: `4*CRootOf(x**4 - 2*x**2 + 5, 0)`, was
  `CRootOf(x**4 - 32*x**2 + 1280, 0)`, so that `all_roots((x**2 +
  1)*(x**2 + 4), radicals=False)` now ends with `2*CRootOf(x**2 + 1, k)`
  where SymPy has `CRootOf(x**2 + 4, k)` (FR19).

### Fixed (SymPy #32063, group J)

- Over the reals a relation holds only where its sides are defined, also
  when terms cancel in their difference or a side is infinite:
  `solve(1/x < 1 + 1/x, x)`, `2/x + 1 > 2/x`, `log(x) < log(x) + 1`,
  `1/(x - sqrt(2)) > 1/(x - sqrt(2)) - 1` and `tan(x) < oo` were all the
  real numbers (now the reals without the pole, `(0, oo)`, the reals
  without `cos(x) = 0`), `sqrt(x) + x > sqrt(x) - 1` was `(-1, oo)` in
  `solve` and `solveset` (now `[0, oo)`), `solve_inequality` gave `True`.
  New `sympy_extras.solvers.domainrule.lost_conditions`; the domain rule,
  `solveset` and `solve_inequality` write those conditions beside the
  relation (IT2, IA11, IT13).
- The CAD (`solution_set`, `quantifier_elimination`, ...) and
  `assumptions.facts.to_polynomial` require polynomial sides, not only a
  polynomial difference: `solution_set(x*(1/x + 1) > 0, x)` was
  `(-1, oo)`, with the pole; it raises `PolynomialError` now (IT2).
- `solve_inequality` divides by the coefficient of the unknown only when
  its sign is known: `x/y**2 > 1` was `x < y**2` and `p*x > 1` for an
  `extended_positive` `p` was `x < 1/p` (reversed); they are returned
  unsolved. A lost denominator whose root is undecided stays excluded:
  `x*(y/x - 1) < 0` is `(x > y) & Ne(x, 0)` (was `x > y`) (IA1, IA5).
- The numerical checks of the definite integrals take the values of an
  `extended_positive` (negative, ...) parameter positive (negative, ...):
  the integral of `Piecewise((1, p*x > 1), (0, True))` over `(0, 5)` was
  `0`; it is `Piecewise((0, 1/p >= 5), (Integral(...), True))` (IA1).
- `solve` accepts a `Poly` (native and SymPy face), equated to zero, beside
  relations in either order; it raised `TypeError` (IA10).

### Fixed (after the summation round)

- The sum of a rational function with two complex poles from a start far
  from them ends at once: `1/(k**2 + 1)` from `k = 1000` took 15 s, from
  `k = 10**5` it had no end.

### Summation round, task SC

- `Sum.doit` and `summation` sum the series of harmonic numbers and
  polygamma functions (Euler sums) in zeta values, through the new
  `sympy_extras.concrete.eulersums.harmonic_series` (registered in
  `concrete._sum_methods`): a summand of degree at most two in
  `harmonic(k + a, p)` and `polygamma(m, k + a)` times a rational function
  of `k` with integer poles, with the weight `1`, `(-1)**k`, `w**k` or
  `w**k/k!`. `Sum(harmonic(k)/k**s, (k, 1, oo))` for every `s >= 2`
  (Euler's formula), `harmonic(k)/(k*(k + 1))` is `pi**2/6`,
  `harmonic(k)**2/k**2` is `17*pi**4/360`, `polygamma(2, k)` is
  `-pi**2/3`, `(-1)**(k + 1)*harmonic(k)/k` is `pi**2/12 - log(2)**2/2`,
  `harmonic(k)*x**k` is `-log(1 - x)/(1 - x)` on `Abs(x) < 1` and
  `harmonic(k)/k!` is `E*(EulerGamma - Ei(-1))`; these stayed
  unevaluated.
- New functions in `eulersums`: `zeta_ones(q, r)` (the multiple zeta
  values `zeta(q, 1, ..., 1)` by Drinfeld's generating function),
  `quadratic_euler_sum(q)` (`Sum(harmonic(n)**2/n**q)`),
  `alternating_euler_sum(p, q)` (a table of the alternating sums with
  closed forms), `euler_series_method`.
- New module `sympy_extras.concrete.zetasums`: `zeta_value_series` sums
  `c(k)*zeta(a*k + b)` by exchanging the sums, so that `Sum(zeta(k) - 1,
  (k, 2, oo))` is 1, `Sum(zeta(2*k) - 1, (k, 1, oo))` is 3/4 and
  `Sum((-1)**k*(zeta(k) - 1), (k, 2, oo))` is 1/2.
- The behaviour on the circle `Abs(w) = 1`, at `w = 0` and for series
  whose parts diverge separately is in docs/conventions.md (*Euler sums
  and series of zeta values*).

### Summation round, task SE

- `sum_recurrence(f, (k, a, b))` (`concrete/creative.py`): the recurrence
  of a definite sum which has no closed form, with the first values which
  determine the sum through it, as the pair `(recurrence, initial)`: the
  Franel numbers `Sum(binomial(n, k)**3, (k, 0, n))`, the central Delannoy
  numbers, the Apéry numbers `Sum(binomial(n, k)**2*binomial(n + k,
  k)**2, (k, 0, n))`, sums with parameters (`binomial(n, k)**2*x**k`).
  The recurrence holds for `n >= 0` as it is written and is checked
  against the sums; `holonomic_sequence(recurrence, S(n),
  list(initial.values()))` makes it a `HolonomicSequence`, and
  `homogeneous=True` removes a hypergeometric right-hand side. An inner
  sum with a closed form is allowed: the sum over `k <= n` of
  `binomial(n, k)*Sum(binomial(k, j)**2, (j, 0, k))` gets
  `(n + 2)*S(n + 2) - 3*(2*n + 3)*S(n + 1) + 5*(n + 1)*S(n) = 0`.
- Multiple sums (`concrete/multisums.py`, tried first by `Sum.doit`): a
  double sum whose given order leaves a sum is summed in the exchanged
  order (limits with slopes -1, 0, 1, no reversed range), and a symmetric
  summand over a triangle as half the square and the diagonal:
  `Sum(binomial(n, j), (j, 0, k), (k, 0, n))` is `2**n*(n + 2)/2` and
  `Sum(binomial(n, j)*binomial(n, k), (j, 0, k), (k, 0, n))` is `(4**n +
  binomial(2*n, n))/2`. A `Piecewise` with conditions in the index, as an
  inner sum leaves it, is summed: `Sum(Sum(binomial(n, k)*binomial(k,
  j)*(-1)**j, (j, 0, k)), (k, 0, n))` is `1` (it stayed
  `Sum(Piecewise((1, Eq(k, 0)), (0, True)), (k, 0, n))`), and the sums of
  `binomial(n, k)*binomial(n - k, j)` over `j <= n - k` and `k <= n` are
  `3**n`.
- `wz_prove` proves identities with parameters: the WZ identity is
  checked through the rational shift quotients (the powers `x**k` and
  `(1 + x)**n` were not combined, and `binomial(n, k)*x**k` summing to
  `(1 + x)**n` was not proved), the base case is summed with terms which
  are expressions in the parameters (`(-1)**k*binomial(n, k)/(k + a)` had
  no base case), and the sums at `n0 + 1` and `n0 + 2` are compared too
  (`False` when they differ). A base case whose support is not found is
  no longer summed over its first 400 terms only.
- `definite_sum` gives the cases of the joint points of a parameter and
  the limit and of the zero bases of powers in the limit, as
  `zeilberger_sum` does, and writes quotients of gamma functions as rising
  factorials: the sum of `(-1)**k*binomial(n, k)/binomial(a + k, k)` was
  `a/(a + n)`, 0 at `a = 0`, `n = 0` where the sum is 1; that of
  `k*x**k*binomial(n, k)` was `nan` at `x = -1`, `n = 0`; that of
  `(-1)**k*binomial(a, k)` was `nan` at every negative integer `a`.

### Summation round, task SF

- `Sum.doit` sums q-hypergeometric terms (the new module
  `concrete/qsums.py`, registered in `concrete/_sum_methods.py`): finite
  sums by q-Gosper and by q-Zeilberger with a recurrence of order one,
  solved as a product of q-Pochhammer symbols (the finite q-binomial
  theorem, the two q-Chu–Vandermonde sums, the q-Pfaff–Saalschütz sum,
  `sum [n, k]**2 q**(k**2) = [2n, n]`, the q-Vandermonde sum in q-binomial
  coefficients, the q-hockey stick, `sum (-1)**k [n, k] q**(k*(k - 1)/2)`);
  infinite sums by the q-binomial theorem, Euler's two identities, the
  q-Gauss, q-Kummer (Bailey–Daum) and `1phi1(a; c; q, c/a)` sums and the
  Rogers–Ramanujan identities, as `Piecewise((value, condition), (Sum,
  True))`. Every closed form is checked against the sums of its terms.
- `QPochhammer` has numerical values: the infinite product for `|q| < 1`
  and the lengths which are not integers.
- `qzeilberger` found no recurrence for terms with `q**n` and `q**(n - 1)`
  (the sum of the squares of the q-binomial coefficients times
  `q**(k**2)`), and refused the power `(c*q**n/b)**k` of the second
  q-Chu–Vandermonde sum and q-Pochhammer symbols whose first argument is
  shifted by a power of `q` (`(a*q; q)_k` against `(a; q)_k`).

### Summation round, task SB

- `Sum.doit` evaluates sums with harmonic numbers, and sums or products
  with the index in their limits, by Karr's algorithm
  (`concrete.karr.difference_field_sum`, registered in
  `concrete._sum_methods`): `Sum(harmonic(k), (k, 1, n))`,
  `Sum(harmonic(k)/k, (k, 1, n))` (`(harmonic(n)**2 + harmonic(n, 2))/2`),
  `Sum(harmonic(k)**2, ...)`, `Sum(harmonic(k)*harmonic(k, 2), ...)` and
  products with rational functions stayed unevaluated although `karr_sum`
  found them. A summand depending on a limit goes to creative telescoping:
  `Sum(binomial(n, k)*harmonic(k), (k, 0, n))` is `2**n*(harmonic(n) -
  Sum(1/(j*2**j), (j, 1, n)))`, `Sum((-1)**k*binomial(n, k)*harmonic(k),
  (k, 0, n))` is `-1/n` with the cases `n = 0` and `n = -1`, the empty
  sum, where the closed form is not 0. Every value is compared with the
  sum term by term at seven values of the limits.
- New sums of a simpler summand (Schneider's reduction of the depth):
  `PiSigmaField.reduce(f)` gives `(g, h)` with `f = sigma(g) - g + h` and
  `h` free of the top sum, `PiSigmaTower.sum_depth` the nesting depth of
  the sums, and `karr_sum(..., new_sums=True)` the sum as `g(b + 1) - g(a)`
  plus the sum of `h`, a closed form or a `Sum` over a new index `j`:
  `Sum(2**k*harmonic(k), (k, 1, n))` is `2*2**n*harmonic(n) -
  Sum(2**j/j, (j, 1, n))` (also `harmonic(k)/2**k`, `3**k*harmonic(k, 2)`,
  `k*factorial(k)*harmonic(k)`); `Sum.doit` uses it. A reduction which
  does not lower the depth is refused (`harmonic(k)/k**2` stays).
- Powers and harmonic numbers of a symbolic or fractional order times
  polynomials: `Sum(harmonic(k, r), (k, 1, n))` is `(n + 1)*harmonic(n, r)
  - harmonic(n, r - 1)`, `Sum(k**(-r), (k, 1, n))` is `harmonic(n, r)`,
  `Sum(1/sqrt(k), (k, 1, n))` is `harmonic(n, 1/2)` (not `sqrt(k)`, whose
  sums over the reversed ranges are not `harmonic(n, -1/2)`).
- `concrete.karr.summation` of a harmonic sum has the case of the empty
  sum at `n = -1` now (`harmonic(-1)` is undefined), as `Sum.doit` does.
- With a symbol in both limits, the values of one limit at which the
  closed form is undefined whatever the other get cases:
  `Sum(harmonic(k), (k, m, n)).doit()` has `-m*harmonic(m) + m` at
  `n = -1` and `0` at the empty ranges `n = m - 1`.

### Summation round, task SD

- The closed forms of the hypergeometric method of summation are written
  with factorials and binomials where their arguments are integers known
  to be nonnegative (`sympy_extras.concrete.presentation.combinatorial_form`,
  new): `Sum(binomial(n, k)**2, (k, 0, n))` is `binomial(2*n, n)` (was
  `gamma(2*n + 1)/gamma(n + 1)**2`), the alternating cubes of Dixon
  `(-1)**n*factorial(3*n)/factorial(n)**3`; a gamma function whose
  argument may be a pole stays.
- Vandermonde's sum `Sum(binomial(n, k)*binomial(m, n - k), (k, 0, n))` is
  `binomial(m + n, n)` for every nonnegative `m` (it was a sum for
  `m < n`: the series from `k = 0` has a lower parameter `m - n + 1`
  which is a nonpositive integer there, the first terms being 0); a sum
  of an integer number of terms whose series has a condition is summed in
  the reverse order too, and that closed form is taken when it holds for
  all the parameters.
- Terminating `2F1` at 1 where Gauss's formula is undefined: the
  Chu–Vandermonde quotient (`hyperexpand`); `Sum((-1)**k*binomial(n,
  k)*binomial(n + k, k), (k, 0, n))` is `(-1)**n`, and a series which ends
  at the upper limit is the sum whatever the terms beyond:
  `Sum(binomial(n, k)**2/binomial(2*n, 2*k), (k, 0, n))` is
  `4**n/binomial(2*n, n)` (both were left unevaluated).
- `hyperexpand` knows `3F2(1, 1, 1; 3/2, 2; z) = asin(sqrt(z))**2/z` and its
  contiguous functions: `Sum(1/(k**2*binomial(2*k, k)), (k, 1, oo))` is
  `pi**2/18` (was `hyper((1, 1, 1), (3/2, 2), 1/4)/2`), the alternating
  one `-2*asinh(1/2)**2`.
- Terms with a power `c**k` and rising factorials of symbols were not
  hypergeometric (`is_hypergeometric` was `False`): the sums of Gauss's
  second theorem and of Bailey's are evaluated (SymPy's `hypersimp` has
  the same bug).
- `hyper` of a terminating series with rational parameters and argument
  is its rational value: `Sum(binomial(n, k)**3, (k, 0, n))`, which stays
  `hyper((-n, -n, -n), (1, 1), -1)`, is 56 at `n = 3` (SymPy keeps the
  function until `hyperexpand`; the node `Hyper` does too).

### Fixed

- Operations of two `Poly` in different generators unify their domains:
  `Poly(x + 1, x)*Poly(a*y + 1, y)` lost the coefficient `a` (and
  `Poly(x, x) + Poly(pi*y, y)` the `pi`), and raised `CoercionFailed` with
  algebraic numbers.
- `diophantine_system` lost the solutions of a system with an equation which
  the others imply once every unknown is known: `[x - 1, x**2 - 1]` had none.
- Exponential Diophantine equations with a negative base: an unknown which
  the split by the parity leaves free had the value 0 only
  (`(-1)**x + 2**y - z**2 - 1 = 0`) or raised `ValueError`
  (`(-1)**x + y**2 - 1 = 0`), now it has a parameter `n1`; `(-2)**x = x**2`
  lost 2 and 4.
- The Risch algorithm takes the exponentials, logarithms and powers of the
  integrand in a fixed order: the antiderivative of `1/cosh(x)` was
  `2*atan(exp(x))` or `-2*atan(exp(-x))` from one run to another. The
  inverse functions too: the antiderivative of `acos(-x)*asin(x)` was
  collected in `asin(x)` or expanded.

### Fixed (known bugs, batch 30)

- `definite_integral(atan(1/(x - c)), (x, 0, 1))` for a positive `c` has
  its value on `0 < c < 1` too (`c*atan(c) - c*atan(c - 1) - log(c**2 +
  1)/2 + log(c**2 - 2*c + 2)/2 - atan(1/(c - 1)) - pi*c`, 0 at `c = 1/2`):
  `assumptions.limits.limit` at a symbolic point `c` takes the limit of
  `f(x + c)` at 0, so that the assumptions on `c` are used; the one-sided
  limits of the antiderivative at its jump were unevaluated.
- A plain symbol may stand for a tuple: `PowerSet(FiniteSet(Tuple(1, 2),
  Tuple(3, 4))).contains(FiniteSet(x))` is left open (it was `False`), and
  so are the membership of a symbol in a set of points, in a product of
  sets and in a `ConditionSet` of points over them, and the subsets of a
  set of points with such a symbol. A symbol declared `real` or `complex`
  is still no point.
- `Sum(rf(1/2, k)/factorial(k + 1), (k, 0, n)).doit()` is 2 for `n <= -2`
  (Karr's reversed sums, whose terms vanish below `k = -1`); it had no value
  at `n <= -4`. Every sum whose terms are seen to vanish from an index down
  gets that constant case.
- `definite_integral(sin(a*sqrt(x**2 + b**2))/sqrt(x**2 + b**2), (x, 0,
  oo), [a > 0, b > 0])` is `pi*besselj(0, a*b)/2` (and the cosine
  `-pi*bessely(0, a*b)/2`): the theorems on G-functions read the
  statements through dummies with the assumptions they imply, and a sum of
  hypergeometric functions of one argument which is one series is
  combined and expanded (`marichev.combined_hypergeometric`); it was
  unevaluated, or a sum of two `1F2`.
- `Sum.doit` tries creative telescoping last (the new method
  `zeilberger.creative_telescoping_sum`, registered in
  `concrete._sum_methods`): a recurrence of order at most 2 from
  Zeilberger's algorithm solved in closed form, within a tenth of the time
  limit, the closed form compared with the sums of the terms at `n = 0, ...,
  10`. `Sum(rf(a, k)*rf(b, n - k)*binomial(n, k), (k, 0, n)).doit()` is
  `RisingFactorial(a + b, n)`, and its variants with `k` as a factor,
  `1/(k!*(n - k)!)` or `2*n` in place of `n` have their closed forms; they
  stayed unevaluated.
- The q-Dixon sum `Sum((-1)**k*q**(k*(3*k + 1)/2)*qbinomial(2*n, n + k,
  q)**3, (k, -n, n)).doit()` is `QPochhammer(q, q, 3*n)/QPochhammer(q, q,
  n)**3` (also from 0 to `2*n`): when the q-Zeilberger algorithm finds no
  recurrence for the term, `q_sum` tries the half sum of the term and of
  the term at the reflected index (Paule's creative symmetrizing), which
  has one of order 1; a lower limit `-n` is moved to 0. `q_product`
  takes geometric factors `1 + r*q**n + (r*q**n)**2 + ...`, and the
  triples `(c; q**3)_n (c*q; q**3)_n (c*q**2; q**3)_n` are written
  `(c; q)_{3n}`. The sum had no closed form.
- Gosper's normal form takes its dispersion set from the irreducible
  factors of the two polynomials instead of a resultant in a shift
  variable: the symbolic Pfaff–Saalschütz sum `Sum(rf(-n, k)*rf(a, k)*rf(b,
  k)/(k!*rf(c, k)*rf(1 + a + b - c - n, k)), (k, 0, n)).doit()` went from
  116 s to 29 s on a loaded machine, with the same result. So does the
  q-normal form of the q-Gosper and q-Zeilberger algorithms (the gcds of
  `a(Q)` and `b(q**j*Q)` only at the shifts `j` the factors give): the
  q-Pfaff–Saalschütz sum went from 15 s to 7 s in `Sum.doit`, 4.3 s to 2.4
  s in `qzeilberger_sum`.

### Fixed (known bugs, batch 29)

- The closed form of a sum over its range was taken below it whatever the
  terms of the reversed ranges: `Sum((-1)**k*binomial(n, k)/(k + 1), (k, 0,
  n)).doit()` was `-1` at `n = -2`, where the term at `k = -1` is `0/0`.
  For an integer symbol `n` the closed form is now kept down to the first
  undefined term (`Piecewise((0, Eq(n, -1)), (1/(n + 1), n >= -1), (Sum(...),
  True))`), for every method of `eval_sum`.
- `hyperexpand` writes `G^{2,0}_{1,3}(z | rho + 1/2; rho, rho; rho + 1/2)`
  with Bessel's `Y_0` and `Y_1`, and the members reached by the shifts
  (`Y_n`): `definite_integral(cos(a*sqrt(x**2 + b**2))/sqrt(x**2 + b**2),
  (x, 0, oo))` is `-pi*bessely(0, a*b)/2`; it was a G-function.
- `summation` drops a case whose value the branches after it are shown to
  have at its point: the q-Chu–Vandermonde sum had four cases at `c = 0`,
  `n = 1, 2` equal to the general branch.
- The finite sums of tribonacci numbers and of Fibonacci and tribonacci
  polynomials are given by `summation` (`summation(tribonacci(k), (k, 0,
  n))` is `-tribonacci(n + 1)/2 + tribonacci(n + 3)/2 - 1/2`): the checks
  below the range read a term which raises `ValueError` as undefined
  instead of vetoing the sum.
- `hyperexpand(G, allow_hyper=True)` of a Meijer G-function at 1 without a
  closed form no longer gives Slater's sum of `3F2(1)` whose series diverge
  (`nan` as a number): a result with a series divergent at its argument is
  refused and the G-function stays.
- Hypergeometric sums with a condition no longer sum the series of the
  reversed terms when the conditions which need no series already rule them
  out, and `hyperexpand` no longer compares numerically two expansions of a
  `hyper` which are the same expression: the test of the sums of
  `z**k*p(k)*binomial(n, k)` went from about 450 s to 330 s on a loaded
  machine (395 s before the summation round), with the same results.

### Fixed (known bugs, batch 28)

- `hyperexpand(hyper([2/3], [5/3], -x**6))` is
  `2*lowergamma(2/3, x**6)/(3*(x**6)**(2/3))`, right for every complex `x`;
  it had `x**(-4)`, right for `|arg(x)| < pi/6` only. The expansion at the
  whole argument keeps its numerical factor, and the check of a branched
  expansion samples every sector of the plane.
- Meijer G-functions with `p = q` and `c* > 0` have their value at 1, the
  singular point, where SymPy and mpmath give `nan`: the limit from inside,
  or one `3F2` at 1 for `G^{2,3}_{3,3}` and `G^{3,2}_{3,3}`, checked
  numerically. `meijerint_definite(elliptic_k(-x**2)/(1 + x**2), x, 0, oo)`
  is `2*Catalan` and that of `atan(x)/(x*(1 + x**2))` is `pi*log(2)/2`; they
  were G-functions at 1. `hyperexpand` knows the three `3F2` at 1 of
  `4*Catalan/pi`, `2*Catalan` and `pi*log(2)/2`.
- The values of `meijerint_definite` have no polar number on the principal
  sheet inside a branched function: `cos(x**2)*besselj(0, x)` over `(0, oo)`
  had `besseli(1/2, exp_polar(I*pi/2)/8)`.
- The Meijer G table has `Heaviside(1 - c*x)` for `c != 1`: the integrals of
  `Heaviside(1 - 2*x)*besselj(0, x)` and `Heaviside(1 - x/2)*besselj(0, x)`
  over `(0, oo)` had no value.
- `definite_integral(sin(sqrt(x**2 + 1))/sqrt(x**2 + 1), (x, 0, oo))` is
  `pi*besselj(0, 1)/2` (and `pi*besselj(0, a*b)/2` for
  `sin(a*sqrt(x**2 + b**2))/sqrt(x**2 + b**2)`): the numerical check had no
  oscillatory quadrature for an argument of `sin` that is asymptotically
  linear, and refused the value.
- `definite_integral(sqrt(2 + 2*sin(x)), (x, 0, 2*pi))` takes two seconds
  instead of a minute: the `floor(re(x)...)` of its antiderivative is
  located on the real range, and the half-angle shape takes the
  antiderivative route first.

### Fixed (merging round 27)

- The value of a definite integral which is a number has the constant
  radicands of its roots factored before the last simplification:
  `sqrt(exp(2) - 2*E + 1)` is `E - 1`, so the integral of
  `1/(x*sqrt(1 - log(x)**2))` over `(1, E)` is `pi/2` again whichever
  antiderivative is found (the new Risch antiderivative gave
  `-2*atan(sqrt(-2*E + 1 + exp(2))/(1 - E))`).
- A sum over a range of at most 200 integers whose summand has a sum or a
  product with limits in its index is added term by term:
  `Sum(Sum(j!/(j + 1)!**2, (j, 0, k - 1)), (k, 0, 1))` is `1`, which was a
  combination of `E`, `Ei(1)` and `hyper((1, 2), (3, 3), 1)` (the inner sum
  in closed form for a symbolic `k`, then taken at `k = 0, 1`).
- The Fox H-function is printed by the pretty and LaTeX printers, laid out
  as the Meijer G-function with the pairs `(a, A)` in place of the
  parameters.
- Tests updated for the new results of round 27: the inverse Laplace
  transform of `(sqrt(x**2 + a**2) - x)**nu/sqrt(x**2 + a**2)` is found
  (`a**nu*besselj(nu, a*t)`), the integral of `exp(r**2)` over the whole
  space in `n` dimensions is `oo`, `2**x*cosh(x)` is integrated by the
  Risch algorithm, a `hyper` limit at `1` is Dixon's value, `elliptic_e(1/x)`
  has the leading term `I/sqrt(x)` (SymPy has none) and the asymptotic
  series of `hyper([1, 2], [3], 1/x)` exists.

### Fixed (SymPy #32055, group G)

Series, leading terms and order terms (the series half of sympy/sympy#32055).

- `exp(f)` of an `f` starting with a fractional power gave too weak an order
  term, which `log` and `Pow` then took for `O(x**n)`: the series of
  `log(1 + exp(sqrt(x)))` had `-x/8` for `x/8`, a limit was -1/8 for 1/8 (LS1).
- The series of `exp(a)` with `a` going to `-oo` is `O(x**n)` only when `a`
  does so like a negative power of `x` or faster than every multiple of
  `log(x)`; `c*log(x) + r` gives `x**c*exp(r)` expanded and the leading term
  `x**c*exp(r0)`, slower exponents the function itself: `x**(x + 1)` and
  `x**(1 + 1/log(x))` (= `E*x`) were `O(x**3)`, a limit `oo` for 1 (LO2).
- `O(x**-3, (x, oo))` no longer contains `x**a` for a symbol `a`: the series
  at `oo` of `x**a*atan(x)`, `x**a*(1 + 1/x)` and `(x + 1)**q` were bare order
  terms (LO1, LO2); the first term of `lseries` of `log(1 + x)*x**a` was 0
  (LO1). The series of a power with a symbolic exponent carries the
  remainder `O(x**(n + m*e))` of its binomial series (`(x + 1)**p` at `oo`
  claimed `O(x**-3)`); inside larger expressions the symbolic power stays a
  coefficient of the order term, as in SymPy; `aseries` of it raised
  `TypeError` (LO16).
- Non-integer powers of a base whose leading term `c*x**m` is negative take
  the side of the cut from the next term: `sqrt(-x - I*x**2)` is
  `-I*sqrt(x) + ...`, its limit over `sqrt(x)` `-I` (was `I`) (LS6).
- A symbol declared negative is expanded as a plain one in `series` and
  `lseries`: the series of `sqrt(xn**2 + 1)` at `-oo` had the wrong sign (LS7).
- `atan` of an argument with several poles going to `-oo`
  (`atan(1/x - 1/x**2)` at 0) has the constant `-pi/2` (LS11); `atan2(y, b)`
  on its cut takes the side of `y` (`atan2(-x, x - 1)` is `-pi + x + ...`)
  (LS12); `sign` of a complex argument is expanded as `z/abs(z)` (it was the
  constant `sign(z(0))`) (LS14).
- Leading terms: a sum in which `x` occurs only in `log(x)` has its leading
  term in powers of `1/log(x)` (`cos(1/log(x)) - 1` raised `RecursionError`,
  its limit with `log(x)**2` was unevaluated) (LS5); terms which cancel on
  the side of the expansion but not structurally (`I*sqrt(x)*sqrt(-x) - x`)
  are compared at `x = -t**2` (LS16).
- `Order.subs` of the variable by an expression of several symbols takes the
  one symbol which moves it to its point (`O(1/x, (x, oo)).subs(x, p*y)` is
  `O(1/y, (y, oo))` for a positive `p`; it was an order at 0 in `p` and `y`,
  which absorbed the terms of every asymptotic series with a symbolic rate),
  and raises `NotImplementedError` when the sign of a symbol decides the point
  (`O(1/x**2, (x, oo)).subs(x, x*y)` was 0) (LO4, LO15).
- `aseries` keeps the exponential scale of a coefficient smaller than every
  power (`exp(x**2)*erfc(x)` was `O(x**-3)`, now `1/(sqrt(pi)*x) + ...`) (LO6),
  and returns a constant itself (`ValueError: Length cannot be 0`) (LO18).
- `f(a*x)` at `oo` with `a` of unknown sign raises `PoleError` instead of
  returning terms with `zoo` (LO7).
- Behaviour decisions in `docs/conventions.md`: "Order terms after a
  substitution", "Exponentials of slowly diverging exponents in a series",
  "Branches, signs and symbolic exponents in series".

### Fixed (SymPy #32025, group D)

- `diophantine(..., permute=True)` applies the symmetries of each factor, not
  only of the unfactored polynomial: `(x**4 + y**4 - 17)**2` has its 8
  solutions, `(x**4 + y**4 - 17)*(z - 1)` the 8 lines `(±1, ±2, n1)`,
  `(±2, ±1, n1)` (SD3).
- Assumptions on the unknowns no longer empty a sum of like powers: the
  representative is replaced by a signed permutation which keeps them
  (`x` odd in `x**4 + y**4 = 97`: `{(3, 2)}`, was `set()`) (SD4); the
  general Pythagorean family changes sign for them (`d < 0` in
  `a**2 + b**2 + c**2 = d**2` was `set()`, as TQ2).
- The parameters of a factor's solutions avoid the names of all the unknowns
  of the equation: in `(q - 1)*(a**2 + b**2 - p**2)` the cone parameter was
  the unknown `q` (SD1).
- `diop_solve` of a ternary form which factors over Q (`x*y + x*z`) gives the
  solutions of its linear factors (it gave the kernel line only), and of
  `(x + y + z)**2` (it raised); `diop_ternary_quadratic` returns a primitive
  point (TQ7, TQ4).
- `PQa` yields the floor of `(P + sqrt(D))/Q` for a negative `Q` too
  (`PQa(3, 7, 2)`: `0, 1, 1, 1, 2, 2`); `diop_DN` keeps SymPy's fundamental
  solutions (BQ4).
- `diop_DN(D, N)` and `diop_bf_DN` for a square `D` and `N < 0` lost every
  solution (`diop_DN(9, -5)` is `[(2, 1)]`) (BQ3).
- `transformation_to_DN` and `find_DN` without an `x**2` term (`x*y + 1`,
  `x*y - 3*y**2 + 1`) give a transformation; a parabola with a linear term
  raises `ValueError` (was `ZeroDivisionError`) (BQ5).

### Fixed (SymPy #32025, group R)

- `rsolve_linear`, `rsolve_polynomial`, `rsolve_hypergeometric` and `rsolve`
  accept floats: a float is the rational number it stores, the solution is
  written back with floats (`y(n + 1) - y(n) - 0.5` gives `C0 + 0.5*n`; was
  `None` or "the coefficients must be rational functions of n";
  `docs/conventions.md`, "Floats in recurrences").
- A polynomial right-hand side gets a polynomial particular solution at once
  when there is one (with a parameter it took 544 s through harmonic sums);
  the zeros of the leading coefficient at the first indices (a free first
  value) are cases of their own (`docs/conventions.md`).
- `rsolve` takes recurrences with Gaussian coefficients for linear (was
  `None`); a right-hand side `n/(n*factorial(n) + factorial(n))` is
  hypergeometric (was `None`); clearer errors for terms in `y` which cancel
  and for initial values of another function or at a float.
- Constant-coefficient recurrences with Cardano roots: the general solution
  in a second (was two minutes and more), the initial-value problem in
  about 20 s (`y(n + 3) - y(n + 1) - y(n)`).

### Fixed (open bugs, group H)

- `Poly(f, *gens, extension=...)`: polynomials over an algebraic number field
  `QQ<alpha>` (`extension=True` or algebraic numbers built from `I` and
  radicals of rationals), on the typed `AlgebraicField`: arithmetic, `div`,
  `exquo`, `gcd`, `lcm`, `cancel`, `monic`, `resultant`, `discriminant`,
  `sqf_list` and `factor_list` (Trager) over the field, so that
  `Poly(x**2 - 2, x, extension=sqrt(2)).factor_list()` gives `x - sqrt(2)`
  and `x + sqrt(2)` as SymPy does. Equal polynomials over `QQ` and
  `QQ<alpha>` compare equal, a number of another field joins the fields, a
  parameter goes to `EX` (`docs/conventions.md`).
- The quadrature which checks a definite integral is tried again with the
  kinks of the integrand as nodes when it is not trusted: the zeros of the
  arguments of `Abs`, `sign`, `Heaviside`, `log` and of the bases of
  fractional powers, found numerically (double zeros included), so that
  `definite_integral(sqrt(2 + 2*sin(x)), (x, 0, 2*pi))` is `8`
  (sympy/sympy#5677), `sqrt(1 - sin(2*x))` over `(0, pi)` is `2*sqrt(2)` and
  `sqrt(1 + sin(x))` over `(-2, 5)` is evaluated.

### Summation round, task SA

- Sums of rational functions whose denominators have irrational or complex
  roots, finite and infinite, are evaluated (they were left unevaluated):
  `concrete.rational.polygamma_sum`, a method of `Sum.doit` tried after
  SymPy's. The rational part is split off by Abramov's decomposition. The
  remainder is written in polygamma functions at `a - r` for its poles `r`.
  For an integer lower end, the pairs of poles whose sum is an integer are
  reflected to `pi*cot`, `pi*coth`, `pi*tanh` and `pi*csc`. For a real
  summand without parameters these are written in real functions.
  Examples: `Sum(1/(k**2 + k + 1), (k, 0, oo))` is
  `sqrt(3)*pi*tanh(sqrt(3)*pi/2)/3`, `Sum(1/(k**2 + 1), (k, 0, n))` has
  `polygamma(0, n + 1 +- I)`, and `Sum(1/(k**2 + a**2), (k, 1, oo))` is
  `pi*coth(pi*a)/(2*a) - 1/(2*a**2)` with the case `pi**2/6` at `a = 0`.
  Alternating sums `(-1)**k*R(k)`, double poles, sums from `-oo` and over
  all the integers are covered too. Roots that are not found in radicals
  (other than by Cardano's or Ferrari's formulas) give a `RootSum`. Each
  value is compared with the sum (mpmath's `nsum`, or the terms added) at
  real and complex values of the parameters, and is not returned when they
  disagree.
- The values of SymPy's residue method that keep `I` for a real summand
  are written in real functions. `Sum(1/(k**4 + 1), (k, 1, oo))` was
  `-1/2 - pi*(sqrt(2)*(-2 + 2*I)/(16*tan(sqrt(2)*pi*(1 - I)/2)) - ...)/2`,
  computed in 10 seconds. It is now
  `-1/2 + sqrt(2)*pi*(sin(sqrt(2)*pi) + sinh(sqrt(2)*pi))/(4*(cosh(sqrt(2)*pi) - cos(sqrt(2)*pi)))`,
  in 0.2 seconds. The `CRootOf` poles of `1/(k**6 + 1)` are written in
  radicals.
- `abramov_decomposition(f, k, sign=-1)` decomposes the alternating
  summand `(-1)**k*f` as `f = -g(k + 1) - g(k) + h`, with the polynomial
  part included.

### Summation round, task SG

- Sums of C-finite sequences: new module `concrete.cfinite` (`cfinite_sum`,
  a method of `summation`). Polynomials times geometric terms times
  products of `fibonacci`, `lucas`, `tribonacci` (numbers and polynomials)
  and `chebyshevt`, `chebyshevu` of `alpha*k + beta` are summed in the same
  functions: `Sum(fibonacci(k), (k, 0, n))` is `fibonacci(n + 2) - 1`, the
  sum of `fibonacci(k)**2` is `fibonacci(n)*fibonacci(n + 1)`, that of
  `k*fibonacci(k)` is `n*fibonacci(n + 2) - fibonacci(n + 3) + 2`, the sum
  of `fibonacci(k)/2**k` to infinity is `2`, and that of
  `fibonacci(k)*x**k` is `-x/(x**2 + x - 1)` for `Abs(x) < -1/2 +
  sqrt(5)/2`. The finite sums of tribonacci numbers and of Fibonacci and
  tribonacci polynomials, which are defined from 0 or 1 on, are given by
  `cfinite_sum` only.
- Telescoping products of doubling (tripling, ...) arguments:
  `Product(cos(x/2**k), (k, 1, oo))` is `sin(x)/x` (with the case
  `x = 0`), `Product(1 + x**(2**k), (k, 0, oo))` is `1/(1 - x)` for
  `Abs(x) < 1`, the product of `(1 + x**(1/2**k))/2` from 1 is
  `(x - 1)/log(x)`, and the finite ones are closed forms such as
  `(x**(2**(n + 1)) - 1)/(x - 1)` (`concrete.products.telescoping_product`,
  with `mahler_telescoper` for the rational functions of `x**(Q**k)`).
- The rising factorials over factorials of a product are written as the
  rational function they are when their exponents add up to 0
  (`concrete.products.plain_factorials`): `Product(1 + 1/k, (k, 1, n))` is
  `n + 1`, not `RisingFactorial(2, n)/factorial(n)` (SymPy's form), and the
  product of `1 - 1/k**2` from 2 is `(n + 1)/(2*n)`.
- An infinite product with a constant factor no longer is
  `0*Product(...)` = `0` when the product of the rest is not found:
  the product of `(1 + x**(1/2**k))/2` from 1 was `0`.

### Risch algorithm, task 4

- The Risch differential equation over a hypertangent monomial no longer
  claims that a solution is nonelementary when the special part of its
  denominator is a power of `t**2 + 1`. The bound used the logarithmic
  derivative condition over `k` instead of the arctangent one over
  `k(sqrt(-1))`. One case was `Dy + b*y = (x**2 + 2)/(x**2 + 1)` over
  `t = tan(x)`: it raised `NonElementaryIntegralException`, and the solution
  is `(t + x)/(t**2 + 1)`.
- With `sqrt(-1)` in the field, `t**2 + 1` splits into `t - I` and `t + I`
  and is no longer a `NotImplementedError`.
- Linear monomials (`Dt = eta*t + beta` that are neither exponentials nor
  primitives, the `other_linear` case): `special_denom`,
  `prde_special_denom`, `bound_degree` and `limited_integrate_reduce` are
  implemented, so `rischDE`, `param_rischDE` and the limited integration
  reduction work over them. The special polynomial `t - a0` is found from
  `D(a0) = eta*a0 + beta` (new module `risch.specials`). The cancellation
  cases remain `NotImplementedError` (task 5).
- Riccati monomials (`deg(Dt) = 2`, such as `t = tanh(x)` with
  `Dt = 1 - t**2`) with a special polynomial of degree one: a rational root
  of `Dt`, or over `C(x)` a rational solution of the Riccati equation (by
  Kovacic's algorithm). All their special polynomials follow from it. The
  other nonlinear monomials still raise `NotImplementedError`, and so does a
  special polynomial of the second kind. No denominator is guessed.
- Two degree and order bounds used to drop a possible cancellation, which
  could make a solution be missed. The primitive bound with
  `deg(b) = deg(a)` (Bronstein, section 6.3) now uses the coefficient
  `-(alpha*a[da-1] + b[da-1])/lc(a)`, which does not depend on the radical
  found. The old code needed the radical to have exponent 1 and took a
  leading coefficient that could be the wrong one. The exponential bounds
  now use the answers of the parametric logarithmic derivative problem with
  `Q != 1`, which used to be ignored. The only candidate is `m/Q`. No
  integral is known that went wrong because of either.

### Risch algorithm, task 5

- The cancellation cases of the (parametric) polynomial Risch differential
  equation for every monomial with a constant special point: new module
  `integrals.risch.cancellation`. If `Dt` vanishes at a constant `alpha`,
  the value `q(alpha)` of a solution solves a parametric Risch differential
  equation over `k` and `(q - q(alpha))/(t - alpha)` the same kind of
  equation with the bound `n - 1` (`prde_cancel_special`, `cancel_special`):
  a decision procedure for any `b` and `n`. It solves
  - the hypertangent case with `sqrt(-1)` in the field (`I` in the equation
    or the tower), where the coupled system of Bronstein's
    `PolyRischDECancelTan` splits by conjugation and failed with
    `ValueError: [1, 0, 1] does not divide ...` (`cancel_tan`,
    `prde_cancel_tan`, `rischDE`);
  - the nonlinear monomials (`other_nonlinear`) whose derivative has a
    rational root, as `Dt = t**2 - 1` (`t = -tanh(x)`), or a root of an
    irreducible quadratic factor over `QQ` (`Dt = t**2 + 2`, `t**2 - 2`,
    `x*(t**2 + t + 1)`: solved with the root adjoined to the constants, the
    answer taken back by the conjugation, `prde_cancel_conjugate`), which
    raised `NotImplementedError` in `solve_poly_rde` and
    `param_poly_rischDE`.
- General linear monomials `Dt = a*t + b0` (`other_linear`): the
  cancellation case by the descent of `prde_cancel_liouvillian` with
  `eta = a` (parametric) and `cancel_linear` (with a degree bound
  `linear_cancel_bound` when none is given), instead of
  `NotImplementedError`.
- `prde_cancel_liouvillian` requires the coefficients of the right hand
  sides above the degree bound to vanish: `Dq + q == c1*t**2` over
  `t = exp(x)` with `n = 1` was answered with `c1 = 1, q = 0`.
- The tangent cancellation branches of `solve_poly_rde` and
  `param_poly_rischDE` (`b == b0 - n*eta*t`) are the general case: the
  dispatch reaches them with nothing else, so the former
  `NotImplementedError` is an internal `RuntimeError`.
- Still missing: the cancellation case of a nonlinear monomial without a
  constant root of `Dt` of degree at most 2 over `QQ` (a Riccati monomial
  `Dt = t**2 + x`, `Dt = t**3 - 2`), which needs the solutions in `k` of a
  linear differential equation of order `n + 1` (`NotImplementedError`). See docs/conventions.md, "Which solution of a
  Risch differential equation".

### Risch algorithm, task 3

- The parametric logarithmic derivative problem `n*f == Dv/v + m*w`
  (Bronstein, Section 7.3) is decided: when the heuristic fails,
  `parametric_log_deriv` runs the in-field recognition of logarithmic
  derivatives of radicals (Section 5.12) with `m/n` as an unknown, down the
  tower (new module `integrals.risch.logderivative`), instead of raising
  `NotImplementedError` when `v` is no product of the monomials of the
  tower or `f` has a parameter. So `exp(x)*exp(y*log(x))` and
  `exp(x)*exp(1/(x + 1))*log(x)` are `NonElementaryIntegral`s, and
  `bound_degree` decides the exponential case with `alpha == 1/(x + 1)`.
- The structure theorems take parameters and algebraic constants
  (`ConstantSystem` and a basis over the rationals; parameters generic, see
  docs/conventions.md) and sqrt(-1) in the field: `tan(a)` is then the
  exponential `(1 + I*tan(a))/(1 - I*tan(a))` and `atan(a)` the logarithm
  `2*I*atan(a)` (`is_deriv_k`, `is_log_deriv_k_t_radical`,
  `is_deriv_k_atan`, `is_log_deriv_k_t_radical_tan`), and the hypertangent
  case of `is_log_deriv_k_t_radical_in_field` has the special polynomials
  `t - I` and `t + I`. `I*exp(x)*tan(x)` is a `NonElementaryIntegral` and
  the derivative of `I*exp(x)*atan(x) + x*tan(x)` integrates, where these
  raised `NotImplementedError`.

### Risch algorithm, task 2

- `integrals.risch.risch.laurent_series` expands in powers of `t - alpha`
  with the derivative `d/dt`: it used the derivation of the tower, which
  gave wrong principal parts whenever that differs from `d/dt`
  (`t/(t - 2)**2` with `t = log(x)` came out as
  `(3*t*x + 2*x**2 - 6*x)/(t - 2)**2`). Special factors (`t` for `exp`,
  `t**2 + 1` for `tan`) no longer raise `NotImplementedError`, the sum of
  the principal parts covers the irrational and complex zeros (only the
  rational ones were kept), and a factor which is not square-free raises
  `ValueError`.
- `recognize_derivative` decides whether `f` is a derivative in `k(t)` up to
  a polynomial at every pole: Hermite reduction at the normal primes (the
  poles of order 2 or more at primes with nonconstant zeros raised
  `NotImplementedError`), the Risch differential equations of the principal
  parts at the special prime of `exp`, the coupled systems of
  `IntegrateHypertangentReduced` at `t**2 + 1`, and the primes
  `t -+ sqrt(-1)` when `sqrt(-1)` is in the field (these raised
  `NotImplementedError` too). The special primes of other monomials still
  raise it.
- `recognize_log_derivative` examines the polynomial part of `f` (it was
  discarded): after the normal factors `gcd(d, a - e*Dd)**e` of `v` are
  taken out, what remains must be `Dw/w` plus the logarithmic derivatives
  of the special polynomials, decided over the rational functions, for
  primitive monomials and for `tan` (by the recursion into the field below:
  `t` with `t = tan(x)` is not a logarithmic derivative, `2*t` is), and
  checked for its degree for `exp` (where the rest is the parametric
  problem, left to the caller: True).
- `residue_reduce_derivation` (and the element form used by the integrators)
  refuses with `ValueError` a term whose polynomial `s` has nonconstant
  roots, of which it silently returned a wrong derivative; the sum over the
  roots of a term of `residue_reduce` has no pole (the proof is in
  `_trace`), and a pole is `ValueError` instead of `NotImplementedError`.
- `integrate_hypertangent_polynomial` no longer assumes that `sqrt(-1)` is
  not in the field: its two claims are proved for both cases in its
  docstring (`(x + I)*tan(x)` is nonelementary).
- `integrate_hypertangent_reduced` with `sqrt(-1)` in the field (an
  integrand with `I` and `risch_integrate(..., rewrite_complex=False)`):
  the principal parts at `t - I` and `t + I` are removed one at a time by
  Risch differential equations, where `1/(tan(x) - I)`,
  `x/((tan(x) - I)**2*(tan(x) + I))` and `I*x/(tan(x)**2 + 1)` raised
  `ValueError` ("not reduced"); `1/(x*(tan(x) - I))` is proved
  nonelementary.

### Risch algorithm, task 1

- `risch_integrate` integrates `sinh`, `cosh`, `tanh`, `coth`, `sech` and
  `csch` without `rewrite_complex=True` (they raised
  `NotImplementedError`): exponentials of their arguments in the tower, the
  answer written back through `cosh`, `sinh`, `tanh`, `coth` when shorter
  (`x*sinh(x)` gives `x*cosh(x) - sinh(x)`, `tanh(x)` gives
  `log(cosh(x))`); new module `integrals.risch.hyperbolic`. With
  `rewrite_complex=True`, `sec` and `csc` are rewritten too.
- `atanh(u)` and `acoth(u)` are logarithmic generators of the tower
  (`atanh(x)/(1 - x**2)` gives `atanh(x)**2/2`), with Bronstein's
  structure theorem to reuse an existing logarithm; a logarithm of the
  integrand is not identified with them. A pass of the tower building that
  only rewrote the integrand is followed by another one (`log(exp(2*atanh(x)))`
  raised "Couldn't find an elementary transcendental extension").
- `asin`, `acos`, `asinh`, `acosh`, `asec`, `acsc`, `asech`, `acsch` of
  one Moebius function of `x`, with the square root of their conic, are
  integrated in the rational parameter of the conic and written back
  (`asin(x)` gives `x*asin(x) + sqrt(1 - x**2)`, `exp(asinh(x))` is
  elementary, `asin(x)/x` is proven nonelementary); a case for the
  parameter values where the argument is constant; new module
  `integrals.risch.arcs`. Other arguments (`asin(x**2)`), two conics and
  other square roots raise `NotImplementedError`.
- `get_case` classifies `Dt = t**2`, `t*(t + 1)` as `'other_nonlinear'`
  (they were `'exp'`) and `t*(t**2 + 1)` too (it was `'tan'`), so hand-built
  towers are refused instead of integrated with the wrong algorithm; a
  `Dt = 1` above the base field is `'primitive'`, not `'base'`.

### Risch algorithm, task 6

- `risch_integrate` integrates radicals inside a transcendental tower
  (new module `integrals/risch/algebraic.py`), where it raised
  `NotImplementedError` ("Couldn't find an elementary transcendental
  extension"): a root of a function `R(theta)` of `theta = x`, `exp(c*x)`
  (`b**(c*x)` too), `log(a*x + b)`, `atan(a*x + b)` or `tan(c*x + d)`,
  with `R` a Möbius function (roots of any index) or a quadratic with a
  rational Euler substitution, is removed by the change of variable `u =`
  the root (or Euler's parameter), which makes the tower transcendental
  over `QQ(u)`; the integral is elementary in `x` if and only if it is in
  `u` (the derivation `D/Du`), so a `NonElementaryIntegral` in `u` is a
  proof. `exp(x)*sqrt(exp(x) + 1)` is `2*(exp(x) + 1)**(3/2)/3`,
  `log(x)/sqrt(x)` is `2*sqrt(x)*log(x) - 4*sqrt(x)`, `sqrt(log(x))/x`,
  `exp(sqrt(x))`, `sqrt(tan(x))` are integrated, `exp(x)/sqrt(x)` and
  `x*sqrt(exp(x) + 1)` are proved nonelementary. For `theta = exp(c*x)`
  and `tan(c*x + d)`, `x` enters the tower in `u` as a primitive whose
  generator is mapped back to `x` itself, so the answers hold at every
  complex `x` (not only where `log(exp(x)) == x`). Integrands algebraic in
  `x` (or in `theta`) go to Trager's algorithm: `1/sqrt(x**3 + 1)` is proved
  nonelementary. Several radicands are removed one after the other, the
  innermost first. `risch_antiderivative(sqrt(x), x)` is no longer `None`.

### Diophantine and recurrences, task RD

- `solvers/holonomic_sequences.py` (new, native): `HolonomicSequence`, a
  sequence given by a linear recurrence with polynomial coefficients and its
  initial values, with exact terms, sums, products (`*` is termwise),
  `cauchy_product`, `partial_sums`, `apply_operator`, `shifted`, `equals`
  and `minimized` (a smaller recurrence guessed, then proved); the
  differential equation of the generating function and back
  (`differential_equation`, `generating_function`, `HolonomicFunction`,
  `holonomic_function`, `recurrence_to_differential_equation`,
  `differential_equation_to_recurrence`); `holonomic_sequence` from an
  equation (polynomial right-hand sides too); guessing with held-back terms
  (`guess_holonomic_sequence`, `find_linear_recurrence` for constant
  coefficients); `formal_solutions` (Newton polygon, Birkhoff–Trjitzinsky
  leading terms) and `asymptotic_estimate`, which proves the leading term
  for recurrences of order one (exact constant: Catalan
  `4**n/(sqrt(pi)*n**(3/2))`) and for Poincaré-type recurrences with a
  dominant simple real root (Motzkin `3**n/n**(3/2)`, Apéry
  `(17 + 12*sqrt(2))**n/n**(3/2)`, derangements `factorial(n)`) and returns
  `None` otherwise.

### Added (diophantine equations and recurrences)

- `solvers/diophantine.py`: SymPy's `diophantine` and its helpers
  (`diop_solve`, `classify_diop`, `diop_linear`, `diop_quadratic`,
  `diop_DN`, `cornacchia`, `transformation_to_DN`, `find_DN`,
  `diop_ternary_quadratic`, `diop_general_pythagorean`, the sums of squares
  and of powers) ported onto the core, strictly typed. Differences from
  SymPy 1.14.0, each with a regression test:
  - every family of a homogeneous ternary quadratic (`cone_families`):
    SymPy's single family of `x**2 + y**2 = z**2` misses `(3, 4, 5)`; a
    degenerate cone such as `(x + y)**2 = 2*z**2` (SymPy: `TypeError`) is
    its kernel;
  - binary forms of degree 3 and more (`x**3 - 2*y**3 = 1`: SymPy raises
    `NotImplementedError` for `cubic_thue`) by their factors: lines,
    `thue` for the factors of degree 3 and more, definite quadratics;
  - a square discriminant solved by `U*V = N`;
  - `permute=True` applies only the sign changes that leave the equation
    unchanged (SymPy returned `(2, -2)` and `(3, 0)` for `x**2 + y**2 + x =
    6`), and keeps the assumptions on the unknowns;
  - the sums of even powers count the representations with a zero (SymPy:
    none for `x**4 + y**4 = 16`);
  - `syms` puts the values in the right places (SymPy permuted them wrongly
    for a cycle of three unknowns);
  - `diop_solve` always returns a set.
- `ntheory`: `sqrt_mod`, `sqrt_mod_all` (Tonelli–Shanks, Hensel lifting,
  the Chinese remainder theorem), `divisors`, `is_square`.
- `solvers/rsolve.py`: `rsolve` dispatches to `rsolve_linear` and solves
  multiplicative recurrences (`rsolve_multiplicative`, the exponents by
  linear recurrences, no logarithm taken) and Riccati recurrences with
  coefficients in `n` (`rsolve_riccati`); `rsolve_system` solves systems of
  linear recurrences with constant coefficients (Faddeev–LeVerrier, then a
  scalar recurrence per component). Conventions in `docs/conventions.md`.

### Diophantine and recurrences, task RA

- `solvers/recurr.py`: the hypergeometric solutions by van Hoeij's classes
  of singularities modulo the integers instead of Petkovšek's pairs of
  divisors (an operator of order 4 with ten linear factors in its first and
  last coefficients: 62 s to about 1 s), the rational solutions over
  Abramov's universal denominator; over `QQ`, a second search over
  `QQ(sqrt(D))` for the quadratic factors of the first and the last
  coefficients (`y(n + 2) - (2*n + 1)*y(n + 1) + (n**2 + 1)*y(n) = 0`:
  `RisingFactorial(I, n)`, `RisingFactorial(-I, n)`; before, nothing).
- `rsolve_liouvillian`: the interlacings of hypergeometric terms of
  Hendriks and Singer, through the left multiple of the operator in
  `N**m`; `rsolve_linear` uses them (`y(n + 2) = (n + 1)*y(n)`, the double
  factorials, and the recurrences gauge equivalent to it, before `None`).
  Conventions in `docs/conventions.md`.
- `rsolve_linear` solves recurrences whose coefficients have algebraic
  numbers with parameters, or several algebraic numbers (`y(n + 2) -
  (sqrt(2) + sqrt(3))*y(n + 1) + sqrt(6)*y(n) = 0`, `y(n + 1) = sqrt(2)*a*y(n)`;
  before `NotImplementedError`), the numbers written as new parameters.
- `rsolve_linear` solves the right-hand sides made of harmonic numbers and
  indefinite sums of hypergeometric terms, nested (before `None`), through
  their annihilators; without parameters the innermost sums of the
  solutions are put in closed form.

### Diophantine and recurrences, task RE

- `solvers/qrecurr.py` rewritten: linear recurrences with coefficients
  rational in `c**n` (q-difference equations), or in `n` and `c**n`
  together, in the ΠΣ-field `K(n, c**n)`. `rsolve` and `rsolve_linear`
  now solve, where they returned `None`:
  - q-hypergeometric solutions by qHyper (Abramov–Paule–Petkovšek),
    `rsolve_q_hypergeometric`: `y(n + 1) = (1 - c**(n + 1))*y(n)` gives
    `C0*QPochhammer(c, c, n)`; `y(n + 1) = c**n*y(n)` gives
    `C0*c**(n*(n - 1)/2)`; complex roots such as `2**(n*(n - 1)/2)*((3 +
    sqrt(7)*I)/4)**n`;
  - d'Alembertian solutions and inhomogeneous equations by reduction of
    order, `rsolve_q_dalembertian`: `y(n + 2) - (1 + c**n)*y(n + 1) +
    c**n*y(n) = 0` gives `C0 + C1*Sum(c**(k*(k - 1)/2), (k, 0, n - 1))`;
    a right-hand side with other powers of `c`, `c**(n*(n + 1)/2)`, is
    accepted;
  - first order equations by products (orbits telescoped, `RisingFactorial`,
    `QPochhammer`), for any base, `(-1)**n` too: `(n + c**n)*y(n + 1) =
    y(n)` gives `C0/Product(c**k + k, (k, 0, n - 1))` with a case for
    `c = -1`, where the leading coefficient vanishes at `n = 1`;
  - rational solutions in `n` and `c**n`, `rsolve_q_rational`
    (`1/(n + c**n)`): Abramov's universal denominator over `K[n, c**n]`
    by exact orbits (no dispersion bound: the old search stopped at 24),
    exact exponent bounds by q-logarithms (the old ones stopped at 24),
    Karr's degree bound in `n` in the pure case;
  - q-binomial recurrences with a symbolic offset, `(1 - c**(n + 1 -
    m))*y(n + 1) = (1 - c**(n + 1))*y(n)`.
  Every solution is checked by iterating the equation exactly. Decisions
  in `docs/conventions.md` ("Recurrences in `n` and `c**n`").

### Diophantine and recurrences, task RC

- `solvers/recurrence_systems.py` (new): `rsolve_linear_system` solves
  square systems of linear recurrences with coefficients rational in `n`
  and right-hand sides sums of hypergeometric terms: a singular leading
  matrix is made regular by the shuffle algorithm (its combinations without
  highest shifts become constraints on the initial values), each component
  satisfies the scalar recurrence of a cyclic vector, solved by
  `rsolve_linear` from values computed by running the system; initial
  values at any index; cases at the values of the parameters where the
  structure changes (a singular leading matrix), besides those of
  `rsolve_linear` where characteristic roots meet (Jordan blocks); every
  answer is checked by substitution.
- `rsolve_bivariate`: linear recurrences in two indices with constant
  coefficients and a corner term (Pascal, Delannoy, lattice paths, right-hand
  sides `g(n)*h(k)`), with boundary rows and columns given as closed forms
  (exceptions by `KroneckerDelta` or `Piecewise`), by the generating
  functions of the rows and coefficient extraction (finite sums of binomial
  coefficients), the indices exchanged when the rows do not split; checked
  against the values of the recurrence on a square.
- `rsolve_system` delegates to `rsolve_linear_system`: systems with
  coefficients depending on `n` and singular leading matrices (before:
  `None`) are solved; `rsolve` on a function of two indices calls
  `rsolve_bivariate` (before: `ValueError`). Conventions in
  `docs/conventions.md`.

### Diophantine and recurrences, task DA

- `solvers/diophantine_quadratic.py` (native): `diophantine` solves
  quadratic equations in three or more unknowns with linear terms and
  constants (before: `NotImplementedError`): a linear unknown gives
  polynomial families over congruence classes (`x**2 + y**2 + z = 7` is
  `(t_0, t_1, 7 - t_0**2 - t_1**2)`), a degenerate form is reduced to fewer
  unknowns, a definite one is enumerated completely in its ellipsoid
  (`x**2 + y**2 + z**2 + x = 7`: 24 solutions), a cone with a rational
  vertex in three unknowns gives `k, p, q` families over congruence
  classes. Where no solution exists it proves it: no rational point
  (Hilbert symbols, Hasse–Minkowski) or none modulo a prime power
  (`local_obstruction`, any polynomial equation: `x**3 + y**3 + z**3 = 4`
  is the empty set, before `NotImplementedError`), and a cone too large
  for Holzer's search but anisotropic (`1000003*x**2 + 1000117*y**2 =
  3*z**2`, before `NotImplementedError`) is `{(0, 0, 0)}`. An indefinite
  quadric which is not a cone (`x*y + y*z + z*x = 1`) still raises
  `NotImplementedError`, now with the reason; `integer_points`,
  `quadratic_point` and `rational_parametrization` give the solutions in a
  box, one solution and the rational points.
- `ntheory/quadratic_forms.py` (native): binary quadratic forms (reduction,
  cycles, proper equivalence with the matrix, automorphs, every
  representation of `n` with the automorph which generates the others),
  `class_number` (wide and narrow), `reduced_forms`,
  `hurwitz_class_number`, `fundamental_pell4`, `kronecker_symbol`, exact
  `r2`, `r3`, `r4` and `squares_r`, Hilbert symbols, local and global
  isotropy, `rational_diagonalization`, `represents_rationally`, and
  `pell_fundamental_solutions`, which `diop_DN` uses for `D > 10**6`
  (`x**2 - (10**10 + 19)*y**2 = -3003`: 0.1 s, before more than a minute;
  a fundamental solution may be the negative of SymPy's there).

### Diophantine and recurrences, task DC

- `diophantine` solves exponential Diophantine equations (before, they
  raised a `TypeError`). The new module `solvers/diophantine_exponential.py`
  is reached from a short hook in `diophantine`. Every finite answer is
  complete, and a shape without a complete method raises
  `NotImplementedError`:
  - sums of powers (S-unit equations) with rational coefficients and
    bases, solved by `power_sum_solutions` in
    `solvers/exponential_diophantine.py`: `2**x + 3**y = 5**z`,
    `3**x + 4**y = 5**z`, `3**x - 2**y = 1`, families such as
    `2**x + 2**y = 2**z`. They use equal valuations at the shared primes,
    Pillai's equation, and the congruence sieve of Bertók and Hajdu;
  - `ramanujan_nagell(D, K, c)`, all the solutions of `X**2 + D = K*c**n`.
    It uses Pell classes with Nagell's bounds, Baker–Wüstholz reduced by
    Dujella–Pethő, and continued fractions when the logarithms are
    dependent. Through `diophantine`: `x**2 + 7 = 2**n`,
    `y**2 + y + 1 = 3**x`;
  - a polynomial in one unknown equal to a power: residue classes for a
    linear one (`5*y = 2**x + 3`), a `p`-adic obstruction
    (`2**x + 3 = y**2`), Thue equations for `a*(u*y + v)**k + g` with
    `k >= 3` (`y**3 = 2**x - 1`), and families for `y**2 = 2**x`;
  - a split binary quadratic form equal to a power of a prime: families in
    two nonnegative parameters (`x**2 + 2**y = z**2`, `x*z = 2**n`);
  - unknowns in exponents and polynomials in one unknown (`2**x = x**2`).
  Conventions in `docs/conventions.md` ("Unknowns in exponents").

### Diophantine and recurrences, task DD

- `solvers/diophantine_systems.py` (new): `diophantine_system` gives all the
  integer solutions of systems of polynomial equations and inequalities as
  points and parametrised families, by a reduction which keeps every
  solution: integer roots of an equation in one unknown, elimination of an
  unknown of coefficient ±1, the Hermite normal form of the linear
  equations substituted in the others, the factors of an equation, the exact
  projections of a bounded set of real solutions (cylindrical algebraic
  decomposition), the divisors of a constant equal to a product of
  polynomials, a lexicographic Gröbner basis, and the complete solvers of
  `diophantine` on one equation with its families substituted in the rest.
  `integer_points` lists the integer points of a bounded semialgebraic set
  (`x**2 + y**2 + z**2 <= 10`: 147) with the bound derived;
  `linear_system_cases` solves linear equations with symbolic right-hand
  sides (conditions `Contains(c/2, Integers)` from the Hermite normal
  form) and one equation with symbolic coefficients by cases on their
  vanishing; `integer_solution_set` writes the solutions as a set.
- `solve(..., domain=Integers)`, `domain=Naturals`, `domain=Naturals0` and
  unknowns which are integers by their flags: the systems in two unknowns or
  more go to `diophantine_system` (`x**2 + y**2 = 25` over the naturals,
  the Pell equation `x**2 - 2*y**2 = 1`, `x*y*z = 6`, `x**3 - 2*y**3 = 1`,
  bounded inequalities, `2*x + 4*y = c`), where they were condition sets of
  the real solutions under integrality. Behaviour change: a linear system
  under inequalities whose solutions are a half-line of the parameter is
  now the image of `Naturals0` (it was a `ConditionSet`), and a bounded
  system of inequalities is its finite set of points.
- `diophantine` solves the factors of a type without a solver (`x*y*z - 6`,
  `x**2 + x*y + y**2 + z**2 - 10`, `x**4 + y**4 + z**4 + x*y*z - 100`) by
  the same reduction where it ends, and raises `NotImplementedError` as
  before otherwise.

### Added (functions without their variable)

- `sympy_extras.core.purefunction`: `D(f)` is the derivative of a function
  as a function, printed `f'`, instead of `Lambda(x, Derivative(f(x), x))`.
  `PureFunction` values add, multiply, divide, raise to powers (pointwise)
  and compose (`f @ g`), also from plain `Function('f')` objects:
  `D(f + g) == D(f) + D(g)` (`f' + g'`), `D(f) + g`, `D(f + g,
  evaluate=False)` (`(f + g)'`, until `doit()`), `D(f @ g)` (`f'∘g*g'`),
  `D(sin)` (`cos`); `D(f)(x)` is `Derivative(f(x), x)`. `pure` converts
  functions, `Lambda`s of one variable, callables and constants.

### Meijer G, task MB

- New functions (mpmath's names, no SymPy counterpart): the Struve
  functions `struveh`, `struvel`, Anger's `angerj` and Weber's `webere`,
  Lommel's `lommels1`, `lommels2`, Kelvin's `ber`, `bei`, `ker`, `kei`,
  Whittaker's `whitm`, `whitw` and the parabolic cylinder functions
  `pcfd`, `pcfu` (a `pcfd`), `pcfv`; nodes `StruveH`, ..., `WhittakerW`,
  `ParabolicCylinderD`, `ParabolicCylinderV`. Each with its special values,
  mpmath values, derivatives, series at 0, conjugate, LaTeX and parsing,
  and `rewrite(hyper)`, `rewrite(meijerg)` that hold on the whole cut plane
  with `Piecewise` cases at the isolated parameters where a form is
  undefined; checked against mpmath's own functions.
- `hyperexpand` recognises `hyper([1], [3/2, b], z)` and its contiguous
  functions as a modified Struve function (DLMF 11.2.2): of the 96 `1F2`
  with `a` in 1, 2, 3, `b1` in 1/2, 3/2, 5/2, -1/2 and `b2` in 1/3, 1/2,
  4/3, 3/2, 7/4, 2, 5/2, 3, the 72 which stayed unexpanded are expanded
  (all 96 checked numerically at three points), e.g.
  `hyper([1], [3/2, 5/2], -x**2/4)` is `3*pi*struveh(1, x)/(2*x**2)`.
- The Struve functions of a half-integer order evaluate (Bessel functions
  for the negative ones, elementary functions for the positive ones), and
  `expand_func(pcfd(-1, z))` is `sqrt(pi/2)*exp(z**2/4)*erfc(z/sqrt(2))`.

### Meijer G, task MG

- `meijerg` has series and leading terms at `0` and at infinity for
  numerical parameters and generic symbolic ones: the residues of its
  Mellin-Barnes integral, with logarithms at the poles of higher order, 0
  where the convergent residue series is empty, and Luke's exponentially
  small expansion of `G^{q,0}_{p,q}` at infinity
  (`functions/special/_meijerg_expansions.py`). The series at 0 of a
  function without a closed form was `meijerg(..., 0) + O(x)` (wrong: the
  function vanishes there), its leading term recursed without end, and
  its limits at 0 and infinity stayed unevaluated.
- `hyper` has leading terms and series at infinity: `p = q + 1` (on the
  cut the value from below), `p = q` at `-oo`, the algebraic part of
  `p = q - 1` at `-oo`, and the exponential expansions of `p <= q` at
  `+oo` (DLMF 16.11) with coefficients from the differential equation;
  they raised `NotImplementedError`.
- `evalf` of `meijerg` and `hyper` falls back on the Mellin-Barnes integral
  where mpmath fails or has `nan` (`G^{2,2}_{2,2}` at its singular point
  1; `G`-functions with `p > q` at small and `p < q` at large arguments)
  and uses it first near `|z| = 1` for `p = q`
  (`functions/special/_meijerg_numeric.py`); the pairs `a = b` which
  cancel in the integrand are removed before mpmath, whose value of
  `meijerg([[], [1]], [[1/2, 1, -1/2, 0], [1]], 1.7**4/256)` is -2.599
  instead of -2.0547.

### Meijer G, task MC

- `hyperexpand` evaluates `2F1` and `3F2` at the special arguments of the
  summation theorems (new `simplify/hypersum.py`): Gauss, Kummer, Gauss's
  second theorem and its contiguous form, Bailey, four cubic values (DLMF
  15.4.31-34), Dixon, Watson, Whipple, Pfaff-Saalschutz, Dzrbasjan and
  Rogers-Dougall, also after Euler's and Pfaff's transformations, and the
  functions contiguous to them (parameters shifted by integers) by the
  rows of the shift operators: `hyper((x, y), (x - y + 2,), -1)`,
  `hyper((1/3, 1/5), (53/30,), 1/2)`, Watson's `3F2` with a lower
  parameter raised by one. Symbolic parameters get the generic form with
  `Piecewise` cases where a polynomial factor of its denominator vanishes
  (`docs/conventions.md`, "Special values of hypergeometric functions").
- Meijer G-functions with coincident poles (new `simplify/meijerlog.py`):
  Tricomi's `U` at half-integer parameters (`G^{2,0}_{1,2}(z | 1/2; 0, 0)`
  is `exp(-z/2)*besselk(0, z/2)/sqrt(pi)`), `K_nu**2`, `I_nu*K_nu` and
  `J_nu*Y_nu` at integer orders, and `G^{2,2}_{2,2}`, `G^{2,0}_{2,2}` as a
  Gauss function of `1 - z` (`meijerg(((0, 0), ()), ((0, 0), ()), z)` is
  `-log(z)/(1 - z)`, `meijerg(((1/2, 1/2), ()), ((0, 0), ()), z)` is
  `2*pi*elliptic_k(1 - z)`), where Slater's theorem has poles of too high
  an order.
- Functions whose parameters come in complete sets `x, x + 1/k, ...` are
  the mean of a simpler function at the `k`-th roots (new
  `simplify/multisection.py`, Gauss's multiplication formula):
  `hyper((), (1/3, 2/3), z)`, `hyper((a, a + 1/3, a + 2/3), (1/3, 2/3), z)`,
  `hyper((1/2, 1, 1), (1/4, 3/4), z)` (six of SymPy's `XFAIL` cases).

### Meijer G, task MA

- The table of G-function representations (`integrals.meijerint`) holds
  `atan`, `acot`, `asinh` (for `Re t > 0`), `acosh` on `(1, oo)`, `asin` and
  `acos` on `(0, 1)`, the Airy functions `Ai`, `Bi`, `Ai'`, `Bi'`,
  `polylog(n, -t)`, `uppergamma(a, t)` and `lowergamma(a, t)` with a
  symbolic `a`, the spherical Bessel functions `jn`, `yn`, the Hankel
  functions, `exp(-t)*laguerre(n, t)`, `exp(-t)*assoc_laguerre(n, a, t)`,
  `exp(-t**2)*hermite(n, t)` of symbolic degree, the Jacobi and Legendre
  polynomials with their weight on `(0, 1)`, and `elliptic_k(1 - t)`,
  `elliptic_e(1 - t)` on `(0, 1)`: `meijerint_definite(airyai(x), x, 0, oo)`
  is `1/3` (was `None`), `polylog(2, -x)/x**(3/2)` over `(0, oo)` is
  `-4*pi`, `uppergamma(a, x)*x` is `gamma(a + 2)/2`, `acosh(x)*exp(-x)` over
  `(1, oo)` is `besselk(0, 1)`; `atan(x)/(x*(1 + x**2))` gives a G-function
  at 1 (its value `pi*log(2)/2` numerically, not yet expanded).
- A function of `c*x**r` which the table does not hold is rewritten by its
  `rewrite('meijerg')` rule (of a `Piecewise` rule, its generic case under
  the negated conditions of the isolated parameter values), and a
  generalized hypergeometric function `pFq` (`p <= q + 1`) by its
  G-function form, each checked numerically.
- `elliptic_k(-x)` and `elliptic_e(-x)` are G-functions of `x` (they were
  G-functions of `exp_polar(2*I*pi)*x`, which no theorem took):
  `elliptic_k(-x)*exp(-x)` over `(0, oo)` has a value (was `None`).
- A formula of the table one of whose terms fails is refused (SymPy and
  the port returned the other terms alone); a factor which the table has
  only beside a step (`acos(x)*Heaviside(1 - x)`) no longer stops the
  product of two G-functions.
- The Mellin table (`integrals.mellin`) has `acot`, `asinh`, `Ai'`,
  `uppergamma`, `lowergamma`, `jn`, `elliptic_k(-x)`, and on `(0, 1)` or
  `(1, oo)` `acos`, `acosh`, `elliptic_k(1 - x)`, `elliptic_e(1 - x)`.

### Meijer G, task MF

- The conditions of the integral of a product of two G-functions over
  `(0, oo)` (`meijerint._check_antecedents`) cover the products where one
  of them vanishes on one side of a point, a `G^{u,0}_{u,u}` or
  `G^{0,u}_{u,u}` (the finite ranges `(0, b)` and `(a, oo)`): the other one
  only needs its series there. `meijerint_definite` now integrates
  `sqrt(x)*exp(x)` (`I*sqrt(pi)*erf(I)/2 + E`), `elliptic_k(x)` (2),
  `x*elliptic_k(x)` (10/9), `elliptic_k(x)/sqrt(1 - x)` (`pi**2/2`),
  `exp(x)*(1 - x)**a` and `elliptic_k(x)*(1 - x)**a` (for `re(a) > -1`) over
  `(0, 1)`, `log(1 + x/2)` and `log(1 - x)` over `(0, 1)`, `cosh(x)`,
  `sinh(x)`, `besseli` over `(0, b)`, all refused before.
- Products of two oscillatory functions whose phases are of different
  orders (`phi != 0` in cases 16 and 17 of Prudnikov–Brychkov–Marichev
  2.24.1, whose condition (14) is for `phi = 0`, as REDUCE reads it):
  `cos(x**2)*besselj(0, x)`, `besselj(0, x)*besselj(0, x**2)`,
  `sin(x**2)*besselj(1, x)/x` over `(0, oo)`, all refused before.
- Case 5 of Prudnikov–Brychkov–Marichev 2.24.1 is no longer used: it gave
  `-1/(12*sqrt(pi))` to the divergent integral of
  `(1 - 2*x)**(-3/2)*(1 - x)**2` over `(0, 1/2)`. Cases 26 and 27 have the
  upper bound `|arg(omega)| < (c* + 1)*pi` of the book (and of the
  symmetric cases 32 and 33), which SymPy's transcription lacked.
- The four cases of Luke (one function decays exponentially at one end)
  check the oscillations of the other function at the other end:
  `meijerint_definite` gave values to `x*exp(-3/(2*x))*besselj(1/3, x)` and
  `sqrt(x)*exp(-1/x)*besselj(0, x)` over `(0, oo)`, which diverge
  (`definite_integral` did not return them).
- The conditions are written in readable forms: `re(a) > 0` for
  `Abs(arg(a)) < pi/2`, `Ne(a, b)` for `Ne(b**2/a**2, 1)` with positive
  `a`, `b`, `re(r) > re(s)` for `re(r) - re(s) > 0`, the bounds on one
  expression merged and the conjuncts common to a disjunction taken out
  (see docs/conventions.md, "The conditions of the Meijer G theorems").

### Meijer G, task ME

- `meijerint_definite` over finite ranges and half lines (new module
  `integrals.meijer_substitutions`): the integral over `(0, B)` of one
  G-function by the incomplete Mellin transform, a G-function with one more
  pair of parameters, under conditions of regularity on the segment
  (`elliptic_k(x**2)*x` over `(0, 1)` is `1`, `elliptic_k(x)` is `2`; both
  `None` before); finite ranges split at the points where the arguments
  vanish (`exp(-x**2)` over `(-1, 2)`, `sqrt(1 - x**2)` over `(-1, 1)`,
  `1/(1 + x**2)` over `(-1, 2)`); half lines `(c, oo)` by the inversion
  `x = 1/u` (`elliptic_k(1/x**2)/x**3` over `(1, oo)`).
- Arguments which are not monomials, by the substitutions `u = (x - x0)**2 +
  d` (`sin(sqrt(x**2 + 1))/sqrt(x**2 + 1)` is `pi*besselj(0, 1)/2`,
  `exp(-b*sqrt(x**2 + a**2))`), `u = 1/(x - x1)` (`exp(-a*x/(1 +
  x))/(1 + x)**2`) and `u = exp(-k*x)` (`1/cosh(x)` over `(0, oo)` and the
  real line, `exp(a*x - exp(x))` is `gamma(a)`, `x*exp(-x - exp(-x))` over
  the real line is `EulerGamma`).
- `meijerint_definite(..., cases=True)` (the default): the isolated values
  of the parameters where the condition fails are integrated at the point,
  `Eq` first (`sin(a*x)*cos(b*x)/x` at `a = b` is `pi/4`), and a real
  parameter for whose one sign only the condition held gets the value at 0
  and for the other sign (`sin(r*x)/x` is `Piecewise((0, Eq(r, 0)), (pi/2,
  r > 0), (-pi/2, r < 0))`, before `(pi/2, Eq(Abs(arg(r)), 0))`); see
  `docs/conventions.md`.

### Meijer G, task MD

- New module `integrals.meijer_series`: integrals over `(0, oo)` of
  integrands with a factor which is not a G-function but a convergent series
  of exponentials there (a rational function of `exp(c*x)` whose poles in
  `exp(-c*x)` lie outside the open unit disc, the hyperbolic functions,
  `log(kappa*exp(-a*c*x)*(1 - w*exp(-n*c*x)))`, `polylog(m, w*exp(-n*c*x))`,
  `|w| <= 1`), integrated term by term by the G-function method (one
  Laplace transform of the rest for a symbolic rate) and summed in closed
  form: partial fractions, Hurwitz zeta, Dirichlet eta and beta, polylog,
  Lerch's transcendent, digamma values reflected into cotangents
  (`meijerint_series`, `zeta_mellin_transform`, `series_sum`, `lerch_sum`,
  `dirichlet_beta_value`, `exponential_series`). `1/cosh(x)` gives `pi/2`,
  `x/sinh(x)` `pi**2/4`, `x**(s-1)/(exp(x)-1)` `gamma(s)*zeta(s)` for `s > 1`,
  `x/(exp(x)+1)` `pi**2/12`, `x**(s-1)/cosh(x)` `2**(1-s)*gamma(s)*lerchphi(-1,
  s, 1/2)`, `cos(b*x)/cosh(x)` `pi/(2*cosh(pi*b/2))`, `1/cosh(x)**2` `1` (an
  Abel sum: the series of the termwise integrals diverges). The interchange
  of sum and integral is proved (Fubini for the poles at `x = 0`, Abel's
  theorem and dominated convergence for the others), with sufficient
  conditions (docs/conventions.md). `meijerint_definite` does not call it
  yet: the call belongs to `_meijerint_definite_2` (task ME).

### Meijer G, task MH

- `meijerint_indefinite` gives antiderivatives right for a complex `x` where
  it refused them (new module `integrals.meijer_branches`): the analytic
  continuation of the positive axis when the integrand is unchanged by it
  (`erf(x**3)`: `x*erf(x**3) - x**4*(x**6)**(-2/3)*lowergamma(2/3, x**6)/sqrt(pi)`,
  entire; `sin(x)*besselj(0, x)` without G-functions), otherwise the
  principal branches with the constants of the positive axis
  (`Ei(-x)`: `x*Ei(-x) + exp(-x)`; `x**2*Ei(-7*x/5)`, `Ei(-x/2)/sqrt(x)`,
  `Ci(x**2)`, `x*Chi(x**2)`, `x*besselj(1/3, x**2)`), and the piece of a
  `Piecewise` right everywhere (`1/sqrt((x - I)**2 - 1)`:
  `log(x - I + sqrt((x - I)**2 - 1))`; `Ei(x)`: `x*Ei(x) - exp(x)` in 2 s
  instead of a `Piecewise` with two G-functions in 147 s). Each rewriting
  is checked by its derivative at complex and negative points.
- `meijerint_indefinite` integrates sums and polynomials times G-functions
  term by term (`(x + 1)*sin(x)`, `(x**2 + 2*x + 3)*besselj(0, x)`,
  `(x + 1)**2*erf(x**3)`), and products of G-functions by parts, with the
  integrand found again among the terms (`x*exp(-x**2)*erf(x)`,
  `exp(-x**2)*erf(x)`: `sqrt(pi)*erf(x)**2/4`, `erf(x)**2`, `x*erf(x)**2`,
  `sin(x)*Si(x)`, `exp(-x)*Ei(x)`, `x**a*erf(x)`); new module
  `integrals.meijer_products`. All were refused.
- `meijerint_indefinite(x**a, x)` is `Piecewise((x**(a + 1)/(a + 1), Ne(a, -1)), (log(x), True))`
  instead of a `Piecewise` of G-functions on `|x| < 1` and `|x| > 1`.

### Meijer G, task MI

- `meijerint_inversion` (the inverse Laplace transform) refuses the
  exponential factors `exp(c*x)` with `c > 0` or complex, which are no
  Laplace transforms (`exp(2*x)/x` gave `Heaviside(t + 2)`, `exp(2*x)` gave
  `DiracDelta(t + 2)`); a symbolic shift gets the condition `c >= 0` for
  `exp(-c*x)`.
- `meijerint_inversion` accepts a G-function term when the forward Laplace
  transform of its inverse converges (the theorem for two G-functions, its
  value compared with the term at sample points): `1/sqrt(x + a)`,
  `exp(-a/x)/sqrt(x)`, `exp(a/x)/sqrt(x)`, `(x + a)**(-b)`, `1/x**b`,
  `exp(-a*x)/x**b` for `0 < b < 1`, whose conditions were `b >= 1` or false.
  A rewriting as G-functions which differs from the transform at a sample
  point is refused.
- New rules of the inverse Laplace transform in the new module
  `integrals.meijer_transforms` (`laplace_inversion_rules`), tried when the
  rewriting fails: powers `x**(-nu)` (condition `re(nu) > 0`), sums of
  terms with different shifts (`(1 - exp(-a*x))/x`), completed squares
  (`1/(x**2 + 2*x + 2)`, `1/sqrt(x**2 + 2*x + 5)`), partial fractions,
  rational functions of `sqrt(x)` with a shift (`exp(-a*x)/sqrt(x)`),
  quotients of gamma functions as Mellin transforms over `(0, 1)`
  (`gamma(x)/gamma(x + a)` is the transform of `(1 - exp(-t))**(a -
  1)/gamma(a)`; `beta(x, a)`), and the derivative rule for logarithms and
  inverse tangents (`log((x + a)/(x + b))`, `log(1 + a**2/x**2)`).
- New `inverse_mellin_transform(F, s, x, strip)`: the residues on both
  sides of the contour, a `Piecewise` in `x < x0` and `x > x0` with the mean
  of the one-sided limits at `x0` (docs/conventions.md); a gamma function
  whose poles lie on both sides of the strip by its recurrence
  (`gamma(s)` over `(-1, 0)` is `exp(-x) - 1`), and `1/cos` with the gamma
  functions on the right sides (`_rewrite_sin` for a negative coefficient of
  `s`; SymPy raises 'Gammas partially over the strip' on both).
- The inverse Laplace transforms give `besselj` of a real argument for
  `besseli` of a rotated one (`rotate_bessel`): `exp(-a/x)/x**nu` is
  `a**(1/2 - nu/2)*t**(nu/2 - 1/2)*besselj(nu - 1, 2*sqrt(a)*sqrt(t))`.
- New `hankel_transform`, `inverse_hankel_transform`, `sine_transform`,
  `cosine_transform`, `inverse_sine_transform`, `inverse_cosine_transform`
  (SymPy's normalisations) through `meijerint_definite`, with their
  conditions.

### Meijer G, task MJ

- `functions.special.foxh`: the Fox H-function `FoxH` (built by `foxh`,
  which returns a `meijerg` for unit scales), with its quantities `a_star`,
  `Delta`, `radius`, `mu`, its derivative, `as_meijerg` (Gauss'
  multiplication formula for commensurable scales) and `as_wright`; the
  numerical value by the series of residues (logarithmic cases included)
  at a precision raised by the cancellation, or by the Mellin–Barnes
  integral along a vertical line. The Wright function `wright_phi` and the
  Mittag-Leffler function `mittag_leffler` (`E(alpha, z)` and
  `E(alpha, beta, z)`), with their derivatives, special values and
  H-function forms; `to_foxh` rewrites G, Wright and Mittag-Leffler
  functions as H-functions.
- `integrals.foxh`: `foxh_integrate`, the integral over `(0, oo)` of one
  H-function or of a product of two whose exponents need not be
  commensurable (Mathai–Saxena–Haubold theorem 2.9, with sufficient
  conditions by Fubini's theorem): `exp(-x)*besselj(0, x**sqrt(2))` and
  `exp(-x - x**sqrt(2))`, which `meijerint_definite` does not integrate,
  are H-functions; `mellin_transform_foxh`.
- `meijerint_inversion` inverts functions of irrational powers of `s`
  (`_inflate_fox_h`): `exp(-s**(1/sqrt(2)))` is a Wright function,
  `1/(s**sqrt(2) + 1)` is `t**(sqrt(2) - 1)*E(sqrt(2), sqrt(2), -t**sqrt(2))`,
  other ones H-functions; SymPy returned None.

### Fixed (open bugs, group F)

### Diophantine and recurrences, task DB

- `solvers/diophantine_curves.py` (new, native): the integer points of
  curves in two unknowns, reached by `diophantine` and `diop_solve` (they
  raised `NotImplementedError` for these equations). Every answer is
  complete, and checked by substitution:
  - `mordell(k)`: every solution of `y**2 = x**3 + k`, by Mordell's
    reduction to the Thue equations `F(u, v) = 1` for the classical binary
    cubic forms of discriminant `-108*k`; `reduced_cubic_forms(D)` lists
    representatives of the classes (reduction theory with explicit
    bounds). `y**2 = x**3 + 17` gets its 16 solutions up to `x = 5234`,
    `y**2 = x**3 + 24` the solution `x = 8158`. When the Thue solver finds
    no units (logarithms above 64) and the form has one real root, a walk
    along the units (relative minima by LLL) finds the fundamental unit up
    to a logarithm of 236: `mordell(110)`, `mordell(197)` are solved, 2 of
    the 600 `k` with `|k| <= 300` are refused (264, 278);
  - the cubics `alpha*y**2 + beta(x)*y + gamma(x) = 0` whose discriminant
    is a shifted cube `a*(x + e)**3 + k` (`y**3 = x**2 + 2*x` with the roles
    of the unknowns exchanged), by a scaling to Mordell's equation; the
    cusp `y**2 = x**3` as the family `(t**2, t**3)`; the other Weierstrass
    cubics still raise `NotImplementedError`;
  - Runge's method: `z**m = f(x)` (`superelliptic`, and `y**2 = f(x)` with
    `f` of even degree and a square leading coefficient, as `y**2 = x**4 +
    x + 1`), and every curve whose form of highest degree has rational and
    simple real zeros (the points lie on finitely many lines);
  - curves whose real points are bounded (a definite form of highest
    degree), through the discriminant;
  - binary forms after a shift, `F(x - a, y - b) = m` and `g(F(x - a, y -
    b)) = 0`, by Thue equations.


- `integrate(sin(x)**n*cos(x)**m, x)` with symbolic integers `n`, `m`
  (sympy/sympy#29836): the Gauss hypergeometric form in `sin(x)**2`, right
  for complex `x`, with cases for the negative odd exponents (the form in
  `cos(x)**2`, and a finite sum in `tan(x)` when both are negative odd);
  `trigonometric.symbolic_sin_cos_antiderivative`.
- `manualintegrate` integrates the binomial differentials of Chebyshev's
  third case, `(m + 1)/n + p` an integer (sympy/sympy#30441), by
  `t = (a + b*x**n)**(1/s)/x**(n/s)`, which holds for every complex `x`
  (the textbook substitution only for `x > 0`); a rational integrand in `t`
  falls back on `ratint`; cases `a = 0` and `b = 0`.
- The limit of sympy/sympy#5172 under `assumptions.limits.limit` without
  any assumption: 13 s instead of more than 400, with the cases `r = -1`
  and `c = 1/2` instead of spurious cases on `c - r` and an unevaluated
  branch. Gruntz splits `(w**k*R)**c` for any `R`; the degenerate values
  of a parameter are found where the piece is undefined or a leading
  coefficient vanishes; a turning direction `oo*exp(I*pi*c)` is a value.
- `rsolve_linear` solves recurrences whose coefficients are rational in
  `c**n` (a q-analogue of Abramov's rational solutions, polynomial in `n`;
  new module `solvers.qrecurr`) instead of raising `ValueError` (V309 of
  the SymPy test dump); other coefficients that are not rational in `n`
  give `None`.
- `meijerint_indefinite` of `x**(1/4)*log(x)`, `log(x)/x**2`, `x*log(x)`,
  `sqrt(x)*log(x)**2`: under 0.6 s instead of 7 to 25 s (the check point
  `x = I` lay on the circle of convergence of the G-functions).

### Fixed (open bugs, group G)

- `definite_integral` of `x**a/cosh(x)**2` and `x**a/sinh(x)**2` over
  `(0, oo)` by two new Mellin kernels (sympy/sympy#6875: `pi**2/12`); of
  `exp(A*x**2 + B*x + C)` with products of parameters in `A, B`
  (sympy/sympy#6524); of expressions of undefined functions with an
  antiderivative, as `f(b) - f(a)` (sympy/sympy#6407); a `Piecewise` with
  conditions free of the variable is integrated branch by branch, `Eq(x, c)`
  conditions weigh nothing and `Ci`/`Chi` with a logarithm are integrated as
  series, so that the integral of `sin(x*y*z)` over `[0, pi]**3` is a
  hypergeometric value (sympy/sympy#5741); the cases of an unevaluated inner
  integral are no kinks of the outer one (sympy/sympy#6427: the bound
  variable appeared in the condition).
- `indefinite_integral` of `sqrt(A + A*sin(u))` and the like (continuous on
  the real line, sympy/sympy#5677), of `tan(u)**(m/n)` (sympy/sympy#7051), of
  `exp(p*x)` times sines and cosines of linear arguments (sympy/sympy#4232),
  of `x**(s - 1)*hyper(a, b, k*x**m)` and of derivatives of undefined
  functions.
- `limit` of a sum whose upper limit is the variable is the series, with the
  limit unevaluated where it may diverge (sympy/sympy#6491).
- `summation` of exponentials `exp(-l1*i - l2*j)` as powers, with the cases
  where their ratio is 1 (sympy/sympy#5953).
- `series` of `(N - 1)**D` at `0` with a symbolic `D` raised `PoleError`;
  `1/(N**D - 1)` is kept as a coefficient (sympy/sympy#6235,
  sympy/sympy#6236).

### Fixed (open bugs, group E)

- `Poly` over `EX` and over composite domains with number generators
  (sympy-extras#75): `Poly(x - pi, x)` is over `ZZ[pi]`,
  `Poly(x*sin(1) + 1, x)` over `ZZ[sin(1)]`, `Poly(x**2 - sqrt(2), x)` and
  `Poly(x - CRootOf(z**5 + z + 1, 0), x)` over `EX`, as SymPy's
  `construct_domain` chooses (they raised `CoercionFailed`, "not ported
  yet"). Over `EX` the arithmetic, `div`, `exquo`, `gcd`, `lcm`,
  `cofactors`, `cancel`, `monic`, `resultant`, `discriminant`, `diff`,
  `eval` and `sqf_list` (one generator) are SymPy's, and `factor_list`
  gives the polynomial itself; `domain='EX'` is accepted. `gcd`, `lcm` and
  `resultant` of expressions with algebraic coefficients still compute over
  their number field first. `sqf`, `sqf_list`, `gcd`, `resultant`,
  `discriminant`, `apart` and `roots` now answer for coefficients such as
  `pi` (`gcd(x**2 - pi**2, x + pi, x)` is `x + pi`), and the definite
  integrals of polynomials times absolute values with such coefficients
  are computed by cases. The domains with floats (`RR`), `I` (`ZZ_I`) and
  algebraic fields `QQ<sqrt(2)>` in `Poly` are still not ported.

### Fixed (exponentials of imaginary arguments over the reals)

- `solve` and `solveset` over the reals took `exp(I*x)` for a real
  exponential, which has no period: `exp(I*x) + 1 + exp(-I*x) = 0` had no
  real solution (it has `2*pi*n +- 2*pi/3`), `exp(I*x) = 1` had `0` alone
  and `exp(2*I*x) + exp(-2*I*x) = 1` none. Such equations are now solved
  over the complex numbers and their real solutions kept; the
  transcendental solver declines them. Found while fixing
  sympy/sympy#30448.

### Fixed (open bugs, group C)

- `summation(binomial(6, k), (k, 0, m))` and other sums of a summand with
  finitely many nonzero terms to a symbolic limit are a `Piecewise` of the
  partial sums (sympy/sympy#31943); a limit `(k, Interval(...))` of a sum or
  a product runs over the integers of the interval, open ends excluded
  (sympy/sympy#14587); a sum of a `Piecewise` whose branch cannot be summed
  keeps that branch as a sum and sums the others (Wester's R23, V303).
- `rsolve_linear` solves `F(n + 1, x) = a(n)*F(n, phi(x))` by the iterates of
  `phi` (sympy/sympy#11063: `2**n*t`, not `t`).
- `solveset` over the integers solves `Mod(K*B**x + C, m) = r`
  (sympy/sympy#31048), and over the reals the equations with `Abs`, `sign`
  and real roots of polynomials by the pieces on which their signs are
  fixed (sympy/sympy#25711); `solve` lists the integer solutions in a
  bounded range when its condition is decided at each (sympy/sympy#26632,
  with `Mod`).
- `simplify(floor(x) + ceiling(-x))` is 0 (sympy/sympy#30300); `trigsimp` and
  `simplify` rewrite exponentials of imaginary arguments as trigonometric
  functions when shorter (sympy/sympy#30649); `besselsimp` uses the
  recurrence with symbolic orders and collects the result
  (sympy/sympy#29905).
- `apart` with floats decomposes the rational numbers they store instead of
  raising `CoercionFailed` (sympy/sympy#11795).
- `image_set` of a closed interval, or an intersection of closed intervals,
  under a monotone polynomial is an interval, under a condition on the order
  of symbolic ends (V224).

### Added

- `solve` over the integers writes the solutions of a homogeneous quadratic
  equation in three unknowns, `2*x**2 + y**2 = 2*z**2`, as families
  `k*(X(p, q), Y(p, q), Z(p, q))` (`solvers.conics`); it was left as a condition.
- The docstring of `solve` and docs/conventions.md say that only exact
  solutions are returned, and that a problem may stay unsolved even when it
  has numerical solutions.

### Fixed (open bugs, group D)

- `Poly.discriminant` over a polynomial ring, for degrees up to 5, is the
  generic discriminant with the coefficients put in: a cubic in `w` over
  `ZZ[x, y, z]` with 64-term coefficients takes 0.7 s (more than 5 min
  before), a quadratic 0.03 s (4.6 s) (sympy/sympy#30517).
- `diff(exp(P), x, n)`, `P` a polynomial of degree 2 or more, `n >= 3`, comes
  from a recurrence on polynomials as `Q*exp(P)` with `Q` expanded: the 60th
  derivative of `exp(x**3 - 2*x)` takes 0.03 s (4 s) (sympy/sympy#31330;
  docs/conventions.md).
- `minimal_polynomial` of sums, products and powers of angles at rational
  multiples of pi (with `i`, the golden ratio and square roots of
  rationals) computes in the cyclotomic field
  (`polys.numberfields.cyclotomic`): the five zero tests of
  sympy/sympy#31643 take milliseconds each (minutes before).
- `ExprMatrix.norm(ord)` (Frobenius, 1, 2, -2, oo for matrices; the vector
  norms) and `ExprMatrix.condition_number()` (`matrices.norms`): the extreme
  singular values of a matrix of numbers by their numerical order, `oo` for
  a singular matrix (sympy/sympy#31979; docs/conventions.md).
- `latex` and `pretty` print an element of a sparse fraction field as a
  fraction (`\frac{x}{y - 1}`; a `TypeError` before), and the interactive
  printers no longer take an element of a ring or of a fraction field for a
  list of monomials (sympy/sympy#30844 LP21).
- sympy/sympy#30609 (the lex Gröbner basis over `QQ(b, c)`) was already fast
  here (F4, and grevlex + FGLM in `Ideal`): a regression test pins it.

### Fixed (SymPy's recent issues, group C)

- `solveset`, `solve_transcendental` and `assumptions.solve.solve` keep the
  domain of logarithms which expanding cancels: `log(x) - log(2*x) +
  log(2) = 0` is `Interval.open(0, oo)` over the reals (was the whole line)
  and `Complement(Complexes, {0})` over the complex numbers (was
  `Complexes`, and `EmptySet` from `solve`); `log(2*x) - log(x) - log(2) +
  x + 1 = 0` has no real solution (was `{-1}`). The polynomial translation
  of `assumptions.facts` no longer takes such a formula for a polynomial
  (sympy/sympy#31254).
- `RootSum.diff` differentiates the roots of a polynomial depending on the
  variable (`RootSum(t**3 + x*t + 1, Lambda(t, t**4)).diff(x)` is `4*x`, was
  0), unevaluated when the roots are not simple (sympy/sympy#31179).
- `minimal_polynomial` of `sec`, `csc` and `cot` at rational multiples of
  pi (was `NotAlgebraic`, sympy/sympy#31643).

### Fixed (SymPy's recent issues, group X)

- `matrices.statespace.realization` raises `ValueError` for a transfer
  function with a zero denominator, also a floating-point one such as
  `(s + 1)/0.0`, or another infinite value; it returned a system with
  `D = zoo` (sympy/sympy#31826).
- `matrices.calculus.hessian` differentiates each mixed partial derivative
  once and returns a symmetric matrix: about half the time on large
  expressions (sympy/sympy#30186).

### Fixed (open bugs, group B)

- Definite integrals that stayed unevaluated now have values:
  `1/(x*sqrt(1 - log(x)**2))` over `(1, E)` (sympy/sympy#31029),
  `log((1 + cos(x)/2)/(1 - cos(x)/2))/cos(x)` over `(0, pi)` (#30869),
  `(exp(I*x) + exp(-I*x) + 1)/(a + b*x)` over `(0, 2*pi)` with cases (#30448),
  a finite `Sum` of delta functions (#31320), `(cos(x**2) - cos(x))/x**2` over
  the real line (#22487), the beta = 0 Selberg integral of
  `Abs((t1 - t2)*(t1 - t3)*(t2 - t3))` (#6416), `(z**(I/2))**I` and
  `log(z**I)**2` over `(0, 1)`.
- `exp(I*t)**I` over `(0, 4*pi)` gave `1 - exp(-4*pi)`: the jumps at the branch
  cut are taken into account, `4*sinh(pi)`.
- The value for `0 < t2, t3 < 1` of `Abs((t1 - t2)*(t1 - t3)*(t2 - t3))` over
  `t1` in `(0, 1)` ignored the order of `t2` and `t3`; the numerical check
  passed it because it sampled `t2 = t3`. Parameters are now sampled at
  distinct values first.
- New `set_integral` integrates over a union of intervals and points
  (#9189).
- The integral with decimals of #14637 takes 3 s instead of 80 s.
- `manualintegrate` does the binomial differentials
  `x**m*(a + b*x**n)**p` with `(m + 1)/n` an integer (#30441), roots of
  linear fractions `((a*x + b)/(c*x + d))**(p/q)` (#30438) and
  `1/(a + b*x + c*x**2)**n`, with cases for the parameter values where the
  generic formula divides by zero.

### Fixed (open bugs, group A)

- `O(1, (n, oo)).contains(1/(1 + floor(sqrt(n)) - sqrt(n)))` raised
  NotImplementedError and `order(floor(sqrt(n)) - sqrt(n), (n, oo))` ValueError:
  order terms of functions which jump are undecided (`None`), the order term of
  such an expression is the expression (sympy/sympy#31933).
- The antiderivative of `1/(x*sqrt(x**2))` (the case `a = 0` of
  `1/(x*sqrt(x**2 - a**2))`) was `-sign(x)/x`, wrong for complex `x`; it is
  `-sqrt(x**2)/x**2` (sympy/sympy#30236).
- `log(zoo*b)` is no longer possibly finite: `0*log(zoo*b)` is `nan`, and
  `(log(c/a**5)/(3*log(a))).subs(a, 0)` is `nan`, not 0 (sympy/sympy#17528).
- `reliable_value` took two evaluations which were both 0 for an agreement:
  a value whose digits all cancel is evaluated again at 1024 bits at least
  (`log(1 + 10**-100)` is `1e-100`, it was 0); sums of logarithms of
  rationals which cancel are proved 0.
- The native `meijerint_indefinite` refuses its antiderivatives which are wrong
  at complex points (`erf(x**3)`, `Ci(x)`, `Chi(x)`, `Ei(-x/2)/sqrt(x)`,
  `1/sqrt((x - I)**2 - 1)`; they are kept for a real `x`), and writes
  `log(1/x)` as `-log(x)`, which was wrong on the negative axis.
- `limit(Abs((1 + (-2)**x)/(1 + (3*I)**x)), x, oo)` is 0 (was
  NotImplementedError): moduli of sums by their dominant term
  (sympy/sympy#31871).
- `limit(exp(x)*erf2(exp(-x), 2*exp(-x)), x, oo)` is `2/sqrt(pi)` (was
  NotImplementedError, functions of several arguments; sympy/sympy#30641).
- The limit of sympy/sympy#5172 under `r > 0` is found with its cases on `c`
  (the case `c > 1` stayed unevaluated); `zoo` times a function which cancels
  to 0 has the limit `nan`.
- `Subs(Derivative(f(x, y, z), x), y, g(x, z)).series(z, 0, 2)` is the Taylor
  series (it was the `Subs` itself; sympy/sympy#21394).
- `Integral(exp(x), x).series(x)` is evaluated (it stayed unevaluated), and the
  series of indefinite integrals at another point, from the left and at `oo`
  were wrong; the substitution of `g(u)` for the variable of an indefinite
  integral is a change of variable: `Integral(f(x), x).subs(x, k)` is
  `Integral(f(k), k)`, it was left unchanged (sympy/sympy#11394, #11388).

### Fixed (bugs of the Python code noted by the Rust port)

- `limit_seq(fibonacci(n + 1)/fibonacci(n), n)` gave accumulation bounds whose
  two ends are both the golden ratio, written in two ways: equal limits of the
  even and the odd terms are recognised, and the limit is `GoldenRatio`.
- `expand(log(-sin(sin(12))) + I*pi, force=True)` never returned: with `force`,
  a negative factor of a logarithm was split off as `log(x)`, which evaluates
  back to `I*pi + log(-x)`. A negative factor is now treated as without `force`.
- `settings.configure` changed the settings before refusing an invalid
  `groebner_algorithm` or `time_scale`, and left them changed: the arguments are
  validated first.

### Fixed (powers of zoo; found with sympy/sympy#2787)

- `expand_power_exp` split `zoo**(k - n)` into `zoo**k/zoo**n`, which is `nan`
  at `k = n` where the power is 1; an infinite base is no longer split.
- The geometric sum formula was used with a base 0 or `zoo`: the sums of
  `zoo**k`, `zoo**(k - n)` and `0**(n - k)` over `0 <= k <= n` were 0 (they are
  `zoo`, 1 and 1); they stay unevaluated.

### Fixed (SymPy's recent issues, group A)

- `hyperexpand` of a hypergeometric series which divides by zero (a lower
  parameter `-m` reached before an upper `-n`, `n <= m`, ends the series:
  `hyper([-2], [-1], z)`) was `oo`, as in SymPy; the series is undefined
  and stays unevaluated (sympy/sympy#30708).
- `limit` of an expression with `Min` or `Max` raised `NotImplementedError`
  (`limit(Min(x, x**2, x**3), x, 0)`, as in SymPy); they are written with
  `Abs` for real arguments: 0 (sympy/sympy#30586).
- `Product(n, (n, 1, 4)).evalf()` stayed unevaluated; a product with
  integer bounds is multiplied factor by factor: 24.0 (sympy/sympy#30925).

### Fixed (SymPy's recent issues, group B)

- `indefinite_integral` checks at complex points the antiderivatives of
  every non-integer power of an exponential of the variable:
  `1/(x*sqrt(exp(x)))` got `Ei(-x/2)`, wrong for `pi < im(x) < 3*pi`; it is
  now unevaluated for a complex `x` (sympy/sympy#30495, #30437).
- `meijerint_indefinite` checks its antiderivative at complex points and
  with negative parameters and returns `None` when it is wrong:
  `erf(x**3)` (so `indefinite_integral(erf(x**3), x)` is now unevaluated for
  a complex `x`), `(b + x)**(-a)`, `(a/sqrt(x**2 + a**2))**3`,
  `1/sqrt((x - I)**2 - 1)`; `Ci(x)`, `Chi(x)` get `x*Ci(x) - sin(x)`
  without SymPy's `x*(log(x**2)/2 - log(x))` (sympy/sympy#30430).
- `manualintegrate`: a substitution whose derivative vanishes at a parameter
  value gets that case (`1/(1 + exp(n*x))` at `n = 0` was `zoo`,
  sympy/sympy#30599); a quadratic denominator whose leading coefficient may
  be zero gets that case (`A*x/(a*x**2 + b*x + c)` at `a = b = 0` was `nan`,
  `1/(a + b*x**2)` at `b = 0` was `zoo`, sympy/sympy#30443).
- Kronecker delta sums keep Karr's reversed ranges with a symbolic limit:
  `summation(KroneckerDelta(i, 1), (i, 2, n))` was 0 at `n = 0`, not -1
  (sympy/sympy#31252).
- `order(exp(1/n) - 1, (n, oo))` is `O(1/n, (n, oo))`, not `O(1, (n, oo))`
  (sympy/sympy#31925); `O(n**2, (n, oo))` contains `n**(2 + 1/n)`
  (sympy/sympy#31923).
- The leading term of a `Piecewise` keeps a condition on the parameters only:
  `limit(Piecewise((0, Ne(a, 0)), (x, True)), x, a)` was `a`
  (sympy/sympy#30249).

### Fixed (SymPy's Wrong Result issues, group A)

- `expand((A + B)**2)` of noncommutative `A`, `B` used the multinomial
  theorem and gave `A**2 + 2*A*B + B**2`; it is `A**2 + A*B + B*A + B**2`.
  `factor` and `factor_nc` no longer write `A**2 + 2*A*B + B**2` as
  `(A + B)**2` (sympy/sympy#6225).
- The derivative of a `Piecewise` at a branch which holds at one point
  (`(1, True)` after `(sin(x)/x, Ne(x, 0))`) is the common limit of the
  derivatives of the branches on both sides when the function is continuous
  there, `nan` at a jump or a corner, and the value of that branch alone
  stays unevaluated when a limit is not found: the
  second derivative of that `sinc` at 0 was `0`, it is `-1/3`
  (sympy/sympy#11402).
- `exp(f(x)).is_polynomial(f(x))` and `exp(f(x)).is_polynomial(x + 1)` were
  `True`; a generator which is not a symbol is a variable, as for `Poly`
  (sympy/sympy#20583).
- `ask` of the core checks the facts of every subject for consistency, not
  only of those in the proposition: `ask(Q.positive(x), Q.positive(x) &
  Q.positive(y) & Q.zero(y))` was `True`, it raises `ValueError`
  (sympy/sympy#25349).
- `x - x` (and `2*x - x`) of an infinite `x` is `nan`, as `oo - oo`; it was
  `0` (sympy/sympy#27881).
- `(a**b).is_extended_real` and `is_extended_nonnegative` of a positive `a`
  and an extended real `b` were `True`, but `1**oo` is `nan`; they are
  `None` unless the exponent is finite or the base infinite or a number
  other than 1 (sympy/sympy#30619).

### Fixed (SymPy's Wrong Result issues, group B)

- `definite_integral` of an integral without parameters with decimals in it
  integrates the decimals as the rationals they are written as and evaluates
  the exact value: `v**2*exp(-1.0*v**2)` over `(10, oo)` was about `-3.8e-14`
  for `1.87e-43` (sympy/sympy#14637); `(1 - x**2)**0.5/(4*x)` gets a value
  (sympy/sympy#23494).
- `evalf` raises its working precision once more when a sum is still short of
  bits at its limit: `(1 - erf(15)).evalf()` was `9.14e-100` for `7.21e-100`.
- `Integral.evalf` leaves an integrand with a delta function of the variable
  unevaluated instead of `0.0` (sympy/sympy#17546), and integrates
  `sin(x)/x` over `(-1, 1)`, whose quadrature node 0 is `0/0`
  (sympy/sympy#4706).
- `meijerint_indefinite` of a negative variable writes it `-y` for a positive
  `y`: `sin(x)/x` gave `-Si(x)` (sympy/sympy#4706); for a variable not known
  positive it checks its antiderivative at negative points and returns
  `None` for SymPy's wrong ones (`1/(x*sqrt(x**2 - 1))`, sympy/sympy#18060,
  sympy/sympy#30319).
- `definite_integral` of `exp(-(x - x0)**2)/sqrt(x)` over `(0, oo)` gives the
  value for both signs of `x0` instead of the one for `x0 > 0`
  (sympy/sympy#12626).
- `indefinite_integral` checks an antiderivative of an integrand with
  `exp(u)**v` or `log(exp(u))` at complex points: `x*exp(x)**x` is left
  unevaluated instead of `exp(x**2)/2`, wrong for `|im(x)| > pi`
  (sympy/sympy#13280).
- `hyperexpand` keeps a G-function whose Slater expansion still has hyper
  functions outside their disc of convergence: with decimal parameters it
  had the wrong sign (sympy/sympy#23494).

### Fixed (SymPy's Wrong Result issues, group C)

- `limit` of `airybi(x)*x**(1/4)*exp(-2*x**(3/2)/3)` at `oo` was 0; it is
  `1/sqrt(pi)` (sympy/sympy#10804). Gruntz's algorithm now writes `airyai`
  and `airybi` at an argument going to `oo` with the exponential factored out
  (the helpers `AiryAis`, `AiryBis` of `functions.special.bessel`).
- `limit` of `(-1)**(k + 1)*bernoulli(2*k)*(2*pi)**(2*k)/(2*factorial(2*k))`
  at `oo` was 0 (sympy/sympy#6909), and so were those of `bell(k)*exp(-k)`
  and `subfactorial(k)/factorial(k)`. Functions growing faster than any power
  of their argument (`bernoulli`, `euler`, `bell`, `genocchi`, `andre`,
  `partition`, `motzkin`, `tribonacci`, `lucas`, `subfactorial`) now leave
  the limit unevaluated.
- `gruntz(O(1/x, (x, oo)), x, 0)`, `gruntz(O(x, (x, oo)), x, 0)` and
  `gruntz(O(1, x), x, 0)` were 0; they raise `NotImplementedError`
  (sympy/sympy#2865).

### Fixed (errors found by the Rust port: #78)

- `chebyshevt(1/x, a).aseries(x)` and the same for `chebyshevu` raised
  `TypeError`: a factor free of the variable has the order term `O(1)` (its
  own order term could be 0).
- `multigamma(1/X, a).limit(X, 0)` and `multigamma(X, a).limit(X, oo)` raised
  `NonRealComparison`; they stay unevaluated.
- `zeta(s, a)` and `dirichlet_eta(s, a)` have numerical values at an integer
  `a <= 0` with `re(s) < 0`, where mpmath gives `nan`: `zeta(-1 + I, 0)` is
  `zeta(-1 + I)`, and `zeta(s, -1)` adds `(-1)**(-s)` (the limits from the
  right in `a`).
- `partition(n)` stays unevaluated above n = 855000 (the bound of the Rust
  port), instead of `MemoryError` or `OverflowError`.
- `parse` raises `ParseUnsupported` for a known function with a wrong number of
  arguments (`sin(x, 2)`), and `jn_zeros` accepts the integers of the core.

### Fixed (performance: #79)

- `lie.symmetries` of the radial gas dynamics equations (three PDEs) ran out
  of 4 GB of memory since 45d048f4, which solves the leading derivatives of a
  system together: the invariance conditions are brought to lowest terms by
  dividing out the irreducible factors of their small denominators, not by a
  heuristic gcd of polynomials in many variables. The 4 symmetries take 8 s
  and 0.1 GB again.

### Fixed (integrals and partial fractions: #75 and #77)

- The integral of a pole of even order with symbols in the range has all its
  cases: `1/x**2` over `(a, b)` was unevaluated for `a < 0 < b`, where it is `oo`.
- A divergent integral over `(0, b)` has the sign of the orientation: `1/x**2`
  over `(0, b)` was `oo` for every real `b`, and is `-oo` for `b < 0` and 0 for
  `b = 0`.
- `1/((x - a)*(x - b))` over `(0, 1)` was `nan` at `a = b = 2`: it has a case
  `Eq(a, b)`.
- `risch_integrate` joins `2**x*exp(x)*exp(x/2 + 1)` into one exponential
  (`NotImplementedError`).
- `Poly.div` of polynomials in several variables, with parameters too.
- Inverse Laplace transforms of rational functions of `sqrt(s)` with simple poles.
- `summation` knows Dixon's identity (a product of three binomials over every
  integer).
- Integrals along a complex segment which ends on the cut of a logarithm:
  `log(z)/z**2` from `-I` to `-1`.
- `apart`, also with `full=True`, of fractions with parameters and algebraic
  numbers together: `1/((x**2 + a)*(x - I))`.

### Fixed (integrals and printers, from the lists reported to SymPy)

- Antiderivatives of sines, cosines and hyperbolic functions over a linear
  denominator, `cos(2*x)/(3*x + 2)`, in `Ci`, `Si`, `Chi` and `Shi`.
- Finite sums are integrated term by term.
- `mellin_transform` of a sum of terms, and of a power cut by a step
  (`(1 - x)**(b - 1)*Heaviside(1 - x)`).
- `latex` and `pretty` of the elements of a polynomial ring print the polynomial,
  not the list of its terms; `srepr` of a `Poly`.

### Fixed (equations left unsolved, from the lists reported to SymPy)

- `solveset` solves equations of two exponentials with different bases
  (`5**x = 7**x`, `a**x = b**x`, `x**z*y**z = 2` for `z`), with the cases where
  the bases or the difference of the exponents vanish, and `b**u(x) = c`.
- Over the reals, `solveset` solves sums of logarithms (`log(x - 3) + log(x + 3)
  = 0`), equations in `sin(x)` or `cos(x)` alone (`3**cos(x) = cos(x)**3` has no
  solution) and identities (`log(exp(2*x) + 1) + log(1 - tanh(x)) = log(2)`).
- An equation whose left side has a positive real part, as
  `root(x + 1, 3) + root(x**2 - 2, 5) + 1 = 0`, has no solution.
- Inequalities `abs(a*x + b) < c` and `k*x**2 < c` with functions of parameters
  in the coefficients, by the sign of the coefficient.
- `solve` lists the integer points of an ellipse (`x**2 + y**2 + 3*x = 5`).
- `solve_system` solves systems such as `2**m = 2**(2*n)`, `4*2**m = 2**(4*n)` for
  real unknowns.
- `factor(x**2 - 2, extension=[...])` with several generators does not build
  their whole field when one of them splits the polynomial.
- `residue` at a pole of symbolic order: `exp(z)/(z - c)**n`.
- `dsolve` solves homogeneous equations with `sqrt(x**2 + y**2)`, and gives
  solutions with `asinh` explicitly.
- Eigenvalues and Jordan forms of matrices with undefined functions, or with one
  elementary function of the symbols, in the entries.

### Fixed (known bugs: #77 and the lists reported to SymPy)

- `is_hermitian`, and with it `ldl`, `cholesky`, `inertia` and
  `congruence_diagonalize`, compare the entries as quantities: a matrix with
  `cos(x)**2 + sin(x)**2 - 1` against 0 was "not symmetric".
- `diff` puts the variables of a derivative in the canonical order, as SymPy's:
  `f(x, y).diff(x, y) - f(x, y).diff(y, x)` is 0. **A visible change**:
  `f(x, y).diff(y, x)` is `Derivative(f(x, y), x, y)`.
- `diff` with respect to an undefined function, `(a*f(x)).diff(f(x))`
  (`TypeError`).
- `order(1/sin(x), (x, oo))` was `O(1)`; an unbounded oscillation keeps its form.
- `Integral(cos(x + y), x).subs(y, x)` was `Integral(cos(2*x), x)`; it is a
  `Subs`, whose `doit` is `sin(2*x)`.
- The antiderivatives of `sqrt(1/x)*log(x)` and `x**a*log(x) + log(1/x)/x` were
  wrong for `x < 0`.
- `srepr` keeps the `nargs` of a function; the `repr` of a `DomainMatrix` over
  `QQ` has `Fraction(1, 2)`, not `1/2`; LaTeX with a decimal comma separates the
  parameters of `jacobi`, `Ynm`, `Znm` and `betainc` by `;`.
- `docs/conventions.md` has five more decisions (a delta at an end of the range,
  the derivative with respect to a function, the gamma form of `binomial`,
  symbols and points, the order in `srepr`).

### Fixed (limits, rounding functions, numerical values)

- The limit of `x*Subs(Derivative(f(x), x), x, 0)` at `oo` had the wrong sign,
  and that at 0 raised `TypeError`.
- The series of `ceiling(x)` and `floor(x)` at `oo` for an `x` which is not known
  to be real raised `ValueError`; it is `x + AccumBounds(0, 1)`, and so for sums
  and multiples (`2*floor(x) + 1/x`).
- The numerical values of `lerchphi(z, s, a)` and `stieltjes(n, a)` for a complex
  `a` were wrong, and that of `stieltjes(n, a)` for a negative `a` did not end.
- `assoc_legendre(n, m, 1)` is 0 for `re(m) < 0` (it had an infinite value for a
  complex `m`); an unevaluated `Legendre` of an integer order has its value
  (`TypeError`); `gegenbauer(n, a, x)` at a pole and `floor` or `ceiling` of an
  infinite value stay unevaluated (`ValueError`).
- `ratsimp` of an expression with `zoo` did not end.
- The derivative of `meijerg` in a parameter raised `TypeError` when two others differ
  by an integer only after `simplify` (`sin(a)**2` and `-cos(a)**2`).

### Removed (`UnevaluatedExpr`)

- `sympy_extras.core.UnevaluatedExpr`. The classes of the core do not evaluate:
  `Mul(x, x)` is the product which SymPy writes `x*UnevaluatedExpr(x)`. An
  `UnevaluatedExpr` of SymPy is kept as a node of SymPy, which `doit` evaluates.

### Documentation (behaviour decisions, README)

- `docs/conventions.md` lists the decisions between defensible behaviours
  (undefined points, exceptional parameter values, departures from SymPy) with
  their reasons and alternatives; the docstrings of `simplify`, `rank`, `rref`,
  `linear_solve`, `gcd`, `expand`, `indefinite_integral` and
  `is_antiderivative` state theirs.
- `README.md` describes the project as it is: a native core and native modules
  which do not import SymPy, on the way to a standalone library. The
  descriptions in `pyproject.toml`, `AGENTS.md` and the package docstring agree.

### Documentation (undefined points)

- `docs/assumptions.md` states the convention of `assumptions.refine.simplify`
  where a side of a relation is undefined: `Ne(1/x, -1)` excludes `x = 0`, as in
  `solve`. The behaviour is unchanged.

### Fixed (time limits)

- A time limit is no longer lost when its timer fires while the limits are
  being updated: on a loaded machine the computation then ran for hours.

### Fixed (limits of an integer variable)

- The terms with `1/gamma(a)`, `a` an integer which tends to `-oo`, are 0: the
  limit of `1/gamma(3 - k)` at infinity stayed unevaluated.

### Fixed (against the bug dumps sympy/sympy#31294 and sympy/sympy#31296)

- `karr_sum`, `gosper_sum` and `summation` to infinity take the limits of the
  antidifference instead of substituting `oo`: the sum of `k*beta(k, 3/2)`
  (the infinite mean of a Yule-Simon distribution) is `oo` (was
  `2 - oo*beta(oo, 3/2)`), `karr_sum` of `k**2/2**k` is 6 and of
  `harmonic(k)/(k*(k + 1))` is `pi**2/6` (were `nan`). `karr_sum` returns `None`
  where the limit is not known (`w**k`: was `(w**oo - w)/(w - 1)`).
- Sums up to `floor(z)` or `ceiling(z)` are evaluated as sums up to an integer
  parameter: `(-1)**k*binomial(2, k)*(z - k)**2` (the distribution function of a
  sum of uniform variables) raised `CoercionFailed`; it stays unevaluated.
- `hyperexpand` with parameters such as `sqrt(2)`, `pi` or `floor(z)` raised
  `CoercionFailed`.
- `multiplicity(1/7, 7)` is -1 (was 0); it did not end for `p = 1` and a fraction,
  for `p = -1/7`, nor for `n = 0`, which is a `ValueError`.
- `is_strong_probable_prime` and `is_strong_lucas_probable_prime` raise
  `ValueError` for even numbers and numbers below 3 (they did not end for 1).
- `expand_log` of the unevaluated `log(-8)/log(-2)` was 3, and of `log(-2)` with
  `factor=True` 0.
- Step-by-step equations in powers of large integers with a common root
  (`(b**2)**x` and `b**x` for `b = 10**20 + 39`) were not solved, or raised
  `OverflowError`.

### Fixed (assumptions and logic, against the bug dump sympy/sympy#31291)

- `ask`: `Q.imaginary(log(x))` with `x` not imaginary (`log(-1)`), `Q.real(x**(-1/2))`
  with `x >= 0`, `Q.positive(Abs(x))` with `x` not real, and `Q.zero(exp(x))` at
  `x = -oo` had wrong definite answers. Sums, products and powers of symbols said
  to be extended real or infinite are not known to be extended real (or 0) where
  they may be `oo - oo`, `0*oo` or `1**oo`; a negative power of an infinite base
  is 0; a comparison of numbers which are not real, `Q.gt(1 + I, 0)`, is `None`
  and no longer raises.
- `X > -oo` and `X < oo` are no longer taken for true for an extended real `X`, or
  for a symbol which the assumptions say may be infinite: `simplify((X > -oo) &
  (X < 1))` was `X < 1`.
- The core's `refine` uses the assumptions for `sign(x)` and `exp(I*pi*n)`.
- `ite(Eq(a, b), b, c)` is no longer `c` when `a` is a symbol; `to_anf` rewrites
  `ITE`; a relation or predicate of compound arguments is a literal of the
  normal forms (`to_cnf(Implies(Q.positive(x + 1), a))` raised `ValueError`);
  `simplify_univariate` with a pole at an endpoint no longer raises.
- `to_dnf` of the negation of an `Xor`, of `Equivalent` and of `ITE` is the short
  disjunction (five variables under `Not(Xor)` did not end), and so differs from
  the form SymPy 1.14 prints.

### Fixed (sets, sums and products, against the bug dump sympy/sympy#31288)

- `{x, 1} - {1}` is `Complement({x}, {1})` (was `{x}`, wrong at `x = 1`).
- The ends of intervals are compared by value: the union of `[0, 1/2)` and
  `(0.5, 1]` was `[0, 1]`, `interval(0.5, 1/2)` is a finite set.
- `is_subset` and `is_finite_set` of an interval which may be empty
  (`Interval(0, x)`) are `None`, not `False`; the relation of `(0, x) | (x, 2)`
  holds for every `x`; `is_proper_subset` of two equal sets written differently
  is `False`.
- Sums of polynomials from `-oo` have the sign of the leading term (`k**3` was
  `oo`); `zeta(z, -oo)` is no longer a value; `(-k - I)**(-3/2)` had the wrong
  sign, and the zeta function is not used where the branch is not known.
- `Sum.euler_maclaurin` with `eps` stops only when all the terms left are small
  together, their bound being the error (`Sum(1/k**2)` was 0.28 off).
- The product of `base**x` is the power of the product of the bases only for an
  integer `x` or bases known not to be negative (`sqrt(k - 5)` from 1 had the
  wrong sign); it stays unevaluated otherwise.
- Sums and products with reversed limits which are not evaluated came back
  negated and inverted; a free symbol named as a bound one took its
  assumptions; `RecursionError` on products of unevaluated products.
- Products with two Kronecker deltas forgot the range of the position of one of
  them; the sum of `KroneckerDelta(a*k, j)` has cases for `a = 0`.

### Fixed (series and limits, against the bug dump sympy/sympy#31282)

- `limit`: terms with an exponential which the leading term had cut
  (`(sqrt(1 + y + y*exp(-1/y)) - sqrt(1 + y))/y` at 0 was `1/2`), a variable
  with a sign assumption going the other way (`m + sqrt(m**2 + 1)` for a
  negative `m` was `-oo`), `Abs` and `arg` of complex arguments,
  `rf(x**2, x)/x**(2*x)` (`oo`), real bounds for `cos(log(x))` at `x < 0`,
  `oo` for `exp(1/x**2 + I/x)` (`zoo` now), a hang on oscillations of radical
  arguments, `ValueError` from two-sided limits with one side unknown.
- `Ei(-w)` and `li(1 + w)` in a sum: the one-sided limit at `w = 0` had a
  spurious `I*pi` for a symbol without assumptions.
- `residue` at an essential singularity: `x**2*exp(1/x)` had the residue 0;
  `getn()` of `O(x**2*exp(1/x))` raises instead of 2.
- `order`: `sqrt(x)*sqrt(x + 1) - x` at infinity was `O(0)`; `O(x + y)` at
  infinity in both variables contained `x*y`; a variable may be replaced by
  the other one; `x - 1 + O(x - 1, (x, 1))` is absorbed; the order of 0 is 0.
- Series at infinity of multiples of `erf`, `erf(-x)`, `erf` at `-oo`.
- `fps`: derivatives and integrals at infinity, from the left and at other
  points; fractional powers at other points than 0; compositions, inverses
  and products use the terms, not the formula below its first index;
  logarithms and negative powers in `truncate`; parameters in factors with
  `x` (`exp(b*x)*sin(x)`); no hang for `atan(x/(1 + x))` nor for fractional
  powers at infinity. A sum with a term without a formula stays unevaluated.
- Fourier series: `shiftx` and `scalex` move the interval too (sums of series
  on other intervals stay unevaluated); sums in two variables; sums of a
  finite and an infinite series in either order.
- Sequences: a parameter with the name of the index was captured; periodic
  sequences with different first points; multiples of `RecursiveSeq`;
  `Integer` indices, negative indices and slices as for Python lists.
- `abs` of `AccumBounds` with bounds of unknown sign; `singularities` and
  `discontinuities` know `gamma`, `zeta`, `li`, `Ei`, ..., `acot` and `floor`.
- `expand_func(lerchphi(z, s, a))` uses ordinary roots of unity: its logarithms
  had polar numbers and no numerical value.

### Fixed (integration, against the bug dump sympy/sympy#31287)

- `manualintegrate`: elliptic integrals of `sqrt(d*sin(x)**2 - c)`, `1/sqrt(a*x**2
  + b)` at `b = 0`, `log(1/x)/x`, `chebyshevt(n, x)` at `n = -1`, `jacobi(n, a,
  -n - a, x)`, and the cases where a leading coefficient vanishes.
- `meijerint_*`: `Ei` of a negative multiple, negative parameters, conditions
  that held too widely (`cosh(x)*exp(-s*x)` at `s = -2`), one value for a
  divergent integral, antiderivatives left of a negative splitting point.
- The integral of `x**s*exp(-a*x)*besselj(nu, b*x)` over `(0, oo)` was 0 at
  negative integer `nu`; the value now has the condition that excludes them.
- `Integral(f, (t, x, 1)).series(x)` had a wrong constant term, and
  `as_leading_term` returned the integral itself.
- Integrals of derivatives of `DiracDelta(c*x + d)` count the slope and keep all
  the terms of lower order.
- Parameters inside functions get their cases: `exp(x)*exp(x*sin(a))` at
  `sin(a) = -1`, for antiderivatives and definite integrals.
- `risch_integrate` left a tower symbol in some answers; the weak normalizer
  missed residues of denominators with repeated factors; `ratint` writes the
  arguments of its logarithms in lowest terms (no `nan` at spurious poles).
- `log(2*exp_polar(I*pi))` is `log(2) + I*pi`.

### Fixed (simplification, against the bug dump sympy/sympy#31283)

- `simplify` of three products over the same limits lost a factor, a factor
  named as the index of a sum was captured by the sum, and `nc_simplify`
  counted `(a + b)**2` as a repetition of `a*b`.
- `nsimplify` keeps to its tolerance: `1.0000000001` was `1`, and every number
  below `10**(-30)`, `exp(-100)` among them, was `0`. Without a float in the
  expression the result agrees to 25 digits. `tolerance=0` with symbols raised
  `ZeroDivisionError`; a negative tolerance raises `ValueError`.
- `logcombine(force=True)` leaves the logarithms of negative numbers alone.
- `exptrigsimp` (and `simplify`) split fractional powers of `c*(1 + exp(x))`
  without looking at signs: `(exp(x) - 1)**(1/3)*exp(x)` changed its value.
- `TR2i(half=True)` lost an exponent, `TR11` with a base returned the formula
  of the cofunction, `TR16` did nothing on odd negative powers, and
  `pow=True` of `TR5`, `TR6`, ... means a power of 2.
- `sqrtdenest`: `1/sqrt(b)` was counted as `sqrt(b)`; `TypeError` and
  `IndexError` on nested radicals of complex numbers and on fourth roots.
- `radsimp`: the conjugate is built from the radicals of the denominator
  (`sqrt(x)*sqrt(y)`, not `sqrt(x*y)`): no hang on
  `1/(1 + sqrt(1 + I)*sqrt(1 - I))`, right values with `generic=True`.
- `combsimp` of rising and falling factorials has cases for the integer points
  where the quotient of gamma functions is `0/0` (`combsimp(rf(m, m))` was
  `1/2` at `m = 0`), and leaves the expression when they are infinitely many.
- `hyperexpand`: Meijer G-functions at 0 (`1` for every power `z**b`) and at
  negative numbers (the complex conjugate), `2F2(1, 1; 2, 2; z)` on the
  negative axis, divergent `2F1` at 1 (`zoo` now), logarithms with polar
  numbers which had no numerical value.
- `hypersimp` took the last piece of a `Piecewise` for the whole term, which
  made `gosper_sum` and the value of infinite sums wrong.
- `dotprodsimp` cancelled the commutators of noncommutative functions.

### Fixed (the solvers, against the bug dump sympy/sympy#31286)

- `solve` over the reals: `(-2)**x = 1/4` and the other powers of a negative
  base had no solution, `(-1)**x = 1` only `x = 0`.
- `solve` over the reals returned some of the roots as all of them: an
  equation in `sin(x)` with a logarithm (`sin(x) + log(sin(x)) = 0`) lost the
  periods, `sinh(x**2) = 2`, `(x - 1)**4*exp((x - 1)**4) = 1` and similar
  equations the roots of the other sign.
- The value of an isolated root (`TranscendentalRoot.evalf`) raised
  `ValueError` for equations with `asin`, `asinh`, `LambertW`, ...; the
  interval arithmetic covers the inverse circular and hyperbolic functions,
  `cot` and `coth`.
- `rsolve_linear` solved another equation when a coefficient had a
  denominator and the right-hand side is not rational (`y(n + 1) = y(n)/(n +
  1) + 2**(-n)`).
- A parameter named as a constant of the solution (`C0`, `C1`, `p` in
  `lagrange_ode`, `a` in `complete_integral`, `z` in `pdsolve_lie`) was
  confused with it, in the recurrences and in the first and second order,
  Abel, Prelle-Singer, Lie and partial differential equations; the special
  cases of such a parameter were missing from `solve_ode`.
- `check_ode_solution` returned `True` for solutions which hold for positive
  `x` only (`y = x**2/2` for `y' = sqrt(x**2)`): `None` now.

### Fixed (polynomials, against the bug dump sympy/sympy#31289)

- Square-free decomposition (`dup_sqf_list`, `DensePoly.sqf_list`): the unit
  of the primitive part was lost over `ZZ_I` and `QQ[y]` (`-(x + 1)**2` gave
  the content 1), and over domains of characteristic `p` other than `GF(p)`
  the coefficients were taken for their own `p`-th roots (`x**3 + y` over
  `GF(3)(y)`, irreducible, was the cube of `x + y`; `x**3 + a` over `GF(9)`).
- `dup_discriminant` in a characteristic dividing the degree missed a power
  of the leading coefficient.
- The domain `EX` took a coefficient which vanishes only when expanded for a
  pivot (`nan` in `DomainMatrix.rref`): `EX.from_expr` returns `0` for it.
- `AlgebraicField.convert` identified the generators `sqrt(2)` and
  `-sqrt(2)` of two fields with the same minimal polynomial; elements of
  another characteristic were converted to `GF(p)` and `GF(p**n)`. Both raise
  `ValueError`.
- `lcm` of polynomials in several variables has a positive leading
  coefficient (`lcm(-x - y, x)` is `x**2 + x*y`; SymPy keeps the sign of the
  product). `Poly(x).exquo(Poly(2, x))` has the domain `QQ`.
- `Poly(e, x**2)`: a generator which is a power takes the other powers of its
  base (`Poly(x**4, x**2)` has degree 2, `x` is the square of `sqrt(x)`);
  `x**3` raises `PolynomialError`.
- The gcd of sparse polynomials in several variables over `GF(p)` and number
  fields, conversions such as `x/2` from `ZZ(x)` to `QQ[x]`, `ZZ_I.lcm(0, 0)`
  and the integral over `GF(p)` of a polynomial with a zero coefficient
  raised.
- **Breaking:** `GF(n)` for a composite `n`, a `PolyRing` with a monomial
  order below `1` (local orders, whose divisions do not end) and
  `dup_zz_cyclotomic_poly(0)` raise `ValueError`.

### Fixed (the bugs of sympy/sympy#31279 in the core)

- A substitution captured bound variables: `Lambda(x, x*y).subs(y, x)`,
  `Integral(x*y, x, 0, 1).subs(y, x)` and the same of `Sum`, `Product`,
  `Limit`, `ForAll`, `ConditionSet`, `ImageSet`, `SeqFormula`, `RootSum`,
  `IndexedRoot` had the free
  `x` bound. The bound variable is renamed to a dummy first.
  `Lambda((x, y), x + 2*y)(y, x)` was `3*x`. `as_dummy`, `dummy_eq`,
  `has_xfree` and `iterfreeargs` know which parts are outside of the scope.
- `N(elliptic_f(2, 1))` and other infinite values were `0.0`: the expression
  is left as it is.
- Numbers: `Float(36)//Float(0.1)` was 360; a quotient with a float is
  rounded once; `int`, `math.floor`, `math.ceil` and `round` of a constant
  within `10**-16` of an integer or of a tie; the side of a cut chosen by the
  rounding error of a part which is 0 (`sqrt(-I*I**(-1 + I))`); sums whose
  terms cancel (`Sum((-100)**n/factorial(n), (n, 0, oo)).evalf()`).
- `lt(r, r + 1)` was true and `eq(r, r + 1)` false for an extended real `r`
  (`r` may be `oo`), in `ask`, `refine` and `simplify` too; `Mod(I, 2)` was
  real; `(f(oo) - oo).subs(oo, y)` was `f(y) - oo`.
- `O(log(x)/x).getn()` was 1 and series with logarithms lost terms;
  `lseries` of `sin(x)**2 + cos(x)**2` did not end; `equals` said that a sum
  or an integral which is 0 is not; `atan2(x, x).is_constant()` was true;
  the leading term of a `Subs` was in its bound variable.
- Sums and products whose arguments differ only in the assumptions of a
  function or in the exclusions of a `Wild` depended on the order.

### Changed

- `Subs` puts its points in at once (`Subs(x, (x, y), (y, z)).doit()` is
  `y`), as its derivative and its equality have it; SymPy's is sequential,
  and the conversion renames the variables.
- `Symbol` and `Dummy` refuse contradictory assumptions with a `ValueError`,
  as in SymPy; a real number which is not irrational is rational.
- `is_polynomial`, `is_rational_function` and `is_algebraic_expr` return
  `False` instead of `None` for a function; `AlgebraicNumber` reduces its
  coefficients; `igcdex`, `mod_inverse`, `integer_nthroot`, `integer_log`
  and `num_digits` raise `TypeError` for what is no integer;
  `Derivative(e, x, f(x), x)` raises `TypeError`; `vectorize()` maps over
  every argument.

### Fixed (findings of sympy/sympy#31281 in the functions)

- Series and leading terms of the inverse trigonometric and hyperbolic
  functions on their cuts, at their branch points and at 0 and infinity
  (the correction of the cut twice, or the one of the other side); leading
  terms of the hyperbolic functions at the multiples of `I*pi/2`; `LambertW`
  below its cut and on the other branches; `asinh(x).rewrite('atanh')` for
  `abs(im(x)) > 1`; `sinc(n*pi/2)` for an integer `n`.
- `Min` and `Max` dropped arguments which can be the extremum.
- Facts: `LambertW`, `exp` and `log` at infinite arguments, a `Piecewise`
  whose conditions leave something out, `Heaviside` with a value at 0,
  `zeta`, `erfi`, the Fresnel integrals, the Airy functions, `polygamma`.
- `DiracDelta` expanded over the real roots which are no radicals; the
  rewriting of `DiracDelta`, `Heaviside` and `SingularityFunction` in each
  other for an argument with a slope or several roots, and their leading
  terms on either side; `LeviCivita` of indices with gaps.
- `zeta(oo, a)`, `riemann_xi(-2*n)`, `lerchphi` at `z = 0`, `erfinv` and
  `erfcinv` next to the ends of their domains, the Fresnel integrals and
  `erf`, `erfc` and `erfi` at infinite arguments other than `c*x`.
- Bessel functions: the conjugates of `hn1` and `hn2`, leading terms at a
  negative integer order, the expansion at `oo` for a symbolic order, the
  functions of the second kind meromorphic at 0, `yn` on the other sheets,
  `besseli(nu, oo + oo*I)`.
- Gauss's formula for `hyper` where the series diverges or ends; the
  derivative of a `meijerg` in a parameter without partner; the conjugates
  of `mathieus` and `mathieusprime` on the cut.
- `lowergamma(a, 0)` for `re(a) <= 0`, `polygamma(n, oo)` for `n < 0`,
  `polygamma.rewrite('harmonic')`; `assoc_legendre` of a negative order which
  is no integer, `assoc_laguerre` with a negative integer parameter, `jacobi`
  at `oo`, the derivatives of the orthogonal polynomials at the degree 0.
- `rf` and `ff` rewritten as `gamma` have the condition `re(x) > 0` for an
  `x` not known to be real.

### Fixed (known leftovers, round k7)

- Linear ODEs with constant coefficients had no case at a double
  characteristic root at an irrational value of a parameter: `y''' + (a -
  1)*y' + y = 0` at `a = 1 - 3*2**(1/3)/2` (the Jacobian of the Cardano
  roots, which found the point, took longer than the budget of the
  candidates), and `y''' + a*y'' + y' + y = 0` at the real root of `4*a**3 -
  a**2 - 18*a + 31` (a `CRootOf`, left out of the cases of ODEs). The
  points are now the zeros of the discriminant of the characteristic
  polynomial (`solvers._special_values.characteristic_discriminant`), and at
  a `CRootOf` point the fundamental system comes from the factors of the
  characteristic polynomial over the number field of the point
  (`constant_coefficient_basis_at`), exact.
- `apart(f, x, full=True)` with parameters (over `QQ(a, b, ...)`, generic in
  them as SymPy's) or algebraic coefficients (over their number field)
  raised `NotImplementedError`; both together still do.
- Definite integrals of rational functions with coefficients in `QQ(I)`
  over ranges with rational ends whose denominator has an irreducible
  factor of degree three or more over `QQ(I)`: the sum over the roots `r`
  of `P(r)/Q'(r)*log((b - r)/(a - r))` (a `RootSum`; Bronstein's full
  partial fractions for repeated factors), checked by mpmath's quadrature.
  `1/(x**16 + x + I)` over `(0, 1)` took 10 s and `1/(x**20 + x + I)` 29 s
  (the complex roots of norms of degree 32 and 40 isolated) and take
  0.2-0.5 s; the cubic `1/(x**3 + x + I)` is now a `RootSum` too.

### Fixed (known leftovers, round k6)

- `polys.partfrac.apart(f, x, full=True)` raised `NotImplementedError`: it is
  Bronstein's full partial fraction decomposition (SymPy's
  `apart_full_decomposition`, ported) over `QQ`, the terms of each
  square-free factor `d**n` as `RootSum`s over the roots of `d` (linear
  factors with their roots), the coefficients the Taylor coefficients in
  `QQ[x]/(d)`; `doit` writes them with the roots when `roots` finds them.
  Parameters and algebraic coefficients still raise `NotImplementedError`.
- Definite integrals of rational functions with rational coefficients over
  ranges with rational ends whose denominator has an irreducible factor of
  degree three or more (`integrals.residues.finite_rational_integral`):
  the sum over the roots of `c(r)*log((b - r)/(a - r))` (a `RootSum`), the
  factors of degree two by their real antiderivatives, checked by a
  quadrature. `1/(x**5 + x + 1)` and `x/(x**9 + x + 1)` over `(0, 1)`
  stayed unevaluated after 22 s; `1/(x**9 + x + 1)` and `1/(x**3 + x + 1)`
  took 17-27 s (Cardano's radicals for the cubic) and take 0.3 s, the
  cubic now as a `RootSum`.
- `_numeric.reliable_value`: an algebraic number whose imaginary part alone
  is a rounding error is proved real when its minimal polynomial has one
  root only in a small square about its value, symmetric about the real
  axis, and written as its real part (as the rational number for a
  minimal polynomial of degree one). The Cardano roots of real cubics
  with three real roots had no reliable value under a function: the
  infinite product of `(a*k + k**3 + 4*k**2 - k - 4)/(k**3 + 4*k**2 - 2*k
  - 2)` over `k >= 0` evaluates at every `a` now (`0` at `a = 0`).
- `assumptions.sat_sympy.satisfiable(False, all_models=True)` (any
  unsatisfiable formula) is `[False]`, as SymPy's, was `[]`; the native
  `satisfiable` is unchanged.

### Added

- `matrices.parametric.parametric_cases(M, operation)`: the **cases of the
  parameters of a matrix operation** as a list of `(condition, answer)`
  pairs, as `solve(..., cases=True)` gives them: the isolated values at
  which the answer changes, `Eq(a, 0)`, first, the generic answer last
  with the inequations of the others. Operations `'rank'`, `'rref'`,
  `'nullspace'`, `'linear_solve'` (`B=`), `'lu'`, `'ldl'`, `'qr'`,
  `'eigenvalues'`, `'eigenvectors'`, `'jordan_form'`,
  `'minimal_polynomial'` and `'invariant_factors'` (`x=`), typed per
  operation by overloads on the literal. The rank of `[[2 - a, 0, 0],
  [-2/3, a - 3/4, 0], [0, 0, a]]` is 2 at `a = 0, 3/4, 2`; `linear_solve`
  of `[[a**2 - 2, 0, 2 - 2*a], [3*a - 3, 6, -3], [a - 1, 2, -1]]` with `B
  = [0, a - 1, 1]` is `None` but at `a = 4`; the Jordan form of `[[a,
  1/4], [-4, 2*a - 3]]` has cases at `a = 1` (the generic `P` singular)
  and `a = 5`. The functions themselves keep their generic answers.
  `matrices.linalg.elimination_pivots` gives the pivots (minors) of the
  fraction-free elimination.

- `solvers.domainrule` and the keyword **`domain_rule`** of
  `assumptions.solve.solve` (and its SymPy face) and of
  `solvers.transcendental.solve_transcendental` (and its SymPy face):
  `'branch'` takes each relation of a Boolean combination over the reals on
  its own domain, false where it is undefined (and so is its negation), so
  that a disjunction keeps a point where another alternative holds:
  `solve((sqrt(x) > 1) | (x < 0), x, domain=Reals, domain_rule='branch')`
  is `Union(Interval.open(-oo, 0), Interval.open(1, oo))`. `defined_where`
  writes the conditions under which an expression is defined and real.

- `concrete.products`: **infinite products of rational terms**,
  `product(P(k)/Q(k), (k, m, oo))` (and from `-oo`), by
  `infinite_rational_product`: `prod(Gamma(m - beta_j))/prod(Gamma(m -
  alpha_j))` over the roots of the denominator and the numerator (rational,
  radicals, `CRootOf`, with parameters) when the degrees and leading
  coefficients are equal and so are the sums of the roots (the condition of
  convergence), simplified by `gammasimp` where that adds no removable
  singularities: `product(1 - 1/k**2, (k, 2, oo))` is `1/2`,
  `product(1 - a**2/k**2, (k, 1, oo))` is `Piecewise((1, Eq(a, 0)),
  (sin(pi*a)/(pi*a), True))`, `(k**2 + 1)/(k**2 - 1)` from 2 gives
  `sinh(pi)/pi`; a zero factor in the range gives 0, a pole (0/0 too) no
  value, and a product which converges, or has no pole, at isolated values
  of its parameter only gets those values as cases (`(k + a)/k` at `a =
  0`). They were left unevaluated.
- `concrete.summations`: the sum of a term with a power `a**(c*k + d)` at
  the value of `a` where the base vanishes, over the reversed range of
  Karr's convention, for the whole half-line of the upper limit:
  `summation(-5/(2*a**k), (k, 1, n - 1))` has the case `(5/2, Eq(a, 0) &
  (n < 1))` (it had cases at `n = 0, ..., -3` only and was `nan` below).

- `polys.polytools`, `polys.partfrac`, `polys.polyroots`: **algebraic
  coefficients** (SymPy's `ZZ_I`, `QQ_I`, `QQ<alpha>` and the algebraic
  part of `EX`) through the new native module `polys.numberfieldpolys`,
  which builds the number field of `I` and the radicals of rationals in the
  coefficients (a primitive element for several of them):
  `gcd(x**2 + 1, x - I)` is `x - I`, `lcm`, `resultant(x**2 + 1, x - I*a,
  x)` is `1 - a**2`, `apart(1/((x - I)*(x + 2)), x)` and
  `roots(x**2 - 2*I*x - 1)` (`{I: 2}`) give results where they raised
  `CoercionFailed ... not ported yet`; `roots(x**2 - 2*sqrt(2)*x + 2, x)`
  and `roots(pi*x - 1, x)` (explicit generator, SymPy's `EX`) too;
  `roots` answers only when it finds every root (factors of degree one or
  two over the number field, binomials, SymPy's `EX` formulas), and keeps
  the `CoercionFailed` otherwise (cubic and quartic factors). The
  option `extension` (`True`, an algebraic number or a list; `gaussian=True`
  for `I`) is accepted by `gcd`, `lcm`, `cancel`, `factor`, `factor_list`
  and `apart`: `factor(x**2 + 1, extension=I)` is `(x - I)*(x + I)`,
  `apart(1/(x**2 - 2), x, extension=sqrt(2))` splits the denominator,
  `cancel((x**2 - 2)/(x - sqrt(2)), extension=True)` is `x + sqrt(2)`.
  Without the option `sqrt(2)` stays a generator, as in SymPy
  (`gcd(x**2 - 2, x - sqrt(2))` is `1`). Over a number field the gcd is
  monic; over `ZZ_I` it keeps SymPy's content and canonical unit.

- `integrals.definite.definite_integral`: **rational integrands with
  radicals in the coefficients and repeated poles** whose roots in
  radicals are unwieldy: the multiplicity of each root of the norm is the
  number of derivatives of the denominator vanishing there, so that
  `1/((x**2 + sqrt(2)*x + 3)**2*(x**4 + sqrt(2)*x + 3))` over `(-oo, oo)`
  is evaluated by residues (it stayed unevaluated).

- `assumptions.solve.solve`: **inequalities mixing the unknown and a
  transcendental function on the domain of the function**: the poles of a
  tangent (cotangent, secant, cosecant) in a bounded region and the points
  outside the domain of a logarithm, an even root or `asin`/`acos` are
  removed before the real roots are isolated, also beside statements on the
  unknown given in the system: `tan(x) > x` under `0 < x < 10` is a union
  of three intervals with `TranscendentalRoot` ends, `log(x) > x - 2` an
  interval; they were `ConditionSet`s. `tan(x) > x` over the whole real
  line, with infinitely many poles, stays a `ConditionSet`. Systems of
  inequalities in two unknowns are solved in the other order of the
  unknowns when the univariate solver refuses one: `solve([exp(m) < n +
  exp(n)/5], [m, n], domain=Integers)` is `m < log(n + exp(n)/5)` where `n`
  is above the root of `n + exp(n)/5` (it raised `NotImplementedError`).

- `assumptions.solve.solve`: **systems of inequalities which bound no
  unknown linearly**, over the reals and over the integers, one unknown
  solved after the other by the univariate solver with the others as real
  parameters: `solve([exp(m) + exp(n) < 30], [m, n], domain=Integers)` is
  `ConditionSet((m, n), (m < log(30)) & (n < log(30 - exp(m))),
  ProductSet(Integers, Integers))`, `exp(m*n) < 3` three cases on the sign
  of `m`, `log(m)**2 < n` for integers keeps `m = -1`; they raised
  `NotImplementedError`.

- Limits: **differences of powers with a symbolic exponent**, case by case
  on the exponent: `(x + 1)**p - x**p` at `oo` for `p > 0` is
  `Piecewise((oo, p > 1), (1, Eq(p, 1)), (0, p < 1))`, and so are `(x +
  a)**p - (x + b)**p` and `gamma(x + a)/gamma(x) - x**a - x**b` for `a - b >
  1`; they were unevaluated.

- `integrals.indefinite.integrate`: **rational functions with radicals in
  the coefficients** over the number field of all the radicals of the
  denominator (`1/((x**2 - 2)*(x - sqrt(2))*(x + sqrt(3)))` in 1 s instead of
  64 s), and as a `RootSum` where the roots would need the formulas of
  Cardano or Ferrari (`1/(x**3 + sqrt(2)*x + 1)`, at once instead of 43 s in
  nested radicals; its definite integral over `(0, 1)` was unevaluated).

- `integrals.definite.definite_integral`: **exponentials whose exponent has
  a pole**, `x**k*exp(c*a/x**m)` over a range which touches 0, case by case
  on the sign of the real parameter (`exp(a/x)` over `(0, 1)` is
  `-a*Ei(a) + exp(a)` for `a < 0`, 1 at `a = 0` and `oo` for `a > 0`);
  they were unevaluated for every `a`, or had the case `a > 0` alone. **Rational functions over the
  real line whose coefficients have radicals** and whose poles have no
  usable radicals, by the `CRootOf` of the norm of the denominator
  (`x/(x**4 + sqrt(2)*x + 3)`); they were unevaluated.

- `integrals.indefinite.indefinite_integral`: rational functions with
  rational coefficients whose denominator has an irreducible cubic with
  three real roots or a quartic which is not biquadratic come as a
  `RootSum` over its poles, as SymPy has them (`1/(x**4 + x + 1)`, 3 s
  instead of 43 s in nested complex radicals; `1/(x**3 - 3*x + 1)`, 2 s
  instead of 30 s); the antiderivatives in cube roots are checked by their
  numbers after a short cancellation (`1/(x**5 + x + 1)` 4 s instead of 20,
  `(x**2 + x + 1)/(x**3 + sqrt(2))` 2 s instead of 17).

- `assumptions.solve.solve` over the reals: **inequalities in `tan`, `cot`,
  `sec`, `csc` and quotients** of a linear argument and plain numbers
  (`tan(x) > 2` is a condition on `Mod(x, pi)`), which only those with a
  parameter were; with `&` and `|` too.

- `integrals.definite.definite_integral`: a product of an exponential and an
  algebraic function of one sign whose exponent tends to `oo` at a point of
  the range is `oo` or `-oo` at once (`exp(-1/x**2 + 2/x**3)` over `(0, 1)`,
  `exp(-a**2/x)` over `(-1, 1)` for `a != 0`, and 2 at `a = 0`), and a sum of
  binomial differentials and a rational function is integrated term by term
  (`x + 3 - sqrt(x**4 + 2*x)/x`). `integrals.regions.integrate_by_ranges`
  does not try the other orders of the variables for an integrand which is
  not integrable for this reason (`exp(-x**2/y)` over the unit disc: 3 s
  instead of 76 s, unevaluated as before).
- `functions`: **fixed, wrong values** (SymPy has the same ones):
  `elliptic_pi(1/3, 2, 0)` was a period too small (the form in `atan` or
  `atanh` holds for an amplitude between `-pi/2` and `pi/2`: for a symbolic
  amplitude `elliptic_pi(n, z, 0)` now stays unevaluated);
  `jacobi(4, 3/2, -3/2, -1)` was 0 (`jacobi(n, a, -a, x)` with a number `n`
  is the polynomial, not a form in `assoc_legendre`); the sign of an order
  which is no integer was changed in `assoc_legendre(3/2, -1/2, x)` and
  `Ynm(3, -1/2, theta, phi)`; `frac(z + I/2)` was `frac(z) + I/2`;
  `expint(3/2, 0)` (2), `zeta(-1/2, -1)`, `zeta(-1/2, 0)` and
  `dirichlet_eta(-1/2, -1)` were `nan`; the derivative of `asech(x)` had the
  wrong sign for a real `x < -1`.

- `functions`: **fixed, rewrites wrong by a multiple of `I*pi`**: `Ei(x)` of
  a real `x` in `expint`, `uppergamma` and the sine and cosine integrals on
  the negative axis, `Shi(x)` and `Chi(x)` in `Ei` there; `asinh` in `atanh` of an imaginary argument. The
  numerical values of `Ei`, `expint`, the incomplete gamma functions, `log`,
  `Ci`, `Chi` and the Bessel functions follow a polar argument
  (`exp_polar(2*I*pi)`) to its sheet: `Ci(-2).rewrite(expint).n()` had lost
  its `I*pi`, and `besseli(1/3, -2).rewrite(besselj).n()` its factor.
  `unbranched_argument(-3*I)` was `3*pi/2` (`-pi/2`).

- `functions`: **fixed numerical values** of unevaluated nodes: 0 for
  `DirichletEta(1, 1/2)` (`pi/2`) and `Laguerre(-1, 2)` (`exp(2)`), 1 for
  `Binomial(-1, -1)` (0), 0 for `SingularityFunction(3, 1, -1/2)`
  (`sqrt(2)/2`, so that the derivative of the power 1/2 was 0), finite ones for the infinite `UpperGamma(-1/2, 0)`
  and `Zeta(3/2, 0)`; `besselk(-3/2, -1)`, `ChebyshevU(2, 1/2)` and
  `Laguerre(1, 1)`, which are exactly 0, raised `ValueError`.
  `beta(x).rewrite(gamma)` raised too.

- `functions`, `core`: **fixed facts**: `floor(y)` of an imaginary `y` was
  "not zero" (`floor(I/2)` is 0), `floor`, `ceiling` and `frac` of a number
  which is not real "not real"; a sum of real numbers which cancel and `I`
  was "not imaginary" (`sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6)) + I`).

- `abs_(exp(g))` for a negative symbol `g`: **fixed, `RecursionError`**
  (`exp(g)` is its own numerator, as `exp(p)` of a positive symbol).

- `simplify.radsimp`: **fixed, wrong sign** of `1/sqrt(Abs(r))` for `r < 0`
  (it was `sqrt(Abs(r))/r`; SymPy too). `simplify.sqrtdenest`: **fixed,
  wrong sign** of `sqrt(x) + sqrt(x - 1/2)` for `x < 0`: the roots of two
  radicands not known nonnegative are not multiplied (SymPy too).

- `assumptions.refine.simplify`: **fixed, wrong result** for a relation with a
  coefficient whose sign is not known: with `r` real and `y` imaginary,
  `r*y**2 > 0` was `False` and `I*r*y > 0` was `r > 0` (the second one in
  SymPy too).

- `matrices.decompositions.cholesky`: **fixed**: an irrational negative pivot
  (or one negative by the assumptions of the symbols) was taken to be
  positive, and the product `C C^*` was another matrix; `ValueError`.

- `assumptions.solve.solve`: **systems of inequalities which are not
  polynomial** (they were a `NotImplementedError`), over the integers or the
  reals, when every unknown but one is bounded by functions of the others:
  `[exp(m) < n, n < 10]` for integers is `exp(m) < n < 10` with `m <
  log(10)`. Systems with an unknown which is not bounded in this way
  (`exp(m) + exp(n) < 30`, `exp(m*n) < 3`) are still refused.

- `assumptions.solve.solve`: inequalities with `sin`, `cos`, `tan`, `cot` of
  a linear argument and a parameter (`sin(x) > sqrt(a)`, as a condition on
  `Mod(x - asin(sqrt(a)), 2*pi)`), and with terms in the parameter which are
  not always real beside the unknown (`sqrt(x) - log(a) > 0`, which holds at
  `x = -pi**2` for `-1 < a < 0`); `sqrt(x) > log(a) + sqrt(a)` has two short
  cases with the value of `a` at which the right side is zero.

- `concrete.summations.summation`, `concrete.karr.summation`: **fixed, wrong
  values and `nan` at an empty range or beside a pole**: the sum of
  `(-1)**k*binomial(n, k)/(k + z)` from 1 to `n` was `nan` at `n = 0`,
  `z = -1` (0); the sums of `binomial(n, k)*z**k/(k + 1)` and of
  `(-1)**k*binomial(n, k)/binomial(k + z, k)` from 0 were not 0 at `n = -1`;
  those of `1/(k + z)**2` and `gamma(k + z)/gamma(k + 1)` were undefined at
  negative integers `z` before the pole. A closed form which does not hold
  below the range has the condition `re(n) >= 0` (the sum stays unevaluated
  elsewhere), so that `karr.summation(binomial(n, k)*z**k/(k + 1), (k, 0,
  n))` at `z = 0` is 1 under that condition for a plain symbol `n`, and 1
  for an `n` declared nonnegative.

- `concrete.summations.summation`: the sum of a summand with several terms,
  each summed by cases, is one `Piecewise` with the cases of the whole:
  the sum of `z**k*(k + 1)*binomial(n, k)` from 2 to `n` was `nan` at `z =
  0` (0), and with `k**2` at `z = -1` too. For a nonnegative integer `n`
  the closed form has no condition on `n` and `Abs(z)` any more, the few
  values of `n` where it does not hold are cases.

- Terminating hypergeometric series with rational parameters and argument
  are summed exactly by the numerical evaluation (up to degree 1000):
  `hyper((-3, -3/2), (-1/2,), -1)`, which is 0, had no numerical value.

- **Fixed, wrong results**: `Poly(x + p - q, x)` was `Poly(x, x)` for two
  dummies `p`, `q` of the same name; `Interval(LambertW(1), oo) &
  Interval.open(0, oo)` was the second interval (`LambertW` has its signs
  now, and the ends of intervals are compared by their values); `0*(x +
  zoo*y)` was 0 (`nan`, as in SymPy).
- `integrals.definite.definite_integral` with real parameters: **repeated
  complex poles under the square root of a quadratic** have real forms in
  every region (`sqrt(b - t**2)/(t**2 + a)**2` over `(0, 1)`,
  `1/((t**2 + a)**2*sqrt(t**2 + b))`, `t/((t**2 + t + a)**2*sqrt(t +
  b))`): they were unevaluated or written with `I`. The square root of a
  quadratic between ends with parameters is integrated in a real form at
  once: the volume of a quarter of the unit ball takes 2 s and that of the
  intersection of three cylinders 17 s, instead of minutes.

- Limits at infinity of sums with `gamma` and `loggamma` and parameters,
  by Stirling's series: `gamma(x + c)/gamma(x) - x**c` is `oo` for `c > 1`
  and 0 for `c <= 1`. **It was 0 for every positive symbol `c`**, a wrong
  value; the core `limit` now asks for the sign of `c - 1` there, and
  `assumptions.limits.limit` gives the cases. Gruntz's algorithm no longer
  orders a term `x**p` with a symbolic `p` by the other powers: `(x + 1)**p
  - x**p + 5`, which was `oo` for every `p > 0`, is left unevaluated.

- `integrals.indefinite`: rational functions whose coefficients contain
  radicals are split over the number field of the radicals, without
  Cardano's formulas (`1/(x**3 - 12*11**(1/3)*x/11 + 1)`, in half a second
  instead of 41); `solvers.abel` solves `y*y' - y - x = 0` with it.

- `concrete.summations.summation`: **the isolated values of the parameters
  at which the closed form is undefined have cases** (they were `nan`): the
  sum of `binomial(n, k)*z**k/(k + 1)` from 0 to `n` is 1 at `z = 0`, that
  of `binomial(n, k)*z**k/(k + 2)` has its value at `z = -1` too, and so
  have infinite sums (`-log(1 - z)/z`) and the sums with `lerchphi`. The
  value of `0**k` at the point holds for an upper limit which is not below
  the lower one, the sum is left unevaluated otherwise; a sum from 1 which
  was undefined at `n = 0` in one branch only, or for an `n` which is not
  declared an integer, has its case too.

- `assumptions.solve.solve` solves inequalities over the reals with a
  right side which is a real number for some values of the parameter only:
  `sqrt(x) > log(a)`, `log(x) > sqrt(a)`, `log(x) < log(a)` (`0 < x < a`
  for `a > 0`, nothing otherwise) came back unevaluated.

- The arithmetic of `polys.domains.AlgebraicField` is computed over the
  integers, over a common denominator (products 2 to 7 times faster,
  inverses 6 to 100 times), a polynomial over a number field is made monic
  with one inversion, and the real roots are isolated with integers:
  `x**4 + (a + b)*x**2 + a*b*x - 1 = 0` is solved over the reals in 8 s by
  the cases of the decomposition, which took 44 s and more than its time.

- `integrals.definite.definite_integral` with real parameters, continued:
  every wall between two regions with a value is computed, not four at
  most (`t*sqrt((a + t)*(t + 1))/(b + t)` over `(1, 2)` had no value at
  `a = b`); pairs of complex poles under the square root of a quadratic
  have real forms (`t/((t**2 - a)*sqrt(t**2 + b))` for `a < 0`), and
  `1/((t**2 + a)*sqrt(t + b))` over `(1, oo)` its values; `exp(a*t)/(b +
  exp(t))**n` over a finite range for every `a` when the pole is below or
  above the range (a `3F2` which is entire in `a`); rational integrands
  have real logarithms, `log(Abs(u))`, and arctangents where the integral
  is real (`1/(t**3 - a)`, `1/(t**4 + a)`, `1/(t**2 + a*t + b)`), with
  fewer cases. Large values in square roots and logarithms are not given
  to `simplify` any more, so that the integrals with two parameters and a
  root take 13 to 25 s where they took 23 to 35.

- `integrals.definite.definite_integral` has values for real parameters
  where it came back unevaluated: logarithms over simple poles
  (`log(a + t**2)/(t + 2)`; the new `integrals.dilogarithms`), square
  roots of quadratics with one or two parameters
  (`1/((2*a + t)*sqrt(b - t**2))`; the new `integrals.quadraticradicals`),
  denominators `a + exp(t)`, also with a parameter in the exponent of the
  numerator (`exp(a*t)/(b + exp(t))`, by `lerchphi` and `hyper`), and the
  case 0 at a value of a parameter at which the integrand vanishes.
  **Fixed, a wrong value**: `(a - 1)/((t - a)*(t - b))` over `(0, 1)` had
  the case 0 at `b = 0`, where the integral diverges.
  `expand_func(lerchphi(z, 1, a))` at `z = -1, I, -I` was `nan`, and
  `polys.polyroots.roots` of the zero polynomial an `IndexError`.

- Rust core: `matrices::svd` follows the Python decomposition of matrices
  with symbols of **any generic rank** (eigenprojections as polynomials of
  the Gram matrix, Gram-Schmidt by determinants, cases at `symbol =
  polynomial in the others` and, with one symbol, at irrational roots),
  block by block, and the new `matrices::svd_numberfield` decomposes
  matrices of polynomials in one real algebraic number (a square root of a
  rational, a real `CRootOf`, an `IndexedRoot`) exactly over its field.
  Gaussian and float matrices are reported as not ported.

- `sympy_extras.printing`: the LaTeX printer and the pretty printer stand
  on **one typed framework** (`sympy_extras.printing.framework`). The
  pretty printer had copies of its own (`Binding`, `Position`, `Context`,
  `PrettyResult`, `needs_brackets` in `pretty/layout.py`, a table search
  in `pretty/engine.py`): it is now a `TreePrinter` of pictures with its
  rules in a `Dispatcher`, its results are `Result[Picture]`
  (`PrettyResult`), its contexts `Context[Picture]`. There is one scale
  of bindings (the framework gained `XOR`, `FRACTION`, `ROOT`, `AFFIX`
  for the notations of pictures; the names of the pretty printer `OPEN`,
  `IMPLIES`, `SET`, `MOD`, `ADD`, `NEG`, `INLINE_QUOTIENT`, `MUL`, `DIV`,
  `POW`, `FUNC` are now `LOWEST`, `IMPLICATION`, `SET_OPERATION`,
  `MODULO`, `SUM`, `NEGATION`, `QUOTIENT`, `PRODUCT`, `FRACTION`,
  `POWER`, `APPLICATION`), one list of positions (the positions of the
  pretty printer `INFIX_*`, `AFFIX_OPERAND`, `RADICAND`, `RELATION_*`,
  `ARGUMENT`, `BOUND`, `LIMIT_POINT`, `DIFFERENTIAL` are the framework's
  `TERM`, `FACTOR`, `LEFT`, `RIGHT`, `CONNECTIVE`, `OPERAND`, `NEGATED`,
  `DELIMITED`, `SIDE`, `POINT`) and a single `needs_brackets`, which
  gained the two rules of pictures (`Result.stacked`: a fraction bar in a
  fraction; `Context.excluded`: a power in a raised exponent).
  `Context.at(position, level, ...)` makes a position with the
  requirements of one notation, `Context.display` asks for the built-up
  form of a number, `TreePrinter.enclose` is the second half of `print`.
  In the pretty printer a function application now takes the exponent
  its parent *offers* in the context (`sin²(x)`) and an implication or an
  equivalence the negation (`a ↛ b`), as in the LaTeX printer: the
  `applied` field of its results and the test of the class of the operand
  in the rule of `Not` are gone. `PrettyResult.picture`, `.magnitude` and
  `.open_right` are `Result.output`, `.unsigned` and `.open_ended`;
  `PrettyPrinter.result` and `.bracketed` are `TreePrinter.rule` and
  `.enclose`; `pretty.RULES` is a `Dispatcher` (`rule_table` builds one
  from the `rule_for` entries). The output of neither printer changed:
  13252 expressions (the corpora of both test suites, 3900 random trees,
  every corpus expression inside eleven parents) under nine LaTeX and
  five pretty settings print as before.
- `sympy_extras.printing.conventions`: `split_super_sub`, the names of
  the Greek letters and `translate_name` (the walk over the modifiers at
  the end of a name), which the two printers had each a copy of.
- `sympy_extras.core.printing.printed_terms(terms, order)` and
  `printed_factors(factors, order)`: the order in which `sstr`, `latex`
  and `pretty` write the terms of a sum and the factors of a product
  (`None`/`'lex'`, `'grlex'`, `'grevlex'`, `'none'`); the printers
  imported private helpers of the core for it.
- `init_printing(pretty_print=True, use_unicode=True, use_latex=True)`
  shows the text of the results with the pretty printer of this package
  (`interactive.native_pretty`; a printer plugged in with
  `set_pretty_printer` is kept), in Unicode or in ASCII, with the order
  of the terms, the notation of the roots, the imaginary unit and
  `full_prec` chosen for the LaTeX; `use_unicode` becomes the default of
  `pretty` and `pprint`; `reset_printing` undoes it. `Basic`,
  `ExprMatrix` and `Poly` have a `_repr_pretty_` method (IPython's text
  of a result: `interactive.repr_pretty`), `DomainMatrix` a
  `_repr_latex_` and a `_repr_pretty_` (the matrix of its elements as
  expressions). `sympy_extras.printing` exports `pretty` and `pprint`
  beside `latex` and `init_printing`.
- `pretty(expr, full_prec=None)`: all the digits of the floats (`True`),
  none of the trailing zeros (`False`), or all of them for a float which
  is the whole expression (`None`, SymPy's `'auto'`, the behaviour so
  far). `ITE` is drawn as its cases, as SymPy's pretty printer does.
- `sympy_extras.printing`: a native LaTeX printer, `latex(expr,
  **settings)`, for every node class of the typed core (numbers, symbols,
  sums, products, powers, relations, logic, functions and special
  functions, `Piecewise`, `Sum`, `Product`, `Integral`, `Derivative`,
  `Limit`, `Subs`, `Order`, sets, `AccumBounds`, sequences, series,
  roots), `ExprMatrix`, `Poly` and Python containers, with SymPy's
  settings (`mode`, `fold_frac_powers`, `fold_func_brackets`,
  `fold_short_frac`, `inv_trig_style`, `itex`, `ln_notation`,
  `long_frac_ratio`, `mat_delim`, `mat_str`, `mul_symbol`, `order`,
  `symbol_names`, `root_notation`, `imaginary_unit`, `gothic_re_im`,
  `decimal_separator`, `parenthesize_super`, `min`, `max`, `full_prec`,
  `diff_operator`) as typed keyword arguments. A typed port of SymPy's
  `printing/latex.py` on a different design
  (`sympy_extras.printing.framework`, shared with the pretty printer):
  rules found by the class of the node in a table, never by its name;
  every rule returns its output with the binding strength of what it
  *printed*; parents pass an immutable context down (term, factor, base
  with the exponent offered, side of a relation, point of a limit, ...);
  brackets are decided in one place. The defects of SymPy's LaTeX
  printer listed in sympy/sympy#30844 which concern these classes are not
  reproduced (`Mod(-x, y)` against `-Mod(x, y)`, `\neg x > y`,
  `\lim_{x \to a + b^+}`, double superscripts, `\sigma_k + 1`, names with
  `%`, `fold_func_brackets` printing `fx`, ...). The output is SymPy's on
  a corpus of 390 expressions under 14 settings; 2100 random unevaluated
  trees are read back from their LaTeX and evaluated; 1800 formulas
  compile with pdflatex. See `docs/printing.md`.
- `sympy_extras.printing.init_printing` and `_repr_latex_` on `Basic`,
  `ExprMatrix` and `Poly`: notebooks render the native objects;
  `init_printing` chooses the LaTeX settings, switches LaTeX off, and
  installs a display hook in a plain Python session;
  `interactive.set_pretty_printer` plugs in a two-dimensional text
  printer.
- `sympy_extras.printing.pretty`: a native pretty printer, `pretty(expr,
  use_unicode=..., wrap_line=..., num_columns=..., order=...,
  root_notation=..., use_unicode_sqrt_char=..., imaginary_unit=...)` and
  `pprint`, which draw the nodes of the typed core (numbers, sums,
  products, powers, roots, relations, logic, functions and special
  functions, `Piecewise`, `Sum`, `Product`, `Integral`, `Derivative`,
  `Limit`, `Subs`, `Order`, sets, `AccumBounds`, sequences and series),
  `ExprMatrix`, `Poly` and the Python containers as two-dimensional text
  in Unicode or ASCII, without importing SymPy. It is a typed port of
  SymPy's `printing/pretty` with another design: the rules are
  dispatched by class from a table (`RULES`), each rule returns the
  picture with the binding of its outermost operator as printed
  (`PrettyResult`), each parent hands its children a typed immutable
  `Context`, and the brackets are decided in one place
  (`needs_brackets`). The pictures are SymPy's character by character on
  a corpus of 359 expressions; the pretty-printer defects of
  sympy/sympy#30844 which concern these classes are not reproduced:
  `(2/3)**x`, `(-1/2)**n` and `(-2.5)**n` keep their brackets, `Not`
  brackets relations, `Mod` and the set operations bracket their
  operands, a sum sign, a product sign or a limit which is not the last
  factor is bracketed, the direction mark of a limit applies to the whole
  point, `Product(k + 1, ...)` and `Product(k, ...) + 1` differ, the
  names of defined functions are not mangled into subscripts, `x_` is not
  printed as `x`. `pretty_repr` is the body of an IPython
  `_repr_pretty_` method for `init_printing`; `pretty_use_unicode` sets
  the default of `use_unicode`. See `docs/printing.md`.
- `sympy_extras.integrals.definite`: rational functions of `sin` and
  `cos` with parameters over whole periods (issue #53). The driver tries
  the residues inside the unit circle before cutting the range into
  quarter periods: `1/(c + cos(x))` over `(0, 2*pi)` under `c > 1` is
  `2*pi/sqrt(c**2 - 1)`, `sin(x)**2/(c + cos(x))` is
  `2*pi*(c - sqrt(c**2 - 1))`. Before, the quarter periods used up the
  time limit and the integral came back unevaluated. With a single
  parameter and no assumptions, `period_integral` splits the real line
  where a pole can cross the unit circle and gives one case per interval
  with a value: `1/(c + cos(x))` is `2*pi/sqrt(c**2 - 1)` for `c > 1` and
  its opposite for `c < -1`, and the Poisson kernel
  `1/(1 - 2*k*cos(x) + k**2)` is `2*pi/(1 - k**2)` for `-1 < k < 1` and
  `2*pi/(k**2 - 1)` for `|k| > 1`. Where a pole stays on the circle the
  integral diverges and gets no case. A real parameter whose sign decides
  which pole is inside is split into `d > 0`, `d < 0` and `d = 0`
  (`1/(c + d*cos(x))` under `c > Abs(d)`). Radicals in denominators are
  rationalised, and a square root of a negative base is written through
  the positive one.
- `sympy_extras.integrals.definite`: `floor`, `ceiling` and `frac` of a
  real function of the variable over a range with numeric ends. The range
  is cut where the argument takes an integer value. The levels lie
  between the extreme values at the ends and at the zeros of the
  derivative. `floor(x)` over `(0, 7/2)` is `9/2`, `floor(x**2)` over
  `(0, 2)` is `5 - sqrt(2) - sqrt(3)`, and `floor(3*sin(x))` over `(0, pi)`
  is `2*pi - 2*asin(1/3) - 2*asin(2/3)`. All three came back unevaluated
  before.
- `sympy_extras.integrals.mellin`: the kernels `(sqrt(1 + x) + 1)**a/sqrt(1
  + x)` and `(sqrt(1 + x) - 1)**a/sqrt(1 + x)` (sympy/sympy#31275 V137).
  `mellin_transform((sqrt(x + b**2) - b)**a/sqrt(x + b**2), x, s)` for
  `b > 0` is `2**(a + 2*s)*b**(a + 2*s - 1)*gamma(a + s)*gamma(1 - a -
  2*s)/gamma(1 - s)` on the strip `-a < Re(s) < (1 - a)/2` (a Beta
  integral by `x = b**2*sinh(2*v)**2`), real and positive where SymPy's
  expected value had a factor `(-1)**(a + 1)`; it was `None`. The
  companion with `+ b` has `gamma(s)` and `gamma(1 - a - s)` on `0 <
  Re(s) < (1 - a)/2`.
- `sympy_extras.integrals.residues.partial_period_integral` (and its
  SymPy face), used by `definite_integral`: rational functions of
  `sin(x)` and `cos(x)` with one real parameter over a part of a period
  between numbers, in real forms with the cases of the parameter
  (sympy-extras#53). With `t = tan(x/2)` (on the quarter periods of the
  range when an end is at `pi` and a logarithm is left, or the range
  leaves `[-pi, pi]`) the partial fractions have the parameter in one
  denominator of degree at most two. The real line of the parameter is
  cut at the zeros of its leading coefficient and discriminant, of its
  values at the ends and of the denominators of the coefficients;
  between two cuts one sample decides between the arctangent, the
  logarithm of a positive quotient, and a pole in the range (no case:
  the integral diverges). The cuts are cases of their own unless a
  neighbour takes their value. `1/(a + cos(x))` over `(0, 1)` is
  `2*atan((a - 1)*tan(1/2)/sqrt(a**2 - 1))/sqrt(a**2 - 1)` for `a > 1`
  and `a < -1`, a logarithm for `-cos(1) < a < 1`, `tan(1/2)` at
  `a = 1`, and has no case for `-1 <= a <= -cos(1)`. These came back
  unevaluated. The sampler of `integrals.conditions` now also shrinks a
  bound which is a number not known to be irrational.
- `sympy_extras.integrals.residues.period_integral` with two or more
  parameters: the places of the poles against the unit circle are proved
  or split into cases, never read at one sample (sympy-extras#53). A
  place read at a sample is kept only when the assumptions describe a
  convex set of real parameters (linear relations), every crossing
  polynomial (content, leading coefficients, discriminants of the form
  in `tan(x/2)`, the ends of the denominator in `z`) is proved without a
  zero there, by `ask` or by the decision procedure for polynomial
  relations, each pole is a continuous function of the parameters, and
  the quadrature agrees. Otherwise the signs of the linear factors of
  the crossing polynomials split the parameters into convex cells; cells
  with one value are joined across the hyperplane between them when the
  value holds there, and the hyperplane is a case of its own otherwise.
  `1/(c + d*cos(x))` under `c > 1` is `2*pi/sqrt(c**2 - d**2)` for
  `c + d > 0` and `c - d > 0`, and without assumptions also
  `-2*pi/sqrt(c**2 - d**2)` for `c + d < 0` and `c - d < 0`; the Poisson
  kernel with two parameters has its two values.
- `sympy_extras.integrals.definite`: polynomials in the variable and in
  `floor`, `ceiling` and `frac` of one linear argument between real ends
  which need not be numbers (sympy-extras#53). `floor(x)` over `(0, n)`
  is `n*(n - 1)/2` for an integer `n`, and over `(0, a)` for a real `a`
  it is `(2*a - floor(a) - 1)*floor(a)/2`; `floor(x + a)` over `(0, 1)`
  is `a`. The value is `P(u(b)) - P(u(a))` with `P` built from the sum of
  the integrals over the unit intervals, a polynomial whose recurrence is
  checked exactly, so that it holds for ends of either sign and order.
  These came back unevaluated before.

- `sympy_extras.series.sequences`: native `RecursiveSeq` (a recurrence
  `y(n) = f(y(n - 1), ..., y(n - d))` with initial values, dummies
  `c_0, ...` by default; indexing, slicing, iteration, the cache of the
  terms computed, `recurrence`, `degree`, `interval`) and
  `SeqBase.find_linear_recurrence` (the shortest linear recurrence of the
  first terms, with `gfvar` the ordinary generating function too), ported
  from SymPy; `to_sympy` converts `RecursiveSeq`. Unlike SymPy 1.14, a
  `RecursiveSeq` with `start != 0` gives the right terms, and
  `find_linear_recurrence` recognises the recurrences with symbolic
  coefficients (it compares the terms up to simplification).
- `sympy_extras.polys.polytools.Poly` over the fraction fields `ZZ(a, b)`
  and `QQ(a, b)` (issue #75): `construct_domain` picks them as SymPy
  does when a coefficient has a denominator which is not a number
  (`Poly(x/y, x)` is `Poly(1/y*x, x, domain='ZZ(y)')`), `Poly(...,
  domain='ZZ(y)')` names a domain (`ZZ`, `QQ`, `ZZ[...]`, `QQ[...]`,
  `ZZ(...)`, `QQ(...)`), the domains unify as SymPy's `unify_composite`;
  the arithmetic, `diff`, `eval`, `gcd`/`lcm` (monic), `cofactors`,
  `monic`, `content`/`primitive` (SymPy's fold of `Field.gcd`), `div`,
  `quo`, `rem`, `exquo`, `cancel`, `resultant`, `discriminant`,
  `factor_list` and `sqf_list` give SymPy's results, every coefficient
  printed as its element of the field. `div` and `monic` over `ZZ[a]`
  with a divisor (or polynomial) whose leading coefficient is not a
  number now work over `ZZ(a)` (`CoercionFailed` before), back in
  `ZZ[a]` when the results are polynomials there. `Poly.den` and
  `Poly.is_fraction_field`. The native `hyperexpand` builds the
  hypergeometric formulas whose polynomial has such coefficients (the
  antiderivative of `cos(x**y)/x**y` by `meijerint_indefinite` is
  SymPy's, `CoercionFailed` before). `SparseFractionField.convert` takes
  rationals into `ZZ(x)` (`1/2`) and `to_ring` brings an element back to
  the polynomial ring.
- `sympy_extras.steps`: step-by-step solutions (SymPy issue 11088) on
  the architecture of `manualintegrate` in SymPy master. `steps.core`:
  steps as frozen dataclasses, rules as generators which yield their
  subproblems, the `StepSolver` (loop protection, memory, depth limit,
  alternatives with `branch=True`), `format_steps` (collapsible detail).
  `steps.equations`: `solve_steps` and `manual_solve` for equations in
  one unknown over the reals (linear, quadratic by factoring, formula or
  completed square, polynomials which factor, denominators, a square
  root or several, absolute values, exponential and logarithmic
  equations, substitution of `exp(x)`, `sin(x)`, `log(x)`, trigonometric
  equations with their periodic families, cubics by Cardano, isolated
  real roots of polynomials which do not factor), each step tagged as an
  equivalence, a case split or an implication whose extraneous solutions
  are rejected.
  `solve_steps`, `manual_solve`, `system_steps` and `manual_system`
  take a `domain`, `Complexes` by default or `Reals`: over the complex
  numbers the two roots of every quadratic, the `n` roots of `u**n = q`,
  the three roots of a cubic, a solution of `exp(f) = c` for every
  integer; biquadratic equations by the substitution `u = x**k`. The
  rules of the reals apply over the complex numbers too; a step which
  does not give every solution there (`|A| = B`, isolated real roots)
  is not `complete()`.
  A problem met again while it is being solved is an `InProgressRule`
  (`in_progress` of `StepSolver`), distinct from `DontKnowRule` (no
  rule applies).
  `steps.inequalities`: `inequality_steps`, `manual_inequality` (linear
  inequalities, sign charts of polynomials and rational functions,
  absolute values). `steps.systems`: `system_steps`, `manual_system`
  (substitution with checked solutions, elimination as an alternative).
  `steps.derivatives`: `derivative_steps`,
  `manual_derivative`. See docs/steps.md.
- `normal_form` splits the logarithms of positive rational numbers over
  the primes and those of products and powers of symbols declared
  positive: `log(12)/log(2) - 2 - log(3)/log(2)` and `log(p*q) - log(p) -
  log(q)` reduce to zero; nothing is assumed for other arguments.
- `sympy_extras.diffgeom.tensors.Tensor`: tensors by components on a
  `Metric` with index positions (`'u'`, `'d'`): raising and lowering,
  contraction, tensor product, symmetric and antisymmetric parts, trace,
  covariant derivative and divergence; `metric_tensor`, `riemann_tensor`,
  `ricci_tensor`, `einstein_tensor`.
- `matrices.normalforms.popov_form`: the Popov (polynomial echelon) form
  of a matrix of polynomials over `K[x]`, with the unimodular
  transformation (Mulders and Storjohann).
- `sympy_extras.solvers.rootclassification`: `real_root_classification`
  (the number of distinct real roots of a polynomial for every value of
  its parameters, from the signs of the discrimination sequence by the
  rule of Frobenius on Hermite's form), `discrimination_sequence`,
  `signature_from_signs`.
- `sympy_extras.series.fouriercoefficients`: `fourier_coefficients` (the
  Fourier coefficients `a0`, `an`, `bn` of piecewise polynomial functions
  as formulas in a symbolic integer `n`, by repeated integration by
  parts, a `FourierCoefficients`) and `fourier_partial_sum`. (The module
  was `series.fourier` with `FourierSeries` and `fourier_series` on its
  branch; those names are the port of SymPy's `sympy.series.fourier`.)
- `sympy_extras.physics.dimensional`: `pi_groups` (the dimensionless
  groups of the Buckingham Pi theorem, an LLL reduced basis of all the
  integer solutions), `solve_for` (the law the dimensions impose: the
  period of a pendulum), `dimension_matrix`, `dimension_of`, the table
  `SI` of the usual dimensions.
- `sympy_extras.calculus.interpolation`: `interpolating_polynomial` and
  `divided_differences` (symbolic nodes allowed), `hermite_interpolation`
  (values and derivatives), `cubic_spline` (natural, clamped, not-a-knot,
  periodic; a `Piecewise`), `least_squares` and `polynomial_fit` (exact
  coefficients from the normal equations).
- `sympy_extras.geometry.quadrics`: `classify_conic` (the type, centre,
  semi-axes, eccentricity, parameter and principal form of a conic from
  its equation) and `classify_quadric` (the seventeen affine types of
  quadric surfaces), by the ranks and signatures of the two matrices;
  `quadric_matrices`.
- `sympy_extras.matrices.markov.MarkovChain`: finite Markov chains with
  rational or symbolic transition matrices: communicating classes,
  recurrence, periods, stationary distributions, the fundamental matrix,
  absorption probabilities, expected steps, hitting probabilities, mean
  hitting and return times, the limiting matrix.
- `calculus.optimization`: `minimize_parametric`, `maximize_parametric`,
  the global optimum of a polynomial as a function of parameters, case
  by case (`[(a > 0, -1/(4*a)), (a <= 0, -oo)]`);
  `polys.cad.cylindrical.cylindrical_cases` takes `quantifiers`.
- `matrices.statespace`: `controllable_decomposition`,
  `observable_decomposition` (Kalman's decompositions) and
  `minimal_realization`.
- `matrices.riccati`: the discrete algebraic Riccati equation,
  `dare_solve`, `dlqr`, `discrete_riccati_solutions` (the gain as a
  second unknown makes the equation polynomial; Schur stability of the
  closed loop certified through the Moebius map).
- `normal_form` writes the hyperbolic functions of a multiple of `w`
  with exponentials when `exp(r*w)` occurs too: `cosh(x) + sinh(x) -
  exp(x)` reduces to zero.
- `matrices.normalforms`: `hermite_normal_form` of matrices of
  polynomials over `K[x]` (`U M = H`, a canonical form of the row
  module), `polynomial_matrix_rank`, `is_unimodular`.
- `sympy_extras.matrices.pencils`: the generalised eigenvalue problem
  `A v = x B v`: `pencil_polynomial`, `generalized_eigenspaces` (per
  irreducible factor, `B` never inverted), `generalized_eigenvalues`
  (with `oo` for a singular `B`), `generalized_eigenvectors`.
- `sympy_extras.matrices.statespace`: `controllability_matrix`,
  `observability_matrix`, `is_controllable`, `is_observable`,
  `transfer_function` (`C (s I - A)**-1 B + D` in lowest terms),
  `pole_placement` (Ackermann's formula, symbolic poles allowed),
  `realization` (controllable canonical form of a proper rational
  function).
- `sympy_extras.solvers.stability`: `stability_conditions` (the
  conditions on the parameters under which a polynomial or a matrix is
  Hurwitz stable, or Schur stable with `discrete=True`, simplified by
  quantifier elimination: `(k > -1) & (k < 8)`), `is_stable`,
  `hurwitz_matrix`, `hurwitz_determinants`, `routh_array`.
- `simplify.normalform.normal_form` relates the exponentials with
  commensurable arguments: `exp(r*w)` for rational `r` are powers of one
  kernel, so that `exp(x)*exp(-x) - 1` and `exp(2*x) - exp(x)**2` reduce
  to zero (also in `Metric`, `Curve`, `Surface`, the vector operators).
- `sympy_extras.solvers.elimination`: `eliminate(equations, variables)`
  (SymPy issue 2720): generators of the elimination ideal, for
  polynomial and rational equations (saturated by the denominators) and
  for equations with sines and cosines, hyperbolic functions, radicals
  and exponentials of the eliminated variables, through their algebraic
  relations; `implicitize(parametrization, parameters, coordinates)`,
  the implicit equations of parametrised curves and surfaces.
- `sympy_extras.matrices.riccati`: the continuous algebraic Riccati
  equation solved exactly for rational data: `riccati_solutions` (all
  the real symmetric solutions, from the polynomial system),
  `care_solve` (the stabilising one, selected by a certified
  Routh-Hurwitz test), `lqr` (the optimal gain), `closed_loop_is_stable`.
- `sympy_extras.diffgeom.classical`: `Curve` (speed, curvature, signed
  curvature, torsion, Frenet frame) and `Surface` (first and second
  fundamental forms, unit normal, area element, Gaussian, mean and
  principal curvatures) for parametrised curves and surfaces in space.
- `sympy_extras.calculus.optimization`: `minimize`, `maximize` and
  `value_range`, the exact *global* optimum of a polynomial or rational
  function under a Boolean combination of polynomial equations and
  inequalities, by cylindrical algebraic decomposition of the set of
  values: the infimum or supremum (a rational number, a real root or an
  infinity), whether it is attained, and exact points where it is. No
  convexity or compactness is assumed.
- `sympy_extras.vector`: `OrthogonalCoordinates` (gradient, divergence,
  curl, Laplacian, vector Laplacian in orthogonal curvilinear
  coordinates, physical components), `cartesian`, `cylindrical`,
  `spherical`, and `OrthogonalCoordinates.from_transformation` (scale
  factors from the change of coordinates, orthogonality checked).
- `sympy_extras.matrices.calculus`: `jacobian`, `gradient`, `hessian`
  (bordered with constraints), `wronskian`, and
  `classify_critical_point` (the second derivative test through the
  inertia of the Hessian).
- `matrices.decompositions.inertia` (and the definiteness tests) accept
  entries whose sign the assumptions of the core decide (`sqrt(2) - 1`,
  symbols declared positive).
- Sums of fractions in `matrices.linalg` (and so in `normal`,
  `normal_form`) are taken over the least common denominator instead of
  the product of the denominators: the Riemann tensor of a generic
  three-dimensional metric went from 23 s to 0.9 s.
- `sympy_extras.diffgeom.Metric`: the curvature of a metric given by its
  components (or by a line element, `Metric.from_line_element`):
  Christoffel symbols, Riemann, Ricci, Einstein and Weyl tensors, scalar
  curvature, Kretschmann scalar, geodesic equations, covariant
  derivative, divergence, gradient, Laplace-Beltrami operator, Killing
  equations. Undefined functions (`a(t)`) are allowed in the metric.
- `sympy_extras.simplify.normalform.normal_form`: the quotient of
  polynomials in the kernels reduced modulo `sin**2 + cos**2 = 1`
  (`tan`, `cot`, `sec`, `csc` written with `sin` and `cos`; the
  hyperbolic functions likewise), the relations of fractional powers
  (`rho**q = b` for the roots) and `I**2 = -1`: zero exactly when the
  expression vanishes by these relations.
- `sympy_extras.series.approximants`: `pade` (the `[m/n]` Padé
  approximant at any point, by the extended Euclidean algorithm, with
  parameters in the coefficients; `strict=True` for Baker's definition),
  `pade_from_coefficients`, `rational_interpolate` (Cauchy interpolation,
  `None` for unattainable points), `series_reversion` and
  `revert_coefficients` (Lagrange inversion), `taylor_coefficients`.
- `sympy_extras.matrices.steps`: step-by-step Gaussian elimination as
  the textbooks do it, each elementary row operation (`RowOperation`,
  printed `R2 <- R2 - (3)*R1`) with the matrix it gives: `rref_steps`,
  `echelon_steps`, `inverse_steps` (on `[M | I]`), `solve_steps` (on
  `[A | B]`), `determinant_steps`, `format_steps`.
- `sympy_extras.matrices.normalforms`: `smith_normal_form` of matrices of
  polynomials over `K[x]` with the unimodular transformations,
  `invariant_factors`, `matrix_minimal_polynomial`, `frobenius_form`
  (rational canonical form `F` with `A P = P F`, no eigenvalue needed),
  `elementary_divisors`, `is_similar`, `companion_matrix`.
- `sympy_extras.matrices.equations`: `sylvester_solve` (`A X + X B = C`),
  `lyapunov_solve` (`A X + X A^* + Q = 0`), `discrete_lyapunov_solve`
  (`A X A^* - X + Q = 0`), `linear_matrix_equation` (any sum of terms
  `A X B`), with the solutions of the homogeneous equation when the
  solution is not unique; `commuting_matrices`, `kronecker_product`,
  `vec`, `unvec`, `adjoint`.
- `sympy_extras.matrices.decompositions`: exact `lu` (any shape and
  rank, `P M = L U`), `ldl`, `cholesky`, `qr` and `gram_schmidt`
  (orthogonalisation without square roots, rank-deficient matrices
  included), `rank_factorization`, `congruence_diagonalize` (`P^* M P`
  diagonal for any symmetric or Hermitian matrix), `inertia`,
  `is_positive_definite`, `is_positive_semidefinite` (Sylvester's law of
  inertia, no eigenvalue computed), `leading_principal_minors`,
  `is_hermitian`; `ExprMatrix.lu`, `.ldl`, `.cholesky`, `.qr`. Entries:
  rational functions of symbols, `I`, square roots of rationals.
- `sympy_extras.polys.domains.multiquadratic.MultiquadraticField`: the
  field `K(sqrt(d1), ..., sqrt(dk))` over any typed field of
  characteristic zero. `matrices.linalg` uses it for entries with `I` and
  square roots of rationals (`sqrt(2)`, `sqrt(6)/3`): exact rank, echelon
  form, null space, inverse, systems, determinant. `matrices.eigen` and
  `matrices.functions` accept such entries when the characteristic
  polynomial has coefficients in `QQ(i)` and symbols (the Hadamard
  matrix).
- `DomainMatrix.rref_den` skips the zero entries (the appended identity
  of an inverse): symbolic and integer inverses are two to three times
  faster.
- `z_transform`: delayed sequences `g(n)*Heaviside(n - m, 1)` (and
  `Heaviside(n - m)`, whose value at zero is one half).
- `sympy_extras.matrices.functions`: `matrix_exp` (the exponential
  `exp(t*M)`, real form for complex pairs of eigenvalues), `matrix_power`
  (`M**n` for a symbolic `n`), `matrix_function` (any expression `f(x)`)
  and `matrix_components` (the component matrices, computed per
  irreducible factor of the characteristic polynomial over `K[x]/(f)`,
  without inverting a matrix of eigenvectors); `ExprMatrix.exp`,
  `ExprMatrix.power`.
- `sympy_extras.matrices.eigen`: matrices with `I` in the entries (the
  Pauli matrices, Hermitian matrices): the characteristic polynomial is
  factored over `QQ(i)` by Trager's algorithm and the eigenspaces and
  Jordan chains are computed over `K[i]/(i**2 + 1)`.
- `sympy_extras.matrices.linalg`: matrices whose entries are rational
  functions of symbols and `I` are handled exactly, in the field
  `K[i]/(i**2 + 1)` (rank, echelon form, null space, inverse, systems,
  determinant, adjugate, characteristic polynomial), without the zero
  test.
- `sympy_extras.matrices.linalg.pseudoinverse` and `ExprMatrix.pinv`: the
  Moore–Penrose pseudoinverse of a real matrix by a full rank
  factorisation.
- `sympy_extras.matrices.svd`: `singular_values` and the exact compact
  singular value decomposition `svd` of matrices of rational numbers
  (orthogonal eigenvectors of `A.T*A` per irreducible factor, Gram–Schmidt
  without square roots inside an eigenspace, Viete's trigonometric form
  for cubic factors); `ExprMatrix.transpose`, `singular_values`, `svd`.
- `sympy_extras.matrices.eigen`: `jordan_chains` (the Jordan blocks and
  chains of generalised eigenvectors per irreducible factor of the
  characteristic polynomial, without solving it) and `jordan_form`
  (`(P, J)` with `M P = P J`); `ExprMatrix.jordan_form`.
- `sympy_extras.concrete.ztransform`: `z_transform(f, n, z)` (polynomial
  times exponential times sines and cosines, `a**n/n!`, `a**n/(n + m)`,
  impulses) and `inverse_z_transform(F, z, n)` (every rational function
  finite at infinity whose poles are found in radicals, parameters
  allowed; partial fractions per irreducible factor of the denominator in
  the extension field it defines; real form for complex pole pairs).
- `sympy_extras.matrices.linalg.normal`: an expression as a quotient of
  expanded polynomials in its kernels, in lowest terms.
- `sympy_extras.matrices.eigen`: `eigenspaces` (one `Eigenspace` per
  irreducible factor of the characteristic polynomial: the factor, its
  multiplicity, a basis of the eigenspace in terms of the eigenvalue,
  computed by elimination over `K[x]/(f)`), `eigenvalues`, `eigenvectors`,
  `is_diagonalizable` (decided without solving the characteristic
  polynomial), `diagonalize`; the methods `eigenvals`, `eigenvects`,
  `is_diagonalizable`, `diagonalize` of `ExprMatrix`.
- `sympy_extras.polys.domains.quotientfield.QuotientField`: the simple
  algebraic extension `K[t]/(f)` of any typed field `K` as a domain.
- `sympy_extras.matrices.domainmatrix.DomainMatrix`: dense matrices over a
  typed `Domain[T]` with fraction-free linear algebra: `det` (Bareiss),
  `rref_den` / `rref` (fraction-free Gauss–Jordan with a single
  denominator), `rank`, `nullspace`, `inv_den` / `inv`, `solve_den`,
  `charpoly` (Berkowitz, division-free), `adjugate` (singular matrices by
  Cayley–Hamilton), `elimination` (the pivots used).
- `sympy_extras.matrices.linalg`: `det`, `inverse`, `adjugate`, `rank`,
  `rref`, `nullspace`, `linear_solve` (any shape, the general solution),
  `charpoly`, `charpoly_coefficients` for an `ExprMatrix`, and the methods
  `det`, `inv`, `adjugate`, `rank`, `rref`, `nullspace`, `charpoly`,
  `solve` of `ExprMatrix`. The entries are fractions over `ZZ[kernels]`;
  with kernels other than symbols the pivots of rank-dependent operations
  must be proved nonzero by the zero test (`NotImplementedError`
  otherwise). Determinants with polynomial entries are 5 to 200 times
  faster than `sympy.Matrix.det`. See `docs/matrices.md`.
- The last SymPy fallbacks of the native core are closed: the bridge
  (`sympy_extras.core.bridge`) now serves only wrapped foreign (SymPy)
  objects. `Sum` values by SymPy's Euler–Maclaurin summation
  (`Sum.euler_maclaurin` and the branch of `evalf_sum`, ported to
  `concrete/_evalf.py`), with guards against SymPy's wrong values (no early
  stop at a small term when the terms grow again: SymPy's
  `Sum(exp(-i**2), (i, -50, 50)).evalf()` is `0`; no Euler–Maclaurin for a
  summand with a peak or an oscillation; no `hypsum` when the term ratio
  has a pole at a natural number, SymPy's `ZeroDivisionError` on
  `Sum(i**2/(i**4 + 1), (i, 0, oo))`); the definite `Integral` node has a
  value (`integrals/_evalf.py`, a port of `evalf_integral`: mpmath's
  tanh-sinh quadrature of the native integrand, the range subdivided at
  the kinks of `Abs`, `Piecewise`, `floor`, the value confirmed at a
  higher precision, `None` when not accurate) and is a number
  (`is_number`), as SymPy's.
  `Expr.equals` and `Expr.is_constant` finish SymPy's steps natively (the
  derivatives, the surds solved for by the native `solve`, the minimal
  polynomial, the simplified derivatives); `Expr.integrate` is the native
  `indefinite_integral` / `definite_integral`; `Expr.invert` with one
  generator and parameters inverts over their rational functions (several
  generators raise `ValueError`, as SymPy does); the first solution of an
  `Order`'s change of variable takes the first element of several, or the
  native `solve`'s solution of a `ConditionSet`; `Basic.simplify` of a node
  which is not an expression rebuilds it with its arguments simplified;
  `numeric_value` of a native node without a numerical rule is `None`.
- `sympy_extras.series.formal`, `sympy_extras.series.fourier`: native ports of SymPy's
  formal power series (`fps`, `FormalPowerSeries` with truncate, sums, derivatives,
  integrals, `product`, `compose`, `inverse`) and Fourier series (`fourier_series`,
  `FourierSeries`, `FiniteFourierSeries`: truncate, sigma_approximation, shift, shiftx,
  scale, scalex), with the sequences they use (`sympy_extras.series.sequences`:
  `SeqFormula`, `SeqPer`, `SeqAdd`, `SeqMul`, `sequence`); `Expr.fps` and
  `Expr.fourier_series` no longer go through SymPy (only for wrapped foreign nodes);
  `to_sympy` converts the new classes. Unlike SymPy, `fps(1/(x**2 + x + 1))` is the
  right series (SymPy's rational algorithm read the quadratic denominator as linear),
  and the scaled and shifted finite Fourier series keep all their terms (SymPy's kept
  the first three).
- Every SymPy 1.14 `_eval_rewrite_as_*` rule of the native classes is native, targets
  which are not function classes included (Piecewise, Integral, Sum, Product, hyper,
  meijerg, and names such as `'sqrt'`, `'polynomial'`, `'Nor'`), except Piecewise↔ITE
  and PowerSet; `rewrite` accepts SymPy's names as strings; `Bridge.rewrite` is removed.
  `expand_func` of the Airy functions, `Ynm`, `hyper`, `meijerg`, `polygamma` of a
  non-integer order and `harmonic` at rationals is native. The series of `Piecewise`,
  `Derivative`, `Subs`, `Integral` and `NonElementaryIntegral` are native; the functions
  without a rule use the port of `Function._eval_nseries`, and `Max`, `Min`, `Sum`,
  `Product` and the other nodes without one raise `NotImplementedError`, as in SymPy.
  Unlike SymPy: `erfi` → `expint`, `li` → `Shi`/`Chi`, `hn1`/`hn2` → `hankel`,
  `airyaiprime` → `besseli`, the phase of `assoc_legendre` → `Sum`, and `genocchi` →
  `bernoulli` (no float) are right, and `sec`/`csc` of the special angles rewrite to
  `sqrt` and `pow` (SymPy raises).
- `sympy_extras.integrals.meijerint`: a native port of SymPy's Meijer
  G-function integration (`sympy/integrals/meijerint.py`, SymPy 1.14) on
  the typed core: the table of G-function representations
  (`lookup_table`, typed `TableEntry` records), `rewrite_single` (the
  table, the recursive Mellin transform of a product by the theorem for
  two G-functions, ported with `_rewrite_gamma` and the inverse Mellin
  transform of `transforms.py`, and the Mellin kernels of `.mellin`
  inverted by `slater.mellin_barnes`), `meijerint_indefinite` and
  `meijerint_definite` (the Mellin-convolution theorems with the
  convergence conditions of Prudnikov 2.24.1-2 and Luke 5.6, the changes
  of range), and `meijer_antiderivative`, SymPy's `integrate(f, x,
  meijerg=True, risch=False)`; values come with their conditions as pairs.
  `meijerint_inversion` (the inverse Laplace transform by G-functions,
  Luke 5.7-5.10) is ported too, as a pair of the value and its condition
  (no `InverseLaplaceTransform` piece). Unlike SymPy, a factor `c**(-a*s)`
  is one shift (SymPy recorded the shift and kept the factor: no result),
  and the Mellin-Barnes inversion of a sum inverts all its terms on one
  line of the strip: for `1/((x + a)*(x + b))` SymPy put the pole at
  `s = 1` left of the contour for one term and right for the other, a
  rewriting wrong by `1/((a - b)*x)` and a wrong inverse Laplace transform.
- `sympy_extras.integrals.deltafunctions`: a native port of SymPy's
  `deltaintegrate` and `change_mul`, with `DiracDelta.is_simple` and the
  expansion of a delta by the roots of its argument.
- `MeijerG.ap`, `bq`, `nu`, `delta`, `get_period` (ported from SymPy).

- `sympy_extras.integrals.manualintegrate`: a native port of SymPy's
  `manualintegrate` (SymPy 1.14) on the typed core, with the steps:
  `integral_steps(f, x)` returns the tree of the rules (frozen dataclasses,
  `URule`, `PartsRule`, `CyclicPartsRule`, `TrigSubstitutionRule`, ...,
  `AlternativeRule`, `DontKnowRule`), whose `eval()` is the antiderivative;
  `manualintegrate(f, x)` evaluates it. The rules are generators which yield
  the integrals they need to an `IntegralSolver` (the design of SymPy's
  development branch), which cuts the cycles and remembers the integrals
  solved completely. Every rule is ported, the special functions included
  (`Ei`, `Ci`, `Si`, `Chi`, `Shi`, `li`, `erf`, `erfi`, Fresnel, upper
  gamma, polylog, elliptic, orthogonal polynomials, `Heaviside`,
  `DiracDelta`). Against SymPy: the secant substitution says `x > c`
  (SymPy's `-c < x < c` gave a wrong antiderivative for `x < 0`).
- `sympy_extras.integrals.antiderivative.elementary_antiderivative`: the
  antiderivative of a polynomial in elementary functions of linear
  arguments, by the native `manualintegrate` (checked) and the native
  exponential and heuristic Risch methods.

- Native `PowerSet` (`sympy_extras.sets.powerset`, a port of
  `sympy/sets/powerset.py`: membership of a set by inclusion, `is_subset`
  of two power sets, `len`, iteration over the subsets) and `SetOfSets`
  / `set_of_sets` (SymPy's `FiniteSet` of sets) with `Set.powerset()`;
  `Set.contains` and `Contains` take a set as the element (the sets of
  numbers and of points have none). The rewrites `PowerSet.rewrite(FiniteSet)`
  and `FiniteSet.rewrite(PowerSet)`, `Piecewise` into `ITE` and `ITE`
  into `Piecewise` are native (issue #75: they were the last SymPy rules
  not ported); `Basic.rewrite(pw, ITE)` gives the `ITE`
  (`Expr.rewrite` gives expressions only). Two SymPy bugs not ported:
  `Piecewise((a, p), (b, True))` is `ITE(p, a, b)` (SymPy: `a`), and
  `{EmptySet, {1}, {2}, {3}}` is no power set (SymPy: `PowerSet({1})`).
  The interop converts SymPy's `PowerSet` and finite sets of sets.
- `sympy_extras.logic.boolalg`: `to_nnf`, `is_nnf`, `to_cnf`, `to_dnf`,
  `eliminate_implications`, `distribute_and_over_or`,
  `distribute_or_over_and` (ports of SymPy's, `ITE` included; with
  `simplify=True` the relations are not simplified, SymPy's `deep`).

### Changed

- **Known gaps closed (roots, residues, solving, Riccati, Thue, parser,
  normal form).** `roots` accepts coefficients mixing nested radicals
  (`x**3 - sqrt(2 + sqrt(2))*x + sqrt(2)`: the radicals `sqrt(2 +
  sqrt(2))` are atoms of the number field, the domain was EX, "not ported
  yet"); the factors of degree five or more of a product are decomposed
  as a single polynomial is (`roots(expand((x**6 + 6*x**4 + 9*x**2 +
  1)*(x**2 - 2)))` had only `±sqrt(2)`); the decomposable sextic `x**6 +
  6*x**4 + 9*x**2 + 1` takes 0.02 s instead of 16-27 s, its roots
  `±I*sqrt(2 - 2*cos(pi/9))`, ... (the inner cubic in the casus
  irreducibilis by the trigonometric form, the binomials `x**2 - r`
  without expanding `r`). Finite integrals of complex rational functions
  whose poles need a norm of degree up to 32 (`1/(x**6 + x + I)`,
  `1/(x**5 + sqrt(3)*x + I)`, `1/(x**13 + x + I)`) are evaluated with
  `CRootOf` of any degree (they were refused above degree 8 or 24).
  `solve_zero_dimensional` tries at most 60 shear directions, built
  lazily (all `7**(n - 1)` were listed, `dare_solve` on `A = [[0, 5],
  [4, 0]], B = [[4, 0], [0, 0]], Q = diag(0, 25)` took over 60 s, now
  0.05 s). `thue`: the unit search scales its lattice to the smallest
  factor, and the saturation tries only the products of the units which
  characters modulo primes do not rule out; elements of a given norm are
  filtered in floating point from the reduced Minkowski vectors; inverses
  of units are exact (`thue(3*x**3 - 2*x**2*y - 4*x*y**2 - 3*y**3, 5)`
  0.24 s, `thue(-4*x**4 - x**3*y + x**2*y**2 + 3*y**4, 3)` 37 s, neither
  finished in 150 s; the Thue tests 71 s -> 11 s). The native parser
  reads `Piecewise((x, x > 0), (0, True))` and `ITE(a, b, c)` (the `str`
  forms raised `ParseUnsupported`). `normal_form` splits the constant of
  an exponent when the exponentials of the same `w` have different ones:
  `exp(x + 1) - E*exp(x)` and `sinh(x + 1)` against `exp(x)` are related
  (`exp(x + 1)` alone stays one kernel).

- **Square roots, degree drops and real roots of quartics in the
  solvers**:
  - `solvers.solvers.solve_equation` gives the roots of a polynomial
    whose leading coefficient vanishes for some values of the parameters
    with the cases of those values, where the degree drops: the roots of
    `a*x**2 + b*x + c` were `(-b +- sqrt(b**2 - 4*a*c))/(2*a)` alone,
    `nan` at `a = 0` (now `-c/b` under `Eq(a, 0) & Ne(b, 0)`), those of
    `a*x**3 + x + 1` Cardano's alone (now `-1` under `Eq(a, 0)`). The
    `k`-th root is `Piecewise((lower root, Eq(...)), (generic root,
    Ne(...)), (nan, True))`; `lead_cases=False` gives the generic roots
    (used inside the solvers which handle the leading coefficient
    themselves).
  - `solve` over the reals: a polynomial equation with parameters whose
    cylindrical decomposition takes too long has the cases of the number
    of its real roots (`real_root_classification`, signs of polynomials
    in the parameters) with indexed roots. The real roots of `b + x**4 +
    x**3*(3*b - 2) + x**2*(a - 2) + 4*x - 4` were Ferrari's under
    `Eq(im(r), 0)` on huge nested radicals, and substituting `a = 0, b =
    -5` ran for minutes (or crashed) in SymPy's `im`; it is now immediate.
  - `solve` over the reals: formulas with roots of polynomials of several
    bases (and roots of roots, roots in denominators) in one or more
    unknowns without parameters are solved by isolating and squaring the
    roots under their signs: each root becomes a variable `u` with
    `Eq(u**2, p) & (u >= 0)`, stated in the relations which use it, and
    the variables are projected away by the cylindrical decomposition.
    `sqrt(2*x - 2) - sqrt(3*x + 4) - 2 <= 0` was a `ConditionSet`, it is
    `Interval(1, oo)`; `sqrt(x*y - 1) - 3*x - 1 < 0` and other roots of
    nonlinear polynomials in two unknowns raised `NotImplementedError`.
    `polys.cad.cylindrical.cylindrical_set` takes `quantifiers`.
  - `solve` over the reals: the base set of an unsolved `ConditionSet` in
    one unknown is met with the set where its condition is defined (by
    either domain rule a relation is false where it is undefined):
    `ConditionSet(x, x*cos(x)**3 - sqrt(x + 2) + exp(x) < 0,
    Interval.open(-oo, -3))` stood where `sqrt(x + 2)` is not real.

- **Cardano's and Ferrari's roots with parameters get the cases where
  they fail**: on the zeros of the coefficient of degree one of the
  depressed cubic Cardano's cube root may vanish (`0/0`), on those of the
  depressed quartic Ferrari's square root may, although the polynomial is
  like any other there. The roots of `x**3 + (2 - a - b)*x + 5 - 3*a +
  2*b` were `nan` at `a = 4, b = -2` (where it is `x**3 - 11`), those of
  `x**4 + 2*a*x - 3` at `a = 0`, those of `x**4 + (2*a + 5*b - 1)*x - 1`
  where `2*a + 5*b = 1` (and finite but wrong at some points of such a
  locus). `polys.polyroots.roots_cases` gives the roots by cases
  (`RootsCase(condition, roots, point)`: `Eq(a, 0)` with the roots of
  `x**4 - 3`, the generic case last, each case holding on the whole of
  its condition), `formula_degeneracies` the polynomials of those loci
  and `formula_degeneracies_in` those of the formula roots in an
  expression; `roots` itself is unchanged (SymPy's).
  They are used by the native `solveset` (in place of the case of one real
  parameter of the cubic only, also with `generic=True`), and so by
  `solve` without `cases`, whose generic solutions are now a union of
  `ConditionSet`s (`ConditionSet(x, Eq(a, 2 - b), {(1 - 5*b)**(1/3),
  ...})` before `ConditionSet(x, Ne(a, 2 - b), {Cardano's roots})`); by
  `matrices.parametric.parametric_cases` for `'eigenvalues'` and
  `'eigenvectors'` (the companion matrix of `x**4 + 2*a*x - 3` has the
  case `a = 0`); and by the cases of the isolated values of the
  parameters (`_special_values.with_special_values`), so that
  `solve_ode` of `y(x).diff(x, 4) + 2*a*y(x).diff(x) - 3*y(x)` has the
  case `a = 0`. `polys.polyroots.generic_roots` is `roots` but for a
  cubic whose depressed coefficient is zero without being written `0`:
  SymPy's formula is `nan` for every value of the parameters there (the
  roots of `(x - a - 1)**3 - 2`, and the equation solved again at a point
  of a case which leaves a parameter); the native `solveset`, the
  eigenvalues of `matrices.eigen` and the characteristic roots of
  `solvers.dsolve` use it. The real roots of a reducible polynomial in
  one parameter with a casus irreducibilis factor were not all candidates
  of those cases (`(a - 2)*(a**3 - 3*a + 1)` gave `a = 2` only).
- Known open bugs fixed: **infinite sums and products converging only on
  a set of the parameters** get cases there when the summand has
  geometric parts (`sum((a - b)*2**k)` was `oo*(a - b)` with no case `a =
  b`, `sum((a*b - 1)*3**k + (-1)**k/k)` gets `-log(2)` on `a*b = 1`) and
  for products of a constant (`(2**(a - b))**oo`) or of `exp(h(k))`,
  `c**h(k)`; **ODE branches**: Bernoulli solutions have every real branch
  (`y' = y**3/x + 2*x*y` gave `1/sqrt(v)` alone) and the branches `y =
  +-...` of one solution take distinct branches at a point (both had
  `1/sqrt(...)` at `k = 0`); `Rational(-3, 1)` is an `Integer`, as in
  SymPy (hyperexpand failed an assertion); `Acot(-x**2).rewrite(acos)`
  (and as `asin`, `asec`, `acsc`) has the case `pi/2` where the argument
  vanishes (it was `-pi/2` at `x = 0`); `Curve` of a constant curve raises
  `ValueError` for its tangent and curvature (they were `nan`); `srepr`
  of a `BoundedDummy` keeps its interval; matrices with **roots of
  rationals of any index** (`2**(1/3)`, `2**(2/3)`) are computed exactly
  in `K(i, p**(1/n), ...)` (`MultiquadraticField` takes `indices`): a
  singular one refused every operation, and a pivot which is zero by a
  relation between the kernels is now named in the error instead of
  printed as `0`.
- Definite integrals: **isolated values of the parameters get their
  cases where the integral at the point was slow or unevaluated**. A
  positive (or negative) parameter which only scales the variable over
  `(0, oo)` or the real line is taken out first (`atan(b*x)/(x*(1 +
  b**2*x**2))` is `atan(x)/(x*(1 + x**2))`, from the table); the integral
  at a point gets half of what is left of the budget of the cases, and the
  limit of the generic value checked by quadrature when it takes longer.
  So `atan(a*x)/(x*(1 + b**2*x**2))` over `(0, oo)` has its cases `a = b`,
  `a = -b` (`pi*log(2)/2`) and `b = 0` (`oo`), where it was `nan`, and
  `log(1 + a**2*x**2)/(b**2 + x**2)` its cases `a*b = 1` and `a*b = -1`. A
  divergence at an infinite end is read off the leading term in `1/x`
  (`atan(a*x)/x` over `(0, oo)` is `oo`; it was unevaluated after 15 s).
  The table has GR 3.723.1, `sin(a*x)/(b + x**2)` in exponential
  integrals, the case `a = 1` of `x**(a - 1)*sin(b*x)/(1 + x**2)`. A
  conjunction of assumptions (`element(a, Reals) & element(b, Reals)`) is
  read as the list of its terms (`1/((x + a)*(x + b))` over `(0, oo)` was
  an unexpanded G-function of `a/b`, with no case `a = b`). `checked_tidy`
  keeps the value when the simplified form is undefined at a half-integer
  value of a parameter where the value is not (the reflection formula
  made the Mellin value of `x**(a - 1)*exp(-x)*cos(b*x)` `nan` at every
  integer `a`). The Euler substitution prefers an antiderivative which
  does not jump between the real roots of the radicand, where the
  integrand is imaginary (that of `1/((x**2 + 3)*sqrt(x**2 - 1))` jumped
  at `x = 0`); `jump_free=False` (used by the definite route, which places
  the jumps itself) keeps the first substitution which checks.
- **`limit(..., cases=True)`** (the core's `limit`, `Limit.doit`,
  `Expr.limit`, and `assumptions.limits.limit` with its SymPy face): the
  isolated values of the parameters at which the limit differs from the
  generic one get `Piecewise` cases before it, each the limit of the
  expression written there (`series.limitcases`, the candidates by
  `_special_values.special_points` on the lowest coefficients at the
  point, the exponents and the generic value; cascading):
  `limit(x/(x + b), x, 0, cases=True)` is `Piecewise((1, Eq(b, 0)), (0,
  True))`, `x/(x**2 + b*x + c)` gets `c = 0` and `b = c = 0`, and an
  expression undefined at every `x` there (`sin(a*x)/(b*x)` at `b = 0`)
  the case `nan`. A limit depending on the sign of a real parameter
  (`x**r` at `0`, which raises `UnknownSignError`) is split by the signs,
  with the unevaluated `Limit` last for a parameter which may be complex.
  The default stays generic (user decision 2026-12-21), as SymPy's
  `limit` and Mathematica's `Limit`.
- **`satisfiable` of a formula satisfiable with nothing to assign**
  (`satisfiable(True)`, `Eq(1, 1)`, predicates without a witness point)
  returned `{}`, which is falsy, so `if satisfiable(f):` took the wrong
  branch: the SymPy face now returns `{True: True}` (`[{True: True}]`
  with `all_models=True`) as SymPy's `satisfiable` does, the native one
  `True`. Models, `False` and `None` are unchanged.
- Simplification and rewrites no longer change the value of an
  expression (a random audit of the simplification routines and the
  rewrites between function families against mpmath): `sqrtdenest`
  denests `sqrt(a + b*sqrt(r))` numerically for real `a`, `b`, `r` only
  (`sqrt(sqrt(I)*(-1 - I))` was `2**(3/4)*(1 + I*sign(-1 - I))/2`, and
  `sqrt(1 + sqrt(5) + 2*I)` raised `TypeError`; `sqrt(3 + 4*I)` is still
  `2 + I`); `hyperexpand(hyper([], [8], x**2))` of a real `x` was
  `5040*besseli(7, 2*Abs(x))/x**7`, of the wrong sign for `x < 0`;
  `Max(3, 3).rewrite(Heaviside)` was 6, and `Max`/`Min` of three or more
  arguments as `Heaviside` were off where the extreme ones tie (they use
  `Heaviside(.., 0)` and `Heaviside(.., 1)` now); `uppergamma(0,
  3/2).rewrite(lowergamma)` was `nan`; a rule whose form is undefined at
  the numbers of an unevaluated node is not applied (`Atan(0)` as `asin`
  was `nan`, `Si(0)` as `expint` `pi/2`); `nsimplify(exp(300))` raised
  `ZeroDivisionError`.
- Roots of polynomials (random audit against mpmath): the **radicals of a
  binomial are the roots of their indices** in `rootof(f, k)`,
  `all_roots`, `real_roots` and `polys.roots.radical_form`/`in_radicals`:
  they were taken in the order of the formula, not of the indices
  (SymPy's `CRootOf(x**8 + 1, 4, radicals=True)` is `0.38 - 0.92*I`, the
  root of index 4 is `0.92 - 0.38*I`; `rootof(2*x**6 + 5, 2)` was
  `-I*1.16..` for `1.01 - 0.58*I`). `roots(f, filter='R')` keeps the real
  roots of the **casus irreducibilis** (radicals of complex numbers,
  proved real by counting the real roots of `f` when its coefficients are
  rational: `roots(x**3 - 3*x + 1, filter='R')` was empty), and `filter='I'`
  likewise the imaginary ones; the **root 0 goes through the filter and
  the predicate** (`roots(x**3 + x, filter='I')` had `0`).

- Printers: what is printed means the node. A **negative exponent is no
  longer written after the name of a function**: `sin(x)**(-1.0)` was
  `\sin^{-1.0}{\left(x \right)}` in LaTeX and `sin^(-1.0)(x)` in the
  pretty printer, read as the arc sine; it is
  `\left(\sin{\left(x \right)}\right)^{-1.0}` now (likewise `-y`,
  unevaluated `-2 + 1` and `(-1)*1`; positive exponents still give
  `\sin^{2}{\left(x \right)}`, as in SymPy). The **empty sum, product
  and connectives** (unevaluated `Add()`, `Mul()`, `And()`, `Or()`,
  `Xor()`, `Equivalent()`) print their identity `0`, `1`, `True`,
  `False`: they printed as an empty string (`x + Add()` as `x + `),
  and `Mul(2, Mul())` raised `IndexError` in every printer (from
  `Mul().as_coeff_Mul()`, which is `(1, Mul())` now). `Equivalent(a)`,
  which is true, printed as `a` in LaTeX and Unicode; it is
  `\operatorname{Equivalent}{\left(a \right)}`. `srepr` of a dummy keeps
  its index and assumptions, `Dummy('d', dummy_index=3, positive=True)`
  (`Dummy` takes `dummy_index`): `Dummy('d')` was another dummy; and
  `srepr(Max(I, x))` no longer raises (`DefinedFunction.is_evaluated` is
  false when the evaluating function raises). Found by a random audit of
  the printers with readers of their output: the string form read back by
  the parser and by SymPy, `srepr` evaluated, the LaTeX read by a small
  reader and the one-line pretty pictures (ASCII and Unicode) read back,
  all evaluated with mpmath at random points (about 2900 random trees for
  `str`/`srepr`, 1800 for LaTeX under five settings, 2000 for pretty,
  300 Boolean formulas, and 9000 small degenerate products, sums and
  powers in every printer).

- `matrices.functions.matrix_power(M, n)` (and `M.power(n)`) with a
  symbolic exponent: when the eigenvalue zero has a Jordan block of size
  2 or more the closed form has `n*0**(n - 1)` (and `0**(n - j)` times a
  falling factorial), `nan` at the integers `n` below the index of zero,
  where `M**n` is defined (`M**0` is the identity). Those exponents are
  `Piecewise` cases now, the power computed there:
  `[[0, 1], [0, 0]]**n` is `[[0**n, Piecewise((0, Eq(n, 0)), (0**(n -
  1)*n, True))], [0, 0**n]]` (`[[14, -49], [4, -14]]**0` was `[[nan,
  nan], [nan, nan]]`). Found by a random audit of the exact linear
  algebra of `sympy_extras.matrices` over numbers against independent
  oracles (exact `Fraction` elimination, determinantal divisors, matrices
  built with a known Jordan structure, 50-digit `mpmath`): about 2500
  rational, 1200 algebraic (`sqrt(2)`, `I`, `sqrt(6)`, cube roots) and
  200 floating point matrices up to 6x6 through the determinant, inverse,
  adjugate, rank, echelon form, null space, solutions of systems,
  pseudoinverse, LU, LDL, Cholesky, QR, eigenvalues and eigenvectors,
  Jordan and Frobenius forms, minimal polynomial and invariant factors,
  Smith and Hermite forms over `ZZ` and `QQ[x]`, Popov form, exponential,
  logarithm, square root and powers, singular values and SVD, Sylvester
  and Lyapunov equations, Riccati equations, Markov chains and minimal
  realisations; no other wrong result was found.
- `integrals.definite.definite_integral` (a random audit of about 770
  definite integrals, 7000 samples of their parameters, against 30-digit
  `mpmath` quadrature: oscillatory integrands on infinite ranges, exponentials,
  powers and logarithms, interior singularities, `Abs`/`floor`/
  `Piecewise` integrands, special functions and two-parameter families
  checked region by region and on the boundaries): an assumption on a
  symbol which the integral does not contain no longer stops the cases
  of the parameters (with `element(b, Reals)` in the assumptions,
  `Abs(x - a)` over `(0, 1)` was `a**2 - a + 1/2` also for `a >= 1`, `5/2`
  at `a = 2` instead of `3/2`, and `1/sqrt(Abs(x - a))` a complex value
  there: the sample of a region kept to its boundary while the condition
  had the other symbol); an isolated value of a parameter inside the
  region of a condition on another parameter is a case (`sin(x)*x**(a -
  1)*exp(-b*x)` over `(0, oo)` was `nan` at `a = 0`, now `atan(1/b)`;
  `x**(a - 1)*exp(-x)*cos(b*x)` at `b = 0` is `gamma(a)`); a value whose
  ends have parameters is checked in both orders of the ends (the
  integral of `1/sqrt((x - a)*(b - x))` over `(a, b)` could be `-pi` for
  `a < b`, by the timing of the methods); the value of another case keeps
  its condition when it is tried for a new one (`x**a/(x + b)` over `(0,
  1)` had the `lerchphi` value for `b < -1` without `a > -1`, finite where
  the integral diverges); the derivative of the Beta kernel in its
  parameter keeps the kernel's condition (`(1 - x)**(b - 1)*log(1 - x)`
  over `(0, 1)` was `-1/b**2` for every `b`, also where it diverges, and
  `x**(a - 1)*(1 - x)**(b - 1)*log(1 - x)` lacked `b > 0`); the
  expansion of a Meijer G-function at 1 with a `pFq` at 1 holds where its
  series converges (`x**(a - 1)*log(1 + x)/(1 + x)**b` over `(0, oo)` had
  `hyper((1, 1, a + 1), (2, a - b + 2), 1)`, divergent for `b >= 1`: `-oo`
  at `a = 1/3`, `b = 5/2`, where the integral is `0.3885...`; now `b < 1`
  is in the condition); an unevaluated limit of a Mellin transform at 1
  is no value (`sin(a*x)*sin(b*x)/x` over `(0, oo)` with real `a`, `b`
  was a `Limit` at 1 in an internal variable, whose value for `|a| > |b|`
  had a spurious `-I*pi/2`; it is now unevaluated); a logarithm
  with a coefficient depending on the variable is not made `log(Abs(u))`
  in an antiderivative (`x*log(Abs(x)) - x` is no antiderivative of
  `log(x)` for `x < 0`: `antiderivative_integral(log(x), x, 0, b)` was
  `b*log(Abs(b)) - b`). `conditions.sample_values` keeps the statements
  linked to the symbols it samples.
- Number theory and combinatorics (a random audit against brute force
  with plain integers and recurrences: primality of every integer up to
  200000 and of 6000 random ones up to 10**12, `factorint` of 9700
  integers with and without `limit`, the next and previous primes, the
  Jacobi, Legendre and Kronecker symbols, the totients, divisor functions,
  `mobius` and `primepi`, the combinatorial numbers, 464 symbolic
  arguments against their values, linear Diophantine systems, Hilbert
  bases, Cooper's algorithm, Pillai's equation, Thue equations and
  `solve(..., domain=Integers)`): `mod_inverse(a, m)` with a negative
  modulus is in `(m, -1]` (`mod_inverse(1, -5)` was `-1`, which is no
  inverse; now `-4`, as SymPy); `mod(-n, -3)` and any integer expression
  with a negative coefficient modulo a negative integer recursed without
  end (now `Mod(2*n, -3)`); `jacobi_symbol(m, n)` with `m = 0 (mod n)`
  is `0` only when `n > 1` is known (`jacobi_symbol(2*q + 1, 2*q + 1)`
  was `0`, wrong at `q = 0`; SymPy has the same rule);
  `solve(Eq(x + y + z, 3), [x, y, z], domain=Integers)` and every linear
  integer system with two or more free parameters raised `ValueError:
  Incompatible signature` (now an `ImageSet` over `Integers, Integers`);
  `polys.modulargroebner.chinese_remainder` returns a value in
  `range(m*p)` also for a residue `a` outside `range(m)`.

- `concrete.summations` (a random audit of `summation`, `Sum.doit` and
  `Product.doit`: about 2200 finite sums and products with symbolic
  limits against exact sums term by term, by Karr's convention below the
  empty range, and 500 series and infinite products against 50-digit
  `mpmath` sums and partial-sum growth): a telescoping series takes the
  limit of its shifted term at the infinite end, or, for a geometric
  term times a rational function, the condition under which it tends to
  0 (`Abs(x) <= 1`, `Abs(x) < 1` where the rational part does not tend
  to 0) with the unevaluated sum otherwise (the sum of `x**k/k - x**(k +
  1)/(k + 1)` from 2 was `x**2/2` for every `x`, also where `|x| > 1` and
  it diverges; it is `Piecewise((x**2/2, Abs(x) <= 1), (Sum(...),
  True))`); `binomial(u, j)` with an integer `1 <= j <=
  8` and the index in `u` is summed as its polynomial (the sum of
  `binomial(k, 2)` from 0 to `n` was `(n + 1)*gamma(n + 1)/(6*gamma(n -
  1))`, undefined at every `n <= -4`; that of `binomial(k, 3)*x**k` was
  `nan` at `n = 2` and took a minute); the first term of a hypergeometric
  series is the summand's where its simplification for a generic index is
  0 (the sum of `binomial(k - 1, k)` from 0 was 0, not 1, so that of
  `x**k*binomial(k + a, k)` was wrong at `x = 1`, `a = -1`); a series
  from a positive lower limit is shifted to 0 with a new nonnegative
  index (the positive one simplified the ratio of the terms: the sum of
  `x**k*binomial(2, k)` from 1 was `2*x`, not `2*x + x**2`); the cases at
  the isolated values cover the powers of a parameter with an exponent in
  another one (`x*x**(-a - 1)*...`, the sum of `x**k/factorial(k + a)` from
  1, was `nan` at `x = 0`) and the singular points of `atanh` and `acoth`
  (the sum of `x**k/(k**2 - 1/4)` for `|x| <= 1` was `nan` at `x = 1`).
  `lerchphi(z, s, 0)` (`re(s) > 0`) is `zoo` for every `z` (the sum of
  `x**k*rf(0, k)/k!` from -2 to `n` was 1 at `n = -1`, where its terms
  are all 0), and a pole `lowergamma(-m, x)` (unevaluated for a symbolic
  `x`) is a point where a closed form is undefined, also at the end of
  the range (that of `x**k/factorial(k + 1)` was `exp(x)/x` at `n = -2`,
  0 times the pole). `simplify.hyperexpand`
  expands a function of an argument which is not a symbol, `x**2`, on the
  principal sheet of the argument when the expansion with the polar
  symbols has a power on another sheet: `hyper((1,), (a,), x**2)` was
  `x**(2 - 2*a)*(a - 1)*exp(x**2)*lowergamma(a - 1, x**2)` (SymPy's too),
  of the wrong sign at `x = -1`, so the sum of `x**(2*k)/rf(a, k)`.
- `solve` over the reals in several unknowns (a random audit of
  multivariate real algebra: polynomial systems and formulas in two and
  three unknowns, quantifier elimination, `cylindrical_cases`,
  `solve(cases=True)` with parameters, Hermite root counting, rational
  and radical inequalities under both domain rules, checked by exact
  sampling): a set of curves which cross at an irrational point raised
  `GeneratorsNeeded`, `solve(Eq((y - x**2)*(y**3 + y - x), 0), [x, y],
  domain=S.Reals)`. SymPy's evaluation of the union of the curves and of
  their crossing points substitutes the points in the condition by
  `xreplace`, which reaches the bound variable of a `CRootOf` in `x`;
  the SymPy face now keeps the native union unevaluated when that
  happens. (`ConditionSet.contains` of such a set still fails in SymPy.)
- `geometry.quadrics` (a random audit of `classify_conic` and
  `classify_quadric`, 2850 equations against exact and 50-digit
  oracles): equations with a coefficient not known to be real raise
  `ValueError`; they were classified by the real-coefficient shortcuts,
  `x**2 + y**2 + 2*I*x - 2` a circle of centre `(-I, 0)` (its real
  points are `(0, +-sqrt(2))`), `x**2 + I*x*y + y**2 - 1` an ellipse with
  complex semi-axes, `(x - t)**2 + y**2 - 1` with `t` without
  assumptions a circle (declare `t` real).
- Printers (a random audit of `sstr`, `srepr`, `latex` and `pretty` on
  unevaluated trees read back by independent readers of each output):
  the pretty printer leaves a space between a minus sign and a fraction
  bar, as SymPy does: `Mul(-1, x/y)` and `Mul(-1, conjugate(1/x))`
  printed their sign glued to the bar in ASCII (`--`, read as the bar
  of `x/y`), now `- -`.
- Elementary functions and core evaluation (a random audit of the
  automatic evaluation, the rewrites and expansions, the assumptions,
  the derivatives and `evalf` against mpmath at 60 to 300 digits):
  `evalf`, `N`, `to_float` and `to_complex` of an expression of
  numbers, sums, products, powers and elementary functions (the
  trigonometric, hyperbolic and inverse ones, `exp`, `log`, `LambertW`,
  `Abs`, `arg`, `sign`, `re`, `im`, `conjugate`, `atan2`, `floor`,
  `ceiling`, `frac`) with a function or a power of a large or irrational
  exponent confirm the digits asked by evaluating again at a higher
  precision (the largest precision of the sums plus the bits before the
  point of the functions' arguments, then doubling, three times at
  most) until two evaluations agree in the real and in the imaginary
  part; when they never agree the expression is left unevaluated (a
  hidden zero keeps its tiny last value). Only a sum raised the
  precision before, so a function of a large argument or of an argument
  near a flat or steep point had wrong digits: `sin(E*10**30).evalf()`
  is `0.277836744113222` (was `0.898168150531564`), `sin(exp(100))`
  `0.142198123658239` (was `-0.918311572700476`), `sin(exp(10**4))`
  `0.399979394672106` (was `-0.246359781119856`), `acos(1 - 10**-40)`
  `1.41421356237310e-20` and `log(1 + 10**-50)` `1.00000000000000e-50`
  (were `0.0`; SymPy gives `0` for both), `atanh(1 - 10**-53)`
  `61.3650785546222` (was
  `25.6464456807180`; SymPy gives `oo`). Special functions, sums,
  integrals and other nodes evaluated by an algorithm of their own are
  evaluated once, as before (their evaluation at a higher precision
  can take hours). A function of an argument larger than
  `2**2**18` has no numerical value (`numeric_value` is `None`, `evalf`
  leaves it): `2*csc(sinh(10**17*pi))` hung (its `is_finite` evaluated
  the cosecant, a reduction modulo `pi` of a number of `4.5*10**17`
  bits), `tanh(sinh(10**17*pi)).evalf()` raised a `MemoryError`.
  `asec(-csc(t))` is `pi/2 + acsc(csc(t))`: `asec(csc(-36*pi/17))` is
  `21*pi/34` (was `13*pi/34`, as in SymPy).
- `interop.to_sympy` (and so every SymPy face which returns the native
  result through it) keeps the nodes of the orthogonal polynomials
  (`legendre`, `chebyshevt`, `chebyshevu`, `hermite`, `hermite_prob`,
  `laguerre`, `assoc_laguerre`, `gegenbauer`, `jacobi`,
  `assoc_legendre`), of `Ynm`, `Znm`, `binomial`, `Coeff` and their
  conjugates which the native rules keep, instead of letting SymPy's
  constructors evaluate them by rules which are wrong at those arguments:
  `gegenbauer(-3/2, x, -6/5)` was 0, `jacobi(1/2, 3, 0, x)` and
  `assoc_laguerre(1/2, 1, -x)` were 1, `chebyshevt(n + 1/2, -x)`,
  `jacobi(n, a, b, -x)`, `gegenbauer(n, a, -x)`, `chebyshevu(-I, -1/3)`
  were reflected as for an integer degree, `legendre(n, oo)` was `oo`
  (1 at `n = 0`), `gegenbauer(n, 2, -1)` was `zoo`, `Ynm(1, -1/2, 1, 1)`
  and `conjugate(Ynm(1, 1/2, 1, 1))` got the reflection of the integer
  orders, `binomial(-2, y)` was `zoo` (-2 at `y = 1`); `chebyshevu(-1/2,
  x)` and `Coeff` with a symbolic index raised `TypeError` and
  `ValueError`. `principal_branch(0, p)` is 0 for every period (it was
  kept, and its conversion raised `TypeError`: SymPy's
  `principal_branch(0, 2*pi)` compares with nan). Undefined functions keep their numbers of arguments in
  both directions (`Function('f', nargs=2)(x, y)` came back as the
  application of another function), and their assumptions: two undefined
  functions are equal when their assumptions have the same consequences,
  as the symbols (and in SymPy), so that `Function('g', real=True)(z)`
  comes back from SymPy, which keeps the consequences
  (`Function('g', complex=True, ..., real=True)`), as the same function
  (it was another one, and `from_sympy(to_sympy(e)) != e`). Found by a random audit of the two
  faces (native and SymPy) and of the round trips of the interop.
- `assumptions.sat` (both faces): `satisfiable`, `tautology` and
  `find_instance` take the sign given to a symbol by its flags as an
  assumption: `satisfiable((a - 1)*(a + 2) < -2)` for a positive `a` is
  `False` (was the model `{a: -1/2}`), `satisfiable(a < 0)` too (was
  `{a: -1}`), `find_instance` gives no instance. The symbols are replaced
  by plain ones with the flags as statements (the assumptions given and
  the global ones are carried over), and the models are given on the
  original symbols. Relations without variables are decided by `ask`
  before the theory check: `satisfiable(Eq(1, 1))` is `{}` and
  `tautology(Eq(1, 2))` is `False` (both raised `PolynomialError` in the
  native face, where such relations stay unevaluated),
  `tautology(Eq(sqrt(2), 0))` is `False` (was `None`).
- Algebraic integrands (a random audit of the antiderivatives of square
  roots, roots of higher index, nested radicals, binomial differentials
  and parametric radicands, checked by numerical differentiation at real
  and complex points and by quadrature along real segments): Trager's
  logarithms `c*log((u + v*sqrt(P))/d)` are joined with the logarithm
  `c*log(d*r)` (or `-c*log(d*r)`) of the rational part which compensates
  their poles, giving `c*log(u + v*sqrt(P))` (or `-c*log(u - v*sqrt(P))`):
  the two jumped by `I*pi*c` each at the real roots of `d`, where the
  integrand is continuous (the derivative of `log(3*x - 1 + (2*x -
  3)*sqrt(2*x**2 + x - 2))` integrated to `log(N/d)/2 + log(8*d)/2`, off
  by `I*pi` between `x = -3.3` and `x = -1.5`; now `log(N)/2`); the square
  root component of a root of index 4 or 6 is joined the same way, and its
  logarithm `c*log(k*(s + t*sqrt(P))**2)` is written `2*c*log(s +
  t*y**(n/2))` split into the factors over the curve when these are the
  logarithms of the other components, so that their jumps cancel: the
  derivative of `log(y + 1)/3`, `y = (1 - 3*x - 2*x**2)**(1/4)`,
  integrated to `-log(y - 1)/6 + log(y + 1)/6 + log(N)/12`, which jumps
  by `I*pi/6` at `x = -3/2`; now `log(y + 1)/3`. The
  special values of `indefinite_integral` include the zeros of the content
  in `x` of the norm of a base `u + v*sqrt(R)` (reduced modulo `sqrt(R)**2
  = R`) and of the leading coefficient of `R` in a logarithm or a
  denominator: the antiderivative of the derivative of `3*log(x + 1 +
  sqrt(x**2 + a*x + 1)) - sqrt(x**2 + a*x + 1)/(x + 1)` is `0/0` for `x <
  1` at `a = -2` and had no case there (now cases at `a = -2` and `a = 2`),
  that of `2/((x + 1)*sqrt(a*x**2 + 1))` was `log(0)` at `a = 0` (now the
  case `2*log(x + 1)`).

- Calculus, differential geometry, vector calculus and dimensional
  analysis (a random audit of `calculus.optimization`, `calculus.util`,
  `calculus.interpolation`, `diffgeom`, `vector` and
  `physics.dimensional` against numerical and exact oracles):
  `minimize`, `maximize`, `value_range` and the parametric optima keep
  the points where a denominator cancelled by the normal form vanishes
  out of the domain: `(x**2 - 1)/(x - 1)` on `[1, 2]` has the infimum 2,
  not attained (was attained at `x = 1`, where the function is
  undefined), `value_range` of it is `Union(Interval.open(-oo, 2),
  Interval.open(2, oo))` (was all the reals); `minimize_parametric` of a
  polynomial written as such a quotient is computed (was a
  `PolynomialError` of the CAD). `periodicity` of `Mod(x, n)` is `Abs(n)`
  (was `n`, negative for `Mod(x, -3)`, as in SymPy), and a period
  undefined at isolated values of the parameters gets their cases:
  `periodicity(sin(a*x), x)` is `Piecewise((0, Eq(a, 0)), (2*pi/Abs(a),
  True))` (was `2*pi/Abs(a)`); the Laplace transform of a periodic
  function takes the generic period when the assumptions exclude the
  cases. `_special_values`: the zeros of an absolute value are those of
  its factored argument (`1/Abs(a*b)` gave no candidate).

- ODE solvers (`solvers.ode.solve_ode` and the solvers which make the cases
  of the isolated values of the parameters): cases which were missing,
  found by a random audit of the single ODE solvers (substitution at 50
  digits, Jacobian of the constants, initial value problems against
  `mpmath.odefun`). The double characteristic root of `a*y'' + b*y' + c*y
  = 0` at `b = c = 0` (the generic `C1*exp(r1*x) + C2*exp(r2*x)` is `C1 +
  C2` there); the double roots of `y'' + b*y' + k**2*y = exp(x/2)` at `b =
  2*k`, `b = -2*k` (a Wronskian under a square root was not factored) and
  of `3*y'' + b*y' + k**2*y = x**3 - 3` at `b = 2*sqrt(3)*k`, `b =
  -2*sqrt(3)*k`; the resonance `a = (1 - 2*k)/(k - 1)` of `a*x**2*y'' +
  2*k*x*y' - k*y = x**k`; resonances and double roots whose equation took
  longer than the budget of the cases (`a = -4*k - 4` for `a*y'' + 2*y' +
  k*y = exp(x/2)`, `a = -5 +- 2*sqrt(6)` for `a*x**2*y'' - x*y' - 2*y =
  x**(3/2)`, `a = -b + n**2/2 + n/2` for `a*x**2*y'' + b*x*y' - n*(n +
  1)*y = x**2`). `_special_values`: the zeros of `c1*p + c0` where `c1` and
  `c0` vanish together, of a quadratic whose discriminant is a square over
  a real quadratic field, of the base of a root; `(1 - 2*k)/(k - 1)` is
  real; a vanishing denominator found in lowest terms, and at irrational
  values (the resonances `n = -1/2 +- sqrt(21)/2` of `-x**2*y''/2 + 3*x*y'
  - n*(n + 1)*y = x**2`, where `-x**2/(n**2 + n - 5)` divides by zero, had
  no case); consecutive cases
  with one value joined as a disjunction of points (`(Eq(b, -1) & Eq(k,
  -1/2)) | (Eq(b, -1) & Eq(k, 1/2))`, not a conjunctive form).
  `solvers.dsolve`: particular solutions of constant coefficient and Euler
  equations with parameters (or irrational coefficients), and of every
  constant coefficient equation from the third order on, by undetermined
  coefficients, without quadratures (the triple root `k = -1` of `y'''' +
  (k - 3)*y''' + (3 - 3*k)*y'' + (3*k - 1)*y' - k*y = sin(x)` had no case:
  variation of parameters there took the whole budget) (`-x*exp(x/2)/(2*(2*k + 1))` rather
  than a product of exponentials of variation of parameters).
  `solvers.ode.check_ode_solution` proves a residual by the normal forms
  first, then with its symbols positive: `solve_ode(y' + y - sqrt(y)*exp(x),
  y)` gives `(C1 + exp(3*x/2)/3)**2*exp(-x)` (it gave no solution), and
  `sqrt(x)*x**(-a/2)*besselj(a/2 - 1/2, sqrt(b)*x)` is proved a solution of
  `x*y'' + a*y' + b*x*y = 0` (`True`, was `None`).

- `polys`: **the option `extension` is the field of the numbers given**,
  not the field of their radicals. `extension=sqrt(-3)` (written
  `sqrt(3)*I`), a cube root of unity `-1/2 + sqrt(3)*I/2` or
  `2**(1/4)*(1 + I)` adjoined `I` and the real radicals separately, so
  `factor(x**2 + 1, extension=sqrt(-3))` was `(x - I)*(x + I)` and
  `x**4 + 1` split into `(x**2 - I)*(x**2 + I)`, neither over
  `QQ(sqrt(-3))`; a nested radical (`extension=sqrt(1 + sqrt(2))`) gave
  the field of its inner radical, where `x**2 - 1 - sqrt(2)` stayed
  irreducible. Such a number is now a generator itself
  (`numberfieldpolys.extension_atoms`, `algebraic_value`), a coefficient
  whose radicals are not in the field but which is (`2*sqrt(3)*I`) is
  converted by the linear factors of its minimal polynomial, and only a
  coefficient outside the field adjoins its radicals. This affects
  `factor`, `factor_list`, `gcd`, `lcm`, `cancel` and `apart` with
  `extension`.
- `polys.algebraicfactor`, `polys.gaussianfactor`: the factorisation over
  a number field (Trager's square-free norm) **looped for ever** when a
  factor is invariant along the diagonal shift and the unit shifts leave
  another factor rational: `factor((x - y)*(x - 1)*(x + 2 + sqrt(5)),
  extension=sqrt(5))`, or with `I`. After the diagonal `(j, ..., j)` every
  shift with `max |s_i| = j` of the variables which occur is tried
  (`algebraicfactor.norm_shifts`); SymPy has the same hang.
- `solvers.recurr.rsolve_linear`: three kinds of isolated parameter values
  which had no case of their own and gave wrong values there. A solution of
  the homogeneous equation with a factor free of `n` which vanishes there
  (`a*(a + 1)*(a + 2)/((n - a)*(n - a - 1)*(n - a - 2))` for `(n - a +
  1)*y(n + 1) + (a - n + 2)*y(n) = 1`: the solution with `y(0) = -3/2` was
  `1/3` at `a = 0, -1, -2`, the general solution lost its constant there);
  a rising factorial with a negative length at the first indices,
  `RisingFactorial(a + 1, -1) = 1/a` hidden by `1/factorial(-1) = 0` (`(n +
  1)*y(n + 2) - (2*n + a + 1)*y(n + 1) + (n + a)*y(n) = 0` with `y(0) = 2,
  y(1) = 0` was `0` at `n = 0` for `a = 0`); and initial values which
  contradict the recurrence at a point, now found by running it before
  solving, so that the budget of the cases is no longer spent there (`a =
  -1` of `-2**n + a*(a + n)*y(n) + (n - a + 2)*(n + a + 2)*y(n + 1) = 0`
  with `y(0) = 1` got its case). `rsolve_hypergeometric` and
  `rsolve_dalembertian` return an independent set: two similar terms whose
  quotient of ratios is `q(n + 1)/q(n)` with a `q` which is no polynomial
  fell into two classes, so that an equation of order two had three
  solutions, one `5/4` of another from `n = 3` on.
- `solvers.pde.pdsolve_lie` and `similarity_reduction`: a reduction to
  `0 = 0` (the invariant of a symmetry along the characteristics of a
  first order equation) gives the solution with an arbitrary function `F`
  of the invariant (`u_t + x*u_x = 0` has `u = F(x*exp(-t))`); it raised an
  `IndexError`. The characteristic variable is solved with the root which
  is that variable again (the first root, `-sqrt(t**2)` instead of `t`,
  gave a solution of `u - u_t + 2*u_x = 0` for `t < 0` only, with
  `check=False`), and a reduced equation with an infinite coefficient
  (`F + zoo*F'`) is refused.
- `concrete`: `Sum.doit`, `Product.doit` and the numerical value of a `Sum`
  evaluate the limits first: with an unevaluated limit (`-1 + 1`, as
  `xreplace` leaves it) the sum stayed unevaluated, and its numerical value
  added the terms past the limit (`Sum(1/k!, (k, 0, -1 + 1))` was `e`).
- `solvers.solveset.solveset` over the complex numbers: `tan(u) = ±I` and
  `tanh(u) = ±1` have no solution (they gave the images `n*pi + oo*I`), and
  `tan(x) = a` holds under `Ne(a, I) & Ne(a, -I)`; a factor free of `x`
  which is divided by gets its case where it vanishes (`a*exp(x) = 1` gave
  `log(1/a) + 2*I*pi*n`, `zoo` at `a = 0`; `a*log(x) = 1`, `a*sin(x) = 1`
  likewise), and so do the slope and the coefficient of Lambert's equation
  (`x*exp(a*x) = 1` is `{1}` at `a = 0`). A periodic function of an
  argument which is not linear has all the solutions of its inner equation:
  `exp(exp(x)) = 1` is `ImageSet(Lambda((_n, _k), 2*_k*I*pi + log(_n*I) +
  log(2) + log(pi)), Complement(Integers, {0}), Integers)` (it was
  `log(2*_n*I*pi)` over the integers: no other logarithm, and `log(0)`),
  `sin(x*exp(x)) = 0` has every branch of Lambert's function, and the
  integers at which an image has a pole are left out of its base
  (`sin(1/x) = 0` gives `1/(2*_n*pi)` over `Complement(Integers, {0})`, it
  had `zoo`). Over the reals such equations are solved only when the images
  are real at every integer (`sin(exp(x)) = 1/2` listed `log(2*pi*n +
  pi/6)`, not real for `n < 0`: a `ConditionSet` now; `sin(3/n) = 0` stays
  solved, its images real on their bases without the poles). A rational equation
  whose numerator is free of `x` holds where it vanishes, at every point
  but the poles (`a/x = 0` was `EmptySet`, also at `a = 0`: now
  `ConditionSet(x, Eq(a, 0), Complement(Complexes, {0}))`), so that
  `sin(a/x) = 0` is `Complement(Complexes, {0})` at `a = 0`. Images whose
  base excludes integers at values of the parameters have a base
  `ConditionSet(_n, Ne(...), Integers)`.

- `solvers.domainrule.defined_where` writes the conditions of the functions
  with poles or cases of their own, which were taken as defined everywhere:
  `gamma`, `digamma`/`polygamma` (not at an integer `<= 0`, written `(u >
  0) | ~Contains(u, Integers)`), `loggamma` (positive argument), `zeta`
  (`Ne(s, 1)`; Hurwitz's `zeta(s, a)` where it is real), `beta`, `atan2`
  (not at `(0, 0)`), `Piecewise` (a pair for the point, and the pair taken
  defined there), sums, products and integrals (bounds, the parts of the
  function free of the bound variables, the terms of a short finite sum;
  convergence is not examined); `1/gamma(u)` is entire. Under the default
  rule `solve((gamma(x) > 0) | (x < -5), x, domain=Reals)` no longer has
  the poles `-6, -7, ...`, and `(zeta(x) > 2) | (x < 2)` no longer has `1`.
  The relations with such functions carry their conditions in every piece
  (the core evaluates `loggamma(0)` to `oo`). The domain rules no longer
  take a pair of complementary relations for `True` (`Xor(log(x) <= 0,
  log(x) > 0)` had all the reals); a root inside a `Piecewise` is no longer
  substituted for the whole formula by the transcendental solver
  (`Piecewise((sqrt(x), x > -1), (x, True)) < 1` lost `x <= -1`); a relation
  with a sum of `1/(x - k)` no longer recurses without end in
  `assumptions.facts.normalize`.
- Infinite sums and products of rational terms with one or two parameters
  which converge only on a curve or at isolated points of the parameters
  get those cases (`concrete._common_zeros`): `Sum((a*k + b)/(k*(k + 1)),
  (k, 1, oo))` is `b` at `a = 0`, `Sum(((a - b)*k + 1)/(k**2 + 1), (k, 1,
  oo))` has the case `Eq(a, b)`, `Product((k + a)*(k + b)/(k*(k + 1)), (k,
  1, oo))` the case `Eq(a, 1 - b)` (a linear factor with a symbolic
  coefficient gives `Eq(a*b - 1, 0)`), and the cases inside the case are
  kept (`Eq(a, 0) & Eq(b, 0)` for `(k**2 + a*k + b)/(k**2 + 1)`); a
  divergent sum whose infinity has a factor in the parameters gets the
  case where it vanishes (`Sum((a + b + 3)/k, (k, 1, oo))` is
  `Piecewise((0, Eq(a, -b - 3)), (oo*(a + b + 3), True))`, `nan` there
  before; `Sum(a/k, (k, 1, oo))` is `0` at `a = 0`). The
  special values (`_special_values`) include the zero of a definite form in
  two parameters (`a**2 + b**2`): the sum of `1/(k*(k + a**2 + b**2))` has
  the case `pi**2/6` at `a = b = 0`. `Product(...).doit()` no longer nests
  the `Piecewise` of its cases 200 deep.

- Eigenvalues over algebraic coefficients: `matrices.eigen` (`eigenvalues`,
  `eigenvectors`, `diagonalize`, `jordan_form`, `eigenspaces`,
  `jordan_chains`) raised `NotImplementedError` for every matrix whose
  characteristic polynomial keeps a square root (`[[1, sqrt(2)],
  [sqrt(3), 2]]`, `[[sqrt(2), 0], [0, 1]]`); the characteristic polynomial
  is factored over the number field of the entries now (Trager's
  algorithm, also when its coefficients are rational: `[[I, 0], [0, -I]]`
  and `[[-sqrt(2), 2*sqrt(2)], [0, sqrt(2)]]` raised `ValueError` "not
  coprime"), the roots of the factors are written in radicals (those of
  numbers checked numerically) or, without a radical form, are the
  isolated roots of the norm which are their own (`CRootOf` of a
  polynomial over `QQ`). New `polys.algebraicfactor.ext_norm`.
- `geometry.quadrics`: `classify_conic` and `classify_quadric` raised
  `ValueError` "the sign of ... is not known" for about a third of the
  rotated and translated conics with positive parameters (every rotated
  hyperbola) and for most rotated quadrics; the inertia comes from
  Descartes' rule of signs on the characteristic polynomial (exact for a
  real symmetric matrix), from the sign of `det M/det A` for a central
  one, and from a sample point of the parameters when the product of the
  nonzero eigenvalues has a known sign, before the congruence. A
  parameter of unknown sign still raises `ValueError`.
- `calculus.periodicity` returns the **fundamental period** where the
  simplification proves it: the period found is divided by 2, 3, 5 and 7
  as long as the shift leaves the function unchanged. `sin(x)**4` and
  `sin(x)**2` have the period `pi` (was `2*pi`, as in SymPy),
  `sin(x)**3 + cos(x/2)**4` `2*pi` (was `4*pi`), `log(cos(x)**2 + 1)`
  `pi`. A shift which is not proved a period (`sin(a*x)**2` with `a`
  real only) keeps the larger period.

- Series expansions and asymptotics (a random audit of `series`, `nseries`,
  `lseries`, `as_leading_term`, `limit`, `limit_seq`, `fps` and `pade` of
  compositions of elementary and special functions at 0, from both sides,
  at finite points and at `oo`, against mpmath): **wrong expansions
  fixed**. An `Order` term contained an oscillating term whose ratio to it
  accumulates on `AccumBounds(-oo, oo)`: `O(exp(-3*x), (x, oo))` contained
  `sin(exp(x))`, the asymptotic series of `Ci(x)` was `O(x**(-3), (x,
  oo))` and that of `Ci(x) + cos(x/(x**2 + 1))` lost its `sin(x)/x` and
  `cos(x)/x**2`. The series of a power whose base has a series stopping
  short of the order asked for dropped its order term: `1/Shi(sqrt(x))`
  was the geometric series of `1/(sqrt(x) + x**(3/2)/18)` (so was
  `(gamma(x + 1/2)/gamma(x))/Shi(1/sqrt(x))` at `oo`), and
  `1/(exp(sqrt(x) + x) - 1) + elliptic_k(log(1 + x))` had `9*sqrt(x)/4`
  for `13*sqrt(x)/12`. The Taylor series in `x` of a function of an
  argument with fractional powers stopped before the first infinite
  derivative: `zeta(2 + x**(3/2))` and `sin(1 + x**(3/2))` to `O(x**2)`
  were their values at 0. `li(z)` at `z -> 1` took `n` terms of its series
  in `log(z)` whatever the order of `log(z)` (`li(1 + x**(2/3))` had
  `-x**2/24` for `x**2/72`), and had `I*pi` below 1, where it is real
  (`li(1 - x)`); so had `Ei(sin(x))` from the left. `LambertW` of an
  argument with a leading term which is a product (`I*sqrt(x)`, and
  `sqrt(x)` from the left) lost terms, its leading term at an infinite
  argument was `LambertW(zoo)` or `LambertW(nan)` (now that of `log(z)`
  when it is a power of `x`, a `PoleError` otherwise; the limit of
  `LambertW(exp(x))/LambertW(x/(x**2 + 1))` at `oo` was 1, it is `oo`), and `asin(1 - x**(1/3))` stopped at
  `x**(5/6)` with `O(x**3)`. The leading term of a sum whose terms cancel
  for `x > 0` only, `(1/x + 1)**(1/3) - (1/x)**(1/3)`, was an expression
  which is 0 there. `elliptic_k(exp(-x))` at `oo` was
  `elliptic_k(polar_lift(nan))`, and `fps(1/(1 + x**2 + x**4))` had an
  arbitrary constant `C3` in its coefficients (its recurrence got as many
  initial values as terms, not its order). `cos(1/(x*(1 + x**(-2))))` at 0
  is expanded (it was a `PoleError`). The limits at `oo` of
  `fibonacci(n)**(1/n)`, `catalan(n)**(1/n)` and `lucas(n)**(1/n)` were 1
  (the first is now `GoldenRatio`, the others unevaluated: the leading
  term of `exp(z*log(catalan(1/z)))` substituted 0 in `0*log(catalan(zoo))`,
  and the heuristics evaluated `oo**0`), and `limit_seq(fibonacci(n)**(1/n),
  n)` was 0 (now `None`: the quotient of the differences was taken over a
  bounded denominator). SymPy has most of these.

- Matrices (a random audit of `sympy_extras.matrices` against exact
  fraction arithmetic and the defining identities at 50 digits, over
  rational, Gaussian, `sqrt` and one-parameter entries):
  **`matrices.linalg.pseudoinverse`** (and `ExprMatrix.pinv`) took the
  generic rank for every value of the symbols, so that its entries were
  undefined where the rank drops although the pseudoinverse exists there:
  `pseudoinverse([[1, 0], [0, a]])` was `[[1, 0], [0, 1/a]]`. Each
  isolated value of the symbols at which the generic form is undefined now
  gets a `Piecewise` case with the pseudoinverse of the matrix there, in
  every entry it changes (the pseudoinverse is not continuous there):
  `[[1, 0], [0, Piecewise((0, Eq(a, 0)), (1/a, True))]]`. The helper which
  adds such cases to the functions of a matrix moved from
  `matrices.functions` to `matrices.linalg`.
- Polynomial systems (a random audit of `solve_system`, `solve(cases=True)`
  over the complex numbers and the reals, Gröbner bases, ideal operations,
  RUR, triangular decompositions, resultants): **`solvers.solvers.solve_system`
  lost solutions** when an equation became a number after substitution
  which no expansion writes 0 (a cube root of a radical in the remaining
  equation of a triangular system): it was taken for an inconsistency, and
  `solve_system([x**3 + 4*x*y, 2*x*y + y**3 + 3*y**2], [x, y])` gave 2 of
  the 5 solutions; such a number is now decided by the zero test. It also
  **kept points where a denominator vanishes**: `(2, -2)` of
  `(-2*x*y - 4*x)/(x - 2) = 0`. `solvers.parametric.parametric_cases` (and
  `solve(cases=True)`) wrote the formula of an unknown at a root of the
  polynomials below it where its denominator vanishes (`{(-1, -2/9), (zoo,
  0)}` at `a = -1/2` for `[-3*a*x*y - 6*x*y + 1, a*x*y - 2*a*x + a*y - x*y
  - x - y]`): the inequation was decided against the whole chain; such
  values of the parameters now get their own case (`Eq(a, -1/2)`, `{(-1,
  -2/9)}`). `polys.cad.cylindrical.cylindrical_cases` (and `solve(cases=True,
  domain=Reals)`) dropped an unknown left free after a point: `(Eq(a, 2/3),
  {(0,)})` for `(x, y)`; it is `{(0, y)}`.
- `vector.OrthogonalCoordinates`: the **curl in left-handed coordinates**
  had the wrong sign. `from_transformation` computes the new attribute
  `orientation` (the Jacobian determinant over the product of the scale
  factors: `-1` for `[y, x, z]`; the sign of `sin(theta)` for spherical
  coordinates, whose last scale factor is `r*|sin(theta)|`) and
  `curl` multiplies by it; the constructor takes it as a keyword (default
  `1`, right-handed). The rotation `[y, -x, 0]` in the coordinates `[x, y,
  z]` with `X = y, Y = x` had the curl `[0, 0, -2]`; it is `[0, 0, 2]`.

- `geometry.quadrics.classify_conic`: the semi-axes and the eccentricity of
  an ellipse or a hyperbola with symbolic coefficients were chosen by signs
  the core could not decide: `1 - x**2/a**2 - y**2/b**2` (`a = 3`, `b = 2`)
  had the semi-axes `(2, 3)` (minor first) and an imaginary eccentricity,
  `1 - x**2/a**2 + y**2/b**2` the semi-axes `(2*I, 3*I)`. The transverse
  and the major axis are read from the inertia of the two matrices now.

- `assumptions.solve.solve` and `solve_transcendental` over the reals
  follow **one domain rule on every path**, by default `'formula'`
  (Mathematica's `Reduce` over the reals): a point where any part of a
  Boolean combination is undefined (a division by zero, a root of a
  negative number, the logarithm of a nonpositive number, a pole of `tan`,
  `asin` outside `[-1, 1]`) is no solution. `(1/x > 1) | (x**2 < 1)` is
  `Union(Interval.open(-1, 0), Interval.open(0, 1))` (it was
  `Interval.open(-1, 1)`), `(log(x) < 0) | (x < -1)` is `Interval.open(0,
  1)` (it was `Union(Interval.open(-oo, -1), Interval.open(0, 1))`), while
  `(sqrt(x) > 1) | (x < 0)` was `Interval.open(1, oo)` already: the paths
  followed different rules. A disjunction whose alternatives are defined on
  different sets is solved alternative by alternative, and a negation of a
  conjunction or disjunction is moved to the relations first:
  `~(Ne(x, 1) | (1/(x - 1) < -1))` was `{1}`, where `1/(x - 1)` is not
  defined; it is `EmptySet`. An inequation is false where its sides are
  not real numbers: `Ne(asin(x), 0) & Eq(sqrt(x), 2)` was `{4}`, and
  `Ne(asin(x), 0)` alone, a `ConditionSet` over the reals, is
  `Union(Interval.Ropen(-1, 0), Interval.Lopen(0, 1))`.

- Assumptions and logic audit (random queries against sampled values and
  truth tables), wrong answers fixed: `ask(Q.even(E*n))`, `Q.even(n/pi)`,
  `Q.integer(sqrt(2)*n**2/2)` and `Q.even(E*Mod(k, 3))` were `False` for an
  integer `n` (0 at `n = 0`): an irrational multiple of an integer is now
  `None` unless the integer is nonzero; `Q.even((sqrt(2)*p)**p)` was
  `False` for a prime `p` (8 at `p = 2`): the even power of a base which is
  not an integer is undecided; `Q.nonzero(sqrt(x - 3)*sqrt(x))` was `False`
  for a negative `x` (two imaginary factors make a real negative product):
  a product with a factor which is not `Q.nonzero` is `False` only when a
  factor is zero, and otherwise as real as the product
  (`assumptions.ask` with `x < -1/2` gave the same for `sqrt(x -
  3)*sqrt(log((x + 2)**2))`); `refine((x**3)**(1/3), Q.real(x))` was
  `Abs(x)` and `(x**3)**(2/3)` was `x**2` (principal roots, complex at `x
  < 0`): `(b**e)**r` becomes `Abs(b)**(e*r)` only when `b**e` is
  nonnegative. `logic.boolalg.to_nnf`, `to_cnf`, `to_dnf` of an
  unevaluated `Xor` with a repeated argument were wrong (`Xor(a, a, a)`
  gave `False`, `Xor(a, b, a)` gave `b & ~a`); `simplify_logic` of a
  formula with an unevaluated `Not(True)` raised `TypeError` and `to_nnf`
  of an unevaluated `~~p` under `Xor` raised `ValueError`.
  `ask(Q.nonzero(asin(pi)))` was `True` (the value of a number was only
  tested for 0; `asin(pi)` is not real). SymPy 1.14 gives the same wrong
  answers for the irrational multiples, the even power and the
  `refine` of `(x**3)**(1/3)` (issue #25).
- `polys.polyroots.roots`: **cubic and quartic factors with algebraic
  coefficients** (`I`, square roots, ...: SymPy's `ZZ_I`, `QQ_I` and the
  algebraic part of `EX`) are solved by Cardano's and Ferrari's formulas
  computed in the number field (exact zero tests), with the root of the
  resolvent taken real and positive (a cosine for three real roots) when
  the field is real, so that the roots have reliable numerical values:
  `roots(x**3 + (5 - 5*I)*x - 5, x)` and the quartic `x**4 + (3 -
  sqrt(2))*x**3 + (3 - 2*sqrt(2))*x - sqrt(3) + 3` raised `CoercionFailed`.
  A decomposition `g(h)` whose outer part has irrational roots solves `h -
  r` over the number field of `r` (`(x**3 + x + 1)**2 - 2` raised
  `NotImplementedError`). The eigenvalues, eigenvectors, Jordan form and
  functions of `[[-1, 0, 0, -3], [-2, -2, 0, 3], [3, 2, -1, 0], [3, 2,
  -1, -2]]`, whose quartic splits into quadratics with the coefficients
  `-3 +- sqrt(3)*I`, now have a regression test (fixed with the irrational
  quadratic factors of `roots_quartic`).
- Speed: `matrices.functions.matrix_exp` of `[[0, 1, 1], [2, 1, 0], [-1,
  2, 1 - a]]` takes 13 s instead of 51 s, with the same result: `expand`
  expands each different subexpression once per pass (a memo), the new
  `core.function.expand_all` shares it between the entries of a matrix, the
  cases of the entries share the zeros of their denominators
  (`_special_values.shared_zeros`), `is_commutative` of a sum, product,
  power or exponential whose arguments commute no longer computes all its
  other facts, and the special values walk each different subexpression
  once.
- ODE solvers, isolated values of the parameters: **each explicit branch**
  of a solution gets the cases (`solve_ode(y' - k*(y + 1/y)/x)` gives
  `y = +-sqrt(exp(2*k*(C1 + log(x))) - 1)`, each with the case `C1` at
  `k = 0`, where `y' = 0`; only a single explicit solution had cases); a
  solution at the point given as an implicit relation is inverted by
  elementary steps and proved by `check_ode_solution` (`dsolve_first_order(y'
  - x + (k*x + 1)*y)` has the case `C1*exp(-x) + x - 1` at `k = 0`); the
  first order solvers try the classical hints of the native `dsolve`
  (separable, Bernoulli, linear, ...) and the other first order solvers at a
  point where their own method fails; `riccati_ode` takes the basis of
  `dsolve_linear` when the special functions give one solution only (`y' =
  x*y**2 + (k + 1)*y - (k + 2)/(x + 1)` at `k = -3`, where the general
  solution in `Ei((k + 3)*(x + 1))` is undefined, was unsolved and had no
  case). `solvers._special_values.solution_cases` (and its SymPy face)
  returns a list of solutions.
- `polys.polyroots.roots`: the quartic `a*x**4 + ... + d` with `(c/a)**2 ==
  d` whose quadratic factors have irrational coefficients
  (`-5*x**4 + 5*x**3 - 2*x**2 + 5*x - 5`) raised `CoercionFailed` (a `Poly`
  over SymPy's `EX`); the quadratic formula is applied to the coefficients.
  Audit: 1000 random integer polynomials of degree 2 to 6 (products with
  repeated factors and this quartic branch among them), every root of
  `roots` and `all_roots` and its multiplicity checked against mpmath's
  `polyroots`, no failure.
- Inequalities over the reals (random audit against dense sampling):
  `solvers.isolation.isolate_real_roots` lost a root at the bound where a
  tail of constant sign was cut off (`sqrt(x) + sqrt(3*x - 2) - 2` on
  `[2/3, oo)` had no root, and `solve(sqrt(x) + sqrt(3*x - 2) >= 2, x,
  domain=Reals)` was `(2/3, oo)` instead of `[1, oo)`); the denominators
  which `together` cancels, or which the cases of an absolute value cancel,
  keep their points out of the solutions (`solve_inequality((2*x - 2)/(x -
  1) >= -3, x)`, `solve_transcendental(x/Abs(x) > -1, x)` and
  `Abs(x - 1)/(x - 1) > -2` contained the point where they are not
  defined; `solvers.inequalities.denominators` is public);
  `assumptions.analysis.certified_sign` decides a value with a hidden zero
  under a root by its reliable form (it was undecided), and `solve` leaves
  an inequality unsolved rather than drop an undecided closed end
  (`sqrt(x**2 + 3*x - 2) <= 2 - x` lost the ends `-3/2 -+ sqrt(17)/2` of
  its domain).
- `concrete.summations`: two terms which telescope, and hypergeometric
  terms with factorials, binomials, gamma functions or a sign `(-1)**k`, are
  summed (telescoping, Gosper) before the summand is expanded; a series whose
  first terms vanish is shifted to its first nonzero term at once instead of
  one step and one `combsimp` at a time; `lerchphi(-1, s, a)` (`s` a
  positive integer) is evaluated numerically by the digamma and Hurwitz zeta
  functions. The sum of `-k*rf(a, k)/k! + (k + 1)*rf(a, k + 1)/(k + 1)!`
  from 0 to `n` took minutes (0.2 s now), that of `(-1)**k*(2*k + a +
  1)/((k + a)*(k + a + 1))` 90 s (3 s), `(-1)**(k + 1)/(k + 1 + a) -
  (-1)**k/(k + a)` 21 s (0.1 s), `(-1)**k*(2*k + 1)/(k*(k + 1))` 16 s
  (0.1 s); some results are written differently (the telescoped form).

- `solvers` (random audit of the scalar ODE solvers, round 23): **cases
  of the parameters for implicit solutions**. A single implicit solution
  `Eq(F, G)` of a first order equation with parameters (from `solve_ode`,
  `dsolve_first_order`, `dsolve_lie`) is returned as `Eq(Piecewise(...),
  0)`, with a case, first, for each isolated value at which the relation
  is undefined while the equation is defined: `y' + (2*k + 2)*y = 0` by
  `dsolve_first_order` is `Eq(Piecewise((y - C1, Eq(k, -1)), (x +
  log(y)/(2*k + 2) - C1, True)), 0)`, the homogeneous `y' = 1 + 2*y/x +
  k*y**2/x**2` gets its cases `k = 0` and `k = 1/4` (the relation was in
  `sqrt(-1/(4*k - 1))` and `1/k`); the case is the relation of the
  solution at the point (the product of the `y - g_i` for explicit
  branches `y = g_i`), proved by `check_ode_solution`
  (`_special_values.implicit_solution_cases`). Explicit solutions keep
  `Eq(y, Piecewise(...))`.
  `check_ode_solution` checks a solution with cases in the parameters
  branch by branch (the first branches on open sets identically, each
  branch at the points where it is the one used: the `True` after
  `Ne(k, 3)` at `k = 3`); the residual of the whole `Piecewise` was not
  simplified to zero, so `solve_ode` dropped dsolve's valid
  `x**(3 - k)*(C1 + Piecewise((x**(k - 3)/(k - 3), Ne(k, 3)), (log(x),
  True)))` of `x*y' + (k - 3)*y = 1` for an implicit solution undefined at
  `k = 3` (likewise `y' + (k*x + 2*x/(x**2 + 1))*y = 1` at `k = 0`).
  Fixed: `riccati_ode` (and `dsolve_first_order`, `solve_ode` through it)
  returned the particular solution `-u1'/(a*u1)` without a constant as
  the general solution when the linear equation gave one solution `u1`
  (`y = 0` for `y' = y**2/x - x*y`, `y = 2/x` for `y' = y - y**2 + (2 -
  2*x)/x**2`); the second solution now comes from reduction of order, and
  there is no answer when its integral is not elementary. Fixed: the
  Whittaker and hypergeometric solutions of `solvers.special` kept
  `hyper((0,), (3/2 - k/2,), z)` (which is 1), whose equal parameters
  cancel at `k = 3` into `hyper((), (), z) = exp(z)`: the Riccati solution
  of `y' = -y**2 + (k/x + x)*y - (k + x**2)/x**2` did not solve the
  equation at `k = 3, 5, ...`; a zero upper parameter gives 1 now. `dsolve`
  prefers Bernoulli's explicit solution to the implicit separable one
  (`y' = -2*k*y - 2*y**2` is `exp(-2*k*x)/(C1 - exp(-2*k*x)/k)`, with the
  case `k = 0` in `solve_ode`; the relation was undefined at `k = 0`)
  unless it is one branch of a root, and an even power `y**(-2) = v` is
  inverted into both branches (`y' = y**3` had `y = 1/sqrt(-2*C1 - 2*x)`
  only).
- `integrals.residues.finite_rational_integral` (and `definite_integral`
  through it, first for these integrands): **real parameters in the
  complex coefficients**. The partial fractions hold wherever no pole is
  on the range, so at every value of the parameter except the isolated
  ones at which a pole is real (the real roots of the resultant of the
  real and imaginary parts of the denominator), which get cases of their
  own computed at the point, and under the condition that a real factor
  `x - b` of both parts has its root off the range: `1/(x - a*I)` over
  `(0, 1)` is `Piecewise((oo, Eq(a, 0)), (log((a + I)/a), True))` in 0.3 s
  (6 s), `1/((x - b)*(x - I))` for `b > 0` has its value for `b > 1` (it
  was unevaluated after 8 s). Fixed: `1/(x - 1/2 - a*I)` over `(0, 1)` was
  `log(1 - 2*I*a) - log(-2*I*a - 1)` for every `a`, `I*pi` at `a = 0`,
  where the integral diverges; the value is now under `Ne(a, 0)`.
  `1/(x**2 + I)` over `(-2, 1/2)` takes 1 s (19 s); `x/((x - b)*(x - I))`
  over `(-1, 3)` (`b > 3`) and `(x - 3)/((x - r)*(x + 6 - I))` over
  `(0, 1)` (`r < 0` or `r > 1`) are evaluated in 0.7 s (unevaluated after
  9 s and 19 s).
- `simplify.radsimp.radsimp`: a radical whose terms cancel once their
  integer powers are taken out is no term of the denominator (the bug:
  `radsimp(1/(sqrt(-I) - 2))` never returned, as in SymPy 1.14).
- `solvers.solveset.solveset`: a polynomial equation whose leading
  coefficient vanishes for some values of the parameters gets the case of
  the equation of lower degree (`a*x**2 + x - 1` gives
  `Union(ConditionSet(x, Eq(a, 0), {1}), ConditionSet(x, Ne(a, 0), ...))`;
  the solutions were `EmptySet`, or `{nan}` over the complex numbers, at
  `a = 0`); Cardano's formula for a cubic with one parameter gets a case at
  each value where it is `0/0` (the real root `2**(1/3) - 1` of
  `(1 - a)*x**3 + 3*x**2 + 3*x - a - 1` at `a = 0` was missing);
  `g(c*x + d) = r` for a periodic or exponential `g` gets the case of a
  slope `c` which vanishes (`sin(a*x) = 1/2` had `zoo` images at `a = 0`,
  `sin(a*x) = 0` holds for every `x` there); `sqrt(x**2 + a) = x` is left
  unsolved (it had no solution, and every `x >= 0` is one at `a = 0`).
  The new keyword `generic=True` gives the generic solutions alone, as
  SymPy's (`assumptions.solve.solve` uses it, since it makes these cases
  itself).
- `sets`: the sorting key of the sets of a union no longer raises a
  `TypeError` on a real number written with complex radicals
  (`(1/2 + sqrt(3)*I/2)**(1/3) + (1/2 + sqrt(3)*I/2)**(-1/3)`);
  `condition_set` of a `ConditionSet` whose conditions contradict each
  other (`Eq(c, 0)` around `Ne(c, 0)`) is `EmptySet` (it was a
  `ConditionSet` under `False`).
- `core.limits.limit`: the limit of `atan(1/(a*x))` at 0 for a real `a`
  was `atan(zoo/a)` (as in SymPy 1.14); it is `pi/2*sign(a)` written with
  logarithms, and `atan(a/x)` at 0, `atan(a*x)` at `oo` are evaluated.

- `integrals.definite.definite_integral`: rational functions times
  `exp(I*k*x)`, `cos(k*x)` or `sin(k*x)` over the real line are given to
  the residues before the line is cut at 0, and the antiderivatives with
  complex logarithms no longer raise on the comparison of `x + I`:
  `exp(I*x)/(x**2 + 1)**2` (`pi/e`), `x*exp(2*I*x)/(x**2 + 4)**2`,
  `(x + I)*exp(I*x)/(x**2 + 1)**3` are evaluated in a fraction of a second
  (they stayed unevaluated, or took 20 s). Rational functions whose
  coefficients are numbers, not all real, over a finite range are
  evaluated by the new `integrals.residues.finite_rational_integral` (and
  its face in `integrals.residues_sympy`)
  (partial fractions at the poles, `log((b - r)/(a - r))` for a pole `r`
  off the real line, continuous along the path; `CRootOf` of the norm
  over the rationals when the radicals are cube roots of complex
  numbers): `1/(x - I)` over `(0, 1)` is `log(2)/2 + I*pi/4`,
  `1/((x - 2)*(x - I))` and `(x + I)/(x**2 + x + 1 + I)` are found where
  they stayed unevaluated after 15-23 s, and such an integral whose poles
  cannot be had (`1/(x**13 + x + I)`) or which diverges at a real pole
  comes back unevaluated at once. The final tidying leaves constants in
  logarithms at `CRootOf` numbers alone, and does not look for the real
  form of a constant whose imaginary part is not zero.
- `solvers.dae.dsolve_dae`: faster. The exponential of the regular part
  is no longer simplified back from hyperbolic functions (the shorter of
  the two forms is kept; complex exponentials are simplified as before),
  and the components of the solution are simplified one coefficient of a
  constant at a time, the large parts (150 operations and more) only by
  `factor_terms` over a common denominator: a 3x3 system with a singular
  `A` and the eigenvalues `0, +-32/9` took 23 s and takes 1 s, its
  parametric form with eigenvalues in radicals of a quartic took 127 s
  and gets its cases `a = -1/2` and `a = 1` in about 12 s. The solutions
  are the same functions, written with the constants collected.
- `solvers.linear_systems.dsolve_system`, `solvers.dae.dsolve_dae` and
  `solvers.dae.matrix_exponential`: the isolated values of the parameters
  where the generic answer is undefined or no longer general get
  `Piecewise` cases, the problem solved again at the value and its
  solution checked by substitution. `Y' = [[a, 1], [0, 0]] Y` had the
  fundamental matrix `[[1, exp(a*x)], [-a, 0]]`, singular at `a = 0` (the
  solutions `1` and `exp(a*x)` of the scalar equation of the cyclic
  vector meet); it is now `[[1, Piecewise((x, Eq(a, 0)), (exp(a*x),
  True))], [-a, Piecewise((1, Eq(a, 0)), (0, True))]]`, and the particular
  solution `-exp(x)/(a - 1)` of the right-hand side `(exp(x), 0)` gets
  `x*exp(x)` at `a = 1`. `matrix_exponential` (Putzer) gets the cases of
  `matrices.functions.matrix_exp`. The cases of a system with two
  parameters include the lines where two eigenvalues meet (`a = -b`);
  a curve which is not one parameter solved with a numerical coefficient
  (`4*a*b - 3*a + 2*b**2 - b = 0`) gets none, as for the scalar
  equations. A constant matrix without a constant cyclic vector (its
  minimal polynomial a proper factor of the characteristic one,
  `[[0, 1, 1], [0, b, 0], [0, 0, b]]`) now gets its fundamental matrix
  from the exponential directly: the scalar equation of a polynomial
  cyclic vector was slow and its solutions carried spurious denominators
  (`3*b - 8`).
- `integrals.risch.risch_integrate`: `exp(x)*exp(-a*x)` had the case
  `exp(x)` at `a = 1`, where the antiderivative is `x` (the exponential
  `exp(-a*x)` over `exp(x)` was taken for `1` where the denominator
  `a - 1` vanishes); the case is now made only where the exponent of the
  monomial vanishes with the denominator (`exp(a*x)` at `a = 0`).
  `dsolve_dae` took its wrong particular solution at `a = 1` for `y1' =
  a*y1 + y2 + exp(x)`, `y2' = 0`.
- `_special_values`: a branch whose condition gives one parameter two
  values (`Eq(b, -3/2) & Eq(b, 1)`, made by `piecewise_fold` of two
  components with cases in `b`) was read as the point `b = 1`, its value
  then taken there; `condition_point` no longer gives a point for such a
  condition, and the branch, which never holds, is dropped. A value
  whose denominator vanishes at a point with symbolic values only once
  expanded (`a*exp(2*x)/(a**2 + a*b - 4*a - 2*b + 4)` at `a = 2 - b`) is
  now undefined there (`undefined_at`), so that the point gets its case.
- `matrices.functions` (`matrix_exp`, `matrix_power` with a symbolic
  exponent, `matrix_function`; `ExprMatrix.exp` and `.power`): the
  isolated values of the symbols of the matrix where two eigenvalues meet
  get `Piecewise` cases. The generic components divide by the differences
  of the eigenvalues, so `exp(t*[[a, 1], [0, 0]])` had the entry
  `exp(a*t)/a - 1/a`, undefined at `a = 0`; it is now `Piecewise((t, Eq(a,
  0)), (exp(a*t)/a - 1/a, True))`, the function computed again at the
  value (`[[a, 1, 0], [0, 0, 1], [0, 0, b]]` gets `a = 0`, `b = 0`, `a = b`
  and `a = b = 0`; the powers of `[[a, 1], [0, b]]` get `n*b**(n - 1)` at
  `a = b`). Found by a random audit of the linear algebra of
  `sympy_extras.matrices` against mpmath at 400 bits (no wrong result was
  found in the determinants, inverses, adjugates, ranks, echelon forms,
  null spaces, linear systems, characteristic polynomials,
  pseudoinverses, LU/LDL/Cholesky/QR, inertia, eigenvalues, eigenvectors,
  diagonalisation, Jordan and Frobenius forms, invariant factors, Smith and
  Hermite forms and exponentials at generic values). The documentation of
  `matrices.eigen` now says that its answers with symbols are the generic
  ones, as those of `matrices.linalg` are.
- Equations over the complex numbers left as a `ConditionSet` now have
  their exact solutions, in `solvers.solveset.solveset` and
  `assumptions.solve.solve` (`domain=Complexes`): equations rational in
  exponentials `exp(c_k*x + d_k)` and powers `b**(c_k*x + d_k)` of numbers
  whose slopes are rational multiples of one another (`2**x = 5`,
  `exp(2*x) + 2*exp(x) - 4 = 0`, `4**x - 2**x = 1`, `exp(x/2) + exp(x) = 2`)
  through the rational equation in `t = exp(c*x)`, each root `r` giving
  `(log(r) + 2*I*pi*n)/c` for the integers `n`; `log(u) = r` as `u =
  exp(r)` under `-pi < im(r) <= pi` (`ConditionSet(x, (-pi < im(a)) &
  (im(a) <= pi), {exp(a)})` for `log(x) = a`, nothing for `log(x) =
  -I*pi`); Lambert's equations whose denominator is an exponential
  (`x*exp(-x) = 6`: `-LambertW(-6, n)`). `exp(x) = a` is under `Ne(a, 0)`
  (it gave `log(a) + 2*I*pi*n` at `a = 0`), and `x*exp(x) = a` has the case
  `Eq(a, 0)` with the root `0` (it gave `LambertW(0, n)`, `-oo` for `n !=
  0`). The callers take the generic solutions where they need them: the
  point of an `Order` (`core.order`: `-log(k)` for `k - exp(-d)`, the
  parts under `Ne` on the parameters opened, those under `Eq` dropped), and
  `solve` of systems (a family under a condition on the parameters).
- `assumptions.ask`/`refine`: an inequality with roots, logarithms or
  inverse functions in its sides is decided only when the sides are real
  by their structure, not because its variables are: `refine(Max(z**(1/3),
  1) > z, z < -1)` was `True`, where `z**(1/3)` is not real and the maximum
  is not defined (now unchanged). `Max`/`Min` of real arguments, `LambertW`
  on `[-1/e, oo)`, `asec`, `acsc`, `acoth`, `asech`, `acsch` on their real
  domains are known real.
- `assumptions.solve.solve` of a rational equation over the complex
  numbers with roots in radicals of degree 3 to 5 checks each root by its
  residual with 30 digits and compares two roots by their values before
  simplifying their difference: `-4 - (2*x**5 - 3*x**4 - 5*x**3 +
  x**2)/(2*x) = 0` took about a minute (the time limit), now under a second,
  with the same result.

- Wrong solutions of equations found by a random numerical audit of
  `assumptions.solve.solve` and `solvers.solveset.solveset`:
  `solveset` over the complex numbers listed the roots of the numerator of
  a parametric rational equation even where they are poles
  (`(x**2 - a)/(x - 1) = b` gave `x = 1` at `a = 1, b = 2`, `(x - a)/(x -
  b) = 0` gave `{a}` at `a = b`): such a root is now under the condition
  `Ne(denominator, 0)` (SymPy's `Complement` with the poles); over the reals
  a logarithmic equation kept a root where the logarithms are not real
  (`log(3*x + 4) - log(x - 4) = -3/2` had `x ≈ -1.76`, where the complex
  logarithms differ by a real number): the arguments of the logarithms and
  the bases of fractional powers must be positive (nonnegative) at a root.
  A pole which `together` cancels (`x**2/x` is `x`) was taken for a root:
  `3 + (4*x**4 + 4*x**3 - 4*x**2 - 3*x)/(2*x**2 + x) = 0` had the solution
  `0` in `solve` and `solveset`, over the reals and the complex numbers,
  and `1 + (x**2 - x)/x >= 0` was `Interval(0, oo)`; `facts.normalize`
  now keeps `Ne(x, 0)` for such a denominator, and `solveset` removes its
  zeros. `solve` over the reals had no case for a value of a parameter which the
  conditions of its solutions exclude when the equation is not a
  polynomial: `a*exp(x) + b*exp(-x) = c` had the roots of the quadratic in
  `exp(x)` under `Ne(2*a, 0)` alone, now also `{-log(c/b)}` under `a = 0`
  (and every real number at `a = b = c = 0`).

- `solvers.recurr.rsolve_linear`: **general solutions (no initial values)
  hold from `n = 0`**: the closed form was returned as it is when its sums
  start later, so that the general solution of `(n**2 + 5*n + 6)*y(n) -
  (2*n**2 + 8*n + 6)*y(n + 1) + (n**2 + 3*n + 2)*y(n + 2) = (-1)**n`
  (sums from `k = 2`) failed the recurrence at `n = 0, 1`, and an
  `Eq(a, -1)` case `2**n*C0/n + ...` was undefined at `n = 0` and wrong at
  `n = 1, 2`. The first values and the constants now solve the equations
  before the index from which the closed form holds, the values that
  differ get `Eq(n, m)` cases, and a value that no equation determines
  (trailing coefficient zero there) gets a constant of its own. **Zeros of
  the leading coefficient** at nonnegative integers free the value after
  them: `(n - 2)*y(n + 1) = (n - 1)*y(n)` was `C0*(n - 2)`, now two
  constants (`y(0) = 2*C1`, `y(1) = C1`, `C0*(1 - n/2)` from `n = 2` on);
  with initial values the constants they leave free stay, and initial
  values after the start no longer leave the first values undefined
  (`y(n + 1) = n*y(n) + 1`, `y(3) = 5` was undefined at `n = 0`, now a
  constant there). The pivots of these equations are special values of
  the parameters: `(n - 2)*y(n + 1) = (n + a)*y(n)` gets cases at `a = 0,
  -1, -2`, where a value before `y(3)` is free; the `Eq(n, m)` cases no
  longer hide such points (`(n + 1)*y(n + 1) = a*(n - 2)*y(n)` took
  `-2*C0/a` at `a = 0`, `n = 1`). A zero beyond `n = 40` gives `None`. **Equations of order zero** at a parameter value (`a*y(n +
  1) = n*(n + 2)*y(n) + n` at `a = 0`) whose coefficient vanishes at a
  nonnegative integer have a free value there (a constant, or the initial
  value) instead of no case.

- `series`: **functions of an argument of the order `x**0` through
  logarithms**: `exp(1/log(x)).series(x, 0, 3)` never returned from the
  left and raised `ValueError` from the right (SymPy hangs); it is
  `exp(1/log(x)) + O(x**3)`, `exp(x + 1/log(x))` is `exp(1/log(x))*(1 + x
  + x**2/2) + O(x**3)`. `x*exp(1/log(x))` was `x + O(x**3)` (the product
  took the term `exp(1/log(x))` as its leading coefficient `1`). The order
  term keeps the logarithms of the Taylor remainder: `atan(x*log(x))` and
  `exp(x*log(x) + 1/log(x))` were given `O(x**3)` for an error of the order
  of `x**3*log(x)**3` (SymPy has the same for `atan`).
- **Assumptions: wrong definite answers found by a random numerical
  audit** (random expressions and contexts checked against mpmath at
  sample points consistent with the assumptions):
  - `tan(pi*a)`, `cot`, `sec` and `csc` of a rational multiple of `pi`
    with a symbolic coefficient were algebraic, hence finite (SymPy's rule),
    while `tan(pi*a)` is `zoo` at `a = -5/2`: they are algebraic only when
    the coefficient is known to avoid the poles (`is_finite` is `None`).
  - `binomial(n, k)` with integer `n` and odd `k` was negative whatever the
    sign of `n` (SymPy's rule): `binomial(i2 - i, 3)` for negative integers
    `i`, `i2` is `binomial(1, 3) = 0` at `i = -4`, `i2 = -3`. It is
    negative only for a negative `n` and a nonnegative odd `k`.
  - `assumptions.sat.satisfiable` returned models which do not satisfy the
    formula: the witness came from the polynomial literals alone, the
    predicates (`Q.even(x)`) and the non-polynomial assumptions only checked
    for consistency, so `satisfiable(Q.even(x) & (x > 0))` was `{x: 1}`,
    `satisfiable(Q.positive(atan(z)) & Q.negative(z))` was `{}`. A model is
    now checked on every literal and assumption the polynomial part leaves
    out (a predicate of a variable the witness does not fix is still left
    to the consistency of the predicates); integer predicates of a variable
    make the search integer; otherwise the answer is `None`.
  - `assumptions.ask.ask` answered `True` for an inequality whose sides are
    not known to be real when their difference is a number (`x <= x + 5`
    for a complex `x`, also inside a conjunction): such an answer now needs
    real sides, otherwise it is `None`.

- `solvers.recurr.rsolve_linear`, `rsolve_dalembertian`: **no wrong values
  at the parameters which make a rising factorial in a sum vanish**: the
  solution of `(n + 1)*y(n + 1) = (n + a)*y(n) + 2**n` was
  `RisingFactorial(a, n)*Sum(2**k*factorial(k)/RisingFactorial(a + 1, k),
  ...)/(a*factorial(n))`, `0` from `n = 1 - a` on at every negative integer
  `a` (the factor outside zero, the sum infinite): `y(3) = 0` at `a = -1`
  instead of `5/3`. The factors multiplying a sum whose terms have a
  denominator depending on a parameter now go inside it, the quotients of
  rising factorials and of products cancelled (`Sum(2**k*factorial(k)*
  RisingFactorial(a + k + 1, n - k - 1)/factorial(n), ...)`, a polynomial
  in `a`), so that the value is right there, or undefined, never another
  value; the `Eq(a, 0)` case is gone (the formula holds there). The pairs
  are a maximum matching (linear denominators `a + k` count as rising
  factorials of length one); a solution in which a denominator of the
  terms still vanishes on such a family beside a factor which may vanish
  (`RisingFactorial(a, n)/RisingFactorial(a + 3, j)`, whose `a + n` does
  not cancel) is not returned: `None` where wrong values were (an
  equation of order two with `y(4) = 0` at `a = -3` instead of
  `-13/48`). The closed forms of the sums run under the time limit of
  the settings: `y(n + 1) = (n + a + 1)*y(n) + (-1)**n` took 699 s, now
  about a second; so does the check of a candidate particular solution
  (minutes on some equations of order two with a parameter, now `None`
  after the limit).
  `lowergamma` at a negative argument is evaluated by Kummer's series:
  mpmath's `gammainc(63/5, 0, -1)` recurses without end (mpmath 1.3.0).
  `solvers.isolation.isolate_real_roots`: an exact rational root inside an
  isolating interval (a denominator up to 16) comes back exactly: the root
  `0` of `4*x**2 + exp(x) - 1` was a `TranscendentalRoot` around it, on
  which membership tests at `x = 0` failed.
- **Wrong limits and series found by a random numerical audit** (series,
  limits, Mellin and Laplace transforms, sums and products to `oo`
  against mpmath; SymPy has the same bugs):
  - one-sided limits through a function whose argument jumps at the
    point: the leading terms of `exp`, `sin`, `cos`, `tan`, `tanh`,
    `atan`, `gamma`, `digamma`, `floor`, `frac` and of the functions
    without a rule of their own (`zeta`, `loggamma`, `besselj`, ...) took
    the argument at the point, not from the side: at 0 from the left
    `exp(acot(x))` was `exp(pi/2)` (now `exp(-pi/2)`), `sin(acot(x))` 1,
    `gamma(acot(x))` `gamma(pi/2)`, `exp(floor(x) + 1/3)` `exp(1/3)`,
    `zeta(floor(x) + 13/3)` `zeta(13/3)`; `gamma(atan(x))` at `-oo` was
    `gamma(AccumBounds(-pi/2, pi/2))`, now `gamma(-pi/2)`;
  - series of a function of an argument of the order `x**0` through
    logarithms: `atan(1/log(x))`, `sin(1/log(x))`, `tanh(1/log(x))` were
    `O(x**n)` and `atan(log(x))` was `-pi/2 + O(x**n)` (the order of
    `O(1/log(x))` was taken as `-1`, `getn()` now gives 0); they are
    `atan(1/log(x)) + O(x**n)`, `-pi/2 - atan(1/log(x)) + O(x**n)`, with
    the terms of the powers of `x` beside the logarithmic part;
    `log(1 + 1/log(x))` kept a dummy of its expansion;
  - `concrete.summations.summation`: the partial fractions of a convergent
    sum with symbolic coefficients were summed one by one, the infinities
    of the divergent ones left with their coefficients: the sum of `(a +
    n)/((n + 1)**2*(n + 5/2))` from 1 was `oo*(10/9 - 4*a/9) + ... +
    oo*(8*a/9 - 20/9)`; it is now the closed form, and a divergent sum of
    this kind stays unevaluated.

- `solvers.recurr.rsolve_linear`: **isolated values of the parameters get
  `Piecewise` cases**, the recurrence solved again at each: where two
  characteristic roots meet (`y(n + 2) - (a + 1)*y(n + 1) + a*y(n)` with
  `y(0) = 1, y(1) = 2` was `a**n/(a - 1) + (a - 2)/(a - 1)`, now with the
  case `(n + 1, Eq(a, 1))`; `C0 + C1*a**n` and `y(n + 2) - 2*a*y(n + 1) +
  y(n)` were no general solutions at `a = 1`, `a = -1`), where the
  particular solution has a pole (`y(n + 1) - a*y(n) - 1` gets `(C0 + n,
  Eq(a, 1))`, `2**n/(2 - a)` the case `a = 2`), where the constants fitted
  to the initial values or the terms of a sum have one, and where the
  leading or trailing coefficients vanish (the order drops; `y(n + 2) -
  a*y(n)` at `a = 0` has the free values `y(0)`, `y(1)` and then `0`). A
  right-hand side `0**n` (`a**n` at `a = 0`) is solved as an impulse at
  `n = 0`. The poles at every negative integer (`1/RisingFactorial(a + 1,
  k)` in a sum) are not isolated and get no case. Initial values which
  leave constants free keep them (`n*y(n + 1) = (n + 1)*y(n)` with `y(0) =
  0` was `0`, now `C0*n`). `_special_values.with_special_values` takes
  `max_points`, and keeps the order of the branches of the value at a
  point when it sorts the cases (a branch whose condition was no point
  could be put after the next one, which then took its values).


- `simplify.radsimp.radsimp` **no longer multiplies by a conjugate which
  may vanish** where the input is defined: `radsimp(1/(sqrt(Abs(r)) +
  sqrt(2)))` was `(sqrt(Abs(r)) - sqrt(2))/(Abs(r) - 2)`, `0/0` at `r = 2`
  and `r = -2` (SymPy 1.14 has `(sqrt(Abs(r)) - sqrt(2))/(r - 2)`, wrong for
  `r < 0` too). A symbolic denominator is rationalized when the conjugate is
  a sum of principal square roots and positive numbers, or the core proves
  it (or the new denominator) nonzero: `1/(sqrt(x) - 1)` still is,
  `1/(1 + sqrt(x))` stays; `generic=True` gives SymPy's form.
- `binomial(n, k)` for a negative integer `n` is `zoo` only for a `k` known
  to be no integer: `binomial(-4, k)` stays for a symbol `k` (SymPy has
  `zoo`, although the value at every integer `k >= 0` is finite), so the
  sum of `(-1)**k*binomial(z, k)` from 0 to `n` at `z = -4` is no longer
  `zoo*(-1)**n*(-n - 4)`.
- Sums: **a term `0/0` makes the sum undefined**: `Sum((-1)**k*k*binomial(n,
  k)/(k + z), (k, 0, n)).doit()` has the unevaluated sum for the integers
  `z <= 0` (it was `-1` at `z = 0` for `n >= 1`, the term at `k = 0` having
  been computed with the index substituted first, `0*binomial(n, 0)/z`).

- Limits and sums with parameters: **the poles of gamma functions in a
  parameter are cases of their own**. `limit(x*gamma(x - b), x, 0)` is a
  `Piecewise` with `(-1)**b/gamma(b + 1)` at the integers `b >= 0` (it was
  0 for every `b`), also for factorials, binomial coefficients, beta,
  polygamma, harmonic and zeta functions. A closed form which is a number
  for parameters which put a term `1/0` in the range of a sum has the
  unevaluated `Sum` there: `Sum(1/((k + b)*(k + b + 1)), (k, 0, oo))` is no
  longer `1/b` (nor had the term `1/(b + oo)`) at the integers `b <= 0`, and
  `Sum(1/((k - 3)*(k - 2)), (k, 0, oo))` stays (it was `-1/3`). The sums of
  `(-1)**k*binomial(n, k)/(k + z)`, `x**k/factorial(b + k)` and
  `gamma(b + k)/gamma(c + k)` have closed forms which hold at the integers
  where those found before were `nan` or wrong, the first one for an
  integer `n` of unknown sign too (the tail with the factor `binomial(n,
  n + 1)` is dropped for `n >= 0`).
- Sums at the zeros of what their closed forms divide by: `karr.summation`
  of `binomial(n, k)*factorial(k)*z**k` from 0 to `n` has its case `Eq(z,
  0)` (it was silently 0 there, the sum is 1), and so has every value whose
  inner `Sum` has undefined terms at isolated values of a parameter; a value
  whose inner sum has poles which move with the index (`1/(j*z - 1)`) and
  the summand has not is no longer given, the sum stays. The conditions of
  the sums in powers of `1/z` are written `Abs(z) > 1`, not `1/Abs(z) < 1`,
  a `TypeError` at `z = 0`, and a closed form whose zero denominator is
  hidden by a factor 0 has the unevaluated `Sum` there (the sum of
  `binomial(n, k)*z**(n - k)` from 1 to `n` at `z = 0`).
- Limits found now: `x*exp(1/sqrt(-x))` and `exp(-1/sqrt(x))/x` at 0 from
  both sides, `Ei(1 - I/x)`, `factorial2(1/x)`, `LambertW(x)` at infinity,
  `catalan(x - 2)` at 0; `gamma(x + c)/gamma(x + b)` under assumptions.
  `gamma(x + 1/2)/gamma(x) - sqrt(x)` and other sums of quotients of gamma
  functions and powers take 0.1 s, not 7 s.
- Tests which picked their points or their cases by hand:
  `test_solvers_native.py` checks the conditions of the conditional
  roots on a grid of 20 Gaussian rational values of the parameter (the
  axes, the quadrants and their bisectors) with exact zeros (minimal
  polynomials) instead of five points within `1e-12`;
  `test_gammasimp.py` and `integrals/tests/test_parameter_cases.py`
  take the case of a `Piecewise` at a point by the substitution of the
  core instead of a loop on its conditions.
- `matrices.svd.svd` of a matrix with symbols: **the cases on curves,
  at irrational values beside another symbol, with `I`, and with real
  expressions in the entries**, which raised `NotImplementedError`.
  Where the formulas of the generic decomposition fail on the zeros of
  an irreducible polynomial which gives no symbol as a polynomial in the
  others (the circle `a**2 + b**2 = 1` where the rank of `[[a, b - 1],
  [b + 1, -a]]` is 1, the hyperbola `a*b = 1`, `a**2 = 2` in a matrix
  with `b`), the matrix is decomposed over the field of the fractions of
  the polynomials modulo it (new module `matrices.svd_locus`,
  `LocusField`: normal forms, inverses by linear systems, the squarefree
  classes of Yun), and that decomposition is a case with the equation as
  its condition (`Eq(a**2 + b**2, 1)`, `Eq(a, sqrt(2))`), with its own
  cases at the points where it fails (the minimal primes of the ideal of
  two polynomials; a factor which does not change its sign, such as a
  discriminant, at its singular points only). A matrix with `I` and
  symbols is decomposed with the Hermitian `M^* M` over the rational
  functions of the symbols and `I`. Entries which are polynomials in
  expressions which are real at all the real values of the symbols
  (`exp(x)`, `sin(x)`, `sqrt(2)`, `pi`) are decomposed with a new real
  symbol for each (with the sign known of it), which is sound without
  their relations: a case such as `Eq(sin(x), 0)` appears in the result;
  an expression which is not known to be real (`sqrt(x)`, `exp(I*x)`) is
  still refused, and so are curves above the degree 4 in each symbol.

- `sympy_extras.solvers.solveset`, `sympy_extras.solvers.transcendental`:
  over the reals, **`f(x) = a` for a function inverted on a range only
  is solved under the condition of the range** (it was left as a
  `ConditionSet` of the equation): `asin`, `acos`, `atan`, `acot`,
  `asec`, `acsc`, `acosh`, `asech` on their principal ranges
  (`solveset(Eq(asin(x), r), x, Reals)` is `ConditionSet(x, (-pi/2 <= r)
  & (r <= pi/2), {sin(r)})`; SymPy's `{sin(r)}` is wrong outside the
  range: `asin(sin(2))` is `pi - 2`), `asinh`, `atanh`, `acoth`, `acsch`
  for the real values they take, `Abs(x) = a` (`{-a, a}` under
  `a >= 0`), `LambertW(x) = a` on its two real branches (`a >= -1`,
  and `a <= -1` for the branch -1), `sin(x) = a`, `cos(x) = a` (the two
  images of the integers under `-1 <= a <= 1`), `tan(x) = a`,
  `cot(x) = a`, and `x**s = a` with a real exponent `s` which is no
  rational number (a positive root for `a > 0`, a negative one for an
  integer `s` of the right parity, `0` for `a = 0` and `s > 0`, every
  `x` for `s = 0` and `a = 1`). A right side which is not known to be real
  adds `Eq(im(a), 0)`, the range written on `re(a)`: the functions are
  the real ones, and a value which is not real is no value of them
  (`acosh(x) = I*pi/3` has no solution, though the principal value of
  `acosh(1/2)` is `I*pi/3`). Compositions go through the same step
  (`asin(2*x + 1) = r`, `log(asin(x)) = a`, `Abs(exp(x) - 2) = r`).
  `sympy_extras.assumptions.solve.solve(..., domain=Reals)` gives the
  same sets. The condition `a > 0` of `exp(x) = a` for a real symbol
  `x` and a parameter which is not known to be real is written
  `Eq(im(a), 0) & (re(a) > 0)` (its substitution at `a = I` was an
  error of the core).
- `sympy_extras.assumptions.solve.solve`: **a solution at which the
  flags of the unknown are not decided is a solution under the
  condition that it has them** (behaviour change: it was kept for every
  value of the parameters, as SymPy's `solve` keeps it).
  `solve(Eq(q**2, a), q)` for `q = Symbol('q', positive=True)` was
  `{-sqrt(a), sqrt(a)}` and is `ConditionSet(q, Eq(im(a), 0) & (re(a) >
  0), {sqrt(a)})`; `solve(a*k - 1, k)` for an integer `k` was `{1/a}`
  and is `ConditionSet(k, Contains(1/a, Integers), {1/a})`. The flags
  written as statements are the signs (`positive`, `negative`,
  `nonnegative`, `nonpositive`, `nonzero`, `real`), `zero`, `integer`,
  `rational`, `even`, `odd`, and their negations (the other flags and
  the points of systems: next entry).
- `sympy_extras.assumptions.solve.solve`: **every flag of the unknown,
  the points of systems and the assumptions given as statements give
  conditions on the parameters** (behaviour change, after the entry
  above). (1) The flags which are no relation or membership no longer
  keep a candidate for every value of the parameters:
  `solve(Eq(p**2, a), p)` for a prime `p` was `{-sqrt(a), sqrt(a)}` and
  is `ConditionSet(p, Eq(im(a), 0) & (re(a) > 0) & Q.prime(sqrt(a)) &
  Contains(sqrt(a), Integers), {sqrt(a)})` (`prime`, `composite`: the
  statements they imply with the predicate; `algebraic`,
  `transcendental`: the predicate; `irrational`, `noninteger`,
  `imaginary`, `hermitian`, `antihermitian`: relations and memberships;
  `finite`, `complex`: nothing, a solution is a complex number;
  `infinite`: no solution, it raised `TypeError`).
  `sympy_extras.sets.condition_set` decides the predicates of `Q`
  applied to numbers, so that the set at `a = 4` is `{2}` and at
  `a = 16` is empty. (2) A point of a system at which the flags are not
  decided comes under the same conditions (`solve([Eq(q**2, a), Eq(y,
  q + 1)], [q, y])` for a positive `q` was both points for every `a`).
  (3) `solve(x**2 - a, x, x > 0)` was `ConditionSet(x, x > 0,
  {-sqrt(a), sqrt(a)})`, whose substitution at `a = -1` raised
  `TypeError`, and is `ConditionSet(x, Eq(im(a), 0) & (re(a) > 0),
  {sqrt(a)})`, as with the flag `positive`: the relations and the
  memberships of the unknown are written at each candidate
  (`sympy_extras.solvers.solvers.sign_statement`, which also writes
  `c*sqrt(w) + d > 0` as a statement on `w`). (With a `domain` given
  the candidates stayed under the statements on the unknown; no longer,
  see the next entry.)
- `sympy_extras.assumptions.solve.solve`: **the statements on the
  unknown give conditions on the parameters with a `domain` given too**
  (behaviour change). `solve(x - c, x, (x > 0) & (x < 1),
  domain=Reals)` was `ConditionSet(x, (x > 0) & (x < 1), {c})` and is
  `ConditionSet(x, (c > 0) & (c < 1), {c})`; `solve(x**2 - a, x, x > 0,
  domain=Reals)` is `ConditionSet(x, a > 0, {sqrt(a)})`;
  `solve(x**3 - c**3, x, domain=Reals)` was `Union({c},
  Intersection({c*(-1/2 - sqrt(3)*I/2), c*(-1/2 + sqrt(3)*I/2)},
  Reals))` and is `{c}` (a candidate which is real at one value of a
  parameter only, where a solution kept for every value gives it, is
  left out; one which is a new solution there comes under `Eq(c,
  value)`, written at the value). The conditions of a candidate are
  tidied (`(c > 0) & (c < 1)` for `(c > 0) & (c - 1 < 0)`, `a > 1` for
  `(a > 0) & (1/a - 1 < 0)`). The definite integrals
  (`integrals.definite._candidate_points`,
  `integrals.antiderivative.real_candidates`) read the candidates of
  the sets under conditions on the parameters, nested ones too. Also:
  (1) **a solution of an equation with denominators** was left under
  the inequation of the denominator as a condition on the unknown, with
  nothing decided under it (`solve(1/x - a, x, x > 0)` was
  `ConditionSet(x, Ne(x, 0), Intersection(Complexes, {1/a},
  Interval.open(0, oo)))`): it is `ConditionSet(x, Eq(im(a), 0) &
  (re(a) > 0), {1/a})`, `solve(1/x - a, x)` is `{1/a}`, and a solution
  which is a root of the denominator at some values of the parameters
  comes under the condition that it is none (`solve((x**2 - a**2)/(x -
  1), x)` is `Union(ConditionSet(x, Ne(a, -1), {-a}), ConditionSet(x,
  Ne(a, 1), {a}))`). (2) **The statements on the unknown are decided at
  the solutions of an equation solved by cases**: `solve(Eq(x*Abs(x),
  a), x, (x > 1) & (a > 0))` was `Intersection({sqrt(a)},
  Interval.open(1, oo))`, and with `x > 1` and `domain=Reals` the
  equation was not solved at all (`ConditionSet(x, (x > 1) & Eq(a,
  x*Abs(x)), Complexes)`); both are `{sqrt(a)}` under `a > 1`. (3) **An
  intersection of intervals with symbolic ends is one interval by cases
  on the order of the ends**
  (`sympy_extras.solvers.transcendental.interval_cases`, new):
  `solve(Abs(x) > a, x, domain=Reals)` was
  `Union(Intersection(Interval(0, oo), Interval.open(a, oo)),
  Intersection(Interval.open(-oo, 0), Interval.open(-oo, -a)))` and is
  `Interval.open(a, oo)` under `a >= 0`, `Interval(0, oo)` under `a <
  0`, `Interval.open(-oo, 0)` under `a <= 0`, `Interval.open(-oo, -a)`
  under `a > 0`; the intervals which are empty wherever their condition
  holds are left out. (4) `sympy_extras.solvers.solvers.sign_statement`:
  the sign of a quotient of real expressions is that of the product
  where the denominator is not zero (`(a > 0) & (1/a - 1 < 0)` raised
  `TypeError` at `a = 0`: `zoo < 0`).
- `sympy_extras.solvers.solveset`, `sympy_extras.solvers.transcendental`
  over the reals: **equations with `Abs`, `sign`, `Max`, `Min`,
  `Heaviside` or `Piecewise` of real expressions and the unknown beside
  them are solved by cases with a parameter** (they were left unsolved:
  `ConditionSet(x, Eq(x + Abs(x), r), Reals)`): `Abs(x) + x = r` is
  `{r/2}` under `r >= 0` and the negative numbers under `r = 0`,
  `x*Abs(x) = r` is `{sqrt(r)}` under `r >= 0` and `{-sqrt(-r)}` under
  `r < 0`, `Abs(x - 1) + Abs(x + 1) = r` is `{r/2}` under `r >= 2`,
  `{-r/2}` under `r > 2` and `[-1, 1)` under `r = 2`. **`x**b = c` with
  an exponent which is not known to be real is solved** (left unsolved
  before): the solutions of a real exponent under `Eq(im(b), 0)`, and
  under `Ne(im(b), 0)` the real `x` at which the principal power is
  `c` (`exp(2*k*pi)` for `x**I = 1`; `x = E` for `x**I = exp(I)`).
  **`LambertW(x, k) = c` for a branch other than 0 and -1 is
  `EmptySet`** (left unsolved before): these branches are real nowhere
  on the real line.
- `sympy_extras.solvers`: the two checks which accepted a solution of a
  differential equation from sample points **prove the residual zero
  first**, and accept numerically only what agrees at several points in
  general position at a high precision.
  `_special_values.proved_identically_zero` (new) tries the normal
  forms (`normal_form`, of the expression and of it over one
  denominator; `cancel`, with the products of exponentials joined and
  as they are) after writing the Bessel functions of contiguous orders
  with two of them (`contiguous_bessel`, new), the structure theorem
  and `simplify`; the value of a general solution at an isolated value
  of the parameters (`_solves`) is then checked at six points with 50
  digits against the size of the terms of the expanded residual (it was
  two points and `1e-20` beside 1: a residual of `1e-30`, or one of
  terms of size `1e-45`, was accepted). An implicit relation of an Abel
  equation (`abel._defines_solution`) is proved where its constant is
  isolated, `G(x, y) = C1`, by the identity `G_x + G_y*(f3*y**3 +
  f2*y**2 + f1*y + f0) = 0`, with the root of the relation taken for a
  new variable (`w = s**2` in the Bessel functions of `2*w**(3/2)/3`);
  what is not proved must agree with 40 digits at four random points of
  real curves (it was accepted on one point to 12 digits, and when no
  point could be placed on a curve: such a relation is now refused). On
  the tests of the solvers every solution the two checks accept is now
  proved, none on points only.
- `sympy_extras.integrals.definite`: `exp(-s*x)*g(x)` over `(0, oo)` goes
  to the theorems on Meijer G-functions (under a sixteenth of the time
  limit, checked numerically) before the antiderivatives and
  differentiation under the integral sign (sympy/sympy#31275 V127, V133,
  V134). The Laplace integrals of `log(t + a)`, `Shi(t)` and `Chi(t)`
  spent the whole first half of the time limit on those methods before
  the theorems, the last method, answered: 15, 19 and 21 s are now 1, 8
  and 10 s, the values unchanged (what is left for `Shi` and `Chi` is
  the quadrature of the numerical check).

- `check_ode_solution` (`sympy_extras.solvers.ode` and its SymPy face)
  checks implicit solutions `Eq(F(x, y), G(x, y))` through their
  derivatives before solving them: `y'` from the derivative of the
  relation (and its derivatives for higher orders) is substituted into
  the equation, the residual is evaluated first at points of the
  relation (a wrong relation is `False` at once, with the numerical
  checks on), then simplified, reduced modulo the relation when it
  vanishes only there (`y' = y/x` for `y**2 = C1*x**2`). A relation which
  the native `solve` gives up on (`y + sin(y) = x + C1`), or solves into
  branches which `simplify` does not prove (LambertW, Cardano), was
  `None`, right or wrong; such relations are now `True` or `False`, and
  the check of a wrong implicit relation no longer runs into the time
  limit.
- `sympy_extras.integrals.residues.period_integral` no longer trusts a
  pole position decided at one sample of a single parameter when the
  assumptions let the parameter cross a value where a pole meets the
  unit circle. The bug: `1/(2 + c*cos(x))` over `(0, 2*pi)` under `c > 0`
  was `2*pi/sqrt(4 - c**2)` with no condition, wrong for `c >= 2`, where
  the integral diverges. It is now that value for `0 < c < 2`.
- The native series of `Ei` at infinity keeps the branch of a polar
  argument: `Ei(q*exp_polar(+-I*pi))` with `q -> +oo` expands as
  `+-I*pi` plus the series of `Ei(-q)` (SymPy 1.14 drops the `I*pi`,
  issue #25; the native code raised `PoleError`), so the series of
  `expint(2, 1/w)` is `O(w**n)`. The Gruntz limits rewrite `expint(n, z)`
  with a positive integer order and a positive argument through
  `eis(-z)` (`limit(x*exp(x)*expint(2, x), x, oo)` is 1, SymPy's
  `-oo*I`; unevaluated before), and `mrv_leadterm` raises `PoleError`
  when an expansion stays `O(w**n)` beyond `n = 128` (SymPy's loop never
  ends on an exponentially small function).
- `sympy_extras.solvers.ode.check_ode_solution` (and its SymPy face)
  answers `True`, `False` or `None` (issue #25): `None` when the residual
  is neither simplified to zero nor shown nonzero, where SymPy's
  `checkodesol` answers `False` for correct solutions in `hyper` or
  Bessel functions; `False` only when the residual of an explicit
  solution has a reliable nonzero value at a sample point (with the
  numerical checks on). Callers that test the truth value see no change.
- Wang's factorisation over `ZZ` (`polys.multifactor.zz_wang`) computes
  the prime above the Mignotte bound only when there are factors to lift:
  an irreducible bivariate polynomial with coefficients of 800 digits is
  recognised in milliseconds (minutes before). The native heuristic gcd
  evaluates and interpolates by halves (`x**(2**k)`) instead of Horner's
  scheme and digit by digit, which were quadratic in the size of the
  numbers (issue #25, `sqf_part` of polynomials with large coefficients).
- The native `limit` at a finite point shifts the variable into one
  of the sign of the direction when the variable has a sign assumption:
  `u + 1` with `u` positive went to `1` from the right whatever the
  direction, so `limit(sqrt(u - 1)/sqrt(1 - u), u, 1, '-')` was `-I` and a
  real expression in `atanh(u)` and `log(Abs(u - 1))` had the limit
  `log(2)/2 - I*pi` from the left (SymPy 1.14 too, issue #25); now `I`
  and `log(2)/2`.
- The generator check of the native `Poly` counts only the free
  occurrences of a symbol generator: a `CRootOf` whose polynomial is
  written in that symbol is a coefficient, as the same root in another
  variable (SymPy 1.14 raises `PolynomialError` "contains an element of
  the set of generators" for `Poly(y**2 + CRootOf(y**3 - 3*y + 1, 2)*y, y)`,
  issue #25; the domain `EX` of such coefficients is not ported yet).
- `interop.to_sympy` of a core `Float` zero is a SymPy `Float` of the same
  precision (it was the integer `0`: SymPy 1.14's `Float(mpf(0))` is
  `S.Zero`, issue #25).
- `ite` evaluates as SymPy's `ITE` constructor: equal branches give the
  branch, `true`/`false` branches the condition or its negation, and an
  equation between a symbol used as a truth value and something else is
  false (`ite(Eq(y, 2), y, z)` is `z`); the class `ITE` still never
  evaluates. A finite set of points is a subset of a finite set of
  numbers or of an interval never, of another finite set of points of
  rationals only when its points are among them (SymPy's answers).
- The cases of the parameters of the native definite integrals (issue
  #75): a singularity or a kink whose position against symbolic
  endpoints the assumptions do not settle gives a `Piecewise` of the
  finite cases, each checked numerically on samples of its region, with
  the unevaluated integral for the divergent ones; more of the cases are
  reached within their budget. `1/(x**2 - 1)` over `(a, b)` has its three
  finite cases (it had the one below `-1`), `1/((x - a)*(x - b))` over
  `(0, 1)` with `a < b` its three (it was left unevaluated), `1/(x**2 -
  c)` over `(0, 1)` with `c > 0` the case `c > 1`, `Abs(x)` over `(a, b)`
  the cases with both endpoints of one sign, and `log(c - x)` and `log(x -
  c)` over `(a, b)` a value for every `a != c`, `b != c` (they had
  the case `a > c`, `b > c` only). The new
  `antiderivative.continuous_at` proves an antiderivative continuous at a
  symbolic point by its tree, and `one_sided_limit` takes the value there
  instead of the limit (the series at `x = a` took seconds per endpoint);
  the new `antiderivative.cancelled_logarithms` cancels the rational
  arguments of the logarithms of an antiderivative before its
  singularities are sought; a relation `sqrt(u) > e` of a case is written
  `u > e**2`, so that it has samples; a kink at an endpoint takes its
  branch from a weak sign at the midpoint; the cases which agree are
  joined under a disjunction with the disjuncts differing in one
  relation merged (`(a > c) | (a < c)` is `Ne(a, c)`).
- The import cycles hidden behind `TYPE_CHECKING` imports are broken
  (internal change): the `_sympystr` methods take the `NodePrinter`
  protocol of `core.basic` (`StrPrinter` prints `Add`, `Mul` and `Pow`
  itself), the keys of `core.sorting` the `Sortable` protocol (`ordered`
  returns the type of its items), `Expr.as_poly` and
  `AlgebraicNumber.minpoly` the `PolyLike` protocol of `core.expr`; the
  type-only imports which formed no cycle are module-level imports.
  `core.basic` and `core.expr`, whose signatures name their own
  subclasses (`Expr`, `Symbol`, `Dummy`, `Number`, `Boolean`,
  `FunctionClass`, `DiffSpec`), import them at module level at their end,
  once their classes are defined; `sympy_extras.core` imports `core.basic`
  first so that this order holds whichever submodule is imported;
  `matrices.dense` imports `LUDecomposition` the same way. No
  `TYPE_CHECKING` import is left in the package.
- The asymptotic series of `fresnels` and `fresnelc` at `oo` and `-oo`
  are native (`FresnelIntegral._eval_aseries`, ported from SymPy's
  `fresnels._eval_aseries` and `fresnelc._eval_aseries`), and so are
  those of the nodes `DiGamma`, `TriGamma` (through `PolyGamma`) and of
  `LowerGamma(s, z)` as `s` goes to `oo` (SymPy's `digamma`, `trigamma`,
  `lowergamma._eval_aseries`): they went to SymPy through the bridge of
  the core. Every class of SymPy with an `_eval_aseries` of its own now
  has a native one.
- The native code sets its time limits with `native=True`: the series and
  simplifications of `solvers.kovacic`, the antiderivatives of
  `solvers.darboux` and the transfer from the reals of
  `assumptions.resolve` set limits which prepared SymPy's tables, and so
  imported SymPy; `_numeric`'s check of a hidden zero by the foreign
  minimal polynomial sets none when no foreign system is registered. A
  test of `core/tests/test_independence.py` checks every limit of the
  native modules.
- `piecewise_simplify_arguments` no longer sends a condition with an
  `Xor` to SymPy: the new `sympy_extras.logic.anf` ports SymPy's
  algebraic normal form (`to_anf`, `is_anf`, `distribute_xor_over_and`,
  `ANFform`, `anf_coeffs`, `bool_monomial` and the `Xor` constructor,
  `xor_evaluated`), and `logic.boolsimp.simplify_boolean` simplifies an
  `Xor` as SymPy's `Xor._eval_simplify` (its normal form and the patterns
  of `Xor`, no longer the univariate intervals and `simplify_logic`);
  `Piecewise._intervals` writes `Xor`, `Implies`, `Equivalent` and `ITE`
  in conjunctive normal form as SymPy does. A relation whose sides are
  not atoms is a variable of the normal form (SymPy's `simplify` and
  `to_anf` raise `AttributeError` on it).
- **Breaking**: the integrators reach SymPy no more. The method
  `'meijer'` of `sympy_extras.integrals.indefinite` is the native
  `meijerint.meijer_antiderivative`, and the method `'sympy'` (SymPy's
  `integrate`) is removed, with `indefinite.SYMPY_METHODS`; the exact
  methods of the antiderivative route of definite integration take
  `'manual'` and `'meijer'` in its place. The last method of the native definite
  integration, SymPy's `integrate` and `meijerint`, is native: the
  theorems of `meijerint_definite` and an antiderivative at the endpoints
  (cut at its discontinuities on real ranges; the delta functions by the
  native `deltaintegrate`), checked numerically as before. Removed:
  `indefinite_sympy.meijerint_of_core`, `indefinite_sympy.integrate_of_core`,
  `definite_sympy.integrate_of_core`.
- `sympy_extras.assumptions.boolsimp` is merged into `sympy_extras.logic.boolsimp` (one port of SymPy's `simplify` of Booleans, used by `refine` and, with SymPy's univariate intervals, `piecewise`; `Xor` no longer raises).
- The core's `ask` no longer asks SymPy what its facts do not decide:
  the last steps of SymPy's `ask` are ported in the new
  `assumptions.handlers` (the handlers of the predicates by class of the
  argument, `sympy/assumptions/handlers/sets.py`, `order.py`,
  `ntheory.py`, then the SAT search of `assumptions.satask`), so the
  bridge's `ask` is used only for questions about wrapped SymPy objects.
  The numbers are decided by reliable values (an imaginary part below the
  precision, as in `exp_polar(I*pi)`, decides nothing) and the integers
  among them are proved by their minimal polynomial. SymPy's rule
  `Real**Real -> Real` for a base which may be zero is not ported: SymPy
  answers `ask(Q.real(sqrt(x)), Q.real(x))` and
  `ask(Q.real(sqrt(-1 - x**2)), Q.real(x))` with `True` (here `None` and
  `False`). SymPy's relational step (`lra_satask`) is not ported, but
  for its frequent case: a sign of `e` decided by an assumed sign of `f`
  with `e/f` a rational number (`Q.positive(1 - a)` from
  `Q.negative(a - 1)`); the algebraic numbers are proved zero by their
  minimal polynomial.
- `is_meromorphic` of the incomplete gamma, Bessel, Hankel and spherical
  Bessel functions, the rewrites of `ff`, `rf` and `binomial` in terms of
  each other and of `dirichlet_eta` in terms of `zeta` are native ports
  of SymPy's methods (they went to SymPy through the bridge); an applied
  undefined function is not sent to the bridge to be rewritten (SymPy has
  no rule for it).
- `Basic.simplify` of a relation or a Boolean formula is native
  (`logic.boolsimp.simplify_boolean`, the port of SymPy's simplify of
  Booleans) instead of SymPy's `simplify` through the bridge; a formula
  with an `Xor` or with wrapped SymPy objects still goes to SymPy.
- `Expr.equals` takes the steps of SymPy's `equals` natively before the
  bridge: the difference simplified by the native `simplify` (zero:
  `True`; no sum left: `False`), its factors decided one by one, a number
  decided by its minimal polynomial; a difference with polar numbers
  (`exp_polar(0) - 1`, which SymPy does not take for zero) or wrapped
  SymPy objects, and the undecided ones, still go to SymPy.
- The point of an `Order` moved by a substitution (`O(x).subs(x,
  exp(-y))` and the asymptotic series) is solved by the native
  `solveset` (the first solution: a single element, a complement of
  finite sets, an image of the integers at `n = 0`); SymPy's `solveset`
  is asked only when the native one gives another set. The native solver
  also solves `exp(1/d) = k`, where SymPy's gives a `ConditionSet`.
- The rewrites in terms of `sin` (of `cos`, `tan`, `cot`, `sec`, `csc`,
  `sinh`, `csch`, `exp` and `E**x`) and of `sign` in terms of `Abs` are
  native ports of SymPy's `_eval_rewrite_as_sin` and
  `_eval_rewrite_as_Abs`; the series of a function without an
  `_eval_aseries` of its own in SymPy (`airyai`, ...) at an argument
  going to an infinity raises SymPy's `PoleError` natively (they went to
  SymPy through the bridge).
- `core.bridge.Bridge.is_hypergeometric` (and its SymPy implementation)
  is removed: `Expr.is_hypergeometric` is native and nothing asked it.
- The rewrites of `hyper`, `meijerg`, the pairs of `Piecewise`,
  `IndexedRoot`, `CRootOf`, `RootSum`, `Max`, `Min`, the integrals and
  the sets are decided by the table of SymPy's rules (none for a function
  target but `Max`/`Min` in terms of `Abs`, `Heaviside`, `Piecewise`):
  they are rebuilt natively instead of asking SymPy, which answered
  `None`.
- The numerical value of a `Sum` is native (`concrete._evalf`, a port of
  SymPy's `evalf_sum`, `hypsum` and `check_convergence`): the infinite
  hypergeometric sums by direct summation or Richardson extrapolation,
  SymPy's `ValueError` for the divergent ones (`Sum(1, (i, 1, oo))`), the
  finite sums of a few terms term by term; SymPy's Euler–Maclaurin
  summation is not ported (those sums still go to SymPy). Against SymPy:
  a ratio of the terms with irrational coefficients is summed numerically
  (SymPy truncates the coefficients to integers: its value of
  `Sum(pi**i/factorial(i), (i, 0, oo))` is `exp(3)`).
- The Gruntz algorithm's tractable rewrites of the special functions are
  native: SymPy's helpers `_erfs`, `_eis`, `_besseli`, `_besselk` are the
  nodes `Erfs`, `Eis` (`functions.special.error_functions`), `BesselIs`,
  `BesselKs` (`functions.special.bessel`) with their asymptotic series,
  derivatives and rewrites back (`intractable`), and the rules of `erf`,
  `erfc`, `erfi`, `Ei`, `li`, `Li`, `uppergamma`, `besseli`, `besselk`
  and `fibonacci` are ported (they went to SymPy, whose helpers came back
  wrapped). The asymptotic series (`_eval_aseries`) of `erf`, `erfc`,
  `erfi`, `Ei`, `expint`, `Si`, `Ci`, `besseli` and `besselk` are ported
  too, and `Li` rewrites in terms of `li` natively. Against SymPy: the
  series of `Ei` of a polar argument going to an infinity raises
  `PoleError` (SymPy's forgets the branch term `I*pi`: its series of
  `expint(2, 1/w)` is `-I*pi/w + O(w**3)` and its
  `limit(x*exp(x)*expint(2, x), x, oo)` is `-oo*I`; the limit is 1).
- Polar numbers are decided natively: `equals` of a difference with
  `exp_polar` or `polar_lift` takes SymPy's steps (no sum: `False`; the
  factors one by one; the values with the symbols `0` and `1` compared,
  as SymPy's `is_constant`; a derivative which is never zero) instead of
  SymPy's `equals`, and answers `None` like SymPy for `exp_polar(0) - 1`;
  `exp_polar(z)` of a number with `-pi < im(z) <= pi` has the sign of
  `exp(z)` (`exp_polar(I*pi)` is negative, `sign` of it `-1`, as in
  SymPy) and its value is that of `exp(z)` evaluated exactly;
  `periodic_argument` and `principal_branch` have numerical values (ports
  of their `_eval_evalf`).

- `piecewise_simplify_arguments` simplifies its conditions natively by
  the new `logic.boolsimp.simplify_boolean`, a typed port of SymPy's
  `simplify` of Boolean formulas (`BooleanFunction._eval_simplify`,
  `And._eval_simplify`, `Or._eval_simplify`, `simplify_univariate`, the
  two- and three-term patterns of the relations, `simplify_logic` with
  its relations simplified first), instead of SymPy's `simplify`; only a
  condition with an `Xor` still goes to SymPy (`Xor._eval_simplify`, by
  the algebraic normal form, is not ported). The endpoints of the
  intervals of `simplify_univariate` are decided on the formula, where
  SymPy decides them on the relation of the previous interval:
  SymPy's `simplify(~((x > 0) & (x < 1)))` is `(x >= 1) | (x < 0)`, false
  at `x = 0`.
- The series of `Hyper` and `MeijerG` at an argument going to an infinity
  follow SymPy's generic branch of `Function._eval_nseries` natively
  (ported): `PoleError` when the leading term goes to an infinity (these
  classes have no `_eval_aseries`, as in SymPy), the expansion around the
  logarithmic term otherwise; they went through SymPy's `_eval_nseries`.
- `simplify.ratsimp` loads no SymPy at run time: the division of the
  numerator by the denominator runs over the typed domains `QQ`, `QQ_I`
  (Gaussian coefficients) and `EX` (floats and the other numbers),
  instead of sending those to SymPy's `ratsimp`.
- `ExprWithLimits.doit` (the base class of `Sum` and `Product`, which
  have their own) evaluates its function and bounds natively, as SymPy's
  `Basic.doit`, instead of going through SymPy.
- `concrete.products` loads no SymPy at run time: the product of a
  polynomial whose coefficients our `Poly` does not take (`I`, `sqrt(2)`,
  `pi`, floats) is taken by the closed forms of its roots (the native
  `ex_roots`) instead of sending the whole product to SymPy's
  `Product.doit`; it stays unevaluated when they are not found (a cubic
  or quartic over `EX`, where SymPy has formulas, and degree five or more,
  where SymPy's recursion on the cofactor does not end).
- `concrete.eulersums.polygamma_integral_representation` returns the
  core's unevaluated `Integral` (`integrals.integral`) instead of SymPy's
  `Integral` wrapped, and loads no SymPy; it prints in SymPy's order
  (`-EulerGamma*zeta(s) + Integral(...)`).
- `concrete.delta` loads no SymPy at run time: the equation of a delta
  the linear and finite solvers do not list goes to the native
  `solve_equation`, and the systems of several deltas which are not
  linear with a unique solution to the native `solve_system` (for the
  symbols in SymPy's canonical order), instead of SymPy's `solve`;
  `NotImplementedError` when they have no method, as SymPy raises.
- `concrete.summations` loads no SymPy at run time: the residue method
  takes the poles SymPy writes as `CRootOf` by the residue of a pole of
  order `m` at an algebraic point (SymPy's series there gives
  `Sum(1/(i**4 + i + 1), (i, -oo, oo))` as `0`; the sum is about
  `2.4920`) and the coefficients our `Poly` does not take (`I`, `pi`,
  `sqrt(2)`) by the closed forms of the native `ex_roots` (SymPy raised
  `NotImplementedError` for the sorted roots over `EX`); the Hurwitz zeta
  function of `Sum.doit` is the port of SymPy's `Sum.eval_zeta_function`;
  the equations of the denominators are solved by the native
  `solve_equation` (`NotImplementedError` when it has no method), and a
  convergence condition the native solver does not decide is not taken
  for empty (it went to SymPy's `as_set`).
- `assumptions.solve` loads no SymPy at run time: the systems which the
  regular chains do not solve go to the native `solve_system` (the
  substitution method of SymPy's `nonlinsolve`, the unknowns left free
  standing for themselves) instead of SymPy's `nonlinsolve`, and the
  intersections the sets of the core leave unevaluated are evaluated
  natively (a condition set restricted to the other set, the images
  `a*k + b` of the integers in a bounded interval as a finite set, a finite
  set filtered by its decided memberships) instead of by SymPy's
  constructors; the integers in an interval stay an `Intersection` natively
  (SymPy's face still gives its `Range`). `solve_sympy.nonlinsolve_of_core`
  and `solve_sympy.evaluated_set_of_core` are removed. The points of
  `nonlinsolve` repeated in two radical forms (`sqrt(1 - y**2)` and
  `sqrt(-(y - 1)*(y + 1))`) are given once.

- The relations in one unknown which `assumptions.solve`, the
  transcendental solver and `sympy_extras._special_values` solved with
  SymPy's `solveset` at run time (`assumptions.solve_sympy.solveset_of_core`,
  `solvers.transcendental_sympy.solveset_of_core`, both removed) are solved
  by the new native port `sympy_extras.solvers.solveset` (`solveset`,
  `real_polynomial_solutions`): over the reals the polynomials with
  irrational coefficients (all their roots, the real ones told apart by
  reliable values, the signs between them for an inequality), the
  parametric linear and even binomial inequalities, the transcendental
  relations through `solve_transcendental`, the equations in exponentials
  and logarithms by their checked candidates and `g(u(x)) = c` for a sine,
  a cosine or a tangent; over the complex numbers the rational equations,
  `g(u(x)) = c` for an exponential, trigonometric or hyperbolic `g` (images
  of the integers) and the radical equations. What it does not solve is
  the `ConditionSet` of the relation, as SymPy's answer. The roots which
  are numbers are written `a + b*I`, as SymPy's `_solve_as_poly` does (the
  formulas of Ferrari put a square root on its branch cut). The extraneous
  root `-1` which SymPy's `solveset` gave for `log(x) + log(x - 1) = log(2)`
  over the reals is not returned.

- The solvers which called SymPy's `solve` at run time through the
  `solve_of_core` functions of the faces (`charpit`, `second_order`,
  `lie`, `abel`, `ode`, `pde`, `factorization`, and the Lambert W
  candidates of `transcendental`) use the native port of it, the new
  modules `sympy_extras.solvers.solvers` (`solve_equation`: one equation
  in one unknown by its roots, one generator, the radicals of one base,
  the inversion of the outer functions; `solve_system`: polynomial systems
  by a Gröbner basis and substitution; `invert`, `checksol`) and
  `sympy_extras.solvers.bivariate` (`solve_lambert`, SymPy's Lambert W
  forms), so that these steps load no SymPy. The functions
  `charpit_sympy.solve_of_core`, `factorization_sympy.solve_of_core`,
  `pde_sympy.solve_of_core` and `transcendental_sympy.solve_of_core` are
  removed. The Lambert W candidates of `solve_transcendental` include the
  branch `-1` whenever it is real (SymPy's `solve` gave only the principal
  branch of `x = exp(x) - 2`, which the transcendental solver completed
  already).
- **Breaking**: the method `'manual'` of `sympy_extras.integrals.indefinite`
  is the native `manualintegrate` (in the place SymPy's had);
  `indefinite_sympy.manualintegrate_of_core` is removed and
  `indefinite.SYMPY_METHODS` no longer lists `'manual'`. The native
  `antiderivative` integrates the polynomials in elementary functions and
  the parts of its integrations by parts by `elementary_antiderivative`
  instead of SymPy's `integrate`: `antiderivative_sympy.integrate_of_core`
  is removed, and those antiderivatives load no SymPy
  (`t**2*cos(3*t - 1)` in SymPy's form at once, `t*cos(t)*sinh(t)` in a
  real form).

- **Breaking**: the definite integration driver `sympy_extras.integrals.definite`
  (`definite_integral`, `conditional_integral`, `verify_numerically`) is
  native on the typed core: its functions take and return objects of
  `sympy_extras.core`, and importing it, and the integrals the native
  methods settle, load no SymPy (the native Marichev–Adamchik method,
  residues, tables, contours, antiderivatives, telescoping and the other
  methods of the package called directly; the native `solve`, `ask`, SAT
  solver, Gruntz limits, factorisation and simplification; the port of
  `singularities`; the quadratures evaluate the integrands by the
  numerical rules of the nodes instead of `lambdify`). An integral left
  undone is the node `sympy_extras.integrals.integral.Integral`, now with
  bounds (`Integral(f, x, a, b)`, SymPy's `Integral(f, (x, a, b))` through
  interop; the native `has_integral` of `laplace` and `linear_ode` and the
  special values treat it as unevaluated). The old API on SymPy objects
  is `sympy_extras.integrals.definite_sympy`, which keeps SymPy's
  `integrate` and `meijerint` as the last methods (`integrate_of_core`);
  the verified antiderivatives come from the native `indefinite`. The private helpers
  (`_Integrator`, `_quadrature`, `_positions`, ...) take native objects;
  the native `DefiniteIntegrator` and `definite_integrator` of
  `definite` replace those of `parametric_sympy`. The native modules call
  the native driver directly, and the routes back into it are removed:
  `laplace_sympy.definite_integral_of_core` and
  `conditional_integral_of_core` (with their re-exports in
  `summability_sympy`, `transformations_sympy` and `algebraic_sympy`),
  `telescoping_sympy.definite_integral_of_core` and
  `verify_numerically_of_core`, `residues_sympy.verify_numerically_of_core`,
  `algebraic_sympy.verify_numerically_of_core` and
  `regions_sympy.definite_integral_of_core`.
- The native ODE solvers no longer call SymPy's `dsolve`, its rational
  Riccati solver or its `linodesolve` at run time. The new
  `sympy_extras.solvers.dsolve` (`dsolve`, `explicit_solution`,
  `solution_parts`, `linear_coefficients`, `linear_basis`) ports SymPy's
  classical hints to the core: linear equations with constant
  coefficients (conjugate roots as `sin`/`cos`), Euler's equations, the
  first order linear equation, the reduction to the lowest derivative and
  rational coefficients through `linear_ode`, the particular solutions
  by variation of parameters; separable, Bernoulli, exact and
  homogeneous-coefficient first order equations and factorable ones. It
  replaces SymPy's `dsolve` in `solvers.ode` (`solve_ode`, `dsolve_lie`),
  `solvers.pde`, `solvers.second_order`, `solvers.first_order`
  (`lagrange_ode`), `solvers.abel` (`air_solution`), `solvers.linear_ode`
  (the last resort of `dsolve_linear`) and `integrals.telescoping`. The
  fallback of Kovacic's case 1 is the new `kovacic.rational_riccati`
  (the hyperexponential solutions of `z'' = r z`), and the last resort
  for a fundamental matrix of `linear_systems.dsolve_system` is
  `exp(M g(x))` for `A = g'(x) M` by the native matrix exponential. The
  routes `pde_sympy.dsolve_of_core`, `first_order_sympy.dsolve_of_core`,
  `linear_ode_sympy.dsolve_of_core`, `telescoping_sympy.dsolve_of_core`,
  `kovacic_sympy.riccati_of_core` and
  `linear_systems_sympy.linodesolve_of_core` are removed. The solutions
  are SymPy's or equivalent ones (checked by substitution); a first
  order linear solution keeps SymPy's form `(C1 + x)*exp(x)` when shorter.
  `solvers.ode.check_ode_solution` takes SymPy's `solve_for_func`
  argument (an implicit relation checked through its derivatives without
  being solved).
- Three more of the small run-time routes into SymPy are gone. The
  annihilators of `integrals.dfinite` (`annihilators`, and the equations
  of the factors of `closure` outside its table) no longer come from
  SymPy's `expr_to_holonomic` (`dfinite_sympy.holonomic_of_core` is
  removed): the annihilator of an integrand is the first linear
  dependency among its derivatives in the closure of its factors (sums,
  products, rational arguments and algebraic powers of rational
  functions), so of least order there; the Bessel, Hankel and Airy
  equations are in the table (SymPy gives a third order equation for
  `besseli` and `bessely` and none for the Airy functions), and a factor
  whose derivative is in the closure (`Ei`, `Si`, `Ci`, `atan`, `asin`)
  gets the equation of its derivative composed with `d/du`. The
  coefficients of an annihilator may differ from SymPy's by a factor (a
  scaled argument such as `J_0(t x)` is no longer substituted).
  The antiderivatives of `integrals.parametric` and `solvers.charpit` come
  from the native `indefinite.closed_antiderivative`
  (`parametric_sympy.antiderivative_of_core` and
  `charpit_sympy.antiderivative_of_core` are removed); the integral of
  `atan(p*x)/(x*(1 + x**2))` over `(0, oo)` is now
  `pi*log(p + 1)/2`. The native `assumptions.refine.simplify` of compound
  Boolean formulas no longer calls SymPy's `simplify`
  (`refine_sympy.simplify_boolean_of_core` is removed): the new
  `sympy_extras.assumptions.boolsimp` (`simplify_boolean`,
  `simplify_univariate`) ports the `_eval_simplify` of SymPy's
  `BooleanFunction`, `And` and `Or`, with the intervals of a univariate
  formula computed natively (maximal intervals, and exactly where SymPy
  drops the endpoint of `~((x > -1) & (x < 1))` or gives up on
  `(x**2 > 4) & (x > 0)`).
- The native indefinite integrator no longer tries SymPy's heuristic
  Risch integrator after its own (the method `'sympy heurisch'` and
  `indefinite_sympy.heurisch_of_core` are removed): on the integrals of
  the test suites which reached it, it answered only Piecewise integrands
  with conditions in the variable, taking the Piecewise for a constant
  (`y*Piecewise((1, y > 1), (0, True))`, which jumps at `y = 1`, is now
  `Piecewise((0, y <= 1), (y - 1, True))` by the Meijer route), and on the
  integrands of SymPy's own heurisch tests the native port missed only
  `1/(x + sin(y))`, which it now does (the transcendental constants of
  the parameters, `sin(y)`, `exp(y)`, are independent generators of the
  content of a polynomial, as in SymPy's domains).
- **Breaking**: the verified indefinite integration
  `sympy_extras.integrals.indefinite` (`indefinite_integral`,
  `verified_antiderivative`, `is_antiderivative`, `real_form`,
  `conjugate_logarithms`) is native on the typed core: its functions take
  and return objects of `sympy_extras.core`, and importing it and running
  its native methods loads no SymPy (the native rational integrator, the
  radical, exponential and trigonometric tables, the Risch package,
  Trager's algorithm on the native curves, the binomial differentials, the
  rewritings and substitutions, the heuristic Risch integrator; the checks
  by the native `cancel`, `simplify`, structure theorem and reliable
  values; the cases of the special values by the native
  `sympy_extras._special_values`). An integral which no method does is the
  new unevaluated node `sympy_extras.integrals.integral.Integral`
  (converted to SymPy's `Integral`). SymPy's routes have no native
  counterpart and are the last methods, reached through the new face
  `sympy_extras.integrals.indefinite_sympy` (`heurisch_of_core`,
  `manualintegrate_of_core`, `meijerint_of_core`, `integrate_of_core`), so
  that SymPy loads only when every native method has failed; SymPy's
  heuristic Risch integrator, which ran right after the native one, is
  now the method `'sympy heurisch'` among them. The old API on SymPy
  objects is `sympy_extras.integrals.indefinite_sympy`, which `definite`
  uses. The native `antiderivative` calls the native `indefinite`
  directly: `antiderivative_sympy.verified_antiderivative_of_core` is
  removed. The quadratures of the native ODE solvers (`kovacic`,
  `linear_ode`, `factorization`, `linear_systems`, `special`, `darboux`,
  `abel`, `ode`, `second_order`, `first_order`, `dae`) go through the
  native `indefinite` too (the new `closed_antiderivative`; SymPy's
  `integrate(conds='none')` becomes the generic antiderivative,
  `conds='piecewise'` the one with the cases of the special values), and
  an integral left undone is the native `Integral`:
  `kovacic_sympy.integrate_of_core` and `integral_of_core`,
  `first_order_sympy.integrate_of_core` and `dae_sympy.integral_of_core`
  are removed.
- The exact solutions of a rational univariate representation
  (`polys.rur.RationalUnivariateRepresentation.solutions`, `rur.exact_solutions`),
  of a regular chain (`polys.regularchains.RegularChain.solutions`, the new
  native `regularchains.solutions.exact_solutions`, a port of the face's
  module which matches the roots by their exact values and SymPy's
  `nroots` order) and the numerical poles without short radicals of the
  residue integrator (`integrals.residues.poles`) no longer load SymPy at
  run time: the roots are the native `CRootOf` of `polys.complexrootof` in
  SymPy's order (the real roots of the solutions as `IndexedRoot`). The
  routes `rur_sympy.solutions_of_core`,
  `regularchains_sympy.exact_solutions_of_core` and
  `residues_sympy.complex_roots_of_core` are removed. `IndexedRoot` prints
  its polynomial in the order of the plain variable
  (`IndexedRoot(x**3 - 2*x**2 + x - 1, x, 0)`, which printed
  `-1 + x**3 - 2*x**2 + x`).
- **Breaking**: Trager's algorithm `sympy_extras.integrals.trager`
  (`trager_antiderivative`, `trager_reduce`, `hermite_reduce_algebraic`,
  `is_nonelementary_algebraic`) is native on the typed core: its functions
  take and return objects of `sympy_extras.core`, and importing and running
  it loads no SymPy (the dense polynomials of `polys.polyclasses` over
  `QQ`, number fields of a primitive element of the constants, the fields
  of rational functions of the parameters and `EX`; the native rational
  integrator, Risch differential equation, general curve and Chebyshev
  criterion). The old API on SymPy objects is
  `sympy_extras.integrals.trager_sympy`, which `indefinite` uses; it
  reaches the general curve through `curves_sympy`, so that the residues
  of fields without radicals are still written with SymPy's `CRootOf`
  (the native module leaves those integrals undone). The private helpers
  (`_rational_parameters`, `_root_components`, `_hermite_index_n`, ...)
  take native objects.
- **Breaking**: `solvers.inequalities.solve_inequality` no longer loads
  SymPy at run time: a relational which is not rational in the variable
  is solved by the native `solve_transcendental` (absolute values by
  cases, then the kernels) in place of SymPy's
  `solve_univariate_inequality`, and raises `NotImplementedError` (as
  SymPy did) when the solutions are not a union of intervals and points.
  The module `solvers.inequalities_sympy` (only the route
  `solve_inequality_of_core`) is removed. `solve_transcendental` solves
  the formulas which the absolute values leave rational in the unknown
  (`1/Abs(c) > 1`), which gave `None`.
- The cases of the isolated values of the parameters of the native sums
  (`concrete.karr`, `creative`, `zeilberger`, `qhyper`, `rational`) no
  longer load SymPy at run time (internal change, same API): the
  summation rules of `karr_sympy.with_sum_special_values` (no case where
  the summand is undefined or has a pole in the range, the powers of `0`
  summed by their values, the numerical check against the sum term by
  term) are written on the core over the native
  `_special_values.with_special_values`; the route
  `karr_sympy.sum_special_values_of_core` is gone.
- The last resort of the convergence tests for terms without parameters
  (`concrete.convergence`) no longer loads SymPy at run time (internal
  change, same API): the integral of the integral test comes from a
  native antiderivative (the transcendental Risch algorithm, then the
  heuristic one, checked by differentiation) and the native limits, and
  SymPy's `Sum.is_convergent` is ported (its `False` still counts as "not
  shown"); the routes `convergence_sympy.improper_integral_of_core` and
  `is_convergent_of_core` are gone. The native `ask` no longer prepares
  SymPy's tables for the CAD of its MetiTarski bounds (a time limit
  without `native=True` loaded SymPy).
- The power series of Ramanujan's master theorem and the method of
  brackets (`integrals.brackets`, and `integrals.series` through
  `taylor_coefficient`) no longer load SymPy at run time (internal change,
  same API): the new `brackets.formal_series_terms` finds the coefficients
  of a single residue class as a hypergeometric term, its ratio guessed
  from the native series (`concrete.guess.guess_recurrence`) and proved by
  the differential equation it implies, checked on the function (in place
  of SymPy's `fps`; the Bessel function `besselj(0, x)`, which `fps` did
  not expand, now has its series), and the strip of convergence comes
  from the order at 0 and the behaviour at infinity (powers with
  logarithms, decays faster than every power, and oscillations
  `x**q sin(a x**p)` by Dirichlet's test) in place of the strip of SymPy's
  `mellin_transform`. The routes `brackets_sympy.fps_of_core` and
  `mellin_strip_of_core` are gone.
- The periods of the periodic formulas of `assumptions.solve` and of the
  periodic rule of `integrals.laplace` no longer load SymPy at run time
  (internal change, same API): SymPy's `periodicity` and `lcim` are
  ported to the core as the new `sympy_extras.calculus.util` (the periods
  of the trigonometric functions of linear arguments and the
  decomposition of compositions written down there), and the routes
  `solve_sympy.periodicity_of_core` and `laplace_sympy.periodicity_of_core`
  are gone.
- The limits of sequences (`assumptions.limits.limit_seq`, and the
  convergence tests through it) no longer load SymPy at run time
  (internal change, same API): SymPy's `limit_seq` is ported to the core
  as the new `sympy_extras.series.limitseq` (`limit_seq`,
  `difference_delta`, `dominant`), and the route
  `limits_sympy.limit_seq_of_core` is gone. The core gains the rules it
  needed from SymPy: the power of a negative number to an even or odd
  symbol takes the sign out (`(-2)**n` is `-2**n` for an odd `n`), the
  tractable forms of the limit algorithm for `gamma`, `binomial`, the
  rising and falling factorials and `harmonic` (and the intractable one of
  `loggamma`), and the asymptotic series of `polygamma`. Without SymPy the
  core's `limit(exp(x)/gamma(x), x, oo)` gave `oo` (the tractable form of
  `gamma` was SymPy's rule only, silently skipped); it is `0`.
- The signs of the functions which are not rational
  (`assumptions.analysis.sign_on`, and through it `ask`, `refine`, `solve`,
  `solvers.isolation`, the convergence tests) no longer load SymPy at run
  time (internal change, same API): the continuity on a set is checked
  natively on the subexpressions (the functions of SymPy's
  `continuous_domain`: powers, `exp`, `log`, `Abs`, the trigonometric and
  hyperbolic functions and their inverses, each continuous where the
  signs of its argument allow), the zeros are those of the native
  `solve_transcendental` factor by factor of the common factors, the
  periodic families listed on bounded sets, and the intersections of the
  CAD's solution sets with other intervals are made by certified
  comparisons of their ends. The routes `analysis_sympy.continuous_on_of_core`,
  `finite_zeros_of_core`, `has_discrete_zeros_of_core`,
  `intersection_of_core` and `isolation_sympy.continuous_on_of_core` are
  gone. `solve_transcendental` takes `lambert=False` to skip the Lambert W
  candidates of SymPy's `solve`, reduces `x` outside the roots of a
  linear argument (`x = sqrt(x + 2)`), and no longer rewrites a power of a
  negative base as an exponential: `(-1)**x = 1` gave `{0}` and
  `(-2)**x = 4` no solution; both give `None` now.
- **Breaking**: `polys.roots_sympy.roots_of_core` is removed: the new
  `polys.polyroots.ex_roots` gives the roots of a polynomial with
  coefficients of any kind by SymPy's formulas over `EX` (a root `-1` or
  `1` divided out, then the linear and quadratic formulas with `simplify`;
  nothing from a degree five or more, as SymPy without quintics), which
  the native `roots` now uses for the components of a decomposition and
  `_special_values` for the real roots of `a**2 - pi`; a cubic or a quartic
  over `EX` is not ported (`radical_form` then gives no radical form,
  `_special_values` no candidate).
- **Breaking**: `assumptions.refine_sympy.factor_list_of_core` is removed (the
  native factorisation raises `CoercionFailed`, never `NotImplementedError`,
  for coefficients which are not rational, so the route was not reached);
  the native `simplify` of a relation which is not polynomial in real
  variables is the new `assumptions.refine.simplify_relational`, a port of
  SymPy's `Relational._eval_simplify` (the sides simplified, solved for a
  single symbol when linear, the coefficients made coprime), the
  difference of two numbers decided by a reliable value rather than to
  two digits. `simplify_boolean_of_core` stays for compound formulas
  (SymPy's `simplify_univariate` and the patterns of `And` and `Or`).
- **Breaking**: `sympy_extras.polys.polytools_sympy` (`invert_of_core`,
  `cancel_of_core`, `factor_of_core`) is removed: the native `cancel`
  cancels over `CC` (the gcd over `QQ_I`, the cofactors rounded back, as
  SymPy's `PolyElement.cancel` of an inexact domain), over `EX` (numbers
  such as `zoo` or `oo` among the coefficients; a zero `EX` cannot detect
  leaves the fraction as it is where SymPy raises `PolynomialDivisionFailed`)
  and with generators over a composite domain (the other factors as
  elements of `EX`, the same rational function as SymPy's in another form,
  and a generator which is not a factor of the expression, `x**2` in `x**3`,
  through the same path); `factor` with generators over `ZZ_I`, `QQ_I` and
  `RR` factors in every symbol, factors `zoo`, `oo` and `nan` among the
  coefficients as generators (SymPy's `ZZ[zoo]`), and leaves a polynomial
  over `CC` or `EX` otherwise as it is (SymPy's `DomainError`); `invert` of two numbers follows
  SymPy's `Domain.invert` over `ZZ_I`, `QQ_I` and `RR` (the `TypeError` of
  SymPy over `CC`). The dense pseudo-division raises
  `PolynomialDivisionFailed` when the degree does not drop, as SymPy's.
- **Breaking**: `solvers.isolation_sympy.real_roots_of_core` is removed:
  the real roots of a polynomial with rational coefficients which are not
  in radicals are the native canonical `IndexedRoot` of their minimal
  polynomial (SymPy's `CRootOf` through `interop`), ordered exactly as
  real algebraic numbers, so that `isolate_real_roots` no longer loads
  SymPy for them.
- **Breaking**: `simplify_logic_of_core` is removed from
  `polys.virtual_substitution_sympy` and `solvers.integers_sympy`: the
  results of virtual substitution and of Cooper's algorithm, and the joined
  conditions of the cases of the ODE solvers (`solvers._special_values`),
  are simplified by the new native `sympy_extras.logic.boolalg`
  (`simplify_logic`, `SOPform`, `POSform`, ported from SymPy's
  Quine–McCluskey minimisation), without loading SymPy. The relations are
  numbered in `ordered` order instead of SymPy's hash order, so that an
  equally small form may be chosen where SymPy's depended on the hashes.
- **Breaking**: the transcendental Risch package `sympy_extras.integrals.risch`
  (`risch.py`, `rde.py`, `prde.py`, `cde.py`, `polymatrix.py`) is native on
  the typed core: its functions take and return objects of
  `sympy_extras.core` and the new `sympy_extras.integrals.risch.tower`
  (`TowerPoly`, a polynomial of the tower in one generator, over
  `RationalFunction`, an element of `C(x, t1, ..., tn)` with exact
  arithmetic over `QQ`, `QQ(I)` and the square roots of integers, in place
  of SymPy's `Poly` over `ZZ(x, t0)`, `QQ_I(x)` and `EX`); `PolyMatrix`
  becomes `FieldMatrix`; `DifferentialExtension(extension={'D': ...})`
  becomes `DifferentialExtension.manual(D, exts=..., extargs=..., Tfuncs=...)`;
  `derivation(p, DE, basic=True)` becomes `derivation_element(a, DE)`;
  `risch_integrate(..., separate_integral=True)` becomes
  `risch_integrate_separate`; `as_poly_1t` returns a `LaurentPolynomial`;
  the degree bounds are integers (`rde.OO` for `+oo`); `NonElementaryIntegral`
  is a node of the core (SymPy's, a subclass of `Integral`, is in
  `risch_sympy`, and `interop` converts both ways). Importing and running it
  loads no SymPy. The SymPy face `risch/risch_sympy.py` keeps
  `risch_antiderivative`, `is_nonelementary` and adds `risch_integrate`
  (SymPy's signature) and `rational_risch_de` (used by `trager`).
  Constants other than `I` and square roots of integers (cube roots, nested
  radicals, `CRootOf`) make the algorithm give up (`NotImplementedError`).
- `rde.weak_normalizer` raises each gcd to the power of its residue
  (Bronstein's WeakNormalizer): SymPy's took it once per root of the
  resultant, which leaves `3/(t - 1)` over `t = exp(x)` with the residue 2.

### Added

- `sympy_extras.polys.complexrootof`: a native node for the complex roots
  of polynomials with rational coefficients, `ComplexRootOf` (alias
  `CRootOf`; SymPy's `CRootOf`, ported), which never evaluates, and the
  evaluating `rootof`, `all_roots`, `real_roots`, `polynomial_roots`,
  `root_count`, `algebraic_number`. The roots are in SymPy's order (the
  real ones increasing, then the others factor by factor, each root after
  its conjugate, the pairs by SymPy's Collins–Krandick rectangles, which
  `complex_rectangles` reproduces from exact isolating regions); the
  numerical values are refined exactly to any precision (a real part on
  the imaginary axis is exactly zero). `sympy_extras.interop` converts
  SymPy's `CRootOf` to the node and back (a `CRootOf` coming from SymPy
  was a wrapped foreign node), `polys.roots.polynomial_root` and
  `radical_form` recognise it, and the native `minimal_polynomial` knows
  it and the `IndexedRoot` of the CAD.
- `sympy_extras.polys.berlekampmassey`: `berlekamp_massey` (the shortest
  linear recurrence of a sequence over any field of the typed layer),
  `extend_sequence`, `satisfies_recurrence`.
- `sympy_extras.polys.domains.galoisfield.GaloisField`: the finite fields
  `GF(p**n)` as a typed coefficient domain (Frobenius map, `p`-th roots,
  trace, enumeration), and `sympy_extras.polys.galoisfactor`:
  `gfq_factor`, `gfq_sqf_list`, `gfq_ddf`, `gfq_edf`,
  `gfq_irreducible_p`, factorisation of univariate polynomials over
  them (Cantor–Zassenhaus). No SymPy counterpart.
- `sympy_extras.polys.numberfields.basis`: `integral_basis` and
  `field_discriminant` of a number field by the Round 2 algorithm
  (p-radicals and their multiplier rings, Hermite normal forms), and
  `polynomial_discriminant`. Typed, no SymPy.
- `sympy_extras.polys.zerodim.solve_zero_dimensional`: all the complex
  solutions of a polynomial system over `QQ` with finitely many, with
  exact coordinates (`Algebraic`): radical by Seidenberg's lemma, FGLM,
  the shape lemma with a change of the last coordinate when needed;
  `univariate_in_ideal`; `Algebraic.polynomial_value` (a rational
  polynomial at an algebraic number by one resultant). Typed, no SymPy.
- `sympy_extras.polys.numberfields.qqbar.primitive_element(a, b)`: a
  primitive element `theta = a + c b` of the field of two algebraic
  numbers, with `a` and `b` as polynomials in `theta` (a gcd over
  `QQ(theta)`).
- `sympy_extras.polys.fglm`: `fglm` (change of monomial order for
  zero-dimensional ideals on the typed rings, by linear algebra on normal
  forms), `groebner_by_fglm` (F4 for `grevlex`, then the conversion) and
  `is_zero_dimensional`. Typed, no SymPy; `Ideal` still calls SymPy's
  `matrix_fglm` on its own rings.
- `sympy_extras.solvers.simplex`: `linear_program` (exact two-phase
  simplex over the rationals with Bland's rule; every result carries its
  certificate: optimal dual multipliers, a Farkas combination, or a ray)
  and `linear_feasible` (systems with strict inequalities);
  `integer_program`, branch and bound on the exact relaxations inside a
  box proved to contain an optimum (proximity theorem of Cook, Gerards,
  Schrijver and Tardos), so that it terminates on unbounded polyhedra
  too; `eliminate_variables`, Fourier–Motzkin elimination with strict
  inequalities and the redundant rows removed by linear programs
  (`LinearSystem`). Typed, no SymPy.
- `sympy_extras.polys.numberfields.recognize.recognize_algebraic`: the
  algebraic number (an exact `Algebraic`) behind a decimal approximation,
  real or complex, by LLL reduction on the powers of the approximation
  (Kannan–Lenstra–Lovász); `None` when no short relation exists.
- `sympy_extras.polys.numberfields.qqbar`: `Algebraic`, exact arithmetic
  on algebraic numbers (minimal polynomial and isolating interval or
  rectangle): `+ - * /`, integer powers, conjugates, real and imaginary
  parts, exact equality, order and signs of the real ones, enclosures of
  any precision, principal roots (`nth_root`, `sqrt`);
  `algebraic_roots(f)`, the roots of a polynomial. The
  results are identified among the roots of a resultant by interval
  arithmetic and winding numbers. Typed, no SymPy.
- `sympy_extras.polys.complexroots`: `dup_count_roots_right_of` (the roots
  on one side of a vertical line), `dup_count_roots_in_disc`,
  `dup_hurwitz_stable_p` (Routh–Hurwitz) and `dup_schur_stable_p`
  (Schur–Cohn), exact, by Cauchy indices on a line.
- `sympy_extras.solvers.exponential_diophantine`: `pillai(a, b, c)`, all
  the solutions in non-negative integers of `a**x - b**y = c` (the
  Baker–Wüstholz bound for two logarithms, reduced by the continued
  fraction of `log b/log a`, then an exact search; dependent bases
  apart; with coefficients, `pillai(a, b, c, r, s)` for `r a**x - s b**y
  = c`, three logarithms and the Baker–Davenport reduction), and
  `exponential_polynomial_roots`, all the integer zeros of
  `sum p_i(n) a_i**n`. Typed, no SymPy.
- `sympy_extras.polys.lattice`: `integer_kernel` (an LLL reduced basis of
  the integer solutions of `A x = 0`), `solve_integer_system` (all the
  integer solutions of `A x = b`: a short particular solution by Babai's
  nearest plane algorithm and the kernel; `None` when there is none) and
  `smith_normal_form` (the invariant factors).
- `sympy_extras.concrete.guess`: `guess_recurrence`,
  `guess_differential_equation`, `guess_algebraic_equation` (the equation
  with polynomial coefficients, with the fewest coefficients, which the
  first terms of a sequence or their generating function satisfy, by
  linear algebra with a margin of surplus equations; modular search,
  exact null space) and `guess_closed_form` (the guessed recurrence
  solved by `rsolve_linear` and checked on the terms). Native.
- `sympy_extras.polys.complexroots`: isolation of the complex roots of
  polynomials with rational coefficients in rectangles with rational
  corners (`dup_isolate_complex_roots_sqf`, `dup_isolate_complex_roots`
  with multiplicities, `dup_isolate_all_roots_sqf`), exact counting in a
  rectangle by winding numbers from Sturm sequences
  (`dup_count_complex_roots`; a root on the boundary is detected),
  refinement by Newton's iteration certified by Rouché's theorem
  (`dup_refine_complex_root`). Typed, integers only, no SymPy.
- `sympy_extras.polys.lattice`: `lll`, `lll_reduction` (the LLL algorithm
  in de Weger's all-integer form, with the Gram determinants and
  `short_part`), `hermite_normal_form`, `is_lll_reduced`. Exact on entries
  of any size, dependent generators allowed; `thue_equation.lll` is now
  this function (it recomputed a rational Gram–Schmidt after every step).
- `sympy_extras.polys.factortools.dup_zz_van_hoeij`: van Hoeij's knapsack
  recombination of the modular factors by lattice reduction, used by
  `dup_zz_factor` from ten modular factors on instead of the subset
  search (exponential on polynomials which split modulo every prime: the
  Swinnerton-Dyer polynomial of degree 32 in 0.04 s instead of 2 s, of
  degree 128 in 2 s).
- `sympy_extras.polys.gaussianfactor`: factorisation of multivariate
  polynomials over `ZZ_I` and `QQ_I` by Trager's algorithm over `QQ<I>`,
  ported from SymPy's `dmp_zz_i_factor`, `dmp_qq_i_factor`,
  `dmp_ext_factor`, `dmp_sqf_norm` and `_sort_factors`; `factor` of
  expressions with Gaussian coefficients in several generators (trigsimp,
  `Order`) no longer goes through SymPy, with SymPy's results (checked by
  `srepr` on 100 random cases) and about ten times faster. The univariate
  factors over `ZZ_I` are sorted as SymPy sorts them (imaginary parts
  first).
- `sympy_extras.polys.polytools.gcd_list` and `lcm_list`, native (folding
  `gcd`/`lcm`): the same results as SymPy's, structurally.
- `sympy_extras.solvers.linsolve.solve_linear_unique`: the unique solution
  of a linear system with coefficients in `QQ(other symbols)`, by the
  reduced echelon form over the native fraction field (`None` when not
  unique, not linear, or outside the field); checked against SymPy's
  `linsolve` on random systems. Building blocks for the native `creative`.

- `sympy_extras.polys.rationalsolve.solveset_rational`: SymPy's `solveset`
  over the complex numbers for the equations rational in the unknown
  (same solutions in the same order); `Order`'s change of variables
  uses it and asks the SymPy bridge only for the other equations.
- `Expr.is_hypergeometric` is native (SymPy's test: the consecutive ratio
  is a rational function), no longer through the SymPy bridge;
  `sympy_extras.concrete.gosper.consecutive_ratio`, the steps of
  `hypersimp` before its final simplification.
- `sympy_extras.polys.numberfields.minimal_polynomial` (and `minpoly`,
  `minimal_polynomial_coeffs`): minimal polynomials of algebraic numbers
  over `QQ` by resultants on the typed polynomial layer, ported from
  SymPy's `minpoly` (numbers only); `AlgebraicNumber.minpoly` no longer
  goes through the SymPy bridge.
- `sympy_extras.polys.polytools.Poly` with `degree`, `LC`, `gcd`, `lcm`,
  `resultant`, `discriminant`, `factor_list`, `sqf_list`, and
  `sympy_extras.polys.polyerrors`, ported from SymPy onto the typed
  polynomial layer (domains `ZZ`, `QQ`, `ZZ[a, ...]`, `QQ[a, ...]`);
  `SparsePolynomialRing`, `RationalPolynomialRing`,
  `IteratedPolynomialRing` domains and `dup_prs_resultant`.
- `cancel` and `cancel_fraction` on the typed polynomial layer (ported
  from SymPy, with its `signsimp` and `factor_terms(radical=True)`
  preprocessing).
- `sympy_extras.simplify.signsimp` (`signsimp`, `sub_pre`, `sub_post`) and
  `sympy_extras.polys.heuristicgcd` (`heugcd`), ported from SymPy;
  `IntegerPolynomialRing`.
- `sympy_extras.polys.rationaltools.together`, ported from SymPy.
- Multivariate factorisation over `ZZ` (`sympy_extras.polys.multifactor`,
  Wang's algorithm), `Poly.factor_list` over `ZZ`, `QQ`, `ZZ[a]`, `QQ[a]`
  in any number of generators, and the expression-level `factor`,
  `factor_list` and `factor_list_fraction`, ported from SymPy.
- `Poly.sqf_list` in several generators and over `ZZ[a]`/`QQ[a]`
  (`sympy_extras.polys.multisqf`), `sqf`, `sqf_list` and
  `sqf_list_fraction` on expressions, ported from SymPy.
- `sympy_extras.polys.polyroots.roots` (linear, quadratic, binomial,
  cyclotomic, cubic, quartic, decomposed and factorable polynomials),
  ported from SymPy; `expand` repeats its multinomial
  and mul passes until nothing changes, as SymPy's does.
- `sympy_extras.polys.partfrac.apart`, `Poly.cancel` and division over
  `ZZ[a]`/`QQ[a]` by a divisor with a numeric leading coefficient, ported
  from SymPy.

- `sympy_extras.simplify.radsimp`: `fraction`, `numer`, `denom`,
  `collect`, `collect_dict` (SymPy's `evaluate=False`) and `rcollect`,
  ported from SymPy.

- `sympy_extras.simplify.powsimp.powsimp` and `powdenest`,
  `sympy_extras.simplify.simplify.logcombine` and `posify`, ported from
  SymPy; `expand_log` (with `factor`) is native, no longer through SymPy.
- `sympy_extras.simplify.sqrtdenest.sqrtdenest`, `radsimp`,
  `rad_rationalize`, `split_surds` and `signsimp(evaluate=False)`, ported
  from SymPy; `gcd` and `lcm` of two numbers.
- `sympy_extras.simplify.simplify.nsimplify` (pslq, `mpmath.identify`
  read by a typed parser, constants, `rational`, `tolerance`), ported from
  SymPy; `radsimp` no longer goes through SymPy.
- Native `rewrite(gamma)` rules of `factorial`, `subfactorial`,
  `factorial2`, `rf`, `ff`, `binomial`, `catalan` and `beta`, with the
  `piecewise` hint (`rewrite(Gamma, piecewise=False)`); `combsimp` uses it
  in place of its own rewrite and SymPy's.
- `rewrite` is native when its targets are typed function classes
  (`sympy_extras.core.rewriting`): the rules of the trigonometric,
  hyperbolic and exponential functions and of powers in terms of `exp` and
  `cos` are a typed table; a node without a ported rule is rewritten by
  SymPy, that node only.
- `inversecombine` and `kroneckersimp` in `sympy_extras.simplify.simplify`,
  ported from SymPy (used by `simplify` in place of SymPy's).
- `sympy_extras.simplify.simplify.simplify` and `collect_abs`, ported from
  SymPy; `Expr.simplify` uses it. The steps for Integral, Sum, Product,
  Bessel functions, `hyper`, Kronecker deltas, Piecewise conditions and
  noncommutative products still go through SymPy.
- Native series machinery in the core, ported from SymPy: the evaluation
  of `Order` (`order`, `contains`, the substitution of a variable moving
  the point), the absorption of terms in sums and products with order
  terms, the `series`/`lseries` driver (`sympy_extras.core.series`),
  `nseries`, `as_leading_term`, `leadterm`, `dir`, `getn`, and the
  `_eval_nseries`/`_eval_as_leading_term` of `Add`, `Mul`, `Pow` and the
  generic function. The functions whose expansion is not ported yet, the
  limits and the asymptotic series still go through SymPy, node by node.
  `as_coeff_exponent` now collects first, as SymPy does. The series and
  leading terms of `exp` and `log` (with the branch cut of `log`) are native.
  So are those of `sin`, `cos`, `tan`, `cot`, `sec`, `csc` and of the
  hyperbolic functions (`sympy_extras.functions.elementary._series`).
  And those of `asin`, `acos`, `atan`, `acot` (branch points and cuts
  included). `expand` expands `(a + b)**(-p/q)` with `p > q` as
  `1/expand((a + b)**(p/q))`, as SymPy does.
  The series of `asec`, `acsc` and of the inverse hyperbolic functions are
  native too. Core fixes found by the comparisons: `sqrt(a*I)` is
  `sqrt(|a|/2)*(1 ± I)` for rational `a` with `|a|/2` a square (SymPy's
  `Mul._eval_power`), `log(r + i*I)` with `atan(i/r)` a rational multiple
  of pi evaluates (`log(1/2 + sqrt(3)*I/2)` is `I*pi/3`), and `cancel`
  keeps the powers of `I` as their own generators and preprocesses once.
- Native limits, ported from SymPy: `sympy_extras.core.gruntz` (Gruntz's
  algorithm: mrv sets, the rewrite in the most rapidly varying `w`,
  `limitinf`, `sign`) and `sympy_extras.core.limits` (the `Limit` node,
  `limit` with the meromorphic and leading-term shortcuts, the
  heuristics); the tractable rewrite of the functions (elementary ones
  here, special ones by SymPy's rules). `Expr.limit`, the series and
  `Order.contains` use them. Accumulation bounds are not ported (the
  limits of oscillating functions come from SymPy's leading terms).
- `Expr.is_meromorphic` is native (the rules of `Add`, `Mul`, `Pow`, the
  functions with their `singularities`, and the atoms), ported from
  SymPy; the rules of the Bessel and incomplete gamma functions and of
  `Piecewise` are SymPy's, node by node. `sympy_extras.core.fuzzy` has
  the typed three-valued `fuzzy_and`, `fuzzy_or`, `fuzzy_not`,
  `fuzzy_group`.
- `Expr.aseries` (`sympy_extras.core.series.aseries`) is native, ported
  from SymPy on the native mrv sets; the series at infinity uses it.
- Accumulation bounds, ported from SymPy: `sympy_extras.core.accumbounds`
  (`AccumBounds`, `accum_bounds`, the interval arithmetic), the bounds as
  the coefficient of sums and products, `E**AccumBounds`, and the bounds
  of `sin`, `cos`, `tan`, `cot` at infinity and of bounds, of `exp`,
  `log`, `frac(oo)`, `atan(zoo)`, `atanh(zoo)`, `asech(zoo)`; the limits
  of oscillating functions are native now.
- The Gaussian domains `ZZ_I` and `QQ_I`, ported from SymPy
  (`sympy_extras.polys.domains.gaussiandomains`: Euclidean division,
  canonical units by quadrant, gcd, gcdex, lcm); `cancel` works over them
  as SymPy's `PolyElement.cancel` does (no SymPy fallback, no generator
  standing for `I` any more).
- `factor` of univariate polynomials with Gaussian coefficients, ported
  from SymPy (`dup_zz_i_factor`, `dup_qq_i_factor`: Trager's algorithm
  over `QQ<I>`, the contents made Gaussian integers); several generators
  with `I` are still factored by SymPy.
- `cancel` over `RR` (float coefficients), ported from SymPy: the gcd of
  the floats made rational (`RealField.to_rational`) over `QQ`, the
  cofactors rounded back, a term dividing its monomial gcd with the floats
  kept. `as_coeff_mul` has SymPy's default `rational=True` (a float is a
  factor, not the coefficient), which `gcd_terms` and `factor_terms` rely
  on (`0.5*y + 0.5` is `0.5*(y + 1)`).
- `factor` over `RR`, ported from SymPy (`dmp_factor_list` of an inexact
  domain: the floats made rational, factored over `QQ`, each factor
  divided by its largest coefficient, rounded back).
- `expand` is fully native: the `power_base` hint (SymPy's
  `Pow._eval_expand_power_base`, with `force`) was missing and is ported,
  `power_exp` splits when the base is nonzero or the exponent's terms
  have one sign (not only for numerical bases), `complex` combines with
  `func`/`trig` in SymPy's order, and the derivative of `Order` is native.
- `cancel(f, *gens)` is native (the ring of `gens` over `ZZ[params]`, each
  coefficient a polynomial of its own: `x*(y + 1)`), and
  `Expr.collect(..., evaluate=False)` returns the typed dictionary of
  `collect_dict` (overloads on `evaluate`).
- `adjoint` and `transpose` are native for noncommutative expressions
  (reversed products, the rules of `exp`, `exp_polar`, `Piecewise`), and a
  function is commutative only when its arguments are (SymPy's
  `Function._eval_is_commutative`: `exp(A)` of a noncommutative `A` is
  not); `invert` with its only generator is native.
- `refine` is native, ported from SymPy (`sympy.assumptions.refine`: the
  handlers of `Abs`, `Pow`, `atan2`, `re`, `im`, `arg`, `sign` and the
  `_eval_refine` of symbols, powers, `exp` and booleans, on the native
  `ask`).
- `nc_simplify` is native, ported from SymPy (repeated subwords of
  noncommutative products grouped into powers; `simplify` uses it); the
  printer keeps the negative powers of noncommutative factors as powers
  (`(b*a)**(-1)*c*a`, not `c*a/(b*a)`), as SymPy does.
- `factor_nc` and `_mask_nc` are native, ported from SymPy; the printer
  orders the terms of noncommutative sums as SymPy's `as_terms` (the
  noncommutative factors are not generators: `x*A*(1 + B)`).
- `besselsimp` is native, ported from SymPy (the factors `I` and `-1` of
  the arguments, the half-integer and integer orders expanded, the
  recurrence of the lowest orders); `simplify` uses it.
- Dummies are ordered by creation, as in SymPy: their sort key is
  `(2, (name, dummy_index))`, and polynomial generators which print alike
  are ordered by creation (SymPy's dummies print with their number).
  Before, two dummies tied and results such as `factor_nc` depended on
  how many dummies existed (`(A - B)**2` or `(-A + B)**2`).
- hyperexpand groundwork (the port of `sympy.simplify.hyperexpand` is in
  parts): the `HyperRep_*` functions with their closed forms
  (`rewrite_nonrep`), a small immutable `ExprMatrix`
  (`sympy_extras.matrices`), the formula tables, the parameter buckets,
  the formula lookup and the shift operators with `reduce_order`, in
  `sympy_extras.simplify.hyperexpand`.
- `lowergamma` and `uppergamma` take the branch factor out of a polar
  argument as SymPy does; a rational power of a product takes out the
  polar factors as it takes out the positive ones.
- hyperexpand part 3: `devise_plan`, `try_shifted_sum`, `try_polynomial`,
  `try_lerchphi`, `build_hypergeometric_formula`, `hyperexpand_special`
  and `_hyperexpand` (the expansion of a hypergeometric function); the
  rational functions of the plans are cancelled with the coefficient
  atoms (`pi`, `gamma(a)`, ...) as generators, as SymPy's composite
  domains do. 212 of 225 expansions compared match SymPy; the others
  wait for the polar branch rules of the Bessel functions and the
  trigonometric integrals.
- `log(exp_polar(x))` is `x` unpolarified; `polylog` unpolarifies an
  argument in the unit disk (SymPy's rules).
- The polar branch rules of `besselj`, `besseli` (integer orders lose the
  polar factors, other orders take out `exp(2*n*pi*nu*I)`), of `Si`, `Ci`,
  `Shi`, `Chi` (`polar_lift(I)` and `polar_lift(-1)` taken out, the
  branch factor), of `Ei` and `expint`; 630 values on polar arguments
  match SymPy. hyperexpand matches SymPy on 215 of 225 expansions.
- `hyperexpand` is native (the last part of the port: `devise_plan_meijer`,
  `_meijergexpand` with Slater's theorem, `hyperexpand`), and `simplify`
  uses it; `residue` is native (`sympy_extras.series`).
- Native sets (`sympy_extras.sets`, ported from SymPy): `EmptySet`,
  `UniversalSet`, `Interval`, `Reals`, `FiniteSet`, `Union`,
  `Intersection`, `Complement`, `Contains`, with SymPy's union,
  intersection and subset handlers for them; interop converts them both
  ways (sets not ported stay SymPy nodes). On random combinations they
  match SymPy except where SymPy raises.
- `x < oo` and `-oo < x` are true for a finite extended real `x`, as in
  SymPy.
- `piecewise_simplify` is native (ported from SymPy with
  `Piecewise._intervals` as `piecewise_intervals`): the conditions of a
  univariate Piecewise rewritten as disjoint intervals, the equations of
  the conditions substituted, equal pieces merged; `simplify` uses it.
  `solve_inequality` (SymPy's `_solve_inequality`, linear case native,
  the nonlinear one through SymPy) in `sympy_extras.solvers.inequalities`.
  The conditions of several variables are simplified through SymPy.
- A relation is decided from the sign of the difference only between
  extended reals (or comparable numbers), as in SymPy: `x + 1 > x` stays
  for an `x` not known real.
- The relations sort by SymPy's class names (`LessThan` before
  `StrictGreaterThan`), so `And`/`Or` keep SymPy's argument order.
- `simplify` of a `Piecewise` inside an expression simplifies its pieces
  (it broke the pairs into tuples).
- `simplify` of a hypergeometric function, a Bessel function or a
  `Piecewise` node uses their native `_eval_simplify` (`hyperexpand`,
  `besselsimp`, `piecewise_simplify`); a Meijer G-function takes the
  common path, as in SymPy. Only the SymPy wrapper nodes still go to
  SymPy's `simplify`.
- Native `Sum` and `Product` (`sympy_extras.concrete.expr_with_limits`,
  ported from SymPy): unevaluated classes with `sum_`/`product_`
  building them as SymPy's constructors (nested sums merged, Piecewise
  folded), the bound variables in `free_symbols` and substitution, SymPy's
  printing, interop both ways; `doit` through SymPy. `factor_terms` takes
  the factors free of the variables out of a sum (SymPy's
  `_factor_sum_int`).
- `sum_simplify`, `sum_combine`, `sum_add`, `factor_sum`,
  `product_simplify`, `product_mul` and the `_eval_simplify` of `Sum` and
  `Product` are native (ported from SymPy); `simplify` no longer sends
  sums and products to SymPy (integrals still do). `expand` splits a sum
  of a sum into sums when the limits may be finite (SymPy's
  `AddWithLimits._eval_expand_basic`).
- `Sum.doit` and `summation` are native (`sympy_extras.concrete.summations`,
  ported from SymPy: `eval_sum`, `eval_sum_direct`, `eval_sum_symbolic`,
  `telescopic`); Gosper's algorithm, the hypergeometric and residue
  methods, the Kronecker delta sums, the equation solving of the
  telescoping and the zeta function match go through SymPy for that call.
- A pattern `c*w` (a number times a single factor) matches `e` with `w`
  matched against `e/c`, as SymPy's `Mul._matches_simple`
  (`(x + 1).match(2*z)` gives `z = x/2 + 1/2`).
- Gosper's algorithm is native (`sympy_extras.concrete.gosper`, ported
  from SymPy: `gosper_normal`, `gosper_term`, `gosper_sum`, with
  `hypersimp`): the polynomials are coefficient lists over the cancelled
  expressions (the field of the parameters), the resultant a Sylvester
  determinant; `summation` uses it.
- `eval_sum_hyper` is native (ported from SymPy with `_eval_sum_hyper`):
  the sum as a hypergeometric function expanded by the native
  `hyperexpand`, on its condition of convergence; `Hyper` has `eta` and
  `convergence_statement`. Only the residue method and the Kronecker delta
  sums of `summation` still go through SymPy.
- `eval_sum_residue` is native (ported from SymPy): the poles from the
  native `roots` where SymPy has closed forms (factors of degree at most
  2, binomials); with `CRootOf` poles the call goes through SymPy.
- `Product.doit` and `product` are native (`sympy_extras.concrete.products`,
  ported from SymPy: `_eval_product` with polynomials by their roots and
  rising factorials, products of factors and powers piece by piece, the
  exponents summed by the native `summation`).
- `deltasummation` and `deltaproduct` are native
  (`sympy_extras.concrete.delta`, ported from SymPy; the equations of the
  deltas solved through SymPy); `eval_sum` factors the nested sums and
  takes the delta method only for a delta linear in the index, as SymPy.
  A positive power of `KroneckerDelta` is the delta. `Relational.canonical`
  orders the sides as SymPy's `ordered` (fewer nodes first: `i/2 <= n` is
  `n >= i/2`).
- SymPy's generic `Function._eval_nseries` is native (`_generic_function_nseries`):
  the expansion by derivatives or by Taylor terms, for the functions whose
  SymPy class uses it and whose expansions were compared equal
  (`generic_nseries = True` on 45 classes: erf, erfi, erfc and their
  inverses, the Fresnel integrals, digamma, trigamma, harmonic, beta,
  Heaviside, re/im, the orthogonal polynomials of several parameters, ...);
  the others still use SymPy's. `Expr.taylor_term` evaluates its derivative
  at the dummy (right for an expression argument: `erfi(2*x)`).
- `Derivative` substitution follows SymPy's `Derivative._eval_subs`: a
  variable replaced by what is not a symbol, a captured symbol or a
  renaming onto a symbol of the expression gives `Subs`, otherwise the
  derivative is rebuilt unevaluated. The generic series names its
  variable as SymPy (`xi`, `xi0`, ...) and goes by derivatives for the
  classes SymPy takes as variadic (`HyperRep_*`); 97 classes expand
  natively.
- `Mul.as_coeff_Mul` takes the first argument as the coefficient, as SymPy
  (`zoo` is not one: `zoo*a + 2*zoo*a` is `3*zoo*a`); `as_independent`
  tests the symbols by the free symbols (a bound variable of `Subs` is no
  dependence); `Subs` substitution as SymPy's `Subs._eval_subs`; the
  derivative of `exp_polar` stays unevaluated, as in SymPy.
- SymPy's generic `Function._eval_as_leading_term` is native for the 107
  classes using it (the function itself, `NotImplementedError` when an
  argument vanishes); the classes with a rule of their own in SymPy still
  use SymPy's.
- Native leading terms for LambertW, factorial, binomial, gamma, polygamma,
  digamma, trigamma, zeta, erf, erfc, erfi, Ei, Si, Ci, Shi, Chi, fresnels
  and fresnelc (`sympy_extras.functions._leading_terms`, SymPy's own
  `_eval_as_leading_term` rules).
- Native leading terms for arg, floor, ceiling, frac, the Bessel functions
  J, Y, I, K, SingularityFunction, Derivative, Subs, Piecewise, hyper and
  meijerg; leading terms no longer go through SymPy except for the
  wrapped SymPy nodes.
- Native series for LambertW, Abs, sign, arg, sinc, gamma, loggamma,
  expint, Ei, Si, Ci, Shi, Chi, li, Li, SingularityFunction, elliptic_k
  and elliptic_e (`sympy_extras.functions._series_rules`, SymPy's own
  `_eval_nseries` rules). Unlike SymPy (bugs on issue #25): `sinc`
  expands in the variable, `SingularityFunction` to the order asked, and
  the series of `expint(n, x)` for integer `n > 1` has no spurious
  imaginary term.
- Native series for `hyper` (SymPy's rule) and `meijerg` (the generic
  expansion, now accepting any node); `Basic.sort_key` is computed once
  per node (`_compute_sort_key` in the classes): the nested keys were
  recomputed at every level, `hyperexpand(hyper([4], [6], 1))` went from
  59 s to 0.6 s.
- Native series for floor, ceiling, frac, polylog and the Bessel functions
  J, Y, I, K (SymPy's rules); no series rule of a ported function goes
  through SymPy any more. `Order` has no `real` fact, as in SymPy
  (`AccumBounds(0, 1) + O(x**3)` stays a sum: `frac(1/x).series(x)`
  failed).
- `meijerg` derivatives in the parameters (SymPy's `_diff_wrt_parameter`);
  `lowergamma` and `uppergamma` derivatives in the first argument; the
  Taylor terms of `airyai` and `airybi`: their series are native.
- `sympy_extras.concrete.eulersums` (`euler_sum`, `polygamma_series`,
  `polygamma_integral_representation`) runs on the native core: native
  expressions in and out (the integral is SymPy's `Integral`, wrapped);
  `integrals.series` converts at the boundary.
- `SparseFractionField` (`sympy_extras.polys.domains.sparsefractionfield`):
  typed fields of rational functions in several variables over the
  sparse polynomial rings (SymPy's `FracField`), with `cancel` on the
  rings (SymPy's `PolyElement.cancel`). Unlike SymPy, negative powers are
  normalised too (issue #25: SymPy's `(-2*x - 2*y)**-1` and
  `1/(-2*x - 2*y)` compare unequal).
- `Domain.nullspace`: a basis of the null space from the reduced row
  echelon form, the free coordinate one (SymPy's `DomainMatrix.nullspace`
  over `QQ`; over fields of rational functions SymPy's vectors are
  fraction-free multiples).
- The core does not import SymPy (`import sympy_extras.core` leaves `sympy`
  out of `sys.modules`; tested). The bridge moved out of the core:
  `sympy_extras.interop` (was `sympy_extras.core.interop`) holds the
  conversions, the wrappers of SymPy objects (`SymPyFunction`,
  `AppliedSymPyFunction`, `SymPyNode`, `SymPyExprNode`, `apply_sympy`) and
  `SymPyBridge`, which registers itself with `sympy_extras.core.bridge` when
  imported: the operations not ported (integrate, simplify of foreign
  nodes, string parsing, ...) go through it; without it they raise
  `ForeignOperationUnavailable` and the queries answer unknown.
  `sympy_extras.core` no longer re-exports `to_sympy`/`from_sympy` and the
  wrappers; `sympy_extras.concrete` and `sympy_extras.simplify` re-export
  nothing (import from the modules: `sympy_extras.concrete.karr`, ...).
  `Expr.as_poly`, `AlgebraicNumber.as_poly`/`minpoly` return the typed
  `Poly`.
- `Expr.extract_branch_factor` is native (it was the most used operation
  of the bridge); the doctests of the core which need the bridge import
  `sympy_extras.interop` explicitly.
- The tractable/intractable rewrites and `is_meromorphic` ask the bridge
  only for the classes whose SymPy counterpart has a rule of its own
  (tables checked against SymPy by tests): 2026 of 2028 and 562 of 562
  calls found no rule and were round trips to SymPy for nothing.
- Powers of order terms are native (SymPy's `Order._eval_power`); the
  unused bridge methods (`power`, `extract_branch_factor`, `facts`,
  `leading_term`) are gone.
- SymPy's `is_constant` and `equals` run through the bridge with SymPy's
  random generators seeded and restored: they evaluate at random points,
  and some points made the suite hang (only under some hash seeds, in
  `test_known_methods_on_random_expressions`).
- The rewrites of single nodes ask the bridge only when SymPy has a rule
  for that class and target (`sympy_extras.core._rewrite_rules`, generated
  from SymPy and checked by a test): 340 of 419 calls had none.
- `degree` with coefficients the typed `Poly` does not hold (rational
  functions of other symbols, functions) is native, term by term (SymPy's
  degree over `EX`); the bridge no longer has `degree`.
- `expand_func` asks the bridge only for the classes with a SymPy rule
  (a table checked against SymPy); the recurrence of the Bessel functions
  (`BesselBase._eval_expand_func`) is native.
- `sympify` parses strings natively (`sympy_extras.core.parsing`: numbers,
  names, constants, SymPy's function names, undefined functions, the
  arithmetic operators; the same trees as SymPy's `parse_expr` on the
  tested strings). Other syntax goes to the bridge, `SympifyError` without
  it; `evaluate=False` prefers SymPy's parser when it is registered (its
  literal forms). `Bridge.available()` tells whether a system is
  registered.
- `expand_func` of `loggamma` at rationals (with a `Sum`), of the
  spherical Bessel functions (`spherical_bessel_fn`, ported from
  `sympy.polys.orthopolys`) and of `lerchphi` (all its cases) is native:
  no `expand_func` of the measured tests goes through SymPy now.
- Native rewrites: the inverse trigonometric and hyperbolic functions as
  `log`, `cot` as `tan`, and (`functions/special/_rewrites.py`) the Bessel
  functions between themselves and as `jn`, `erfc`/`erfi`/`erf2` as `erf`,
  `expint` and `Ei` into each other: no rewrite of the measured tests goes
  through SymPy now.
- `equals` proves "not equal" natively: the difference evaluated at up to
  three points respecting the assumptions of its symbols (integers for an
  integer symbol, ...), a value above the noise and the same at 60 and 200
  bits. 203 of 264 bridge calls of the measured tests are decided so; some
  answers SymPy leaves undecided (`sqrt(x**2) == x`) are `False` now.
- `ask` decides by cases (the disjunctive normal form of the assumptions,
  the same answer in every consistent case) and by refutation (every case
  of `assumptions & ~prop`, or of `assumptions & prop`, contradictory)
  before the bridge; random queries agree with SymPy's `ask` (a test).
  SymPy's `ask(Q.real(x*y), Q.imaginary(y) & Q.real(x))` is wrongly
  `False` (issue #25); here it is undecided.
- `is_constant` natively: `False` by two different stable values at
  admissible points, `True` by exactly zero derivatives; the bridge only
  otherwise (none of the measured tests needs it now). The random-methods
  test seeds SymPy's generator for its oracle (one run in a few hung on a
  point drawn from the system's entropy).
- `integrate` natively for sums of terms `c*x**n` (rational `n`, `log(x)`
  for `n = -1`; definite without the logarithm), the same results as
  SymPy's; `Tuple.simplify` simplifies the elements natively.
- The generic series of a function whose argument goes to an infinity
  uses the class's own `_eval_aseries` (SymPy's asymptotic branch);
  `LogGamma._eval_aseries` (Stirling's series) is native.
- `sympy_extras.polys.polytools.invert` (univariate over `QQ`, two
  integers), ported from SymPy; `Expr.invert` uses it without generators.
- `sympy_extras.simplify.ratsimp.ratsimp`, ported from SymPy (with the
  multivariate division of `reduced` over `QQ`); `Expr.ratsimp` uses it.
- `sympy_extras.simplify.gammasimp`: `gammasimp` (rising factorials,
  reflection, duplication, Gauss multiplication) and `combsimp`, ported
  from SymPy.
- `sympy_extras.simplify.trigsimp`: `trigsimp` (methods `matching` and
  `fu`), `futrig` and `exptrigsimp`, ported from SymPy.
- `sympy_extras.simplify.fu`: `fu`, `TR0` to `TR22`, `TRmorrie`,
  `TRpower`, `L`, `sincos_to_sum`, the `greedy` strategies, `trig_split`,
  `as_f_sign_1`, `process_common_addends`, `hyper_as_trig`, and
  `ExprFactors` (SymPy's `Factors` with any exponents), ported from SymPy.

### Changed

- The native `sympy_extras.assumptions.sat` (`satisfiable`, `tautology`,
  `find_instance`) no longer loads SymPy at run time (internal change,
  same API): the propositional abstraction is solved by a typed port of
  SymPy's DPLL2 (the new `sympy_extras.logic.dpll2`:
  `propositional_models`, `is_satisfiable`, `SATSolver`) on conjunctive
  normal forms of the core's Booleans (the new `sympy_extras.logic.cnf`:
  `to_clauses`, `conjunction`, `Clauses`, a port of the conversion of
  `sympy.assumptions.cnf`); the consistency of the predicates with their
  known facts is a port of SymPy's `satask` with the class facts of
  `sathandlers` and the known number facts (the new
  `sympy_extras.assumptions.satask.predicates_consistent`); the floor and
  the comparison of rational multiples, products and integer powers of
  real roots are native (`polys.cad.samplepoints.scaled_real`, new). The
  routes `sat_sympy.propositional_models_of_core`,
  `predicates_consistent_of_core`, `floor_of_core` and
  `compare_real_of_core` are gone. The models of `all_models=True` now
  come in an order which does not depend on the hash seed (SymPy's
  numbering of the atoms followed the iteration of a set). The native
  limits under assumptions (`assumptions.limits`) set native time limits
  around their native engines, `simplify` and `resolve`, so that a
  `limit` with a parameter without assumptions (`limit(sin(a*x)/x, x,
  0)`) loads no SymPy either.
- The definite integrals from an antiderivative are native
  (**breaking**): `sympy_extras.integrals.antiderivative`
  (`antiderivative`, `antiderivative_integral`,
  `principal_value_integral`, `finite_part_integral`, `discontinuities`,
  `one_sided_limit`, `select_branch`, `quick_shape`, `by_parts_shape`)
  takes and returns objects of the core and imports no SymPy: the
  singularities by a port of SymPy's `singularities` on the native solve
  under the assumptions on the range (the new `singularities`, a list of
  points), their placement by the native ask, the native limits under
  assumptions and series. The antiderivative is a typed step
  (`AntiderivativeStep`, the new `step` argument of the integrals): by
  default the native table of quadratic radicals, then SymPy's
  `integrate` and the verified methods of `indefinite` (not ported yet)
  through the face (`antiderivative_sympy.integrate_of_core`,
  `verified_antiderivative_of_core`), which loads SymPy on that path
  only; a native antiderivative (the native `ratint`) runs the whole
  method without SymPy. `_real_logarithms` and `_elementary_polynomial`
  are public as `real_logarithms` and `elementary_polynomial`. The old
  API on SymPy objects is in `sympy_extras.integrals.antiderivative_sympy`,
  used by `definite`, `series` and the tests.
- The integrals over regions are native (**breaking**):
  `sympy_extras.integrals.regions` (`IntegralByRanges`,
  `integrate_by_ranges`) takes and returns objects of the core and
  imports no SymPy: the native cylindrical decomposition, `ask`,
  `refine`, `solve`, `simplify`, the roots of `polys.polyroots` for the
  explicit branches of the bounds, the native simplex method for the
  boundedness of a polytope and the native `axisymmetric`, which now
  calls the native `integrate_by_ranges` directly
  (`axisymmetric_sympy.integrate_by_ranges_of_core` is gone). The
  `IntegralByRanges` of the core is an unevaluating node storing its
  arguments; a numeric bound is an `IndexedRoot` (still `CRootOf` on the
  face). The one-dimensional integrals are a typed `Integrator`
  (`integrator=` of `integrate_by_ranges` and `axisymmetric_integral`):
  by default `definite_integral`, not ported yet, through the face
  (`regions_sympy.definite_integral_of_core`), so that SymPy is loaded
  on that path only; an integrator on the core runs the decomposition
  and the iterated integrals without SymPy. The old API on SymPy objects
  is in `sympy_extras.integrals.regions_sympy`, used by the tests, the
  docs and the benchmarks.
- The rationalising substitutions for algebraic integrands and the
  canonical forms and substitutions before integration are native
  (**breaking**): `sympy_extras.integrals.algebraic`
  (`algebraic_integral`, `euler_substitutions`, `euler_substitution`,
  `moebius_root`, `binomial_differential`, `binomial_exponents`,
  `chebyshev_elementary`, `binomial_hypergeometric_antiderivative`,
  `rationalised_integral`, `Rationalisation`, `BinomialDifferential`) and
  `sympy_extras.integrals.rewriting` (`rewritten_forms`,
  `power_substitutions`, `substitute_back`, `implied_assumptions`,
  `Substitution`) take and return objects of the core and import no
  SymPy: the native ask, limits under assumptions, `cancel`, `factor`,
  `powsimp`, the roots of quadratics, the rewriting rules of the core's
  functions and `tidy`. The new variables are dummies with names of their
  own (`_t3` rather than `_t`). The rational integral of `algebraic` and
  its numerical check still come from `definite` (not ported yet)
  through the face (`algebraic_sympy.conditional_integral_of_core`,
  `verify_numerically_of_core`); SymPy is loaded on that path only. The
  old API on SymPy objects is in `sympy_extras.integrals.algebraic_sympy`
  and `sympy_extras.integrals.rewriting_sympy`, used by `definite`,
  `indefinite`, `trager` and the tests.
- The integrals by series expansion and the region integrals with a
  rotational symmetry are native (**breaking**):
  `sympy_extras.integrals.series` (`series_integral`, `fourier_integral`,
  `fourier_expansion`, `expansions`, `moments`, `sum_series`,
  `Expansion`) and `sympy_extras.integrals.axisymmetric`
  (`axisymmetric_integral`, `rotation_group`, `rotation_invariant`,
  `aligned_frame` and its result, now the public `Frame`) take and return
  objects of the core and import no SymPy: the native summation,
  `hypersimp`, `hyperexpand`, roots, convergence tests, Euler sums,
  Zeilberger's algorithm, `ask`, `refine`, `tidy`, `cancel` and numerical
  comparison. The full partial fractions of the rational series are
  written over the roots of the denominator (SymPy's `apart(full=True)`
  is not ported), and the frame of `aligned_frame` comes from a port of
  SymPy's Gram–Schmidt process. The moments, the mean values and the
  computed Fourier coefficients still come from `definite` (not ported
  yet) through the faces (`laplace_sympy.definite_integral_of_core`,
  `conditional_integral_of_core`; the coefficients first from the native
  `antiderivative_integral`), the numerical check of
  an unjustified interchange from `definite.verify_numerically` through
  `residues_sympy.verify_numerically_of_core`, and the profile integral
  from `regions` through the new
  `axisymmetric_sympy.integrate_by_ranges_of_core`; SymPy is loaded on
  those paths only. Every dummy has a name of its own (`_k3`, `_Y1_0`:
  the typed polynomials map their symbols by name). The old API on SymPy
  objects is in `series_sympy` (used by `definite`, with
  `_polygamma_series_sympy` for the fuzzer) and `axisymmetric_sympy`
  (used by `regions`).
- The Laplace rules, Frullani's and Glasser's theorems, the summability
  means and differentiation under the integral sign are native
  (**breaking**): `sympy_extras.integrals.laplace` (`laplace_rules`,
  `laplace_integral`, `laplace_of_convolution`, `transform`,
  `real_arguments`, and the new `has_integral`),
  `sympy_extras.integrals.transformations` (`frullani`, `glasser`,
  `transformation_integral`), `sympy_extras.integrals.summability`
  (`summable_integral`, `oscillatory_tail`, `METHODS`) and
  `sympy_extras.integrals.parametric` (`parametric_integral`,
  `candidate_parameters`) take and return objects of the core and
  import no SymPy: the native ask, limits under assumptions, partial
  fractions, `simplify`, `tidy`, `mellin` and `conditions`. The
  integrals of the pieces still come from `definite` (not ported yet)
  through the faces (`laplace_sympy.definite_integral_of_core` and
  `conditional_integral_of_core`), as do SymPy's `periodicity` and, for
  the antiderivative in the parameter, SymPy's `integrate`; SymPy is
  loaded on those paths only. `parametric_integral` takes an
  `integrator`, a `ParametricIntegrator` (the definite integrals and the
  numerical check), by default `parametric_sympy.DefiniteIntegrator`.
  Every dummy has a name of its own (the typed polynomials map their
  symbols by name). The old API on SymPy objects is in
  `laplace_sympy`, `transformations_sympy`, `summability_sympy` and
  `parametric_sympy` (used by `definite`).
- The residue theorem integrators are native (**breaking**):
  `sympy_extras.integrals.residues` (`residue_integral`,
  `real_line_integral`, `fourier_integral`, `keyhole_integral`,
  `period_integral`, `rational_function`, `poles`) and
  `sympy_extras.integrals.contours` (`contour_integral`,
  `rectangular_integral`, `sector_integral`, `indented_integral`) take and
  return objects of the core and import no SymPy. The rational functions
  hold dense coefficients (radicals, `I`, parameters; the typed `Poly`
  has no domain `EX`), the poles are the native `roots` with the
  irrational constants as placeholders, the denominators with `I` among
  their coefficients factored over `ZZ_I` first (the double poles of
  `1/(3 + sin(x))**2` in `exp(I*x)`); a multiple pole is divided out by
  synthetic division, the branch of the logarithm of the keyhole is a
  symbol with the derivation `d/dz + (1/z) d/dL` instead of an undefined
  function, the rectangle's triangular system is solved by elimination on
  core expressions and its multiple poles by the core's `residue`; a pole
  placed at a sample of the parameters is verified by the validated
  quadrature (or mpmath's rules of `recognize`) instead of `definite`'s
  `verify_numerically`, which is reached through the face only when they
  settle nothing. The `CRootOf` roots of a numerical denominator whose
  radicals are unwieldy still come from SymPy, through
  `residues_sympy.complex_roots_of_core`. The old API on SymPy objects is
  `sympy_extras.integrals.residues_sympy` and
  `sympy_extras.integrals.contours_sympy` (used by `definite`).
- Creative telescoping for integrals is native (**breaking**):
  `sympy_extras.integrals.telescoping` (`almkvist_zeilberger`,
  `holonomic_ode`, `holonomic_integral`, `DifferentialTelescoper`, ...),
  `sympy_extras.integrals.reduction` (`HermiteReducer`, `hermite_reduce`,
  `reduction_telescoper`, `reduction_ode`, `reduction_integral`) and
  `sympy_extras.integrals.dfinite` (`chyzak`, `closure`, `annihilators`,
  `normal_form`, `dfinite_ode`, `dfinite_integral`, ...) take and return
  objects of the core and import no SymPy. The polynomials in `x` have
  their coefficients in the field `QQ_I(parameters)` of the typed layer
  (factored over `QQ`, or over `QQ_I` when `I` occurs, as SymPy's
  `QQ(t)` and `QQ_I(t)` factor), the linear systems are solved by its
  null spaces, the boundary limits are the native ones, the equation of
  the integral is solved by the native linear ODE solvers with variation
  of parameters (SymPy's `dsolve` only when they leave it unsolved), and
  the equations of the factors `exp`, `sin`, `cos`, `sinh`, `cosh`,
  `besselj`, `erf`, `erfc`, `erfi` and `log` are written down. What stays
  on SymPy goes through the `*_of_core` functions of the faces: the
  initial values and the numerical check (`definite_integral`,
  `verify_numerically`; `definite` is not ported), `expr_to_holonomic`
  for `annihilators` and the other factors. `HermiteReducer.A` and `.B`
  are expressions on the core. The old API on SymPy objects is
  `sympy_extras.integrals.telescoping_sympy`, `reduction_sympy` and
  `dfinite_sympy` (used by `definite`).

- The mean value integrals of periodic integrands are native
  (**breaking**): `sympy_extras.integrals.periodic` (`mean_value_integral`,
  `laurent_coefficient`, `to_laurent`) takes and returns objects of the
  core and imports no SymPy. It runs on the native `brackets`, `mellin`
  and `conditions` instead of their faces, the native expansion,
  summation and `simplify`; the Taylor series of `exp`, `sin`, `cos`,
  `sinh` and `cosh` are written down (in the forms of the formal power
  series), so that only the other functions reach SymPy's `fps` through
  `brackets`, and the bounds of the sums of two series are computed with
  an exact rational slope instead of a float. The old API on SymPy
  objects is `sympy_extras.integrals.periodic_sympy` (used by `definite`).
- Trager's algorithm on a general curve is native (**breaking**):
  `sympy_extras.integrals.curves` (`curve_antiderivative`, `curve_reduce`,
  `is_nonelementary_on_curve`, `integrate_on_curve`, `AlgebraicIntegrand`,
  `CurveIntegral`) takes and returns objects of the core and imports no
  SymPy. It runs on the native function fields, Puiseux expansions and
  number fields without their faces (the rationals as the number field
  `RATIONALS` of degree one, the integral basis normal at infinity
  computed over the plain rationals), the minimal polynomial of the
  primitive element is read off its powers in the monomial basis of the
  radicals (the radicals independent when it is irreducible over
  `Q(x)`: a specialisation of `x`, else the bivariate factorisation)
  instead of SymPy's `minimal_polynomial` with symbols, and the
  expressions are cancelled by the native `cancel` after the coefficients
  of the monomials of the radicals are reduced over `Q(x)` (the
  logarithms come out shorter than before, SymPy's `cancel` keeping the
  common factors of `x` and `sqrt(x)`). The field of the residues is
  named by its largest real root (an `IndexedRoot`) or in radicals;
  `CurveIntegral.elementary_part(theta)` and `remainder_expr(theta)` take
  the expression of a generator which has neither (the native
  `curve_antiderivative` returns `None` then). The old API on SymPy
  objects is `sympy_extras.integrals.curves_sympy` (used by `trager`),
  which writes such a generator as SymPy's `CRootOf`; its `CurveIntegral`
  wraps the native one (`remainder` is the native element), and
  `AlgebraicIntegrand.algebra` is the native algebra.
- The validated numerical integration is native (**breaking**):
  `sympy_extras.integrals.validated` (`validated_integral`, `enclosure`)
  takes and returns objects of the core and imports no SymPy (the value
  and the error are floats of the core). The enclosures come from the
  native interval evaluator of `assumptions.intervals` instead of its
  SymPy face (no conversion per panel and node), the derivatives,
  `together`, `cancel`, `simplify`, `powdenest` and the limits at
  infinity are the core's, the polynomials in the variable are lists of
  any coefficients (the typed `Poly` has no `EX` for `pi` or `sqrt(2)`),
  Sturm's count on a ray is `polys.rootisolation`'s, and the
  antiderivatives of the trigonometric factor of an oscillatory tail are
  written down instead of asking `integrate`. The old API on SymPy objects
  is `sympy_extras.integrals.validated_sympy` (used by `definite`); it
  returns SymPy floats as before (a zero stays `Float(0, digits)`).
- The reduction to Legendre's elliptic integrals is native
  (**breaking**): `sympy_extras.integrals.elliptic` (`elliptic_integral`,
  `radicand`, `real_roots`, `legendre_reduction`, `Reduction`) takes and
  returns objects of the core (the core's `elliptic_k`, `elliptic_e`,
  `elliptic_f`, `elliptic_pi`) and imports no SymPy: the native
  factorisations with placeholders for the irrational constants (the
  typed `Poly` has no `EX`), the partial fractions from the Taylor
  coefficients at the linear factors of the denominator, factored over
  the number field of its radicals as SymPy's `apart` does with
  `extension=True` (Trager's `dup_ext_factor`), the roots of the linear
  and quadratic factors by the native `roots` instead of `solve`, the
  real roots of numeric radicands as indexed roots (`CRootOf` through
  interop) and their complex pairs from mpmath roots and the native
  resultants, the native `ask` and reliable values, and the native
  `ratint` for the rational antiderivative of the elementary odd part of
  the two-pairs case. The old API on SymPy objects moves
  to the new face `sympy_extras.integrals.elliptic_sympy`, which
  `integrals.definite` and the tests use. The unused helper
  `_square_root` is gone.

- The rational integrator is native (**breaking**):
  `sympy_extras.integrals.risch.rationaltools` (`ratint`,
  `ratint_ratpart`, `ratint_logpart`, `log_to_real`, `log_to_atan`, and
  the new `polynomial_part`) takes and returns objects of the core and
  imports no SymPy: Hermite's reduction (the linear system of
  Horowitz–Ostrogradsky solved by elimination over the domain) and
  Lazard–Rioboo–Trager by the native subresultant PRS, square-free
  decompositions, gcds and `roots`, on typed dense polynomials over `QQ`
  or over the new domain `EX` of core expressions
  (`sympy_extras.polys.domains.expressiondomain`, ported from SymPy: the
  normal form `cancel` expanded over the products, as SymPy's `EX`);
  SymPy's domain normalisations (the `cancel` over `ZZ`, the primitive
  parts, the fraction-field forms of `Poly.as_expr`) are reproduced. The
  sums over the roots are the new native `RootSum` node of
  `sympy_extras.polys.rootoftools` (ported from SymPy: `RootSum` never
  evaluates, `root_sum` evaluates as SymPy's constructor, with
  `preprocess_roots`, the factors, the roots of linear and quadratic
  factors and the rational case by the trace in `K[t]/(q)`; `doit` by
  `roots`, `diff`, numerical values; `interop` converts both ways). The old
  API on SymPy objects (`Poly` arguments, SymPy's `RootSum`) moves to the
  new face `sympy_extras.integrals.risch.rationaltools_sympy`, which
  `risch.risch`, `trager`, `indefinite`, `trigonometric`, `radicals` and the
  tests use. `exponential.exponential_rational` calls the native `ratint`
  (`exponential_sympy.ratint_of_core` is removed), and
  `solvers.linear_systems` the new native `rational_integral`
  (`linear_systems_sympy.rational_integral_of_core` is removed). The
  package `sympy_extras.integrals.risch` exports nothing, so that the
  native module imports without SymPy: `risch_antiderivative` and
  `is_nonelementary` move to `sympy_extras.integrals.risch.risch_sympy`.
  Fixed on the way: the derivative of a `RootSum` whose function is
  constant in the variable is the degree times it (SymPy 1.14 returns the
  function itself: `RootSum(t**3 - t - 1, Lambda(t, log(t*x))).diff(x)` is
  `1/x`). Over coefficients with
  square roots of numbers the arithmetic rationalizes the denominators
  (`EXR`, which keeps the gcds from growing); the transcendental constants
  (`pi`, `tan(1)`) are parameters of the root formulas, as in SymPy's
  `ZZ(tan(1))`. Compared with the old code on the 750 distinct calls of
  the integrals and solvers suites and 78 more integrands: the same
  results but for 33 calls and 6 integrands (radical coefficients, rationalized and often
  shorter; the forms of the roots of cubics in radicals; parameters in
  the arguments of the logarithms; the sign of the arctangent pairs), every
  antiderivative checked by differentiation; two integrands which the old
  code did not finish in a minute take a second.
- The antiderivatives of exponentials and the recognition of constants are
  native (**breaking**): `sympy_extras.integrals.exponential`
  (`exponential_antiderivative`, `power_exponential`,
  `exponential_rational`, `nested_power_exponential`,
  `rational_exponential`, `composite_gaussian`,
  `reciprocal_square_exponential`) and `sympy_extras.integrals.recognize`
  (`recognize_constant`, `recognize_integral`, `quadrature`,
  `DEFAULT_CONSTANTS`) take and return objects of the core and import no
  SymPy: the native `powsimp`, `expand`, `factor`, `cancel`, `simplify`,
  `roots` (with a dummy for every coefficient outside the polynomial
  domains, `pi` or `exp(c)`, the typed `Poly` having no `EX`), the native
  `ask` and the numerical checks of `integrals.conditions`; the
  quadrature evaluates the integrand by the numerical rules of the core's
  nodes instead of `lambdify`; the two unknowns of the composite Gaussian
  are solved by a 2x2 elimination instead of SymPy's `solve` (an
  underdetermined system is refused). One step stays on SymPy, reached
  only by the substitution `u = exp(c*x)`: its `ratint`, through
  `exponential_sympy.ratint_of_core`. The old API on SymPy objects moves
  to the new faces `sympy_extras.integrals.exponential_sympy` and
  `sympy_extras.integrals.recognize_sympy`, which `integrals.indefinite`,
  `integrals.definite`, the tests and the docs use (the results are the
  same, `srepr` for `srepr`, on the calls of the tests and 70 more).
  Fixed on the way: `Integer(n).as_content_primitive()` of the core
  returned the content as a `Rational` which is not an `Integer`
  (`factor_terms(a*x**2)` had the exponent `Rational(2, 1)`), and the
  native `hyperexpand` looped forever on `1F1(a; a + 1; z)` with a
  rational `a` (the parameters of an instantiated formula were not
  evaluated, `1/3 + 1` was shifted towards `4/3`).

- The heuristic Risch integrator and the table of definite integrals are
  native (**breaking**): `sympy_extras.integrals.heurisch`
  (`components`, `heurisch_antiderivative`, `heurisch_cases`) and
  `sympy_extras.integrals.tables` (`TABLE`, `TableEntry`, `lookup`,
  `table_integral`, the patterns' `X`, `A`, `B`, `N`, `M`, `C`, `K`)
  take and return objects of the core (the native `ConditionalValue`)
  and import no SymPy. The polynomial steps of heurisch run on the typed
  `Poly`, `gcd`, `lcm`, `factor_list`, `cancel` and `roots`, the
  constants the typed `Poly` does not take as coefficients (`pi`,
  `exp(y)`, `sqrt(2)`, `I`) replaced by placeholder symbols, as SymPy's
  composite domains make them generators; the linear system of the
  candidate is solved by its reduced row echelon form (unique for the
  order of the unknowns, so the solution of SymPy's `solve_lin_sys`)
  over `QQ`, over the number field of the algebraic constants (`I` and
  radicals of rationals through a primitive element: the arctangents of
  `1/(x**4 + 1)` need `sqrt(2)**2 = 2`, which SymPy's `EX` decided), or
  over the fractions of the parameters; the tangents of the half angle,
  SymPy's `root_factors`, `denoms` and the single-equation `solve` of
  `heurisch_cases` are ported in the module; the verification by the
  native `cancel`, `simplify` and `numerically_equal`. The old API on
  SymPy objects is in the faces `sympy_extras.integrals.heurisch_sympy`
  and `sympy_extras.integrals.tables_sympy` (`TableEntry.from_core`,
  `to_core`, the table converted), which `indefinite`, `definite` and
  the tests use.
- The asymptotic expansions of integrals are native (**breaking**):
  `sympy_extras.integrals.asymptotic` (`asymptotic_integral`,
  `watson_lemma`, `laplace_method`, `stationary_phase`,
  `steepest_descent`, `uniform_expansion`, `exponential_part`,
  `oscillatory_part`) takes and returns objects of the core and imports
  no SymPy: the expansions are the core's series and `Order`, the
  stationary and saddle points the native `solve`, the signs the native
  `ask`, the limits at infinite ends the native `limit`, and the
  quadratures which confirm the complex saddle points evaluate the
  integrand with mpmath through the core (no `lambdify`); the polynomial
  coefficients in the parameter are read from the expansion (the typed
  `Poly` has no domain `EX`). The SymPy API is the new face
  `sympy_extras.integrals.asymptotic_sympy`, with the same results; it
  leaves a sum unevaluated when SymPy's `Order` cannot compare its terms
  with the order term, as before. The stationary points of
  transcendental phases and the complex saddle points still reach
  SymPy's `solveset` at run time, through the native `solve`. Import the
  face to keep the old API.
- A sum of imaginary terms is imaginary (and so nonzero) in the core only
  when the sum of the terms times `I` is known not to vanish, as SymPy's
  `Add._eval_is_imaginary` says: `I - 4*w**3` with `w = 2**(1/3)*(I -
  sqrt(3))/4`, which is zero, was imaginary, and the native `solve`
  dropped two of the three roots of `4*x**3 - I`.
- The convergence tests of series and products are native
  (**breaking**): `sympy_extras.concrete.convergence` (`sum_convergence`,
  `product_convergence`, `is_convergent`) takes and returns objects of
  the core and imports no SymPy: the limits, the decisions under
  assumptions, the boundary points, the signs, the quantifier-free
  simplification of the conditions and the simplifications of the ratios
  are the native ones of `sympy_extras.assumptions` and
  `sympy_extras.simplify`, and the polynomial coefficients of the
  majorants are read from the expansion (the typed `Poly` has no domain
  for `pi*n + 1`). Two steps of the last resort for terms without
  parameters go through the new face at run time:
  `convergence_sympy.improper_integral_of_core` (SymPy's `integrate` of
  the integral test) and `convergence_sympy.is_convergent_of_core`
  (SymPy's `Sum.is_convergent`). The old API on SymPy objects moves to
  the new face `sympy_extras.concrete.convergence_sympy`, which
  `integrals.series`, the tests, the benchmarks, the README and the docs
  use. The core's `rewrite(Factorial)` gains SymPy's rules for `gamma`,
  `binomial`, `rf` and `ff` (PORTED FROM SYMPY). In `concrete.delta` and
  `concrete.summations` the equations which `linsolve` does not solve go
  to the native `assumptions.solve` (a finite set of solutions over the
  complex numbers, those contradicting the assumptions of the unknown
  dropped as SymPy's `solve` does) before SymPy's `solve`, and SymPy's
  `as_set() == EmptySet` of a condition in one symbol is the native
  `solve` over the reals; SymPy's `solve(..., dict=True)` of the systems
  of several deltas, SymPy's `Integral` of
  `eulersums.polygamma_integral_representation`, the residue method with
  `CRootOf` poles and the zeta function match of `Sum.doit` stay on
  SymPy.
- The top-level helpers import no SymPy (**breaking**):
  `sympy_extras._special_values` (`with_special_values`,
  `special_points`, `point_condition`, `condition_point`,
  `point_assumptions`, `undefined_at`, `equality_points`,
  `defined_problem`) takes and returns objects of the core, with the
  native factorisation, roots, transcendental solver and `satisfiable`
  (SymPy's `roots` of a polynomial with irrational coefficients and its
  `solveset` of a transcendental factor the native solver does not
  reduce go through `roots_sympy`/`transcendental_sympy` at run time);
  the old API on SymPy objects is the new face
  `sympy_extras._special_values_sympy` (used by `integrals.definite`,
  `integrals.indefinite` and `concrete.karr_sympy`; not to be confused
  with `solvers._special_values_sympy`). The native
  `solvers._special_values` calls it directly, and
  `solvers._special_values_sympy.special_values_of_core` is removed.
  The SymPy aliases and narrowing helpers of `sympy_extras._typing`
  (`ExprLike`, `OrderSpec`, `QuantifierPrefix`, `QuantifierSpec`,
  `as_expr`, `as_boolean`, `as_symbol`, `as_set`, `free_symbols`,
  `sorted_symbols`) moved to the new `sympy_extras._typing_sympy`, which
  re-exports the SymPy-free aliases (`Dup`, `Dmp`, `Monomial`, `Sign`,
  `Truth`, `DomainElement`, `OrderKey`, `Weights`, `QuantifierKind`)
  that stay in `_typing`; every SymPy-side importer switched.
  `sympy_extras._timeout` already imported no SymPy at module level; its
  preparation of SymPy's integration tables is now the public
  `prepare_sympy()`, called by the limits without `native=True` and by
  the callbacks of the `_special_values_sympy` face (which run under the
  native limits of the native module). The native cases of the ODE
  solutions no longer load SymPy (the symbolic check of a solution at a
  point runs under a native limit).
- The symmetry method for ODEs and the second order solvers are native
  (**breaking**): `sympy_extras.solvers.ode` (`ode_symmetries`,
  `canonical_coordinates`, `reduce_order`, `dsolve_lie`, `solve_ode`,
  `ReducedODE`) and `sympy_extras.solvers.second_order`
  (`second_order_rhs`, `integrating_factor_xy`, `integrating_factor_p`,
  `is_linearizable`, `linearize`, `rectify_symmetries`,
  `commuting_pair`, `transformed_rhs`, `dsolve_second_order`,
  `FirstIntegral`, `Linearization`) take and return objects of the core
  and the native `lie.Symmetry`, and import no SymPy: the symmetries,
  the jets, the coefficients, the factorisations, the cancellations and
  the simplifications are the native ones, a first order equation goes
  to the native `first_order.dsolve_first_order`, the structure
  constants of the symmetries are solved by the native
  `linsolve.solve_linear_unique` (SymPy's `solve` only for a system
  without a unique solution) and their centralizers by the native null
  spaces, and the solutions are checked by the new
  `ode.check_ode_solution`, a port of SymPy's `checkodesol`
  (PORTED FROM SYMPY, `sympy/solvers/ode/subscheck.py`). SymPy's
  `dsolve` and `solve` (`pde_sympy.dsolve_of_core`,
  `pde_sympy.solve_of_core`, `first_order_sympy.dsolve_of_core`,
  `charpit_sympy.solve_of_core`, `factorization_sympy.solve_of_core`) and
  `integrate` (`kovacic_sympy.integrate_of_core`, `integral_of_core`) are
  called through the faces; no new `*_of_core` function. The old API on
  SymPy objects moves to the new faces `sympy_extras.solvers.ode_sympy`
  (also `check_ode_solution`) and `sympy_extras.solvers.second_order_sympy`,
  which the tests, the benchmarks, the README and the docs use. Two
  differences with the old modules: a quadrature which SymPy evaluates
  only in part is kept as the whole unevaluated `Integral(V, r)` (the
  same function, written `Integral(c*V, r)` rather than `c*Integral(V,
  r)`), and a relation which SymPy's `solve` splits into several
  branches is a solution only when every branch is (the old check read
  the first `(verdict, residual)` pair of `checkodesol`'s list, a
  nonempty tuple and always true). A wrapped SymPy `Integral`, `Sum` or
  `Product` substitutes its bound variable as SymPy does
  (`Integral(f(r), r).subs(r, g)` is `Integral(f(r), (r, g))`; the
  interop rebuilt invalid limits and raised `ValueError`).
- The method of brackets and the Dirichlet integrals are native
  (**breaking**): `sympy_extras.integrals.brackets` (`SeriesCoefficient`,
  `taylor_coefficient`, `ramanujan_master_theorem`, `method_of_brackets`,
  `mellin_transform_series`, the new `FormalSeriesTerms`) and
  `sympy_extras.integrals.dirichlet` (`dirichlet_integral`,
  `trigonometric_sum`, whose kinds are now the classes `Sin` and `Cos` of
  the core) take and return core expressions, the native
  `MellinTransform` and `ConditionalValue`, and import no SymPy: the
  coefficient functions, the checks of the formal series against the
  native Taylor series, the decay at infinity (native series and
  limits), the bracket sums (the native `summation`), `gammasimp`,
  `hyperexpand`, `powsimp`, `simplify`, `logcombine`, `TR8` and `ask`
  are the native ones. SymPy's formal power series (`fps`, not ported)
  and, when the decay is not found, the strip of SymPy's
  `mellin_transform` are called through the face
  (`brackets_sympy.fps_of_core`, `brackets_sympy.mellin_strip_of_core`).
  The old API on SymPy objects moves to the new faces
  `sympy_extras.integrals.brackets_sympy` and
  `sympy_extras.integrals.dirichlet_sympy` (same results), which
  `definite`, `series` and `periodic` now import. One result changes: the
  method of brackets no longer returns `E*pi/sin(pi*s)` for
  `exp(-x)/(1 + x)` (a wrong transform, from SymPy's `Sum.doit` of the
  series left by the bracket; the native summation leaves it unevaluated
  and the method gives up).
- Slater's theorem and the Marichev–Adamchik method are native
  (**breaking**): `sympy_extras.integrals.slater` (`MeijerG`,
  `mellin_barnes`, `slater_expansion`, `expand_meijerg`,
  `line_conditions`) and `sympy_extras.integrals.marichev`
  (`mellin_integrate`, `integrate_product`, `evaluate_quotient`, `tidy`,
  `checked_tidy`, `real_logarithms`, `polar_elliptic`, `polar_lowergamma`,
  `right_half_plane_powers`, `bessel_k_forms`, `exponential_form`,
  `reduce_positive_powers`) take and return core expressions, the native
  `GammaQuotient`, `Product` and `ConditionalValue`, and import no SymPy:
  the expansions by the native `hyperexpand`, the logarithmic case by the
  native limits, the simplifications by the native `simplify`,
  `gammasimp`, `factor`, `unpolarify`, `expand_func` and `refine`, the
  decisions by the native `ask`. `MeijerG.as_sympy` is `MeijerG.as_expr`
  on the core. The old API on SymPy objects is in the faces
  `sympy_extras.integrals.slater_sympy` and
  `sympy_extras.integrals.marichev_sympy` (`MeijerG` with
  `to_core`/`from_core`), which `definite`, `laplace`, `algebraic`,
  `series`, `reduction`, `telescoping`, `dfinite` and the tests use. New:
  `marichev.projected_sums`, the polar numbers in the terms of sums
  replaced by their projections, which `tidy` applies before
  `unpolarify` (the value of `exp(-x)*cos(2*x)*besselj(0, x)` over
  `(0, oo)`, where the native `hyperexpand` writes
  `1/sqrt(1 - polar_lift(w))`, was refused), and `marichev.real_constant`,
  a constant written with `I` or roots of `-1` in real terms when that
  removes them (`3 - log(2) - sqrt(3)*pi/3` for `cbrt(x)/(1 + x)` over
  `(0, 1)`); the value of `exp(-2*x)*cos(x)*besselj(0, x)` over
  `(0, oo)` in README and `docs/integrals.md` now comes from the
  Marichev–Adamchik method in another real form (SymPy's `hyperexpand` of
  its `1F0` used to time out). Fixed in
  `sympy_extras.functions.special.hyper.hyper`: the argument is
  unpolarified where the series is single valued, as SymPy's
  `hyper.eval` does. Fixed in
  `sympy_extras.simplify.hyperexpand`: the symbolic formulas were
  instantiated without evaluation (the core's `xreplace`), so that no
  origin was found for `2F1(nu/2 + 1/2, nu/2 + 1; nu + 1; z)` and the
  like, which SymPy expands.
- The linear systems `Y' = A Y + b` are native (**breaking**):
  `sympy_extras.solvers.linear_systems` (`CyclicReduction`,
  `cyclic_reduction`, `cyclic_vector`, `system_to_scalar`,
  `rational_system_solutions`, `hyperexponential_system_solutions`,
  `dsolve_system`, `LinearSystemSolution`, `dsolve_linear_system`) takes
  and returns the `ExprMatrix` of core expressions and the native
  `LinearOperator`, and imports no SymPy: the scalar equations go to the
  native `linear_ode` and `factorization` solvers, the Krylov rows of the
  cyclic vectors, their inverse and the scalar equation are computed in
  the native field of rational functions (`SparseFractionField`; the
  normal forms by the native `cancel` otherwise), Barkatou's bounds use
  the native `factor_list`, `resultant`, `roots` and null spaces (the
  limits at infinity of rational functions read from the leading
  coefficients instead of SymPy's `limit`), the determinants are the
  native Berkowitz ones, the checks and the final forms the native
  `simplify`, and a constant system whose scalar equation is not solved
  gets the columns of the native matrix exponential (Putzer,
  `dae.matrix_exponential`) before SymPy's `linodesolve`. SymPy's
  `integrate` (Liouville's formula and the quadratures of variation of
  constants, `kovacic_sympy.integrate_of_core`/`integral_of_core`), its
  rational integrator with `RootSum` (the new
  `linear_systems_sympy.rational_integral_of_core`) and `linodesolve`
  (the new `linear_systems_sympy.linodesolve_of_core`) are called through
  the face. The old API on SymPy matrices moves to the new face
  `sympy_extras.solvers.linear_systems_sympy` (`CyclicReduction` and
  `LinearSystemSolution` with SymPy matrices), which the tests, the
  benchmarks and the docs use. `linear_ode._solve_operator` imports
  `kovacic_sympy` only for first order equations, so that the scalar
  equations of higher order solved without quadratures load no SymPy.
  Fixed on the way: at a pole of order two or more whose `det N` is
  identically zero (a singular `A`, and every augmented system of an
  inhomogeneous one) the multiplicity of the zero polynomial came out 0
  and was taken for an invertible leading matrix, so that no rational
  solution was returned (`Y' = [[1, 1], [1, 1]] Y/x**2` lost `(1, -1)`)
  and the rational particular solutions at such poles were never found
  (variation of constants gave another one, with its integrals). Every
  other recorded call gives the same result as before (see the commit
  message for the comparison).
- The Darboux polynomials and the Prelle–Singer procedure are native
  (**breaking**): `sympy_extras.solvers.darboux` (`darboux_polynomials`,
  `exponential_factors`, `darboux_integrating_factor`,
  `darboux_first_integral`, `prelle_singer`, `vector_field`,
  `DarbouxPolynomial`, `ExponentialFactor`, `DarbouxIntegral`) takes and
  returns the expressions, functions and symbols of the core and imports
  no SymPy: the field is a typed sparse polynomial over `QQ`, a number
  field `QQ(alpha)` (`AlgebraicField`, of a primitive element of the
  radicals, `I` and the `extension` among the coefficients) or `QQ(a, b,
  ...)` (`SparseFractionField`, with the transcendental constants such as
  `pi` as parameters, as SymPy's `Poly` takes them); the factorisations are Wang's (the parameters
  as further variables) and Trager's, the leaf systems go to the native
  Gröbner bases and FGLM, the linear algebra to `sparse_echelon`, and the
  explicit solution to the native `solveset_rational` and `simplify`.
  The quadratures of an integrating factor still go through SymPy's
  `integrate` (`kovacic_sympy.integrate_of_core`). The old API on SymPy
  objects is in the new face `sympy_extras.solvers.darboux_sympy` (the
  same results on the tests, the doctests and 275 calls on 63 fields,
  three to four times faster); `solvers.first_order`, the fuzz driver and the
  documentation use it. Fixed on the way: Kamke 1.23 `y' = b - a y**2`
  made `darboux_polynomials` and `darboux_integrating_factor` raise
  `ValueError("0**0")` from SymPy's `PolyElement.evaluate` over `ZZ(a,
  b)` (sympy-extras#25); they give `y**2 - b/a` and `1/(y**2 - b/a)`.
  Coefficients with both parameters and algebraic numbers are refused
  with a `ValueError`, as before.
- The first order solvers and the Abel equations are native
  (**breaking**): `sympy_extras.solvers.first_order` (`riccati_ode`,
  `chini_ode`, `abel_ode`, `lagrange_ode`, `dsolve_first_order`) and
  `sympy_extras.solvers.abel` (`abel_coefficients`, `abel_invariants`,
  `constant_invariant`, `abel_equivalence`, `particular_solution`,
  `air_solution`, `abel_by_invariants`, `AbelInvariants`,
  `AbelTransformation`, `REPRESENTATIVES`) take and return the
  expressions, functions and symbols of the core and import no SymPy: the
  coefficients (read from the expanded terms, SymPy's domain `EX` not
  being ported), the cancellations, `factor`, `together`, `powdenest`,
  `real_root`, `simplify`, the gcd of the equivalence (`UPoly`), the
  linearised Riccati equations (the native `special_solutions` and
  `dsolve_linear`) and the cases of the isolated parameter values are
  native, and so is the numerical check of an implicit relation (a
  secant method in mpmath at 30 digits in place of SymPy's `nsolve`).
  SymPy's `integrate` (`first_order_sympy.integrate_of_core`,
  `kovacic_sympy.integrate_of_core`), its `dsolve` of the linear
  equation of a Lagrange equation and of an inverse Riccati equation
  (`first_order_sympy.dsolve_of_core`), its `solve` of the undetermined
  coefficients of a particular solution and of a common factor of the
  equivalence (`factorization_sympy.solve_of_core`,
  `charpit_sympy.solve_of_core`) and the Prelle–Singer procedure of
  `solvers.darboux` (`prelle_singer_of_core`) are called through the
  faces at run time. The old API on SymPy objects is in the new faces
  `sympy_extras.solvers.first_order_sympy` and
  `sympy_extras.solvers.abel_sympy` (results compared on the tests, the
  doctests and 40 further first order equations; see the commit
  message); `solvers.ode`, `solvers.darboux` (its private helpers
  `_derivative_polynomial`, `_explicit_rhs` stay on SymPy in
  `first_order_sympy`), the tests, the benchmarks and the documentation
  use the faces.

- The Lie point symmetries and the similarity reductions are native
  (**breaking**): `sympy_extras.solvers.lie` (`JetSpace`, `Symmetry`,
  `symmetries`, `check_symmetry`, `infinitesimal_condition`,
  `determining_equations`, `determining_system`, `symmetry_janet_basis`,
  and the new `leading_derivatives`) and `sympy_extras.solvers.pde`
  (`pde_symmetries`, `similarity_reduction`, `pdsolve_lie`, `Reduction`,
  and the new `check_pde_solution`) take and return the expressions,
  functions and symbols of the core and import no SymPy: the linear
  system of the ansatz is solved over `QQ` or the field of rational
  functions of the parameters (`SparseFractionField`, the constants
  outside it such as `sqrt(2)` taken as generic symbols), the
  determining system goes to the native Janet basis of
  `sympy_extras.polys.differential` (no longer through
  `polys.differential_sympy`), a quadratic leading derivative is solved
  by the native `roots_quadratic`, the reduced equations are normalised
  by the native `factor_list`, and the solutions of `pdsolve_lie` are
  checked by substitution with the native `simplify` (no longer SymPy's
  `checkpdesol`). The old API on SymPy objects is in the new faces
  `sympy_extras.solvers.lie_sympy` and `sympy_extras.solvers.pde_sympy`
  (same results on the tests, the doctests and 34 further equations);
  SymPy's `dsolve` (`dsolve_of_core`) and `solve` for the equations not
  linear in the unknown (`pde_sympy.solve_of_core`; `lie` uses
  `charpit_sympy.solve_of_core` for a leading derivative which is
  neither linear nor quadratic) are called through them. `solvers.ode`,
  `solvers.second_order`, the benchmarks and the documentation use the
  faces.

- The transcendental equations and the inequalities in one variable are
  native (**breaking**): `sympy_extras.solvers.transcendental`
  (`solve_transcendental`, `polynomialize`, `Reduction`) takes and
  returns the formulas, symbols and sets of the core and imports no
  SymPy: the kernels, the functional relations, the clearing of the
  denominators (the coefficients read from the expanded terms, SymPy's
  domain `EX` not being ported), the inverse images and the polynomial
  formulas with rational coefficients (the native CAD and radical forms)
  are native, and so are the relations linear in the unknown with real
  coefficients which SymPy's `solveset` solved when no solver is given.
  SymPy's `solveset` of the other ones (`solveset_of_core`), the Lambert
  W candidates of SymPy's `solve` (`solve_of_core`) and the reliable
  numerical values of `sympy_extras._numeric` (`reliable_form_of_core`,
  `reliable_value_of_core`) are called through the new face
  `sympy_extras.solvers.transcendental_sympy`, which keeps the old API
  on SymPy objects (`solve_transcendental`, `polynomialize`, `Reduction`
  with SymPy attributes); the tests use it. The native
  `sympy_extras.assumptions.solve` calls `solve_transcendental`
  directly, and `solve_sympy.solve_transcendental_of_core` is removed.
  `sympy_extras.solvers.inequalities.solve_inequality` imports no SymPy
  either: a relational rational in the variable with rational
  coefficients is solved by the CAD (SymPy's
  `reduce_rational_inequalities`, the same relational), the others go
  through `sympy_extras.solvers.inequalities_sympy.solve_inequality_of_core`
  at run time. Fixed on the way: a linear relational whose denominators
  vanish somewhere (`x < x*(2/x - 1)`) came back without SymPy's
  condition on them (`x < 1` for `(x < 1) & Ne(x, 0)`). Every recorded
  call gives the same result as before (see the commit message for the
  comparison).
- The linear ODE solvers are native (**breaking**):
  `sympy_extras.solvers.linear_ode` (`LinearOperator`,
  `polynomial_solutions`, `rational_solutions`,
  `hyperexponential_solutions`, `hyperexponential_search`,
  `reduce_order_linear`, `dsolve_linear`, `gcrd`, `lclm`,
  `log_derivative`), `sympy_extras.solvers.factorization`
  (`factor_operator`, `right_factor`, `left_factor`,
  `OperatorFactorization`, `variation_of_parameters`, `solve_factored`),
  `sympy_extras.solvers.irregular` (`Place`, `irregular_places`,
  `local_exponential_parts`, `finite_exponential_parts`,
  `conjugate_sum`) and `sympy_extras.solvers.special`
  (`special_solutions`, `bessel_solutions`, `whittaker_solutions`,
  `hypergeometric_solutions`, `whittaker_m`) take and return the
  expressions, functions and symbols of the core and import no SymPy.
  The polynomials in one variable are the new `linear_ode.UPoly`
  (coefficients any constant expressions, normalised by the native
  `cancel`; the native `factor_list`, `gcd`, `resultant` and `roots`
  with the coefficients the typed `Poly` refuses taken as generators),
  the linear algebra the native field of rational functions
  (`SparseFractionField`: null spaces, the inverse of Beke's cyclic
  matrix) with Gaussian elimination on expressions as the fallback, the
  determinants those of `_special_values`, the number fields of the
  irregular points `polys.domains.AlgebraicField` with Trager's
  factorisation (the root `alpha` of a place of degree more than one is
  a symbol, the generator of the field; `irregular_places` returns
  `UPoly`), the integral of an exponential part the conjugate sum of
  `-r/((m - 1) (x - alpha)**(m - 1))` instead of SymPy's
  `ratint_ratpart`, the integrals of the polynomial exponential parts
  term by term, the special functions those of
  `sympy_extras.functions`. `LinearOperator.coefficients` and
  `OperatorFactorization.factors`/`irreducible` are tuples on the core.
  SymPy's `integrate` (`kovacic_sympy.integrate_of_core`,
  `integral_of_core`), `dsolve` (the new
  `linear_ode_sympy.dsolve_of_core`) and `solve` on the
  Grassmann–Plücker relations of Beke's method (the new
  `factorization_sympy.solve_of_core`) are called through the faces. The
  old API on SymPy objects moves to the new faces
  `sympy_extras.solvers.linear_ode_sympy`, `factorization_sympy`,
  `irregular_sympy` and `special_sympy` (with the private helpers that
  `linear_systems` and the tests use: `_solve_operator`, `_nullspace`,
  `_indicial_at`, `_indicial_at_infinity`, `_quadrature`, ...), which
  `linear_systems`, `first_order`, the tests, the benchmarks, the README
  and the docs use. The wrapped SymPy expressions of the interop
  (`SymPyExprNode`) now differentiate through SymPy: the derivative of an
  unevaluated `Integral(f, x)` by `x` is `f` (it stayed
  `Derivative(Integral(f, x), x)`). Every recorded call of the tests and
  the doctests gives the same result on the faces except the form of
  some expanded `L(y)` and the order of two hyperexponential solutions,
  and so do 40 further equations (see the commit message).
- The Mellin transforms are native (**breaking**):
  `sympy_extras.integrals.mellin` (`GammaQuotient`, `MellinTransform`,
  `Kernel`, `KERNELS`, `Match`, `Product`, `mellin_kernel`,
  `mellin_transform`, `monomial`, `decompose_integrand`,
  `poles_separated`) takes and returns the expressions, functions and
  symbols of the core and imports no SymPy: the table on the core's
  `gamma`, `polygamma`, `zeta`, `dirichlet_eta`, `lerchphi`, the
  matching on the core's function classes, the scale conditions decided
  by the native `ask`. The old API on SymPy objects moves to the new face
  `sympy_extras.integrals.mellin_sympy` (the same classes as SymPy
  containers with `to_core`/`from_core`, the operations and functions
  running the native code; the entries of `KERNELS` are kept identical),
  which `slater`, `marichev`, `brackets`, `definite`, `laplace`,
  `periodic`, `contours`, `dirichlet`, `series`, `transformations`, the
  tests, the benchmarks, the README and the docs use. The products of two
  functions which are one kernel (two Bessel functions,
  `exp(-x)*besseli`, `erfc(x)*exp(x**2)`) are matched without
  placeholder expressions (`_CombinedBessel`, `_CombinedBesseli`,
  `_CombinedErfc` are gone) and come after the other kernels, as before.
  The core's derivatives of order 2 or more are not simplified as
  SymPy's are, so `mellin_transform` applies SymPy's
  `factor_terms(signsimp(...))` to the transform of `log(x)**n*f(x)`
  itself and the results keep SymPy's form.
- The radical table and the trigonometric integrator are native
  (**breaking**): `sympy_extras.integrals.radicals`
  (`quadratic_radical_antiderivative`,
  `euler_substitution_antiderivative`) and
  `sympy_extras.integrals.trigonometric` (`trigonometric_antiderivative`)
  take and return the expressions and symbols of the core and import no
  SymPy: the coefficients of the radicands are read off the expanded
  polynomial (any coefficients, as SymPy's `Poly` over `EX`), the real
  roots of an Euler substitution are the native `roots`, the products of
  sines and cosines the native `TR8`, the hyperbolic ones written in
  exponentials by hand (SymPy's `rewrite(exp)` forms), the checks the
  native `cancel`, `simplify` and `numerically_equal`, and the solution
  of a vanishing frequency the native `roots` with the roots which
  contradict the assumptions of the symbol left out (as SymPy's `solve`
  does). The rational functions which the Euler and Weierstrass
  substitutions and the integrations by parts leave go to the native
  `ratint` (`sympy_extras.integrals.risch.rationaltools`).
  The SymPy API with the same results is the new faces
  `sympy_extras.integrals.radicals_sympy` and
  `sympy_extras.integrals.trigonometric_sympy`, which `antiderivative`,
  `definite` and `indefinite` call.
- Kovacic's algorithm and the special values of the ODE solutions are
  native (**breaking**): `sympy_extras.solvers.kovacic`
  (`liouvillian_solution`, `dsolve_kovacic`, `normal_form`,
  `KovacicSolution`) and `sympy_extras.solvers._special_values`
  (`general_solution_cases`, `basis_cases`, `solution_cases`,
  `solution_jacobian`, `explicit_solution`, `as_zero`, and the new
  `ode_order`, `determinant`, `defined_equation`) take and return the
  expressions, functions and symbols of the core and import no SymPy:
  the poles are the native `roots` (the irrational numbers and the
  functions of the parameters in the coefficients taken as generators,
  as SymPy's `Poly` does), the Laurent parts of `sqrt(r)` the native
  series, the linear systems of the cases Gaussian elimination on
  expressions (`recurr._solve_linear`), the Jacobians SymPy's
  determinant formulas and Berkowitz's algorithm, the simplifications the
  native `simplify`. SymPy's `integrate` (`integrate_of_core`,
  `integral_of_core` for the unevaluated integrals) and its rational
  Riccati solver (`riccati_of_core`) are called through the new face
  `sympy_extras.solvers.kovacic_sympy`, the candidate points of
  `sympy_extras._special_values.with_special_values` through
  `sympy_extras.solvers._special_values_sympy.special_values_of_core`.
  The old API on SymPy objects moves to these faces, which
  `linear_ode`, `factorization`, `special`, `ode`, `first_order`,
  `second_order`, the tests, the benchmarks, the README and the docs
  use. The second solution of case 2 comes from the conjugate root
  `phi - omega` (Vieta) instead of SymPy's `roots` of the quadratic, so
  its form may differ (`exp(-2*x*sqrt(1/x))` for
  `exp(-2*sqrt(x**3)/x)`); every other recorded call gives the same
  result (see the commit message for the comparison).
- Charpit's method and the differential-algebraic solver are native
  (**breaking**): `sympy_extras.solvers.charpit` (`complete_integral`,
  `check_complete_integral`) takes equations of the core and imports no
  SymPy (the equations polynomial in the unknown are solved by the native
  `roots`, in the order and with the simplification of SymPy's `solve`;
  sums of powers are integrated term by term; the checks use the native
  `simplify`); `sympy_extras.solvers.dae` (`dsolve_dae`,
  `core_nilpotent_decomposition`, `dae_index`, `dae_matrices`,
  `check_dae`, `DAESolution`) works on `ExprMatrix` of the core, with
  exact Gaussian elimination by the native `cancel` and a new
  `matrix_exponential` by Putzer's algorithm (eigenvalues by the native
  `roots`) instead of SymPy's `Matrix.exp`. What stays on SymPy is called
  at run time through the faces: `solve` for equations not polynomial in
  the unknown and `integrate` for integrands which are not sums of powers
  (`charpit_sympy.solve_of_core`, `charpit_sympy.antiderivative_of_core`),
  `integrate` of the particular solution of the regular part
  (`dae_sympy.integral_of_core`, SymPy's `Integral` when it finds none).
  The old API on SymPy objects moves to the faces
  `sympy_extras.solvers.charpit_sympy` and
  `sympy_extras.solvers.dae_sympy`, with the same results on 92 recorded
  calls (the tests, the doctests and about 50 more equations, matrices
  and systems); the benchmarks, the README and the docs use the faces.
  `dae_matrices` raises `ValueError` ("... is not linear in the functions
  and their first derivatives") instead of SymPy's `NonlinearError` (a
  subclass of `ValueError`) for nonlinear equations. The constant factor
  of an integrand stays out of the antiderivative, as in SymPy's
  `integrate`: SymPy's `solve` finds no root of `a*log(u) + log(u) - 1`.

- The Thue equation solver is native (**breaking**):
  `sympy_extras.solvers.thue_equation.thue` takes a form and generators
  (symbols or other expressions, as `Poly`) of the core and imports no
  SymPy (the norms are resultants of the typed
  `euclidtools`, the irreducibility test and the integer roots of
  `small_solutions` come from `factortools.dup_zz_factor`, de Weger's
  reduction solves its rational system by Gaussian elimination on
  `Fraction`s instead of SymPy's `Matrix.LUsolve`; the numerics stay on
  mpmath). The old API on SymPy objects moves to the face
  `sympy_extras.solvers.thue_equation_sympy` (`thue`, and the integer
  level `ThueEquation`, `units_of_order`, `elements_of_norm`,
  `short_vectors`, `lll`, `at_precision` re-exported), with the same
  results on 81 recorded calls (the tests, the doctests and 41 more
  equations: cubic, quartic and quintic forms, several right-hand sides,
  reducible forms, equations without solutions, the refusals); the
  benchmarks, the README and the docs use the face.
  `ThueEquation.small_solutions` now lists the roots for each `y` in
  increasing order (the same set); the errors of the native polynomials
  come out of the face as SymPy's `PolynomialError`.
- The last polynomial modules on SymPy are native (**breaking**): every
  module of `sympy_extras.polys` but `interop` and the SymPy faces
  (`*_sympy`) imports no SymPy (a test of `core/tests/test_independence.py`
  imports them all).
  - `polys.groebnerwalk`: `groebner_walk(G, ring, target, check, lift)`
    (both liftings), `extended_groebner`, `initial_form`, and the new
    `is_groebner` and `normal_form` on the typed `rings.PolyRing` over a
    field (moved from `polys.ideals`, which re-exports `groebner_walk`,
    `normal_form` and `initial_form`). The old API on SymPy's rings and
    orders moves to the face `polys.groebnerwalk_sympy`, computed by the
    native walk over `QQ`, `GF(p)`, `QQ<a>`, `QQ_I` and `QQ(t)`/`ZZ(t)`
    (`NotImplementedError` over the others, `EX`, `RR`); over a ring which
    is not a field it walks over the field of fractions and clears the
    denominators, as SymPy's `groebner` does: the old walk over `ZZ`
    returned `[]` for `(2*x**2 - 3*y, x*y - 4)` (and the cofactor lifting
    failed), now `[8*x - 3*y**2, 3*y**3 - 32]`.
  - `polys.orderings`: the typed orders (`MonomialOrder`, `lex`, `grlex`,
    `grevlex`, `WeightOrder`, `BlockOrder`, `elimination_order`,
    `as_order`), moved from `polys.rings` (which re-exports them); the
    SymPy `MonomialOrder` subclasses of the old module (for SymPy's
    `groebner`) move to `polys.orderings_sympy`.
  - `polys.hilbert`: `hilbert_numerator` returns a `DensePoly` over `ZZ`
    in a core symbol, `hilbert_series` a core expression, and the new
    `reduced_hilbert_series` the reduced numerator and the dimension; the
    SymPy `Poly` and expression move to `polys.hilbert_sympy`
    (`ideals_sympy` uses it).
  - `polys.subresultants`: `dup_psc(f, g, K)` over a typed domain (several
    variables: over a `PolynomialRing` or `SparsePolynomialRing` tower)
    and `psc(f, g)` on `rings.PolyRing`, whose coefficients are elements of
    the same ring free of the first generator; `dup_psc`, `dmp_psc` on
    SymPy's dense representation and `psc` on SymPy's rings (the native
    `psc` over `ZZ`, `QQ`, `GF(p)`) move to `polys.subresultants_sympy`.
  - `polys.polytools` imports no SymPy: `invert` of several generators
    raises `ValueError('univariate polynomial expected')` and of two
    rationals which are not both integers `NotInvertible` natively (what
    SymPy does); the calls to SymPy which remain (`invert` of numbers in
    `ZZ_I`, `RR`, `EX`; `cancel` over `CC`, `EX`, with generators over the
    other unported domains or with a generator which is not a factor;
    `factor` over `EX` and over `ZZ_I`, `QQ_I`, `RR` with generators) are
    `invert_of_core`, `cancel_of_core` and `factor_of_core` of the new
    `polys.polytools_sympy`, imported only when needed.

  On 520 recorded calls (the tests and doctests of these modules and 40
  more) the faces return what the old modules returned, except the walk
  over `ZZ` above; the native modules, inputs and outputs converted,
  return what the faces return on 1097 checks.
- The reliable numerical values and the conditions of the integrals are
  native (**breaking**): `sympy_extras._numeric` (`reliable_form`,
  `reliable_value`, and the new `reliable_complex`) and
  `sympy_extras.integrals.conditions` (`ConditionalValue`, `decide`,
  `canonical`, `real_form`, `positive`, `plain_symbols`, `symbol_facts`,
  `with_symbol_facts`, `sample_values`, `numerically_equal`,
  `numerical_verdict`, `combine`) take and return the objects of the core
  and import no SymPy: the values are computed with mpmath by the core,
  with the same rules (a part which is a rounding error is told by
  evaluations at 15, 30 and 60 more digits, an exact `0.0` of a sum whose
  terms are not zero is a suspect too, the value returned is refined at
  doubling precisions), and a hidden zero is proved by the core's
  `is_zero` or by the native minimal polynomial (SymPy's for a number
  with a wrapped foreign object such as `CRootOf`); the decisions use the
  native `ask`, `find_instance` and structure theorem. The old API on
  SymPy objects moves to the faces `sympy_extras._numeric_sympy` and
  `sympy_extras.integrals.conditions_sympy`, which the integrators written
  on SymPy (33 modules of `sympy_extras.integrals`, `solvers._special_values`,
  `solvers.transcendental`, `concrete.karr_sympy`) now import; the face's
  `ConditionalValue` is the same container on SymPy objects, with
  `to_core`/`from_core`. The package `sympy_extras.integrals` exports
  nothing any more (as `sympy_extras.solvers`), so that importing the
  native module does not load the integrators: `from sympy_extras.integrals
  import definite_integral` becomes `from sympy_extras.integrals.definite
  import definite_integral`, and so on for every name it exported. The
  native `ask`, `limits`, `solve`, the structure theorem and
  `concrete.creative` call the native functions, and the wrappers they
  went through are removed: `ask_sympy.sample_values_of_core`,
  `ask_sympy.reliable_complex_of_core`, `structure_sympy.sample_values_of_core`,
  `structure_sympy.reliable_value_of_core`, `limits_sympy.reliable_value_of_core`,
  `solve_sympy.reliable_value_of_core`, `karr_sympy.reliable_value_of_core`.
  On the 5765 distinct calls recorded from the tests of `integrals`
  (definite, regions, indefinite, marichev, laplace), of `assumptions`,
  of the structure theorem and from the doctests, and 570 more (hidden
  zeros, cuts, conditions), the face gives the old results except two
  values which are zero (an expression in `lerchphi` and `exp_polar`:
  `0.e-167` before, `4.9e-150 - 3.3e-150*I` now); `reliable_value` takes
  26 s instead of 66 s on them, `reliable_form` 6 s instead of 2 s, the
  others the same time or less.
  Fixed on the way: mpmath converts the integer denominator of a float
  such as `1e-1737200` in about a minute, so printing such a core `Float`,
  its numerical value and its conversion to SymPy were that slow; they now
  build the mpmath number from the mantissa and the exponent
  (`core.numbers.fraction_to_mpf`). The core's `meijerg` had no numerical
  value with half-integer parameters (they went to mpmath as complex
  numbers, which its pole test compares with integers).

- The differential algebra is native (**breaking**):
  `sympy_extras.polys.differential` (`DifferentialRing`,
  `DifferentialPolynomial`, `janet_basis`, `JanetBasis`,
  `janet_multiplicative_variables`, `rosenfeld_groebner`,
  `RadicalDifferentialIdeal`, `RegularDifferentialSystem`) takes and
  returns the functions, derivatives, expressions, equalities and symbols
  of the core and imports no SymPy. The coefficients of
  `DifferentialRing.terms` are elements of the typed field `QQ(p, x)`
  (`SparseFractionField`) and those of a `DifferentialPolynomial` elements
  of the typed `ZZ[p, x]` (`IntegerPolynomialRing`), with SymPy's gcd and
  canonical fractions; the saturations are native `Ideal`s, the
  `regular_chains()` native `RegularChain`s and the factors those of the
  typed `polytools.factor_list`. The old API on SymPy objects moves to the
  face `sympy_extras.polys.differential_sympy` (SymPy's `QQ(p, x)` and
  `ZZ[p, x]` coefficients, the chains of `regularchains_sympy`), with the
  same results on 1519 recorded values of the tests, the doctests, the
  callers' tests and 40 more calls; `solvers.lie` uses the face. API
  changes: the attribute `RegularDifferentialSystem._symbols` is now
  `symbols` (a `JetSymbols`), `DifferentialRing` gains `symbols`,
  `terms_of`, `field_element`, `integer_expr` and `coefficient_expr`, and
  the face's ring the conversions `integer_in`/`integer_out`,
  `field_in`/`field_out`. Floats in the equations are refused (SymPy's
  `QQ(p, x)` converted them to rationals). The products and exact
  quotients of the large coefficients go through `ring.integer_product`
  and `ring.integer_quotient` (Python integers directly), and
  `rings.PolyElement.div` updates its remainder and quotients in place
  (the same terms in the same order): the dense Janet basis of the tests
  which took 10 s on SymPy takes 8.5 s.
- The Puiseux expansions and the function fields of algebraic curves are
  native (**breaking**): `sympy_extras.polys.puiseux` (`puiseux_expansions`,
  `expansions_in_field`, `adjoin_root`, `PuiseuxExpansion`,
  `LaurentSeries`, `Embedding`, `field_of`, `minimal_polynomial_of`,
  `in_subfield`) works on core expressions and the typed number fields
  (`AlgebraicField`; the rationals are `RATIONALS`, of degree one; the
  curves are dictionaries `{i: {k: coefficient of x**k y**i}}`;
  `minimal_polynomial_of` returns the monic coefficients; the new
  `field_from_polynomial`, `factor_over`, `curve_from_expr`,
  `PuiseuxExpansion.evaluate_expr`), and `sympy_extras.polys.functionfields`
  (`FunctionField[T]`, `Element[T]`, `function_field(F, x, y, K)`,
  `integral_basis`) is generic in its field of constants (`QQ`, a number
  field, `SparseFractionField` of the parameters); neither imports SymPy.
  The old API on SymPy objects moves to the faces
  `sympy_extras.polys.puiseux_sympy` and
  `sympy_extras.polys.functionfields_sympy` (same results on the recorded
  calls of the tests, the integrals on curves and 40 more curves, except
  the choice between `t` and `-t` in some branches, now SymPy's as before),
  which `sympy_extras.integrals.curves` calls. A new number field is named
  natively by the largest real root of its minimal polynomial
  (`IndexedRoot`, radicals for quadratic and binomial polynomials, the
  symbol `theta` for a field with no real generator and no radicals); the
  face gives SymPy's `QQ.algebraic_field(rootof(N, k, radicals=True))` as
  before. Fixed on the way: the inverse of a basis was cached by the
  identity of the list, so that a basis changed in place, or a new list at
  the address of a freed one (the loop of Trager's algorithm), got a stale
  inverse (the occasional `ValueError: 1/(6*x + 6) is not a polynomial` of
  `test_bases_are_maximal_by_puiseux_expansions` in a full run); and the
  integral basis of a curve with parameters such as `y**3 - a*x**2` no
  longer fails on SymPy's conversion of constants into `QQ(a)(x)`.

- The decompositions of ideals and the rational univariate representation
  are native (**breaking**): `sympy_extras.polys.idealdecomposition`
  (`radical`, `equidimensional_parts`, `minimal_primes`,
  `primary_decomposition`, `associated_primes`, `is_primary`,
  `independent_set`) takes and returns the native ideals of
  `sympy_extras.polys.ideals` (over `QQ`), with the native regular chains,
  F4 and the typed `polytools.Poly` factorisation, and
  `sympy_extras.polys.rur` (`rur`, `RationalUnivariateRepresentation`)
  takes native ideals or core expressions and returns `DensePoly`
  polynomials over `QQ` in `t`; neither imports SymPy. The old API on
  SymPy objects moves to the faces `sympy_extras.polys.idealdecomposition_sympy`
  and `sympy_extras.polys.rur_sympy` (same results on 704 recorded calls of
  the tests and doctests and 117 more). The native `Ideal` calls the
  decompositions directly and gains `Ideal.rur`; the run-time routes
  `radical_of_core`, `equidimensional_parts_of_core`,
  `minimal_primes_of_core`, `primary_decomposition_of_core`,
  `associated_primes_of_core` and `is_primary_of_core` of `ideals_sympy`
  are removed, and so is the quotient algebra `hermite_sympy._Algebra`
  which the old `rur` built on. One step stays on SymPy, at run time: the
  exact solutions of a representation (`CRootOf`,
  `rur_sympy.solutions_of_core`). `DensePoly.to_expr` and `from_expr` keep
  a `Dummy` generator (they wrote it as the `Symbol` of the same name).

- The modular Gröbner bases are native (**breaking**):
  `sympy_extras.polys.modulargroebner` (`modular_groebner`,
  `direct_groebner`, `groebner`, `rational_reconstruction`,
  `chinese_remainder`, `default_primes`, `ModularTrace`, and the new
  `homogeneous_order`) works on the typed `rings.PolyRing` over `QQ` and
  `ZZ` (the images over the typed `GF(p)`) and imports no SymPy;
  `direct_groebner` and `groebner` take any typed field. The old API on
  SymPy's ring elements, with the same results, is the face
  `sympy_extras.polys.modulargroebner_sympy` (SymPy's `groebner` for the
  other domains and the orders which are not global, as before): callers
  of `modulargroebner` with SymPy rings import from the face (the private
  `_HomogeneousOrder` is gone, `_image` takes variable names and one
  typed order). New `sympy_extras.polys.buchberger` (`buchberger`,
  `s_polynomial`): a typed port of SymPy's Buchberger algorithm, which
  `settings.groebner_algorithm = 'buchberger'` now selects everywhere,
  the images of the modular algorithm included (with these images the
  modular bases of Katsura-4/5, cyclic-5 and random dense systems took
  1.3 to 4.2 times less CPU time than with SymPy's; with the default F4
  images the times are unchanged). The native `polys.ideals.groebner` calls
  the native dispatcher: `modular_groebner_of_core` and
  `direct_groebner_of_core` are removed from `polys.ideals_sympy`, the
  modular algorithm now also serves the typed orders without a SymPy
  counterpart (weight orders), and with `'buchberger'` the modular
  algorithm takes over after `settings.groebner_direct_time` as it does
  with F4.
- The regular chains and the cases of systems with parameters are native
  (**breaking**): `sympy_extras.polys.regularchains` (`RegularChain`,
  `triangularize`, `regular_gcd`, and the modules `recursive` and
  `operations`) and `sympy_extras.solvers.parametric` (`parametric_cases`,
  `ParametricCase`) take and return the expressions, equalities, symbols,
  Booleans and sets of the core and import no SymPy. The polynomials are
  the native `rings.PolyElement` over `ZZ` (the gcds of
  `IntegerPolynomialRing`, Wang's `multifactor.zz_factor`); SymPy's
  `PolyElement.prem` and `PolyElement.subresultants`, behind the
  subresultant chains, and `Poly.nroots`, behind `numerical_solutions`
  (on mpmath), are ported. `RegularChain.saturated_ideal` is a native
  `ideals.Ideal` over `QQ`, `ParametricCase.solutions` a native
  `PointSet`. One step stays on SymPy and goes through it at run time: the
  exact solutions of a chain without free variables (`RegularChain.solutions`,
  SymPy's `CRootOf`), whose module `regularchains.solutions` moved to the
  face as `regularchains_sympy.solutions`. The old SymPy API is in the new
  faces `sympy_extras.polys.regularchains_sympy` (`RegularChain`,
  `triangularize`, `regular_gcd`, `exact_solutions`) and
  `sympy_extras.solvers.parametric_sympy` (`parametric_cases`,
  `ParametricCase`); **import them instead of `regularchains` and
  `solvers.parametric`** for SymPy objects. `idealdecomposition` and
  `differential.rosenfeld_groebner` use the face. The native
  `assumptions.solve` calls the native modules directly:
  `solve_sympy.triangularize_of_core` and
  `solve_sympy.parametric_cases_of_core` are removed, and so are
  `assumptions.solve.TriangularChain` and `assumptions.solve.ParametricCase`
  (the native `RegularChain` and `parametric.ParametricCase` take their
  place). The results are those of the old modules on every call made by
  the tests, the doctests and 143 more (1076 calls), in the same time (9.3 s
  for their 360 decompositions); `numerical_solutions` is three times
  faster. The heuristic gcd of `heuristicgcd` evaluates its univariate
  polynomials by Horner's scheme and its multivariate ones with the
  powers computed once (it computed each power of the evaluation point
  again: 2.4 s of the 8 s of the decomposition of a parametric quartic).
- Hermite's root counting and the comprehensive Gröbner systems are native
  (**breaking**): `sympy_extras.polys.hermite` (`count_real_solutions`,
  `count_complex_solutions`, `tarski_query`, `real_sign_counts`,
  `sign_determination`, `hermite_matrix`, `decide_zero_dimensional`) and
  `sympy_extras.polys.comprehensive` (`comprehensive_groebner_system`,
  `exists_complex`, `complex_quantifier_elimination`, `reduce_complex`,
  `Branch`) take and return the expressions, symbols and formulas of the
  core and the native ideals of `sympy_extras.polys.ideals` over `QQ`,
  compute with Python fractions and F4, and import no SymPy.
  `hermite_matrix` gives an `ExprMatrix`, a native `Branch` holds tuples,
  and a system with coefficients that are not rational raises
  `ValueError` (the face keeps `NotImplementedError`). The old SymPy API
  is in the new faces `hermite_sympy` (also the quotient algebra with
  vectors over SymPy's `QQ` on which `rur` builds) and
  `comprehensive_sympy`, with the same results on every call of the tests,
  the doctests and the assumptions; **import them instead of `hermite` and
  `comprehensive`** for SymPy objects. The native `satisfiable` (the proof
  that a zero-dimensional system has no real solution, now under a native
  time limit) and `resolve(..., domain=Complexes)` call them directly: the
  functions `decide_zero_dimensional_of_core` (`sat_sympy`),
  `complex_quantifier_elimination_of_core` and `reduce_complex_of_core`
  (`resolve_sympy`) are removed.
- The top layer of the cylindrical algebraic decomposition is native
  (**breaking**): `sympy_extras.polys.cad.qe` (`quantifier_elimination`,
  `decide`, `sample_points`, `solution_set`, `truth_tables`) and
  `sympy_extras.polys.cad.cylindrical` (`cylindrical_formula`,
  `cylindrical_set`, `cylindrical_cases`) take and return the formulas,
  expressions, symbols and sets of the core, run on the native lifting and
  import no SymPy (the prime implicants and the minimum covers of the
  solution formulas were already the package's own). Their real algebraic
  numbers are rational numbers and nodes of the new
  `sympy_extras.polys.cad.indexedroot`: `IndexedRoot(f, t, k)`, the `k`-th
  distinct real root of `f` in the bound variable `t`, is an immutable node
  of the core (it was a SymPy `Function`), with the evaluating function
  `indexed_root` (the bound variable made the dummy of its name, rational
  coefficients giving a number), `real_root` (an `Algebraic` as the node of
  its minimal polynomial, SymPy's `CRootOf`), `real_number` (the same in
  radicals when `roots.radical_form` allows) and `algebraic_of`; the root
  with rational coefficients evaluates exactly, compares, has signs, has
  `polynomial_root` (so `radical_form` and `in_radicals` take it), and
  `interop` converts it to `CRootOf` and the root functions to the SymPy
  `IndexedRoot` both ways. The old SymPy API is in the new faces
  `qe_sympy`, `cylindrical_sympy` (with `_compile` for the region
  integrals) and `indexedroot_sympy` (the SymPy `IndexedRoot`); **import
  them instead of `qe` and `cylindrical`** for SymPy objects. One result
  differs: a bound of a cylindrical description which is a root of a
  binomial whose `CRootOf` SymPy scales (`3*CRootOf(4*x**3 - 1, 0)`) is now
  written in radicals (`3*2**(1/3)/2`), as the other roots of binomials
  were. The native `sat` (`satisfiable`, `find_instance`), `solve`,
  `resolve`, `ask` and `analysis.domain_of` call the native CAD directly:
  `sat_sympy.sample_points_of_core` and `.solution_set_of_core`,
  `solve_sympy.solution_set_of_core`, `.cylindrical_set_of_core`,
  `.cylindrical_formula_of_core` and `.cylindrical_cases_of_core`,
  `resolve_sympy.quantifier_elimination_of_core`,
  `ask_sympy.truth_tables_of_core` and `analysis_sympy.solution_set_of_core`
  are gone; the floor and the comparison of the real roots of the CAD in
  `sat` are native (`floor_of_core` and `compare_real_of_core` stay for
  SymPy's `CRootOf`), and `domain_of` intersects natively, with SymPy's
  intersection (`intersection_of_core`) when the core does not compare
  the ends.
- `sympy_extras.polys.virtual_substitution` is native (**breaking**: core
  expressions, symbols and Booleans in and out, prefixes of core symbols;
  it imports no SymPy). The coefficients in the eliminated variable come
  from the native `Poly` (with the expression coefficients of its
  decomposition for the domains it does not port, `QQ(a)` and `EX`), the
  normal form of the relations from the native `assumptions.facts`; it
  holds the port of SymPy's `to_nnf` (now public, `to_nnf`) and
  `with_sides`, which `solvers.integers` imports from it (and still
  exports). SymPy's `simplify_logic` of a compound result is called at
  run time through `virtual_substitution_sympy.simplify_logic_of_core`
  (which `integers_sympy` re-exports); a result which is a truth value or
  a single relation does not go through SymPy. The new face
  `sympy_extras.polys.virtual_substitution_sympy` keeps the old API on
  SymPy objects; **import it instead of the old module**: `from
  sympy_extras.polys.virtual_substitution_sympy import eliminate_linear`.
  The native `resolve` and `ask` call the native functions directly:
  `assumptions.resolve_sympy.virtual_substitution_elimination_of_core`,
  `resolve_sympy.with_sides_of_core`, `assumptions.ask_sympy.is_linear_in_of_core`
  and `ask_sympy.linear_quantifier_elimination_of_core` are removed. The
  tests, docs and benchmarks use the face. The same results as before
  (`srepr`) through the face, and natively (inputs and outputs converted
  by `interop`), on 120 calls: the doctests, the tests of the module, the
  `resolve` calls reaching it and 65 linear and quadratic eliminations
  with parameters.
- The bottom layer of the cylindrical algebraic decomposition is native
  (**breaking**): `sympy_extras.polys.cad.projection`, `.samplepoints` and
  `.lifting` work on the typed `Poly` of `polys.polytools` in symbols of the
  core and import no SymPy. The sample points are real
  `qqbar.Algebraic` numbers (minimal polynomial and isolating interval;
  `compare_real` tells two isolations of one number equal by a Sturm count),
  their fields the native `AlgebraicField` of a primitive element, the real
  roots over `QQ(theta)` come from the norm (`factortools.dup_ext_norm`) and
  Sturm sequences over the field, Hong's principal subresultant
  coefficients from the typed `dup_inner_subresultants` over
  `IntegerPolynomialRing`. Cells give their points as `Algebraic` numbers;
  `CADCell.factor_sign`, `lifting.factor_signs`, `projection.to_polys`,
  `PROJECTIONS`, `KEPT`, `samplepoints.floor_scaled`, `real_roots_of` are the
  public names of what was private. The new faces `projection_sympy`,
  `samplepoints_sympy` and `lifting_sympy` keep the old API on SymPy objects
  (`Poly`, `Rational`, `CRootOf`; the points are named `CRootOf(m, i)` of
  the minimal polynomial in the variable of the level, so that the printed
  variable of a root may differ, as it did with SymPy's cache) and are what
  `qe`, `cylindrical`, `integrals.regions` and the assumptions use; **import
  them instead of the old modules**. The face's `SamplePoint` has no
  `field` and `coords` (its `native` point has them), `lifting._merge_roots`
  is gone. **`sympy_extras.polys.cad` exports nothing**: import from
  `polys.cad.qe` (`quantifier_elimination`, `decide`, `sample_points`,
  `solution_set`, `truth_tables`), `polys.cad.cylindrical`
  (`cylindrical_formula`, `cylindrical_set`, `cylindrical_cases`,
  `IndexedRoot`), `polys.cad.lifting_sympy` (`cylindrical_algebraic_decomposition`,
  `CAD`, `CADCell`, `NotWellOriented`), `polys.cad.projection_sympy` and
  `polys.cad.samplepoints_sympy`. Native `Poly`: `discriminant` divides by
  the leading coefficient exactly (it raised when that coefficient was a
  polynomial in the other generators), `__eq__` and `__hash__` work on the
  representation (no expression is built), new `Poly.from_dict`, `rep`,
  `is_integral`; `qqbar.Algebraic.real_interval` and `refine_real`.
  `interop`: `subs` and `xreplace` no longer go into the polynomial of a
  wrapped `CRootOf` (its variable is bound; `(x + CRootOf(x**3 - x - 1,
  0)).subs(x, 1)` raised `GeneratorsNeeded`).
- `sympy_extras.polys.ideals` is native (**breaking**: it imports no SymPy;
  its `Ideal` takes core expressions or typed ring elements, core symbols,
  a required typed coefficient field `domain=` of
  `sympy_extras.polys.domains` and a typed order; bases are lists of
  `PolyElement`, univariate and minimal polynomials `DensePoly`,
  multiplication matrices lists of rows, `reduce` and `standard_monomials`
  core expressions; no `rur` method). Gröbner bases by F4 over every field
  (algebraic fields and fields of fractions went to SymPy's Buchberger
  before), FGLM and a native Gröbner walk (`groebner_walk`,
  `initial_form`: F4 on the initial forms, lifting by normal forms) for
  `change_order`, a native `normal_form`, the Hilbert series by the new
  `sympy_extras.polys.bigatti` (`hilbert_numerator_coefficients`,
  `minimal_generators`, also used by `polys.hilbert`), the minimal
  polynomial by an incremental Krylov elimination, `separating_forms` on
  core symbols and `separating_coefficients`. `sympy_extras.polys.rings`
  gains `as_order`, `WeightOrder`, `BlockOrder` and `elimination_order`
  (named as the orders of `polys.orderings`). What is not native is called
  at run time through the new face `sympy_extras.polys.ideals_sympy` (the
  `*_of_core` functions): `modular_groebner_of_core` (over `QQ`, when F4
  has not finished within `settings.groebner_direct_time`),
  `direct_groebner_of_core` (`settings.groebner_algorithm = 'buchberger'`),
  and `radical_of_core`, `equidimensional_parts_of_core`,
  `minimal_primes_of_core`, `primary_decomposition_of_core`,
  `associated_primes_of_core`, `is_primary_of_core` (the decompositions of
  `idealdecomposition` through regular chains). The face keeps the old API
  on SymPy objects (domain inference with `extension=True`, `Poly` bases,
  SymPy rings in `ring()` and `_basis()`, matrices, `rur`, the
  decompositions; an explicit `domain=ZZ` now becomes `QQ` as an inferred
  one did); **import it instead of the old module**: `from
  sympy_extras.polys.ideals_sympy import Ideal, separating_forms,
  hilbert_numerator`. `hermite`, `rur`, `comprehensive`,
  `idealdecomposition`, `regularchains`, `differential.rosenfeld_groebner`,
  the tests, docs and the in-repository benchmarks use the face. The same
  results as before through the face on 8037 recorded calls (the doctests
  and tests of `ideals`, `hermite`, `rur`, `comprehensive`,
  `idealdecomposition`, the primary decomposition, `regularchains`,
  `rosenfeld_groebner` and `solvers.parametric`, and 50 more over `GF(7)`,
  `QQ(sqrt 2)`, `QQ_I`, `QQ(a)`, weight and block orders, Katsura-4,
  cyclic-4 and cyclic-5), and the same results natively (inputs and
  outputs converted by `interop`) on all of them but the three `rur`
  calls; replaying them took 26.6 s through the face against 31.2 s
  before (`change_order` 3.1 s to 0.6 s, saturations, quotients and
  intersections about twice as fast).
- `sympy_extras.solvers.isolation`, `sympy_extras.solvers.integers` and
  `sympy_extras.polys.roots` are native (**breaking**: core expressions,
  symbols, Booleans and sets in and out; they import no SymPy). The
  isolation runs on the native `analysis` and `intervals` (signs, limits,
  zeros of rational functions), the native `Poly`, `preprocess_roots` and
  Sturm counts (the real roots of a polynomial in radicals as SymPy's
  `real_roots` writes them); its `TranscendentalRoot` is a node of the core
  (immutable, `refined(k)` instead of `refine(k)`, `lower_fraction`,
  `upper_fraction`, `approximation(prec)`; a number for `is_number`
  through the new hook `Expr._is_number_node`). The Diophantine systems
  use the native `Poly`; Cooper's algorithm the core's Booleans with a
  port of SymPy's `to_nnf` and a native `with_sides`. The radical forms
  use the native `polyroots` and recognise SymPy's `CRootOf` wrapped in
  the core. What is not ported is called at run time through the new
  faces (`*_of_core`): `isolation_sympy.real_roots_of_core` (SymPy's
  `real_roots`, for the factors needing `CRootOf`),
  `isolation_sympy.continuous_on_of_core` (`continuous_domain` of a
  function which is not rational), `integers_sympy.simplify_logic_of_core`
  and `roots_sympy.roots_of_core` (SymPy's `roots` over `EX`). The faces
  `isolation_sympy`, `integers_sympy` and `roots_sympy` keep the old API on
  SymPy objects (`isolation_sympy.TranscendentalRoot` is the SymPy
  expression, which `interop` converts to and from the native node);
  **import them instead of the old modules**: `from
  sympy_extras.solvers.isolation_sympy import isolate_real_roots`. The
  native `solve` calls the three modules directly and the native `resolve`
  calls the native `is_presburger` and `presburger_quantifier_elimination`:
  `assumptions.solve_sympy.isolate_real_roots_of_core`,
  `point_between_of_core`, `compare_points_of_core`,
  `linear_system_of_core`, `linear_diophantine_system_of_core`,
  `minimal_nonnegative_solutions_of_core`, `in_radicals_of_core`,
  `assumptions.resolve_sympy.is_presburger_of_core` and
  `presburger_quantifier_elimination_of_core` are removed. The CAD,
  `regularchains.solutions`, `solvers.transcendental`, the tests, docs and
  benchmarks use the faces. The same results as before through the faces
  on 134 calls and on the calls of the doctests and of the tests of the
  three modules and of `solve`, and the same results natively (converted
  by `interop`) on the 134 calls; the forms of Cooper's results which
  differ come from SymPy's `simplify_logic`, which depends on the hash
  seed.
- `sympy_extras.simplify.structure` (the structure theorem: `ElementaryTower`,
  `canonical_form`, `is_zero`, `equal`) is native (**breaking**: core
  expressions and Booleans in and out; it imports no SymPy). The number
  field is the native `AlgebraicField` of a primitive element
  (`qqbar.primitive_element`), numbers are placed in it exactly
  (`qqbar.Algebraic`, a linear factor of the minimal polynomial over the
  field), the polynomials are the native sparse rings (`cancel` through
  `RationalPolynomialRing` over `QQ`), the multivariate factorisation over a
  number field is the new `polys.algebraicfactor` (Trager:
  `ext_factor_list`, `AlgebraicPolynomialRing`), the Smith normal form is
  `polys.lattice`'s, the PSLQ coordinates come from exact enclosures, and
  the signs from the native `ask`. Two steps go through the new face
  `simplify.structure_sympy` at run time: `sample_values_of_core`
  (`integrals.conditions.sample_values`) and `reliable_value_of_core`
  (`_numeric.reliable_value`). `structure_sympy` keeps the old API on SymPy
  objects; **import it instead of the old module**: `from
  sympy_extras.simplify.structure_sympy import is_zero, canonical_form,
  ElementaryTower`. Its `Element` wraps the native element (`.native`; no
  `num`/`den` on SymPy rings), its `Generator` shows `kind`, `expression`,
  `certified`, `index`, `source`, `argument`, `radicand`, `scale`,
  `eliminated` (no `symbol`), and the internals of the old tower
  (`ring`, `domain`, `_solve`, ...) are those of the native one; `as_rational`
  is gone. The native `Element.times` and `ElementaryTower.constant` take a
  `Fraction`. The native `ask` and `refine` call the native tower directly:
  `assumptions.ask_sympy.structure_zero_of_core` and
  `assumptions.refine_sympy.proved_simplification_of_core` are removed.
- `sympy_extras.assumptions.limits` is native (**breaking**: core
  expressions, symbols and Booleans in and out; the native `ask`,
  `facts`, `refine`, `sat`, `resolve`, the core's `limit`/`Limit`
  (Gruntz), `series` and `AccumBounds`, and the native `simplify`
  underneath; it imports no SymPy). What is not ported is called at run
  time through the new face `assumptions.limits_sympy` (the `*_of_core`
  functions): SymPy's `limit_seq` and `_numeric.reliable_value`.
  `limits_sympy.limit`, `limit_seq` and `series` keep the old API on
  SymPy objects; **import them instead of the old module**: `from
  sympy_extras.assumptions.limits_sympy import limit`. The integrals,
  `concrete.convergence`, the tests, README, docs and benchmarks use it.
  The same `srepr` as before through the face on 123 calls (the
  doctests, the calls of the tests of limits and 69 more with parametric
  signs, sequences and series), and natively with the inputs converted
  and the result converted back.
- The core's `expand` runs the `log` hint over the whole tree before
  distributing products, in SymPy's order: `log(a*(-1 - I))` with `a < 0`
  is `log(-a) + log(2)/2 + I*pi/4` (it became `log(-a - a*I)`), so
  `cancel` and the leading terms of sums of such logarithms simplify as
  SymPy's do. The core's Gruntz computes the mrv set of `hyper`,
  `meijerg` and the other functions which are not `Application`s (it
  raised `NotImplementedError`). Both left limits unevaluated or
  unsimplified through the native `assumptions.limits`, and broke
  `test_definite`'s binomial differentials and `test_regions`' merged
  cases.
- `functions.elementary.exponential.exp` of `oo` (or `-oo`) times a
  number evaluates as SymPy's: `zoo` when the real part of the number
  is positive and its imaginary part nonzero, `0` when it is negative,
  `nan` when it is zero (`exp(oo*sign(log(5/2) + I*pi))` stayed
  unevaluated, and the core's limit of `(-5/2)**x` at `oo` with it).
- `sympy_extras.assumptions.solve` is native (**breaking**: core
  expressions, Booleans, symbols and sets in and out, the native `ask`,
  `facts`, `refine` and `analysis` underneath; it imports no SymPy).
  Rational equations over the complex numbers with numerators of degree
  at most 3 are solved by the native `polys.rationalsolve.solveset_rational`
  (its quartics are written in another form than SymPy's), the families
  of a regular chain with the native `Poly`, `cancel` and `sqrt`, the
  candidates checked with the native `simplify`, `minimal_polynomial`
  and evaluation. What is not ported is called at run time through the
  new face `assumptions.solve_sympy` (the `*_of_core` functions): SymPy's
  `solveset`, `nonlinsolve`, `periodicity` and the intersections the
  core's sets do not evaluate, the CAD (`solution_set`,
  `cylindrical_set`, `cylindrical_formula`, `cylindrical_cases`) and
  `polys.roots.in_radicals`, `regularchains.triangularize` and
  `solvers.parametric.parametric_cases`, `solvers.transcendental`,
  `solvers.isolation`, `solvers.integers` (linear Diophantine systems)
  and `_numeric.reliable_value`. `solve_sympy.solve` keeps the old API
  on SymPy objects (also `_refuted` and `_clearly_not_real`); **import
  it instead of the old module**: `from
  sympy_extras.assumptions.solve_sympy import solve`. The integrals,
  `concrete.convergence`, the tests, README, docs and benchmarks use it.
  The same classes and `srepr` as before through the face on 189 calls
  (the doctests, the calls of the tests of solve and of the solvers, and
  68 more), and natively with the inputs converted and the result
  converted back.
- `sympy_extras.sets`: `ConditionSet`/`condition_set`
  (`sets.conditionset`), `ImageSet`/`image_set` (`sets.fancysets`; the
  function is its variables and an image which may be a tuple),
  `ProductSet`/`product_set` and `PointSet`/`point_set` (a finite set of
  tuples, SymPy's `FiniteSet` of `Tuple`), with their conversions;
  `interop.SymPySetNode` wraps the sets of SymPy not ported (`Range`,
  ...) as sets of the core (memberships, emptiness and bounds asked of
  SymPy), where `SymPyNode` did. `Union` and `Intersection` print their
  sets sorted as SymPy does.
- Fixed on the way: the order of the sets of an intersection raised
  `ValueError` for a finite set of complex numbers (their infimum; SymPy's
  key catches it); `from_sympy` gave `Reals` for SymPy's `Interval(-oo,
  oo)`, which equals it in SymPy (the cache is keyed by the class too).
- `sympy_extras.assumptions.sat` is native (**breaking**: `satisfiable`,
  `tautology` and `find_instance` take and return core Booleans,
  symbols, sets and expressions, and the module imports no SymPy). The
  propositional abstraction, the theory check of the literals, the
  search for integer points (the floor and the comparison of rational
  endpoints included) and the evaluation of the candidates run on the
  core, with the native `ask._facts`, `facts`, `quantifiers` and
  `resolve`. What is not ported is called at run time through the new
  face `assumptions.sat_sympy` (the `*_of_core` functions): SymPy's SAT
  solver on the abstraction, `facts_sympy.predicates_consistent`, the
  CAD's `sample_points` and `solution_set`, `hermite.decide_zero_dimensional`,
  and the floor and the comparison of `CRootOf` numbers. The face keeps
  the old API on SymPy objects (also `Model`, `Witness`,
  `_without_real_solution`); **import it instead of the old module**:
  `from sympy_extras.assumptions.sat_sympy import satisfiable`. `limits`,
  the integrals, `_special_values`, the tests, README, docs and
  benchmarks use it. The native `find_instance` takes `domain=None` (no
  domain) like the old one. The same printed results and classes as
  before through the face on 201 calls (the 20 doctest examples, 90
  calls of `test_sat` and 91 more), except where the old function
  already depended on the hash seed (which of two equivalent models
  SymPy's SAT solver enumerates first, 5 calls); through the native
  functions with converted inputs, the same printed values (the classes
  of the core differ: `Integer` for `0` and `1`, `Rational` for `1/2`,
  `CRootOf` wrapped as `SymPyExprNode`).
- `sympy_extras.assumptions.ask`, `sympy_extras.assumptions.refine` and
  `sympy_extras.assumptions.resolve` are native (**breaking**: core
  expressions, Booleans, sets and the native `Facts` in and out; none of
  them imports SymPy). `ask` asks the core's `ask` (which asks SymPy's,
  through the bridge, what it cannot answer), decides the reality of
  roots, logarithms and inverse functions, and calls the native
  `analysis.decide_relational` and `bounds.polynomial_abstraction`;
  `refine` and `simplify` abstract the symbols and subexpressions into
  dummies of the core and apply the core's automatic evaluation, its
  `refine` and the native `simplify`, `factor_list`, `posify`,
  `powsimp`, `powdenest`, `logcombine` and `expand_log`; `resolve` puts
  the formula in prenex form and simplifies the result under the
  assumptions natively. What is not ported is called at run time through
  the new faces: the CAD's `truth_tables` and `quantifier_elimination`,
  virtual substitution (`is_linear_in`, `linear_quantifier_elimination`,
  `virtual_substitution_elimination`, `with_sides`), Cooper's algorithm
  (`is_presburger`, `presburger_quantifier_elimination`), comprehensive
  Gröbner systems (`complex_quantifier_elimination`, `reduce_complex`),
  the structure theorem's `ElementaryTower` (the zero test of `ask`, the
  proofs of `simplify`), `integrals.conditions.sample_values` and
  `_numeric.reliable_value`, SymPy's `simplify` of a Boolean formula
  (`simplify_logic` and the rules of the relations) and SymPy's
  `factor_list` of a polynomial with coefficients which are not rational.
  The new faces `assumptions.ask_sympy`, `assumptions.refine_sympy` and
  `assumptions.resolve_sympy` keep the old API on SymPy objects (also the
  helpers `Assumptions`, `_facts`, `_evaluate`, `_evaluate_atom`,
  `_linear_ask`, `_clearly_not_zero`, `_Refiner`, `_refine_boolean`);
  **import them instead of the old modules**: `from
  sympy_extras.assumptions.ask_sympy import ask`, `refine` and `simplify`
  from `.refine_sympy`, `resolve` from `.resolve_sympy`. `sat`, `limits`,
  `solve`, the integrals, `concrete.convergence`, `simplify.structure`,
  the docs and the benchmarks use the faces. The face's `simplify` takes
  `ratio`, `rational`, `inverse` and `doit` as keyword arguments (no
  `measure` and no other keyword of SymPy's `simplify` any more). The
  same printed results and classes as before through the faces on 98
  extra calls, the 45 doctest examples and the 439 calls of the tests of
  the three modules; through the native functions with the inputs
  converted, the same printed results (the classes of the core differ:
  `Integer` for `0` and `1`, `Gt` for `StrictGreaterThan`, ...).
- Fixed in the core on the way: `sqrt(a)` of a symbol not known to be a
  number was not negative (`is_extended_negative` `False`); as in SymPy's
  `Pow._eval_is_extended_negative` that needs a complex or extended real
  base (`None` otherwise). Asked through the core's `ask`, it made
  `solve(x**2 - a, x, x > 0)` drop `-sqrt(a)`.
- `sympy_extras.assumptions.intervals` and `sympy_extras.assumptions.analysis`
  are native (**breaking**: core expressions, symbols, sets and the native
  `Facts` in and out; neither imports SymPy). The interval arithmetic,
  branch and bound, monotonicity at the corners (limits by the core's
  `limit`), the root isolation, `certified_sign` (the core's predicates,
  the minimal polynomial of an algebraic constant for a hidden zero, and
  with the numerical checks on rigorous interval arithmetic at the
  precision of the settings, or for the functions it does not cover a
  value with a margin over its precision), the bounds by the core's
  `AccumBounds`, `domain_of`, `box_of`, `signs_multivariate` and
  `decide_relational` run on the core; the zeros and the continuity of
  a rational function come from `polys.rationalsolve.solveset_rational`.
  Three steps stay on SymPy, called at run time through the new faces:
  `continuous_domain` and `solveset` for the expressions which are not
  rational (with SymPy's `ImageSet` for the periodic zeros), and the CAD's
  `solution_set` (with SymPy's intersection of its intervals, whose ends
  may be `CRootOf`) for a polynomial assumption which is not a bound.
  `range_on_box` and `monotone_range` return a `Set` (a point is a
  `FiniteSet`, as before through SymPy's `Interval`). The new faces
  `assumptions.intervals_sympy` and `assumptions.analysis_sympy` keep the
  old API on SymPy objects (also the helpers `_pieces`, `_between`,
  `_sorted_constants`, `_endpoint_value`, `_has_discrete_zeros` used by
  `solvers.isolation`); `ask`, `solve`, `solvers.isolation`,
  `concrete.convergence` and `integrals.validated` use them, and
  `facts_sympy.Facts.native` gives the native facts of the face. The
  same printed results as before on 202 compared calls through the faces
  and through the native functions, except `certified_sign` of
  `exp(pi*sqrt(163)) - 640320**3 - 744` with the numerical checks off
  (SymPy's predicates evaluate it at an adaptive precision, the core's do
  not: `None` instead of `-1`).
- Fixed in the core on the way: a sum of accumulation bounds with `nan`
  recursed without end (it is `nan`, as in SymPy); `evalf` of a product
  of numbers without a value (`-atan(AccumBounds(0, oo))`) recursed
  without end; a `CRootOf` wrapped from SymPy has SymPy's numerical value
  inside the sums of the core (`evalf`, signs).
- **Breaking:** `sympy_extras.assumptions` exports nothing any more, like
  `concrete`, `simplify` and `solvers`: import the functions from their
  modules (`from sympy_extras.assumptions.ask import ask`; `refine` and
  `simplify` from `.refine`, `resolve` from `.resolve`, `satisfiable`,
  `tautology`, `find_instance` from `.sat`, `solve` from `.solve`,
  `limit`, `limit_seq`, `series` from `.limits`, `element` and `Facts`
  from `.facts_sympy`, `ForAll`, `Exists`, `Quantifier`, `prenex` from
  `.quantifiers_sympy`, `global_assumptions`, `assuming`,
  `AssumptionsContext` from `.context_sympy`), so that importing the
  native leaves does not load the modules still written on SymPy.
- The leaves of `sympy_extras.assumptions` are native (**breaking**: core
  expressions and Booleans in and out of `assumptions.facts`,
  `assumptions.quantifiers`, `assumptions.bounds` and
  `assumptions.context`, which import no SymPy). `ForAll` and `Exists`
  are Boolean nodes of the core which never evaluate, `forall` and
  `exists` the functions which do (the formula for a constant one or
  one without the variables, the absent variables dropped); `prenex`,
  `element`, `normalize`, `conjuncts`, `to_predicates`, `to_polynomial`,
  `Facts` (immutable: its attributes are `Final`, and it asks the core's
  `ask`), `polynomial_abstraction` (MetiTarski bounds), the native
  `global_assumptions` and an `assuming` that pushes the predicates to the
  core's global assumptions. The SymPy faces `facts_sympy`,
  `quantifiers_sympy`, `bounds_sympy` and `context_sympy` take and
  return SymPy objects, converted by `sympy_extras.interop` around the
  native functions; `ForAll`/`Exists` of the face are SymPy Booleans which
  `interop` converts to and from the nodes, the face's
  `global_assumptions` is the native collection seen with SymPy objects,
  and `predicates_consistent` stays on SymPy (SymPy's SAT solver on its
  known facts of the predicates). The upper modules (`ask`, `refine`,
  `resolve`, `sat`, `limits`, `solve`, `analysis`, `intervals`), the
  integrals and the docs use the faces. The same printed results as
  before on 159 compared calls through the faces, and through the
  native functions with the inputs converted (the native `element` and
  `predicates_consistent` excepted: the first takes only the sets of
  `sympy_extras.sets`, the second is not native).
- `sympy_extras.sets.fancysets`: `Naturals`, `Naturals0`, `Integers`,
  `Rationals` and `Complexes` on the core (memberships as SymPy's,
  `Complexes` by `is_complex`), converted to and from SymPy's by
  `interop`. `interop.SymPyBooleanNode` wraps the Booleans of SymPy with
  no class here (`Contains(x, ProductSet(...))`), which were wrapped as
  non-Boolean nodes before.
- `sympy_extras.concrete.qhyper` is native (breaking: core expressions in
  and out): `QPochhammer` is a node of the core which never evaluates,
  `qpochhammer` the function which does (`QPochhammer(a, q, 2)` was the
  product, it is now `qpochhammer(a, q, 2)`); `qbinomial`, `q_ratio`,
  `normal_in`, `qgosper_term`, `qgosper_sum` and `qzeilberger` on the
  core's `cancel`, `factor`, `gcd`, `lcm_list`, `powsimp` and `expand`,
  the null space of `concrete.zeilberger` and the linear solver of
  `concrete.gosper`; `QTelescoper` is immutable. Only the isolated
  values of the parameters go through SymPy, at the call. The new
  `sympy_extras.concrete.qhyper_sympy` is the face on SymPy expressions
  (`QPochhammer` as a SymPy function, which `sympy_extras.interop`
  converts to and from the node), used by `docs/comparison.md` and
  `benchmarks/comparison.py`. The same printed results as
  before on 64 of 66 compared calls (q-Pochhammer symbols, q-binomials,
  ratios, 12 antidifferences and 21 sums with and without special
  values, 8 q-Zeilberger calls); the other two: the sum of
  `q**k/((1 - q**k)*(1 - q**(k + 1)))` contained the free unknown `_f0`
  of the q-Gosper equation, now set to 0 (a regression test), and
  `qzeilberger` on `qbinomial(n, k, q)**2*q**(k**2)` returns `None` in
  13 s where the SymPy-based version ran for more than 300 s. The gcds
  of the q-Gosper normal form are the native multivariate `gcd` of the
  numerators: `qzeilberger(qbinomial(n, k, q), n, k, q)` takes 1.2 s
  instead of 10 s.
- `sympy_extras.concrete.zeilberger` is native (breaking: core expressions
  in and out): `zeilberger`, `wz_certificate`, `wz_prove` and
  `zeilberger_sum` on the core's `cancel`, `factor`, `lcm_list`,
  `gcd_list`, `combsimp`, `gammasimp`, `simplify`, `limit`, `product` and
  `Sum`, the native `gosper_normal`, the null space over the rational
  functions of the parameters (`SparseFractionField.nullspace`), and
  `Telescoper` is immutable. The recurrence is solved by the native
  `rsolve_linear` only (SymPy's `rsolve` is gone: where it found a
  solution, `rsolve_linear` finds the same; SymPy's `rsolve` also returned
  `0` for recurrences without hypergeometric solutions whatever the
  initial values). The integer zeros of the leading coefficient come from
  its native factorisation, so a leading coefficient with parameters no
  longer raises `NotImplementedError` from SymPy's `real_roots`: the sums
  of `(-1)**k*binomial(n, k)/(k + a)` and `binomial(n, k)*binomial(n, k +
  a)` get their closed forms. The same printed results as before on the
  70 other compared calls (16 telescopers, 7 WZ certificates and proofs,
  42 sums, with and without special values); only the isolated values of
  the parameters go through SymPy, at the call. The new
  `sympy_extras.concrete.zeilberger_sympy` (`zeilberger_sum`,
  `wz_certificate`, `wz_prove` on SymPy expressions) is used by
  `sympy_extras.integrals.series`, `docs/comparison.md` and
  `benchmarks/comparison.py`. `gosper_normal` computes its resultant with
  the typed polynomials (the Sylvester determinant only as a fallback),
  four times faster on Apéry's summand.
- `sympy_extras.solvers.recurr.rsolve_linear` no longer multiplies the
  equation by a denominator of the right-hand side which is no
  polynomial in `n` (`S(n + 1) - 4*S(n) = -(2n)!/(n! (n + 1)!)` raised
  `ValueError`).
- `sympy_extras.concrete.dirichlet` is native (breaking: core expressions
  in and out): `dirichlet_series` on the core's arithmetic functions,
  `zeta`, `re`, `max_` and `Derivative`; the same printed results as
  before on 26 compared summands with and without special values.
  `karr._with_special_values` and `karr_sympy.sum_special_values_of_core`
  take `defined` (the points outside the region of convergence get no
  case). `benchmarks/comparison.py` wraps the native `dirichlet_series`,
  `polygamma_series` and `rational_sum` for its SymPy namespace.
- `sympy_extras.concrete.rational` is native (breaking: core expressions
  in and out): `abramov_decomposition` and `rational_sum` on the core's
  `Poly`, `factor_list`, `apart`, `cancel`, `factor` and `summation`;
  `RationalDecomposition` is immutable. The same printed results as
  before on the tests, the docs and 46 compared cases. Only the isolated
  values of the parameters go through SymPy at the call.
- `sympy_extras.concrete.delta` and `summations` solve natively the
  equations of their deltas and shifts when they are linear with rational
  coefficients or free of the unknown (`solvers.linsolve.solve_one`,
  `numeric_linear_solution`, same results as SymPy's `solve`); about 200
  of the 220 calls the tests made to SymPy's `solve` from there are gone.
  `telescopic` finds its shift natively for equations rational in it
  (`polys.rationalsolve.solveset_rational`); 10 calls are left.
- **Breaking:** the package `sympy_extras.solvers` exports nothing (as
  `sympy_extras.concrete`): its functions are imported from their modules
  (`from sympy_extras.solvers.ode import dsolve_lie`,
  `from sympy_extras.solvers.recurr import rsolve_linear`, ...). Importing
  the native modules (`solvers.recurr`, `solvers.linsolve`, and
  `concrete.creative` which uses them) no longer loads SymPy; a test pins
  it.
- `sympy_extras.concrete.creative` is native: `creative_telescoping` and
  `definite_sum` take and return core expressions, on the native
  `PiSigmaField` built by the builder of `karr` (the hypergeometric part
  adjoined to the immutable field as a Π-extension), `rsolve_hypergeometric`
  for the hypergeometric solution of the recurrence (instead of SymPy's
  `rsolve_hyper`), `solve_linear_unique` for the constants (instead of
  `linsolve`), the ported `combsimp`, `powsimp`, `simplify`, `hypersimp`,
  `product`, `Poly`, `cancel`, `factor_list`, `gcd_list`, `lcm_list` and
  `together`, and imports no SymPy itself (the package
  `sympy_extras.solvers`, through which `recurr` and `linsolve` are
  imported, still loads SymPy). Two steps go through SymPy for the call,
  for summands with parameters other than the limit only: the cases of
  the isolated values of the parameters and the numerical comparison of
  the closed form with the sum at sample values of the parameters
  (`sympy_extras.concrete.karr_sympy.reliable_value_of_core`). The same
  outputs as before on the tests and the documented examples.
  `sympy_extras.concrete.pisigma_sympy` (`SymPyPiSigmaField`), the SymPy
  builder of `karr_sympy` and `karr_sympy.creative_sum_of_core` are
  removed; `karr.summation` calls `definite_sum` directly.
  `PiSigmaTower.to_expr(..., positive_denominator=True)` gives the
  denominators the sign SymPy's fraction field gives them (the
  certificates print as before), and `numer_expr`/`denom_expr` are on the
  native field.
- `sympy_extras._timeout.time_limit` and `attempt` take `native=True`:
  the limit then does not prepare SymPy's tables (nor import SymPy), and
  the polynomial errors of the core are given up on as SymPy's are (a
  SymPy one only recognised once SymPy's polynomials are imported).
- `sympy_extras.solvers.recurr` is native: `rsolve_polynomial`,
  `rsolve_hypergeometric`, `rsolve_dalembertian`, `rsolve_linear`,
  `gosper_form` and `is_recurrence_solution` take and return core
  expressions, and the module imports no SymPy (the package
  `sympy_extras.solvers` still does, through its other modules). The
  coefficients are dense polynomials in `n` over `QQ`, `QQ(a, ...)` (the
  native `SparseFractionField`) or `QQ(alpha)` (`AlgebraicField`); the
  roots outside the field are adjoined (`AlgebraicField` over `QQ`, a
  simple algebraic extension otherwise, which gives `sqrt(a)**n`); the
  similarity classes of Petkovšek's terms are decided by a polynomial
  solution of a first order recurrence instead of the Gosper–Petkovšek
  form, which needs no factorisation over the extensions; the linear
  algebra is `Domain.nullspace` and `sparse_echelon`, and on
  expressions (independence, initial values) an elimination with exact
  zero tests (minimal polynomials of the algebraic numbers). The closed
  forms of the sums come from the ported summation, without a time limit.
  Same outputs as before on the tests and the documented examples;
  `gosper_form` over `QQ(a)` gives `Poly` over `QQ[a]` (and
  `CoercionFailed` when a coefficient is not a polynomial in the
  parameters, the fraction fields not being ported to `Poly`). The
  removed `RecurrenceSolution` alias was internal. `zeilberger_sum`
  converts at the call.
- `sympy_extras.concrete.karr` is native: `karr_sum`, `karr_term`,
  `summation` and `build_pisigma_field` take and return core expressions
  (`sympy_extras.core`, `sympy_extras.functions`, the native `Sum` and
  `Product`), on the native `PiSigmaField`, the ported `summation`,
  `hypersimp`, `Poly`, `cancel`, `together` and `roots`; importing the
  module loads no SymPy, and a summand without parameters is summed
  without it. Two steps go through SymPy for the call: the cases of the
  isolated values of the parameters (`sympy_extras._special_values`)
  and creative telescoping, the last resort of `summation`.
  `build_pisigma_field` returns the native field (its `extensions` a
  tuple). The SymPy face, for the modules still written on SymPy
  (`creative`, `zeilberger`, `rational`, `dirichlet`, `qhyper`), is the
  new `sympy_extras.concrete.karr_sympy`: `karr_sum`, `karr_term` and
  `summation` converting at the boundary, `with_sum_special_values`
  (moved there from `karr`), and the builder of a field on SymPy
  expressions which creative telescoping extends.
- `sympy_extras.concrete.pisigma` (ΠΣ-fields and Karr's solver) is
  native, on the typed polynomial layer, without SymPy: one
  `SparseFractionField` over `QQ` in the parameters, `k` and the
  generators (the parameters are variables, so that the gcds are those
  over `ZZ` and an element in lowest terms is canonical); `PiSigmaField`
  is generic over its constants (`RationalConstants`, `Fraction`, or
  `ParametricConstants`, `QQ(params)`) and immutable (`add_sigma` and
  `add_pi` return the new field and the generator); its elements are
  `PiSigmaElement`s with the arithmetic operators; the dispersion
  factors with the native `zz_factor`. `karr` and `creative` use it
  through `sympy_extras.concrete.pisigma_sympy.SymPyPiSigmaField`,
  which converts SymPy expressions directly to and from the elements and
  returns the constants of the solutions as SymPy expressions
  (`build_pisigma_field` returns one). Creative telescoping is about
  twice as fast (the Paule–Schneider harmonic cubes 12.5 s → 5.4 s).
- `expand(func=True)` and `expand_func` are native
  (`functions/_expand_func.py`: gamma, polygamma, loggamma, digamma,
  trigamma, beta, binomial, harmonic, erfc, erfi, erf2, expint, zeta,
  polylog, the golden ratio and the tribonacci constant); the other
  special functions (Bessel, Airy, hyper, meijerg, lerchphi, Ynm) and the
  cases needing a `Sum` are expanded by SymPy, that node only.
- `expand(trig=True)` and `expand_trig` are native
  (`functions/elementary/_expand_trig.py`: the rules of sin, cos, tan, cot,
  sinh, cosh, tanh, coth and their reciprocals).
- `expand_mul` rebuilds `n/d` after splitting a product with a numerical
  factor in its denominator, as SymPy does (`c/(2*(a + b))` is
  `c/(2*a + 2*b)`).
- `expand(complex=True)` and `expand_complex` are native: the complex
  hint first (SymPy's sorted hints), each node as `re + I*im`, the hints of
  the call passed on to `as_real_imag` (a typed `ExpandHints`) as SymPy's
  `log`, `exp`, trigonometric and hyperbolic functions use them.
- `as_real_imag` of a sum, product or power has no shortcut for a real
  node (SymPy's); the assumptions of a power follow SymPy's
  `Pow._eval_is_extended_real` and `_eval_is_extended_negative`
  (`re(y)**2` is extended nonnegative).
- The `Expr` methods `factor`, `cancel` (without generators), `apart`,
  `collect` (evaluated), `together`, `powsimp`, `radsimp`, `trigsimp`,
  `combsimp`, `gammasimp` and `nsimplify` use the typed ports instead of
  SymPy; `powsimp`'s `combine` is typed as its three literals.
- Powers of a `Piecewise` raise each piece (SymPy's
  `Piecewise._eval_power`); `(-1)**e` is 1 or -1 when `e` is known even or
  odd (`NegativeOne._eval_power`).
- `add` re-creates its terms like SymPy's `Add.flatten` (a nested
  product `(x*y*(2*y + 1))/2` is flattened one level); `Expr.normal`
  keeps a numerical denominator outside as SymPy does
  (`(2*x*y + 1)/2`); `replace` and `expand_log` rebuild a node only when
  an argument changed.
- `count_ops` follows SymPy's loop: sums in argument order with
  `_coeff_isneg` (no printing order, 30% faster `simplify`), products
  through `fraction` like SymPy (the denominator rebuilt evaluated).
- `bottom_up` rebuilds a node when its arguments are not equal (SymPy's
  test), not when they are new objects, and `expand` only when an argument
  changed: `2*(y*log(2) + 2)` is no longer distributed by unrelated hints.
- `Poly.eval`, `roots`, `_osbornei`, `hyper_as_trig` and `gammasimp`
  substitute with evaluation, as SymPy's `xreplace` does.
- `neg` (unary minus) follows SymPy's `__neg__`: a product negates its
  coefficient and anything else becomes `Mul(-1, a)` without flattening.
- `mul` rebuilds a lone power of `E` evaluated, like SymPy's
  `Mul.flatten` (`x*exp(2*log(p))` unevaluated is `p**2*x`).
- `expand_mul`, `expand_multinomial`, `expand_power_base` and
  `expand_power_exp` no longer expand logarithms; the polynomial layer
  expands with SymPy's default hints (logarithms included).
- `cancel` and `factor` fall back to SymPy for the domains not ported
  (`ZZ_I`, `RR`, `EX`) instead of raising `CoercionFailed`.
- `rewrite` accepts the typed function classes (`Cos`, `Exp`, ...) as
  targets, mapped to their SymPy classes.
- `Pow.as_numer_denom` is SymPy's: the base is split when the exponent is
  an integer or the denominator is known positive (`sqrt(sqrt(2)/4 + 1/2)`
  is `sqrt(sqrt(2) + 2)/2`), kept whole when its sign is unknown.
- `expand` distributes products as SymPy's `Mul._eval_expand_mul` does: a
  product denominator is expanded first, so `p*t/((c + 2)*t)` style terms
  keep the expanded denominator instead of cancelling `t` term by term.
- `mul` pairs rational powers of numbers through the gcd of their bases as
  SymPy does (`sqrt(2)*6**(1/4)` is `2**(3/4)*3**(1/4)`).
- `add` and `mul` of a single argument (the identities dropped) return it
  unchanged, as SymPy's `AssocOp` does (`mul(Mul(8, x + 1))` is not
  redistributed).
- `pow` follows SymPy's `Pow._eval_power` for powers of powers (`(p**2)**x`
  is `p**(2*x)` for positive `p`, `exp(2)**x` is `exp(2*x)`, the branch
  factor for half-integer and complex exponents); `Abs(x)**n` for real `x`
  as in SymPy; `mul` rebuilds a lone power whose exponent evaluates
  differently (`x**(2*(n + 1))` is `x**(2*n + 2)`), as SymPy's `_gather`.
- `subs` follows SymPy's rules for powers and exponentials
  (`x**4` with `x**2 -> y` is `y**2`, `exp(3*x + 1)` with `exp(x) -> y` is
  `E*y**3`, `x` with `1/x -> y` is `1/y`) and applies a mapping with the
  larger keys first, as SymPy does.
- `factor_terms` and `gcd_terms` are a typed port of SymPy's `exprtools`
  (`Factors`, `Term`, `decompose_power`, `_keep_coeff`), `radical=True`
  included; `Mul.as_content_primitive` and `Pow.as_content_primitive` are
  ported from SymPy (with `clear=False` they differed); `cancel` now takes
  the common factors out first, as SymPy does.
- `mul` follows SymPy's two-argument rule: a rational times `r*(sum)`
  with `r != 1` stays an undistributed product (`-(1 - x)/5`).
- `Piecewise`, `Hyper` and `MeijerG` have `is_Function = True`, as in
  SymPy.
- `is_carmichael`, `find_carmichael_numbers_in_range` and
  `find_first_n_carmichaels` in `sympy_extras.ntheory`; `sqrt` and `Id`
  exported from `sympy_extras.functions`.
- `bspline_basis`, `bspline_basis_set`, `appellf1` and `jn_zeros`, ported
  from SymPy.
- `adjoint`, `transpose` and `piecewise_fold`, ported from SymPy.
- The polar numbers `exp_polar`, `polar_lift`, `periodic_argument`,
  `unbranched_argument`, `principal_branch`, `polarify`, `unpolarify`,
  ported from SymPy; `Expr._eval_power_node` and `DefinedFunction.unbranched`.
- `hn1`, `hn2`, `marcumq`, `chebyshevt_root`, `chebyshevu_root`,
  `jacobi_normalized`, `tribonacci`, `motzkin` and `andre`, ported from
  SymPy.
- `erf2`, `erf2inv`, `betainc`, `betainc_regularized`, `lerchphi`,
  `riemann_xi`, `stieltjes` and `multigamma`, ported from SymPy.
- The number-theoretic functions `totient`, `reduced_totient`,
  `divisor_sigma`, `udivisor_sigma`, `primenu`, `primeomega`, `mobius`,
  `primepi`, `legendre_symbol`, `jacobi_symbol`, `kronecker_symbol`, and
  the aliases `ln`, `E1`, `Eijk`, `Id`, ported from SymPy.
- `subfactorial`, `factorial2`, `sinc` and `Rem`, ported from SymPy; a
  zero float result is the exact `0`, as in SymPy.
- `euler`, `bell`, `genocchi` and `partition`, ported from SymPy.
- `fibonacci`, `lucas`, `harmonic` and `bernoulli`, ported from SymPy.
- `hyper` and `meijerg` (`Hyper`, `MeijerG`), ported from SymPy; `jacobi`
  at `x = 0`; `Expr._numeric_node` and `Expr._eval_derivative_node` hooks.
- The Mathieu functions and `SingularityFunction`, ported from SymPy; the
  core's `oo**p` for a symbolic exponent.
- `Ynm`, `Znm`, `Ynm_c`, `KroneckerDelta` and `LeviCivita`, ported from
  SymPy.
- `jacobi`, `gegenbauer`, `assoc_legendre` and `hermite_prob`, ported from
  SymPy; SymPy's powers of zero, grouping of negative bases under an
  integer exponent, and sign of an integer plus a constant in the core.
- `legendre`, `chebyshevt`, `chebyshevu`, `hermite`, `laguerre` and
  `assoc_laguerre`, ported from SymPy.
- `hankel1`, `hankel2`, `jn`, `yn` and the Airy functions, ported from
  SymPy.
- `fresnels`, `fresnelc` and the elliptic integrals `elliptic_k`,
  `elliptic_f`, `elliptic_e`, `elliptic_pi`, ported from SymPy; more of
  SymPy's arithmetic with infinities in the core.
- `besselj`, `bessely`, `besseli` and `besselk`, ported from SymPy; the
  core's `pow` distributes over an infinite product as SymPy's does.
- `Si`, `Ci`, `Shi`, `Chi`, `li` and `Li`, ported from SymPy.
- `lowergamma`, `uppergamma`, `expint` and `Ei`, ported from SymPy; the
  core decides the sign of numerical function values by evaluation and
  re-flattens products whose combined power changes its base.
- `beta` (`Beta`) and the Catalan numbers `catalan` (`Catalan`), ported
  from SymPy.
- `LambertW` with `lambertw`, and `root`, `cbrt`, `real_root`, ported from
  SymPy.
- `sympy_extras.functions.special.error_functions`: `Erf`, `Erfc`, `Erfi`,
  `Erfinv`, `Erfcinv` with the evaluating `erf`, `erfc`, `erfi`, `erfinv`,
  `erfcinv`, ported from SymPy.
- `sympy_extras.functions.special.zeta_functions`: `Zeta`, `DirichletEta`,
  `PolyLog` with the evaluating `zeta`, `dirichlet_eta`, `polylog`, ported
  from SymPy; `polygamma` gains its zeta values and Gauss' digamma
  theorem; SymPy's fallback partial derivative for the ported functions.
- `sympy_extras.functions.special.delta_functions`: `DiracDelta`,
  `Heaviside` with the evaluating `dirac_delta`, `heaviside`, ported from
  SymPy; `sign`, `Min` and `Max` have SymPy's derivatives.
- `sympy_extras.functions.special.gamma_functions`: `Gamma`, `LogGamma`,
  `PolyGamma`, `DiGamma`, `TriGamma` with the evaluating `gamma`,
  `loggamma`, `polygamma`, `digamma`, `trigamma`, ported from SymPy;
  `binomial` with a non-integer `k` and the derivatives of `factorial` and
  `binomial` use them. Ported functions of floats evaluate numerically.
- `sympy_extras.functions.combinatorial.factorials`: `Factorial`, `Binomial`,
  `RisingFactorial`, `FallingFactorial` with the evaluating `factorial`,
  `binomial`, `rf`, `ff`, ported from SymPy.
- `sympy_extras.functions.elementary.piecewise`: `Piecewise` and
  `ExprCondPair` with the evaluating `piecewise`, ported from SymPy. The
  core's relations gain SymPy's `canonical` and `reversedsign`; `lt`,
  `le`, `gt`, `ge` decide from the facts of the difference and against
  the infinities.
- `sympy_extras.functions.elementary.miscellaneous`: `Max`, `Min` with the
  evaluating `max_`, `min_`, ported from SymPy; `DefinedFunction.variadic`
  for functions with any number of arguments.
- `sympy_extras.functions.elementary.integers`: `Floor`, `Ceiling`, `Frac`
  with the evaluating `floor`, `ceiling`, `frac`, ported from SymPy; the
  core's `//` no longer calls SymPy.
- `sympy_extras.functions.elementary.complexes`: `Re`, `Im`, `Abs`,
  `Sign`, `Arg`, `Conjugate`, `Atan2` with the evaluating `re`, `im`,
  `abs_`, `sign`, `arg`, `conjugate`, `atan2`, and the complex expansion
  and conjugation of every class of the core, ported from SymPy;
  `Expr.as_real_imag`, `Expr.conjugate` and `abs()` no longer call SymPy,
  and `DefinedFunction` has hooks for its own derivative, conjugate and
  complex parts. The core gains SymPy's rules that a sum with exactly one
  infinite term is infinite and that zero times an infinite factor is
  `nan`.
- The inverse trigonometric and hyperbolic functions (`Asin`, ...,
  `Acsc`, `Asinh`, ..., `Acsch` with `asin`, ..., `acsch`), ported from
  SymPy with its tables of known values and the compositions with the
  direct functions; 3744 values identical to SymPy's except the three
  `AccumBounds` answers. `log` of purely imaginary algebraic numbers
  (`log(I*(1 + sqrt(2)))`) and the infiniteness of products with an
  infinite factor and nonzero factors (`oo*I`) follow SymPy.
- The reciprocal functions `Cot`, `Sec`, `Csc`, `Coth`, `Sech`, `Csch`
  (and `cot`, ..., `csch`), ported from SymPy; with them the half-period
  shifts of `tan` and `tanh` give `-cot(x)` and `coth(x)`, and 2904
  values of the twelve functions are SymPy's character for character.
  `thue_equation` takes `primerange` from `sympy_extras.ntheory`.
- `sympy_extras.functions.elementary.trigonometric` and `hyperbolic`:
  `Sin`, `Cos`, `Tan`, `Sinh`, `Cosh`, `Tanh` with the evaluating `sin`,
  ..., `tanh`, ported from SymPy (exact values at rational multiples of
  `pi`, the imaginary-argument exchanges, peeled multiples of `pi` and
  `I*pi`, derivatives, facts); 1452 values identical to SymPy's, the
  half-period shifts of `tan`/`tanh` (SymPy's `cot`/`coth`) excepted.
- The nodes of the core and of the functions are immutable for mypy:
  their constructor attributes are `Final` (78 of them). AGENTS.md
  requires every SymPy class to be ported as a class which never
  evaluates plus an evaluating function, with `Final` attributes.
- `sympy_extras.functions`: typed functions of the core on the new base
  class `core.function.DefinedFunction` (unevaluated node, `eval` rules,
  `apply`, `fdiff` with the chain rule in `diff`, `numeric` through
  mpmath, facts). The first family is `Exp`/`Log` with `exp`/`log`,
  ported from SymPy's `exponential.py` (special values, multiples of
  `pi*I`, log factors, `log(x, b)`, derivatives, the facts including
  Lindemann–Weierstrass); the core's conversion maps SymPy's `exp` and
  `log` to them and `E**x` builds `exp(x)` natively.
- The typed polynomial layer (domains, dense and sparse polynomials,
  gcd, factorisation, root isolation, F4, strong bases) imports nothing
  from SymPy: elements convert to and from the expressions of the typed
  core (`Domain.to_expr`, `from_expr`; `polyutils.dict_from_expr` walks
  the expression tree and multiplies out with the ring arithmetic), the
  generators are core `Symbol`s, and the conversions to SymPy objects are
  in `sympy_extras.polys.interop` (`domain_to_sympy`, `dense_to_sympy`,
  `ring_to_sympy` and their inverses). The principal subresultant
  coefficients on SymPy's dense representation, used by the CAD, moved
  from `euclidtools` to `sympy_extras.polys.subresultants`. (The layer
  still loads SymPy through the typed core, whose `Expr` forwards some
  methods to SymPy.)
- `sympy_extras.ntheory` (no SymPy): Baillie–PSW primality, `nextprime`,
  `prevprime`, `primerange`, `factorint` (trial division, Pollard–Brent
  rho, perfect powers; SymPy's `limit` convention). The modular Gröbner
  bases, the regular chains, the core and the structure theorem use it,
  and the modular images are computed by the typed F4 directly.
- F4 (`sympy_extras.polys.f4`) and the strong Gröbner bases over the
  integers (`stronggroebner`) run on the typed rings of
  `sympy_extras.polys.rings` and no longer import SymPy: F4 has its own
  sparse Gauss–Jordan elimination (`Domain.sparse_reduce`,
  `sparse_echelon`; fraction-free over the integers for `QQ`), with the
  multiples of basis elements as fixed pivots and only the remaining block
  reduced. `sympy_extras.polys.interop` converts SymPy rings at the
  boundary, so `Ideal` and the modular algorithm use the typed F4 over
  `QQ` and `GF(p)` through `direct_groebner`. The typed F4 is faster than
  the one on SymPy's elimination: Katsura-6 in `grevlex` 1.3 s instead of
  8.6 s, cyclic-6 0.8 s instead of 4.5 s.
- The first layer of the standalone polynomial code
  (`sympy_extras.polys.domains`, `densebasic`, `densearith`, `densetools`,
  the typed part of `euclidtools`, `sqfreetools`): typed coefficient
  domains (`ZZ` on `int`, `QQ` on `Fraction`, `GF(p)`, polynomial rings as
  towers for several variables, fraction fields) and the dense univariate
  algorithms generic over them (arithmetic with Karatsuba, division and
  pseudo-division, derivatives and Taylor shifts, the subresultant PRS,
  gcds, resultants by the recursive identity, discriminants, Yun's
  square-free decomposition and the `GF(p)` one). Checked against SymPy
  on random inputs and against the Sylvester determinant; see
  docs/dense.md.
- `sympy_extras.polys.galoistools` and `factortools`: factorisation over
  `GF(p)` (distinct-degree and Cantor–Zassenhaus equal-degree splitting,
  Rabin's irreducibility test) and over `ZZ` and `QQ` by Zassenhaus'
  algorithm with quadratic Hensel lifting and trial-division
  recombination, checked against SymPy's `factor_list`.
- `sympy_extras.polys.rootisolation`: real root isolation by Descartes'
  rule with bisection, Sturm sequences and counts, refinement of
  isolating intervals, over the rationals; checked against SymPy's
  `intervals` and `count_roots`.
- `sympy_extras.polys.domains.AlgebraicField`: number fields `QQ(alpha)`
  with norms, characteristic and minimal polynomials of elements, and
  `dup_ext_factor`, factorisation over them by Trager's algorithm;
  checked against SymPy's `factor_list` over algebraic fields.
- The dense layer gains native kernels for `ZZ` and `GF(p)`
  (`Domain.dense_mul`, `dense_div`), a single inversion of the leading
  coefficient in the division over a field, the cyclotomic special case
  of the factorisation and Fujiwara's root bound in the real root
  isolation (tighter isolating intervals).
- `sympy_extras.polys.polyclasses.DensePoly`: the typed polynomial class
  of the standalone layer, with factorisation and real roots dispatched
  by the domain (`Domain.factor_dense`, `isolate_real_roots_dense`).
- `sympy_extras.polys.rings`: typed sparse multivariate polynomials
  (`PolyRing`, `PolyElement`) with the monomial orders and the division
  algorithm, the representation the Gröbner basis code will move to.
- `sympy_extras.solvers.irregular`: the exponential parts of the
  solutions of a linear ODE at its irregular finite singular points, from
  the local Newton polygons (the characteristic equation of each edge
  solved in the field of the point, conjugate parts summed by a trace);
  `hyperexponential_solutions` and the factorisation now find
  `exp(1/x)`, `exp(1/(x**2 - 2))` and the like, and the Fuchsian
  restriction is gone.
- `sympy_extras.polys.rur`: the rational univariate representation of a
  zero-dimensional ideal over the rationals (Rouillier's algorithm from
  the traces on the quotient algebra, Newton's identities for the
  characteristic polynomial, Hermite's rank for the separating test),
  with the zeros as `CRootOf` or radical expressions, the real zeros, the
  multiplicities and the polynomial (shape position) form; `Ideal.rur`.
- `sympy_extras.polys.hermite` builds the product table of the quotient
  algebra by FGLM-style normal forms (border monomials in order, vector
  arithmetic) instead of one polynomial division per pair of standard
  monomials: the counts of real zeros and the representation of Katsura-5
  take 2 s instead of 20 s.
- `sympy_extras.polys.hilbert`: the numerator of the Hilbert series of a
  monomial ideal by Bigatti's algorithm (pivots on the most frequent
  variable, products over disjoint variables, the pure-powers-plus-one
  formula), used by `Ideal.hilbert_series`, `dimension`, `degree` and
  `hilbert_polynomial`; 300 generators in 12 variables in 0.07 s instead
  of 28 s with the textbook recursion.
- `zeilberger_sum` solves the recurrence with
  `sympy_extras.solvers.recurr.rsolve_linear` when SymPy's `rsolve` finds
  nothing (`sum 1/k` gives `harmonic(n)`), and Zeilberger's algorithm
  finds the recurrences with certificate 0 (shifts of the term linearly
  dependent over `K(n)`, as for `n! (-1)**k/k!`), whose sums get a
  recurrence from the boundary terms alone.
- `sympy_extras.polys.stronggroebner`: reduced strong Gröbner bases over
  the integers (Buchberger's algorithm with S- and G-polynomials and
  Euclidean reduction of the coefficients), `strong_reduce` for ideal
  membership in `ZZ[x]` and `is_strong_groebner`. SymPy's `groebner` with
  `domain=ZZ` returns the basis over the rationals, which is wrong over the
  integers (`<2x, 3y>` contains `xy` and neither `x` nor `y`).

- `sympy_extras.solvers.recurr`: linear recurrences with polynomial
  coefficients solved beyond SymPy's `rsolve`: polynomial solutions with
  the degree bound from the indicial polynomials, Petkovšek's
  hypergeometric solutions (`rsolve_hypergeometric`, with the
  Gosper–Petkovšek form `gosper_form` and a basis free of similar terms),
  the d'Alembertian solutions of Abramov and Petkovšek
  (`rsolve_dalembertian`: nested sums of hypergeometric terms, found by
  reduction of order), and `rsolve_linear` for equations written with
  `y(n + i)`, with particular solutions for hypergeometric right-hand
  sides and initial values. The harmonic numbers, the derangement numbers
  and `y(n + 1) = (n + 1) y(n) + 1`, which `rsolve` misses, are solved.

- `sympy_extras.polys.f4`: Faugère's F4 algorithm for reduced Gröbner
  bases over any field, on SymPy's sparse polynomials with SymPy's sparse
  row reduction; the normal selection strategy for the graded orders and
  a selection of the pairs with the smallest lcms for the others. It is
  the default direct computation of `Ideal` and of the images of the
  modular algorithm (`settings.groebner_algorithm`, `'f4'` or
  `'buchberger'`), two to twenty times faster than SymPy's Buchberger on
  the Katsura and cyclic systems with the same results.

- `sympy_extras.core`: an experimental core proposed as a replacement of
  `sympy.core`, written from scratch. The classes of the expression tree
  (`Add`, `Mul`, `Pow`, `Eq`, `Derivative`, ...) build exactly the node
  they are asked for (`Add(x, x)` has the arguments `(x, x)`), so that
  their types are honest and the package passes mypy in strict mode
  without `Any`, `cast` or `# type: ignore`; the evaluation of SymPy's
  constructors is done by functions of the same name in lower case
  (`add(x, x)` is `2*x`; `mul`, `pow`, `sub`, `div`, `neg`, `eq`, `lt`,
  ..., `diff`), which the operators call and which `doit` applies to a
  tree. The names, methods, evaluated forms, assumptions and printed
  forms of `sympy.core` are kept (`symbols`, `S`, `sympify`, `args`,
  `func`, `subs`, `as_coeff_Mul`, the `is_*` queries, `str`, `srepr`);
  `to_sympy` and `from_sympy` convert in both directions, and
  `SymPyFunction` wraps the functions of SymPy (`sin`, `exp`, ...) as
  unevaluated nodes evaluated, differentiated and queried through SymPy.
  Checked against SymPy on a table of known forms and on random
  expressions (evaluation, derivatives, expansions, substitutions,
  numerical values, printing). See `docs/core.md` for the design and
  the differences.
- `sympy_extras.core`, the rest of `sympy.core`: pattern matching
  (`Wild`, `WildFunction`, `match`, `replace`, `find`, `count`), the
  classes `Mod` (with `mod`), `Subs`, `Order` (with `order`),
  `UnevaluatedExpr`, `AlgebraicNumber`, `Dict`, the constants
  `EulerGamma`, `Catalan`, `GoldenRatio`, `TribonacciConstant`, the
  predicates `extended_*`, `hermitian`, `antihermitian`, `algebraic`,
  `transcendental`, `composite`, `noninteger`, `polar` with their
  implications and structural rules, the facts of a node cached on the
  node, the methods of `Expr` which were missing (`as_coeff_exponent`,
  `as_coefficient`, `as_content_primitive`, `extract_additively`,
  `extract_multiplicatively`, `equals`, `as_real_imag`, `conjugate`,
  `adjoint`, `transpose`, `as_terms`, `round`, `is_polynomial`,
  `is_rational_function`, `is_algebraic_expr`, `is_constant`,
  `is_comparable`, `as_dummy`, `dummy_eq`, `has_free`, `rcall`,
  `removeO`, `getO`, `getn`, and `series`, `nseries`, `lseries`,
  `limit`, `as_leading_term`, `leadterm`, `simplify`, `factor`,
  `cancel`, `apart`, `collect`, `together`, `powsimp`, `radsimp`,
  `trigsimp`, `nsimplify`, `integrate`, `as_poly`, `rewrite`, `refine`,
  ... which go through SymPy), `expand` with SymPy's hints and the
  `expand_*` functions, `count_ops`, `nfloat`, `N`, `comp`, `seterr`,
  `arity`, `FunctionClass`, `Rel`, `evaluate`/`distribute` context
  managers and `global_parameters`, `cacheit`/`clear_cache`,
  `Transform`, the kinds, the traversals (`postorder_traversal`,
  `bottom_up`, `use`, `iterargs`, `iterfreeargs`), the integer helpers
  (`igcd`, `ilcm`, `igcdex`, `mod_inverse`, `integer_nthroot`,
  `integer_log`, `num_digits`, `trailing`), `factor_terms`,
  `gcd_terms`, `factor_nc`, `vectorize`, `var`, `greeks`, the
  exceptions, `call_highest_priority` and the `_op_priority`
  dispatch, `random_complex_number`/`verify_numerically`. `E**x` is
  `exp(x)` and `exp` is a power of `E` in products, as in SymPy. Every
  object of SymPy now converts (`Integral`, `Piecewise`, `And`, sets,
  ... become generic wrappers whose `doit` and assumptions are
  SymPy's). Checked against SymPy on tables of known results for each
  feature.
- `sympy_extras.core`, the logic, the new assumptions, SymPy's order of
  the arguments and the performance: `And`, `Or`, `Not`, `Xor`,
  `Implies`, `Equivalent`, `ITE` as unevaluating classes (`And` and `Or`
  on `LatticeOp`) with the evaluating functions `and_`, `or_`, `not_`,
  `xor`, `implies`, `equivalent`, `ite` and the operators `&`, `|`,
  `~`, `^`, `>>`, `<<` of symbols, relations and predicates; `Q`, `ask`,
  `Predicate` (with `register`), `AppliedPredicate`,
  `AssumptionsContext`, `global_assumptions`, `assuming` and `refine`
  (conjunctive assumptions are read as facts and answered by the old
  assumptions on dummies carrying them, the rest is asked to SymPy's
  solver; `refine` is SymPy's with this `Q`). Sums and products store
  their arguments in the order of SymPy's `Basic.compare` (`compare`
  and `compare_key` are the same order here), so that `args` and
  `as_terms` agree with SymPy. `factor_terms`, `gcd_terms`,
  `as_leading_term` and `leadterm` (for polynomial, rational and
  algebraic expressions) are written here; `is_polynomial`,
  `is_rational_function` and `is_algebraic_expr` give SymPy's
  three-valued answers; `Mod(n*(n + 1), 2)` is `0`; the closure of
  `nonzero=False` is SymPy's; `TupleKind(NumberKind)` prints as SymPy's.
  The arithmetic runs within a factor of three of `sympy.core` (the
  terms of a sum are not rebuilt, powers of sums expand by the
  multinomial theorem, the compare key and the SymPy form of a node are
  cached on it; a table in `docs/core.md`). Checked against SymPy on
  tables of the connectives, of `ask` and `refine`, of the order of the
  arguments on random expressions and on every class, and of the native
  algorithms.
- `sympy_extras.core`, faster and closer to SymPy: the closure of the
  facts is read from a table of the consequences of each fact, the hash
  of a number is computed once, the hot paths import nothing, so that
  the arithmetic runs within a factor of two of `sympy.core`. A fuzz
  comparing dozens of methods on random expressions with SymPy fixed
  their conventions: `srepr` in the printing order with `-1` split,
  `sort_key` with SymPy's shape, `ordered` by the number of nodes,
  `could_extract_minus_sign` of sums, `primitive` of numbers,
  `count_ops` (`E` is `EXP`, a sum of negatives is `NEG + SUB`),
  `as_ordered_factors`, `extract_multiplicatively`, `as_numer_denom`,
  `as_content_primitive` of powers, `evalf` keeping integer exponents,
  `-1`, `I` and functions of symbols, the kind of `exp`, derivatives of
  SymPy's functions through SymPy, the `log` hint of `expand`, the
  leading term over a common denominator, `is_polynomial` of powers,
  SymPy's test on a solved match, `Rational.as_base_exp`,
  `as_independent` of zero, and the facts of numerical sums, products and
  powers decided numerically (`11 - 3*E` is positive) plus several
  structural rules (a single non-real term, roots of non-real numbers,
  even products of consecutive integers). Checked by a random method
  test against SymPy.

- `sympy_extras.polys.puiseux`: Puiseux expansions of the branches of a
  plane curve `F(x, y) = 0` above a point or above infinity by the
  Newton polygon algorithm (`puiseux_expansions`), the conjugate
  branches represented once over the number field of their
  coefficients (Duval's rational Puiseux expansions, the scaling `x - a
  = lambda*t**e` avoiding the `q`-th root of the characteristic root),
  the remaining terms by Newton's iteration once a root is simple;
  `PuiseuxExpansion.evaluate` gives the Laurent series of a polynomial
  in `x`, `y` along a branch, whose valuation is the order of the
  function at the place. The foundation of the integral bases and of
  Trager's algorithm on a general curve.
- `sympy_extras.polys.functionfields`: `FunctionField(F, x, y)`, the
  function field `K(x)[y]/(F)` of a plane curve with arithmetic,
  derivatives and traces of its elements; `integral_basis` by Trager's
  algorithm (the Round 2 algorithm: the trace radical and its idealizer
  as column echelon forms of polynomial matrices over `K[x]`, no number
  field, parameters allowed), in Hermite normal form; the local basis
  at infinity (the integral basis of the curve in `1/x`), the pole
  orders at infinity, and `normal_basis`, an integral basis normal at
  infinity in Trager's sense, by reducing the leading forms. Checked
  against the bases of the literature and against an independent
  maximality test through the Puiseux expansions.
- `sympy_extras.integrals.curves`: Trager's algorithm for the
  integration of algebraic functions on an arbitrary plane curve.
  `curve_antiderivative`, `curve_reduce` and `is_nonelementary_on_curve`
  take an integrand rational in `x` and in any number of nested
  radicals (`1/(sqrt(x + 1) + sqrt(x - 1))`, `cbrt(x**2*(x + 1))`,
  `sqrt(x + sqrt(x))`), write it in the function field of a primitive
  element of the radicals (`AlgebraicIntegrand`), and run Trager's
  three steps after his change of variable `x = N + 1/z`: the Hermite
  reduction in an integral basis normal at infinity (the congruence of
  Bronstein's lazy reduction, solved modulo the squarefree factor), the
  proof of a nonelementary integral when the reduced integrand keeps a
  pole at infinity (Trager's theorem) or when the logarithmic
  derivatives found do not account for it, the residues at the places
  above the roots of the denominator from the Puiseux expansions, the
  splitting field of the residues built exactly, and for each element
  of a rational basis of the residues a function with the prescribed
  divisor by linear algebra over the rationals on the expansions
  (multiples up to Mazur's bound for genus one, a heuristic bound
  beyond). The answer is written back in the original radicals.
  `trager_antiderivative`, `trager_reduce` and
  `is_nonelementary_algebraic` fall back to it for integrands beyond one
  radical, so `indefinite_integral` reaches them. Checked against the
  worked examples of Bronstein's tutorial and of Kauers (ISSAC 2008).
- `sympy_extras.polys.puiseux.adjoin_root` and the number fields of the
  expansions are built exactly: a primitive element by a resultant, its
  embedding by a gcd, no root evaluated numerically (SymPy's
  constructions refine complex roots by bisection, which takes minutes
  at the precisions they ask).

### Fixed

- `diffgeom.Metric.geodesic_equations` of a metric with an undefined
  function of the coordinates (`[[-1, 0], [0, a(t)**2]]`) raised a
  `TypeError`: the derivative `a'(t)` was rebuilt as a derivative with
  respect to `t(s)`, which the core does not represent. The core now
  makes `Derivative(f(x), x).subs(x, g(y))` the `Subs(Derivative(f(x),
  x), x, g(y))` (SymPy keeps a derivative with respect to `g(y)`), and
  the geodesic equations substitute the paths with `subs`: `a(t(s))*
  Subs(Derivative(a(t), t), t, t(s))*Derivative(x(s), s)**2 + ...`.
- `simplify.normalform.normal_form`: the exponentials of sums which
  differ by a rational factor, `exp(x + 1)`, `exp(-x - 1)`, `exp(2*x +
  2)`, were unrelated kernels, so `exp(x + 1)*exp(-x - 1)` stayed and
  `exp(2*x + 2) - exp(x + 1)**2` was not zero. The sum is now taken
  with its content out and its sign normalised. In `diffgeom` this left
  the Christoffel symbols of `diag(exp(-x*z - 2/3), 1/2, exp(2/3))` as
  `-z*exp(-x*z - 2/3)*exp(x*z + 2/3)/2` and made
  `metric_tensor(M).covariant_derivative().is_zero` and the vanishing of
  the divergence of the Einstein tensor `False`.
- `diffgeom.Metric.inverse` of a diagonal metric with an entry which is
  zero only after simplification (`sin(x)**2 + cos(x)**2 - 1`) raised a
  `ZeroDivisionError` instead of the `ValueError` of a degenerate metric.
- `_numeric.reliable_value` (and `reliable_complex`, and the SymPy
  face) and the core's **`evalf(subs=...)`** lost digits, unnoticed, when
  a value substituted was or contained a **float**: the substitution
  evaluates, so the arithmetic of the floats was done at their own
  precision before the precision was raised, and its cancellation was
  invisible. `expand((x - 1)**20)` at `Float('1.001', 30)` was
  `-7.75e-26` (it is `1.0e-60`, SymPy's `evalf` too), `log` of it plus
  `sin(x)` was `None`. A float now denotes its exact binary number: the
  values are substituted again with their floats at each working
  precision (`core.evalf.floats_at`), doubled until two values agree.
  Values at exact numbers are unchanged; at floats the digits returned
  are now those of the exact binary number.

- `steps.equations`: a rule which divides by a coefficient depending on
  the **parameters**, or takes the leading coefficient of a polynomial,
  left out the values at which it vanishes: `a*x**2 + b*x = 1` gave the
  two roots of the formula (`{zoo, nan}` at `a = 0, b = 2`, right
  `{1/2}`), `a*x = 0` gave `{0}` (every number at `a = 0`), `a*x = 1`
  gave `{1/a}` (no solution at `a = 0`), `a*exp(x) = b` gave
  `log(b/a) + 2*pi*I*n` (no solution at `b = 0`). The new
  `ParameterCasesRule` solves the equation where the coefficient is zero
  (the parameter substituted when it is linear in one) and where it is
  not, recursively; the solutions are
  `Union(ConditionSet(x, Eq(c, 0), ...), ConditionSet(x, Ne(c, 0), ...))`.
  `solve_steps(..., cases=False)` keeps the generic solution (the
  systems, which make the cases of their unknowns themselves). Over the
  reals the parameters are now only real, not real and nonzero.
- `sets.conditionset.condition_set`: an equation or inequation between
  numbers at an element of a finite base set is decided by `equals`
  (a value far from zero, or a minimal polynomial):
  `ConditionSet(x, Eq(sqrt(x + 3), x), {1/2 + sqrt(13)/2})`, the
  solutions of `sqrt(x + a) = x` at `a = 3`, stayed unevaluated (SymPy
  keeps it too) and is now `{1/2 + sqrt(13)/2}`.
- `steps.equations` over the reals with **parameters**: solutions which
  are not real for some real values of the parameters were given as
  solutions (`x**2 = a` gave `{-sqrt(a), sqrt(a)}` at `a = -1`, `x**3 =
  a` the principal `a**(1/3)`, `a*x**2 + b*x = 1` the two roots of the
  formula where `b**2 + 4*a < 0`, `sin(x) = a` the families of `asin(a)`
  for `a > 1`), and so were the candidates of a squaring whose check
  depends on them (`sqrt(x + a) = x` kept both roots of `x**2 - x - a`,
  `-1` at `a = 2`; `sqrt(x) = a` kept `a**2` for `a < 0`; `sqrt(x - a) =
  sqrt(2*x - b)` kept `b - a` where the sides are not real). They are
  now an `Intersection` with `Reals` and a `ConditionSet` on the
  equation; `x**3 = a` is `{sign(a)*Abs(a)**(1/3)}`; `log(f) = log(b)` is
  not solved where `log(b)` may not be real. `SolvedRule.real` and the
  keyword `real` of the checked rules record it.
- `steps.equations`: a sum of logarithms equal to a number whose
  quadratic has the coefficient `exp(c)` raised `CoercionFailed` (EX not
  ported), and the numbers among the candidates of a squaring or of
  cleared denominators are checked by their values first (a candidate
  whose difference is far from zero is rejected; one at which the
  denominators, or `lhs + rhs` for a squaring, are not zero is a
  solution): the roots of Cardano's formula of `1/(x**2 + 1) + 1/(x - 2)
  = 3` took 63 seconds in the exact test.
- `steps.systems`: an equation solved for an unknown whose leading
  coefficient depends on the other unknowns (`x*y = 0` for `x`) lost the
  solutions where it vanishes (`(4, 0)` of `x*y = 0, x + y = 4` in the
  alternatives); `SubstitutionRule.exceptional` holds the systems with
  that coefficient zero. Over the reals an isolated unknown which is real
  only for some values of the others is substituted and the solutions
  which are not real are rejected.

- `solvers.recurr.rsolve_linear`: an equation whose least shift is above
  `y(n)` (`y(n + 1) = 1`, `(n + 3)*y(n + 1) = 0`) holds for `n >= 0` as it
  is written and leaves `y(0), ..., y(m - 1)` free; it was shifted down to
  `y(n)`, so that `y(n + 1) = 1` with `y(0) = 5` raised "the initial
  values are inconsistent with the recurrence" (now `Piecewise((5, Eq(n,
  0)), (1, True))`), without initial values `y(0)` was 1 (now a constant
  `C0`), and `y(n + 2) = n*y(n + 1)` tied `y(1)` to `y(0)`.
- Integral transforms (a random audit of the Laplace, Mellin, Fourier,
  sine, cosine and Hankel transforms against mpmath quadrature, about
  1500 cases): `brackets.method_of_brackets` (and `mellin_transform_series`)
  took the first closed branch of the summed bracket series, which may be
  the case of an isolated value of `s` that the summation puts first:
  the transform of `exp(-x)*sin(x/2)` was the constant `atan(1/2)` (its
  value at `s = 0`) for every `s`; it is now the generic formula, with
  `Eq(s, 0)` as a case. The numerical value of the core's `meijerg` at a
  polar argument beyond the principal sheet (`polar_lift(s)**2` with `s`
  in the left half-plane, `exp_polar(3*I*pi/2)`) was that of the
  principal sheet: the Laplace transform of `sqrt(t)*erfc(2*t)`,
  `meijerg(..., polar_lift(s)**2/16)`, evaluated wrongly at `s = -1/2 +
  I/2` (SymPy's `evalf` of `polar_lift` has the same fault, so the SymPy
  face's value must be evaluated with the core or written with
  `exp_polar`).

- Leading terms and series of special functions (the core): the leading
  term of a function without a rule of its own is that of its series where
  an argument vanishes (`polylog(2, x)`, `loggamma(x)`, `lowergamma(a, x)`,
  `expint(2, x)`, `elliptic_k(x)`, `airyai(x)` raised NotImplementedError),
  where the function is infinite (`elliptic_k(1 - x)` is `-log(x)/2 +
  2*log(2)`) and where an argument goes to an infinity and the class has an
  asymptotic series (`loggamma(1/x)`, `expint(2, 1/x)`, `airyai(1/x)` were
  the nodes themselves). New series: `lowergamma(a, z)` and `uppergamma(a,
  z)` at `z -> 0` (DLMF 8.7.1, 8.2.3, 8.4.13; `lowergamma(a, x)` was
  `0**(a - 1)*x + ...`), `expint(nu, z)` at 0 for an order which is no
  integer (DLMF 8.19.10; `expint(1/3, x)` was `expint(1/3, 0) - ...`,
  without `gamma(2/3)/x**(2/3)`; an order which may be an integer now
  raises PoleError), the asymptotic series of `airyai` and `airybi` at
  `oo` and `-oo` (DLMF 9.7). A function of an argument which tends to its
  limit faster than any power (`besselj(0, exp(-1/x))`) has the series of
  its value there plus the order term, and the leading term of that value
  (or of the function in the argument: `besselj(1, exp(-1/x))` is
  `exp(-1/x)/2`); the leading term of `gamma(1 + exp(-1/x))` was `nan`.
  The series of a product with a factor whose series is written as a
  product with a sum (the asymptotic series of `_besseli`) is distributed
  first (its terms after the first were dropped).
- `integrals.marichev.mellin_integrate` (and `definite_integral`): a sum
  whose terms converge on no common strip (`x**(a - 1)*(log(1 + x) - x)`,
  `exp(-x) - 1 + x`, `besselj(0, x) - 1`, `atan(x) - x`, `cos(x) - 1`)
  is the sum of the continuations of the transforms of its terms (the
  powers of `x` add nothing) on the strip of the whole integrand: `pi/(a*
  sin(pi*a))` for `-2 < a < -1`; it was left unevaluated. A product with
  a sum (`x**(a - 1)*(x/(1 + x)**2 - exp(-x))`) is distributed before the
  table is read. The order at infinity of `besselj` and `bessely` of a
  real order is found (an oscillation times `x**(-1/2)`), and that of a sum
  whose first term cancels from the series to the fourth order
  (`x/(1 + x) - 1 + exp(-x)`, which held for `a < 0` instead of `a < 1`).
  (`log(1 + x) - c/(1 + x)` and `log(1 + x) - exp(-x)` converge for no
  `a`: they stay unevaluated.)
- `_special_values`: the real roots of an irreducible polynomial of degree
  three to six which are no small radicals are candidates of the isolated
  values, as cosines for a cubic with three real roots whose angle is a
  rational multiple of `pi` (`a**3 - 3*a + 1`: `2*cos(2*pi/9)`,
  `2*cos(4*pi/9)`, `-2*cos(pi/9)`, whose radicals are complex) and as
  `CRootOf` otherwise; the real root of a binomial as its radical
  (`2**(1/3)`). `replaced_at_point` substitutes such a point with the
  polynomials in the parameter reduced by its minimal polynomial, so that
  those which vanish there are 0; `definite_integral` and
  `indefinite_integral` use it (`with_special_values(...,
  algebraic_points=True)`), so that the integral of `exp((a**3 - 3*a +
  1)*x)` over `(0, 1)` has the case `1` at the three roots (it had none).
  The sums do not yet (their substitution is their own).
  `condition_point` reads `Eq(a, CRootOf(a**3 - 4*a + 1, 0))`. The points
  where the branch taken is undefined are tried before those left to the
  fallback, the simpler first, within the budget of the cases (`x**(a -
  1)*(exp(-x) - 1/(1 + x))` lacked its case `a = 0`); the cases found
  keep the order of the points.
  The branches of the value after the cases are pruned against them: a
  branch at a point of a case in another form (`Eq(a, CRootOf(a**3 - 3*a
  + 1, 0))` after `Eq(a, -2*cos(pi/9))`) is dropped, and a condition which
  only excludes the points of the cases (inequalities with the roots, for
  a real `a`) is `True`, the branches after it dropped: the integral above
  for a real `a` is `Piecewise((1, Eq(a, -2*cos(pi/9)) | ...), ((exp(c) -
  1)/c, True))` (it had the generic branch under four disjunctions of
  inequalities and four unreachable unevaluated integrals).

- `solvers.solvers.solve_system`: a polynomial system whose lexicographic
  Gröbner basis is in shape position, `[u_1 - p_1(v), ..., q(v)]` with an
  irreducible factor of `q` of degree three or more, is solved by the shape
  lemma: at each root `r` of each factor `q_j`, `u_i` is the remainder of
  `p_i` by `q_j` at `r`, with no substitution, cancellation or zero test of
  the radicals (only a vanishing denominator of the equations is still
  checked). The general pair of quadrics `[3*x**2 + 4*x*y - 3*x - 5*y**2 +
  2, 4*x**2 - 5*x*y + 4*x + 5*y**2 + 5*y + 2]` took more than ten minutes
  and takes 0.4 s; the coordinates other than the last are now written as
  polynomials in the root of the last one.
- `integrals.marichev.mellin_integrate` (and through it
  `definite_integral`): the value of `x**alpha*h(x)`, `h` a sum free of the
  parameters, holds on the whole strip of convergence of `h` (its order at
  0 and its decay at infinity), not only where every term converges, the
  formula being the analytic continuation: `x**(a - 1)*(exp(-x) -
  exp(-2*x))` over `(0, oo)` is `gamma(a) - gamma(a)/2**a` for `a > -1`
  (it was `a > 0`), `x**(a - 1)*(cos(x) - cos(2*x))` holds for `-2 < a < 1`.
- `_special_values`: the poles of `gamma` (its argument at 0, -1, -2) are
  candidates of the isolated values, which gives those values their cases:
  `log(2)` at `a = 0` for the integral above (it was `nan`), `EulerGamma/2`
  for `exp(-x**2) - exp(-x)`. Small real radicals of degree three and more
  (at most eight operations) are listed among the real roots of a
  polynomial in one parameter: `indefinite_integral(1/(x**3 + a*x + 1), x)`
  has the case `a = -3*2**(1/3)/2`, the double root of the denominator,
  where its `RootSum` degenerates. (The roots of an irreducible cubic with
  three real roots are complex radicals and are still not listed.)
- `integrals.definite`: the quadrature which checks the values trusted a
  rule that does not converge when its error was small against its own
  huge number (`-9.3e20` for `x**(-1/8)*sin(x)` over `(0, oo)`), and
  refuted the right value of the Mellin method: `x**(a - 1)*sin(x)` over
  `(0, oo)` was left unevaluated. The oscillatory quadrature splits off the
  head of the range when the sums over two periods disagree, and gives
  nothing for an integrand that does not decay (`cos(x) - cos(2*x)` over
  `(0, oo)`, which it summed to 0).

- `sets.conditionset.condition_set`: an element of a finite base set at
  which a relation of the condition compares numbers which are not real is
  dropped (it raised `NonRealComparison`; the points of a `PointSet` were
  dropped already): `solve((asin(x) <= 1/2) & Eq(tan(x), 1), x,
  domain=Interval(-6, 6))` failed.

- Indefinite integration (round 26, a random audit of `indefinite_integral`
  against mpmath: derivatives at real and complex points, increases on real
  intervals against quadratures, the parameters at their special values):
  the antiderivatives of `1/(x**3 + a)`, `1/(x**4 + a)`, `x/(x**3 + a)`
  had no case at `a = 0`, nor `1/(a*x**3 + x + 1)` at `a = -4/27`: the
  leading coefficient of the polynomial of a `RootSum` vanished there,
  and the sum over the remaining roots was no antiderivative (now
  `Piecewise((RootSum(...), Ne(a, 0)), (-1/(2*x**2), True))`); the
  antiderivative of `1/(x**3 + 1)**(1/3)` had an arctangent which jumped
  by `pi` at `x = -3**(1/3)/3` (the orientation whose denominator does
  not vanish where the radicand is positive is taken); `1/(sqrt(x) +
  x**(1/3))` (a radicand of degree one) gave logarithms of components
  whose poles cancel, `2*I*pi` off on `0 < x < 1`, now one rational
  integral in `t = x**(1/6)`, `6*x**(1/6) - 3*x**(1/3) + 2*sqrt(x) -
  6*log(x**(1/6) + 1)`; rational functions of `sin` and `cos` take
  Bioche's substitutions `u = cos(x)`, `sin(x)`, `tan(x)` before
  `tan(x/2)` (`1/(1 + a*sin(x)**2)` had logarithms which jumped at `x =
  0` for `a > -1`; `atan(tan(v))` is written `v`); the trigonometric
  families take arguments with a common shift (`tan(2*x + 2)` gave the
  Risch algorithm's `-log(tan(2*x) - 1/tan(2))/2 + ...`, which jumped by
  `I*pi/2` at `x = -pi/4`; now `-log(cos(2*x + 2))/2`); the integrals by
  parts of `p(x)*acosh(c*x)` and `acosh(c*x)**2` took `sqrt(x**2 - 1)`
  for `sqrt(x - 1)*sqrt(x + 1)`, wrong for `x < -1` and off the real
  line; `1/(x*sqrt(Q))` with a negative constant term had GR's
  `asin((2*c + b*x)/(sqrt(x**2)*sqrt(b**2 - 4*a*c)))`, not analytic, now
  `atan((2*c + b*x)/(2*sqrt(-c)*sqrt(Q)))/sqrt(-c)`; and a `Piecewise`
  candidate was accepted on the points of one branch when the others had
  no numerical value (the Meijer G antiderivative of `sqrt(Abs(x + 1))`,
  `I` times the right one for `x > 1`): a branch must be tested.
- Special functions (round 25 of the functions and series audit, against
  mpmath; SymPy has each of these bugs too): `Ei(x).rewrite(Shi)` (`Si`,
  `Ci`, `Chi`), `rewrite(expint)` and `rewrite(uppergamma)` of a symbol
  with no assumption had the forms of a number off the negative axis, off
  by `I*pi` at `x = -3`, and `Shi(x).rewrite(Ei)`, `Chi(x).rewrite(Ei)` by
  `-I*pi/2` and `I*pi/2`: the forms of a complex `x` which may be negative
  carry the logarithms which vanish off the axis (`Chi(x) + Shi(x) -
  log(x)/2 - log(1/x)/2`); `asech(x).diff(x)` of such an `x` had the sign
  of the other side of the cut `x < -1` (`sqrt((1 - x)/(1 + x))/(x*(x -
  1))` now, SymPy's form for a principal root such as `sqrt(x)`); `conjugate(assoc_laguerre(n, a,
  x))` kept the degree `n`, `conjugate(assoc_legendre(n, m, x))` kept the
  degree and conjugated on the cuts `|x| > 1` (it is left unevaluated
  there), `conjugate(Ynm(n, m, theta, phi))` used `(-1)**m*Ynm(n, -m,
  theta, phi)` for complex angles and orders of any kind (integer orders
  and real angles now); the numerical value of `AssocLegendre(1, 1, 2)`
  raised mpmath's `TypeError`; `jacobi(3, -1, -1, 11)` was `nan` (`rf(0,
  3)/rf(-1, 3)` times a Gegenbauer polynomial; 660) and the node
  `Jacobi(7, -7, -12, -7)` had mpmath's `nan` (5406720);
  `fibonacci(x).rewrite(sqrt)` (`GoldenRatio`) and `lucas(x).rewrite(sqrt)`
  were Binet's forms, not real between the integers, for an `x` not known
  to be an integer: `(phi**x - cos(pi*x)*phi**-x)/sqrt(5)`, the value of
  the node, now; `rf(x, k).rewrite(gamma)` and `ff` of a complex `x`
  raised a `NonRealComparison` (and so did the value of
  `hyper([], [3 - 3*I], z).rewrite(Sum)`); `rf(x, k)`, `ff(x, k)` were not
  integers (and so not zero) when `x` or `k` was not known to be one, nor
  `binomial(n, k)` for a noninteger `k` (`rf(x, 0) = 1`, `binomial(-49/2,
  59/2) = 0`); `betainc` and `betainc_regularized` were real for any real
  arguments (`betainc(12, -11, 0, 7)` is `-4.16 + 3.14*I`): on `[0, 1]`
  only, with `a > 0` where an end may be 0 and `b > 0` where it may be 1.
  The numerical value of `erf2(x, y)` was `erf(y) - erf(x)` at the
  working precision: `erf2(55/2, 12)` (`-1.36e-64`) was `0.0`; it is a
  difference of `erfc` on the side where both are near 1, and the bits it
  loses raise `evalf`'s precision as a sum's do
  (`core.evalf.record_cancellation`, public now).
- `limit(sinc(x), x, 0)` and every limit through the leading term of
  `sinc` at its removable singularity raised `NotImplementedError` (SymPy
  too); `sinc` takes the leading term of `sin(x)/x` there.
- **Changed**: `motzkin(n)` is the Motzkin number `M_n` (`1, 1, 2, 4, 9,
  21, ...`); it was SymPy's, `M_(n - 1)` (`motzkin(2) = 1`, `motzkin(5) =
  9`), against SymPy's own `find_first_n_motzkins`. `to_sympy` writes it
  as `motzkin(n + 1)`.
- `evalf` of a sum of large terms which cancel: the working precision
  stopped `4*prec` bits above the precision asked whatever the size of the
  terms, so `erf(x).rewrite(fresnels)` at `24 + 9*I/5` (terms of
  `10**248`, the value 1) was `0.0` and `airyai(x).rewrite(hyper)` at 40
  was `7.3e-40` for `6.4e-75`; the size of the terms (up to 8192 bits) now
  adds to the largest working precision.

- Sums at the points made of a value of a parameter and one of the upper
  limit (round 22 of the concrete audit): `zeilberger_sum`, `summation`
  (`concrete.summations` and `concrete.karr`) compare a closed form with
  the sum of the terms at the values of a parameter where, the limit at
  `-4, ..., 5` terms substituted, a denominator vanishes or a gamma
  function, rising factorial or hypergeometric parameter is a small
  integer, and give each point where the closed form is undefined or
  another number (in either order of the substitutions) a case
  (`concrete._sum_checks.with_cases_at_joint_points`): the sum of
  `(-1)**k*binomial(n, k)/binomial(a + k, k)` from 0 to `n` was `a/(a +
  n)`, 0 at `a = 0, n = 0` where it is 1 (`Eq(a, 0) & Eq(n, 0)` now); from
  2 to `n + 1` it was -1 there instead of 0;
  `RisingFactorial(1 - a, n)/gamma(n + 1)` was `nan` at `a = 0` and
  negative `n` (empty sums). A value of the parameter at which the closed
  form is wrong farther from the start too gets a case of its own: the sum
  of `(-1)**k*binomial(a, k)/((k + 1)*RisingFactorial(a, k))` from 1 to `n`
  was -1 at `a = 1` for `n >= 4` instead of -1/2. The candidates include
  the bases of powers whose exponent is negative at the point (`(1 -
  a)**(n - 2)` at `n = 1`) and closed forms which are sums of `Piecewise`
  with unevaluated sums in their branches: the sum of `a**k*(a - 4*k**2 -
  5*k/3 - 1)` from -1 to `n` was `nan` at `a = 0, n = -2`, an empty sum.
- The telescoped Gosper closed form of `summation` gets a case at every
  zero of its denominator in a parameter, not the first one only (SymPy's
  rule): the sum of `k*binomial(a, k)/binomial(n, k)` from 1 to `n` was
  `nan` on `a = n + 2`.
- `hyper` no longer cancels equal parameters which are nonpositive
  integers (SymPy does): the series ends there, `hyper((0,), (0,), z)` is
  1 (it was `exp(z)`), `hyper((-1,), (-1,), z)` is `1 + z` (mpmath's
  values); the radius of convergence of such a series is `oo`.
- `lowergamma(s, x)` is `zoo` at a nonpositive integer `s` and a nonzero
  number `x` (SymPy leaves `lowergamma(0, 1)`), and its poles are
  candidate special values: `E*(a - 1)*lowergamma(a - 1, 1)` in the sum
  of `1/RisingFactorial(a, k)` from 0 to `n` was 0 at `a = 1`, a wrong
  value for every `n`; that point has its case now.
- The closed forms of infinite sums by `hyperexpand` lose their polar
  numbers on the principal sheet (`concrete._sum_checks.principal_polars`):
  the sum of `1/((a + k)*factorial(k))` from 0 to `oo` is
  `exp(-I*pi*a)*lowergamma(a, -1)`, it was
  `exp(-I*pi*a)*lowergamma(a, exp_polar(I*pi))`, which had no numerical
  value.

- Wrong values of sums and products found by a random audit of
  `concrete.summations.summation`, `concrete.products.product`,
  `concrete.zeilberger.zeilberger_sum` and `concrete.gosper.gosper_sum`
  against exact sums of the terms (fractions, at the special values of the
  parameter and of the upper limit, `n = -3, ..., 6` with Karr's
  convention) and mpmath's `nsum`/`nprod` at 40 digits for the infinite
  ones:
  - the hypergeometric series of a term by the ratio of its consecutive
    terms ends at a zero of the term, where the later terms need not
    vanish: `summation((k - 10)/((k - 1)*k*(k + 2)), (k, 2, oo))` was
    `-76/55` (the terms from 2 to 9) instead of `-4/3`; such a series is no
    longer used, and a zero which depends on a parameter gets a condition
    (the sum of `(k*(a - 2) + 5/4)/((a + k)*(k + 2)*(a + k + 1))` from 0
    was `10/21` at `a = 3/4` instead of 0.2295..., the sum of `(a/2)**k*(a
    + k*(a - 2) + 2)` from 1 was `5/4` at `a = 1` instead of 1); the series of the tail
    from `n + 1` gets the condition that it reaches no such zero: the sum
    of `binomial(n, k)**2/2**k` from 0 to `n - 1` was 104 at `n = -3`, where
    it is 0; a finite series past the zero of a rising factorial in the
    denominator, `RisingFactorial(a + 1, k)` at a negative integer `a`, is
    no longer used there: the sum of `2**k*binomial(n, k)/RisingFactorial(a
    + 1, k)` from 1 to `n` was `exp(-2) - 1` at `a = -2, n = 1` (by
    `hyper((-1,), (-1,), -2)`, its equal parameters cancelled) instead of
    `-2`;
  - the sum of `a**(-k)` from 0 to `n` was 0 at `a = 0, n = 0` (the
    parameter substituted first), where it is 1: the cases at a zero base
    of a power in the limit are also made where the closed form is a
    number other than the sum;
  - a closed form undefined at the small ends of the range (the empty sum,
    and the sums of one or two terms, also Karr's negative ones) gets a
    case there: the sum of `(-1)**k*binomial(n, k)/(k + 2)` from 0 to
    `n - 1`, telescoped by its Gosper certificate, was `nan` at `n = 0`;
    a closed form with `zoo` or `nan` among its terms (the sum of `1/(k*(k
    - 1))` from 1 to `n` was `zoo - 1/n`, also at the empty sum `n = 0`) is
    left unevaluated;
  - a quotient `gamma(u)/gamma(u + m)` of an integer shift `m` is written
    as a rising factorial: the sum of `binomial(a, k)/2**k` from 2 to `oo`
    was undefined at every negative integer `a`; divergent series
    `lerchphi(1, 1, z)` whose coefficients add up to 0 are written
    `-digamma(z)` (the sum of `1/(k**2 - a**2)` from 1 to `oo` had no
    value at any `a`);
  - `product` gets the cases of the isolated values of the parameters
    (`with_product_special_values`, the new argument `special_values`):
    the product of `a*k + 1` from 1 to `n`, `a**n*RisingFactorial(1 + 1/a,
    n)`, is 1 at `a = 0`;
  - `zeilberger_sum` compares its closed form with the sums below the
    start of the recurrence and gives it the condition `n >= m` when it is
    shown wrong at `m - 1`: `zeilberger_sum(binomial(n, k), (k, 0, n))` is
    `Piecewise((2**n, n >= 0), (Sum(...), True))` for an integer `n` which
    may be negative (`2**n` for a nonnegative `n`); the sum of
    `(-1)**k*binomial(n, k)*binomial(n + k, k)` from 0 to `n` was `(-1)**n`
    at `n = -1`, an empty sum; its closed forms write `gamma(u + n)/gamma(u)`
    as `RisingFactorial(u, n)`: the sum of
    `(-1)**k*RisingFactorial(a, k)*binomial(n, k)/factorial(k)` from 1 to `n`
    was `-1 + gamma(n - a + 1)/(gamma(1 - a)*gamma(n + 1))`, -1 at `a = 1,
    n = 0`, an empty sum (`gamma(n + 1)/RisingFactorial(a, n + 1)` for the
    sum of `(-1)**k*binomial(n, k)/(k + a)`, formerly
    `gamma(a)*gamma(n + 1)/gamma(a + n + 1)`), and they get the cases at
    the zero of the base of a power in `n` (the sum of
    `k*(-a)**k*binomial(n, k)` from 0 to `n`, `(-1)**n*a*n*(a - 1)**(n -
    1)`, was undefined at `a = 1, n = 0`).
  - `series.limitseq.limit_seq` writes the polygamma functions of an
    argument which tends to `-oo` in a closed form of sums by the
    reflection formula (or gives up): with the closed form now found for
    `Sum(n/((k + n)*(k - n + 1/3)), (k, 1, 2*n))`, its limit was
    `-log(3)/2`, without the term `sqrt(3)*pi/6` of the pole at `k = n -
    1/3`; `limit_seq(polygamma(0, n + 1) - polygamma(0, 4/3 - n), n)` is
    `sqrt(3)*pi/3` (it was `None`).

- Wrong values of integrals found by a random audit of
  `integrals.definite.definite_integral` and
  `integrals.indefinite.indefinite_integral` against mpmath (quadrature at
  30 digits, difference quotients at 40 digits for the antiderivatives;
  1130 definite integrals in seven families, rational times trigonometric
  functions over `(0, oo)` and the real line, rational times exponentials,
  rational functions with algebraic coefficients, exponentials with a
  pole in the exponent, `Abs`/`sign`/`floor`/`Max`/`Min`, the cases of a
  parameter, divergent integrals; 480 antiderivatives in four, rational
  functions with algebraic coefficients, `RootSum`s, a parameter,
  `Abs`/`sign`/`Max`/radicals; 70 chosen by hand; each at up to eight
  values of a positive, real or complex parameter, the boundaries and the
  isolated values among them):
  - the isolated values of a parameter where a value with a periodic
    denominator is `0/0` inside the strip of its condition get their cases
    (`_special_values`: the zeros of `sin(pi*a)` inside the bounded window
    of a condition, also written `Max(0, a) < Min(1, a + 1)`, are
    candidates): `x**a/(1 + x)**2` over `(0, oo)` was `pi*a/sin(pi*a)`,
    `nan` at `a = 0` where the integral is `1`; `x**a/(x**2 + 1)**2` at
    `a = 1` (`1/2`), `x**a/((x + 1)*(x + 2))` at `a = 0` (`log(2)`);
  - a divergent integral times a parameter, `oo*a`, gets the case of the
    zeros of the parameter (`a*exp(1/x)` over `(0, 1)` was `nan` at `a =
    0`, where it is `0`);
  - `integrals.residues.fourier_integral` takes the real or imaginary part
    of the residue sum only for a real rational factor: the integral of
    `(1 + I*x**2)*cos(3*x)/((x**2 + 3)*(x**2 + 4))` over the real line was
    its real part alone;
  - `integrals.parametric.parametric_integral` (differentiation under the
    integral sign) integrates the derivative back along the real line of
    the parameter: for a parameter not known to be real the value holds
    under `Contains(p, Reals)` as well (`exp(-a/x)/x` over `(0, 1)` was
    `-Ei(-a)` for `Abs(arg(a)) < pi/2`, wrong by `I*pi` off the real line);
  - `integrals.indefinite.indefinite_integral`: a value of the
    parameters at which the base of a negative power or the argument of a
    logarithm `u + v*sqrt(R)` vanishes on a whole interval (its norm
    `u**2 - v**2*R` free of `x` is zero) gets its case: the antiderivative
    of `sqrt(x**2 + a)` was `(x + Abs(x))**2/8` at `a = 0`, constant for
    `x < 0`; it is now `Piecewise((..., Ne(a, 0)), (x**2*sign(x)/2,
    True))`, and `1/sqrt(x**2 + a)` gets `log(x)*sign(x)` at `a = 0`.

- `assumptions.refine.refine` raised `ValueError: The argument '_z**(1/3)'
  is not comparable` from `Max` when an assumption such as
  `Max(z**(1/3), 1) > z` was rewritten with the negative dummy of `z`
  (`z < -3/4` makes `z**(1/3)` non-real): such a conjunct is now dropped
  from the predicates, and an expression which does not evaluate with the
  dummies is returned as it is.

- `solvers.isolation.TranscendentalRoot`: its variable is bound under
  `xreplace` too, as under `subs`: a value for it leaves the root alone and
  a symbol renames it (`(n > TranscendentalRoot(n + exp(n)/5, n, -1/4,
  -1/8)).xreplace({n: 2})` raised `TypeError`).

- `solvers.recurr.rsolve_linear` with initial values before the index
  from which the d'Alembertian solutions satisfy the recurrence: the
  constants were fitted there, and `(n + 1) y(n + 2) - (n + 1) y(n + 1) +
  2 y(n) = n 3**n`, `y(0) = 0`, `y(1) = 3` gave `3/2` at `n = 2` instead of
  `3` (and `(n + 2) y(n + 2) + (n + 1) y(n + 1) + 2 y(n) = n!` declared any
  initial values inconsistent). The sequence is now run from the initial
  values up to that index, the constants are fitted after it, and the
  points before it where the closed form differs are `Piecewise` cases
  `Eq(n, m)`.

- `assumptions.solve.solve`:
  - a system of inequalities (or of equations with infinitely many
    solutions) in several unknowns reads their flags, the statements
    `Contains(x, Integers)` and `domain=Integers`: `solve([m + n < 4, m >
    0, n > 0], [m, n])` is over `ProductSet(Integers, Integers)` for
    integers (it was all the real points), `solve([p + q < 1], [p, q])`
    has `p > 0` and `q > 0` for positive symbols (it was `q < 1 - p`),
    `solve(Eq(k + m, 3), [k, m])` has `k > 0` for a positive integer `k`;
    the bound symbols of these sets carry no flags.
  - `exp(u) op a`, `u**(1/n) op a` with a real parameter are solved by
    cases: `exp(x) > a` is `x > log(a)` for `a > 0` and the real line for
    `a <= 0`, `sqrt(x) > a` is `x > a**2` for `a >= 0` and `x >= 0` for
    `a < 0` (they were left as a `ConditionSet`), polynomial inequalities
    in one exponential or root as well; `exp(sqrt(x)) > -1` is `[0, oo)`
    (it was the whole real line).
  - cubic and quartic equations with two parameters which ran into the
    time limit (`x**3 + (a + 1)*x**2 + (b**2 + 1)*x - 3 = 0` under `x <=
    b`, `b**2*x**3 + x**2 + (1 - a)*x - b = 0`): a sample point of the
    cylindrical decomposition over an algebraic number uses the root over
    its field as primitive element, and the norms are computed from power
    sums (minutes before, about a second now); where the decomposition
    still does not end in time, the roots come under the statements at
    them instead of Cardano's formulas.

- Definite integrals of rational functions with a linear factor `r*x - s`
  have real logarithms: `1/((s + x)*(r*x - 1))` over `(0, 1)` had
  `log((r - 1)/r) - log(-1/r)`, complex for `0 < r < 1`, and a case of its
  own at `r = 0`, in place of `log(1 - r)`.

- `jn`, `yn`, `hn1` and `hn2` of an integer order had the wrong sign at a
  negative argument (`jn(1, -1)` evaluated to `0.301`, it is `-0.301`), as
  in SymPy, also when rewritten with `besselj` and `bessely`.

- Limits and series of functions at a singular point of their own: `yn`,
  `hn1`, `hn2`, `hankel1`, `hankel2` (and `jn` of a negative or fractional
  order) at 0, `dirichlet_eta(s, a)` and `lerchphi(z, s, a)` at integers
  `a <= 0`, `Li` at 1. The node at the point had no value and counted as a
  finite constant: `limit(x*yn(1, sqrt(x)), x, 0)` was `0`, is `-1`;
  `limit(sqrt(x)*hankel1(1, sqrt(x)), x, 0)` was `0`, is `-2*I/pi`. The
  nodes now evaluate (`yn(1, 0)` is `zoo`, `Li(1)` is `-oo`). `bessely` of
  a negative order which is not an integer has the right leading term, and
  `limit(x*bessely(s, x), x, 0)` is no more `0` for every `s`.
- `solvers.lie`: `check_symmetry` rejected true symmetries (issue #76).
  The published symmetries of `y'' = f(x + y)` and of the other equations
  of the issue with one arbitrary function of a compound argument were
  accepted again with the equality of `Subs` nodes (334a2009); now also
  those of equations with symbolic powers (`(lam*(u + mu)**nu*u_x)_x`,
  CRC Handbook 1, 10.11: `b**(n + 1)` and `b**n` are related, also with
  exponents rational in the parameters), of coupled systems (the
  derivatives solved for no longer occur in the values of each other: the
  scalings of the shallow water, gas dynamics and MHD equations were
  rejected, and `symmetries` did not find them), and of equations with
  derivatives of functions of several compound arguments
  (`f(u - x, t*(u - x))`: the new `solvers.undefinedpartials` writes every
  partial derivative in one form). `leading_derivatives` solves the
  equations of a system together: no value contains a derivative solved
  for, and an equation which follows from the others is left out.
  `infinitesimal_condition` returns `0` for a condition it proves zero.
- `solvers.pde.check_pde_solution` and `solvers.ode.check_ode_solution`
  recognise solutions with functions of several compound arguments
  (`u = f(x + t, (x + t)**2)` of `u_xx = u_tt`).
- `interop.from_sympy` converts SymPy's derivatives by functions,
  `Derivative(k(u(x)), u(x))` (how SymPy writes `diff(k(u(x)), x)`), to
  `Subs(Derivative(k(_xi), _xi), _xi, u(x))`; they raised `TypeError`.
  `Derivative(k(u(x), x*u(x)), u(x))` still does: it is ambiguous in SymPy.

- Definite integrals with two parameters name the curved walls between two
  regions with a value: `1/((t**2 + b**2)*(a*t**2 + 1))` over `(0, oo)` has
  the case `pi/(4*Abs(b))` at `a = 1/b**2`, which the condition
  `Ne(a*b**2, 1)` left out without a word. The wall `a = b` of
  `1/((t**2 - a*t + 1)*(t**2 - b*t + 1))` over the line has its value
  whatever the time limit (powers of a quadratic denominator are reduced at
  once), and a case takes the short value of its neighbour where that holds.
- `definite_integral` has the cases of two real parameters for integrands
  with exponentials (`exp(-b**2*t)/sqrt(a + t)` over `(0, 2)` came back
  unevaluated), and the antiderivative of an exponential times a
  half-integer power of a linear function is written with the error
  function at once, where the check of a hypergeometric form took the
  time limit and the answer changed from a run to the next.
- **More cases of `definite_integral` have their values**, found by a
  random comparison of every case with quadrature: square roots of a
  quadratic over a half-line (`1/(sqrt((a + t)*(t + 1))*(t + 1)**3)` over
  `(1, oo)` had none), whose antiderivatives get their limits at infinity
  from the leading terms; `(t + 1)/(sqrt(a - t**2)*(t**2 + 1))` for `0 < a
  < 9`; `t/sqrt(t**3 + t + a)` over `(0, 2)`; `1/sqrt(t*(t**2 + a))` over
  the whole line for `a < 0`; `1/((t**2 - a*t + 1)*(t**2 - b*t + 1))` over
  the whole line. The isolated real point of a curved wall is a case
  (`Eq(a, 1) & Eq(b, 0)` for `1/((t**2 + a)*(t**2 - b*t + 1))` over `(-1,
  1)`), and cases which cover the real line are not followed by the
  unevaluated integral.
- **`definite_integral` has the cases of a real parameter for integrands
  with exponentials**: `exp(-a*t)/sqrt(t)` over `(0, 3)` had a value for
  `a >= 0` alone, `sqrt(t + a)*exp(-a**2*t)` over `(0, 3)` and
  `exp(-a**2*t)/sqrt(t)` over `(1, 2)` none. The line of the parameter is
  cut where the leading coefficient of an exponent vanishes, and the
  antiderivatives of a half-integer power times an exponential are error
  functions where the sign of the coefficient is known.
- Square roots of a cubic or quartic with a quadratic factor whose two
  real roots have a square root of the parameter (`sqrt(t*(t**2 - a))`,
  `sqrt((t - 1)*(t**2 + a*t + 1))/(t + 2)**2` for `a < -2` and `a > 2`)
  are reduced to Legendre's integrals in the root as the parameter;
  `sqrt(t**3 - a)/(t + 1)` over `(0, 1)` has its value for `0 < a < 1`.
- The check of a value against the quadrature does not refute one whose
  terms cancel beyond the working precision (`exp(a**3)*(1 -
  erf(a**(3/2)))` at `a = 11` was an exact 0).
- No case of a definite integral under a contradiction (`(a > 0) & (a <
  0)` for `exp(-a*t)*log(t)` over the line), a condition on `arg(1/a)`
  is one on the sign of a real `a`, an integral which converges at an
  isolated value alone has that case (`a/(t**2 + a*t)**2` over `(-1, 1)`
  at `a = 0`), and the walls `a = b` between two regions with a value
  which are not computed are named cases with the unevaluated integral.
- **`sqrt(t**3 + t + a)/(t + 3)**3` over `(0, oo)` has its value for `a
  < 0`**, which was a named case with the unevaluated integral: on the
  principal branch, `I` times the integral of the root of the opposite
  radicand up to the real root `r`, plus the integral above it. The
  reduction to Legendre's integrals did not place the mirror image of
  the pole `-3` under the cosine map, which is in the range for `1/2 < r
  < 1` alone; the finite parts are now taken in one form which holds on
  both sides, and the points at which it does not (`a = -5/8, -2, -68`)
  are cases of their own.
- `elliptic_integral` leaves out of its condition every isolated value of
  the parameter at which a part of the value is not defined: the value
  of `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` divided by zero at `a =
  -5/4 - 3*sqrt(3)/4` and `a = -5/4 + 3*sqrt(3)/4`, which are cases of
  the definite integral now.
- `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` takes a bit more than half
  of its time (54% of the function calls): the values whose undefined
  points are known are not searched for them again, the checks use a
  quadrature in the variable which takes the ends of the range out, and
  the cuts of the line are reduced to Legendre's integrals first.
- `definite_integral` and the antiderivatives of **rational functions
  with parameters** whose denominator factors: the partial fractions are
  integrated one by one, in the arithmetic of `QQ(a, ...)` instead of
  the one on expressions (a hundred times slower). `(t + 1)/((t**2 +
  1)*(t + a + 1))` over `(0, 3)` has its cases in 2 s, it was left
  unevaluated after 23 s, and the logarithms no longer have poles at
  values of the parameters at which the integral is an ordinary one.
- **Limits from wrong leading terms** (SymPy has the same errors):
  `limit(coth(x) - 1/x, x, 0)` was `-oo` (is 0), `limit(gamma(x) -
  coth(x), x, 0)` `oo` (is `-EulerGamma`), `limit((sech(x + 1) -
  1/cosh(1))/x, x, 0)` 0, as every difference quotient whose leading
  coefficient is zero in a hidden form, `limit(LambertW(x - exp(-1)) + 1,
  x, 0)` 1 (the series of `LambertW` at 0 used at every point),
  `limit(elliptic_e(sqrt(x)), x, 0)` `zoo` (is `pi/2`), `limit(factorial(x
  - 2) + 1/x, x, 0)` `oo` (is `EulerGamma - 1`), `limit((erf(1/x) + 1)/x,
  x, 0, '-')` `-oo` (is 0).
- **Limits from the left with roots inside**: `limit((exp(sqrt(-x)) -
  1)/x, x, 0, '-')` was `oo` (is `-oo`), as with every function whose
  series in `sqrt(x)` was taken at `x > 0`. Difference quotients of
  `sqrt(-x - I)*besseli(1/2, x + I)` at 0 were 0. `limit((sign(x + I) - I)/x,
  x, 0)` was 0 (is 1), `limit(li(-x), x, 0)` and `limit(Ei(I - 1/x), x,
  0)` 0 (are `I*pi`), `limit(x*erfcinv(2*x**2), x, 0)` `oo` (is 0; now
  unevaluated).
- **Functions without an expansion at infinity**: `limit(x*lucas(-1/x), x,
  0)`, `limit(x*zeta(-1/x), x, 0)` and `limit(exp(-1/x)*catalan(1/x), x,
  0)` were 0, the function being taken for a constant; a limit which the
  values of the expression go away from is left unevaluated. `zeta(s, oo)`
  is 0 for `re(s) > 1` only (it was 0 for every `s`): `limit(zeta(1/2,
  x)/sqrt(x), x, oo)` is -2. A time limit
  which ended a `limit` no longer changes the later ones.
- **`floor`, `ceiling` and `frac` of complex arguments**: the limit of
  `floor(sqrt(x))` at 0 from the left was -1 (is 0), that of `frac(I*x)` 0
  (is `I`): the real and the imaginary part are rounded apart.
- **Gamma functions at `-oo`**: `limit(gamma(-x)/gamma(-x - 1), x, oo)` was
  1; it is `-oo`. `gamma` and `polygamma` are reflected
  (`sympy_extras.series.reflection`), and a limit with `gamma(-oo)` or
  `uppergamma(-oo, 1)` stays unevaluated.
- **Oscillations inside functions next to a vanishing term**:
  `limit(sqrt(atan(sin(x)) + 2) - exp(-x), x, oo)` was `sqrt(2)`; it is
  `AccumBounds(sqrt(2 - pi/4), sqrt(pi/4 + 2))`. A number found for an
  oscillating expression is compared with its values near the point.
  `limit(besselj(0, sin(x)), x, oo)` raised a `RecursionError`, it stays
  unevaluated.
- **Sums from 1 to `n` at `n = 0`**: `Sum(binomial(n, k), (k, 1, n +
  1)).doit()` was `n*(2**n/n - 1/n)`, undefined for `n = 0`; it is `2**n -
  1`.
- **Hypergeometric functions at 1 with cancelled logarithms**:
  `Sum(1/((k + 1/2)**2*(k + 3)), (k, 0, oo)).doit()` was `-6/25 -
  4*log(2)/25 + pi**2/5 = 1.623`; it is `-6/25 - 8*log(2)/25 + pi**2/5 =
  1.512`. `hyperexpand` cancelled `log(1 - sqrt(z))` with `log(1 - z)` at
  `z = 1` (SymPy does too), or gave `nan`; it takes the limit now.
- **Series with oscillating ratios**: `sum_convergence` goes on to the next
  test when the ratio, the root or the growth exponent has bounds around 1.
- **`AccumBounds(-1, 1) + zoo`** raised a `RecursionError`.
- **Sums of rational functions and alternating squares of binomials**:
  `Sum(1/((k + 1/2)*(k + 2)), (k, 0, oo)).doit()` was `nan` (is `2/3 +
  4*log(2)/3`), other such sums had `log(1 - exp_polar(4*I*pi/3))`, which
  has no numerical value, and finite ones `lerchphi(1, 1, n + 3)`, which
  is infinite: they are summed by partial fractions, with polygamma
  functions and harmonic numbers. `Sum((-1)**k*binomial(n, k)**2, (k, 0,
  n))` was `gamma(1 - n/2)/(gamma(1 - n)*gamma(n/2 + 1))`, undefined for
  every even `n`; it is `cos(pi*n/2)*gamma(n + 1)/gamma(n/2 + 1)**2`.
  The closed form of a finite sum is compared with the sum at `n = 2, 3,
  4, 5` and not returned where it is another number or none.
  `Sum(binomial(n, k)*z**k*b**(n - k), (k, 0, n))` is `(b + z)**n`.
- **Limits on branch cuts, at poles of the polygamma functions and of
  `loggamma`** (found by a random comparison of `limit` with values near
  the point). A function was replaced by its value on its cut, the limit
  from one side of it only: `limit(expint(1, -1 - I*x), x, 0)` had the
  imaginary part `-pi` (it is `conjugate(expint(1, -1))`), `limit(sin(
  sqrt(-1 - I*x)), x, 0)` was `I*sinh(1)` (it is `-I*sinh(1)`). The new
  `sympy_extras.series.branchcuts` writes the powers and logarithms inside
  a function by the opposite base and takes the value on the right side of
  the cut for the special functions; a limit which needs the next term of
  such a function stays unevaluated. `gamma(2*x - 1)/digamma(-x - 2)` at 0
  was `0` (is `-1/2`), `digamma(x)` at 0 was `zoo` (is `-oo` from the
  right), `digamma(x) + 1/x` had no limit (is `-EulerGamma`);
  `loggamma(x - 1/2)` at 0 was `log(2*sqrt(pi)) + I*pi`, the conjugate of
  `loggamma(-1/2)`. `log(x) + expint(1, x)` at 0 was `-EulerGamma - I*pi`
  and `frac(2 - x) + exp(-1/x)` was `0`: Gruntz's algorithm gives no
  direction, which is the positive one.
- **`powsimp` of opposite bases which are not real**: `sqrt(-1 + I/p)/
  sqrt(1 - I/p)` was `-I` for a positive `p`, it is `I`.
- **Conjugates on branch cuts**: `conjugate(loggamma(-1/2))` was
  `loggamma(-1/2)`, whose imaginary part is `-pi`; likewise `uppergamma`,
  `lowergamma`, `elliptic_pi`, `betainc` and the Legendre, Chebyshev,
  Gegenbauer and Jacobi functions of a degree which is no integer. The
  conjugate of such a function of a symbol stays a `conjugate` now.
- **`limit_seq` of sums with a pole inside the range and another
  factor**. `limit_seq(Sum(n*cos(k/n)/((k + n)*(k - n + 1/3)), (k, 1,
  2*n)), n)` was `None`, as were the sums with two such poles, a double
  pole (`cos(k/n)/(k - n + 1/3)**2`: `4*pi**2*cos(1)/3`) or `exp(-k/n)`
  above: the partial fractions of the denominator give one pole each, and
  the integrals are taken in the distance from the pole. A pole at a
  fractional slope has one limit for each class of `n`, as before.
  Checked against the partial sums up to `n = 24000`.
- **`Sum.evalf`: gamma quotients with irrational shifts**.
  `gamma_quotient_sum` took rational shifts only: `Sum(gamma(n + sqrt(2))*
  gamma(n + 1/3)/(gamma(n + 2 + sqrt(2))*gamma(n + 1)), (n, 1, oo))`
  stayed unevaluated. Shifts, exponents and coefficients are real numbers
  now; a leading term cancels only when its coefficient is proved zero,
  also between terms of different coefficients. Checked to 120 bits
  against Gauss' theorem and telescoping sums.
- **Limits of bounded oscillations are the exact bounds**. `limit(Abs(
  sin(x)), x, oo)` was `Abs(AccumBounds(-1, 1))`; it is `AccumBounds(0,
  1)`. A function of an `AccumBounds` is its range (`Abs`, `sign`, `atan`,
  `asin`, `acos`, the hyperbolic functions and their inverses, `erf`,
  `erfc`, `Max`, `Min`, `floor`, `ceiling`, `frac`); it stays a function
  where a jump lies at an end of the bounds or a value is not real
  (`sign(AccumBounds(0, 1))`). The new `sympy_extras.series.oscillation`
  finds the range of an expression in which the same wave occurs several
  times: `sin(x) + cos(x)` has `AccumBounds(-sqrt(2), sqrt(2))` (was
  `(-2, 2)`), `sin(x)**2 + cos(x)**2` has `1` (was `(0, 2)`), `sin(x)/(2 +
  cos(x))` has `(-sqrt(3)/3, sqrt(3)/3)`. Wrong answers which are gone:
  `exp(-x)*tan(x)` (was `0`, is `(-oo, oo)`: every value is taken next to
  the poles), `(x + tan(x))/x` (was `1`), `x + tan(x)` (was `oo`) and
  `1/(sin(x)**2 - 1/x)` (was `(1, oo)`, has large negative values), which
  stay unevaluated; `exp(sin(1/x) + 1)` at 0 from the left (was `(exp(-2),
  1)`, is `(1, exp(2))`). `exp(x*sin(x))` and `(2 + sin(x))**x` raised
  `TypeError`. Checked against values sampled near `10**6` and `10**9`.
- **The memory used by the assumptions is bounded.**
  `solve((x - a**2)*(x - 1)*(x - a**2 + 1) > 0, x)`, without a domain,
  used more than 10 GB: the cases of the parameter, a disjunction of
  conjunctions, were written as the product of their clauses, and the
  fact that a sum of 14 real terms is real as `3**14` clauses. The
  composite predicates of a large fact stay atoms with their definitions
  beside (nothing is lost), and an assumption which still has more than
  4096 clauses is weakened to what all its alternatives say. The part of
  `solve` for parameters which are not real numbers is under
  `settings.timeout`, and leaves the inequality under `Ne(im(a), 0)`
  then. Peak memory 73 MB (`assumptions/tests/test_clause_limit.py`).
- **`solve` of parametric inequalities of any degree over the reals, and
  five wrong answers.** `x**4 - a > 0`, `a*x**3 - 1 > 0` and `x**3 - x -
  a > 0` were left as a `ConditionSet` of themselves: a binomial is
  solved in radicals by cases on signs, another polynomial of degree at
  least 3 by a cylindrical decomposition with the parameters first
  (indexed roots; a third of `settings.timeout`). The real roots of
  `x**3 - x - a` are indexed roots by cases too, not Cardano's formulas
  under conditions which were not decided where there are three real
  roots. Wrong answers: `solve(x**3 + b <= 0, x, x**2 < 2 - a)` was empty
  at `a = 1, b = 0`; `solve(Eq(a*x, 0) | Eq(x + 2, 0), x)` was `{-2, 0}`
  at `a = 0` too, where every real number is a solution; the flags of the
  unknown were not read at an infinite set (`solve(n**2 < 9, n)` was
  `Interval.open(-3, 3)` for an integer `n`, `solve(p > r, p)` had
  negative numbers for a positive `p`, now `Intersection(Integers, ...)`
  and the sign by cases); `solve(r*n - s, n)` had no case `r = s = 0` for
  an integer `n`; a statement with the unknown and a real parameter was
  asked of a candidate under itself (`solve(y, y, y**2 <= 2*r)` was `{0}`
  for a negative `r` too). `solve(p**2 > r, p)` for a positive `p`, and a
  candidate which contradicts a flag beside a statement with a parameter,
  raised `TypeError`. With `domain=Integers`, `Naturals`, `Rationals` an
  inequality with a parameter is solved. A `ConditionSet` is empty at
  values which leave no element with the flags of its symbol, and an
  indexed root knows whether it is an integer. Checked against the exact
  solution at rational values of the parameters, the branch values
  included (`solvers/tests/test_higher_inequalities.py`,
  `test_integer_unknowns.py`, `test_vanishing_coefficients.py`).
- **Hypergeometric functions at 1: the constants of a pFq with `p > 3`
  and an integer excess**. `limit(hyper((1, 1, 1, 1), (4/3, 4/3, 4/3), x)
  + gamma(4/3)**3*log(1 - x), x, 1, '-')` stayed unevaluated: the constant
  of a function of the excess 0 after `-C*log(1 - x)` was known for a 3F2
  only (Bühring). It is `1 + C*Sum(g(n) - 1/n, (n, 1, oo))` with `g(n) =
  prod(gamma(n + a))/(prod(gamma(n + b))*gamma(n + 1))` (Abel's theorem
  on the coefficients less their equivalents), and every term of the
  expansion at 1 of a pFq with rational parameters now follows from the
  differential equation (`Hyper.expansion_at_one` returned `None` from
  the exponent `max(s, 0)` on): the limit above is `gamma(4/3)**3*
  Sum(gamma(n + 1)**3/gamma(n + 4/3)**3 - 1/n, (n, 1, oo)) + 1` =
  0.451551392963463492..., and that of `hyper((1/2, 1/3, 3/4, 5/4), (7/6,
  1, 2/3), x) + C*log(1 - x)` is 0.938004308181564178... Checked against
  the function near 1, against `2*psi(1) - psi(a) - psi(b)` for `p = 2`,
  Bühring's constant for `p = 3` (36 digits) and the closed form of
  `polylog(3, z)/z` (`zeta(3) + 3/4 - pi**2/4` at `w**2`). A limit whose
  leading coefficient holds such a `Sum` is no longer refused because
  `oo` is written in its limits.
- **`Sum.evalf`: gamma quotients less their equivalents**. The series
  above had no numerical value: `Sum.evalf` left it unevaluated or, for
  `Sum(gamma(n + 1/2)**2/gamma(n + 1)**2 - 1/n, (n, 1, oo))`, did not
  return (Euler and Maclaurin's summation on the derivatives of gamma
  functions), and `mpmath.nsum` is wrong on such series in the sixth
  digit. A combination of terms `c*R(n)*prod(gamma(n + a))/prod(gamma(n +
  b))` (rational shifts, as many gamma functions above as below, `R`
  rational; factorials and `rf(a, n)` too) of the order `n**-s`, `s > 1`,
  after an exact cancellation of the leading terms is summed by
  `sympy_extras.concrete._evalf.gamma_quotient_sum`: the first terms one
  by one, the rest by the expansion in powers of `1/n` (Stirling's
  series, exact rational coefficients) summed with Hurwitz zeta
  functions, to the precision asked (`4*log(2) - pi` for the series
  above, to 40 digits). Euler and Maclaurin's summation of the other sums
  now gives up (the `Sum` stays) when `settings.timeout` is up.

- **Limits: the poles of a gamma function in a parameter are cases**
  (a wrong value). `limit(polylog(a, x) - gamma(1 - a)*(-log(x))**(a -
  1), x, 1, '-')` was `zeta(a)` for every `a > 1`, the integers `a >= 2`
  included, where `gamma(1 - a)` is a pole and the expression is `zoo`
  for every `x`. A gamma function `gamma(k*a + m)` of the expression
  without the variable gives cases at its poles within the bounds of the
  assumptions: each one in a bounded range (`Eq(a, 2) | Eq(a, 3)` under
  `1 < a < 4`), the class `Contains(a, Integers)` otherwise, with the
  limit of the expression written there; no case where the generic
  result says the same (`x*gamma(a)`) or the expression is defined
  (`x/gamma(a)`). The result is now `Piecewise((zoo, Eq(a, 1) |
  (Contains(a, Integers) & (a > 1))), (zeta(a), (a < 1) | (~Contains(a,
  Integers) & (a > 1))))`, and `zoo` under `a > 1` with an integer `a`.
  For this the core's `limit` evaluates an expression in which `zoo` is
  written and which is `zoo` at every point of the approach (`zoo*x` at
  0, `zoo*log(x) + polylog(2, x)` at 1, `1 + zoo*exp(-x)` at `oo`: they
  stayed unevaluated, as in SymPy 1.14); `zoo*sin(1/x)` and `zoo*x + zoo`
  stay. The piece `Eq(a, 1)` of `limit(x**a*zeta(a, x), x, 0, '+')`, which
  was `Limit(zoo*x, x, 0, dir='+')`, is `zoo`. A visible change:
  `limit(1 + exp(-x)*gamma(a), x, oo)` is no longer `1` but has the case
  `zoo` at the integers `a <= 0`.

- **`limit_seq`: sums with a pole inside the range, more of them**.
  `limit_seq(Sum(k/(n*(k - n + 1/3)), (k, 1, 2*n)), n)` was `None` (a
  polynomial part in the partial fractions, now summed by the sums of the
  powers): `2 + sqrt(3)*pi/3`. `limit_seq(Sum(cos(k/n)/(k - n/2 + 1/3),
  (k, 1, n)), n)` was `None`: a summand `N(k)/(k - r)` whose numerator is
  no rational function is `(N(k) - N(r))/(k - r)`, whose sums tend to an
  integral of a continuous function, plus `N(r)/(k - r)`, the rational
  case; it is `AccumBounds(-sqrt(3)*pi*cos(1/2) - 2*sin(1/2)*Si(1/2),
  sqrt(3)*pi*cos(1/2)/3 - 2*sin(1/2)*Si(1/2))` (the two classes of `n`),
  and `Sum(cos(k/n)/(k - n + 1/3), (k, 1, 2*n))` tends to `sqrt(3)*pi*
  cos(1)/3 - 2*sin(1)*Si(1)`. A number times bounds plus a number is
  returned as bounds.
- **Limits: the sign cases of the value of a function reach the
  engine**. `limit(exp(x*zeta(a)), x, oo, assumptions=a < 0)` kept
  `Limit(exp(x*zeta(a)), x, oo)` for `(zeta(a) > 0) | (zeta(a) < 0)`: it
  is `Piecewise((oo, zeta(a) > 0), (1, Eq(Mod(a, 4), 0) | Eq(Mod(a, 4),
  2)), (0, zeta(a) < 0))`. A value `f(a)` whose sign the assumptions of a
  case state is replaced by a dummy of that sign; a sign which the bounds
  of the parameter decide gives one case (`0` under `-2 < a < 0`); the
  cases of the sign of `gamma(a)` are its two signs and its poles
  (`Eq(gamma(a), 0)` was one of them).

- **`limit_seq` returns within the time limit**. `limit_seq(sin(pi*n/2)*
  log(n)/n + cos(pi*n/2), n)` did not return within 100 s: it is
  `AccumBounds(-1, 1)` (the classes of `n` modulo 4). The cause was the
  limit of the absolute value of a term, `Abs(sin(pi*n/2))*log(n)/n`,
  whose differences grow at every trial; `limit_seq(Abs(sin(n))*log(n)/n,
  n)`, which has no period, still finds nothing and now returns `None`
  when `settings.timeout` is up. One cause was an endless loop of the
  core's `limit` (SymPy 1.14 has it too): a sum is factored, the product
  has no limit by its factors, `ratsimp` expands it into the same sum,
  whose limit factors it again (`limit(log(x)*(Abs(sin(1/x)) - Abs(sin(1
  + 1/x))), x, 0)`); the sum being factored is now remembered.

- **`limit_seq`: trigonometric functions of `pi*n*p/q + c` by the classes
  of the index**. `limit_seq(cot(pi*n - pi/3), n)` was `AccumBounds(-oo,
  oo)`, the limit of the function of a real variable, although the
  sequence is the constant `-sqrt(3)/3`. `sin`, `cos`, `tan`, `cot`,
  `sec`, `csc` of an argument whose slope in `n` is a rational multiple of
  `pi` take one value on each class of `n` modulo their period (up to 24
  classes, together with those of the poles of a summand): the limit is
  taken on each class, the common value or the bounds of all of them are
  returned (`sin(pi*n/2)` gives `AccumBounds(-1, 1)`, `tan(pi*n/4 +
  pi/8)` gives `AccumBounds(-1 - sqrt(2), 1 + sqrt(2))`, `sec(pi*n/7)`
  bounds instead of `AccumBounds(-oo, oo)`), `None` when a class meets a
  pole (`tan(pi*n/2)`) or its values are not compared.

- **`solve` over the reals, tidier and faster conditions.**
  `solve(a*x**2 + b*x, x, domain=Reals)` listed `{0}` under `Eq(a, 0) &
  Ne(b, 0)` and under `Ne(a, 0)` beside `Reals` at `a = b = 0`: a
  solution which satisfies the equation of the lower degree for every
  value of the parameters is under no condition
  (`Union(ConditionSet(x, Eq(a, 0) & Eq(b, 0), Reals), ConditionSet(x,
  Ne(a, 0), {-b/a}), {0})`). A statement on the unknown with a bound
  which is not a polynomial, at a candidate with another parameter, was
  written on real and imaginary parts (`(s >= 0) & Eq(im(sqrt(s) -
  log(r)), 0) & (re(sqrt(s) - log(r)) > 0)` for `solve(x**2 - s, x, x >
  log(r))`): it is a relation between real numbers under the statements
  that the candidate and the bound are real, `(s >= 0) & (r > 0) &
  (sqrt(s) - log(r) > 0)`; a parameter which the candidate makes real
  is real in it (`solve(x**2 - a, x, x > sqrt(r))` is `{sqrt(a)}` under
  `(r >= 0) & Eq(im(a), 0) & (re(a) >= 0) & (-r + re(a) > 0)`, and the
  case of `-sqrt(a)`, which held nowhere, is gone). `solve(x - a, x, x <
  exp(r), domain=Reals)` took 6 s and `solve(x**2 - a, x, x > exp(r),
  domain=Reals)` 11 s, both 0.1 s now: a condition with a function of
  the parameters in which a parameter the facts say nothing of is free
  (`a - exp(r) < 0`) is not asked of the facts, whose decomposition ran
  to its time limit and decided nothing. Checked at 224 rational values
  of the parameters on 16 forms against SymPy's `solveset`: no
  disagreement.
- **`solve` of an inequality with a monotone polynomial of odd degree and
  a parameter.** `solve(x**3 - a > 0, x, domain=Reals)` was
  `ConditionSet(x, a - x**3 < 0, Reals)`, and so were `x**3 + x - a > 0`
  and `x**5 - a < 0`. An inequality `q(x) + c op 0` with `q` a polynomial
  of odd degree with rational coefficients whose derivative has one
  sign on the real line (decided by the cylindrical decomposition) and
  `c` a real expression in the parameters is the half-line from the one
  real root: for a binomial the real `n`-th root by cases on the sign of
  its radicand, as the roots of the equation are written
  (`Union(ConditionSet(x, a >= 0, Interval.open(a**(1/3), oo)),
  ConditionSet(x, a < 0, Interval.open(-(-a)**(1/3), oo)))`: the
  principal cube root of a negative number is not real), for another
  polynomial the indexed real root, as `cases=True` writes it
  (`Interval.open(IndexedRoot(-a + x**3 + x, x, 0), oo)`). Also under a
  statement on the unknown (`x < 2`) and without a domain. A polynomial
  which is not monotone (`x**3 - 3*x - a`), an even degree and a
  parameter in the other coefficients are left as before. Checked at
  192 rational values of the parameters on 12 forms against SymPy's
  `solveset` and `reduce_inequalities`: no disagreement
  (`solvers/tests/test_monotone_inequalities.py`).
- **`solve` of an inequality with several parameters which are not known
  to be real: the solutions at the values which are not real.**
  `solve(a*x < b, x)` left `ConditionSet(x, (b > a*x) & ~(Eq(im(a), 0) &
  Eq(im(b), 0)), Reals)` beside the cases of real parameters. Each
  parameter is written `u + I*v` with real `u`, `v`: an inequality
  between real numbers holds where the imaginary part of the difference
  of its sides vanishes and the real part has the sign, and the formula
  in the real parts is solved over the reals, by cases on the first
  parameter which is not real. `a*x < b` holds at `x = im(b)/im(a)`
  under `Ne(im(a), 0) & ((re(a)*im(b) - re(b)*im(a))*im(a) < 0)`, and at
  no `x` where `a` is real and `b` is not; `x**2 + a**2 < 0` holds on
  `(-2, 2)` at `a = 2*I`. So are the formulas which are not linear in
  one parameter, left before. A member of a conjunction which is a
  relation between the parameters alone is a condition under which the
  rest is solved (`solve(Eq(r, 1) & (x**2 < r + 3), x)` was left
  unsolved). Checked at 384 Gaussian rational values of the parameters
  on 16 forms against the real and imaginary parts solved by SymPy's
  `solveset`: no disagreement
  (`solvers/tests/test_inequalities_without_a_domain.py`).
- **Wrong answers of `solve` over the reals: a root beside a statement
  which is not linear in the unknown, and an equation beside an
  inequality with a parameter.** `solve(x**2 + r, x, x**2 < 4,
  domain=Reals)` was `ConditionSet(x, r > -4, {-sqrt(-r), sqrt(-r)})`:
  the statement at the candidate, `-r < 4`, holds at a positive `r` too,
  where `sqrt(-r)` is no real number (and `solve(x - I*r, x, x**2 < r,
  domain=Reals)` had `I*r` under `(r > 0) | (r < -1)`). A statement
  makes its candidate real only where the difference of its sides is
  `k*x + c` with real `k != 0` and `c`; beside another one the
  statement that the candidate is real is part of the condition: `(r <=
  0) & (r > -4)`. `solve(Eq(x**2, 4) & (x + a < 0), x, domain=Reals)`
  was `{-2, 2}` for every `a` (the end `-a` of the region, not known to
  be finite for a parameter which is not known to be real, was read as
  an infinite end), and with a real parameter the unevaluated
  `Intersection({-2, 2}, Interval.open(-oo, -r))`: a conjunction of
  equations and inequalities with a parameter is solved as the
  equations under the inequalities as statements, `{-2}` under `r < 2`
  beside `{2}` under `r < -2`. Found by the random audit of the
  disjunctions (`solvers/tests/test_statement_bounds.py`).
- **`solve` of a disjunction of an inequality and an equation, without a
  domain.** `solve((x > 1) | Eq(x, I), x)` raised `TypeError('invalid
  comparison of non-real I')` (the union asked the set of the inequality
  whether it contains `I`), and `solve((x > 1) | Eq(x, 0), x)` was
  `Union(ConditionSet(x, x > 1, Complexes), {0})`. A formula with a
  disjunction in which some alternatives only have an inequality in the
  unknown is solved by the alternatives of its disjunctive normal form,
  each over the reals where it has an inequality and over the complex
  numbers otherwise: `Union({I}, Interval.open(1, oo))`, `Union({0},
  Interval.open(1, oo))`, `{2, -I}` for `((x > 1) | Eq(x**2 + 1, 0)) &
  (Eq(x**2, 4) | Eq(x, -I))`. `ConditionSet(x, x > 1,
  Complexes).contains(I)` is `False` (it raised: an inequality holds
  between real numbers), and an equation or inequation between a real
  unknown and a number which is not real is decided (`solve((x > 1) &
  Ne(x, I), x, domain=Reals)` was `ConditionSet(x, Ne(x, I),
  Interval.open(1, oo))`). Checked on 756 random formulas and values of
  a parameter against SymPy's `solveset`, alternative by alternative:
  no disagreement (`solvers/tests/test_inequalities_without_a_domain.py`).
- **A condition substituted where its inequalities compare numbers which
  are not real.** `solve(x**2 - a, x, x > b, domain=Reals,
  cases=True).subs({a: -1, b: 0})` raised `TypeError('invalid comparison
  of non-real -I')`: the cylindrical case `(a >= 0) & (b < -sqrt(a))` was
  substituted member by member. A member which becomes false decides a
  conjunction (a true one a disjunction) whatever the others become
  (`LatticeOp._subs`, in any order of the members), and a `ConditionSet` whose
  condition is an inequality between numbers which are not real at the
  values given is the empty set. The error is the subclass
  `core.basic.NonRealComparison` of `TypeError`; a relation alone
  raises it as before.
- `definite_integral`: a wall of the space of the parameters which the
  assumptions leave out is not integrated: `1/(x**2 - 1)` over `(p, q)`
  under `p < q` would have had the case `(0, Eq(p, q))` now that the
  walls on which the integral diverges no longer take the places of the
  walls which are computed (the assumption on the wall, `q < q`, is not
  written false for symbols which are not declared real).
- **`log(t**2 + a)/(t**2 + b)` over `(0, oo)` takes 17 s instead of 29
  to 45** (the time limit is 30), with the same cases. A cell of a wall
  of the space of the parameters on which the integral diverges (at the
  samples of its two sides moved onto the wall, two at least) is not
  integrated: the wall `a = b` took a quarter of the limit for its half
  `a = b < 0`, where the pole of the range is not removable. And an
  integral with one parameter which diverges in every cell of its line
  is not given to the methods on the whole line (the wall `b = 0`,
  `log(t**2 + a)/t**2`: 0.7 s instead of 7; `sqrt(t**2 + a)/t**2` and
  `log(t + a)/t**2` over `(0, 1)`: at once instead of 17 and 20 s); the
  isolated values where the singularity is removable (`a = 1`) are
  found as before.
- **`sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` has its values at `a = 10
  - 6*sqrt(3)` and `a = 10 + 6*sqrt(3)`**, where the reduction in `a`
  sends the pole `-2` to infinity: the two cases held `Piecewise((v,
  Ne(a, 10 - 6*sqrt(3))))` and the integral had no value at the points.
  A value which holds off isolated points of its cell now leaves them
  out in the condition of its case, and each point is a case of its own
  before it (`Eq(a, 10 - 6*sqrt(3))`), with the integral computed at
  that number and confirmed by the quadrature there (the unevaluated
  integral when it is not found). For that, `elliptic_integral` reduces
  a cubic `x**3 - c` whose constant is the cube of `u + v*sqrt(d)`
  (new `elliptic.quadratic_cube_root`: `10 - 6*sqrt(3) = (1 -
  sqrt(3))**3`), in the variable `x/|root|`, where the cubic is `y**3 -
  1` or `y**3 + 1`; these integrals had no reduction.
- The check of a value against a quadrature is cheaper (a seventh of the
  operations fewer on the cases of the integral above): `reliable_form` looks
  at each different subexpression once, and a `Piecewise` is substituted
  with the shared subexpressions, its cases which the conditions rule
  out left alone. With the checks taken up again, the case `a > 1` of
  the integral above is found at half the speed of the machine which
  lost it.
- **`definite_integral`: the cases of a parameter no longer depend
  silently on the load of the machine.** A cell of the line (or a region
  of the space) of the parameters whose check against the quadrature ran
  out of its slice of the time limit was dropped, and the result looked
  complete: `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` lost its case
  `a > 1` on a machine half as fast, and three of its four interval
  cases at a third of the speed. Three changes:
  - a check which was cut is **taken up again** where it stopped (the
    reductions which were completed, the quadratures and the verdicts of
    the samples already made are kept), the cell nearest to its end
    first, on an overdraft of at most an eighth of the time limit in
    all; the limit itself is not raised;
  - the reductions of Legendre of the cells of one line are kept by the
    line, so a cell which is taken up again does not compute its
    candidates again;
  - a cell in which the integral converges and which is **left without
    a value is a case of its own**, with the unevaluated integral:
    `Piecewise((v, a < 0), (Integral(...), a > 1), (Integral(...),
    True))` where the case `a > 1` was missing. The set of the
    conditions is the same on a slow and on a fast machine; which of
    them carry a value can be read from the result. This also names the
    cells for which no method exists (`a < 0` in `sqrt(t**3 + t +
    a)/(t + 3)**3` over `(0, oo)`). The cells where the integral
    diverges, or where its convergence is not decided, are left to the
    last case as before.
  A budget by a count of work instead of the clock was weighed and not
  taken: the core has no counter which follows the cost (the misses of
  its cache are 214 for a reduction of twenty seconds, and the time of
  a check is in mpmath and in the polynomial arithmetic, which build no
  node). `_timeout.attempt` gained `on_expiry`, called when its own
  limit ends the computation.
- `definite_integral`: the exact number of a negative mpmath float lost
  its sign in the numerical checks (`_fraction` read the mantissa, which
  mpmath keeps unsigned): an inner integrand of a nested check was
  evaluated at `-x` for a negative `x`, and the sign of an integrand at a
  cut was read at the mirror image of a point of a negative range.
- **Kummer functions with a moving lower parameter and an argument which
  tends to `-oo`**: `limit(hyper((sqrt(2),), (x,), -x), x, oo)` and
  `limit(hyper((1/3,), (x,), -x), x, oo)` stayed unevaluated; they are
  `2**(-sqrt(2))` and `2**(-1/3)` (the end `t = 0` of Euler's integral
  leads, `(b/(b - w))**a`, also for irrational and negative non-integer
  `a`). With the argument `x` the limits were already found (`oo`, and
  the equivalents `x**(a/2)`).
- **`limit_seq`: sums of rational functions with a pole inside the range,
  or shifted off an end**. `limit_seq(Sum(1/(k - n + 1/3), (k, 1, 2*n)),
  n)` was `None`: it is `sqrt(3)*pi/3`. A summand whose partial fractions
  in `k` are terms `c/(k - r)**m` with roots `r = slope*n + shift` is
  summed in polygamma functions, those of an argument which tends to
  `-oo` by the reflection formula (the principal value of the integral
  and `pi*cot(pi*r)`, the term of the position of the points with respect
  to the pole). When the slope of a root is a fraction the classes of `n`
  have each their limit and the result is their bounds:
  `limit_seq(Sum(1/(k - n/2 + 1/3), (k, 1, n)), n)` is
  `AccumBounds(-sqrt(3)*pi, sqrt(3)*pi/3)` (even `n`: `sqrt(3)*pi/3`, odd
  `n`: `-sqrt(3)*pi`); it stays `None` when a term is not defined for a
  class (`Sum(1/(k - n/2 + 1/2), (k, 1, n))`). Also found now:
  `Sum(1/(k + 1/3), (k, 1, n)) - log(n)`, `Sum(n/(k + 1/2)**2, (k, 1, n))
  - n*(pi**2/2 - 4)` (-1), `Sum(1/(k - n/2 + 1/4)**2, (k, 1, n))`
  (`2*pi**2`, was `None`). A `CoercionFailed` of the summation (a shift
  with `sqrt(2)`) no longer comes out of `limit_seq`, nor does `nan`.
- **Wrong limit of differences of digamma functions next to a
  constant**: `limit(1 - digamma(3*x) + digamma(x), x, oo)` was 1 (SymPy
  1.14 too); it is `1 - log(3)`. The leading term of `digamma` of an
  argument `c*x**e` tending to infinity is `log(c) + e*log(x)`, not
  `e*log(x)` alone.
- **Limits which depend on the sign of `zeta(a)`: the zeros are cases**.
  `limit(x**a*zeta(a, x), x, 0, '+', assumptions=a < 0)` kept the case
  `Eq(zeta(a), 0)` as an unevaluated `Limit`. For a real `a` the zeros
  are the negative even integers: in a range bounded below each of them
  is a case of its own (`Eq(a, -2)`, `Eq(a, -4)`; none for `a > -2`),
  otherwise the two classes `Eq(Mod(a, 4), 0)` and `Eq(Mod(a, 4), 2)`
  (with `a < 0` where the assumptions do not say it), in which the
  parameter is written `-4*j` and `-4*j - 2` with an integer dummy. The
  result is now `Piecewise((oo, (zeta(a) > 0) | Eq(Mod(a, 4), 0)), (-oo,
  (zeta(a) < 0) | Eq(Mod(a, 4), 2)))`. For this `zeta(s)` of a symbolic
  negative even integer is 0, `zeta` at a symbolic negative odd integer
  has the sign of its class modulo 4 (and is not zero), and the leading
  term of `zeta(s, a)` where its value vanishes is the first term of
  Taylor's series in `a` which does not (the limit of `x**(-4*j)*zeta(-4*j,
  x + 1)` at 0 was 0 for a positive integer `j`; it is `oo`). The
  conditions of the cases of a split are no longer repeated negated in
  the next split.
- **The exceptional point of a root as a value of the parameter.** A
  condition between a principal root of the parameter and a number
  named its point by an equation left to the reader: the value of
  `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` on `-8 < a < 0` came
  under `Ne((-a)**(1/3), -1 + sqrt(3))`, and `solve(x**3 - a, x, Ne(x,
  2), domain=Reals)` had `Ne(a**(1/3), 2)`. They are `Ne(a, 10 -
  6*sqrt(3))` and `Ne(a, 8)`: `solvers.solvers.root_equation` solves
  `k*w**(1/n) + d = 0` exactly (the principal root is the number `t =
  -d/k` where `t >= 0` and `w = t**n`, and is no negative number:
  `sqrt(a) = -1` is `False`), and
  `solvers.transcendental.parameter_condition` writes a condition on
  the parameters with it; the conditions of the solutions under a
  statement on the unknown and of the cube-root cases of the definite
  integrals go through it. Checked exactly (minimal polynomial of the
  residual) on 160 random root equations against SymPy's `solve`, and
  on 160 rational values of the parameter of the solved sets against
  `solveset`: no disagreement (`solvers/tests/test_root_equations.py`).
  The integral has no value yet at `a = 10 - 6*sqrt(3)` itself (its
  case is `nan` there, as before).
- **`solve` of an inequality without a domain.** An inequality in an
  unknown which is not known to be real was left unsolved over the
  complex numbers: `solve(x**2 - 1 < 0, x)` was `ConditionSet(x, x**2 -
  1 < 0, Complexes)` and `solve(x**2 - a < 0, x)` was `ConditionSet(x,
  a - x**2 > 0, Complexes)`. An inequality is a statement between real
  numbers and makes its unknown real, as for SymPy's `solve` (`(-1 < x)
  & (x < 1)`): the answers are those of `domain=Reals`,
  `Interval.open(-1, 1)`, and with a parameter which is not known to be
  real its real-ness is part of the conditions, in a form which no
  value of the parameter makes an error: `ConditionSet(x, Eq(im(a), 0)
  & (re(a) > 0), Interval.open(-sqrt(a), sqrt(a)))`. The real solutions
  at the values of the parameter which are not real are given where
  one relation is linear in the parameter (`a*x < 1` holds at `x = 0`
  for every `a`: the case `ConditionSet(x, Ne(im(a), 0), {0})`), and
  are left as a `ConditionSet` of the inequality under the statement
  that a parameter is not real otherwise (two such parameters). A
  formula whose atoms do not all make the unknown real (`Abs(x) < 1`,
  `re(x) > 1`) is left as before. Checked against SymPy's `solve` on
  60 parameter-free inequalities and against `solveset` over the reals
  at 275 rational values of the parameters: no wrong answer (25
  differences, all the unsolved `x**3 - a > 0`, which `domain=Reals`
  leaves as a `ConditionSet` too)
  (`solvers/tests/test_inequalities_without_a_domain.py`).
- **`solve` over the reals: the case in which the leading coefficient
  vanishes.** An equation which is a polynomial in the unknown, solved
  over the reals (`domain=Reals`, or a statement on the unknown which
  makes it real), has the values of the parameters at which its leading
  coefficient vanishes as an explicit case, and its generic solutions
  under the inequation: `solve(a*x - b, x, x > 0)` was
  `ConditionSet(x, Eq(im(b/a), 0) & (re(b/a) > 0), {b/a})` and is
  `Union(ConditionSet(x, Eq(a, 0) & Eq(b, 0), Interval.open(0, oo)),
  ConditionSet(x, Ne(a, 0) & Eq(im(b/a), 0) & (re(b/a) > 0), {b/a}))`
  (with `domain=Reals`: `ConditionSet(x, a*b > 0, {b/a})` beside the
  same case); `solve(a*x**2 + b*x + 1, x,
  domain=Reals)` gains `ConditionSet(x, Eq(a, 0) & Ne(b, 0), {-1/b})`
  beside the roots under `Ne(a, 0) & (-4*a + b**2 >= 0)`, and
  `solve(a*x**2 + x + 1, x, domain=Reals)` gains `ConditionSet(x,
  Eq(a, 0), {-1})`. Without a domain and a real unknown the solutions
  stay the generic ones (`{b/a}`), as documented; an unknown with
  other flags (`integer=True`, `positive=True`) is not concerned.
  With `cases=True` a statement on the unknown which mentions another
  parameter was ignored (`solve(x**2 - a, x, x > b, domain=Reals,
  cases=True)` was the answer without `x > b`): its parameters are
  parameters of the cylindrical cases. A solution for every value of
  the parameters stays under no condition (`{0}` for `a*x**2 - x`).
  The zeros which the integrals place against their range
  (`integrals.antiderivative.real_candidates`) are those of the generic
  case, as before (`at_fixed_parameters`). Audit: 17 forms at 510 rational
  values of the parameters (among them the points with `a = 0`, a
  vanishing discriminant, a root equal to the bound) against SymPy's
  `solveset` over the reals, no disagreement
  (`solvers/tests/test_vanishing_coefficients.py`).
- **`solve` with a statement on the unknown whose bound is a function of
  the parameter** (`x > log(r)`, `x < exp(r)`, `x > sqrt(r)`, `x <
  Abs(r)`, `x >= atan(r)`, `x <= 1/r`): the conditions on the parameter
  are the intervals of its values, as for a bound which is a polynomial
  (`x > r`). `solve(x**2 - 1, x, x > log(r))` was `{1}` under
  `Eq(-arg(r), 0) & (re(1 - log(r)) > 0)` and `{-1}` under `Eq(-arg(r),
  0) & (re(-log(r) - 1) > 0)`, and is `{1}` under `(r > 0) & (r < E)`,
  `{-1}` under `(r > 0) & (r < exp(-1))`; `x > exp(r)` gave `1 - exp(r)
  > 0` and gives `r < 0`; `x < Abs(r)` gave `1 - Abs(r) < 0` and gives
  the two cases `r > 1`, `r < -1`. The sign of a sum of real terms and
  one logarithm of a real expression is a statement on its argument
  (`solvers.solvers.sign_statement`: `log(w) > t` is `w > exp(t)`,
  `log(w) < t` is `0 < w < exp(t)`; no value of the parameter makes an
  error of the core of them), a relation between real expressions which
  is not a polynomial in the one parameter is solved for it by the real
  solver (`solvers.transcendental._solved_relation`), and `atan` of a
  real number is known to be real (`atan(r).is_real` was `None`; SymPy:
  `True`). An **inequality** under such a statement was left unsolved
  (`solve(x**2 < 4, x, x < log(r), domain=Reals)` was `ConditionSet(x, x
  < log(r), Interval.open(-2, 2))`): a real symbol stands for the bound
  while the sets are met, and the answer is `(-2, log(r))` under `exp(-2)
  < r <= exp(2)`, `(-2, 2)` under `r > exp(2)`. **Two wrong answers
  fixed**: `solve(x**2 - 1, x, x <= 1/r)` gave `{1}` under `(r >= 0) &
  (r <= 1)` and `{-1}` under `r >= 0`, at `r = 0` too, where the bound
  is no number (the inequation `Ne(r, 0)` which the cleared denominator
  leaves was not read; the conditions are `(r > 0) & (r <= 1)` and `r >
  0` now); `solve(x**2 - s, x, x > log(r), domain=Reals)` had the
  solution `I*pi` at `s = -pi**2`, `r = -1/2` (the two sides of `sqrt(s)
  > log(r)` differ by a positive number there: a candidate beside a
  bound which is not a real number for every value of the parameters
  comes under the statement that it is real now). With a second
  parameter in the equation the conditions are exact but still written
  on real and imaginary parts where two terms may each fail to be real
  (`sqrt(s) - log(r) > 0`).
  Checked against SymPy's `solveset` over the reals at 1050 random and
  boundary values of the parameters (20 equations and inequalities under
  such statements, with and without `domain=Reals`): no disagreement.
- `definite_integral` with parameters does not look twice for an
  antiderivative which is not found: the cases of the parameters (the
  cells of one parameter, the regions of several) say which integrand
  they searched in vain, and the methods on the whole space, which
  made the same search under the same assumptions for another eighth
  of the time limit, leave it out. `log(t**2 + a)/(t**2 + b)` over `(0,
  oo)` takes 41 s instead of 45 (it is still over the limit of thirty:
  the walls `a = b` and `b = 0` of its space take thirteen seconds and
  give one isolated case).
- The check of a value against a quadrature substitutes the sample of
  the parameter once in each different subexpression
  (`_numeric.reliable_value`): the value of an elliptic integral with a
  parameter is a tree of four thousand nodes, six hundred of them
  different (0.55 s for a sample before, 0.3 s now, the same result).

- `refine` (and every `ask` which ends in the consistency check of
  `assumptions.satask`) is cheaper on values with radicals of a
  parameter: `predicates_consistent` keeps its answer for a formula and
  the clauses of the class facts for an expression (pure functions,
  cleared with `clear_cache`). `refine` of a case of `Integral(1/sqrt(t**3
  - a), (t, 1, oo))` under `a < 0` asked for 302 consistencies, 136 of
  them different, and translated the facts of the same terms each time:
  6.2 s before and 3.5 s now on the same loaded machine (3.4 s before on an
  idle one), with the same (unchanged) result. The rest of
  the time is in the sign analysis of `ask`, not in the check.

- `definite_integral(log(a*t + 1)/(t + 1), (t, 0, 1))` with a real `a`
  has its value, `log(2)*log(1 - a) + polylog(2, a/(a - 1)) - polylog(2,
  2*a/(a - 1))` for `a < 1` (complex for `a < -1`, where the logarithm
  has its zero in the range), `log(2)**2/2` at `a = 1` and
  `log(2*a/(a - 1))*log(a + 1) + polylog(2, (-a - 1)/(a - 1)) -
  polylog(2, -1/(a - 1))` for `a > 1`, in eight seconds: it came back
  unevaluated after thirty-five. The limits of the antiderivative in
  dilogarithms at the zero of the logarithm, where the argument of the
  dilogarithm is the branch point 1, were not found in the time of a
  step, four times over, and the cell `a < -1` took the time of all the
  cells. `logarithmic.limit_at_point` takes the logarithm at its zero
  among several, and a factor beside it which vanishes there with a
  finite derivative (`log(L)*log(1 - L/c)`); the driver uses it for the
  antiderivatives in polylogarithms.

- `definite_integral`: **the polylogarithms of an antiderivative have
  their limits at infinity** (`logarithmic.limit_at_infinity` expands the
  dilogarithms and trilogarithms of polynomials by the inversion
  formulas, `polylog(2, u) = -pi**2/6 - log(-u)**2/2 - polylog(2, 1/u)`,
  with products and powers of logarithms; `antiderivative.one_sided_limit`
  uses it at `oo` for real coefficients), and the antiderivative of a
  power of a logarithm of a linear function over linear factors is used
  on the ranges with an infinite end again (`antiderivative` has no
  argument `bounded` any more). `log(t)/((t + a)*(t + 1))` over `(0,
  oo)` with a real `a` had its value `log(a)**2/(2*(a - 1))` for `a > 0`
  or the case `a = -1` alone **as the machine was loaded, or as the call
  ran in a script or under pytest**: three searches for an antiderivative
  took eleven of the thirty seconds, and the case `a > 0` of the methods
  on the whole line took six of the seven and a half of a case. It takes
  six seconds now (two for the cells). `log(t + 1)/((t + 1)*(t + 2))`
  over `(0, oo)` is `pi**2/12` (unevaluated after eighteen seconds
  before), `log(t)**2/((t + a)*(t + 1))`, `log(t + 1)/((t + a)*(t + 2))`
  and `log(2*t + 1)/((t + a)*(t + 3))` over `(0, oo)` have their values
  for the `a` at which they converge (the case `a = -1` alone, or
  nothing, in 27 to 49 seconds before). The value of `log(t)/((t +
  a)*(t + 1))` over `(1, oo)` is written `(log(1/a)**2/2 + polylog(2,
  -1/a) + pi**2/12)/(a - 1)` with a case at `a = 0`, where it was
  `(-polylog(2, -a) - pi**2/12)/(a - 1)`.

- **Numerical values of the elliptic integral of the third kind**
  (`elliptic_pi`): Carlson's duplication algorithm is used for `R_J`
  wherever it gives the values of `mpmath.ellippi` (for real non-negative
  `x, y, z` and any `p` off the negative axis, as Carlson proves;
  elsewhere after a check against mpmath's integral at 53 bits), where
  mpmath integrates numerically. The integral did not end in minutes for
  a characteristic `n > 1` or an amplitude with `m*sin(phi)**2 = 1` whose
  imaginary part is rounding noise (a pole or a branch point `1e-49` away
  from the path), which is what the cases `a < 0` of the integral of
  `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` are at `a = 1`. The parts of
  `cos(phi)**2`, `1 - m*sin(phi)**2`, `1 - n*sin(phi)**2` which are
  rounding noise are taken to be zero: on a cut the value is the one of
  the real argument (mpmath's convention), no longer the side which the
  noise chose. The values are mpmath's elsewhere, with all the digits
  (mpmath's integral has 1e-33 at 45 digits).
  `functions.special.elliptic_integrals.carlson_rj`, `third_kind_value`.
- **A product no longer evaluates its numerical factors**: `Mul` asks
  every factor whether it commutes, and the question filled all the
  facts of the node, among them the sign of the value of a numerical
  function, found by evaluating it at 53 and 160 bits. The sign is looked
  for when a fact which depends on it is asked
  (`core.assumptions.facts_of(e, numeric=False)`, `NUMERIC_PENDING`).
  With the two changes the substitution `a = 1` into the case `-8 < a <
  0` (or `a < -8`) of the integral above takes 2 s (more than 10 minutes
  before).
- `assumptions.limits.limit`: a **parameter confined between two
  numbers** is written with a dummy of its interval
  (`core.symbol.BoundedDummy`, whose comparisons with rational numbers
  the core decides: `core.assumptions.open_interval`, a rule of
  `add_facts`), where one positive dummy forgot one of the bounds and the
  limit stayed unevaluated: `limit(zeta(a, x), x, 0, '+')` is `oo` for `0
  < a < 1` (and the whole result has no unevaluated piece left),
  `limit(sqrt(1 - x)*polylog(a, x), x, 1, '-')` is `Piecewise((0, a >
  1/2), (sqrt(pi), Eq(a, 1/2)), (oo, a < 1/2))`. The core's limit from
  the left asks for the sign of the exponent of a leading term
  `c*(-x)**e` with parameters in `e`.
- `polylog`, `lerchphi` of a **symbolic order above the terms of the
  expansion at 1** (`lerch_expansion_at_one`): the powers before the
  singular term are the same for an integer order and for another one,
  and the comparisons of the order with the number of terms make the
  cases: `limit((polylog(a, x) - zeta(a))/(1 - x), x, 1, '-')` is
  `-zeta(a - 1)` for `a > 2` (the case `a = 3` written apart, with the
  same value) and `-oo` for `1 < a <= 2`.
- The **signs of `zeta` and `gamma` on an interval** between two real
  zeros or poles are known to the limits (`zeta < 0` on `(-2, 1)`,
  alternating between the trivial zeros; `gamma` between its poles):
  `limit(x**a*zeta(a, x), x, 0, '+')` is `-oo` for `-2 < a < 0` and `oo`
  for `-4 < a < -2`, and the conditions of the remaining cases are
  simplified with the values of the functions as variables (`(zeta(a) <
  0) & (a < 0)` for seven conjuncts and two negations). `gamma` of a
  negative non-integer argument has `is_negative` when `is_positive` is
  known.
- An unevaluated `Piecewise` with numerical conditions (`Piecewise((sqrt(2),
  1 < 0), (sqrt(3), True))` built without evaluation) has its numerical
  value: `numeric_value` gave `None` and `evalf()` the symbolic `sqrt(3)`.
- `solve` over the reals, four open points of the real solvers:
  (1) An inequality which is **linear or quadratic in the unknown with
  the parameter in the leading coefficient** is solved by cases
  (`solvers.transcendental._parametric_inequality`): on the sign of the
  leading coefficient (where it vanishes the inequality of the lower
  degree is solved, at each value of the parameter when there is one
  parameter) and of the discriminant, every boundary a case of its own.
  `solve(r*x < 1, x, domain=Reals)` was `ConditionSet(x, r*x < 1,
  Reals)` and is `(-oo, 1/r)` under `r > 0`, `(1/r, oo)` under `r < 0`,
  the real line under `Eq(r, 0)`; `r*x**2 - 1 < 0` is the real line
  under `r <= 0` and `(-1/sqrt(r), 1/sqrt(r))` under `r > 0`; `(r -
  1)*x**2 + r*x + 1 > 0` has its roots `-1` and `-1/(r - 1)` in their
  order on each side of `r = 1` and `r = 2`. With several parameters the
  conditions are the signs of the coefficients and of the discriminant
  as they are. (Coefficients which are not polynomials in the
  parameters are not taken.) A quadratic with a number for leading
  coefficient whose discriminant has one sign for every value of the
  parameter is solved too (`(x + r)**2 > 0`, `x**2 + r**2 + 1 > 0` were
  `ConditionSet`s of themselves).
  (2) A **statement on the unknown with the parameter in its bound**
  (`x > a`, `x < a - 1`, `x >= 2*a`) gives plain conditions on the
  parameter for the root candidates: a root beside several real terms is
  compared with them exactly (`solvers.solvers.sign_statement`:
  `-sqrt(a) - a + 1 < 0` was written on `atan2(im(a), re(a))/2`), a
  condition on one parameter whose solution set is a union of intervals
  and points is their disjunction (`(a >= 0) & (-a**2 + a <= 0)` was
  left so, and is `Eq(a, 0) | (a >= 1)`, each part a `ConditionSet` of
  its own, the one at a single value left out where another candidate
  gives it; the points which a condition leaves out stay inequations,
  `Ne(a, 0)`; so `x**2 - r*x + 1 < 0` is the interval between the roots
  under `r > 2` and under `r < -2`, which was under `r**2/4 - 1 > 0`), and the half-line on which a rotated root is real is tidied
  together with the statement (`a < -sqrt(2)` for `(a <= 0) & (a <
  -sqrt(2))`). **A wrong answer fixed**: `solve(x**2 - 1, x, x > r)` was
  `{-1, 1}` for every `r` (the isolation of the real roots, which
  replaces an answer left under a condition, did not read a bound with
  a parameter); it is `{-1}` under `r < -1` and `{1}` under `r < 1`.
  Beside an **inequality** such a statement is a region which moves
  with the parameter (`solvers.transcendental.restricted_to`, new): the
  solutions of the inequality are met with it by cases on the order of
  the ends. `solve(x**2 < 4, x, x < r, domain=Reals)` was
  `ConditionSet(x, (r > x) & (x**2 < 4), Reals)` and is `(-2, r)` under
  `-2 < r <= 2`, `(-2, 2)` under `r > 2`. The sign of a root over a
  denominator with the parameter (`(-b + sqrt(d))/(2*a)` beside the end
  of a region) is written on the numerator and the sign of the
  denominator, not on real and imaginary parts.
  (3) An **interval under a condition** comes under the condition that
  it is not empty as well, where the two are a plain condition on the
  parameter (`[0, 1/2 - sqrt(a + 1/4))` under `(a > -1/4) & (a < 0)` in
  `x**2 - Abs(x) - a > 0`, which was left under `a > -1/4`), and is left
  out where it is empty on its whole condition. An interval without a
  condition keeps the convention "empty where its ends cross".
  (4) **Speed**: a condition on a parameter of which the assumptions say
  nothing is decided by solving it instead of asking the facts (0.1 s
  each time), the solved conditions are kept, the roots of a polynomial
  equation with parameters are not asked back of the facts (10 to 15 s
  for a complex cube root), and the exact condition at a candidate comes
  before the question to the facts: `solve(x**3 - 2*a, x, x > a,
  domain=Reals)` 37 s -> 0.4 s. The oracles of the tests place the ends
  of the intervals among the sorted points by bisection
  (`solvers/tests/_grid.py`, compared with `Set.contains`), with the
  same values of the parameter and the same points.
- Integrals in **polylogarithms**: a power of a logarithm of a linear
  function times a rational function whose denominator has linear
  factors (`logarithmic.logarithm_power_times_rational`, a method of
  `indefinite_integral` after the Risch algorithm and of the
  antiderivatives of `definite_integral`). `log(t)/(t**2 - 1)` had no
  antiderivative and its integrals over `(1, 2)` and `(0, 2)` came back
  unevaluated; `log(t)**2/((t - 1)*(t + 2))` over `(0, oo)` is
  `2*(polylog(3, -1/2) - polylog(3, -2))/3`. `indefinite_integral(log(1
  - a*t)/t, t)` is `-polylog(2, a*t)`, where it was `-polylog(2,
  a*t*exp_polar(2*I*pi))`: the polylogarithms of the Meijer route come
  back on the plane in indefinite integrals too, and are checked there.

- `definite_integral`: the cases of the square root of a binomial cubic
  beside a monomial stay **within the time limit** (`1/sqrt(t**3 - a)`
  over `(1, oo)` and `t/sqrt(t**3 - a)` over `(2, 3)` took about forty
  seconds of a limit of thirty). The methods on the whole line of the
  parameter get an eighth of the limit there, not half (the reduction at
  the real cube root has the cells they leave), and the last
  simplification of the cases runs within what the limit has left,
  shared by the cases (`marichev.SharedTime`; `tidy` and `checked_tidy`
  take it as `shared`), where every simplification of every case had a
  quarter of the limit of its own. The cases are the same; a
  simplification which no longer fits leaves its case as it was found.

- `Piecewise`: a substitution (`subs`, the evaluating `xreplace` of the
  package, `doit`) looks at the **conditions first**, as SymPy's
  `Piecewise._eval_subs` does: the expression of a case whose condition
  became false is not substituted, nor any case after a condition which
  became true; a condition which stays undecided keeps its case. Every
  expression was substituted before, so the value at `a = 1` of the seven
  cases of the integral of `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` did
  not come in five minutes (the cases of `a < 0` evaluate elliptic
  integrals at complex arguments there); it takes milliseconds. The
  results are the same; an error raised by the expression of a case which
  does not apply is no longer raised.

- `limit_seq(Sum(n*cos(k/n)/(n - k)**2, (k, 0, n - 1))/n, n)` was `None`
  after 40 s (a Riemann sum with a double pole at the upper end and a
  trigonometric numerator; `pi**2*cos(1)/6`): the integrand without its
  pole part, mirrored to the lower end, was integrated expanded term by
  term. It is given over its denominator with the terms collected by
  their constants (`cos(1)*(cos(x) - 1)/x**2 + sin(1)*(sin(x) -
  x)/x**2`), the sines and cosines of sums by the addition formulas
  only and their products and powers as sums. `cos(pi*k/n)**2`,
  `cos(2*k/n)`, `sin(k/n)**2`, `sin(k/n)*cos(k/n)` and the poles of the
  order 3 likewise, with the terms after the leading one (against the
  partial sums at `n = 64000`).
- **Wrong sign**: `limit(exp(x)*gamma(-1/3), x, oo)` was `oo` (SymPy 1.14
  too): a constant gamma function was rewritten `exp(loggamma(-1/3))`
  for Gruntz's algorithm, where an exponential counts as positive, and
  `gamma(-1/3)` is -4.06. A gamma function of a constant which is not
  known to be positive stays as it is; the limit is `-oo`.
- `limit(hyper((-1/3,), (x,), x), x, oo)` stayed a `Limit`: Kummer's
  function with its lower parameter and its argument tending to
  infinity has the three equivalents of a positive upper parameter for
  a negative one which is not an integer too (`0` here,
  `2**(-7/6)*gamma(-1/6)/gamma(-1/3)` after the division by
  `x**(-1/6)`; `limit(hyper((-1/3,), (x,), 2*x), x, oo)` is `-oo`, the
  sign of `1/gamma(a)`). Checked against `mpmath.hyp1f1` up to
  `x = 25600`.
- `sympy_extras.assumptions.limits.limit`: **a comparison of a parameter
  with a number other than 0 reaches the core**. `limit(polylog(a, x), x,
  1, '-')` stayed a `Limit` (the core asks for the sign of `re(a) - 1`,
  and a dummy of a known sign does not carry `a > 1`): in the cases the
  parameter is written `a = 1 + q`, `a = 1 - q` with a positive dummy
  `q`, and the result is `Piecewise((zeta(a), a > 1), (oo, True))`;
  `lerchphi(x, a, b)` likewise. The case `Eq(a - 1, 0)` substitutes the
  value. A piece is checked at points which the assumptions allow only,
  `oo*sign(u)` where `u` vanishes is an unevaluated limit and no longer
  `nan` (`limit(x/gamma(a), x, oo)` at `a = 0, -1, ...`), and
  `zeta(s, a)` is known to be positive for `s > 1`, `a > 0`.
  Still unevaluated: a parameter between two numbers (`0 < a < 1`).
- `limit(zeta(2, x), x, 0, '+')` stayed a `Limit`, and `limit(zeta(a,
  x), x, 0, '+')` was `zeta(a, 0)`: where the second argument of the
  Hurwitz zeta function tends to a non-positive integer `-n` the terms
  `(a + k)**(-s)` are taken apart (DLMF 25.11.3). The limits are `oo`,
  `limit(zeta(2, x) - 1/x**2, x, 0, '+')` is `pi**2/6`; with a symbolic
  order the core raises `UnknownSignError` (the sign of `s - 1`) and the
  limit under assumptions makes the cases.
- **Elliptic definite integrals with a parameter: the same cases at any
  load, within the time limit, and the ranges with the mirror image of
  a pole**. `integrate(sqrt(t**3 - a)/(t + 2)**3, (t, 1, oo))` for a
  real `a` had its cases or not as the load of the machine left time
  for them, and took twice the time limit; it has no value for `a < -8`.
  It now gives the seven cases `a < -8`, `a = -8`, `-8 < a < 0`, `a = 0`,
  `0 < a < 1`, `a = 1`, `a > 1` in about 27 s of the 30 s limit, and
  `integrate(sqrt(t**3 + t + a)/(t + 3)**3, (t, 0, oo))` has the cases
  `a > 30` and `a = 30` (22 s; `a < 0` is still unevaluated);
  `integrate(t/sqrt(t**3 + t + a), (t, 0, 1))` takes 6 s where it took
  70. What changed:
  - `sympy_extras.integrals.elliptic`: on a range which holds the mirror
    image of a pole of the rational factor under the even-odd split of
    the cosine map (and not the pole), the value is the sum of the finite
    parts of the two parts, with Cauchy's principal value of the integral
    of the third kind beyond its pole, `F - Pi(m/n; phi | m) + log`
    (DLMF 19.7.8), real; `elliptic_integral(sqrt(x**3 + 27)/(x + 2)**3,
    x, 1, oo)` was `None`. The reductions of one integrand under
    different relations of its parameter share their map, their fields
    and their partial fractions.
  - `definite_integral`: for `R(x)*sqrt(P(x))**n` with a cubic or
    quartic `P` and a rational `R` which is not a monomial, the
    reduction to Legendre's integrals is the first method of every cell
    of the parameter, each of its steps under its own quarter of the
    limit (not under what the cells before it left); where it has the
    value of a cell the antiderivatives and the methods on the whole
    line are not tried, and the value at a cut between cells is the
    integral computed there. **Behaviour change**: a value in elliptic
    integrals of a hundred nodes or more is returned as the reduction
    wrote it (`marichev.tidy` no longer simplifies, factors and refines
    it: these ran to their limits on every case and their output
    changed with the load).
- **`solve` over the reals: roots under a statement on the unknown,
  quadratic inequalities with a parameter, and a lost solution.**
  (1) `solve(x**3 - a, x, x < 0, domain=Reals)` gave the candidate
  `-a**(1/3)/2 + sqrt(3)*I*a**(1/3)/2` under a condition written on
  `atan2(im(a), re(a))/3`; it is `ConditionSet(x, a < 0,
  {-(-a)**(1/3)})` now, and `x >= 1` gives `a >= 1` with `a**(1/3)`:
  a root of unity times a principal root is kept on the half-line of the
  parameter where it is real, in real terms
  (`solvers.solvers.real_root_form`, new: the power of the root of unity
  is proved real exactly, its argument is then one of finitely many).
  (2) **A wrong answer**: `solve(x**2 - 2*a, x, x >= 0, domain=Reals)`
  was empty at `a = 0` (the sign of `sqrt(2)*sqrt(a)` was written on
  `atan2(im(a), re(a))/2`, which is not a number there):
  `sign_statement` takes real factors which are not rational off, and
  compares `c*w**(1/n) + d` with zero for any order `n`, for `d` an
  expression in real parameters, and two roots with each other.
  (3) An inequality quadratic in the unknown with a real parameter
  (`x**2 - 1 < a` was `ConditionSet(x, a > x**2 - 1, Reals)`) is solved
  by cases on the discriminant, and with it the inequalities with `Abs`
  beside a quadratic: `Abs(x**2 - 1) < a`, `x**2 - Abs(x) - a > 0`,
  `Abs(x)**2 - 3*Abs(x) + a < 0`, `Abs(x**2 - a) < 1` (the regions of
  the cases may depend on the parameter). (4) `interval_cases` compared
  a finite end with an infinite one by the sign of `end - oo`, which
  was false: the intersections with a half-line were lost (found by the
  new cases, no released answer changed). (5) A statement `x >= 0`
  beside a real parameter was not read as a region of the real line
  (the facts about the parameters alone no longer said that the unknown
  is real).

- **Definite integrals of a logarithm over a denominator which vanishes
  at 1**: `log(t**2)/(t**2 - 1)` over `(0, 1)` (`pi**2/4`) and `(0, oo)`
  (`pi**2/2`), `log(t)/(t**2 - 1)` over `(1, oo)` (`pi**2/8`) and `(0,
  oo)` (`pi**2/4`) came back unevaluated: `log(x**n)` is `n*log(x)` on a
  range of positive numbers, the change of variable `t = 1/u` goes on
  with the other methods when the Mellin transform is not found, and
  over `(0, oo)` an integrand with a removable singularity at 1 (and no
  other zero of its denominator on the half-line) is folded onto `(0,
  1)`. `log(t**2 + a)/(t**2 - 1)` with a real `a`
  converges at `a = 0` only, and has that value as its case now.
  `log(1 - a*t)/t` over `(0, 1)` was `-polylog(2, -a*exp_polar(I*pi))`
  and is `-polylog(2, a)` (`integrals.marichev.principal_polylogarithms`,
  new, in `tidy`).

- **Wrong limits of `polylog` and `lerchphi` at the argument 1**:
  `limit(polylog(1/2, x), x, 1, '-')` was `zeta(1/2)` (-1.46) and
  `limit(polylog(a, x), x, 1, '-')` was `zeta(a)` for any symbol `a`: the
  value of the node at 1, where the series `sum(x**n/n**s)` converges for
  `re(s) > 1` only. The functions now have their expansion at 1
  (`zeta_functions.lerch_expansion_at_one`, Erdélyi 1.11 (8), (9): the
  singular term `gamma(1 - s)*(-log(x))**(s - 1)`, or the logarithmic one
  at a positive integer `s`, and the series in `zeta(s - k, a)`), as leading
  term and as series: the limit is `oo` for a real `s <= 1`, `zeta(s)`
  for `re(s) > 1`, `limit(polylog(1/2, x)*sqrt(1 - x), x, 1, '-')` is
  `sqrt(pi)`, `limit((polylog(3/2, x) - zeta(3/2))/sqrt(1 - x), x, 1,
  '-')` is `-2*sqrt(pi)`, `limit(lerchphi(x, 1/2, 2), x, 1, '-')` is `oo`
  (it stayed `lerchphi(1, 1/2, 2)`) and `limit(lerchphi(x, 2, 2), x, 1,
  '-')` is `pi**2/6 - 1`. **Behaviour change**: with an order whose
  position with respect to 1 is not known (`polylog(a, x)` for a plain
  symbol `a`) the core's `limit` raises `UnknownSignError` (`Not sure of
  sign of re(a) - 1`), as for `limit(x**a, x, 0, '+')`; symbols with
  assumptions decide (`polylog(q + 1, x)` for a positive `q` gives
  `zeta(q + 1)`). `polylog(s, 1)` itself still evaluates to `zeta(s)` as
  in SymPy. `zeta(s)` and `zeta(s, a)` have their Laurent series at the
  pole `s = 1` (Stieltjes constants): `limit(zeta(x), x, 1, '+')` is `oo`
  and from the left `-oo` (both were `zoo`), `limit((x - 1)*zeta(x), x, 1)`
  is 1 and `limit(zeta(x) - 1/(x - 1), x, 1)` is `EulerGamma` (both
  stayed).
- **Kummer's function with a non-integer upper parameter and both other
  arguments moving**: `limit(hyper((1/3,), (x,), x)/x**(1/6), x, oo)` is
  `2**(1/6)*gamma(1/6)/(2*gamma(1/3))` (it stayed; positive integers went
  by the incomplete gamma function). For a positive number `a`,
  `hyper((a,), (b,), w)` with `b` and `w` tending to `+oo` is replaced by
  its equivalent from Laplace's method on Euler's integral, in the three
  positions of the maximum (the limit of `(w - b)/sqrt(b)` is `-oo`,
  finite or `+oo`); checked against `mpmath.hyp1f1` at `x = 100, ...,
  6400`. Negative upper parameters stay.
- `series.limitseq.limit_seq`: **Riemann sums with a pole of the order 2,
  3 or 4 at an end**: the pole part is subtracted and summed as tails of
  `zeta(m, c)`. `limit_seq(Sum(n*cos(k/n)/k**2, (k, 1, n))/n, n)` is
  `pi**2/6` and `limit_seq(Sum(n*cos(k/n)/k**2, (k, 1, n)) - pi**2*n/6,
  n)` is `-cos(1) - Si(1)` (both `None` before).
- **Hermite functions of an argument which is not meromorphic**:
  `hermite(m, sqrt(x))` and `hermite_prob(m, sqrt(x))` with a symbolic or
  non-integer degree are expanded by their Taylor series in the argument
  (they are entire in it). The expansion by the derivatives in `x` took
  `zoo*m*hermite(m - 1, 0)` for a coefficient: `Limit(exp(-s*t)*hermite(m,
  sqrt(t))/sqrt(t), t, 0, '+').doit()` took 19 s and returned
  `oo*(zoo*2**m*m/gamma(1 - m/2) + 2**m*sqrt(pi)/gamma(1/2 - m/2))`; it is
  `oo*sign(2**m/gamma(1/2 - m/2))` in under a second.
- `limit` with the **tail of an incomplete gamma function** whose two
  arguments tend to infinity, in an expression with gamma functions
  (`limit(lowergamma(x, x - x**(3/4))/gamma(x), x, oo)`, 0): the tail is
  written `gamma(a)` times an exp-log function (Stirling's formula), and
  `gamma(a)` cancels: 12 s, now 1 s.
- `limit` of a **sum with hypergeometric functions which vanishes
  identically** next to the point is 0 without the seven expansions which
  looked for its leading term (`limit(x*hyper((1/2, 1), (3/2,), x**2) -
  log((x + 1)/(1 - x))/2, x, 1, '-')`: 8 s, now 1 s): when the value at a
  point on the way is 0 to the precision, the closed form is proved zero
  by the structure theorem.
- `integrals.elliptic`: **the constants of the reduction are elements of
  a typed field**, and no longer expressions cancelled over placeholder
  symbols. `definite_integral(sqrt(t**3 - 1/2)/(t + 2)**3, (t, 1, oo))`
  stayed unevaluated: the reduction took 135 s against the limit of 30,
  80% of them in the cancellation (`cancel`, `factor_terms`) of the
  partial fractions over the placeholders of the algebraic numbers. The
  new module `integrals._ellipticfractions` picks the field of the
  constants (`constant_field`: the rational numbers, the number field of
  the radicals, **the number field of the real root of an irreducible
  cubic**, the rational functions of one parameter or of several
  symbols, each with the square roots of the cosine map adjoined as
  `K[A]/(A**2 - N)`) and computes in it the partial fractions (the
  Taylor coefficients at the roots, which are divided out as the known
  images of the poles: a greatest common divisor is only taken when a
  factor of a denominator is left), the reduction of a multiple pole and
  the even and odd parts of the cosine map. The value above now takes 3 s
  and prints in 3100 characters (13800 before).
- `integrals.elliptic`: **a cubic with its real root as the parameter**.
  `sqrt((t - r)*(t**2 + r*t + r**2))/(t + 2)**3` over `(1, oo)` had no
  value under `0 < r < 1` or `-2 < r < 0`: each decision on `r` and the
  radical `A` of the map (`A**2 = 3*r**2`: the positions of the poles
  against the range) took the cylindrical decomposition minutes. An
  inequality between functions of one parameter on an interval with
  rational ends and of such radicals is now decided by
  `_ellipticfractions.sign_on_interval`: the function vanishes only at
  real roots of its norm, which are isolated, and has the sign of a
  rational point in between. The image of an end of the range may
  change its side of the middle of the cosine map inside the interval
  (at `r = 1/(1 + sqrt(3))` above): the value is then written in the
  one form which holds on both sides, with the amplitude `acos(tau)` in
  `(0, pi)`. A value which holds off isolated points of the parameter
  (the pole `-2` is sent to infinity by the map at `r = 1 - sqrt(3)`)
  comes with the condition `Ne(r, 1 - sqrt(3))`.
- `integrals.definite`: `t/sqrt(t**3 + t + a)` over `(0, 1)` and
  `sqrt(t**3 + t + a)/(t + 3)**3` over `(0, oo)` stayed unevaluated with
  the real parameter `a`. After the change of the parameter to the real
  root of the cubic, the cells of the line of the root now get their
  values from the faster reduction, and three things were missing
  around them: a case which holds at one value of the root alone (`Eq(r,
  0)`) was confirmed by no sample, which left the whole integral without
  a value (the bounds of the cases are now samples too); a value of the
  parameter between two cases at which neither holds had no case (`a =
  -2` for the first integral, where the root is the end 1: it now gets
  one from the integral at that number, checked against the
  quadrature); and a value which holds off isolated points of its cell
  (`Ne(r, -1)` for the second integral) is kept, the points leaving the
  condition of the case (and such a value is not offered to the other
  cells of the line, where the points at which it has no value are not
  known). The first integral has its five cases (`a >
  0`, `a = 0`, `-2 < a < 0`, `a = -2`, `a < -2`); the second one has
  its value for `0 <= a < 30` (a case of its own at `a = 2`) and at `a =
  30`, and stays unevaluated
  for `a < 0` (the root is inside the range) and for `a > 30` (the
  mirror image of the pole `-3` under the even-odd split of the cosine
  map lies in the range). `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)`
  gets its cases on the line of `a` in the same way when the reductions
  of its cells end within their share of the time limit.

- `functions.special.hyper`, `core.limits`: **every term of a
  hypergeometric function at its singular point 1 for `p > 2`**.
  `Hyper.expansion_at_one` gave the derivatives at 1 below the excess,
  the leading singular term and Bühring's constant only, so that
  `limit((hyper((1, 1, 1), (2, 2), x) - pi**2/6)/(1 - x), x, 1, '-')`
  stayed (it is `-oo`; with `(1 - x)*log(1 - x)` subtracted, `pi**2/6 -
  1`). With rational parameters the terms now come from the differential
  equation at 1 (Frobenius's method, new module
  `functions.special._hyper_at_one`), written for the function with a
  lower parameter raised until its excess is above `p - 2`, where the
  constants which the equation leaves free are values of derivatives at 1
  (Abel's theorem), and brought back by the contiguous relation `(theta +
  b)*F(b + 1) = b*F(b)`: every term when the excess is no integer (any
  `p`) and for a 3F2 of an integer excess (the one constant left is fixed
  by Bühring's constant of the function of the excess 0 in the same
  family); for `p > 3` and an integer excess the terms below the exponent
  `max(s, 0)`, where a constant has no closed form (a double sum in
  Bühring's theorem). Checked against the series next to 1 on some 200
  random parameter sets of both signs. Parameters common to the two lists
  are cancelled first, and the values at 1 are searched for a closed form
  once, within 1.5 s (`hyperexpand` between parameters far apart took 4 s
  each time and found nothing).
- `core.limits`: **`hyper((n,), (b,), w)` and the incomplete gamma
  functions with both arguments tending to infinity, beyond the centre**.
  A positive integer upper parameter `n` by the relation between three
  functions contiguous in it (DLMF 13.3.1), which writes the function as
  `P*hyper((1,), (b,), w) + Q` with polynomials `P`, `Q` (taken when the
  term which is only known up to a factor tending to 1 is not cancelled):
  `limit(hyper((2,), (x,), x)/x, x, oo)` is 1, `limit(hyper((3,), (2*x,),
  x), x, oo)` is 8; these stayed. The tails, where `(w - a)/sqrt(a)` is
  infinite: `uppergamma(a, w)` is equivalent to `w**a*exp(-w)/(w - a)`
  above, `lowergamma(a, w)` to `w**a*exp(-w)/(a - w)` below (DLMF 8.11.6,
  8.11.7), `hyper((1,), (a + 1,), w)` to `a/(a - w)` below:
  `limit(uppergamma(x, 2*x)/gamma(x), x, oo)` raised `NotImplementedError`
  and is 0, `limit(uppergamma(x, 2*x)*x*exp(2*x)/(2*x)**x, x, oo)` is 1.
  The equivalent of `hyper((1,), (b,), w)` is written with Stirling's
  formula, without gamma functions (11 s became 0.5 s).
- `series.limitseq.limit_seq`: **Riemann sums with a simple pole at an
  end** of the interval which the points `k/n` keep off: the pole is
  subtracted (the rest has Riemann sums) and its sums are harmonic
  numbers, `log(n) + log(b - a) - psi(c) + o(1)`. `limit_seq(Sum(cos(k/n)/k,
  (k, 1, n)), n)` is `oo` and `limit_seq(Sum(cos(k/n)/k, (k, 1, n)) -
  log(n), n)` is `Ci(1)` (both were `None`); at the upper end and at both
  ends likewise (`n*Sum(1/(k*(n - k)), (k, 1, n - 1)) - 2*log(n)` tends to
  `2*EulerGamma`). The integral of a Riemann sum is taken from the end
  where the integrand is defined first (`Sum(sin(pi*k/n)/(n - k), (k, 1,
  n - 1))` tends to `Si(pi)`; it was `None`). A case of the integrator
  which only says that a real linear expression of the one parameter is
  not 0 (`Abs(arg(a**(-2))) <= 0`) no longer leaves an unevaluated last
  case: the value at the excluded point is computed, and is a case of its
  own when the general form does not have it (`Sum(n*(cos(k*a/n) -
  1)/k**2, (k, 1, n))` tends to `-a*Si(a) - cos(a) + 1`,
  `Sum(sin(a*k/n)*cos(k/n)/k, (k, 1, n))` to its form with the cases `a =
  1` and `a = -1`; both were `None`). A sum over points one of which is
  the singular point (from `k = 0`, or a rational point inside) is still
  refused: its term there is not defined.
- `sympy_extras.integrals` (definite integrals with real parameters,
  sympy-extras#53): cases on sets of measure zero of the parameters, two
  wrong values with a parameter in an end of the range, and integrals
  which came back unevaluated.
  - **Wrong**: `definite_integral(log(t), (t, 0, b))` with a real `b`
    was `b*log(Abs(b)) - b` for `b != 0`, the integral of `log(Abs(t))`:
    without `I*pi*b` for `b < 0` (the numbers gave `2 - 2*log(2) -
    2*I*pi` at `b = -2`). It is `b*(log(b) - 1)`. `log(b - t)` over `(0,
    b)` was `b*(log(-b) - 1 - I*pi)`, right for `b > 0` alone; it has the
    case `b*(log(-b) - 1 + I*pi)` for `b < 0`. A value of the methods
    for every value of the parameters of the ends is now checked in each
    region of their space (`_ParameterRegions.refutes`) and replaced by
    the cases of the regions when one refutes it;
    `parameterspace.parameter_space` no longer refuses a singularity
    which is at an end for every value of the parameters.
  - A pole which is **removable on a curve** of the plane of the
    parameters: `log(t**2 + a)/(t**2 + b)` over `(0, oo)` diverges for
    `b < 0` except on the line `a = b + 1`, where the logarithm vanishes
    at the pole; the result has the case `Eq(a, b + 1) & (b < 0)` (and
    `pi` at `(a, b) = (1, 0)`). With one parameter, `log(t + a)/(t - 1)`
    over `(0, 2)` has the case `pi**2/4` at `a = 0`.
    `parameterline.removable_polynomials` gives the curves (the
    resultants of `P - 1` and the singular polynomials for the factors
    `log(P)`).
  - The **walls where a singularity is at an end with parameters**:
    `1/sqrt(t - a)` over `(0, b)` was `2*(sqrt(b - a) - sqrt(-a))` under
    `Ne(a, 0) & Ne(a, b)` with the unevaluated integral on both lines;
    it has no condition now. The same for `(t - a)**(-1/3)`, `log(t -
    a)` (cases on the walls, a value everywhere) and `1/sqrt(t)` over
    `(a, b)`. `ParameterSpace.points` are the cells of dimension zero,
    checked too; a wall `a = b` is written `Ne(a, b)`, `a > b`.
  - **Isolated values**: `(1 - cos(a*x))/x**2` over `(0, 1)` is
    `Piecewise((0, Eq(a, 0)), (a*Si(a) + cos(a) - 1, True))` (it was the
    unevaluated integral at `a = 0`, under `Abs(arg(a**(-2))) <= 0`):
    `conditions.real_form` reads a bound 0, and the points which a
    condition `Ne` leaves out get their cases
    (`with_special_values(condition_points=True)`).
  - `exp(a*x)*log(x)` and `Ei(a*x)` over `(0, 1)` with a real `a` of
    either sign, which were unevaluated: `Piecewise((-1, Eq(a, 0)),
    ((log(Abs(a)) - Ei(a) + EulerGamma)/a, True))` and `(a*Ei(a) - exp(a)
    + 1)/a` (`-oo` at `a = 0`, where `Ei(0*x)` is). `antiderivative`
    integrates `Ei`, `Si`, `Ci`, `Shi`, `Chi` of a linear argument times
    an elementary function by parts, and takes the generic branch of an
    antiderivative which the rules give with the case of one value; a
    limit which comes case by case on the sign of a parameter is the one
    expression of the core when it agrees with every case.
  - A **cubic with one real root for every value of the parameter**
    under a square root: `1/sqrt(t**3 + t + a)` over `(0, oo)`, or from
    its real root, which were unevaluated, by the change of the parameter
    to the root; the value is written with `IndexedRoot(a + t**3 + t, t,
    0)`, in the cases `a >= 0` and `a < 0`.

- `sympy_extras.core.limits`, `functions.special.hyper`: **limits of
  hypergeometric functions beyond their leading term**, which stayed
  unevaluated (none was wrong). `Hyper.expansion_at_one(w, n)` gives the
  terms below `w**n` of `hyper(ap, bq, 1 - w)` at the singular point 1
  for `p = q + 1`: all of them for a 2F1 (the connection formula, the
  logarithmic series with digamma functions for an integer excess `s =
  c - a - b`, Euler's transformation for a negative one), for `p > 2`
  the values of the derivatives at 1 below the excess, the power
  `C*gamma(-s)*w**s` and, for a 3F2 of the excess 0, Bühring's constant.
  The series and the leading term of `hyper` at 1 use it:
  `limit(hyper((1/2, 1/2), (1,), x) + log(1 - x)/pi, x, 1, '-')` is
  `4*log(2)/pi`, `limit(elliptic_k(x) + log(1 - x)/2, x, 1, '-')` is
  `2*log(2)`, and `limit((hyper((1/3, 1/2), (2,), x) - hyper((1/3, 1/2),
  (2,), 1))/(1 - x), x, 1, '-')` is minus the derivative at 1 (it was
  `oo*sign(...)` of a difference which is zero when the value at 1 was
  written as the function there; `Hyper.value_at_one`). The expansion
  holds **on the cut beyond 1** with the principal values of the powers
  and logarithms of `1 - z` (the function there is the limit from below
  the cut, as for mpmath and SymPy): `limit(hyper((1, 1, 1), (2, 2), x),
  x, 1, '+')` is `pi**2/6` without numerical comparisons. A series is
  given to the order asked or refused, never to a lower order.
- **`p <= q - 1` at `-oo`**: `Hyper.oscillation_at_minus_infinity` and
  `wave_at_minus_infinity` give the leading term of the exponential part
  of the expansion (waves `t**(nu/2)*cos(2*sqrt(t) + pi*nu/2)` for `p = q
  - 1`, growing waves below), and a factor `hyper(..., -x)**k` whose
  waves lead is replaced by them when the other factors are exp-log
  functions: `limit(hyper((1,), (1/2, 3/2), -x), x, oo)` is 0,
  `limit(hyper((), (1/2,), -x), x, oo)` is `AccumBounds(-1, 1)`.
- **`hyper((1,), (b, ), w)` with `b` and `w` tending to infinity, and the
  incomplete gamma functions of two such arguments**, by the uniform
  behaviour of the regularised functions (the normal distribution at the
  limit of `(w - a)/sqrt(2*a)`): `limit(hyper((1,), (x,), x)/sqrt(x), x,
  oo)` is `sqrt(pi/2)`, `limit(lowergamma(x, x)/gamma(x), x, oo)` is 1/2
  (it raised `NotImplementedError`).
- `limit`: a limit which is not found is tried **in the positive
  distance from the point** (`(1 - x)**(5/12)` has no leading term in
  `x - 1` going to 0 from the left) and, for a sum, term by term when
  every term has a finite limit; both for the outermost limit only.
- **Behaviour change**: an unbounded oscillation is the set of its
  accumulation points, `limit(x*cos(x), x, oo) == AccumBounds(-oo, oo)`,
  `limit(x**2*sin(x)**2, x, oo) == AccumBounds(0, oo)`, and
  `limit(x*(cos(x) + 2), x, oo) == oo`; these were `oo*sign(AccumBounds(-1,
  1))`, ..., `oo*sign(AccumBounds(1, 3))` (SymPy 1.14 answers the same).
- `series.limitseq.limit_seq`: **Riemann sums of integrands with
  removable singularities**: `limit_seq(Sum(sin(k*x/n)/k, (k, 1, n)), n)`
  is `Si(x)` (it was `None`: `sin(x*t)/t` is not defined at the end 0).
  The denominator may vanish at an end which the points `k/n` keep off,
  or at an irrational point inside, when the numerator vanishes there to
  the same order at every value of the parameters. The integral of a
  Riemann sum with parameters is now compared with a quadrature on each
  side of every parameter of unknown sign: the integral of `(exp(x*t) -
  1)/t` over `(0, 1)` comes as `Ei(x) - log(x) - EulerGamma` for a real
  `x`, which is right for `x > 0` only (see sympy-extras#25), and is not
  taken.
- **The precision of mpmath belongs to the thread in every module.** The
  125 places outside the core which set it themselves
  (`mpmath.workprec`, `mpmath.workdps`, assignments to `mp.prec`,
  `mp.dps`, `iv.prec`, `iv.dps`: the quadratures and the recognition of
  constants of `integrals`, the Thue equations, `nsimplify`, the
  validated integrals, the root isolation) now take the lock of
  `sympy_extras.core._precision`, with the new blocks `working_digits`,
  `interval_precision`, `interval_digits` (the interval arithmetic
  `mpmath.iv` has a precision of its own) and `ambient_precision` (for
  the code which computes at the precision it finds:
  `assumptions.intervals.evaluate`, `validated.enclosure`, the nodes of
  the quadratures, the grids of `solvers.isolation`). Of 222 results of
  a quadrature, a root of a solver, `recognize_constant`, `nsimplify`
  and `validated_integral` computed by three threads next to three
  calling `evalf` with 5 to 3000 digits, nine were wrong or missing.
  `solvers.thue_equation.at_precision` returns such a block (it was a
  generator context manager).
- **A time limit firing inside a block of precision** left the lock held
  for ever and `mpmath.mp.prec` at the precision of the block: the limit
  is an exception raised by a signal handler between two instructions,
  and it was raised between the acquisition of the lock and the `try`
  which releases it, at the first instruction of `__exit__`, or (in
  `numeric_value`) inside the setter of mpmath putting the precision
  back: 67 of 400 limits of a millisecond around a loop of blocks left
  one or the other. The limits now raise nothing while the code of
  `core/_precision.py` runs (`sympy_extras._timeout.protect`; the handler
  comes back a millisecond later), the wait for the block of another
  thread checks them itself (`_timeout.checkpoint`), and `numeric_value`
  uses the block.
- **Exact numbers of gigabytes are refused** (`OverflowError`) instead
  of being built inside calls which no time limit interrupts. A float
  of the core is an exact dyadic rational: `evalf(exp(10**10))` made
  the integer `2**14426950356` (1.8 GB) by `Fraction(2)**exponent`,
  hours of squarings deaf to the limits. The exact value of an mpmath
  float is now made by a shift and refused above `2**27` bits
  (`core.numbers.MAX_EXACT_BITS`, `check_exact_size`); **`evalf` leaves
  such an expression as it is** (`numeric_value` still has its value),
  `Float('1e1000000000')`, `Integer(3)**Integer(10**10)`,
  `Rational(3, 2)**(10**9)`, `Float(2.0)**Float(1e10)` and
  `Float(2.5)**Integer(10**12)` raise `OverflowError`; a float to an
  integer power whose exact value is above a million bits is computed
  numerically; `assumptions.intervals.range_on_box` gives no range when
  an end is beyond the size.
- `matrices.svd_numberfield`: two roots which are not separated were
  bisected down to the width `2**-16384` before the comparison was given
  up (more than ten minutes for each root); the width is `2**-4096`, and
  `polys.rootisolation.dup_sign_at` takes the sign of an integer instead
  of a value reduced to lowest terms at each step of Horner's rule
  (3.5 times faster at 4096 bits).
- `solvers.exponential_diophantine`: the loop which doubles the digits
  until the partial quotients of `log b/log a` settle had no end; it
  raises `ArithmeticError` above 65536 digits.
- Rust core: the **parser reads tuples and `hyper`**: `()`, `(a,)`,
  `(a, b)` are `Tuple`s (as in Python) and `hyper((a1, ...), (b1, ...),
  z)` is the hypergeometric function, so that what `sstr` prints of a
  `hyper` reads back (it failed with `expected ")"`); `LambertW` is read
  too.
- Rust core: the **numeric value of `hyper` at a pole of a
  transformation** (`c - a - b` an integer in `2F1` near `z = 1`) could
  be wrong from the 4th digit and still be called reliable:
  `2F1(1, 7/9; 16/9; 0.842273333)` was `1.99978...` (mpmath:
  `1.99996856...`). The parameters are rounded rational numbers in the
  core, so `c - a - b` was a rounding error away from 0 and `hypercomb`
  took it for a near-pole at the higher precision of the reliability
  check; a parameter within the precision asked for of a pole now counts
  as on it, and the limit is taken by perturbation as mpmath does.
- `sympy_extras.core`: **`evalf` in several threads at once** gave
  results of the wrong precision. The count of the bits which a sum
  loses by cancellation was one object of the module, and the precision
  of mpmath (`mpmath.mp.prec`) is one for the process: of 252 calls with
  5 to 400 digits made by eight threads, about ninety were wrong (`pi`
  to 400 digits right to 150 and then zeros), and `mpmath.mp.prec` was
  left at another value than 53 for good. The count is now kept for each
  thread, and the blocks of precision of the core take a re-entrant lock
  (`sympy_extras.core._precision.working_precision`, in place of
  `mpmath.workprec`), so that one thread at a time changes the precision;
  the modules outside the core which call `mpmath.workprec` themselves
  are not covered yet. An evaluation which failed inside another one (a
  rule of a function catching the error of an `evalf` it tried) left the
  outer one without the bits it had counted (`0.0` for `5.0e-21`); the
  count is put back when an evaluation is left by an exception.
  `global_parameters` (`evaluate`, `distribute`, `seterr`) is now of the
  thread, as SymPy's is: a block of `evaluate(False)` or
  `distribute(False)` in a thread (`evalf` has one) changed what the
  other threads built meanwhile. **A thread now starts with the default
  switches**, whatever the thread which started it has set. The table of
  the function names of the parser is filled at once (a thread parsing
  during the first parse of another found half of it).
- `matrices.svd.svd` of **a matrix with symbols of generic rank above 2**
  (and of rank 2 with more than two rows and columns) raised
  `NotImplementedError` ("done: rank 1, two rows, two columns"). It is
  decomposed when its entries are polynomials in the symbols (taken to
  be real) with rational coefficients. With `G = M.T*M` and `s` the
  product of the distinct irreducible factors of its characteristic
  polynomial, the projector on the eigenspace of a root `l` of `s` is
  `N(l)/s'(l)`, `N(l) = (s(t)/(t - l))(G)` (the adjugate of `l - G` up
  to a factor for a simple root): columns of `N`, made orthonormal by
  Gram–Schmidt written with determinants (a factor of multiplicity `e`
  takes `e` columns), are the singular vectors `v`, and `u =
  M*v/sqrt(l)`, all with polynomials in `l` reduced by its factor, without
  fractions. The roots are written by the formulas up to the degree 2,
  in trigonometric form for a cubic, and as
  `polys.cad.indexedroot.IndexedRoot` (the indexed real roots, from the
  largest) beyond. The formulas fail only where a polynomial in the
  symbols vanishes (discriminants and resultants of the factors: two
  singular values meet; trailing coefficients: one vanishes; the
  resultant of a factor with the Gram determinant of its columns); a
  matrix made of blocks up to permutations is decomposed block by block,
  where singular values of different blocks may meet freely. Each
  irreducible factor of these polynomials which can vanish at real
  values within the assumptions must give a symbol as a polynomial in
  the others (`a = 1`, `a = b`; `a = 0` for `a**2 + b**2`): the matrix
  is decomposed again there, into the same shape (zeros on the diagonal
  of `S`, orthonormal vectors of the null spaces), and that is a case of
  the `Piecewise` entries of `U`, `S` and `V`. With one symbol, where
  the chosen columns of the projector fail at a value which is not
  rational, other columns are used there, as cases with the condition
  that a polynomial does not vanish (`Ne(6*a**2 - 4*a, 3)`: the core
  does not decide such a condition at the exact irrational value, and
  the entry stays a `Piecewise` there). Otherwise (`a**2 = 2`, a
  curve which is not a graph, entries which are not polynomials or
  contain `I`) `NotImplementedError` names the factor: nothing is
  returned which fails on a subset of the values. Results for the
  generic rank 1 and for two rows or columns are unchanged; three
  matrices which those formulas refused are decomposed by the new method
  (`[[r, 1], [0, 1]]` with the case `r = 0`, `[[a, 0], [0, 2], [0, 0]]`,
  `[[p, 1, 0], [0, 1, 0], [0, 0, 1]]`). `polys.cad.indexedroot` keeps the
  roots with rational coefficients it has written (an expression with
  the same root many times is evaluated once per root). **Behaviour
  change**: results where there were `NotImplementedError`s; `S` has
  cases too (the order of the singular values at a special value is that
  of the matrix of numbers there).
- `matrices.svd.svd` of a matrix with one symbol whose singular vectors
  change at **irrational values of the symbol** raised
  `NotImplementedError` (`[[a, 1, 0], [1, a, 1], [0, 1, a]]`: "may change
  where 2*a**2 - 1 or a**2 - 2 vanishes"; about one random dense matrix
  with a symbol in eight, 14 of 116 in the two random runs). Each real
  root of such a factor which the assumptions of the symbol admit is a
  case now: `Eq(a, sqrt(2))`, `Eq(a, -sqrt(2)/2)`, `Eq(a,
  IndexedRoot(a**3 - 2*a**2 + 3*a + 4, a, 0))` from the degree 3 (the
  core decides these conditions when the exact value is substituted).
  The matrix of numbers there is decomposed by the new module
  `matrices.svd_numberfield` (`real_embeddings`, `real_field_svd`, with
  the classes `RealField` and `Embedding`): the exact decomposition over
  the number field `K = QQ[a]/(p)` of the root. The characteristic
  polynomial of `M.T*M` is factored over `K` (Trager), the eigenvectors
  are found over `K[t]/(f)` for each factor `f` and made orthogonal
  without square roots, once for all the real roots of `p`; at each
  root, the roots of `f` are those real roots of its norm (a polynomial
  with rational coefficients) which interval arithmetic does not
  exclude, the intervals being refined until `deg f` of them are left,
  and the singular values are put in decreasing order by isolating
  intervals refined until they are disjoint (the order is certified).
  They are written in the field for a factor of degree 1, by the
  quadratic formula for the degree 2, and as indexed real roots of the
  norm beyond (`IndexedRoot`, of a polynomial of the degree `deg f * deg
  p`); zeros on the diagonal of `S` come with orthonormal vectors of the
  null spaces, as at the rational values. `svd` of **a matrix of numbers
  with a square root of a rational number or a real `CRootOf` /
  `IndexedRoot`** (polynomials in one such number), which raised
  `NotImplementedError` too, is the compact decomposition over the same
  fields. Still refused, with the factor named: an irrational value of
  a symbol in a matrix with another symbol, a curve which is not a
  graph, two different algebraic numbers in a matrix of numbers. The
  decompositions which were returned before are unchanged (compared on
  the 102 random matrices which were decomposed and on those of the
  tests). **Behaviour change**: results where there were
  `NotImplementedError`s.
- **The refusal of `svd` for a matrix with two symbols took 10 to 20
  seconds** (`[[a, 1, b], [0, a, 1], [1, 0, b]]`: 20 s, now 0.05 s): the
  assumptions were asked, 2 seconds for each factor, whether polynomials
  in two symbols vanish which do. A factor which is zero at a rational
  point, or has both signs at two rational points of a convex set of
  values which the assumptions admit, vanishes, and is not asked about
  (`_changes_sign`; symbols with other assumptions than those on their
  sign are always asked about); a factor is asked about once in a
  decomposition; the trailing coefficients (the determinant) and the
  resultants are looked at before the discriminants, and the matrix is
  refused at the first polynomial whose zeros are not covered. The
  proofs which succeed are made as before. **Behaviour change**: the
  message of the refusal of a matrix with several symbols names the
  factors of the first such polynomial, no longer those of all of them.
- **Real solutions with a parameter which is not known to be real.**
  `solvers.solveset.solveset(Eq(log(x), a), x, Reals)` was
  `Intersection({exp(a)}, Interval.open(0, oo))`, which is `{1}` at
  `a = 2*I*pi`: the kernels of `solvers.transcendental` (`log`, `exp`,
  roots, the tangent of the half angle) are real functions, and a value
  they are inverted at which is not known to be real now carries the
  condition that it is, `ConditionSet(x, Eq(im(a), 0), {exp(a)})`
  (`solvers.solvers.real_condition`: `a >= 0` for `sqrt(a)`); values
  under a condition (`ConditionSet(t, a >= 0, {-sqrt(a), sqrt(a)})`) keep
  it through the inversion. `exp(x) = a`, `sqrt(x) = a`, `sinh(x) = a`,
  ... with a complex `a`, which were left unsolved, are solved under
  their conditions. In `assumptions.solve.solve` the membership in the
  reals of a candidate with parameters was normalized to true
  (`(-oo < sqrt(a)) & (sqrt(a) < oo)`), and that of a real symbol is
  true by its flags: `solve(Eq(x**2, a), x, domain=Reals)` was
  `{-sqrt(a), sqrt(a)}` whatever the sign of `a` and is
  `ConditionSet(x, a >= 0, {-sqrt(a), sqrt(a)})`,
  `solve(Eq(log(x)**2, a), x, domain=Reals)` likewise, and for a real
  symbol `x` and a complex `a`, `solve(Eq(log(x), a), x)` is
  `ConditionSet(x, Eq(im(a), 0), {exp(a)})`. A candidate whose reality
  has no such condition stays in `Intersection({...}, Reals)`. (An
  unknown with other flags, `Symbol('k', integer=True)`, and no domain
  keeps the rule of the flags: a candidate which they do not decide is
  kept.)
- **No root of `solve_equation` is decided at sample values of the
  parameters** any more. A condition derived from the residual is the
  condition of the case where it is proved to be the exact one (the
  residual an injective function of the inverse function replaced, or
  all the values of the node replaced); otherwise the statement
  `Eq(residual, 0)` stands beside it (`log(x)**2 = a`: the case of
  `exp(-sqrt(a))` said `nan` at `a = -pi**2`, where it is the root
  `-1`), and it is the condition of a root for which none is derived
  and whose residual is not proved zero. A candidate which positive
  parameters refute is no longer dropped because no sample satisfied it
  (`sqrt(x**(1/3) + x) + (x - y)**(1/5)` for `y`: the root `y = 0` at
  `x = 0`). `x**x = a` and `x*log(x) = a` are proved for every `a`. The
  results no longer depend on `settings.numerical_checks`.

- `series.limitseq.limit_seq`, Riemann sums with an oscillating or
  symbolic frequency (all `None` before unless said):
  - **a real parameter in the integrand**, when it is continuous on the
    interval at every value of the parameter; the integral comes with
    its cases: `Sum(sin(k*x/n)/n, (k, 1, n))` is `Piecewise((0, Eq(x,
    0)), ((1 - cos(x))/x, True))`, `Sum(1/(n + k*p), (k, 1, n))` is
    `log(p + 1)/p` for a positive `p`. **A wrong limit**:
    `Sum(exp(k*x/n)/n, (k, 1, n))` was 1 and is `(exp(x) - 1)/x` (1 at
    `x = 0`);
  - **waves of a frequency which does not depend on `n`**: a summand
    which is a polynomial in `sin(alpha*k + beta)`, `cos(alpha*k + beta)`
    and `(-1)**k` whose coefficients are summands of Riemann sums has
    the limit `mean(wave)*integral` for each wave of the product
    written as a sum, the mean being 0 unless `alpha` is a multiple of
    `2*pi`: `Sum((-1)**k*exp(k/n)/n, (k, 1, n))`, `Sum(cos(k)*k/n**2,
    (k, 1, n))`, `Sum((-1)**k*log(k/n)/n, (k, 1, n))` are 0,
    `Sum(sin(k)**2*exp(-k/n)/n, (k, 1, 2*n))` is `(1 - exp(-2))/2`; with
    a real symbol in the frequency the multiples of `2*pi` are a case,
    `Sum(cos(k*x)/n, (k, 1, n))` is `Piecewise((1, Eq(sin(x/2), 0)), (0,
    True))`;
  - **trigonometric series with a closed form** (new module
    `concrete.fouriersums`, `fourier_series_sum`: the Fourier series of
    the Bernoulli polynomials, `sum(sin(a*k)/k**s)` for odd `s`,
    `sum(cos(a*k)/k**s)` for even `s` and `s = 1`, with phases, `(-1)**k`
    and products of waves): `Sum(sin(k)/k, (k, 1, oo)).doit()` is `(pi -
    1)/2` (it stayed), `limit_seq(Sum(sin(a*k)/k, (k, 1, n)), n)` is
    `Piecewise((0, Eq(sin(a/2), 0)), (-a/2 + pi*floor(a/(2*pi)) + pi/2,
    True))`, `Sum(cos(k*x)/k, ...)` tends to `-log(2*Abs(sin(x/2)))`, and
    to `oo` at the multiples of `2*pi`.
- `limit` of hypergeometric functions:
  - **wrong limits at the singular point 1** of a `p = q + 1` function:
    `limit(hyper((1, 1), (3,), x), x, 1, '-')` was `zoo` (2),
    `hyper((1, 1, 1), (2, 2), x)` `zoo` (`pi**2/6`), `hyper((-1/2, 1/2),
    (1,), x)` `zoo` (`2/pi`), `sqrt(1 - x)*hyper((1, 1), (3/2,), x)` 0
    (`pi/2`); SymPy 1.14 answers the same. The function was its own
    leading term there and its series the one by the derivatives (`2 +
    zoo*x`). By the excess `s = sum(bq) - sum(ap)` the leading term is
    the value at 1 (Gauss's sum for a 2F1), `-C*log(1 - z)` or
    `C*gamma(-s)*(1 - z)**s` (`Hyper.behaviour_at_one`); the series is
    that of the closed form, or refused;
  - **the behaviour at infinity**: a hypergeometric function which is a
    factor of the expression is replaced by an equivalent function
    (`Hyper.behaviour_at_minus_infinity`, the first residue of the
    Barnes integral with its powers of `log` for a repeated least upper
    parameter, for `p >= q - 1`; `Hyper.behaviour_at_plus_infinity`,
    the exponential term for `p <= q`). `sqrt(x)*hyper((1/2, 1/2), (1,),
    -x)/log(x)` tends to `1/pi`, `x**(1/3)*hyper((1/3,), (5/4,), -x)` to
    `gamma(5/4)/gamma(11/12)`, `sqrt(x)*hyper((1/2, 1), (), -x)` to
    `sqrt(pi)` (they stayed). **Wrong limits** through closed forms:
    `x*hyper((1, 1, 1), (2, 2), -x)/log(x)**2` was 0 (1/2),
    `x**(1/4)*hyper((1/4, 3/4), (1/2,), -x)` `AccumBounds(sqrt(2)/2, 1)`
    (`sqrt(2)/2`), `x**(3/4)*exp(-2*sqrt(x))*hyper((), (2,), x)`
    `sqrt(pi)/2` (`1/(2*sqrt(pi))`);
  - **the variable in the parameters at the argument 1**: Gauss's sum
    where `c - a - b` is positive on the way, `limit(x*hyper((1, 1), (x +
    2,), 1), x, 0, '+')` is 1; the binomial series `hyper((-x,), (), 1/2)`
    is `2**(-x)`; `meijerg` functions are followed through their closed
    forms as `hyper` is (`limit(meijerg((), (), (0,), (), x), x, oo)`).
  - Found on the way, all wrong in SymPy 1.14 too: the limit of
    `sqrt(x)*exp(-x)*besseli(1, x)` at infinity was `sqrt(pi/2)`
    (`1/sqrt(2*pi)`), that with `besseli(0, x)` stayed; `cos(atan(x)/2)`
    at infinity was `AccumBounds(sqrt(2)/2, 1)` (`sqrt(2)/2`);
    `polylog(2, -x)/log(x)**2` was 0 (`-1/2`; `polylog(s, -oo)` is `-oo`
    for a positive `s`); `elliptic_e(x)` and `elliptic_k(x)` at 1 were
    `zoo` (1 and `oo`); the limit of `Piecewise((n, Eq(exp(a/n), 1)),
    (n**2, True))/n` at infinity was 1, the piece whose equation holds
    in the limit only (it stays with a parameter; without one an
    equation which holds at the point fails next to it, and an
    inequality has the side of the limit).
  - Three regressions of the above and of the solver's real solutions,
    seen in the integrals: the helpers `_besseli`, `_besselk` are
    written with the functions unless their argument is infinite (with
    an order tending to 0 at a fixed argument the series had
    `Subs(Derivative(besseli(xi, z), xi), xi, 0)`, and
    `definite_integral(exp(-k**2/(4*t))*exp(-s*t)/(2*t), (t, 0, oo))` was
    no longer `besselk(0, k*sqrt(s))`); a limit of a sum which is not
    found is taken with the terms free of the variable set apart (the
    constant may cancel the value of a hypergeometric function at its
    singular point, where it has no further series:
    `definite_integral((t*(1 - t**2)**2)**(1/4), (t, 0, 2))` stayed);
    `integrals.antiderivative.real_candidates` reads the sets the solver
    answers over the reals since it asks whether a solution with
    parameters is real (`Union({c}, Intersection({...}, Reals))` for
    `x**3 = c**3`, `ConditionSet(x, a >= 0, {-sqrt(a), sqrt(a)})`): the
    singular points of `1/(x**3 - c**3)` were not found.
  **Behaviour changes**: values where there were `None`, `Limit` nodes
  and wrong values; `Sum(sin(k)/k, (k, 1, oo)).doit()` and the like are
  closed forms; `limit(hyper((1/3, 1/5), (1/7,), -x), x, oo)` is 0 (a
  `Limit` before); limits of a `Piecewise` whose equation in the
  variable and a parameter holds at the point stay unevaluated;
  `hyper(...).series` at the singular point 1 raises
  `NotImplementedError` where the function has no closed form.
- **The answers no longer depend on the load of the machine**: the time
  limits are in the seconds of `sympy_extras._timeout.clock`, the wall
  clock less the time the thread was kept waiting for a processor by
  the other processes (on Linux, the run delay of
  `/proc/self/schedstat`; elsewhere the wall clock, as before). The
  case `a > 1` of `definite_integral(1/(t**2 - a), (t, 0, 1))` is
  `(log(sqrt(a) - 1) - log(sqrt(a) + 1))/(2*sqrt(a))`, as a doctest of
  `docs/integrals.md` has it, but with twenty-five busy processes for
  each processor it came out as `(-log(sqrt(a) + 1) + log(Abs(sqrt(a) -
  1)))/(2*sqrt(a))` in every run: the steps which decide the form (the
  candidates of a cell of the line of the parameter, `refine` and the
  other simplifications of `tidy`, the limits of a few seconds inside
  `ask`) take a thirtieth of their limits on a free machine and ran out
  of them. With a shorter time more forms appear (the value of the
  case `a < 0` for both cases, `-atanh(1/sqrt(a))/sqrt(a)` from the
  methods on the whole line). Now a computation which is kept waiting
  lasts longer by that and finds what it finds on a free machine; a
  computation which sleeps is not waiting for a processor, and its
  limit stays that of the wall clock. `time_limit`, `attempt` and
  `remaining_time` use the clock, and so do the budgets kept by hand
  (the cases of a parameter in `integrals.definite`, the special values
  of `_special_values`, the validated quadrature). **Behaviour change**:
  on a loaded machine a limit of `n` seconds may last longer than `n`
  seconds of the wall clock. `sympy_extras._testing.simulated_load`
  makes the clock of a loaded machine for the tests.
- `sympy_extras.assumptions.solve`: **complex roots against real
  bounds**. `solve(x**3 - a, x, [x > 0, x < 1], domain=Reals)` with a
  positive `a` raised `TypeError: invalid comparison of non-real
  -a**(1/3)/2 - sqrt(3)*I*a**(1/3)/2` (so did `x**4 - a` and `x**3 +
  a`): the complex roots were substituted in the bounds, and the core,
  which knows that they are not real, refuses the comparison as SymPy
  does. An inequality which cannot be written at a candidate does not
  hold there, and when real solutions are wanted the candidates are
  first looked at with the signs the assumptions give to the parameters
  (flags of the symbols or statements, `a > 0`): those which are not
  real for any value are dropped, those which are real in a form which
  does not show it are written by their real part. The answer is
  `ConditionSet(x, (x > 0) & (x < 1), {a**(1/3)})`, the form of the
  conditional answers of `solve` (with `cases=True`: `ConditionSet(x, a
  < 1, ...)`); `solve(x**3 + a, x, domain=Reals)` is `{-a**(1/3)}` (it
  was the three cube roots written with `(-1)**(1/3)`, two of them not
  real), `solve(x**4 - a, x, domain=Reals)` is `{-a**(1/4), a**(1/4)}`.
  With a parameter of unknown sign nothing is compared and the
  candidates stay in the `ConditionSet`, as before.
- `sympy_extras.core`: a product of `zoo`, accumulation bounds and a
  third factor **recursed without end** (`zoo*atan(zoo)*sqrt(3)`,
  `mul(zoo, AccumBounds(-1, 1), x)`: `RecursionError`; it was met by
  `.subs(a, 0)` on the cases of `definite_integral(1/(t**3 - a), (t, 0,
  1))`). The product of `zoo` and the bounds was handed back to `mul` as
  the coefficient, which opened it again. A coefficient which is not
  real no longer enters the bounds: `zoo` absorbs the other factors as
  it does without them and the product with the bounds stays
  (`zoo*AccumBounds(-1, 1)*sqrt(3)` and `zoo*AccumBounds(-1, 1)*2` are
  `zoo*AccumBounds(-1, 1)`, in every order of the factors; SymPy answers
  `zoo`, `zoo*AccumBounds(-1, 1)` or `zoo*AccumBounds(-sqrt(3),
  sqrt(3))` according to the order, and `zoo` says too much when the
  bounds hold 0), `nan` absorbs the bounds (`AccumBounds(-1, 1)*nan`
  was the unevaluated product), `zoo*AccumBounds(-1, 1)*0` is `nan`
  (the 0 was dropped), two bounds under `zoo` combine, and
  `mul(x, AccumBounds(0, 1), oo)` is `x*AccumBounds(0, oo)` in every
  order (`x*oo*AccumBounds(0, 1)` kept `oo*x` apart).
- **`Ei` of a real argument of either sign: a wrong imaginary part.**
  `definite_integral((exp(a*x) - 1)/x, (x, 0, 1))` with a real `a` was
  `Ei(a) - log(a) - EulerGamma`, which has the imaginary part `-pi` for
  `a < 0` (`-1.319 - 3.14159*I` at `a = -2` for `-1.31926335616954`);
  SymPy 1.14 gives the same. `Ei` is real on both half-lines,
  `EulerGamma + log(Abs(z)) + ...` at 0, where the rules ported from
  SymPy wrote `log(z)` whatever the sign. Three places:
  - the leading term and the series of `Ei(c*x**e)` at `x = 0` with a
    real coefficient `c` whose sign is not known take `log(Abs(c))`
    (`functions/_leading_terms.py`, `functions/_series_rules.py`):
    `limit(Ei(a*x) - log(x), x, 0, '+')` is `log(Abs(a)) + EulerGamma`
    (it was `log(a) + EulerGamma`). On the negative side of `x` the
    `I*pi` of each `log(x)` is taken out, also for a known sign:
    `limit(Ei(-x) - log(-x), x, 0, '-')` is `EulerGamma` (it was, and is
    in SymPy, `EulerGamma + 2*I*pi`);
  - `hyperexpand(hyper((1, 1), (2, 2), a))` for a real or a negative
    symbol `a` is `(Ei(a) - log(Abs(a)) - EulerGamma)/a` (it was `(Ei(a)
    - log(a) - EulerGamma)/a`, off by `I*pi/a` for `a < 0`, as in SymPy;
    a complex symbol keeps the formula of the table). Through the
    Mellin method this gave `Integral((exp(a*x) - 1)/x, (x, -1, 1))` the
    imaginary part `-pi` under `a < 0`;
  - the isolated values (`sympy_extras._special_values`): the zeros of
    the arguments of `Ei`, `Ci`, `Chi` and `expint`, and `li` at 1, are
    candidates as those of a logarithm: `Integral((exp(a*t) - exp(2*a*t))
    /t, (t, 0, 1))`, `Ei(a) - Ei(2*a) + log(2)`, has its case `0` at `a
    = 0`, where the formula is `nan`.
  The integral is now `Piecewise((0, Eq(a, 0)), (Ei(a) - log(Abs(a)) -
  EulerGamma, True))`; the ranges `(0, 2)`, `(-1, 0)`, and
  `(1 - exp(-a*x**2))/x` follow. The values with `Ci`, `Chi`, `Si`,
  `Shi` (`(cos(a*x) - 1)/x`, `(cosh(a*x) - 1)/x`, `sin(a*x)/x`,
  `sinh(a*x)/x`) were right on both sides: `Ci(a) - log(a)` and `Chi(a)
  - log(a)` are even, the `I*pi` of the two terms cancelling.
- `sympy_extras.integrals`: the **open cases of the definite integrals
  with real parameters** (sympy-extras#53).
  - *An end of the range with parameters.* `definite_integral(1/(t**2 -
    a), (t, 0, b))` with real `a` and `b` came back unevaluated: the
    regions of the space of the parameters needed rational or infinite
    ends. `parameterspace.parameter_space` takes ends which are
    polynomials in the parameters: the values of the singular
    polynomials at such an end are walls (also those of a polynomial
    without parameters), and so is the difference of the two ends, where
    the range turns round. In a region where the ends are the other way
    round the value is minus the integral from the upper end, and the
    quadrature it is compared with is that of this orientation. The
    integral is now `atan(b/sqrt(-a))/sqrt(-a)` under `((a < 0) & Ne(b,
    0)) | (Ne(b, 0) & (a - b**2 > 0))` and `0` at `b = 0`; where the pole
    `sqrt(a)` lies in the closed range (`b**2 >= a > 0`, and `a = 0`) the
    integral diverges and has no case: no principal value is given
    unless `principal_value=True` asks for it, as before. These regions
    are tried only when the methods on the range as it is given have no
    value (`conditional_integral`), so that no value which was found
    before changes.
  - *Square roots of cubics with a complex pair of roots.*
    `elliptic.elliptic_integral` had Byrd–Friedman 240 and 241 for a
    cubic with a rational factorisation only, and no value when the
    side of the middle of the cosine map on which an end lies was not
    settled: `1/sqrt(t**3 - 1)` over `(c, oo)` with `c > 1` and
    `1/sqrt(t**3 - r**3)` over `(2, 3)` with `r < 2` are now written in
    the one form which holds on both sides, `g*(F(acos(t0) | m) -
    F(acos(t1) | m))` with the amplitude in `(0, pi)`. A range on which
    the radicand is negative or changes its sign is cut at the real
    roots, the principal root of a negative radicand being `I` times the
    root of its opposite (`1/sqrt(t**3 - 8)` over `(0, 3)`, `1/sqrt(t*(t
    - 1)*(t - 2))` over `(1/2, 3)`, which came back unevaluated;
    `elliptic_integral` returned `None` on such a range, and now returns
    a complex value). A
    binomial cubic `c*t**3 + alpha*a + beta`, which has no factor over
    the rational functions of the parameter, is reduced in each cell of
    the line of `a` at its real cube root, the positive `r` with `r**3
    = +-(alpha*a + beta)/c` (`definite._ParameterCases
    ._cube_root_candidates`): `1/sqrt(t**3 - a)` over `(2, 3)` came back
    unevaluated for `a < 27`, `1/sqrt(t**3 + a)` over `(0, oo)` for `a <
    0`; both have their cells now, and `1/sqrt(t**3 - a)` over `(1, oo)`
    no longer depends on the time left (under a short limit it was
    `2*hyper((1/6, 1/2), (7/6,), a*exp_polar(2*I*pi))` under `Abs(arg(a)
    + pi) < pi`, which no real `a` satisfies). These candidates are
    tried in the cells which the other methods left without a value,
    with an eighth of the time limit each whatever the methods took, and
    the cuts are given their sixteenth. A general cubic in a parameter
    without a rational factor (`t**3 + t + a`) is still not reduced.
  - *`1/sqrt(a - cos(t))` for `a <= 1`.* A function of `cos(x)` alone
    under a square root over a range within `[0, pi]` with rational
    cosines at its ends is the algebraic integral in `u = cos(x)`
    (`elliptic.cosine_substitution`), whose cases on the line of the
    parameter are those of the position of the zeros of the radicand
    against the range. `definite_integral(1/sqrt(a - cos(t)), (t, 0,
    pi))` had the case `a > 1` alone; it is now `-2*I*elliptic_k(2/(1 -
    a))/sqrt(1 - a)` for `a < -1` (the radicand is negative), `sqrt(2)
    *elliptic_k((1 + a)/2) - sqrt(2)*I*elliptic_k((1 - a)/2)` for `-1 <
    a < 1` (it changes its sign at `acos(a)`: the real part is the
    integral over the part of the range where it is positive),
    `2*elliptic_k(2/(a + 1))/sqrt(a + 1)` for `a > 1`, `oo` at `a = 1`
    and `-oo*I` at `a = -1`. Without parameters `elliptic_integral`
    takes the same route (`1/sqrt(1/2 - cos(t))` over `(0, pi)`).
  - *A cut of the line at which the integral of a root diverges* gets
    the infinity it diverges to when the integrand keeps one sign or
    one imaginary direction there (`oo` for `1/sqrt(t**3 + a)` over `(0,
    oo)` at `a = 0`); a divergence of both signs has no case, and a
    rational integrand keeps its unevaluated integral at such a cut
    (`1/(t**2 - a)` over `(0, 1)` at `a = 1`), as before.
  - *The value at a cut where no neighbour has one.*
    `log(t**2 - a*t + 1)/(t + 1)**2` over `(0, oo)` had at `a = 2` the
    case `2*Subs(Derivative(hyper((1, 2), (_beta + 1,), -1), _beta),
    _beta, 1) - 1 + log(2)`, a value of the methods at the cut which has
    no number and was not checked against the quadrature (it is 0). A
    cut is now given the antiderivative of `log(P)*R` by parts at the
    cut between the singular points inside the range, then the limits
    of the values of the neighbouring cells, each compared with the
    quadrature at the cut: the case is `0`. A value of a neighbour which
    does not say that it is finite at the cut (an elliptic integral) is
    a candidate there when its number is.
  - Regression tests of their own for three integrals fixed earlier
    without one: `log(t**2 + a)/(t + 1)**3` and `log(t**2 + a)/(t**2 +
    b)` over `(0, oo)`, and the cases of `1/sqrt(t**3 - a)` over `(1,
    oo)`.
- `sympy_extras.integrals`: the **cases of several real parameters**
  (sympy-extras#53). `definite_integral(1/(a*t + b), (t, 0, 1))` with
  real `a` and `b` was `log((a + b)/b)/a` for every `a` and `b` (`I*pi`
  at `a = 1`, `b = -1/2`, where the pole `1/2` is in the range and the
  integral diverges), `1/(a*t + b)**2` over `(0, oo)` was `1/(a*b)`
  everywhere (−1 at `a = 1`, `b = -1`, divergent), `1/sqrt(a*t + b)`
  and `sqrt(a*t + b)` over `(0, 1)` had the conjugates of their values
  for `a < 0 < b < -a`, and `1/(t**2 + a*t + b)` over `(0, oo)` and
  `1/(t**2 - a*t + b)` over `(0, 1)` came back unevaluated.
  With two or three real parameters in an integrand built from
  polynomials by rational powers and logarithms, over a range with
  rational or infinite ends, the space of the parameters is now cut by
  the polynomials which cut the line of one parameter (the values at the
  ends, the discriminants, the leading coefficients, the resultants: the
  new module `sympy_extras.integrals.parameterspace`), by a cylindrical
  algebraic decomposition (`polys.cad`) which is sign-invariant for
  their irreducible factors. The cells of full dimension with the same
  signs form a region, written by these signs (`(b > 0) & (a + b > 0)`);
  the integral is classified at the rational sample of every cell of a
  region, and when the samples of a region disagree (the two roots of
  `t**2 + a*t + b` with `b > 0` and `a**2 > 4*b` are both positive or
  both negative) the derivatives of the singular polynomials at the
  finite ends are added to the walls (Thom's lemma). Each convergent
  region is integrated in the forms of its sample and checked against
  the quadrature at the sample of every one of its cells and at other
  points of the region, and a value which holds in other regions as
  well is their one value; the condition of a union of regions is
  simplified against the sign vectors of all the cells, those of the
  walls included (`Ne(F, 0)` for two regions on both sides of a wall, a
  relation left out when the others imply it, the cells which the
  assumptions refute not counted), the walls on which a parameter is a
  polynomial in the others are integrals with one parameter less
  (`Eq(a, 0)`, `Eq(b, a**2/4)`), and a value which is defined and agrees
  with the quadrature on a wall between two of its regions is not split
  there (`2*(-sqrt(b) + sqrt(a + b))/a` under `Ne(a, 0)` alone for
  `1/sqrt(a*t + b)`):
  `Piecewise((1/b, Eq(a, 0)), ((-log(b/a) + log((a + b)/a))/a, ((b > 0)
  & Ne(a, 0) & (a + b > 0)) | ((b < 0) & Ne(a, 0) & (a + b < 0))),
  (Integral(...), True))`. **Behaviour change**: for such an integrand a
  value of the methods on the whole space is a candidate in each region
  and is returned only where the quadrature confirms it; when no region
  confirms a value the integral comes back unevaluated.
- `sympy_extras.integrals`: **`log(P(t))*R(t)` by parts**
  (sympy-extras#53). `log(a*t**2 + 1)/(t + 1)**2`, `log(t**2 - a*t +
  1)/(t + 1)**2`, `log(t**2 + a)/(t + 1)**3` and `log(t**2 + a*t +
  a)/(t + 1)**2` over `(0, oo)` came back unevaluated in some or all of
  the cells of the parameter: the general rational integrator took five
  seconds on `2*t/((t**2 + a)*(t + 1))`, more than the step is given,
  and wrote forms whose limits were not found. The new module
  `sympy_extras.integrals.logarithmic` integrates a logarithm of a
  polynomial times a rational function with a rational antiderivative
  by parts onto a rational integrand, the parameters kept
  (`logarithm_times_rational`, `rational_antiderivative`: linear and
  quadratic factors and binomials, in 0.1 s), in the forms of a cell of
  the parameters when a sample of it is given (an arctangent or two
  logarithms by the sign of the discriminant there), and takes the
  limits of such sums structurally (`limit_at_infinity`: the
  coefficients of `log(x)` cancel and the constants are left;
  `limit_at_point`: logarithms which cancel at a zero of their
  polynomials inside the range). The cells of one parameter and the
  regions of several try these first:
  `definite_integral(log(a*t**2 + 1)/(t + 1)**2, (t, 0, oo))` is
  `(pi*sqrt(a) + a*log(a))/(a + 1)` for `a > 0`.
- `sympy_extras.integrals`: **elliptic kernels** (sympy-extras#53).
  `t*elliptic_k(t)`, `elliptic_e(t)/sqrt(1 - t)` over `(0, 1)` and
  `elliptic_k(a*t)` came back unevaluated: the new module
  `sympy_extras.integrals.elliptickernels` integrates `p(x)*K(c*x) +
  q(x)*E(c*x)` with polynomials `p` and `q` by the antiderivative
  `A*K + B*E` found by undetermined coefficients (Byrd–Friedman 610,
  611; `10/9` for the first), and `x**(alpha - 1)*(1 - x)**(beta - 1)`
  times `K(x)` or `E(x)` over `(0, 1)` by the series of the kernel
  against the beta density, kept when the series at one has a closed
  form which agrees with the quadrature (`pi**2/4` for the second).
  `1/sqrt((1 - t**2)*(1 - a*t**2))` over `(0, 1)` with a real `a` came
  back unevaluated, the roots having no order on the whole line: the
  cells of the parameter now try Legendre's reduction under their own
  relations (`elliptic_k(a)` for `0 < a < 1`, `elliptic_k(a/(a -
  1))/sqrt(1 - a)` for `a <= 0`). `1/sqrt(t**3 - a)` and `1/sqrt(t**4 -
  a)` over `(1, oo)` came back as `2*hyper((1/6, 1/2), (7/6,),
  a*exp_polar(2*I*pi))` under `Abs(arg(a) + pi) < pi` when the cells of
  the parameter had no time left: that value of the continuation
  methods agrees with the quadrature for `0 < a < 1` only, and takes
  four seconds to check in a cell. The candidates written on the Riemann
  surface of the logarithm are now tried on the principal sheet first
  in each cell (`2*hyper((1/6, 1/2), (7/6,), a)`, which holds in every
  cell and is checked in a tenth of a second; `sqrt(pi)*gamma(1/6)
  /(3*gamma(2/3))` at `a = 1`). A function of
  `cos(x)` alone under a square root over `(0, phi)` with `phi <= pi`
  is reduced at the half angle, under the condition which makes the
  radicand positive when the assumptions do not settle it:
  `1/sqrt(a - cos(t))` over `(0, pi)` is `2*elliptic_k(-2/(a -
  1))/sqrt(a - 1)` for `a > 1`.
- `sympy_extras.integrals`: the **cases of a real parameter are
  complete** (sympy-extras#53). `definite_integral(1/(t**2 - a), (t, 0,
  1))` with a real `a` gave the value for `a < 0` and left the integral
  unevaluated for `a > 1`, where it converges
  (`-atanh(1/sqrt(a))/sqrt(a)`); so did `1/(t**2 - a)` over `(0, 2)` and
  `(1, oo)`, `t/(t**2 - a)`, `1/(t**2 - a)**2`, `1/sqrt(t**2 - a)`,
  `log(t**2 - a)`, `1/(a*t - 1)`, `1/(t**2 + a)` for `a < -1`,
  `1/(t**3 - a)` and `1/(t**4 - a)`. With one real parameter in an
  integrand built from polynomials by rational powers and logarithms,
  over a range with rational or infinite ends, the line of the parameter
  is now cut where a singularity of the integrand enters or leaves the
  range, where two of them meet or one goes to infinity, and at the
  bounds of the assumptions (the new module
  `sympy_extras.integrals.parameterline`: the real roots in the
  parameter of the values at the ends, the discriminants, the leading
  coefficients and the resultants of the polynomials whose zeros are the
  singularities). Between two cuts the singularities keep their position
  against the range, so that one sample of a cell decides in all of it
  whether the integral diverges (a singular point of the closed range at
  which the integrand grows like a pole, an infinite end at which it
  decays no faster than `1/x`). Each cell in which it converges is
  integrated under its own condition: by the antiderivative in a
  positive symbol on a half-line (`a = -s` for `a < 0`, which gives the
  real form `atan(1/sqrt(-a))/sqrt(-a)`), cut at the integrable
  singularities inside the range, then by the values of the other cells,
  by the antiderivative in the parameter under the relations of the
  cell, and by the methods on the whole line; every value is compared with the quadrature
  at five samples of its cell (three must confirm it, none refute it). A
  cut gets the value of a neighbouring cell when it is defined and right
  there (the interval is then closed), or the integral at the cut as a
  case of its own (`Eq(a, 0)`), and no case where the integral diverges:
  `Piecewise((atan(1/sqrt(-a))/sqrt(-a), a < 0), ((log(a - sqrt(a)) -
  log(a + sqrt(a)))/(2*sqrt(a)), a > 1), (Integral(...), True))`. The
  methods on the whole line run only when a cell is left without a
  value, and the cases take at most half of the time limit before
  them. For the checks, the nodes of the quadrature are kept at the
  working precision (`definite._mpf` rounded them to the precision of
  the session: `sqrt(2)/2` was 5e-17 off the singularity the range is
  cut at, and the quadrature of `1/sqrt(x**2 - 1/2)` was not trusted),
  the points inside a half-line are nodes too, and with integrable
  singularities at the nodes the two subdivisions of the tanh-sinh rule
  decide alone.
- `sympy_extras.integrals.definite`: the **pole guard is exact and
  written on the parameter** (sympy-extras#53). The condition which
  keeps an unplaced pole out of the range was `(re(a/2 - sqrt(a**2 -
  4)/2) > 1) | (re(a/2 - sqrt(a**2 - 4)/2) < 0) | Ne(im(a/2 - sqrt(a**2
  - 4)/2), 0)` for each root of `x**2 - a*x + 1`, excluded on the
  evidence of one sample. With one real parameter and polynomial
  singularities it is now the union of the cells of the line of the
  parameter in which the integral does not diverge, each decided at its
  sample: `a < 2`. The raw form is kept for several parameters, or
  singularities which are not zeros of polynomials.
- `sympy_extras.integrals.definite`: **plain values of the continuation
  methods are checked** (sympy-extras#53). `_refuted` checked the values
  with a condition or cases only; a value of the Marichev–Adamchik
  method, of Slater's theorem or of a Mellin transform taken at a point
  which holds without a condition is now compared with the quadrature at
  samples of the parameters under the assumptions as well (an eighth of
  the time limit; a value which cannot be checked is kept). A refuted
  value is replaced by the cells of the line of the parameter when there
  is one, and is not returned otherwise.
- `sympy_extras.integrals.definite.verify_numerically` answers `True`,
  no longer `None`, for a `Piecewise` value whose branches which give a
  value each agree with the quadrature at a sample of their own region,
  when the samples under the assumptions alone fall in the unevaluated
  branch (sympy-extras#53).
- `sympy_extras.integrals.definite`: **avoidable costs of the
  singularities** (sympy-extras#53). The zeros of a polynomial with
  parameters in its coefficients were asked from the solver under the
  bounds of the range first, which only answers a `ConditionSet` on
  them, after seconds spent on their position (9 s for `x**2 - a*x + 1`
  on `(0, 1)`: 5 s under the bounds, 3 s without them): they are now
  taken on the whole line at once, by the formulas for a linear or
  quadratic polynomial with a numeric leading coefficient
  (`_parametric_polynomial_zeros`). The numerical checks of the last
  method (the Meijer G-function theorems and the antiderivative at the
  endpoints) run under the budget of their route: the number of a
  G-function at a sample of the parameter took 150 s for `log(a*t**2 +
  1)/(t + 1)**2` over `(0, oo)`, five times the time limit.
  `1/(t**3 - a)`, `1/(t**4 - a)` and `log(t**2 - a)` over `(0, 2)`,
  which came back evaluated or not depending on the load of the machine
  (the methods on the whole line took 9 to 28 s of a limit of 30 s), are
  settled by the cases of the parameter in 3 to 6 s.

- `sympy_extras.integrals`: a **wrong branch of the Marichev–Slater
  continuation** (sympy-extras#53). `definite_integral(1/(t**2 - a),
  (t, 0, 1))` with a real `a` gave `-(acot(1/sqrt(-a)) + pi/2)/sqrt(-a)`
  for `-1 < a < 0`: −4.0689 at `a = -1/4`, where the integral of a
  positive function is `atan(1/sqrt(-a))/sqrt(-a)` = 2.2143. The same
  over `(0, 2)` (negative for `-4 < a < 0`) and `(1, oo)` (negative for
  `a < -1`), and `t/(t**2 - a)` over `(0, 1)` and `(0, 2)` came out with
  an imaginary part `I*pi`. The cause is in `slater`: the logarithmic
  case of Slater's theorem leaves the G-function to `hyperexpand`, which
  lifts every factor of the argument to the Riemann surface of the
  logarithm by itself, so that `-a` is `exp_polar(I*pi)*a`, of argument
  `2*pi` for a negative `a`, and the function was expanded on the wrong
  sheet (SymPy's `hyperexpand(meijerg([1], [1, 3/2], [1/2, 1, 1], [],
  -a))` gives the same). An argument whose lift is not its principal
  argument for every value of the parameters (more than one factor which
  is not positive, or a power of one) is now a symbol while the function
  is expanded and put back afterwards, the polar numbers left in sums
  projected (`slater._expand_function`); the expansions on the two sides
  of `|z| = 1` are compared on the principal sheet on both sides
  (`slater._same_on_both_sides`) and are one formula when they agree:
  the values above are now `sqrt(-1/a)*atan(sqrt(-1/a))` and
  `(log(1 - a) - log(-a))/2` under `a < 0`.
- `sympy_extras.integrals`: **the check which let it through**
  (sympy-extras#53). `conditions.sample_values` found no values under a
  condition the solver cannot decide (`Abs(arg(-1/a)) < pi`, the
  condition of every value of the Marichev method with a real
  parameter): candidates drawn from the cells which the numbers written
  in the statements (their opposites and inverses) cut the line into are
  now tried, complex ones too for the symbols not known to be real, and
  one at which every statement evaluates to true is returned
  (`conditions.satisfiable_region` tells a region proved empty from one
  the solver cannot decide). `definite.verify_numerically` answers
  `False`, no longer `None`, for a `Piecewise` value with a branch which
  gives a value in a region no sample is found in, unless the region is
  proved empty: such a branch is not verified, and a wrong answer is
  worse than an unevaluated integral. The values of the methods of the
  package which hold under a condition or have cases in the parameters
  are now checked against the quadrature under their condition, each
  case in its own region, before they are returned
  (`definite._refuted`, a quarter of the time limit); they were not
  checked at all, the methods being proofs.
- `sympy_extras.integrals.parametric`: the constant of differentiation
  under the integral sign **under the condition of the derivative**
  (sympy-extras#53). `log(t**2 - a)` over `(0, 1)` for a real `a`: the
  derivative holds under `a < 0`, the constant was fixed by the limit
  `a -> 0` from the right, across the cut of the primitive, and the
  value, off by `log(-a)`, was checked at samples `a > 0` only, where it
  does not hold (it was dropped later for another reason, so that the
  integral came back unevaluated). The limit at the anchor is now taken
  from the side on which the condition puts the parameter, and the check
  samples under the condition (`ParametricIntegrator.verify` takes it):
  the integral is `-2*a*sqrt(-1/a)*atan(sqrt(-1/a)) - log(-a)/2 +
  log(a*(a - 1))/2 + log(1 - a)/2 - 2` for `a < 0`.
- `sympy_extras.integrals.definite`: **no finite value where a pole
  which could not be placed lies in the range** (sympy-extras#53).
  `definite_integral(1/(x**2 - a*x + 1), (x, 0, 1))` (and over `(0, oo)`)
  with a real `a` was `(-log(a + sqrt(a**2 - 4)) + log(2) + I*pi)
  /sqrt(a**2 - 4)` for every `a`: −0.43 + 1.40 i at `a = 3`, where the
  pole `(3 - sqrt(5))/2` is in the range and the integral diverges. The
  poles `a/2 ± sqrt(a**2 - 4)/2`, real for some `a` only, are neither
  placed against the range nor cases of the parameter, and the value of
  the methods was checked at samples which did not put one inside. For
  each such point a sample of the parameters is now looked for at which
  it is real and in the range, and when the integrand grows like a pole
  there, the value holds only where the point is outside
  (`definite._pole_guard`: the condition `(re(p) < a) | (re(p) > b) |
  Ne(im(p), 0)` for each point `p`), the unevaluated integral being the
  other branch.
- `sympy_extras.integrals.residues.period_integral`: wrong conditions
  with two parameters (sympy-extras#53). Under `c > 1`, `1/(c +
  d*cos(x))` over a period was `2*pi/sqrt(c**2 - d**2)` for every real
  `d`, and under `c > 0`, `-1 < d < 1`, `cos(x)/(c + d*cos(x))` had its
  value for every such `c` and `d`: the poles were placed at one sample
  and the value checked at two more, all with `Abs(d) < c`; for `Abs(d)
  >= c` a pole is on the circle and the integral diverges. Under
  assumptions which are not linear (`c**2 > d**2 + e**2`, `c**2 > d**2`)
  a place which only a sample gives is no longer accepted: these come
  back unevaluated.
- `sympy_extras.integrals.residues`: the crossings of a denominator with
  complex coefficients in `tan(x/2)` (sympy-extras#53). They were read
  off a discriminant, which says nothing about the real zeros of such a
  polynomial: `1/(c + 2*cos(x) + I*(sin(x) - 1/2))` has a pole on the
  circle at `c = sqrt(3)`, and none was found. They are the zeros of the
  resultant of the real and the imaginary part, and the values where a
  complex radicand of a pole is real are cuts too. The sampler of the
  locator handles irrational bounds (`c > sqrt(3)`).

- `str` of a `polys.rings.PolyElement` whose coefficients print as sums
  (sympy/sympy#30844): the coefficients were not bracketed and the sign
  of their leading coefficient was pulled out of them, so that the string
  was **another polynomial** (`v - t - 1` for `v + (1 - t)` over `ZZ[t]`,
  `t + 1*v` for `(t + 1)*v`, `-t*v - t + 1` for `-t*v - (t + 1)`), and
  `+ -` was printed over the domains without an order (`1 - sqrt(2)*s +
  -sqrt(2)`, `y + 1*x + -y - 1` over `EX`). A coefficient which prints as
  a sum is bracketed, a sign is pulled out when the coefficient or its
  opposite prints without a leading sign. The elements of `ZZ_I` and
  `QQ_I` print as `(1 + 2*I)*x - I`, no longer as
  `GaussianInteger(1, 2)*x + GaussianInteger(0, -1)`. The strings over
  `ZZ`, `QQ` and the finite fields are unchanged.

- `srepr` of an `AlgebraicNumber` with an alias (sympy/sympy#30844): the
  alias was dropped although it takes part in the equality, so that the
  evaluation of the printed tree was another number. It is printed as
  `alias=Symbol('a')`.

- `pretty` of a `fractions.Fraction` and of containers of them
  (sympy/sympy#30844): `pretty(Fraction(1, 2))` raised `TypeError:
  'Fraction' object is not iterable`, while `latex` printed it. It is
  the rational number, `1/2`; `Printable` includes `Fraction`.


- A seventh pass over the defects reported against SymPy (sympy/sympy#31275,
  #31017), on what the sixth pass left open:
  - `concrete.convergence.is_convergent(1/(k*log(k + 1)*log(log(k + 2))),
    k)` was `None` after 33 s (the time limit of the heuristic integrator
    on an integral which is not elementary), and `-3/(k*log(2*k + 1))`
    took 6.9 s in the limits of Raabe's and Bertrand's tests. The limit
    comparison with Bertrand's series is now one with **the scale of the
    iterated logarithms**, `P_j = k*log(k)*...*log_j(k)` for `j` up to 3
    (`sum 1/P_j` diverges, `sum 1/(P_j*log_j(k))` converges, by Cauchy's
    condensation test): divergence when `term*P_j` has a limit which is
    not zero, absolute convergence when `term*P_j*log_j(k)` has a finite
    one, the next level otherwise. A function of exponentials and
    logarithms whose ratio test gives 1 is compared with the scale before
    Raabe's test. Both are `False` in under a second.
  - `series.limitseq.limit_seq` (#31275 V214; all `None` before):
    **Riemann sums of improper integrals**, `Sum(log(k/n)/n, (k, 1, n))`
    is -1, `Sum(1/sqrt(k*(n - k)), (k, 1, n - 1))` is `pi`: under the
    sufficient condition that the integrand is continuous on the interval
    without the singular end(s), monotone next to such an end, and that
    the points `k/n` keep a constant positive distance `c/n` from it (the
    terms are then squeezed between integrals, and the first one tends to
    0). **Sums of nearly equal terms**: a real summand which is monotone
    in `k` (its derivative is of one sign by the assumptions) with
    `f(upper)/f(lower)` tending to 1 has a sum which is `(upper - lower +
    1)*f(lower)` times a sequence tending to 1, `Sum(1/sqrt(n**2 + k), (k,
    1, n))` is 1. **A symbolic exponent**: the denominator of the theorem
    of Stolz and Cesàro may have real symbols in its constants (a
    function of a Hardy field at every value of them),
    `Sum(k**a, (k, 1, n))/n**(a + 1)` is `1/(a + 1)` for a positive `a`
    (and `1/b` for `a = b - 1`, `b` positive); with a real `a` of unknown
    sign it stays `None`. **Cesàro means of trigonometric terms**: sums
    of polynomials in sines and cosines of `alpha*k + beta` (`alpha` a
    real number with `sin(alpha/2) != 0`) are written in closed form
    (product to sum, Lagrange's identities) before the limit:
    `Sum(cos(k), (k, 1, n))/n` is 0, `Sum(sin(k)**2, (k, 1, n))/n` is
    1/2, `Sum(sin(k)**2, (k, 1, n))/sqrt(n)` is `oo`. **Behaviour
    change**: limits where there was `None`; a bounded trigonometric sum
    alone has the bounds of its closed form, which enclose its
    accumulation points without being the tightest
    (`Sum(sin(pi*k/3), (k, 1, n))` is `AccumBounds(-2, 2)`, the partial
    sums lie in `[0, sqrt(3)]`).
  - `matrices.svd.svd` of a matrix with symbols whose **rank is lower at
    isolated values** raised `NotImplementedError` (`[[a, 0], [0, 2]]` at
    `a = 0`, `[[a, b], [2*a, 2*b]]` at `a = b = 0`, plain symbols). The
    decomposition has the shape of the generic rank, the formulas of the
    singular values hold at those values (`sqrt(a**2)`, 0 there), and the
    columns of `U` and `V` which `M*v/sigma` does not give are cases of
    `Piecewise` entries, the isolated values first: for the generic rank
    1 the next row which is not zero, then unit vectors for the zero
    matrix; for a 2 by 2 matrix (or two rows, two columns after the
    transposition, both square) the vector orthogonal to the other
    column. `U[0, 0]` of the first is `Piecewise((1, Eq(a, 0)),
    (a/sqrt(a**2), True))`; `U` of the second is constant and `V` has the
    case `a = b = 0`. The singular values of a diagonal Gram matrix are
    in decreasing order when `assumptions.ask.ask` decides the order.
    Still `NotImplementedError`: singular vectors which change where the
    off-diagonal entry of the Gram matrix vanishes (`[[r, 1], [0, 1]]`),
    a singular value which may vanish with two columns and three or more
    rows, generic ranks above 2. **Behaviour change**: results with
    cases where there were `NotImplementedError`s; they are not compact
    at the isolated values.
  - Series whose shape **depends on a symbol** (#31017):
    `exp(w**b).series(w, 0, 3)` with an unconstrained `b` raised
    `NotImplementedError('Not sure of sign of b')`. It is `1 + w**b +
    ...` for a positive `b`, with a number of terms which grows as `b`
    decreases, and has an essential singularity for a negative one: no
    expansion holds for all `b`, and `series` returns the expression
    itself, without an order term (which is exact, as for `exp(1/w)`).
    The limit raises `core.coreerrors.UnknownSignError`, a
    `NotImplementedError` (Gruntz's algorithm and `limit` refuse by it as
    before), which `series` alone turns into this. With a positive `b`,
    `exp(w**b)` raised `TypeError('the order 3/b is not a number')`, and
    **a wrong series**: `(1/(1 - w**b)).series(w, 0, 3)` was `1 +
    O(w**3)` (the binomial series stopped where the sign of `b - 3` was
    not known; at `b = 1` the series is `1 + w + w**2 + O(w**3)`); both
    come back as they are. `(exp(w)/w**a).series(w, 0, 3)` with a
    positive `a` raised `NotImplementedError` (the number of terms below
    `O(w**3)` is `3 + a`): it is `w**(-a) + w**(1 - a) + w**(2 - a)/2 +
    O(w**(3 - a), w)`, the expansion to the order it reaches, a true
    statement of a lower order than the one asked for (with an
    unconstrained `a` it has both order terms since the sixth pass).
    **Behaviour change**: expressions and series where there were
    exceptions; `1/(1 - w**b)` is no longer expanded for a positive
    symbol `b`.
  - Limits of `hyper` (#31017 C5) which stayed `Limit` nodes. **The
    expansion when `z*prod(A)/prod(B)` tends to `w != 0`** (`A`, `B` the
    parameters tending to infinity, the others constant): the term `k`
    is the term of the limiting series times a factor whose expansion
    has coefficients which are polynomials in `k` (the sums of powers of
    Faulhaber, from `log((P)_k/P**k)`), and `sum(k**j*T_k)` is `(w*d/dw)**j`
    of the limiting function: `hyper((x,), (x + 1,), 1) = E*(1 - 1/x +
    2/x**2 - ...)`, so that `x*(hyper((x,), (x + 1,), 1) - E)` tends to
    `-E`, `hyper((x,), (x + 1,), 1) - hyper((x,), (x + 2,), 1)` to 0 (times
    `x`: `E`), `x*(hyper((x,), (2*x,), 1) - exp(1/2))` to `exp(1/2)/16`.
    **More dominated series**: an upper parameter with a lower one which
    differs from it by a real number of either sign (`(A)_k/(B)_k` is
    bounded by a power of `k`), `hyper((x,), (x - 1,), 1)` tends to `E`;
    a finite upper parameter with a lower one tending to infinity,
    `hyper((1, 1), (x,), 1/2)` tends to 1. At `+oo` the limit is taken
    again with a positive variable when Gruntz's algorithm has no `mrv`
    set for the function: `sqrt(x)*(hyper((1,), (sqrt(x),), 1) - 1)` tends
    to 1. **The derivative in an upper parameter at a nonpositive
    integer** `-m`, where the function is a polynomial:
    `limit((hyper((x - 2,), (3,), 1/2) - hyper((-2,), (3,), 1/2))/x, x, 0)`
    was `Subs(Derivative(hyper((xi - 2,), (3,), 1/2), xi), xi, 0)`. The
    derivative of `(a)_k` is a finite sum of differences of harmonic
    numbers for `k <= m` and `(-1)**m*m!*(k - m - 1)!` beyond, a
    hypergeometric series at fixed parameters (not a finite sum: `hyper((1,
    1), (4, 6), 1/2)/1440` here), written in closed form when it has
    one: `-9*exp(1/2)/8 - 11*EulerGamma/16 + 11*Ei(1/2)/16 + 11*log(2)/16
    + 307/192` (0.136126...). A closed form on another sheet of the
    logarithm (`expint(1, -2*exp_polar(I*pi))`, whose numerical value
    drops the sheet) is not taken: the series stays. **Behaviour
    change**: values where there were `Limit` and `Subs` nodes.
  - **Stirling's series** (#31275 V306), `sympy_extras.series.stirling`
    (`stirling_series`, `stirling_expansion`, `stirling_limit`): the
    asymptotic expansion at `+oo` of a product of powers of gamma
    functions of `a*x + b` (`a > 0`; binomial coefficients, factorials,
    rising and falling factorials and beta functions through them),
    exponentials and powers of `x`. The logarithms are added before the
    exponential is taken, so that the factors `x**(alpha*x)` and
    `exp(beta*x)` of the single functions, which have no power series,
    cancel where they do. `series` at `oo`, `aseries` and `limit` at `oo`
    use it for products: `(binomial(2*n, n)/4**n).series(n, oo, 1)` and
    `.aseries(n, 2)` raised `NotImplementedError('MRV set computation
    for functions in several variables not implemented.')` and are
    `1/(sqrt(pi)*sqrt(n)) + O(1/n, (n, oo))` and `-1/(8*sqrt(pi)*n**(3/2))
    + 1/(sqrt(pi)*sqrt(n)) + O(n**(-2), (n, oo))`; **a wrong series**,
    `(gamma(2*n + 1)/(4**n*gamma(n + 1)**2)).series(n, oo, 1)` was
    `O(exp(-2*n*log(2)), (n, oo))` (SymPy 1.14 answers the same) and is
    the former; `gamma(x).series(x, oo, 3)` raised `PoleError` and is
    `sqrt(2)*sqrt(pi)*x**(x - 1/2)*(1 + 1/(12*x) + 1/(288*x**2) +
    O(x**(-3), (x, oo)))*exp(-x)`, the order term relative to the factors
    in front, as in the expansions of `Ei` and `erfc`;
    `limit(sqrt(n)*binomial(2*n, n)/4**n, n, oo)` took 12 s (Gruntz's
    algorithm on `exp(loggamma)`) and comes from the first term at once.
    A sum with gamma functions is not such a product and is treated as
    before (`(gamma(x + 1)/gamma(x) + 1).series(x, oo, 2)` raises
    `PoleError`). **Behaviour change**: series where there were
    exceptions; limits of products of gamma functions at `oo` come from
    this rule first.
  - `expint(1, x).series(x, oo)` (#31275 V307) raised `PoleError('Asymptotic
    expansion of ChiNode around [oo] is not implemented.')`: the series
    of `expint` of an integer order was that of its rewriting with `Shi -
    Chi`, also where the argument goes to infinity and the class has its
    expansion: `(1 - 1/x + 2/x**2 + O(x**(-3), (x, oo)))*exp(-x)/x`. **A
    wrong series**: with an order which depends on the variable that
    expansion does not hold (`expint(x, x).series(x, oo, 3)` was `((x +
    1)/x + O(x**(-3), (x, oo)))*exp(-x)/x`, and the function is
    `exp(-x)/(2*x)*(1 + ...)`; SymPy 1.14 answers the same): it is
    refused (`NotImplementedError`).
- A sixth pass over the defects reported against SymPy (sympy/sympy#31275,
  #31017), on what the fifth pass left open:
  - `series.limitseq.limit_seq` with **sums over a range which moves
    with `n`** (#31275 V214; `None` before): the terms of a convergent
    series between two limits which tend to infinity tend to 0
    (`Sum(1/k**2, (k, n, 2*n))`), and a Riemann sum, `n*f(n*x, n) =
    c(n)*g(x)` with `g` continuous on a neighbourhood of the limits `[a,
    b]` of `lower/n` and `upper/n` (on `[a, b]` when every `k/n` lies in
    it), is `c(n)` times a sequence which tends to the integral of `g`:
    `Sum(1/k, (k, n, 2*n))` and `Sum(1/(n + k), (k, 1, n))` tend to
    `log(2)`, `Sum(n/(n**2 + k**2), (k, 1, n))` to `pi/4`, `Sum(1/sqrt(k),
    (k, n, 4*n))/sqrt(n)` to 2. An expression with **a sum whose
    convergence is not decided** (a sum of sums, a summand which is not
    of one sign) was `None` since the fifth pass: the quotient of the
    differences is taken again, when the denominator is known to be
    strictly monotone and unbounded (a function of exponentials and
    logarithms which tends to an infinity, times sums of positive terms;
    or a divergent sum of positive terms), as the theorem of Stolz and
    Cesàro asks: `Sum(Sum(1/j, (j, 1, k)), (k, 1, n))/(n*log(n))` tends
    to 1. Bounds of the quotient of the differences are no longer taken
    for the limit: `Sum(cos(k), (k, 1, n))/n` was `AccumBounds(-1, 1)`
    (the limit is 0) and `Sum(sin(k)**2, (k, 1, n))/sqrt(n)` was
    `oo*sign(AccumBounds(0, 2))`; both are `None`. `log(-n)` and
    `sqrt(3 - n)` were taken for real functions of exponentials and
    logarithms (monotone from some point on). **Behaviour change**:
    limits which were `None` are found; the two above are `None`.
  - `concrete.convergence.is_convergent(1/(k*log(k + 1)), k)` was `None`
    after 12 s: the monotonicity of the terms went through four
    cylindrical decompositions, and the integral test met an integral
    which is not elementary. A function of exponentials and logarithms
    which tends to 0 is monotone from some point on (a Hardy field), and
    the terms are compared with Bertrand's series: divergence when
    `term*k*log(k)` has a limit which is not zero, absolute convergence
    when `term*k*log(k)**2` has a finite one. It is `False` in under a
    second. (`1/(k*log(k + 1)*log(log(k + 2)))` is still `None`, after
    the time limit of the heuristic integrator.)
  - `matrices.svd.svd` of **a matrix with symbols** (taken to be real,
    as in `singular_values`) raised `NotImplementedError`. It is done for
    the generic rank 1 (`M = x*y^*`: a row which is not zero gives `y`,
    the singular value is the Frobenius norm) and for two rows or two
    columns (the eigenvectors `(q, lambda - p)` of the Gram matrix `[[p,
    q], [conjugate(q), r]]`), when the assumptions of the symbols keep
    the rank and the singular vectors from changing: an entry of the
    row, `q` (unless it is 0 identically) and the determinant must be
    known not to vanish, by the core or by `assumptions.ask.ask`
    (`p**2 - p + 1`). Otherwise `NotImplementedError` names the quantity
    which may vanish; the rank is the shape of the compact
    decomposition, so that there are no cases. **Singular values without
    a radical form** (the roots of an unsolvable quintic) raised
    `NotImplementedError` in `singular_values` and `svd`: they are
    written with the isolated roots (`ComplexRootOf`) which
    `eigenvalues` returns, the singular vectors as polynomials in them.
    Matrices of floats with `I` were right and are now tested.
    **Behaviour change**: results where there were
    `NotImplementedError`s.
  - Limits of `hyper` (#31017 C5): **a wrong limit**, `limit((hyper((x -
    2,), (3,), 1/2) - hyper((-2,), (3,), 1/2))/x, x, 0)` was `oo*sign(11/16
    - hyper((-2,), (3,), 1/2))` (the constant is the polynomial value
    11/16, the difference cancels and the limit is finite): a limit
    writes the hypergeometric functions with an upper parameter which is
    a nonpositive integer, and parameters free of the variable, as their
    polynomials first (`Hyper.terminating_value`). Parameters tending to
    infinity: an upper one with a lower one of its own which is larger
    (`(A)_k/(B)_k <= 1`) counts for no upper parameter in the dominating
    series, `hyper((x,), (x + 1,), 1)` tends to `E` and `hyper((x, 1), (x +
    1,), 1/2)` to 2; and where `z*prod(A)/prod(B)` tends to 0 the
    function has the expansion of its first terms (the term `k` is of the
    order `k`), so that differences which cancel are found: `x*(hyper((1,),
    (x,), 1) - 1)` tends to 1, `x*(x*(hyper((2,), (x,), 3) - 1) - 6)` to
    27. With a limit of the terms which is not 0 the expansion is not
    known and the limit stays (`x*(hyper((x,), (x + 1,), 1) - E)`).
    **Behaviour change**: values where there were `Limit` nodes.
  - `(w**b*exp(w)).series(w, 0, 3)` with **an unconstrained symbol `b`**
    raised `NotImplementedError('Not sure of sign of b')`, from the
    comparison of the order terms `O(w**3)` and `O(w**(b + 3))` of the
    product (SymPy answers `O(w**3)`, wrong for `b <= 2`). Neither is
    known to contain the other: a sum keeps both, with the terms neither
    is known to contain, and `series` returns them, `w**b + w**(b + 1) +
    w**(b + 2)/2 + O(w**3) + O(w**(b + 3), w)`. The remainder is
    `O(w**(b + 3))` whatever `b` is (`O(w**3)` alone would be wrong for a
    negative `b`), and for an exponent known to be positive the result
    is as before, with `O(w**3)`. `Order.contains` itself still raises
    (Gruntz's algorithm refuses `log(n**a + n**b)/log(n)` by it).
  - `gammasimp` and `combsimp`: a result which already had cases from
    the check of the binomials did not get the cases of the roots of the
    denominators of its last branch. `gammasimp(binomial(p, q)/(binomial(p
    - 1, q)*factorial(n - k + 2)*factorial(k - n - 2)))` (`p`, `q`
    nonnegative integers) was `Piecewise((..., Eq(p, 0)), (p/((p - q)*(k -
    n - 2)*gamma(k - n)*gamma(n - k + 1)), True))`, `1/(0*zoo)` at `k = n
    + 2`, where the expression is `binomial(p, q)/binomial(p - 1, q)`.
    The roots are cases after those of the binomials. **Behaviour
    change**: `combsimp(binomial(p, q)/binomial(p - 1, q))` has the case
    `(1/binomial(q - 1, q), Eq(p, q))` before its last branch `p/(p -
    q)` (the expression at the root as it stands: it is not finite for
    `q >= 1`, which is not seen). A seeded random search (3200 quotients
    of binomials, factorials and gamma functions of two integer symbols,
    1500 with one of them nonnegative; `gammasimp` and `combsimp`
    against the expression on a grid of integer points, every function
    evaluated on its own so that `0*zoo` is not taken for 0) finds no
    difference.

- `solvers.solvers.solve_equation` returns **a root which holds for some
  values of the parameters only as a case** (sympy/sympy#31275 V261):
  `solve_equation(4*x*(1 - a*sqrt(x)), x)` was `[0, a**(-2)]`, and
  `a**(-2)` is a root only where `a*sqrt(a**(-2)) = 1` (at `a = -1` the
  left side is `8`); SymPy's `checksol` with `posify` keeps it. The root
  is `Piecewise((root, condition), (nan, True))`.
  `solve_equation(f, x, cases=False)` returns the candidates without
  their conditions, for a caller which verifies what it makes of them
  (`solvers.charpit` does) or wants every branch.
- The **conditional roots of `solve_equation` beyond the radicals**
  (sympy/sympy#31275 V261, follow-up). A seeded search over equations
  in one unknown with one or two parameters (compositions of `log`,
  `exp`, the trigonometric and hyperbolic functions and their inverses,
  `Abs`, `LambertW`, rational and symbolic powers; 217 equations, each
  root substituted back at 7 real and 7 complex values of the
  parameters) found 89 roots returned for every value of the
  parameters which are no roots at some: all of an equation with the
  unknown under a logarithm, an inverse trigonometric or hyperbolic
  function, Lambert's function or a power with an exponent which is no
  integer. For these equations:
  - the condition is **derived exactly from the residual**, an inverse
    function applied to its function replaced by its value in the
    principal range: `log(x) = a` gives `exp(a)` where `-pi < im(a) <=
    pi`, `atan(x) = a` gives `tan(a)` in the range of the arctangent
    (`-pi/2 < r < pi/2` for a real `r`), `asin`, `acos`, `asinh`,
    `acosh`, `atanh` their ranges with the parts of the borders which
    belong to them, `acot`, `asec`, `acsc`, `asech` theirs on the real
    line, `LambertW(x) = r` gives `r*exp(r)` where `r >= -1`,
    `sqrt(x) = a` gives `a**2` where `a` is zero or `-pi/2 < arg(a) <=
    pi/2` (`a >= 0` for a real `a`), `x**b = a` gives `a**(1/b)` where
    `Eq((a**(1/b))**b, a)` (a statement where no natural form is
    written). The condition is dropped when the assumptions on the
    symbols prove it (`exp(r)` for a real `r`, `a**(1/n)` for an integer
    `n`), and **does not depend on `settings.numerical_checks`**;
  - with the numerical checks, the condition is compared with the
    residual at twenty real and complex values of the parameters (the
    statement `Eq(residual, 0)` replaces it when a root holds at more
    values than the ranges tell), and a root for which none is derived
    (`log(x) + log(x - 1) = a`, solved through the logarithm of the
    product) gets the condition `Eq(residual, 0)` when a value refutes
    it. Without the numerical checks, or when no value refutes it, such
    a root comes without a condition, as before: the module says so.
  - **`Abs(u) = r` is solved for a real `u`** (it had no method): the
    roots of `u = r` and `u = -r` where `r >= 0`.
  - a candidate which `checksol` refutes **with the symbols made
    positive** (SymPy's `posify`) is no longer dropped when it holds for
    other values: `solve_equation(sqrt(x) + a, x)` was `[]` (and
    `solveset`, `assumptions.solve.solve` gave `EmptySet`), and `a**2` is
    the root at `a = -1`. It is `[Piecewise((a**2, Eq(a, 0) | ((arg(-a)
    <= pi/2) & (-pi/2 < arg(-a)))), (nan, True))]`, `[Piecewise((r**2, r
    <= 0), (nan, True))]` for a real `r`, still `[]` for a positive one,
    and the sets are `ConditionSet`s.
  **Changed results**: `solve_equation(log(x) - a, x)` is
  `[Piecewise((exp(a), (im(a) <= pi) & (-pi < im(a))), (nan, True))]`,
  no longer `[exp(a)]` (it stays `[exp(r)]` for a real `r`), and so for
  the other inverse functions; the condition of `solve_equation(sqrt(x)
  - a, x)` is `Eq(a, 0) | ((arg(a) <= pi/2) & (-pi/2 < arg(a)))`, no
  longer `Eq(-a + sqrt(a**2), 0)`, and that of `4*x*(1 - a*sqrt(x))` is
  `(-pi/2 <= arg(a)) & (arg(a) < pi/2)` (`r > 0` for a real `r`), no
  longer `Eq(4*(-a*sqrt(a**(-2)) + 1)/a**2, 0)`: the cases are the root
  or `nan` when complex numbers are substituted for the parameters. The
  solvers of differential equations, the sums of deltas, `Order` and
  the rewriting of `SingularityFunction` ask for the candidates
  (`cases=False`), as before the cases. `solvers.solveset.solveset`
  leaves an equation unsolved (a `ConditionSet`) when a root holds
  under a condition: `solveset(Eq(sinh(x**b), a), x, Complexes)` was
  the images of the integers under `(asinh(a) + 2*n*I*pi)**(1/b)`,
  which are no solutions at `b = 1/3`, `a = -3`, and `sin(sqrt(x)) = 0`
  over the complex numbers, whose images held `nan`, is unsolved too.
- `evalf` (and `N`, `to_float`, `to_complex`) **raises its working
  precision when a sum cancels** (sympy/sympy#31275 V102), as SymPy's
  `evalf_add` does: it worked with 20 guard bits whatever the sum lost,
  so `lowergamma(Rational(77, 2), 6).evalf()`, whose closed form is a
  difference of two numbers equal to 18 digits, was
  `6.90074195764270e+25` (it is `6.89938241458468e+25`), `exp(pi*sqrt(163))
  - 262537412640768744` was `0.000915527343750000` (it is
  `-7.49927402801814e-13`), and `sqrt(10**40 + 1) - 10**20` was `0.0`.
  The evaluation of a sum records the leading bits lost and the value
  is computed again with as many more, up to `max(4*prec, 256)` bits
  more. **Changed results**: a sum which is exactly zero without being
  known to be evaluates to a smaller number than before (`1e-98` rather
  than `1e-21` at 15 digits), or to `0`. `numeric_value` itself is
  unchanged.
- `harmonic(oo, m)` is `oo` for a negative order `m` (it was `nan`, as
  in SymPy: sympy/sympy#31275 V73): `harmonic(oo, -1)`, `harmonic(oo,
  Rational(-1, 2))`, `harmonic(oo, Dummy(negative=True))`.
- `solvers.solvers.solve_system` and `assumptions.solve.solve` **lost
  the solutions of equations with float coefficients** (sympy/sympy#31275
  V254): `solve_system([y**2 - 2.0, x], [x, y])` was `[]`, `solve(Eq(y**2,
  2.0), y)` was `EmptySet`, as was the circle `(x - 5)**2/250000 + (y -
  0.5)**2/250000 = 1` cut by `x = 0`; `solve(Eq(y**3, 2.0), y)` had the
  real root only. The float roots were substituted into the equations
  and refuted by the rounding error they leave. As in the matrices, a
  float is the rational number it stores: the exact equations are
  solved and checked, and the numbers of the solutions are written as
  floats of the largest precision of the floats given (`evalf`, so an
  exact `0` stays `0` and `sqrt(a)` prints `a**0.5`). **Changed
  results**: every call of the two functions with a float goes this
  way, so `solve(y**2 - 2.0 > 0, y, domain=Reals)` has float endpoints
  and `solve([Eq(x + y, 1.5), Eq(x - y, 0.5)], [x, y])` is `{(1.0,
  0.5)}`.
- `core.Subs` is **equal whatever its bound variable** (sympy/sympy#31275
  V238): `Subs(x**2, x, 1) == Subs(y**2, y, 1)`, as in SymPy. Every
  differentiation of an undefined function of a compound argument makes
  a `Subs` with a new dummy, so `F(u/x).diff(u) == F(u/x).diff(u)` was
  `False`, their difference was not `0`, and
  `solvers.lie.check_symmetry` refused the scaling symmetry of `f' =
  F(f/x)` and the symmetries of the other equations with an arbitrary
  function of the issue. The hash, the equality and the `compare` order
  of a `Subs` use its expression in canonical variables (`_0`, `_1`,
  ... with the assumptions of the variables); the node keeps and prints
  the variables it was given.
- `simplify.radsimp.collect` (and `series`, `residue`, which end with it)
  wrote **`exp(a/4)` as `exp(a)**(1/4)`** in the terms it did not collect
  (sympy/sympy#31275 V217; SymPy 1.14 does too): `exp(z + a/4).series(z,
  0, 2)` was `exp(a/4) + z*exp(a)**(1/4) + O(z**2)` and the residue of
  `exp(z)/(z - I*pi*a/4)**3` at `I*pi*a/4` was `exp(I*pi*a)**(1/4)/2`,
  of the wrong sign at `a = 5`. The terms are written back as they were
  given (only derivatives are rebuilt), so `collect(x*exp(a/4) +
  y*exp(a/4), [exp(a), x])` keeps `exp(a/4)` as well.
- A fifth pass over the defects reported against SymPy (sympy/sympy#31275,
  #31017, #30902, #30900, #30844), on what the fourth pass left open:
  - `series.limitseq.limit_seq` with **convergent sums** (#31275 V214):
    a sum without a closed form was not found (`None`), a limit which
    stayed left with the dummy index of the algorithm
    (`Limit(... + besseli(0, 2), _n, oo)` for `Sum(1/factorial(k)**2, (k,
    0, n))`), and **a wrong limit** (SymPy's too): a quotient of two
    convergent sums was the limit of the quotient of their terms (`oo`
    for `Sum(1/(k**2*log(k + 1)), (k, 1, n))/Sum(1/(k**3 + k + 1), (k, 1,
    n))`; SymPy's `limit_seq(Sum(1/k**2, (k, 1, n))/Sum(1/k**3, (k, 1,
    n)), n)` is `oo`), the theorem of Stolz and Cesàro used without an
    unbounded denominator. A sum `Sum(f(k), (k, a, u(n)))` which
    converges (`concrete.convergence.is_convergent`) is a constant in the
    limit, its closed form or the unevaluated `Sum(f(k), (k, a, oo))`:
    the expression must be a quotient of polynomials in these constants
    whose coefficients have finite limits (one infinite coefficient gives
    the infinity of the sign of the sum); what depends on the speed of
    convergence is found by the closed forms or not at all. Nothing else
    is tried on an expression with a convergent sum, and the quotient of
    the differences is not taken when the convergence of a sum is not
    known. **Behaviour change**: limits which were `None` are found, and
    some which were found by the quotient of the differences with a sum
    whose convergence is not decided are `None`.
  - `assumptions.analysis.sign_on` of a function of an **integer
    symbol** took `(-1)**k`, real at every integer, for a continuous
    function without zeros of the one sign of a sample point; the
    alternating harmonic series with an integer index was then
    divergent for `concrete.convergence.is_convergent` (`False`). An
    integer symbol stands for a real variable there.
  - `gammasimp` and `combsimp` returned, once in some hundreds of random
    quotients of binomials, factorials and gamma functions of integer
    symbols, a result which is `1/(0*zoo)` (`nan`) at integer points
    where the expression is finite: a polynomial factor of a denominator
    beside the inverse of a gamma function at its pole (`gammasimp(1/(
    factorial(n - k + 2)*factorial(k - n - 2)))` was `1/((k - n - 2)*
    gamma(k - n)*gamma(n - k + 1))`, and the expression is 1 at `k = n +
    2`). The roots of the polynomial factors of the denominators of a
    result whose symbols are all integers are cases, the expression at
    the root as it stands: `Piecewise((1, Eq(k, n + 2)), (..., True))`; a
    root where the expression is not finite has none (`gamma(n)/gamma(n
    + 1)` is `1/n`), and the expression is returned as it is when a root
    is not a value of one symbol in the others. A seeded random search
    (3000 expressions, compared at the integer points of a grid with
    every function evaluated on its own) finds no difference left.
    **Behaviour change**: such results have cases, for integer symbols
    only (`generic=True` gives the result of before).
  - Limits of `hyper` with the variable in a parameter (#31017 C5)
    which stayed unevaluated: an upper parameter tending to a
    nonpositive integer `-j` together with a lower one tending to `-m`,
    `j <= m` (`limit(hyper((1, x - 1), (x - 2,), 1/2), x, 0)` is 1: the
    terms from `z**(m + 1)` on have the limit of `(a + j)/(b + m)` as a
    factor); an argument tending to 0 with the lower parameter
    (`hyper((1,), (x,), x)` tends to 2); a fixed argument off the circle
    of convergence, where the function is analytic in its parameters
    (`hyper((1, x), (2,), 2)` tends to 1); and parameters tending to
    infinity, by the confluence of the terms when a convergent series
    dominates them (`hyper((x,), (1,), 1/x)` tends to `besseli(0, 2)`,
    `hyper((x,), (2*x,), 1)` to `exp(1/2)`, `hyper((1,), (x,), 1)` to 1
    at infinity). The values are in closed form when `hyperexpand` has
    one, so that a difference which cancels is seen to: the limit of
    `(hyper((x - 2,), (3,), 1/2) - 11/16)/x` at 0 was `oo*sign(11/16 -
    hyper((-2,), (3,), 1/2))`. The series of `hyper` in a parameter
    raises `NotImplementedError` where the function is not known to be
    analytic (the limit then stays), and the series of `hyper((x + 1,
    1), (2,), 1/2)` was `nan` (a closed form with a removable
    singularity under the derivative). **Behaviour change**: these
    limits are values where they were `Limit` nodes.
  - Matrices with `I`: `matrices.svd.svd` of a matrix of rational
    numbers and `I` raised `NotImplementedError`. The eigenvectors of the
    Hermitian Gram matrix are computed over `QQ(I)[t]/(f)` and made
    orthogonal for the Hermitian product (the conjugate of an element is
    the polynomial of the conjugate coefficients, the eigenvalue being
    real): `M = U*S*V^*` with the conjugate transpose. And the
    eigenvalues, `eigenvectors`, `diagonalize` and `jordan_form` of an
    exact matrix whose characteristic polynomial has an irreducible
    factor of degree 5 or more, over `QQ` or over `QQ(I)`, raised
    `NotImplementedError` ("the roots are not expressed in radicals"):
    the roots of a factor without symbols are its isolated roots
    (`ComplexRootOf`; for a factor with `I` the roots of its norm which
    are its own), as they were for a matrix of floats. **Behaviour
    change**: these functions return root objects where they raised, for
    rational matrices too; a factor with symbols raises as before, and
    `Eigenspace.values()` (the radical forms), `matrix_function` and
    `matrix_exp` are as before.
  - The series of a product with a power of a positive symbolic
    exponent raised `NotImplementedError` ("Not sure of sign of 3 - a"):
    `(w**a*exp(w)).series(w, 0, 3)`, `(w**a*(1 + w)).series(w, 0, 3)` and
    the sum `w**a + exp(w)` (the limit which `Order.contains` asks
    raises on the sign of the exponent). A sum keeps the terms which
    its order terms are not known to contain, so that the terms whose
    exponent is not known to reach the order stay: `w**a + w**(a + 1) +
    w**(a + 2)/2 + O(w**3)` (`Order.contains` itself raises as before:
    Gruntz's algorithm refuses a leading term of unknown order by it). A
    series whose
    number of terms is symbolic (`exp(w)/w**a`) raises
    `NotImplementedError` (a `TypeError` before).
  - `assumptions.refine.refine` ignored poles (sympy-extras#74, finding
    5, which `ask` no longer does): `refine(im(1/x), element(x, Reals))`
    and `refine(im(tan(x)), element(x, Reals))` were 0, and `1/x` is not
    real at `x = 0`. The expression is evaluated with symbols carrying
    the assumptions, where `0*x**(-2)` is 0: a result which has lost a
    denominator of the expression that may vanish under the assumptions,
    or a function with poles on the real line (`tan`, `cot`, `sec`,
    `csc`, `coth`, `csch`), is not taken; a sum is then refined term by
    term and another expression stays as it is. **Behaviour change**:
    such expressions are returned unchanged unless the assumptions
    exclude the poles (`refine(im(1/x), [element(x, Reals), x > 0])` is
    0); a result which keeps the pole is taken as before (`re(1/x)` is
    `1/x`).
  - `sympify` read no Boolean formula in a process where the SymPy
    bridge is not loaded: `sympify('y ^ x')` raised `SympifyError`,
    although `Xor(y, x)` prints `y ^ x`, and so did `'x & y'`, `'x > 1'`,
    `'And(x, y)'` and `'true'`. New: `core.parsing.parse_boolean`, which
    `sympify` asks when the text is no expression: the connectives `~`,
    `&`, `^`, `|` with Python's precedence, one comparison `<`, `<=`,
    `>`, `>=` (which binds less than the connectives: a relation under a
    connective is in parentheses, as it is printed), the constants
    `true` and `false`, and the calls `And`, `Or`, `Not`, `Xor`,
    `Implies`, `Equivalent`, `Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`. `^` is
    the exclusive or, as SymPy's `parse_expr` (the parser of the bridge)
    reads it; `sympy.sympify` reads the power there. **Behaviour
    change**: with the bridge loaded these formulas are read natively
    too (the results are those of `parse_expr` on the formulas compared).

- A fourth pass over the defects reported against SymPy (sympy/sympy#31275,
  #31017, #30902, #30900, #30844), on what the earlier passes left open:
  - **A derivative of symbolic order**, `Derivative(f(x), (x, n))` and
    `diff(f(x), (x, n))`, raised `TypeError` (the node counted with
    integers). The node holds the order as an expression and stays
    unevaluated until it is a number: `d.subs(n, 2)` is `Derivative(f(x),
    (x, 2))`, whose `doit()` differentiates; not even an expression free
    of the variable is differentiated (the derivative of order 0 is the
    expression itself). The orders of one variable in a row add up
    (`diff(d, x)` is `Derivative(f(x), (x, n + 1))`), the free symbols
    have those of the orders, an order which cannot be a nonnegative
    integer raises `ValueError`. `sstr`, `srepr`, `latex`
    (`\frac{d^{n}}{d x^{n}} f{\left(x \right)}`) and `pretty` print it as
    SymPy's printers do, the parser reads `'Derivative(f(x), (x, n))'`
    natively (it was outside the grammar), `to_sympy`/`from_sympy` convert
    it, `collect` and `ordered` take it as a term. New:
    `Derivative.variable_orders` (the variables with their orders as
    expressions) and `Derivative.has_symbolic_order`.
    `Derivative.variable_count` and `Derivative.variables`, the integer
    views which the solvers read, raise `ValueError` for a derivative of
    symbolic order (it could not be built before).
  - The series of an unevaluated derivative of order above 1 had the
    order term of the first derivative (SymPy's rule, which divides the
    order term by `x` once): `Derivative(exp(x), (x, 2)).series(x, 0, 3)`
    evaluated to `1 + x + O(x**3)`, without `x**2/2`. The order term is
    divided once for every differentiation in `x`. **Behaviour change**:
    `nseries` of such a derivative has a lower order than before, and
    that of a derivative of symbolic order in `x` raises
    `NotImplementedError`.
  - `series.limitseq.limit_seq` did not find the limit of a sum against
    factors which are not a denominator as they stand: `log(n)*Sum(1/log(k
    + 1), (k, 1, n))/n` (the differences of `log(n)*Sum` and of `n` have
    the sum again). A sum which is the only one of a product, to a
    rational power (positive terms unless the power is 1 or -1), is
    taken against the rest `b(n)` by the theorem of Stolz and Cesàro
    when `b` is a function of exponentials and logarithms which tends to
    an infinity (it is then monotone from some point on). **Behaviour
    change**: some limits which were `None` are found (`1`, and `1/2` for
    `log(n)*Sum(k/log(k + 1), (k, 1, n))/n**2`).
  - `combsimp` and `gammasimp` at the integer points where a binomial is
    only a limit of its quotient of gamma functions: `combsimp(binomial(n,
    k)*factorial(k))` was `factorial(n)/factorial(n - k)` for integers of
    any sign, `zoo/zoo` for every negative `n`, where the product is
    `n*(n - 1)*...*(n - k + 1)`; `combsimp(binomial(n, k)/binomial(n - 1,
    k))` was `n/(n - k)` for nonnegative integers too, `0/0` at `n = k =
    0`, where the quotient is `binomial(0, 0)/binomial(-1, 0) = 1`
    (SymPy's results too); `gammasimp` gave the same in gamma functions.
    The points `n < 0 <= k` of every binomial whose upper index may be a
    negative integer are now checked as the points `k <= n < 0` were:
    finitely many values of one symbol are cases (`Piecewise((binomial(0,
    k)/binomial(-1, k), Eq(n, 0)), (n/(n - k), True))`), and the
    expression stays where they are not known to be covered. A binomial
    with a number as lower index (a polynomial in the upper one) has no
    such point, and when a symbol is in the upper indices only and the
    result is a rational function, the result holds wherever its
    denominator is not 0 (`binomial(n + 1, k + 1)/binomial(n, k)` is still
    `(n + 1)/(k + 1)`). Where `n < k < 0` the binomial is 0, as the limit
    is, and the points are those where the evaluation of the result is
    not continuous (a factorial of a numerator at a pole); and a result
    with a factorial or a gamma function of a numerator at a pole where
    the expression may be finite is not returned at all
    (`binomial(0, n - k)/binomial(0, k - 2)` became a product with
    `factorial(-k)*factorial(k - 1)`, `nan` at `k = 2`). A random search
    over products of binomials and factorials, compared at the integer
    points, found these; it still finds, once in some hundreds, a result
    of `gammasimp` for an integer symbol of unknown sign which is `0*zoo`
    at a point (a polynomial factor of a denominator beside the inverse
    of a gamma function at its pole: `1/((n + 2)*gamma(n + 1))` at `n =
    -2`), which is not handled. **Behaviour changes**: for integer symbols of
    unknown sign `combsimp` returns more expressions as they are
    (`binomial(n, k)*factorial(k)`, `binomial(n + 1, n - k)/binomial(n, n
    - k)`, which was `(n + 1)/(k + 1)`, `0/0` at `n = k = -1` where the
    quotient is 1) or with cases (`binomial(n, k)/binomial(n + 1, k +
    1)`); `gammasimp` of an expression with such binomials is checked in
    the same way (it was not checked at all); symbols which are not
    integers, and nonnegative ones without such points, give the results
    of before. New: `combsimp(e, generic=True)` and `gammasimp(e,
    generic=True)` (and the methods of `Expr`) for the identity of
    meromorphic functions without these checks, which the algorithms on
    hypergeometric terms use (`concrete.zeilberger`, `creative`,
    `convergence`, the hypergeometric sums, `limit_seq`, `solvers.recurr`).
  - `limit` of a hypergeometric function at a point where it has no
    leading term (an infinite argument, the singular point 1) stayed
    unevaluated: `limit(hyper((1, 1), (2,), -x), x, oo)`. It is now the
    limit of the closed form of `hyperexpand` (`log(x + 1)/x`) when there
    is one without hypergeometric functions and it has the values of the
    function at three points on the way (an expansion holds on a
    branch). And **a wrong limit** (SymPy's too): `limit(x*exp(-x)*hyper(
    (1,), (2,), x), x, oo)` was `0`; the product is `1 - exp(-x)`. `hyper`
    was its own leading term where its argument is infinite, as if it
    were bounded, and Gruntz's algorithm put it in the comparability
    class of its argument: both refuse now (`NotImplementedError` inside,
    an unevaluated limit when there is no closed form).
  - The eigenvalues, `eigenvectors`, `diagonalize`, `jordan_form`,
    `matrix_function`, `matrix_exp` and `matrix_power` of an exact matrix
    with `I` whose characteristic polynomial has a factor of degree 3 or
    4 irreducible over `QQ(I)` raised `NotImplementedError` ("the roots
    are not expressed in radicals"; a factor with `I` had the quadratic
    formula only). They are given by the formulas of Cardano and of
    Ferrari with complex coefficients, every root checked numerically
    against the factor. A factor of degree 5 or more raises as before,
    as over the rational numbers (`eigenspaces`, `jordan_chains` and
    `matrix_components` describe it). `svd` of a matrix with `I` still
    raises (its algorithm is for rational entries).
  - `Sum(x**i/factorial(i), (i, 0, n)).doit()` was `exp(x)` at `n = -1`
    (SymPy's too), an empty sum: the closed form of the series from `n +
    1` on, `hyper((1,), (n + 2,), x)` expanded for a generic parameter,
    is 0 there, not `exp(x)`. The values of a symbol of the upper bound
    where the sum has 0, -1 or -2 terms (Karr's convention: 0, `-f(a -
    1)`, `-f(a - 1) - f(a - 2)`) are cases of the result when the closed
    form is shown to differ there (symbolically not equal, and
    numerically different or not a number): `Piecewise((0, Eq(n, -1)),
    (..., n > -2), (Sum(...), True))`, and `(-1/x, Eq(n, -2))` for
    `x**i/factorial(i + 1)`. **Behaviour change**: these results have
    one more case for an upper bound which may be below the lower one.
  - `gegenbauer(n, -1, x)` was 0 for every `n` (SymPy's rule): the
    generating function `(1 - 2*x*t + t**2)**(-a)` is `1 - 2*x*t + t**2`
    at `a = -1`, so that the polynomials are `1`, `-2*x`, `1` and 0 from
    the degree 3 on (DLMF 18.5.10). With a symbolic degree and `2*a` a
    nonpositive integer the closed forms at `x = 1`, `-1` and `0`
    (quotients of gamma functions at their poles) were 0 or `nan` for the
    low degrees too: such a `gegenbauer(n, a, x)` stays (0 where `n > -2*a`
    is known for an integer `a`). `Gegenbauer.evalf` of an integer degree
    is the value of the polynomial by its recurrence (`mpmath.gegenbauer(1,
    -1, x)` is 0), and a negative degree which is not an integer is no
    longer 0 (`gegenbauer(-1/2, a, x)` stays).
  - `latex` and `pretty` printed a function of SymPy applied to native
    arguments (`interop.AppliedSymPyFunction`) as the name of its class
    (`\operatorname{elliptic\_k}{\left(x \right)}`, `elliptic_k(x)`): it is
    printed by SymPy's own printers, as the wrapped objects are
    (`K\left(x\right)`, `Y_{1}^{0}\left(x,y\right)`, `e^{x}`), the node as it
    stands, bracketed by the framework from the binding of that output.

- A third pass over the defects reported against SymPy (sympy/sympy#31275,
  #31017, #30902, #30900) which the earlier passes left open:
  - `series.limitseq.limit_seq` did not return on a quotient of sums
    (#31275 V214; SymPy's too): `dominant` and the limit of the quotient
    of two terms with the same sums called each other without end, with
    growing expressions. The mutual recursion is bounded (the limit is
    then not found, `None`), a sum of geometric growth which is a factor
    is replaced by `r/(r - 1)` times its last term (Stolz–Cesàro, `r` the
    limit of the quotient of consecutive terms, `|r| > 1`), and the sums
    with a closed form by it. `Sum(2**k*binomial(2*k, k)/k**2, (k, 1,
    n))/(Sum(2**k/k**2, (k, 1, n))*Sum(binomial(2*k, k), (k, 1, n)))` has
    the limit `3/7`, and with `2**k/k*2` (the typo of SymPy's XFAIL test)
    `0`. **Behaviour change**: some limits of sequences with sums which
    were `None` are found.
  - `combsimp(binomial(2*n + 1, n)/binomial(2*n + 1, n + 1))` was `1` for
    an integer `n` of any sign (SymPy's too); at `n = -1` it is
    `binomial(-1, -1)/binomial(-1, 0) = 0`. `binomial(n, k)` is `0` for
    `k <= n < 0`, where the quotient of gamma functions has a nonzero
    limit: these points of every binomial whose upper index may be a
    negative integer are now checked. Finitely many of them are cases,
    `Piecewise((0, Eq(n, -1)), (1, True))`; when they are not known to be
    covered by a zero binomial in a denominator or an infinite factorial
    (where the expression is not finite), the expression stays, a sum
    term by term. **Behaviour change**: `combsimp(binomial(n, k)/
    binomial(n, k + 1))` for integers `n`, `k` of unknown sign is
    returned as it is (it was `(k + 1)/(n - k)`, which is `0/0` at
    `k = n = -1`, where the quotient is 0); with a nonnegative `n`, or
    symbols which are not integers, the results are as before.
  - `Integral.doit()` evaluates the integrals of its integrand first:
    `Integral(Integral(x*y, x), y).doit()` stayed (the integrators do not
    look into a node).
  - `sympify('Integral(x**2, (x, a))')`, SymPy's antiderivative at `a`,
    is read natively as `Subs(Integral(x**2, x), x, a)` (it was outside
    the grammar). A symbolic order of differentiation (`Derivative(f(x),
    (x, n))`, which the native node cannot hold) and a sum or a product
    without bounds (which SymPy refuses too) stay outside it, and
    `SympifyError` says why when no bridge is loaded (it was "cannot
    parse" alone).
  - Matrices with floats in `matrices.steps`, `normalforms`, `pencils`,
    `riccati`, `statespace`, `markov` and `equations` follow the policy
    of "Floating point entries" in `docs/matrices.md` (a float is the
    rational number it stores, the algorithm is exact, the result is
    written in floats). `steps`, `normalforms`, `pencils` and `riccati`
    raised for floats; `statespace` rounded the products of the
    controllability matrix, so that a pair which is not controllable as
    stored was reported controllable and its minimal realisation was 0;
    `MarkovChain` took a matrix whose rows have the sum 1 only after
    rounding and `stationary_distribution` raised `ArithmeticError` (such
    a row is divided by its exact sum). **Behaviour changes**:
    `pencil_polynomial`, `controllability_matrix`, `transfer_function`
    and the solutions of matrix equations are the exact values rounded
    once, and `MarkovChain.P` of a chain given with floats is the matrix
    as given.
  - The eigenvalues, eigenvectors, `diagonalize` and `jordan_form` of a
    complex matrix of floats whose characteristic polynomial has a factor
    of degree above 2 with `I` in its coefficients raised
    `NotImplementedError`: its roots are the isolated roots of its norm
    which are its own.
  - `assumptions.solve` of a system with a transcendental equation
    raised `NotImplementedError` ("the system cannot be solved") whenever
    the chains and the substitution of polynomial equations did not solve
    it. Such a system is now split by the factors of its equations and
    solved by substitution (an equation linear in an unknown, an equation
    in one unknown): points, images of the integers, and for what stays
    unsolved the condition set of the remaining equation with the values
    already found. The system of sympy/sympy#22413 (#31275 V276; SymPy's
    `nonlinsolve` returns `{(x, 0), (-exp(y) - 1/2, y)}`, which do not
    satisfy the second equation) has `(LambertW(-exp(2)/2, n)/2 - 1, 0)`
    for the integers `n` and a `ConditionSet` with `x = -exp(y) - 1/2`.
    `solvers.solveset` over the complex numbers solves `(a*x + b)*exp(c*x
    + d) + e = 0` by all the branches of Lambert's function (it was a
    `ConditionSet`). **Behaviour change**: these calls return sets where
    they raised or returned a `ConditionSet`.
  - `limit` of `hyper` where a lower parameter tends to a nonpositive
    integer `-m` raised `NotImplementedError` from the mrv set: the
    function has a simple pole there, and its leading term is the residue
    `(-1)**m*prod((a)_(m+1))*z**(m+1)/(m!*(m+1)!*prod((c)_(m+1)))*hyper(a +
    m + 1; c + m + 1, m + 2; z)` over the leading term of the parameter
    plus `m` (`limit(hyper([1], [x], 1/2), x, 0)` is `oo`, `limit(x*hyper(
    [1], [x], 1/2), x, 0)` is `exp(1/2)/2`); a polynomial (an upper
    parameter `-j`, `j <= m`) has its value. `hyper(...).as_leading_term`
    no longer answers `1` for an argument tending to 0 together with such
    a lower parameter (`hyper([1], [x], x)` tends to 2). A limit of a
    function with the variable in a parameter which has no leading term
    is returned unevaluated instead of raising.
  The items of sympy/sympy#31017 and of the explicit matrices of
  sympy/sympy#30900 were probed again on the native code, one by one: no
  other difference from the expected values was found (matrix and array
  expressions, the subject of sympy/sympy#30902, do not exist here).

- `sympy_extras.interop`: **an object of SymPy without arguments keeps
  its data** in its wrapper. `Str('A')`, the name of a `MatrixSymbol`,
  was rebuilt as `Str()`: `from_sympy(MatrixSymbol('A', 2, 2)).args`
  raised `TypeError`, `srepr` and the free symbols of every expression
  with a matrix symbol too, and two matrix symbols of one shape were
  **equal nodes** (as were two permutations: a `Permutation` printed as
  the identity). The wrappers (`SymPyNode`, `SymPyExprNode`,
  `SymPyBooleanNode`, `SymPySetNode`) take `atom=`, the object itself,
  for an object whose `args` are empty; its `srepr` is SymPy's, and the
  `srepr` of a wrapper has the name of the class of SymPy
  (`MatrixSymbol(Str('A'), Integer(2), Integer(2))`, not
  `SymPyExprNode(...)`). The free symbols of a wrapped expression are the
  symbols proper (SymPy lists the matrix symbols and indexed objects,
  which raised `TypeError`), and `from_sympy` of a mutable `Matrix`
  raises a `TypeError` which says to convert `M.as_immutable()` (it was
  `unhashable type`).
- `latex` and `pretty` print **a wrapped object of SymPy by SymPy's own
  printer** (`\operatorname{tr}\left(A A^{T} \right)`, the picture of an
  integral), bracketed inside a native expression by the framework from
  the binding of that output; they printed the name of the wrapper
  (`\operatorname{SymPyExprNode}\left(\text{SymPyNode}, 2, 2\right)`) and
  the string on one row. The printing package still imports no SymPy:
  `Basic._foreign_latex` and `Basic._foreign_pretty` (new hooks, `None`
  for the nodes of the core) return a `ForeignPrint` (new, in
  `core.basic`), and `printing.framework.binding_named` reads its
  binding. See "Objects of SymPy" in `docs/printing.md`.
- The printers take **every value of the setting `order` of SymPy's
  printers** and write the same sums as SymPy: `'lex'`, `'grlex'`,
  `'grevlex'`, `'ilex'`, `'igrlex'`, `'igrevlex'`, each of them after
  `'rev-'`, `'old'` and `'none'`. `latex` knew `'grlex'` and `'grevlex'`
  only, `pretty` raised `ValueError` for them, and `sstr` had no `order`
  (new: `sstr(e, order=...)`, `StrPrinter(order)`,
  `core.printing.PRINT_ORDERS`, `check_print_order`). Under `'lex'`
  given explicitly SymPy's special case `1 - x` does not apply (`-x +
  1`, as in SymPy; it applied). The order `'old'` is computed without
  the pattern matcher SymPy uses for it, whose choice among the factors
  the core's matcher does not make. See "The order of the terms" in
  `docs/printing.md`.
- `core.sorting.ordered` counts the nodes as SymPy's does: a float for a
  half and a derivative as its function plus the number of
  differentiations (every node counted 1, so that the factors of
  `pi*x**(2*z)*exp(-2.5*x*y)` and of `I*Derivative(f(y), y)*exp(z/2)`
  were ordered otherwise than by SymPy). **Behaviour change** wherever
  `ordered` sorts expressions with floats or derivatives.
- `sstr` brackets an `UnevaluatedExpr` and an `AlgebraicNumber` as what
  they print (sympy/sympy#30844, the items listed there for the LaTeX
  printer): `x*UnevaluatedExpr(y + z)` was printed `x*y + z`, the square
  of `UnevaluatedExpr(x + y)` `x + y**2`, of `UnevaluatedExpr(-x)`
  `-x**2`, and `x*AlgebraicNumber(sqrt(2), [1, 2])` `x*sqrt(2) + 2`.
- `Limit` takes its direction as the symbol it stores among its
  arguments (`Symbol('-')`), so that `e.func(*e.args)` and the tree
  printed by `srepr` rebuild a limit; both raised `ValueError`.
- `sympify(float('inf'))`, `float('-inf')` and `float('nan')` are `oo`,
  `-oo` and `nan`, as in SymPy; they raised `OverflowError` and
  `ValueError`, and with them `x + float('inf')` and
  `latex(float('inf'))`. `pretty` prints these floats as the infinity
  and the nan of the core (`inf`, `nan` before).
- `sympy_extras.matrices`: **matrices with `Float` entries** (the second
  pass on sympy/sympy#30900, items M3-3, M3-4, M3-5, and
  sympy/sympy#6420). A float was a *kernel* of the polynomial ring of the
  entries (a variable), so that `rank`, `rref`, `nullspace`, `inverse`,
  `linear_solve`, `lu`, `qr`, `inertia` raised `NotImplementedError('the
  pivot 0 is not proved nonzero')` whenever a pivot vanished, and the
  eigenvalues, the singular values and `matrix_exp` raised for every
  matrix of floats. The policy is now one rule, without a tolerance: a
  float is the rational number it stores, the algorithms of `linalg`,
  `eigen`, `svd`, `decompositions` and `functions` run exactly on these
  numbers, and the numbers of the result are written back as floats of
  the largest precision of the entries (`linalg.float_precision`,
  `exact_matrix`, `approximate`, `approximate_matrix`, new). The rank,
  the pivots, the solvability of a system, the multiplicities of the
  eigenvalues and the Jordan structure are those of the matrix as stored:
  `[[1.0, 1.0], [0, 1.0]]` has the eigenvalue `1.0` twice with one
  eigenvector and is not diagonalisable (SymPy: two "independent"
  vectors, `is_diagonalizable() == True`); the matrix `1.0*(i+1)*(j+1)`
  has rank 1 and the singular values `[14.0, 0, 0]` (SymPy:
  `[9.77e-16*I, 14.0, 0]`); the system of sympy/sympy#6420 has the
  solution `(0, -60, 160)` (SymPy's `linsolve`: `EmptySet`). The
  eigenvalues of a matrix of floats are the exactly isolated roots of
  the factors of its characteristic polynomial, at any degree
  (`Eigenspace.isolated_values`, new), in increasing order of the real
  parts. `cholesky` of a matrix of floats which is not positive definite
  raises `ValueError` (it took the square root of a negative pivot).
  See "Floating point entries" in `docs/matrices.md`. Behaviour changes:
  results for matrices with floats are floats where some were exact
  numbers (`rref` of an invertible float matrix has `1.0` on the
  diagonal), and the determinant of a nearly singular matrix is the
  correctly rounded exact value instead of a rounding error.
- `singular_values` returns `min(rows, columns)` values, the eigenvalues
  of the smaller Gram matrix: `[[1, 2, 2]]` has the singular values
  `[3]`, as its transpose, not `[3, 0, 0]` (as many as columns, the
  convention of SymPy criticised in sympy/sympy#30900 M3-4). **Behaviour
  change** for matrices with more columns than rows.
- A second pass over the defects reported against SymPy (sympy/sympy#31275,
  #31017, #30902, #30900, #30844) which the first pass left open:
  - `sympify` reads `Integral`, `Sum`, `Product`, `Limit` and `Derivative`
    natively, with SymPy's argument forms (`Integral(x**2, (x, 0, 1))`,
    `Integral(f, x)`, `Sum(f, (k, 1, oo))`, `Limit(f, x, 0, '-')`,
    `Limit(f, x, 0, dir='+-')`, `Derivative(f, x, 2)`,
    `Derivative(f, (x, 2))`, the variable left out when the expression has
    one symbol): without the bridge it raised `SympifyError`, "cannot
    parse". **Behaviour change**: with the bridge loaded these strings
    were read by SymPy and came back as its nodes (an `Integral` as a
    wrapped foreign node); they are native nodes now, an integral in
    several variables being the nested integrals
    (`Integral(Integral(x*y, x), y)`). `(x, a)` of an integral, a symbolic
    order of differentiation and a variable which is not a symbol stay
    outside the native grammar (the bridge reads them).
  - `Derivative(x, x, 2)` raised `TypeError: 'int' object is not
    subscriptable`: the constructor takes SymPy's forms, a count after its
    variable (`x, 2`) and a pair (`(x, 2)`); a count which follows no
    variable is a `TypeError`, a negative order a `ValueError` (it was
    stored).
  - `str(O(1, x))` was `O(1)` (SymPy's too), which is another object: the
    variable of an order whose expression does not have it is printed,
    `O(1, x)`. **Behaviour change**: `sin(x).series(x, 0, 0)` prints
    `O(1, x)`.
  - `srepr` of a function node which its evaluating function does not
    return printed the call which evaluates (`srepr(Sin(0))` was
    `sin(Integer(0))`, which is `0`): it prints the class,
    `Sin(Integer(0))`; the evaluated nodes are printed as before
    (`DefinedFunction.is_evaluated`).
  - `legendre(n, -x)`, `chebyshevt`, `chebyshevu`, `hermite`,
    `hermite_prob`, `jacobi` and `gegenbauer` were reflected to
    `(-1)**n*f(n, x)` for any symbolic `n` (SymPy's too): for an integer
    `n` only, the functions of a noninteger degree have no parity.
    **Behaviour change**: with a symbol `n` of no assumption the node
    stays.
  - `(1/Abs(x**5 + x**6)).series(x, 0, 3, dir='-')` raised
    `NotImplementedError` (SymPy's too) and `Abs(...).as_leading_term(x)`
    "Abs has no _eval_as_leading_term routine": `Abs` has a leading term,
    the absolute value of the leading term of its argument on the ray of
    the direction.
  - a power of a negative number approached from a side of its cut which
    the parameters decide took the upper side (SymPy's too:
    `limit(sqrt(-1 + c*a), a, 0)` was `I` for every `c`, and
    `limit(sqrt((-a**2 + x**2)/(1 - x**2)), a, 1, '-')` `I` for a complex
    `x`, #31275 V212): the leading term and the series carry the factor
    `exp(-2*pi*I*e*Heaviside(-im(direction), 0))`, as the series of `log`
    does. **Behaviour change**: such limits and series contain a
    `Heaviside` where the sign of the imaginary part of the direction is
    not known; they are as before for a direction which is real or of a
    known side.
  - `combsimp(binomial(n, n - k))` was `binomial(n, k)` for integers of any
    sign (#31275 V225, sympy/sympy#14612; `binomial(-3, -4)` is `0`,
    `binomial(-3, 1)` is `-3`): binomials whose upper index is an integer
    which may be negative and which are mirrored in the input are kept, and
    one which comes back mirrored is turned again. For a nonnegative upper
    index, and for the simplifications which mirror nothing, the results
    are the same.
  - the limit and the leading term of `hyper` with a parameter depending
    on the variable (#31017 C5; `limit(hyper([x], [2], 1), x, 0)` raised
    `NotImplementedError`): the value at the limits of the parameters
    where the series converges locally uniformly in them.
  - `hyperexpand(meijerg([], [], [0, 0], [], z))` stayed (SymPy's too): a
    formula for `G^{2,0}_{0,2}(z | b1, b2)` with `b1 - b2` an integer,
    `2*z**b*besselk(0, 2*sqrt(z))` and its shifts, in the table.

- `Integral(x, x, 0, 1)` stored the Python numbers of its bounds as they
  were given, so that `str()` failed with `'int' object has no attribute
  '_sympystr'`: the constructor converts its function and its bounds
  with the core's `to_expr`, as `Sum`, `Product` and `Limit` do.
- `sstr` (and with it `latex`, `pretty`, `as_ordered_terms` and the sort
  key of a sum) wrote some evaluated sums and products in another order
  than SymPy's `str`; 108 of 3000 random sums differed, none does now.
  The root causes, in `sympy_extras.core.printing`: the generator of a
  power with a rational coefficient in its exponent is the root with the
  integer exponent (`exp(-2*z/3)` is `exp(z/3)**-2`, as SymPy's
  `decompose_power`; `cos(x) + exp(-2*z/3)`), and the sign of a float
  coefficient is taken out (`cos(x) + exp(-2.5*z)`); a factor whose
  commutativity is unknown (a `Limit`) goes with the noncommutative ones,
  the test was `is False` where SymPy's is "not known to commute"
  (`1 + Limit(f(x), x, 0)`, `Sum(...)*Limit(...)`); a factor without free
  symbols which has no numerical value (`Sum(f(k), (k, 0, 1))`) is a
  generator and not a coefficient (`sqrt(2)*Sum(f(k), (k, 0, 1)) - 4/3`);
  the special case of two terms `1 - x` holds for a float coefficient
  (`6.25 - 2.5*x`). The numerical value of such a factor is computed
  once per sum.

- Bugs shared with SymPy, found by checking the items V112-V152 and
  V193-V234 of sympy/sympy#31275 against the native code (the ports had
  them too; each has a regression test):
  - `simplify.fu.TR12i` (V228, V229): the denominators `tan(a)*tan(b) - 1`
    no numerator used were written back as `tan(a) + tan(b) - 1`, a power
    `(tan(a) + tan(b))**p` gave one tangent of the sum and lost the other
    `p - 1` factors, two denominators with the same sum of arguments were
    mixed up, and a sum of tangents without its denominator was a
    `KeyError` in SymPy.
  - the rewriting of `RisingFactorial(x, k)` and `FallingFactorial(x, k)`
    in gamma functions (V230) has the reflected branch
    `(-1)**k*gamma(1 - x)/gamma(1 - x - k)` only for an integer `k`, for
    which it holds; `gammasimp(rf(x + n, k)*binomial(n, k))` has no wrong
    `Piecewise` branch any more.
  - `simplify.powsimp.powdenest` (V232): `exp(y*(log(a) + log(b)))` is
    `a**y*b**y`, not `(a*b)**y` (wrong at `a = b = -1`, `y = 1/2`); the
    power is taken out of the exponential only for an integer exponent or
    when the imaginary part of the logarithms is in `(-pi, pi]`.
  - `simplify.radsimp.radsimp` (V233): `1/sqrt(y)**3` is `sqrt(y)/y**2`,
    not `sqrt(y**3)/y**3` (the other sign at `y = -1`).
  - `series.formal.fps`: the sum of two series on different powers
    (`x**(n - 2)*sin(x) + x**n*exp(x)`, V210; `FormalPowerSeries.__add__`
    too) added the coefficients place by place; the coefficients after a
    logarithmic term of a series in `x**2` were halved (`fps(asech(x))`
    had `-3*x**4/64` for `-3*x**4/32`, V209); and `fps(x*asech(x))`,
    `fps(asech(sqrt(x)))` were the series of `asech(x)`.
  - `series.limitseq.difference_delta` of a `Sum` whose summand or lower
    limit contains the index (V213): `Sum(1/k, (k, 1, n), (m, 1, n))` has
    the difference `harmonic(n) + 1`, not `harmonic(n)`.
  - the series of `Abs` of a complex argument (V215) is that of
    `sqrt(re**2 + im**2)`, not `sign(...)` times the argument, so that
    `limit((Abs(x + y) - Abs(x - y))/(2*x), x, 0)` is `re(y)/Abs(y)` for a
    symbol `y` of no assumption (V211; `sign(y)` for a real `y` as before).
  - the series of a power no longer takes the parameters for positive
    (SymPy denests with `force=True`): `((x + re(a))**2).series(x)` was
    `a**2 + 2*a*x + x**2`, `((x + im(a))**3).series(x, 0, 3)` was
    `O(x**3)`.
  - `AccumBounds(-1, 3)**(-2)` is `AccumBounds(1/9, oo)`, not `(0, oo)`
    (V222; sound before, tighter now).
  - the ported tests which could not fail or pinned a wrong value are
    corrected: `test_formal.py` (V207, V208, V210), `test_prde.py` (V135,
    V136).

- Bugs shared with SymPy, from the review of its test suite
  (sympy/sympy#31275, items V1-V69), fixed in the native code:
  - the core's `ask` (`sympy_extras.assumptions.handlers`, `satask`):
    `Q.complex` and `Q.real` of `exp(x)`, `Abs(x)`, `re(x)`, `im(x)`,
    `sin(x)`, `cos(x)`, `log(x)` are `None` for a symbol which may be
    infinite (`Abs(oo)` is `oo`) and `True` for a complex one (`log`: a
    nonzero one); `Q.complex(x**y)` for complex `x`, `y` needs a nonzero
    base or a positive exponent (`0**(-1)` is `zoo`);
    `Q.extended_real(x**y)` is no closed group (`(-1)**(1/2)`);
    `Q.imaginary` of a sum is `None` when the imaginary terms may cancel
    or the one real term may be zero (`x + I` for a real or an imaginary
    `x`); `Q.imaginary(x**y)` for a negative `x` and `Q.integer(2*y)` is
    `None` unless `y` is known not to be an integer; `Q.real` and
    `Q.imaginary` of `b**x` for an imaginary `x` no longer answer `False`
    from `log(b)` not being imaginary; `Q.nonzero(b**x)` asks for a real
    power (`5**(I*n)`); `Q.positive(acos(x))` on `[-1, 1]` is `None`
    (`acos(1) = 0`), `Q.positive(acot(x))` follows the sign of `x`
    (`acot(-1) = -pi/4`); the facts of the SAT step state
    `Q.extended_nonnegative(Abs(x))` (nonnegative for a complex `x`) and
    `Q.zero(x**y)` implies `Q.zero(x)` only for finite `x`, `y`
    (`2**(-oo)`, `oo**(-1)`). `ask(Q.real(Abs(x)))`, `ask(Q.real(re(x)))`
    without assumptions are now `None`: say `Q.complex(x)`;
  - `AccumBounds(-1, 3)**(-2)` is `AccumBounds(1/9, oo)`, not
    `AccumBounds(0, oo)` (a negative even power of bounds around 0);
  - `summation` and `Sum.doit` of a reversed infinite sum follow Karr's
    convention with the sign: `Sum(1/(x**2 + 1), (x, oo, 0))` is
    `1/2 - pi/(2*tanh(pi))` (it was the opposite), also in
    `eval_sum_residue` and the zeta sums;
  - `deltasummation`: the solution of the delta must lie on the lattice of
    the index, `Sum(KroneckerDelta(x, 1/2), (x, -oo, oo))` is 0 and the
    sum of `KroneckerDelta(x, y)` has `Contains(y, Integers)` in its
    condition when `y` is not known to be an integer;
  - `Subs(x, y, 2).subs(x, y)` renames the bound variable instead of
    letting it capture the new `y` (`doit` gave 2 instead of `y`);
  - `Floor(...).evalf()` and `Ceiling(...).evalf()` settle an argument next
    to an integer with more precision (up to 8192 bits) or by a proof:
    `Floor(log(8)/log(2) - exp(-1000)).evalf()` is 2, not 3;
  - `simplify` no longer gives the value 0 to `sign(u)*g` where `g` has a
    pole at `u = 0` (`sign(r + 3)/Abs(r + 3)**(3/5)` keeps its `sign`).
- Defects reported against SymPy (sympy/sympy#31017 and the solver items
  V235–V278 of sympy/sympy#31275) which the native code shared:
  - `core.gruntz` (`limit`): the limit of `log(n**a + n**b)/log(n)` at
    infinity for positive symbols `a`, `b` was `b` (it is `max(a, b)`),
    and `(exp(a*x) + exp(b*x))*exp(-b*x)` gave `1`: when the leading term
    in the most rapidly varying `w` depends on the sign of a symbolic
    exponent (`w + w**(a/b)`), the fallback series wrote `w**(a/b)` as a
    coefficient `exp(-a*x)`; `NotImplementedError` is raised now, as for
    `(n**a + n**b)/n**b` (#31017 W7).
  - `Pow._eval_nseries`, `Mul._eval_nseries`: `(x**a + 1).series(x, 0, 2)`
    for a positive symbol `a` was `1 + O(x**2)` and `(x**a).series(x)` was
    `O(x**6)` (SymPy 1.14 too): `x**a` is kept, and a product keeps the
    terms whose exponent is not known to reach the order.
  - `solvers.transcendental` (`solveset`, `assumptions.solve` over the
    reals): a relation with a negative power of a root included the zero
    of the radicand, `1/sqrt(x) > 1` was `[0, 1)` and
    `sqrt(x) + 1/x**(1/3) > 1` was `[0, oo)`; they are `(0, 1)` and
    `(0, oo)` (#31275 V252: the expected value of SymPy's XFAIL test is
    wrong in another way).
  - `solvers.recurr.rsolve_linear`: an initial value depending on the
    index (`{y(1): binomial(2*n + 1, 3)}`) was substituted for the
    constant, giving a sequence which does not satisfy the recurrence
    (SymPy's test pins that value, #31275 V255); `ValueError` now.

- The findings of sympy/sympy#31275 (V70-V111, `sympy.functions`) which
  the native ports shared with SymPy 1.14, each checked against mpmath
  (`test_sympy_issue_31275.py` in the tests of `functions.combinatorial`,
  `functions.elementary`, `functions.special` and `core`). The values now
  differ from SymPy's:
  - `rf(oo, -k)`, `ff(oo, -k)` (and at `-oo`) are `0`, not `oo` (V70);
    `rf(x, k).rewrite(binomial)`, `ff(x, k).rewrite(binomial)`,
    `catalan(n).rewrite(factorial)` and `.rewrite(binomial)` are guarded by
    `k >= 0` for an integer of unknown sign, where the bare formula is
    `nan` at the negative integers (V72, V74); `mobius(n**2)`,
    `mobius(n**(k + 1))` stay unevaluated for a positive integer `n`
    which may be 1, and `mobius(3*n)`, `mobius(6*p)` do too (SymPy
    multiplies the signs of the numeric factors and forgets the symbols)
    (V75).
  - `re(f(y)).diff(y)` for an imaginary `y` is `I*im(f'(y))` (the sign was
    wrong, and with it the derivatives of `Abs` and `arg`) (V76, V77);
    `atan2(0, x)` is `pi` on the negative imaginary axis, in the value and
    in `rewrite(atan)` (V85), and `atan2(y, -oo)` is `pi` for an imaginary
    `y` (V84); the leading terms of the inverse
    trigonometric and hyperbolic functions at a branch point reached as a
    limit (`acos(sin(x)/x)` is `sqrt(3)*sqrt(x**2)/3`, not `acos(1) = 0`;
    `acosh` and `asech` at 1 no longer go through the logarithmic form,
    which failed there) (V81, V82, V86, V87).
  - The series of `besselj`, `bessely`, `besseli`, `besselk` at 0: an
    argument which is not a monomial (`sin(x)`, `x + x**2`) is put into
    the series in the argument and expanded, where the truncated series
    of `z/2` under a negative or fractional power lost terms
    (`bessely(1, sin(x))` missed `x**3/(60*pi)`) (V88); for a monomial,
    the terms lost for a negative order, for a small `n`
    (`bessely(2, x)` to `O(x**2)` had no `-1/pi`) and for `besselk` of a
    noninteger order in `x**2`. The asymptotic series of `besseli` and
    `besselk` have the coefficients of DLMF 10.40.1-2 (`1 +- 1/(8*x) +
    9/(128*x**2) +- ...`; every coefficient after the first was wrong)
    (V89, V90). `jn(nu, z).rewrite(bessely)`, `jn.rewrite(yn)`,
    `yn.rewrite(jn)` and `hn1`, `hn2` to `jn`, `yn` only for an integer
    order (V91). `airybiprime(-oo)` and `digamma(-oo)`,
    `polygamma(0, -oo)` stay unevaluated (no limit) (V92, V103).
  - `beta(5, -3)` is `zoo` and `Beta(x, y).is_real` is no longer `True`
    at or possibly at a pole (V93); `erf2inv(x, oo)` stays unevaluated
    (V94); `Ei(2*log(x)).rewrite(li)` only for a real argument (V95);
    `conjugate(li(z))` is `li(conjugate(z))` only for a `z` known to be
    off the cut (V97); `li(z).series(z)` is the series in `log(z)` at 1
    only (expanded there), the Taylor series at the other finite points
    and the function itself at 0 (V98).
  - `hyper(...).radius_of_convergence` when a nonpositive integer
    numerator ends the series (`hyper((-1, 1, 2), (-4,), z)` is a
    polynomial: `oo`, not 0), with cases (`Piecewise`) for the integer
    parameters of unknown sign, and `convergence_statement` by those
    cases, simplified (V104, V105): the sums evaluated through a
    hypergeometric series state their condition in that form
    (`n > -1` for SymPy's `(n > 0) | ((n <= 0) & (n > -1))` in the sum of
    `binomial(n, i)`), and `Sum(x**i/factorial(i), (i, 0, n))` has the
    condition `n > -2` (SymPy's formula is `exp(x)` at `n = -2`, where
    the sum is 0); the leading term and the series of
    `SingularityFunction` at its point follow the side (V106).
  - `gegenbauer(n, a, -1)` for `re(a) > 1/2` is `zoo` for a noninteger
    order only (the value for a nonnegative integer one, unevaluated
    otherwise) (V107); `legendre`, `chebyshevt`, `chebyshevu`, `hermite`,
    `hermite_prob`, `laguerre` at `oo`, `-oo` evaluate for a positive
    order only (and `laguerre(n, oo)` for a positive integer), and
    `laguerre(-n, +-oo)` is not reflected into a product `exp(x)*...`
    (V108); `hermite_prob(n, 0)` is `2**(n/2)*sqrt(pi)/gamma((1 - n)/2)`
    (V110).
  - In the core: the series of a power whose base is replaced by its
    series (`1/Abs(sin(x))`, hence `(sin(x)**2)**(-1/2)` in any symbol)
    takes the base to the relative order needed (SymPy: `1/x + x/6 +
    x**3/36 + O(x**4)`, the coefficient is `7/360`); the leading term of
    a sum whose terms cancel to every order is 0 instead of a loop.
- Issue #72, the equations which are not polynomial in their leading
  derivative (`sympy_extras.solvers.lie` and its SymPy face): they were
  solved for it and the first root kept, so that `symmetries` returned the
  symmetries of one branch and `check_symmetry` accepted them (all nine
  quadratic generators, `y -> y + c` among them, for
  `(y*y' + x)*(y' - 1)/y'`, `(exp(y') - 1)*(exp(y') - y)` or
  `(sqrt(y') - 1)*(sqrt(y') - y)`). A denominator containing the leading
  derivative is now cleared (the numerator has the same invariance
  condition); an equation which is a polynomial in a root `y'**(1/L)` or
  in an exponential `exp(y'/L)` of it is written in a new symbol `w` and
  reduces the invariance conditions by pseudo-division as the polynomial
  ones, the remainder vanishing identically in `w` (and in `y'`) for every
  branch; any other one (`sin(y') - x`, `log(y') - y`) raises
  `NotImplementedError` instead of giving the symmetries of one branch.
  `leading_derivatives` no longer returns one root either: it raises
  `NotImplementedError` for an equation which is not linear in a highest
  derivative (`reduce_order` still reduces one branch, explicitly).
- The positive handler of `acos` (ported from SymPy, used by the core's
  `ask` and by `sympy_extras.assumptions`) answered True on the closed
  interval `[-1, 1]`, but `acos(1) = 0`:
  `ask(Q.positive(acos(x)), Q.nonpositive(x - 1) & Q.nonnegative(x + 1))`
  and `ask(acos(x) > 0, (x >= -1) & (x <= 1))` are now None (True on
  `[-1, 1)`, False at `x = 1` and where `acos(x)` is not real; SymPy 1.14
  has the same bug). The neighbouring handlers had the same
  kind of endpoint gap: `atan(x)` is positive for an infinite positive
  `x` (`atan(oo) = pi/2`, SymPy answers False), `asin(x)` is not positive
  at `x = 0` nor off `[-1, 1]`, `log(x)` is not positive at `x = 1`.
  New handlers: `atan(x)` is negative exactly when `x` is (extended)
  negative and real when `x` is extended real, so
  `ask(Eq(atan(1/x) + atan(x), pi/2), x < 0)` is False.
- `sympy_extras.matrices`, from the review of SymPy's matrices in
  sympy/sympy#30900 (the items we share; matrix and array expressions,
  the subject of most of it and of sympy/sympy#30902, do not exist
  here):
  - `matrix_power(M, n)` for an integer `n` is the product itself, the
    power of the inverse for a negative `n`, and raises `ValueError` for
    a singular matrix: `matrix_power([[0, 0], [0, 1]], -1)` was a matrix
    of `zoo` and `nan` (M1-3), and `matrix_power([[1, 2], [3, 4]], -2)`
    came out in nested radicals instead of `[[11/2, -5/2], [-15/4,
    7/4]]`.
  - `matrix_power` with a symbolic exponent and the eigenvalue zero:
    `matrix_power(zeros(2, 2), n)` and `matrix_power([[0, 1], [0, 0]],
    n)` had `nan` and `zoo` entries (the derivative `n*x**n/x` evaluated
    at 0, and zero components multiplied by it); they are `0**n*eye(2)`
    and `[[0**n, n*0**(n - 1)], [0, 0**n]]`.
  - `matrix_function(M, f, x)` raises `ValueError` when `f` or a
    derivative it needs is not finite at an eigenvalue (`1/x` for a
    singular matrix, `sqrt(x)` for a nilpotent block) instead of
    returning `zoo`/`nan` entries; the square root of the zero matrix is
    the zero matrix.
  - `pseudoinverse` (`M.pinv()`) and `singular_values` use the conjugate
    transpose for matrices with `I` (the slip of M2-2/M2-5 in SymPy):
    `pseudoinverse([[1], [2*I]])` was `[[-1/3, -2*I/3]]` (it is `[[1/5,
    -2*I/5]]`), `pseudoinverse([[1, I], [I, -1]])` raised "singular",
    `singular_values([[1, I], [0, 1]])` raised `TypeError`. New
    `linalg.conjugate_transpose` (`equations.adjoint` is the same
    function).
  - `singular_values` and `svd` no longer raise `TypeError: cannot
    convert the complex number ...` when the squares of the singular
    values are the real roots of a cubic or quartic written through
    complex radicals (`[[-2, 1, 3], [3, 3, -3], [-1, -3, 0]]`, M2-10;
    4 x 4 matrices in `svd`): the order is taken from the real parts,
    and `singular_values` of a matrix of rationals writes the three
    real roots of a cubic in trigonometric form, as `svd` does.
  - `ExprMatrix` checks its data: a negative shape (`ExprMatrix(-1, -1,
    [1])` was accepted), `with_entry(i, j, v)` and `row(i)` out of range
    (they wrote or read another row: `with_entry(0, 2, v)` on a 2 x 2
    matrix changed the entry `(1, 0)`) raise `ValueError`/`IndexError`.

- `sympy_extras.core.printing` (review of the string printers against
  sympy/sympy#30844): a power printed as a quotient (`1/x`, `1/sqrt(x)`)
  has the precedence of a product, so that an unevaluated `1/(1/x)` is
  no longer printed `1/1/x` (which reads as `1/x`), `x/(1/y)` no longer
  `x/1/y`, and `(1/x)**2`, `1/(1/sqrt(x))` keep their parentheses.
  `srepr` prints the exclusions of a `Wild` and the assumptions of an
  undefined function (`Function('f', real=True)(Symbol('x'))`), which it
  dropped.
- `sympy_extras.core.parsing.parse`: `Mod(x, 3)` is the modulo (it was
  read as an undefined function named `Mod`, so that a printed `Mod` did
  not read back); with `evaluate=False`, `sqrt`, `cbrt` and `root` build
  the unevaluated power (`sqrt(4)` stayed `2`). The names which SymPy
  calls and the parser has not (`Eq(x, y)`, `Derivative(f(x), x)`,
  `O(x)`, `S(1)`, `Float(1.5)`, `diff(x**2, x)`, ...: the list
  `sympy_extras.core._foreign_names`) and the names `true`, `false`,
  `Reals`, ... are `ParseUnsupported` instead of undefined functions and
  symbols of those names: `sympify('Eq(x, y)')` was `Function('Eq')(x,
  y)` and is now the equation, read by the bridge (a `SympifyError`
  without one), so that the printed relations, Booleans, derivatives and
  order terms read back. **Changed behaviour**: `sympify('N(t)')` follows
  SymPy (`t`) instead of giving an undefined function `N`.
- `sympy_extras.core.pow`: the power of an unevaluated product with a
  zero coefficient lost the zero (`pow(Mul(0, 3), 1/2)` was `sqrt(3)`);
  it stays unevaluated.
- `sympy_extras.assumptions.solve` over the reals drops a candidate which
  is real only where its imaginary part vanishes when the condition fails
  there: the zeros `-I*y, I*y` of `x**2 + y**2` on `(p, q)` for `p > 0`
  (real at `y = 0` only, where they are 0), which stayed undecided once
  `Q.real(I*y)` was no longer `False` for a real `y`; the definite
  integral of `x/(x**2 + y**2)` over `(p, q)` evaluates again.

- Issue #71: `solvers.lie` (and the face `lie_sympy`) lost the dependent
  variable inside an unevaluated derivative of an expression,
  `u_t - Derivative(u**2*u_x, x)`: `JetSpace.to_jet` replaced `u` by a
  symbol inside it, so that the term vanished, `symmetries` returned
  non-symmetries and `check_symmetry` accepted them (`u -> u + c`).
  `to_jet` now evaluates the derivatives of expressions other than the
  dependent variables first.
- Issue #72: for an equation which is a polynomial of degree at least two
  in its leading derivative (`y*y'**2 - (y - x)*y' - x`, the union of two
  families), `symmetries`, `check_symmetry`, `infinitesimal_condition`,
  `determining_system` and `symmetry_janet_basis` substituted one root
  only and returned the symmetries of one branch (and `nan` components
  for some cubics). The invariance condition is now the pseudo-remainder
  of `pr X(F)` modulo `F` in the leading derivative, which vanishes when
  `F` divides `pr X(F)`: all the branches count. `leading_derivatives`
  still returns one root.
- Issue #74, six findings in the assumptions (`sympy_extras.assumptions`,
  the native modules and their SymPy faces):
  - a time-limited step no longer raises `AttributeError` on SymPy master,
    which dropped `manualintegrate._integral_cache`: `_timeout`
    clears and repairs the tables of `manualintegrate` only when the
    module has them;
  - `ask` asks the predicates of a whole Boolean combination when its
    atoms alone do not decide it: `element(x, Reals) | ~element(x,
    Reals)` is `True`, and so is `Eq(x, 0) | Eq(y, 0)` under `Eq(x*y, 0)`
    with complex `x`, `y`;
  - the native facts of a product (`satask`, ported from SymPy's
    `sathandlers`) require the other factors to be nonzero before one
    imaginary, irrational or non-rational factor makes the product
    imaginary, irrational or not an integer: `Q.zero(x*y)` was
    inconsistent with `~Q.real(x)`, and `ask(element(x, Reals), Eq(x*y,
    0))` was `True` (SymPy 1.14 has the same bug);
  - `ask` of the SymPy face returns `None` for a statement about a
    matrix (`Gt(X, 3, evaluate=False)` with a `MatrixSymbol`), which
    raised `TypeError`;
  - a real number is finite in `ask`: `1/x`, `x**-2`, `tan(x)` and
    `Abs(1/x)` are real for real `x` only where they have no pole (the
    base nonzero, `cos(x) != 0`, the argument of `Abs` finite), and a
    symbol which is only `extended_real` is not known to be real;
  - an inequality makes real the variables it contains algebraically,
    not those met only inside `re`, `im`, `Abs`, `arg` or `conjugate`:
    `re(z)*im(z) > pi/2` made `z` real, and `log(exp(z**2)) = z**2` was
    true under it (`z = 2 + I` is a counterexample); `Abs(z) < 1` no
    longer makes `z` real either.
  - `ask` decides `Eq` and `Ne` between expressions of complex variables
    by their real and imaginary parts (`as_real_imag`) in real variables
    standing for `re(z)`, `im(z)` and `Abs(z)`, with `arg` and `atan2`
    variables in `(-pi, pi]` and `pi` between rational bounds, under the
    facts translated alike; and `Q.real(e)` is `False` when the
    imaginary part of `e` is not zero there. `log(exp(z**2)) = z**2` is
    now `False` under `re(z)*im(z) > pi/2` (it was `None`), and so is
    `Q.real(z)`, consistent with `Eq(im(z), 0)`. The step runs only for a
    variable whose parts are finite (`z` finite, or `re(z)` and `im(z)`,
    or `Abs(z)`, in an inequality of the facts).

- Bugs of SymPy recorded on issue #25 which the native ports had too:
  - the numerical facts of a number (`is_real`, `is_imaginary`, the
    sign) of a function of a rounding error: `sqrt(z)` of a sum `z`
    which is exactly zero (`-sqrt(3) - sqrt(2) + sqrt(2*sqrt(6) + 5)`)
    was imaginary because the noise of `z` is negative at both
    precisions, and `sqrt(z) - 2`, which is `-2`, neither positive,
    negative, zero nor real. The values at 53 and 160 bits must now
    agree, not only their signs; such facts are unknown.
  - `ConditionSet.subs` (and the evaluating `xreplace`) substitutes in the
    condition first: a value which makes it false gives the empty set,
    also when it makes the base set invalid (`ConditionSet(x, a >= 0,
    Interval(-sqrt(a), sqrt(a)))` at `a = -1` raised `ValueError`); a
    bound symbol is not replaced by a value.
  - `MeijerG` nodes are rebuilt by `xreplace` (`TypeError` before), which
    `is_constant` of `x**2*meijerg(..., x**-2)*besselj(0, x)` needs.
  - `gammasimp` and `combsimp` merge gamma functions whose arguments
    differ by an integer with a fractional shift: `gamma(n + 3/2)/gamma(n +
    1/2)` is `n + 1/2` (SymPy leaves it), when that leaves fewer gamma
    functions.
- SymPy bugs of issue #25 present in the native ports:
  - `product` of a polynomial of which `roots` finds only some roots
    took the product of the whole polynomial again (SymPy's
    `Product._eval_product` divides by `prod((n - r)**m)`, a constant in
    `k`): `product(k**5 - k - 1, (k, 1, n))` recursed without end and
    `product(k*(k**5 - k - 1), (k, 1, n))` was wrong (SymPy fails with an
    `AttributeError`). The remaining factor is the monic cofactor of the
    roots found (`factorial(n)*Product(k**5 - k - 1, (k, 1, n))`), and the
    product stays unevaluated when no root is found;
  - `hyperexpand` of a Meijer G-function with `delta = 0` at `z = 1`
    tests `re(nu) < -1` (SymPy's test is always true), so that the
    divergent `meijerg(((), (1/2,)), ((0,), ()), 1)` is no longer `0`;
  - `ask` answered `False` to `Q.real(x*y)` under `Q.real(x) &
    Q.imaginary(y)` (and `True` to `Q.imaginary(x*y)`, `False` to
    `Q.integer(x*y)` or `Q.rational(x*y)` under `Q.integer(x) &
    Q.irrational(y)`), ignoring that `x = 0` gives `0`: the handlers of
    `Mul` and the facts of the SAT step ask whether a factor is zero;
  - `piecewise` dropped a true unevaluated relation between numbers:
    `piecewise((n, Eq(1, 1)), (5, True))` with the unevaluating `Eq` was
    `5` (SymPy's `_canonical_coeff` divides by `0`), it is `n`.
- Issue #75, three wrong or missing results of the native core:
  - the native `Sum.doit` of a Gosper-summable term lost the isolated
    values of the parameters at which the Gosper certificate has a pole:
    `Sum((-1)**j*(k - 2*j)**3*binomial(k, j), (j, 0, k))` was `0` (SymPy
    gives `0` too), it is `Piecewise((2, Eq(k, 1)), (48, Eq(k, 3)), (0,
    True))`. The poles of the certificate in the parameters get cases, the
    sum computed again there (`summations._certificate_cases`), and the
    cases of the terms of an expanded summand are merged into one
    `Piecewise` (`_merge_point_cases`); `gosper.gosper_definite` is the
    definite step of `gosper_sum` on a given certificate;
  - `Expr.coeff` is SymPy's (ported): the factors of `x` are matched as
    a set, so `(I*pi/3).coeff(I*pi)` is `1/3` (it was `0`), `coeff(-1)`,
    `coeff(1)`, products, `n = 0` with a sum and the noncommutative
    `right=` work as in SymPy;
  - the native `mod` reduces numbers by the floor of their ratio
    (SymPy's "by ratio" and "by difference" steps): `mod(3/10, pi)` is
    `3/10`, `mod(-1, sqrt(2))` is `sqrt(2) - 1`; the hidden zeros of the
    ratio are proved first (`_numeric.reliable_form`), the floor is taken
    at two precisions, a ratio too close to an integer is reduced to `0`
    only when proved an integer (the new `_numeric.proved_zero`); the
    signs of symbolic arguments decide `mod(p, p + 1) = p` for a positive
    `p`. Nested moduli collapse for any moduli (`Mod(Mod(x, pi), pi)` is
    `Mod(x, pi)`). Where SymPy differs: `mod(3*I, 2*I)` is `I` (SymPy's
    sign correction gives the unreduced `3*I`).
- The case `a = b` of `sin(a*x)*sin(b*x)` over `(0, pi)` was missing
  under some hash seeds: the antiderivative `x/2 - Piecewise((x, Eq(b, 0)),
  ...)/2` of `sin(b*x)**2` had no branch selected for a plain `b`, and the
  methods spent 5 s on the Mellin route of its quarter periods, beyond the
  budget of the special values. The quick antiderivative route of
  `definite_integral` takes the generic branch of an antiderivative whose
  cases are isolated values of the parameters (new
  `integrals.antiderivative.generic_antiderivative`), the driver writing
  the cases of the integral itself: 0.8 s instead of 5.
- The core matcher matches a product or sum pattern with a wild bound
  already: `match(z, p*z**q, {p: 1})` gave `None` (the bound value was
  looked for among the factors). `meijerint` no longer matches its table
  factor by factor (`_match` removed).
- The core `limit` of a step function away from its jump: `Heaviside(x -
  1)` and `E*Heaviside(x - 1)` at `0+` did not finish (gruntz expanded the
  step, whose Taylor terms at `-1` are all zero, ever further; SymPy 1.14
  hangs as well). `Heaviside(u)` is replaced by 0 or 1 by the sign of the
  limit of `u`, as `sign` is. The endpoint values of the definite last
  method no longer refuse the antiderivatives with steps.
- Core nodes survive pickling: the singletons (`true`, `false`, `oo`,
  `zoo`, `nan`, `pi`, `E`, `I`, ...) are unpickled as themselves, so that
  the last pair of an unpickled `Piecewise` is again the default one
  (`cond is true` failed on it), and the hash is computed again in the
  process which unpickles a node (it kept the hash of the pickling
  process, wrong under another `PYTHONHASHSEED`). New
  `core.basic.register_singleton`.
- The native `Ei` of a positive number times `polar_lift(-1)` evaluates
  above the cut, `Ei(-x) + I*pi` (SymPy's `Ei._eval_evalf`); it gave
  `Ei(-x)`. `exp_polar` of a real number is positive (`exp_polar(0)`
  was not known positive).
- `polys.regularchains_sympy.solutions.exact_solutions` with `real=True`
  returned the complex points whose coordinate is a root times an integer
  basis (`4*CRootOf(x**2 - x + 1, 0)` for `y**3 + 64`, taken for a real
  root).

- The native `solve` (`sympy_extras.assumptions.solve`) kept the
  solutions contradicting the flags of the unknown: `pi*k = 1` gave
  `{1/pi}` for `k = Symbol('k', integer=True)`, `p**2 = 4` gave `{-2, 2}`
  for a positive `p`. As SymPy's `solve` does with `check_assumptions`,
  the finitely many solutions (points of a system included) at which the
  native `ask` finds a flag false are now dropped, the undecided ones
  kept; the workaround in `concrete.delta._finite_solutions` is gone.
- `solvers.linsolve.solve_one` gave `[1/2]` for `2*j - 1` with an integer
  `j`, where SymPy's `solve` gives `[]`: a root for which the core's
  `check_assumptions` is `False` is dropped.
- `concrete.summations` reached SymPy's `eval_sum_residue` through
  `getattr(importlib.import_module(...))`, which AGENTS.md forbids: a
  typed wrapper with an explicit import replaces it, and the unused copy
  of the helper in `concrete.products` is removed.
- `abel_ode` returned the relation `0 = C1 - 11**(2/3)*log(x)/9`, with
  no `y` in it, for the Abel equation of the second kind `y y' = y + x`:
  the separable class of the transformed equation was not checked. The
  relation is now checked on the transformed equation, and a relation
  without the unknown is never taken for a solution (`dsolve_first_order`
  goes on to the Prelle–Singer first integral).

- `rsolve_linear` with initial values did not return on a recurrence
  whose characteristic polynomial is an irreducible cubic (the
  tribonacci numbers): the zero test of the linear system for the
  constants computed the minimal polynomial of every entry, by
  resultants on Cardano's formulas. A number which is not small at 120
  digits is now known not to be zero; the minimal polynomial only proves
  the zeros.

## 0.0.3 - 2026-10-06

### Added

- `sympy_extras.solvers.darboux`: Darboux polynomials and the
  Prelle–Singer procedure for first order equations `y' = P(x, y)/Q(x,
  y)` with polynomial `P` and `Q`, which SymPy's `dsolve` does not have.
  `darboux_polynomials` finds the irreducible Darboux polynomials of the
  field `Q d/dx + P d/dy` up to a degree bound with their cofactors (the
  highest degree part from the factors of `x P_d - y Q_d`, the charts of
  the forms when that vanishes, the rest by linear propagation and a
  parametric Gaussian elimination with case splits on the pivots, the
  parameters being the smaller of the two blocks of unknowns left, the
  cofactor's or the polynomial's, whose leaves are zero-dimensional
  systems solved for their points in the coefficient field),
  `exponential_factors`
  the factors `exp(A/B)` with `B` a product of Darboux polynomials,
  `darboux_integrating_factor` a product of their powers with `R (Q dy -
  P dx)` exact, `darboux_first_integral` a first integral (a vanishing
  combination of the cofactors, else the quadrature of the integrating
  factor, checked by `D I = 0`), and `prelle_singer` the solution,
  explicit when the first integral is rational in `y` with one root
  (`Eq(y(x), C1*x + 1/(2*x))`), else implicit, `Eq(I(x, y), C1)`, which
  `dsolve_first_order` tries after the Riccati, Abel and Chini classes
  (and `solve_ode` tries `dsolve_first_order` for a first order
  equation `dsolve` does not solve, before the symmetry method). The
  degree bound is raised one by one and the search stops at the
  first degree with a first integral; the coefficients may lie in an
  algebraic extension (`extension=`, and over the rationals the search
  is repeated over the roots of an irreducible quadratic factor of `x
  P_d - y Q_d` when nothing is found) or contain parameters; rational first integrals come out as rational
  functions, elementary ones with logarithms and arctangents (the
  quadrature is done with real symbols, and every antiderivative is
  checked by differentiation: SymPy's `integrate(a/(a*y**2 - b), y)` is
  `0` for real `a`, `b`, `y`, issue #25), Liouvillian ones through `erf`
  and the like. Lotka–Volterra's `x - log(x) + y - log(y)`, the
  pencil `(x**2 + y)/(y**2 + x)` from its reducible members, `y' = (x +
  y)/(x - y)` through `x**2 + y**2`, the linear equation `y' = x y + 1`
  through the factor `exp(-x**2/2)`.

- The remaining summation functions give the isolated values of the
  parameters their own cases, as `karr_sum`, `summation` and
  `definite_sum` do: `zeilberger_sum` (`Piecewise((n + 1, Eq(y, 1)),
  ((y**(n + 1) - 1)/(y - 1), True))` for `y**k`), `rational_sum` (`a =
  b` for `1/((k + a)*(k + b))`, where the poles merge), `qgosper_sum` and
  `qgosper_term` (`q = 1` and `q = -1` for `q**(2*k)`, where the
  q-analogue is an ordinary sum, computed by `summation` and
  `karr_term`), `karr_term` and the indefinite `karr_sum` (`k` at
  `y = 1` for `y**k`), and `dirichlet_series` (`log(2)` at `s = 1` for
  the alternating series, where `(1 - 2**(1 - s))*zeta(s)` is `0*zoo`;
  points outside the region of convergence get none). All of them, and
  `karr_sum`, `summation` and `definite_sum`, take `special_values=True`;
  the inner sums of the package pass `False`. A point where the summand
  has a pole at an integer of the range (`a = 0` for `1/((k + a)*(k +
  b))` from `k = 0`) gets no case; a summand with powers of zero at the
  point (`binomial(n, k)*y**k/(k + 1)` at `y = 0`) is summed by their
  values; each case is compared, with the numerical checks of the
  settings, with the sum computed term by term (an antidifference with
  its summand) through `reliable_value`, and left out when it disagrees.
  The recurrences and certificates (`zeilberger`, `qzeilberger`,
  `creative_telescoping`, the recurrence of `zeilberger_sum`) and
  `abramov_decomposition` are identities in the parameters and get no
  cases. `QPochhammer(0, q, k)` is `1`.

- The ODE solvers give the isolated values of the parameters their own
  cases, as the integrals and the sums do (the maintainer's decision of
  2026-09-27): `solve_ode`, `dsolve_lie`, `dsolve_first_order`,
  `riccati_ode`, `dsolve_second_order`, `dsolve_linear` and
  `dsolve_kovacic` take `special_values=True`. A general solution gets
  a case, first, at the points where it is undefined
  (`solve_ode(y' - k*y - exp(x))` has `(C1 + x)*exp(x)` at `k = 1`, the
  resonance) and at those where it is defined but no longer general: the
  zeros of the Jacobian determinant of `(y, ..., y^(m-1))` with respect
  to the constants, the Wronskian of the fundamental system for a linear
  equation, which vanishes where characteristic or indicial roots
  coincide (`C1*exp(a*x) + C2*exp(b*x)` at `a = b`, `y'' + k**2*y =
  sin(x)` at `k = 0`, the Euler equation `x**2*y'' + a*x*y' + 4*y = 0` at
  `a = -3` and `a = 5`, the Riccati solution through it losing its
  constant). The equation is solved again at each point and the solution
  checked by substitution (symbolically, else at sample points through
  `reliable_value`) and for generality; points where the order drops get
  no case. `dsolve_linear` and `dsolve_kovacic` return each function as
  a `Piecewise` of the `i`-th solutions at the points. The mechanism is
  `sympy_extras.solvers._special_values`, on a new `degenerate` hook of
  `with_special_values`; the zeros of a factor under nested powers
  (`sqrt((a - b)**2)`) are now found there too.

- The binomial differentials `x**m*(a + b*x**n)**p` whose integral is
  not elementary get a closed form: `indefinite_integral(sqrt(1 + x**3), x)`
  is `x*hyper((-1/2, 1/3), (4/3,), -x**3)`, and
  `sqrt(t**7/(1 - 5*t**2))`, which it returned unevaluated, is
  `f*2*t*sqrt(1 - 5*t**2)*hyper((1/2, 9/4), (13/4,), 5*t**2)/9` with a
  real case in `1/(5*t**2)` for `t < -1/sqrt(5)`, where `f` is real on
  the cut of `2F1`. The new `binomial_exponents` recognises the
  integrand up to a locally constant factor, powers of products and
  quotients of `x` and the binomial nested in any way (the split
  `t**(7/2)*(1 - 5*t**2)**(-1/2)` differs from `f` by a sign for
  `t < -1/sqrt(5)`), and the antiderivative, written `f*H`, holds for
  every branch; `chebyshev_elementary` is Chebyshev's criterion, which
  gates the new method (tried right after Trager's algorithm, so that it
  never preempts an elementary answer) and now settles
  `is_nonelementary_algebraic` for these integrands both ways (it
  answered `None` for `sqrt(t**7/(1 - 5*t**2))`, of genus one, and for
  `sqrt(x)/(1 + x**(1/3))`). The definite integrator's antiderivative
  route tries the method too.

- The non-elementary binomial differentials with parameters in their
  coefficients integrate too: `sqrt(t**7/(a - b*t**2))`,
  `sqrt(1 + c*x**3)` and `x**(1/3)*sqrt(a + x**2)`, left unevaluated
  (`binomial_exponents` took numbers only), get the hypergeometric form
  in `z = -b*x**n/a` and the real case in `1/z` under the condition
  `z > 1` itself (`b*t**2/a > 1`), which covers every sign of the
  parameters; each case is `f` times a function real there (checked
  for all signs on every real interval, and for complex values). The
  value `a = 0`, where `z` is undefined and the integrand a monomial,
  gets its own case through the special values; at `b = 0` the generic
  form holds. The exponents must still be rational numbers, and the
  cases with parameters are not joined at `z = 1`.
- `definite_integral(sqrt(t**7/(1 - 5*t**2)), (t, -1, -1/2))` stayed
  unevaluated: the driver split the powers into their factors and
  mapped the range to `(0, 1)` before its antiderivative route, which
  then saw no binomial differential. A proven non-elementary binomial
  differential over a finite range is now integrated first, on the
  integrand as given (after the table and the elliptic forms), with
  the range cut where `z = 1` so that one case of the antiderivative
  holds on each piece: `(x*(1 - x**2)**2)**(1/4)` over `(0, 2)` and
  `(1/2, 3)`, `(x**2 - 4)**(-5/4)` over `(3, 10)`, `sqrt(x - x**3)` over
  `(-3, -1)` and `sqrt(x**3/(5*x**2 - 1))` over `(1, 3)`, all unevaluated
  before, agree with mpmath's quadrature and Mathematica's `NIntegrate`.

- Results with parameters carry their own cases for the isolated values
  of the parameters at which the generic closed form is undefined (a
  maintainer's decision: the package left them out until now). A new
  internal module, `sympy_extras._special_values`, finds the candidates
  (zeros of denominators, of the arguments of logarithms, `s = 1` for
  `zeta(s)`) described by equations `Eq(p, v)` in one parameter each,
  keeps those at which the branch taken is undefined (or is the
  unevaluated fallback between cases, when the problem there has a
  finite value: `1/x` over `(p, q)` gets no case `p = 0`, on the
  boundary of the divergence), solves the problem again at each
  point and flattens the nested cases of several parameters, the most
  specific first. `definite_integral` returns
  `Piecewise((2, Eq(y, 1)), ((y**2 - 1)/log(y), True))` for `y**x` over
  `(0, 2)` and `Piecewise((1, Eq(k, 0)), ((exp(k) - 1)/k, True))` for
  `exp(k*x)` over `(0, 1)`; the value at the point is computed, not taken
  as a limit (`k/(k**2 + x**2)` over `(0, 1)` is `0` at `k = 0`, between
  the limits `pi/2` and `-pi/2`), with the limit as a fallback when the
  quadrature confirms it; `log(Abs(x - c))` over `(0, 1)`, unevaluated at
  `c = 0` and `c = 1` between its cases, is `-1` there. `indefinite_integral`
  writes the cases as SymPy's `integrate` does (`Piecewise((exp(k*x)/k,
  Ne(k, 0)), (x, True))`), and `karr_sum`, `summation` and
  `definite_sum` get them for the parameters of the summand
  (`Piecewise((n + 1, Eq(y, 1)), ((y*y**n - 1)/(y - 1), True))`). The new
  keyword `special_values=False` of `definite_integral` and
  `indefinite_integral` turns the cases off; the region integrals turn
  them off for their inner integrals. `verify_numerically` checks the
  branches of isolated values (`Eq(y, 1)`) by substituting the point into
  the value and the integrand, which the samples of the regions of the
  branches never reach (a wrong value of `sin(a*x)*sin(b*x)` at `a = b =
  0` passed the check before). A point where the problem itself is not
  defined gets no case (`sympy_extras._special_values.defined_problem`:
  `nan` or `zoo` in the integrand there, an unevaluated `0**e`, as
  `a**(b*z)` at `a = 0`, or a `DiracDelta` of a constant), and
  `indefinite_integral` gives no case for a point whose antiderivative is
  not found (`keep_unevaluated=False`): `a**(b*z)/z` is `Ei(b*z*log(a))`,
  not `Piecewise((Ei(b*z*log(a)), Ne(a, 0)), (Integral(0**(b*z)/z, z),
  True))`. The cases have a budget of their own (a tenth of
  `settings.timeout`, at most half of what is left of an enclosing time
  limit, read by the new `sympy_extras._timeout.remaining_time`), and
  candidates which are a parameter or linear in the parameters are not
  factored: with the whole time limit of the settings for the points,
  a hundred antiderivatives of the census were lost to unevaluated
  cases and to the time limit (`e**(1/x)/x**3` came back with an
  unevaluated case at `e = 1` after twenty seconds).

- Linear systems `Y' = A Y + b` with rational function coefficients
  (sympy-extras#24), in `sympy_extras.solvers.linear_systems`.
  `dsolve_system(A, x, b=None)` returns a `LinearSystemSolution`: a
  fundamental matrix, a particular solution and a `complete` flag
  (`True` when every solution is `fundamental * C + particular`, `None`
  when fewer than `n` independent solutions were found). The system is
  reduced to a scalar equation by a cyclic vector (`cyclic_reduction`,
  `CyclicReduction`: the unit vectors, then seeded random vectors with
  constant and polynomial entries, each checked, after Katz and
  Churchill–Kovacic), whose solutions, found by `dsolve_linear`'s solvers
  and so by Beke's factorisation for the order three and more, map back
  to the system; SymPy's `linodesolve` is tried when they fall short.
  `rational_system_solutions` is now Barkatou's direct method: pole
  bounds from the negative integer eigenvalues of the residues at the
  simple poles (through a resultant at irrational poles), no rational
  solution when the leading matrix at a higher order pole or at
  infinity is invertible, the scalar equation's bounds otherwise, and a
  linear system for the numerators; the rational particular solutions
  of inhomogeneous systems come from the augmented system.
  `hyperexponential_system_solutions` maps the hyperexponential
  solutions of the scalar equation. Inhomogeneous systems are solved by
  variation of constants with Cramer's rule and Liouville's formula.
  `dsolve_linear_system` now returns the columns of `dsolve_system`.
  Verified by substitution on textbook systems, systems whose scalar
  equation has order three and four (one through the factorisation into
  three factors), and seeded random gauge transformations `Y = P Z` of
  known systems, against the elimination method for the rational
  solutions.

- Definite summation by creative telescoping in ΠΣ-fields (sympy-extras#3),
  in the new module `sympy_extras.concrete.creative`, following Schneider
  (*Symbolic summation assists combinatorics*, 2007; *A refined difference
  field theory for symbolic summation*, 2008) and Zeilberger (1991).
  `creative_telescoping(f, k, n, order=4)` writes the shifts `f(n + i, k)`
  in one ΠΣ-field of `k` over `Q(n)` (the hypergeometric part of the
  summand as a Π-extension, harmonic numbers and nested sums as
  Σ-extensions) and finds with Karr's parameterized telescoping the
  polynomials `c_i(n)` and the certificate `g` of
  `sum_i c_i(n) f(n + i, k) = g(n, k + 1) - g(n, k)`, for the least order
  (`CreativeTelescoper`, with `recurrence()` and an exact `check()`).
  `definite_sum(f, (k, a, b))` for limits `m*n + s` sums the relation over
  the range common to the shifted sums, moves its ends past the poles of
  the certificate and adds the terms left out, solves the recurrence in
  d'Alembertian terms (a hypergeometric solution from `rsolve_hyper`
  reduces the order; first order recurrences by a product and a sum,
  evaluated by Karr's algorithm or left unevaluated), splits recurrences
  in steps of `d > 1` into residue classes of `n`, fixes the constants
  from the directly computed sum and checks the closed form against it at
  further `n` (exactly or with `reliable_value`), with a `Piecewise` for
  the small `n` where it fails. `sum binomial(n, k) H_k = 2**n (H_n -
  sum_{j<=n} 1/(j 2**j))`, `sum binomial(n, k)**2 H_k = binomial(2n, n)
  (2 H_n - H_{2n})`, `sum H_k/(n + 1 - k) = H_{n+1}**2 - H_{n+1}^(2)` and
  Paule and Schneider's `sum (1 + 3 (n - 2k) H_k) binomial(n, k)**3 =
  (-1)**n` are found. `summation` tries it when Karr's algorithm fails on
  a summand depending on a limit.

- Real solutions of zero-dimensional polynomial systems counted without
  solving them (sympy-extras#16): `count_real_solutions`,
  `count_complex_solutions`, `tarski_query`, `real_sign_counts`,
  `sign_determination`, `hermite_matrix` and `decide_zero_dimensional` in
  the new module `sympy_extras.polys.hermite`. The signature of Hermite's
  quadratic form `Tr(g*p*q)` on the quotient algebra counts the distinct
  real solutions with `g > 0` minus those with `g < 0`
  (Pedersen–Roy–Szpirglas), computed exactly over the rationals by
  Lagrange's reduction; several polynomials go through the sign
  determination of Ben-Or, Kozen and Reif (Basu–Pollack–Roy, Algorithm
  10.11). `satisfiable` (and so `tautology`) now proves that a
  conjunction whose equations have finitely many complex solutions has no
  real solution this way before building a cylindrical algebraic
  decomposition (15 times faster on `x**2 + y**2 + z**2 = 3, xy + yz + zx
  = 3, xyz = 1, x > y`). Checked against the cells of the CAD on random
  systems, against SymPy's real roots in one variable and through the
  shape lemma in three.
- Factorisation of linear ordinary differential operators with rational
  function coefficients (sympy-extras#24), in the new module
  `sympy_extras.solvers.factorization`. `LinearOperator` is now an element
  of the Ore ring `Q(x)[D]`: composition (`*`), `+`, `-`, `right_divmod`
  (Euclidean division on the right), `adjoint`, `exterior_power` and
  `symmetric_power` (the associated operators, in scalar form through a
  cyclic vector), `monic`, `primitive`, and `gcrd` and `lclm` in
  `linear_ode`. `right_factor(L, k)` finds a right factor of any order
  by Beke's algorithm (Beke 1894, in the form of Schwarz 1989 and
  Bronstein 1994): the Wronskian minors of the solutions of a factor are
  a hyperexponential solution of the `k`-th associated equation, the
  coefficients of the factor are their ratios, and when several
  hyperexponential solutions differ by rational factors the
  Grassmann–Plücker relations select the decomposable combinations;
  every candidate is checked by an exact right division.
  `left_factor` takes the adjoint, and `factor_operator` returns an
  `OperatorFactorization` (unit and monic factors, whose product is the
  operator exactly) with each factor marked irreducible when every
  search was exhaustive: `hyperexponential_search` (new) says when the
  hyperexponential solutions may be incomplete (irregular finite
  singular points, irrational exponents, conjugate singular points with
  exponents of different classes), and Kovacic's algorithm decides
  second order factors. `dsolve_linear` solves equations of order three
  and more through the factors: the solutions of the right factor, then
  for each solution of the left factor a solution of the inhomogeneous
  right factor by variation of parameters (`variation_of_parameters`,
  `solve_factored`), with the Wronskian from Abel's identity and the
  integrals left unevaluated when SymPy cannot do them. On 28 linear
  equations of order 3 to 7 (products of Airy, Bessel, Whittaker,
  Euler and first order operators, the symmetric square of Airy's
  operator, and the three homogeneous ones of order three and more of
  the Postel–Zimmermann collection) the number with a full basis went
  from 9 to 25 (the other three have an irreducible third order
  factor), every solution verified by substitution
  and the Wronskians nonzero. The hyperexponential ansatz takes one
  exponent per class modulo the integers at each singular point and
  skips the combinations the exponents at infinity exclude.

- Primary decomposition of polynomial ideals over the rationals in any
  dimension (sympy-extras#11): `primary_decomposition`,
  `associated_primes` (the embedded primes included), `is_primary` and
  `independent_set` in `sympy_extras.polys.idealdecomposition`, and the
  `Ideal` methods `primary_decomposition()`, `associated_primes()` and
  `is_primary()`. The reduction of Gianni, Trager and Zacharias: a maximal
  independent set `u`, the contraction of the extension to `Q(u)[x]` as a
  saturation by the leading coefficients of a Gröbner basis for a block
  order, and the recursion on `I + (h**m)`; the contraction is split by
  separators between its minimal primes, as in Shimoyama and Yokoyama's
  algorithm, and the components are made irredundant.
  `(x**2, x*y)` is `(x) ∩ (x**2, y)`, and the square of the prime of the
  monomial curve `(t**3, t**4, t**5)` has an embedded component at the
  origin. Checked by intersection, radicals, saturations outside each
  prime, irredundancy and the minimal primes, on textbook examples and
  random intersections of ideals which are primary by construction.
- `separating_forms` in `sympy_extras.polys.ideals`: linear forms with
  small integer coefficients by increasing height, up to a height at which
  one of them separates any given number of points (Schwartz–Zippel);
  `is_maximal` and the minimal primes search them, instead of the forms
  `x1 + t*x2 + t**2*x3 + ...`, whose coefficients grow as powers.

- `definite_integral` returns the conditions under which its value holds
  when the endpoints, or the positions of the singularities and kinks of
  the integrand, depend on parameters: a singularity (a kink) whose
  position against an endpoint the assumptions do not settle splits the
  parameters into cases (below both endpoints, above both, between them
  in either order, at most two such points), each case integrated under
  its condition added to the assumptions, checked numerically at samples
  of the parameters within the case, and the cases with the same value
  (or whose value checks under the other's condition) joined; the value
  is a `Piecewise` of the cases with the unevaluated integral as the last
  branch, for the divergent and the undecided cases, and the value alone
  when the assumptions prove the condition. `1/x` over `(a, b)` is
  `-log(a) + log(b)` for `(a > 0) & (b > 0) | (a < 0) & (b < 0)` (it
  came out unconditionally, SymPy's answer checked at positive samples
  only, where it diverges for `a < 0 < b`), `1/(x - c)` over `(0, 1)` is
  `log((c - 1)/c)` for `(c < 0) | (c > 1)`, `1/(x**2 - 1)` over `(a, b)`
  with `b > a` has its three finite cases (the endpoints both below
  `-1`, both between `-1` and `1`, or both above `1`) and `Abs(x)` over
  `(a, b)` its three by the signs of the endpoints, where both were left
  unevaluated. The singularities are placed against symbolic endpoints
  under the assumptions (SymPy's `singularities` leaves `{0}` intersected
  with `(a, b)`, which was read as no singularity), also by the
  leading-term divergence verdict, SymPy's `integrate` is not asked on
  the whole range while a position is undecided, and the cases of the
  parameters get the whole time limit. `ConditionalValue.as_piecewise`
  keeps the branches of a value which is a `Piecewise` of cases,
  `ConditionalValue.cases` and `mapped` read and transform them, and
  `antiderivative_integral` takes an antiderivative already `known`.
- Solution formulas by Hong's augmented projection (sympy-extras#9):
  when the signs of the projection factors of the free variables do not
  tell the true cells from the false ones, `quantifier_elimination` adds
  the derivatives of the factors which vanish between two such cells (at
  the first level where they lie in different cells of one stack, Brown's
  choice) to the projection factor sets, projects the levels below again
  and decomposes the space of the free variables again, each cell of the
  finer decomposition taking the truth value of the cell which contains
  it, until the signs separate them (Thom's lemma ends the rounds); with
  an equational constraint the first round adds the resultants and
  discriminants which the reduced projection left out. `Exists z: z**2 =
  x and z > y` is now `((x >= 0) & (y < 0)) | (x - y**2 > 0)`, a formula
  in polynomial sign conditions, where the answer was written with the
  root function `sqrt(x)` (and `NotImplementedError` was raised before
  that). `augmented_projection_sets` is the new projection function. The
  formulas are checked against `decide` at hundreds of random rational
  points per formula, and on random formulas with two free variables.
  The sign formula is a minimum cover of the true cells by prime
  implicants (the minimal transversals of the sets of the sign
  conditions which exclude each false cell, the cover with the fewest
  conditions searched exactly for up to 18 prime implicants) instead of
  a greedy merge: the solvability of the general quadratic is
  `Eq(c, 0) | (4*a*c - b**2 < 0) | (Ne(b, 0) & (4*a*c - b**2 <= 0))`
  where it had four terms.

- Partial cylindrical algebraic decompositions (Collins–Hong) for the
  formulas: `decide`, `quantifier_elimination`, `solution_set`,
  `sample_points`, `truth_tables` (which `ask` uses; its cells are now
  the ones on which every formula is determined, of any level),
  `cylindrical_formula`, `cylindrical_set` and
  `cylindrical_cases` lift the stacks which the truth value of the formula
  depends on and no other (trial evaluation of the formula on the signs
  known at a cell, an `exists` settled by one true cell and a `forall` by
  one false one, sectors before sections), and the signs of the projection
  factors on a stack are read off the roots and their multiplicities over
  its base, so that the algebraic field of a sample point is only built to
  lift over it. The answers are those of the full decomposition, which
  `partial=False` still builds (the reference). `Lifting` (the stacks on
  demand) and `SamplePoint.specialization` are the new pieces.

- McCallum's reduced projection for an equational constraint (ISSAC
  1999): when the formula is an equation, or has one among the terms of
  its conjunction, whose polynomial depends on the last variable, and
  that variable is quantified, the projection of the last level takes the
  coefficients and discriminants of the factors of that polynomial and
  their resultants with the other polynomials only
  (`projection_sets(..., equational=f)`,
  `mccallum_projection(..., equational=E)`); the space of the free
  variables is decomposed more coarsely, and a solution formula may be
  written with fewer factors (the same set). `Exists x, y: x**2 + y**2 =
  1 and y = a*x + b` takes 646 cells and 0.2 s instead of 3638 cells and
  3.7 s.

- The liftings of the last 64 questions are kept, keyed on the projection
  factor sets, the variables and the projection operator
  (`lifting_for`): the theory checks of `satisfiable` and the handlers of
  `refine` ask about the same polynomials many times (1146 of the 1484
  liftings of the assumptions tests repeat an earlier one). A stack is
  the same whenever it is built, so the answers do not depend on the
  questions asked before.

- The real roots of a polynomial over an algebraic sample point are found
  among the roots of its norm by Sturm counts over the field, whose signs
  are decided by interval arithmetic (Collins–Loos); SymPy's `real_roots`
  over an algebraic field evaluated the polynomial at every candidate
  with growing precision (which was most of the time of a
  decomposition). The roots of the polynomials of a stack are merged by
  their isolating intervals, compared exactly only when the intervals
  overlap, and `compare_real` refines the wider interval; two roots of
  one polynomial written differently (`CRootOf(x**2 - 2, 1)` and
  `2*CRootOf(2*x**2 - 1, 1)`) are now told equal by their indices among
  the roots of their minimal polynomial, where the refinement never
  ended. Together, on 95 random and classical formulas in two and three
  variables: 951 to 53 CPU seconds, 11 to 0 formulas over a minute, and
  on the 84 answered by both 293 to 13 seconds and 29,600 to 16,800
  cells, with the same 84 answers; on 336 further random formulas every
  answer of the previous code is reproduced (229 identical, 2 proven
  equivalent at the sample points of a decomposition and on a rational
  grid, 91 which the previous code did not give in 20 s).

- Trager's algorithm integrates the logarithmic part of a root of index
  three or more, `y = P**(1/n)` with `P` squarefree over the rationals:
  a component `A_k*y**k` without a rational antiderivative goes through
  the Hermite reduction on the curve `y**n = P`, the residues at the
  places above the roots of the denominator and at the points at
  infinity, and a function of the curve with the torsion divisor of each
  orbit of places found by linear algebra over the number field of the
  residues (the general form over a rational basis of the residues when
  the orbits are not torsion by themselves), the differential minus the
  logarithmic derivatives checked to vanish exactly on the curve and the
  answer written in real form. `1/(x*(x**4 + 1)**(1/4))` is
  `log(y - 1)/4 - log(y + 1)/4 + atan(y)/2` with `y = (x**4 + 1)**(1/4)`,
  `1/(x**3 + 1)**(1/3)` and `1/(x*(x**5 + 1)**(1/5))` integrate, and
  `x/(x**3 + 1)**(1/3)` (a double pole at infinity) or
  `1/(x*(x**3 + x + 1)**(1/3))` (a divisor not found torsion) stay
  undecided. Parameters, residue norms of degree three or more and
  number fields of degree above twelve are left to the other methods.

- `Ideal` computes the Gröbner bases for `lex` and `grlex` of the ideals of
  dimension zero by converting the `grevlex` basis with SymPy's FGLM
  instead of computing them directly: Katsura-4 for `lex` takes 0.23 s
  (54 s directly, 1 s by the modular algorithm), cyclic-5 1.9 s. The
  reduced basis is unique, so the result is the same (300 random bases
  compared with the direct computation).

- `settings.time_scale`, read from the environment variable
  `SYMPY_EXTRAS_TIME_SCALE` at import, multiplies every time limit of the
  package (`configure(time_scale=...)` too). What is found within the
  limits depends on the speed of the machine; a slower machine gets the
  answers of a faster one with a larger factor.

- `sympy_extras.polys.modulargroebner`: reduced Gröbner bases over the
  rationals by the modular algorithm of E. Arnold (J. Symbolic Comput. 35,
  2003). `modular_groebner(polys, ring, primes=None, trace=None)` returns
  what `sympy.polys.groebnertools.groebner(polys, ring)` returns (monic
  over `QQ`, primitive over `ZZ`, by decreasing leading monomials; other
  domains go to SymPy), computed from the reduced bases modulo primes
  (SymPy's `groebner` over `GF(p)`), with the unlucky primes discarded by
  comparing the leading monomials (fewer of them in the first degree where
  they differ, or smaller ones, is unlucky), the Chinese remainder theorem
  (`chinese_remainder`), Wang's rational reconstruction
  (`rational_reconstruction`) and a verification over the rationals which
  proves the result: the input reduces to zero modulo the candidate and
  the candidate is a Gröbner basis (critical pairs by the criteria of
  Gebauer and Möller, fraction-free reductions). Arnold's theorem needs a
  homogeneous ideal, and is false without: `x*(z + 210*y + 1), x*(z +
  420*y + 2)` has the image `<x>` modulo 2, 3, 5 and 7, and `[x]` passes
  both tests. The input is therefore homogenised, the basis computed and
  proven for "total degree, then the given order", and the new variable
  set to 1; this also makes the images for `lex` ten to twenty-five times
  cheaper than the images of the input (Katsura-4, cyclic-5). The primes are the primes below `2**1024`
  in decreasing order (`default_primes`; the time of an image hardly
  depends on the size of the prime with the pure Python ground types, and
  the number of images does), nothing is random, and `ModularTrace` records
  the primes used, skipped and discarded. `Ideal` computes its bases
  through the dispatcher `groebner` of the module: SymPy's direct
  computation for `settings.groebner_direct_time` seconds (0.25; twenty
  times as long for `grevlex` and `grlex`), then the modular algorithm;
  `settings.modular_groebner` turns it off. Measured (CPU seconds, one run
  each on a loaded machine, see `docs/ideals.md`): Katsura-4 `lex` 54.5 s
  by SymPy and 0.98 s modular, cyclic-5 `lex` 14.7 s and 0.64 s, Katsura-5
  and cyclic-6 `lex` more than 300 s and 137 s, 122 s; for `grevlex` the
  modular algorithm is 1.7 to 2.8 times slower below a second and on a par
  on cyclic-6 (44.3 s and 38.6 s), which is why the graded orders go to it
  last.

- Radicals and prime components of polynomial ideals of any dimension,
  over the rationals (sympy-extras#11): `Ideal.radical()` and
  `Ideal.is_radical()` no longer require dimension zero, and
  `Ideal.equidimensional_parts()`, `Ideal.minimal_primes()`,
  `Ideal.height()` are new, as `Ideal.is_prime()` in positive dimension
  (`sympy_extras.polys.idealdecomposition`, new). The radical is the
  intersection of the saturated ideals of the squarefree regular chains of
  a triangular decomposition in the sense of Kalkbrener; the primes of a
  chain come from the irreducible factors of the minimal polynomial of a
  separating linear form over the free variables, by eliminations and
  saturations over the rationals. Verified on random ideals built from
  known primes (irreducible hypersurfaces, linear varieties, kernels of
  parametrizations, maximal ideals), with powers, products and embedded
  components.
- `Ideal.saturate` by one polynomial is a single elimination
  (Rabinowitsch) instead of iterated quotients.

- `solve(..., cases=True)` (`sympy_extras.assumptions`) discusses the
  values of the parameters of a polynomial system, as Mathematica's
  `Reduce` does (sympy-extras#21): `a*x = b` gives `{b/a}` for `a != 0` and
  every `x` for `a = b = 0`, as a union of `ConditionSet(unknowns,
  condition on the parameters, solutions)`; the assumptions choose among
  the cases. Over the complex numbers the cases are those of
  `sympy_extras.solvers.parametric.parametric_cases` (new): a triangular
  decomposition in the sense of Lazard with the parameters as the smallest
  variables, the polynomials of a chain in the parameters being the
  equations of the case, its initials the inequations, and those in the
  unknowns solved one after the other (degree one and two; left as
  equations beyond). Over the reals, with inequalities too, they are the
  cells of `sympy_extras.polys.cad.cylindrical_cases` (new), a cylindrical
  decomposition with the parameters first: `x**2 <= a` is
  `Interval(-sqrt(a), sqrt(a))` for `a >= 0`. Verified by substitution of
  rational values of the parameters in random systems, and by the
  quantifier elimination over the complex numbers (comprehensive Gröbner
  systems), which proves the cases equivalent to the system.
- `sympy_extras.polys.cad.cylindrical`: cylindrical descriptions of
  semialgebraic sets, the output of Mathematica's
  `CylindricalDecomposition` and `Reduce`. `cylindrical_formula(formula,
  gens, quantifiers=())` writes the set where a (quantified) formula holds
  as a disjunction of conjunctions which bound the first variable by
  numbers, the second one by root functions of the first, and so on (the
  `k`-th real root of a projection polynomial is a continuous function on
  the cell below); `cylindrical_set` gives the points with numerical
  coordinates as a `FiniteSet` and the rest as a `ConditionSet`. A root
  function is explicit for a polynomial of degree one or two on the cell
  (the signs of its coefficients there tell the degree and the branch) and
  an `IndexedRoot(f, t, k)` otherwise, the counterpart of Mathematica's
  parametric `Root`: the `k`-th distinct real root, a number once the
  other symbols have values. Consecutive cells with one description are
  joined, and a section joins the neighbour whose description at the
  section is its own (the closed disc is one piece). Verified at the
  sample points of every cell and on a rational grid for random formulas
  (degree up to four in the last variable), and by Mathematica, which
  proves 60 random descriptions equivalent to their formulas.
- `solve` (`sympy_extras.assumptions`) answers systems of polynomial
  inequalities in several unknowns over the reals, which raised
  `NotImplementedError` (sympy-extras#21), and the real solutions of
  systems with infinitely many of them, with this description
  (`nonlinsolve` gave the families `x = sqrt(1 - y**2)` for every complex
  `y`, under a condition which was not evaluated); the parameters are
  bounded before the unknowns, within the assumptions.
- `quantifier_elimination` and `resolve` with several free variables
  write their answer with root functions when the signs of the projection
  factors do not describe the solution set, where they raised
  `NotImplementedError` (sympy-extras#9): `Exists(z, z**2 = x and z > y)`
  is `(x >= 0) & (y < sqrt(x))`.

- `RegularChain.solutions(real=False)`: the points of a chain without free
  variables, exactly (`sympy_extras.polys.regularchains.solutions`).
  Rational numbers, root objects (`CRootOf`, in radicals where
  `sympy_extras.polys.roots` writes them so) and rational functions of
  them: a polynomial of degree one in its main variable gives its
  coordinate by a division (written as a root object of its own polynomial
  when it involves root objects: `FiniteSet` sorts its elements, and the
  sort key of a sum of root objects evaluates them), and the roots of a polynomial whose
  coefficients are algebraic numbers are root objects of an iterated
  resultant of the chain, told from its other roots numerically (simple
  roots, matched with the numerical roots and these with the isolating
  intervals of the root objects; the residuals are not evaluated with
  `evalf`, which takes a minute on one which is exactly zero at a complex
  root object of degree ten). `real=True` keeps the real points, a root object being real or
  not exactly. Checked against `numerical_solutions`.

- `sympy_extras.polys.regularchains`: triangular decompositions of
  polynomial systems into regular chains. `triangularize(equations,
  *symbols, inequations=..., mode=...)` writes the zeros of a system with
  rational coefficients as the union of the quasi-components of squarefree
  regular chains (`mode='lazard'`, the default), or of their closures
  (`mode='kalkbrener'`, the generic points of every component, by
  discarding the chains of height greater than the number of equations);
  it works in any dimension, separates the components, and discusses the
  values of the parameters, which are the symbols put last. `RegularChain`
  has `polys`, `main_variables`, `free_variables`, `initials`, `height`,
  `dimension`, `degree`, the membership in the saturated ideal by
  pseudo-division (`reduce`, `contains`), `saturated_ideal`, `is_regular`,
  `regularize`, `intersect` and `numerical_solutions` (all the points of
  a chain without free variables, each once); `regular_gcd` computes
  regular gcds modulo a chain from the subresultant chain. The algorithm
  is the incremental one of Chen and Moreno Maza, written recursively from
  the top of the chain; chains contained in another one are removed and
  the chains of isolated points are made disjoint. Verified against
  Gröbner bases (saturated ideals, radical membership, covering of the
  zeros) on fixed and random systems. See `docs/regularchains.md`.
- `RegularDifferentialSystem.regular_chains()`: the regular chains whose
  saturated ideals intersect in `(A) : H^oo`, with the leaders as main
  variables. `contains` of the components of `rosenfeld_groebner` now
  decides membership by pseudo-division by these chains instead of a
  Gröbner basis (both tests are compared in the unit tests).
- `sympy_extras.polys.differential`: differential elimination, the
  differential counterpart of Gröbner bases. `DifferentialRing` holds the
  derivatives of the unknown functions and a ranking (orderly, or an
  elimination ranking by blocks of functions). `janet_basis` computes the
  Janet basis of a linear system of partial differential equations with
  coefficients rational in the variables (Janet's algorithm with the
  completion to involution, free of fractions): `reduce`, `contains`,
  `is_consistent`, the `dimension` of the solution space, the
  `parametric_derivatives`, `hilbert_function`, `hilbert_series`,
  `hilbert_polynomial` (from Janet's decomposition of the complement of
  the leaders) and `series_solution`; right-hand sides, constant
  parameters and functions of fewer variables are handled, and an
  elimination ranking gives compatibility conditions (`curl A = B`
  implies `div B = 0`). `rosenfeld_groebner` writes the radical
  differential ideal of a polynomial system of ordinary or partial
  differential equations, with inequations, as an intersection of regular
  differential systems (Boulier, Lazard, Ollivier, Petitot): Ritt's
  reduction with splittings on initials, separants and factors, the
  coherence by Delta-polynomials, and the membership by Rosenfeld's lemma
  and a Gröbner basis of the saturation. It separates general from
  singular solutions (`u'^2 = 4u`, Clairaut), finds the hidden
  constraints and the equilibria of the pendulum, eliminates its
  coordinates, and reproduces the component of the example of the 1995
  paper. `DifferentialPolynomial` exposes leaders, initials, separants and
  the reductions. The Janet bases are checked against an oracle of linear
  algebra (the jets of the solutions of the prolonged system at a point)
  on fixed and random systems. See `docs/differential.md`.
- `sympy_extras.solvers.determining_system` and `symmetry_janet_basis`:
  the determining equations of the point symmetries of a differential
  equation as a linear system of partial differential equations (no
  ansatz), and its Janet basis, whose dimension is the dimension of the
  symmetry algebra: 8 for `y'' = 0`, 7 for `y''' = 0`, 2 for Blasius, 5
  for Burgers, 4 for Korteweg–de Vries, infinite for the heat equation.
- The zero test of `sympy_extras.simplify` is put to work where the
  package decided equality by evidence. `ask` proves a relation whose two
  sides are the same elementary function on the region of the
  assumptions (`Eq(4*atan(1/5) - atan(1/239), pi/4)`, `Eq(log(x**2),
  2*log(x))` under `x > 0`, `Eq(asin(x), atan(x/sqrt(1 - x**2)))` on
  `(-1, 1)`; `>=` and `<=` hold and `>`, `<`, `Ne` fail between identical
  real sides; between constants a proved difference answers too).
  `simplify` with assumptions returns zero, the canonical form, or what
  SymPy's transformations give when told to disregard the signs
  (`powsimp`, `powdenest`, `logcombine`, `expand_log` with `force=True`,
  `simplify` on positive symbols), each kept only when it is smaller and
  *proved* equal: `atan(x) + atan(1/x)` is `pi/2` under `x > 0` and
  unchanged without it, `sqrt(x - 1)*sqrt(x + 1)` is `sqrt(x**2 - 1)`
  under `x > 1`, Machin's combination is `pi/4`. `numerically_equal`
  gives agreement at its sample points a second opinion: two expressions
  which the structure theorem proves different are different
  (`exp(-10**6*x**2 - 50)` and `0` agree to every digit at the samples).

- `sympy_extras.simplify`: a canonical form and a zero test for
  elementary expressions by the Risch–Rosenlicht structure theorem
  (`canonical_form`, `is_zero`, `equal`, `ElementaryTower`). An expression
  is written as a rational function of generators proven algebraically
  independent: a new `exp(a)` is dependent exactly when `a` is a rational
  combination of the arguments of the exponentials and of the logarithms
  of the tower plus a constant, a new `log(v)` when `v'/v` is one of their
  derivatives, both linear systems over the rationals; roots `exp(z/q)`
  are the algebraic generators, certified by Kummer theory (the exponent
  vectors of the irreducible factors of the radicands, a Smith normal
  form); `pi` is `-I*log(-1)`, the logarithm of a rational number is that
  of its primes, and the logarithm of an algebraic number is looked for
  as a multiplicative relation found by PSLQ and verified exactly
  (Machin's and Gauss's arctangent formulas, `I**I = exp(-pi/2)`,
  `sqrt(5 + 2*sqrt(6)) = sqrt(2) + sqrt(3)`). A dependent logarithm is
  resolved only where the assumptions fix its branch (`log(x**2) =
  2*log(x)` for `x > 0`, `atan(x) + atan(1/x) = pi/2` for `x > 0`, by the
  constant pinned at a sample point of a convex region on which no
  argument crosses the cut), and leaves the tower uncertified otherwise:
  `True` is always a proof, `False` is proved by the independence of the
  generators which the expression involves (`ElementaryTower.certifies`;
  Schanuel's conjecture for the constants) or witnessed by a sample
  point; once a dependent generator is in the tower, the exponentials and
  logarithms adjoined after it are uncertified too, the linear system
  which would prove them independent being read over generators which
  are not. The number field grows by primitive elements and is kept below
  degree 32 (`NotElementary` beyond, and `is_zero` then answers from a
  sample point). `is_antiderivative` asks it first, within two seconds.

- `integrate_by_ranges` and `IntegralByRanges` take `parameters`, the
  symbols not integrated over, as an alternative to listing the
  `variables`: `integrate_by_ranges(1, x**2 + y**2 < a**2, parameters=[a])`
  is `pi*a**2`, where without either list the region is the unbounded
  solid in `(a, x, y)`. The cases of the parameters are returned as one
  expression when their values agree (`pi*a**2` on `a < 0` and on `a > 0`,
  `0` at `a = 0`), for the radial routes and for the decomposition alike,
  and an inner integral whose split roots (`sqrt(-a - x)*sqrt(-a + x)`
  under `a < 0`) give a complex form is retried with the product of the
  roots.

- `sympy_extras.integrals.trager`: several square roots of polynomials
  are combined into the one root of the product of the radicands when
  the integrand is rational in it (`sqrt(x + 1)*sqrt(x + 2)/x`), and the
  answer is written back in the original roots, which the algebra in
  `y**2 = P` holds for on every side (`sqrt(P)` is minus their product
  below `-2`); a perfect-square radicand `sqrt(d**2)` integrates as
  `d*sign(d)` on each component (`sqrt(x**2 + 2*x + 1)/(x + 3)` is
  `(x - 2*log(x + 3))*sign(x + 1)`, Maxima's rtestint 10 with
  `(b**2/(4*c) + b*x + c*x**2)**(-3/2)`), and `is_antiderivative` ignores
  the jump of a `sign` factor in the derivative. The logarithmic part
  runs over the field of the parameters (`1/sqrt(x**2 + a)`, FriCAS's
  tests 301 and 19), and residues algebraic over the parameters are made
  rational by reparametrizing (`a = alpha**2` for `sqrt(a)`, `b` solved
  from `beta**2 = b - 2*sqrt(a*c)`), the algorithm rerun over
  `QQ<I>(alpha, beta, ...)` and the answer written back
  (`sqrt(a + b*x**2 + c*x**4)/(a - c*x**4)`, FriCAS's test 295; the
  inverse modulo a polynomial by the extended Euclidean algorithm, as
  `Poly.invert` reports a zero divisor over that field). A square root
  of a rational function `P/Q` is handled as `y/Q` with `y**2 = P*Q`
  (`sqrt((x + 1)/x)/x`). A root `y = P**(1/n)` of index three and more of
  a squarefree polynomial integrates by components: the derivative of
  `R*y**k` stays in the component `y**k`, so each is a Risch
  differential equation over the rational functions
  (`x**5*(x**3 + 1)**(2/3)`, `x**2*(x**3 + a)**(1/3)`); components without
  a rational solution are left undecided. Trager's algorithm now runs
  before the rewriting route, which spent the budget of FriCAS's tests
  294 and 307 on substitutions.

- `sympy_extras.integrals.rewriting`: the substitutions `t**n = M(x)` for
  a radical of a Möbius function and Chebyshev's cases of the binomial
  differential reach the indefinite driver through `power_substitutions`
  (`sqrt(x**4 + 1)/x**5` through `t**2 = 1 + x**(-4)`). A polynomial
  radicand's factors with exponents beyond the index are extracted with
  their sign, one region each: `((x - 1)**2*(x + 1))**(1/3)/x**2` is
  integrated as `(x - 1)*((x + 1)/(x - 1))**(1/3)/x**2` for `x > 1` and
  as `(1 - x)*((x + 1)/(1 - x))**(1/3)/x**2` for `x < 1`, and the two
  antiderivatives assembled into a `Piecewise` (FriCAS's integration
  test 293). `Substitution` carries the `facts` of its region. A nested
  radical has its innermost root of a linear polynomial substituted
  first and the substitutions of the result composed with it
  (`sqrt(1 - sqrt(x))/(x**2 - 1)`: `x = t**2`, then `u**2 = 1 - t`).

- `sympy_extras.integrals.radicals`: an odd power of a quadratic under
  the square root, `sqrt(Q**3)`, is `Q*sqrt(Q)` for the radical table
  (Maxima's rtestint with symbolic coefficients, under the facts which
  make `Q` positive).

- `definite_integral` reports a divergence to a signed infinity: an
  infinite one-sided limit of the antiderivative at an endpoint or at a
  singularity, of one sign over the whole range, gives `oo` or `-oo`
  (`1/x` over `(0, 1)`, `1/x**2` over `(-1, 1)`, `exp(x)` over `(0, oo)`,
  `x/(x**2 + 1)` over `(0, oo)`), a claim refused when the quadrature of
  the integral converges; infinities of both signs (`1/x` over `(-1, 1)`,
  whose principal value is `principal_value=True`'s question) and an
  oscillatory divergence (`cos(x)` over `(0, oo)`, `AccumBounds` as the
  limit) stay unevaluated. The pieces of a split range add up to the
  infinity likewise; the principal value and the finite part still need
  finite limits at the endpoints. An infinite limit is checked against
  the sign of the integrand near the point (SymPy's limit of the
  antiderivative of `x*Shi(x)` at `oo` is `-oo`, where the function
  grows like `x*exp(x)/4`).

- `sympy_extras.integrals.definite`: a sum over `(0, oo)` whose terms
  diverge separately is integrated term by term with the analytic (Riesz)
  regularisation of the Mellin method, the cancellation of the
  divergences confirmed numerically (`(exp(-b*t) - exp(-a*t))*exp(-s*t)/
  (2*sqrt(pi)*t**(3/2))` is `sqrt(a + s) - sqrt(b + s)`, Maxima's `specint`
  45); the expanded form the Mellin method reads has each term's
  exponentials combined (the three-exponential Laplace transform of
  `specint` 18 answered under `a > 0` and the like instead of `a + s > 0`).

- `sympy_extras.integrals.mellin`: Kummer's confluent hypergeometric
  function of a negative argument, `1F1(a; b; -beta*x**gamma)`, as a kernel
  of the table (`Gamma(b)*Gamma(s)*Gamma(a - s)/(Gamma(a)*Gamma(b - s))` on
  `0 < Re s < Re a`), and the Laguerre polynomials of symbolic degree
  written `exp(u)*1F1(n + 1; 1; -u)` by Kummer's transformation among the
  forms of the Mellin method: the Laplace transform of `laguerre(n, t)`
  is `(s - 1)**n/s**(n + 1)` for `s > 1` (Maxima's `specint` 42, 43); the
  Hermite polynomials of a symbolic degree `2n` or `2n + 1`, `n` an integer
  under the assumptions, likewise, by `H_{2n}(u) = (-1)**n*(2n)!/n!*1F1(-n; 1/2; u**2)`
  and its odd companion (`specint` 64, 65); a degree of unknown parity is
  left alone (the census's `specint` 105 came out wrong when `hermite(n, u)`
  was read as an even degree).

- `sympy_extras.integrals.marichev`: `log(1 - x)**m` on `(0, 1)` as the
  m-th derivative of the Beta kernel `(1 - x)**(b - 1)` in `b` (the step
  function of the range being that kernel at `b = 1`), as `log(x)**n` is
  the derivative in the exponent of `x`: `t**2*(1 - t)**2*log(t)**2*log(1 - t)**2`
  over `(0, 1)` is `(12135541 - 200*pi**2*(3739 + 30*pi**2) - 3384000*zeta(3))/16200000`
  (Maxima's `rtestint` 206; checked in Mathematica).

- `sympy_extras.integrals.radicals`: the Euler substitutions
  (`euler_substitution_antiderivative`, reached through
  `quadratic_radical_antiderivative`) for a rational function of `x` and
  `sqrt(Q)` which is not of the form `x**n*Q**(m/2)`: `sqrt(Q) = t -
  sqrt(a)*x`, `sqrt(Q) = t*(x - r)` for a real root, `sqrt(Q) = x*t +
  sqrt(c)`, and `t = sqrt(Q)` for a linear `Q`; the integrand is rational
  in `t`. `1/((x + 3)*sqrt(x**2 - 1))` over `(2, 3)`, `sqrt(x**2 +
  x)/(x**2 + 1)**2` and `sqrt(x + 1)/(x**2 + 1)` over `(0, 1)` (Maxima's
  `rtest_integrate` 854, 856; FriCAS's in1186a, in143a).

- `sympy_extras.integrals.definite`: a divergence read off the leading
  term of the integrand at an end of the range (`c*(x - end)**p` with `p
  <= -1` and a real `c` of known sign), before the methods spend the
  budget: `-sin(x)*tan(x)*csc(x - 1)` over `(0, 1)` is `oo`, as `sin(x)/x**3`
  over `(-1, 1)`; opposite infinities at the two sides stay unevaluated
  (the principal value's question). A constant over an infinite range is
  its sign's infinity. The quadrature check of a claimed divergence no
  longer trusts a moderate number where the integrand grows like a pole
  at an end (a logarithmic divergence is slow).

- `sympy_extras.integrals.definite`: the substitution `u = q(x)**(1/n)`
  for the radical `q(x)**(k/n)` of the integrand, `q` a polynomial of
  degree at most two, nonnegative and monotone on the range:
  `z*sqrt(sqrt(z**2 - 1) + 1)` over `(1, sqrt(2))` is `u*sqrt(u + 1)` over
  `(0, 1)`, `4*(1 + sqrt(2))/15` (FriCAS's in295ba); `log(1 -
  z)*atanh(sqrt(z))` over `(0, 1)` is `log(4) - 3` (in1314a); the ends of
  the range simplified through their square roots (`(sqrt(5) - 2)**(1/3)`
  is `(sqrt(5) - 1)/2`). And `u = x + c` for a radical of `(x + c)**2 - d`.

- `sympy_extras.integrals.definite`: `t = tan(k*x)` on a range inside
  `(-pi/2, pi/2)/k` and the Weierstrass substitution `t = tan(k*x/2)` on
  one inside `(-pi, pi)/k`, when the integrand becomes algebraic in `t`:
  `sqrt(tan(x))` over `(0, pi/2)` is `sqrt(2)*pi/2`, `sqrt(tan(x) +
  sec(x))*sec(x)` over `(0, pi/4)` is `2*sqrt(1 + sqrt(2)) - 2`, the
  FriCAS integrals of `sin(z)**2*sqrt(tan(z))` and the like over `(0, 1)`
  have their elementary values.

- `sympy_extras.integrals.residues`: a question about numbers (the
  half-plane of a root of `x**4 + x**2 + x + 1`, which SymPy writes as
  nested cube roots of complex numbers) is decided by evaluation, and
  such roots are taken as `ComplexRootOf`; the residue route is tried
  before the range is cut at 0, and the simplifications of a value run
  under an eighth of the time limit. `1/(x**4 + x**2 + x + 1)` over the
  real line has its exact value (Wester's problem 22).

- `sympy_extras.integrals.antiderivative`: the limits are taken of a
  real antiderivative, `log(u)` written `log(Abs(u))` for a real argument
  (`log(sin(x)/tan(1) - cos(x))` on `(0, 1)`, whose complex values made
  the infinite limit at 1 `zoo`); the finite numbers of a sum with an
  infinity are absorbed (`-Si(1)/2 + oo`); a polynomial in `x` and
  exponentials times `log(x)` is integrated by parts (`u**3*exp(-u)*log(u)`
  in two seconds, `integrate` took six). `t*exp(-sqrt(t))*log(t)` over
  `(x, oo)` (Maxima's `rtestint` 201) has its value in exponential
  integrals.

- `sympy_extras.integrals.definite`: the exponential substitution follows
  the inner exponential of `exp(-a*exp(-u))` and writes `exp(v*log(t))`
  as `t**v`: `exp(-a*exp(-u))*exp(-u*v)` over `(0, oo)` is
  `lowergamma(v, a)/a**v` (Maxima's `laplace` 42). The simplification of
  an answer of `integrate` is checked numerically too (it turned the
  `log(-exp_polar(I*pi))` of `u**3*exp(-u)*log(u)` over `(1, oo)` into
  `2*I*pi`). The exponentials free of the variable are not combined into
  those depending on it.

- `sympy_extras.integrals.tables`: an entry's range may start at a
  parameter; the Laplace transforms over `(k, oo)` of `1/sqrt(t**2 -
  k**2)` (`besselk(0, k*s)`, GR 3.364.3) and of the Bessel functions of
  `sqrt(t**2 - k**2)` (Abramowitz and Stegun 29.3.91-96, checked in
  Mathematica), reached through the Heaviside function of the census's
  entries (Maxima's `specint` 109-115, 137); the transforms of
  `erfc(k/(2*sqrt(t)))` and of `exp(a**2*t)*erfc(a*sqrt(t) + k/(2*sqrt(t)))`
  (AS 29.3.83, 29.3.89; `specint` 106-108); `exp(-I*c*x**n)` and
  `x**(a - 1)*exp(-I*c*x**n)` over `(0, oo)` (the rotated Gamma integral,
  Fresnel's integrals for `n = 2`); Ahmed's integral, `5*pi**2/96`.
  The radicals of products split by the driver (`sqrt(x - k)*sqrt(x + k)`)
  are recombined for the lookup.

- `sympy_extras.integrals.mellin`: `mellin_transform` honours the powers
  of `log(x)` of the integrand (the derivatives of the transform), which
  it dropped.

- `sympy_extras.integrals.definite`: the Euler-constant integrals. A sum
  over `(0, oo)` whose terms' Mellin transforms have poles at `s = 1`
  (`exp(-u)/u` is `gamma(s - 1)`, `1/(exp(u) - 1)` is `gamma(s)*zeta(s)`)
  is the limit at 1 of the transforms summed, with `zeta` expanded about
  1 through the Stieltjes constants (SymPy has no series for it there):
  `1/(exp(x) - 1) - exp(-x)/x` over `(0, oo)` is `EulerGamma`. An
  integrand over `(0, 1)` with `log(x)` inside a function or a
  denominator goes through `x = exp(-u)`: Wester's problem 30,
  `-log(log(1/t)) + 1/log(t) + 1/(1 - t)` over `(0, 1)`, is `2*EulerGamma`.
  `atan(u) + atan(1/u)` is `pi/2` where `u` is positive on the range
  (Maxima's `rtestint` 75). The hyperbolic functions and exponentials of
  a parameter of a rational function are made a positive symbol for the
  residues: `1/(x**4 + 2*x**2*cosh(2*a) + 1)` over `(0, oo)` is
  `pi/(4*cosh(a))` for a real `a` (HOL-Py's partialFraction 1).

- `sympy_extras.integrals.exponential`: three routes of integration in
  terms of the incomplete gamma function, the exponential integral and
  the error function. A nested power `(x**r)**p` in the exponent or the
  prefactor (`exp(a*(x**r)**p)`, `exp(a*x)/sqrt(x**3)`, `exp(a*sqrt(x**2))`)
  is integrated with the nested power kept, `-x*V*u**(-s)*uppergamma(s, u)/d`
  for `u = -a*W`, an identity everywhere (the derivative of a nested
  power of formal degree `d` is `d*W/x`), where `x**(r*p)` would hold on
  the positive axis only; a rational function times `exp(c*x)` whose
  denominator has simple roots, symbolic ones too, through
  `exp(c*r)*Ei(c*(x - r))` (`exp(c*z)/(a*z**2 + b)`); and
  `exp(alpha*x**2 + beta/x**2)` through the pair of error functions
  `erf(A*x +- B/x)`. Maxima's `rtest_integrate` 12-22, 65, 125, 126, 145,
  147 and their kin; `d**(...)` reaches them through the rewriting route,
  and `exp(c*(z**r)**(1/r))**v` no longer needs `z > 0` for an
  antiderivative (the nested power is kept in it). Compared with
  Mathematica on the classes still open: the repeated roots of the `Ei`
  route are now integrated too (the Laurent coefficients at a repeated
  symbolic root, the by-parts reduction of `exp(c*x)/(x - r)**k`), the
  error function of a composite argument `k*g'*exp(a*g**2 + c)` with
  `g` read off the exponent by factoring (`(1 - 1/x**2)*exp(-(x + 1/x)**2)`
  is `sqrt(pi)*erf(x + 1/x)/2`, FriCAS's integ 121, 132; `exp((x + 1/x)**2)/x**2`
  a pair of imaginary error functions of `x +- 1/x`, integ 122), a sum with a
  plain monomial in `power_exponential`, and the logarithmic
  substitution `x = exp(t)` for a function of `log(x)` with exponentials
  and powers of `x` (`exp(-log(x)**2 - 1)/x**3` is `sqrt(pi)*erf(log(x) + 1)/2`);
  Mathematica has no closed form for `z**n*exp(a*sqrt(z) + b*z)` with a
  symbolic `n` either.

- `sympy_extras.integrals.indefinite`: the rewriting route (the methods
  on the canonical forms and the substitutions) before the heuristics:
  `x = t**3` makes `(3*x**2 + 4*x + (3*x + 1)*log(x) + 3)*exp(x)/x**(2/3)`
  a tower the Risch algorithm settles in a tenth of a second, where the
  heuristic integrator took thirteen (FriCAS's integ 34, 36, 39).

- `sympy_extras.integrals.marichev`: the derivative in the order of a
  modified Bessel function at 0, which the limit of the logarithmic case
  of Slater's theorem leaves, is written `-besselk(0, z)` (DLMF 10.38.6):
  `exp(-k**2/(4*t))*exp(-s*t)/(2*t)` over `(0, oo)` is `besselk(0, k*sqrt(s))`
  (Maxima's `specint` 138).

- `sympy_extras.integrals.antiderivative`: a polynomial in elementary
  functions of linear arguments times `erf(k*x)` by parts, the Gaussian
  remainder integrated term by term with the exponentials combined
  (`integrate` spent a minute on `cosh(u - w)*exp(-w**2)` and gave up):
  `sinh(u - w)*erf(w)` over `(0, u)` (Maxima's `laplace` 57).

- `sympy_extras.integrals.definite`: the antiderivative route early for
  the shapes it answers at once (a polynomial in elementary functions of
  linear arguments over a finite range, a polynomial in exponentials
  times `log(x)`); the substitutions of the driver on the integral as
  given only, under half the time limit, and not on sums; the early
  radical route under a quarter of it. The nested powers of the tangent
  substitution are flattened only for a base positive on the range with
  rational exponents (`((-sin(x))**a)**(1/a)` is not `-sin(x)`: a census
  run gave 0 for its integral over `(0, pi)`). The singularities SymPy
  leaves as `Intersection({0}, Interval(sqrt(x), oo))` for a parameter
  not declared positive are placed under the assumptions.

- `sympy_extras.integrals.slater`: the logarithmic case of Slater's
  theorem takes SymPy's expansion of the G-function when the limit of the
  perturbed series does not come within an eighth of the time limit (it
  took a minute on the Parseval integrand of `expint(1, a*t)*exp(-(s - a)*t)`):
  `(log(a) + expint(1, a*t))*exp((a - s)*t)` over `(0, oo)` is
  `log(s)/(s - a)` in seconds (Maxima's `specint` 118).

- `sympy_extras.integrals.tables`: the coefficients of Kummer's Fourier
  series of `log(gamma(x))` on `(0, 1)`, `1/(4*n)` against `cos(2*pi*n*x)`
  and `(EulerGamma + log(2*pi*n))/(2*pi*n)` against `sin(2*pi*n*x)` (GR
  6.443; Wester's `log(gamma(x))*cos(6*pi*x)` is `1/12`).

- `sympy_extras.integrals.dirichlet`: trigonometric sums over powers of
  `x` on the half-lines and the real line, the Dirichlet, Frullani and
  Borwein integrals. `g(x)/x**n` with `g` a sum (or a product, written as
  a sum) of sines and cosines which vanishes to order `n` at 0 is brought
  by `n - 1` integrations by parts to `g^(n-1)(x)/x`, whose integral is
  `-sum(A_k*log(w_k)) + pi/2*sum(B_k)` (Dirichlet's integral for the sines,
  Frullani's theorem for the cosines): `sin(x)**3/x**3` is `3*pi/8`,
  `(cos(x) - cos(2*x))/x` is `log(2)`, the products of the sinc functions
  of `x/(2*k + 1)` give `pi/2` up to `k = 6` and
  `467807924713440738696537864469*pi/935615849440640907310521750000` at
  `k = 7` (Borwein and Borwein); a sum which does not vanish to the order,
  or has a constant term over `x`, is refused as divergent (Maxima answers
  `pi/2` for `exp(I*x)*sin(x)/x` over the real line, whose imaginary part
  `sin(x)**2/x` diverges).

- `sympy_extras.integrals.definite`: the powers and logarithms of a
  product are split over the factors whose sign on the piece is known
  (`(u*v)**r = u**r*v**r` and `log(u*v) = log(u) + log(v)` for `u > 0`),
  the range cut at the zeros of the factors first: the square roots of
  squares in general (`sqrt(x**2 + 2*x + 1)/x` over `(1, E)`,
  `sqrt(x - 2 + 1/x)` over `(0, 2)`, `sqrt(1 + u**2/(c - u**2))`), the
  trigonometric squares after `trigsimp` and the half-angle formulas
  (`(1 - cos(x))**(3/2)`, `sqrt(tan(x)**2 + 1)*sin(x)`, the arc length of the
  cardioid `sqrt(a**2*(1 - cos(t))**2 + a**2*sin(t)**2)`), the logarithm
  of a product (`log(sin(x)/x)` over `(0, pi/2)`, `log(x**2)/sqrt(1 - x**2)`
  over `(-1, 1)`) and `(x - x**2)**k`. The squares are rewritten before the
  other methods, the rest after those which read a radicand whole; the
  Beta substitution of the trigonometric route takes the signed form
  (`(-cos(t))**(2/3)` on `(0, pi/2)`). Eleven of the definite census's
  unevaluated integrals (Maxima's `rtest_integrate`, Wester, HOL-Py).

- `sympy_extras.integrals.definite`: a quotient of sums of sines and
  cosines is written with the sums as products and cancelled
  (`(sin(19*x) + sin(20*x))/(cos(19*x) + cos(20*x))` is `tan(39*x/2)`,
  HOL-Py's MIT 2019); the factors of a radicand or of the argument of a
  logarithm keep rational exponents, so that `log(sqrt(1 - u))` on
  `(0, 1)` is `log(1 - u)/2`, and the Beta substitution of the
  trigonometric route takes the signed form after the substitution too
  and hands the substituted integral to the other methods when the
  Mellin table has no entry (`log(1/cos(x))*cos(x)/sin(x)` over
  `(0, pi/2)` is `pi**2/24`, by the dilogarithm antiderivative of
  `-log(1 - u)/(4*u)`). SymPy's `integrate`, the last resort, runs under
  a quarter of the limit for each of its two forms (it ran under the
  whole limit twice: 75 s under a limit of 30).

- `sympy_extras.integrals.slater`: the logarithmic case of Slater's
  theorem on one side of `|z| = 1` only, with the argument undecided,
  takes SymPy's expansion of the G-function as the one formula for both
  sides (the Parseval integrand of `exp(-s*t)*erf(sqrt(t))`, whose `b`'s
  differ by an integer): the Laplace transforms of `erf(sqrt(a*t))` come
  out, `1/(s*sqrt(s + 1))` and `sqrt(a/s)/(s - a)` for `exp(a*t)*erf(sqrt(a*t))`
  under `s > a > 0` (Maxima's `specint` 48, 50, 54, 225; checked in
  Mathematica).

- `sympy_extras.integrals.definite`: the zeros of `sin(w*x + c)` and
  `cos(w*x + c)` inside a numeric range are enumerated instead of solved
  (seconds per call, and a `ConditionSet` under an assumption on another
  symbol); the assumptions handed to the solver for the zeros of a factor
  are those on its own symbols. A finite range is also mapped reflected
  onto `(0, 1)` when the direct map fails (`log(-x)/sqrt(1 - x**2)` over
  `(-1, 0)`). The numerical check uses mpmath's oscillatory quadrature
  when the plain rules disagree on a half-line (`sin(x)/x` over `(2, oo)`
  is `pi/2 - Si(2)` now: the value was found and dropped as unconfirmed).

- `sympy_extras.integrals.antiderivative`: a polynomial in `x` and in
  exponentials, sines, cosines and hyperbolic functions of linear
  arguments goes to `integrate` before anything else (the Risch port
  spent seven seconds on the gcds over `pi` in `sin(pi*t/4 + pi/4)**3`,
  on every quarter period of a trigonometric integral), and the
  antiderivatives of the definite route come from the exact verified
  methods of `sympy_extras.integrals.indefinite` (the tables, the
  trigonometric integrator, the Risch port, Trager's algorithm, SymPy's
  `integrate` last; the heuristics spend their budget on every piece of
  every mapped range) under the assumptions, in an eighth of the time
  limit: `1/(cosh(n*t)**2 + 1)` over `(0, 1)` for
  `n > 0`, where the Risch port gives up and `integrate` answers a
  `Piecewise` in `tanh`. The route runs before the slow methods
  (differentiation under the integral sign spent the whole budget
  first), a singularity of the antiderivative off the real line under
  the assumptions is dropped (`(log(3 - 2*sqrt(2)) + I*pi)/(2*n)` for
  `n > 0`, which SymPy leaves intersected with the range), and the
  arguments of a logarithm known positive on the range are not solved
  for zeros. A second pass after the slow methods tries the heuristics
  (the Risch–Norman method, the substitutions, SymPy's manual and Meijer
  routes) under a quarter of the limit: `t*exp(-sqrt(t))*log(t)` over
  `(x, oo)` has an antiderivative in exponential integrals from SymPy.

- `sympy_extras.integrals.definite`: the common factors of a sum come out
  with the constants (`log(t + 1)/(a**2*t**2 + a**2)` is
  `log(t + 1)/(t**2 + 1)` over `a**2`, and `log(a + t)/(a**2 + t**2)` over
  `(0, a)` is `pi*log(2*a**2)/(8*a)`); the periodic rule of the Laplace
  transform takes a period `2*pi/Abs(k)` under the sign of `k`, and a
  condition `Abs(arg(e)) < pi/2` is decided by the real part of `e` with
  the parameters the assumptions make real (`exp(-s*t)*Abs(sin(k*t))`
  over `(0, oo)` is `k*coth(pi*s/(2*k))/(k**2 + s**2)`).

- `sympy_extras.integrals.exponential`: `(a*x + b)**w*exp(c*x + d)` by the
  shift `t = a*x + b` to the incomplete gamma family (`exp(c*x)/(a*x + b)**k`
  is the exponential integral `E_k`, DLMF 8.19.3); the exponent of
  `x**(v - 1)*exp(a*x**n)` may be a symbol `n`, and a combined exponent
  such as `b*x**2*log(a) + c*x**2*log(h)` is read as one monomial.

- `sympy_extras.integrals.heurisch`: the special functions the structure of
  the differential tower allows, after Cherry's theorems on integration in
  finite terms with error functions and logarithmic integrals, as
  candidates of the Risch–Norman method with their derivatives registered
  in terms of the components: `Ei(k*(theta + c))` for a factor
  `alpha*theta + beta` of the denominator under `exp(theta)` or `theta =
  log(h)` (`exp(x)/(x + 1)**2`, `x/(log(x) + 1)`, the logarithmic integral
  `Ei(log(exp(2*x) + exp(x)))`), `erf(u)` and `erfi(u)` when `-theta` or
  `theta` is `u**2 + c` with `exp(c)` in the field, from the total exponent
  of a term or of one factor (`erf(x + exp(x))`, `erf(exp(x))`,
  `erf(x - 1)`, `erfi(x + 1/2)`), and `polylog(2, -exp(theta))` where
  `exp(theta) + 1` divides the denominator (`x/(exp(x) + 1)`). Two
  weaknesses of the method itself, SymPy's too, removed on the way: the
  components are substituted from the largest to the smallest whatever the
  mapping tried (substituting `exp(x)` before `exp(exp(2*x))` turned the
  inner argument into a power of the symbol and lost the outer component;
  `log(log(x))/x` and the nested exponentials were never integrated), and
  every family of rationally related exponentials is represented by one
  base of which the others are powers, exponentials of sums written as
  products of exponentials of their terms (`exp(2*x)` is `exp(x)**2` to
  the method now). `exp(x**2)*exp(x)` and `log(log(x))/x`, pinned as
  refusals, integrate.

- `sympy_extras.integrals.risch`: parameters in the constant field. The
  structure theorem's equation with a symbolic coefficient in its solution
  (the `v` of `exp(v*log(x))`) has no rational solution for a generic
  value: the monomial is new, and `x**(v - 1)*a**(b*x)` is proved
  non-elementary instead of raising `NotImplementedError`; the rational
  roots of a polynomial with parameters in its coefficients (`ZZ[v]`,
  where `real_roots` is not available) come from `roots`, in the weak
  normalizer, the residues and the recognition of logarithmic derivatives
  of radicals. Nine of the FriCAS suite's parametric cases are decided.

- `sympy_extras.integrals.exponential`: a plain linear factor is a shift too
  (`(x + 1)*exp(-x**3 - 3*x**2 - 3*x)` is `t*exp(-t**3)`), and the
  incomplete gamma form `-uppergamma(s, -a*x**n)`, real where `-a*x**n > 0`
  only, is used for an even `n` or under `x > 0`; the confluent form,
  real on the whole line, otherwise (the dispatcher's check had refused
  the gamma form at `x < -1`).

- `sympy_extras.integrals.radicals`: negative powers of `x` in the table,
  `Q**(m/2)/x**k`, by the recurrence of the moments solved for the lowest
  power and the two forms of `1/(x*sqrt(Q))` (GR 2.266, a logarithm for a
  positive constant term of `Q`, an arcsine for a negative one, checked
  in Mathematica on both sides of zero); the signs the table needs are
  decided under the assumptions, which `indefinite_integral` now hands
  to the typed methods (the exponential and radical tables) and not only
  to the check; integer powers of the radicand merge into the radical
  (`Q**(-2)/sqrt(Q)` is `Q**(-5/2)`).

- `sympy_extras.integrals.rewriting`: the substitution `s = x**2` for an
  odd integrand with a radical (`1/(r*sqrt(-a**2 + 2*h*r**2 - 2*k*r**4))`
  goes to the radical table in `s`), `u = exp(c*x)` for algebraic as well
  as rational functions of exponentials (`exp(c*z)/(a + b*exp(2*c*z))**(5/2)`,
  the multiples `c*z`, `2*c*z` of one symbolic coefficient and constants
  in the arguments accepted), and the substitutions of the first
  canonical form tried too (`sqrt(a + b*c**(d*z))`, whose exponential
  appears once `c**(d*z)` is written as one); `implied_assumptions`
  lists the facts the forms assume (`c > 0` for `c**(d*z)`), under which
  the dispatcher verifies what it finds through them. 84 of
  the 100 unevaluated integrals of the census with a recorded
  antiderivative integrate now.

- `sympy_extras.integrals.rewriting`: `a**g(x)` is written `exp(g(x)*log(a))`
  for a parameter `a` not known non-positive (a real `a` is positive
  wherever such a power is real on an interval), `exp(X)**v` and
  `(exp(X)*exp(Y)*k)**v` as one exponential for a `v` not known non-real,
  `(x**r)**p` as `x**(r*p)`, and `acosh(u)`, `asech(u)` as the logarithms of
  their real branches (`log(u + sqrt(u**2 - 1))`, SymPy's
  `log(u + sqrt(u - 1)*sqrt(u + 1))` being real for `u < -1` too, where it
  is another branch). The parameters of Maxima's test suite carry no
  assumptions, and its symbolic exponential families were stuck on these
  gates.

### Fixed

- A native `Dummy` converted to SymPy and back is the same dummy (the
  reverse mapping was not registered), so dummies survive the steps
  which go through SymPy.
- A time limit shorter than its own entry (the `1e-6` s budget of the
  direct Gröbner computation before the modular one takes over)
  raised its expiry before its owner held the `Deadline`, so that
  `attempt` let `TimeLimitExceeded` through instead of returning
  `None`; the expiry of the limit itself now happens in its body.

- `zeilberger_sum(y**k, (k, 0, n))` took the parameter `y` for the
  variable of the sum (and raised `ValueError`, `y**k` not being
  hypergeometric in `y`) instead of the upper limit `n`.

- `qgosper_sum` returned `nan` as the sum of `qbinomial(k, 2, q)*q**k`
  from `k = 0`, its antidifference being `0*zoo` there; it returns
  `None`.

- `sum_convergence` spent seconds on series with oscillating factors such
  as `Abs((-1)**n - 1)/(4*n**3)`, where the ratio and root tests find no
  limit, and still left them undecided. The termwise Fourier integral of
  `x*log(sin(x))` over `(0, pi/2)` asks exactly this, and the README
  example came back unevaluated under load. The factors `(-1)**e`,
  `cos(e)` and `sin(e)` are now bounded by `1`, and a rational majorant
  decaying like `1/n**2` proves absolute convergence at once; the
  integral takes 4 s instead of 10.

- A time limit which expired during a time-limited step inside it was
  taken by that step for its own: the internal `attempt` returned `None`
  ("this method failed"), the caller went on without the step, and every
  later `attempt` failed at once the same way, so that the computation
  finished with a fallback instead of stopping.
  `indefinite_integral(sqrt((a + b*x + c*x**2)**3)/x**2, x, facts)` under
  an enclosing limit of 0.3–1.7 s returned the integral unevaluated (a
  verdict of "cannot" for an integral it solves in twenty seconds), and
  a census integral got a case valued as an unevaluated `Integral`. The
  limits running now form a stack in `sympy_extras._timeout`; the
  exception carries the limit which expired (the outermost one when
  several have), each owner catches only its own expiry
  (`TimeLimitExceeded.expired`, with the `Deadline` which `time_limit`
  yields), `attempt(f, None)` lets an enclosing expiry through, and a
  limit entered after an enclosing one has expired (its exception
  swallowed on the way) raises that expiry at once. The signal handler
  raises nothing while a limit is being entered or left (it defers
  itself out of the machinery of the limits): an expiry raised there
  escaped the cleanup and left the timer armed, or the limit's handler
  installed, after the limit was gone. The residue
  integrator's own limit around `ask` let an enclosing expiry through
  too, instead of marking its questions slow.
- `definite_integral(x**n, (x, 0, 1))` returned `1/(n + 1)` with no
  condition, finite for `n < -1` where the integral diverges: SymPy's
  `integrate(..., meijerg=True)` gives `gamma(n + 1)/gamma(n + 2)` without
  its condition, which the numerical check confirmed at positive samples
  only, and an unconditional answer of SymPy replaced the conditional
  value of the package's methods (`n > -1`). Such an answer is now also
  checked at samples where that condition fails, and dropped when the
  quadrature disagrees there or has no finite value; the value is
  `Piecewise((1/(n + 1), n > -1), (Integral(x**n, (x, 0, 1)), True))`.
- `definite_integral(y**x, (x, 0, 2))` returned `Piecewise((2*log(y), y
  <= 0), ((y**2 - 1)/log(y), True))`, wrong for every `y <= 0` (at `y =
  -2` it gave `1.386 + 6.283*I` for the principal value `0.2009 -
  0.9106*I`, at `y = -1` `2*pi*I` for 0); the same for `c*y**x`,
  `y**(2*x)`, `x*y**x` and other ranges. Differentiation under the
  integral sign took SymPy's value of `x*y**x` over the range, whose
  branch for `y <= 0` is wrong (SymPy writes the condition `Ne(log(y), 0)`
  of the antiderivative as `(y > 0) & Ne(y, 1)` and gives the value at `y
  = 1` elsewhere), and the numerical check had sampled `y > 0` only.
  `verify_numerically` now also checks each branch of a `Piecewise` value
  at a sample of its own region, and `sample_values` moves a witness on
  the upper boundary of the region (`y = 0` for `y <= 0`) inside. The
  value is now `(y**2 - 1)/log(y)`, right for every `y` but the removable
  point `y = 1`; `x*y**x` and `y**x` over `(-1, 2)` are left unevaluated.
- Integrals whose numerical check had been passing vacuously were left
  unevaluated once `nan` and infinite quadratures stopped counting as
  agreement. `2**log(z)` and `3**log(z)` from `-I` to `I` pass through the
  branch point `0` at the midpoint, which is a node of the rules. The
  quadrature on a complex segment now subdivides it where the arguments
  of its functions cross an axis. For `sqrt(z)*acoth((1 - z)/(z + 1))`
  over `(0, 1)`, the argument of `acoth` rounds to its singularity at the
  nodes next to an end. A non-finite value at such a node now counts as
  0, while one elsewhere still makes the quadrature untrusted. Their
  values (`2/9 - I*pi/3` for the second) are now checked and returned.
- The late antiderivative tried the heuristic Risch integrator on the
  rewritten logarithmic forms of `acoth(sqrt(x))` and `acosh(x)` before
  trying it on the integrand itself or the substitution `x = t**2`. That
  took up to 15 s and failed. `log(1 - sqrt(z)) - acoth(sqrt(z))` and
  `cos(sqrt(z) - 1) + acoth(sqrt(z))` over `(0, 1)` ran out of their
  budget, and `acosh(x)` over `(-3, -2)` did too when the machine was
  loaded. The rewriting route of `indefinite` now tries the fast typed
  methods on the rewritten forms, then the substitutions. The heuristic
  on the rewritten forms is now a method of its own, `rewritten
  heurisch`, tried after `heurisch`.
- That reordering left `sinh(a + b*log(c*x**n))**2` (FriCAS integ 10)
  unevaluated under a 20 s limit: the heuristic spent both of its
  budgets on the `sinh` and failed before it came to the exponentials,
  on which it answers in a few seconds. For integrands with hyperbolic
  functions and no inverse ones, whose rewritten forms are exponentials,
  the rewriting route tries the heuristic on the forms again, after the
  substitutions.
- The integral over the real line added its two halves under the
  conjunction of their conditions, even when the halves hold on
  disjoint regions. For `exp(-(x - mu)**2/(2*sigma**2))`, one half holds
  for `mu < 0` and the other for `mu > 0`. The sum is undefined at
  `mu = 0` and cancelled to `0`, so the result was `Piecewise((0, ...),
  (Integral(...), True))`. Such a sum is now dropped when its condition
  is false at every random real sample of the parameters, and SymPy's
  `sqrt(2)*sqrt(pi)*sigma` is returned instead.
- `solve` dropped real solutions of a system when `nonlinsolve` gave
  several families of solutions whose conditions could not be decided.
  The condition set around them required the coordinates of the last
  family, a complex branch of the cube root, to be in the domain, and
  applied this to every family.
  So `solve([x**2 - y**3 > 0, Eq(x**3 + y**3 + y**2 - 1, 0)], [x, y],
  domain=S.Reals)` did not contain `(1, 0)`, and `solve(Eq(x**3, y),
  [x, y], domain=Interval(-10, 10))` did not contain `(1, 1)`. The
  condition now requires the unknowns to be in the domain, and the
  condition set checks this for the coordinates of each family.

- `definite_sum` could return an unevaluated `Sum` whose limits are
  reversed for small `n` (found by an audit against Mathematica 12.2).
  `sum k*binomial(n, k)*harmonic(k)` had `Sum(1/(2**j*j*(j + 1)), (j, 2,
  n - 1))` for every `n >= 1`, so the sum ran from 2 to 0 at `n = 1`. The
  result was right only under SymPy's reversed-limit (Karr) convention,
  not under the empty-sum reading. The lower limit of such a sum is now
  lowered, with the terms taken out added back, so that the limits are in
  order from the first `n` possible. The `n` at which a sum is still
  reversed become cases of the `Piecewise`.

- `dsolve_linear` raised `IndexError` on `y'''' + y'''/(x + 2) + q*y'' = 0`
  with `q = (3*x**3 + 16*x**2 + 28*x + 17)/((x + 1)**2*(x + 2)**2)` (found
  by an audit against Mathematica 12.2). The equation in `y'` left after
  the reduction by the solution 1 went to SymPy's `dsolve`, which reduces
  it to the equation in `y''` again, and fails there: its power series
  comes out as `Eq(g(x), O(1))`, and `dsolve(Eq(f(x).diff(x), O(1)), f(x))`
  raises `IndexError`. An equation without `y` that was reduced by a
  constant solution is no longer given to `dsolve`, whose reduction would
  repeat it. An `IndexError` from `dsolve` leaves the solutions found. The
  result is `[1, x]`, a partial basis: the equation in `y''` has no
  Liouvillian solution.

- `definite_integral` with singularities or kinks whose position depends on
  the parameters (found by an audit against Mathematica 12.2):
  `1/(x**2 - c)` over `(0, 1)` with `c > 0` had a case under
  `sqrt(c) < 0`, which never holds. Its value was on the wrong branch of
  the logarithm. The SAT solver leaves the relations of a radical
  undecided, so the conjuncts are now also asked one by one. The
  integrals of `1/((x - a)*(x - b))` with `a < b` (SymPy lists the
  singularities as a `Union`), of `1/(x**3 - c**3)` with `c > 0` (the
  point `c` written `Abs(c**3)**(1/3)*sign(c**3)`) and of `log(Abs(x - c))`
  (the antiderivative sought again on every piece, the absolute value
  kept in the cases without a kink inside, the cases out of time) over
  `(0, 1)` were left unevaluated, or had only some of their convergent
  cases. A pole of a rational integrand inside the range now makes a case
  divergent at once. A closed bound of a case is made strict where its
  value is undefined (`c*log(-c)` at `c = 0`). The quadrature of the
  numerical checks splits at the points inside the range and no longer
  returns an infinite value.

- `dsolve_linear` (and the scalar solver behind the systems) reduces the
  order of a second order equation by a known rational or
  hyperexponential solution before running Kovacic's algorithm, which
  could take the whole time limit (30 s) on an equation whose second
  solution is a quadrature, such as `x*log(x) + ...`.

- `PiSigmaField.solve` stopped the recursion over the coefficients of a
  Π-extension at the first exponent without a solution, so the
  homogeneous equation `sigma(g) = a g`, solved by `c t**j` for a single
  `j`, had no solution: `binomial(n + 1, k)` was not recognised as a
  multiple of `binomial(n, k)` and became a second extension.
- The bases of the successive steps of `PiSigmaField.solve` are
  normalised: composed without it, the constants of the parameterized
  telescoping of `binomial(n + i, k)**2 H_k` had degree 530 in `n`
  (instead of 3) and took two minutes.
- The dispersion of the universal denominator in `PiSigmaField` is
  found from the irreducible factors (a factor `q(k + h)` equal to a
  factor `p(k)` fixes `h` by the second coefficients) instead of a
  resultant in `h`, which took two thirds of the four minutes of the
  creative telescoping of `(1 + 3 (n - 2k) H_k) binomial(n, k)**3`.
- The indicial polynomial at the roots of a factor `q` of the leading
  coefficient of a linear operator missed the factor `q'(c)**k` of each
  coefficient divisible by `q**k`, so the local exponents at the roots
  of a factor which is not monic and linear (`2*x + 1`, `x**2 + 2`) were
  wrong: `(2x + 1)**2 y'' - 8 y = 0` got the exponents `(1 +- sqrt(33))/2`
  instead of `2, -1`, and `rational_solutions` and
  `hyperexponential_solutions` missed `1/(2x + 1)`.
- The exponential parts at infinity of `hyperexponential_solutions`
  followed terms of any degree at every level of the recursion (each
  level transforming the operator again): an operator of order four did
  not finish in five minutes. The terms after the first now have lower
  degrees, which is also what makes the search exhaustive.
- `dsolve_linear` compared solutions with unevaluated integrals through
  `is_constant`, which simplified the integrals and could run SymPy's
  heuristic integrator for minutes; such ratios are now taken as not
  constant.
- The cylindrical algebraic decomposition could hang in SymPy's real root
  isolation: the real roots of a polynomial with several factors over a
  rational sample point came from `Poly.real_roots`, which refines the
  isolating intervals of all the factors against one another
  (`ComplexRootOf._reals_sorted`), and with intervals SymPy had cached
  from earlier questions that refinement did not end (the whole test
  suite hung twice in a decomposition which takes seven seconds alone).
  The roots of each irreducible factor are now isolated alone and merged
  by the exact comparison of the package
  (`sympy_extras.polys.cad.samplepoints.rational_real_roots`), in the
  stacks, the sample points over algebraic fields and the indexed roots
  of the cylindrical descriptions.

- `definite_integral` checks its last step too: the verified value went
  through `tidy` (`unpolarify`, `simplify`, `refine`, the rewriting of
  logarithms and powers) and the tidied form was returned unchecked, the
  only step after the quadrature on the way to the caller (the same
  simplification once turned `log(-exp_polar(I*pi))` into `2*I*pi` in the
  method which asks SymPy's `integrate`, which guards it since). The new
  `sympy_extras.integrals.marichev.checked_tidy` compares the tidied value
  with the untidied one at values of the parameters satisfying the
  assumptions and the condition of the value, under a quarter of the time
  limit, and keeps the untidied one when they differ; it needs no new
  quadrature. The comparison is the new
  `sympy_extras.integrals.conditions.numerical_verdict`, which tells
  "different" (`False`) from "nothing could be compared" (`None`: no
  sample, a pole, a value a rounding error decides), where
  `numerically_equal` answers `False` to both; a condition the solver has
  no instance of (`re(a) > 0`) is sampled by rejection. Only a difference
  which was seen rejects the tidied form, and nothing is compared when the
  numerical checks are off. The guard did not fire in the tests of
  `sympy_extras/integrals` (160 comparisons) nor in the census of 1141
  definite integrals (232 comparisons): no value changes.

- The continuous integration had failed on every push since 18 September:
  `definite_integral(log(sin(x)/x), (x, 0, pi/2))` takes 9 s of its limit
  of 15 s on the machine where the limits were chosen, and came out
  unevaluated on GitHub's machines (reproduced with `time_scale=0.4`). Its
  test failed, and the examples of the documentation, a later step, were
  skipped, which is how four stale examples went unnoticed. The workflow
  runs with `SYMPY_EXTRAS_TIME_SCALE=3`, and runs the documentation also
  when a test has failed.

- `definite_integral(1/x**2, (x, -1, 1), finite_part=True)` came out `oo`
  instead of `-2` since the divergences to a signed infinity are reported:
  the infinite value of the pieces was returned before the finite part (or
  the principal value) which was asked for was computed. The example was
  in `docs/integrals.md`, whose doctests had not been run in full: three
  other outputs of the documentation which had changed form, all of them
  right (`pi*c**2` for the area of a disc of radius `c` without its case
  distinction, `oo` for a divergent integral, an arctangent written
  otherwise), are brought up to date.

- `Ideal.is_maximal()` raised `NotImplementedError` ("no separating linear
  form was found") when none of five fixed linear forms separated the
  zeros, as for the five points `(0, 0), (1, -1), (2, -1), (3, -1), (2,
  1)`: the forms `x1 + t*x2 + t**2*x3 + ...` are now tried for as many `t`
  as it takes, and one of the first `(n - 1) d (d - 1)/2 + 1` separates `d`
  points. It returns `False` for an ideal of positive dimension, which
  raised too.

- The numerical checks of the package no longer rest on a value which a
  rounding error decides (`sympy_extras._numeric`: `reliable_form`,
  `reliable_value`). A constant sum which is exactly zero evaluates to a
  rounding error of either sign, which under a root next to a branch cut
  chooses the branch (`log(-2*sqrt(2) - 2*sqrt(z))` with `z = -6 + (-2 +
  sqrt(2))**2 + 4*sqrt(2)`, which is 0, is `log(2*sqrt(2))` plus `I*pi` at
  15 and 50 digits, minus `I*pi` at 20, 30 and 100), and `evalf` gives the
  part of an argument which is exactly zero as a small number with all its
  digits "significant" (`5.7e-29` at twenty digits, `-1.3e-48` at forty).
  The two guards written for sympy-extras#65 (`definite_integral`) and for
  the zero test (`is_zero`) are one routine now: the sums under a function
  or a fractional power which have no significant digit are written 0 when
  SymPy proves them zero (their real or imaginary part alone too), the
  parts of the arguments of logarithms, fractional powers and inverse
  functions which differ at a higher precision are rounding errors, and a
  value which still depends on one is refused. It is applied before the
  values of the symbols are substituted as well (SymPy's `log` of such a
  sum gives `zoo` or raises `RecursionError` in some runs). Found wrong in
  some runs before it: `numerically_equal` (the right closed form found
  different, `RecursionError` in other runs), the refutation of an
  identity at a point in `ask`, the solutions of `solve` "clearly not
  real" or "not satisfying their equation", the real roots of
  `solve_transcendental` (a root refused: SymPy's `is_real` of such a
  number is random too). Also through it: the antiderivative check of
  `integrate`, the forms of the roots in `integrate_by_ranges`, the signs
  decided numerically in `sympy_extras.integrals.residues`, `elliptic`,
  `slater` and `antiderivative`, the direction of an infinite limit.

- `is_zero` (`sympy_extras.simplify`) answered `False` for differences which
  are identically zero, `atan(x)**(1/3)` minus its form in logarithms and
  `sin(x)**(1/6)` minus its form in exponentials: the witness was the real
  sample point `x = -3`, where the base of the second power is a negative
  number whose imaginary part, exactly zero, evaluates to `1e-41` of either
  sign, so that the root took the other branch. A sample point at which
  the argument of a logarithm, of a fractional power or of an inverse
  function has a real or imaginary part without a significant digit is no
  witness any more (the answer is `None` there). Found by evaluating the
  verdicts of a random batch with Mathematica.

- `solve` returned `{(x, -sqrt(2)), (x, sqrt(2))}` for `[x**5 - x - 1 - y,
  y**2 - 2]`, the unknown `x` left free: `nonlinsolve` leaves an unknown
  it cannot solve for as it is (and gives `x`, `y` as polynomials in a free
  `z` for three equations in three unknowns with finitely many solutions,
  after 37 s for one with twelve). A polynomial system with rational
  coefficients, no parameter and finitely many solutions is now solved by
  its triangular decomposition first (`RegularChain.solutions`, the real
  points only over the reals: all the solutions by construction, in 2 s
  for the system above). For the other systems the points of `nonlinsolve`
  are substituted back in the equations, numerically at random values of
  the symbols they keep; a system they do not satisfy goes through the
  chains too (a chain with free variables whose polynomials have degree
  one in their main variables gives the family it parametrizes), and is
  returned as a `ConditionSet` of its equations when that is not possible,
  instead of the wrong points.

- `definite_integral` returned, in some runs, the right real value minus
  `2*I*pi` (or `zoo`) for the integral of `x/2 + sqrt(x**2 + 8)/2 -
  sqrt(x**2 + 4*x + 2)` from a root of the second radicand, and
  `integrate_by_ranges` a complex area for the region whose cell it is
  (issue #65). Two causes. The answer of SymPy's `integrate`, exactly
  wrong by `-2*I*pi`, passed the numerical check: it has the logarithm of
  `-2*sqrt(2) - 2*sqrt(z)` with `z` a sum which is exactly zero, to which
  `evalf` gives a rounding error whose sign chooses the branch (SymPy
  decides the sign of such a number at random, issue #25); `verify_numerically`
  now writes the sums which are exactly zero as 0 before it evaluates a
  value, and checks nothing when such a sum is not decided. And the
  integral reached SymPy only when the time limits had stopped the
  methods of the package, which is what changed from run to run:
  `quadratic_radical_antiderivative` allowed one radicand for a whole
  sum, and now takes a sum of radicals of different quadratics, so that
  the integral is answered at once by the table.

- `ask` answers `None`, not `True`, for `exp(-I*x) > 0` on `-1 < x < 1`:
  the sign analysis took the value `1` at `0` and the absence of zeros
  for a sign, where a complex-valued expression has none. Found by the
  fuzz of `sympy_extras.simplify`, which had split `log(u*exp(-I*x))` as
  if the exponential were positive.

- `sympy_extras._timeout.attempt` contains `ArithmeticError` too:
  `PrecisionExhausted` (SymPy's `evalf` unable to decide a sign inside
  `integrate`), a division by zero or an overflow come back as "not
  computed" instead of crashing `definite_integral` and
  `integrate_by_ranges` (#55).

- `integrate_by_ranges` no longer takes a non-radial integrand as
  radial: the comparison with the value on the axis is sampled in
  every orthant and under finite rotations, not on the positive orthant
  alone, where `Heaviside(x)`, `sign(x)` and `Abs(x)` agree with their
  radial candidates (`Heaviside(x)` over the unit disc is `pi/2`, not
  `pi`; #56). The axisymmetric route checks the invariance under finite
  rotations as well as under the infinitesimal ones, which a function
  constant off a set of measure zero passes (`Piecewise((1, x*y > 0), (0,
  True))` over the disc and `Heaviside(x)` on the circle with the
  Hausdorff measure gave `0` and `2*pi`; #57).

- `integrate_by_ranges` with `measure='hausdorff'` takes the dimension
  of the variety from the decomposition instead of from the number of
  equations, so that dependent equations (`Eq(y, x) & Eq(x - y, 0)`,
  `Eq(y, x) & Eq(y**2, x**2)`, the cylinder through the equator of the
  sphere) measure their curve instead of `0` (#58).

- `integrate_by_ranges` restricts the outer variables to where a solved
  bound is real: `y < log(x)` on `-1 < x < 1` means `0 < x < 1` (the
  integral of `exp(y)` there is `1/2`, not `0`; areas came out complex
  and the cube root `y > x**(1/3)` was taken real for `x < 0`; #59).

- `ask` answers `None`, not `True`, for `log(x) < 0` and `x**(1/3) < 2`
  under `-1 < x < 1`: the polynomial bounds of a logarithm or a root
  hold where it is real, and the facts must imply that (`u > 0` for
  `log(u)`, `u >= 0` for a root) before the abstraction is trusted, and
  the sign analysis declines a difference with a logarithm or a root not
  real on the whole domain (#61).

- The cylindrical route of `integrate_by_ranges` starts the radial range
  at the origin: `solve` gave `(-sqrt(a), sqrt(a))` for `rho**2 < a` with
  `a` symbolic, and the integrand, odd in `rho`, integrated to `0` (the
  volume under the paraboloid `z < a` with `a > 0` is `pi*a**2/2`; #60).

- The `Piecewise` of `integrate_by_ranges` labels the cells of the
  parameters by their roots in explicit form (`a > sqrt(2)`) instead of
  by the signs of the projection polynomials, which do not tell `a <
  -sqrt(2)` from `a > sqrt(2)`: the value of one cell was attached to the
  other whenever a projection polynomial with two real roots did not
  factor over the rationals (`(x**2 < 2) & (x < a)` at `a = 2` gave `0`
  instead of `2*sqrt(2)`, the disc of radius `sqrt(2)` cut by `x < a`
  likewise; #62).

- `integrate_by_ranges` drops the equations and non-equations in the
  integration variables under the Lebesgue measure (`Ne(p, 0)` is true,
  `Eq(p, 0)` false, up to a set of measure zero): a box cut along the
  curve of a `Ne` was decomposed along it, with algebraic bounds whose
  logarithms ran out of memory (#63). `real_logarithms` decides the sign
  of a numeric argument numerically instead of expanding it.

- `IntegralByRanges` with `measure='hausdorff'` or a `dimension` can be
  rebuilt from its arguments, so `subs`, `xreplace`, `copy.deepcopy` and
  pickling work; the integration variables are bound (`free_symbols`
  excludes them, `subs` leaves them alone; #64).

- `sympy_extras._timeout`: the special-function patterns of SymPy's
  `manualintegrate` are built before a limit is set, like the Meijer G
  table. SymPy builds them on first use, the wildcards first and the
  patterns after, and a limit hit in between left the wildcards in
  place and the patterns empty: the next call doubled the wildcards
  and every special-function rule (`exp(exp(x))` to `Ei(exp(x))`)
  failed for the rest of the process. The recursion marks which a limit
  or an error leaves in the cache of `integral_steps` (the integrand
  it was working on, `DontKnowRule` for it ever after) are cleared
  before a limit is set as well.

- `is_antiderivative` trusted a candidate in complex form (`I`, a polar
  number the real-form rewriting could not clear) on points of one sign
  only: with a non-integer sample of the `r` of `exp(a*x**r)` every
  `x < 0` is complex and skipped, and SymPy's polar incomplete gamma, an
  antiderivative for `x > 0` and the negative of one for `x < 0`, passed.
  Such a candidate now needs tested points of both signs, the parameters
  sampled again to find them. The numerical check also took a point where
  the integrand is `-2e-48 + 4e-49*I` as real (the imaginary part below
  an absolute threshold while a fifth of the value) and its vanishing
  difference as a test: the imaginary part must be negligible next to
  the value as well, and a negligible value is no test.

- `numerically_equal` compared the values as Python complex numbers, and
  `abs()` overflowed for the 1e300 of `exp(A*x**r)` at a sampled point,
  refusing a right antiderivative; it compares SymPy floats now. The
  check also draws points inside the real domain of the integrand
  (the radicands and logarithm arguments positive, from the sampler of
  the assumptions) when its fixed points miss a parameter-dependent
  interval, and samples the parameters again when a sample leaves it
  undecided.

- `sympy_extras.integrals.rewriting` combined the nested power
  `(z**r)**p` into `z**(r*p)` without `z > 0`, and wrote `acosh(u)` as
  `log(u + sqrt(u**2 - 1))`, which is `acosh(-u)` for `u < -1` where the
  function is `acosh(-u) + I*pi`: the census's `exp(c*(z**r)**(1/r))**v`
  came out as `exp(c*v*z)/(c*v)`, wrong at `z < 0` for an even `r`, and
  `exp(acosh(z))` with the wrong sign of the radical for `z < -1`. The
  identity needs the assumption now, and the inverse hyperbolic functions
  take SymPy's logarithm forms, the functions' branches on the whole real
  line. (Both passed the check because the integrand is complex at the
  negative test points for a generic exponent, and SymPy's assumptions
  cannot tell `exp(acosh(z))` real for `z < -1`.)

- `taylor_coefficient` took the formula of `fps` as valid from the first
  term: for `(exp(4*x) - exp(-4*x))**2` the formula holds from `k = 3`
  and gives 2 at `k = 0`, where the series has no term, so the series
  route made the integral over `(0, 1)` `sinh(8)/4`, 2 too much
  (`sinh(8)/4 - 2` is right), and for `1/(x**2 + x + 1)` `fps` answers
  `(-1)**k`, the series of `1/(x + 1)`, which made the integral of
  `(1 - x)/(x**2 + x + 1)` over `(0, 1)` `log(4) - 1` (HOL-Py's
  `euler_log_sin06`; `sqrt(3)*pi/6 - log(3)/2` is right). The formula is
  now checked term by term against the Taylor expansion from `series`
  and refused on a mismatch; `fps` failing inside its hypergeometric
  algorithm (a `KeyError` on `2**(-x)`) is a refusal too, not a crash.

- `definite_integral(exp(-a*t)*exp(-s*t), (t, 0, oo), a + s > 0)` went
  through Parseval's formula with two exponential kernels and answered
  under the condition `a > 0` (`(a > 0) & (s/a > 0)` in a `Piecewise`)
  instead of `1/(a + s)`: the exponential factors of a product are
  combined first, and the expanded form the Mellin method reads keeps
  them whole (`expand` wrote `exp(-(a + s)*t)` as the two factors again:
  `(1 - 2*a*t)*exp(-(a + s)*t)/sqrt(t)` is `s/(a + s)**(3/2)` under
  `a + s > 0`, with no condition on `a`).

- `sympy_extras._timeout.TimeLimitExceeded` is a `BaseException`: SymPy's
  routines catch `Exception` in places (the heuristics of `integrate`,
  the simplifiers), and the limit, once swallowed there, was gone for the
  rest of the computation (integrals ran for hundreds of seconds under a
  limit of twenty).

- `sympy_extras.integrals.conditions.decide` settles an alternative which
  is a conjunction: the Mellin conditions on two scales come as
  `(Abs(arg(a)) <= pi/2 & Abs(arg(v)) < pi/2) | ...`, left undecided under
  `a > 0`, `v > a` (`exp(-u*v)*besselk(0, a*u)` over `(0, oo)` stayed a
  `Piecewise`).

- `tidy` writes `besseli(-n, z) - besseli(n, z)` as `2*sin(pi*n)*besselk(n, z)/pi`
  (the definition of `K_n` for a non-integer order), so that the value
  of `t**(n - 1)*exp(-a/t - s*t)` over `(0, oo)` is
  `2*a**(n/2)*besselk(n, 2*sqrt(a*s))/s**(n/2)` (Maxima's `specint` 174)
  and not a quotient by `sin(pi*n)`, `0/0` at every integer order.

- `real_logarithms` crashed on a logarithm with a complex argument (the
  relation `argument < 0` cannot be formed: Wester's
  `x*exp(-p*x**2 + 2*x*(atan(43*sqrt(771)/2313)/3 + pi/6))`); such
  arguments are left alone.

## 0.0.2 - 2026-09-12

### Added

- `sympy_extras.integrals`: definite integration by the Marichev–Adamchik
  method. `sympy_extras.integrals.mellin` represents Mellin transforms as
  quotients of gamma functions with their strips of convergence
  (`GammaQuotient`, a table of thirty kernels checked against Mathematica,
  SymPy and quadrature, `mellin_transform`); `slater` turns a quotient into
  a Meijer G-function (Gauss's multiplication formula for rational
  coefficients of `s`) and expands the G-function by Slater's theorem with
  the `|z| < 1` case distinction decided by the assumptions
  (`mellin_barnes`, `slater_expansion`); `marichev` integrates over
  `(0, oo)`, `(0, 1)` and `(1, oo)` a power of `x` times at most two kernels
  (Parseval's formula) with logarithms as derivatives in the exponent
  (`mellin_integrate`); `residues` does rational, Fourier-type and
  trigonometric integrals by the residue theorem; `definite`
  (`definite_integral`) cuts the range at the kinks of `Abs`, `sign`,
  `Heaviside`, `Max`, `Min` and `Piecewise` and at the singularities inside
  it, maps ranges and changes variables, and asks SymPy's `integrate` last,
  keeping its answer only when a numerical check passes. The conditions
  on the parameters are returned in a `Piecewise` or decided by the
  assumptions. `regions` (`IntegralByRanges`, `integrate_by_ranges`)
  integrates over regions described by polynomial inequalities, decomposed
  into cylindrical cells by the CAD, with parameters giving a case
  distinction.

- The other methods of definite integration: `sympy_extras.integrals.telescoping`
  (the Almkvist–Zeilberger algorithm: creative telescoping for
  hyperexponential integrands, the ODE of a parametric integral and its
  solution with initial conditions), `sympy_extras.integrals.parametric`
  (differentiation under the integral sign, with the constant fixed at a
  value of the parameter), `sympy_extras.integrals.antiderivative` (an
  antiderivative evaluated by one-sided limits at the endpoints, at the
  singularities of the integrand and at the discontinuities of the
  antiderivative), all tried by `definite_integral` before SymPy's
  `integrate`; `sympy_extras.integrals.brackets` (Ramanujan's master
  theorem from the formal power series of a factor, the method of brackets
  for products of two series) as a second source of Mellin transforms;
  `sympy_extras.integrals.recognize` (a closed form conjectured from a
  high-precision quadrature by PSLQ, `definite_integral(...,
  recognize=True)`, off by default).

- `sympy_extras.integrals.risch`: the transcendental Risch algorithm
  ported from Aaron Meurer's unmerged SymPy pull requests sympy/sympy#30180,
  #30221 (the remaining exp-log cases of Bronstein) and #30292 (the
  hypertangent cases and the coupled differential system), self-contained
  on SymPy 1.14 with the tests of the branches, under SymPy's BSD licence
  with attribution; `risch_antiderivative` and `is_nonelementary` are the
  typed entry points and the antiderivative method of `definite_integral`
  uses it first. The ported modules are strictly typed like the rest of
  the package (issue #54), with the annotations of Aaron Meurer's branch
  `risch-typing` (sympy/sympy#30282) as the starting point.

- `sympy_extras.integrals.validated`: validated numerical integration
  (composite Simpson and five-point Gauss–Legendre with the derivatives
  enclosed in interval arithmetic in centred form, a proved error bound;
  algebraic and logarithmic endpoint singularities bounded by closed
  forms or removed by power substitutions, removable singularities by the
  Taylor remainder, infinite ranges by the exponential and rational maps
  with oscillatory tails integrated by parts), `definite_integral(...,
  numeric=True)` as the answer of last resort for integrals without
  parameters; thirty digits of `exp(-x**2)` on `(0, 1)` in a second.

- `sympy_extras.integrals.reduction`: reduction-based creative telescoping
  for hyperexponential integrands (Hermite reduction with the shell of
  integer residues and the polynomial reduction of Bostan–Chen–Chyzak–Li–Xin),
  minimal-order telescopers without a certificate bound, tried before the
  ansatz of `telescoping`.

- `sympy_extras.integrals.algebraic`: algebraic integrands of genus zero
  by rationalising substitutions (Euler's substitutions, roots of Möbius
  functions, Chebyshev's binomial differentials).

- `IntegralByRanges` scales ellipses, ellipsoids and shifted discs to the
  radial case, integrates cylinder-like regions in cylindrical coordinates,
  and allows unbounded outer variables in the Fubini route.

- `sympy_extras.integrals.tables`: fifty-eight entries of Gradshteyn and
  Ryzhik with their conditions, matched first by `definite_integral`, each
  checked numerically in the tests.

- `definite_integral(..., finite_part=True)`: Hadamard's finite part of a
  divergent integral, from the antiderivative with the divergent terms of
  the excision at each singularity dropped.

- `sympy_extras.integrals.elliptic`: square roots of cubics and quartics
  reduced to Legendre's elliptic integrals (Byrd–Friedman's substitutions,
  complete and incomplete forms, `elliptic_pi` for simple poles);
  radicands with a pair of complex roots (Byrd–Friedman 240, 241, the
  bilinear substitution onto `cos(theta)`), polynomial and rational
  numerators by the recurrences 310-318 (incomplete powers, multiple
  poles), symbolic parameters with the triangle inequalities as facts;
  `1/sqrt(x**3 + 1)` over `(0, oo)` is `gamma(1/6)*gamma(1/3)/(3*sqrt(pi))`;
  quartics with no real roots (Byrd–Friedman 267, the bilinear map and
  `t = lambda*tan(theta)`; `1/sqrt((x**2 + 1)*(x**2 + 4))` over the real
  line is `elliptic_k(3/4)`) and the irrational quadratic factors of
  numeric quartics from their `CRootOf` roots.

- `sympy_extras.integrals.series`: series expansion of a factor and termwise
  integration with the series summed in closed form (`summation`, the
  Zeilberger and polygamma-series algorithms, hypergeometric closed forms);
  Fourier series of the classical table (`log(sin(x))`, `log(cos(x))`,
  `log(tan(x))`, `log(1 - cos(x))`, `x`, `x**2`, `Abs(sin(x))`, ...,
  Gradshteyn–Ryzhik 1.441-1.444) integrated termwise, against each other
  and against harmonics by orthogonality, and against any other factor
  through the moments of the harmonics, with the Clausen sums as
  polylogarithms and the rational sums by partial fractions
  (`x*log(sin(x))` over `(0, pi/2)` is `-pi**2*log(2)/8 + 7*zeta(3)/16`).

- `IntegralByRanges(..., measure='hausdorff')`: integrals over curves and
  surfaces given by one equation among the conditions (the surface measure
  `sqrt(1 + |grad phi|**2)` on the explicit branch of the section of the
  CAD), `Eq(x**2 + y**2, 1)` has length `2*pi` and the paraboloid
  `Eq(z, x**2 + y**2)`, `z < 1` area `pi*(5*sqrt(5) - 1)/6`; cells bounded
  by monotone non-polynomial conditions (`y**2 < exp(x)`) solved for the
  bounds.

- `sympy_extras.integrals.asymptotic`: asymptotic expansions of parametric
  integrals (Watson's lemma, Laplace's method to any order, the leading
  term of the stationary phase), `asymptotic_integral`.

- `sympy_extras.integrals.dfinite`: Chyzak's algorithm (creative
  telescoping for D-finite integrands by Koutschan's ansatz on the closure
  of the factors), `chyzak`, `dfinite_ode`, `dfinite_integral`, tried by
  `definite_integral` for parametric integrands which are not
  hyperexponential.

- `sympy_extras.integrals.laplace`: the operational rules of the Laplace
  transform (division and multiplication by `t`, the shifts, periodic
  integrands, convolutions) for `g(t)*exp(-s*t)` over `(0, oo)`.

- `sympy_extras.integrals.contours`: the rectangular contour for
  `x**n*exp(k*x)*R(exp(c*x))` over the real line, the sector contour for
  `x**a/(b + c*x**n)` with symbolic exponents, and the indented contour
  for `R(x)*sin(k*x)` with simple real poles cancelled by the sine.

- `sympy_extras.integrals.transformations`: Frullani's theorem and Glasser's
  master theorem (with the Cauchy–Schlömilch transformation), applied by
  `definite_integral` before the range is cut at singularities.

- `sympy_extras.integrals.periodic`: the integral of a trigonometric
  integrand over whole periods as `2*pi*k` times the constant Laurent
  coefficient of its form in `exp(I*x)` (`exp(cos(x))*cos(sin(x))` over a
  period is `2*pi`, `exp(a*cos(x))*cos(n*x)` is `2*pi*besseli(n, a)`).

- `IntegralByRanges` integrates radial integrands over discs, annuli and
  balls in polar and spherical coordinates, and regions whose conditions
  are linear in the last variable (`y < exp(x)`) by Fubini's theorem with
  the bounds solved for it, before the cylindrical decomposition.

- `definite_integral` substitutes the equalities among the assumptions
  before integrating (a formula valid for generic parameters fails on
  `Eq(n, m)`), and contains the internal failures of SymPy 1.14 met on the
  datasets (the assertion of the LRA solver reached through `ask`, the
  cache wrapper of `meijerint`, a division by zero in `evalf`).

- `definite_integral` reads the integrand in rewritten forms (trigonometric
  products as sums, hyperbolic functions as exponentials, inverse
  hyperbolic functions as logarithms, orthogonal polynomials expanded),
  knows the Mellin transform of `log(1 - x)` on `(0, 1)`, computes Cauchy
  principal values with `principal_value=True`, and handles symbolic
  endpoints through the antiderivative (items of issue #53).

- `definite_integral(..., regularize=True)`: analytic regularisation of
  the Marichev–Adamchik method, the strips of convergence dropped and the
  gamma quotient continued analytically (Hadamard's finite part of a
  divergent Mellin-type integral, `x**(-3/2)*exp(-x)` over `(0, oo)` is
  `-2*sqrt(pi)`); products of three kernels one of which is trigonometric
  or hyperbolic, through exponentials with complex scales whose argument
  conditions are decided by their real parts (`exp(-a*x)*sin(b*x)*
  besselj(0, x)` over `(0, oo)`).

- `sympy_extras.integrals.exponential`: `x**(v - 1)*exp(a*x**n + b)` with
  a symbolic `v` by the incomplete gamma function in real forms (no polar
  numbers: `uppergamma` for `a < 0`, the confluent series
  `x**v*hyper((s,), (s + 1,), a*x**n)/v` otherwise), reduced to the
  elementary, `Ei` and error-function cases where they apply
  (`x**2*exp(x**2)` is `x*exp(x**2)/2 - sqrt(pi)*erfi(x)/4`); polynomials
  times `exp(a*x**2 + b*x + c)` by the completed square; rational
  functions and binomials of an exponential by `u = exp(c*x)` through the
  typed rational integrator; every result checked by differentiation and
  fourteen against Mathematica. Tried by `indefinite_integral` after the
  radical table (the census's largest open family, 501 integrands with
  symbolic exponents).

- `sympy_extras.integrals.rewriting`: canonical forms of an integrand
  (powers of positive bases and of exponentials as one exponential,
  hyperbolic functions as exponentials, inverse hyperbolic functions as
  real-branch logarithms, radicals of products combined where the
  radicands are nonnegative, `Abs` by a sign the assumptions fix) and the
  substitutions `x = t**k`, `u = exp(c*x)`, `x = exp(t)` with their back
  substitution, each checked against the integrand; `indefinite_integral`
  runs the typed methods on them before SymPy's routes
  (`1/(x**(1/3) + sqrt(x))`, `sqrt(x)/(1 + x)`, `2**x*cosh(x)`).

- `sympy_extras.integrals.heurisch`: a strictly typed port of SymPy's
  heuristic Risch integrator (Bronstein's poor man's integrator), every
  result verified by differentiation, floating-point coefficients
  refused, the logarithms of conjugates written as arctangents, the
  candidate table always on and extended to the error functions of any
  completed square, `Ei`, `Si` and `Ci`, the degree bound raised once
  before giving up, the component order deterministic; sixty-six
  integrands of Gradshteyn–Ryzhik's chapter 2 families verify in twelve
  seconds, among them `1/sqrt(2*x - x**2)`, `1/sqrt(x**2 + 2*x + 5)` and
  `x**2*sqrt(x**2 + 1)`, which SymPy's `heurisch` leaves. Tried by
  `indefinite_integral` before SymPy's.

- `sympy_extras.integrals.trigonometric`: a typed integrator for products
  of powers of trigonometric and hyperbolic functions (the raising and
  lowering formulas, `tan`, `sec`, `csc`, `cot` and their hyperbolic
  counterparts), rational functions of `sin` and `cos` by `t = tan(x/2)`
  and of `sinh`, `cosh` by `u = exp(x)` through the typed rational
  integrator, products with polynomials and exponentials, and
  polynomials times inverse trigonometric and hyperbolic functions by
  parts, every result checked by differentiation (SymPy's `trigintegrate`
  as the starting point); `tan(x)/(1 + sin(x))` and
  `cos(x)**2/(1 + sin(x)**2)`, unevaluated or timed out in SymPy, take a
  second. Tried by `indefinite_integral` before the Risch algorithm.

- `sympy_extras.integrals.indefinite`: `indefinite_integral(f, x)`, the
  antiderivative by the typed methods of the package in turn (rational
  functions, radicals of a quadratic, the Risch algorithm, the heuristic
  Risch integrator, Trager's algorithm) and SymPy's routes last, every
  candidate checked by differentiation (`is_antiderivative`) and
  rewritten to a real form when it carries `I` for a real integrand;
  the `Integral` is returned unevaluated rather than a wrong
  antiderivative.

- `sympy_extras.integrals.radicals`: real antiderivatives of
  `x**n * Q**(m/2)` with `Q` quadratic, by the reduction formulas of
  Gradshteyn–Ryzhik 2.26, tried before the Risch port and SymPy and early
  in the driver; with them, and three fixes on the way (the leak guard of
  the one-sided limits refused the symbol of a symbolic bound, the
  singularity search could not form an interval with symbolic ends, and
  the sampler of the numerical check had no point under an irrational
  bound such as `x > -sqrt(2)/2`), the slices of a region between
  algebraic bounds evaluate: `Integral(2*sqrt(1 - y**2), (y,
  -sqrt(1 - x**2), x))` is `asin(x) + asin(sqrt(1 - x**2))` for
  `-sqrt(2)/2 < x < 0`, and the three intersecting cylinders, with no
  axis of symmetry, have volume `8*(2 - sqrt(2))` through the
  decomposition in half a minute.

- `definite_integral` integrates a sum term by term when the whole
  defeats every method, keeping the value only when every term is finite
  and the total passes the numerical check: the difference of two arcs
  `sqrt(x)*sqrt(2 - x) - sqrt(1 - x)*sqrt(x + 1)` on `(1/2, 1)`, whose
  antiderivative is a complex `Piecewise`, is `sqrt(3)/4 - pi/12`, and the
  union and symmetric difference of two overlapping discs in
  `IntegralByRanges` now evaluate (`4*pi/3 + sqrt(3)/2` and
  `2*pi/3 + sqrt(3)`).

- `sympy_extras.integrals.trager`: Trager's algorithm for integrands
  rational in `x` and one square root of a polynomial (the Hermite
  reduction with the integral basis, the Rothstein–Trager resultant of
  the residues, logarithms of prescribed divisor by Newton lifting,
  torsion up to Mazur's bound on curves of genus one),
  `trager_antiderivative`, `trager_reduce` and
  `is_nonelementary_algebraic`; `definite_integral` takes the
  antiderivative from it (`(x**2 - 1)/((x**2 + 1)*sqrt(x**4 + 1))` over
  `(0, 1)` is `-sqrt(2)*pi/8`).

- `sympy_extras.integrals.summability`: Abel, Cesàro `(C, k)` and Gaussian
  means of divergent oscillatory integrals, `definite_integral(...,
  summability='abel')` (`sin(x)` over `(0, oo)` is 1, `x*sin(x)` is 0 by
  `(C, 2)`, `sin(x)**2` has no mean).

- `sympy_extras.integrals.mellin`: kernels for the Airy function `Ai`, the
  polylogarithms `Li_n(-x)`, the Fresnel integrals `S` and `C`,
  `erfc(x)*exp(x**2)` and the products of two Bessel functions of one
  argument (`J_mu*J_nu`, `K_mu*K_nu`, `I_mu*K_nu`, `J_nu*Y_nu`,
  `J_nu*K_nu`, so that `exp(-a*x)*besselj(0, x)**2` over `(0, oo)` is
  `2*elliptic_k(-4/a**2)/(pi*a)` and `x**2*besselk(nu, x)**2` is
  `pi**2*(1 - 4*nu**2)/(32*cos(pi*nu))`), checked against Mathematica and
  quadrature; the
  Laplace transform of `Ai` comes out as real confluent series (the
  `lowergamma` of a polar argument `hyperexpand` writes is rewritten).

- `sympy_extras.integrals.asymptotic`: Laplace's method with several
  maxima and maxima of any order, the uniform Airy and error-function
  expansions of Chester–Friedman–Ursell for coalescing stationary points
  (`asymptotic_integral(..., uniform=True)`), and steepest descent through
  complex saddle points (`steepest_descent`).

- `sympy_extras.integrals.axisymmetric`: region integrals with a
  rotational symmetry reduced to their profile in the half-plane of the
  radius (the group of variables entering through the sum of their
  squares only, decided by the infinitesimal rotations, becomes `rho > 0`
  with the weight of the unit sphere `S**(k-1)` times `rho**(k-1)`), for
  the Lebesgue and the Hausdorff measure: two balls a distance 1 apart
  meet in `5*pi/12`, the ball cut by the paraboloid `z = x**2 + y**2` has
  volume `5*pi*(3 - sqrt(5))/12`, the cap `z > 1/2` of the unit sphere
  area `pi`, two unit spheres meet in a circle of length `sqrt(3)*pi`,
  and two unit 4-balls a distance 1 apart in `pi*(8*pi - 9*sqrt(3))/24`,
  each in a second or two where the decomposition took twenty seconds or
  timed out; a ball cut by planes with a common normal goes through the
  frame along the normal, scaled so that the offsets stay rational (the
  slab `-1 < x + y + z < 1` of the unit ball has volume
  `16*sqrt(3)*pi/27`, the unit sphere meets the plane `x + y + z = 1` in a
  circle of length `2*sqrt(6)*pi/3`). Numeric cell bounds of degree at most four are written in
  radicals rather than as `CRootOf` (the bug: `definite_integral` left an
  integral up to `CRootOf(4*x**2 - 3, 1)` unevaluated).

- `IntegralByRanges`: polynomials over bounded polytopes integrated
  exactly by vertex enumeration, a pulling triangulation and Dirichlet's
  formula on the standard simplex (ten times faster than the
  decomposition on a pentagon), and `dimension=n` with a symbolic `n` for
  radial integrands (the unit ball has volume `pi**(n/2)/gamma(n/2 + 1)`,
  the Gaussian over `R**n` is `pi**(n/2)`).

- `sympy_extras.integrals.series`: Fourier series computed for factors
  outside the table (the coefficients as integrals with a symbolic index
  in the orthogonal systems of the range) and the parametric entries
  `log(P + Q*cos(x))`, `1/(P + Q*cos(x))` (Gradshteyn–Ryzhik 1.447-1.448):
  `x**2/(1 - 2*a*cos(x) + a**2)` over `(0, pi)` is
  `pi*(pi**2/3 + 4*polylog(2, -a))/(1 - a**2)` for `a < 1`,
  `x*log(1 - 2*a*cos(x) + a**2)` is `2*polylog(3, a) - 2*polylog(3, -a)`.

- `IntegralByRanges`: curves and surfaces given by several equations with
  `measure='hausdorff'` (the Gram determinant of the graph
  parametrisation; Viviani's curve has length `4*sqrt(2)*elliptic_e(1/2)`),
  cubic cell boundaries in trigonometric or hyperbolic form, and the
  reordering of the variables when a bound has no explicit form
  (`x**3 + y**3 < 1` in the first quadrant has area
  `2**(1/3)*gamma(1/6)*gamma(1/3)/(12*sqrt(pi))`).

- The benchmark driver `definite_integrals` of sympy-extras-benchmarks
  gained `--extras` to run `definite_integral` on the four integration
  datasets; the results are in `benchmarks/README.md`.

### Fixed

- `sympy_extras._timeout` builds SymPy's table of Meijer G-function
  representations before setting a time limit: a limit hit during the
  build left the global table truncated, after which every later
  integration of an exponential went astray (the Mellin transform of
  `exp(-x)` came out as `uppergamma(s, 0)` on the whole plane, and the
  divergent `x**(-3/2)*exp(-x)` over `(0, oo)` got the value `-2*sqrt(pi)`
  after an interrupted integration).

- `ask(element(e, S.Reals))` no longer answers `True` for an expression in
  real variables which is not a polynomial with rational coefficients
  (`(a + I*b)**2` with `a` and `b` real).

- `sympy_extras.integrals.elliptic` evaluates the elementary primitive of
  the odd part exactly at the roots of the radicand: the value at `s = 0`
  was written with `sqrt(W(0))` as a nested radical SymPy does not see is
  zero, and the later rationalisation, whose factorisation draws random
  evaluation points, turned it into `log(1)`, `log(-1)` or `zoo` from run
  to run (the integral of `x/sqrt((x - 3)*(x - 2)*(x**2 + 1))` over
  `(3, 5)` came out with a spurious `pi*I` or as `nan` in about one run
  in three).

- Slater's expansion on the unit circle `|z| = 1` is used only when every
  hypergeometric series converges there: `Integral(airyai(x)**2, (x, 0,
  oo))` came out as `zoo` from Gauss's summation of divergent series, and
  the driver now refuses a value `zoo` or `nan` from any method.

## 0.0.1 - 2026-09-10

First release.

### Added

- [docs/comparison.md](docs/comparison.md): seventy questions answered by
  sympy-extras and not (or wrongly) by SymPy, with both answers, generated
  and checked by `benchmarks/comparison.py`; the sympy-extras side is
  doctested.

- `benchmarks/fuzz.py`: a randomised driver which cross-checks one part of
  the package at a time (`convergence`, `parametric-convergence`, `sums`,
  `isolation`, `solve`, `ask`, `limits`, `thue`, `ode`, `refine`) against
  an oracle which shares no code with it -- partial sums computed term by
  term with mpmath, brute force enumeration, sign changes on a fine grid,
  sampling of the solution set, `checkodesol`, or SymPy asked the
  parameter-free question a parametric answer specialises to. The three
  bugs listed under *Fixed* come from it.

- The remaining items of the implementation notes: `sympy_extras.solvers.thue_equation`
  (Thue equations by Baker's method: units of the order by enumeration
  and saturation, Baker–Wüstholz, de Weger's reduction with an exact
  LLL), `sympy_extras.solvers.second_order` (integrating factors
  `mu(x, y)` and `mu(y')`, Lie's linearisation test, the fibre preserving
  transformation to `u'' = 0`, rectification of commuting symmetries,
  `dsolve_second_order`), `sympy_extras.solvers.abel` (relative and
  absolute invariants, equivalence of Abel equations with the
  transformation, the AIR class through a particular solution or a
  representative; `abel_ode` uses it for non-constant invariants and no
  longer runs the separable-class search on them),
  `sympy_extras.concrete.eulersums` (Euler sums in zeta values,
  `polygamma_series`, `polygamma_integral_representation`). The Riccati
  solver tries the special functions before Kovacic's algorithm.
- More of the algorithms in Mathematica's implementation notes:
  `sympy_extras.solvers.isolation` (real roots of transcendental
  functions isolated exactly, `TranscendentalRoot` objects returned by
  `solve` when `solveset` gives a `ConditionSet`, inequalities solved
  through the roots), `sympy_extras.solvers.dae` (linear
  differential-algebraic equations with constant coefficients through
  the core-nilpotent decomposition of the pencil, `dsolve_dae`,
  `dae_index`, `dae_matrices`), `sympy_extras.concrete.convergence`
  (`sum_convergence`, `product_convergence`, `is_convergent`: the
  condition on the parameters for convergence, by the ratio, Raabe,
  Bertrand, root, power comparison, Leibniz and integral tests),
  `sympy_extras.concrete.dirichlet` (`dirichlet_series` for the
  arithmetic functions, alternating signs and logarithmic factors),
  `sympy_extras.assumptions.limit_seq` (sequence limits with assumptions
  and case distinctions, negative bases handled), `ask` deciding linear
  formulas by Loos–Weispfenning virtual substitution before the CAD,
  `refine` knowing the residues of integer polynomials
  (`(-1)**(n**2 + n)`, `Mod(n**3 - n, 6)`). The Lambert W fallback of the
  transcendental solver returns both real branches
  (`solve(exp(x) - x - 2, x, x > 0)` was empty).
- Quadratic virtual substitution (Weispfenning) in
  `sympy_extras.polys.virtual_substitution` (`eliminate_quadratic`,
  `virtual_substitution_elimination`), used by `resolve` before the CAD;
  `sympy_extras.concrete.qhyper` with q-Pochhammer symbols, q-binomial
  coefficients, the q-Gosper and q-Zeilberger algorithms;
  `sympy_extras.concrete.rational` with Abramov's decomposition of
  rational summands and `rational_sum`. `AGENTS.md` records the standing
  instructions of the maintainer.

- `sympy_extras.solvers.special` (Bessel, Whittaker and hypergeometric
  solutions of second order linear equations recognised through the
  normal-form invariant), `sympy_extras.solvers.first_order` (Abel, Chini
  and d'Alembert–Lagrange equations), `sympy_extras.solvers.linear_systems`
  (cyclic vector, rational and general solutions of `Y' = A Y`), Riccati
  equations linearised and solved through the linear solvers,
  exponential parts at infinity from the Newton polygon in
  `hyperexponential_solutions`, Lambert W fallback in the transcendental
  solver, and the Kamke driver trying these solvers after `dsolve`.

- Differential equations, sums, series and limits, after the same
  implementation notes: `sympy_extras.solvers.kovacic` (Kovacic's
  algorithm, the three cases), `sympy_extras.solvers.linear_ode`
  (polynomial, rational and hyperexponential solutions of linear ODEs
  with polynomial coefficients, first order right factors, reduction of
  order, `dsolve_linear`), `sympy_extras.solvers.charpit` (complete
  integrals of first order nonlinear PDEs), `sympy_extras.concrete.zeilberger`
  (Zeilberger's algorithm, WZ certificates, `zeilberger_sum`),
  `sympy_extras.assumptions.limit` and `series` (statement assumptions,
  `Piecewise` case distinctions).
- Exact equation solving and reduction, after the list of algorithms in
  Mathematica's implementation notes ([docs/reduce.md](docs/reduce.md)):
  `sympy_extras.polys.virtual_substitution` (linear quantifier elimination
  by virtual substitution, used first by `resolve`),
  `sympy_extras.polys.comprehensive` (comprehensive Gröbner systems of
  Kapur–Sun–Wang, existential elimination and simplification over the
  complex numbers, `resolve(..., domain=S.Complexes)`),
  `sympy_extras.solvers.integers` (Hermite normal form with transform,
  linear Diophantine systems, Hilbert bases and minimal nonnegative
  solutions by Contejean–Devie, Cooper's algorithm,
  `resolve(..., domain=S.Integers)`, integer systems in `solve`),
  `sympy_extras.solvers.transcendental` (transcendental equations and
  inequalities reduced to polynomial ones through kernels and inverse
  images, with the parameters' assumptions, used by `solve`),
  `sympy_extras.polys.roots` (roots in radicals of decomposable
  polynomials). `ask` decides the reality of roots and logarithms itself
  (SymPy's `ask(Q.real(sqrt(a - 2)), Q.positive(a))` is `True`).

- `sympy_extras.polys.cad`: cylindrical algebraic decomposition (CAD) of
  real space adapted to a set of polynomials with rational coefficients, with
  McCallum's and Hong's projection operators, exact real algebraic sample
  points and the lifting phase (`cylindrical_algebraic_decomposition`, `CAD`,
  `CADCell`, `NotWellOriented`, `projection_sets`, `mccallum_projection`,
  `hong_projection`, `squarefree_basis`, `SamplePoint`).
- `sympy_extras.polys.cad`: quantifier elimination and decision over the
  reals built on the CAD (`quantifier_elimination`, `decide`, `sample_points`,
  `solution_set`).
- `sympy_extras.polys.euclidtools`: principal subresultant coefficients of
  two polynomials (`dup_psc`, `dmp_psc`, `psc`).
- `sympy_extras.concrete`: Karr's algorithm for indefinite summation in
  ΠΣ-fields (`karr_sum`, `karr_term`, `summation`, `PiSigmaField`,
  `build_pisigma_field`): sums of harmonic numbers, nested sums,
  hypergeometric terms and their products, with a proof of non-existence
  when there is no closed form in the field. SymPy only has Gosper's
  algorithm.
- `sympy_extras.polys.ideals`: an `Ideal` class on top of SymPy's Gröbner
  bases with elimination ideals, intersections, quotients, saturations,
  radical membership, Krull dimension, Hilbert series and polynomial,
  degree, and for zero-dimensional ideals standard monomials,
  multiplication matrices, univariate polynomials, radicals and the
  radical/prime/maximal tests (all missing from SymPy's `agca` ideals).
- `sympy_extras.polys.groebnerwalk`: the Gröbner walk, converting Gröbner
  bases between orders for ideals of any dimension (SymPy's FGLM is
  restricted to zero-dimensional ideals), with lifting by normal forms so
  that SymPy's Buchberger implementation handles the initial forms.
- `sympy_extras.solvers`: Lie point symmetries of ordinary and partial
  differential equations and systems (`JetSpace`, `Symmetry`, `symmetries`,
  `check_symmetry`): prolongation, invariance condition with the leading
  derivatives eliminated, determining equations solved exactly with a
  polynomial ansatz times optional basis functions, every symmetry verified
  by substitution. Similarity reductions of PDEs in two independent
  variables and group invariant solutions (`pde_symmetries`,
  `similarity_reduction`, `pdsolve_lie`, verified with `checkpdesol`).
  ODEs of any order solved through a symmetry by reduction of order in
  canonical coordinates (`ode_symmetries`, `canonical_coordinates`,
  `reduce_order`, `dsolve_lie`, `solve_ode`, verified with `checkodesol`).
  Every SymPy step runs under a time limit (`sympy_extras._timeout`).
- `sympy_extras.assumptions.analysis`: signs of expressions of one real
  variable beyond polynomials (continuity, exact zeros with `solveset`,
  sample points between zeros, monotonicity from the derivative, limits at
  the endpoints; constants signed exactly or by certified numerical
  evaluation), used by `ask` and so by `refine`, `simplify` and `solve`:
  `refine(Abs(sin(x)), (x > 0) & (x < pi))` is `sin(x)`.
- `sympy_extras.assumptions.intervals`: rigorous interval arithmetic
  (mpmath) on boxes: branch and bound, monotonicity in every variable with
  the extreme values at the corners, ranges of inner arguments, and
  certified isolation of the zeros of a function of one variable;
  `sympy_extras.assumptions.bounds`: elementary functions replaced by
  variables constrained by polynomial bounds (MetiTarski's method) and
  decided by the CAD. Both are used by `ask`, hence by `refine`,
  `simplify` and `solve`, for expressions of several variables and for
  statements the univariate analysis cannot settle: `ask(sin(x) < x, x > 0)`,
  `refine(Abs(sin(x*y)), 0 < x < 1, 0 < y < 3)`.
- `sympy_extras.settings`: global settings `numerical_checks` (the
  certified numerical evaluation in `ask`/`solve`, on by default),
  `precision` and `timeout` (the default time limit of the solvers), with
  the context manager `configure`.
- `sympy_extras.assumptions.solve` checks the finite candidates returned
  by SymPy's solvers against the equation and drops extraneous roots
  (`solveset` returns some for radical equations).
- `benchmarks/`: random verification drivers (`verify_random.py` on the
  Kamke collection with a numerical residual check, `logic_random.py` for
  the refinement of logical expressions, `qf_nra.py` on the SMT-LIB
  Meti-Tarski problems, transcendental equations in `solve_random.py`).
- `sympy_extras.assumptions.solve`: `Solve` with assumptions and a domain;
  polynomial problems in one real unknown are solved exactly by the CAD,
  the others by `solveset`/`nonlinsolve` with the parameters carrying the
  assumptions and the solutions filtered, dropped or kept in a
  `ConditionSet` by `ask`.
- `ask` now answers `False` for an inequality whose sides are not real
  (`sqrt(a) > 0` with `a < 0`).
- `benchmarks/`: drivers running the Kamke collection of ODEs (downloaded
  from Maxima's test suite), a table of classical PDE symmetry algebras and
  random polynomial equations against an oracle.
- `sympy_extras.assumptions.refine` and `simplify` rewritten: the symbols
  and the subexpressions whose sign or nature matters are decided against
  the assumptions (SymPy's predicates plus the CAD) and replaced by symbols
  carrying the equivalent assumptions of SymPy's core while SymPy's
  `refine`/`simplify` run, so that `log(exp(x))`, `sin(n*pi)`,
  `log(x) + log(y)`, `gamma(x + 1)/gamma(x)`, `(x**y)**(1/y)` and the like
  simplify; new handlers for powers and logarithms of polynomials with
  factors of known sign (`sqrt(x**2 - 2*x + 1)`, `log((x - 1)**2)`),
  `atan2`, `arg`, `re`/`im` of compound expressions and `frac`; Boolean
  formulas polynomial in real variables are minimised by quantifier
  elimination in `simplify` (`Eq(x**2, 1)` with `x > 0` is `Eq(x, 1)`).
  SymPy's `refine` is no longer applied to relations (its `ask` on them is
  unreliable).
- Complete type annotations checked by mypy in strict mode (`python -m
  mypy`), type aliases in `sympy_extras._typing` and a `py.typed` marker;
  `Quantifier.kind` is renamed `Quantifier.quantifier` (SymPy's `Basic`
  already has a `kind`) and the internal CAD function `_truth_values`
  returns a 4-tuple. The code base has no `# type: ignore`, `cast` or
  `getattr`: `ForAll`/`Exists` no longer evaluate in the constructor
  (`ForAll(x, True)` is an instance; `simplify()`, `prenex` and the
  functions consuming quantified formulas reduce the trivial cases, and a
  quantifier without variables is a `ValueError`).
- Validation suites against results published elsewhere (Concrete
  Mathematics, A = B, the Sigma literature, Cox-Little-O'Shea, Macaulay2
  and Singular documentation examples, the Katsura and cyclic benchmark
  systems): `sympy_extras/concrete/tests/test_karr_known.py` and
  `sympy_extras/polys/tests/test_ideals_known.py`.
- `sympy_extras.polys.orderings`: hashable weight and block (elimination)
  monomial orders usable with `sympy.groebner`.
- `sympy_extras.assumptions`: assumptions written as mathematical statements
  (`x > 0`, `element(n, S.Integers)`, `ForAll`, `Exists`) instead of `Q`
  predicates, with an interface modelled on Mathematica's: `ask`, `refine`,
  `simplify`, `assuming`/`global_assumptions`, `resolve` (quantifier
  elimination), `satisfiable`, `tautology` and `find_instance`. SymPy's
  assumptions system and SAT solver are the backends together with the CAD.

### Fixed

- `sympy_extras.solvers.thue_equation` no longer leaves mpmath's global
  precision raised when it returns (`at_precision`), so the results of the
  interval arithmetic and of the root isolation no longer depend on whether
  a Thue equation was solved before; and the enumeration of the elements of
  a given norm, whose cost is proportional to the right-hand side, is
  bounded and raises `NotImplementedError` instead of running for hours.
  The module was renamed from `solvers.thue` to `solvers.thue_equation` so
  that it does not shadow the `thue` function.

- `sympy_extras.assumptions.solve` no longer passes on the answer SymPy's
  `solveset` gives for a periodic inequality, which covers a single period
  (`solveset(sin(x) > 0, x, S.Reals)` is `Interval.open(0, pi)`, so `-6`
  and `7` were reported as non-solutions). The solutions over one period
  are tiled over the region asked for: explicitly when it meets a few
  periods, and as a condition on `Mod(x, T)` when it meets infinitely
  many. Equations keep the `ImageSet` family `solveset` returns.

- `sympy_extras.assumptions.limit` no longer answers `0` for
  `limit(a**x, x, oo)` whenever `a < 1`: the sign of `log(a)` decides the
  limit only for `a > 0`, and the case split now covers a non-positive
  base, where the limit is `0` for `|a| < 1`, `nan` for `a = -1` and
  `zoo` for `a < -1`.

- `sympy_extras.concrete.sum_convergence` decides the series with a
  bounded oscillating factor by Dirichlet's test instead of falling back
  on SymPy: `sum_convergence(sin(n)/n, n)` is `True`, where
  `Sum(sin(n)/n, (n, 1, oo)).is_convergent()` is `False`.

- `sympy_extras.assumptions.limit` no longer asks the cylindrical
  algebraic decomposition for the sign of the bounds of an oscillating
  factor: `limit(sin(x)*x**a, x, oo)` raised
  `PolynomialError: polynomial with rational coefficients expected`, and
  a formula whose conditions compare an `AccumBounds` with zero is not an
  answer. The unevaluated limit is returned for the cases which stay
  undecided. `to_polynomial` no longer takes an expression without free
  symbols which is not a rational number (an `AccumBounds`, an
  unevaluated limit) for a polynomial: `Poly` turns it into a generator
  of its own.

These were found by `benchmarks/fuzz.py`, a randomised driver added in
this release which cross-checks each part of the package against an
oracle sharing no code with it, and while following up the cases it
reported; each of them has a regression test.

Twenty-six defects reported by the cross-checking audit against Wolfram
Mathematica, brute force and the test suites of Lean, Rocq, Maxima, TPTP
and REDUCE (issues #27--#52), each with a regression test that fails on the
unfixed code:

- `resolve` over the integers (#27, #45, #51): `_drop_covered` tested each
  disjunct against the original list, so two disjuncts pinning the same
  point covered each other and were both dropped; and it read an equation
  nested inside a disjunct as pinning a value. Both lost solutions, made
  the answer depend on the order of the bound variables, and in one
  direction called a false universal statement true.
- `resolve` over the integers accepts `Mod(e, k) = r` for a nonzero
  residue (#44), and decides a nonlinear universal formula true over the
  reals (or an existential one false there) by the real relaxation
  instead of refusing it (#46).
- `resolve`, `ask` and `refine` clear a parameter in a denominator
  (`x/a = 1` is `x - a = 0` with `a != 0`) instead of rejecting it (#32).
- Virtual substitution substitutes an equality with a numeric leading
  coefficient directly: a system of five linear equalities took a minute
  and now takes a chain of substitutions (#47).
- `sympy_extras._timeout.attempt` contains `RecursionError` (#49).
- `solve` no longer raises `AttributeError` on a quartic whose radical form
  `evalf` cannot close (#48), and returns the same algebraic number written
  in two radical forms once (#50).
- `solve_ode` applies its `check` on the `dsolve` branch as well, so
  truncated series, answers carrying `nan` and non-solutions are dropped
  (#40); `dsolve_linear` rejects a truncated series (#37);
  `dsolve_second_order` returns the first integral rather than an answer
  with the unknown under an integral (#29); `abel_ode` checks a relation
  against the equation before returning it (#38); `bessel_solutions`,
  `whittaker_solutions` and `riccati_ode` no longer raise `IndexError` on
  `z'' = 0` (#42); Kovacic's case 3 writes `omega` as a function of `x`
  defined by its polynomial rather than applied to it (#31).
- `zeilberger_sum` never returns a Boolean, and does not re-assert a
  rejected order-zero answer as a recurrence (#33), nor let an
  `AttributeError` from `rsolve` escape (#43); `karr_sum` adjoins the
  harmonic numbers for a rational summand automatically (#34) and repairs
  a closed form at the integer poles of its antidifference (#35).
- `sum_convergence` no longer takes `Sum.is_convergent() == False` as a
  proof of divergence, and proves `n*sin(n)` divergent by its own term
  test (#41); `product_convergence` decides an alternating factor
  exactly, `prod (1 + (-1)**n/n**a)` for `a > 1/2` (#39).
- `limit` splits on the degenerate values of a parameter, `(a x + 1)/(b x
  + 2)` at `b = 0` (#30); verifies each piece of a case split at points of
  its case and refines on the differences of the parameters, giving
  `max(a, b)` for `log(x**a + x**b)/log(x)` (#28); and returns `zoo`, not
  a directed infinity, where the modulus diverges but the argument does
  not converge (#52).

The CAD code was originally proposed to SymPy in the pull requests
[sympy/sympy#30422](https://github.com/sympy/sympy/pull/30422),
[sympy/sympy#30423](https://github.com/sympy/sympy/pull/30423),
[sympy/sympy#30424](https://github.com/sympy/sympy/pull/30424) and
[sympy/sympy#30425](https://github.com/sympy/sympy/pull/30425).
