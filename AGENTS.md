# Guidance for AI agents and contributors

This file describes how to work on `sympy-extras`. It is meant for AI coding
agents as well as for people.

## What this project is

`sympy-extras` is a **fully typed computer algebra system** with its own
core of expressions (`sympy_extras.core`). It started as a set of extensions
to [SymPy](https://www.sympy.org) and is becoming a standalone library: the
native modules do not import SymPy, and a large part of them is ported from
it. SymPy objects are accepted through the faces (`*_sympy.py`) and
`sympy_extras.interop`. SymPy is still an installed dependency, for the
faces, for `mpmath` and as an oracle of the tests. The package never
monkeypatches an installed SymPy.

The project has a **lax policy on AI-generated algorithms**: code written
with AI assistance, or entirely by AI models, is welcome. Much of the code
in this repository was produced that way. The bar is the same as for any
other code, and it is about correctness and verifiability rather than
authorship:

- the algorithm is described in the module docstring with references to
  the literature;
- every public function has a docstring with doctested examples;
- there are tests which check the results against independent sources
  (hand computations, known results, other computer algebra systems such as
  QEPCAD or Redlog), not only against the code's own output. Results
  published in the literature or in the documentation of other systems
  may be used as test data (they are facts), but their code must not be
  copied: the licenses do not allow it. Such tests live in the
  `test_*_known.py` files;
- **every bug which is found gets a unit test which fails before the fix
  and passes after it**, in the `tests/` directory next to the code (see
  *Regression tests* below);
- **every decision between defensible behaviours is written down** (an
  undefined point, an exceptional parameter value, a departure from SymPy
  or Mathematica): in the docstring of the function and, with an example,
  the reason and the alternative, in `docs/conventions.md`;
- the provenance of the code (which model, which pull request it was ported
  from) is stated in the commit message.

The project is at version 0.x and **does not guarantee support against
breaking changes** for now. Public functions may be renamed, moved or
removed in any release. Every user-visible change goes into `CHANGELOG.md`.

## Standing instructions from the maintainer

These were given while the project was being built and apply to every
change:

- **Never copy code** from Mathematica, Maxima, Maple or any other system
  whose license does not allow it. Published results, test data and
  algorithm descriptions are facts and may be used; implementations are
  written from the literature and stated in the module docstring with
  references.
- **Code from SymPy may be ported** (decision of the maintainer,
  2026-11-07, to make sympy-extras independent of SymPy). SymPy is under
  the BSD 3-clause license, which allows it provided the copyright notice
  is kept. Every file containing code ported from SymPy, wholly or in
  part, must:
  1. carry this notice at the top of the file (before or right after the
     module docstring), filled in:

     ```python
     # ---------------------------------------------------------------------
     # PORTED FROM SYMPY: <sympy/module/path.py>[, <other paths>] (SymPy <version>)
     # Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
     # see sympy_extras/LICENSE-SymPy.
     # Changes: <strict typing, unevaluating classes, ... in one or two lines>
     # ---------------------------------------------------------------------
     ```

  2. say so in the module docstring (one sentence naming the SymPy
     module);
  3. mark each ported function, class or method in a file which mixes
     ported and original code with a comment on the line above it:
     `# PORTED FROM SYMPY: sympy/module/path.py:<name>`;
  4. be typed to the rules below (no `Any`, no `cast`, no `getattr`, no
     `# type: ignore`) and have its own tests: a port is not a copy of
     SymPy's tests, which are BSD-licensed too and may be ported under
     the same notice;
  5. split every SymPy class which evaluates in its constructor into a
     **class which never evaluates** and a **lower case function which
     does**, as the core does for `Add`/`add` and `Mul`/`mul`: `Sin(0)`
     is the node `sin(0)` and stays so, `sin(0)` (the function) is `0`;
     `Exp`/`exp`, `Log`/`log`, `Sin`/`sin`, ... The class constructor only
     checks and stores its arguments; the evaluation rules live in the
     classmethod `eval` (`DefinedFunction.apply` runs them), and `doit`
     rebuilds a tree with the functions. Where SymPy's name is the class
     (`sympy.sin`), our function keeps that name and the class takes the
     capitalised one;
  6. keep nodes **immutable after their creation**: every attribute set
     in a constructor is annotated `Final[...]`, so that mypy rejects any
     later assignment (a runtime guard in `__setattr__` cost 30-80 % of
     the speed of the core and was rejected); only the lazily filled
     caches (`_compare_key_cache`, `_sympy_cache`, `_facts_cache`) are
     not `Final`, and global settings (`global_parameters`) are not nodes.

  `grep -rn "PORTED FROM SYMPY" sympy_extras` lists every port; the
  commit message names the SymPy modules and version. Files with
  original code only carry no notice. `sympy_extras/LICENSE-SymPy` is
  the license text and must not be removed while any port remains.
- **Native modules do not call SymPy.** The library is becoming
  standalone: a module `X.py` runs on `sympy_extras.core` and imports
  nothing from `sympy`. An algorithm which is missing is ported (typed,
  with the PORTED FROM SYMPY notice above) or written here; only the
  SymPy faces `X_sympy.py`, `sympy_extras.interop` and the tests, which
  compare with SymPy, import it. The tables in `docs/reduce.md` compare
  SymPy with what this library added beyond it, for each algorithm of
  Mathematica's implementation notes.
- **Assumptions are mathematical statements** (`x > 0`, `element(x,
  S.Integers)`), not `Q` predicates or `Symbol` flags; every function
  that takes assumptions accepts them in this form.
- **Verify against independent sources at scale**: datasets and
  benchmark drivers live in `benchmarks/` (Kamke's ODEs from Maxima's
  test suite, SMT-LIB QF_NRA, random equations against numerical
  oracles); random samples are pulled from them and wrong results are
  fixed, not worked around. Results go into `benchmarks/README.md`.
- **Numerical checks are optional**: `sympy_extras.settings` has a global
  switch (`numerical_checks`), the precision and the time limit, with
  the `configure` context manager; exact results must not depend on
  them, they only prune candidates and verify.
- **Report SymPy bugs and limitations in this repository's issue
  tracker** (issue #25 collects them with snippets and the workaround
  used here), so that they can be reported upstream; work around them
  in this package rather than waiting.
- **Time limits everywhere**: SymPy routines that may not terminate run
  under `sympy_extras._timeout.attempt` with the limit of the settings.
- **Isolated values of the parameters get their own cases**: a closed
  form in parameters which is undefined at isolated values where the
  problem is defined (`(y**2 - 1)/log(y)` for the integral of `y**x`
  over `(0, 2)`, at `y = 1`) comes with `Piecewise` cases for them,
  `Eq(y, 1)` first, the value computed at the point rather than taken as
  a limit (`sympy_extras._special_values`, used by `definite_integral`,
  `indefinite_integral`, the summation functions and the ODE solvers,
  for which a general solution that is defined but no longer general,
  its Wronskian zero at a repeated characteristic root, counts as
  undefined); SymPy's own cases
  (`x**n` at `n = -1`) are kept, and the numerical checks check them.
  No case where the problem is not defined (`a**(b*z)` at `a = 0`,
  `defined_problem`), no unevaluated case of an antiderivative, and the
  cases stay cheap: a budget of their own, a tenth of the time limit.
- **Merge into `master`**: this is a private experimental repository, the
  development branch is fast-forwarded into `master` after every
  verified change (tests, doctests, mypy, pyflakes); the changelog and
  the docs are updated in the same commit.
- **Track the remaining work in issues**: what is not implemented or
  only partially (issues #23 and #24 for the Mathematica lists) is
  written down there with the reasons, and updated when progress is
  made.

## Layout

The package mirrors SymPy's layout: the counterpart of `sympy.polys` is in
`sympy_extras/polys`, that of `sympy.solvers` in `sympy_extras/solvers`, and
so on, so that a user of SymPy finds the modules where they expect them.

```
sympy_extras/
    __init__.py              __version__
    _numeric.py              reliable_form, reliable_value, reliable_complex: numerical values which no rounding error
                             decides (hidden zeros proved, cuts; native); proved_zero (the native mod uses it)
    _numeric_sympy.py        the SymPy face of _numeric
    _special_values.py       with_special_values, special_points, condition_point, defined_problem, ...: the cases of
                             the isolated values of the parameters at which a closed form fails (native; the real roots
                             of polynomials with irrational coefficients by polyroots.ex_roots; the transcendental
                             factors the native solver does not reduce by the native solvers.solveset)
    _special_values_sympy.py the SymPy face of _special_values (used by integrals/definite, indefinite, concrete/karr_sympy;
                             not the solvers/_special_values_sympy of the ODE cases)
    _timeout.py              attempt, time_limit, remaining_time, prepare_sympy, clock: time limits, in the seconds of
                             clock() (the wall clock less the time waited for a processor, so that the answers do not
                             depend on the load of the machine; budgets kept by hand use clock() too) (no SymPy imported; SymPy's
                             tables prepared lazily by limits without native=True, so native code passes native=True:
                             test_independence checks every limit of the native modules)
    _typing.py               the type aliases which need no SymPy (Dup, Dmp, Monomial, Sign, Truth, Weights, ...)
    _typing_sympy.py         the aliases written with SymPy's classes (ExprLike, OrderSpec, QuantifierPrefix) and the
                             narrowing helpers of the SymPy-side code (as_expr, as_boolean, as_symbol, as_set,
                             free_symbols, sorted_symbols)
    assumptions/             assumptions written as mathematical statements (exports nothing: import the modules)
        facts.py             element(), normalize(), Facts: translation to predicates and polynomial relations (native)
        facts_sympy.py       the SymPy face of facts, and predicates_consistent (SymPy's SAT on its known facts)
        quantifiers.py       ForAll, Exists (nodes), forall, exists, prenex() (native)
        quantifiers_sympy.py the SymPy face: ForAll, Exists as SymPy Booleans (interop converts), prenex
        context.py           assuming(), global_assumptions (native)
        context_sympy.py     the SymPy face: the same global_assumptions, assuming() pushing to SymPy's
        bounds.py            polynomial_abstraction: MetiTarski bounds of elementary functions (native)
        bounds_sympy.py      the SymPy face of bounds
        intervals.py         rigorous interval arithmetic: evaluate, signs_on_box, corner_signs, isolate_signs (native)
        intervals_sympy.py   the SymPy face of intervals
        analysis.py          signs beyond polynomials: certified_sign, sign_on, domain_of, decide_relational (native;
                             the native CAD, continuity and transcendental zeros; no SymPy at run time)
        analysis_sympy.py    the SymPy face of analysis
        ask.py               ask(): the core's ask first, then the CAD (native, with the native CAD and virtual
                             substitution, the native structure theorem, sample points and reliable values)
        ask_sympy.py         the SymPy face of ask
        refine.py            refine(), simplify(): the core's refine and simplify plus CAD-decided handlers, simplify_relational
                             (native, PORTED FROM SYMPY Relational._eval_simplify)
        refine_sympy.py      the SymPy face of refine (_Refiner too)
        resolve.py           resolve(): quantifier elimination over R, Z, C (native, with the native CAD, virtual
                             substitution, Cooper and comprehensive Groebner systems)
        resolve_sympy.py     the SymPy face of resolve
        sat.py               satisfiable(), tautology(), find_instance(): SAT + theory check (native, with the native CAD,
                             Hermite's count, logic.dpll2 and satask; no SymPy at run time)
        sat_sympy.py         the SymPy face of sat
        satask.py            predicates_consistent: predicates against SymPy's known number facts and class facts by the
                             native SAT solver (native, PORTED FROM SYMPY satask, sathandlers, ask_generated)
        handlers.py          handler_ask, final_ask: the handlers of the predicates by class and the SAT step, the last
                             steps of the core's ask (native, PORTED FROM SYMPY assumptions/handlers; no lra_satask;
                             SymPy's zero-base Pow rule of Q.real not ported, a bug)
        solve.py             solve(): Solve under assumptions (native, with the native CAD, regular chains, parametric cases,
                             transcendental equations, solvers.solveset and solvers.solvers.solve_system; roots of
                             polynomials over the reals as variables projected away by the CAD; no SymPy at run time)
        solve_sympy.py       the SymPy face of solve (the periods by the native calculus.util.periodicity)
        limits.py            limit(), limit_seq(), series() under assumptions, with case distinctions (native; the core's
                             Gruntz and series, the native reliable values, series.limitseq)
        limits_sympy.py      the SymPy face of limits
        tests/
    functions/               functions of the typed core on core.function.DefinedFunction (ports of sympy.functions)
        _rewrites_misc.py    the rewrite rules of the complex, integer, Max/Min, delta and singularity functions, KroneckerDelta,
                             Piecewise, the logical connectives, Eq, Sum and Product, PORTED FROM SYMPY
        special/_rewrites_bessel.py, _rewrites_polynomials.py, _expand_func_bessel.py: the rewrite rules of the Bessel,
                             Airy and Ynm functions and of the orthogonal polynomials, the expand_func rules of Airy and Ynm,
                             PORTED FROM SYMPY (core/rewriting.py: rules keyed by (class, SymPy name of the target), node
                             rules for nodes which are not expressions, the bridge only for foreign nodes)
        _meromorphic.py      is_meromorphic of the incomplete gamma and Bessel functions, PORTED FROM SYMPY
        _numeric_zeros.py    value_or_zero: the values of mpmath's hypergeometric sums which are exactly zero
        elementary/
            _bounds.py       function_of_bounds: the exact ranges of the functions on AccumBounds
            exponential.py   Exp, Log, LambertW (nodes) and exp, log, lambertw (evaluating), PORTED FROM SYMPY
            complexes.py     Re, Im, Abs, Sign, Arg, Conjugate, Atan2 / re, im, abs_, ...; as_real_imag, conjugate_of, PORTED FROM SYMPY
            integers.py      Floor, Ceiling, Frac / floor, ceiling, frac, PORTED FROM SYMPY
            miscellaneous.py Max, Min / max_, min_ (variadic DefinedFunction); root, cbrt, real_root, PORTED FROM SYMPY
            piecewise.py     Piecewise, ExprCondPair / piecewise, PORTED FROM SYMPY
            trigonometric.py Sin, ..., Csc and the inverses Asin, ..., Acsc / sin, ..., acsc; pi_coeff, peeloff_pi, PORTED FROM SYMPY
            hyperbolic.py    Sinh, ..., Csch and the inverses Asinh, ..., Acsch / sinh, ..., acsch; peeloff_ipi, PORTED FROM SYMPY
        combinatorial/
            factorials.py    Factorial, Binomial, RisingFactorial, FallingFactorial / factorial, binomial, rf, ff, PORTED FROM SYMPY
            numbers.py       Catalan, Fibonacci, Lucas, Harmonic, Bernoulli, Euler, Bell, Genocchi, Partition / catalan, ..., PORTED FROM SYMPY
        special/
            gamma_functions.py Gamma, LogGamma, PolyGamma, DiGamma, TriGamma, LowerGamma, UpperGamma / gamma, ... (with their
                             asymptotic series), PORTED FROM SYMPY
            delta_functions.py DiracDelta, Heaviside / dirac_delta, heaviside, PORTED FROM SYMPY
            zeta_functions.py Zeta, DirichletEta, PolyLog / zeta, dirichlet_eta, polylog; Bernoulli numbers, PORTED FROM SYMPY
            error_functions.py Erf, ..., Expint, EiNode, SiNode, CiNode, ShiNode, ChiNode, LiNode, OffsetLiNode / erf, ..., Ei, Si, Ci, Shi, Chi, li, Li;
                             Erfs, Eis / erfs, eis (SymPy's _erfs, _eis of the Gruntz algorithm); FresnelS, FresnelC with
                             their asymptotic series, PORTED FROM SYMPY
            beta_functions.py Beta / beta, PORTED FROM SYMPY
            bessel.py        BesselJ, ..., Hankel1, Hankel2, SphericalJ, SphericalY, AiryAi, ... / besselj, ..., jn, yn, airyai, ...;
                             BesselIs, BesselKs (SymPy's _besseli, _besselk), PORTED FROM SYMPY
            polynomials.py   Legendre, ChebyshevT, ChebyshevU, Hermite, Laguerre, AssocLaguerre, Jacobi, Gegenbauer, AssocLegendre, HermiteProb / legendre, ..., PORTED FROM SYMPY
            spherical_harmonics.py YnmNode, ZnmNode / Ynm, Znm, Ynm_c, PORTED FROM SYMPY
            tensor_functions.py KroneckerDeltaNode, LeviCivitaNode / KroneckerDelta, LeviCivita, PORTED FROM SYMPY
            mathieu_functions.py MathieuS, MathieuC, MathieuSPrime, MathieuCPrime / mathieus, ..., PORTED FROM SYMPY
            singularity_functions.py SingularityFunctionNode / SingularityFunction, PORTED FROM SYMPY
            hyper.py         Hyper, MeijerG (Expr nodes with parameter lists), AppellF1 / hyper, meijerg, appellf1, PORTED FROM SYMPY
            _meijerg_expansions.py series and leading terms of meijerg at 0 / infinity (residues, exponentially small G^{q,0}) and of hyper at infinity (native)
            _meijerg_numeric.py the Mellin-Barnes integral of meijerg and hyper with residue corrections: values where mpmath fails (native)
            foxh.py          FoxH / foxh (the Fox H-function: residue series, line integral, as_meijerg, as_wright),
                             WrightPhi / wright_phi, MittagLeffler / mittag_leffler, to_foxh (native)
            bsplines.py      bspline_basis, bspline_basis_set, PORTED FROM SYMPY
            elliptic_integrals.py EllipticK, EllipticF, EllipticE, EllipticPi / elliptic_k, ..., PORTED FROM SYMPY (Fresnel in error_functions.py)
            struve.py        StruveH, StruveL, AngerJ, WeberE / struveh, struvel, angerj, webere (native, no SymPy face)
            lommel.py        LommelS1, LommelS2 / lommels1, lommels2 (native, no SymPy face)
            kelvin.py        KelvinBer, KelvinBei, KelvinKer, KelvinKei / ber, bei, ker, kei (native, no SymPy face)
            whittaker.py     WhittakerM, WhittakerW / whitm, whitw (native, no SymPy face)
            parabolic_cylinder.py ParabolicCylinderD, ParabolicCylinderV / pcfd, pcfu, pcfv (native, no SymPy face)
            _mb_common.py, _rewrites_mb.py: their shared base class and helpers; their rewrite rules (hyper, meijerg,
                             cases at the isolated parameters) and expand_func rules
    core/                    an experimental core: unevaluating classes (Add, Mul, Pow, Mod, Eq, And, Or, Derivative,
                             Subs, Order, ...) and evaluating functions (add, mul, pow, mod, eq, and_, or_, diff,
                             order, ...), typed; pure functions without their variable (purefunction.py: D(f) is
                             f', f + g, f @ g); Wild/match/replace, the full set of is_* predicates, Q/ask/refine,
                             the Expr methods of SymPy (integrate, equals, is_constant, invert, aseries, ..., native;
                             core/bridge.py serves only the wrapped foreign objects, see docs/core.md),
                             native Order, series driver and limits (order.py, series.py, gruntz.py, limits.py; per-class _eval_nseries and
                             _eval_as_leading_term, SymPy's per node for the functions not ported),
                             factor_terms, a native rewrite (rewriting.py), SymPy's order of the arguments, to_sympy/from_sympy with generic wrappers
                             of any SymPy object; nodes pickle with their hash recomputed and the singletons
                             (register_singleton: true, false, oo, pi, ...) unpickled as themselves; see docs/core.md;
                             no TYPE_CHECKING: basic.py and expr.py import the subclasses of their annotations at their
                             end, and core/__init__.py imports basic first (keep it first)
    concrete/                summation algorithms extending sympy.concrete
        _evalf.py            evalf_sum, hypsum, euler_maclaurin, direct_sum: the numerical values of sums, Euler–Maclaurin
                             summation, the terms at the integers of series decreasing geometrically or faster
        _sum_checks.py       with_pole_cases (a term 1/0 for some parameters), with_point_cases (the isolated values where the closed form is undefined, or a factor 0 hides a zero denominator), partial_fraction_sum (partial fractions), checked_closed_form: the closed forms of hypergeometric sums at
                             the integers against the sums of their terms, gamma functions reflected
                             (Sum.euler_maclaurin) (native), PORTED FROM SYMPY
        pisigma.py           PiSigmaField: the tower, sigma, the parameterized first order solver, reduce (Schneider's
                             reduction of the depth), sum_depth (typed, no SymPy)
        karr.py              summand analysis (build_pisigma_field), karr_sum (new_sums), karr_term, summation, the cases
                             of the isolated values of the parameters of sums (_sum_special_values_native),
                             difference_field_sum (the method of Sum.doit in _sum_methods: harmonic numbers, nested
                             sums, symbolic orders) (native)
        karr_sympy.py        the SymPy face of karr: karr_sum, karr_term, summation, with_sum_special_values
        creative.py          creative telescoping in PiSigma-fields: creative_telescoping, definite_sum (native)
        guess.py             guess_recurrence, guess_differential_equation, guess_algebraic_equation, guess_closed_form: equations from the first terms (native)
        ztransform.py        z_transform, inverse_z_transform (rational functions by partial fractions over K[t]/(g)) (native)
        zeilberger.py        Zeilberger's algorithm, WZ certificates, zeilberger_sum (native)
        zeilberger_sympy.py  the SymPy face of zeilberger: zeilberger_sum, wz_certificate, wz_prove
        qhyper.py            q-Pochhammer symbols (QPochhammer node, qpochhammer), q-Gosper, q-Zeilberger (native)
        qhyper_sympy.py      the SymPy face of qhyper: QPochhammer as a SymPy function, qgosper_sum, qzeilberger, ...
        qsums.py             q_sum: the sums of q-hypergeometric terms in Sum.doit (q-Gosper, q-Zeilberger of order one
                             solved by q-Pochhammer products, the summation theorems of basic hypergeometric series; native)
        convergence.py       sum_convergence, product_convergence, is_convergent: the conditions on the parameters for
                             convergence by the ratio, Raabe, Bertrand, root, power, Leibniz, Dirichlet and integral
                             tests (native: the integral test by the native Risch and heuristic integrators, a port of
                             SymPy's Sum.is_convergent), PORTED FROM SYMPY (is_convergent, is_decreasing)
        convergence_sympy.py the SymPy face of convergence
        summations.py        summation, sum_doit, eval_sum, eval_sum_hyper, eval_sum_residue: SymPy's Sum.doit (native,
                             PORTED FROM SYMPY; the residues at CRootOf poles by the formula of a pole of order m, the
                             roots over EX by ex_roots, the equations by solvers.solvers.solve_equation; not SymPy's: the
                             cases of the poles of the Gosper certificate in the parameters, issue #75)
        presentation.py      combinatorial_form: the gamma quotients of the hypergeometric closed forms as factorials and
                             binomials of integers known nonnegative (native, original)
        delta.py             deltasummation, deltaproduct: sums and products of Kronecker deltas (native, PORTED FROM SYMPY;
                             the equations by linsolve, assumptions.solve, solve_equation and solve_system)
        products.py          product, product_doit, eval_product: SymPy's Product.doit, with_product_special_values: the
                             cases of the isolated values of the parameters (native, PORTED FROM SYMPY; the
                             polynomials over EX by ex_roots); infinite_rational_product: products of rational terms to infinity as
                             quotients of gamma functions of the roots (original)
        eulersums.py         euler_sum, quadratic_euler_sum, alternating_euler_sum, zeta_ones (Drinfeld), polygamma_series,
                             harmonic_series: series of harmonic numbers and polygamma functions with rational, alternating,
                             geometric and exponential weights in zeta values (native; a method of _sum_methods)
        zetasums.py          zeta_value_series: series of zeta values at integers by exchanging the sums (native)
                             quotients of gamma functions of the roots (original); plain_factorials, telescoping_product,
                             mahler_telescoper: rising factorials over factorials as rational functions, products of
                             cos(x/2**k), 1 + x**(2**k), ... (original)
        cfinite.py           cfinite_sum: sums of polynomials, geometric terms and products of Fibonacci, Lucas,
                             tribonacci numbers and polynomials, Chebyshev polynomials of the index (native, original)
        tests/
    integrals/               definite integration extending sympy.integrals (exports nothing: import the modules)
        mellin.py            Mellin transforms as gamma quotients (GammaQuotient), the table of kernels, the matching of
                             the integrands (decompose_integrand) (native: the native ask)
        mellin_sympy.py      the SymPy face of mellin, which brackets, definite and the other
                             integrators written on SymPy use (GammaQuotient, Match, Product, ... on SymPy objects)
        slater.py            Mellin–Barnes integrals as Meijer G-functions (MeijerG), Slater's theorem (native: the native
                             hyperexpand, simplify, limits and ask)
        slater_sympy.py      the SymPy face of slater (MeijerG on SymPy objects, mellin_barnes, slater_expansion, ...)
        marichev.py          the Marichev–Adamchik method over (0, oo), (0, 1), (1, oo), tidy, checked_tidy (native: the
                             native slater, refine, gammasimp, factor and unpolarify)
        marichev_sympy.py    the SymPy face of marichev, which definite, algebraic, series and the other
                             integrators written on SymPy use (mellin_integrate, tidy, checked_tidy, ...)
        residues.py          rational, Fourier and trigonometric integrals by the residue theorem (native: the native
                             roots with placeholders for the constants, factor over ZZ_I, ask, find_instance, limits,
                             simplify, the validated quadrature, the native CRootOf of unwieldy numerical poles)
        residues_sympy.py    the SymPy face of residues
        contours.py          the rectangle, the sector and the indented real line for the residue theorem (native: the
                             native residues, the core's residue, elimination on core expressions)
        contours_sympy.py    the SymPy face of contours, used by definite
        principalvalues.py   cauchy_principal_value: Cauchy principal values, poles on the range and the symmetric
                             limit at infinity (native: the residues' poles and principal parts, indented contours,
                             the antiderivative limits, definite_integral for the regular part)
        principalvalues_sympy.py the SymPy face of principalvalues
        definite.py          definite_integral, conditional_integral, verify_numerically, DefiniteIntegrator: splitting,
                             range mappings, the cases of the parameters, the methods in turn (native: every method of the
                             package called natively, the native solve, ask, SAT, limits, singularities and simplification,
                             quadratures by the numerical rules of the nodes, the native indefinite; the last method the
                             native meijerint and an antiderivative at the endpoints, the delta functions by deltafunctions)
        definite_sympy.py    the SymPy face of definite
        dilogarithms.py      logarithm_over_poles: logarithms of rational functions times rational functions over a range, in
                             real logarithms and dilogarithms read at a sample of the parameters; RangeValues (signs and
                             orders on the range) (native)
        quadraticradicals.py quadratic_radical_integral: rational functions times half-integer powers of quadratics over a
                             range, in real forms read at a sample of the parameters, also for simple and repeated
                             pairs of complex poles (native)
        meijerint.py         meijerint_indefinite, meijerint_definite, meijerint_inversion, meijer_antiderivative,
                             rewrite_single, lookup_table: integration by Meijer G-functions, the table of representations, the
                             recursive Mellin transform, the theorems for one and two G-functions with their conditions, the
                             inverse Laplace transform (no native caller: nothing native inverts Laplace transforms)
                             (native: the native hyperexpand, gammasimp, powdenest, mellin and slater), PORTED FROM SYMPY
                             (meijerint, parts of transforms)
        meijer_substitutions.py  integral_up_to, finite_integral, half_line_integral, substitutions,
                             isolated_value_cases, sign_cases: meijerint_definite over (0, B) by the incomplete Mellin
                             transform of one G-function, finite ranges and half lines split at the points, the changes of
                             variable u = (x - x0)**2 + d, 1/(x - x1), exp(-k*x), the cases of the parameters (native)
        meijer_sheets.py     sheet_condition, sector, cut_arguments: the condition on the parameters under which the
                             hyperexpanded value of a G-function integral is on the sheet of the G-function (the sector of
                             its cuts, checked at samples of complex parameters) (native)
        meijer_series.py     meijerint_series, zeta_mellin_transform, exponential_series, series_sum, lerch_sum,
                             dirichlet_beta_value: integrals over (0, oo) of a factor expanded as a series of exponentials
                             (1/cosh, 1/(exp(x) + 1), log(1 - exp(-x)), ...), term by term by meijerint, summed into zeta,
                             eta, beta, polylog and Lerch values, with the interchange proved (native)
        meijer_branches.py   candidates, continued, constants, tidy: the antiderivatives of meijerint_indefinite, right for
                             x > 0, rewritten for a complex x: the continuation of the positive axis, or the principal
                             branches and the constants of the axis; Slater's theorem off the principal sheet (native)
        meijer_products.py   expanded_terms, power_antiderivative, integrate_by_parts: sums, polynomials times G-functions
                             and products integrated by parts for meijerint_indefinite (native)
        meijer_transforms.py laplace_inversion_rules, inverse_mellin_transform, hankel_transform, sine_transform,
                             cosine_transform (and their inverses): the rules of the inverse Laplace transform which
                             meijerint_inversion tries around the rewriting (coefficients proved zero, (s**m)**r,
                             powers, shifts, completed squares, partial fractions, shifted radicands, gamma
                             quotients as Mellin transforms over (0, 1), the derivative rule),
                             the inverse Mellin transform over a strip as residues on both sides, the Hankel, sine and
                             cosine transforms by meijerint_definite (native)
        foxh.py              foxh_integrate, integrate_product, integrate_single, mellin_transform_foxh, ScaledH: integrals
                             over (0, oo) of one Fox H-function or of a product of two of incommensurable exponents (native)
        deltafunctions.py    deltaintegrate, change_mul, expand_diracdelta: antiderivatives of delta functions (native),
                             PORTED FROM SYMPY
        integral.py          Integral (node): the unevaluated indefinite or definite integral; is_unevaluated (native)
        _evalf.py            evalf_integral, do_integral: the value of a definite Integral by mpmath's tanh-sinh quadrature,
                             subdivided at kinks, confirmed at a higher precision (native), PORTED FROM SYMPY
        regions.py           IntegralByRanges, integrate_by_ranges, Integrator: integrals over semialgebraic regions through
                             the CAD (native: the native CAD, ask, refine, solve, simplify, roots and simplex; the
                             one-dimensional integrals by a typed integrator, the native definite's by default)
        regions_sympy.py     the SymPy face of regions (the old API)
        tables.py            TABLE, TableEntry, lookup, table_integral: definite integrals by table lookup (Gradshteyn–Ryzhik)
                             with the conditions on the parameters (native: the native decide, powsimp and trigsimp)
        tables_sympy.py      the SymPy face of tables (the entries on SymPy objects, TableEntry.from_core), which definite uses
        conditions.py        ConditionalValue: values with the conditions under which they hold; decide, sample_values
                             (candidates evaluated where the solver cannot decide), satisfiable_region,
                             numerically_equal, numerical_verdict (native: the native ask, find_instance, structure theorem)
        conditions_sympy.py  the SymPy face of conditions, which the integrators written on SymPy use (ConditionalValue
                             on SymPy objects; the translation of SymPy's symbol flags stays on SymPy)
        telescoping.py       Almkvist–Zeilberger creative telescoping, holonomic_ode, holonomic_integral (native: the polynomials
                             over QQ_I(parameters) of the typed layer, the native limits and linear ODE solvers, the
                             initial values and the numerical check by the native definite; the classical hints of
                             solvers.dsolve when the linear solvers give no basis)
        telescoping_sympy.py the SymPy face of telescoping (also used by reduction and dfinite)
        reduction.py         HermiteReducer, hermite_reduce, reduction_telescoper, reduction_ode, reduction_integral:
                             reduction-based creative telescoping by Hermite reduction (native)
        reduction_sympy.py   the SymPy face of reduction
        dfinite.py           Chyzak's algorithm: chyzak, closure, annihilators, normal_form, dfinite_ode, dfinite_integral
                             (native; the annihilators by the first linear dependency of the derivatives in the
                             closure, the equations of the factors written down or derived from their derivatives)
        dfinite_sympy.py     the SymPy face of dfinite
        parameterline.py     parameter_line, ParameterLine, Cell, singular_polynomials, pole_pair_polynomials,
                             merged_condition: the line of one
                             real parameter cut where a singularity of the integrand enters or leaves the range (values at
                             the ends, discriminants, leading coefficients, resultants), with rational samples of the cells
                             (native: the typed polynomials and the native CRootOf; definite integrates in each cell)
        parametric.py        parametric_integral, candidate_parameters, ParametricIntegrator: differentiation under the
                             integral sign (Feynman's trick) (native; the integrals and the numerical check by the native
                             definite's DefiniteIntegrator; the antiderivative in the parameter by the native
                             indefinite's closed_antiderivative)
        parametric_sympy.py  the SymPy face of parametric
        laplace.py           laplace_rules, laplace_integral, laplace_of_convolution, transform, real_arguments: the
                             operational rules of the Laplace transform (native; the transforms of the pieces by the
                             native definite; the periods by calculus.util.periodicity)
        laplace_sympy.py     the SymPy face of laplace
        segments.py          segment_rational_integral, checked_on_segment, singular_points, not_on_segment,
                             end_parameters: integrals along the segment for ends not known to be real (native)
        plainparameters.py   plain_parameter_integral, exponential_polynomial_integral, gaussian_integral,
                             exponential_substitution_integral, continued_integral, continued_plain_integral,
                             analytic_on_tube, positive_real_parts, divergent_exponential_polynomial: definite
                             integrals with plain (complex) parameters under the exact
                             condition of absolute convergence, written with re and im (native; the continuation
                             from positive parameters by the native definite, the redundant inequalities by ask)
        transformations.py   frullani, glasser, transformation_integral: Frullani's theorem, Glasser's master theorem
                             (native: the native limits and partial fractions; the transformed integral by definite)
        transformations_sympy.py the SymPy face of transformations
        branchcuts.py        cut_arguments, cut_points, side_limit, continuous_definite_integral, complex_valued:
                             complex integrands over a real range, the antiderivative made continuous along the
                             range at the exact crossings of its branch cuts (Jeffrey's rectification; native)
        primitive_parts.py   primitive_by_parts: the elementary part of the Risch algorithm plus a remainder in
                             special functions (asin(x**2), sqrt(x)*asin(x)) (native; a method of indefinite)
        antiderivative.py    antiderivative_integral, principal_value_integral, finite_part_integral, singularities,
                             discontinuities, one_sided_limit: antiderivatives evaluated by one-sided limits at every
                             discontinuity (native: the native solve, ask and limits; the antiderivative a typed step,
                             AntiderivativeStep, by default the native radical table, elementary_antiderivative (polynomials
                             in elementary functions by the native manualintegrate and heuristics) and the verified methods
                             of the native indefinite), PORTED FROM SYMPY (singularities); generic_antiderivative: the
                             generic branch of cases at isolated values of the parameters (the driver writes their cases);
                             continuous_at (continuity at a symbolic point by the tree), cancelled_logarithms
        antiderivative_sympy.py the SymPy face of antiderivative, used by definite and series
        brackets.py          Ramanujan's master theorem and the method of brackets (Mellin transforms from series)
                             (native: the native series, limits, summation, guessing, gammasimp, hyperexpand;
                             formal_series_terms: hypergeometric coefficients guessed and proved by their ODE; the
                             strips from the orders at 0 and infinity, oscillations by Dirichlet's test)
        brackets_sympy.py    the SymPy face of brackets (SeriesCoefficient on SymPy objects, used by series)
        periodic.py          mean_value_integral, laurent_coefficient, to_laurent: integrals over whole periods as the
                             constant Laurent coefficient in exp(I x) (native: the native summation and simplify, the
                             series of exp, sin, cos, sinh, cosh written down; other series by brackets' fps)
        periodic_sympy.py    the SymPy face of periodic, used by definite
        realparts.py         real_parts_integral, real_form, needs_real_parts, segment_integrand, bound_variable_renamed:
                             definite integrals of re, im, conjugate, Abs, sign, arg of complex functions, principal
                             powers of negative or complex bases, inverse trigonometric functions of trigonometric ones
                             and straight segments between complex ends, by polar forms on the pieces of the range
                             (native; each piece back to definite.conditional_integral)
        series.py            series_integral, fourier_integral, fourier_expansion, expansions, moments, sum_series: definite
                             integrals by series expansion of a factor (power, geometric and Fourier series) and termwise
                             integration (native: the native summation, partial fractions over the roots, hyperexpand,
                             convergence tests, Euler sums and Zeilberger; the moments, the computed Fourier coefficients
                             and the numerical check by the native definite and antiderivative)
        series_sympy.py      the SymPy face of series
        series_values.py     series_value, exponential_log_series, exponential_polynomial_series: definite integrals
                             answered by a convergent Sum when no closed form exists (Bernoulli's x**x over (0, 1),
                             exp of polynomials with Hermite's generating function), the interchange proved (native)
        gaussian_laurent.py  gaussian_laurent_antiderivative, gaussian_laurent_integral: P(x)*exp(a*x**2 + b/x**2), P an
                             even Laurent polynomial, in erf(alpha*x +- beta/x) (native)
        dirichlet.py         dirichlet_integral, trigonometric_sum: the Dirichlet, Frullani and Borwein integrals of
                             trigonometric sums over powers of x (native)
        dirichlet_sympy.py   the SymPy face of dirichlet
        recognize.py         PSLQ recognition of constants and integrals (an oracle, off by default) (native: the
                             quadrature evaluates by the numerical rules of the core's nodes)
        recognize_sympy.py   the SymPy face of recognize, used by definite
        asymptotic.py        asymptotic expansions for a large parameter: Watson's lemma, Laplace's method, stationary
                             phase, steepest descent, uniform Airy/erfc expansions (native: the native series, Order,
                             solve, ask and limits; quadratures by mpmath)
        asymptotic_sympy.py  the SymPy face of asymptotic
        validated.py         validated_integral, enclosure: values with proved error bounds by interval quadrature (Simpson,
                             Gauss–Legendre), endpoint models, maps of infinite ranges, oscillatory tails (native: the
                             native interval evaluator, cancel, simplify, powdenest, limits, Sturm sequences)
        validated_sympy.py   the SymPy face of validated, used by definite
        risch/               the transcendental Risch algorithm ported from Aaron Meurer's SymPy pull requests (exports
                             nothing: import the modules)
            error_functions.py erf_integral, erf_antiderivative, is_erf_elementary: antiderivatives with erf, erfi and
                             Fresnel integrals, or proofs that none exist (Cherry; Singer–Saunders–Caviness; native)
            logarithmic_integrals.py li_integrate, li_antiderivative: antiderivatives with Ei, li, Si, Ci, Shi, Chi or
                             proofs that none exist (Cherry; Singer–Saunders–Caviness; native)
            polylogarithms.py dilog_integrate, dilog_antiderivative: elementary functions and dilogarithms over
                             towers of log/atan/atanh (Baddoura; Kaur–Srinivasan; native)
            tower.py         RationalFunction (C(x, t1, ..., tn) over QQ(I, sqrt(p)), canonical fractions), TowerPoly
                             (k[t] dense, SymPy's Poly interface), TowerDomain: the arithmetic of the tower (native)
            risch.py         DifferentialExtension (manual towers by .manual), derivation, hermite_reduce, residue_reduce,
                             integrate_* , risch_integrate(_separate), NonElementaryIntegral (node) (native), PORTED FROM SYMPY
            rde.py           the Risch differential equation, rischDE; degree bounds as integers, OO (native), PORTED FROM SYMPY
            prde.py          the parametric problems, limited_integrate, the structure theorems (native), PORTED FROM SYMPY
            logderivative.py the parametric logarithmic derivative problem decided (Bronstein 5.12, 7.3): the rational
                             affine spaces of c with f - Sum(c_j*w_j) in LD_Q(K), rational solutions of constant systems
                             (native)
            constants.py     the numerical constants in a normal form (log(q) over the primes and I*pi, exponentials on a
                             lattice basis) and their linear independence over QQ (Baker, Lindemann-Weierstrass,
                             Gelfond-Schneider; open cases refused) (native)
            parametric.py    parametric elementary integration (the constants c with f - Sum(c_i*g_i) elementary) and
                             integrate_unlabeled, the Risch algorithm over towers with nonelementary monomials (native)
            cde.py           the coupled differential systems of the hypertangent cases (native), PORTED FROM SYMPY
            specials.py      the special polynomials of degree one (linear monomials, hypertangent with sqrt(-1), Riccati
                             monomials with a rational special or none by Kovacic's conditions, eta*P(t) with constant
                             coefficients), the special parts of the denominators, the degree bounds of the linear
                             monomials (native; Bronstein ch. 6-7)
            cancellation.py  the cancellation cases beyond Bronstein's: the projection at a constant root of Dt (hypertangent
                             with sqrt(-1) in the field, nonlinear monomials), general linear monomials, nonlinear
                             monomials over C(x) by a linear differential equation (native)
            ratsols.py       rational solutions of linear differential equations over C(x) with parametric right hand
                             sides (Abramov), on the field elements of the tower (native)
            nonlinear.py     integrate_other_monomial: integration over the linear and nonlinear monomials which are not
                             primitive, hyperexponential or hypertangent (Riccati, t**3 - 2) (native; Bronstein ch. 5)
            riccati.py       the special polynomials of a Riccati monomial over QQ(x): Kovacic's cases 1 and 2 complete
                             (rational and symmetric-square solutions, poles grouped by factors over QQ), the order of
                             cancellation at a quadratic special polynomial (native; Kovacic 1986)
            algebraic_solutions.py  no algebraic solution of theta' == F(x, theta), deg >= 3, by the residue theorem on
                             its curve (Puiseux branches at infinity): Sirr empty for Dt == t**3 + x (native)
            algebraic.py     integrate_algebraic: roots of Möbius functions and square roots of quadratics of x, exp(c x),
                             log, atan, tan removed by a change of variable (the derivation D/Du), x as a stand-in
                             primitive mapped back to x; algebraic integrands to trager (native; the hook is in
                             risch_integrate_separate)
            radical_tower.py integrate_radical_tower: one radical whose radicand mixes the generators (sqrt(x + exp(x))):
                             the components in its powers, a Risch DE each, logarithms of residues and S-units for
                             square roots, nonelementary proofs (native; called by integrate_algebraic)
            mixed_exponential.py integrate_mixed_radicals, integrate_exponential_of_radical,
                             mixed_exponential_antiderivative: several radicands mixing x with the top monomial
                             (Kummer components); exp(r*y**s) over a Kummer field, a Risch DE in L (native; called
                             by algebraic_exponential)
            mixed_primitive.py integrate_mixed_arcs: inverse trigonometric and hyperbolic functions of different
                             arguments together, radicals of the primitive towers (native)
            primitive_fractions.py integrate_fraction: the fractions of a primitive level with radicals in the
                             tower (native; used by mixed_primitive)
            higher_polylogarithms.py higher_polylog_integrate, higher_polylog_antiderivative, real_forms:
                             antiderivatives with Li3 and higher (answers only, no verdict beyond weight 2)
                             (native; called by polylogarithms.polylog_integrate)
            polymatrix.py    FieldMatrix: immutable matrices over the field of the tower, rref, nullspace (native)
            hyperbolic.py    the exponential forms of sinh, cosh, tanh, ... for the tower and the rewriting of an
                             antiderivative back through them (native)
            arcs.py          asin, acos, asinh, acosh, asec, ... of a Moebius argument: integrated in the rational
                             parameter of their conic and written back (native)
            risch_sympy.py   the SymPy face: risch_integrate, risch_antiderivative, is_nonelementary, NonElementaryIntegral
                             (a SymPy Integral), rational_risch_de
            rationaltools.py ratint, ratint_ratpart, ratint_logpart, log_to_real, log_to_atan, polynomial_part: rational
                             functions by Hermite's reduction and Lazard–Rioboo–Trager over QQ and EX, the real forms
                             of Rioboo, the native RootSum (native), PORTED FROM SYMPY
            rationaltools_sympy.py the SymPy face of rationaltools (used by risch, trigonometric,
                             radicals)
        trager.py            Trager's algorithm for integrands rational in x and one square root of a polynomial, and for
                             one root of index n (native: the dense polynomials over QQ, number fields of a primitive
                             element of the constants, QQ(parameters), EX; the native rational integrator, Risch DE,
                             curves and Chebyshev's criterion)
        trager_sympy.py      the SymPy face of trager (the residues of the fields without radicals
                             of the general curve as CRootOf, through curves_sympy)
        superelliptic.py     the points of y**n = P(x) over finite fields, its L-polynomial, the orders of its
                             Jacobian and a proved bound on its torsion over a number field (torsion_bound: the
                             torsion test of the logarithmic part of trager.py on y**n = P; native, no SymPy)
        curves.py            Trager's algorithm on an arbitrary curve: several or nested radicals through a primitive element, the change of variable x = N + 1/z, Hermite reduction in a normal integral basis, residues by Puiseux expansions, the logarithmic part by linear algebra
                             (native: the native function fields, Puiseux expansions, number fields and cancel)
        curves_sympy.py      the SymPy face of curves (the field of the residues as SymPy's, CRootOf), used by trager_sympy
        curves_parametric.py Trager's algorithm on a general curve with parameters: Hermite reduction over Q(a, ...),
                             the criterion at infinity, differentials of the first kind, generic values (native)
        curves_torsion.py    Trager's torsion test: class numbers of the reductions of a curve modulo good primes (zeta
                             function from the places over GF(p**k), fields by Zech logarithms), the bound on the torsion
                             order of the Jacobian used by curves (native)
        summability.py       summable_integral, oscillatory_tail: Abel, Cesàro and Gaussian means of divergent
                             oscillatory integrals (native: the native limits; the regularised integrals by definite)
        summability_sympy.py the SymPy face of summability
        divergence.py        integral_divergence, divergences, local_divergence, divergence_condition, Divergence: proofs
                             that a definite integral diverges (the point, the side, the kind, the condition on the
                             parameters), by the exponential terms of the tail at each point, periodicity and Gruntz
                             comparisons; not called by definite (native)
        axisymmetric.py      region integrals with a rotational symmetry (bodies and surfaces of revolution) reduced to their
                             profile (native: the native cancel, numerical comparison and Gram–Schmidt process, PORTED FROM
                             SYMPY; the profile integral by the native regions, with the integrator given)
        axisymmetric_sympy.py the SymPy face of axisymmetric
        radicals.py          real antiderivatives of x**n * Q**(m/2), Q quadratic (Gradshteyn-Ryzhik 2.26), for the slices of regions,
                             and the Euler substitutions (native, with the native ratint)
        radicals_sympy.py    the SymPy face of radicals
        indefinite.py        indefinite_integral, verified_antiderivative, is_antiderivative, real_form, conjugate_logarithms:
                             the typed methods in turn, each antiderivative checked by differentiation (native: the native
                             methods, cancel, simplify, structure theorem, reliable values and special values; the native
                             manualintegrate and meijerint last; no SymPy method is left)
        indefinite_sympy.py  the SymPy face of indefinite, used by definite
        manualintegrate.py   integral_steps, manualintegrate, IntegralSolver, the rules (frozen dataclasses: URule,
                             PartsRule, ...): integration by the rules of a calculus course with the tree of the steps,
                             generator rules driven by the solver (native), PORTED FROM SYMPY
        integral.py          Integral (node): the unevaluated indefinite integral of the core, is_unevaluated (native)
        trigonometric.py     powers, products and rational functions of trigonometric and hyperbolic functions, inverse functions by parts
                             (native, with the native ratint)
        trigonometric_sympy.py the SymPy face of trigonometric
        heurisch.py          typed port of SymPy's heuristic Risch integrator, every result verified, PORTED FROM SYMPY (native: the
                             typed polynomials with placeholders for the constants, linear systems over QQ, number fields and
                             the fractions of the parameters, the native simplify and numerical comparison)
        heurisch_sympy.py    the SymPy face of heurisch (components, heurisch_antiderivative, heurisch_cases)
        rewriting.py         canonical forms (exponentials, logarithms of inverse hyperbolic functions) and substitutions x = t**k, u = exp(c x), x = exp(t)
                             (native: the native powsimp, cancel, factor and rewriting rules)
        rewriting_sympy.py   the SymPy face of rewriting
        algebraic.py         algebraic_integral, euler_substitutions, moebius_root, binomial_exponents, chebyshev_elementary,
                             binomial_hypergeometric_antiderivative: algebraic integrands of genus zero (native: the native
                             ask, limits and tidy; the rational integral and its numerical check by the native definite)
        algebraic_sympy.py   the SymPy face of algebraic, used by trager
        exponential.py       x**(v-1) exp(a x**n + b) by the incomplete gamma function in real forms, completed squares, rational functions of exp(c x)
                             (native, with the native ratint)
        exponential_sympy.py the SymPy face of exponential
        elliptic.py          elliptic_integral, radicand, real_roots, legendre_reduction, Reduction, cosine_substitution:
                             square roots of cubics and quartics reduced to Legendre's integrals, a range cut where the
                             radicand changes its sign (native: the native factorisations, the partial
                             fractions over the typed field of the constants, indexed roots, the native ask, the
                             native ratint)
        _ellipticfractions.py the typed fields of the constants of elliptic (constant_field: QQ, a number field,
                             QQ(r), the square roots of the maps adjoined), the partial fractions by Taylor
                             coefficients at the known roots (decompose), sign_on_interval (the sign of an
                             element on an interval of the one parameter, by real root isolation)
        elliptic_indefinite.py elliptic_antiderivative: indefinite R(x, sqrt(P)), P a cubic or quartic, by intervals in
                             Legendre's F, E, Pi (native)
        elliptic_trigonometric.py trigonometric_elliptic_antiderivative, sine_reduction: R(sin, cos) times one square
                             root (also sinh, cosh) in F, E, Pi with real amplitudes (native)
        elliptic_sympy.py    the SymPy face of elliptic, used by definite
        tests/
    solvers/                 solvers extending sympy.solvers (exports nothing: import the modules)
        stability.py         stability_conditions (Routh-Hurwitz and Schur with parameters, simplified by QE), hurwitz_determinants, routh_array (native)
        rootclassification.py real_root_classification (Hermite's form, Frobenius' rule, discrimination sequences), with parameters (native)
        elimination.py       eliminate, implicitize: elimination ideals of equations with polynomials, trigonometric functions, radicals, exponentials (native)
        isolation.py         TranscendentalRoot (node), isolate_real_roots, point_between, compare_points: exact real roots of
                             exp-log functions (native, the roots without radicals as IndexedRoot)
        isolation_sympy.py   the SymPy face of isolation (TranscendentalRoot as a SymPy Expr, interop converts)
        transcendental.py    solve_transcendental, polynomialize, Reduction: transcendental equations and inequalities
                             reduced to polynomial ones through kernels (native; the Lambert W candidates by the native
                             solvers (lambert=False skips them); the non-rational polynomial relations by solveset)
        transcendental_sympy.py the SymPy face of transcendental
        solveset.py          solveset, real_polynomial_solutions: SymPy's solveset of one relation over the reals (roots
                             told apart by reliable values, signs, the transcendental solver) and the complex numbers
                             (rational equations, images of the integers, radicals) (native, PORTED FROM SYMPY
                             solvers/solveset)
        solvers.py           solve_equation, solve_system, invert, checksol: SymPy's solve of one equation in one unknown
                             (roots, one generator, radicals of one base, _tsolve) and of polynomial systems (Groebner
                             basis, substitution); a root which holds under a condition on the parameters (the
                             unknown under log, an inverse function, a radical, a symbolic power, Abs) is a Piecewise
                             case with its condition, so are the roots where the leading coefficient vanishes
                             (lead_cases=False: generic only), cases=False gives the candidates (native, PORTED FROM SYMPY
                             solvers/solvers; the conditions are original)
        bivariate.py         solve_lambert: the Lambert W forms of SymPy's _solve_lambert (native, PORTED FROM SYMPY
                             solvers/bivariate)
        radical_equations.py radical_tower, eliminate, radical_values: equations with radicals of several bases or
                             nested radicals, with parameters: the tower of radicals, the eliminant by reductions and
                             first subresultants, the values of the radicals at a root (native; the conditions are
                             solvers.radical_condition)
        inequalities.py      solve_inequality: a relational solved for one variable (native, the rational case by
                             the CAD, the others by the native transcendental solver), PORTED FROM SYMPY
        conics.py            cone_point, cone_families: integer zeros of ternary quadratic forms (Legendre, Holzer), as
                             families k*(X(p, q), Y(p, q), Z(p, q)) (native)
        integers.py          linear Diophantine systems (Hermite), Contejean-Devie, Cooper's algorithm (native, the
                             results simplified by logic.boolalg)
        integers_sympy.py    the SymPy face of integers
        parametric.py        parametric_cases, ParametricCase: the cases of the parameters of a polynomial system, from
                             the regular chains (native)
        parametric_sympy.py  the SymPy face of parametric
        thue_equation.py     thue, ThueEquation, units_of_order, elements_of_norm: Thue equations F(x, y) = m by
                             Baker's bound and de Weger's LLL reduction (native; mpmath for the numerics)
        thue_equation_sympy.py the SymPy face of thue_equation (thue on SymPy forms)
        diophantine_curves.py mordell, reduced_cubic_forms, superelliptic, diop_curve: integer points on curves in two
                             unknowns (Mordell's equation by Thue equations of cubic forms, Runge's method, bounded
                             curves, shifted binary forms), reached by diophantine (native)
        kovacic.py           liouvillian_solution, dsolve_kovacic, normal_form, KovacicSolution: Kovacic's algorithm (native;
                             the native indefinite integration; rational_riccati, the rational Riccati solutions from
                             the hyperexponential solutions of linear_ode, in place of SymPy's solve_riccati)
        kovacic_sympy.py     the SymPy face of kovacic
        linear_ode.py        LinearOperator (the Ore ring K[D]), polynomial_solutions, rational_solutions,
                             hyperexponential_solutions/search, reduce_order_linear, dsolve_linear, gcrd, lclm, UPoly
                             (polynomials with any constant coefficients) (native; the native indefinite integration;
                             the classical hints of dsolve.solution_parts as the last resort)
        linear_ode_sympy.py  the SymPy face of linear_ode (the old API)
        dsolve.py            dsolve, explicit_solution, solution_parts, linear_coefficients, linear_basis: the classical
                             hints of SymPy's dsolve (constant coefficients, Euler, first order linear, reduction to the
                             lowest derivative, rational coefficients by linear_ode; variation of parameters; separable,
                             Bernoulli, exact, homogeneous coefficients, factorable), PORTED FROM SYMPY (native; no
                             cases of the special values: the callers make them)
        darboux.py           darboux_polynomials, exponential_factors, darboux_integrating_factor, darboux_first_integral,
                             prelle_singer, vector_field: Darboux polynomials and the Prelle–Singer procedure (native, over
                             QQ, number fields and QQ(parameters); the native indefinite integration)
        darboux_sympy.py     the SymPy face of darboux
        factorization.py     factor_operator, right_factor, left_factor, OperatorFactorization (Beke), variation_of_parameters,
                             solve_factored (native; the Grassmann–Plücker relations by the native solve_system)
        factorization_sympy.py the SymPy face of factorization
        linear_systems.py    CyclicReduction, cyclic_reduction, cyclic_vector, system_to_scalar, rational_system_solutions,
                             hyperexponential_system_solutions, dsolve_system, LinearSystemSolution: Y' = A Y + b by cyclic
                             vectors, Barkatou's rational solutions, variation of constants, rational_integral, on
                             ExprMatrix (native; the native linear_ode, factorization, matrix exponential, rational
                             integrator, indefinite integration and RootSum; exp(M g(x)) for A = g'(x) M, SymPy's
                             linodesolve of type 3, by the native matrix exponential)
        linear_systems_sympy.py the SymPy face of linear_systems (SymPy matrices)
        ode_systems.py       solve_ode_system, check_ode_system, polynomial_first_integrals: systems written as equations
                             (SymPy's calling convention; any order, not in normal form, differential-algebraic; nonlinear
                             by components, polar coordinates, orbits, polynomial first integrals) (native)
        ode_systems_sympy.py the SymPy face of ode_systems
        irregular.py         Place, irregular_places, local_exponential_parts, finite_exponential_parts, conjugate_sum:
                             exponential parts at irregular finite points (native; number fields of polys.domains)
        irregular_sympy.py   the SymPy face of irregular (alpha as SymPy's CRootOf)
        series_ode.py        series_solution, SeriesSolution, CoefficientRecurrence, classify_point: series solutions
                             at a point (Taylor, Frobenius with logarithms, irregular formal series, nonlinear
                             Taylor and singular power series, hypergeometric sums; native)
        special.py           special_solutions, bessel_solutions, whittaker_solutions, hypergeometric_solutions,
                             whittaker_m, whittaker_w (native; Riemann's equation at any three points, the quadratic
                             transformation, the named polynomial families and elliptic integrals)
        special_sympy.py     the SymPy face of special
        special_check.py     solves_by_special_odes, second_order_equation: a solution with hyper, meijerg, Bessel,
                             Whittaker, orthogonal polynomial or elliptic functions checked through their own
                             differential equations (native; the hook of ode._checkodesol)
        special_pullbacks.py pullback_solutions, bessel_pullback, whittaker_pullback, projective_gauge: Bessel and
                             Whittaker functions of a rational argument or its square root, with gauge transformations
                             (Debeerst–van Hoeij–Koepf, van Hoeij–Yuan; native)
        third_order.py       third_order_solutions, symmetric_square_root, reduce_to_second_order: third order
                             equations through second order ones, 0F2..3F2 (van Hoeij 2007; native)
        hypergeometric_pullbacks.py hypergeometric_pullback_solutions, hypergeometric_pullback, pullback_invariant,
                             HypergeometricPullback: second order equations solved by 2F1 of a rational function of
                             degree <= 6 (Kunwar–van Hoeij, Imamoglu–van Hoeij; native, over QQ, projective equivalence)
        _special_values.py   the isolated values of the parameters of ODE solutions: general_solution_cases, basis_cases,
                             solution_cases, solution_jacobian, ode_order (native, with the native
                             sympy_extras._special_values)
        _special_values_sympy.py the SymPy face of _special_values
        charpit.py           complete_integral, check_complete_integral: complete integrals of first order PDEs by
                             Charpit's method (native; the native solve_equation, the quadratures by the native
                             closed_antiderivative)
        charpit_sympy.py     the SymPy face of charpit
        dae.py               dsolve_dae, core_nilpotent_decomposition, dae_index, dae_matrices, check_dae,
                             matrix_exponential (Putzer): linear DAEs with constant coefficients on ExprMatrix
                             (native; the native indefinite integration of the particular solution)
        dae_sympy.py         the SymPy face of dae (SymPy matrices)
        lie.py               JetSpace, Symmetry, symmetries, check_symmetry, determining_system, symmetry_janet_basis:
                             Lie point symmetries by a polynomial ansatz (native; the Janet basis of polys.differential;
                             a leading derivative of degree three or more by the native solve_equation)
        undefinedpartials.py UndefinedPartials: the partial derivatives of undefined functions at compound arguments,
                             f(x + y, x*y), in one form (used by lie, pde, ode; native)
        lie_sympy.py         the SymPy face of lie (used by ode_sympy, second_order_sympy, pde_sympy)
        ode.py               ode_symmetries, canonical_coordinates, reduce_order, dsolve_lie, solve_ode, ReducedODE,
                             check_ode_solution (SymPy's checkodesol, PORTED FROM SYMPY; None, not False, when unproved): ODEs of any order by
                             reduction in canonical coordinates, and the dispatcher solve_ode (native; the classical hints
                             of dsolve.py; the native solve_equation and indefinite integration)
        ode_sympy.py         the SymPy face of ode (ReducedODE with SymPy attributes, the symmetries of lie_sympy)
        ivp.py               Condition, initial_conditions, apply_conditions: the ics of solve_ode (initial and boundary
                             value problems): the constants by parametric linear algebra with cases, limits at singular
                             points and at infinity, solve_system otherwise (native)
        second_order.py      second_order_rhs, integrating_factor_xy, integrating_factor_p, is_linearizable, linearize,
                             rectify_symmetries, commuting_pair, transformed_rhs, dsolve_second_order, FirstIntegral,
                             Linearization: integrating factors and linearisations of y'' = Phi (native; the native
                             indefinite integration and solvers; the classical hints of dsolve.py)
        second_order_sympy.py the SymPy face of second_order
        nonlinear_ode.py     dsolve_nonlinear, reduced_solutions, total_antiderivative, scaling_symmetry, Scaling:
                             nonlinear ODEs of order >= 2 reduced by their form (y missing, exact and integrating
                             factors, autonomous, inversion, scaling), tried by solve_ode before the point symmetries
                             (native; the native indefinite integration and solve_equation)
        pde.py               pdsolve (the front end: characteristics, constant coefficients, second order, separation,
                             similarity), pde_symmetries, similarity_reduction, pdsolve_lie, check_pde_solution:
                             similarity reductions of PDEs (native; the classical hints of dsolve.py; the native
                             solve_equation)
        pde_common.py        the steps the PDE solvers share: jets for u and its derivatives, the arbitrary functions
                             (native)
        pde_first_order.py   first order linear and quasilinear PDEs by the method of characteristics, Cauchy data
                             (native)
        pde_constant.py      linear PDEs with constant coefficients: exponential solutions, factored operators,
                             particular solutions (native)
        pde_second_order.py  second order PDEs in two variables: classification, canonical forms, d'Alembert,
                             general solutions (native)
        pde_separation.py    separation of variables, multiplicative and additive (native)
        pde_sympy.py         the SymPy face of pde
        first_order.py       riccati_ode, chini_ode, abel_ode, lagrange_ode, dsolve_first_order: Riccati, Chini, Abel
                             and d'Alembert–Lagrange equations (native; the native indefinite integration; the
                             classical hints of dsolve.py for the linear equation of a Lagrange equation; the
                             Prelle–Singer procedure of darboux through first_order_sympy)
        first_order_sympy.py the SymPy face of first_order (used by ode, darboux), and prelle_singer_of_core
        abel.py              abel_coefficients, abel_invariants, abel_equivalence, particular_solution, air_solution,
                             abel_by_invariants, AbelInvariants, AbelTransformation: invariants and integrable classes
                             of Abel equations (native; the native indefinite integration and solvers)
        abel_sympy.py        the SymPy face of abel
        tests/
    simplify/
        structure.py         the structure theorem: ElementaryTower, canonical_form, is_zero, equal (native, with the
                             native sample points and reliable values)
        structure_sympy.py   the SymPy face of structure
        signsimp.py          signsimp, sub_pre, sub_post (ported from SymPy)
        radsimp.py           fraction, numer, denom, collect, collect_dict, rcollect, radsimp, rad_rationalize, split_surds (ported from SymPy)
        sqrtdenest.py        sqrtdenest, sqrt_depth, is_algebraic (ported from SymPy)
        gammasimp.py         gammasimp, combsimp (ported from SymPy)
        ratsimp.py           ratsimp: the division over QQ, QQ_I and EX (ported from SymPy; no SymPy at run time)
        trigsimp.py          trigsimp (matching, fu), futrig, exptrigsimp (ported from SymPy)
        fu.py                fu and its TR rules (TR0-TR22, TRmorrie, TRpower), greedy strategies, hyper_as_trig (ported from SymPy)
        powsimp.py           powsimp, powdenest, multiplicity, _denest_pow (ported from SymPy)
        simplify.py          simplify, logcombine, posify, nsimplify, collect_abs, nc_simplify, besselsimp (ported from SymPy)
        normalform.py        normal_form: rational normal form modulo sin**2 + cos**2 = 1, radicals and I (a Groebner basis of coprime leading monomials)
        hyperexpand.py       hyperexpand: formula tables, shift operators, plans, Slater's theorem (ported from SymPy)
        hypersum.py          special_value: summation theorems of 2F1 and 3F2 (Gauss ... Rogers-Dougall) and their
                             contiguous versions by the rows of hyperexpand's shift operators (native)
        meijerlog.py         Meijer G-functions with coincident poles: Tricomi U at half-integers, Bessel products,
                             G^{2,2}_{2,2} and G^{2,0}_{2,2} as 2F1 of 1 - z (native; used by hyperexpand)
        multisection.py      pFq with parameters in complete sets x + j/k as a mean over the k-th roots (native)
        tests/
    logic/                   propositional logic on the core's Booleans (exports nothing: import the modules)
        boolalg.py           simplify_logic, SOPform, POSform: minimal two-level forms by Quine-McCluskey; to_nnf,
                             is_nnf, to_cnf, to_dnf, eliminate_implications, distribute_and_over_or, distribute_or_over_and
                             (the to_nnf methods of the connectives, ITE's too) (native, PORTED FROM SYMPY logic/boolalg)
        boolsimp.py          simplify_boolean, simplify_univariate: SymPy's simplify of Boolean formulas (native, PORTED
                             FROM SYMPY boolalg's _eval_simplify; the univariate intervals computed natively, maximal,
                             or SymPy's from piecewise_intervals (sympy_intervals, for piecewise), endpoints decided on
                             the formula; the patterns of And and Or matched structurally; Xor by its algebraic
                             normal form and the patterns of Xor; used by piecewise and by refine's simplify)
        anf.py               to_anf, is_anf, distribute_xor_over_and, ANFform, anf_coeffs, bool_monomial, xor_evaluated
                             (SymPy's Xor constructor): algebraic normal forms (native, PORTED FROM SYMPY logic/boolalg;
                             relations of compound sides are variables, where SymPy raises AttributeError)
        cnf.py               to_clauses, conjunction, Clauses: conjunctive normal forms encoded with integers (native,
                             PORTED FROM SYMPY assumptions/cnf)
        dpll2.py             SATSolver, propositional_models, is_satisfiable: DPLL with watched literals and VSIDS, every
                             model in a deterministic order (native, PORTED FROM SYMPY logic/algorithms/dpll2)
        tests/
    calculus/                periodicity, lcim (util.py): the period of a function (ported from SymPy);
                             interpolation.py: interpolating_polynomial, hermite_interpolation, cubic_spline, least_squares, polynomial_fit;
                             optimization.py: minimize, maximize, value_range, minimize_parametric (exact global optima of polynomials under polynomial constraints, by CAD)
    geometry/                quadrics.py: classify_conic, classify_quadric (affine types by rank and signature; centre, axes, eccentricity)
    physics/                 dimensional.py: pi_groups (Buckingham Pi by an LLL reduced integer kernel), solve_for, SI
    steps/                   step-by-step solutions: core.py (Step dataclasses, generator rules, StepSolver, format_steps), equations.py (solve_steps), inequalities.py (inequality_steps), systems.py (system_steps), derivatives.py (derivative_steps)
    diffgeom/                metric.py: Metric (Christoffel symbols, Riemann, Ricci, Einstein, Weyl, geodesics, Killing equations); tensors.py: Tensor (index positions, contraction, covariant derivative); classical.py: Curve (curvature, torsion, Frenet frame), Surface (fundamental forms, Gaussian and mean curvature)
    matrices/                ExprMatrix: a small immutable matrix of expressions (what hyperexpand needs)
      domainmatrix.py        DomainMatrix[T] over a Domain[T]: Bareiss determinant, fraction-free Gauss-Jordan (rank, null space, inverse, systems), Berkowitz characteristic polynomial, adjugate
      linalg.py              the same on ExprMatrix: entries as fractions over ZZ[kernels], pivots certified by the zero test when the kernels are not symbols
                             (Float entries are the exact rationals they store, in linalg, eigen, svd, decompositions and functions: no tolerance;
                             float_precision, exact_matrix, approximate, approximate_matrix)
      eigen.py               eigenspaces per irreducible factor of the characteristic polynomial (elimination over K[x]/(f)), eigenvalues, eigenvectors, diagonalize, jordan_chains, jordan_form
      decompositions.py      lu, ldl, cholesky, qr, gram_schmidt, rank_factorization, congruence_diagonalize, inertia, positive definiteness
      equations.py           sylvester_solve, lyapunov_solve, discrete_lyapunov_solve, linear_matrix_equation, commuting_matrices, kronecker_product
      normalforms.py         smith_normal_form, hermite_normal_form and popov_form over K[x], invariant_factors, matrix_minimal_polynomial, frobenius_form, elementary_divisors, is_similar
      parametric.py          parametric_cases(M, operation): the cases of the parameters of rank, rref, nullspace, linear_solve, lu, ldl, qr,
                             eigenvalues, eigenvectors, jordan_form, minimal polynomial, invariant factors (candidates from the pivots,
                             discriminants, minors; each checked against the operation at the point)
      steps.py               step-by-step elimination: rref_steps, echelon_steps, inverse_steps, solve_steps, determinant_steps (RowOperation, Step)
      calculus.py            jacobian, gradient, hessian (bordered), wronskian, classify_critical_point
      riccati.py             riccati_solutions, care_solve, lqr, dare_solve, dlqr (exact, by the polynomial system and a certified Routh-Hurwitz test)
      statespace.py          controllability, observability, transfer_function, pole_placement (Ackermann), realization, Kalman decompositions, minimal_realization
      pencils.py             generalized eigenvalues and eigenvectors of A v = x B v (finite and infinite), pencil_polynomial
      markov.py              MarkovChain: classes, periods, stationary distributions, absorption, hitting times, limits (exact)
      svd.py                 singular_values, exact compact svd of rational matrices
      svd_numberfield.py     real_embeddings, real_field_svd: the exact svd over a real algebraic number field QQ(alpha) and I, at each real root (the cases of svd at irrational values of a symbol); number_field_matrix: several algebraic numbers over one field of a primitive element
      functions.py           component matrices, matrix_exp, matrix_power, matrix_function, float_guard_digits (the guard digits of the
                             closed forms in a parameter for a matrix of floats)
    vector/                  orthogonal.py: OrthogonalCoordinates (gradient, divergence, curl, laplacian), cartesian, cylindrical, spherical
    printing/                printers of the native objects (no SymPy): the typed framework, the LaTeX printer and the
                             pretty printer; exports latex, pretty, pprint, init_printing; see docs/printing.md
        framework.py         Binding, Position, Context, Result, needs_brackets (the only place where brackets are decided),
                             Dispatcher (rules by class, never by name), TreePrinter: generic over the output type; BOTH
                             printers use it (one scale of bindings, one list of positions): a new level or flag goes here
        conventions.py       split_super_sub, GREEK_NAMES, GREEK_LETTERS, translate_name: the reading of names shared by the printers,
                             PORTED FROM SYMPY (printing/conventions.py)
        latex.py             latex(expr, **settings), LatexSettings, LatexPrinter, RULES: the rules of the core classes, the
                             matrices, the polynomials, the Python values, PORTED FROM SYMPY (printing/latex.py)
        _latex_names.py      symbols with scripts, Greek letters, modifiers, escaping, PORTED FROM SYMPY
        _latex_functions.py  the rules of the functions with a notation of their own, PORTED FROM SYMPY
        _latex_objects.py    the rules of Piecewise, Sum, Product, Integral, the sets, quantifiers, sequences, series, roots, PORTED FROM SYMPY
        interactive.py       init_printing, reset_printing, repr_latex and repr_pretty (what _repr_latex_ and _repr_pretty_
                             of Basic, ExprMatrix, Poly, DomainMatrix do), native_pretty (the pretty printer of the session),
                             text_form, set_pretty_printer (another two-dimensional text printer)
        pretty/              the pretty printer: pretty, pprint, pretty_picture, pretty_use_unicode, pretty_repr
          layout.py          Picture (rows of text with a baseline), PrettyResult = Result[Picture], PrettyContext, TOP,
                             PORTED FROM SYMPY (printing/pretty/stringpict.py)
          symbology.py       Symbology: the characters in Unicode and ASCII, the names of symbols, PORTED FROM SYMPY
          engine.py          PrettyPrinter (a TreePrinter of pictures), PrettySettings, rule_for/rule_table, the layouts
                             (fraction, power, root, parens, applied: a function takes the exponent offered by its parent)
          rules_core.py, rules_calculus.py, rules_functions.py, rules_sets.py, rules_other.py
                             the rules, PORTED FROM SYMPY (printing/pretty/pretty.py)
          pretty.py          RULES (the Dispatcher of all rules), the Python values, matrices and polynomials, the entry points
          tests/             test_sympy_agree.py (pictures equal to SymPy's), test_semantics.py (different trees never
                             print alike), test_sympy_issue_30844.py
        tests/               corpus.py (expressions printed as in SymPy), latex_reader.py (a LaTeX reader for the semantic
                             test), test_latex_issue_30844.py (one test per item of sympy/sympy#30844), test_unified.py
                             (both printers on the one framework, the interactive session)
    series/                  residue; limit_seq, difference_delta, dominant (limitseq.py); oscillation_limit (oscillation.py: the
                             exact bounds of a limit with bounded waves), limit_on_cut (branchcuts.py: the side of
                             a branch cut), reflected (reflection.py: gamma functions at -oo) and enclosed_limit
                             (enclosures.py: gamma functions of gamma functions at oo between elementary bounds, limits by
                             parts), used by core/limits.py;
                             limitrules.py: the cases of the poles of gamma functions in the parameters, asymptotic forms of
                             LambertW, factorial2 and Ei, moduli of complex exponentials; fps, FormalPowerSeries,
                             FormalPowerSeriesProduct/Compose/Inverse (formal.py: the rational and hypergeometric
                             algorithms, the full partial fractions by Taylor coefficients at the roots, rsolve_linear);
                             fourier_series, FourierSeries, FiniteFourierSeries (fourier.py: the coefficients by the
                             native definite_integral, the index a positive integer); SeqFormula, SeqPer, SeqAdd, SeqMul,
                             RecursiveSeq, SeqBase.find_linear_recurrence (gfvar: the generating function),
                             sequence (sequences.py); SeriesBase (series_class.py) (native, ported from SymPy);
                             approximants.py: pade, rational_interpolate, series_reversion (Euclid, Lagrange inversion);
                             fouriercoefficients.py: fourier_coefficients, fourier_partial_sum (piecewise polynomials by repeated
                             integration by parts, symbolic index); eulermaclaurin.py: sum_expansion, product_expansion
                             (the Euler-Maclaurin formula with its constant); singularityanalysis.py: coefficient_asymptotic
                             (Flajolet-Odlyzko transfer at the dominant singularities); discreteasymptotic.py:
                             discrete_asymptotic (expansions of sequences as n -> oo)
    sets/                    Interval, FiniteSet, Union, Intersection, Complement, Reals, Contains, ProductSet, PointSet (finite sets of tuples),
                             SetOfSets (finite sets of sets; Contains and Set.contains take a set as the element);
                             Naturals, Naturals0, Integers, Rationals, Complexes, ImageSet (fancysets.py); ConditionSet (conditionset.py);
                             PowerSet (powerset.py, Set.powerset) (ported from SymPy)
    ntheory/                 number theory without SymPy: isprime (BPSW), nextprime/prevprime, factorint (Pollard-Brent);
                             quadratic_forms.py: binary quadratic forms, class numbers, r2/r3/r4, Hilbert symbols, fast Pell
    polys/
        domains/             the typed coefficient domains of the standalone layer (Domain[T]: ZZ, QQ, GF, AlgebraicField, PolynomialRing, FractionField, SparsePolynomialRing with SymPy's PolyElement gcd, SparseFractionField (SymPy's FracField, to_ring), RationalPolynomialRing, IteratedPolynomialRing for dmp_rr_prs_gcd, ExpressionDomain EX: expressions of the core, PORTED FROM SYMPY); see docs/dense.md
        densebasic.py        dense univariate polynomials over a Domain[T] (list[T], highest degree first)
        densearith.py        dup_add/mul/pow/div/pdiv/exquo over a Domain[T]
        densetools.py        dup_diff/eval/shift/compose/content/primitive/monic/trunc/clear_denoms
        euclidtools.py       dup_gcd (Euclid, subresultant PRS), dup_resultant, dup_prs_resultant (ported), dup_discriminant, dup_gcdex (typed, no SymPy)
        polytools.py         Poly over ZZ, QQ, ZZ[a,..], QQ[a,..], ZZ(a,..), QQ(a,..) (fraction fields: rep/den, den in the
                             symbols of the domain, reduced; domain='ZZ(y)' names one) (ported from SymPy, printed as SymPy): gcd, lcm, resultant, factor_list (multivariate, ZZ[a]), sqf_list, div; degree, LC, gcd, lcm, resultant, factor, factor_list, sqf, sqf_list, cancel, invert (no SymPy; cancel over CC and EX too)
        gaussianfactor.py    multivariate factorisation over ZZ_I and QQ_I (Trager over QQ<I>, ported from SymPy)
        polyerrors.py        SymPy's polynomial exceptions (ported)
        algebraicfactor.py   ext_factor_list, AlgebraicPolynomialRing: multivariate factorisation and gcd over a number field QQ(alpha) (Trager)
        heuristicgcd.py      heugcd over ZZ (ported from SymPy), deflate/inflate; IntegerPolynomialRing uses it
        rationaltools.py     together (ported from SymPy)
        multifactor.py       zz_factor, zz_wang: multivariate factorisation over ZZ by Wang's EEZ on sparse PolyElement (ported from SymPy)
        multisqf.py          sqf_list over ZZ, QQ, ZZ[a], QQ[a] in several variables (SqfDomain; ported from SymPy)
        partfrac.py          apart by undetermined coefficients, full=True by Bronstein's RootSum over QQ (ported from SymPy; no ZZ(a))
        rootoftools.py       RootSum (node), root_sum: sums of a function over the roots of a polynomial (the rational
                             case by the trace, doit, diff, numerical values; native), PORTED FROM SYMPY
        complexrootof.py     ComplexRootOf (node, SymPy's CRootOf), rootof, all_roots, real_roots, algebraic_number: complex
                             algebraic numbers in SymPy's order of the roots (native), PORTED FROM SYMPY
        polyroots.py         roots: linear, quadratic, binomial, cyclotomic, cubic, quartic, decomposition, factoring (ported from SymPy; no EX/simplify);
                             roots_cases, generic_roots, formula_degeneracies: the cases where Cardano's and Ferrari's formulas are 0/0 (original)
        roots.py             radical_form, in_radicals: SymPy's CRootOf (wrapped foreign nodes) in radicals (native; the components over EX by polyroots.ex_roots)
        roots_sympy.py       the SymPy face of roots
        subresultants.py     dup_psc (over a Domain[T], towers for several variables), psc (on rings.PolyRing): principal
                             subresultant coefficients (native)
        subresultants_sympy.py the SymPy face of subresultants: dup_psc, dmp_psc on SymPy's dense representation, psc on SymPy's rings
        polyutils.py         dict_from_expr, expr_from_dict: core expressions <-> typed polynomials (no SymPy)
        sqfreetools.py       dup_sqf_list/part/p (Yun, and GF(p))
        galoisfactor.py      gfq_factor, gfq_sqf_list, gfq_ddf, gfq_edf over domains.galoisfield.GaloisField (GF(p**n))
        galoistools.py       gf_factor, gf_ddf, gf_edf, gf_irreducible_p over FiniteField
        factortools.py       dup_zz_factor, dup_qq_factor (Zassenhaus; van Hoeij's knapsack recombination from 10 modular factors on), dup_zz_hensel_lift, dup_ext_factor (Trager)
        lattice.py           lll, lll_reduction (integral LLL, Gram determinants), hermite_normal_form, integer_kernel, solve_integer_system, smith_normal_form (typed, no SymPy)
        rootisolation.py     dup_isolate_real_roots(_sqf), dup_count_real_roots (Sturm), dup_refine_real_root, over QQ
        numberfields/basis.py  integral_basis, field_discriminant (Round 2), polynomial_discriminant
        numberfields/qqbar.py  Algebraic: exact arithmetic on algebraic numbers (minimal polynomial + isolating region), algebraic_roots
        complexroots.py      Rectangle, dup_count_complex_roots (winding numbers by Sturm), dup_isolate_complex_roots(_sqf), dup_refine_complex_root, dup_count_roots_right_of, dup_count_roots_in_disc, Hurwitz and Schur stability, over QQ
        polyclasses.py       DensePoly[T]: rep, domain, gen; the dense algorithms as methods, factorisation and roots through the domain
        rings.py             PolyRing[T], PolyElement[T] (dict[Monomial, T]), the orders of orderings.py, div by a list
        ideals.py            Ideal: operations and invariants of ideals over the typed fields, groebner (F4, the modular
                             fallback of modulargroebner), normal_form, the Gröbner walk, separating_forms, the decompositions
                             and rur (native)
        ideals_sympy.py      the SymPy face of ideals (the old API on SymPy objects), and the steps which stay on SymPy
                             (the *_of_core functions)
        idealdecomposition.py radical, equidimensional_parts, minimal_primes, primary_decomposition (GTZ + SY),
                             associated_primes, is_primary, independent_set through regular chains (native)
        idealdecomposition_sympy.py the SymPy face of idealdecomposition (the ideals of ideals_sympy)
        bigatti.py           hilbert_numerator_coefficients, minimal_generators: Bigatti's algorithm on exponent tuples (no SymPy)
        hermite.py           real solutions of zero-dimensional systems: Hermite's quadratic form, sign determination,
                             decide_zero_dimensional (native)
        hermite_sympy.py     the SymPy face of hermite
        comprehensive.py     comprehensive Gröbner systems (Kapur-Sun-Wang), exists_complex,
                             complex_quantifier_elimination, reduce_complex: reduction over C (native)
        comprehensive_sympy.py the SymPy face of comprehensive
        groebnerwalk.py      groebner_walk (liftings by normal forms and by cofactors), extended_groebner (Buchberger with
                             representations), is_groebner, normal_form, initial_form on rings.PolyRing (native; ideals re-exports)
        groebnerwalk_sympy.py the SymPy face of groebnerwalk (SymPy's rings and orders; ZZ through QQ, as SymPy's groebner)
        f4.py                f4 on rings.PolyRing (typed, no SymPy): reduced Gröbner bases by Faugère's F4 (the default direct algorithm); row_echelon
        zerodim.py           solve_zero_dimensional: exact solutions (Algebraic coordinates) of zero-dimensional systems over QQ by the shape lemma
        berlekampmassey.py   berlekamp_massey: the shortest linear recurrence of a sequence over a field
        fglm.py              fglm, groebner_by_fglm on rings.PolyRing (typed, no SymPy): change of order for zero-dimensional ideals
        interop.py           qq/zz/gf_from_sympy and _to_sympy, typed_order: the boundary with SymPy's rings
        hilbert.py           hilbert_numerator (DensePoly over ZZ), hilbert_series, reduced_hilbert_series, minimal_generators:
                             Bigatti's algorithm for monomial ideals (native; bigatti.py computes)
        hilbert_sympy.py     the SymPy face of hilbert (SymPy Poly and expressions)
        rur.py               rur, RationalUnivariateRepresentation: Rouillier's representation of zero-dimensional ideals from
                             traces (native; the exact solutions on IndexedRoot and the native CRootOf)
        rur_sympy.py         the SymPy face of rur (Poly and SymPy expressions)
        modulargroebner.py   modular_groebner: reduced Gröbner bases over QQ and ZZ modulo primes, proven (Arnold), on rings.PolyRing;
                             direct_groebner (F4 or Buchberger), groebner (the dispatcher Ideal calls) (native)
        modulargroebner_sympy.py the SymPy face of modulargroebner (SymPy's ring elements; SymPy's groebner over the other domains)
        buchberger.py        buchberger, s_polynomial on rings.PolyRing over a typed field (settings.groebner_algorithm 'buchberger'), PORTED FROM SYMPY
        stronggroebner.py    strong_groebner, strong_reduce on rings.PolyRing over ZZ (typed, no SymPy): S- and G-polynomials
        orderings.py         MonomialOrder, lex, grlex, grevlex, WeightOrder, BlockOrder, elimination_order, as_order: the
                             orders of rings.PolyRing (native; rings re-exports them)
        orderings_sympy.py   the SymPy face of orderings: WeightOrder, BlockOrder, elimination_order as SymPy MonomialOrder
        virtual_substitution.py  linear and quadratic quantifier elimination by virtual substitution (Loos-Weispfenning,
                             Weispfenning), with_sides, to_nnf (native, the results simplified by logic.boolalg)
        virtual_substitution_sympy.py  the SymPy face of virtual_substitution
        puiseux.py           Newton–Puiseux expansions of the branches of a plane curve at a point and at infinity, conjugate branches over
                             exact number fields (Duval; AlgebraicField, the rationals as RATIONALS) (native)
        puiseux_sympy.py     the SymPy face of puiseux (Poly, SymPy's number fields both ways), and field_of (CRootOf points)
        functionfields.py    FunctionField[T]: arithmetic in K(x)[y]/(F), integral bases (Trager's Round 2 over K[x]), local bases at
                             infinity, bases normal at infinity, over QQ, number fields, parameters (native)
        functionfields_sympy.py the SymPy face of functionfields (coordinates in SymPy's K(x)), used by integrals/curves_sympy.py
        tests/
        cad/                 cylindrical algebraic decomposition (exports nothing: import the modules)
            projection.py    projection operators (McCallum, Hong), projection_sets, on the typed Poly (native)
            projection_sympy.py the SymPy face of projection (SymPy's Poly in and out)
            samplepoints.py  exact real algebraic sample points (SamplePoint) on qqbar.Algebraic and AlgebraicField (native)
            samplepoints_sympy.py the SymPy face of samplepoints (Rational and CRootOf in and out)
            lifting.py       lifting phase, cylindrical_algebraic_decomposition, CAD, CADCell, Lifting (native)
            lifting_sympy.py the SymPy face of lifting (cells with SymPy points), used by qe, cylindrical, regions
            qe.py            quantifier_elimination, decide, sample_points, solution_set, truth_tables (native)
            qe_sympy.py      the SymPy face of qe (SymPy formulas and sets, CRootOf), and _compile for the regions
            cylindrical.py   cylindrical_formula, cylindrical_set, cylindrical_cases (native)
            cylindrical_sympy.py the SymPy face of cylindrical
            indexedroot.py   IndexedRoot (node), indexed_root, real_root, real_number, algebraic_of: root functions and
                             real algebraic numbers of the answers (native)
            indexedroot_sympy.py IndexedRoot as a SymPy Function; interop converts (a root with rational coefficients is CRootOf)
            tests/
        differential/        differential algebra on the core (native; coefficients in ZZ[p, x] of the typed layer)
            ring.py          DifferentialRing: derivatives, rankings (orderly, elimination by blocks), conversion of
                             core expressions, integer_product/integer_quotient (fast ZZ[p, x] arithmetic)
            janet.py         janet_basis, JanetBasis: linear systems of PDEs, Hilbert series, series solutions
            polynomial.py    DifferentialPolynomial: leader, initial, separant, Ritt's reduction
            rosenfeld_groebner.py  rosenfeld_groebner: regular differential systems of polynomial ODEs and PDEs
                             (the native Ideal, regular chains and factor_list)
            tests/           test_differential_native.py on the core; the other tests on the face
        differential_sympy.py the SymPy face of differential (the old API on SymPy objects, SymPy's QQ(p, x) and
                             ZZ[p, x] coefficients, the chains of regularchains_sympy)
        regularchains/       triangular decompositions of polynomial systems (native)
            recursive.py     polynomials of rings.PolyRing over ZZ in their main variable: initial, lazy pseudo-division,
                             subresultant chains (prem, subresultants ported from SymPy)
            operations.py    Chain, Decomposer: regularize, regular_gcd, intersect, extend, triangularize (Lazard, Kalkbrener)
            regularchain.py  RegularChain, triangularize, regular_gcd (the public interface on core expressions)
            solutions.py     exact_solutions: the points of a chain without free variables (IndexedRoot, the native
                             CRootOf, radicals), PORTED FROM SYMPY (Poly.nroots)
            tests/           oracle.py checks the decompositions of the face with Gröbner bases
        regularchains_sympy/ the SymPy face of regularchains (RegularChain, triangularize, regular_gcd on SymPy objects)
            solutions.py     exact_solutions: the points of a chain without free variables (CRootOf, radicals)
docs/                        longer documentation per module
.github/workflows/           tests.yml (CI), release.yml (PyPI publishing on tags)
conftest.py                  pytest configuration (SymPy-style doctest display)
pyproject.toml               package metadata; version is read from sympy_extras/__init__.py
```

Tests live next to the code in `tests/` subdirectories, as in SymPy, and
are shipped with the package.

## Conventions

- Follow SymPy's coding conventions: the low level polynomial routines use
  the dense `dup_*`/`dmp_*` representation, the high level ones take `Expr`
  or `Poly`; use `Poly`, `CRootOf`, the domains in `sympy.polys.domains`
  and SymPy's own containers rather than reinventing them.
- Only use public or well-established SymPy APIs and check that the code
  runs on the minimum supported SymPy version declared in `pyproject.toml`
  (SymPy master and released versions differ; for instance
  `sympy.polys.densebasic.dmp_zero` takes one argument in releases).
- Docstrings use the SymPy style: a summary, `Parameters`, `Returns`,
  `Examples` (with `>>>` doctests) and `References` sections with `====`
  underlines.
- Doctests are run with `pytest --doctest-modules` and follow SymPy's
  conventions: results are displayed with `str`, so `QQ(2, 5)` prints as
  `2/5`. `conftest.py` installs the display hook.
- Tests use plain `assert` statements and `sympy.testing.pytest.raises`
  for exceptions, like SymPy's tests.
- Keep the code pure Python. The runtime dependencies are mpmath and, for
  now, SymPy, which only the SymPy faces and `interop` use (see "Native
  modules do not call SymPy" above).
- Do not write a second version of an algorithm the native modules already
  have: reuse it, and port from SymPy (with the notice) what is missing.

## Types: strict type stability (required)

Type stability is a hard requirement of this project, not a style
preference: the code must be translatable to a statically typed language
(C++ or Rust) one day, so every value must have one explicit, statically
known type. mypy in strict mode enforces it (`python -m mypy`, configured
in `pyproject.toml`) and the CI job fails on any error; the package ships a
`py.typed` marker.

Rules, all of them mandatory for every change:

1. **Every function, method, lambda-free callable and test has explicit
   parameter and return annotations.** No untyped or partially typed
   definitions; tests return `None` and their helpers are annotated too.
2. **No implicit `Any`.** `Any` is allowed only for elements of SymPy
   coefficient domains (`DomainElement`) and inside the dense polynomial
   aliases `Dup`/`Dmp`, both defined in `sympy_extras/_typing.py`. Do not
   introduce new uses of `Any`, `object` as a catch-all, or untyped
   containers (`list`, `dict`, `tuple` without parameters).
3. **Narrow at the SymPy boundary.** SymPy 1.14 ships no `py.typed` and
   few annotations, so its results are `Basic` or `Any`. The moment a
   SymPy value enters our code, convert it with the helpers of
   `sympy_extras/_typing_sympy.py` (`as_expr`, `as_boolean`, `as_symbol`,
   `as_set`, `free_symbols`, `sorted_symbols`), which check the class at
   run time and raise `TypeError` (the code written on the core uses the
   core's `as_expr` and `to_boolean`; `sympy_extras/_typing.py` imports no
   SymPy and holds only the aliases which need none). Never use `typing.cast` to silence a
   SymPy type; never rely on duck typing across a union.
4. **Unions are narrowed with `isinstance` before use**, `Optional` values
   are checked before use, and a function returns one type of value (or a
   documented `Optional`), never a value whose type depends on an
   argument, except through `@overload` on a literal argument (as
   `satisfiable` does with `all_models`).
5. **Name the structures.** Recurring shapes get an alias in
   `sympy_extras/_typing.py` (`Monomial`, `Sign`, `Truth`, `Weights`, ...;
   those written with SymPy's classes, `OrderSpec`, `QuantifierPrefix`,
   `ExprLike`, in `sympy_extras/_typing_sympy.py`) or in the module that owns them
   (`Solution`, `Rhs` in `pisigma.py`, `CellTruth` in `qe.py`, `Model`,
   `Witness` in `sat.py`). Use them instead of repeating tuple types.
6. **Attributes are declared with their type**, in `__init__` or as class
   level annotations, before being assigned in other methods
   (`PiSigmaField` declares `field`, `gens`, `zero`, ... in `__init__`).
   Attributes that SymPy sets dynamically (so that mypy cannot see them)
   are not read at all: narrow the object with `isinstance` to the class
   that declares the attribute (`_unit` narrows to `AlgebraicField`), or
   rebuild the value from a typed API (`_root_poly` builds the polynomial
   of a `ComplexRootOf` from its expression; `PiSigmaField` gets its zero
   and one from `field(0)` and `field(1)`). `getattr` is forbidden.
7. **`# type: ignore`, `typing.cast` and `getattr` are forbidden.** The
   code base has none, and a change that adds one is not accepted:
   restructure the code so that the types are honest instead. Two
   consequences of this rule shape the API:
   - Constructors do not evaluate. A SymPy-style `__new__` that returns a
     different object in trivial cases cannot be typed, so `ForAll(x, True)`
     is a `ForAll` instance and the trivial cases are reduced by
     `simplify()`, `prenex` and the functions consuming quantified
     formulas. Follow the same pattern for new classes.
   - Tests which check that a wrong argument type raises `TypeError` call
     the function through `sympy_extras._testing.untyped`, whose type
     `Callable[..., object]` makes the mismatch explicit instead of
     suppressing it. A compiled formula in `qe.py` is a small hierarchy of
     node classes with typed fields, not a tagged union.
8. **The mypy configuration is not to be weakened.** `strict = true` stays;
   the only relaxations are `disallow_untyped_calls` and
   `warn_return_any` (both forced off by SymPy's untyped API) and
   `strict_equality` for the tests (they compare SymPy numbers with Python
   literals). Do not add `ignore_errors`, per-module `disallow_*` = false,
   or new `ignore_missing_imports` entries beyond `mpmath`.
9. **Run mypy before every commit.** `python -m mypy` must report
   `Success: no issues found`; a change with type errors is not done, and
   the CI job (`typecheck` in `.github/workflows/tests.yml`) rejects it.

When SymPy gains annotations, tighten the configuration (enable
`warn_return_any`, then `disallow_untyped_calls`) rather than relying on
the relaxations. Issue #15 tracks what cannot be checked yet and the
planned typed core layer independent of SymPy objects.

## Regression tests for every bug

A bug which is fixed without a test comes back. Whenever a wrong result, a
crash, a hang or a state leak is found in this package — by a user, by a
benchmark driver, by a doctest of the documentation, or while working on
something else — the fix comes with a test:

1. **Write the test first**, as the smallest input which shows the wrong
   behaviour, and check that it fails on the unfixed code. A test which
   passes before the fix is testing something else.
2. **Put it next to the code it covers**, in the `tests/` directory of the
   subpackage, in the test function which covers that feature or in a new
   one named after the symptom (`test_precision_is_restored`,
   `test_extraneous_roots_are_dropped`).
3. **Say what the bug was**, in one comment line above the assertion: what
   was returned before, and why it was wrong. The comment is what makes
   the test readable in a year.
4. **Check the property, not the printed form**, whenever the two differ:
   a solution is checked by substitution, a sum against its partial sums,
   a sign against a sample point. A test which pins a printed expression
   fails on every harmless change of form and gets weakened or deleted.
5. **A bug found in SymPy** (not in this package) gets an entry in the
   issue tracker and, if the package works around it, a test of the
   workaround with the SymPy behaviour quoted in the comment, so that the
   workaround can be removed when SymPy fixes it.

The randomised drivers in `benchmarks/` (`fuzz.py`, `solve_random.py`,
`logic_random.py`, `verify_random.py`, `qf_nra.py`) exist to find these
cases: they cross-check the results against independent oracles
(numerical evaluation, brute force search, substitution). When one of them
reports a failure, the fix and its unit test follow; the driver itself is
not a substitute for the test.

## Running the tests

```
pip install -e ".[test]"
python -m pytest
```

This runs the unit tests and the doctests of every module under
`sympy_extras/`. The examples in `README.md` and `docs/` are doctests too:

```
python -m pytest --doctest-glob='*.md' README.md docs
python -m mypy
python -m pyflakes sympy_extras conftest.py
```

Run everything before committing; a change is not done until the tests,
mypy and pyflakes pass. Run the documentation examples as a whole, not
page by page: stale examples hid a regression for a week. After a push,
look at the result of the continuous integration (`gh run list`): its
machines are slower, it runs with `SYMPY_EXTRAS_TIME_SCALE=3`
(`settings.time_scale` multiplies every time limit), and a test which only
fails there is a computation too close to its time limit; on a loaded
machine a test can fail for the same reason.

## Adding a new algorithm

1. Put it in the subpackage matching the SymPy module it extends, with
   tests in the neighbouring `tests/` directory.
2. Export the public names from the subpackage `__init__.py` and list them
   in `__all__`.
3. Add a page in `docs/` if the module needs more explanation than the
   docstrings, and a short section with an example to `README.md`.
4. Add an entry to `CHANGELOG.md` under the upcoming version.
5. State the provenance in the commit message (AI model used, original
   pull request if the code was ported from a SymPy pull request).

## Releasing

Releases are cut from `master` by pushing a tag `vX.Y.Z` that matches
`__version__` in `sympy_extras/__init__.py`. The `Release` workflow checks
the version, runs the tests, builds the sdist and wheel, publishes them to
PyPI with trusted publishing and creates a GitHub release. Bump the version
and the changelog in a commit before tagging; never publish a version that
was already published. See the `Releasing` section of `README.md`.

## Things not to do

- Do not call a SymPy routine which may not terminate (`integrate`,
  `dsolve`, `solve`, `simplify` on unbounded input, `checkodesol`) without
  a time limit: wrap it with `sympy_extras._timeout.attempt`, as the
  solvers do, so that every public function returns.
- Do not decide anything from a plain `evalf` of a closed form (a value
  against a quadrature, a difference at a sample point, a residual, a
  sign): evaluate it with `sympy_extras._numeric.reliable_value` (on SymPy
  objects `sympy_extras._numeric_sympy.reliable_value`), which
  writes the sums which are exactly zero 0 and returns `None` for a value
  whose branch a rounding error chooses (sympy-extras#65), and treat
  `None` as "nothing was checked".
- Benchmarks against external collections live in `benchmarks/`, download
  their data on first use into `benchmarks/.cache/` (never committed) and
  are not part of the test suite; the unit tests must stay fast.
- Do not change SymPy's behaviour from this package (no monkeypatching).
- Do not add dependencies beyond SymPy without a discussion.
- Do not delete or weaken a test to make the suite pass.
- Do not fix a bug without adding the test which fails on the unfixed code
  (see *Regression tests for every bug*).
- Do not silently drop the provenance of ported code, nor the
  `PORTED FROM SYMPY` notice of a file (keep it when the code is
  rewritten further; remove it only when nothing of the port remains).
- Do not add an unannotated function, an untyped container, a new `Any`,
  a `cast`, a `getattr` or a `# type: ignore`, and do not weaken the mypy
  configuration.
