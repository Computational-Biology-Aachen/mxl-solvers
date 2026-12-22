# mxl-solvers

The C ODE solvers and fit drivers shared by [MxlPy](https://github.com/Computational-Biology-Aachen/MxlPy)'s `Native` integrator (via [mxlpy-native](https://github.com/Computational-Biology-Aachen/mxlpy-native)) and [mxlweb-core](https://github.com/Computational-Biology-Aachen/mxlweb-core)'s WASM backend. Both repos used to keep their own copies, which drifted apart. This repo is now the only place these files change.

| File | Solver | Origin | Licence |
|---|---|---|---|
| `c/radau5.c` | RADAU5, implicit Runge-Kutta for stiff problems | Hairer & Wanner, `fortran/radau5.f` via f2c, plus local fixes (below) | `licences/HAIRER-LICENCE.txt` |
| `c/dopri5.c`, `c/dop853.c` | Explicit Runge-Kutta 5(4) and 8(5,3) | Hairer & Wanner via f2c | `licences/HAIRER-LICENCE.txt` |
| `c/decsol.c`, `c/dc_decsol.c` | Linear algebra for RADAU5 | Hairer & Wanner via f2c | `licences/HAIRER-LICENCE.txt` |
| `c/f2c.h`, `c/libf2c_stubs.c` | The parts of libf2c the f2c output needs | f2c | |
| `c/lsoda.c`, `c/lsoda.h` | LSODA, switching automatically between Adams (non-stiff) and BDF (stiff) | SciPy `scipy/integrate/src` at main d1d4a8aa11 (the merge of scipy/scipy#26092, which honours the minimum step `RWORK(7)`; still SciPy's latest `lsoda.c` on 2026-11-27), plus optional discrete-adjoint hooks (`nordsieck_tape.h`, unset = unchanged behaviour), a corrector-convergence factor (`conit_scale`), an interrupt flag polled before every step (`interrupt`, NULL = unchanged) and the local fixes below. Otherwise the code `scipy.integrate` runs. | `licences/SCIPY-LICENCE.txt` |
| `c/sundials/` | CVODES: variable-order BDF (stiff) and Adams-Moulton (non-stiff), with forward sensitivities (staggered or simultaneous corrector), with dense/band matrices, the dense direct linear solver and Newton/fixed-point iteration | [SUNDIALS](https://github.com/LLNL/sundials) v7.9.0 (tag `v7.9.0`), upstream layout, unchanged except the two config headers (below) and `scripts/patches/sundials-nordsieck-tape.patch` (discrete-adjoint hooks on the Nordsieck array, re-applied by `scripts/import-sundials.sh`) | `licences/SUNDIALS-LICENCE.txt` (BSD-3-Clause), `licences/SUNDIALS-NOTICE.txt` |
| `c/radau5_wrapper.c`, `c/solver_common.{c,h}` | Single-segment drivers for RADAU5, DOP853, DOPRI5 and LSODA, the registered model function and the output buffer / exact output grid | Written for mxlweb-core | `LICENSE` |
| `c/events.{c,h}` | Events of a model: zero crossings located on any driver's dense output (through `solver_common.h`'s step hook), then assignments with delays, priorities, persistence and chaining, and a restart; behind the op tree's `INTEGRATE` / `STEADY`, and `ot_integrate_events` for a single integration | Written for MxlPy | `LICENSE` |
| `c/interrupt.h` | `mxs_interrupt`: a flag another thread sets to stop the running solve of any driver within about one step (code -97) | Written for MxlPy | `LICENSE` |
| `c/cvodes_wrapper.{c,h}` | `run_cvode` (CVODES BDF / Adams, the contract of the `run_*` drivers) and `run_cvode_sens`: states and forward sensitivities by CVODES' own corrector (staggered or simultaneous), the augmented RHS as the all-directions sensitivity RHS, error control on the sensitivities with the states' tolerances | Written for MxlPy | `LICENSE` |
| `c/fit_experiments.{c,h}` | Experiment layout of the fit drivers: time courses with piecewise-constant parameter protocols and steady states, residuals; solvers RADAU5, DOP853, DOPRI5, LSODA and CVODES BDF / Adams (whose augmented walks integrate the sensitivities with `run_cvode_sens`) | Written for mxlweb-core | `LICENSE` |
| `c/fit_wrapper.c`, `c/jacobian_wrapper.c`, `c/adjoint_wrapper.c` | Fit drivers: Levenberg-Marquardt with finite differences (`lmdif`) or forward sensitivities (`lmder_bc`: an augmented system of states and sensitivities, or CVODES' sensitivities; hard-box priors are its bounds), and Adam over the continuous adjoint; `adjoint_vjp`, one adjoint gradient (vector-Jacobian product) for MxlPy's fits | Written for mxlweb-core and MxlPy | `LICENSE` |
| `c/discrete_adjoint.{c,h}`, `c/nordsieck_tape.h` | Discrete (discretise-then-optimise) adjoint gradients: a forward solve with RADAU5, LSODA or CVODE (BDF / Adams) that records every step (RADAU5's stages, the Nordsieck solvers' operations on their history array), then any number of backward passes over it, exact for the computed solution with frozen step sizes; `da_replay` re-solves the recorded steps for gradient checks | Written for MxlPy | `LICENSE` |
| `c/finite_jacobian.h` | `finite_jacobian`: a compiled Jacobian whose non-finite columns (e.g. a symbolic derivative at an `exp` overflow) are replaced by central differences of the model (one-sided ones where those leave the domain, e.g. `sqrt` at 0); the discrete adjoint and mxlpy-native's solvers call Jacobians through it | Written for MxlPy | `LICENSE` |
| `c/minpack/` | `lmdif`, `lmder`, `lmder_bc` (bounds on the variables) and their helpers | [cminpack](https://github.com/devernay/cminpack) at commit `8e47b67daa` (merge of devernay/cminpack#211, 2026-12-03; unreleased, after v1.3.16), `src/` and `include/cminpack.h` unchanged | `c/minpack/COPYRIGHT.txt` |
| `c/blaslapack_declarations.h`, `c/mxs_lapack.c` | The four LAPACK routines `lsoda.c` calls (`dgetrf`/`dgetrs`/`dgbtrf`/`dgbtrs`), unblocked | Written here; replaces SciPy's header of the same name so `lsoda.c` builds without BLAS | `LICENSE` |

`fortran/` keeps the Hairer originals and their example drivers (`dr_*.f`).

## Local changes to vendored code

These files aren't plain upstream code any more. Don't regenerate or replace them without carrying the changes over.

- `radau5.c`:
  - Non-finite steps are rejected.
  - `radau5_jac_growth` limits how far the step size can grow while a Jacobian is reused.
- `dopri5.c`, `dop853.c`: a step whose error estimate or new state isn't finite is rejected like any other large error. Before, a NaN estimate also made the next step size NaN, and the code spun until NMAX instead of stopping with IDID -3.
- `decsol.c`: `DEC` and its variants return at once for n = 0, instead of writing `IP(0)` out of bounds.
- `lsoda.c`:
  - `vmnorm` returns NaN if any component is NaN. It used `fmax`, which drops a NaN operand, so a non-finite state passed the convergence and error tests as if it were exact, and LSODA returned success with NaN or Inf.
  - The local error test is written so that a NaN estimate fails it.
  - `lsoda_intdy` exposes LSODA's interpolant, for `run_lsoda`'s output grid.


## SUNDIALS

`c/sundials/` holds the part of [SUNDIALS](https://github.com/LLNL/sundials) that CVODES needs,
copied by `scripts/import-sundials.sh <sundials-source-dir>` from the v7.9.0 release. It keeps
upstream's `include/` and `src/` layout, so the files build unchanged. Upstream's copyright and
SPDX headers stay in every file. Don't edit them here; to upgrade, re-run the script on a newer
release.

The only files that aren't upstream's are `include/sundials/sundials_config.h` and
`sundials_export.h`, which SUNDIALS' CMake would generate. They were generated once with CMake
(CVODE only, 32-bit indices, logging level 0, error checks and profiling off; since the CVODES
swap the module macro reads `SUNDIALS_CVODES`), then trimmed so
the same files build with gcc, clang, MSVC and emcc. Their headers say what changed. The
profiler (`sundials_profiler.c`) is left out: it's off, every call to it is behind
`SUNDIALS_ENABLE_PROFILING`, and its timers don't build in wasm.

Build every `.c` file below `c/sundials/src`, with `-Ic/sundials/include -Ic/sundials/src/sundials`.

SUNDIALS is © Lawrence Livermore National Security, Southern Methodist University, University
of Maryland Baltimore County and the SUNDIALS contributors, under the BSD 3-Clause licence. Work
that uses CVODE through these solvers should cite SUNDIALS as its authors ask
([CITATIONS.md](https://github.com/LLNL/sundials/blob/v7.9.0/CITATIONS.md)):

- S. B. Roberts, M. Aggul, D. R. Reynolds, C. J. Balos, D. J. Gardner and C. S. Woodward, "New
  Time Integrators and Capabilities in SUNDIALS Versions 6.2.0-7.4.0", *ACM Transactions on
  Mathematical Software* 52(1), 8:1–8:14, 2026. doi:10.1145/3797888
- D. J. Gardner, D. R. Reynolds, C. S. Woodward and C. J. Balos, "Enabling new flexibility in the
  SUNDIALS suite of nonlinear and differential/algebraic equation solvers", *ACM Transactions on
  Mathematical Software* 48(3), 1–24, 2022. doi:10.1145/3539801
- A. C. Hindmarsh, P. N. Brown, K. E. Grant, S. L. Lee, R. Serban, D. E. Shumaker and
  C. S. Woodward, "SUNDIALS: Suite of Nonlinear and Differential/Algebraic Equation Solvers",
  *ACM Transactions on Mathematical Software* 31(3), 363–396, 2005. doi:10.1145/1089014.1089020
- A. C. Hindmarsh, R. Serban, C. J. Balos, D. J. Gardner, D. R. Reynolds and C. S. Woodward,
  "User Documentation for CVODES", v7.9.0, 2026.

## Tests

```bash
make test   # every test below, errors as relative errors
make lint   # -Wall -Wextra -Werror on the code written here
make asan   # every test again under AddressSanitizer + UndefinedBehaviorSanitizer
```

Most tests are ported from the test suites of the codes' own authors and of other ODE packages. `tests/test_*.c` name the test each check comes from. The sources:
- Hairer's example drivers
- SUNDIALS' unit tests and example outputs
- SciPy's `scipy.integrate` tests
- cminpack's examples
- the Bari/CWI IVP test set
- the SciML packages (OrdinaryDiffEq, DiffEqProblemLibrary, ODEInterfaceDiffEq, Sundials.jl, SciMLSensitivity, NonlinearSolve, LinearSolve)
- the equinox family (diffrax, optimistix, lineax)

What each file checks:
- **`tests/test_problems.c`**:
  - **Hairer's drivers** (`fortran/dr_dopri5.f`, `dr_dop853.f`, built with gfortran): the f2c translations reproduce their solutions and step statistics. They match exactly on x86-64 Linux, and within SUNDIALS' testRunner limits elsewhere.
  - **Bari test set:** HIRES, ROBER to 1e11, OREGO, E5 and VDPOL reach a set number of correct digits against the published references.
  - **SUNDIALS' KPR test:** CVODE matches its golden statistics, compared like SUNDIALS' own test runner (4 significant digits, ±10% on step counts; exact on x86-64 Linux).
  - **Jacobians:**
    - A transposed Jacobian is caught.
    - A user Jacobian is called and reused.
    - Banded LSODA in every Jacobian mode agrees with the full one.
  - **Stepping:**
    - LSODA switches from Adams to BDF on a stiff problem.
    - RADAU5 handles Van der Pol up to mu = 1e10.
    - The error is proportional to the tolerance.
    - Each method reaches its convergence order.
    - Polynomials are integrated exactly.
    - Pure relative tolerances (atol = 0) work.
- **`tests/test_wrappers.c`**: the contracts of the `run_*` drivers and the output grid, for every solver:
  - **Endpoints and grid:**
    - t0 == t1.
    - Grid times come back exactly.
    - Asking for a grid doesn't change the steps.
    - Repeated grid times work.
  - **Direction:**
    - Backward integration works.
    - Mirrored problems take mirrored steps.
  - **Failures:** a NaN right-hand side, a blow-up or an overflow fails fast.
  - **Input:** bad input (non-finite span or state, a non-monotone grid or one outside the span) is refused.
  - **Options and state:**
    - nmax and h_init are honoured.
    - The right-hand side is never evaluated outside [t0, t1].
    - Repeated solves are bitwise identical.
    - n = 0 works.
- **`tests/test_cvodes.c`**: `run_cvode_sens` (BDF and Adams, staggered and simultaneous) against the closed-form sensitivities of a decay (to a rate and to the initial value) and against Robertson's augmented system at rtol 1e-12; recording, bad input and a failing sensitivity RHS.
- **`tests/test_linalg.c`**: `DEC`/`SOL` and the LAPACK subset, on well-conditioned, pivoting, singular, empty and banded systems.
- **`tests/test_minpack.c`**:
  - cminpack's Moré–Garbow–Hillstrom suite against its reference output (`tests/cminpack/`).
  - The tlmdif/tlmder fits.
  - Regression tests for cminpack issues #76 and #89.

- **`tests/test_fit.c`**:
  - **Known optima:**
    - Exponential decay, fitted with both Levenberg-Marquardt drivers (RADAU5 and LSODA, linear and log parameters) to 1e-8 relative precision.
    - The parameter ratio of a reversible reaction at steady state.
  - **`adjoint_vjp`:**
    - Against analytic gradients: exponential decay with a state and a derived target on RADAU5, LSODA and DOPRI5, and a reversible reaction's steady state with its conserved total, to 1e-6 relative precision.
    - Against CVODES's Lotka-Volterra adjoint example.
    - Against SciMLSensitivity's steady-state problem, where d u* / d u0 = 0.
    - Against a falling mass, whose data point at t0 and unused parameter have exact gradients.
  - **Adam:** it fits the decay rate, and it refuses a NaN gradient.
  - **Input checks:**
    - The fit drivers validate their input.
    - A chunk smaller than one iteration doesn't return "improper input".
    - A NaN model value is penalised rather than passed to MINPACK.

- **`tests/test_solvers.c`** checks Robertson against Hairer & Wanner's reference values (RADAU5, LSODA with full and banded Jacobians, and CVODE BDF), and that LSODA stops on Robertson when given a minimum step too large for its initial transient. It checks that Lotka-Volterra's first integral stays constant (LSODA, DOPRI5, DOP853, RADAU5, CVODE Adams and BDF), and that Van der Pol agrees with a tight DOP853 solution.

## Using these files in another repo

Copy the files with `scripts/vendor.sh` instead of by hand:

```bash
scripts/vendor.sh <dest-dir> c/radau5.c c/decsol.c ... c/sundials licences/HAIRER-LICENCE.txt
```

Files land at their path below `c/` or `licences/` (so `c/sundials/...` becomes `<dest-dir>/sundials/...`), and a directory stands for all its files. The script needs a clean, pushed commit. It writes `<dest-dir>/VENDORED` with that commit's SHA and a sha256 for every file, and each consuming repo has a test that checks these hashes. `VENDORED` is rewritten on every run, so always pass the full list. To fix a solver, change it here, push, then re-vendor into the consumers.

Current consumers:
- [mxlpy-native](https://github.com/Computational-Biology-Aachen/mxlpy-native): `c/vendor/`, built into its wheels and into MxlPy's `solvers.wasm`.
- mxlweb-core: `src-c/`, built into `static/wasm/radau5.wasm` (and SUNDIALS into the separate, lazily loaded `static/wasm/cvode.wasm`). Only its CVODE wrapper (`cvode_wrapper.c`) stays in mxlweb-core. Its last re-vendor (473a244) predates CVODES: from the next one on, `fit_experiments.c` calls `cvodes_wrapper.c`, so the fit build needs SUNDIALS too.

The fit drivers keep their state in globals, so only one fit can run at a time per process (or WASM instance). Functions are registered as `intptr_t`: a WASM table index from JavaScript, a function pointer from native code.
