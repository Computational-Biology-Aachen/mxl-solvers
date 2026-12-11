# Reference scan checklist

For the next sessions. Test-suite pointers already crawled on 2026-11-27 are in the memory note
"ODE test-source inventory"; extend that, don't re-crawl. Sources are in `docs/references/<name>/` (`scripts/fetch-references.sh`,
commits in `docs/references.lock`). For each entry, record findings here as short bullets with
`path:line` pointers. Each finding either becomes a constraint (requirements register in DESIGN.md),
resolves an open decision (O-number), or becomes a numerics-test-db problem.

## Solver references

| Ref | Look for | Feeds |
|---|---|---|
| OrdinaryDiffEq.jl | per-family caches; v7 controller objects + `post_newton` hooks; `do_newJW`; Rosenbrock/FIRK/BDF/ESDIRK kernels; FSAL handling; stiffness detection / auto-switch | D13, O1, O2, O3 |
| SciMLBase.jl | `ODEFunction` fields, `SplitFunction`, `DAEFunction`, problem types, retcodes | model-interface, O6, D17 |
| SciMLOperators.jl | W-operator, matrix-free composition | implicit-backend |
| NonlinearSolve.jl | Newton variants, termination conditions, line search | O1 |
| LinearSolve.jl | factorisation caching, `reuse_symbolic`, Krylov + preconditioner plumbing | implicit-backend |
| SciMLSensitivity.jl | sensealg catalogue, checkpointing, VJP choices, event adjoints | sensitivities |
| DiffEqCallbacks.jl | callback catalogue (saving, manifold projection, positive domain) | hybrid-events |
| OrdinaryDiffEq.jl `lib/StochasticDiffEq*`, `lib/DelayDiffEq` | noise process interface, adaptive SDE, method of steps, discontinuity propagation | O5 |
| DiffEqGPU.jl | kernel-per-trajectory solvers, ensemble API, static arrays | gpu-batching, D10 |
| OrdinaryDiffEq.jl `lib/DiffEqDevTools`, SciMLBenchmarks.jl | convergence + WPD protocol; benchmark problem list | testing |
| Sundials.jl, ODEInterfaceDiffEq.jl | option mapping, tolerance semantics compared with native solvers | O3 |
| SparseMatrixColorings.jl | colouring algorithms and their cost | O13 |
| diffrax | `AbstractSolver.step`, `AbstractStepSizeController` (PID, ClipStepSizeController), `made_jump`, events, `RecursiveCheckpointAdjoint`, MultiTerm, Brownian tree | D13, D15, O5, O6 |
| optimistix, lineax | root-finder interface; operator structure tags | O1, implicit-backend |
| equinox | checkpointed while loops | D15 |
| sundials | CVODE(S) `lsetup` heuristics, step/order selection, IDA consistent init, ARKODE (ERK/DIRK/ARK/MRI), N_Vector/SUNMatrix/SUNLinSol/SUNNonlinSol interfaces, error codes | O1–O4, O6, D17 |
| ODEInterface.jl, hwode | RADAU5/RADAU/RODAS/SEULEX/ODEX/RETARD/SDIRK4 algorithms; driver reference outputs (goldens) | faithful mode |

## Downstream users (constraints, D9)

| Ref | Look for |
|---|---|
| AMICI | which CVODES/IDAS features it needs; event + steady-state sensitivities; SBML event semantics |
| roadrunner | integrator option surface, steady state, JIT model interface |
| COPASI | how LSODA/RADAU5 are wrapped; hybrid stochastic-deterministic coupling |
| dynamic-fba | LP-in-DAE formulation, basis-change events, GLPK coupling |
| casadi | integrator plugin interface, forward/adjoint sensitivity requests, sparsity propagation |
| acados | tiny-problem integrators with sensitivities, zero allocation, memory layout |
| petsc | TS adapt/controller interfaces, TSAdjoint, IMEX/Rosenbrock-W, GPU vectors |
| torchode, torchdiffeq | per-sample step size batching; adjoint API |
| ModelingToolkit.jl | what a model compiler hands the solver: jac/sparsity codegen, index reduction, observed variables |
| cantera | preconditioned CVODES on sparse chemistry, sensitivity requests |
| Chaste | many small cell ODEs per node, generated ODE code, CVODE reinit costs |
| Assimulo | unified front end over multiple solver packages, event API, FMI-driven DAEs |

## Not downloadable by script
- Hairer's site (unige.ch/~hairer) needs a browser (JavaScript bot challenge). RADAR5 and GNI have
  to be downloaded by hand into `docs/references/hairer-manual/` if needed.
- Already local: `~/git/webassembly-dsl/numerics-test-db/sources/` (scipy, otp, detestset, desolve,
  diffeq-problem-library, sundials, …).
