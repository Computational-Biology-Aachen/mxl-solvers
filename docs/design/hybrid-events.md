# Hybrid systems: events, discrete modes, jumps

Decided: D8, D16.

- **Discrete mode:** an opaque, copyable value carried by the problem (LP basis for dFBA, SBML trigger
  states, regime flags). RHS, Jacobian and root functions are smooth within a mode.
- **Root functions** `g(t, y, p, mode)` with per-root direction (up/down/both) and terminal flags.
- **Location:** sign changes are detected per accepted step and located on the step's dense output
  with a guaranteed bracket (Illinois / Brent). Several roots in one step are ordered by time, ties
  by a deterministic priority (SBML priorities map here).
- **Handlers** may change `y`, `p` and `mode`, or terminate. Every jump issues a **typed
  invalidation**: FSAL value, multistep history (restart at order 1), Jacobian/LU, controller memory.
  Each cache resets by its own rule (step-contract.md).
- **saveat vs tstop:** saveat interpolates; tstop forces the integrator to hit the time exactly
  (also used for known discontinuities, piecewise-constant protocols as in `c/fit_experiments.c`).
- **Sensitivities across events:** event-time derivative and jump conditions (sensitivities.md).
- **LP-in-RHS (dFBA):** the LP is solved at mode entry. Its basis is the mode. Primal feasibility and
  reduced costs of the fixed basis are the root functions; the handler re-solves the LP and sets the
  new mode. A DAE formulation (the dynamic-fba approach, IDA + GLPK) must also be expressible.

## Open
- SBML event features: delays, persistence, `useValuesFromTriggerTime`; which belong in the suite
  vs the model compiler.
- Discontinuity tracking for DDEs (shares location machinery, O5).
