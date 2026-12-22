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

## In the current solvers (`c/events.{h,c}`, issue #14)

The op tree's `INTEGRATE` / `STEADY` and single integrations (`ot_integrate_events`) of a model with
an `OtEvents`. The rules are in `events.h`; the choices behind them:

- **The host compiles pure value functions** (roots, triggers, conditions, delays, priorities,
  assignments); C owns the queue, the cascade, persistence, delays and `once`. This settles which
  SBML event features belong where: all of them run here, the compiler only lowers expressions.
- **Roots locate, triggers decide.** A trigger of `min` / `max` / `and` / `or` has one root per
  relation; whether an event fires is the sign change of the whole trigger in its direction.
- **One location for all solvers**, on their dense output through a per-step hook
  (`solver_common.h`), instead of CVODES' own root finding for one of them. Roots affine in time are
  solved exactly and are stop times, solved again after every execution.
- **A time window instead of a tolerance on the trigger's value** decides what is simultaneous and
  what is the same crossing again: `max(100 eps, min(rtol, 1e-6)) (|t| + |h|)`. A value tolerance can
  fire an event that never crosses. Beyond the last step the state is extended along the solution's
  slope at the end of that step, never along the RHS at a restart, which can be a fast transient's.
- **Sides aren't stored between integrations:** they follow from the state at each start (a trigger
  of exactly 0 takes the side it moves to). What has to be remembered is until when a crossing is
  still the last firing's (`OtEventState.ignore`), and that an event fired a hair before its trigger
  got to the other side (`ahead`): a tie or a step's end can be earlier than the crossing itself.
- **Parameters an event assigns** are kept over the caller's values, in the event state, so a run
  leaves the caller's parameters as they were.
- **Limitations:** two sign changes within one step are missed, and so is a bounce whose period
  shrinks below the window. A window of a steady state without events is accepted even if
  one would come later.
- **Forward sensitivities** use the solvers' augmented system between events and the jump conditions
  at them (`events.h` has the formulas). S is moved along the flow to the event's own time before an
  execution and back after it, so events of one instant with different derivatives of their times
  just run one after the other. Events that depend on each other then have no derivative
  (`OT_EVENT_TIED`), nor has a trigger that only touches zero (`OT_EVENT_GRAZING`).
- **Steady states with sensitivities** integrate S up to the converged state, since events on the way
  change conserved totals and parameters. No event fires from there on, so the implicit function
  theorem holds with that S as the incoming one. An event
  can also leave a continuum of steady states (it switched the reaction off): there the integrated S
  itself is the answer.
- **Fits of models with events** run the sensitivities with every evaluation (`fit_tree.c`), so a
  trial point without a derivative is a rejected step instead of an accepted point with a zero
  Jacobian, which would look converged.

## Open
- Discontinuity tracking for DDEs (shares location machinery, O5).
