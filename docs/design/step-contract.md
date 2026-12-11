# Step contract: integration loop, stepper, controller, adaptation, caches

Decided: fixed decisions 1, 4, 6; D13, D14. Open: O1, O2, O3.

## Objects and lifetimes

| Object | Owns | Lifetime / reset rule |
|---|---|---|
| Integrator state | t, y, h, step index, counters | per solve |
| Method state | FSAL value, multistep history/Nordsieck array, current order, stage predictors | advances only on accept; invalidated by jumps |
| Linearisation cache | J, W/LU factors, sparsity/colouring workspace | may survive rejected steps; refreshed by its own policy (O2); invalidated by p/mode changes |
| Controller state | previous error norms, previous h (PI/PID/Gustafsson memory) | updated on accept/reject by the controller |
| Adaptation state | order-selection memory (method-owned) | method-defined |
| Output state | saveat cursor, dense-output buffer, event bracket | per solve |

## Loop

```
init(problem, method, controller, options, arena) -> Integrator   // all memory sized here (D14)
loop:
  h  = clamp(h_proposed, h_min, h_max, distance to next tstop)
  c  = stepper.attempt(state, h)        // {y1, err, dense, method_state', status, hints}
  e  = norm(err, y, y1, rtol, atol)     // norm semantics: O3
  d  = controller.decide(e, c.hints, ctrl_state)   // accept/reject + h_next
  d  = adaptation.select(d, c.hints)    // optional, method-owned (e.g. BDF order)
  d  = lin_cache.snap(d)                // may keep h to reuse LU (RADAU5 [1, 1.2] rule)
  accept -> commit y1, method_state'; output/events (hybrid-events.md)
  reject -> keep y, method state; lin_cache keeps whatever is still valid
```

- The stepper **never** decides acceptance (diffrax contract). Newton failure is a `status` that
  makes the controller reject with its own shrink rule.
- `hints` is a typed, method-specific struct (Newton iterations and contraction rate, order
  candidates and their error estimates, stiffness indicators). A controller declares the hints it
  needs, and a mismatch is a compile-time error. Faithful controllers (RADAU5 Gustafsson, CVODE
  step/order, DOPRI5 PI with its stabilisation) are ordinary controller implementations.
- Static composition: stepper × controller × adaptation × linear solver is one monomorphised type
  (fixed decision 1). Dynamic linkage only selects among pre-instantiated combinations.

## Open
- O1 who owns Newton convergence/divergence tests (stepper or nonlinear solver).
- O2 how the Jacobian/W update policy is expressed.
- O3 error-norm and tolerance semantics, including per-solver faithful norms.
