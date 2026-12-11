# Diagnostics

Decided: D17.

1. **Status = stable code + context record.** The code enum is defined once in `spec/` and generated
   into C, Rust and Mojo. It extends the codes added in the 2026-11 solver hardening. The context
   record holds t, h, step index, failing component (index; name via bindings), last error norms
   and the component that dominates them, Newton iteration history, and which tolerance or limit was hit.
2. **Counters**, identical in meaning across languages and versioned: `n_steps`, `n_accepted`,
   `n_rejected`, `n_rhs`, `n_jac`, `n_jvp`, `n_lu`, `n_solves`, `n_newton`, `n_newton_fail`,
   `n_lin_iters`, `n_events`, … (final list in spec/). The faithful-mode comparison uses them directly.
3. **Trace hook:** an optional per-step event stream (accept/reject, h, err, order, Jacobian/LU
   refresh, event located). It is compile-time removable and costs nothing when off.
4. **Messages and hints** are built from the record in the bindings (Python, JS), e.g. "stiffness
   detected, switch to an implicit method", "component 17 drives the error", "Newton diverged at
   t = …; the Jacobian may be wrong (check with FD)".

## Open
- Per-step validation checks available in debug builds (Jacobian vs FD spot check, mass-matrix singularity).
