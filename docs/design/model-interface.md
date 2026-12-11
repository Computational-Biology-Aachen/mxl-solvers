# Model interface: problem + capability table

Decided: D4, D5, D7, D8, D14, D16. Open: O4, O5, O6, O13.

## Capability table

A problem is a set of **optional** capabilities. A solver configuration declares which ones it
needs, and the missing ones are filled in by generic fallbacks, or the configuration is refused at
init with a diagnostic. The suite consumes the table; it never differentiates symbolically (D4).

| Capability | Signature (in-place, D14) | Fallback if absent |
|---|---|---|
| `rhs` | `f(du, u, p, t)` | required (ODE forms) |
| `residual` | `F(res, du, u, p, t)` | required for implicit DAEs |
| `jac` | `J(Jout, u, p, t)` in the declared representation | FD; coloured FD if `sparsity` + `colors` |
| `jvp` | `Jv(out, v, u, p, t)` | FD directional derivative, or `jac` × v |
| `vjp` | `vJ(out, w, u, p, t)` | materialised `jac`ᵀ w |
| `paramjac` | `Jp(out, u, p, t)` | FD in p |
| `vjp_p` | `wJp(out, w, u, p, t)` | materialised `paramjac`ᵀ w |
| `sparsity` (`jac_prototype`) | pattern + representation (dense / banded(ml, mu) / CSC / operator) | dense |
| `colors` (`colorvec`) | column colouring of the pattern | computed at init from `sparsity` (owner: O13) |
| `mass_matrix` | constant, or `M(Mout, u, p, t)`; may be singular (index-1 DAE) | identity |
| split terms | e.g. `f_explicit` + `f_implicit`, slow/fast (O6) | n/a |
| `roots` | `g(gout, u, p, t, mode)` + direction/terminal flags (hybrid-events.md) | none |
| discrete `mode` | opaque, copyable value; RHS/jac/roots smooth within a mode (D16) | single mode |
| noise / history | SDE diffusion, DDE lags (O5) | n/a |

Each function may return a status (domain error, non-finite value) that the integrator turns into a
step rejection or a diagnosed failure (diagnostics.md).

## Linkage (D5)

- **Static:** the table is a compile-time type (C: macro-instantiated `static inline` functions; Rust:
  `S: System` trait with associated capability types; Mojo: parameters). Absent capabilities are
  resolved at compile time.
- **Dynamic:** a versioned C struct of nullable function pointers + `void *user`. Capability
  presence is checked once at init, and the solver instantiation for that capability set is selected.

## Scalar and layout (D7, D14)

The state is a contiguous array of the scalar type. Complex models are split into real parts by the
producer. Batches are SoA (gpu-batching.md). Fixed-N out-of-place register states exist only in static mode.

## Open
- O4 index reduction ownership; O5 SDE/DDE capabilities; O6 split terms; O13 colouring ownership.
- Time-dependent or state-dependent mass matrices: which families support them (RADAU5: constant only).
