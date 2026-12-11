# Sensitivities and derivatives

Decided: D4, D14, D15, D16.

| Strategy | Use | Mechanics |
|---|---|---|
| Forward (simultaneous / staggered) | few parameters, full sensitivity matrix (OED, FIM) | `Ṡ = J S + J_p`; implicit families reuse the state Newton matrix (CVODES-style); error control on S optional |
| Discrete adjoint (**default** for gradients) | scalar objectives, many parameters | per-family step VJP; Newton solves differentiated implicitly (never unrolled); exact gradient of the computed solution with frozen step sizes |
| Checkpointing | memory bound for adjoints (D14) | online binomial (revolve-style) under a caller-given budget when the step count is unknown; checkpoints = state + method state |
| Continuous adjoint | interpolating / quadrature (CVODES-style), backsolve | approximate gradient; needs dense forward trajectory or checkpoints |
| Implicit differentiation | steady states, roots | solve with `∂R/∂z` at the converged root |
| Event sensitivities | hybrid systems | event-time derivatives and state-jump conditions (AMICI-style); see hybrid-events.md |
| FD over the whole solve | checks, fallback | central differences with a step heuristic |

Inputs come from the capability table (model-interface.md): `jvp`, `vjp`, `paramjac`, `vjp_p` or their
fallbacks.

Prior art in this repo: `c/discrete_adjoint.c` (full tape for RADAU5/LSODA/CVODE, `da_replay` for
gradient checks), `c/adjoint_wrapper.c` (continuous adjoint), `c/jacobian_wrapper.c` (forward
sensitivities via augmented system). These are the behavioural baseline for the new layer.

## Open
- Quadrature variables (integral objectives) with their own error control: in this layer or the model?
- Second-order sensitivities (Hessian-vector products) for OED: in scope?
