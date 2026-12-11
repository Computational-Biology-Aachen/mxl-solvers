# Op-tree executor

`c/op_tree.{h,c}` runs one *scenario tree* per call: MxlPy's executable analyses (ADR 0012,
issue #296) and mxlweb-core's `./analysis`, both lowered by the host to flat arrays. It is the
single implementation behind native analysis runs and behind every C fit (`exp_walk` lowers
`fit_experiments.h` experiments onto it; `jacobian_init_tree` fits op trees directly).

## Wire format

- **Nodes** in preorder with a parent index (`-1` for roots), the index of a model in the call's
  model table (per-node structure: an Edit is a new structure, mapped by the host), flags
  (`OT_NODE_RECORD`, `OT_NODE_CHECKPOINT`) and a slice `op_start .. op_start + op_count` of ops.
- **Ops**: a code, an offset into `iargs` and one into `dargs`. Two reserved slots per op, the
  `TAPE` flag and a tau offset, must be 0 / -1 in Phase 1 (adjoint and delays come later).
- A child starts from its parent's final state, so a shared `from` prefix runs once; a failed
  node marks its descendants `OT_SKIPPED`.

| op | iargs | dargs |
|----|-------|-------|
| `SET` | pre fn, post fn, fixed params/vars, constant params/vars, fn outputs | constants |
| `RESTART` | — | — |
| `INTEGRATE` | n | t_end, grid (local times) |
| `STEADY` | criterion, rel_norm, sens, n_rows, at_end | tol, t_max |
| `PUSH` / `POP` | — | — |
| `EMIT` | — | shift (NaN: the clock) |
| `EMIT_STATE` / `DISCARD` | — | — |

## Semantics

- **Clock.** Each `INTEGRATE` / `STEADY` is a fresh IVP from the carried state. `RESTART` resets
  the local clock to 0; `EMIT` moves pending rows to the output, shifted by the offset, and adds
  the shift to it. Rows follow the left-limit rule: a protocol step's last point is recorded
  before the next `SET`. A zero-length step records the carried state.
- **SET.** The pre fn reads the incoming state; constants and fixed values are written into the
  parameters, then the post fn runs (assigned parameters and initialised variables), and the
  variables are set last. The host compiles each fn into value + gradient w.r.t. (x, p): llvmlite
  in MxlPy, `modelIr.ts` in mxlweb-core.
- **Sensitivities** (Phase 1: values and forward sensitivities). The state carries
  `S = dx/dθ` and `P = dp/dθ`. With `P` the selection of θ and an `aug_direct` RHS the solver
  integrates the direct layout; otherwise the general one: `m_c` parameter directions plus
  free state-seeded directions, `S = D_p · chain + D_s`. A nonzero `P` row of a parameter the
  model has no direction for is `OT_CHAIN`.
- **Steady state.** Windows (fresh solves of 100 time units, at most `t_max`, converged when
  `‖Δy‖₂ < tol`, optionally relative) or the RHS criterion. Sensitivities by the implicit
  function theorem with the host's link matrix L for conserved moieties
  (`lstsq([J; L], [-∂f/∂p · P; L · S_pre])`, Householder QR with pivoting, rank deficiency is
  `OT_SINGULAR`), or by integrating them along (`OT_SS_SENS_INTEGRATE`, what fits use).

## Fits

A failed evaluation (a failed node, a non-finite model value) is a rejected step: its residuals
are replaced by a value above every feasible one, so LM shrinks the trust region; 8 in a row (MINPACK's xtol test can stop it earlier with info 2, see
`fit_experiments.h`)
stop the fit with `EXP_EVAL_FAILED` (-4). A start that fails returns -9 and names the
experiment. This replaces `EXP_PENALTY` (kept only for the adjoint path).

Host experiments (`jacobian_tree_host`, then `jacobian_init_tree`): a fit condition the executor
can't run (in MxlPy: an edit inside a `from` chain, a moving step boundary) stays in the C
session as a function the host implements. It returns the condition's residual rows and, when
asked, their Jacobian w.r.t. natural θ (the log chain is applied in C); its rows follow the data
rows. A nonzero return or a non-finite value is a failed experiment like a failed node (a
rejected step; at the start -9, named `n_nodes + h`). Priors, bounds, the cancel hook and the
rejection cap stay in C, so mixing engines doesn't change the loop. Natively the function is a
pointer (a ctypes callback in MxlPy), in wasm a table index.

## Design entry (for docs/DESIGN.md)

D-op-tree. One executor for scenario trees in C, shared by MxlPy (mxlpy-native) and
mxlweb-core (wasm). Hosts lower trees to flat arrays (nodes in preorder, an op range each), split
them at structure-changing edits, resolve times to numbers and compile value functions (and
their gradients) for every set; C runs one structure per call, values or forward sensitivities
(augmented systems, the implicit function theorem with the host's conserved totals at steady
states), and reports rows, statuses and checkpoints. Fits run op-tree experiments over model
handles (one per structure) in the LM loop, with host experiments for what C can't run. Two
per-op slots (an adjoint tape flag, dτ/dθ offsets) are reserved for Phases 2 and 3 so they need
no new ABI. Rejected: per-op host callbacks (a crossing per op), host-side coalescing of ops
(diverges from the Python reference), a penalty plateau for failed evaluations (every
reference tool rejects instead), and a model builder or code generation inside C (a third copy of
the model semantics after Python and TS, and wasm has no compiler): every structure of a tree is
known ahead of time, so hosts compile all structures and the maps between them before the call,
and models made from results are built between calls (decided 2026-12-11).

## Testing

`tests/conformance/*.json` are closed-form vectors generated by MxlPy's
`scripts/op_tree_vectors.py`; `tests/test_op_tree.c` runs them with every solver and through the
flat `ot_run_tree` entry point. mxlpy-native, MxlPy and mxlweb-core run the same vectors.
