# Op-tree executor

`c/op_tree.{h,c}` runs one *scenario tree* per call: MxlPy's executable analyses (ADR 0012,
issue #296) and mxlweb-core's `./analysis`, both lowered by the host to flat arrays. It is the
single implementation behind native analysis runs and behind every C fit (`exp_walk` lowers
`fit_experiments.h` experiments onto it; `jacobian_init_tree` fits op trees directly).

## Wire format

- **Nodes** in preorder with a parent index (`-1` for roots), `model[k]`: the index of the model
  the node *starts* in in the call's model table (a child's is its parent's end model), flags
  (`OT_NODE_RECORD`, `OT_NODE_CHECKPOINT`) and a slice `op_start .. op_start + op_count` of ops.
  An Edit is a `SWITCH` op to another model of the table; `ot_models_of` gives the model in
  effect at every op and each node's end model, by which hosts size rows (the op that recorded
  them) and checkpoints (the node's end).
- **Ops**: a code, an offset into `iargs` and one into `dargs`. Two reserved slots per op, the
  `TAPE` flag and a tau offset, must be 0 / -1 in Phase 1 (adjoint and delays come later; the
  `op_tree.h` note on them stays: `SWITCH` doesn't use the tau slot).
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
| `SWITCH` | target model, src_x[n_y'], src_p[n_pars'] | defaults (n_add), default rows (n_add × n_wrt) |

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
- **SWITCH** (an Edit). The state moves to the target model (sizes n_y', n_pars') by a gather:
  `src_x[i]` / `src_p[q]` is the index of the target's variable i / parameter q in the incoming
  x / p, `-1` for a name the target adds. The added names take the defaults (x slots, then p
  slots, n_add in all), and with n_wrt > 0 their `S` / `P` rows the default rows (n_wrt per added
  slot, slot-major `rows[slot * n_wrt + r]`): 0 for a constant default, a unit row for a fitted
  name back at its fitted value. Kept names copy their value and their `S` / `P` rows; dropped
  ones are forgotten; the clock and offset carry on. `ot_check` tracks the model through each
  node's ops and refuses (`OT_BAD_TREE`) a `SWITCH` with rows pending (an `INTEGRATE` /
  `STEADY` since the last `RESTART`, `EMIT` or `DISCARD`, or the node's start: the row buffer
  holds the old sizes) or an open `PUSH` (the stack holds the old `p`), a target or source index
  out of range, or a non-finite default. A carried parameter with `dp/dθ ≠ 0` that isn't a
  direction of the target fails the next `INTEGRATE` / `STEADY` with `OT_CHAIN`, as any other.
  SET fns and indices after a switch are the target model's.
- **Steady state.** Windows (fresh solves of 100 time units, at most `t_max`, converged when
  `‖Δy‖₂ < tol`, optionally relative) or the RHS criterion. Sensitivities by the implicit
  function theorem with the host's link matrix L for conserved moieties
  (`lstsq([J; L], [-∂f/∂p · P; L · S_pre])`, Householder QR with pivoting, rank deficiency is
  `OT_SINGULAR`), or by integrating them along (`OT_SS_SENS_INTEGRATE`, what fits use).

Phase 2 (adjoints): the VJP of a `SWITCH` is the transpose of its gather, a scatter-add of the
target's cotangents of x / p into the incoming slots (added names have no incoming slot; their
default rows feed dθ directly). The tape must record each `SWITCH`'s pre-switch n_y / n_pars to
size the incoming cotangents.

## Fits

A failed evaluation (a failed node, a non-finite model value) is a rejected step: its residuals
are replaced by a value above every feasible one, so LM shrinks the trust region; 8 in a row (MINPACK's xtol test can stop it earlier with info 2, see
`fit_experiments.h`)
stop the fit with `EXP_EVAL_FAILED` (-4).
Targets of a row are looked up in the model of the op that recorded it (`ot_models_of`), so a
node may observe across a `SWITCH`. A target a stage's model lacks is skipped in that stage's rows
(residual 0, model value NaN) whatever their data, as MxlPy's residuals skip a stage's
non-finite prediction; data of a target that no row of the node has is `-3` at init. A start that fails returns -9 and names the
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
mxlweb-core (wasm). Hosts lower trees to flat arrays (nodes in preorder, an op range each), lower
structure-changing edits to `SWITCH` gathers between precompiled structures, resolve times to
numbers and compile value functions (and their gradients) for every set; C runs them, values or forward sensitivities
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
flat `ot_run_tree` entry point. mxlpy-native, MxlPy and mxlweb-core run the same vectors. A
vector's `models` lists every model it uses (with its directions), a node's `model` its start
model; rows and SET names are by name in the model current at their op, `expected.rc:
"bad_tree"` a tree `ot_run` must refuse. `tests/conformance/lowering/` holds scenario-level
name-matching vectors for the hosts' lowering only; the C runner reads the top directory alone.
