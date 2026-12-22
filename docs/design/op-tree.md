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
- **Ops**: a code, an offset into `iargs` and one into `dargs`. Two more slots per op: the
  `TAPE` flag, used only by taped runs (Phase 2, below), and a tau offset of an `INTEGRATE`
  (any other op: -1), used by both.
- **Moving step boundaries and output offsets**: an expression duration moves a step's end,
  every later boundary of the run and, through the output offset O, every later run of the node
  and of its `from` children. The host gives an `INTEGRATE` a block of `3 n_wrt` doubles at the
  tau offset: dτ_start/dθ and dτ_end/dθ, the step's boundaries on the *run's clock*, and dO/dθ,
  the run's start on the *output clock* (the node's inherited offset plus the end rows of its
  earlier emitted runs; 0 in a `pre` run, which is off the output clock). It writes the block if
  a boundary moves **or** dO isn't 0: an op with fixed boundaries after a moving prefix has zero
  dτ rows and a nonzero dO. The op keeps its nominal `t_end` and grid.
  - dτ: `ot_run` applies `S -= f(x_start) dτ_start` before the op (its grid rows carry it) and
    `S += f(x_end) dτ_end` after its rows, so a row exactly on the end is the left limit, the
    zero-length step included. `SET`, `SWITCH` and `STEADY` get no slot: the jump
    `((∂g/∂x) f⁻ − f⁺) dτ` across a `SET` or `SWITCH` is the end shift with the model before it
    composed with the op's own S map and the next op's start shift with the model after it.
  - dO: every run restarts the model's `time` at 0, so a run is the same function of its own
    clock wherever it starts on the output clock: the carried S, checkpoints and a child's S
    have no dO term. Only a recorded row, at a fixed output time `T = O + t`, does:
    `S_row = S − f(x_row, t_row) dO`. Shifting S by `f dO` before the run instead is right for
    an autonomous f only (it lacks the forcing `−(∂f/∂t) dO`). `STEADY` and `EMIT_STATE` rows get
    none: a steady state doesn't depend on the clock, an `EMIT_STATE` row is the state at the
    run's end.
  - A derived value `h(x, t, p)` of such a row also gets `−(∂h/∂t) dO`. The host does it for
    forward sensitivities (`ot_run`'s rows have none of derived values; the tree fit refuses
    dO with derived targets), `ot_backward` with `derived_dt`.
  - A function of time with jumps is differentiated almost everywhere: f's jumps in the run are
    integrated over on the run's clock, a row exactly on one takes the side f (and ∂h/∂t)
    evaluates to; there is no event detection. As `time` restarts, f of a time-reading model
    jumps at every run boundary: a row exactly there has one-sided derivatives.
  - Known limitation: a derived value that reads `time`, in the row of a `STEADY` after a moving
    step end in the same run, has no ∂h/∂t term (its run time moves by dτ_end).

  Exact to solver tolerance only. The rows must be constants known before the call (no
  dependence on the state); a host falls back otherwise.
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
  (`lstsq([J; L], [-∂f/∂p · P; L · S_pre])`, Householder QR with column scaling and pivoting,
  rank deficiency is `OT_SINGULAR`), or by integrating them along (`OT_SS_SENS_INTEGRATE`, what fits use).

- **Events.** `ot_model_set_events` attaches compiled event functions to a handle (ABI 17); the
  tree's wire format doesn't change. `INTEGRATE` and `STEADY` of such a model run through the event
  loop (`events.h`, [hybrid-events.md](hybrid-events.md)). A row on an event is the state after it,
  while a step's end still belongs to the earlier step, so an event there fires in that step. Event
  state (pending executions, `once`, assigned parameters) lives from `RESTART` or the node's start
  to `EMIT` / `DISCARD`: a run always starts fresh and only its variables carry over. Within a run,
  a `SET` that turns a condition true fires the event at the next op's start, and a `SET` of a
  parameter wins over an event's value. Each row carries the parameters in force when it was
  recorded. Forward sensitivities and taped runs go through the events; an event on the way to a
  steady state has no adjoint (`OT_EVENT_STEADY`). `sink->traj` and delayed events in a `STEADY` are
  `OT_UNSUPPORTED`.

## Adjoints (Phase 2)

`ot_run_taped` runs a tree values only and keeps a tape; `ot_backward` then takes one cotangent
per emitted row (`n_y + n_derived` values of that row's op's model, so the layout changes across a
`SWITCH`) and returns dθ over the `n_wrt` directions and λ at every root. The split lets a host
compute its loss, and so the cotangents, from the forward's rows; one tape serves any number of
backward calls. The backward walks the nodes in reverse preorder (a `from` prefix gets the sum of
its children's cotangents, so it runs backwards once) and each node's ops in reverse, carrying
(λ_x, λ_p): the cotangents of the state and of the parameter vector in force. MxlPy's per-op
VJPs (`adjoint_sensitivities/_tree.py`) are the reference, op by op:

- `INTEGRATE`: the discrete adjoint of its own fresh IVP from the carried state at the op's clock
  (`da_forward` with `t0`), the op's rows and its end as data points; λ_p gets the gradient over
  all `n_pars` through the model's `vjp`. A tau offset (the forward's block) adds
  `(λ_after · f_end) dτ_end − (λ_start · f_start) dτ_start`, λ_after without the op's own rows'
  cotangents, and `−dO Σ_rows c_rowᵀ f(x_row, t_row)`, c_row the row's total state cotangent (a
  derived cotangent's ∂h/∂x part included, no λ of later ops); exact to solver tolerance only.
  Derived cotangents c_h also add `−dO Σ_rows c_hᵀ ∂h/∂t` through the model's `derived_dt`
  (`ot_model_set_derived_dt`), which the host must set when a derived value with cotangents
  reads `time`, directly or through other derived values: C can't tell that it is missing.
- `STEADY`: the transposed implicit function theorem with the forward's `[J; L]`:
  `v = [J; L]^+T μ`, λ_x = Lᵀ v_L, λ_p = −∂f/∂pᵀ v_J. Singular is `OT_SINGULAR`.
- `SET`: through its value functions' gradients in reverse (variables, `post_fn` at the mid
  parameters, constants cut, `pre_fn` at the incoming state).
- `PUSH` / `POP`: a stack of λ_p; `EMIT_STATE`: adds its row's cotangent (a derived one is
  `OT_UNSUPPORTED`, as MxlPy's).
- `SWITCH`: the transpose of its gather, a scatter-add of the target's cotangents into the
  incoming slots; added names' cotangents go into dθ through their default rows.
- At a root, dθ += Pᵀ λ_p (its P seeds); λ_x is that root's λ.

`OT_FLAG_TAPE` is all or none in v1 (every `INTEGRATE` / `STEADY`); the per-op flag stays for
partial taping. Solvers: those with a discrete adjoint (RADAU5, LSODA, CVODE BDF / Adams; CVODE
not where CVODES isn't compiled in, `MXS_NO_CVODES`: radau5.wasm). Tape memory: `max_tape_bytes`
bounds the `INTEGRATE` tapes held together; above it the forward keeps only each op's start and
the backward re-records one op at a time (≈ 2× forward cost); one op over the limit alone fails
its node with `OT_TAPE_TOO_LARGE` (with events: one stretch between them). Any failed node makes `ot_backward` return its code
(`ot_tape_failed_node`): no partial gradient.

The flat entry point keeps any number of live tapes, addressed by id: `ot_run_tree_taped` returns
an int32 id (increasing, never reused within the process; -1 if no tape was made, while a run
whose nodes failed keeps its tape and id), and `ot_backward_flat`, `ot_tape_*_flat` take it (an
unknown or freed id: `OT_BAD_TREE` / -1 / 0; freeing it is a no-op). A run frees no other tape;
`ot_tape_free_flat(id)` does, and so does removing a handle the tape was run with
(`ot_model_remove`: tapes borrow the handles' arrays; `ot_model_clear` frees all). The tape table
grows as needed and, like the model slots, is the caller's to lock. There `max_tape_bytes` is a
library-wide budget (hosts pass 1 GiB by default): C sums the bytes of the live tapes
(`ot_tape_bytes`, counted when a tape is stored and dropped when it is freed), and a new tape may
hold `max(0, max_tape_bytes − live)` (`ot_run_taped_held`). Above its share it takes the recompute
mode above, at worst from its first op; each op's own tape is still bounded by `max_tape_bytes`
alone, and the transient op tape of a recomputing backward isn't counted.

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

θ feeds a fitted parameter wherever a structure has it (`theta_idx` per model): at a root and in
every `SWITCH` that adds it, e.g. an edit that drops a fitted k and a later one that adds it back.
`tree_problem_init` finds those default slots from the `SWITCH`'s `src_p` and `theta_idx`, so the
wire has no table for them; every evaluation writes θ into the problem's copy of `dargs` and the
row is the unit row. The added default is only a default, so θ wins over it, and a `SET` of the
name wins over θ from then on. A host writes the start value and the unit row, so the wire alone
is exact at θ0. Where θ doesn't feed a name (`theta_idx` -1), the default is a constant.

Host experiments (`jacobian_tree_host`, then `jacobian_init_tree`): a fit condition the fit's
wire can't hold (in MxlPy: an edit inside a `from` chain; any moving step boundary, since the
wire keeps every `t_end` fixed while θ moves, so op_tau rows are exact at θ0 only) stays in the
C session as a function the host implements. It returns the condition's residual rows and, when
asked, their Jacobian w.r.t. natural θ (the log chain is applied in C); its rows follow the data
rows. A nonzero return or a non-finite value is a failed experiment like a failed node (a
rejected step; at the start -9, named `n_nodes + h`). Priors, bounds, the cancel hook and the
rejection cap stay in C, so mixing engines doesn't change the loop. Natively the function is a
pointer (a ctypes callback in MxlPy), in wasm a table index.

A moving condition is re-lowered by the host at every trial θ: it binds the durations (and every
fitted parameter) at θ, re-partitions the observation times into ops, writes the exact dτ/dθ
rows (`op_tau`) and runs the condition through the executor's forward sensitivities from inside
the callback. Only the C executor computes it, so MxlPy and mxlweb-core get the same numbers.
Re-entrancy contract:

- A callback may run the executor (`ot_run`, the flat `ot_run_tree` values and forward path) on
  the same library or wasm instance. The fit calls host experiments only after its own tree run
  has finished. Every file-static of the forward path (`solver_common.c`'s output buffer,
  `g_model_fn`, the grid, `radau5_wrapper.c`'s `g_lsoda_rpar`, the CVODE wrapper's state) is
  set up per solve and holds nothing across the callback; the fit's own state is the session
  (`g_jac`, its `TreeProblem`, which copies its models by value) and lmder's frame. `g_res` (the
  flat result) belongs to the nested run. `tests/test_op_tree.c` checks that a fit whose host
  runs the executor has bit-identical iterates to the same fit replaying the recorded results.
- It must not call `jacobian_init*`, `jacobian_tree_host`, `jacobian_set_*`, the taped flat API
  (`ot_run_tree_taped`, `ot_backward_flat`), the adjoint or fit wrappers, nor remove a model
  handle the fit uses (adding one is fine).
- It never unwinds through C frames: hosts catch their own exceptions and return nonzero (a
  rejected step). There is no "in callback" flag, which an unwinding callback would leave set.
- An observation exactly on a moving step end reads the left limit (the executor's convention),
  a deliberate difference from PEtab v2's right limit; its Jacobian is the left one-sided
  derivative there.

## Design entry (D22 in [`DESIGN.md`](../DESIGN.md))

One executor for scenario trees in C, shared by MxlPy (mxlpy-native) and
mxlweb-core (wasm). Hosts lower trees to flat arrays (nodes in preorder, an op range each), lower
structure-changing edits to `SWITCH` gathers between precompiled structures, resolve times to
numbers and compile value functions (and their gradients) for every set; C runs them, values or forward sensitivities
(augmented systems, the implicit function theorem with the host's conserved totals at steady
states), and reports rows, statuses and checkpoints. Fits run op-tree experiments over model
handles (one per structure) in the LM loop, with host experiments for what C can't run. Two
per-op slots hold the adjoint tape flag and the dτ/dθ offsets. Rejected: per-op host callbacks (a crossing per op), host-side coalescing of ops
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
`tests/conformance/adjoint/` holds the taped trees: per-row `cotangents` by name (variables and
derived values), the expected gradient and root λ by the complex step through closed forms, or
`backward.rc` for a backward that must fail. The C runner also checks cotangentᵀ S of the
forward-sensitivity run, a second backward, the recompute mode and the flat entry points.

`tests/conformance/events/` holds the trees of models with events. `tests/test_events.c` builds each
model from the vector's expressions, so a vector can have any model; its `definition.events` is the
lowered form (roots, trigger, condition) and `expected.codes` names a node's failure.

`tests/conformance/scenario_lowering/` fixes how a host lowers mxl-schemas scenarios onto the
wire; the hosts (MxlPy, mxlweb-core) run it, C doesn't (it consumes such wires through the
vectors above). Generated from MxlPy's `Lowering`, its expected value is the wire itself, no
closed form. Input: `definitions` (every structure the scenarios reach: `edits` from the base
model, `[]` for the base, and the resulting `definition`, whose variable / parameter order is
the index space of every iarg), `scenarios` (an mxl-schemas `scenarios` map), `run` (the
scenario lowered in `forward` mode), `wrt`, `mode` (`values`: `analysis.execute`, every
scenario in one call; `forward`: forward sensitivities of `run`, one call per node of its
`from` chain; `adjoint`: the taped call of every scenario) and `solver`. `expected.calls[]`:
`models` (indices into `definitions`, in call order), `n_wrt`, `theta` (the directions;
adjoint: one block of all parameter names per root), forward `directions` (per model, the
parameters θ feeds), `roots` (`model`, `offset`, `x`, `p`, `x_sens` / `p_sens` = the S and
dp/dθ seeds as n_wrt rows; `from_call` names the call whose end state they are, then they are
integration results), and `nodes` (`scenario`, `parent`, start `model`, `flags`: 1 RECORD,
2 CHECKPOINT; `ops`: `kind`, op `flags` (1 TAPE), the `model` current at the op, the op's
literal `iargs` / `dargs`, `tau` = dτ_start, dτ_end, dO / dθ (`start`, `end`, `offset`) of a moving boundary or offset, and readable
`names` / `values` of a SET and the gathered names of a SWITCH, null = added). A recorded
node's `outputs` are the output times a host keeps per EMIT / EMIT_STATE: every stage is
recorded; it integrates on its own clock from 0 and its times are shifted by the previous
stages' ends; a later stage's first row (on the earlier stage's end) is dropped; a child
starts at its parent's end offset; an unrecorded `from` parent keeps none. A protocol step
without `tEval` records its `points` + 1 evenly spaced times from its start to its end (as the
values path does); forward / adjoint INTEGRATEs record their start too, and a time recorded
twice (a step's end, the next step's start) is kept once. Floats compare with
`rtol` (1e-12), except roots with a `from_call` (at the solver's tolerance); the rest exactly.
A host whose models are compiled in another order maps them to `definitions` by their edits.
