# mxl-solvers: design of a differential-equation suite

Status: **design phase, no suite code yet.** Last updated 2026-12-17 (D1–D21 from the first grill session, D22 the op-tree executor).

This is the overall plan. Each subsystem has its own document under [`design/`](design/). They hold
only what has been decided, plus their own open questions. The **open-decision tally** at the end of
this file is the single list of what remains to be decided. Update it in every session.

- [`design/model-interface.md`](design/model-interface.md): the problem and its capability table
- [`design/step-contract.md`](design/step-contract.md): integration loop, stepper/controller/adaptation, caches
- [`design/implicit-backend.md`](design/implicit-backend.md): nonlinear and linear solvers, Jacobian providers, Newton operators
- [`design/sensitivities.md`](design/sensitivities.md): forward, discrete/continuous adjoint, implicit differentiation
- [`design/op-tree.md`](design/op-tree.md): scenario trees, their derivatives and fits (implemented, unlike the rest)
- [`design/hybrid-events.md`](design/hybrid-events.md): events, discrete modes, jumps, LP-in-RHS
- [`design/gpu-batching.md`](design/gpu-batching.md): batches, GPU, WebGPU, SIMD
- [`design/diagnostics.md`](design/diagnostics.md): status codes, context records, counters, tracing
- [`design/testing-and-benchmarks.md`](design/testing-and-benchmarks.md): correctness suite, faithful mode, work-precision
- [`design/languages.md`](design/languages.md): C, Rust and Mojo, linkage, codegen of data, scalar types
- [`design/references-scan.md`](design/references-scan.md): what to extract from each reference (checklist)
- [`design/prior-conversation.md`](design/prior-conversation.md): the architecture discussion this started from
- [`references.toml`](references.toml) / [`references.lock`](references.lock): downloaded sources
  (`scripts/fetch-references.sh` recreates the gitignored `references/`)

## 1. Purpose and consumers

The suite **replaces** the solvers this repo vendors today: Hairer's RADAU5/DOPRI5/DOP853 via f2c,
SciPy's LSODA, SUNDIALS CVODE, plus the hand-written drivers and the discrete adjoint (D1). Its
consumers are the same as now:

| Consumer | Path | What it forces |
|---|---|---|
| mxlpy-native | Python wheels (cibuildwheel), MxlPy's `Native` integrator; models JIT-compiled by llvmlite | stable C ABI, dynamic linkage, Python bindings |
| mxlweb-core | Emscripten → WASM in browser web workers | wasm32 build, no mandatory dependencies, small binary |
| future: MxlPy OED, fitting | sensitivities, gradients, batched parameter scans | forward sensitivities, adjoints, batches, GPU |

The current `c/` and `fortran/` trees stay **untouched** until both consumers have migrated
(consumers vendor them by SHA). Until then they are the **oracle** for the faithful mode (§7).

## 2. Requirements register

Each requirement says where it is addressed. "Hard" means a design that violates it is rejected.

| # | Requirement | Kind | Addressed in |
|---|---|---|---|
| R1 | Per solver, at equal tolerance, performance ≥ the reference (Hairer, SUNDIALS, SciML, diffrax). Nothing that costs performance in the hot loop | hard, critical | §4, §7, D3, D5, D13, D14 |
| R2 | Correctness: passes the known test suites (numerics-test-db ODE/DAE/differentiation, the reference codes' own tests) | hard | §7, D18 |
| R3 | Sensitivities: forward, adjoint (tape/checkpoint), FD, coloured FD, matrix-free JVP, analytic Jacobian | hard | §5, D4, D15 |
| R4 | AD where the language has it, otherwise symbolic derivatives (from upstream codegen) | soft | D4 |
| R5 | GPU: large problems and batches of small problems | hard | §6, D10, D11 |
| R6 | Excellent diagnostics and error messages | hard | D17 |
| R7 | Builds for wasm32 with zero mandatory dependencies | hard (from D1) | D12, D19 |
| R8 | Stable C ABI + Python bindings | hard (from D1) | D5 |
| R9 | No heap allocation after init; caller can supply memory | hard | D14 |
| R10 | Problem classes: ODE, mass-matrix/index-1 DAE, implicit DAE, hybrid, DDE, SDE, 2nd order | hard (architecture) | D8, D16 |
| R11 | Every method family available in C, Rust and Mojo | hard | D2 |
| R12 | Downstream use cases (AMICI, dFBA, CasADi, acados, DiffEqGPU, Cantera, …) can sit on top | soft, being collected | D9, `references-scan.md` |

## 3. Architecture overview

> **Unify the numerical infrastructure, not the numerical algorithms.**

```
 Problem + capability table (rhs, jac, jvp, vjp, paramjac, vjp_p, sparsity, colours, mass matrix,
                             split terms, residual form, discrete mode, roots)       → model-interface.md
        │
 Integration runtime: one generic loop                                               → step-contract.md
   ├─ Stepper (one implementation per method family)   attempt(state, h) → candidate + hints
   ├─ Step-size controller (P / PI / PID / Gustafsson / faithful-X / fixed)  generic over hints
   ├─ Method adaptation (order selection; method-owned, optional)
   ├─ Linearisation cache (Jacobian / LU / W reuse; may snap h)
   └─ Output + events (dense output, saveat vs tstop, root finding, mode changes)   → hybrid-events.md
        │
 Implicit backend: nonlinear solver · Jacobian provider · Newton operator (built by the
                   method) · linear solver · preconditioner                          → implicit-backend.md
        │
 Sensitivity layer: forward · discrete adjoint + checkpointing · continuous adjoint ·
                    implicit differentiation · event jump conditions                 → sensitivities.md
        │
 Execution backends: state ops · execution (serial / SIMD / threads / GPU kernels) ·
                     linear-algebra backend (core kernels or adapters)               → gpu-batching.md
```

The layers describe responsibilities, not runtime objects. In the hot path they are composed
statically and fused (fixed decision 1).

### Fixed design decisions (set before the grill)
1. The hot loop is statically specialised: no dynamic dispatch between stages or Newton iterations.
2. An explicit Jacobian is never required: matrix-free operators are first-class.
3. Implicit solvers are not forced through one nonlinear algorithm (Radau's transformed Newton is its own).
4. Method history, linearisation caches and controller state are independent objects with independent lifetimes.
5. The model is richer than an RHS (SciML-style capability table).
6. The diffrax-style step contract: the stepper proposes `(y1, y_err, dense_info, state', result)`; it doesn't accept or reject.
7. In-place vs out-of-place RHS is a deliberate performance distinction (resolved in D14).

### Method families (separate implementations, shared infrastructure)

| Family | Shares | Specialises |
|---|---|---|
| Explicit RK (DP5, Tsit5, Verner, DOP853, low-storage) | tableau data, dense-output machinery, FSAL | FSAL/low-storage layouts, fixed-N register variants |
| DIRK / SDIRK / ESDIRK (Kvaerno, KenCarp, SDIRK4) | stage-by-stage Newton, W reuse | per-stage vs per-step Jacobian policy |
| Fully implicit RK (RADAU5, Radau IIA 9/13, variable-order RADAU) | Newton operator interface | eigen-transformed real + complex systems |
| Rosenbrock / Rosenbrock-W (Rodas4/5P, ROS3P, RODAS) | linear solver, W assembly | no Newton; W-method Jacobian reuse |
| Multistep (BDF/NDF/QNDF, Adams, CVODE, LSODA, IDA) | Newton operator interface | Nordsieck/history arrays, order selection |
| Extrapolation (SEULEX, ODEX) | linear solver | order/step tables |
| IMEX / ARK and multirate (ARKODE ARK, MRI-GARK) | split capability | paired tableaux, slow/fast coupling |
| SDE, DDE, RKN/symplectic | runtime + controllers (where adaptive) | noise processes, history interpolation, geometric updates |

## 4. Performance principles (R1)

- **Faithful + work-precision (D3).** For each reference solver there is a faithful configuration
  that matches the reference's accepted/rejected steps and RHS/Jacobian/LU counts on golden problems,
  and its wall time must be ≤ the reference's. A tuned default may differ from the reference only if
  it dominates the work-precision diagram on the benchmark set.
- **Static and dynamic linkage (D5).** Static: the model is compiled into the solver. This is how
  SciML and diffrax win on small systems, and GPU kernels require it. Dynamic: a C-ABI function table
  (MxlPy JIT, WASM). In both, the solver internals are specialised per method × capability set; in
  dynamic mode only the model call is indirect.
- **Zero allocation after init, in-place RHS at the ABI (D14).** Fixed-N register-resident states
  (out-of-place) exist only as a static-mode adapter for tiny systems.
- **Specialised small-dense linear algebra (D12).** Most biology models are small and dense, so
  unrolled/SIMD LU for small n is the hot case.
- Method-specific shortcuts are allowed and expected (fixed decision 3, D13 hints, D13 snap).

## 5. Sensitivities and derivatives (R3, R4)

- The suite **consumes** a capability table and owns only generic fallbacks: FD, coloured FD from
  a sparsity pattern, FD-directional JVP, VJP via a materialised Jacobian (D4). Symbolic
  derivatives come from upstream codegen (MxlPy already generates symbolic Jacobians). Language AD
  (Rust duals or Enzyme, C Enzyme, Mojo duals) is an optional adapter that fills the same table.
- The default gradient is the **discrete adjoint with online binomial checkpointing under a
  caller-given memory budget**. Each family supplies its step VJP, and Newton solves are
  differentiated implicitly (D15). Also available: forward sensitivities sharing the Newton matrix
  (CVODES-style), continuous adjoints, implicit differentiation for steady states, event jump
  conditions (D16).

## 6. Execution: batches and GPU (R5)

- Batches step **per trajectory** by default, with each problem's own t, h and accept/reject, so the
  results equal the serial solve. **Lockstep** is opt-in for homogeneous batches feeding batched LU
  (D10).
- GPU: NVIDIA first, HIP-portable (CUDA C, Rust nvptx, Mojo native). Large problems use vendor
  sparse/dense solvers via adapters. An **f32 WebGPU** batch path serves the browser (D11).

## 7. Correctness and benchmarking (R1, R2)

- **Problems + references:** numerics-test-db (`~/git/webassembly-dsl/numerics-test-db`) is canonical
  and pinned by commit. Problems found missing during the reference scan are added there (D18).
- **Implementation goldens** live here: faithful step statistics from the gfortran Hairer builds,
  SUNDIALS and SciPy LSODA, and the work-precision benchmark set.
- Test and benchmark data are generated into each language from one source (D6). Every benchmark
  runs with a time limit and a memory limit.

## 8. Languages (R11)

C, Rust and Mojo each implement the **full** suite (D2). Only *data* is generated (tableaux, dense and
embedded coefficients, controller constants, error codes, counter names, test problems, goldens).
Kernels are hand-written idiomatically, so we can compare which abstractions specialise well, as in
`efficient-algorithms` (D6). Scalars are generic in Rust and Mojo (f32, f64, duals, bigfloat). C is
macro-instantiated for f64 and f32. Complex states are split into real parts (D7). Mojo can't target
wasm, so it never ships to mxlweb-core (D1).

Repository layout (D19):

```
c/  fortran/     current vendored code, untouched; faithful-mode oracle
spec/            language-neutral data: tableaux, controller constants, error codes, counters, ntdb pin
c-suite/         C implementation
rust/            Rust implementation (cargo workspace)
mojo/            Mojo implementation
bench/           faithful timing + work-precision harness (time + memory limits)
docs/            this design
```

## 9. Phasing (D20)

1. **Spec + harness.** `spec/` data format, ntdb pin, golden extraction from the oracle builds, benchmark harness.
2. **Vertical slice**, in all three languages: Tsit5/DOPRI5 (ERK), Rodas5P (Rosenbrock), RADAU5-faithful
   (FIRK), CVODE-BDF-faithful (multistep). Each with dense output, events, forward sensitivities,
   discrete adjoint, CPU-SIMD batch and GPU batch. This exposes architectural mistakes before the
   method count grows.
3. **Breadth:** Verner, DOP853, SDIRK/ESDIRK/KenCarp, LSODA, SEULEX/ODEX, IDA + consistent init,
   ARKODE-style IMEX and MRI, then SDE, DDE, RKN/symplectic.
4. **Consumer migration:** mxlpy-native and mxlweb-core switch over; then `c/` is retired.

## 10. Decision log

| # | Decision | Rationale |
|---|---|---|
| D1 | The suite replaces the vendored solvers in mxlpy-native + mxlweb-core | one maintained code base; makes WASM, C ABI and Python bindings hard constraints, and keeps Mojo out of shipping to the browser |
| D2 | C, Rust and Mojo each implement the full suite, permanently | maximum comparative feedback; ~3× cost accepted |
| D3 | Faithful config per reference (step statistics match, wall time ≤) + tuned defaults must dominate WPDs | proves correctness and gives like-for-like timing; improvements must be measurable |
| D4 | Consume a capability table; suite owns FD/coloured-FD/JVP/VJP fallbacks; symbolic derivatives upstream; language AD optional | no expression IR inside the suite; MxlPy already generates derivatives |
| D5 | Static and dynamic linkage both first-class | static is required for GPU kernels and small-system parity; dynamic for JIT + WASM |
| D6 | Generate data only; kernels hand-written per language | no coefficient typed three times; keeps the language comparison meaningful |
| D7 | Generic scalars in Rust/Mojo; C f64 + f32; complex via real splitting | f32 for GPU, duals for AD, bigfloat for reference tests, without generics in C |
| D8 | ODE, mass-matrix/index-1 DAE, implicit DAE, hybrid, DDE, SDE, RKN all in the architecture from day one | retrofitting problem classes breaks contracts |
| D9 | Scan downstream users in four groups (sysbio, control/OED, GPU/ML, physics) | constraints come from users, not only from the solver references |
| D10 | Per-trajectory batches by default, lockstep opt-in | serial-equivalent results make testing trivial; lockstep enables batched LU |
| D11 | NVIDIA-first, HIP-portable; f32 WebGPU path for the browser | biggest ecosystem first, without lock-in; browser batches without f64 |
| D12 | Zero-dependency core linear algebra + optional adapters; faithful mode uses the reference's own | WASM + licences (SuiteSparse is LGPL); faithful counts need identical linear algebra |
| D13 | One loop; `attempt()` returns candidate + typed hints; controllers generic over hints; separate order adaptation; cache may snap h | faithful RADAU5/CVODE controllers without per-method loops |
| D14 | Zero allocation after init; caller arena; in-place RHS at ABI; out-of-place only for fixed-N static | GPU, WASM and embedded use; register-resident tiny systems |
| D15 | Discrete adjoint + online binomial checkpointing under a budget; per-family step VJPs | exact gradients of the computed solution within D14's memory rule |
| D16 | First-class discrete mode; events on dense output; typed cache invalidation; event sensitivities | dFBA (LP basis) and SBML events need it; caches reset by their own rules |
| D17 | Stable error codes + context record, identical counters, zero-cost trace hook, prose in bindings | mechanical faithful comparison; rich messages without bloating the cores |
| D18 | numerics-test-db canonical for problems/references (pinned); goldens + benchmarks here | one language-neutral correctness source |
| D19 | Suite lives in mxl-solvers next to the untouched oracle | consumers keep vendoring by SHA during the transition |
| D20 | Vertical slice first, then breadth | architecture errors (GPU, adjoints) surface before many methods depend on them |
| D21 | References as tarballs + tracked manifest/lock, gitignored folder | reproducible scans without history or submodules |
| D22 | One executor for scenario (op) trees in C, shared by MxlPy and mxlweb-core ([`design/op-tree.md`](design/op-tree.md)); no model builder or code generation in C | one implementation of the op semantics and their derivatives; a third copy of the model semantics after Python and TS is avoided, and wasm has no compiler |

## 11. Open-decision tally and status

| # | Open question | Blocks | Resolve by | Status |
|---|---|---|---|---|
| O1 | Nonlinear-solver interface: Newton/chord/Anderson; who owns convergence tests and divergence prediction | implicit-backend, D13 hints | scan SUNNonlinSol, NonlinearSolve, optimistix, Hairer | open |
| O2 | Representation of the Jacobian/W update policy (per iteration / stage / step / multi-step) | implicit-backend | scan OrdinaryDiffEq `do_newJW`, CVODE `lsetup` heuristics, RADAU5 | open |
| O3 | Error norm and tolerance semantics (RMS vs max, weights, scalar/vector tolerances, faithful per solver) | step contract, faithful mode | scan all references | open |
| O4 | DAE index: index reduction upstream (MTK/MxlPy) vs consistent init only in the suite | model interface | scan IDA, MTK, AMICI | open |
| O5 | SDE noise classes, RNG + Brownian tree/bridge; DDE history + discontinuity propagation | model interface, D14 memory | scan StochasticDiffEq, diffrax, DelayDiffEq, RETARD/RADAR5 | open |
| O6 | Split/IMEX/multirate terms in the capability table | model interface | scan ARKODE, diffrax MultiTerm, OrdinaryDiffEq SplitFunction | open |
| O7 | C ABI versioning, handle/opaque-struct design, Python + JS binding shape | consumers | after O1–O3 | open |
| O8 | Threading model (who owns threads in batches; reentrancy) | gpu-batching | scan DiffEqGPU, SUNDIALS, roadrunner | open |
| O9 | Cross-language reproducibility: bitwise identical results across C/Rust/Mojo, or tolerance-level only | testing | after first slice | open |
| O10 | Mojo risk: no wasm, no AD, toolchain stability; what counts as "done" in Mojo | languages | now | open |
| O11 | WebGPU f32: which methods/tolerances are meaningful in f32 | gpu-batching | after slice | open |
| O12 | Licences of faithful reimplementations derived from Hairer / SciPy / SUNDIALS code | layout, licensing | check the licences | open |
| O13 | Ownership of sparsity detection + colouring (suite vs upstream codegen) | model interface, D4 | scan SparseMatrixColorings, casadi, MTK | open |
| O14 | Spec data format (TOML/JSON schema for tableaux, goldens) and its generator language | phase 1 | now | open |
| O15 | Downstream requirements from the D9 scan (e.g. acados-scale tiny problems, Cantera preconditioning, CasADi integrator sensitivities) | R12 | references-scan.md | open |

**Current status:** requirements and top-level architecture are settled (D1–D22). References are
downloaded (`references.lock`). Next session: work through `design/references-scan.md` group by
group and resolve O1–O6 and O13 from what we find.
