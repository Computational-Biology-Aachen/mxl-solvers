1. Is there a universal architecture?
Yes, at the architectural level. No, at the numerical-kernel level.

I think there is a fairly strong case for building a differential-equation solver framework around a common integration engine, with replaceable numerical components. The important distinction is between:
1. Integration infrastructure: advancing time, accepting/rejecting steps, managing tolerances, saving solutions, handling events, and maintaining state.
2. Numerical method: constructing a candidate solution, estimating its error, and possibly solving nonlinear systems.
3. Numerical linear algebra: computing Jacobians, solving linear systems, preconditioning, and factorising matrices.
4. Differentiation infrastructure: computing sensitivities, derivatives and adjoints through the numerical solution.
These concerns are conceptually separable, even though high-performance implementations often fuse them together.

The architecture I would aim for is therefore not a single generic step() function that implements every algorithm. It is a common solver runtime with specialised stepping kernels and pluggable numerical backends.

This is also broadly where the different libraries are converging, although they make different trade-offs:
- Diffrax puts considerable emphasis on composability and JAX transformations.
- SciML exposes a broad ecosystem of interchangeable algorithms and numerical components.
- SUNDIALS has relatively strict subsystem interfaces, with considerable control over vectors, matrices, nonlinear solvers and linear solvers.
- Hairer's Radau implementations prioritise a carefully optimised implementation of a particular numerical method.
The interesting question is which of these abstractions belong in a reusable framework, and which belong inside individual solver implementations.
2. What the existing libraries actually abstract
The differences between the four approaches are largely differences in which responsibilities they choose to expose as independent components.
Library	Architectural approach	Main strength
Diffrax	Functional solver interface, independent controller, pluggable root finder and adjoint	Composability and automatic differentiation
SciML / OrdinaryDiffEq	Algorithm traits, specialised integrator caches, common problem and integration interfaces	Breadth of numerical algorithms and extensibility
SUNDIALS	Separate vector, matrix, linear solver, nonlinear solver and integration packages	Low-level control and hardware portability
Hairer RADAU5	Tightly integrated, algorithm-specific implementation	Numerical efficiency and highly optimised implicit integration

2.1 Diffrax: separate the stepper from the integration policy
Diffrax has probably the cleanest starting point for the architecture you're describing.

Its AbstractSolver has three particularly important operations:
- init(...): initialise the solver's internal state.
- step(...): perform exactly one step.
- func(...): evaluate the vector field at a point.
The most interesting part is the return value of step:
y1, y_error, dense_info, solver_state, result



This is a very useful interface. The solver doesn't decide whether its proposed solution is accepted. It returns a candidate, an error estimate, interpolation information, updated internal state and a result status.

The step-size controller then independently decides whether to accept the candidate and what step size to use next. It has its own initialisation and adaptation methods.
Diffrax+1


This is effectively the separation:
Numerical solver

Propose a numerical step and estimate its error


Error assessment and step controller

Evaluate the error, accept/reject and choose the next step size


Accept
Commit candidate

Advance solution and method state


Reject
Retry

Retain the solution and reduce step size




This means a solver can be combined with a PID controller, a constant-step controller, or a controller that clips steps to predetermined times.

Importantly, implicit solvers also use this architecture. Diffrax allows the root finder to be supplied independently. Kvaerno methods, for example, use an Optimistix root finder to solve their implicit stage equations. A failed implicit solve can lead to rejection of the entire time step.
Diffrax


There are two further architectural decisions worth borrowing:
- The solver has its own internal state, separate from the controller state.
- The solver returns dense-output information separately from the numerical solution.
The latter matters because dense interpolation is not necessarily a simple linear interpolation between two accepted states.

My assessment: This is the best model for your outer integration architecture.
2.2 SciML: method families and specialised caches
SciML approaches the problem from a broader perspective.

OrdinaryDiffEq provides a common interface:
integrator = init(problem, algorithm)
step!(integrator)
solve!(integrator)


But the implementation is considerably more specialised internally. Explicit RK, Rosenbrock, BDF, fully implicit RK, IMEX, symplectic and other methods have their own implementation families and caches.
OrdinaryDiffEq.jl+1


An especially interesting development is that OrdinaryDiffEq v7 makes adaptive step-size controllers first-class objects.

Their configuration and mutable state are separated:
- AbstractController: controller parameters.
- AbstractControllerCache: per-solve mutable state.
- stepsize_controller!, step_accept_controller!, step_reject_controller!: controller operations.
There are also hooks for algorithm-dependent behaviour, including post-Newton updates. This is a useful acknowledgement that not every controller can be completely independent of its numerical method.
OrdinaryDiffEq.jl


Another feature I would strongly consider adopting is the way SciML represents information about the model itself.

Its ODEFunction can contain more than the RHS:
Property	Purpose
jac	Explicit Jacobian
jvp	Jacobian-vector product
vjp	Vector-Jacobian product
paramjac	Parameter Jacobian
vjp_p	Parameter vector-Jacobian product
jac_prototype	Jacobian structure and representation
colorvec	Sparse Jacobian coloring
mass_matrix	Mass matrix for generalized ODEs

This is particularly valuable because a solver doesn't necessarily need a fully materialised Jacobian. It might only need its action on a vector.
OrdinaryDiffEq.jl


My assessment: Adopt this model representation and the concept of method families with specialised caches.
2.3 SUNDIALS: separate numerical algorithms from numerical linear algebra
SUNDIALS takes modularity further at the lower level.

Its shared infrastructure provides abstractions for:
- N_Vector: vector representations and operations.
- SUNMatrix: matrix representations.
- SUNLinearSolver: linear system solvers.
- SUNNonlinearSolver: nonlinear equation solvers.
The actual integrators are separate packages:
Package	Numerical functionality
CVODE	Adams and BDF methods for ODEs
CVODES	CVODE plus forward and adjoint sensitivities
ARKODE	Explicit, implicit, IMEX and multirate one-step methods
IDA	BDF-based DAE solver
IDAS	IDA plus forward and adjoint sensitivities
KINSOL	Nonlinear algebraic systems

This architecture is particularly interesting because the same nonlinear and linear algebra infrastructure can serve multiple integration algorithms.
Documentation for SUNDIALS documentation


For example, CVODE's Newton iteration is built around solving systems involving
\[
W = I-\gamma J,
\qquad J=\frac{\partial f}{\partial y}.
\]

The linear solver can be a dense, banded or sparse direct solver, or a matrix-free Krylov method with a preconditioner. The Jacobian can be supplied explicitly, approximated with finite differences, or replaced by matrix-vector products.
Documentation for SUNDIALS documentation+1


My assessment: This is the architecture to study for your Jacobian, matrix and solver-backend interfaces.
2.4 Hairer RADAU5: why specialised implementations still matter
RADAU5 is almost the opposite of Diffrax.

It implements a particular fifth-order, three-stage Radau IIA method, using simplified Newton iteration.

The crucial optimisation is a similarity transformation of the implicit stage equations. Instead of repeatedly solving one coupled system involving all three stages, the transformed equations require factorisations of one real and one complex matrix, each of the dimension of the original ODE system.

It also provides adaptive step sizing and continuous output, and supports mass-matrix systems including DAEs.
RADAU5　　　　　　　　　　　　　　　　　　　　　　　　　I-8-1


The important observation is that Radau's performance comes partly from exploiting mathematical structure that a completely generic implicit Runge-Kutta implementation might miss.

This is not a reason to abandon modularity. It is a reason to make sure your architecture permits specialised implementations underneath the common interface.

3. The architecture I would build
I would separate the framework into six major layers.
Proposed solver architecture
Problem definition

ODE · DAE · mass matrix · split RHS · model parameters


Integrator runtime

Owns the integration loop and global state
Step controller

P / PI / PID / fixed step / order adaptation

Output manager

Saving / interpolation / events / callbacks


Stepper interface

Initialise · attempt step · interpolate

Explicit methods

ERK · low-storage RK · explicit multistep

Implicit methods

DIRK · ESDIRK · IRK · Rosenbrock · BDF

Hybrid methods

IMEX · multirate · splitting

Structure-preserving

Symplectic · exponential · RKN


Implicit numerical backend
Nonlinear solver

Newton · chord · fixed point

Jacobian provider

Analytic · AD · FD · JVP


Linear solver and preconditioner

Dense · banded · sparse · Krylov · matrix-free





Differentiation and sensitivity layer

Forward sensitivities · discrete adjoints · continuous adjoints · implicit differentiation


Execution backend

CPU · SIMD · multithreading · GPU · distributed execution · memory management


One important detail: the diagram represents logical responsibilities, not necessarily separate runtime objects. In a high-performance implementation, several of these layers should be statically composed and fused.
3.1 The universal stepping interface
I would make this the foundational contract.

Something along these lines:
initialize(problem, method, options)
    -> IntegratorState

attempt_step(problem, method, state, dt)
    -> StepResult

interpolate(step_result, t)
    -> y(t)


Where StepResult contains:
StepResult:
    y_candidate
    error_estimate
    dense_output_data
    method_state_candidate
    status
    statistics


And IntegratorState contains:
IntegratorState:
    t
    y
    dt

    method_state
    controller_state
    nonlinear_solver_state
    linear_solver_state

    output_state
    statistics


The exact fields will depend on the solver, but the conceptual separation is important.

For example:
- An explicit RK solver might store its previous RHS evaluation for FSAL.
- An SDIRK solver might store a previously calculated Jacobian and factorisation.
- A BDF solver might store a history of previous states and derivatives, its current order and predictor information.
- A PID controller stores previous error information.
These are different kinds of state and should not be forced into one monolithic cache.

One particularly important implementation detail: distinguish the candidate trajectory state from reusable numerical workspaces. When a step is rejected, the solution state must not advance, but a newly computed Jacobian or reusable factorisation may still be worth retaining.

The integration runtime can then use one common algorithm:
1. Determine the proposed step size, respecting the next time stop.
2. Ask the solver for a candidate step.
3. Evaluate the normalized error and solver convergence status.
4. Ask the controller whether to accept the step and propose the next step size.
5. Commit or reject the candidate.
6. Process events, callbacks and scheduled output.
7. Repeat.
This covers a surprisingly large number of algorithms.

3.2 But there is another important taxonomy: one-step versus multistep
I would not organise your solver families solely around explicit versus implicit.

There are actually several orthogonal dimensions:
Dimension	Possibilities
Time discretisation	One-step / multistep
Implicitness	Explicit / linearly implicit / fully implicit
RHS structure	Unsplit / split / multirate
Model formulation	Explicit ODE / mass matrix / residual DAE
Mathematical structure	General / Hamiltonian / second-order / semilinear

This distinction matters because BDF and Radau are both implicit, but architecturally very different.

I would implement the following families.
Solver family	Common implementation strategy	Special machinery
Explicit RK	Generic Butcher tableau engine	Low-storage and FSAL optimisations
DIRK	Generic stage-by-stage RK engine	Nonlinear solve per implicit stage
SDIRK / ESDIRK	Shared implicit stage machinery	Jacobian/factorisation reuse
Fully implicit RK	Coupled stage system	Stage transformations and block solves
Rosenbrock-W	Generic linearised stage framework	Jacobian and shifted linear systems
Adams	Multistep predictor-corrector	Variable-order history
BDF	Multistep implicit solver	Predictor, Newton solve, order selection
IMEX RK	Paired explicit/implicit tableaux	Separate RHS components
Multirate	Slow/fast integration framework	Subcycling and coupling
Symplectic/RKN	Structure-specific methods	Geometric update kernels
Exponential	Linear/nonlinear split methods	Matrix exponential actions

The first seven are particularly important for a conventional general-purpose ODE solver.
The controller complication
Your idea of using interchangeable P, PI and PID controllers is excellent.

However, there is an important qualification: step-size control and order selection are not always independent.

For example, CVODE's variable-order BDF implementation considers alternative orders and step sizes together. It estimates the errors that would result from changing the order, then selects the most favourable combination.
Documentation for SUNDIALS documentation


I would therefore introduce two interfaces:
- StepSizeController: controls the step size, with P/PI/PID and fixed-step implementations.
- MethodAdaptationPolicy: optionally controls method-specific choices such as BDF order.
The second can be optional. For an ordinary embedded RK method, the default implementation can simply defer to the step-size controller.

The first should remain independently configurable wherever the numerical method permits it.

SciML's first-class controller architecture, including its algorithm-dependent hooks, is a useful example here.
OrdinaryDiffEq.jl

4. Designing the implicit numerical backend
This is where I would invest the most architectural effort. A good implementation here will support a large fraction of stiff solvers, DAEs and sensitivity calculations.

The important insight is that implicit integration consists of several independent numerical problems:
1. Construct the nonlinear system associated with a time step.
2. Linearise that system.
3. Solve the resulting linear systems.
4. Decide when to update or reuse the linearisation.
These should not all be implemented inside the individual time-stepping algorithm.
4.1 Nonlinear solver
Introduce a common interface for solving:
\[
R(z)=0.
\]

Possible implementations:
Nonlinear method	Application
Newton	General nonlinear stiff systems
Modified Newton / chord	Reuse an existing Jacobian
Fixed-point iteration	Relatively simple implicit problems
Anderson acceleration	Accelerated fixed-point iteration
Quasi-Newton	Approximate Jacobian updates
Newton with line search	Difficult nonlinear systems

The time-stepping algorithm constructs \(R\), but delegates its solution.

This is essentially what Diffrax does through its root finder interface, and what SUNDIALS does through SUNNonlinearSolver.
4.2 Jacobian provider
I would make Jacobian calculation a separate abstraction.

For an ODE,
\[
J_y = \frac{\partial f}{\partial y}.
\]

There are several ways to obtain this:
Method	Advantages	Disadvantages
Analytic Jacobian	Fast, exact up to rounding	User implementation
Forward-mode AD	Effective for relatively few state variables	Can be expensive for large systems
Reverse-mode AD	Effective for relatively few outputs	Materialising the full Jacobian can be expensive
Finite differences	General and relatively simple	Approximation error and additional RHS evaluations
Colored finite differences	Efficient for sparse Jacobians	Requires sparsity information
Matrix-free JVP	Avoids constructing the matrix	Requires iterative linear solvers

I would support all of these through something like:
JacobianProvider:
    evaluate(t, y, p) -> Jacobian
    jvp(t, y, p, v)   -> Jv
    vjp(t, y, p, v)   -> Jᵀv


Not every implementation needs to provide every operation. The solver should request only what it requires.

Crucially, I would distinguish three independent properties:

1. How is the Jacobian obtained?

Analytic, AD, finite differences, matrix-free products.

2. How is the Jacobian represented?

Dense matrix, sparse matrix, banded matrix, structured operator, matrix-free operator.

3. How often is it updated?

Per Newton iteration, per stage, per step, or reused over several steps.

The third property is particularly important.

For example, Diffrax explicitly distinguishes Jacobian calculation for every DIRK stage from calculation once per step for SDIRK and ESDIRK methods.
Diffrax


I would expose the update policy independently of the Jacobian implementation.
4.3 Linear solver and preconditioner
The nonlinear solver should not know how the underlying linear system is solved.

Introduce:
LinearSolver:
    factorize(A)
    solve(b)
    solve_transpose(b)


Conceptually, possible backends are:
Class	Examples
Dense direct	LU, Cholesky
Banded direct	Banded LU
Sparse direct	Sparse LU, sparse Cholesky
Iterative	GMRES, BiCGSTAB, CG
Matrix-free	Krylov using JVPs
Accelerator	GPU dense/sparse solvers

Preconditioning deserves its own interface:
Preconditioner:
    setup(A, t, y, p)
    apply(r)
    apply_transpose(r)


The preconditioner may use a much cheaper approximation to the actual Jacobian.

This is an important distinction: the Jacobian used for the Newton iteration and the matrix used for preconditioning do not necessarily need the same accuracy.

SUNDIALS makes this particularly clear through its separation of direct and iterative linear solvers and its user-defined preconditioning interfaces.
Documentation for SUNDIALS documentation+1

4.4 The missing piece: method-specific Newton matrix construction
One thing I would not abstract away is the construction of the actual Newton matrix.

Different numerical methods require different linear systems.

For example, BDF for an explicit-form ODE gives a system involving:
\[
W = I-\gamma J_y.
\]

For a mass-matrix system, the corresponding matrix has the form:
\[
W = M-\gamma J_y.
\]

For a fully implicit DAE,
\[
F(t,y,\dot y)=0,
\]

the linearisation involves:
\[
W = F_y+c_j F_{\dot y},
\]

where \(c_j\) is determined by the time discretisation.

And for an implicit RK method, the Newton system initially involves a coupled block matrix:
\[
W = I_s\otimes I - h A\otimes J_y,
\]

where \(A\) is the Butcher matrix and \(s\) is the number of stages.

This last case is exactly where Radau's transformations become useful.

I would therefore have the time-stepping method construct a Newton operator from the available Jacobian information. The nonlinear solver consumes that operator, and the linear solver handles its actual solution.

This prevents the common mistake of designing the Jacobian abstraction around BDF's particular \(I-\gamma J\) formulation.

5. Forward and backward sensitivities
I would make sensitivity analysis a separate subsystem, but not one that is disconnected from the integrator.

There are four particularly important approaches.
Approach	Principle	Typical use
Forward sensitivity	Integrate derivatives alongside the original solution	Many outputs, relatively few parameters
Discrete adjoint	Differentiate the numerical integration algorithm backwards	Gradients of scalar objectives
Continuous adjoint	Integrate the adjoint differential equations backwards	Continuous optimal control and inverse problems
Implicit differentiation	Apply the implicit function theorem to a solution or root	Steady states and equilibrium calculations

5.1 Forward sensitivities
For
\[
\dot y=f(t,y,p),
\]

the sensitivity matrix
\[
S=\frac{\partial y}{\partial p}
\]

satisfies:
\[
\dot S=J_y S+J_p.
\]

This can be implemented by augmenting the original state:
\[
\tilde y =
\begin{bmatrix}
y\\
\operatorname{vec}(S)
\end{bmatrix}.
\]

The advantage of having a dedicated sensitivity implementation, rather than always augmenting the system naively, is that implicit solvers can reuse the original Jacobian and Newton matrix.

CVODES explicitly exploits this: the original system and forward sensitivity systems share the same iteration matrix when using Newton iteration.
Documentation for SUNDIALS documentation


I'd support both:
- Generic augmented-system integration.
- Solver-aware sensitivity integration with shared numerical infrastructure.
5.2 Discrete adjoints
This is particularly interesting when using an AD framework.

Instead of differentiating the continuous ODE, differentiate the actual sequence of numerical operations:
\[
y_{n+1}=\Phi_n(y_n,p).
\]

The backward pass propagates through the discrete maps:
\[
\lambda_n =
\left(\frac{\partial \Phi_n}{\partial y_n}\right)^T
\lambda_{n+1}.
\]

You need a way to differentiate each numerical step, including its nonlinear solve if applicable.

I would expose a solver-level reverse-mode interface so that implementations can provide specialised VJPs rather than relying exclusively on differentiating every low-level operation.

Checkpointing is also essential for large problems. Diffrax's RecursiveCheckpointAdjoint uses binomial checkpointing and is its recommended default for reverse-mode differentiation through the numerical solution.
Diffrax

5.3 Continuous adjoints
These require a separate backward integration problem.

They are conceptually independent of the forward integration algorithm, although they need access to the forward trajectory, typically through dense interpolation or checkpointing.

One caveat: continuous adjoints and discrete adjoints do not generally produce identical gradients. Diffrax explicitly warns that its backsolve adjoint can produce approximate gradients and recommends checkpointed discrete differentiation in most cases.
Diffrax

5.4 Implicit differentiation
This is useful for problems where the result is defined by a root:
\[
R(z,p)=0.
\]

Differentiating gives:
\[
\frac{\partial z}{\partial p}
=
-
\left(\frac{\partial R}{\partial z}\right)^{-1}
\frac{\partial R}{\partial p}.
\]

There is no need to differentiate the iterations used to find the root. Instead, you solve a linear system involving the derivative of the converged residual.

This is especially relevant for steady-state calculations.

My architectural recommendation: Provide a general differentiation interface supporting JVPs and VJPs for the RHS and solver operations. Then implement forward, discrete-adjoint, continuous-adjoint and implicit-differentiation strategies on top of it.

For an ODE optimal experiment design framework, I would particularly prioritise forward sensitivities and efficient Jacobian access, because many information-matrix calculations require the full parameter sensitivity matrix. Adjoint methods become especially valuable when the number of parameters is large and only a relatively small number of scalar objectives are required.

One additional requirement for hybrid models: sensitivities through events need explicit treatment of event-time derivatives and state jumps. Ordinary smooth-ODE sensitivity machinery should not be assumed to handle these automatically.

6. GPU compatibility: an architectural issue, not just an array issue
I would make GPU compatibility a foundational design requirement.

There are three different things to consider:

1. Vector and array operations

All state operations must work with device-resident arrays. This includes linear combinations of RK stages, error calculations, norms and copying.

2. Execution control

A conventional C solver can keep the integration loop on the CPU and execute its RHS and linear algebra on the GPU.

SUNDIALS actually uses this model: control logic stays on the CPU while simulation data resides in the device memory space. Its GPU infrastructure includes CUDA, HIP, SYCL, Kokkos and other backends, with compatible vector, matrix and linear solver implementations. User-supplied functions must operate on device-resident data to avoid expensive transfers.
Documentation for SUNDIALS documentation+1


This is viable, but repeated CPU/GPU synchronisation can become expensive.

For an architecture based on JAX or another compiled accelerator runtime, I would prefer to compile the entire integration loop, including step acceptance and rejection, wherever possible. This also explains why Diffrax has to accommodate statically shaped execution and maximum-step buffers.
Diffrax


3. Linear algebra

This is where implicit methods become particularly challenging.

You need:
- GPU-compatible Jacobian assembly or matrix-free products.
- GPU factorisation and triangular solves.
- GPU-compatible Krylov solvers.
- GPU-compatible preconditioners.
Supporting GPU arrays while still running the nonlinear linear algebra on the CPU is not meaningful GPU support for a large stiff system.

There are also two distinct GPU workloads:
Workload	Main consideration
Many independent small ODEs	Batch/vectorised integration
One large ODE or DAE	Parallel RHS evaluations and linear algebra

The first is often a more straightforward way to exploit GPUs. The second requires much more attention to the linear solver and memory layout.

I would consequently expose three backend abstractions, rather than one generic ArrayBackend:
StateBackend:
    vector operations
    reductions
    memory allocation

ExecutionBackend:
    CPU loops
    parallel loops
    GPU kernels
    compiled control flow

LinearAlgebraBackend:
    matrix operations
    factorisation
    iterative solvers
    preconditioners


They can share an implementation, but should be independently replaceable.

7. Other features worth planning from the beginning
The solver algorithm is only part of a production-quality differential equation library. Comparing the feature sets of these libraries gives a useful checklist.
Feature	Diffrax	SciML	SUNDIALS
Fixed/adaptive integration	Yes	Yes	Yes
P/PI/PID controllers	Yes	Yes	Method-specific
Variable-order multistep	Limited selection	Yes	Yes
Dense output	Yes	Yes	Yes
Event detection / rootfinding	Yes	Yes	Yes
State-changing callbacks	Different event model	Yes	Primarily rootfinding callbacks
Time stops / scheduled output	Yes	Yes	Yes
Mass-matrix ODEs	Yes, solver-dependent	Yes	Yes
General residual DAEs	Solver-dependent	Yes	Yes
Consistent DAE initialisation	Limited/general solver-dependent	Yes	Yes
Forward sensitivities	Via differentiation	Yes	Yes
Adjoint sensitivities	Yes	Yes	Yes
Quadrature integration	Through augmented systems	Yes	Yes
Inequality constraints	Solver-dependent	Yes	Yes
GPU execution	Via JAX	Backend-dependent	Dedicated modules
Stochastic equations	Yes	Yes	Not its primary scope

Some of these distinctions are important.
7.1 Dense output, events and callbacks
I would treat dense output as a first-class part of the solver contract.

You need it for:
- Evaluating solutions at arbitrary times.
- Rootfinding within an accepted step.
- Adjoint calculations requiring intermediate forward states.
- Saving observations at arbitrary measurement times.
There should be a distinction between:
- saveat(t): evaluate the solution at a requested time using interpolation.
- tstop(t): require the integrator to reach a particular time exactly.
SciML explicitly distinguishes these two operations.
OrdinaryDiffEq.jl


I would also design an event/callback system with two capabilities:
1. Continuous conditions: Monitor a scalar function \(g(t,y)\), detect zero crossings and locate the event time.
2. Discrete effects: Modify the state, parameters or integration configuration when an event occurs.
The second is important for hybrid systems.

After changing a state, previously computed solver information may no longer be valid. For example, FSAL methods must invalidate their cached RHS evaluation after a discontinuity. Diffrax explicitly passes this information to the solver through made_jump.
Diffrax+1

7.2 DAEs and consistent initial conditions
I would support DAEs in the problem representation from relatively early on.

Rather than only supporting:
\[
\dot y=f(t,y),
\]

also support the general residual formulation:
\[
F(t,y,\dot y)=0.
\]

This distinction matters because a singular mass matrix cannot simply be inverted to obtain an explicit ODE.

For a DAE, both \(y_0\) and \(\dot y_0\) need to satisfy the initial residual. IDA provides algorithms for calculating consistent initial conditions for certain index-one systems, including systems where the initial algebraic variables are not known.
Documentation for SUNDIALS documentation


I would introduce:
Problem:
    ODEProblem
    MassMatrixProblem
    DAEProblem
    SplitProblem


They can share much of their numerical infrastructure, but their mathematical representations should remain distinct.
7.3 Quadrature and integral observables
Another feature that is particularly useful in scientific modelling is quadrature integration:
\[
\dot q = g(t,y,p).
\]

This calculates integrals such as:
\[
Q(T)=\int_{t_0}^{T}g(t,y(t),p)\,\mathrm dt.
\]

Examples include cumulative production, integrated fluxes, costs and objective functions.

I would treat quadratures as an optional augmented subsystem, with independent error control where appropriate.

SUNDIALS supports ordinary quadratures, forward-sensitivity-dependent quadratures and quadratures in adjoint calculations.
Documentation for SUNDIALS documentation+1

7.4 Constraints and solver diagnostics
I would also plan for:
- Positivity and non-negativity constraints.
- User-defined domains and invalid-state detection.
- Minimum and maximum step sizes.
- Maximum nonlinear iterations and convergence failures.
- Stability-limit detection for stiff methods.
- Integration statistics and numerical failure reporting.
SUNDIALS, for example, includes inequality constraints, rootfinding and stability-limit detection in its integration infrastructure.
Documentation for SUNDIALS documentation+1


For diagnostics, standardise at least:
Statistic	Meaning
n_steps	Accepted steps
n_rejected	Rejected steps
n_rhs	RHS evaluations
n_jac	Jacobian evaluations
n_lu	Matrix factorizations
n_linear_iterations	Krylov iterations
n_nonlinear_iterations	Nonlinear iterations
n_events	Triggered events

These are useful not only for users but also for benchmarking and algorithm selection.

8. My recommended implementation strategy
I would avoid two extremes:
- Implementing one enormous generic solver with abstractions for every possible numerical method.
- Implementing every algorithm as an independent, self-contained routine.
Instead, I would build a small common runtime, reusable numerical backends and specialised stepper implementations.

Here is how I would prioritise the development.
Proposed development roadmap
1. Phase 1: Common integration architecture
   Foundation
   - Problem and state interfaces
   - Integrator state and lifecycle
   - init, attempt_step, interpolate
   - Fixed-step and adaptive control
   - P / PI / PID controllers
   - Error norms and tolerances
   - Dense output, saveat, tstop and events
   - Explicit RK engine, including low-storage optimisations
2. Phase 2: Implicit numerical backend
   - Nonlinear solver interface
   - Jacobian providers: analytic, AD, FD and JVP
   - Jacobian reuse policies
   - Newton matrix construction
   - Dense and sparse direct solvers
   - Krylov methods and preconditioning
   - DIRK / SDIRK / ESDIRK
   - Rosenbrock methods
3. Phase 3: Advanced integration methods
   - BDF and Adams multistep methods
   - Variable-order and method-specific adaptation
   - Fully implicit Runge-Kutta
   - Radau-specific optimisations
   - General residual DAE support
   - Consistent initial conditions
   - IMEX integration
4. Phase 4: Differentiation
   - Forward sensitivity equations
   - Parameter JVPs and VJPs
   - Discrete adjoints
   - Checkpointing
   - Continuous adjoints
   - Implicit differentiation
   - Hybrid-event sensitivities
5. Phase 5: Execution backends and specialisations
   - GPU state and execution backends
   - GPU linear algebra and preconditioners
   - Batched integration
   - Multirate methods
   - Symplectic and exponential methods
   - Stochastic differential equations

I would implement the backend interfaces in Phase 1, even though their advanced GPU and distributed implementations come later.
9. A few important design decisions
There are several things I would be particularly careful about.

1. Keep the hot loop statically specialised.

The public API can be highly modular, but avoid dynamic dispatch between individual RK stages or nonlinear iterations. Resolve the solver configuration and construct the appropriate specialised implementation during initialisation.

This is particularly important for C++, Rust, Julia and accelerator compilation.

2. Don't require an explicit Jacobian.

Your Jacobian representation should support matrix-free operators. Otherwise, you will make large sparse systems and GPU-based Krylov solvers unnecessarily difficult.

3. Don't force every implicit solver through the same nonlinear algorithm.

Support generic Newton solvers, but allow a numerical method to provide a specialised nonlinear solution strategy. Radau is a prime example.

4. Keep method history, linearisation caches and controller state independent.

They have different lifetimes and different rules for reuse following rejected steps, parameter changes and events.

5. Make the model representation richer than an RHS function.

Represent derivatives, sparsity, mass matrices, parameter derivatives, split terms and algebraic residuals explicitly. This will pay off considerably when implementing sensitivities and OED.

10. Final assessment
I think your proposed approach is very feasible.

There is actually a fairly compelling synthesis of the architectures:
Architectural decision	What I would borrow
Overall integration interface	Diffrax
Stepper/controller separation	Diffrax + SciML v7
Solver families and specialised caches	SciML
Vector/matrix/linear/nonlinear solver abstraction	SUNDIALS
Jacobian and operator representations	SciML + SUNDIALS
Adjoint and checkpointing architecture	Diffrax + CVODES
Specialised implicit solver kernels	Hairer

The most important principle is:

Unify the numerical infrastructure, not the numerical algorithms.

You can absolutely have one integration loop, one step-result contract, one event system, one output system, one sensitivity framework and one linear algebra backend.

But you should expect separate implementations for:
- Explicit RK.
- DIRK/ESDIRK.
- Fully implicit RK / Radau.
- Rosenbrock.
- Multistep methods.
- IMEX and multirate methods.
That is not a failure of abstraction. It is the natural consequence of genuinely different numerical structures.

For your own implementation, I would start by studying the Diffrax AbstractSolver interface alongside SUNDIALS' SUNLinearSolver and SUNNonlinearSolver interfaces. Together, they provide an excellent starting point for a modular solver architecture without requiring you to copy either library's complete design.

The one thing I would resist is prematurely turning the entire numerical stack into interchangeable runtime plugins. Make components replaceable at the API level, but allow the compiler to specialise and fuse them into highly optimised solver kernels.
