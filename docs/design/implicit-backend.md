# Implicit backend

Decided: fixed decisions 2, 3; D12, D13. Open: O1, O2, O13.

## Separation

1. **Newton operator, built by the method.** Each family forms its own operator from the available
   Jacobian information: `M − γJ` (BDF, SDIRK, Rosenbrock), `F_y + c_j F_ẏ` (implicit DAE), the
   RADAU5 eigen-transformed real system `(γ/h)M − J` + complex system `((α+iβ)/h)M − J`, the block
   `I ⊗ M − hA ⊗ J` for generic FIRK. The Jacobian abstraction is **not** designed around `I − γJ`.
2. **Jacobian provider.** Three independent axes: *how* it is obtained (analytic, AD adapter, FD,
   coloured FD, JVP-only); *how* it is represented (dense, banded, sparse, operator); *when* it is
   updated (policy, O2).
3. **Nonlinear solver.** Newton, simplified Newton/chord, fixed point, Anderson; families may bypass
   it with a specialised strategy (RADAU5; Rosenbrock has none). Interface shape: O1.
4. **Linear solver + preconditioner.** factorize/solve/solve_transpose; preconditioner setup/apply.
   The preconditioner matrix may be cruder than the Newton matrix.

## Linear-algebra backends (D12)

| Backend | Core (zero-dependency) | Optional adapter |
|---|---|---|
| small dense (n ≲ 32) | unrolled/SIMD LU, fixed-N instantiations | none |
| dense | blocked LU with partial pivoting | LAPACK/BLAS (OpenBLAS, MKL) |
| banded | banded LU | LAPACK `gbtrf` |
| sparse direct | sparse LU (KLU-like, symbolic analysis reused) | SuiteSparse KLU/UMFPACK (LGPL, optional only) |
| iterative | GMRES, FGMRES, BiCGSTAB, (TFQMR?) | vendor GPU Krylov |
| GPU | batched small dense LU in-kernel | cuSOLVER / cuSPARSE |
| faithful | each reference's own (DECSOL / DC_DECSOL, LINPACK-style in LSODA, SUNDIALS dense) | none |

## Open
- O1 nonlinear-solver interface; O2 update-policy representation; O13 colouring ownership.
- Sparse LU: port KLU's algorithm (BSD-licensed parts?) or write from scratch; licence check (O12).
