# Batches, SIMD and GPU

Decided: D10, D11, D12, D14. Open: O8, O11.

| Workload | Default | Notes |
|---|---|---|
| Many small problems | **per-trajectory**: each lane has its own t, h, accept/reject; one GPU thread (or SIMD lane) per problem, model inlined (static linkage) | results equal the serial solve, so tests compare with serial runs |
| Homogeneous batch, implicit | **lockstep** opt-in: shared h from the batch-max error | enables batched LU / batched GEMM |
| One large problem | device-resident state, parallel RHS, vendor sparse/dense or Krylov solvers | control loop may stay on the host (SUNDIALS model) or move into a kernel |

- Layout: SoA for batches; finished lanes are masked or compacted (efficient-algorithms
  `ode-*-ensemble` experiments are the starting point).
- Targets: CUDA C restricted to a HIP-portable subset; Rust nvptx64 (rust-cuda); Mojo native GPU
  (NVIDIA + AMD); **WebGPU f32** batch path (WGSL has no f64) for mxlweb-core.
- Memory: per-thread workspace from the caller arena (D14); no device allocation in the loop.

## Open
- O8 threading model on CPU (who owns threads, reentrancy).
- O11 which methods/tolerances are meaningful in f32.
