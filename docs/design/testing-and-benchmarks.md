# Testing and benchmarks

Decided: D3, D18. Open: O9.

## Correctness (R2)
- **Problems + references:** numerics-test-db (`~/git/webassembly-dsl/numerics-test-db`, categories
  `ode`, `dae`, `dde`, `differentiation`) is canonical, pinned by commit in `spec/`. Problems found
  missing while scanning SciML, diffrax, SUNDIALS and the Hairer drivers are added there first.
- **Reference codes' own tests**, ported as today (`tests/test_*.c` names the origin of each check).
- **Properties:** convergence order, tolerance proportionality, exact integration of polynomials,
  mirrored problems, A/L-stability sweeps, invariants for RKN/symplectic.

## Faithful mode (D3)
- For each reference solver (Hairer DOPRI5/DOP853/RADAU5/RODAS/SEULEX/…, CVODE/IDA/ARKODE,
  LSODA, …) a faithful configuration reproduces the reference algorithm: same accepted/rejected
  step sequence and RHS/Jacobian/LU counts on golden problems. Goldens are produced by the oracle
  builds (gfortran Hairer, `c/` here, SUNDIALS) and compared like SUNDIALS' testRunner (FMA/libm-tolerant).
- Wall time of the faithful configuration ≤ the reference's.

## Work-precision (D3)
- Tuned defaults must dominate the reference's work-precision curve on the benchmark set
  (SciMLBenchmarks problems + biology models from mxl-models).
- Every benchmark runs with a time limit and a memory limit. Errors are reported as relative errors
  with the metric stated.

## Open
- O9 cross-language reproducibility target (bitwise vs tolerance-level).
