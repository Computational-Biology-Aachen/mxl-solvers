# Languages

Decided: D1, D2, D5, D6, D7, D19. Open: O10, O14.

| | C | Rust | Mojo |
|---|---|---|---|
| Role | shipping candidate (wasm, C ABI) | shipping candidate (wasm, C ABI via `extern "C"`) | full implementation, research comparison; no wasm, so it never ships to the browser |
| Specialisation | `static inline` kernels + macro instantiation | generics + traits, monomorphised; const generics for fixed N | compile-time parameters |
| Scalars | f64, f32 (macro) | generic: f32, f64, duals, bigfloat | generic via DType |
| AD adapter | Enzyme (optional) | duals / Enzyme (optional) | duals over SIMD types |
| GPU | CUDA C, HIP-portable subset | nvptx64 (rust-cuda) | native |

- **Generated data only (D6):** tableaux, dense-output and embedded-error coefficients, controller
  constants, error codes, counter names, test problems, goldens, all from `spec/`. Kernels are
  hand-written and idiomatic, and their asm/wasm listings are compared as in
  `~/git/webassembly-dsl/efficient-algorithms`.
- All three implement the full suite (D2). Each language passes the same generated tests and
  faithful goldens.

## Open
- O10 what "done" means in Mojo given no wasm/AD and toolchain churn.
- O14 spec data format (TOML vs JSON + schema) and generator language.
