# jxl-encoder-simd

[![crates.io](https://img.shields.io/crates/v/jxl-encoder-simd.svg)](https://crates.io/crates/jxl-encoder-simd)
[![docs.rs](https://docs.rs/jxl-encoder-simd/badge.svg)](https://docs.rs/jxl-encoder-simd)
[![MSRV](https://img.shields.io/badge/MSRV-1.93-52525b.svg)](https://github.com/imazen/jxl-encoder/blob/main/Cargo.toml)

SIMD-accelerated primitives for [jxl-encoder](https://crates.io/crates/jxl-encoder).
Internal crate — most users want `jxl-encoder` directly.

`#![no_std]`, `#![forbid(unsafe_code)]`. Dispatches x86-64 (AVX2 + FMA, opt-in
AVX-512), aarch64 (NEON), wasm32 (SIMD128), and scalar fallbacks at runtime via
[archmage](https://crates.io/crates/archmage) and `magetypes`.

## Public API contract (0.4.0+)

Every supported root export takes ordinary slices/arrays — no `archmage` tokens
or `magetypes` vectors cross the public boundary. Callers use either the
runtime-dispatched functions or the explicit `*_scalar` reference kernels.
`#[doc(hidden)]` benchmark hooks (`bench_cbrt`, `bench_neon`) are internal and
subject to change.

## Kernels

Forward DCTs (4 to 64) and inverse DCTs (16 to 64), quantization and
dequantization, XYB color transform, gaborish pre-filter, edge-preserving filter
(EPF), adaptive quantization masking, chroma-from-luma, noise, entropy
estimation, and pixel-domain loss.

## License

Dual-licensed:
[AGPL-3.0-only](https://github.com/imazen/jxl-encoder/blob/main/LICENSE-AGPL3)
or
[commercial](https://github.com/imazen/jxl-encoder/blob/main/LICENSE-COMMERCIAL)
(permissive commercial licenses from $1+ for startups at
[imazen.io/pricing](https://www.imazen.io/pricing)).

Upstream code from [libjxl/libjxl](https://github.com/libjxl/libjxl) and
`moxcms` (`awxkee/moxcms`, copyright (c) Radzivon Bartoshyk) are BSD-3-Clause
(`LICENSE-BSD3-THIRD-PARTY`). Our additions are dual-licensed under the terms
above.
