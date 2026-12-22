# <img src="https://raw.githubusercontent.com/imazen/jxl-encoder/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> jxl-encoder

<!-- crates.io:skip-start -->
[![crates.io](https://img.shields.io/crates/v/jxl-encoder?style=flat-square)](https://crates.io/crates/jxl-encoder)
[![docs.rs](https://img.shields.io/docsrs/jxl-encoder/latest?style=flat-square)](https://docs.rs/jxl-encoder/latest/jxl_encoder/)
[![MSRV](https://img.shields.io/badge/MSRV-1.93-52525b?style=flat-square)](https://github.com/imazen/jxl-encoder/blob/main/Cargo.toml)
[![codecov](https://img.shields.io/codecov/c/github/imazen/jxl-encoder/main?style=flat-square)](https://codecov.io/gh/imazen/jxl-encoder)
[![lib.rs](https://img.shields.io/badge/lib.rs-jxl--encoder-brightgreen?style=flat-square)](https://lib.rs/crates/jxl-encoder)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/jxl-encoder-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/jxl-encoder-light.svg">
    <img alt="Imazen-Supported jxl-encoder spec plate" src="https://www.imazen.io/badges/jxl-encoder.svg">
  </picture>
</a>

Pure-Rust [JPEG XL](https://jpeg.org/jpegxl/) encoder for lossy (VarDCT) and
lossless (Modular) images, built on the foundation of
[libjxl](https://github.com/libjxl/libjxl). `#![forbid(unsafe_code)]`,
`no_std + alloc` capable (disable default features; `std` adds `Write` sinks),
and verified against three independent decoders
([jxl-rs](https://github.com/libjxl/jxl-rs),
[jxl-oxide](https://github.com/tirr-c/jxl-oxide), and libjxl `djxl`).

## Quick start

```sh
cargo add jxl-encoder
```

```rust
use jxl_encoder::{LosslessConfig, LossyConfig, PixelLayout};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (8, 8);
    let pixels = [64u8, 128, 192].repeat((width * height) as usize);

    let lossy = LossyConfig::new(1.0).encode(&pixels, width, height, PixelLayout::Rgb8)?;
    std::fs::write("lossy.jxl", lossy)?;

    let lossless = LosslessConfig::new().encode(&pixels, width, height, PixelLayout::Rgb8)?;
    std::fs::write("lossless.jxl", lossless)?;
    Ok(())
}
```

Multicore encoding is on by default. Both configs accept `.with_threads(1)`
for a single worker. At efforts 1–7, lossless encoding can use per-group trees
with multiple workers, so file sizes can differ while pixels stay exact.

The default features are `std`, `butteraugli-loop`, `learned-admission`,
`parallel`, and `parallel-tree-learning`. MSRV is Rust 1.93.

## Quality (distance) and effort

**Distance** is a Butteraugli perceptual error budget (`0.0 < distance <= 25.0`,
lower = higher quality and larger files). **`1.0`** is the visually-lossless
anchor (matching libjxl's default); use `0.5` for near-transparent quality or
`2.0`–`4.0` for smaller files. Use `LosslessConfig` for exact reconstruction.

**Effort** (`1..=13`, default **`7`**) trades encode time for compression:
`1..=10` tracks libjxl's `kFalcon..=kGlacier` ladder (e9 enables Viterbi LZ77
and 4 Butteraugli iterations), and `11..=13` adds extended search budgets
(`LossyTuning::AdaptiveRdo` for still-image VarDCT at e12–e13, and whole-frame
modular configuration search for lossless).

```rust
use jxl_encoder::{LosslessConfig, LossyConfig, PixelLayout};

let high_effort = LossyConfig::new(1.0)
    .with_effort(9)
    .encode(&pixels, width, height, PixelLayout::Rgb8)?;

let fast_lossless = LosslessConfig::new()
    .with_effort(3)
    .encode(&pixels, width, height, PixelLayout::Rgb8)?;
```

## Perceptual RDO, progressive saliency & Python

- **Pluggable perceptual loops (`psy-loop`):** Attach any
  [zenpsy-api](https://crates.io/crates/zenpsy-api) metric (such as `butteraugli`,
  `fast-ssim2`, `cvvdp`, or a custom scorer) via `EncodeRequest::with_psy_metric`
  to steer VarDCT quantization, or plug a `PreparePatchSession` metric into
  Role-5 `AdaptiveRdo` polish with `PsyJudgeConfig`.
- **Adaptive RDO (`adaptive-rdo`, `adaptive-rdo-cvvdp`):** Closed-loop VarDCT
  rate–distortion search (`LossyTuning::AdaptiveRdo`) with optional CVVDP veto.
- **Saliency-prioritized progressive JXL (`saliency`):** `SalienceProgressiveConfig`
  front-loads salient regions in progressive VarDCT scans using a caller-supplied
  map or the optional pure-Rust `zensally` / `zensally-micro` detector.
- **Rate control (`rate-control`):** `EncodeRequest::with_rate_control` iterates
  toward a distance or quality target while preserving source color, metadata,
  and limits ([contract](https://github.com/imazen/jxl-encoder/blob/main/docs/RATE_CONTROL_CONTRACT.md)).
- **Native `zencodec` jobs & JPEG targeting (`zencodec`, `jpeg-lossy`):**
  `codec::JxlEncoderConfig` / `codec::JxlEncodeJob` provide still, declared-row,
  and bounded animation jobs with typed `At<JxlJobError>` causes, checked
  settings, operating-point evidence, and complete file-size targeting
  (`SizeTargetOutcome`); `jpeg-lossy` owns closed-loop JPEG→JXL quality-target
  search.
- **Python bindings:** [python/jxl-encoder-py](https://github.com/imazen/jxl-encoder/tree/main/python/jxl-encoder-py)
  accepts NumPy, PyTorch, Pillow, and `zenpixels` frames and supports PyTorch or
  `zenpsy` metrics in the VarDCT quantization loop.

## Cancellation, resource limits & errors

Encodes are cooperatively cancellable via `EncodeRequest::with_stop(&dyn Stop)`
(re-exported from [`enough`](https://crates.io/crates/enough); pair with
[`almost-enough`](https://crates.io/crates/almost-enough) `Stopper` for
cross-thread or timeout cancellation). Checkpoints include baseline DC/AC ANS
histogram clustering and pair-merge refinement (`≤12.4 ms` 1T / `≤8.1 ms` 4T
max sampled gap).

`EncodeRequest::resolve()` binds still-image resource admission into a
`ResolvedEncodeJob` before encoding. `EncodeRequest::with_limits(&Limits)` bounds dimensions, pixel counts, loop
iterations, and tracked encoder allocations (defaults: **4 GiB lossy**, **8 GiB
lossless**; use `estimate_peak_memory_bytes` for planning — encoder budgets are
not OS RSS caps). Errors return `Result<Vec<u8>, whereat::At<EncodeError>>`
with `#[non_exhaustive]` `EncodeError` variants (`e.error()` borrows the inner
enum).

```rust
use jxl_encoder::{EncodeError, Limits, LossyConfig, PixelLayout, Unstoppable};

let limits = Limits::default().with_max_memory_bytes(512 * 1024 * 1024);
match LossyConfig::new(1.0)
    .encode_request(width, height, PixelLayout::Rgb8)
    .with_limits(&limits)
    .with_stop(&Unstoppable)
    .encode(&pixels)
{
    Ok(_jxl) => {}
    Err(e) => match e.error() {
        EncodeError::Cancelled => {}
        EncodeError::LimitExceeded { message } => eprintln!("limit: {message}"),
        EncodeError::Oom(_) => eprintln!("out of memory"),
        other => eprintln!("encode failed: {other:?}"),
    },
}
```

## Pixel layouts & HDR

All 26 `PixelLayout` variants are accepted directly (8/16-bit integer, f16/f32
linear, PQ, HLG, BT.709, grayscale/alpha, and CMYK8/16):

`Rgb8`, `Rgba8`, `Bgr8`, `Bgra8`, `Gray8`, `GrayAlpha8`, `Rgb16`, `Rgba16`,
`Gray16`, `GrayAlpha16`, `RgbLinearF32`, `RgbaLinearF32`, `GrayLinearF32`,
`GrayAlphaLinearF32`, `RgbLinearF16`, `RgbaLinearF16`, `GrayLinearF16`,
`GrayAlphaLinearF16`, `RgbPqF32`, `RgbaPqF32`, `RgbHlgF32`, `RgbaHlgF32`,
`RgbBt709F32`, `RgbaBt709F32`, `Cmyk8`, `Cmyk16`.

| HDR / Color Capability | Entry point |
|---|---|
| PQ / HLG / BT.709 f32 input | Pass `RgbPqF32`, `RgbHlgF32`, or `RgbBt709F32`; transfer is inverted before XYB. |
| BT.2100 colour encoding | `ColorEncoding::bt2100_pq()` / `bt2100_hlg()` via `with_color_encoding`. |
| Luminance metadata | `with_intensity_target(nits)` and `with_min_nits(nits)`. |
| Ultra HDR gain maps (`hdr-gainmap`) | `HdrFromSdrRequest` / `GainMapBundle` (`jhgm` box, ISO 21496-1 via `zenmeta`). |
| HDR perceptual loop | `with_hdr_loss(HdrLoss::Auto)` disables implicit SDR refinement on PQ/HLG; `HdrLoss::Butteraugli` opts in. |

## Feature coverage vs libjxl

All 19 VarDCT AC strategies that libjxl evaluates through e9 (DCT8 through
DCT64x64, DCT2x2/4x4/4x8, AFV0–3, IDENTITY) are implemented and enabled, along
with ANS & Huffman entropy coding, adaptive quantization, pixel-domain loss,
per-tile CfL, gaborish, EPF, patches, splines, dots, noise/photon-noise
synthesis, progressive VarDCT, lossless modular (all 42 RCTs, MA tree learning,
weighted predictor, palette, squeeze, LZ77 RLE/greedy/Viterbi), animation,
EXIF/XMP/ICC containers (with optional `brotli-metadata`), and byte-exact JPEG
transcode (`jpeg-reencoding`).

| Area | Honest current gap vs `cjxl` |
|---|---|
| Encode wall time | `cjxl` is faster on most workloads, especially multi-threaded (see benchmarks below). |
| Streaming memory | Row-input APIs release submitted chunks, but the encoder buffers the full frame; use `estimate_peak_memory_bytes`. |
| `decoding_speed_tier` | Individual gating knobs approximate the major tiers rather than a single preset knob. |
| Lossy alpha | Alpha defaults to lossless modular; opt into lossy alpha via `with_alpha_distance`. |

## Benchmarks & when to reach for `cjxl`

`cjxl` (libjxl) is a mature C++ reference encoder; every comparison in this repo
traces to committed data in
[`benchmarks/README.md`](https://github.com/imazen/jxl-encoder/blob/main/benchmarks/README.md).
In our June 2026 280-cell Pareto board against libjxl v0.12.0 (CI now validates
against [libjxl v0.13.0](https://github.com/libjxl/libjxl/releases/tag/v0.13.0)),
`jxl-encoder` led on 8-bit lossless graphics/photos at e5–e7 (mean −2.4% to
−10.7% bytes) and a solid share of SDR lossy, while `cjxl` dominated HDR
smooth-gradient lossy and won 39/40 quiet-box wall-time cells (1.1–2.2× slower
1T lossy, wider at 8T and lossless).

- **Reach for `cjxl`** when multi-threaded encode speed, bounded-memory
  streaming of huge images, or HDR smooth-gradient byte minimum is paramount.
- **Reach for `jxl-encoder`** when you want pure-Rust `#![forbid(unsafe_code)]`,
  no C FFI, `no_std + alloc`, cancellation/memory budgets, strong 8-bit lossless,
  or pluggable `zenpsy-api` / progressive-saliency RDO.

## CLI (`cjxl-rs`)

The CLI lives in `jxl-encoder-cli` (built from git while crates.io remains on
`0.2.0` pending `png` → `zenpng` migration):

```bash
cargo install --git https://github.com/imazen/jxl-encoder jxl-encoder-cli

cjxl-rs input.png output.jxl -d 1.0       # lossy (visually lossless)
cjxl-rs input.png output.jxl --lossless   # lossless
cjxl-rs --help
```

<!-- crates.io:skip-start -->
## Workspace & building

```bash
cargo test --workspace --lib --tests
cargo clippy --workspace --lib --tests -- -D warnings
```

- `jxl-encoder/` — core library (`jxl-encoder` on crates.io)
- `jxl-encoder-simd/` — token-free SIMD primitives (`jxl-encoder-simd` on crates.io)
- `jxl-encoder-macros/` — internal proc-macros (`jxl-encoder-macros` on crates.io)
- `jxl-encoder-cli/` — `cjxl-rs` command-line encoder
- `python/jxl-encoder-py/` — PyO3 Python bindings
<!-- crates.io:skip-end -->

### Production Supply Chain

| Component | Direct dependencies |
|---|---|
| Encoder core | `archmage`, `bytemuck`, `enough`, `hashbrown`, `once_cell`, `thiserror`, `whereat`, `zenpixels-convert`, `jxl-encoder-simd`, `jxl-encoder-macros` |
| Optional features | `brotli`, `butteraugli`, `cvvdp`, `fast-ssim2`, `imgref`, `lcms`, `linear-srgb`, `moxcms`, `postcard`, `rayon`, `rgb`, `serde`, `serde_json`, `sha2`, `zenanalyze`, `zencodec`, `zenjpeg`, `zenjxl-decoder`, `zenmeta`, `zenpixels`, `zenpsy-api`, `zensally`, `zensally-micro`, `zenyuv` |
| SIMD & macros | `archmage`, `magetypes`, `libm` (SIMD); `proc-macro2`, `quote`, `syn` (macros) |
| Python adapter | `jxl-encoder`, `linear-srgb`, `numpy`, `pyo3`, `zenpsy-api` |

## Credits

- **[libjxl](https://github.com/libjxl/libjxl)** (JPEG XL Project Authors,
  BSD-3-Clause) — reference encoder algorithms, quantization weights, cost
  models, and format; [libjxl-tiny](https://github.com/libjxl/libjxl-tiny) was
  the initial porting target.
- **[zune-jpegxl](https://github.com/etemesi254/zune-image/tree/dev/crates/zune-jpegxl)**
  (Caleb Etemesi, MIT/Apache-2.0/Zlib) — initial pure-Rust lossless inspiration.
- **Radzivon Bartoshyk (`awxkee`)** (BSD-3-Clause) — `moxcms` (see
  `LICENSE-BSD3-THIRD-PARTY`).
- **[jxl-rs](https://github.com/libjxl/jxl-rs)** and
  **[jxl-oxide](https://github.com/tirr-c/jxl-oxide)** — independent roundtrip
  validation decoders.
- AI-assisted development (Claude, Codex, Gemini); review critical paths before
  production use.

## License & Support

Dual-licensed:
[AGPL-3.0-only](https://github.com/imazen/jxl-encoder/blob/main/LICENSE-AGPL3)
or
[commercial](https://github.com/imazen/jxl-encoder/blob/main/LICENSE-COMMERCIAL).

I've maintained open-source image software — and the 40+ library ecosystem it
depends on — full-time since 2011. Fifteen years of continual maintenance,
backwards compatibility, support, and security fixes require sustainable
funding without venture capital or rug-pulls.

- **Startup license** — $1 if your company has under $1M revenue and fewer than
  5 employees. [Get a key →](https://www.imazen.io/pricing)
- **Commercial subscription** — Apache-2.0-like terms, no source-sharing
  requirement, sliding scale by company size.
  [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL v3** — free and open; share your source if you distribute.

Upstream code from [libjxl/libjxl](https://github.com/libjxl/libjxl) and
`moxcms` are BSD-3-Clause (`LICENSE-BSD3-THIRD-PARTY`). Our additions are
dual-licensed under the terms above.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · **jxl-encoder** · [zenbitmaps] · [zentiff] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
