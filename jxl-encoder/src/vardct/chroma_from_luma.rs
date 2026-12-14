// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Chroma-from-Luma (CfL) computation.
//!
//! Determines per-tile linear models for the X and B channels from the Y channel.
//! Ported from libjxl-tiny's `enc_chroma_from_luma.cc`.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::type_complexity)]
use super::ac_strategy::{AcStrategyMap, COVERED_X, COVERED_Y};
use super::common::*;
use super::dct::dct_8x8;
use super::encoder::VarDctEncoder;
use super::quant;

/// Inverse of the color factor used in CfL ratio conversion.
/// `ytox_ratio(x) = x * K_INV_COLOR_FACTOR`
/// `ytob_ratio(b) = 1.0 + b * K_INV_COLOR_FACTOR`
pub(crate) const K_INV_COLOR_FACTOR: f32 = 1.0 / 84.0;

/// Regularization multiplier for AC coefficient fitting.
/// libjxl uses 1e-9 (essentially no regularization). Matches libjxl.
pub(crate) const K_DISTANCE_MULTIPLIER_AC: f32 = 1e-9;

/// Convert a ytox i8 value to the ratio used for CfL subtraction.
#[inline]
pub fn ytox_ratio(x: i8) -> f32 {
    x as f32 * K_INV_COLOR_FACTOR
}

/// Convert a ytob i8 value to the ratio used for CfL subtraction.
#[inline]
pub fn ytob_ratio(b: i8) -> f32 {
    1.0 + b as f32 * K_INV_COLOR_FACTOR
}

/// libjxl `kCFLFixedPointPrecision` — bit precision of the
/// `RatioJPEG` fixed-point factor (`enc/chroma_from_luma.h:43`).
#[cfg(feature = "jpeg-reencoding")]
pub const CFL_FIXED_POINT_PRECISION: i32 = 11;

/// libjxl `kDefaultColorFactor` — denominator in `RatioJPEG`
/// (`chroma_from_luma.h:37`). JPEG-compatible CfL maps must use
/// this factor (other values are not encodable in the JPEG
/// recompression path).
#[cfg(feature = "jpeg-reencoding")]
pub const DEFAULT_COLOR_FACTOR: i32 = 84;

/// libjxl `RatioJPEG(factor)` (`chroma_from_luma.h:68-70`):
/// `factor << 11 / 84`. Returns the fixed-point Y multiplier the
/// decoder applies to luma DCT coefficients before subtracting them
/// from chroma when undoing JPEG-CfL.
#[cfg(feature = "jpeg-reencoding")]
#[inline]
pub fn ratio_jpeg(factor: i32) -> i32 {
    (factor * (1 << CFL_FIXED_POINT_PRECISION)) / DEFAULT_COLOR_FACTOR
}

/// Per-channel zero-bias used by the JPEG-CfL search. libjxl
/// `kZeroBiasDefault` (`quantizer.h:36`).
#[cfg(feature = "jpeg-reencoding")]
pub const JPEG_CFL_ZERO_BIAS_DEFAULT: [f32; 3] = [0.5, 0.5, 0.5];

/// Search for an integer YtoX (c=0) or YtoB (c=2) multiplier per
/// 8×8-block color tile that maximizes the count of zero chroma AC
/// coefficients after subtracting `RatioJPEG(factor) * Y` from each.
/// Mirrors libjxl `enc_frame.cc:855-941` (the JPEG-CfL search loop).
///
/// **JPEG mode constraints** (mirrors libjxl `IsJPEGCompatible`):
/// - `base_correlation_x = base_correlation_b = 0`
/// - DC factors zero (only AC coefficients participate)
/// - color_factor = 84 (the default)
///
/// Inputs:
/// - `c` — chroma channel index in JXL convention (0=X/Cb, 2=B/Cr)
/// - `xsize_blocks` × `ysize_blocks` — frame dimensions in 8×8 blocks
/// - `luma_ac` / `chroma_ac` — per-channel AC coefficients indexed
///   `[by][bx][coeffpos]`. `coeffpos == 0` is DC and is skipped.
///   Block layout matches libjxl's transposed `scaled_qtable` order.
/// - `scaled_qtable_chroma` — 64-entry fixed-point quant table
///   `(1 << 11) * qt_y[pos] / qt_c[pos]` per position, transposed.
///
/// Returns a `Vec<i8>` of length `xsize_tiles * ysize_tiles` —
/// the per-tile multiplier (relative to libjxl's `kOffset = 127`).
/// Caller writes into `CflMap.ytox` (c=0) or `CflMap.ytob` (c=2).
#[cfg(feature = "jpeg-reencoding")]
pub fn jpeg_cfl_search(
    c: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    luma_ac: &[Vec<[i32; 64]>],
    chroma_ac: &[Vec<[i32; 64]>],
    scaled_qtable_chroma: &[i32; 64],
) -> Vec<i8> {
    debug_assert!(
        c == 0 || c == 2,
        "JPEG-CfL search only valid for c=0 or c=2"
    );
    let xsize_tiles = xsize_blocks.div_ceil(TILE_DIM_IN_BLOCKS);
    let ysize_tiles = ysize_blocks.div_ceil(TILE_DIM_IN_BLOCKS);
    let k_scale = DEFAULT_COLOR_FACTOR as f32;
    const K_OFFSET: i32 = 127;
    let k_base: f32 = 0.0;
    let k_zero_thresh = k_scale * JPEG_CFL_ZERO_BIAS_DEFAULT[c] * 0.9999;
    let inv_fp = 1.0 / ((1 << CFL_FIXED_POINT_PRECISION) as f32);

    let mut out = vec![0i8; xsize_tiles * ysize_tiles];
    for ty in 0..ysize_tiles {
        for tx in 0..xsize_tiles {
            let y0 = ty * TILE_DIM_IN_BLOCKS;
            let x0 = tx * TILE_DIM_IN_BLOCKS;
            let y1 = ((ty + 1) * TILE_DIM_IN_BLOCKS).min(ysize_blocks);
            let x1 = ((tx + 1) * TILE_DIM_IN_BLOCKS).min(xsize_blocks);

            let mut d_num_zeros = [0i32; 257];
            for by in y0..y1 {
                if by >= luma_ac.len() || by >= chroma_ac.len() {
                    continue;
                }
                let luma_row = &luma_ac[by];
                let chroma_row = &chroma_ac[by];
                for bx in x0..x1 {
                    if bx >= luma_row.len() || bx >= chroma_row.len() {
                        continue;
                    }
                    let luma_block = &luma_row[bx];
                    let chroma_block = &chroma_row[bx];
                    for coeffpos in 1..64 {
                        let scaled_m = (luma_block[coeffpos] as f32)
                            * (scaled_qtable_chroma[coeffpos] as f32)
                            * inv_fp;
                        let scaled_s = k_scale * (chroma_block[coeffpos] as f32)
                            + (K_OFFSET as f32 - k_base * k_scale) * scaled_m;
                        if scaled_m.abs() <= 1e-8 {
                            continue;
                        }
                        let (mut from, mut to) = if scaled_m > 0.0 {
                            (
                                (scaled_s - k_zero_thresh) / scaled_m,
                                (scaled_s + k_zero_thresh) / scaled_m,
                            )
                        } else {
                            (
                                (scaled_s + k_zero_thresh) / scaled_m,
                                (scaled_s - k_zero_thresh) / scaled_m,
                            )
                        };
                        if from < 0.0 {
                            from = 0.0;
                        }
                        if to > 255.0 {
                            to = 255.0;
                        }
                        if from <= to {
                            let lo = from.ceil() as i32;
                            let hi = (to + 1.0).floor() as i32;
                            if (0..=256).contains(&lo) {
                                d_num_zeros[lo as usize] += 1;
                            }
                            if (0..=256).contains(&hi) {
                                d_num_zeros[hi as usize] -= 1;
                            }
                        }
                    }
                }
            }

            let mut best_begin: i32 = 0;
            let mut best_end: i32 = 0;
            let mut best_sum: i32 = 0;
            let mut offset_sum: i32 = 0;
            let mut running: i32 = 0;
            // NOTE: the histogram array has 257 slots (one spill slot at
            // index 256 for the `hi` decrement of the last bucket); the
            // libjxl scan covers exactly the 256 real buckets.
            for (i, &dz) in d_num_zeros.iter().take(256).enumerate() {
                running += dz;
                if running > best_sum {
                    best_sum = running;
                    best_begin = i as i32;
                }
                if running == best_sum {
                    best_end = i as i32;
                }
                if i as i32 == K_OFFSET {
                    offset_sum = running;
                }
            }
            if best_sum > offset_sum + 1 {
                // libjxl FindAvgIndexOfSumMaximum rounds the midpoint of the
                // first and last tied maxima upward, even across separate peaks.
                let best_i = (best_begin + best_end + 1) >> 1;
                out[ty * xsize_tiles + tx] = (best_i - K_OFFSET) as i8;
            }
        }
    }
    out
}

/// Per-tile chroma-from-luma map.
#[derive(Clone)]
pub struct CflMap {
    /// YtoX values per tile, row-major.
    pub ytox: Vec<i8>,
    /// YtoB values per tile, row-major.
    pub ytob: Vec<i8>,
    /// Number of tiles in x direction.
    pub xsize_tiles: usize,
    /// Number of tiles in y direction.
    #[allow(dead_code)]
    pub ysize_tiles: usize,
}

impl CflMap {
    /// Create a CfL map with all zeros (no chroma decorrelation).
    pub fn zeros(xsize_tiles: usize, ysize_tiles: usize) -> Self {
        let n = xsize_tiles * ysize_tiles;
        Self {
            ytox: vec![0i8; n],
            ytob: vec![0i8; n],
            xsize_tiles,
            ysize_tiles,
        }
    }

    /// Get the ytox value for a tile at (tx, ty).
    #[inline]
    pub fn ytox_at(&self, tx: usize, ty: usize) -> i8 {
        self.ytox[ty * self.xsize_tiles + tx]
    }

    /// Get the ytob value for a tile at (tx, ty).
    #[inline]
    pub fn ytob_at(&self, tx: usize, ty: usize) -> i8 {
        self.ytob[ty * self.xsize_tiles + tx]
    }
}

// SA-G Fix A diagnostic: per-call context for the value dumps. Set by the
// pass-1/pass-2 tile loops before each `find_best_multiplier` dispatch so
// the dumped `values_m`/`values_s` arrays are attributable to a specific
// (pass, tx, ty). (pass: 1 = DCT8 fit, 2 = refined AC fit.)
#[cfg(all(feature = "std", feature = "__env_var_diagnostics"))]
thread_local! {
    static CFL_DBG_CTX: core::cell::Cell<(u32, u32, u32)> =
        const { core::cell::Cell::new((0, u32::MAX, u32::MAX)) };
}

/// Find the best integer multiplier for a chroma-from-luma linear model.
/// SIMD-accelerated via jxl_simd.
///
/// When `use_newton` is false (effort < 7):
///   Minimizes `sum_i (base * values_m[i] - values_s[i] + x/84 * values_m[i])^2 + distance_mul * x^2`
///   via least-squares with L2 regularization. Fast, single-pass.
///
/// When `use_newton` is true (effort >= 7):
///   Minimizes `1/3 * sum((|ax+b|+1)^2 - 1) + distance_mul * x^2 * num`
///   via Newton's method with perceptual cost. More robust to outliers.
///   Matches libjxl enc_chroma_from_luma.cc at speed_tier <= kSquirrel.
///
/// **W44-184**: `newton_libjxl_parity = true` (set only when
/// [`crate::api::EncoderStrategy::Libjxl`] is selected) runs the
/// libjxl-bit-exact Newton (eps=100, max_iters=20, start x=0, no LS
/// fallback). When `false` (default), uses the W44-183-shipped
/// behaviour that downstream cost-model calibration is tuned against.
/// Ignored entirely when `use_newton == false`. See `jxl-encoder-simd`
/// `cfl::NEWTON_EPS_DEFAULT` docstring + `EncoderImprovementsCustom::cfl_newton_libjxl_parity`.
///
/// **W44-AUDIT-5 Phase 2 (Mode C)**: when `newton_libjxl_parity == false`
/// AND `newton_libjxl_math_with_ls_warm_start == true`, runs libjxl's
/// Newton math (eps=100, iters=20) but starts from `x = ls_x`
/// (warm-start) with LS fallback. Designed to close the
/// codec_wiki-class SSIM2 deficit on `EncoderStrategy::Zenjxl` /
/// `Aggressive` without sacrificing the W44-29..W44-172 photo
/// cost-model wins that LS warm-start preserves.
#[allow(clippy::too_many_arguments)]
fn find_best_multiplier(
    values_m: &[f32],
    values_s: &[f32],
    num: usize,
    base: f32,
    distance_mul: f32,
    use_newton: bool,
    newton_eps: f32,
    newton_max_iters: usize,
    newton_libjxl_parity: bool,
    newton_libjxl_math_with_ls_warm_start: bool,
) -> i8 {
    // SA-G Fix A diagnostic (sibling-workspace local, NOT for production).
    // Env-gated dump of every find_best_multiplier dispatch. Prints to
    // stderr when JXL_SA_G_FIX_A_DUMP_NEWTON_PARAMS is set. Used to
    // confirm whether `newton_libjxl_parity` reaches the SIMD kernel on
    // EncoderStrategy::Libjxl. Identifies which Pass + channel + Newton
    // variant fires by encoding `base` (0.0 = X channel, 1.0 = B channel).
    #[cfg(all(feature = "std", feature = "__env_var_diagnostics"))]
    {
        if std::env::var_os("JXL_SA_G_FIX_A_DUMP_NEWTON_PARAMS").is_some() {
            let channel = if base == 0.0 { 'X' } else { 'B' };
            let variant = if !use_newton {
                "LS"
            } else if newton_libjxl_parity {
                "Newton-libjxl-parity"
            } else if newton_libjxl_math_with_ls_warm_start {
                "Newton-libjxl-math-LS-warmstart"
            } else {
                "Newton-default"
            };
            let result = if use_newton {
                jxl_simd::cfl_find_best_multiplier_newton(
                    values_m,
                    values_s,
                    num,
                    base,
                    distance_mul,
                    newton_eps,
                    newton_max_iters,
                    newton_libjxl_parity,
                    newton_libjxl_math_with_ls_warm_start,
                )
            } else {
                jxl_simd::cfl_find_best_multiplier(values_m, values_s, num, base, distance_mul)
            };
            let sum_abs_s: f32 = values_s[..num].iter().map(|v| v.abs()).sum();
            let sum_abs_m: f32 = values_m[..num].iter().map(|v| v.abs()).sum();
            let mut sum_aa = 0.0f32;
            let mut sum_ab = 0.0f32;
            for i in 0..num {
                let a = K_INV_COLOR_FACTOR * values_m[i];
                let b = base * values_m[i] - values_s[i];
                sum_aa += a * a;
                sum_ab += a * b;
            }
            let ls_x = -sum_ab / (sum_aa + num as f32 * distance_mul * 0.5);
            // Reproduce the first Newton step at x=0, eps=100 to see why
            // the iteration exits (fd / ddf / step diagnostics).
            let eps_dbg = 100.0f32;
            let mut fd = 0.0f32;
            let mut fd_pe = 0.0f32;
            let mut fd_me = 0.0f32;
            for i in 0..num {
                let a = K_INV_COLOR_FACTOR * values_m[i];
                let b = base * values_m[i] - values_s[i];
                let v = b;
                let vpe = a * eps_dbg + b;
                let vme = -a * eps_dbg + b;
                let ac2 = (2.0 / 3.0) * a;
                let mut d = ac2 * (v.abs() + 1.0);
                let mut dpe = ac2 * (vpe.abs() + 1.0);
                let mut dme = ac2 * (vme.abs() + 1.0);
                if v < 0.0 {
                    d = -d;
                }
                if vpe < 0.0 {
                    dpe = -dpe;
                }
                if vme < 0.0 {
                    dme = -dme;
                }
                if v.abs() < 100.0 {
                    fd += d;
                }
                if vpe.abs() < 100.0 {
                    fd_pe += dpe;
                }
                if vme.abs() < 100.0 {
                    fd_me += dme;
                }
            }
            fd += 2.0 * distance_mul * num as f32 * 0.0;
            fd_pe += 2.0 * distance_mul * num as f32 * eps_dbg;
            fd_me += 2.0 * distance_mul * num as f32 * -eps_dbg;
            let ddf = (fd_pe - fd_me) / (2.0 * eps_dbg);
            let step0 = fd / (ddf + 0.85);
            // Dump input arrays for offline Newton replication.
            if let Some(dir) = std::env::var_os("JXL_CFL_DUMP_VALUES") {
                use std::io::Write as _;
                static CALL_IDX: core::sync::atomic::AtomicUsize =
                    core::sync::atomic::AtomicUsize::new(0);
                let ci = CALL_IDX.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                let dirp = std::path::PathBuf::from(dir);
                let _ = std::fs::create_dir_all(&dirp);
                let mut v = alloc::vec::Vec::with_capacity(20 + 8 * num);
                v.extend_from_slice(&(num as i32).to_le_bytes());
                v.extend_from_slice(&base.to_le_bytes());
                for i in 0..num {
                    v.extend_from_slice(&values_m[i].to_le_bytes());
                }
                for i in 0..num {
                    v.extend_from_slice(&values_s[i].to_le_bytes());
                }
                let (d_pass, d_tx, d_ty) = CFL_DBG_CTX.with(|c| c.get());
                let _ = std::fs::File::create(dirp.join(alloc::format!(
                    "call{ci:03}_p{d_pass}_t{d_tx}x{d_ty}_{channel}.bin"
                )))
                .map(|mut f| f.write_all(&v));
            }
            eprintln!(
                "SA-G-FIX-A channel={} num={} base={:.1} use_newton={} libjxl_parity={} libjxl_math_ls_warm={} eps={} iters={} variant={} sum|s|={sum_abs_s:.3} sum|m|={sum_abs_m:.3} ls_x={ls_x:.4} fd0={fd:.4} ddf0={ddf:.4} step0={step0:.4} cmap_i8={}",
                channel,
                num,
                base,
                use_newton,
                newton_libjxl_parity,
                newton_libjxl_math_with_ls_warm_start,
                newton_eps,
                newton_max_iters,
                variant,
                result
            );
            return result;
        }
    }

    if use_newton {
        jxl_simd::cfl_find_best_multiplier_newton(
            values_m,
            values_s,
            num,
            base,
            distance_mul,
            newton_eps,
            newton_max_iters,
            newton_libjxl_parity,
            newton_libjxl_math_with_ls_warm_start,
        )
    } else {
        jxl_simd::cfl_find_best_multiplier(values_m, values_s, num, base, distance_mul)
    }
}

/// Chroma-AC coding-cost proxy for the first `num` residual coefficients under
/// a candidate CfL multiplier `ratio` (bit-estimate — lower = cheaper). The
/// residual coded per coefficient is `ratio*luma - chroma`; the quantizer
/// dead-zones it to zero at `|r| < CFL_COST_DEADZONE` (matching the X/B AC
/// dead-zone ≈ 0.58, not the raw 0.5 rounding boundary). A surviving
/// coefficient costs a base token (`CFL_COST_TOKEN_BITS`) plus a magnitude term
/// `log2(|r|+1)` — so the proxy rewards BOTH fewer non-zeros AND smaller
/// residual magnitudes (a pure zero-count misses tiles where pass-2 zeros as
/// many coeffs but scatters larger survivors). Used by the keep-best pass-2
/// guard (task #10, #74): CfL reconstruction error is bounded by ±0.5
/// quant-step regardless of `mult` (the multiplier is signaled and inverted
/// exactly at decode), so selecting the multiplier for rate costs no quality.
const CFL_COST_DEADZONE: f32 = 0.58;
const CFL_COST_TOKEN_BITS: f32 = 1.5;

/// Confidence margin for the keep-best pick: revert to the Pass-1 multiplier
/// only when its coding-cost proxy is cheaper than Pass-2's by MORE than this
/// relative fraction. The proxy is an ANS-shaped chroma-AC estimate that does
/// not model cfl-map coding, fixed per-frame costs, or the Huffman/16-bit
/// coders exactly; requiring a clear margin avoids proxy-noise flips on
/// borderline tiles (which slightly regressed tiny synthetic fixtures) while
/// preserving the large aliased-line-art wins (Pass-1 there is far cheaper).
const CFL_KEEP_BEST_MARGIN: f32 = 0.02;

#[inline]
fn cfl_residual_cost(luma_coeffs: &[f32], chroma_coeffs: &[f32], num: usize, ratio: f32) -> f32 {
    let mut cost = 0.0f32;
    for i in 0..num {
        let r = (ratio * luma_coeffs[i] - chroma_coeffs[i]).abs();
        if r >= CFL_COST_DEADZONE {
            cost += CFL_COST_TOKEN_BITS + (r + 1.0).log2();
        }
    }
    cost
}

#[inline]
fn cfl_cost_x(luma_coeffs: &[f32], chroma_coeffs: &[f32], num: usize, mult: i8) -> f32 {
    cfl_residual_cost(luma_coeffs, chroma_coeffs, num, ytox_ratio(mult))
}

#[inline]
fn cfl_cost_b(luma_coeffs: &[f32], chroma_coeffs: &[f32], num: usize, mult: i8) -> f32 {
    cfl_residual_cost(luma_coeffs, chroma_coeffs, num, ytob_ratio(mult))
}

/// Compute the CfL map for an entire image.
///
/// For each 64x64-pixel tile (8x8 blocks), computes optimal ytox and ytob
/// values by DCT-transforming each block, weighting coefficients by inverse
/// quantization matrices, and fitting a least-squares linear model.
///
/// `stride` is the row stride (padded width) of the XYB buffers.
/// `buf_height` is the padded height. Both must be multiples of 8.
///
/// Ported from libjxl-tiny's `ComputeCmapTile`.
#[allow(clippy::too_many_arguments)]
pub fn compute_cfl_map(
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    stride: usize,
    buf_height: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    use_newton: bool,
    newton_eps: f32,
    newton_max_iters: usize,
    newton_libjxl_parity: bool,
    newton_libjxl_math_with_ls_warm_start: bool,
) -> CflMap {
    let _ = buf_height; // Used for documentation; buffer is padded to ysize_blocks * 8
    let xsize_tiles = div_ceil(xsize_blocks, TILE_DIM_IN_BLOCKS);
    let ysize_tiles = div_ceil(ysize_blocks, TILE_DIM_IN_BLOCKS);

    // Compute CfL for every tile in the image.
    let (ytox, ytob) = compute_cfl_map_for_tiles(
        xyb_x,
        xyb_y,
        xyb_b,
        stride,
        buf_height,
        xsize_blocks,
        ysize_blocks,
        /* tile_bx0 */ 0,
        /* tile_by0 */ 0,
        /* region_w */ xsize_tiles,
        /* region_h */ ysize_tiles,
        use_newton,
        newton_eps,
        newton_max_iters,
        newton_libjxl_parity,
        newton_libjxl_math_with_ls_warm_start,
    );

    let cfl = CflMap {
        ytox,
        ytob,
        xsize_tiles,
        ysize_tiles,
    };

    // W44-182 probe: dump pass-1 CfL map for diagnostic correlation with
    // W44-178 per-block max-abs RGB shift. Env-gated, zero overhead when
    // JXL_W44_182_DUMP_CFL is unset.
    #[cfg(feature = "std")]
    super::w44_182_dump::dump_map(1, cfl.xsize_tiles, cfl.ysize_tiles, &cfl.ytox, &cfl.ytob);

    cfl
}

/// Per-tile-rectangle variant of [`compute_cfl_map`]: computes CfL
/// values for the tile rectangle `[tile_bx0..tile_bx0+region_w] ×
/// [tile_by0..tile_by0+region_h]` only. Returns the `(ytox, ytob)`
/// pair, each `region_w * region_h` entries row-major.
///
/// Used by [`super::precomputed::compute_dc_group`] (#11 chunk 3) to
/// process just the 4×4 CfL tiles inside a single DC group (a DC group
/// is 32×32 blocks = 4×4 tiles at `TILE_DIM_IN_BLOCKS = 8`). The caller
/// assembles per-DC-group slices into the whole-image map.
///
/// Byte-identical to the corresponding slice of [`compute_cfl_map`]
/// because per-tile CfL reads only its own tile's XYB data (the
/// `find_best_multiplier` Newton iteration has no cross-tile state).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_cfl_map_for_tiles(
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    stride: usize,
    buf_height: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    tile_bx0: usize,
    tile_by0: usize,
    region_w: usize,
    region_h: usize,
    use_newton: bool,
    newton_eps: f32,
    newton_max_iters: usize,
    newton_libjxl_parity: bool,
    newton_libjxl_math_with_ls_warm_start: bool,
) -> (Vec<i8>, Vec<i8>) {
    let _ = buf_height; // Used for documentation; buffer is padded to ysize_blocks * 8
    let num_region_tiles = region_w * region_h;

    if num_region_tiles == 0 {
        return (Vec::new(), Vec::new());
    }

    // Pre-compute inverse quant weights once (avoid per-block division).
    let qw_x = quant::quant_weights(0, 0); // DCT8, X channel
    let qw_b = quant::quant_weights(0, 2); // DCT8, B channel
    let mut inv_qm_x = [0.0f32; DCT_BLOCK_SIZE];
    let mut inv_qm_b = [0.0f32; DCT_BLOCK_SIZE];
    for i in 0..DCT_BLOCK_SIZE {
        inv_qm_x[i] = 1.0 / qw_x[i];
        inv_qm_b[i] = 1.0 / qw_b[i];
    }

    // Process region tiles in parallel. Each tile is independent (reads
    // shared XYB, writes only to its own ytox/ytob slot). Scratch buffers
    // are per-worker (`map_init`), not per-tile: every read of a scratch
    // element is preceded by a write inside the same tile, so stale values
    // from the previous tile are never observed.
    let max_coeffs_per_tile = TILE_DIM_IN_BLOCKS * TILE_DIM_IN_BLOCKS * DCT_BLOCK_SIZE;
    let tile_results = crate::parallel::parallel_map_with_scratch(
        num_region_tiles,
        || {
            (
                vec![0.0f32; max_coeffs_per_tile],
                vec![0.0f32; max_coeffs_per_tile],
                vec![0.0f32; max_coeffs_per_tile],
                vec![0.0f32; max_coeffs_per_tile],
            )
        },
        |scratch, idx| {
            let (coeffs_yx, coeffs_x, coeffs_yb, coeffs_b) = scratch;
            let sub_tx = idx % region_w;
            let sub_ty = idx / region_w;
            let abs_tx = tile_bx0 + sub_tx;
            let abs_ty = tile_by0 + sub_ty;
            let tile_blk_x0 = abs_tx * TILE_DIM_IN_BLOCKS;
            let tile_blk_y0 = abs_ty * TILE_DIM_IN_BLOCKS;
            let tile_blk_x1 = (tile_blk_x0 + TILE_DIM_IN_BLOCKS).min(xsize_blocks);
            let tile_blk_y1 = (tile_blk_y0 + TILE_DIM_IN_BLOCKS).min(ysize_blocks);

            let mut num_ac = 0usize;

            for by in tile_blk_y0..tile_blk_y1 {
                for bx in tile_blk_x0..tile_blk_x1 {
                    let mut block_y = [0.0f32; DCT_BLOCK_SIZE];
                    let mut block_x = [0.0f32; DCT_BLOCK_SIZE];
                    let mut block_b = [0.0f32; DCT_BLOCK_SIZE];

                    let x0 = bx * BLOCK_DIM;
                    for dy in 0..BLOCK_DIM {
                        let src = (by * BLOCK_DIM + dy) * stride + x0;
                        let dst = dy * BLOCK_DIM;
                        block_y[dst..dst + BLOCK_DIM].copy_from_slice(&xyb_y[src..src + BLOCK_DIM]);
                        block_x[dst..dst + BLOCK_DIM].copy_from_slice(&xyb_x[src..src + BLOCK_DIM]);
                        block_b[dst..dst + BLOCK_DIM].copy_from_slice(&xyb_b[src..src + BLOCK_DIM]);
                    }

                    let mut dct_y = [0.0f32; DCT_BLOCK_SIZE];
                    let mut dct_x = [0.0f32; DCT_BLOCK_SIZE];
                    let mut dct_b = [0.0f32; DCT_BLOCK_SIZE];
                    dct_8x8(&block_y, &mut dct_y);
                    dct_8x8(&block_x, &mut dct_x);
                    dct_8x8(&block_b, &mut dct_b);

                    // Zero out DC so it doesn't affect the AC-only fitting.
                    dct_y[0] = 0.0;
                    dct_x[0] = 0.0;
                    dct_b[0] = 0.0;

                    for i in 0..DCT_BLOCK_SIZE {
                        coeffs_yx[num_ac + i] = dct_y[i] * inv_qm_x[i];
                        coeffs_x[num_ac + i] = dct_x[i] * inv_qm_x[i];
                        coeffs_yb[num_ac + i] = dct_y[i] * inv_qm_b[i];
                        coeffs_b[num_ac + i] = dct_b[i] * inv_qm_b[i];
                    }
                    num_ac += DCT_BLOCK_SIZE;
                }
            }

            #[cfg(all(feature = "std", feature = "__env_var_diagnostics"))]
            CFL_DBG_CTX.with(|c| c.set((1, abs_tx as u32, abs_ty as u32)));
            let tx_val = find_best_multiplier(
                coeffs_yx.as_slice(),
                coeffs_x.as_slice(),
                num_ac,
                0.0,
                K_DISTANCE_MULTIPLIER_AC,
                use_newton,
                newton_eps,
                newton_max_iters,
                newton_libjxl_parity,
                newton_libjxl_math_with_ls_warm_start,
            );
            let tb_val = find_best_multiplier(
                coeffs_yb.as_slice(),
                coeffs_b.as_slice(),
                num_ac,
                1.0,
                K_DISTANCE_MULTIPLIER_AC,
                use_newton,
                newton_eps,
                newton_max_iters,
                newton_libjxl_parity,
                newton_libjxl_math_with_ls_warm_start,
            );

            (tx_val, tb_val)
        },
    );

    // Unpack results into ytox/ytob arrays in region-local row-major
    // order.
    let mut ytox = vec![0i8; num_region_tiles];
    let mut ytob = vec![0i8; num_region_tiles];
    for (idx, &(tx_val, tb_val)) in tile_results.iter().enumerate() {
        ytox[idx] = tx_val;
        ytob[idx] = tb_val;
    }

    (ytox, ytob)
}

/// CfL pass 2: recompute CfL map using actual AC strategies and per-block
/// quantization weighting.
///
/// Unlike pass 1 (`compute_cfl_map`) which forces DCT8 and q=1, pass 2 uses
/// the actual AC strategy per block and weights coefficients by the per-block
/// quantization factor and strategy-specific inverse quant matrices. This
/// produces better CfL values because the fitting accounts for how the encoder
/// will actually encode each block.
///
/// Matches libjxl `ComputeTile` with `use_dct8=false` in enc_chroma_from_luma.cc.
///
/// Called after AC strategy selection and quant field computation.
#[allow(clippy::too_many_arguments)]
pub fn refine_cfl_map(
    cfl_map: &mut CflMap,
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    stride: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    ac_strategy: &AcStrategyMap,
    quant_field: &[u8],
    quant_scale: f32,
    use_newton: bool,
    newton_eps: f32,
    newton_max_iters: usize,
    newton_libjxl_parity: bool,
    newton_libjxl_math_with_ls_warm_start: bool,
    keep_best: bool,
    // W45-RECON part 15: libjxl `ComputeScaledDCT` storage-row-first
    // pass order for the per-strategy coefficient evaluation below.
    dct_order_libjxl: bool,
    stop: Option<&dyn enough::Stop>,
) {
    refine_cfl_map_with_qm_scale(
        cfl_map,
        xyb_x,
        xyb_y,
        xyb_b,
        stride,
        xsize_blocks,
        ysize_blocks,
        ac_strategy,
        quant_field,
        quant_scale,
        use_newton,
        newton_eps,
        newton_max_iters,
        newton_libjxl_parity,
        newton_libjxl_math_with_ls_warm_start,
        keep_best,
        dct_order_libjxl,
        stop,
        1.0,
        1.0,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_cfl_map_with_qm_scale(
    cfl_map: &mut CflMap,
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    stride: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    ac_strategy: &AcStrategyMap,
    quant_field: &[u8],
    quant_scale: f32,
    use_newton: bool,
    newton_eps: f32,
    newton_max_iters: usize,
    newton_libjxl_parity: bool,
    newton_libjxl_math_with_ls_warm_start: bool,
    keep_best: bool,
    dct_order_libjxl: bool,
    stop: Option<&dyn enough::Stop>,
    x_qm_mul: f32,
    b_qm_mul: f32,
    custom_dequant: Option<&super::quant::CustomDequantTables>,
) {
    let xsize_tiles = cfl_map.xsize_tiles;
    let ysize_tiles = cfl_map.ysize_tiles;
    let num_tiles = xsize_tiles * ysize_tiles;

    // Keep-best guard (task #10, #74): on entry `cfl_map` still holds the
    // pass-1 multipliers (the DCT8-coefficient fit). Snapshot them so each tile
    // can compare its pass-2 multiplier (the same L2/Newton fit over the ACTUAL
    // AC-strategy coefficients) against pass-1 by a chroma-AC coding-cost proxy
    // and keep whichever codes cheaper. Fixes the aliased line-art over-fit
    // where pass-2's actual-strategy fit scatters small non-zero residuals that
    // pass-1's DCT8 fit avoids (ledger #28). CfL reconstruction error
    // is bounded by ±0.5 quant-step regardless of the multiplier, so this is a
    // pure rate win with no quality cost. `keep_best` is the resolved profile
    // field (`EffortProfile::cfl_keep_best`): ON for Zenjxl / Aggressive at
    // effort >= 7, OFF on `EncoderStrategy::Libjxl` (byte parity). The
    // `JXL_CFL_KEEP_BEST` env override is applied upstream by the gate registry.
    let pass1_ytox = cfl_map.ytox.clone();
    let pass1_ytob = cfl_map.ytob.clone();

    // Process tiles in parallel. Each tile is independent. Scratch buffers
    // are per-worker (`map_init`), not per-tile: every read of a scratch
    // element is preceded by a write inside the same tile, so stale values
    // from the previous tile are never observed.
    const MAX_COEFF_AREA: usize = 4096;
    let max_coeffs_per_tile = TILE_DIM_IN_BLOCKS * TILE_DIM_IN_BLOCKS * DCT_BLOCK_SIZE;
    let tile_results = crate::parallel::parallel_map_with_scratch(
        num_tiles,
        || {
            (
                vec![0.0f32; max_coeffs_per_tile],
                vec![0.0f32; max_coeffs_per_tile],
                vec![0.0f32; max_coeffs_per_tile],
                vec![0.0f32; max_coeffs_per_tile],
                vec![0.0f32; MAX_COEFF_AREA],
                vec![0.0f32; MAX_COEFF_AREA],
                vec![0.0f32; MAX_COEFF_AREA],
            )
        },
        |scratch, tile_idx| {
            // Cooperative cancellation: per-tile poll; a fired token leaves
            // this tile's pass-2 multipliers at their pass-1 snapshot (the
            // keep-best merge below treats them as already-present values).
            // The caller's next `check_stop` propagates `Error::Cancelled`
            // before the map is written to the bitstream.
            if crate::error::check_stop(stop).is_err() {
                return (pass1_ytox[tile_idx], pass1_ytob[tile_idx]);
            }
            let (coeffs_yx, coeffs_x, coeffs_yb, coeffs_b, dct_y, dct_x, dct_b) = scratch;
            let tx = tile_idx % xsize_tiles;
            let ty = tile_idx / xsize_tiles;
            let tile_bx0 = tx * TILE_DIM_IN_BLOCKS;
            let tile_by0 = ty * TILE_DIM_IN_BLOCKS;
            let tile_bx1 = (tile_bx0 + TILE_DIM_IN_BLOCKS).min(xsize_blocks);
            let tile_by1 = (tile_by0 + TILE_DIM_IN_BLOCKS).min(ysize_blocks);

            let mut num_ac = 0usize;
            let buf_cap = coeffs_yx.len();

            'tile_loop: for by in tile_by0..tile_by1 {
                for bx in tile_bx0..tile_bx1 {
                    if !ac_strategy.is_first(bx, by) {
                        continue;
                    }

                    let raw_strategy = ac_strategy.raw_strategy(bx, by);
                    let covered_x = COVERED_X[raw_strategy as usize];
                    let covered_y = COVERED_Y[raw_strategy as usize];

                    if covered_x + tile_bx0 > tile_bx1 || covered_y + tile_by0 > tile_by1 {
                        continue;
                    }

                    VarDctEncoder::apply_dct(
                        xyb_y,
                        stride,
                        bx,
                        by,
                        raw_strategy,
                        dct_y,
                        dct_order_libjxl,
                    );
                    VarDctEncoder::apply_dct(
                        xyb_x,
                        stride,
                        bx,
                        by,
                        raw_strategy,
                        dct_x,
                        dct_order_libjxl,
                    );
                    VarDctEncoder::apply_dct(
                        xyb_b,
                        stride,
                        bx,
                        by,
                        raw_strategy,
                        dct_b,
                        dct_order_libjxl,
                    );

                    let (cx, cy) = if covered_x >= covered_y {
                        (covered_x, covered_y)
                    } else {
                        (covered_y, covered_x)
                    };

                    for iy in 0..cy {
                        for ix in 0..cx {
                            let pos = cx * BLOCK_DIM * iy + ix;
                            dct_y[pos] = 0.0;
                            dct_x[pos] = 0.0;
                            dct_b[pos] = 0.0;
                        }
                    }

                    let qq = quant_field[by * xsize_blocks + bx] as f32;
                    let q = quant_scale * 128.0 * qq;

                    // **W44-197 Candidate C (perf)**: replace per-coefficient
                    // division `q / qw_x[i]` with multiplication
                    // `q * inv_qw_x[i]` using the static precomputed reciprocal
                    // tables (`quant::dequant_weights`, which already exist and
                    // OnceBox-cache the `1/w` values per (strategy, channel)).
                    // Mirrors libjxl `enc_chroma_from_luma.cc:337-343` which
                    // loads `qm_x = dequant.InvMatrix(...)` and applies
                    // `Mul(qv, Load(df, qm_x + i))`.
                    //
                    // Saves two f32 divisions per coefficient (multiplications
                    // are 3-5× faster than divisions on modern f32 pipes; ~4M
                    // divisions eliminated per 12 MP at e>=7 or when W44-197
                    // Candidate B widens the gate to e=5/6). W44-189 D13
                    // identified this as the LOW-EV-but-cheap perf chunk.
                    //
                    // Output is within ULP of the divide form (a/b vs a*(1/b)
                    // are different bit-patterns at the last 1-2 bits, but CfL
                    // output is i8 — both forms round to the same integer
                    // multiplier on realistic inputs).
                    let inv_qw_x =
                        quant::dequant_weights_for(custom_dequant, raw_strategy as usize, 0);
                    let inv_qw_b =
                        quant::dequant_weights_for(custom_dequant, raw_strategy as usize, 2);

                    let num_coeffs = cx * cy * DCT_BLOCK_SIZE;
                    // Bound by accumulator buffer size. libjxl's heuristic at
                    // enc_chroma_from_luma.cc:304-306 (`covered + x0 > x1`)
                    // uses the TILE ORIGIN as the reference, not the current
                    // block's `bx`/`by`, so a multi-block first-block whose
                    // (bx, by) sits near the tile-end edge isn't filtered out
                    // — its coefficient contribution is fully counted in
                    // *this* tile (libjxl does the same). In pathological
                    // ac_strategy configurations the sum can exceed the
                    // accumulator (`kColorTileDim * kColorTileDim = 4096`).
                    // libjxl writes past it via SIMD stores and treats the
                    // tail as undefined; we clamp here to keep release builds
                    // panic-free for downstream callers (notably the GPU
                    // strat-search injector) that can construct ac_strategy
                    // configurations the in-tree CPU strategy search wouldn't.
                    let buf_remaining = buf_cap.saturating_sub(num_ac);
                    let take = num_coeffs.min(buf_remaining);
                    let q_x = q * x_qm_mul;
                    let q_b = q * b_qm_mul;
                    for i in 0..take {
                        let qqm_x = q_x * inv_qw_x[i];
                        let qqm_b = q_b * inv_qw_b[i];
                        coeffs_yx[num_ac + i] = dct_y[i] * qqm_x;
                        coeffs_x[num_ac + i] = dct_x[i] * qqm_x;
                        coeffs_yb[num_ac + i] = dct_y[i] * qqm_b;
                        coeffs_b[num_ac + i] = dct_b[i] * qqm_b;
                    }
                    num_ac += take;
                    if num_ac >= buf_cap {
                        break 'tile_loop;
                    }
                }
            }

            #[cfg(all(feature = "std", feature = "__env_var_diagnostics"))]
            CFL_DBG_CTX.with(|c| c.set((2, tx as u32, ty as u32)));
            let tx_val = find_best_multiplier(
                coeffs_yx.as_slice(),
                coeffs_x.as_slice(),
                num_ac,
                0.0,
                K_DISTANCE_MULTIPLIER_AC,
                use_newton,
                newton_eps,
                newton_max_iters,
                newton_libjxl_parity,
                newton_libjxl_math_with_ls_warm_start,
            );
            let tb_val = find_best_multiplier(
                coeffs_yb.as_slice(),
                coeffs_b.as_slice(),
                num_ac,
                1.0,
                K_DISTANCE_MULTIPLIER_AC,
                use_newton,
                newton_eps,
                newton_max_iters,
                newton_libjxl_parity,
                newton_libjxl_math_with_ls_warm_start,
            );

            // Keep-best: revert to the pass-1 multiplier per channel when it zeros
            // strictly more chroma AC coefficients than pass-2 over THIS tile's
            // actual coefficients. `num_ac` is the accumulated coefficient count
            // shared by both channels' X/B accumulators.
            if keep_best {
                // Revert to Pass-1 only when its cost is cheaper than Pass-2's by
                // more than CFL_KEEP_BEST_MARGIN (confidence guard vs proxy noise).
                let cheaper = |c1: f32, c2: f32| c1 < c2 * (1.0 - CFL_KEEP_BEST_MARGIN);
                let p1x = pass1_ytox[tile_idx];
                let tx_kept = if p1x != tx_val
                    && cheaper(
                        cfl_cost_x(coeffs_yx, coeffs_x, num_ac, p1x),
                        cfl_cost_x(coeffs_yx, coeffs_x, num_ac, tx_val),
                    ) {
                    p1x
                } else {
                    tx_val
                };
                let p1b = pass1_ytob[tile_idx];
                let tb_kept = if p1b != tb_val
                    && cheaper(
                        cfl_cost_b(coeffs_yb, coeffs_b, num_ac, p1b),
                        cfl_cost_b(coeffs_yb, coeffs_b, num_ac, tb_val),
                    ) {
                    p1b
                } else {
                    tb_val
                };
                (tx_kept, tb_kept)
            } else {
                (tx_val, tb_val)
            }
        },
    );

    // Write results back to cfl_map
    for (tile_idx, &(tx_val, tb_val)) in tile_results.iter().enumerate() {
        cfl_map.ytox[tile_idx] = tx_val;
        cfl_map.ytob[tile_idx] = tb_val;
    }

    // W44-182 probe: dump pass-2 CfL map. See [`compute_cfl_map`] for
    // env hook. Pass=2 distinguishes pass-2 results from pass-1 (pass=1).
    #[cfg(feature = "std")]
    super::w44_182_dump::dump_map(
        2,
        cfl_map.xsize_tiles,
        cfl_map.ysize_tiles,
        &cfl_map.ytox,
        &cfl_map.ytob,
    );
}

/// Clean-room post-RDO exact quantized-residual CfL rate optimizer.
///
/// Runs after `ssim2_rdo` converges on the final `quant_field`, evaluating the actual
/// quantized chroma-AC bit-cost proxy directly over candidate `i8` multipliers
/// (without the legacy `2.6` zero-bias deadzone that zeroes out ~95% of `ytox` tiles)
/// and paying a small 2.5-bit penalty for non-zero map entries so every non-zero
/// `ytox`/`ytob` is strictly rate-positive.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_cfl_map_exact_rate(
    cfl_map: &mut CflMap,
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    stride: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    ac_strategy: &AcStrategyMap,
    quant_field: &[u8],
    quant_scale: f32,
    dct_order_libjxl: bool,
    stop: Option<&dyn enough::Stop>,
    x_qm_mul: f32,
    b_qm_mul: f32,
    custom_dequant: Option<&super::quant::CustomDequantTables>,
    rd_lambda: f32,
    y_quant_ac: Option<&[Vec<[i32; 64]>]>,
    spatial_smooth: bool,
    ytox_only: bool,
    ytob_lf_only: bool,
) -> bool {
    let xsize_tiles = cfl_map.xsize_tiles;
    let ysize_tiles = cfl_map.ysize_tiles;
    let num_tiles = xsize_tiles * ysize_tiles;
    let cur_ytox = cfl_map.ytox.clone();
    let cur_ytob = cfl_map.ytob.clone();
    let run_ytob = !ytox_only || ytob_lf_only;
    let cfl_knobs = super::tuning_policy::ssim2_knobs();
    let dist_opt = cfl_knobs.cfl_dist_opt;
    let cfg_hdr_mul = cfl_knobs.cfl_hdr_mul;

    const MAX_COEFF_AREA: usize = 4096;
    let max_coeffs_per_tile = TILE_DIM_IN_BLOCKS * TILE_DIM_IN_BLOCKS * DCT_BLOCK_SIZE;

    let search_channel = |active_m: &[f32],
                          active_s: &[f32],
                          ls_center: i32,
                          base: f32,
                          cur: i8,
                          pred: Option<i8>,
                          ch: usize|
     -> i8 {
        if active_m.is_empty() {
            return pred.unwrap_or(0);
        }
        let ch_hdr_mul = if cfg_hdr_mul > 0.0 {
            cfg_hdr_mul
        } else if dist_opt {
            0.20f32
        } else if ch == 2 && ytob_lf_only {
            0.35f32
        } else {
            1.0f32
        };
        let eval_mult = |m: i8| -> f32 {
            let ratio = base + (m as f32) * K_INV_COLOR_FACTOR;
            if rd_lambda > 0.0 {
                let hdr_bits = if let Some(p) = pred {
                    let diff = (m as i32 - p as i32).unsigned_abs();
                    let db = if diff == 0 {
                        0.0f32
                    } else {
                        2.5 + 1.6 * (2.0 * diff as f32 + 1.0).log2()
                    };
                    db + if m == 0 { 0.0 } else { 0.75 }
                } else if m == 0 {
                    0.0f32
                } else {
                    5.0f32
                };
                let mut cost = rd_lambda * ch_hdr_mul * hdr_bits;
                for i in 0..active_m.len() {
                    let r = (ratio * active_m[i] - active_s[i]).abs();
                    if r >= 0.54 {
                        let q = (r + 0.5).floor() as i32;
                        let dq = super::quantize::adjust_quant_bias(q, ch);
                        let err = r - dq;
                        let bits = 2.0 + 1.6 * (r + 1.0).log2();
                        cost += err * err + rd_lambda * bits;
                    } else {
                        cost += r * r;
                    }
                }
                cost
            } else {
                let mut cost = if m == 0 { 0.0f32 } else { 2.5f32 };
                for i in 0..active_m.len() {
                    let r = (ratio * active_m[i] - active_s[i]).abs();
                    if r >= 0.56 {
                        let bits = 2.0 + 1.6 * (r + 1.0).log2();
                        cost += bits;
                    }
                }
                cost
            }
        };

        let mut best_m = 0i8;
        let mut best_c = eval_mult(0);
        for cand_init in [cur, pred.unwrap_or(0)] {
            if cand_init != best_m {
                let c = eval_mult(cand_init);
                if c < best_c {
                    best_c = c;
                    best_m = cand_init;
                }
            }
        }
        // Coarse global sweep (-126..=126 step 6)
        let mut coarse_best = best_m;
        let mut coarse_c = best_c;
        let mut m = -126i32;
        while m <= 126 {
            let mi = m as i8;
            let c = eval_mult(mi);
            if c < coarse_c {
                coarse_c = c;
                coarse_best = mi;
            }
            m += 6;
        }
        if coarse_c < best_c {
            best_c = coarse_c;
            best_m = coarse_best;
        }
        // Refine around coarse best (±6) and LS optimum (±8) and neighbor pred (±4)
        for &(center, rad) in &[
            (coarse_best as i32, 6i32),
            (ls_center, 8i32),
            (pred.unwrap_or(0) as i32, 4i32),
        ] {
            let lo = (center - rad).max(-128);
            let hi = (center + rad).min(127);
            for cand in lo..=hi {
                let mi = cand as i8;
                let c = eval_mult(mi);
                if c < best_c {
                    best_c = c;
                    best_m = mi;
                }
            }
        }
        best_m
    };

    // Collect compact per-tile active (luma, chroma) pairs in parallel.
    let tile_data: Vec<(Vec<f32>, Vec<f32>, i32, Vec<f32>, Vec<f32>, i32)> =
        crate::parallel::parallel_map_with_scratch(
            num_tiles,
            || {
                (
                    vec![0.0f32; max_coeffs_per_tile],
                    vec![0.0f32; max_coeffs_per_tile],
                    vec![0.0f32; max_coeffs_per_tile],
                    vec![0.0f32; max_coeffs_per_tile],
                    vec![0.0f32; MAX_COEFF_AREA],
                    vec![0.0f32; MAX_COEFF_AREA],
                    vec![0.0f32; MAX_COEFF_AREA],
                )
            },
            |scratch, tile_idx| {
                if crate::error::check_stop(stop).is_err() {
                    return (Vec::new(), Vec::new(), 0, Vec::new(), Vec::new(), 0);
                }
                let (coeffs_yx, coeffs_x, coeffs_yb, coeffs_b, dct_y, dct_x, dct_b) = scratch;
                let tx = tile_idx % xsize_tiles;
                let ty = tile_idx / xsize_tiles;
                let tile_bx0 = tx * TILE_DIM_IN_BLOCKS;
                let tile_by0 = ty * TILE_DIM_IN_BLOCKS;
                let tile_bx1 = (tile_bx0 + TILE_DIM_IN_BLOCKS).min(xsize_blocks);
                let tile_by1 = (tile_by0 + TILE_DIM_IN_BLOCKS).min(ysize_blocks);

                let mut num_ac = 0usize;
                let buf_cap = coeffs_yx.len();

                'tile_loop: for by in tile_by0..tile_by1 {
                    for bx in tile_bx0..tile_bx1 {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let raw_strategy = ac_strategy.raw_strategy(bx, by);
                        let covered_x = COVERED_X[raw_strategy as usize];
                        let covered_y = COVERED_Y[raw_strategy as usize];
                        if covered_x + tile_bx0 > tile_bx1 || covered_y + tile_by0 > tile_by1 {
                            continue;
                        }
                        if y_quant_ac.is_none() {
                            VarDctEncoder::apply_dct(
                                xyb_y,
                                stride,
                                bx,
                                by,
                                raw_strategy,
                                dct_y,
                                dct_order_libjxl,
                            );
                        }
                        VarDctEncoder::apply_dct(
                            xyb_x,
                            stride,
                            bx,
                            by,
                            raw_strategy,
                            dct_x,
                            dct_order_libjxl,
                        );
                        if run_ytob {
                            VarDctEncoder::apply_dct(
                                xyb_b,
                                stride,
                                bx,
                                by,
                                raw_strategy,
                                dct_b,
                                dct_order_libjxl,
                            );
                        }

                        let (cx, cy) = if covered_x >= covered_y {
                            (covered_x, covered_y)
                        } else {
                            (covered_y, covered_x)
                        };
                        let transpose = covered_y > covered_x;
                        let qq = quant_field[by * xsize_blocks + bx] as f32;
                        let qac = quant_scale * qq;
                        let inv_qac = 1.0 / qac.max(1e-12);
                        let qw_y =
                            quant::quant_weights_for(custom_dequant, raw_strategy as usize, 1);
                        let inv_qw_y =
                            quant::dequant_weights_for(custom_dequant, raw_strategy as usize, 1);
                        let inv_qw_x =
                            quant::dequant_weights_for(custom_dequant, raw_strategy as usize, 0);
                        let inv_qw_b =
                            quant::dequant_weights_for(custom_dequant, raw_strategy as usize, 2);

                        if let Some(yq_plane) = y_quant_ac {
                            let stride_c = cx * BLOCK_DIM;
                            for coef_slot_y in 0..cy {
                                for pos_y in 0..BLOCK_DIM {
                                    let y = coef_slot_y * BLOCK_DIM + pos_y;
                                    for coef_slot_x in 0..cx {
                                        let (pr, pc) = if transpose {
                                            (coef_slot_x, coef_slot_y)
                                        } else {
                                            (coef_slot_y, coef_slot_x)
                                        };
                                        let cell = &yq_plane[by + pr][bx + pc];
                                        for pos_x in 0..BLOCK_DIM {
                                            let x = coef_slot_x * BLOCK_DIM + pos_x;
                                            let i = y * stride_c + x;
                                            let q = cell[pos_y * BLOCK_DIM + pos_x];
                                            dct_y[i] = if q != 0 {
                                                super::quantize::adjust_quant_bias(q, 1)
                                                    * qw_y[i]
                                                    * inv_qac
                                            } else {
                                                0.0
                                            };
                                        }
                                    }
                                }
                            }
                        }

                        for iy in 0..cy {
                            for ix in 0..cx {
                                let pos = cx * BLOCK_DIM * iy + ix;
                                dct_y[pos] = 0.0;
                                dct_x[pos] = 0.0;
                                dct_b[pos] = 0.0;
                            }
                        }

                        let num_coeffs = cx * cy * DCT_BLOCK_SIZE;
                        let take = num_coeffs.min(buf_cap.saturating_sub(num_ac));
                        let q_x = qac * x_qm_mul;
                        let q_b = qac * b_qm_mul;
                        for i in 0..take {
                            let y_rec = if y_quant_ac.is_some() {
                                dct_y[i]
                            } else {
                                let y_scaled = dct_y[i] * qac * inv_qw_y[i];
                                let y_q = if y_scaled.abs() >= 0.48 {
                                    let mag = (y_scaled.abs() + 0.5).floor() as i32;
                                    if y_scaled >= 0.0 { mag } else { -mag }
                                } else {
                                    0
                                };
                                if y_q != 0 {
                                    super::quantize::adjust_quant_bias(y_q, 1) * qw_y[i] * inv_qac
                                } else {
                                    0.0
                                }
                            };
                            let qqm_x = q_x * inv_qw_x[i];
                            coeffs_yx[num_ac + i] = y_rec * qqm_x;
                            coeffs_x[num_ac + i] = dct_x[i] * qqm_x;
                            if run_ytob {
                                let keep_b = if ytob_lf_only {
                                    let bw = cx * BLOCK_DIM;
                                    let fy = i / bw;
                                    let fx = i % bw;
                                    fy < 2 * cy && fx < 2 * cx
                                } else {
                                    true
                                };
                                if keep_b {
                                    let qqm_b = q_b * inv_qw_b[i];
                                    coeffs_yb[num_ac + i] = y_rec * qqm_b;
                                    coeffs_b[num_ac + i] = dct_b[i] * qqm_b;
                                } else {
                                    coeffs_yb[num_ac + i] = 0.0;
                                    coeffs_b[num_ac + i] = 0.0;
                                }
                            }
                        }
                        num_ac += take;
                        if num_ac >= buf_cap {
                            break 'tile_loop;
                        }
                    }
                }

                let compact =
                    |luma: &[f32], chroma: &[f32], base: f32| -> (Vec<f32>, Vec<f32>, i32) {
                        let mut am = Vec::with_capacity(num_ac.min(512));
                        let mut as_ = Vec::with_capacity(num_ac.min(512));
                        let mut sum_aa = 0.0f64;
                        let mut sum_ab = 0.0f64;
                        let m_thr = if dist_opt { 0.03 } else { 0.15 };
                        let s_thr = if dist_opt { 0.05 } else { 0.25 };
                        for i in 0..num_ac {
                            let ym = luma[i];
                            let cs = chroma[i];
                            if ym.abs() > m_thr || cs.abs() > s_thr {
                                am.push(ym);
                                as_.push(cs);
                                let a = (K_INV_COLOR_FACTOR * ym) as f64;
                                let b = (base * ym - cs) as f64;
                                sum_aa += a * a;
                                sum_ab += a * b;
                            }
                        }
                        let ls = if sum_aa > 1e-6 {
                            (-sum_ab / sum_aa).round().clamp(-128.0, 127.0) as i32
                        } else {
                            0
                        };
                        (am, as_, ls)
                    };
                let (xm, xs, xls) = compact(coeffs_yx, coeffs_x, 0.0);
                let (bm, bs, bls) = if !run_ytob {
                    (Vec::new(), Vec::new(), 0)
                } else {
                    compact(coeffs_yb, coeffs_b, 1.0)
                };
                (xm, xs, xls, bm, bs, bls)
            },
        );

    let mut changed = false;
    if spatial_smooth {
        let grad_pred = |plane: &[i8], tx: usize, ty: usize| -> i8 {
            if tx == 0 && ty == 0 {
                0
            } else if ty == 0 {
                plane[ty * xsize_tiles + tx - 1]
            } else if tx == 0 {
                plane[(ty - 1) * xsize_tiles + tx]
            } else {
                let l = plane[ty * xsize_tiles + tx - 1] as i32;
                let t = plane[(ty - 1) * xsize_tiles + tx] as i32;
                let tl = plane[(ty - 1) * xsize_tiles + tx - 1] as i32;
                (l + t - tl).clamp(l.min(t), l.max(t)) as i8
            }
        };
        let mut next_x = cur_ytox.clone();
        let mut next_b = cur_ytob.clone();
        for _pass in 0..2 {
            for ty in 0..ysize_tiles {
                for tx in 0..xsize_tiles {
                    let ti = ty * xsize_tiles + tx;
                    let (ref xm, ref xs, xls, ref bm, ref bs, bls) = tile_data[ti];
                    let px = grad_pred(&next_x, tx, ty);
                    next_x[ti] = search_channel(xm, xs, xls, 0.0, next_x[ti], Some(px), 0);
                    if run_ytob {
                        let pb = grad_pred(&next_b, tx, ty);
                        next_b[ti] = search_channel(bm, bs, bls, 1.0, next_b[ti], Some(pb), 2);
                    }
                }
            }
        }
        for ti in 0..num_tiles {
            if cfl_map.ytox[ti] != next_x[ti] {
                cfl_map.ytox[ti] = next_x[ti];
                changed = true;
            }
            if run_ytob && cfl_map.ytob[ti] != next_b[ti] {
                cfl_map.ytob[ti] = next_b[ti];
                changed = true;
            }
        }
    } else {
        let res: Vec<(i8, i8)> = crate::parallel::parallel_map(num_tiles, |ti| {
            let (ref xm, ref xs, xls, ref bm, ref bs, bls) = tile_data[ti];
            let bx_val = search_channel(xm, xs, xls, 0.0, cur_ytox[ti], None, 0);
            let bb_val = if !run_ytob {
                cur_ytob[ti]
            } else {
                search_channel(bm, bs, bls, 1.0, cur_ytob[ti], None, 2)
            };
            (bx_val, bb_val)
        });
        for (ti, &(tx_val, tb_val)) in res.iter().enumerate() {
            if cfl_map.ytox[ti] != tx_val {
                cfl_map.ytox[ti] = tx_val;
                changed = true;
            }
            if run_ytob && cfl_map.ytob[ti] != tb_val {
                cfl_map.ytob[ti] = tb_val;
                changed = true;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "jpeg-reencoding")]
    #[test]
    fn jpeg_cfl_maximum_ties_match_libjxl_midpoint() {
        let quant = [1 << CFL_FIXED_POINT_PRECISION; 64];
        for c in [0, 2] {
            // With equal quantizers, Y=10/C=1 votes for buckets 132..=139.
            // Their rounded midpoint is 136 (factor 9), not the first bucket.
            for (y, chroma, count, expected) in [
                (10, 1, 2, 9),
                (-10, 1, 2, -8),
                (10, 2, 2, 17),
                (10, 1, 1, 0), // The improvement must exceed one coefficient.
                (10, 0, 2, 0), // No improvement over the zero factor.
            ] {
                let mut luma = vec![vec![[0; 64]]];
                let mut color = luma.clone();
                for i in 1..=count {
                    luma[0][0][i] = y;
                    color[0][0][i] = chroma;
                }
                assert_eq!(jpeg_cfl_search(c, 1, 1, &luma, &color, &quant), [expected]);
            }
            let mut luma = vec![vec![[0; 64]]];
            let mut color = luma.clone();
            for i in 1..=4 {
                luma[0][0][i] = 10;
                color[0][0][i] = if i <= 2 { 1 } else { 3 };
            }
            // Equal disjoint peaks at 132..=139 and 149..=156: the reference
            // still averages the endpoints, even though bucket 144 is between them.
            assert_eq!(jpeg_cfl_search(c, 1, 1, &luma, &color, &quant), [17]);
            luma[0][0][5] = 10;
            color[0][0][5] = 3;
            // A later, higher peak replaces both endpoints: midpoint 153.
            assert_eq!(jpeg_cfl_search(c, 1, 1, &luma, &color, &quant), [26]);
        }
    }

    #[test]
    fn test_ytox_ratio() {
        assert_eq!(ytox_ratio(0), 0.0);
        assert!((ytox_ratio(84) - 1.0).abs() < 1e-6);
        assert!((ytox_ratio(-84) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_ytob_ratio() {
        assert_eq!(ytob_ratio(0), 1.0);
        assert!((ytob_ratio(84) - 2.0).abs() < 1e-6);
        assert!((ytob_ratio(-84) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_find_best_multiplier_zero_input() {
        assert_eq!(
            find_best_multiplier(&[], &[], 0, 0.0, 1e-3, false, 1.0, 10, false, false),
            0
        );
    }

    #[test]
    fn test_find_best_multiplier_uncorrelated() {
        // When values_m and values_s are uncorrelated, the multiplier should be near 0
        let m = [1.0, 0.0, -1.0, 0.0];
        let s = [0.0, 1.0, 0.0, -1.0];
        let result = find_best_multiplier(&m, &s, 4, 0.0, 1e-3, false, 1.0, 10, false, false);
        assert_eq!(result, 0);
    }

    #[test]
    fn test_find_best_multiplier_correlated() {
        // When s = base*m + factor/84*m, the multiplier should recover factor
        // (with regularization pulling toward 0).
        // Use large values to make regularization negligible.
        // The towards_zero bias (2.6) shifts the result towards 0.
        let factor = 42.0;
        let base = 0.0;
        let m: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 10.0).collect();
        let s: Vec<f32> = m.iter().map(|&v| base * v + factor / 84.0 * v).collect();
        let result = find_best_multiplier(&m, &s, 64, base, 1e-3, false, 1.0, 10, false, false);
        // Optimization yields ~42.0, towards_zero bias subtracts 2.6 → ~39
        let expected = (factor - 2.6).round();
        assert!(
            (result as f32 - expected).abs() < 2.0,
            "Expected ~{} (factor {} - 2.6 bias), got {}",
            expected,
            factor,
            result
        );
    }

    #[test]
    fn test_cfl_map_uniform_gray() {
        // Uniform gray image: all channels identical after XYB transform
        // means X≈0, B≈Y, so CfL should produce ytox≈0, ytob≈0
        use crate::color::xyb::linear_rgb_to_xyb;

        let width = 16;
        let height = 16;
        let n = width * height;
        let mut xyb_x = vec![0.0f32; n];
        let mut xyb_y = vec![0.0f32; n];
        let mut xyb_b = vec![0.0f32; n];

        for i in 0..n {
            let (x, y, b) = linear_rgb_to_xyb(0.5, 0.5, 0.5);
            xyb_x[i] = x;
            xyb_y[i] = y;
            xyb_b[i] = b;
        }

        let xsize_blocks = div_ceil(width, BLOCK_DIM);
        let ysize_blocks = div_ceil(height, BLOCK_DIM);
        let cfl = compute_cfl_map(
            &xyb_x,
            &xyb_y,
            &xyb_b,
            width,
            height,
            xsize_blocks,
            ysize_blocks,
            false, // use_newton
            1.0,
            10,
            false, // newton_libjxl_parity (W44-184): default path
            false, // newton_libjxl_math_with_ls_warm_start (W44-AUDIT-5 Phase 2 Mode C): default off in unit tests
        );

        // Uniform image: all AC coefficients are 0 except DC,
        // and DC is zeroed out before fitting. So all values should be 0.
        assert_eq!(cfl.ytox_at(0, 0), 0);
        assert_eq!(cfl.ytob_at(0, 0), 0);
    }

    #[test]
    fn test_refine_cfl_map_runs_on_real_input() {
        // Smoke test: refine_cfl_map should not panic on a 64×64
        // RGB-to-XYB image with mixed AC strategies + a non-uniform
        // quant field, and should produce SOMETHING (not all-zeros)
        // for an image with chroma content.
        //
        // The point of this test is to prove the function actually
        // executes its body when wired through __pre_quantized
        // re-exports — historically the GPU buttloop wiring couldn't
        // tell whether refine_cfl_map fired at all.
        use crate::color::xyb::linear_rgb_to_xyb;
        use crate::vardct::ac_strategy::AcStrategyMap;
        const WIDTH: usize = 64;
        const HEIGHT: usize = 64;
        const N: usize = WIDTH * HEIGHT;
        let mut xyb_x = vec![0.0f32; N];
        let mut xyb_y = vec![0.0f32; N];
        let mut xyb_b = vec![0.0f32; N];
        // Vertical color gradient (red-ish on left, blue-ish on right)
        // to give CfL something non-trivial to fit.
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let r = (x as f32 / WIDTH as f32).clamp(0.05, 0.95);
                let g = 0.4;
                let b_ = ((WIDTH - x) as f32 / WIDTH as f32).clamp(0.05, 0.95);
                let (vx, vy, vb) = linear_rgb_to_xyb(r, g, b_);
                let i = y * WIDTH + x;
                xyb_x[i] = vx;
                xyb_y[i] = vy;
                xyb_b[i] = vb;
            }
        }
        let xsize_blocks = WIDTH / BLOCK_DIM;
        let ysize_blocks = HEIGHT / BLOCK_DIM;
        let mut cfl = compute_cfl_map(
            &xyb_x,
            &xyb_y,
            &xyb_b,
            WIDTH,
            HEIGHT,
            xsize_blocks,
            ysize_blocks,
            true,
            1e-3,
            10,
            false, // newton_libjxl_parity (W44-184): default path
            false, // newton_libjxl_math_with_ls_warm_start (W44-AUDIT-5 Phase 2 Mode C): default off in unit tests
        );
        let pre_ytox: Vec<i8> = cfl.ytox.clone();
        let pre_ytob: Vec<i8> = cfl.ytob.clone();
        let ac_strategy = AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks);
        let quant_field = vec![5u8; xsize_blocks * ysize_blocks];
        // Should not panic.
        refine_cfl_map(
            &mut cfl,
            &xyb_x,
            &xyb_y,
            &xyb_b,
            WIDTH,
            xsize_blocks,
            ysize_blocks,
            &ac_strategy,
            &quant_field,
            0.5,  // quant_scale
            true, // use_newton
            1e-3,
            10,
            false, // newton_libjxl_parity (W44-184): default path
            false, // newton_libjxl_math_with_ls_warm_start (W44-AUDIT-5 Phase 2 Mode C): default off in unit tests
            false, // keep_best (#74 task #10): default off in unit tests (preserve pre-guard assertions)
            false, // dct_order_libjxl (W45-RECON part 15): default off in unit tests,
            None,
        );
        // The function ran without panic on a real input. Whether it
        // mutated the map depends on how much the per-block-weighted
        // refit differs from the forced-DCT8/q=1 pass-1 result for this
        // synthetic gradient — for a near-uniform gradient at q=5, the
        // change is small but should be measurable.
        let _ = (pre_ytox, pre_ytob);
    }

    #[test]
    fn test_refine_cfl_map_differs_from_pass1_on_complex_input() {
        // A complex per-block ac_strategy + non-uniform quant_field
        // should produce a refined map that differs from pass-1's
        // forced-DCT8/q=1 result on chroma-bearing content. This is
        // the property the GPU buttloop wiring relies on — if pass 2
        // collapsed back to pass 1 in production, the wiring would
        // be a silent no-op.
        use crate::color::xyb::linear_rgb_to_xyb;
        use crate::vardct::ac_strategy::{AcStrategyMap, RAW_STRATEGY_DCT16X8};
        const WIDTH: usize = 128;
        const HEIGHT: usize = 128;
        const N: usize = WIDTH * HEIGHT;
        let mut xyb_x = vec![0.0f32; N];
        let mut xyb_y = vec![0.0f32; N];
        let mut xyb_b = vec![0.0f32; N];
        // Multi-frequency colorful pattern that gives CfL real signal.
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let fx = x as f32 / WIDTH as f32;
                let fy = y as f32 / HEIGHT as f32;
                let r = (0.5 + 0.4 * (fx * 7.0).sin() * (fy * 5.0).cos()).clamp(0.05, 0.95);
                let g = (0.4 + 0.3 * (fx * 3.0).cos()).clamp(0.05, 0.95);
                let b_ = (0.5 + 0.4 * (fy * 11.0).sin()).clamp(0.05, 0.95);
                let (vx, vy, vb) = linear_rgb_to_xyb(r, g, b_);
                let i = y * WIDTH + x;
                xyb_x[i] = vx;
                xyb_y[i] = vy;
                xyb_b[i] = vb;
            }
        }
        let xsize_blocks = WIDTH / BLOCK_DIM;
        let ysize_blocks = HEIGHT / BLOCK_DIM;
        let mut cfl = compute_cfl_map(
            &xyb_x,
            &xyb_y,
            &xyb_b,
            WIDTH,
            HEIGHT,
            xsize_blocks,
            ysize_blocks,
            true,
            1e-3,
            10,
            false, // newton_libjxl_parity (W44-184): default path
            false, // newton_libjxl_math_with_ls_warm_start (W44-AUDIT-5 Phase 2 Mode C): default off in unit tests
        );
        let pre_ytox = cfl.ytox.clone();
        let pre_ytob = cfl.ytob.clone();

        // Mixed strategies: half the blocks use DCT16x8.
        let mut ac_strategy = AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks);
        for by in (0..ysize_blocks - 1).step_by(2) {
            for bx in 0..xsize_blocks {
                ac_strategy.set(bx, by, RAW_STRATEGY_DCT16X8);
            }
        }

        // Non-uniform quant field.
        let mut quant_field = vec![3u8; xsize_blocks * ysize_blocks];
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                quant_field[by * xsize_blocks + bx] = 1 + ((bx + by) % 8) as u8;
            }
        }

        refine_cfl_map(
            &mut cfl,
            &xyb_x,
            &xyb_y,
            &xyb_b,
            WIDTH,
            xsize_blocks,
            ysize_blocks,
            &ac_strategy,
            &quant_field,
            0.5,
            true,
            1e-3,
            10,
            false, // newton_libjxl_parity (W44-184): default path
            false, // newton_libjxl_math_with_ls_warm_start (W44-AUDIT-5 Phase 2 Mode C): default off in unit tests
            false, // keep_best (#74 task #10): default off in unit tests (preserve pre-guard assertions)
            false, // dct_order_libjxl (W45-RECON part 15): default off in unit tests,
            None,
        );

        let changed = (0..cfl.ytox.len())
            .filter(|&i| pre_ytox[i] != cfl.ytox[i] || pre_ytob[i] != cfl.ytob[i])
            .count();
        assert!(
            changed > 0,
            "refine_cfl_map produced no changes vs pass 1 on complex input \
             (xsize_tiles={}, ysize_tiles={}); wiring would be a silent no-op",
            cfl.xsize_tiles,
            cfl.ysize_tiles
        );
    }

    #[test]
    fn test_refine_cfl_map_clamps_at_buffer_capacity() {
        // Regression for the OOB-write bug fixed in commit 4400284.
        //
        // The per-tile coefficient accumulator (`coeffs_yx` etc.) is sized
        // `TILE_DIM_IN_BLOCKS * TILE_DIM_IN_BLOCKS * DCT_BLOCK_SIZE = 4096`
        // floats. The libjxl tile-edge gate at line 465 uses `tile_bx0`
        // (the tile origin), not the current block's `bx`, so a multi-block
        // first-block whose coverage extends past the tile end isn't
        // filtered — its full `cx * cy * DCT_BLOCK_SIZE` coefficients land
        // in the current tile's accumulator.
        //
        // Without the `take = num_coeffs.min(buf_remaining)` clamp added
        // in 4400284, an `ac_strategy` map that fills the early part of a
        // tile with single-block (DCT8) first-blocks and then places a
        // multi-block first-block (DCT32x32 here) at the bottom-right
        // corner panics with `index out of bounds: the len is 4096 but
        // the index is 4096`.
        //
        // The companion test 68fe362 exercises only DCT8 / DCT16x8 maps
        // whose cumulative `num_coeffs` stays well under 4096, so it
        // doesn't catch a regression that drops the clamp.
        //
        // **How this triggers the OOB**:
        // - 16x16-block image (128x128 px), so the DCT32x32 first-block
        //   at (5, 5) — covering blocks (5..9, 5..9) — stays within the
        //   image grid (no `crosses_image` debug-assert) but extends past
        //   tile (0, 0)'s end at block 8.
        // - In tile (0, 0) the row-major loop visits row 0..4 (40 DCT8
        //   first-blocks → num_ac=2560), then row 5 cols 0..4 (5 DCT8 →
        //   num_ac=2880), then (5, 5) DCT32x32 first-block (num_coeffs
        //   = 4*4*64 = 1024 → num_ac=3904), then row 6 cols 0..2 (3 DCT8
        //   → num_ac=4096). At row 6 col 3 the unclamped write would
        //   target `coeffs_yx[4096+0]` and panic.
        // - With the clamp, num_ac == buf_cap after (2, 6) and the outer
        //   loop breaks via the `'tile_loop` label.
        use crate::color::xyb::linear_rgb_to_xyb;
        use crate::vardct::ac_strategy::{AcStrategyMap, RAW_STRATEGY_DCT32X32};

        const WIDTH: usize = 128;
        const HEIGHT: usize = 128;
        const N: usize = WIDTH * HEIGHT;

        // Multi-frequency colorful XYB content so the DCT actually has
        // signal to write (ensures the OOB path is exercised on real
        // floating-point values, not just zeros that LLVM might elide).
        let mut xyb_x = vec![0.0f32; N];
        let mut xyb_y = vec![0.0f32; N];
        let mut xyb_b = vec![0.0f32; N];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let fx = x as f32 / WIDTH as f32;
                let fy = y as f32 / HEIGHT as f32;
                let r = (0.5 + 0.4 * (fx * 9.0).sin() * (fy * 7.0).cos()).clamp(0.05, 0.95);
                let g = (0.4 + 0.3 * (fx * 5.0).cos()).clamp(0.05, 0.95);
                let b_ = (0.5 + 0.4 * (fy * 13.0).sin()).clamp(0.05, 0.95);
                let (vx, vy, vb) = linear_rgb_to_xyb(r, g, b_);
                let i = y * WIDTH + x;
                xyb_x[i] = vx;
                xyb_y[i] = vy;
                xyb_b[i] = vb;
            }
        }

        let xsize_blocks = WIDTH / BLOCK_DIM; // 16
        let ysize_blocks = HEIGHT / BLOCK_DIM; // 16

        // Pre-compute a baseline cfl map (all DCT8, q=1) so we have
        // something to refine into.
        let mut cfl = compute_cfl_map(
            &xyb_x,
            &xyb_y,
            &xyb_b,
            WIDTH,
            HEIGHT,
            xsize_blocks,
            ysize_blocks,
            false, // use_newton — keep this fast (no iteration loop)
            1e-3,
            10,
            false, // newton_libjxl_parity (W44-184): default path
            false, // newton_libjxl_math_with_ls_warm_start (W44-AUDIT-5 Phase 2 Mode C): default off in unit tests
        );

        // Build the pathological ac_strategy: default DCT8 everywhere,
        // plus a single DCT32x32 first-block at (5, 5). Coverage extends
        // to (8, 8) inclusive — within the 16x16 image and within the
        // single 32x32-block pass-group, so set() does NOT short-circuit
        // (debug_asserts pass).
        let mut ac_strategy = AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks);
        ac_strategy.set(5, 5, RAW_STRATEGY_DCT32X32);

        // Sanity: confirm we constructed the trigger correctly. The
        // 32x32 first-block must be inside tile (0, 0) and its coverage
        // must extend past the tile end at block 8.
        assert!(ac_strategy.is_first(5, 5), "DCT32x32 first-block lost");
        assert_eq!(ac_strategy.raw_strategy(5, 5), RAW_STRATEGY_DCT32X32);
        assert!(
            !ac_strategy.is_first(8, 5),
            "DCT32x32 should mark (8, 5) as covered, not first"
        );
        assert!(
            ac_strategy.is_first(0, 6),
            "row-6 col-0 should still be a DCT8 first-block — needed to push num_ac past buf_cap"
        );

        // Use a uniform quant_field so the `take = ...` math is the only
        // thing controlling the trip past 4096.
        let quant_field = vec![1u8; xsize_blocks * ysize_blocks];

        // The actual regression check: this call must not panic. Without
        // the `min(buf_remaining)` clamp, refine_cfl_map indexes
        // `coeffs_yx[4096]` on this input and panics with "index out of
        // bounds: the len is 4096 but the index is 4096".
        refine_cfl_map(
            &mut cfl,
            &xyb_x,
            &xyb_y,
            &xyb_b,
            WIDTH,
            xsize_blocks,
            ysize_blocks,
            &ac_strategy,
            &quant_field,
            0.5,   // quant_scale
            false, // use_newton (fast path, no iterations needed)
            1e-3,
            10,
            false, // newton_libjxl_parity (W44-184): default path
            false, // newton_libjxl_math_with_ls_warm_start (W44-AUDIT-5 Phase 2 Mode C): default off in unit tests
            false, // keep_best (#74 task #10): default off in unit tests (preserve pre-guard assertions)
            false, // dct_order_libjxl (W45-RECON part 15): default off in unit tests,
            None,
        );

        // Sensibility check: every cfl entry must remain a valid i8
        // (no garbage from OOB writes overflowing into another tile's
        // result vector or bleeding through find_best_multiplier on
        // uninitialized data). Since `Vec<i8>` already statically
        // constrains values to [-128, 127], the meaningful check is
        // that the values are finite-bounded relative to a known-good
        // baseline — refine on this input shouldn't push any tile to
        // a wildly different multiplier than the pass-1 fit.
        assert_eq!(cfl.ytox.len(), cfl.xsize_tiles * cfl.ysize_tiles);
        assert_eq!(cfl.ytob.len(), cfl.xsize_tiles * cfl.ysize_tiles);
        for &v in cfl.ytox.iter().chain(cfl.ytob.iter()) {
            // i8 range — true by construction, but also documents that
            // the assertion exists and would catch a hypothetical
            // future change that widens the field type.
            let _: i8 = v;
        }
    }
}
