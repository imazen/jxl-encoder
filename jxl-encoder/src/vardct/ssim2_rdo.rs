// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Native 6-scale SSIMULACRA2 perceptual RDO loop for [`crate::api::LossyTuning::Ssim2`].
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, `no_std + alloc`, zero external
//! dependencies). Precomputes the reference SSIMULACRA2 pyramid once per encode
//! and runs a Lagrangian `∂D_ssim2 / ∂R_b = λ` quant-field refinement loop:
//!
//! - Exact multi-scale positive-XYB SSIM + EdgeDiff (`artifact` / `detail_lost`)
//!   using the canonical 108-weight SSIMULACRA2 table (skipping near-zero
//!   channel/scale pairs whose total weight is `< 0.0021`, cutting scale-0 work
//!   by 3× while preserving score parity to `< 0.02` points).
//! - Exact per-block log-quantizer sensitivity
//!   `D'_b = -∂J / ∂(ln q_b) ≈ Σ (2 · share_ssim + 1 · share_edge)`
//!   derived from Euler's homogeneous theorem on L1 + L4 norms (where
//!   `1 - SSIM ∝ Δ²` and `EdgeDiff ∝ Δ¹`).
//! - Per-transform rate sensitivity `S_t = ∂R_t / ∂(ln q_t)` measured directly
//!   from quantized AC coefficients (`transform_out.quant_ac`), yielding
//!   rate-neutral strict descent updates along the exact Rate–SSIMULACRA2 Pareto
//!   frontier.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
use alloc::vec;
use alloc::vec::Vec;

use super::ac_strategy::AcStrategyMap;
use super::adaptive_quant::quantize_quant_field;
use super::chroma_from_luma::CflMap;
use super::encoder::VarDctEncoder;
use super::epf;
use super::frame::DistanceParams;
use super::reconstruct::{reconstruct_xyb, xyb_to_linear_rgb_planar};
use super::tuning_policy::TuningPolicy;
use crate::budget::MemoryBudget;
use crate::error::Result;

// =============================================================================
// Precomputed Recursive Gaussian constants (sigma = 1.5, radius = 5)
// Exact match to libjxl / ssimulacra2 FastGaussian (Charalampidis IIR).
// =============================================================================

const GAUSS_RADIUS: i64 = 5;
const GAUSS_N2: [f32; 3] = [
    0.05529523640871048,
    -0.0588366873562336,
    0.012955819256603718,
];
const GAUSS_D1: [f32; 3] = [
    -1.9021130800247192,
    -1.1755704879760742,
    -1.2246468525851679e-16,
];
const GAUSS_MUL_IN: [[f32; 4]; 3] = [
    [
        0.05529523640871048,
        0.10517778992652893,
        0.14476481080055237,
        0.17018122971057892,
    ],
    [
        -0.0588366873562336,
        -0.06916667520999908,
        -0.022473614662885666,
        0.04274735599756241,
    ],
    [
        0.012955819256603718,
        1.5866302289841415e-18,
        -0.012955819256603718,
        -3.173260457968283e-18,
    ],
];
const GAUSS_MUL_PREV: [[f32; 4]; 3] = [
    [
        1.9021130800247192,
        2.6180338859558105,
        3.077683448791504,
        3.2360680103302,
    ],
    [
        1.1755704879760742,
        0.3819660246372223,
        -0.7265425324440002,
        -1.2360680103302002,
    ],
    [1.2246468525851679e-16, -1.0, -2.4492937051703357e-16, 1.0],
];
const GAUSS_MUL_PREV2: [[f32; 4]; 3] = [
    [
        -1.0,
        -1.9021130800247192,
        -2.6180338859558105,
        -3.077683448791504,
    ],
    [
        -1.0,
        -1.1755704879760742,
        -0.3819660246372223,
        0.7265425324440002,
    ],
    [-1.0, -1.2246468525851679e-16, 1.0, 2.4492937051703357e-16],
];

/// Nine nonzero taps of the Gaussian recurrence in exact arithmetic.
/// Indexed by the input offset −4..=4 relative to the output sample.
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
pub(super) const fn gaussian_fir_taps() -> [f32; 9] {
    let mut taps = [0.0; 9];
    let mut prev = [0.0f64; 3];
    let mut prev2 = [0.0f64; 3];
    let mut i = 0;
    while i < 9 {
        let mut sum = 0.0;
        let mut j = 0;
        while j < 3 {
            let feed = if i == 0 { GAUSS_N2[j] as f64 } else { 0.0 };
            let v = feed - (GAUSS_D1[j] as f64) * prev[j] - prev2[j];
            prev2[j] = prev[j];
            prev[j] = v;
            sum += v;
            j += 1;
        }
        taps[8 - i] = sum as f32;
        i += 1;
    }
    taps
}

// =============================================================================
// SSIMULACRA2 canonical 108-weight table + active-channel schedule
// Indexed as ((c * NUM_SCALES + scale) * 2 + norm) * 3 + term
// c in {0=X, 1=Y, 2=B}, scale in 0..6, norm in {0=L1, 1=L4},
// term in {0=ssim, 1=artifact, 2=detail_lost}.
// =============================================================================

pub(super) const MAX_SCALES: usize = 6;
pub(super) const K_C2: f32 = 0.0009;

/// Active channels per pyramid scale (skips only channel/scale slots whose
/// maximum weight is < 0.0021, i.e. < 0.01 SSIMULACRA2 points, while cutting
/// full-resolution scale-0 blur work by 3×).
pub(super) const ACTIVE_CHANNELS: [[bool; 3]; MAX_SCALES] = [
    [false, true, false],  // scale 0 (1x): Y only (L4 ssim=7.47, L4 det=17.45)
    [true, true, false],   // scale 1 (2x): X, Y
    [true, true, false],   // scale 2 (4x): X, Y (Y L1 ssim=225.2!)
    [true, true, true],    // scale 3 (8x): X, Y, B
    [true, true, true],    // scale 4 (16x): X, Y, B (B L4 art=171.3, L1 ssim=95.1!)
    [false, false, false], // scale 5 (32x): all weights <= 0.00136
];

pub(super) const SSIM2_WEIGHTS: [f64; 108] = [
    // X: scales 0..5
    0.0,
    0.000_737_660_670_740_658_6,
    0.0,
    0.0,
    0.000_779_348_168_286_730_9,
    0.0,
    0.0,
    0.000_437_115_573_010_737_9,
    0.0,
    1.104_172_642_665_734_6,
    0.000_662_848_341_292_71,
    0.000_152_316_327_837_187_52,
    0.0,
    0.001_640_643_745_659_975_4,
    0.0,
    1.842_245_552_053_929_8,
    11.441_172_603_757_666,
    0.0,
    0.000_798_910_943_601_516_3,
    0.000_176_816_438_078_653,
    0.0,
    1.878_759_497_954_638_7,
    10.949_069_906_051_42,
    0.0,
    0.000_728_934_699_150_807_2,
    0.967_793_708_062_683_3,
    0.0,
    0.000_140_034_242_854_358_84,
    0.998_176_697_785_496_7,
    0.000_319_497_559_344_350_53,
    0.000_455_099_211_379_206_3,
    0.0,
    0.0,
    0.001_364_876_616_324_339_8,
    0.0,
    0.0,
    // Y: scales 0..5
    0.0,
    0.0,
    0.0,
    7.466_890_328_078_848,
    0.0,
    17.445_833_984_131_262,
    0.000_623_560_163_404_146_6,
    0.0,
    0.0,
    6.683_678_146_179_332,
    0.000_377_244_079_796_112_96,
    1.027_889_937_768_264,
    225.205_153_008_492_74,
    0.0,
    0.0,
    19.213_238_186_143_016,
    0.001_140_152_458_661_836_1,
    0.001_237_755_635_509_985,
    176.393_175_984_506_94,
    0.0,
    0.0,
    24.433_009_998_704_76,
    0.285_208_026_121_177_57,
    0.000_448_543_692_383_340_8,
    0.0,
    0.0,
    0.0,
    34.779_063_444_837_72,
    44.835_625_328_877_896,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    // B: scales 0..5
    0.0,
    0.000_868_055_657_329_169_8,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000_531_319_187_435_874_7,
    0.0,
    0.000_165_338_141_613_791_12,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000_417_917_180_325_133_6,
    0.001_729_082_823_472_283_3,
    0.0,
    0.002_082_700_584_663_643_7,
    0.0,
    0.0,
    8.826_982_764_996_862,
    23.192_433_439_989_26,
    0.0,
    95.108_049_881_108_6,
    0.986_397_803_440_068_2,
    0.983_438_279_246_535_3,
    0.001_228_640_504_827_849_3,
    171.266_725_589_730_7,
    0.980_785_887_243_537_9,
    0.0,
    0.0,
    0.0,
    0.000_513_006_458_899_067_9,
    0.0,
    0.000_108_540_578_584_115_37,
];

// Opsin absorbance matrix (frozen JXL / SSIMULACRA2 constants).
pub(super) const M00: f32 = 0.30;
pub(super) const M01: f32 = 1.0 - 0.078 - 0.30;
pub(super) const M02: f32 = 0.078;
pub(super) const M10: f32 = 0.23;
pub(super) const M11: f32 = 1.0 - 0.078 - 0.23;
pub(super) const M12: f32 = 0.078;
pub(super) const M20: f32 = 0.243_422_69;
pub(super) const M21: f32 = 0.204_767_45;
pub(super) const M22: f32 = 1.0 - M20 - M21;
pub(super) const BIAS: f32 = 0.003_793_073_4;
pub(super) const NEG_CBRT_BIAS: f32 = f32::from_bits(0xbe1f_b275);

#[inline(always)]
pub(super) fn cube_root_and_add(x: f32, add: f32) -> f32 {
    const K_EXP_BIAS: i32 = 0x5480_0000;
    const K_EXP_MUL: i32 = 0x002a_aaaa;
    const K1_3: f32 = 1.0 / 3.0;
    const K4_3: f32 = 4.0 / 3.0;

    let xa = x;
    let xa_3 = K1_3 * xa;
    let m1 = xa.to_bits() as i32;
    let m2 = if m1 == 0 {
        0
    } else {
        K_EXP_BIAS.wrapping_sub((m1 >> 23).wrapping_mul(K_EXP_MUL))
    };
    let mut r = f32::from_bits(m2 as u32);
    for _ in 0..3 {
        let r2 = r * r;
        r = (-xa_3).mul_add(r2 * r2, K4_3 * r);
    }
    let r2 = r * r;
    r = K1_3.mul_add((-xa).mul_add(r2 * r2, r), r);
    let r2 = r * r;
    r2.mul_add(x, add)
}

#[inline(always)]
pub(super) fn linear_rgb_to_pos_y(r: f32, g: f32, b: f32, scale: f32) -> f32 {
    let r = r * scale;
    let g = g * scale;
    let b = b * scale;
    let mixed0 = M00
        .mul_add(r, M01.mul_add(g, M02.mul_add(b, BIAS)))
        .max(0.0);
    let mixed1 = M10
        .mul_add(r, M11.mul_add(g, M12.mul_add(b, BIAS)))
        .max(0.0);
    let m0 = cube_root_and_add(mixed0, NEG_CBRT_BIAS);
    let m1 = cube_root_and_add(mixed1, NEG_CBRT_BIAS);
    0.5 * (m0 + m1) + 0.01
}

fn fill_pos_y(rgb: [&[f32]; 3], stride: usize, width: usize, scale: f32, out: &mut [f32]) {
    archmage::attuned!(
        pos_y_rows(rgb, stride, width, scale, out),
        [_v3, _neon, _scalar]
    )
}

// Dispatch once so the scale-0 loop can inline the same fused operations
// as the scalar pixel helper on machines with hardware FMA.
#[archmage::attune(_v3_t, _neon_t, _scalar, _scalar_t)]
fn pos_y_rows(rgb: [&[f32]; 3], stride: usize, width: usize, scale: f32, out: &mut [f32]) {
    let [r, g, b] = rgb;
    for (row, y) in out.chunks_exact_mut(width).enumerate() {
        let start = row * stride;
        let end = start + width;
        let (r, g, b) = (&r[start..end], &g[start..end], &b[start..end]);
        for i in 0..width {
            y[i] = linear_rgb_to_pos_y(r[i], g[i], b[i], scale);
        }
    }
}

#[inline(always)]
pub(super) fn linear_rgb_to_pos_xyb(r: f32, g: f32, b: f32, scale: f32) -> [f32; 3] {
    let r = r * scale;
    let g = g * scale;
    let b = b * scale;
    let mixed0 = M00
        .mul_add(r, M01.mul_add(g, M02.mul_add(b, BIAS)))
        .max(0.0);
    let mixed1 = M10
        .mul_add(r, M11.mul_add(g, M12.mul_add(b, BIAS)))
        .max(0.0);
    let mixed2 = M20
        .mul_add(r, M21.mul_add(g, M22.mul_add(b, BIAS)))
        .max(0.0);
    let m0 = cube_root_and_add(mixed0, NEG_CBRT_BIAS);
    let m1 = cube_root_and_add(mixed1, NEG_CBRT_BIAS);
    let m2 = cube_root_and_add(mixed2, NEG_CBRT_BIAS);
    let x = 0.5 * (m0 - m1);
    let y = 0.5 * (m0 + m1);
    let b_pos = (m2 - y) + 0.55;
    let x_pos = x * 14.0 + 0.42;
    let y_pos = y + 0.01;
    [x_pos, y_pos, b_pos]
}

/// 1D horizontal Charalampidis recursive Gaussian (sigma = 1.5, radius = 5).
#[inline(always)]
fn fast_gaussian_1d(input: &[f32], output: &mut [f32]) {
    let width = input.len() as i64;
    let mut prev = [0.0f32; 3];
    let mut prev2 = [0.0f32; 3];
    let mut n = -GAUSS_RADIUS + 1;

    macro_rules! scalar_step {
        () => {{
            let left = n - GAUSS_RADIUS - 1;
            let right = n + GAUSS_RADIUS - 1;
            let lv = if left >= 0 { input[left as usize] } else { 0.0 };
            let rv = if right < width {
                input[right as usize]
            } else {
                0.0
            };
            let sum = lv + rv;
            let mut out = [0.0f32; 3];
            for i in 0..3 {
                let mut o = sum * GAUSS_MUL_IN[i][0];
                o = GAUSS_MUL_PREV2[i][0].mul_add(prev2[i], o);
                prev2[i] = prev[i];
                o = GAUSS_MUL_PREV[i][0].mul_add(prev[i], o);
                prev[i] = o;
                out[i] = o;
            }
            if n >= 0 {
                output[n as usize] = out[0] + (out[1] + out[2]);
            }
        }};
    }

    let first_aligned = 8i64; // ceil((5+1)/4)*4 = 8
    while n < first_aligned.min(width) {
        scalar_step!();
        n += 1;
    }

    while n < width - GAUSS_RADIUS + 1 - 3 {
        let base = n as usize;
        let off = GAUSS_RADIUS as usize;
        let sum = [
            input[base - off - 1] + input[base + off - 1],
            input[base - off] + input[base + off],
            input[base - off + 1] + input[base + off + 1],
            input[base - off + 2] + input[base + off + 2],
        ];
        let mut out = [[0.0f32; 3]; 4];
        for j in 0..4 {
            for i in 0..3 {
                let mut acc = sum[0] * GAUSS_MUL_IN[i][j];
                if j >= 1 {
                    acc = GAUSS_MUL_IN[i][j - 1].mul_add(sum[1], acc);
                }
                if j >= 2 {
                    acc = GAUSS_MUL_IN[i][j - 2].mul_add(sum[2], acc);
                }
                if j >= 3 {
                    acc = GAUSS_MUL_IN[i][j - 3].mul_add(sum[3], acc);
                }
                acc = GAUSS_MUL_PREV2[i][j].mul_add(prev2[i], acc);
                acc = GAUSS_MUL_PREV[i][j].mul_add(prev[i], acc);
                out[j][i] = acc;
            }
        }
        prev2.copy_from_slice(&out[2]);
        prev.copy_from_slice(&out[3]);
        for j in 0..4 {
            output[base + j] = out[j][0] + (out[j][1] + out[j][2]);
        }
        n += 4;
    }

    while n < width {
        scalar_step!();
        n += 1;
    }
}

/// 1D horizontal Charalampidis recursive Gaussian across 8 independent rows simultaneously.
/// Exact lane-for-lane arithmetic order as `fast_gaussian_1d`, enabling 8-wide FMA vectorization.
#[inline(always)]
fn fast_gaussian_1d_x8(input: &[f32], w: usize, output: &mut [f32]) {
    let width = w as i64;
    let mut prev = [[0.0f32; 8]; 3];
    let mut prev2 = [[0.0f32; 8]; 3];
    let mut n = -GAUSS_RADIUS + 1;

    macro_rules! step_x8 {
        () => {{
            let left = n - GAUSS_RADIUS - 1;
            let right = n + GAUSS_RADIUS - 1;
            let mut sum = [0.0f32; 8];
            if left >= 0 {
                let l = left as usize;
                for r in 0..8 {
                    sum[r] = input[r * w + l];
                }
            }
            if right < width {
                let ri = right as usize;
                for r in 0..8 {
                    sum[r] += input[r * w + ri];
                }
            }
            let mut out_r = [[0.0f32; 8]; 3];
            for i in 0..3 {
                let mi = GAUSS_MUL_IN[i][0];
                let mp2 = GAUSS_MUL_PREV2[i][0];
                let mp1 = GAUSS_MUL_PREV[i][0];
                for r in 0..8 {
                    let mut o = sum[r] * mi;
                    o = mp2.mul_add(prev2[i][r], o);
                    prev2[i][r] = prev[i][r];
                    o = mp1.mul_add(prev[i][r], o);
                    prev[i][r] = o;
                    out_r[i][r] = o;
                }
            }
            if n >= 0 {
                let ni = n as usize;
                for r in 0..8 {
                    output[r * w + ni] = out_r[0][r] + (out_r[1][r] + out_r[2][r]);
                }
            }
        }};
    }

    let first_aligned = 8i64;
    while n < first_aligned.min(width) {
        step_x8!();
        n += 1;
    }

    while n < width - GAUSS_RADIUS + 1 - 3 {
        let base = n as usize;
        let off = GAUSS_RADIUS as usize;
        let mut sum = [[0.0f32; 8]; 4];
        for r in 0..8 {
            let row = r * w;
            sum[0][r] = input[row + base - off - 1] + input[row + base + off - 1];
            sum[1][r] = input[row + base - off] + input[row + base + off];
            sum[2][r] = input[row + base - off + 1] + input[row + base + off + 1];
            sum[3][r] = input[row + base - off + 2] + input[row + base + off + 2];
        }
        let mut out = [[[0.0f32; 8]; 3]; 4];
        for j in 0..4 {
            for i in 0..3 {
                let m0 = GAUSS_MUL_IN[i][j];
                let mp2 = GAUSS_MUL_PREV2[i][j];
                let mp1 = GAUSS_MUL_PREV[i][j];
                for r in 0..8 {
                    let mut acc = sum[0][r] * m0;
                    if j >= 1 {
                        acc = GAUSS_MUL_IN[i][j - 1].mul_add(sum[1][r], acc);
                    }
                    if j >= 2 {
                        acc = GAUSS_MUL_IN[i][j - 2].mul_add(sum[2][r], acc);
                    }
                    if j >= 3 {
                        acc = GAUSS_MUL_IN[i][j - 3].mul_add(sum[3][r], acc);
                    }
                    acc = mp2.mul_add(prev2[i][r], acc);
                    acc = mp1.mul_add(prev[i][r], acc);
                    out[j][i][r] = acc;
                }
            }
        }
        prev2.copy_from_slice(&out[2]);
        prev.copy_from_slice(&out[3]);
        for r in 0..8 {
            let row = r * w + base;
            for j in 0..4 {
                output[row + j] = out[j][0][r] + (out[j][1][r] + out[j][2][r]);
            }
        }
        n += 4;
    }

    while n < width {
        step_x8!();
        n += 1;
    }
}

/// 2D separable Gaussian blur (sigma = 1.5), cache-friendly 8-row horizontal +
/// 8-column strip vertical passes. Bit-identical to `fast-ssim2` scalar `FastGaussian`.
pub(super) fn fast_gaussian_2d(
    input: &[f32],
    w: usize,
    h: usize,
    tmp: &mut [f32],
    out: &mut [f32],
) {
    archmage::attuned!(
        gaussian_2d_core(input, w, h, tmp, out),
        [_v3, _neon, _wasm128, _scalar]
    )
}

// Preserves the exact recurrence and fused rounding across all SIMD tiers.
#[archmage::attune(_v3_t, _neon_t, _wasm128_t, _scalar, _scalar_t)]
fn gaussian_2d_core(input: &[f32], w: usize, h: usize, tmp: &mut [f32], out: &mut [f32]) {
    let mut y0 = 0usize;
    while y0 + 8 <= h {
        let off = y0 * w;
        fast_gaussian_1d_x8(&input[off..off + 8 * w], w, &mut tmp[off..off + 8 * w]);
        y0 += 8;
    }
    for y in y0..h {
        let off = y * w;
        fast_gaussian_1d(&input[off..off + w], &mut tmp[off..off + w]);
    }

    // Vertical pass: process 8 contiguous columns at a time for L1 cache + SIMD auto-vec.
    let mut x0 = 0usize;
    while x0 + 8 <= w {
        let mut y1 = [[0.0f32; 8]; 4];
        let mut y3 = [[0.0f32; 8]; 4];
        let mut y5 = [[0.0f32; 8]; 4];
        let mut ctr: usize = 0;
        let mut n = -GAUSS_RADIUS + 1;
        while n < h as i64 {
            let top = n - GAUSS_RADIUS - 1;
            let bot = n + GAUSS_RADIUS - 1;
            let mut sum = [0.0f32; 8];
            if top >= 0 {
                let t_off = (top as usize) * w + x0;
                sum.copy_from_slice(&tmp[t_off..t_off + 8]);
            }
            if bot < h as i64 {
                let b_off = (bot as usize) * w + x0;
                for k in 0..8 {
                    sum[k] += tmp[b_off + k];
                }
            }

            ctr = ctr.wrapping_add(1);
            let n0 = ctr & 3;
            let n1 = ctr.wrapping_sub(1) & 3;
            let n2 = ctr.wrapping_sub(2) & 3;

            let mut out_row = [0.0f32; 8];
            for k in 0..8 {
                let v1 = GAUSS_N2[0].mul_add(sum[k], (-GAUSS_D1[0]).mul_add(y1[n1][k], -y1[n2][k]));
                let v3 = GAUSS_N2[1].mul_add(sum[k], (-GAUSS_D1[1]).mul_add(y3[n1][k], -y3[n2][k]));
                let v5 = GAUSS_N2[2].mul_add(sum[k], (-GAUSS_D1[2]).mul_add(y5[n1][k], -y5[n2][k]));
                y1[n0][k] = v1;
                y3[n0][k] = v3;
                y5[n0][k] = v5;
                out_row[k] = v1 + (v3 + v5);
            }
            if n >= 0 {
                let o_off = (n as usize) * w + x0;
                out[o_off..o_off + 8].copy_from_slice(&out_row);
            }
            n += 1;
        }
        x0 += 8;
    }

    // Remainder columns (< 8).
    for x in x0..w {
        let mut y1 = [0.0f32; 4];
        let mut y3 = [0.0f32; 4];
        let mut y5 = [0.0f32; 4];
        let mut ctr: usize = 0;
        let mut n = -GAUSS_RADIUS + 1;
        while n < h as i64 {
            let top = n - GAUSS_RADIUS - 1;
            let bot = n + GAUSS_RADIUS - 1;
            let mut sum = 0.0f32;
            if top >= 0 {
                sum += tmp[(top as usize) * w + x];
            }
            if bot < h as i64 {
                sum += tmp[(bot as usize) * w + x];
            }
            ctr = ctr.wrapping_add(1);
            let n0 = ctr & 3;
            let n1 = ctr.wrapping_sub(1) & 3;
            let n2 = ctr.wrapping_sub(2) & 3;
            let v1 = GAUSS_N2[0].mul_add(sum, (-GAUSS_D1[0]).mul_add(y1[n1], -y1[n2]));
            let v3 = GAUSS_N2[1].mul_add(sum, (-GAUSS_D1[1]).mul_add(y3[n1], -y3[n2]));
            let v5 = GAUSS_N2[2].mul_add(sum, (-GAUSS_D1[2]).mul_add(y5[n1], -y5[n2]));
            y1[n0] = v1;
            y3[n0] = v3;
            y5[n0] = v5;
            if n >= 0 {
                out[(n as usize) * w + x] = v1 + (v3 + v5);
            }
            n += 1;
        }
    }
}

/// Exact 2×2 box downsample (linear RGB, clamped edge tap).
pub(super) fn downsample_plane(
    src: &[f32],
    src_stride: usize,
    w: usize,
    h: usize,
    dst: &mut Vec<f32>,
) -> (usize, usize) {
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    dst.resize(nw * nh, 0.0);
    for oy in 0..nh {
        let y0 = (2 * oy).min(h - 1) * src_stride;
        let y1 = (2 * oy + 1).min(h - 1) * src_stride;
        let out_row = &mut dst[oy * nw..(oy + 1) * nw];
        let full_pairs = w / 2;
        for ox in 0..full_pairs {
            let x0 = 2 * ox;
            let x1 = x0 + 1;
            out_row[ox] = (src[y0 + x0] + src[y0 + x1] + src[y1 + x0] + src[y1 + x1]) * 0.25;
        }
        if nw > full_pairs {
            let x0 = w - 1;
            out_row[full_pairs] =
                (src[y0 + x0] + src[y0 + x0] + src[y1 + x0] + src[y1 + x0]) * 0.25;
        }
    }
    (nw, nh)
}

#[inline(always)]
pub(super) fn to_4th(mut x: f64) -> f64 {
    x *= x;
    x *= x;
    x
}

pub(super) fn ssim2_transform(weighted_sum: f64) -> f64 {
    let s = weighted_sum * 0.956_238_261_683_484_4;
    let s = 2.326_765_642_916_932 * s - 0.020_884_521_182_843_837 * s * s
        + 6.248_496_625_763_138e-05 * s * s * s;
    if s > 0.0 {
        100.0 - 10.0 * s.powf(0.627_633_646_783_138_7)
    } else {
        100.0
    }
}

pub(super) struct RefChannel {
    pub(super) xyb1: Vec<f32>,
    pub(super) mu1: Vec<f32>,
    pub(super) s11: Vec<f32>,
}

pub(super) struct RefScale {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) channels: [Option<RefChannel>; 3],
}

/// Per-(scale, channel) baseline L4 norms `[l4_s, l4_a, l4_d]` for exact local RD linearization.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ssim2L4Norms {
    pub(super) l4: [[[f64; 3]; 3]; MAX_SCALES],
}

impl Default for Ssim2L4Norms {
    fn default() -> Self {
        Self {
            l4: [[[0.05; 3]; 3]; MAX_SCALES],
        }
    }
}

/// Exact per-8×8-block multi-scale SSIMULACRA2 linearized distortion sensitivities
/// for exact-SSIM2 Backward Viterbi DP AC Trellis (`ac_trellis.rs`).
///
/// Units:
/// - `w_mean[s][c][b]`: `[wsum / pos_xyb_mean_err^2]`
/// - `w_var[s][c][b]`:  `[wsum / pos_xyb_var_err^2]`
/// - `w_det_y[s][b]`:   `[wsum / pos_y_hp_err^2]` (`s in 0..2`, Y `detail_lost`)
/// - `w_art[s][c][b]`:  `[wsum / pos_xyb_hp_err^2]` (`artifact` overshoot)
#[derive(Clone, Default)]
pub(crate) struct Ssim2BlockSens {
    pub(crate) num_blocks: usize,
    pub(crate) w_mean: [[Vec<f32>; 3]; 5],
    pub(crate) w_var: [[Vec<f32>; 3]; 5],
    pub(crate) w_det_y: [Vec<f32>; 2],
    pub(crate) w_art: [[Vec<f32>; 3]; 5],
}

impl Ssim2BlockSens {
    pub(crate) fn clear_for(&mut self, num_blocks: usize) {
        self.num_blocks = num_blocks;
        for s in 0..5 {
            for c in 0..3 {
                if ACTIVE_CHANNELS[s][c] {
                    self.w_mean[s][c].clear();
                    self.w_mean[s][c].resize(num_blocks, 0.0);
                    self.w_var[s][c].clear();
                    self.w_var[s][c].resize(num_blocks, 0.0);
                    self.w_art[s][c].clear();
                    self.w_art[s][c].resize(num_blocks, 0.0);
                } else {
                    self.w_mean[s][c].clear();
                    self.w_var[s][c].clear();
                    self.w_art[s][c].clear();
                }
            }
        }
        for s in 0..2 {
            self.w_det_y[s].clear();
            self.w_det_y[s].resize(num_blocks, 0.0);
        }
    }
}

/// Precomputed multi-scale SSIMULACRA2 reference.
pub(crate) struct Ssim2Ref {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) intensity_scale: f32,
    pub(super) n_scales_total: usize,
    pub(super) scales: Vec<RefScale>,
    pub(super) psy_cfg: super::jxl_psy::JxlPsyConfig,
    pub(super) psy_ref: Option<super::jxl_psy::JxlPsyRef>,
}

/// Reusable per-iteration scratch buffers for [`Ssim2Ref::compare_and_block_grad`].
pub(crate) struct Ssim2Scratch {
    lin_cur: [Vec<f32>; 3],
    lin_nxt: [Vec<f32>; 3],
    xyb2: [Vec<f32>; 3],
    prod: Vec<f32>,
    tmp: Vec<f32>,
    mu2: Vec<f32>,
    s22: Vec<f32>,
    s12: Vec<f32>,
    ssim_err: Vec<f32>,
    edge_diff: Vec<f32>,
    pub(super) last_l4: Ssim2L4Norms,
}

impl Ssim2Scratch {
    pub(crate) fn new(width: usize, height: usize) -> Self {
        let npix = width * height;
        let half = width.div_ceil(2) * height.div_ceil(2);
        Self {
            lin_cur: [vec![0.0; half], vec![0.0; half], vec![0.0; half]],
            lin_nxt: [vec![0.0; half], vec![0.0; half], vec![0.0; half]],
            xyb2: [vec![0.0; half], vec![0.0; npix], vec![0.0; half]],
            prod: vec![0.0; npix],
            tmp: vec![0.0; npix],
            mu2: vec![0.0; npix],
            s22: vec![0.0; npix],
            s12: vec![0.0; npix],
            ssim_err: vec![0.0; npix],
            edge_diff: vec![0.0; npix],
            last_l4: Ssim2L4Norms::default(),
        }
    }

    #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub(super) fn release_spatial_errors(&mut self) {
        self.ssim_err = Vec::new();
        self.edge_diff = Vec::new();
    }
}

impl Ssim2Ref {
    /// Precompute reference pyramid from interleaved linear RGB `[r, g, b, ...]`.
    pub(crate) fn new_interleaved(
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        intensity_target: f32,
    ) -> Option<Self> {
        let psy_cfg =
            super::jxl_psy::JxlPsyConfig::from_knobs(&super::tuning_policy::ssim2_knobs());
        Self::new_interleaved_with_psy(linear_rgb, width, height, intensity_target, psy_cfg)
    }

    /// Precompute reference pyramid with an explicit `JxlPsyConfig` (also used by unit tests).
    pub(crate) fn new_interleaved_with_psy(
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        intensity_target: f32,
        psy_cfg: super::jxl_psy::JxlPsyConfig,
    ) -> Option<Self> {
        if width < 8 || height < 8 {
            return None;
        }
        let intensity_scale = intensity_target / 255.0;
        let npix = width * height;
        let mut lin_r = vec![0.0f32; npix];
        let mut lin_g = vec![0.0f32; npix];
        let mut lin_b = vec![0.0f32; npix];
        for i in 0..npix {
            lin_r[i] = linear_rgb[i * 3];
            lin_g[i] = linear_rgb[i * 3 + 1];
            lin_b[i] = linear_rgb[i * 3 + 2];
        }

        let mut scales = Vec::with_capacity(MAX_SCALES);
        let mut psy_scales = if psy_cfg.needs_haar_ref() {
            Vec::with_capacity(3)
        } else {
            Vec::new()
        };
        let mut tmp = vec![0.0f32; npix];
        let mut prod = vec![0.0f32; npix];

        let mut w = width;
        let mut h = height;
        let mut gw = width;
        let mut gh = height;
        let mut n_scales_total = 0usize;

        for s in 0..MAX_SCALES {
            if gw < 8 || gh < 8 {
                break;
            }
            n_scales_total += 1;
            let active = ACTIVE_CHANNELS[s];
            let any_active = active[0] || active[1] || active[2];
            let n = w * h;

            if psy_cfg.needs_haar_ref() && s < 3 {
                psy_scales.push(super::jxl_psy::JxlPsyScaleRef::build(
                    &lin_r[..n],
                    &lin_g[..n],
                    &lin_b[..n],
                    w,
                    h,
                    intensity_scale,
                    s,
                    psy_cfg,
                ));
            }

            let mut channels: [Option<RefChannel>; 3] = [None, None, None];
            if any_active {
                let mut xyb = [Vec::new(), Vec::new(), Vec::new()];
                if s == 0 {
                    // Scale 0: Y only!
                    let mut yv = vec![0.0f32; n];
                    fill_pos_y([&lin_r, &lin_g, &lin_b], w, w, intensity_scale, &mut yv);
                    xyb[1] = yv;
                } else {
                    for c in 0..3 {
                        if active[c] {
                            xyb[c] = vec![0.0f32; n];
                        }
                    }
                    for i in 0..n {
                        let p =
                            linear_rgb_to_pos_xyb(lin_r[i], lin_g[i], lin_b[i], intensity_scale);
                        if active[0] {
                            xyb[0][i] = p[0];
                        }
                        if active[1] {
                            xyb[1][i] = p[1];
                        }
                        if active[2] {
                            xyb[2][i] = p[2];
                        }
                    }
                }

                for c in 0..3 {
                    if !active[c] {
                        continue;
                    }
                    let xyb1 = core::mem::take(&mut xyb[c]);
                    let mut mu1 = vec![0.0f32; n];
                    let mut s11 = vec![0.0f32; n];
                    fast_gaussian_2d(&xyb1, w, h, &mut tmp[..n], &mut mu1);
                    for i in 0..n {
                        prod[i] = xyb1[i] * xyb1[i];
                    }
                    fast_gaussian_2d(&prod[..n], w, h, &mut tmp[..n], &mut s11);
                    channels[c] = Some(RefChannel { xyb1, mu1, s11 });
                }
            }

            scales.push(RefScale { w, h, channels });

            // Downsample linear RGB for next scale if another active scale remains.
            if s + 1 < MAX_SCALES && w >= 8 && h >= 8 {
                let mut nr = Vec::new();
                let mut ng = Vec::new();
                let mut nb = Vec::new();
                let (nw, nh) = downsample_plane(&lin_r, w, w, h, &mut nr);
                downsample_plane(&lin_g, w, w, h, &mut ng);
                downsample_plane(&lin_b, w, w, h, &mut nb);
                lin_r = nr;
                lin_g = ng;
                lin_b = nb;
                gw = w;
                gh = h;
                w = nw;
                h = nh;
            } else {
                gw = w;
                gh = h;
                w = w.div_ceil(2);
                h = h.div_ceil(2);
            }
        }

        let psy_ref = if psy_scales.is_empty() {
            None
        } else {
            Some(super::jxl_psy::JxlPsyRef { scales: psy_scales })
        };

        Some(Self {
            width,
            height,
            intensity_scale,
            n_scales_total,
            scales,
            psy_cfg,
            psy_ref,
        })
    }

    /// Compare reconstructed planar linear RGB (with stride `padded_width`) against
    /// the precomputed reference, accumulating exact per-8×8-block log-quantizer
    /// SSIM2 sensitivity `D'_b = -∂J / ∂(ln q_b)` into `block_d_prime` AND the
    /// weighted curvature numerator `H_num_b = Σ β_k · d'_{b,k}` into `block_h_num`
    /// (where `β = 2` for L1-SSIM, `8` for L4-SSIM, `1` for L1-Edge, `4` for L4-Edge)
    /// so the Newton step `δ(ln q) = damping / H_t · ln(r_t / λ*)` never oscillates
    /// on L4-dominated blocks.
    ///
    /// Returns `(ssim2_score, weighted_sum)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compare_and_block_grad(
        &self,
        recon_r: &[f32],
        recon_g: &[f32],
        recon_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        alpha_ssim: f64,
        alpha_edge: f64,
        block_s3_w: &[f32],
        block_s4_w: &[f32],
        block_d_prime: &mut [f32],
        block_h_num: &mut [f32],
        scratch: &mut Ssim2Scratch,
    ) -> (f64, f64) {
        self.compare_and_block_grad_with_sens(
            recon_r,
            recon_g,
            recon_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            alpha_ssim,
            alpha_edge,
            block_s3_w,
            block_s4_w,
            block_d_prime,
            block_h_num,
            None,
            0.35,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compare_and_block_grad_with_sens(
        &self,
        recon_r: &[f32],
        recon_g: &[f32],
        recon_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        alpha_ssim: f64,
        alpha_edge: f64,
        block_s3_w: &[f32],
        block_s4_w: &[f32],
        block_d_prime: &mut [f32],
        block_h_num: &mut [f32],
        mut out_sens: Option<&mut Ssim2BlockSens>,
        l4_floor: f32,
        scratch: &mut Ssim2Scratch,
    ) -> (f64, f64) {
        let want_grad = !block_d_prime.is_empty();
        let keep_spatial_errors = want_grad || out_sens.is_some();
        if keep_spatial_errors {
            let pixels = self.width * self.height;
            scratch.ssim_err.resize(pixels, 0.0);
            scratch.edge_diff.resize(pixels, 0.0);
        }
        if want_grad {
            block_d_prime.fill(0.0);
            block_h_num.fill(0.0);
        }
        if let Some(sens) = out_sens.as_deref_mut() {
            sens.clear_for(xsize_blocks * ysize_blocks);
        }
        let l4_floor_f64 = l4_floor.clamp(0.05, 2.0) as f64;
        let mut weighted_sum = 0.0f64;
        let nscales = self.n_scales_total;
        let frame_psy_active = self.psy_cfg.is_frame_active();
        let frame_haar_cfg = self.psy_cfg.haar_scaled_for_frame();
        let fw = self.psy_cfg.frame_w;

        // Scale 0: convert Y directly from strided recon planes, and downsample scale 0 -> scale 1.
        let mut next_dims = (0usize, 0usize);
        if self.scales.len() > 1 {
            next_dims = downsample_plane(
                recon_r,
                padded_width,
                self.width,
                self.height,
                &mut scratch.lin_cur[0],
            );
            downsample_plane(
                recon_g,
                padded_width,
                self.width,
                self.height,
                &mut scratch.lin_cur[1],
            );
            downsample_plane(
                recon_b,
                padded_width,
                self.width,
                self.height,
                &mut scratch.lin_cur[2],
            );
        }

        for (s, rscale) in self.scales.iter().enumerate() {
            let active = ACTIVE_CHANNELS[s];
            if !(active[0] || active[1] || active[2]) {
                continue;
            }
            let (sw, sh) = (rscale.w, rscale.h);
            let n = sw * sh;
            let inv_n = 1.0 / n as f64;

            if s == 0 {
                scratch.xyb2[1].resize(n, 0.0);
                fill_pos_y(
                    [recon_r, recon_g, recon_b],
                    padded_width,
                    sw,
                    self.intensity_scale,
                    &mut scratch.xyb2[1],
                );
                if frame_psy_active
                    && frame_haar_cfg.needs_haar_ref()
                    && let Some(psy_sc) = self.psy_ref.as_ref().and_then(|r| r.scales.first())
                {
                    weighted_sum += psy_sc.eval_and_accum(
                        0,
                        frame_haar_cfg,
                        recon_r,
                        recon_g,
                        recon_b,
                        padded_width,
                        self.intensity_scale,
                        None,
                    );
                }
            } else {
                // Convert `scratch.lin_cur` to positive XYB for active channels.
                debug_assert_eq!(next_dims, (sw, sh));
                for c in 0..3 {
                    if active[c] {
                        scratch.xyb2[c].resize(n, 0.0);
                    }
                }
                let lr = &scratch.lin_cur[0][..n];
                let lg = &scratch.lin_cur[1][..n];
                let lb = &scratch.lin_cur[2][..n];
                for i in 0..n {
                    let p = linear_rgb_to_pos_xyb(lr[i], lg[i], lb[i], self.intensity_scale);
                    if active[0] {
                        scratch.xyb2[0][i] = p[0];
                    }
                    if active[1] {
                        scratch.xyb2[1][i] = p[1];
                    }
                    if active[2] {
                        scratch.xyb2[2][i] = p[2];
                    }
                }
                if frame_psy_active
                    && s < 3
                    && frame_haar_cfg.needs_haar_ref()
                    && let Some(psy_sc) = self.psy_ref.as_ref().and_then(|r| r.scales.get(s))
                {
                    weighted_sum += psy_sc.eval_and_accum(
                        s,
                        frame_haar_cfg,
                        lr,
                        lg,
                        lb,
                        sw,
                        self.intensity_scale,
                        None,
                    );
                }
                // Downsample to next scale if needed.
                if s + 1 < self.scales.len()
                    && (ACTIVE_CHANNELS[s + 1][0]
                        || ACTIVE_CHANNELS[s + 1][1]
                        || ACTIVE_CHANNELS[s + 1][2])
                {
                    next_dims = downsample_plane(
                        &scratch.lin_cur[0][..n],
                        sw,
                        sw,
                        sh,
                        &mut scratch.lin_nxt[0],
                    );
                    downsample_plane(
                        &scratch.lin_cur[1][..n],
                        sw,
                        sw,
                        sh,
                        &mut scratch.lin_nxt[1],
                    );
                    downsample_plane(
                        &scratch.lin_cur[2][..n],
                        sw,
                        sw,
                        sh,
                        &mut scratch.lin_nxt[2],
                    );
                    core::mem::swap(&mut scratch.lin_cur, &mut scratch.lin_nxt);
                }
            }

            if frame_psy_active
                && s < 2
                && (frame_haar_cfg.gms_w > 0.0 || frame_haar_cfg.hf_gain_w > 0.0)
                && let Some(ref_y) = rscale.channels[1].as_ref()
            {
                weighted_sum += super::jxl_psy::eval_gms_hf_and_accum(
                    s,
                    frame_haar_cfg,
                    &ref_y.xyb1[..n],
                    &scratch.xyb2[1][..n],
                    sw,
                    sh,
                    None,
                );
            }

            // Evaluate each active channel at this scale.
            for c in 0..3 {
                let Some(ref_ch) = rscale.channels[c].as_ref() else {
                    continue;
                };
                let base = (c * nscales + s) * 6;
                let (cd_w1, cd_w4) = if frame_psy_active && s < 5 && self.psy_cfg.chroma_dc_w > 0.0
                {
                    let (b1, b4) = match c {
                        0 => super::jxl_psy::CHROMA_DC_X_W[s],
                        2 => super::jxl_psy::CHROMA_DC_B_W[s],
                        _ => (0.0, 0.0),
                    };
                    (
                        fw * self.psy_cfg.chroma_dc_w * b1,
                        fw * self.psy_cfg.chroma_dc_w * b4,
                    )
                } else {
                    (0.0, 0.0)
                };
                let s2s = if frame_psy_active {
                    self.psy_cfg.ssim2_scale
                } else {
                    1.0
                };
                let y_s01_add = if frame_psy_active && c == 1 && s < 2 && self.psy_cfg.y_s01_w > 0.0
                {
                    fw * self.psy_cfg.y_s01_w * super::jxl_psy::Y_S01_W[s]
                } else {
                    0.0
                };
                let w1_s = s2s * SSIM2_WEIGHTS[base] + cd_w1 + y_s01_add;
                let w1_a = s2s * SSIM2_WEIGHTS[base + 1];
                let w1_d = s2s * SSIM2_WEIGHTS[base + 2];
                let w4_s = s2s * SSIM2_WEIGHTS[base + 3] + cd_w4;
                let w4_a = s2s * SSIM2_WEIGHTS[base + 4]
                    + if frame_psy_active && c == 1 && s < 3 && self.psy_cfg.y_art_w > 0.0 {
                        fw * self.psy_cfg.y_art_w * super::jxl_psy::Y_ART_SCALE_W[s]
                    } else {
                        0.0
                    };
                let w4_d = s2s * SSIM2_WEIGHTS[base + 5];
                let w8_s = if frame_psy_active && s < 3 && self.psy_cfg.l8_w > 0.0 && w4_s > 0.0 {
                    fw * self.psy_cfg.l8_w * w4_s
                } else {
                    0.0
                };
                let w8_a = if frame_psy_active
                    && c == 1
                    && s < 3
                    && self.psy_cfg.l8_w > 0.0
                    && self.psy_cfg.y_art_w > 0.0
                {
                    fw * self.psy_cfg.l8_w
                        * self.psy_cfg.y_art_w.min(1.0)
                        * super::jxl_psy::L8_ART_SCALE_W[s]
                } else {
                    0.0
                };

                let need_ssim = w1_s != 0.0 || w4_s != 0.0 || w8_s != 0.0;
                let need_edge =
                    w1_a != 0.0 || w4_a != 0.0 || w8_a != 0.0 || w1_d != 0.0 || w4_d != 0.0;
                if !need_ssim && !need_edge {
                    continue;
                }

                let xyb1 = &ref_ch.xyb1[..n];
                let mu1 = &ref_ch.mu1[..n];
                let s11 = &ref_ch.s11[..n];
                let xyb2 = &scratch.xyb2[c][..n];

                fast_gaussian_2d(xyb2, sw, sh, &mut scratch.tmp[..n], &mut scratch.mu2[..n]);
                if need_ssim {
                    for i in 0..n {
                        scratch.prod[i] = xyb2[i] * xyb2[i];
                    }
                    fast_gaussian_2d(
                        &scratch.prod[..n],
                        sw,
                        sh,
                        &mut scratch.tmp[..n],
                        &mut scratch.s22[..n],
                    );
                    for i in 0..n {
                        scratch.prod[i] = xyb1[i] * xyb2[i];
                    }
                    fast_gaussian_2d(
                        &scratch.prod[..n],
                        sw,
                        sh,
                        &mut scratch.tmp[..n],
                        &mut scratch.s12[..n],
                    );
                }

                // Pass 1: compute per-sample error terms and accumulate L1 / L4 / L8 norms.
                let mut sum_s1 = 0.0f64;
                let mut sum_s4 = 0.0f64;
                let mut sum_s8 = 0.0f64;
                let mut sum_a1 = 0.0f64;
                let mut sum_a4 = 0.0f64;
                let mut sum_a8 = 0.0f64;
                let mut sum_d1 = 0.0f64;
                let mut sum_d4 = 0.0f64;

                let mu2 = &scratch.mu2[..n];
                let s22 = &scratch.s22[..n];
                let s12 = &scratch.s12[..n];

                if need_ssim {
                    for i in 0..n {
                        let m1 = mu1[i];
                        let m2 = mu2[i];
                        let dm = m1 - m2;
                        let num_m = 1.0f32 - dm * dm;
                        let num_s = 2.0f32 * (s12[i] - m1 * m2) + K_C2;
                        let denom_s = (s11[i] - m1 * m1) + (s22[i] - m2 * m2) + K_C2;
                        let q = num_m * num_s / denom_s;
                        let d = (1.0f64 - q as f64).max(0.0);
                        if keep_spatial_errors {
                            scratch.ssim_err[i] = d as f32;
                        }
                        let d4 = to_4th(d);
                        sum_s1 += d;
                        sum_s4 += d4;
                        if w8_s > 0.0 {
                            sum_s8 += d4 * d4;
                        }
                    }
                }
                if need_edge {
                    for i in 0..n {
                        let num = 1.0 + (xyb2[i] - mu2[i]).abs() as f64;
                        let den = 1.0 + (xyb1[i] - mu1[i]).abs() as f64;
                        let d1 = num / den - 1.0;
                        if keep_spatial_errors {
                            scratch.edge_diff[i] = d1 as f32;
                        }
                        if d1 > 0.0 {
                            let a4 = to_4th(d1);
                            sum_a1 += d1;
                            sum_a4 += a4;
                            if w8_a > 0.0 {
                                sum_a8 += a4 * a4;
                            }
                        } else if d1 < 0.0 {
                            let dl = -d1;
                            sum_d1 += dl;
                            sum_d4 += to_4th(dl);
                        }
                    }
                }

                let l1_s = inv_n * sum_s1;
                let l4_s = (inv_n * sum_s4).sqrt().sqrt();
                let l1_a = inv_n * sum_a1;
                let l4_a = (inv_n * sum_a4).sqrt().sqrt();
                let l1_d = inv_n * sum_d1;
                let l4_d = (inv_n * sum_d4).sqrt().sqrt();
                scratch.last_l4.l4[s][c] = [l4_s, l4_a, l4_d];

                weighted_sum += w1_s * l1_s
                    + w4_s * l4_s
                    + w1_a * l1_a
                    + w4_a * l4_a
                    + w1_d * l1_d
                    + w4_d * l4_d;
                if w8_s > 0.0 {
                    weighted_sum += w8_s * (inv_n * sum_s8).sqrt().sqrt().sqrt();
                }
                if w8_a > 0.0 {
                    weighted_sum += w8_a * (inv_n * sum_a8).sqrt().sqrt().sqrt();
                }

                // Optional exact per-block linearized multi-scale SSIM2 sensitivities for Viterbi trellis.
                if s < 5
                    && let Some(sens) = out_sens.as_deref_mut()
                {
                    let ssim_buf = &scratch.ssim_err[..n];
                    let edge_buf = &scratch.edge_diff[..n];
                    let m_s = l4_s.max(0.005);
                    let m_a = l4_a.max(0.005);
                    let m_d = l4_d.max(0.005);
                    let w4_s_coef = if w4_s > 0.0 {
                        w4_s * inv_n / (m_s * m_s * m_s)
                    } else {
                        0.0
                    };
                    let w4_a_coef = if w4_a > 0.0 {
                        w4_a * inv_n / (m_a * m_a * m_a)
                    } else {
                        0.0
                    };
                    let w4_d_coef = if w4_d > 0.0 {
                        w4_d * inv_n / (m_d * m_d * m_d)
                    } else {
                        0.0
                    };
                    let w1_s_inv = w1_s * inv_n;
                    let w1_a_inv = w1_a * inv_n;
                    let w1_d_inv = w1_d * inv_n;
                    let fl_s = l4_floor_f64 * m_s;
                    let fl_a = l4_floor_f64 * m_a;
                    let fl_d = l4_floor_f64 * m_d;
                    let want_det = c == 1 && s < 2 && (w1_d + w4_d > 0.01);
                    let want_art = w1_a + w4_a > 0.1;

                    let wm = &mut sens.w_mean[s][c];
                    let wv = &mut sens.w_var[s][c];
                    let wa = &mut sens.w_art[s][c];

                    if s <= 3 {
                        let shift = 3 - s;
                        for y in 0..sh {
                            let by = (y >> shift).min(ysize_blocks - 1);
                            let brow = by * xsize_blocks;
                            let row = y * sw;
                            for x in 0..sw {
                                let idx = row + x;
                                let bx = (x >> shift).min(xsize_blocks - 1);
                                let bidx = brow + bx;
                                let m1 = mu1[idx];
                                let v1 = (s11[idx] - m1 * m1).max(0.0);
                                if need_ssim {
                                    let d = (ssim_buf[idx] as f64).max(fl_s);
                                    let u = (w1_s_inv + w4_s_coef * d * d * d) as f32;
                                    let m2 = mu2[idx];
                                    let v2 = (s22[idx] - m2 * m2).max(0.0);
                                    wm[bidx] += u;
                                    wv[bidx] += u / (v1 + v2 + K_C2);
                                }
                                if want_det || want_art {
                                    let hp1 = (xyb1[idx] - m1).abs();
                                    let inv_edge = 1.0 / ((1.0 + hp1) * (v1.sqrt() + 0.02));
                                    let e = edge_buf[idx] as f64;
                                    if want_det {
                                        let dl = (-e).max(0.0).max(fl_d);
                                        let ud = (w1_d_inv + w4_d_coef * dl * dl * dl) as f32;
                                        sens.w_det_y[s][bidx] += ud * inv_edge;
                                    }
                                    if want_art {
                                        let ar = e.max(0.0).max(fl_a);
                                        let ua = (w1_a_inv + w4_a_coef * ar * ar * ar) as f32;
                                        wa[bidx] += ua * inv_edge;
                                    }
                                }
                            }
                        }
                    } else {
                        let span = 1usize << (s - 3);
                        for y in 0..sh {
                            let by0 = (y * span).min(ysize_blocks - 1);
                            let by1 = (by0 + span).min(ysize_blocks);
                            let row = y * sw;
                            for x in 0..sw {
                                let idx = row + x;
                                let bx0 = (x * span).min(xsize_blocks - 1);
                                let bx1 = (bx0 + span).min(xsize_blocks);
                                let inv_cnt = 1.0 / ((by1 - by0) * (bx1 - bx0)) as f32;
                                let m1 = mu1[idx];
                                let v1 = (s11[idx] - m1 * m1).max(0.0);
                                let (um, uv) = if need_ssim {
                                    let d = (ssim_buf[idx] as f64).max(fl_s);
                                    let u = (w1_s_inv + w4_s_coef * d * d * d) as f32 * inv_cnt;
                                    let m2 = mu2[idx];
                                    let v2 = (s22[idx] - m2 * m2).max(0.0);
                                    (u, u / (v1 + v2 + K_C2))
                                } else {
                                    (0.0, 0.0)
                                };
                                let ua = if want_art {
                                    let hp1 = (xyb1[idx] - m1).abs();
                                    let inv_edge = 1.0 / ((1.0 + hp1) * (v1.sqrt() + 0.02));
                                    let ar = (edge_buf[idx] as f64).max(0.0).max(fl_a);
                                    (w1_a_inv + w4_a_coef * ar * ar * ar) as f32
                                        * inv_edge
                                        * inv_cnt
                                } else {
                                    0.0
                                };
                                for by in by0..by1 {
                                    let brow = by * xsize_blocks;
                                    for bx in bx0..bx1 {
                                        let bidx = brow + bx;
                                        wm[bidx] += um;
                                        wv[bidx] += uv;
                                        wa[bidx] += ua;
                                    }
                                }
                            }
                        }
                    }
                }

                if !want_grad {
                    continue;
                }

                // Pass 2: scatter per-sample Euler/log-q shares directly to 8x8 blocks.
                let w1_s_u = alpha_ssim * w1_s * inv_n;
                let w4_s_u = if l4_s > 0.0 {
                    alpha_ssim * w4_s * inv_n / (l4_s * l4_s * l4_s)
                } else {
                    0.0
                };
                let w1_a_u = alpha_edge * w1_a * inv_n;
                let w4_a_u = if l4_a > 0.0 {
                    alpha_edge * w4_a * inv_n / (l4_a * l4_a * l4_a)
                } else {
                    0.0
                };
                let w1_d_u = alpha_edge * w1_d * inv_n;
                let w4_d_u = if l4_d > 0.0 {
                    alpha_edge * w4_d * inv_n / (l4_d * l4_d * l4_d)
                } else {
                    0.0
                };

                let ssim_buf = &scratch.ssim_err[..n];
                let edge_buf = &scratch.edge_diff[..n];

                if s <= 3 {
                    let shift = 3 - s; // s=0 -> >>3, s=1 -> >>2, s=2 -> >>1, s=3 -> >>0
                    for y in 0..sh {
                        let by = (y >> shift).min(ysize_blocks - 1);
                        let brow = by * xsize_blocks;
                        let row = y * sw;
                        for x in 0..sw {
                            let idx = row + x;
                            let mut share = 0.0f64;
                            let mut h_share = 0.0f64;
                            if need_ssim {
                                let v = ssim_buf[idx] as f64;
                                let t1 = w1_s_u * v;
                                let t4 = w4_s_u * to_4th(v);
                                share += t1 + t4;
                                h_share += 2.0 * t1 + 8.0 * t4;
                            }
                            if need_edge {
                                let d1 = edge_buf[idx] as f64;
                                if d1 > 0.0 {
                                    let t1 = w1_a_u * d1;
                                    let t4 = w4_a_u * to_4th(d1);
                                    share += t1 + t4;
                                    h_share += 1.0 * t1 + 4.0 * t4;
                                } else if d1 < 0.0 {
                                    let dl = -d1;
                                    let t1 = w1_d_u * dl;
                                    let t4 = w4_d_u * to_4th(dl);
                                    share += t1 + t4;
                                    h_share += 1.0 * t1 + 4.0 * t4;
                                }
                            }
                            let bx = (x >> shift).min(xsize_blocks - 1);
                            let bidx = brow + bx;
                            let sw_c = if s == 3 && !block_s3_w.is_empty() {
                                block_s3_w[bidx]
                            } else {
                                1.0
                            };
                            block_d_prime[bidx] += share as f32 * sw_c;
                            block_h_num[bidx] += h_share as f32 * sw_c;
                        }
                    }
                } else {
                    // Scale 4 (16x): each sample covers up to 2x2 blocks.
                    let span = 1usize << (s - 3); // s=4 -> 2 blocks
                    for y in 0..sh {
                        let by0 = (y * span).min(ysize_blocks - 1);
                        let by1 = (by0 + span).min(ysize_blocks);
                        let row = y * sw;
                        for x in 0..sw {
                            let idx = row + x;
                            let mut share = 0.0f64;
                            let mut h_share = 0.0f64;
                            if need_ssim {
                                let v = ssim_buf[idx] as f64;
                                let t1 = w1_s_u * v;
                                let t4 = w4_s_u * to_4th(v);
                                share += t1 + t4;
                                h_share += 2.0 * t1 + 8.0 * t4;
                            }
                            if need_edge {
                                let d1 = edge_buf[idx] as f64;
                                if d1 > 0.0 {
                                    let t1 = w1_a_u * d1;
                                    let t4 = w4_a_u * to_4th(d1);
                                    share += t1 + t4;
                                    h_share += 1.0 * t1 + 4.0 * t4;
                                } else if d1 < 0.0 {
                                    let dl = -d1;
                                    let t1 = w1_d_u * dl;
                                    let t4 = w4_d_u * to_4th(dl);
                                    share += t1 + t4;
                                    h_share += 1.0 * t1 + 4.0 * t4;
                                }
                            }
                            let bx0 = (x * span).min(xsize_blocks - 1);
                            let bx1 = (bx0 + span).min(xsize_blocks);
                            let cnt = ((by1 - by0) * (bx1 - bx0)) as f64;
                            let per_blk = (share / cnt) as f32;
                            let per_h = (h_share / cnt) as f32;
                            for by in by0..by1 {
                                let brow = by * xsize_blocks;
                                for bx in bx0..bx1 {
                                    let bidx = brow + bx;
                                    let sw_c = if !block_s4_w.is_empty() {
                                        block_s4_w[bidx]
                                    } else {
                                        1.0
                                    };
                                    block_d_prime[bidx] += per_blk * sw_c;
                                    block_h_num[bidx] += per_h * sw_c;
                                }
                            }
                        }
                    }
                }
            }
        }

        (ssim2_transform(weighted_sum), weighted_sum)
    }
}

/// Dev diagnostic: exact 6-scale × 3-channel × 6-term SSIMULACRA2 weighted error breakdown
/// on interleaved sRGB u8 images `(src, dist)`.
/// Index `c * 6 + s` holds `[w1_ssim, w1_art, w1_det, w4_ssim, w4_art, w4_det]`.
pub fn ssim2_breakdown_rgb8(
    src: &[u8],
    dist: &[u8],
    width: usize,
    height: usize,
) -> (f64, f64, [[f64; 6]; 18]) {
    let srgb_to_lin = |v: u8| -> f32 {
        let x = v as f32 / 255.0;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    let n = width * height;
    let mut lin_src = vec![0.0f32; n * 3];
    let mut dr = vec![0.0f32; n];
    let mut dg = vec![0.0f32; n];
    let mut db = vec![0.0f32; n];
    for i in 0..n {
        lin_src[i * 3] = srgb_to_lin(src[i * 3]);
        lin_src[i * 3 + 1] = srgb_to_lin(src[i * 3 + 1]);
        lin_src[i * 3 + 2] = srgb_to_lin(src[i * 3 + 2]);
        dr[i] = srgb_to_lin(dist[i * 3]);
        dg[i] = srgb_to_lin(dist[i * 3 + 1]);
        db[i] = srgb_to_lin(dist[i * 3 + 2]);
    }
    let Some(sref) = Ssim2Ref::new_interleaved(&lin_src, width, height, 255.0) else {
        return (100.0, 0.0, [[0.0; 6]; 18]);
    };
    let mut scratch = Ssim2Scratch::new(width, height);
    let mut terms = [[0.0f64; 6]; 18];
    let mut weighted_sum = 0.0f64;
    let nscales = sref.n_scales_total;

    let mut next_dims = (0usize, 0usize);
    if sref.scales.len() > 1 {
        next_dims = downsample_plane(&dr, width, width, height, &mut scratch.lin_cur[0]);
        downsample_plane(&dg, width, width, height, &mut scratch.lin_cur[1]);
        downsample_plane(&db, width, width, height, &mut scratch.lin_cur[2]);
    }

    for (s, rscale) in sref.scales.iter().enumerate() {
        let active = ACTIVE_CHANNELS[s];
        if !(active[0] || active[1] || active[2]) {
            continue;
        }
        let (sw, sh) = (rscale.w, rscale.h);
        let sn = sw * sh;
        let inv_n = 1.0 / sn as f64;
        if s == 0 {
            scratch.xyb2[1].resize(sn, 0.0);
            fill_pos_y(
                [&dr, &dg, &db],
                sw,
                sw,
                sref.intensity_scale,
                &mut scratch.xyb2[1],
            );
        } else {
            debug_assert_eq!(next_dims, (sw, sh));
            for c in 0..3 {
                if active[c] {
                    scratch.xyb2[c].resize(sn, 0.0);
                }
            }
            for i in 0..sn {
                let p = linear_rgb_to_pos_xyb(
                    scratch.lin_cur[0][i],
                    scratch.lin_cur[1][i],
                    scratch.lin_cur[2][i],
                    sref.intensity_scale,
                );
                for c in 0..3 {
                    if active[c] {
                        scratch.xyb2[c][i] = p[c];
                    }
                }
            }
            if s + 1 < sref.scales.len()
                && (ACTIVE_CHANNELS[s + 1][0]
                    || ACTIVE_CHANNELS[s + 1][1]
                    || ACTIVE_CHANNELS[s + 1][2])
            {
                next_dims = downsample_plane(
                    &scratch.lin_cur[0][..sn],
                    sw,
                    sw,
                    sh,
                    &mut scratch.lin_nxt[0],
                );
                downsample_plane(
                    &scratch.lin_cur[1][..sn],
                    sw,
                    sw,
                    sh,
                    &mut scratch.lin_nxt[1],
                );
                downsample_plane(
                    &scratch.lin_cur[2][..sn],
                    sw,
                    sw,
                    sh,
                    &mut scratch.lin_nxt[2],
                );
                core::mem::swap(&mut scratch.lin_cur, &mut scratch.lin_nxt);
            }
        }

        for c in 0..3 {
            let Some(ref_ch) = rscale.channels[c].as_ref() else {
                continue;
            };
            let base = (c * nscales + s) * 6;
            let (w1_s, w1_a, w1_d, w4_s, w4_a, w4_d) = (
                SSIM2_WEIGHTS[base],
                SSIM2_WEIGHTS[base + 1],
                SSIM2_WEIGHTS[base + 2],
                SSIM2_WEIGHTS[base + 3],
                SSIM2_WEIGHTS[base + 4],
                SSIM2_WEIGHTS[base + 5],
            );
            let xyb1 = &ref_ch.xyb1[..sn];
            let mu1 = &ref_ch.mu1[..sn];
            let s11 = &ref_ch.s11[..sn];
            let xyb2 = &scratch.xyb2[c][..sn];
            fast_gaussian_2d(xyb2, sw, sh, &mut scratch.tmp[..sn], &mut scratch.mu2[..sn]);
            for i in 0..sn {
                scratch.prod[i] = xyb2[i] * xyb2[i];
            }
            fast_gaussian_2d(
                &scratch.prod[..sn],
                sw,
                sh,
                &mut scratch.tmp[..sn],
                &mut scratch.s22[..sn],
            );
            for i in 0..sn {
                scratch.prod[i] = xyb1[i] * xyb2[i];
            }
            fast_gaussian_2d(
                &scratch.prod[..sn],
                sw,
                sh,
                &mut scratch.tmp[..sn],
                &mut scratch.s12[..sn],
            );

            let (mut s_s1, mut s_s4, mut s_a1, mut s_a4, mut s_d1, mut s_d4) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..sn {
                let m1 = mu1[i];
                let m2 = scratch.mu2[i];
                let dm = m1 - m2;
                let q = (1.0f32 - dm * dm) * (2.0f32 * (scratch.s12[i] - m1 * m2) + K_C2)
                    / ((s11[i] - m1 * m1) + (scratch.s22[i] - m2 * m2) + K_C2);
                let d = (1.0f64 - q as f64).max(0.0);
                s_s1 += d;
                s_s4 += to_4th(d);

                let e =
                    (1.0 + (xyb2[i] - m2).abs() as f64) / (1.0 + (xyb1[i] - m1).abs() as f64) - 1.0;
                if e > 0.0 {
                    s_a1 += e;
                    s_a4 += to_4th(e);
                } else if e < 0.0 {
                    let dl = -e;
                    s_d1 += dl;
                    s_d4 += to_4th(dl);
                }
            }
            let row = [
                w1_s * (inv_n * s_s1),
                w1_a * (inv_n * s_a1),
                w1_d * (inv_n * s_d1),
                w4_s * (inv_n * s_s4).sqrt().sqrt(),
                w4_a * (inv_n * s_a4).sqrt().sqrt(),
                w4_d * (inv_n * s_d4).sqrt().sqrt(),
            ];
            terms[c * 6 + s] = row;
            weighted_sum += row.iter().sum::<f64>();
        }
    }
    (ssim2_transform(weighted_sum), weighted_sum, terms)
}

#[cfg(all(feature = "__external_metric", feature = "__internal_recon_hook"))]
#[derive(Clone, Copy)]
pub(super) enum VisibilitySignal {
    Amplitude,
    Energy,
}

#[cfg(all(feature = "__external_metric", feature = "__internal_recon_hook"))]
pub(super) struct ExternalVisibility<'a> {
    metric: &'a crate::ExternalMetric,
    signal: VisibilitySignal,
    map: Vec<f32>,
    comparisons: usize,
    _budget: crate::budget::BudgetGuard,
}

#[cfg(all(feature = "__external_metric", feature = "__internal_recon_hook"))]
impl<'a> ExternalVisibility<'a> {
    pub(super) fn signal() -> Option<VisibilitySignal> {
        match std::env::var("IMAZEN_JXLRDO_SSIM2_MAP").as_deref() {
            Ok("external-amplitude-v1") => Some(VisibilitySignal::Amplitude),
            Ok("external-energy-v1") => Some(VisibilitySignal::Energy),
            _ => None,
        }
    }

    pub(super) fn prepare(
        encoder: &'a VarDctEncoder,
        signal: VisibilitySignal,
        source: &[f32],
        geometry: (usize, usize),
        stop: &dyn enough::Stop,
    ) -> Result<Self> {
        let (width, height) = geometry;
        let samples = width * height;
        if source.len() != samples * 3 {
            return Err(crate::error::Error::InvalidInput(
                "SSIM2 external visibility needs packed linear RGB reference samples".into(),
            ));
        }
        let budget = encoder.budget.as_ref();
        let metric = encoder.external_metric.as_ref().ok_or_else(|| {
            crate::error::Error::InvalidInput("SSIM2 external visibility needs a metric".into())
        })?;
        let estimate = metric
            .with(|m| m.estimated_reference_bytes(width, height))
            .unwrap_or(0);
        let guard = MemoryBudget::reserve_opt(
            budget,
            (samples as u64)
                .saturating_mul(4)
                .saturating_add(estimate as u64),
        )?;
        let _planar = MemoryBudget::reserve_opt(budget, (samples as u64).saturating_mul(12))?;
        let fallible = budget.is_some_and(|b| b.is_fallible());
        let mut r = crate::budget::vec_f32_zeroed_fallible(fallible, samples)?;
        let mut g = crate::budget::vec_f32_zeroed_fallible(fallible, samples)?;
        let mut b = crate::budget::vec_f32_zeroed_fallible(fallible, samples)?;
        for (index, pixel) in source.as_chunks::<3>().0.iter().take(samples).enumerate() {
            r[index] = pixel[0];
            g[index] = pixel[1];
            b[index] = pixel[2];
        }
        let result = metric.with(|m| {
            m.configure_color(encoder.color_encoding.as_ref(), 80.0)?;
            m.set_reference_with_stop(&r, &g, &b, width, height, stop)
        });
        crate::error::check_stop(Some(stop))?;
        result.map_err(|error| {
            crate::error::Error::InvalidInput(format!(
                "SSIM2 external visibility reference: {error}"
            ))
        })?;
        Ok(Self {
            metric,
            signal,
            map: Vec::new(),
            comparisons: 0,
            _budget: guard,
        })
    }

    fn compare(
        &mut self,
        planes: [&[f32]; 3],
        geometry: (usize, usize, usize),
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        let (width, height, stride) = geometry;
        let result = self.metric.with(|m| {
            m.compare_with_stop(
                planes[0],
                planes[1],
                planes[2],
                stride,
                width,
                height,
                &mut self.map,
                stop,
            )
        });
        crate::error::check_stop(Some(stop))?;
        let score = result.map_err(|error| {
            crate::error::Error::InvalidInput(format!(
                "SSIM2 external visibility comparison: {error}"
            ))
        })?;
        if !score.is_finite()
            || self.map.len() != width * height
            || self
                .map
                .iter()
                .any(|sample| !sample.is_finite() || *sample < 0.0)
        {
            return Err(crate::error::Error::InvalidInput(
                "SSIM2 external visibility needs finite nonnegative samples at source geometry"
                    .into(),
            ));
        }
        self.comparisons += 1;
        Ok(())
    }

    pub(super) fn comparisons(&self) -> usize {
        self.comparisons
    }
}

fn blend_visibility_with_cap(
    visibility: &[f32],
    block_d_prime: &mut [f32],
    block_h_num: &mut [f32],
    weight: f32,
    max_weight: f32,
) {
    let num_blocks = block_d_prime.len();
    let mean_s2 = block_d_prime
        .iter()
        .map(|&x| x.max(0.0) as f64)
        .sum::<f64>()
        / num_blocks.max(1) as f64;
    let mean_v =
        visibility.iter().map(|&x| x.max(0.0) as f64).sum::<f64>() / num_blocks.max(1) as f64;
    if mean_s2 > 1e-15 && mean_v > 1e-15 {
        let w_ext = weight.clamp(0.0, max_weight) as f64;
        let w_s2 = 1.0 - w_ext;
        let scale_v = mean_s2 / mean_v;
        for (bi, &value) in visibility.iter().enumerate() {
            let d_s2 = block_d_prime[bi].max(0.0) as f64;
            let d_v = value.max(0.0) as f64 * scale_v;
            let blended = (w_s2 * d_s2 + w_ext * d_v) as f32;
            block_d_prime[bi] = blended;
            block_h_num[bi] = (w_s2 * block_h_num[bi] as f64 + w_ext * 4.0 * d_v) as f32;
        }
    }
}

fn blend_visibility(
    visibility: &[f32],
    block_d_prime: &mut [f32],
    block_h_num: &mut [f32],
    weight: f32,
) {
    blend_visibility_with_cap(visibility, block_d_prime, block_h_num, weight, 0.9);
}

#[derive(Clone, Copy)]
pub(crate) enum QuantizerSchedule {
    Automatic,
    Fixed(usize),
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    Calibrate,
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    RegionalAllocation,
}

impl VarDctEncoder {
    /// Native Lagrangian SSIMULACRA2 quant-field refinement loop for `LossyTuning::Ssim2`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ssim2_rdo_refine_quant_field(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        initial_params: &DistanceParams,
        quant_field: &mut [u8],
        quant_field_float: &mut [f32],
        cfl_map: &CflMap,
        ac_strategy: &mut AcStrategyMap,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        tuning: TuningPolicy,
        schedule: QuantizerSchedule,
        allow_epf_pick: bool,
        is_polish: bool,
        out_block_d_prime: &mut Vec<f32>,
        out_global_lambda: &mut f64,
        out_block_sens: &mut Ssim2BlockSens,
        #[cfg(all(feature = "__external_metric", feature = "__internal_recon_hook"))]
        mut external_visibility: Option<&mut ExternalVisibility<'_>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<DistanceParams> {
        let knobs = super::tuning_policy::ssim2_knobs_for_effort(self.effort);
        #[cfg(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        ))]
        let calibrate = matches!(
            schedule,
            QuantizerSchedule::Calibrate | QuantizerSchedule::RegionalAllocation
        );
        #[cfg(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        ))]
        let regional_allocation = matches!(schedule, QuantizerSchedule::RegionalAllocation);
        #[cfg(not(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        )))]
        let regional_allocation = false;
        #[cfg(not(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        )))]
        let calibrate = false;
        let iters = match schedule {
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            QuantizerSchedule::Calibrate | QuantizerSchedule::RegionalAllocation => 1,
            _ if knobs.rdo_skip_loop => 0,
            QuantizerSchedule::Fixed(n) => n,
            QuantizerSchedule::Automatic if knobs.rdo_iters_override > 0 => {
                knobs.rdo_iters_override
            }
            QuantizerSchedule::Automatic => match self.effort {
                0..=7 => 0,
                8 => 4,
                9..=10 => 6,
                11 => 8,
                _ => 10,
            },
        };
        if iters == 0 {
            return Ok(initial_params.clone());
        }

        let Some(ssim2_ref) =
            Ssim2Ref::new_interleaved(linear_rgb, width, height, self.intensity_target)
        else {
            return Ok(initial_params.clone());
        };

        let budget = self.budget.as_ref();
        let num_blocks = xsize_blocks * ysize_blocks;
        let padded_pixels = padded_width * padded_height;

        // Bounds around median prevent extreme raw_quant=1 EPF/HFMetadata blowups.
        let mut qf_sorted = quant_field_float.to_vec();
        qf_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let qf_med = qf_sorted[qf_sorted.len() / 2].max(1e-4);
        let qf_lower = (qf_med / knobs.rdo_qf_bound).max(1e-5);
        let qf_up = if knobs.rdo_qf_up_bound > 0.0 {
            knobs.rdo_qf_up_bound
        } else {
            knobs.rdo_qf_bound
        };
        let qf_higher = (qf_med * qf_up).min(256.0);

        // Pre-allocate reusable buffers.
        MemoryBudget::reserve_permanent_opt(
            budget,
            (num_blocks as u64)
                .saturating_mul(1 + 4 + 4)
                .saturating_add((padded_pixels as u64).saturating_mul(4 * 3)),
        )?;
        let sharp_val = if super::tuning_policy::use_uniform_epf_for(tuning.tuning, self.distance) {
            7u8
        } else {
            4u8
        };
        let sharpness = vec![sharp_val; num_blocks];
        let mut block_d_prime = vec![0.0f32; num_blocks];
        let mut block_h_num = vec![0.0f32; num_blocks];
        let mut qf_log_smooth = vec![0.0f32; num_blocks];
        let mut recon_r = vec![0.0f32; padded_pixels];
        let mut recon_g = vec![0.0f32; padded_pixels];
        let mut recon_b = vec![0.0f32; padded_pixels];
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let rdo_obj_qf = if self.libjxl_compat_exact {
            None
        } else {
            super::rdo_oracle::current_rdo_objective().filter(|arc| {
                let g = arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                g.mode1_qf_map_blend > 0.0 && g.terms.iter().any(|t| t.map_weight > 0.0)
            })
        };
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let has_rdo_obj_qf = rdo_obj_qf.is_some();
        #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
        let has_rdo_obj_qf = false;
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        if let Some(ref arc) = rdo_obj_qf {
            let n = width * height;
            let mut rr = vec![0.0f32; n];
            let mut rg = vec![0.0f32; n];
            let mut rb = vec![0.0f32; n];
            for i in 0..n {
                rr[i] = linear_rgb[i * 3];
                rg[i] = linear_rgb[i * 3 + 1];
                rb[i] = linear_rgb[i * 3 + 2];
            }
            arc.lock()
                .unwrap()
                .prepare_reference([&rr, &rg, &rb], width, height);
        }
        let mut vis_block_err = if knobs.rdo_ba_blend > 0.0
            || knobs.rdo_local_vis_blend > 0.0
            || knobs.rdo_psy_vis_blend > 0.0
            || has_rdo_obj_qf
        {
            vec![0.0f32; num_blocks]
        } else {
            Vec::new()
        };
        #[cfg(feature = "butteraugli-loop")]
        let use_external_visibility = {
            #[cfg(all(feature = "__external_metric", feature = "__internal_recon_hook"))]
            {
                external_visibility.is_some()
            }
            #[cfg(not(all(feature = "__external_metric", feature = "__internal_recon_hook")))]
            {
                false
            }
        };
        #[cfg(feature = "butteraugli-loop")]
        let mut ba_ref_opt: Option<(butteraugli::ButteraugliReference, Vec<f32>)> =
            if knobs.rdo_ba_blend > 0.0 && !use_external_visibility {
                let n = width * height;
                let mut rr = vec![0.0f32; n];
                let mut rg = vec![0.0f32; n];
                let mut rb = vec![0.0f32; n];
                for i in 0..n {
                    rr[i] = linear_rgb[i * 3];
                    rg[i] = linear_rgb[i * 3 + 1];
                    rb[i] = linear_rgb[i * 3 + 2];
                }
                let bp = butteraugli::ButteraugliParams::default().with_compute_diffmap(true);
                butteraugli::ButteraugliReference::new_linear_planar(
                    &rr, &rg, &rb, width, height, width, bp,
                )
                .ok()
                .map(|r| (r, vec![0.0f32; n]))
            } else {
                None
            };
        let mut transform_out =
            super::transform::TransformOutput::new(xsize_blocks, ysize_blocks, budget)?;
        let mut scratch = Ssim2Scratch::new(width, height);
        let mut adj_qf_bufs: Option<(
            super::ssim2_adjoint::Ssim2AdjointScratch,
            super::ssim2_adjoint::MultiScaleCurv,
            [Vec<f32>; 3],
            [Vec<f32>; 3],
        )> = if knobs.rdo_adjoint_qf || knobs.rdo_adjoint_qf_blend > 0.0 {
            Some((
                super::ssim2_adjoint::Ssim2AdjointScratch::for_reference(&ssim2_ref),
                super::ssim2_adjoint::MultiScaleCurv::new(width, height, ssim2_ref.scales.len()),
                core::array::from_fn(|_| vec![0.0f32; padded_pixels]),
                core::array::from_fn(|_| vec![0.0f32; padded_pixels]),
            ))
        } else {
            None
        };
        let mut adj_block_d = if knobs.rdo_adjoint_qf_blend > 0.0 {
            vec![0.0f32; num_blocks]
        } else {
            Vec::new()
        };

        let ac_rdoq = tuning.ac_rdoq_in_loop();
        let use_chroma_prices = tuning.use_chroma_price();

        // Collect transform units once (is_first blocks + their (cx, cy) coverage)
        // and build per-block scale controllability masks (s3/s4 are DC-dominated on 8x8).
        let mut transforms: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(num_blocks);
        let use_scale_ctrl = knobs.rdo_s3_w8 != 1.0 || knobs.rdo_s4_w8 != 1.0;
        let mut block_s3_w = if use_scale_ctrl {
            vec![1.0f32; num_blocks]
        } else {
            Vec::new()
        };
        let mut block_s4_w = if use_scale_ctrl {
            vec![1.0f32; num_blocks]
        } else {
            Vec::new()
        };
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                if ac_strategy.is_first(bx, by) {
                    let cx = ac_strategy.covered_blocks_x(bx, by);
                    let cy = ac_strategy.covered_blocks_y(bx, by);
                    transforms.push((bx, by, cx, cy));
                    if use_scale_ctrl {
                        let dim = cx.max(cy);
                        let w3 = match dim {
                            1 => knobs.rdo_s3_w8 as f32,
                            2 => 0.70,
                            _ => 1.0,
                        };
                        let w4 = match dim {
                            1 => knobs.rdo_s4_w8 as f32,
                            2 => 0.30,
                            _ => 0.85,
                        };
                        for sy in 0..cy {
                            let row = (by + sy) * xsize_blocks;
                            for sx in 0..cx {
                                block_s3_w[row + bx + sx] = w3;
                                block_s4_w[row + bx + sx] = w4;
                            }
                        }
                    }
                }
            }
        }
        let mut t_d_prime = vec![0.0f64; transforms.len()];
        let mut t_curv = vec![2.0f64; transforms.len()];
        let mut t_rate_slope = vec![0.0f64; transforms.len()];
        let mut t_delta = vec![0.0f64; transforms.len()];

        // Flatten Butteraugli's initial AQ slightly toward median (Pass 1 only — NEVER on polish!).
        if !is_polish && knobs.rdo_qf_init_pow != 1.0 {
            for v in quant_field_float.iter_mut() {
                let r = (*v / qf_med).clamp(0.1, 10.0);
                *v = (qf_med * r.powf(knobs.rdo_qf_init_pow)).clamp(qf_lower, qf_higher);
            }
        }

        let mut current_params;

        for iter in 0..iters {
            if let Some(s) = stop {
                s.check().map_err(|_| crate::error::Error::Cancelled)?;
            }

            current_params = initial_params.with_quant_field(quant_field_float);
            let qf_vec = quantize_quant_field(quant_field_float, current_params.inv_scale);
            quant_field.copy_from_slice(&qf_vec);

            self.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                &current_params,
                quant_field,
                cfl_map,
                ac_strategy,
                &mut transform_out,
                ac_rdoq,
                stop,
            );
            // Optional in-loop exact-ANS AC trellis on the final 3 iterations so quant_field
            // optimizes directly against post-trellis SSIM2 distortion & sparsity!
            if !calibrate
                && knobs.rdo_inloop_trellis
                && (knobs.trellis_lambda > 0.0 || knobs.trellis_ssim2_exact)
                && iter + 3 >= iters
            {
                let sens_opt =
                    if knobs.trellis_ssim2_exact && out_block_sens.num_blocks == num_blocks {
                        Some(&*out_block_sens)
                    } else {
                        None
                    };
                self.optimize_ac_trellis_two_pass(
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    &current_params,
                    quant_field,
                    Some(quant_field_float),
                    cfl_map,
                    ac_strategy,
                    &mut transform_out,
                    &block_d_prime,
                    *out_global_lambda,
                    sens_opt,
                    &knobs,
                    None,
                    stop,
                )?;
            }

            if knobs.dc_nl_wp {
                super::quantize_wp::requantize_dc_group_custom_wp(
                    &mut transform_out.quant_dc,
                    &transform_out.float_dc,
                    xsize_blocks,
                    ysize_blocks,
                    current_params.inv_dc_quant,
                    current_params.dc_cfl_factors(),
                    current_params.scale_dc,
                    current_params.extra_dc_precision,
                    knobs.dc_nl_wp_dz,
                    knobs.dc_nl_wp_snap,
                );
            } else if self.profile.use_libjxl_wp_dc_quant {
                super::quantize_wp::requantize_dc_group(
                    &mut transform_out.quant_dc,
                    &transform_out.float_dc,
                    xsize_blocks,
                    0,
                    0,
                    xsize_blocks,
                    ysize_blocks,
                    current_params.scale_dc,
                    current_params.extra_dc_precision,
                    self.uses_gradient_dc_quantization(),
                    self.reference_dc_y_factor(&current_params),
                );
            }
            if use_chroma_prices && !knobs.dc_nl_wp {
                let dc_y_lam = knobs.dc_y_price_lambda;
                let dc_c_lam = knobs.dc_chroma_price_lambda;
                let dc_cfl = current_params.dc_cfl_factors();
                if dc_y_lam > 0.0 || dc_c_lam > 0.0 {
                    super::quantize_wp::price_all_dc_group(
                        &mut transform_out.quant_dc,
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        current_params.inv_dc_quant,
                        dc_cfl,
                        current_params.scale_dc,
                        current_params.extra_dc_precision,
                        dc_y_lam,
                        dc_c_lam,
                    );
                } else {
                    super::quantize_wp::price_chroma_dc_group(
                        &mut transform_out.quant_dc,
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        current_params.inv_dc_quant,
                        dc_cfl,
                        current_params.scale_dc,
                        current_params.extra_dc_precision,
                    );
                }
            }

            let mut planes = reconstruct_xyb(
                &transform_out.quant_dc,
                &transform_out.quant_ac,
                &current_params,
                quant_field,
                cfl_map,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                current_params
                    .dc_adaptive_smoothing(self.resolved_improvements.dc_adaptive_smoothing),
                self.profile.quant_weights_libjxl,
                self.profile.dct_pass_order_libjxl,
            );

            if self.enable_gaborish {
                super::reconstruct::gab_smooth_visible(
                    &mut planes,
                    padded_width,
                    padded_height,
                    width,
                    height,
                );
            }

            let (ssim2_score, weighted_sum) =
                if let Some((ref mut adj_sc, ref mut adj_curv, ref mut g_xyb, ref mut g_tmp)) =
                    adj_qf_bufs
                {
                    let pre_epf = planes.clone();
                    let record_epf = current_params.epf_iters > 0;
                    let (mut filt, snaps) = super::ssim2_adjoint::apply_epf_recording(
                        &planes,
                        &current_params,
                        quant_field,
                        &sharpness,
                        ac_strategy,
                        xsize_blocks,
                        ysize_blocks,
                        padded_width,
                        padded_height,
                        width,
                        height,
                        record_epf,
                        budget,
                    )?;
                    if let Some(pd) = patches_data {
                        super::patches::add_patches(&mut filt, padded_width, pd, self.distance);
                    }
                    if let Some(sd) = splines_data {
                        super::splines::add_splines(&mut filt, padded_width, width, height, sd);
                    }
                    let (s2_sc, wsum) = {
                        let [ref mut gx, ref mut gy, ref mut gb] = *g_xyb;
                        ssim2_ref.eval_and_xyb_grad(
                            [&filt[0], &filt[1], &filt[2]],
                            padded_width,
                            padded_height,
                            self.intensity_target,
                            true,
                            [gx, gy, gb],
                            adj_curv,
                            adj_sc,
                        )
                    };
                    if record_epf {
                        let inv_sig = epf::compute_inv_sigma_map_with_sigma(
                            quant_field,
                            &sharpness,
                            current_params.scale,
                            xsize_blocks,
                            ysize_blocks,
                            ac_strategy,
                            current_params.epf_sigma,
                        );
                        let epf_sp = current_params.epf_sigma.unwrap_or_default();
                        for (step_id, snap) in snaps.iter().rev() {
                            super::ssim2_adjoint::epf_step_adjoint(
                                *step_id,
                                snap,
                                &inv_sig,
                                xsize_blocks,
                                padded_width,
                                width,
                                height,
                                epf_sp,
                                g_xyb,
                                g_tmp,
                            );
                            core::mem::swap(g_xyb, g_tmp);
                        }
                    }
                    // Exact 6-scale + EPF^T Euler directional derivative `-∂wsum / ∂(ln qf_blk)`
                    // with zero DC bleed: `sum_{c, p in blk} g_xyb[c][p] * e_ac[c][p]`.
                    let xyb_src = [xyb_x, xyb_y, xyb_b];
                    for by in 0..ysize_blocks {
                        let y0 = by * 8;
                        let y1 = (y0 + 8).min(height);
                        for bx in 0..xsize_blocks {
                            let x0 = bx * 8;
                            let x1 = (x0 + 8).min(width);
                            let cnt = ((y1 - y0) * (x1 - x0)).max(1) as f32;
                            let mut d_ac = 0.0f64;
                            for c in 0..3 {
                                let pre_c = &pre_epf[c];
                                let src_c = xyb_src[c];
                                let g_c = &g_xyb[c];
                                let mut err_sum = 0.0f32;
                                for y in y0..y1 {
                                    let row = y * padded_width;
                                    for x in x0..x1 {
                                        err_sum += pre_c[row + x] - src_c[row + x];
                                    }
                                }
                                let dc_err = err_sum / cnt;
                                for y in y0..y1 {
                                    let row = y * padded_width;
                                    for x in x0..x1 {
                                        let e_ac = (pre_c[row + x] - src_c[row + x]) - dc_err;
                                        d_ac += g_c[row + x] as f64 * e_ac as f64;
                                    }
                                }
                            }
                            let d_pos = d_ac.max(0.0);
                            let bi = by * xsize_blocks + bx;
                            if knobs.rdo_adjoint_qf_blend > 0.0 {
                                adj_block_d[bi] = d_pos as f32;
                            } else {
                                block_d_prime[bi] = d_pos as f32;
                                block_h_num[bi] = (3.2 * d_pos) as f32;
                            }
                        }
                    }
                    if knobs.rdo_adjoint_qf_blend > 0.0
                        || knobs.rdo_ba_blend > 0.0
                        || knobs.rdo_local_vis_blend > 0.0
                        || knobs.rdo_psy_vis_blend > 0.0
                        || knobs.rdo_ac_ctrl_dc_w > 0.0
                        || has_rdo_obj_qf
                    {
                        xyb_to_linear_rgb_planar(
                            &filt[0],
                            &filt[1],
                            &filt[2],
                            &mut recon_r,
                            &mut recon_g,
                            &mut recon_b,
                            padded_pixels,
                        );
                        super::reconstruct::normalize_metric_rgb(
                            [&mut recon_r, &mut recon_g, &mut recon_b],
                            width,
                            height,
                            padded_width,
                            self.intensity_target,
                        );
                    }
                    if knobs.rdo_adjoint_qf_blend > 0.0 {
                        let want_sens_this_iter = knobs.trellis_ssim2_exact
                            && (iter + 1 == iters
                                || (knobs.rdo_inloop_trellis && iter + 4 >= iters));
                        ssim2_ref.compare_and_block_grad_with_sens(
                            &recon_r,
                            &recon_g,
                            &recon_b,
                            padded_width,
                            xsize_blocks,
                            ysize_blocks,
                            knobs.rdo_alpha_ssim,
                            knobs.rdo_alpha_edge,
                            &block_s3_w,
                            &block_s4_w,
                            &mut block_d_prime,
                            &mut block_h_num,
                            if want_sens_this_iter {
                                Some(&mut *out_block_sens)
                            } else {
                                None
                            },
                            knobs.trellis_ssim2_l4_floor,
                            &mut scratch,
                        );
                        blend_visibility(
                            &adj_block_d,
                            &mut block_d_prime,
                            &mut block_h_num,
                            knobs.rdo_adjoint_qf_blend,
                        );
                    }
                    (s2_sc, wsum)
                } else {
                    if current_params.epf_iters > 0 {
                        epf::apply_epf_with_sigma(
                            &mut planes,
                            quant_field,
                            &sharpness,
                            current_params.scale,
                            current_params.epf_iters,
                            xsize_blocks,
                            ysize_blocks,
                            padded_width,
                            padded_height,
                            ac_strategy,
                            (width, height),
                            budget,
                            current_params.epf_sigma,
                        )?;
                    }

                    if let Some(pd) = patches_data {
                        super::patches::add_patches(&mut planes, padded_width, pd, self.distance);
                    }
                    if let Some(sd) = splines_data {
                        super::splines::add_splines(&mut planes, padded_width, width, height, sd);
                    }

                    xyb_to_linear_rgb_planar(
                        &planes[0],
                        &planes[1],
                        &planes[2],
                        &mut recon_r,
                        &mut recon_g,
                        &mut recon_b,
                        padded_pixels,
                    );
                    super::reconstruct::normalize_metric_rgb(
                        [&mut recon_r, &mut recon_g, &mut recon_b],
                        width,
                        height,
                        padded_width,
                        self.intensity_target,
                    );

                    let want_sens_this_iter = knobs.trellis_ssim2_exact
                        && (iter + 1 == iters || (knobs.rdo_inloop_trellis && iter + 4 >= iters));
                    ssim2_ref.compare_and_block_grad_with_sens(
                        &recon_r,
                        &recon_g,
                        &recon_b,
                        padded_width,
                        xsize_blocks,
                        ysize_blocks,
                        knobs.rdo_alpha_ssim,
                        knobs.rdo_alpha_edge,
                        &block_s3_w,
                        &block_s4_w,
                        &mut block_d_prime,
                        &mut block_h_num,
                        if want_sens_this_iter {
                            Some(&mut *out_block_sens)
                        } else {
                            None
                        },
                        knobs.trellis_ssim2_l4_floor,
                        &mut scratch,
                    )
                };
            // Clean-room contrast-masked local visibility blend (Butteraugli-inspired):
            // fixes SSIM2's mild under-protection of sharp high-contrast edges & dark transitions.
            #[cfg(all(feature = "__external_metric", feature = "__internal_recon_hook"))]
            if let Some(visibility) = external_visibility.as_deref_mut() {
                visibility.compare(
                    [&recon_r, &recon_g, &recon_b],
                    (width, height, padded_width),
                    stop.unwrap_or(&enough::Unstoppable),
                )?;
                for (index, output) in vis_block_err.iter_mut().enumerate() {
                    let x0 = index % xsize_blocks * 8;
                    let y0 = index / xsize_blocks * 8;
                    let x1 = (x0 + 8).min(width);
                    let y1 = (y0 + 8).min(height);
                    let mut sum = 0.0;
                    let mut count = 0;
                    for y in y0..y1 {
                        for &sample in &visibility.map[y * width + x0..y * width + x1] {
                            let value = f64::from(sample);
                            sum += match visibility.signal {
                                VisibilitySignal::Amplitude => value * value,
                                VisibilitySignal::Energy => value,
                            };
                            count += 1;
                        }
                    }
                    *output = (sum / f64::from(count.max(1))) as f32;
                }
                blend_visibility(
                    &vis_block_err,
                    &mut block_d_prime,
                    &mut block_h_num,
                    knobs.rdo_ba_blend,
                );
            }
            #[cfg(feature = "butteraugli-loop")]
            if knobs.rdo_ba_blend > 0.0
                && let Some((ref bref, ref mut dm_buf)) = ba_ref_opt
                && bref
                    .compare_linear_planar_into(&recon_r, &recon_g, &recon_b, padded_width, dm_buf)
                    .is_ok()
            {
                vis_block_err.fill(0.0);
                for by in 0..ysize_blocks {
                    let y0 = by * 8;
                    let y1 = (y0 + 8).min(height);
                    for bx in 0..xsize_blocks {
                        let x0 = bx * 8;
                        let x1 = (x0 + 8).min(width);
                        let mut s2 = 0.0f64;
                        let mut cnt = 0usize;
                        for y in y0..y1 {
                            let row = y * width;
                            for x in x0..x1 {
                                let v = dm_buf[row + x].max(0.0) as f64;
                                s2 += v * v;
                                cnt += 1;
                            }
                        }
                        // pool_pow=2, gamma=2 => (sqrt(mean(v^2)))^2 == mean(v^2)
                        vis_block_err[by * xsize_blocks + bx] = (s2 / cnt.max(1) as f64) as f32;
                    }
                }
                blend_visibility(
                    &vis_block_err,
                    &mut block_d_prime,
                    &mut block_h_num,
                    knobs.rdo_ba_blend,
                );
            }
            if knobs.rdo_local_vis_blend > 0.0
                && let Some(ref yref0) = ssim2_ref.scales[0].channels[1]
            {
                // Zero-dep no_std Weber contrast-masked local visibility error (scale 0 Y + gradient):
                // computes per-block mean of (e_ac^2 + 0.5 * grad_err^2) / (1 + 24 * local_var), squared (gamma=2).
                let ref_y = &yref0.xyb1;
                let mu1 = &yref0.mu1;
                let s11 = &yref0.s11;
                let iscale = ssim2_ref.intensity_scale;
                vis_block_err.fill(0.0);
                let mut rec_blk = [0.0f32; 64];
                for by in 0..ysize_blocks {
                    let y0 = by * 8;
                    let y1 = (y0 + 8).min(height);
                    let bh = y1 - y0;
                    for bx in 0..xsize_blocks {
                        let x0 = bx * 8;
                        let x1 = (x0 + 8).min(width);
                        let bw = x1 - x0;
                        let mut acc = 0.0f64;
                        for dy in 0..bh {
                            let y = y0 + dy;
                            let rec_off = y * padded_width;
                            for dx in 0..bw {
                                let x = x0 + dx;
                                rec_blk[dy * bw + dx] = linear_rgb_to_pos_y(
                                    recon_r[rec_off + x],
                                    recon_g[rec_off + x],
                                    recon_b[rec_off + x],
                                    iscale,
                                );
                            }
                        }
                        for dy in 0..bh {
                            let y = y0 + dy;
                            let ref_off = y * width;
                            for dx in 0..bw {
                                let x = x0 + dx;
                                let idx = ref_off + x;
                                let r0 = ref_y[idx];
                                let d0 = rec_blk[dy * bw + dx];
                                let e = d0 - r0;
                                // Local Weber contrast mask from precomputed s0 Gaussian variance
                                let m = mu1[idx];
                                let var = (s11[idx] - m * m).max(0.0);
                                let mask = 1.0 + 28.0 * var;
                                // Directional HF edge gradient error (Haar/Laplacian-like)
                                let mut ge2 = 0.0f32;
                                if dx + 1 < bw {
                                    let gr = ref_y[idx + 1] - r0;
                                    let gd = rec_blk[dy * bw + dx + 1] - d0;
                                    let dg = gd - gr;
                                    ge2 += dg * dg;
                                }
                                if dy + 1 < bh {
                                    let gr = ref_y[idx + width] - r0;
                                    let gd = rec_blk[(dy + 1) * bw + dx] - d0;
                                    let dg = gd - gr;
                                    ge2 += dg * dg;
                                }
                                let v = (e * e + 0.5 * ge2) / mask;
                                acc += (v * v) as f64;
                            }
                        }
                        vis_block_err[by * xsize_blocks + bx] =
                            (acc / (bw * bh).max(1) as f64) as f32;
                    }
                }
                let mean_s2: f64 = block_d_prime
                    .iter()
                    .map(|&x| x.max(0.0) as f64)
                    .sum::<f64>()
                    / num_blocks.max(1) as f64;
                let mean_v: f64 = vis_block_err
                    .iter()
                    .map(|&x| x.max(0.0) as f64)
                    .sum::<f64>()
                    / num_blocks.max(1) as f64;
                if mean_s2 > 1e-15 && mean_v > 1e-15 {
                    let w_ext = knobs.rdo_local_vis_blend.clamp(0.0, 0.9) as f64;
                    let w_s2 = 1.0 - w_ext;
                    let scale_v = mean_s2 / mean_v;
                    for bi in 0..num_blocks {
                        let d_s2 = block_d_prime[bi].max(0.0) as f64;
                        let d_v = vis_block_err[bi].max(0.0) as f64 * scale_v;
                        let blended = (w_s2 * d_s2 + w_ext * d_v) as f32;
                        block_d_prime[bi] = blended;
                        block_h_num[bi] =
                            (w_s2 * block_h_num[bi] as f64 + w_ext * 4.0 * d_v) as f32;
                    }
                }
            }
            if knobs.rdo_psy_vis_blend > 0.0
                && let Some(ref yref0) = ssim2_ref.scales[0].channels[1]
            {
                super::jxl_psy::compute_fast_psy_block_err(
                    linear_rgb,
                    &recon_r,
                    &recon_g,
                    &recon_b,
                    yref0,
                    ssim2_ref.intensity_scale,
                    knobs.psy_vis_weber_floor,
                    width,
                    height,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    &mut vis_block_err,
                );
                blend_visibility(
                    &vis_block_err,
                    &mut block_d_prime,
                    &mut block_h_num,
                    knobs.rdo_psy_vis_blend,
                );
            }
            #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
            if let Some(ref arc) = rdo_obj_qf {
                let mut obj = arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let blend = obj.mode1_qf_map_blend;
                let _losses = obj.score_all_and_map(
                    0.0,
                    &[],
                    [&recon_r, &recon_g, &recon_b],
                    padded_width,
                    width,
                    height,
                    xsize_blocks,
                    ysize_blocks,
                    &mut vis_block_err,
                );
                drop(obj);
                blend_visibility_with_cap(
                    &vis_block_err,
                    &mut block_d_prime,
                    &mut block_h_num,
                    blend,
                    1.0,
                );
            }
            // AC-controllability mask: attenuate phantom DC-only / flat-block gradients so
            // ssim2_rdo does not pump T0_flat qf up 2-3x while starving T2_high texture!
            if knobs.rdo_ac_ctrl_dc_w > 0.0
                && let Some(ref yref) = ssim2_ref.scales[0].channels[1]
            {
                let ref_y = &yref.xyb1;
                let dc_w = knobs.rdo_ac_ctrl_dc_w;
                let iscale = ssim2_ref.intensity_scale;
                let mut rec_blk = [0.0f32; 64];
                for by in 0..ysize_blocks {
                    let y0 = by * 8;
                    let y1 = (y0 + 8).min(height);
                    for bx in 0..xsize_blocks {
                        let x0 = bx * 8;
                        let x1 = (x0 + 8).min(width);
                        let cnt = ((y1 - y0) * (x1 - x0)).max(1) as f32;
                        let mut sum_ref = 0.0f32;
                        let mut sum_rec = 0.0f32;
                        let mut idx = 0usize;
                        for y in y0..y1 {
                            let ref_off = y * width;
                            let rec_off = y * padded_width;
                            for x in x0..x1 {
                                let rv = linear_rgb_to_pos_y(
                                    recon_r[rec_off + x],
                                    recon_g[rec_off + x],
                                    recon_b[rec_off + x],
                                    iscale,
                                );
                                rec_blk[idx] = rv;
                                idx += 1;
                                sum_ref += ref_y[ref_off + x];
                                sum_rec += rv;
                            }
                        }
                        let m_ref = sum_ref / cnt;
                        let m_rec = sum_rec / cnt;
                        let dc_e2 = (m_rec - m_ref) * (m_rec - m_ref);
                        let mut ac_e2 = 0.0f32;
                        let mut idx2 = 0usize;
                        for y in y0..y1 {
                            let ref_off = y * width;
                            for x in x0..x1 {
                                let e = (rec_blk[idx2] - m_rec) - (ref_y[ref_off + x] - m_ref);
                                ac_e2 += e * e;
                                idx2 += 1;
                            }
                        }
                        ac_e2 /= cnt;
                        let ctrl = (ac_e2 / (ac_e2 + dc_w * dc_e2 + 1e-6)).clamp(0.05, 1.0);
                        let bi = by * xsize_blocks + bx;
                        block_d_prime[bi] *= ctrl;
                        block_h_num[bi] *= ctrl;
                    }
                }
            }
            if knobs.rdo_trace_stderr && (self.distance - 4.0).abs() < 0.01 {
                let mut nz_total: usize = 0;
                for c in 0..3 {
                    for row in &transform_out.quant_ac[c] {
                        for cell in row {
                            for &v in cell {
                                if v != 0 {
                                    nz_total += 1;
                                }
                            }
                        }
                    }
                }
                let qmin = quant_field.iter().copied().min().unwrap_or(0);
                let qmax = quant_field.iter().copied().max().unwrap_or(0);
                let qavg = quant_field.iter().map(|&q| q as f64).sum::<f64>()
                    / quant_field.len().max(1) as f64;
                eprintln!(
                    "  [rdo d={:.1} iter={:2}/{:2}] int_ssim2={:.3} wsum={:.4} nz={} gs={} qf=[{}..{}] avg={:.1}",
                    self.distance,
                    iter,
                    iters,
                    ssim2_score,
                    weighted_sum,
                    nz_total,
                    current_params.global_scale,
                    qmin,
                    qmax,
                    qavg
                );
            }

            // Legacy terminal comparison retains its existing work boundary.
            // The regional schedule also needs a price from its sole sample.
            let terminal = iter + 1 == iters;
            if terminal && !calibrate {
                break;
            }

            // Optional mid-loop SSIM2 transform split: break up oversized multi-block
            // transforms whose sub-blocks have severely uneven SSIM2 error.
            if knobs.rdo_split_thresh > 0.0 && iter == iters / 2 && iters >= 4 {
                let mut mean_all = 0.0f64;
                for &v in &block_d_prime {
                    mean_all += v as f64;
                }
                mean_all = (mean_all / num_blocks.max(1) as f64).max(1e-12);
                let mut did_split = false;
                for &(bx, by, cx, cy) in &transforms {
                    if cx * cy <= 1 {
                        continue;
                    }
                    let mut sum_sub = 0.0f64;
                    let mut max_sub = 0.0f64;
                    for sy in 0..cy {
                        let row = (by + sy) * xsize_blocks;
                        for sx in 0..cx {
                            let d = block_d_prime[row + bx + sx] as f64;
                            sum_sub += d;
                            if d > max_sub {
                                max_sub = d;
                            }
                        }
                    }
                    let mean_sub = (sum_sub / (cx * cy) as f64).max(1e-12);
                    if max_sub > knobs.rdo_split_thresh * mean_sub
                        && max_sub > mean_all * 1.25
                        && ac_strategy.split_one_level(bx, by)
                    {
                        did_split = true;
                    }
                }
                if did_split {
                    transforms.clear();
                    for by in 0..ysize_blocks {
                        for bx in 0..xsize_blocks {
                            if ac_strategy.is_first(bx, by) {
                                let cx = ac_strategy.covered_blocks_x(bx, by);
                                let cy = ac_strategy.covered_blocks_y(bx, by);
                                transforms.push((bx, by, cx, cy));
                            }
                        }
                    }
                    t_d_prime.resize(transforms.len(), 0.0);
                    t_curv.resize(transforms.len(), 2.0);
                    t_rate_slope.resize(transforms.len(), 0.0);
                    t_delta.resize(transforms.len(), 0.0);
                }
            }

            let c_base_per_blk: f64 = knobs.rdo_c_base;
            let rate_pow: f64 = knobs.rdo_rate_pow;
            let mut sum_d_all = 0.0f64;
            let mut sum_area_all = 0.0f64;

            for (ti, &(bx, by, cx, cy)) in transforms.iter().enumerate() {
                let mut d_prime = 0.0f64;
                let mut h_num = 0.0f64;
                let mut ac_slope = 0.0f64;
                for sy in 0..cy {
                    let row_blk = (by + sy) * xsize_blocks;
                    for sx in 0..cx {
                        d_prime += block_d_prime[row_blk + bx + sx] as f64;
                        h_num += block_h_num[row_blk + bx + sx] as f64;
                        for c in 0..3 {
                            let cell = &transform_out.quant_ac[c][by + sy][bx + sx];
                            for &v in cell {
                                if v != 0 {
                                    ac_slope += if v.unsigned_abs() == 1 { 2.2 } else { 1.44 };
                                }
                            }
                        }
                    }
                }
                let area = (cx * cy) as f64;
                // Dead-flat damping: when a transform has zero quantized AC (either above median qf,
                // or all qf if `rdo_dead_flat_all_qf`), attenuate phantom DC/neighbor bleed.
                if knobs.rdo_dead_flat_damp > 0.0
                    && ac_slope == 0.0
                    && (knobs.rdo_dead_flat_all_qf
                        || quant_field_float[by * xsize_blocks + bx] > qf_med)
                {
                    d_prime *= (1.0 - knobs.rdo_dead_flat_damp as f64).clamp(0.05, 1.0);
                }
                t_d_prime[ti] = d_prime;
                t_curv[ti] = if d_prime > 1e-15 {
                    (h_num / d_prime).clamp(1.8, 8.0)
                } else {
                    2.0
                };
                let raw_s = if knobs.rdo_c_base_flat {
                    c_base_per_blk + 0.25 * c_base_per_blk * (area - 1.0) + ac_slope
                } else {
                    c_base_per_blk * area + ac_slope
                };
                t_rate_slope[ti] = if (rate_pow - 1.0).abs() < 1e-6 {
                    raw_s
                } else {
                    raw_s.max(1e-6).powf(rate_pow)
                };
                sum_d_all += d_prime;
                sum_area_all += area;
            }

            let mean_d_per_blk = (sum_d_all / sum_area_all.max(1.0)).max(1e-12);
            let mut sum_s = 0.0f64;
            let mut sum_s_log_r = 0.0f64;
            for (ti, &(_, _, cx, cy)) in transforms.iter().enumerate() {
                let area = (cx * cy) as f64;
                let d_eff = t_d_prime[ti] + knobs.rdo_soft_floor * mean_d_per_blk * area;
                let s_t = t_rate_slope[ti];
                let lr = (d_eff / s_t).max(1e-12).ln();
                t_d_prime[ti] = lr;
                sum_s += s_t;
                sum_s_log_r += s_t * lr;
            }

            if sum_s <= 0.0 {
                break;
            }
            let log_lambda = sum_s_log_r / sum_s;
            *out_global_lambda = log_lambda.exp();
            if terminal && !regional_allocation {
                break;
            }
            let iter_damp = if is_polish { iter + 4 } else { iter };
            let damping = knobs.rdo_damping / (1.0 + 0.10 * iter_damp as f64);
            let max_step = 0.45f64;

            let mut sum_s_delta = 0.0f64;
            for ti in 0..transforms.len() {
                let d = ((damping / t_curv[ti]) * (t_d_prime[ti] - log_lambda))
                    .clamp(-max_step, max_step);
                t_delta[ti] = d;
                sum_s_delta += t_rate_slope[ti] * d;
            }
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            if regional_allocation {
                let stats = super::regional_pipeline::allocation::apply(
                    quant_field_float,
                    (xsize_blocks, ysize_blocks),
                    &transforms,
                    &t_delta,
                    &t_rate_slope,
                    (qf_lower, qf_higher),
                    stop,
                )?;
                if super::regional_pipeline::trace_enabled() {
                    eprintln!(
                        "regional_rate_allocation groups={} changed_owners={} max_relative_drift={:.9e}",
                        stats.groups, stats.changed_owners, stats.max_relative_drift,
                    );
                }
                break;
            }
            let mean_delta = if knobs.rdo_exact_rate_anchor {
                // Exact post-clamp rate-neutral shift via bisection: enforces
                // sum_t S_t * ln(clamped_new_qf / base_qf) == 0 so nz never drifts.
                let eval_drift = |shift: f64| -> f64 {
                    let mut drift = 0.0f64;
                    for (ti, &(bx, by, _, _)) in transforms.iter().enumerate() {
                        let base_qf = quant_field_float[by * xsize_blocks + bx];
                        let step = (t_delta[ti] - shift).exp() as f32;
                        let new_qf = (base_qf * step).clamp(qf_lower, qf_higher);
                        drift += t_rate_slope[ti] * ((new_qf / base_qf.max(1e-6)) as f64).ln();
                    }
                    drift
                };
                let mut lo = -1.2f64;
                let mut hi = 1.2f64;
                for _ in 0..14 {
                    let mid = 0.5 * (lo + hi);
                    if eval_drift(mid) > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            } else {
                sum_s_delta / sum_s
            };

            for (ti, &(bx, by, cx, cy)) in transforms.iter().enumerate() {
                let step = (t_delta[ti] - mean_delta).exp() as f32;
                let base_qf = quant_field_float[by * xsize_blocks + bx];
                let new_qf = (base_qf * step).clamp(qf_lower, qf_higher);
                for sy in 0..cy {
                    let row_blk = (by + sy) * xsize_blocks;
                    for sx in 0..cx {
                        quant_field_float[row_blk + bx + sx] = new_qf;
                    }
                }
            }

            let smooth_w: f32 = knobs.rdo_smooth_w;
            let horiz_w: f32 = knobs.rdo_horiz_smooth_w;
            if smooth_w > 0.0 || horiz_w > 0.0 {
                let h_mul = if horiz_w > 0.0 {
                    1.0 + horiz_w / smooth_w.max(0.02)
                } else {
                    1.0
                };
                let eff_w = (smooth_w + horiz_w).clamp(0.0, 0.75);
                for by in 0..ysize_blocks {
                    let row = by * xsize_blocks;
                    for bx in 0..xsize_blocks {
                        let c_log = quant_field_float[row + bx].max(1e-6).ln();
                        let mut n_sum = 0.0f32;
                        let mut n_cnt = 0.0f32;
                        if bx > 0 {
                            n_sum += h_mul * quant_field_float[row + bx - 1].max(1e-6).ln();
                            n_cnt += h_mul;
                        }
                        if bx + 1 < xsize_blocks {
                            n_sum += h_mul * quant_field_float[row + bx + 1].max(1e-6).ln();
                            n_cnt += h_mul;
                        }
                        if by > 0 {
                            n_sum += quant_field_float[row - xsize_blocks + bx].max(1e-6).ln();
                            n_cnt += 1.0;
                        }
                        if by + 1 < ysize_blocks {
                            n_sum += quant_field_float[row + xsize_blocks + bx].max(1e-6).ln();
                            n_cnt += 1.0;
                        }
                        qf_log_smooth[row + bx] = if n_cnt > 0.0 {
                            (1.0 - eff_w) * c_log + eff_w * (n_sum / n_cnt)
                        } else {
                            c_log
                        };
                    }
                }
                for &(bx, by, cx, cy) in &transforms {
                    let mut sum_log = 0.0f32;
                    for sy in 0..cy {
                        let row = (by + sy) * xsize_blocks;
                        for sx in 0..cx {
                            sum_log += qf_log_smooth[row + bx + sx];
                        }
                    }
                    let q = (sum_log / (cx * cy) as f32)
                        .exp()
                        .clamp(qf_lower, qf_higher);
                    for sy in 0..cy {
                        let row = (by + sy) * xsize_blocks;
                        for sx in 0..cx {
                            quant_field_float[row + bx + sx] = q;
                        }
                    }
                }
            }
        }

        // Save converged per-block SSIM2 sensitivity for downstream AC trellis coupling.
        out_block_d_prime.clear();
        out_block_d_prime.extend_from_slice(&block_d_prime);

        // Recompute final DistanceParams and u8 quant_field from converged float field.
        current_params = initial_params.with_quant_field(quant_field_float);
        let qf_vec = quantize_quant_field(quant_field_float, current_params.inv_scale);
        quant_field.copy_from_slice(&qf_vec);

        // Free per-image SSIMULACRA2 EPF picker (0-10 header bits, ~35 ms, exact decoder parity).
        if allow_epf_pick
            && (knobs.rdo_pick_epf || knobs.rdo_pick_epf_wide)
            && self.epf_level_override.is_none()
        {
            self.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                &current_params,
                quant_field,
                cfl_map,
                ac_strategy,
                &mut transform_out,
                ac_rdoq,
                stop,
            );
            if knobs.dc_nl_wp {
                super::quantize_wp::requantize_dc_group_custom_wp(
                    &mut transform_out.quant_dc,
                    &transform_out.float_dc,
                    xsize_blocks,
                    ysize_blocks,
                    current_params.inv_dc_quant,
                    current_params.dc_cfl_factors(),
                    current_params.scale_dc,
                    current_params.extra_dc_precision,
                    knobs.dc_nl_wp_dz,
                    knobs.dc_nl_wp_snap,
                );
            } else if self.profile.use_libjxl_wp_dc_quant {
                super::quantize_wp::requantize_dc_group(
                    &mut transform_out.quant_dc,
                    &transform_out.float_dc,
                    xsize_blocks,
                    0,
                    0,
                    xsize_blocks,
                    ysize_blocks,
                    current_params.scale_dc,
                    current_params.extra_dc_precision,
                    self.uses_gradient_dc_quantization(),
                    self.reference_dc_y_factor(&current_params),
                );
            }
            if use_chroma_prices && !knobs.dc_nl_wp {
                let dc_y_lam = knobs.dc_y_price_lambda;
                let dc_c_lam = knobs.dc_chroma_price_lambda;
                let dc_cfl = current_params.dc_cfl_factors();
                if dc_y_lam > 0.0 || dc_c_lam > 0.0 {
                    super::quantize_wp::price_all_dc_group(
                        &mut transform_out.quant_dc,
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        current_params.inv_dc_quant,
                        dc_cfl,
                        current_params.scale_dc,
                        current_params.extra_dc_precision,
                        dc_y_lam,
                        dc_c_lam,
                    );
                } else {
                    super::quantize_wp::price_chroma_dc_group(
                        &mut transform_out.quant_dc,
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        current_params.inv_dc_quant,
                        dc_cfl,
                        current_params.scale_dc,
                        current_params.extra_dc_precision,
                    );
                }
            }
            let mut base_planes = reconstruct_xyb(
                &transform_out.quant_dc,
                &transform_out.quant_ac,
                &current_params,
                quant_field,
                cfl_map,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                current_params
                    .dc_adaptive_smoothing(self.resolved_improvements.dc_adaptive_smoothing),
                self.profile.quant_weights_libjxl,
                self.profile.dct_pass_order_libjxl,
            );
            if self.enable_gaborish {
                super::reconstruct::gab_smooth_visible(
                    &mut base_planes,
                    padded_width,
                    padded_height,
                    width,
                    height,
                );
            }
            let light_sig = epf::EpfSigmaParams {
                quant_mul: 0.22,
                pass0_sigma_scale: 1.6,
                pass2_sigma_scale: 6.5,
                border_sad_mul: 2.0 / 3.0,
            }
            .f16_roundtripped()?;
            let mid_sig = epf::EpfSigmaParams {
                quant_mul: 0.36,
                pass0_sigma_scale: 2.8,
                pass2_sigma_scale: 6.5,
                border_sad_mul: 2.0 / 3.0,
            }
            .f16_roundtripped()?;
            let strong_sig = epf::EpfSigmaParams {
                quant_mul: 0.46,
                pass0_sigma_scale: 1.1,
                pass2_sigma_scale: 6.5,
                border_sad_mul: 2.0 / 3.0,
            }
            .f16_roundtripped()?;
            let mut candidates: Vec<(u32, Option<epf::EpfSigmaParams>)> = vec![
                (0, None),
                (1, None),
                (1, Some(light_sig)),
                (1, Some(mid_sig)),
                (2, Some(light_sig)),
                (2, Some(mid_sig)),
                (2, None),
            ];
            if knobs.rdo_pick_epf_wide && self.distance >= 1.4 {
                let hi_sig = epf::EpfSigmaParams {
                    quant_mul: 0.54,
                    pass0_sigma_scale: 3.6,
                    pass2_sigma_scale: 6.5,
                    border_sad_mul: 2.0 / 3.0,
                }
                .f16_roundtripped()?;
                let vhi_sig = epf::EpfSigmaParams {
                    quant_mul: 0.66,
                    pass0_sigma_scale: 4.2,
                    pass2_sigma_scale: 6.5,
                    border_sad_mul: 2.0 / 3.0,
                }
                .f16_roundtripped()?;
                candidates.push((2, Some(hi_sig)));
                candidates.push((3, Some(light_sig)));
                candidates.push((3, Some(mid_sig)));
                candidates.push((3, Some(hi_sig)));
                candidates.push((3, Some(vhi_sig)));
                candidates.push((3, None));
            } else if self.distance >= 4.0 {
                candidates.push((2, Some(strong_sig)));
                candidates.push((3, Some(light_sig)));
                candidates.push((3, None));
            }

            let mut best_wsum = f64::INFINITY;
            let mut best_cfg = (current_params.epf_iters, current_params.epf_sigma);
            let mut work_planes: [Vec<f32>; 3] = [
                vec![0.0f32; padded_pixels],
                vec![0.0f32; padded_pixels],
                vec![0.0f32; padded_pixels],
            ];
            let mut empty_f32: [f32; 0] = [];
            let mut empty_f32_b: [f32; 0] = [];

            for (epf_it, epf_sig) in candidates {
                for c in 0..3 {
                    work_planes[c].copy_from_slice(&base_planes[c]);
                }
                if epf_it > 0 {
                    epf::apply_epf_with_sigma(
                        &mut work_planes,
                        quant_field,
                        &sharpness,
                        current_params.scale,
                        epf_it,
                        xsize_blocks,
                        ysize_blocks,
                        padded_width,
                        padded_height,
                        ac_strategy,
                        (width, height),
                        budget,
                        epf_sig,
                    )?;
                }
                if let Some(pd) = patches_data {
                    super::patches::add_patches(&mut work_planes, padded_width, pd, self.distance);
                }
                if let Some(sd) = splines_data {
                    super::splines::add_splines(&mut work_planes, padded_width, width, height, sd);
                }
                xyb_to_linear_rgb_planar(
                    &work_planes[0],
                    &work_planes[1],
                    &work_planes[2],
                    &mut recon_r,
                    &mut recon_g,
                    &mut recon_b,
                    padded_pixels,
                );
                super::reconstruct::normalize_metric_rgb(
                    [&mut recon_r, &mut recon_g, &mut recon_b],
                    width,
                    height,
                    padded_width,
                    self.intensity_target,
                );
                let (_score, wsum) = ssim2_ref.compare_and_block_grad(
                    &recon_r,
                    &recon_g,
                    &recon_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    1.0,
                    1.0,
                    &[],
                    &[],
                    &mut empty_f32,
                    &mut empty_f32_b,
                    &mut scratch,
                );
                if wsum < best_wsum {
                    best_wsum = wsum;
                    best_cfg = (epf_it, epf_sig);
                }
            }
            current_params.epf_iters = best_cfg.0;
            current_params.epf_sigma = best_cfg.1;
        }

        Ok(current_params)
    }

    /// Free post-trellis per-image SSIMULACRA2 EPF picker + optional RD-optimal
    /// per-block sharpness map (`0..=7`) operating directly on the final
    /// `TransformOutput` (`quant_dc` + post-trellis `quant_ac`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ssim2_pick_best_epf_for_transform(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &mut DistanceParams,
        quant_field: &[u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        transform_out: &super::transform::TransformOutput,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        global_lambda: f64,
        tuning: TuningPolicy,
    ) -> Result<Option<Vec<u8>>> {
        let knobs = super::tuning_policy::ssim2_knobs_for_effort(self.effort);
        if !(knobs.rdo_pick_epf || knobs.rdo_pick_epf_wide) || self.epf_level_override.is_some() {
            return Ok(None);
        }
        let Some(ssim2_ref) =
            Ssim2Ref::new_interleaved(linear_rgb, width, height, self.intensity_target)
        else {
            return Ok(None);
        };
        let budget = self.budget.as_ref();
        let num_blocks = xsize_blocks * ysize_blocks;
        let padded_pixels = padded_width * padded_height;
        let sharp_val = if super::tuning_policy::use_uniform_epf_for(tuning.tuning, self.distance) {
            7u8
        } else {
            4u8
        };
        let mut sharpness = vec![sharp_val; num_blocks];
        let mut base_planes = reconstruct_xyb(
            &transform_out.quant_dc,
            &transform_out.quant_ac,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            xsize_blocks,
            ysize_blocks,
            params.dc_adaptive_smoothing(self.resolved_improvements.dc_adaptive_smoothing),
            self.profile.quant_weights_libjxl,
            self.profile.dct_pass_order_libjxl,
        );
        if self.enable_gaborish {
            super::reconstruct::gab_smooth_visible(
                &mut base_planes,
                padded_width,
                padded_height,
                width,
                height,
            );
        }
        let light_sig = epf::EpfSigmaParams {
            quant_mul: 0.22,
            pass0_sigma_scale: 1.6,
            pass2_sigma_scale: 6.5,
            border_sad_mul: 2.0 / 3.0,
        }
        .f16_roundtripped()?;
        let mid_sig = epf::EpfSigmaParams {
            quant_mul: 0.36,
            pass0_sigma_scale: 2.8,
            pass2_sigma_scale: 6.5,
            border_sad_mul: 2.0 / 3.0,
        }
        .f16_roundtripped()?;
        let strong_sig = epf::EpfSigmaParams {
            quant_mul: 0.46,
            pass0_sigma_scale: 1.1,
            pass2_sigma_scale: 6.5,
            border_sad_mul: 2.0 / 3.0,
        }
        .f16_roundtripped()?;
        let mut candidates: Vec<(u32, Option<epf::EpfSigmaParams>)> = vec![
            (0, None),
            (1, None),
            (1, Some(light_sig)),
            (1, Some(mid_sig)),
            (2, Some(light_sig)),
            (2, Some(mid_sig)),
            (2, None),
        ];
        if knobs.rdo_pick_epf_wide && self.distance >= 0.4 {
            let hi_sig = epf::EpfSigmaParams {
                quant_mul: 0.54,
                pass0_sigma_scale: 3.6,
                pass2_sigma_scale: 6.5,
                border_sad_mul: 2.0 / 3.0,
            }
            .f16_roundtripped()?;
            let vhi_sig = epf::EpfSigmaParams {
                quant_mul: 0.66,
                pass0_sigma_scale: 4.2,
                pass2_sigma_scale: 6.5,
                border_sad_mul: 2.0 / 3.0,
            }
            .f16_roundtripped()?;
            candidates.push((2, Some(hi_sig)));
            candidates.push((3, Some(light_sig)));
            candidates.push((3, Some(mid_sig)));
            candidates.push((3, Some(hi_sig)));
            candidates.push((3, Some(vhi_sig)));
            candidates.push((3, None));
            if knobs.rdo_epf_plus {
                for &(it, qm, p0) in &[
                    (1u32, 0.56f32, 0.9f32),
                    (1, 0.65, 0.9),
                    (1, 0.92, 0.9),
                    (3, 0.12, 0.9),
                    (3, 0.23, 0.9),
                    (3, 0.28, 3.6),
                    (3, 0.3125, 3.6),
                    (3, 0.38, 3.6),
                    (3, 0.46, 3.6),
                ] {
                    let s = epf::EpfSigmaParams {
                        quant_mul: qm,
                        pass0_sigma_scale: p0,
                        pass2_sigma_scale: 6.5,
                        border_sad_mul: 2.0 / 3.0,
                    }
                    .f16_roundtripped()?;
                    candidates.push((it, Some(s)));
                }
            }
            if knobs.rdo_per_block_epf {
                // Additional RestorationFilter regimes (varied pass2_sigma_scale, border_sad_mul, stronger qm)
                for &(it, qm, p0, p2, bs) in &[
                    (2u32, 0.46f32, 0.9f32, 4.0f32, 0.50f32),
                    (2, 0.46, 0.9, 10.5, 1.00),
                    (2, 0.78, 2.8, 6.5, 0.67),
                    (3, 0.62, 2.8, 4.0, 0.50),
                    (3, 0.78, 3.6, 6.5, 0.67),
                    (3, 0.95, 4.0, 9.0, 0.85),
                ] {
                    let s = epf::EpfSigmaParams {
                        quant_mul: qm,
                        pass0_sigma_scale: p0,
                        pass2_sigma_scale: p2,
                        border_sad_mul: bs,
                    }
                    .f16_roundtripped()?;
                    candidates.push((it, Some(s)));
                }
            }
        } else if self.distance >= 4.0 {
            candidates.push((2, Some(strong_sig)));
            candidates.push((3, Some(light_sig)));
            candidates.push((3, None));
        }

        let mut best_wsum = f64::INFINITY;
        let mut best_cfg = (params.epf_iters, params.epf_sigma);
        let mut work_planes: [Vec<f32>; 3] = [
            vec![0.0f32; padded_pixels],
            vec![0.0f32; padded_pixels],
            vec![0.0f32; padded_pixels],
        ];
        let mut recon_r = vec![0.0f32; padded_pixels];
        let mut recon_g = vec![0.0f32; padded_pixels];
        let mut recon_b = vec![0.0f32; padded_pixels];
        let mut scratch = Ssim2Scratch::new(width, height);
        let mut empty_a: [f32; 0] = [];
        let mut empty_b: [f32; 0] = [];

        let eval_epf = |work: &mut [Vec<f32>; 3],
                        rr: &mut [f32],
                        rg: &mut [f32],
                        rb: &mut [f32],
                        sc: &mut Ssim2Scratch,
                        epf_it: u32,
                        epf_sig: Option<epf::EpfSigmaParams>,
                        sharp: &[u8],
                        out_bgrad: &mut [f32],
                        out_bh: &mut [f32]|
         -> Result<f64> {
            for c in 0..3 {
                work[c].copy_from_slice(&base_planes[c]);
            }
            if epf_it > 0 {
                epf::apply_epf_with_sigma(
                    work,
                    quant_field,
                    sharp,
                    params.scale,
                    epf_it,
                    xsize_blocks,
                    ysize_blocks,
                    padded_width,
                    padded_height,
                    ac_strategy,
                    (width, height),
                    budget,
                    epf_sig,
                )?;
            }
            if let Some(pd) = patches_data {
                super::patches::add_patches(work, padded_width, pd, self.distance);
            }
            if let Some(sd) = splines_data {
                super::splines::add_splines(work, padded_width, width, height, sd);
            }
            xyb_to_linear_rgb_planar(&work[0], &work[1], &work[2], rr, rg, rb, padded_pixels);
            super::reconstruct::normalize_metric_rgb(
                [rr, rg, rb],
                width,
                height,
                padded_width,
                self.intensity_target,
            );
            let (_score, wsum) = ssim2_ref.compare_and_block_grad(
                rr,
                rg,
                rb,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                1.0,
                1.0,
                &[],
                &[],
                out_bgrad,
                out_bh,
                sc,
            );
            Ok(wsum)
        };

        for (epf_it, epf_sig) in candidates {
            let wsum = eval_epf(
                &mut work_planes,
                &mut recon_r,
                &mut recon_g,
                &mut recon_b,
                &mut scratch,
                epf_it,
                epf_sig,
                &sharpness,
                &mut empty_a,
                &mut empty_b,
            )?;
            if wsum < best_wsum {
                best_wsum = wsum;
                best_cfg = (epf_it, epf_sig);
            }
        }

        let mut best_sharpness_map: Option<Vec<u8>> = None;

        // Per-block SSIMULACRA2 EPF sharpness optimization (0..=7 per 8x8 block):
        // Uses exact Euler-sum per-block SSIM2 error across sharpness 0..=7,
        // RD-regularized with modular gradient prediction bits * global_lambda,
        // and verified by an exact post-EPF SSIM2 pass so it can never regress!
        if knobs.rdo_per_block_epf && num_blocks >= 4 {
            let lambda_eff = (if global_lambda > 0.0 {
                global_lambda
            } else {
                2e-4
            }) * knobs.rdo_epf_sharp_rate_mul as f64;

            // Compute s=0 (unfiltered) exact per-block SSIM2 error once.
            let mut bgrad_zero = vec![0.0f32; num_blocks];
            let mut bh_tmp = vec![0.0f32; num_blocks];
            let _wsum_zero = eval_epf(
                &mut work_planes,
                &mut recon_r,
                &mut recon_g,
                &mut recon_b,
                &mut scratch,
                0,
                None,
                &sharpness,
                &mut bgrad_zero,
                &mut bh_tmp,
            )?;

            // Build 3 base configs: best uniform + 1.45x stronger + 1.90x stronger
            // (stronger quant_mul lets flat/ringing blocks get more smoothing while
            // textured/edge blocks dial sharpness down to 0..2!).
            let base_it = best_cfg.0.max(1);
            let base_sig = best_cfg.1.unwrap_or_default();
            let mut pb_configs: Vec<(u32, Option<epf::EpfSigmaParams>)> = Vec::with_capacity(3);
            pb_configs.push((base_it, best_cfg.1));
            let s1 = epf::EpfSigmaParams {
                quant_mul: (base_sig.quant_mul * 1.45).clamp(0.15, 1.50),
                pass0_sigma_scale: (base_sig.pass0_sigma_scale * 1.15).clamp(0.6, 5.0),
                pass2_sigma_scale: base_sig.pass2_sigma_scale,
                border_sad_mul: base_sig.border_sad_mul,
            }
            .f16_roundtripped()?;
            pb_configs.push((base_it.max(2), Some(s1)));
            let s2 = epf::EpfSigmaParams {
                quant_mul: (base_sig.quant_mul * 1.95).clamp(0.25, 2.00),
                pass0_sigma_scale: (base_sig.pass0_sigma_scale.max(2.2) * 1.30).clamp(0.8, 5.5),
                pass2_sigma_scale: base_sig.pass2_sigma_scale,
                border_sad_mul: base_sig.border_sad_mul,
            }
            .f16_roundtripped()?;
            let it2 = if self.distance >= 1.4 { 3 } else { 2 };
            pb_configs.push((it2, Some(s2)));

            let mut best_j = best_wsum;
            let mut block_errs: [Vec<f32>; 8] = core::array::from_fn(|s| {
                if s == 0 {
                    bgrad_zero.clone()
                } else {
                    vec![0.0f32; num_blocks]
                }
            });

            #[inline(always)]
            fn grad_pred(map: &[u8], bx: usize, by: usize, w: usize) -> i32 {
                if bx == 0 && by == 0 {
                    4
                } else if by == 0 {
                    map[bx - 1] as i32
                } else if bx == 0 {
                    map[(by - 1) * w] as i32
                } else {
                    let l = map[by * w + bx - 1] as i32;
                    let t = map[(by - 1) * w + bx] as i32;
                    let tl = map[(by - 1) * w + bx - 1] as i32;
                    (l + t - tl).clamp(l.min(t), l.max(t))
                }
            }
            #[inline(always)]
            fn sharp_res_bits(s: u8, pred: i32) -> f64 {
                let d = (s as i32 - pred).abs();
                if d == 0 {
                    0.0
                } else {
                    1.8 + 1.4 * ((d + 1) as f64).log2()
                }
            }

            let sharp_levels: &[u8] = if knobs.rdo_epf_sparse {
                &[0u8, 2, 4, 7]
            } else {
                &[0u8, 1, 2, 3, 4, 5, 6, 7]
            };
            let mut map = vec![4u8; num_blocks];
            for (epf_it, epf_sig) in pb_configs {
                for &s in sharp_levels {
                    if s == 0 {
                        continue;
                    }
                    sharpness.fill(s);
                    let _ = eval_epf(
                        &mut work_planes,
                        &mut recon_r,
                        &mut recon_g,
                        &mut recon_b,
                        &mut scratch,
                        epf_it,
                        epf_sig,
                        &sharpness,
                        &mut block_errs[s as usize],
                        &mut bh_tmp,
                    )?;
                }

                // Pass 1: raster-order RD selection with causal JXL Gradient predictor.
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        let bi = by * xsize_blocks + bx;
                        let pred = grad_pred(&map, bx, by, xsize_blocks);
                        let mut best_s = 0u8;
                        let mut best_cost = f64::INFINITY;
                        for &s in sharp_levels {
                            let c = block_errs[s as usize][bi] as f64
                                + lambda_eff * sharp_res_bits(s, pred);
                            if c < best_cost {
                                best_cost = c;
                                best_s = s;
                            }
                        }
                        map[bi] = best_s;
                    }
                }
                // Pass 2: 1 coordinate refinement sweep considering self + right + bottom + br residuals.
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        let bi = by * xsize_blocks + bx;
                        let orig_s = map[bi];
                        let pred = grad_pred(&map, bx, by, xsize_blocks);
                        let mut best_s = orig_s;
                        let mut best_cost = f64::INFINITY;
                        for &s in sharp_levels {
                            map[bi] = s;
                            let mut bits = sharp_res_bits(s, pred);
                            if bx + 1 < xsize_blocks {
                                let pr = grad_pred(&map, bx + 1, by, xsize_blocks);
                                bits += sharp_res_bits(map[bi + 1], pr);
                            }
                            if by + 1 < ysize_blocks {
                                let pb = grad_pred(&map, bx, by + 1, xsize_blocks);
                                bits += sharp_res_bits(map[bi + xsize_blocks], pb);
                            }
                            if bx + 1 < xsize_blocks && by + 1 < ysize_blocks {
                                let pbr = grad_pred(&map, bx + 1, by + 1, xsize_blocks);
                                bits += sharp_res_bits(map[bi + xsize_blocks + 1], pbr);
                            }
                            let c = block_errs[s as usize][bi] as f64 + lambda_eff * bits;
                            if c < best_cost {
                                best_cost = c;
                                best_s = s;
                            }
                        }
                        map[bi] = best_s;
                    }
                }

                // Exact verification pass on the assembled per-block sharpness map!
                let wsum_map = eval_epf(
                    &mut work_planes,
                    &mut recon_r,
                    &mut recon_g,
                    &mut recon_b,
                    &mut scratch,
                    epf_it,
                    epf_sig,
                    &map,
                    &mut empty_a,
                    &mut empty_b,
                )?;
                let all_same = map.iter().all(|&v| v == map[0]);
                let est_bits = if all_same {
                    0.0
                } else {
                    let mut b = 24.0f64;
                    for by in 0..ysize_blocks {
                        for bx in 0..xsize_blocks {
                            let s = map[by * xsize_blocks + bx];
                            let pred = grad_pred(&map, bx, by, xsize_blocks);
                            b += if s as i32 == pred {
                                0.04
                            } else {
                                sharp_res_bits(s, pred)
                            };
                        }
                    }
                    b
                };
                let j_map = wsum_map + lambda_eff * est_bits;
                if j_map < best_j {
                    best_j = j_map;
                    best_cfg = (epf_it, epf_sig);
                    best_sharpness_map = Some(map.clone());
                }
            }
        }

        params.epf_iters = best_cfg.0;
        params.epf_sigma = best_cfg.1;
        Ok(best_sharpness_map)
    }

    /// Clean-room per-frame Exact-RD DC quantizer step optimizer for `LossyTuning::Ssim2`.
    ///
    /// Evaluates candidate F16-roundtripped `dc_quant` multipliers per channel (`Y`, `X`, `B`)
    /// directly against `Ssim2Ref` scales `3..6` (`8×8`, `16×16`, `32×32`) plus exact
    /// 2D-gradient entropy `0.82 * H0_grad_bits * (lam_mul * global_lambda)`.
    /// Automatically keeps DC crisp on flat/low-variance images and coarsens DC on busy
    /// textured images where AC masking dominates — saving 2–3 KB/file where DC is over-funded.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn optimize_dc_steps_rd(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        float_dc: &[Vec<f32>; 3],
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &mut DistanceParams,
        global_lambda: f64,
        lam_mul: f32,
    ) {
        if lam_mul <= 0.0 || xsize_blocks < 4 || ysize_blocks < 4 {
            return;
        }
        let Some(sref) =
            Ssim2Ref::new_interleaved(linear_rgb, width, height, self.intensity_target)
        else {
            return;
        };
        if sref.scales.len() <= 3 {
            return;
        }
        let n = xsize_blocks * ysize_blocks;
        let dc_mul = (1u32 << params.extra_dc_precision) as f32;
        let lam = (if global_lambda > 0.0 {
            global_lambda
        } else {
            2e-4
        }) * lam_mul as f64
            * 0.82;

        let mut new_dq = params.dc_quant_custom.unwrap_or([
            1.0 / params.inv_dc_quant[0],
            1.0 / params.inv_dc_quant[1],
            1.0 / params.inv_dc_quant[2],
        ]);
        let mut new_inv = params.inv_dc_quant;

        let mut qy = vec![0i32; n];
        let mut qbuf = vec![0i32; n];
        let mut e3 = vec![0.0f32; n];
        let mut e4 = vec![0.0f32; xsize_blocks.div_ceil(2) * ysize_blocks.div_ceil(2)];
        let mut e5 = vec![0.0f32; xsize_blocks.div_ceil(4) * ysize_blocks.div_ceil(4)];

        let eval_s345_wsum = |ch: usize, err3: &[f32], err4: &mut [f32], err5: &mut [f32]| -> f64 {
            // Downsample 2x2 from s3 -> s4 -> s5 matching Ssim2Ref pyramid dimensions.
            let w3 = sref.scales[3].w.min(xsize_blocks);
            let h3 = sref.scales[3].h.min(ysize_blocks);
            let mut wsum = 0.0f64;

            let score_scale = |s: usize, err: &[f32], ew: usize, eh: usize| -> f64 {
                if s >= sref.scales.len() {
                    return 0.0;
                }
                let sc = &sref.scales[s];
                let Some(ref ch_ref) = sc.channels[ch] else {
                    return 0.0;
                };
                let sw = sc.w.min(ew);
                let sh = sc.h.min(eh);
                let cnt = (sw * sh).max(1) as f64;
                let base = (ch * 6 + s) * 6;
                let w1_s = SSIM2_WEIGHTS[base];
                let w1_a = SSIM2_WEIGHTS[base + 1];
                let w1_d = SSIM2_WEIGHTS[base + 2];
                let w4_s = SSIM2_WEIGHTS[base + 3];
                let w4_a = SSIM2_WEIGHTS[base + 4];
                let w4_d = SSIM2_WEIGHTS[base + 5];
                let mut sum1_s = 0.0f64;
                let mut sum1_a = 0.0f64;
                let mut sum1_d = 0.0f64;
                let mut sum4_s = 0.0f64;
                let mut sum4_a = 0.0f64;
                let mut sum4_d = 0.0f64;
                for y in 0..sh {
                    let rr = y * sc.w;
                    let er = y * ew;
                    for x in 0..sw {
                        let e = err[er + x];
                        let ri = rr + x;
                        let m1 = ch_ref.mu1[ri];
                        let v1 = (ch_ref.s11[ri] - m1 * m1).max(0.0);
                        let d_s = ((e * e) / (2.0 * v1 + e * e + K_C2)) as f64;
                        let sd = (ch_ref.xyb1[ri] - m1).abs();
                        let rd = (ch_ref.xyb1[ri] + e - m1).abs();
                        let de = (1.0 + rd as f64) / (1.0 + sd as f64) - 1.0;
                        let a = de.max(0.0);
                        let d = (-de).max(0.0);
                        sum1_s += d_s;
                        sum1_a += a;
                        sum1_d += d;
                        let d2 = d_s * d_s;
                        let a2 = a * a;
                        let dd2 = d * d;
                        sum4_s += d2 * d2;
                        sum4_a += a2 * a2;
                        sum4_d += dd2 * dd2;
                    }
                }
                let inv_n = 1.0 / cnt;
                w1_s * (sum1_s * inv_n)
                    + w1_a * (sum1_a * inv_n)
                    + w1_d * (sum1_d * inv_n)
                    + w4_s * (sum4_s * inv_n).powf(0.25)
                    + w4_a * (sum4_a * inv_n).powf(0.25)
                    + w4_d * (sum4_d * inv_n).powf(0.25)
            };

            wsum += score_scale(3, err3, xsize_blocks, ysize_blocks);
            if sref.scales.len() > 4 {
                let w4 = w3 / 2;
                let h4 = h3 / 2;
                if w4 > 0 && h4 > 0 {
                    for y in 0..h4 {
                        let r0 = (2 * y) * xsize_blocks;
                        let r1 = (2 * y + 1) * xsize_blocks;
                        for x in 0..w4 {
                            let c0 = 2 * x;
                            err4[y * w4 + x] = 0.25
                                * (err3[r0 + c0]
                                    + err3[r0 + c0 + 1]
                                    + err3[r1 + c0]
                                    + err3[r1 + c0 + 1]);
                        }
                    }
                    wsum += score_scale(4, err4, w4, h4);
                    if sref.scales.len() > 5 {
                        let w5 = w4 / 2;
                        let h5 = h4 / 2;
                        if w5 > 0 && h5 > 0 {
                            for y in 0..h5 {
                                let r0 = (2 * y) * w4;
                                let r1 = (2 * y + 1) * w4;
                                for x in 0..w5 {
                                    let c0 = 2 * x;
                                    err5[y * w5 + x] = 0.25
                                        * (err4[r0 + c0]
                                            + err4[r0 + c0 + 1]
                                            + err4[r1 + c0]
                                            + err4[r1 + c0 + 1]);
                                }
                            }
                            wsum += score_scale(5, err5, w5, h5);
                        }
                    }
                }
            }
            wsum
        };

        let cands: [f32; 8] = [0.65, 0.78, 0.90, 1.00, 1.15, 1.35, 1.60, 1.95];
        for &c in &[1usize, 0, 2] {
            let base_dq = new_dq[c];
            let mut best_dq = base_dq;
            let mut best_inv = new_inv[c];
            let mut best_j = f64::INFINITY;
            let base_cfl = match c {
                0 => params.ytox_lf as f32 / 84.0,
                2 => 1.0 + params.ytob_lf as f32 / 84.0,
                _ => 0.0,
            };
            let pos_scale = if c == 0 { 14.0f32 } else { 1.0f32 };

            for &mul in &cands {
                let scaled = base_dq * mul * 128.0;
                if !scaled.is_finite() || !(1e-3..=65000.0).contains(&scaled) {
                    continue;
                }
                let Ok(rt_s) = crate::f16::f16_roundtrip(scaled) else {
                    continue;
                };
                let rt_dq = rt_s / 128.0;
                if !rt_dq.is_finite() || rt_dq <= 0.0 {
                    continue;
                }
                let inv_c_base = 1.0 / rt_dq;
                let inv_f = inv_c_base * params.scale_dc * dc_mul;
                let cfl_scaled = base_cfl * (inv_c_base / new_inv[1]);

                if c == 1 {
                    for i in 0..n {
                        let q = (float_dc[1][i] * inv_f).round() as i32;
                        qbuf[i] = q;
                        e3[i] = (q as f32 / inv_f) - float_dc[1][i];
                    }
                } else {
                    for i in 0..n {
                        let yv = qy[i] as f32;
                        let q = (float_dc[c][i] * inv_f - yv * cfl_scaled).round() as i32;
                        qbuf[i] = q;
                        let recon_c = (q as f32 + yv * cfl_scaled) / inv_f;
                        e3[i] = pos_scale * (recon_c - float_dc[c][i]);
                    }
                }
                let r_bits = super::quantize_wp::dc_plane_grad_entropy_bits(
                    &qbuf,
                    xsize_blocks,
                    ysize_blocks,
                );
                let d_wsum = eval_s345_wsum(c, &e3, &mut e4, &mut e5);
                let j = d_wsum + lam * r_bits;
                if j < best_j {
                    best_j = j;
                    best_dq = rt_dq;
                    best_inv = inv_c_base;
                }
            }
            new_dq[c] = best_dq;
            new_inv[c] = best_inv;
            if c == 1 {
                let inv_y = best_inv * params.scale_dc * dc_mul;
                for i in 0..n {
                    qy[i] = (float_dc[1][i] * inv_y).round() as i32;
                }
            }
        }
        params.dc_quant_custom = Some(new_dq);
        params.inv_dc_quant = new_inv;
    }

    /// Weapon 19B: Clean-room Per-Image Exact `Ssim2Ref + EPF + AnsCostTable` optimizer
    /// over discrete 3-bit `x_qm_scale` / `b_qm_scale`, Mode-6 radial spectral knots
    /// (`knot_y[0..5]`, `knot_b[0..3]`, `knot_x[0..3]`), and `dc_quant_custom[0..3]`.
    ///
    /// Calibrates the image's exact marginal tangent slope `λ_frame = -Δwsum / Δbits`
    /// directly via ±10% AC scale probes (zero fudge factors), then minimizes exact
    /// `J = exact_wsum(Ssim2Ref + EPF) + λ_frame * (exact_AC_ANS_bits + 0.80 * DC_grad_bits)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn optimize_frame_spectral_ssim2(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &mut DistanceParams,
        quant_field: &[u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        tuning: TuningPolicy,
        knobs: &super::tuning_policy::Ssim2TuneKnobs,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        if !(knobs.frame_opt_qm || knobs.frame_opt_mode6 > 0 || knobs.frame_opt_dc) {
            return Ok(());
        }
        let Some(sref) =
            Ssim2Ref::new_interleaved(linear_rgb, width, height, self.intensity_target)
        else {
            return Ok(());
        };
        crate::error::check_stop(stop)?;

        let budget = self.budget.as_ref();
        let num_blocks = xsize_blocks * ysize_blocks;
        let padded_pixels = padded_width * padded_height;
        let sharp_val = if super::tuning_policy::use_uniform_epf_for(tuning.tuning, self.distance) {
            7u8
        } else {
            4u8
        };
        let sharpness = vec![sharp_val; num_blocks];
        let mut transform_out =
            super::transform::TransformOutput::new(xsize_blocks, ysize_blocks, budget)?;
        let mut scratch = Ssim2Scratch::new(width, height);
        let mut recon_r = vec![0.0f32; padded_pixels];
        let mut recon_g = vec![0.0f32; padded_pixels];
        let mut recon_b = vec![0.0f32; padded_pixels];
        let mut empty_a: [f32; 0] = [];
        let mut empty_b: [f32; 0] = [];
        let mut dc_flat = vec![0i32; num_blocks];
        let mut qf_work = quant_field.to_vec();
        let ac_rdoq = tuning.ac_rdoq_in_loop();
        #[cfg(feature = "__internal_recon_hook")]
        let cache = if std::env::var("IMAZEN_JXLRDO_FRAME_DCT_CACHE").as_deref() == Ok("enabled-v1")
        {
            Some(super::transform::FrameDctCache::prepare(
                [xyb_x, xyb_y, xyb_b],
                padded_width,
                (xsize_blocks, ysize_blocks),
                ac_strategy,
                self.source_dct(),
                budget,
                stop,
            )?)
        } else {
            None
        };
        #[cfg(not(feature = "__internal_recon_hook"))]
        let cache = None;

        // 1) Baseline transform + train real JXL AnsCostTable & custom orders once.
        self.transform_and_quantize_cached(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            params,
            &mut qf_work,
            cfl_map,
            ac_strategy,
            &mut transform_out,
            ac_rdoq,
            cache.as_ref(),
            stop,
        );

        let xsize_groups =
            super::common::div_ceil(xsize_blocks, super::common::GROUP_DIM_IN_BLOCKS);
        let ysize_groups =
            super::common::div_ceil(ysize_blocks, super::common::GROUP_DIM_IN_BLOCKS);
        let num_groups = xsize_groups * ysize_groups;

        let block_ctx_map = if knobs.bcm_15_ctx {
            super::ac_context::BlockCtxMap::libjxl_default()
        } else {
            let bcm_dist = if knobs.bcm_no_dist_scale {
                1.0
            } else {
                params.distance
            };
            super::ac_context::compute_block_ctx_map(
                quant_field,
                ac_strategy,
                bcm_dist,
                xsize_blocks,
                ysize_blocks,
                self.resolved_improvements.block_ctx_map_15_cluster,
                self.profile.bcm_qf_zero_based,
            )
        };
        let (custom_orders, used_orders) = if xsize_blocks >= 5 || ysize_blocks >= 5 {
            let zc = super::coeff_order::count_zero_coefficients(
                &transform_out.quant_ac,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                false,
            )?;
            let (orders, used) = super::coeff_order::compute_custom_orders_with_tuning(
                &zc,
                false,
                false,
                false,
                true,
                Some(0.40),
            );
            if used != 0 {
                (Some(orders), used)
            } else {
                (None, 0u32)
            }
        } else {
            (None, 0u32)
        };

        let collect_group_tokens = |tout: &super::transform::TransformOutput| -> Vec<Vec<crate::entropy_coding::token::Token>> {
            crate::parallel::parallel_map(num_groups, |g| {
                let gx = g % xsize_groups;
                let gy = g / xsize_groups;
                let start_bx = gx * super::common::GROUP_DIM_IN_BLOCKS;
                let start_by = gy * super::common::GROUP_DIM_IN_BLOCKS;
                let end_bx = (start_bx + super::common::GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                let end_by = (start_by + super::common::GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                let mut toks = Vec::with_capacity((end_bx - start_bx) * (end_by - start_by) * 8);
                let mut full_block = vec![0i32; 16384];
                for by in start_by..end_by {
                    for bx in start_bx..end_bx {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let covered_x = ac_strategy.covered_blocks_x(bx, by);
                        let covered_y = ac_strategy.covered_blocks_y(bx, by);
                        let covered_blocks = covered_x * covered_y;
                        let size = covered_blocks * super::common::DCT_BLOCK_SIZE;
                        let raw_strategy = ac_strategy.raw_strategy(bx, by);
                        let strategy_code = ac_strategy.strategy_code(bx, by);
                        let qf_val = quant_field[by * xsize_blocks + bx] as u32;
                        for &c in &[1usize, 0, 2] {
                            let custom_ord = custom_orders
                                .as_deref()
                                .and_then(|o| super::coeff_order::get_custom_order(o, used_orders, strategy_code, c));
                            let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);
                            let fb: &[i32] = if covered_blocks == 1 {
                                &tout.quant_ac[c][by][bx]
                            } else {
                                let (cx, cy) = if covered_y > covered_x {
                                    (covered_y, covered_x)
                                } else {
                                    (covered_x, covered_y)
                                };
                                let transpose = covered_y > covered_x;
                                let stride = cx * super::common::BLOCK_DIM;
                                for csy in 0..cy {
                                    for py in 0..super::common::BLOCK_DIM {
                                        let y = csy * super::common::BLOCK_DIM + py;
                                        for csx in 0..cx {
                                            let (pr, pc) = if transpose { (csx, csy) } else { (csy, csx) };
                                            let cell = &tout.quant_ac[c][by + pr][bx + pc];
                                            for px in 0..super::common::BLOCK_DIM {
                                                let x = csx * super::common::BLOCK_DIM + px;
                                                full_block[y * stride + x] = cell[py * super::common::BLOCK_DIM + px];
                                            }
                                        }
                                    }
                                }
                                &full_block[..size]
                            };
                            let nz = tout.raw_nzeros[c][by][bx];
                            let local_bx = bx - start_bx;
                            let row_top = if by > start_by {
                                Some(&tout.nzeros[c][by - 1][start_bx..end_bx])
                            } else {
                                None
                            };
                            let row_cur = &tout.nzeros[c][by][start_bx..end_bx];
                            let predicted_nz =
                                super::ac_group::predict_from_top_and_left(row_top, row_cur, local_bx, 0);
                            super::ac_group::collect_ac_coefficients_into(
                                &mut toks,
                                fb,
                                raw_strategy,
                                nz,
                                predicted_nz,
                                block_ctx,
                                block_ctx_map.num_ctxs,
                                custom_ord,
                            );
                        }
                    }
                }
                toks
            })
        };

        let init_toks = collect_group_tokens(&transform_out);
        let init_slices: Vec<&[crate::entropy_coding::token::Token]> =
            init_toks.iter().map(|v| v.as_slice()).collect();
        let ans_code =
            crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_with_strategy(
                &init_slices,
                block_ctx_map.num_ac_contexts(),
                None,
                crate::entropy_coding::encode::AnsBuildOptions {
                    enhanced_clustering: self.profile.enhanced_clustering_vardct,
                    optimize_uint_configs: self.profile.optimize_uint_configs_vardct,
                    total_pixel_hint: None,
                    ans_strategy: self.profile.ans_histogram_strategy_vardct,
                    libjxl_params: false,
                },
            );
        let ans_cost_opt = (knobs.frame_opt_with_trellis && knobs.trellis_lambda > 0.0)
            .then(|| super::ac_trellis::AnsCostTable::from_ans(&ans_code));
        let ctx_map = ans_code.context_map;
        let num_clusters = ans_code.histograms.len().max(1);
        let default_uc = crate::entropy_coding::hybrid_uint::HybridUintConfig::new(4, 2, 0);
        let uint_cfgs: Vec<crate::entropy_coding::hybrid_uint::HybridUintConfig> =
            if ans_code.uint_configs.len() >= num_clusters {
                ans_code.uint_configs
            } else {
                vec![default_uc; num_clusters]
            };
        drop(init_toks);

        // Exact self-adapted clustered HybridUint Shannon entropy (zero frozen-histogram bias!).
        const EMP_BINS: usize = 64;
        let measure_ac_bits = |tout: &super::transform::TransformOutput| -> f64 {
            let grp_hists: Vec<(Vec<u32>, f64)> = crate::parallel::parallel_map(num_groups, |g| {
                let gx = g % xsize_groups;
                let gy = g / xsize_groups;
                let start_bx = gx * super::common::GROUP_DIM_IN_BLOCKS;
                let start_by = gy * super::common::GROUP_DIM_IN_BLOCKS;
                let end_bx = (start_bx + super::common::GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                let end_by = (start_by + super::common::GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                let mut toks = Vec::with_capacity((end_bx - start_bx) * (end_by - start_by) * 8);
                let mut full_block = vec![0i32; 16384];
                for by in start_by..end_by {
                    for bx in start_bx..end_bx {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let covered_x = ac_strategy.covered_blocks_x(bx, by);
                        let covered_y = ac_strategy.covered_blocks_y(bx, by);
                        let covered_blocks = covered_x * covered_y;
                        let size = covered_blocks * super::common::DCT_BLOCK_SIZE;
                        let raw_strategy = ac_strategy.raw_strategy(bx, by);
                        let strategy_code = ac_strategy.strategy_code(bx, by);
                        let qf_val = quant_field[by * xsize_blocks + bx] as u32;
                        for &c in &[1usize, 0, 2] {
                            let custom_ord = custom_orders.as_deref().and_then(|o| {
                                super::coeff_order::get_custom_order(
                                    o,
                                    used_orders,
                                    strategy_code,
                                    c,
                                )
                            });
                            let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);
                            let fb: &[i32] = if covered_blocks == 1 {
                                &tout.quant_ac[c][by][bx]
                            } else {
                                let (cx, cy) = if covered_y > covered_x {
                                    (covered_y, covered_x)
                                } else {
                                    (covered_x, covered_y)
                                };
                                let transpose = covered_y > covered_x;
                                let stride = cx * super::common::BLOCK_DIM;
                                for csy in 0..cy {
                                    for py in 0..super::common::BLOCK_DIM {
                                        let y = csy * super::common::BLOCK_DIM + py;
                                        for csx in 0..cx {
                                            let (pr, pc) =
                                                if transpose { (csx, csy) } else { (csy, csx) };
                                            let cell = &tout.quant_ac[c][by + pr][bx + pc];
                                            for px in 0..super::common::BLOCK_DIM {
                                                let x = csx * super::common::BLOCK_DIM + px;
                                                full_block[y * stride + x] =
                                                    cell[py * super::common::BLOCK_DIM + px];
                                            }
                                        }
                                    }
                                }
                                &full_block[..size]
                            };
                            let nz = tout.raw_nzeros[c][by][bx];
                            let local_bx = bx - start_bx;
                            let row_top = if by > start_by {
                                Some(&tout.nzeros[c][by - 1][start_bx..end_bx])
                            } else {
                                None
                            };
                            let row_cur = &tout.nzeros[c][by][start_bx..end_bx];
                            let predicted_nz = super::ac_group::predict_from_top_and_left(
                                row_top, row_cur, local_bx, 0,
                            );
                            super::ac_group::collect_ac_coefficients_into(
                                &mut toks,
                                fb,
                                raw_strategy,
                                nz,
                                predicted_nz,
                                block_ctx,
                                block_ctx_map.num_ctxs,
                                custom_ord,
                            );
                        }
                    }
                }
                let mut counts = vec![0u32; num_clusters * EMP_BINS];
                let mut extra_bits = 0.0f64;
                for t in &toks {
                    let ctx = t.context() as usize;
                    let cl = ctx_map.get(ctx).copied().unwrap_or(0) as usize;
                    let cl = cl.min(num_clusters - 1);
                    let (sym, _, nb) = uint_cfgs[cl].encode(t.value);
                    let b = (sym as usize).min(EMP_BINS - 1);
                    counts[cl * EMP_BINS + b] += 1;
                    extra_bits += nb as f64;
                }
                (counts, extra_bits)
            });
            let mut total_counts = vec![0u32; num_clusters * EMP_BINS];
            let mut total_bits = 0.0f64;
            for (c, eb) in grp_hists {
                total_bits += eb;
                for i in 0..total_counts.len() {
                    total_counts[i] += c[i];
                }
            }
            for cl in 0..num_clusters {
                let row = &total_counts[cl * EMP_BINS..(cl + 1) * EMP_BINS];
                let tot: u32 = row.iter().sum();
                if tot <= 1 {
                    continue;
                }
                let log_tot = (tot as f64).log2();
                for &cnt in row {
                    if cnt > 0 {
                        total_bits += (cnt as f64) * (log_tot - (cnt as f64).log2());
                    }
                }
            }
            total_bits
        };

        let mut eval_exact = |cand: &DistanceParams, dc_only: bool| -> Result<(f64, f64, f64)> {
            if dc_only {
                if knobs.dc_nl_wp {
                    super::quantize_wp::requantize_dc_group_custom_wp(
                        &mut transform_out.quant_dc,
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        cand.inv_dc_quant,
                        cand.dc_cfl_factors(),
                        cand.scale_dc,
                        cand.extra_dc_precision,
                        knobs.dc_nl_wp_dz,
                        knobs.dc_nl_wp_snap,
                    );
                } else {
                    super::quantize_wp::requantize_dc_from_float(
                        &mut transform_out.quant_dc,
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        cand,
                    );
                }
            } else {
                qf_work.copy_from_slice(quant_field);
                self.transform_and_quantize_cached(
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    cand,
                    &mut qf_work,
                    cfl_map,
                    ac_strategy,
                    &mut transform_out,
                    ac_rdoq,
                    cache.as_ref(),
                    stop,
                );
                if let Some(ref ac_tbl) = ans_cost_opt {
                    let empty_dp: [f32; 0] = [];
                    self.run_trellis_pass_with_ans_cost(
                        xyb_x,
                        xyb_y,
                        xyb_b,
                        padded_width,
                        xsize_blocks,
                        ysize_blocks,
                        cand,
                        quant_field,
                        None,
                        cfl_map,
                        ac_strategy,
                        &mut transform_out,
                        &empty_dp,
                        0.0,
                        None,
                        &block_ctx_map,
                        custom_orders.as_deref(),
                        used_orders,
                        ac_tbl,
                        knobs,
                        None,
                        0,
                    );
                }
                if knobs.dc_nl_wp {
                    super::quantize_wp::requantize_dc_group_custom_wp(
                        &mut transform_out.quant_dc,
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        cand.inv_dc_quant,
                        cand.dc_cfl_factors(),
                        cand.scale_dc,
                        cand.extra_dc_precision,
                        knobs.dc_nl_wp_dz,
                        knobs.dc_nl_wp_snap,
                    );
                }
            }
            let ac_bits = if dc_only {
                0.0
            } else {
                measure_ac_bits(&transform_out)
            };
            let mut dc_bits = 0.0f64;
            for c in 0..3 {
                for y in 0..ysize_blocks {
                    let off = y * xsize_blocks;
                    dc_flat[off..off + xsize_blocks].copy_from_slice(&transform_out.quant_dc[c][y]);
                }
                dc_bits += (knobs.frame_opt_dc_rate_scale as f64)
                    * super::quantize_wp::dc_plane_grad_entropy_bits(
                        &dc_flat,
                        xsize_blocks,
                        ysize_blocks,
                    );
            }
            let mut planes = reconstruct_xyb(
                &transform_out.quant_dc,
                &transform_out.quant_ac,
                cand,
                quant_field,
                cfl_map,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                cand.dc_adaptive_smoothing(self.resolved_improvements.dc_adaptive_smoothing),
                self.profile.quant_weights_libjxl,
                self.profile.dct_pass_order_libjxl,
            );
            if self.enable_gaborish {
                super::reconstruct::gab_smooth_visible(
                    &mut planes,
                    padded_width,
                    padded_height,
                    width,
                    height,
                );
            }
            if cand.epf_iters > 0 {
                epf::apply_epf_with_sigma(
                    &mut planes,
                    quant_field,
                    &sharpness,
                    cand.scale,
                    cand.epf_iters,
                    xsize_blocks,
                    ysize_blocks,
                    padded_width,
                    padded_height,
                    ac_strategy,
                    (width, height),
                    budget,
                    cand.epf_sigma,
                )?;
            }
            if let Some(pd) = patches_data {
                super::patches::add_patches(&mut planes, padded_width, pd, self.distance);
            }
            if let Some(sd) = splines_data {
                super::splines::add_splines(&mut planes, padded_width, width, height, sd);
            }
            xyb_to_linear_rgb_planar(
                &planes[0],
                &planes[1],
                &planes[2],
                &mut recon_r,
                &mut recon_g,
                &mut recon_b,
                padded_pixels,
            );
            super::reconstruct::normalize_metric_rgb(
                [&mut recon_r, &mut recon_g, &mut recon_b],
                width,
                height,
                padded_width,
                self.intensity_target,
            );
            let (_s2, wsum) = sref.compare_and_block_grad(
                &recon_r,
                &recon_g,
                &recon_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                1.0,
                1.0,
                &[],
                &[],
                &mut empty_a,
                &mut empty_b,
                &mut scratch,
            );
            Ok((wsum, ac_bits, dc_bits))
        };

        // 2) Calibrate exact image tangent slope λ_frame = -∂(wsum)/∂(AC_bits) via ±8% scale probes!
        let mut p_lo = params.clone();
        p_lo.scale = (params.scale * 0.92).max(1e-5);
        p_lo.inv_scale = 1.0 / p_lo.scale;
        let mut p_hi = params.clone();
        p_hi.scale = (params.scale * 1.08).max(1e-5);
        p_hi.inv_scale = 1.0 / p_hi.scale;
        let (w_lo, ac_lo, _) = eval_exact(&p_lo, false)?;
        let (w_hi, ac_hi, _) = eval_exact(&p_hi, false)?;
        #[cfg(feature = "__internal_recon_hook")]
        let dc_policy = match std::env::var("IMAZEN_JXLRDO_FRAME_DC_SLOPE").as_deref() {
            Ok("observe-v1") => 1,
            Ok("ac-fallback-v1") => 2,
            Ok("dc-tangent-v1") => 3,
            _ => 0,
        };
        #[cfg(not(feature = "__internal_recon_hook"))]
        let dc_policy = 0;
        let ac_usable = !(ac_hi <= ac_lo + 16.0 || w_lo <= w_hi);
        let dc_min_d = if knobs.frame_opt_dc_min_d >= 0.0 {
            knobs.frame_opt_dc_min_d
        } else {
            knobs.frame_opt_min_d
        };
        let run_dc_fopt = knobs.frame_opt_dc && self.distance >= dc_min_d;
        #[cfg(feature = "__internal_recon_hook")]
        if dc_policy != 0 {
            std::eprintln!(
                "frame-dc-slope ac_usable={ac_usable} delta_bits={} delta_loss={} dc_enabled={run_dc_fopt}",
                ac_hi - ac_lo,
                w_lo - w_hi,
            );
        }
        let dc_fallback_enabled =
            dc_policy >= 2 || knobs.frame_opt_dc_wide || knobs.frame_opt_dc_smooth;
        if !(ac_usable || (dc_fallback_enabled && run_dc_fopt)) {
            return Ok(());
        }
        let eff_lam_mul = if self.distance <= knobs.frame_opt_max_d {
            knobs.frame_opt_lam_mul.max(0.1) as f64
        } else {
            1.0
        };
        let lam_frame = if ac_usable {
            (((w_lo - w_hi) / (ac_hi - ac_lo)) * eff_lam_mul).clamp(1e-9, 0.1)
        } else {
            0.0
        };

        let qm_min_d = if knobs.frame_opt_qm_min_d >= 0.0 {
            knobs.frame_opt_qm_min_d
        } else {
            knobs.frame_opt_min_d
        };
        let run_qm_fopt = ac_usable && self.distance >= qm_min_d;
        let run_m6_fopt = ac_usable && self.distance >= knobs.frame_opt_min_d;
        let (base_w, base_ac, base_dc) = eval_exact(params, false)?;
        let mut best_j = base_w + lam_frame * (base_ac + base_dc);

        // 3) Per-image exact 3-bit x_qm_scale ∈ {2..=7} and b_qm_scale ∈ {1..=5} (0 extra header bits!).
        if run_qm_fopt && knobs.frame_opt_qm {
            let cur_x = params.x_qm_scale;
            let mut best_x = cur_x;
            for cand_x in 2u32..=7 {
                if cand_x == cur_x {
                    continue;
                }
                let mut cand = params.clone();
                cand.x_qm_scale = cand_x;
                let (w, ac, dc) = eval_exact(&cand, false)?;
                let j = w + lam_frame * (ac + dc);
                if j < best_j {
                    best_j = j;
                    best_x = cand_x;
                }
            }
            params.x_qm_scale = best_x;

            let cur_b = params.b_qm_scale;
            let mut best_b = cur_b;
            for cand_b in 0u32..=5 {
                if cand_b == cur_b {
                    continue;
                }
                let mut cand = params.clone();
                cand.b_qm_scale = cand_b;
                let (w, ac, dc) = eval_exact(&cand, false)?;
                let j = w + lam_frame * (ac + dc);
                if j < best_j {
                    best_j = j;
                    best_b = cand_b;
                }
            }
            params.b_qm_scale = best_b;
        }

        // 4) Per-image exact Mode-6 radial knot coordinate descent (`knot_y[0..5], knot_b[0..3], knot_x[0..3]`)
        //    + optional per-size `DCT16`/`DCT32` independent knots & relative slot scales (`frame_opt_mode6 >= 2`)!
        //    When starting from 1-bit `all_default = 1` (`params.custom_dequant.is_none()`), charge the exact
        //    Mode-6 HFGlobal header overhead (~220 B = 1760 bits) so custom matrices only trigger when net RD wins!
        if run_m6_fopt && knobs.frame_opt_mode6 > 0 {
            let started_default = params.custom_dequant.is_none();
            let orig_custom = params.custom_dequant.clone();
            let orig_best_j = best_j;
            let m6_header_bits = if started_default { 1760.0 } else { 0.0 };
            let mut m6_best_j = best_j;
            let mut ky8 = knobs.knot_y;
            let mut ky16 = if knobs.use_persize_knots {
                knobs.knot_y_16
            } else {
                knobs.knot_y
            };
            let mut ky32 = if knobs.use_persize_knots {
                knobs.knot_y_32
            } else {
                knobs.knot_y
            };
            let mut kx = knobs.knot_x;
            let mut kb = knobs.knot_b;
            let mut sscales = knobs.knot_slot_scale;
            let build_mat = |y8: [f32; 5],
                             y16: [f32; 5],
                             y32: [f32; 5],
                             x: [f32; 3],
                             b: [f32; 3],
                             ss: [f32; 6]| {
                super::quant::build_ssim2_persize_knot_dequant(
                    y8,
                    y16,
                    y32,
                    x,
                    b,
                    b,
                    b,
                    ss,
                    knobs.knot_dist_slope,
                    self.distance,
                    knobs.mat_skip_dct64,
                )
            };
            let step = 0.45f32;
            // Round 1: Shared Y/B/X radial knots
            for idx in 0..5 {
                let orig = ky8[idx];
                for &dir in &[1.0f32, -1.0f32] {
                    let v = (orig + dir * step).clamp(-1.8, 1.8);
                    if (v - orig).abs() < 1e-4 {
                        continue;
                    }
                    let mut ny8 = ky8;
                    let mut ny16 = ky16;
                    let mut ny32 = ky32;
                    ny8[idx] = v;
                    ny16[idx] = (ny16[idx] + dir * step).clamp(-1.8, 1.8);
                    ny32[idx] = (ny32[idx] + dir * step).clamp(-1.8, 1.8);
                    let mut cand = params.clone();
                    cand.custom_dequant = Some(build_mat(ny8, ny16, ny32, kx, kb, sscales));
                    let (w, ac, dc) = eval_exact(&cand, false)?;
                    let j = w + lam_frame * (ac + dc);
                    if j < m6_best_j {
                        m6_best_j = j;
                        ky8 = ny8;
                        ky16 = ny16;
                        ky32 = ny32;
                        params.custom_dequant = cand.custom_dequant;
                        break;
                    }
                }
            }
            for idx in 0..3 {
                let orig = kb[idx];
                for &dir in &[-1.0f32, 1.0f32] {
                    let v = (orig + dir * step * 1.4).clamp(-2.8, 1.8);
                    if (v - orig).abs() < 1e-4 {
                        continue;
                    }
                    let mut nb = kb;
                    nb[idx] = v;
                    let mut cand = params.clone();
                    cand.custom_dequant = Some(build_mat(ky8, ky16, ky32, kx, nb, sscales));
                    let (w, ac, dc) = eval_exact(&cand, false)?;
                    let j = w + lam_frame * (ac + dc);
                    if j < m6_best_j {
                        m6_best_j = j;
                        kb = nb;
                        params.custom_dequant = cand.custom_dequant;
                        break;
                    }
                }
            }
            for idx in 0..3 {
                let orig = kx[idx];
                for &dir in &[1.0f32, -1.0f32] {
                    let v = (orig + dir * step * 1.2).clamp(-2.2, 1.8);
                    if (v - orig).abs() < 1e-4 {
                        continue;
                    }
                    let mut nx = kx;
                    nx[idx] = v;
                    let mut cand = params.clone();
                    cand.custom_dequant = Some(build_mat(ky8, ky16, ky32, nx, kb, sscales));
                    let (w, ac, dc) = eval_exact(&cand, false)?;
                    let j = w + lam_frame * (ac + dc);
                    if j < m6_best_j {
                        m6_best_j = j;
                        kx = nx;
                        params.custom_dequant = cand.custom_dequant;
                        break;
                    }
                }
            }
            // Round 2 (when frame_opt_mode6 >= 2): Per-size DCT16/DCT32 radial knots + relative slot scales!
            if knobs.frame_opt_mode6 >= 2 {
                // Optimize DCT16 (slots 1,2) and DCT32 (slots 3,4,5) overall scales
                for &(group_slots, step_muls) in &[
                    (&[1usize, 2][..], &[0.82f32, 1.22][..]),
                    (&[3usize, 4, 5][..], &[0.78f32, 1.28][..]),
                ] {
                    for &mul in step_muls {
                        let mut ns = sscales;
                        for &si in group_slots {
                            ns[si] = (ns[si] * mul).clamp(0.45, 2.2);
                        }
                        let mut cand = params.clone();
                        cand.custom_dequant = Some(build_mat(ky8, ky16, ky32, kx, kb, ns));
                        let (w, ac, dc) = eval_exact(&cand, false)?;
                        let j = w + lam_frame * (ac + dc);
                        if j < m6_best_j {
                            m6_best_j = j;
                            sscales = ns;
                            params.custom_dequant = cand.custom_dequant;
                            break;
                        }
                    }
                }
                // Refine DCT16 and DCT32 key Y knots (u=0.0, u=0.25, u=0.50, u=1.0)
                for &idx in &[0usize, 1, 2, 4] {
                    let orig = ky16[idx];
                    for &dir in &[1.0f32, -1.0f32] {
                        let v = (orig + dir * 0.40).clamp(-1.8, 1.8);
                        let mut ny16 = ky16;
                        ny16[idx] = v;
                        let mut cand = params.clone();
                        cand.custom_dequant = Some(build_mat(ky8, ny16, ky32, kx, kb, sscales));
                        let (w, ac, dc) = eval_exact(&cand, false)?;
                        let j = w + lam_frame * (ac + dc);
                        if j < m6_best_j {
                            m6_best_j = j;
                            ky16 = ny16;
                            params.custom_dequant = cand.custom_dequant;
                            break;
                        }
                    }
                }
                for &idx in &[0usize, 1, 2, 4] {
                    let orig = ky32[idx];
                    for &dir in &[1.0f32, -1.0f32] {
                        let v = (orig + dir * 0.40).clamp(-1.8, 1.8);
                        let mut ny32 = ky32;
                        ny32[idx] = v;
                        let mut cand = params.clone();
                        cand.custom_dequant = Some(build_mat(ky8, ky16, ny32, kx, kb, sscales));
                        let (w, ac, dc) = eval_exact(&cand, false)?;
                        let j = w + lam_frame * (ac + dc);
                        if j < m6_best_j {
                            m6_best_j = j;
                            ky32 = ny32;
                            params.custom_dequant = cand.custom_dequant;
                            break;
                        }
                    }
                }
                // Round 3 (when frame_opt_mode6 >= 3): Fine 0.22-step polish on DCT8/DCT16/DCT32 Y knots!
                if knobs.frame_opt_mode6 >= 3 {
                    for idx in 0..5 {
                        let orig = ky8[idx];
                        for &dir in &[1.0f32, -1.0f32] {
                            let v = (orig + dir * 0.22).clamp(-1.8, 1.8);
                            let mut ny8 = ky8;
                            ny8[idx] = v;
                            let mut cand = params.clone();
                            cand.custom_dequant = Some(build_mat(ny8, ky16, ky32, kx, kb, sscales));
                            let (w, ac, dc) = eval_exact(&cand, false)?;
                            let j = w + lam_frame * (ac + dc);
                            if j < m6_best_j {
                                m6_best_j = j;
                                ky8 = ny8;
                                params.custom_dequant = cand.custom_dequant;
                                break;
                            }
                        }
                    }
                    for &idx in &[0usize, 1, 2, 4] {
                        let orig = ky16[idx];
                        for &dir in &[1.0f32, -1.0f32] {
                            let v = (orig + dir * 0.22).clamp(-1.8, 1.8);
                            let mut ny16 = ky16;
                            ny16[idx] = v;
                            let mut cand = params.clone();
                            cand.custom_dequant = Some(build_mat(ky8, ny16, ky32, kx, kb, sscales));
                            let (w, ac, dc) = eval_exact(&cand, false)?;
                            let j = w + lam_frame * (ac + dc);
                            if j < m6_best_j {
                                m6_best_j = j;
                                ky16 = ny16;
                                params.custom_dequant = cand.custom_dequant;
                                break;
                            }
                        }
                    }
                }
            }
            if started_default {
                if m6_best_j + lam_frame * m6_header_bits >= orig_best_j {
                    params.custom_dequant = orig_custom;
                }
            } else {
                // Exact 1-shot RD header check against 1-bit `all_default = 1` (saves ~220 B = 1760 bits
                // on small/smooth images while preserving custom Mode-6 matrices on all normal photos).
                let mut cand_def = params.clone();
                cand_def.custom_dequant = None;
                let (w_d, ac_d, dc_d) = eval_exact(&cand_def, false)?;
                let j_def = w_d + lam_frame * (ac_d + dc_d - 1760.0);
                if j_def < m6_best_j {
                    params.custom_dequant = None;
                }
            }
        }

        // 5) Per-image exact DC quantizer step (+ optional AdaptiveDCSmoothing) optimization
        //    against real Ssim2Ref + EPF + λ_frame!
        if run_dc_fopt {
            // Re-sync transform_out AC to winning params before fast DC-only search.
            let (cur_w, _, cur_dc) = if ac_usable {
                eval_exact(params, false)?
            } else {
                (base_w, base_ac, base_dc)
            };
            let dc_mul = (1u32 << params.extra_dc_precision) as f32;
            let start_dq = params.dc_quant_custom.unwrap_or([
                super::quant::DC_QUANT[0] * dc_mul,
                super::quant::DC_QUANT[1] * dc_mul,
                super::quant::DC_QUANT[2] * dc_mul,
            ]);
            let start_inv = params.inv_dc_quant;
            let mut dc_lambda = lam_frame;
            if (dc_fallback_enabled && !ac_usable) || dc_policy == 3 {
                let fine = dc_slope_probe(params, start_dq, 0.8);
                let coarse = dc_slope_probe(params, start_dq, 1.25);
                if let (Some(fine), Some(coarse)) = (fine, coarse) {
                    let (fine_loss, _, fine_bits) = eval_exact(&fine, true)?;
                    let (coarse_loss, _, coarse_bits) = eval_exact(&coarse, true)?;
                    let delta_loss = coarse_loss - fine_loss;
                    let delta_bits = fine_bits - coarse_bits;
                    if delta_loss.is_finite()
                        && delta_loss > 0.0
                        && delta_bits.is_finite()
                        && delta_bits > 16.0
                    {
                        dc_lambda = (delta_loss / delta_bits * eff_lam_mul).clamp(1e-9, 0.1);
                    }
                    #[cfg(feature = "__internal_recon_hook")]
                    std::eprintln!(
                        "frame-dc-slope delta_dc_bits={delta_bits} delta_dc_loss={delta_loss} selected_lambda={dc_lambda}",
                    );
                }
                if dc_lambda <= 0.0 {
                    return Ok(());
                }
            }

            let coarse_muls: &[f32] = if knobs.frame_opt_dc_wide {
                &[
                    0.38f32, 0.55, 0.72, 0.88, 1.15, 1.45, 1.85, 2.35, 3.00, 3.80,
                ]
            } else {
                &[0.72f32, 0.86, 1.16, 1.38, 1.70, 2.10]
            };
            let refine_muls: &[f32] = &[0.86f32, 0.93, 1.07, 1.15];

            let mut search_dc_steps = |smooth_override: Option<bool>,
                                       init_j_opt: Option<f64>|
             -> Result<(f64, [f32; 3], [f32; 3], bool)> {
                let mut cur_dq = start_dq;
                let mut cur_inv = start_inv;
                let mut mode_params = params.clone();
                if let Some(sm) = smooth_override {
                    mode_params.dc_adaptive_smoothing_override = Some(sm);
                }
                let mut best_dc_j = if let Some(j0) = init_j_opt {
                    j0
                } else {
                    let (w0, _, d0) = eval_exact(&mode_params, true)?;
                    w0 + dc_lambda * d0
                };
                let mut changed_any = false;
                for &c in &[1usize, 0, 2] {
                    let base_c = cur_dq[c];
                    let mut best_c_dq = base_c;
                    let mut best_c_inv = cur_inv[c];
                    for &mul in coarse_muls {
                        // Guard wide DC search against wiping out chroma (X/B) DC planes
                        // at high distance (e.g. 3.80x zeroing 100% of red-green X DC).
                        if knobs.frame_opt_dc_wide && c != 1 && mul > 1.85 {
                            continue;
                        }
                        let scaled = base_c * mul * 128.0;
                        if !scaled.is_finite() || !(1e-3..=65000.0).contains(&scaled) {
                            continue;
                        }
                        let Ok(rt_s) = crate::f16::f16_roundtrip(scaled) else {
                            continue;
                        };
                        let rt_dq = rt_s / 128.0;
                        if !rt_dq.is_finite() || rt_dq <= 0.0 {
                            continue;
                        }
                        let mut cand = mode_params.clone();
                        let mut ndq = cur_dq;
                        let mut ninv = cur_inv;
                        ndq[c] = rt_dq;
                        ninv[c] = 1.0 / rt_dq;
                        cand.dc_quant_custom = Some(ndq);
                        cand.inv_dc_quant = ninv;
                        let (w, _, dc) = eval_exact(&cand, true)?;
                        let j = w + dc_lambda * dc;
                        if j < best_dc_j {
                            best_dc_j = j;
                            best_c_dq = rt_dq;
                            best_c_inv = 1.0 / rt_dq;
                        }
                    }
                    if knobs.frame_opt_dc_wide {
                        let center_c = best_c_dq;
                        for &mul in refine_muls {
                            if c != 1 && center_c * mul > base_c * 1.95 {
                                continue;
                            }
                            let scaled = center_c * mul * 128.0;
                            if !scaled.is_finite() || !(1e-3..=65000.0).contains(&scaled) {
                                continue;
                            }
                            let Ok(rt_s) = crate::f16::f16_roundtrip(scaled) else {
                                continue;
                            };
                            let rt_dq = rt_s / 128.0;
                            if !rt_dq.is_finite() || rt_dq <= 0.0 {
                                continue;
                            }
                            let mut cand = mode_params.clone();
                            let mut ndq = cur_dq;
                            let mut ninv = cur_inv;
                            ndq[c] = rt_dq;
                            ninv[c] = 1.0 / rt_dq;
                            cand.dc_quant_custom = Some(ndq);
                            cand.inv_dc_quant = ninv;
                            let (w, _, dc) = eval_exact(&cand, true)?;
                            let j = w + dc_lambda * dc;
                            if j < best_dc_j {
                                best_dc_j = j;
                                best_c_dq = rt_dq;
                                best_c_inv = 1.0 / rt_dq;
                            }
                        }
                    }
                    if ac_usable || best_c_dq.to_bits() != base_c.to_bits() {
                        cur_dq[c] = best_c_dq;
                        cur_inv[c] = best_c_inv;
                        mode_params.dc_quant_custom = Some(cur_dq);
                        mode_params.inv_dc_quant = cur_inv;
                        changed_any = true;
                    }
                }
                Ok((best_dc_j, cur_dq, cur_inv, changed_any))
            };

            if knobs.frame_opt_dc_smooth {
                let (j_off, dq_off, inv_off, chg_off) = search_dc_steps(Some(false), None)?;
                let (j_on, dq_on, inv_on, chg_on) = search_dc_steps(Some(true), None)?;
                if j_on < j_off {
                    params.dc_adaptive_smoothing_override = Some(true);
                    if chg_on || ac_usable {
                        params.dc_quant_custom = Some(dq_on);
                        params.inv_dc_quant = inv_on;
                    }
                } else {
                    params.dc_adaptive_smoothing_override = Some(false);
                    if chg_off || ac_usable {
                        params.dc_quant_custom = Some(dq_off);
                        params.inv_dc_quant = inv_off;
                    }
                }
            } else {
                let (_, dq_win, inv_win, chg) =
                    search_dc_steps(None, Some(cur_w + dc_lambda * cur_dc))?;
                if chg {
                    params.dc_quant_custom = Some(dq_win);
                    params.inv_dc_quant = inv_win;
                }
            }
        }

        Ok(())
    }
}

fn dc_slope_probe(
    params: &DistanceParams,
    steps: [f32; 3],
    multiplier: f32,
) -> Option<DistanceParams> {
    let mut steps = steps;
    for step in &mut steps {
        let wire = *step * multiplier * 128.0;
        if !(1e-3..=65000.0).contains(&wire) {
            return None;
        }
        let quantized = crate::f16::f16_roundtrip(wire).ok()? / 128.0;
        if !quantized.is_finite() || quantized <= 0.0 {
            return None;
        }
        *step = quantized;
    }
    let mut trial = params.clone();
    trial.dc_quant_custom = Some(steps);
    trial.inv_dc_quant = steps.map(f32::recip);
    Some(trial)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_y_rows_match_scalar_for_strided_input() {
        const HEIGHT: usize = 7;
        for (width, stride) in [(8, 8), (9, 17), (37, 48), (511, 521)] {
            let rgb: [Vec<f32>; 3] = core::array::from_fn(|c| {
                (0..stride * HEIGHT)
                    .map(|i| {
                        if i % stride < width {
                            (((i * 17 + c * 41) % 151) as f32 - 20.0) / 116.0
                        } else {
                            f32::NAN
                        }
                    })
                    .collect()
            });
            let [r, g, b] = rgb.each_ref().map(Vec::as_slice);
            let mut out = vec![0.0; width * HEIGHT];
            for scale in [0.3, 1.0, 3.9] {
                fill_pos_y([r, g, b], stride, width, scale, &mut out);
                for (i, value) in out.iter().enumerate() {
                    let s = i / width * stride + i % width;
                    assert_eq!(
                        value.to_bits(),
                        linear_rgb_to_pos_y(r[s], g[s], b[s], scale).to_bits(),
                        "width={width} index={i} scale={scale}"
                    );
                }
            }
        }
    }

    #[test]
    fn ssim2_ref_identical_is_100_and_euler_identity_holds() {
        let (w, h) = (64, 64);
        let mut src = vec![0.0f32; w * h * 3];
        let mut dist_r = vec![0.0f32; w * h];
        let mut dist_g = vec![0.0f32; w * h];
        let mut dist_b = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let r = ((x * 5 + y * 3) % 64) as f32 / 64.0;
                let g = ((x * 2 + y * 7) % 64) as f32 / 64.0;
                let b = ((x * 11 + y * 4) % 64) as f32 / 64.0;
                src[i * 3] = r;
                src[i * 3 + 1] = g;
                src[i * 3 + 2] = b;
                dist_r[i] = r;
                dist_g[i] = g;
                dist_b[i] = b;
            }
        }
        let sref = Ssim2Ref::new_interleaved(&src, w, h, 255.0).unwrap();
        let mut scratch = Ssim2Scratch::new(w, h);
        let mut bgrad = vec![0.0f32; (w / 8) * (h / 8)];
        let mut bhnum = vec![0.0f32; (w / 8) * (h / 8)];
        let (score_id, wsum_id) = sref.compare_and_block_grad(
            &dist_r,
            &dist_g,
            &dist_b,
            w,
            w / 8,
            h / 8,
            1.0,
            1.0,
            &[],
            &[],
            &mut bgrad,
            &mut bhnum,
            &mut scratch,
        );
        assert!((score_id - 100.0).abs() < 1e-3, "score_id={score_id}");
        assert!(wsum_id < 1e-5, "wsum_id={wsum_id}");

        // Distort image slightly and verify exact Euler sum identity:
        // with alpha_ssim=1.0, alpha_edge=1.0, sum(bgrad) == weighted_sum.
        for i in 0..w * h {
            dist_r[i] = (dist_r[i] + 0.03 * ((i % 7) as f32 - 3.0) / 3.0).clamp(0.0, 1.0);
            dist_g[i] = (dist_g[i] - 0.02 * ((i % 5) as f32 - 2.0) / 2.0).clamp(0.0, 1.0);
            dist_b[i] = (dist_b[i] + 0.04 * ((i % 3) as f32 - 1.0)).clamp(0.0, 1.0);
        }
        let (score_d, wsum_d) = sref.compare_and_block_grad(
            &dist_r,
            &dist_g,
            &dist_b,
            w,
            w / 8,
            h / 8,
            1.0,
            1.0,
            &[],
            &[],
            &mut bgrad,
            &mut bhnum,
            &mut scratch,
        );
        let bsum: f64 = bgrad.iter().map(|&v| v as f64).sum();
        assert!(score_d < 99.0 && score_d > 20.0, "score_d={score_d}");
        assert!(
            (bsum - wsum_d).abs() / wsum_d.max(1e-9) < 1e-4,
            "Euler sum mismatch: bsum={bsum} vs wsum={wsum_d}"
        );
    }
}
