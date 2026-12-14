// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! AC coefficient quantization: thresholding, bias correction, error diffusion.
//!
//! Contains the dead-zone quantization logic, AdjustQuantBlockAC heuristics,
//! and AdjustQuantBias dequantization correction. These are SIMD-friendly
//! per-coefficient operations.

use super::ac_strategy::{
    RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8X4,
    RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16,
    RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT32X32,
    RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT64X64, RAW_STRATEGY_DCT64X128,
    RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128, RAW_STRATEGY_IDENTITY,
};
use super::afv::{RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV1, RAW_STRATEGY_AFV2, RAW_STRATEGY_AFV3};
use super::common::{BLOCK_DIM, DCT_BLOCK_SIZE, as_array_ref};
use super::encoder::VarDctEncoder;

/// ARM `vrecpeq_f32` estimate table — the 256-entry significand lookup
/// from the ARM ARM `RecipEstimate` pseudocode, captured on hardware.
/// Indexed by `fraction[22:15]` of the (normal) input; the entry is the
/// 9-bit output significand numerator over 256.
#[rustfmt::skip]
const VRECPE_EST: [u16; 256] = [
    510, 506, 502, 498, 494, 490, 486, 482, 480, 476, 472, 468, 464, 460, 458, 454,
    450, 446, 442, 440, 436, 432, 430, 426, 422, 420, 416, 412, 410, 406, 402, 400,
    396, 394, 390, 388, 384, 382, 378, 376, 372, 370, 366, 364, 360, 358, 354, 352,
    348, 346, 344, 340, 338, 334, 332, 330, 326, 324, 322, 318, 316, 314, 312, 308,
    306, 304, 300, 298, 296, 294, 290, 288, 286, 284, 282, 278, 276, 274, 272, 270,
    268, 264, 262, 260, 258, 256, 254, 252, 248, 246, 244, 242, 240, 238, 236, 234,
    232, 230, 228, 226, 224, 222, 220, 218, 216, 214, 212, 210, 208, 206, 204, 202,
    200, 198, 196, 194, 192, 190, 188, 186, 184, 182, 180, 178, 176, 176, 174, 172,
    170, 168, 166, 164, 162, 162, 160, 158, 156, 154, 152, 150, 150, 148, 146, 144,
    142, 140, 140, 138, 136, 134, 132, 132, 130, 128, 126, 126, 124, 122, 120, 118,
    118, 116, 114, 112, 112, 110, 108, 106, 106, 104, 102, 102, 100, 98, 96, 96,
    94, 92, 92, 90, 88, 88, 86, 84, 84, 82, 80, 80, 78, 76, 76, 74,
    72, 72, 70, 68, 68, 66, 64, 64, 62, 60, 60, 58, 58, 56, 54, 54,
    52, 52, 50, 48, 48, 46, 46, 44, 42, 42, 40, 40, 38, 36, 36, 34,
    34, 32, 32, 30, 30, 28, 26, 26, 24, 24, 22, 22, 20, 20, 18, 18,
    16, 14, 14, 12, 12, 10, 10, 8, 8, 6, 6, 4, 4, 2, 2, 0,
];

/// libjxl `ApproximateReciprocal` on the reference aarch64 build — NEON
/// `vrecpeq_f32`. Input must be a normal nonzero f32 (all `AdjustQuantBias`
/// inputs are integer-valued |q| >= 1.125).
#[inline]
fn approx_reciprocal_lj(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let exp = ((bits >> 23) & 0xff) as i32;
    let idx = ((bits >> 15) & 0xff) as usize;
    // result = 2^(-(e-127)-1) * (est/256): biased exp = 253 - e.
    let new_exp = 253 - exp;
    let frac = (VRECPE_EST[idx] as u32) << 14;
    f32::from_bits(sign | ((new_exp as u32) << 23) | frac)
}

/// libjxl `AdjustQuantBias` with the reference (aarch64) build's
/// `ApproximateReciprocal`: `quant - biases[3] * vrecpe(quant)` as a fused
/// `NegMulAdd`, and `+/-biases[c]` via sign-bit Xor for |q| < 1.125.
#[inline]
pub(super) fn adjust_quant_bias_lj(quantized: i32, channel: usize) -> f32 {
    const BIAS: [f32; 4] = [
        1.0 - 0.05465007330715401,
        1.0 - 0.07005449891748593,
        1.0 - 0.049935103337343655,
        0.145,
    ];
    let q = quantized as f32;
    if q.abs() < 1.125 {
        // |q| <= 1: IfThenElseZero(|q|>0, Xor(biases[c], sign))
        if q == 0.0 {
            0.0
        } else {
            q.signum() * BIAS[channel]
        }
    } else {
        // NegMulAdd(biases[3], ApproximateReciprocal(q), q) — single FMA.
        (-BIAS[3]).mul_add(approx_reciprocal_lj(q), q)
    }
}

/// Apply AdjustQuantBias to a quantized value for dequantization.
///
/// Ported from libjxl-tiny's AdjustQuantBias. For +/-1 values, returns a
/// channel-specific biased value. For larger values, applies a small
/// reciprocal correction: `q - 0.145 / q`.
#[inline]
pub(super) fn adjust_quant_bias(quantized: i32, channel: usize) -> f32 {
    // kDefaultQuantBias from libjxl-tiny enc_group.cc
    // [0..2] = channel-specific bias for +/-1 values
    // [3] = reciprocal correction factor for |q| >= 2
    const BIAS: [f32; 4] = [
        1.0 - 0.05465007330715401,  // [0] X channel +/-1 -> 0.945349
        1.0 - 0.07005449891748593,  // [1] Y channel +/-1 -> 0.929946
        1.0 - 0.049935103337343655, // [2] B channel +/-1 -> 0.950065
        0.145,                      // [3] reciprocal correction
    ];

    if quantized == 0 {
        return 0.0;
    }

    let q = quantized as f32;

    // C++ uses abs(float) < 1.125 to detect +/-1 (since q is integer)
    if q.abs() < 1.125 {
        // +/-1: return +/-BIAS[channel]
        q.signum() * BIAS[channel]
    } else {
        // |q| >= 2: return q - BIAS[3] / q
        q - BIAS[3] / q
    }
}

impl VarDctEncoder {
    /// Compute default dead-zone thresholds for a given channel and coverage.
    ///
    /// Returns [f32; 4] thresholds for the 4 quadrants of a block.
    /// Matches full libjxl enc_group.cc:58-72 (> kHare speed tier).
    pub(crate) fn default_thresholds(c: usize, covered_x: usize, covered_y: usize) -> [f32; 4] {
        // Full libjxl values (enc_group.cc:58-65, > kHare speed):
        //   Y (c=1): {0.56, 0.62, 0.62, 0.62}
        //   X (c=0): {0.58, 0.62, 0.62, 0.62}
        //   B (c=2): {0.58, 0.62, 0.62, 0.62}
        let mut thres = if c == 1 {
            [0.56f32, 0.62, 0.62, 0.62]
        } else {
            [0.58f32, 0.62, 0.62, 0.62]
        };
        // X/B multi-block threshold reduction (enc_group.cc:66-72)
        // For c != 1 (X and B channels) with coverage >= 4 blocks
        if c != 1 && covered_x * covered_y >= 4 {
            let adj = 0.00744 * (covered_x * covered_y) as f32;
            for t in thres.iter_mut() {
                *t -= adj;
                if *t < 0.5 {
                    *t = 0.5;
                }
            }
        }
        thres
    }

    /// Quantize a single AC coefficient with thresholding.
    ///
    /// Ported from libjxl-tiny QuantizeBlockAC. Small coefficients below a
    /// threshold are zeroed out. The threshold depends on:
    /// - Quadrant position within the block (4 quadrants)
    ///
    /// `thresholds` are the pre-computed dead-zone thresholds for the 4 quadrants.
    /// `qm_multiplier` is typically 1.0, but for X channel it's `x_qm_mul`.
    ///
    /// When `libjxl_qm` is true, `inv_weight` carries libjxl's `qm` value
    /// (InvDequantMatrix) and the multiply order matches `QuantizeBlockAC`:
    /// `val = (qm * (qac*mul)) * in`. Otherwise `inv_weight` is `1/weight` and
    /// the historical `inv_weight * qac * mul * coef` order is kept.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quantize_coeff_ac(
        coef: f32,
        inv_weight: f32, // 1/weight (InvMatrix in C++)
        qac: f32,        // scale * quant_ac
        qm_multiplier: f32,
        thresholds: &[f32; 4],
        y_in_block: usize,
        x_in_block: usize,
        block_height: usize,
        block_width: usize,
        libjxl_qm: bool,
    ) -> i32 {
        // Quadrant selection: which of the 4 quadrants does this coeff fall in
        let y_half = if y_in_block >= block_height / 2 { 2 } else { 0 };
        let x_half = if x_in_block >= block_width / 2 { 1 } else { 0 };
        let thr = thresholds[y_half + x_half];

        let val = if libjxl_qm {
            // libjxl QuantizeBlockAC: q = Mul(qm, Set(qac*mul)); val = Mul(q, in)
            (inv_weight * (qac * qm_multiplier)) * coef
        } else {
            inv_weight * qac * qm_multiplier * coef
        };
        if val.abs() < thr {
            0
        } else {
            val.round_ties_even() as i32
        }
    }

    /// Adjust per-block quantization and thresholds based on coefficient analysis.
    ///
    /// Ported from libjxl enc_group.cc:104-328. Only applies to DCT8+ strategies
    /// (skips IDENTITY, DCT2X2, DCT4X4, DCT4X8, DCT8X4). Implements 6 heuristics:
    ///
    /// 1. Threshold reduction for multi-block transforms (A)
    /// 2. Sparse block Y-channel quant boost + threshold adjustment (B)
    /// 3. High-frequency corner quant increase (C)
    /// 4. DCT8 flatness detection quant boost (D)
    /// 5. Large transform error correction (E)
    /// 6. Activity-based quant reduction + threshold adjustment (F)
    ///
    /// Returns `(heuristics_fired, sum_of_vals, sum_of_error, activity)` for debug logging.
    /// `heuristics_fired` is a bitmask: bit 0=A, 1=B, 2=C, 3=D, 4=E, 5=F.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adjust_quant_block_ac(
        block_coeffs: &[f32],
        weights: &[f32],
        qac: f32,
        qm_multiplier: f32,
        c: usize,
        raw_strategy: u8,
        block_width: usize,
        block_height: usize,
        xsize: usize, // cx (8x8 blocks in x)
        ysize: usize, // cy (8x8 blocks in y)
        thresholds: &mut [f32; 4],
        quant: &mut i32,
        libjxl_qm: bool,
    ) -> (u8, f32, f32, i32) {
        const QUANT_MAX: i32 = 256;

        // Skip partial block kinds (small transforms)
        // Skip partial block kinds — matches libjxl enc_group.cc kPartialBlockKinds
        match raw_strategy {
            RAW_STRATEGY_IDENTITY
            | RAW_STRATEGY_DCT2X2
            | RAW_STRATEGY_DCT4X4
            | RAW_STRATEGY_DCT4X8
            | RAW_STRATEGY_DCT8X4
            | RAW_STRATEGY_AFV0
            | RAW_STRATEGY_AFV1
            | RAW_STRATEGY_AFV2
            | RAW_STRATEGY_AFV3 => return (0, 0.0, 0.0, 0),
            _ => {}
        }

        let mut heuristics_fired: u8 = 0;

        // (A) Threshold reduction for large transforms
        if xsize > 1 || ysize > 1 {
            let adj = (0.003 * (xsize * ysize) as f32).clamp(0.0, 0.08);
            for t in thresholds.iter_mut() {
                *t -= adj;
                if *t < 0.54 {
                    *t = 0.54;
                }
            }
            heuristics_fired |= 0x01; // A
        }

        // Pre-scan: compute statistics over non-LLF coefficients
        let mut sum_of_highest_freq: f32 = 0.0;
        let mut sum_of_error: f32 = 0.0;
        let mut sum_of_vals: f32 = 0.0;
        let mut hf_nonzeros = [0.0f32; 4];
        let mut hf_max_error = [0.0f32; 4];

        for y in 0..block_height {
            for x in 0..block_width {
                let pos = y * block_width + x;
                // Skip LLF positions
                if x < xsize && y < ysize {
                    continue;
                }
                let hfix = (if y >= block_height / 2 { 2 } else { 0 })
                    + (if x >= block_width / 2 { 1 } else { 0 });

                // Match our quantize_coeff_ac formula: val = (1/weight) * qac * qm_mul * coef
                // libjxl AdjustQuantBlockAC: val = block_in[pos] * (qm[pos] * qac * mul)
                let val = if libjxl_qm {
                    block_coeffs[pos] * ((weights[pos] * qac) * qm_multiplier)
                } else {
                    block_coeffs[pos] * (1.0 / weights[pos]) * qac * qm_multiplier
                };
                let v = if val.abs() < thresholds[hfix] {
                    0.0
                } else {
                    val.round_ties_even()
                };
                let error = (val - v).abs();
                sum_of_error += error;
                sum_of_vals += v.abs();

                if c == 1 && v == 0.0 && hf_max_error[hfix] < error {
                    hf_max_error[hfix] = error;
                }
                if v != 0.0 {
                    hf_nonzeros[hfix] += v.abs();
                    let in_corner = y >= 7 * ysize && x >= 7 * xsize;
                    let on_border = y == block_height - 1 || x == block_width - 1;
                    let in_larger_corner = x >= 4 * xsize && y >= 4 * ysize;
                    if in_corner || (on_border && in_larger_corner) {
                        sum_of_highest_freq += val.abs();
                    }
                }
            }
        }

        // (B) Sparse block Y-channel handling
        if c == 1 && (sum_of_vals * 8.0) < (xsize * ysize) as f32 {
            heuristics_fired |= 0x02; // B
            const K_LIMIT: [f64; 4] = [0.46, 0.46, 0.46, 0.46];
            const K_MUL: [f64; 4] = [0.9999, 0.9999, 0.9999, 0.9999];

            let orig_quant = *quant;
            let mut new_quant = *quant;
            for i in 1..4 {
                if hf_nonzeros[i] == 0.0 && (hf_max_error[i] as f64) > K_LIMIT[i] {
                    new_quant = orig_quant + 1;
                    break;
                }
            }
            *quant = new_quant;

            if hf_nonzeros[3] == 0.0 && (hf_max_error[3] as f64) > K_LIMIT[3] {
                thresholds[3] = (K_MUL[3] * hf_max_error[3] as f64 * new_quant as f64
                    / orig_quant as f64) as f32;
            } else if (hf_nonzeros[1] == 0.0 && (hf_max_error[1] as f64) > K_LIMIT[1])
                || (hf_nonzeros[2] == 0.0 && (hf_max_error[2] as f64) > K_LIMIT[2])
            {
                let max_err = hf_max_error[1].max(hf_max_error[2]);
                thresholds[1] =
                    (K_MUL[1] * max_err as f64 * new_quant as f64 / orig_quant as f64) as f32;
                thresholds[2] = thresholds[1];
            } else if hf_nonzeros[0] == 0.0 && (hf_max_error[0] as f64) > K_LIMIT[0] {
                thresholds[0] = (K_MUL[0] * hf_max_error[0] as f64 * new_quant as f64
                    / orig_quant as f64) as f32;
            }
        }

        // (C) High-frequency corner penalty
        {
            let all = hf_nonzeros[0] + hf_nonzeros[1] + hf_nonzeros[2] + hf_nonzeros[3] + 1.0;
            let mul = [70.0f32, 30.0, 60.0];
            if mul[c] * sum_of_highest_freq >= all {
                heuristics_fired |= 0x04; // C
                *quant += (mul[c] * sum_of_highest_freq / all) as i32;
                if *quant >= QUANT_MAX {
                    *quant = QUANT_MAX - 1;
                }
            }
        }

        // (D) DCT8 flatness detection
        if raw_strategy == 0 {
            // DCT8: if block is very flat (few nonzeros), increase quant to reduce blocking
            if hf_nonzeros[0] + hf_nonzeros[1] + hf_nonzeros[2] + hf_nonzeros[3] < 11.0 {
                heuristics_fired |= 0x08; // D
                *quant += 1;
                if *quant >= QUANT_MAX {
                    *quant = QUANT_MAX - 1;
                }
            }
        }

        // (E) Large transform error correction
        {
            const K_MUL1: [[f64; 3]; 4] = [
                [
                    0.22080615753848404,
                    0.45797479824262011,
                    0.29859235095977965,
                ],
                [
                    0.70109486510286834,
                    0.16185281305512639,
                    0.14387691730035473,
                ],
                [
                    0.114985964456218638,
                    0.44656840441027695,
                    0.10587658215149048,
                ],
                [
                    0.46849665264409396,
                    0.41239077937781954,
                    0.088667407767185444,
                ],
            ];
            const K_MUL2: [[f64; 3]; 4] = [
                [0.27450281941822197, 1.1255766549984996, 0.98950459134128388],
                [0.4652168675598285, 0.40945807983455818, 0.36581899811751367],
                [0.28034972424715715, 0.9182653201929738, 1.5581531543057416],
                [0.26873118114033728, 0.68863712390392484, 1.2082185408666786],
            ];
            const K_QUANT_NORMALIZER: f64 = 2.294_270_834_328_472;

            // Only applies to DCT16X16 and larger
            let is_large = matches!(
                raw_strategy,
                RAW_STRATEGY_DCT16X16
                    | RAW_STRATEGY_DCT32X32
                    | RAW_STRATEGY_DCT16X8
                    | RAW_STRATEGY_DCT8X16
                    | RAW_STRATEGY_DCT64X64
                    | RAW_STRATEGY_DCT64X32
                    | RAW_STRATEGY_DCT32X64
                    | RAW_STRATEGY_DCT128X128
                    | RAW_STRATEGY_DCT128X64
                    | RAW_STRATEGY_DCT64X128
                    | RAW_STRATEGY_DCT32X16
                    | RAW_STRATEGY_DCT16X32
                    | RAW_STRATEGY_DCT32X8
                    | RAW_STRATEGY_DCT8X32
            );
            if is_large {
                // Map strategy to table index
                let ix = match raw_strategy {
                    RAW_STRATEGY_DCT16X16 => 0,
                    RAW_STRATEGY_DCT32X16 | RAW_STRATEGY_DCT16X32 => 1,
                    RAW_STRATEGY_DCT32X32 => 2,
                    // DCT16X8, DCT8X16, DCT64x* use default index 3
                    _ => 3,
                };

                let norm_error = sum_of_error as f64 * K_QUANT_NORMALIZER;
                let norm_vals = sum_of_vals as f64 * K_QUANT_NORMALIZER;
                let area = (xsize * ysize * BLOCK_DIM * BLOCK_DIM) as f64;
                let threshold = K_MUL1[ix][c] * area + K_MUL2[ix][c] * norm_vals;

                if norm_error > threshold {
                    heuristics_fired |= 0x10; // E
                    let step = (norm_error / threshold) as i32;
                    let step = step.clamp(0, 2);
                    *quant += step;
                    if *quant >= QUANT_MAX {
                        *quant = QUANT_MAX - 1;
                    }
                }
            }
        }

        // (F) Activity-based quant reduction
        // Matches libjxl ae5cb19: float-domain min + early exit to avoid
        // i32 overflow on HDR inputs where hf_nonzeros can exceed i32::MAX.
        {
            let div = (xsize * ysize) as i32;
            let min_hf_nonzeros = hf_nonzeros[0]
                .min(hf_nonzeros[1])
                .min(hf_nonzeros[2])
                .min(hf_nonzeros[3]);
            let activity = if min_hf_nonzeros < 15.0 * div as f32 {
                ((min_hf_nonzeros as i32) + div / 2) / div
            } else {
                15
            };
            let orig_qp_limit = (*quant / 2).max(4);
            let mut qp = *quant - activity;
            if c == 1 {
                for t in thresholds[1..4].iter_mut() {
                    *t += 0.01 * activity as f32;
                }
            }
            if qp < orig_qp_limit {
                qp = orig_qp_limit;
            }
            if qp != *quant {
                heuristics_fired |= 0x20; // F
            }
            *quant = qp;
            (heuristics_fired, sum_of_vals, sum_of_error, activity)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quantize_ac_block_with_rdoq(
        dct_coeffs: &[f32],
        weights: &[f32],
        qac: f32,
        qm_multiplier: f32,
        thresholds: &[f32; 4],
        _block_width: usize,
        _block_height: usize,
        covered_x: usize,
        covered_y: usize,
        _covered_blocks: usize,
        size: usize,
        _raw_strategy: u8,
        bx: usize,
        by: usize,
        quant_ac: &mut [[i32; DCT_BLOCK_SIZE]],
        width: usize,
        error_diffusion: bool,
        zigzag_order: Option<&[u32]>,
        error_scratch: Option<&mut Vec<f32>>,
        quant_flat_scratch: &mut [i32],
        libjxl_qm: bool,
        channel: usize,
        ac_rdoq: Option<super::tuning_policy::AcRdoqConfig>,
        _adaptive_weights: Option<&[f32]>,
        rdoq_nz_scratch: &mut alloc::vec::Vec<(u16, f32, i32)>,
    ) {
        // C++ QuantizeBlockAC uses post-swap (cx, cy) for the coefficient grid:
        // stride = cx * 8 (block_width), height = cy * 8 (block_height).
        // After swap, cx >= cy. Both DCT16x8 and DCT8x16 have grid_width=16.
        let grid_width = _block_width;
        let grid_height = _block_height;
        let cx = _block_width / BLOCK_DIM;
        let cy = _block_height / BLOCK_DIM;

        // For rectangular transforms like DCT16x8, the coefficient layout (16x8) differs
        // from physical block coverage (1x2). We need to transpose the slot mapping when
        // the physical coverage is "tall" (covered_y > covered_x) but coefficient layout
        // is "wide" (cx > cy).
        let transpose_slots = covered_y > covered_x;

        if !error_diffusion {
            // DCT8 fast path: use SIMD-accelerated kernel for single-block transforms
            if covered_x == 1 && covered_y == 1 && size == DCT_BLOCK_SIZE {
                let coeffs: &[f32; 64] = as_array_ref(dct_coeffs, 0);
                let w: &[f32; 64] = as_array_ref(weights, 0);
                let qac_qm = qac * qm_multiplier;
                let output = &mut quant_ac[by * width + bx];
                match _adaptive_weights {
                    #[cfg(feature = "std")]
                    Some(inverse) => super::adaptive_rdo::ac_quant::quantize(
                        coeffs,
                        inverse,
                        (cx, cy),
                        qac_qm,
                        thresholds,
                        output,
                    ),
                    _ if libjxl_qm => {
                        jxl_simd::quantize_block_dct8_libjxl(coeffs, w, qac_qm, thresholds, output);
                    }
                    _ => jxl_simd::quantize_block_dct8(coeffs, w, qac_qm, thresholds, output),
                }
                if !libjxl_qm && let Some(cfg) = ac_rdoq {
                    super::tuning_policy::optimize_block_flat(
                        dct_coeffs,
                        weights,
                        qac_qm,
                        channel,
                        _raw_strategy,
                        _covered_blocks,
                        size,
                        output,
                        cfg,
                        rdoq_nz_scratch,
                    );
                }
                return;
            }

            // Large-block SIMD fast path: DCT16+ (grid_width >= 16, always multiple of 8)
            if grid_width >= 16 {
                let qac_qm = qac * qm_multiplier;
                let flat = &mut quant_flat_scratch[..size];
                match _adaptive_weights {
                    #[cfg(feature = "std")]
                    Some(inverse) => super::adaptive_rdo::ac_quant::quantize(
                        &dct_coeffs[..size],
                        inverse,
                        (cx, cy),
                        qac_qm,
                        thresholds,
                        flat,
                    ),
                    _ if libjxl_qm => {
                        jxl_simd::quantize_block_large_libjxl(
                            &dct_coeffs[..size],
                            &weights[..size],
                            qac_qm,
                            thresholds,
                            grid_width,
                            grid_height,
                            cx,
                            cy,
                            flat,
                        );
                    }
                    _ => {
                        jxl_simd::quantize_block_large(
                            &dct_coeffs[..size],
                            &weights[..size],
                            qac_qm,
                            thresholds,
                            grid_width,
                            grid_height,
                            cx,
                            cy,
                            flat,
                        );
                    }
                }
                if !libjxl_qm && let Some(cfg) = ac_rdoq {
                    super::tuning_policy::optimize_block_flat(
                        dct_coeffs,
                        weights,
                        qac_qm,
                        channel,
                        _raw_strategy,
                        _covered_blocks,
                        size,
                        flat,
                        cfg,
                        rdoq_nz_scratch,
                    );
                }

                // Scatter from flat layout to 8x8 block slots.
                // Each aligned chunk of 8 in a row maps to consecutive positions
                // in a single 8x8 block, so we can copy 8 i32s at a time.
                for y in 0..grid_height {
                    let slot_y = y / BLOCK_DIM;
                    let pos_y = y % BLOCK_DIM;
                    let pos_base = pos_y * BLOCK_DIM;

                    for chunk in 0..(grid_width / BLOCK_DIM) {
                        let x_base = chunk * BLOCK_DIM;
                        let src_off = y * grid_width + x_base;
                        let slot_x = chunk;

                        let (phys_row_off, phys_col_off) = if transpose_slots {
                            (slot_x, slot_y)
                        } else {
                            (slot_y, slot_x)
                        };

                        quant_ac[(by + phys_row_off) * width + (bx + phys_col_off)]
                            [pos_base..pos_base + BLOCK_DIM]
                            .copy_from_slice(&flat[src_off..src_off + BLOCK_DIM]);
                    }
                }

                #[cfg(feature = "debug-tokens")]
                if _raw_strategy == 4 && bx == 0 && by == 0 {
                    let debug_nonzero_count = flat.iter().filter(|&&v| v != 0).count();
                    eprintln!(
                        "[DCT32x32 quantize debug] Y at (0,0): {} nonzero AC coeffs stored (qac={:.4})",
                        debug_nonzero_count, qac
                    );
                }

                return;
            }

            // Standard scalar quantization for remaining small multi-block transforms
            #[cfg(feature = "debug-tokens")]
            let mut debug_nonzero_count = 0usize;
            for idx in 0..size {
                let y = idx / grid_width;
                let x = idx % grid_width;
                let qval = if y < cy && x < cx {
                    0 // LLF handled separately
                } else {
                    Self::quantize_coeff_ac(
                        dct_coeffs[idx],
                        if libjxl_qm {
                            weights[idx]
                        } else {
                            1.0 / weights[idx]
                        },
                        qac,
                        qm_multiplier,
                        thresholds,
                        y,
                        x,
                        grid_height,
                        grid_width,
                        libjxl_qm,
                    )
                };

                #[cfg(feature = "debug-tokens")]
                if qval != 0 {
                    debug_nonzero_count += 1;
                }

                let coef_slot_y = y / BLOCK_DIM;
                let coef_slot_x = x / BLOCK_DIM;
                let pos_y = y % BLOCK_DIM;
                let pos_x = x % BLOCK_DIM;
                let pos_in_8x8 = pos_y * BLOCK_DIM + pos_x;

                let (phys_row_off, phys_col_off) = if transpose_slots {
                    (coef_slot_x, coef_slot_y)
                } else {
                    (coef_slot_y, coef_slot_x)
                };
                quant_ac[(by + phys_row_off) * width + (bx + phys_col_off)][pos_in_8x8] = qval;
            }
            #[cfg(feature = "debug-tokens")]
            if _raw_strategy == 4 && bx == 0 && by == 0 {
                eprintln!(
                    "[DCT32x32 quantize debug] Y at (0,0): {} nonzero AC coeffs stored (qac={:.4})",
                    debug_nonzero_count, qac
                );
                // Show first few AC coefficients and their quantized values
                let mut shown = 0;
                for idx in 16..size {
                    if shown >= 5 {
                        break;
                    }
                    let is_llf = (idx / grid_width) < cy && (idx % grid_width) < cx;
                    if !is_llf {
                        let coef = dct_coeffs[idx];
                        let w = weights[idx];
                        let inv_w = 1.0 / w;
                        let val = inv_w * qac * qm_multiplier * coef;
                        eprintln!(
                            "  [{}] coef={:.6}, weight={:.6}, inv_w={:.4}, val={:.4}",
                            idx, coef, w, inv_w, val
                        );
                        shown += 1;
                    }
                }
            }
        } else {
            // Error diffusion: process in zigzag order, propagate error to next coefficient
            let zigzag = zigzag_order.unwrap_or_else(|| {
                panic!("zigzag_order must be provided when error_diffusion is true")
            });

            // Accumulated error to add to next coefficient (in zigzag order)
            // Using separate accumulators for different frequency bands
            let mut accumulated_error: f32 = 0.0;
            const ERROR_DIFFUSION_FACTOR: f32 = 0.25; // Propagate 1/4 of error

            // Use pre-allocated scratch buffer or allocate if not provided
            let scratch =
                error_scratch.expect("error_scratch must be provided when error_diffusion is true");
            if scratch.len() < size {
                scratch.resize(size, 0.0);
            }
            scratch[..size].copy_from_slice(&dct_coeffs[..size]);
            let corrected_coeffs = &mut scratch[..size];

            for (zigzag_pos, &flat_idx) in zigzag.iter().enumerate() {
                let idx = flat_idx as usize;
                if idx >= size {
                    continue;
                }

                let is_llf = (idx / grid_width) < cy && (idx % grid_width) < cx;

                if is_llf {
                    // LLF handled separately, no error diffusion
                    // Use flat layout mapping
                    let y = idx / grid_width;
                    let x = idx % grid_width;
                    let coef_slot_y = y / BLOCK_DIM;
                    let coef_slot_x = x / BLOCK_DIM;
                    let pos_y = y % BLOCK_DIM;
                    let pos_x = x % BLOCK_DIM;
                    let pos_in_8x8 = pos_y * BLOCK_DIM + pos_x;
                    let (phys_row_off, phys_col_off) = if transpose_slots {
                        (coef_slot_x, coef_slot_y)
                    } else {
                        (coef_slot_y, coef_slot_x)
                    };
                    quant_ac[(by + phys_row_off) * width + (bx + phys_col_off)][pos_in_8x8] = 0;
                    continue;
                }

                // Add accumulated error to this coefficient.
                // Normal tables are reciprocal (1/qm); strict tables are qm —
                // the error term scales by the dequant step (1/qm) either way.
                corrected_coeffs[idx] += if libjxl_qm {
                    accumulated_error * (1.0 / weights[idx])
                } else {
                    accumulated_error * weights[idx]
                };

                let y = idx / grid_width;
                let x = idx % grid_width;
                let inv_weight = if libjxl_qm {
                    weights[idx]
                } else {
                    1.0 / weights[idx]
                };
                let scaled_coeff = if libjxl_qm {
                    (inv_weight * (qac * qm_multiplier)) * corrected_coeffs[idx]
                } else {
                    corrected_coeffs[idx] * inv_weight * qac * qm_multiplier
                };

                // Quantize
                let qval = Self::quantize_coeff_ac(
                    corrected_coeffs[idx],
                    inv_weight,
                    qac,
                    qm_multiplier,
                    thresholds,
                    y,
                    x,
                    grid_height,
                    grid_width,
                    libjxl_qm,
                );

                // Compute quantization error
                // error = (original_scaled - quantized) / (qac * qm_multiplier)
                // This error is in the normalized coefficient domain
                let dequant_val = qval as f32;
                let error = (scaled_coeff - dequant_val) / (qac * qm_multiplier);

                // Accumulate error for next coefficient (only if not at the end)
                if zigzag_pos + 1 < zigzag.len() {
                    accumulated_error = error * ERROR_DIFFUSION_FACTOR;
                }

                // Store in flat layout: y, x already computed above
                let coef_slot_y = y / BLOCK_DIM;
                let coef_slot_x = x / BLOCK_DIM;
                let pos_y = y % BLOCK_DIM;
                let pos_x = x % BLOCK_DIM;
                let pos_in_8x8 = pos_y * BLOCK_DIM + pos_x;
                let (phys_row_off, phys_col_off) = if transpose_slots {
                    (coef_slot_x, coef_slot_y)
                } else {
                    (coef_slot_y, coef_slot_x)
                };
                quant_ac[(by + phys_row_off) * width + (bx + phys_col_off)][pos_in_8x8] = qval;
            }
        }
    }
}

/// Free-function wrapper around `VarDctEncoder::adjust_quant_block_ac`
/// for the `__internals` cargo feature's downstream parity testing.
/// The inner method takes no `&self`, so this is a pure passthrough.
///
/// Visibility note: keeps the impl method `pub(crate)` and exposes
/// only this wrapper so the public API surface stays minimal.
#[cfg(feature = "__internals")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn adjust_quant_block_ac_free(
    block_coeffs: &[f32],
    weights: &[f32],
    qac: f32,
    qm_multiplier: f32,
    c: usize,
    raw_strategy: u8,
    block_width: usize,
    block_height: usize,
    xsize: usize,
    ysize: usize,
    thresholds: &mut [f32; 4],
    quant: &mut i32,
    libjxl_qm: bool,
) -> (u8, f32, f32, i32) {
    VarDctEncoder::adjust_quant_block_ac(
        block_coeffs,
        weights,
        qac,
        qm_multiplier,
        c,
        raw_strategy,
        block_width,
        block_height,
        xsize,
        ysize,
        thresholds,
        quant,
        libjxl_qm,
    )
}

#[cfg(all(test, feature = "std"))]
#[test]
fn adaptive_rdo_leaf_base_precedes_coefficient_refinement() {
    let mut coeffs = [0.0; DCT_BLOCK_SIZE];
    coeffs[1] = 2.5;
    coeffs[2] = -2.5;
    let weights = [1.0; DCT_BLOCK_SIZE];
    let quantize = |inverse, lambda| {
        let mut slots = [[0; DCT_BLOCK_SIZE]];
        VarDctEncoder::quantize_ac_block_with_rdoq(
            &coeffs,
            &weights,
            1.0,
            1.0,
            &[0.58, 0.635, 0.66, 0.7],
            8,
            8,
            1,
            1,
            1,
            DCT_BLOCK_SIZE,
            0,
            0,
            0,
            &mut slots,
            1,
            false,
            None,
            None,
            &mut [],
            false,
            1,
            Some(super::tuning_policy::AcRdoqConfig { lambda }),
            inverse,
            &mut Vec::new(),
        );
        [slots[0][1], slots[0][2]]
    };
    assert_eq!(quantize(None, 0.0), [2, -2]);
    assert_eq!(quantize(Some(&weights), 0.0), [3, -3]);
    assert_ne!(quantize(Some(&weights), 1.0), [3, -3]);
}
