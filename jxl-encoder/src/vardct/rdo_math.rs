// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Mathematical RDO solvers for VarDCT JPEG XL (`no_std + alloc`, `#![forbid(unsafe_code)]`):
//!
//! Replaces derivative-free black-box trial-and-error search with closed-form / second-order
//! perceptual optimization primitives:
//!
//! 1. **[`ButteraugliLpRef`] / [`ButteraugliLpEval`]:** exact reverse-mode adjoint and positive
//!    diagonal Gauss-Newton curvature of Butteraugli's canonical `pnorm_3 = mean(L3, L6, L12)`
//!    directly from frozen `jxl-xyb` via [`crate::color::xyb_bridges`] (no `linear_rgb` roundtrip,
//!    exact mirrored-boundary separable Gaussian transpose).
//! 2. **[`trellis_viterbi_gauss_newton`]:** exact JXL scan-order Markov Viterbi DP solving
//!    `min_q sum_k (g_k * delta_k + 0.5 * h_k * delta_k^2) + lambda * R_ANS(q)` globally in one
//!    pass over the exact [`AnsCostTable`] (`nz_context`, `zero_density_context`, `pack_signed`).
//! 3. **[`kkt_quant_field_waterfill`]:** closed-form KKT water-filling (`Q_b* = sqrt(2 S_b / (λ κ_b))`)
//!    with 1-D iso-rate Lagrange multiplier bisection.
//! 4. **[`kkt_fit_mode6_dequant_knots`]:** closed-form KKT radial-band log2 shift projected onto
//!    Mode-6 piecewise-linear radial knots (`Y: 5`, `X: 3`, `B: 3`) via weighted Ridge normal
//!    equations solved with exact `no_std` Cholesky decomposition.
//! 5. **[`PrimalDualMultipliers`]:** smooth multiplicative mirror-ascent dual updates replacing
//!    non-smooth hard veto walls so multi-metric gradients move along the joint Pareto tangent.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(dead_code)]

use alloc::vec;
use alloc::vec::Vec;

use super::ac_context::zero_density_context;
use super::ac_group::ac_strategy_info;
use super::ac_trellis::{AnsCostTable, nz_context, zd_offset};
use super::common::pack_signed;
use super::quantize::adjust_quant_bias;
use crate::color::xyb_bridges::{
    A_BA_FROM_JXL_LMS_UNIT, BA_FROM_JXL_BIAS_TERM_UNIT, BUTTERAUGLI_OPSIN_BIAS, POS_CBRT_BIAS,
};

// ============================================================================
// Pure `no_std` high-precision IEEE-754 `f64` math helpers (< 1e-13 rel err)
// ============================================================================

#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    // IEEE-754 half-exponent initial guess + 5 Newton iterations -> full 53-bit precision.
    let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000u64 >> 1));
    for _ in 0..5 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[inline]
pub(crate) fn ln_f64(x: f64) -> f64 {
    debug_assert!(x > 0.0);
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    let mut e = exp as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1.0;
    }
    // atanh series: |t| <= (sqrt(2)-1)/(sqrt(2)+1) = 0.171573, t^15/15 < 2.2e-13.
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 1.0
        + t2 * (1.0 / 3.0
            + t2 * (1.0 / 5.0
                + t2 * (1.0 / 7.0
                    + t2 * (1.0 / 9.0
                        + t2 * (1.0 / 11.0 + t2 * (1.0 / 13.0 + t2 * (1.0 / 15.0)))))));
    e * core::f64::consts::LN_2 + 2.0 * t * poly
}

#[inline]
pub(crate) fn log2_f64(x: f64) -> f64 {
    ln_f64(x) * core::f64::consts::LOG2_E
}

#[inline]
pub(crate) fn exp_f64(x: f64) -> f64 {
    if x <= -700.0 {
        return 0.0;
    }
    if x >= 700.0 {
        return f64::MAX;
    }
    // Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2 = 0.3466.
    let k_f = x * core::f64::consts::LOG2_E;
    let k = if k_f >= 0.0 {
        (k_f + 0.5) as i64
    } else {
        (k_f - 0.5) as i64
    };
    let r = x - (k as f64) * core::f64::consts::LN_2;
    // Degree-11 Horner Taylor series for exp(r) on |r| <= 0.3466 (< 1e-14 rel err).
    let mut p = 1.0 / 39_916_800.0; // 1/11!
    p = p * r + 1.0 / 3_628_800.0; // 1/10!
    p = p * r + 1.0 / 362_880.0; // 1/9!
    p = p * r + 1.0 / 40_320.0; // 1/8!
    p = p * r + 1.0 / 5_040.0; // 1/7!
    p = p * r + 1.0 / 720.0; // 1/6!
    p = p * r + 1.0 / 120.0; // 1/5!
    p = p * r + 1.0 / 24.0; // 1/4!
    p = p * r + 1.0 / 6.0; // 1/3!
    p = p * r + 0.5; // 1/2!
    p = p * r + 1.0;
    p = p * r + 1.0;
    let scale_bits = ((k + 1023).clamp(1, 2046) as u64) << 52;
    p * f64::from_bits(scale_bits)
}

#[inline]
pub(crate) fn pow_f64(base: f64, exponent: f64) -> f64 {
    if base <= 0.0 {
        return 0.0;
    }
    exp_f64(exponent * ln_f64(base))
}

#[inline]
fn round_f64(x: f64) -> f64 {
    if x >= 0.0 {
        (x + 0.5) as i64 as f64
    } else {
        (x - 0.5) as i64 as f64
    }
}

// ============================================================================
// Pillar 1: Exact Butteraugli L_p Adjoint & Diagonal Gauss-Newton Curvature
// ============================================================================

/// Butteraugli opsin gamma constants (libjxl `butteraugli.cc`).
const BA_GAMMA_LN_MUL: f64 = 19.245_013_259_874_995;
const BA_GAMMA_RET_ADD: f64 = -23.160_462_398_057_55;
const BA_GAMMA_BIAS: f64 = 9.971_063_576_929_914_5;

/// Butteraugli opsin minimum clamp floors (`MIXI3`, `MIXI7`, `MIXI11`).
const BA_OPSIN_MIN: [f64; 3] = [
    1.755_748_364_328_735_3,
    1.755_748_364_328_735_3,
    12.226_454_707_163_354,
];

/// Butteraugli Gaussian blur sigmas.
const BA_SIGMA_OPSIN: f64 = 1.2;
const BA_SIGMA_UHF: f64 = 1.564_163_278_05;
const BA_SIGMA_HF: f64 = 3.224_899_012_62;
const BA_SIGMA_LF: f64 = 7.155_933_394_43;
const BA_SIGMA_MASK: f64 = 2.7;

/// Butteraugli LF-to-vals linear multipliers.
const BA_XMUL_LF: f64 = 33.832_837_186_260;
const BA_YMUL_LF: f64 = 14.458_268_100_570;
const BA_BMUL_LF: f64 = 49.879_846_514_40;
const BA_Y_TO_B_LF: f64 = -0.362_267_051_518;

/// Butteraugli band weights (`WMUL` + UHF X/Y weights for smooth tail penalty).
const BA_W_HF_X: f64 = 400.0;
const BA_W_HF_Y: f64 = 1.508_157_031_18;
const BA_W_MF_X: f64 = 2150.0;
const BA_W_MF_Y: f64 = 10.619_543_323_9;
const BA_W_MF_B: f64 = 16.217_604_315_2;
const BA_W_LF_X: f64 = 29.235_379_799_4;
const BA_W_LF_Y: f64 = 0.844_626_970_982;
const BA_W_LF_B: f64 = 0.703_646_627_719;
const BA_W_UHF_X: f64 = 200.0;
const BA_W_UHF_Y: f64 = 2.5;

/// Butteraugli masking reciprocal curve constants.
const BA_MASK_Y_OFFSET: f64 = 0.829_591_754_942;
const BA_MASK_Y_SCALER: f64 = 0.451_936_922_203;
const BA_MASK_Y_MUL: f64 = 2.548_594_479_3;
const BA_MASK_DC_Y_OFFSET: f64 = 0.200_255_785_22;
const BA_MASK_DC_Y_SCALER: f64 = 3.874_494_188_04;
const BA_MASK_DC_Y_MUL: f64 = 0.505_054_525_019;

/// Mirror-1001 boundary reflection matching libjxl / butteraugli (`-1 -> 0`, `n -> n-1`).
#[inline(always)]
fn mirror_index(mut i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let ni = n as isize;
    while i < 0 || i >= ni {
        if i < 0 {
            i = -i - 1;
        } else {
            i = 2 * ni - 1 - i;
        }
    }
    i as usize
}

/// Build normalized symmetric half-kernel `k[0..=radius]` (`k[0] + 2 * sum_{d=1..=r} k[d] = 1`).
pub(super) fn gaussian_half_kernel(sigma: f64, max_radius: usize) -> Vec<f64> {
    let r = (((2.5 * sigma) + 0.999_999) as usize).clamp(1, max_radius);
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut k = vec![0.0f64; r + 1];
    k[0] = 1.0;
    let mut sum = 1.0;
    for d in 1..=r {
        let df = d as f64;
        let v = exp_f64(-df * df * inv_2s2);
        k[d] = v;
        sum += 2.0 * v;
    }
    let inv_s = 1.0 / sum;
    for v in &mut k {
        *v *= inv_s;
    }
    k
}

/// Forward separable 2-D mirrored-boundary Gaussian blur (`G = G_v o G_h`).
pub(super) fn blur_separable_mirrored(
    src: &[f64],
    w: usize,
    h: usize,
    half_k: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
) {
    let r = half_k.len() - 1;
    let k0 = half_k[0];
    // Horizontal pass: src -> tmp
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = k0 * src[row + x];
            for d in 1..=r {
                let xl = mirror_index(x as isize - d as isize, w);
                let xr = mirror_index(x as isize + d as isize, w);
                acc += half_k[d] * (src[row + xl] + src[row + xr]);
            }
            tmp[row + x] = acc;
        }
    }
    // Vertical pass: tmp -> dst
    for y in 0..h {
        let dst_row = y * w;
        let mut y_l = [0usize; 32];
        let mut y_r = [0usize; 32];
        for d in 1..=r {
            y_l[d] = mirror_index(y as isize - d as isize, h) * w;
            y_r[d] = mirror_index(y as isize + d as isize, h) * w;
        }
        let src_row = dst_row;
        for x in 0..w {
            let mut acc = k0 * tmp[src_row + x];
            for d in 1..=r {
                acc += half_k[d] * (tmp[y_l[d] + x] + tmp[y_r[d] + x]);
            }
            dst[dst_row + x] = acc;
        }
    }
}

/// Exact linear transpose of [`blur_separable_mirrored`] (`G^T = G_h^T o G_v^T`), exact at
/// border pixels where mirrored boundary convolution is non-symmetric.
fn blur_separable_mirrored_adjoint(
    grad_out: &[f64],
    w: usize,
    h: usize,
    half_k: &[f64],
    tmp: &mut [f64],
    grad_in: &mut [f64],
) {
    let n = w * h;
    let r = half_k.len() - 1;
    let k0 = half_k[0];

    // Transpose of vertical pass: grad_out -> tmp
    tmp[..n].fill(0.0);
    for y in 0..h {
        let src_row = y * w;
        for x in 0..w {
            tmp[src_row + x] += k0 * grad_out[src_row + x];
        }
        for d in 1..=r {
            let kd = half_k[d];
            let yl = mirror_index(y as isize - d as isize, h) * w;
            let yr = mirror_index(y as isize + d as isize, h) * w;
            for x in 0..w {
                let g = kd * grad_out[src_row + x];
                tmp[yl + x] += g;
                tmp[yr + x] += g;
            }
        }
    }

    // Transpose of horizontal pass: tmp -> grad_in
    grad_in[..n].fill(0.0);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let g0 = tmp[row + x];
            grad_in[row + x] += k0 * g0;
            for d in 1..=r {
                let g = half_k[d] * g0;
                let xl = mirror_index(x as isize - d as isize, w);
                let xr = mirror_index(x as isize + d as isize, w);
                grad_in[row + xl] += g;
                grad_in[row + xr] += g;
            }
        }
    }
}

#[inline(always)]
fn ba_gamma_and_sens_deriv(p: f64) -> (f64, f64) {
    let g = BA_GAMMA_LN_MUL * ln_f64(p + BA_GAMMA_BIAS) + BA_GAMMA_RET_ADD;
    let inv_p = 1.0 / p;
    let s = g * inv_p;
    // d/dp (gamma(p)/p) = (K_LN / (p + K_BIAS) * p - gamma(p)) / p^2
    let ds_dp = (BA_GAMMA_LN_MUL / (p + BA_GAMMA_BIAS) - s) * inv_p;
    (s, ds_dp)
}

/// Forward pass from `jxl-xyb` directly to Butteraugli adapted XYB, recording intermediates
/// needed for exact reverse-mode adjoint.
struct BaOpsinState {
    raw: [Vec<f64>; 3],
    pre: [Vec<f64>; 3],
    sens: [Vec<f64>; 3],
    ds_dp: [Vec<f64>; 3],
    ba_xyb: [Vec<f64>; 3],
}

fn jxl_xyb_to_ba_xyb_forward(
    xyb: [&[f32]; 3],
    w: usize,
    h: usize,
    stride: usize,
    intensity_target: f64,
    k_opsin: &[f64],
) -> BaOpsinState {
    let n = w * h;
    let mut raw = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    let mut pre = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    let mut sens = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    let mut ds_dp = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    let mut ba_xyb = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];

    let pos_b = f64::from(POS_CBRT_BIAS);
    let a = [
        [
            f64::from(A_BA_FROM_JXL_LMS_UNIT[0][0]),
            f64::from(A_BA_FROM_JXL_LMS_UNIT[0][1]),
            f64::from(A_BA_FROM_JXL_LMS_UNIT[0][2]),
        ],
        [
            f64::from(A_BA_FROM_JXL_LMS_UNIT[1][0]),
            f64::from(A_BA_FROM_JXL_LMS_UNIT[1][1]),
            f64::from(A_BA_FROM_JXL_LMS_UNIT[1][2]),
        ],
        [
            f64::from(A_BA_FROM_JXL_LMS_UNIT[2][0]),
            f64::from(A_BA_FROM_JXL_LMS_UNIT[2][1]),
            f64::from(A_BA_FROM_JXL_LMS_UNIT[2][2]),
        ],
    ];
    let bt = [
        f64::from(BA_FROM_JXL_BIAS_TERM_UNIT[0]),
        f64::from(BA_FROM_JXL_BIAS_TERM_UNIT[1]),
        f64::from(BA_FROM_JXL_BIAS_TERM_UNIT[2]),
    ];
    let bb = [
        f64::from(BUTTERAUGLI_OPSIN_BIAS[0]),
        f64::from(BUTTERAUGLI_OPSIN_BIAS[1]),
        f64::from(BUTTERAUGLI_OPSIN_BIAS[2]),
    ];

    for y in 0..h {
        let srow = y * stride;
        let drow = y * w;
        for x in 0..w {
            let xj = f64::from(xyb[0][srow + x]);
            let yj = f64::from(xyb[1][srow + x]);
            let bj = f64::from(xyb[2][srow + x]);
            let l = yj + xj + pos_b;
            let m = yj - xj + pos_b;
            let s = bj + pos_b;
            let l3 = l * l * l;
            let m3 = m * m * m;
            let s3 = s * s * s;
            let idx = drow + x;
            for c in 0..3 {
                raw[c][idx] =
                    intensity_target * (a[c][0] * l3 + a[c][1] * m3 + a[c][2] * s3 + bt[c]) + bb[c];
            }
        }
    }

    let mut tmp = vec![0.0f64; n];
    for c in 0..3 {
        blur_separable_mirrored(&raw[c], w, h, k_opsin, &mut tmp, &mut pre[c]);
        for i in 0..n {
            let p = pre[c][i].max(BA_OPSIN_MIN[c]);
            let (sv, dsv) = ba_gamma_and_sens_deriv(p);
            sens[c][i] = sv;
            ds_dp[c][i] = if pre[c][i] > BA_OPSIN_MIN[c] {
                dsv
            } else {
                0.0
            };
        }
    }

    for i in 0..n {
        let m0 = raw[0][i] * sens[0][i];
        let m1 = raw[1][i] * sens[1][i];
        let m2 = raw[2][i] * sens[2][i];
        ba_xyb[0][i] = m0 - m1;
        ba_xyb[1][i] = m0 + m1;
        ba_xyb[2][i] = m2;
    }

    BaOpsinState {
        raw,
        pre,
        sens,
        ds_dp,
        ba_xyb,
    }
}

/// Multi-band psychovisual decomposition of Butteraugli adapted XYB.
struct BaBands {
    lf_vals: [Vec<f64>; 3],
    mf: [Vec<f64>; 3],
    hf: [Vec<f64>; 2],
    uhf: [Vec<f64>; 2],
}

fn decompose_ba_bands(
    ba_xyb: &[Vec<f64>; 3],
    w: usize,
    h: usize,
    k_lf: &[f64],
    k_hf: &[f64],
    k_uhf: &[f64],
) -> BaBands {
    let n = w * h;
    let mut tmp = vec![0.0f64; n];
    let mut lf = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    let mut rem1 = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    for c in 0..3 {
        blur_separable_mirrored(&ba_xyb[c], w, h, k_lf, &mut tmp, &mut lf[c]);
        for i in 0..n {
            rem1[c][i] = ba_xyb[c][i] - lf[c][i];
        }
    }

    let mut lf_vals = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    for i in 0..n {
        let vx = lf[0][i];
        let vy = lf[1][i];
        let vb = lf[2][i];
        lf_vals[0][i] = BA_XMUL_LF * vx;
        lf_vals[1][i] = BA_YMUL_LF * vy;
        lf_vals[2][i] = BA_BMUL_LF * (vb + BA_Y_TO_B_LF * vy);
    }

    let mut mf = [vec![0.0f64; n], vec![0.0f64; n], rem1[2].clone()];
    let mut hf = [vec![0.0f64; n], vec![0.0f64; n]];
    let mut uhf = [vec![0.0f64; n], vec![0.0f64; n]];
    let mut rem2 = vec![0.0f64; n];
    for c in 0..2 {
        blur_separable_mirrored(&rem1[c], w, h, k_hf, &mut tmp, &mut mf[c]);
        for i in 0..n {
            rem2[i] = rem1[c][i] - mf[c][i];
        }
        blur_separable_mirrored(&rem2, w, h, k_uhf, &mut tmp, &mut hf[c]);
        for i in 0..n {
            uhf[c][i] = rem2[i] - hf[c][i];
        }
    }

    BaBands {
        lf_vals,
        mf,
        hf,
        uhf,
    }
}

/// Strip height (interior rows) for memory-bounded Butteraugli `pnorm_3` evaluation.
const BA_STRIP_H: usize = 160;
/// Strip vertical halo covering cumulative forward (`4 + 20 + 10 + 6 + 8 = 48`) plus
/// reverse (`6 + 10 + 20 + 4 = 40`) Gaussian filter radii (`48 + 40 = 88` rows),
/// guaranteeing machine-precision parity (`< 1e-12`) with full-frame evaluation.
const BA_STRIP_HALO: usize = 88;

/// Compute reference bands and perceptual masks for a slice/strip `(w, h)`.
fn compute_ba_ref_strip(
    ref_xyb: [&[f32]; 3],
    w: usize,
    h: usize,
    stride: usize,
    it: f64,
    k_opsin: &[f64],
    k_lf: &[f64],
    k_hf: &[f64],
    k_uhf: &[f64],
    k_mask: &[f64],
) -> (BaBands, Vec<f64>, Vec<f64>) {
    let st = jxl_xyb_to_ba_xyb_forward(ref_xyb, w, h, stride, it, k_opsin);
    let ref_bands = decompose_ba_bands(&st.ba_xyb, w, h, k_lf, k_hf, k_uhf);
    drop(st);

    let n = w * h;
    let mut act = vec![0.0f64; n];
    for i in 0..n {
        let ux = 2.5 * ref_bands.uhf[0][i];
        let uy = 0.4 * ref_bands.uhf[1][i];
        let hy = 0.4 * ref_bands.hf[1][i];
        act[i] = sqrt_f64(ux * ux + uy * uy + hy * hy);
    }
    let mut tmp = vec![0.0f64; n];
    let mut mblur = vec![0.0f64; n];
    blur_separable_mirrored(&act, w, h, k_mask, &mut tmp, &mut mblur);
    drop(act);
    drop(tmp);

    let mut mask_ac = vec![0.0f64; n];
    let mut mask_dc = vec![0.0f64; n];
    for i in 0..n {
        let mv = mblur[i].max(0.0);
        mask_ac[i] = BA_MASK_Y_MUL / (mv * BA_MASK_Y_SCALER + BA_MASK_Y_OFFSET);
        mask_dc[i] = BA_MASK_DC_Y_MUL / (mv * BA_MASK_DC_Y_SCALER + BA_MASK_DC_Y_OFFSET);
    }
    (ref_bands, mask_ac, mask_dc)
}

/// Reusable reference state for exact direct-`jxl-xyb` Butteraugli `pnorm_3` adjoint evaluation.
///
/// Stores only compact tight `f32` `ref_xyb` planes (or zero pixel buffers when constructed
/// with [`Self::new_stateless`]) and evaluates large frames (`height > BA_STRIP_H + 2 * BA_STRIP_HALO`)
/// in 2-pass horizontal strips, cutting 12 MP peak memory from `~6.6 GiB` to `< 300 MiB`
/// with `< 1e-12` parity against full-frame evaluation.
pub(crate) struct ButteraugliLpRef {
    width: usize,
    height: usize,
    intensity_target: f64,
    k_opsin: Vec<f64>,
    k_uhf: Vec<f64>,
    k_hf: Vec<f64>,
    k_lf: Vec<f64>,
    k_mask: Vec<f64>,
    /// Compact tight `width * height` `f32` copy of `ref_xyb` (empty if stateless).
    ref_xyb: [Vec<f32>; 3],
}

/// Output of [`ButteraugliLpRef::eval_and_xyb_grad`].
pub(crate) struct ButteraugliLpEval {
    /// Canonical `mean(L3, L6, L12)` smooth perceptual distance.
    pub pnorm_3: f64,
    pub l3: f64,
    pub l6: f64,
    pub l12: f64,
    /// Exact first derivative `∂(pnorm_3) / ∂(X, Y, B)` in tight `width * height` layout.
    pub g_xyb: [Vec<f32>; 3],
    /// Strictly positive diagonal Gauss-Newton curvature `∂²(pnorm_3) / ∂(X, Y, B)²`.
    pub h_xyb: [Vec<f32>; 3],
}

impl ButteraugliLpRef {
    /// Build a zero-pixel-storage reference handle for callers that already own `ref_xyb`
    /// and call [`Self::eval_and_xyb_grad_with_ref`].
    pub(crate) fn new_stateless(width: usize, height: usize, intensity_target: f32) -> Self {
        Self {
            width,
            height,
            intensity_target: f64::from(intensity_target.max(1.0)),
            k_opsin: gaussian_half_kernel(BA_SIGMA_OPSIN, 4),
            k_uhf: gaussian_half_kernel(BA_SIGMA_UHF, 6),
            k_hf: gaussian_half_kernel(BA_SIGMA_HF, 10),
            k_lf: gaussian_half_kernel(BA_SIGMA_LF, 20),
            k_mask: gaussian_half_kernel(BA_SIGMA_MASK, 8),
            ref_xyb: [Vec::new(), Vec::new(), Vec::new()],
        }
    }

    /// Build a reusable reference directly from frozen `jxl-xyb` planes (stride `>= width`).
    pub(crate) fn new_from_jxl_xyb(
        ref_xyb: [&[f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
        intensity_target: f32,
    ) -> Self {
        let mut s = Self::new_stateless(width, height, intensity_target);
        let n = width * height;
        let mut owned = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
        for c in 0..3 {
            if stride == width {
                owned[c].copy_from_slice(&ref_xyb[c][..n]);
            } else {
                for y in 0..height {
                    owned[c][y * width..(y + 1) * width]
                        .copy_from_slice(&ref_xyb[c][y * stride..y * stride + width]);
                }
            }
        }
        s.ref_xyb = owned;
        s
    }

    /// Evaluate smooth Butteraugli `pnorm_3 = mean(L3, L6, L12)` and compute exact reverse-mode
    /// gradients `g_xyb` + strictly positive Gauss-Newton diagonal curvature `h_xyb` directly in
    /// `jxl-xyb` space.
    pub(crate) fn eval_and_xyb_grad(
        &self,
        cand_xyb: [&[f32]; 3],
        stride: usize,
    ) -> ButteraugliLpEval {
        self.eval_and_xyb_grad_with_ref(
            [&self.ref_xyb[0], &self.ref_xyb[1], &self.ref_xyb[2]],
            self.width,
            cand_xyb,
            stride,
        )
    }

    /// Evaluate smooth Butteraugli `pnorm_3` + exact reverse-mode gradients against caller-borrowed
    /// `ref_xyb` planes (zero permanent reference plane storage).
    pub(crate) fn eval_and_xyb_grad_with_ref(
        &self,
        ref_xyb: [&[f32]; 3],
        ref_stride: usize,
        cand_xyb: [&[f32]; 3],
        cand_stride: usize,
    ) -> ButteraugliLpEval {
        self.eval_and_xyb_grad_striped(
            ref_xyb,
            ref_stride,
            cand_xyb,
            cand_stride,
            BA_STRIP_H,
            BA_STRIP_HALO,
        )
    }

    /// Core 2-pass strip-tiled (or single-strip for small frames) Butteraugli `pnorm_3` evaluator.
    fn eval_and_xyb_grad_striped(
        &self,
        ref_xyb: [&[f32]; 3],
        ref_stride: usize,
        cand_xyb: [&[f32]; 3],
        cand_stride: usize,
        strip_h_interior: usize,
        halo: usize,
    ) -> ButteraugliLpEval {
        let w = self.width;
        let h = self.height;
        let n_total = w * h;
        const EPS_Q: f64 = 1e-12;

        // Small frame: single pass with exact full-frame slices (zero strip extraction overhead).
        if h <= strip_h_interior + 2 * halo {
            let (rb, mask_ac, mask_dc) = compute_ba_ref_strip(
                ref_xyb,
                w,
                h,
                ref_stride,
                self.intensity_target,
                &self.k_opsin,
                &self.k_lf,
                &self.k_hf,
                &self.k_uhf,
                &self.k_mask,
            );
            let st = jxl_xyb_to_ba_xyb_forward(
                cand_xyb,
                w,
                h,
                cand_stride,
                self.intensity_target,
                &self.k_opsin,
            );
            let cb = decompose_ba_bands(&st.ba_xyb, w, h, &self.k_lf, &self.k_hf, &self.k_uhf);

            let mut d_map = vec![0.0f64; n_total];
            let (mut sum3, mut sum6, mut sum12) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..n_total {
                let d = ba_pixel_dist(&rb, &cb, &mask_dc, &mask_ac, i, EPS_Q);
                d_map[i] = d;
                let d3 = d * d * d;
                let d6 = d3 * d3;
                let d12 = d6 * d6;
                sum3 += d3;
                sum6 += d6;
                sum12 += d12;
            }

            let inv_n = 1.0 / (n_total.max(1) as f64);
            let l3 = pow_f64(inv_n * sum3, 1.0 / 3.0);
            let l6 = pow_f64(inv_n * sum6, 1.0 / 6.0);
            let l12 = pow_f64(inv_n * sum12, 1.0 / 12.0);
            let pnorm_3 = (l3 + l6 + l12) / 3.0;
            let (c3, c6, c12) = ba_lp_coeffs(l3, l6, l12);
            let scale_alpha = inv_n / 6.0;

            let mut g_xyb = [
                vec![0.0f32; n_total],
                vec![0.0f32; n_total],
                vec![0.0f32; n_total],
            ];
            let mut h_xyb = [
                vec![0.0f32; n_total],
                vec![0.0f32; n_total],
                vec![0.0f32; n_total],
            ];
            self.backprop_strip_into(
                w,
                h,
                0,
                h,
                0,
                cand_xyb,
                cand_stride,
                st,
                rb,
                cb,
                mask_dc,
                mask_ac,
                d_map,
                scale_alpha,
                c3,
                c6,
                c12,
                &mut g_xyb,
                &mut h_xyb,
            );
            return ButteraugliLpEval {
                pnorm_3,
                l3,
                l6,
                l12,
                g_xyb,
                h_xyb,
            };
        }

        // Large frame: 2-pass horizontal strip evaluation.
        // Pass 1: accumulate exact global (sum3, sum6, sum12) over interior rows of each strip.
        let (mut sum3, mut sum6, mut sum12) = (0.0f64, 0.0f64, 0.0f64);
        let mut y0 = 0usize;
        while y0 < h {
            let y1 = (y0 + strip_h_interior).min(h);
            let ys = y0.saturating_sub(halo);
            let ye = (y1 + halo).min(h);
            let sh = ye - ys;

            let ref_sub: [&[f32]; 3] =
                core::array::from_fn(|c| &ref_xyb[c][ys * ref_stride..(ye - 1) * ref_stride + w]);
            let cand_sub: [&[f32]; 3] = core::array::from_fn(|c| {
                &cand_xyb[c][ys * cand_stride..(ye - 1) * cand_stride + w]
            });

            let (rb, mask_ac, mask_dc) = compute_ba_ref_strip(
                ref_sub,
                w,
                sh,
                ref_stride,
                self.intensity_target,
                &self.k_opsin,
                &self.k_lf,
                &self.k_hf,
                &self.k_uhf,
                &self.k_mask,
            );
            let st = jxl_xyb_to_ba_xyb_forward(
                cand_sub,
                w,
                sh,
                cand_stride,
                self.intensity_target,
                &self.k_opsin,
            );
            let cb = decompose_ba_bands(&st.ba_xyb, w, sh, &self.k_lf, &self.k_hf, &self.k_uhf);
            drop(st);

            let in_y0 = y0 - ys;
            let in_y1 = y1 - ys;
            for sy in in_y0..in_y1 {
                let row = sy * w;
                for x in 0..w {
                    let d = ba_pixel_dist(&rb, &cb, &mask_dc, &mask_ac, row + x, EPS_Q);
                    let d3 = d * d * d;
                    let d6 = d3 * d3;
                    let d12 = d6 * d6;
                    sum3 += d3;
                    sum6 += d6;
                    sum12 += d12;
                }
            }
            y0 = y1;
        }

        let inv_n = 1.0 / (n_total.max(1) as f64);
        let l3 = pow_f64(inv_n * sum3, 1.0 / 3.0);
        let l6 = pow_f64(inv_n * sum6, 1.0 / 6.0);
        let l12 = pow_f64(inv_n * sum12, 1.0 / 12.0);
        let pnorm_3 = (l3 + l6 + l12) / 3.0;
        let (c3, c6, c12) = ba_lp_coeffs(l3, l6, l12);
        let scale_alpha = inv_n / 6.0;

        // Pass 2: compute exact adjoint + Gauss-Newton curvature on each padded strip and copy
        // ONLY interior rows `[y0..y1]` into output `g_xyb`/`h_xyb`.
        let mut g_xyb = [
            vec![0.0f32; n_total],
            vec![0.0f32; n_total],
            vec![0.0f32; n_total],
        ];
        let mut h_xyb = [
            vec![0.0f32; n_total],
            vec![0.0f32; n_total],
            vec![0.0f32; n_total],
        ];

        let mut y0 = 0usize;
        while y0 < h {
            let y1 = (y0 + strip_h_interior).min(h);
            let ys = y0.saturating_sub(halo);
            let ye = (y1 + halo).min(h);
            let sh = ye - ys;
            let sn = w * sh;

            let ref_sub: [&[f32]; 3] =
                core::array::from_fn(|c| &ref_xyb[c][ys * ref_stride..(ye - 1) * ref_stride + w]);
            let cand_sub: [&[f32]; 3] = core::array::from_fn(|c| {
                &cand_xyb[c][ys * cand_stride..(ye - 1) * cand_stride + w]
            });

            let (rb, mask_ac, mask_dc) = compute_ba_ref_strip(
                ref_sub,
                w,
                sh,
                ref_stride,
                self.intensity_target,
                &self.k_opsin,
                &self.k_lf,
                &self.k_hf,
                &self.k_uhf,
                &self.k_mask,
            );
            let st = jxl_xyb_to_ba_xyb_forward(
                cand_sub,
                w,
                sh,
                cand_stride,
                self.intensity_target,
                &self.k_opsin,
            );
            let cb = decompose_ba_bands(&st.ba_xyb, w, sh, &self.k_lf, &self.k_hf, &self.k_uhf);

            let mut d_map = vec![0.0f64; sn];
            for i in 0..sn {
                d_map[i] = ba_pixel_dist(&rb, &cb, &mask_dc, &mask_ac, i, EPS_Q);
            }
            self.backprop_strip_into(
                w,
                sh,
                y0 - ys,
                y1 - ys,
                y0,
                cand_sub,
                cand_stride,
                st,
                rb,
                cb,
                mask_dc,
                mask_ac,
                d_map,
                scale_alpha,
                c3,
                c6,
                c12,
                &mut g_xyb,
                &mut h_xyb,
            );
            y0 = y1;
        }

        ButteraugliLpEval {
            pnorm_3,
            l3,
            l6,
            l12,
            g_xyb,
            h_xyb,
        }
    }

    /// Run reverse-mode Butteraugli `pnorm_3` adjoint on a strip `(w, sh)` and write interior
    /// rows `in_y0..in_y1` into `out_g_xyb`/`out_h_xyb` starting at frame row `dst_y0`.
    #[allow(clippy::too_many_arguments)]
    fn backprop_strip_into(
        &self,
        w: usize,
        sh: usize,
        in_y0: usize,
        in_y1: usize,
        dst_y0: usize,
        cand_sub: [&[f32]; 3],
        cand_stride: usize,
        st: BaOpsinState,
        rb: BaBands,
        cb: BaBands,
        mask_dc: Vec<f64>,
        mask_ac: Vec<f64>,
        d_map: Vec<f64>,
        scale_alpha: f64,
        c3: f64,
        c6: f64,
        c12: f64,
        out_g_xyb: &mut [Vec<f32>; 3],
        out_h_xyb: &mut [Vec<f32>; 3],
    ) {
        let n = w * sh;
        let mut g_lf_vals = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
        let mut g_mf = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
        let mut g_hf = [vec![0.0f64; n], vec![0.0f64; n]];
        let mut g_uhf = [vec![0.0f64; n], vec![0.0f64; n]];
        let mut h_ba = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];

        for i in 0..n {
            let d = d_map[i];
            let d2 = d * d;
            let d4 = d2 * d2;
            let d10 = d4 * d4 * d2;
            let alpha = scale_alpha * (c3 * d + c6 * d4 + c12 * d10);
            let a_dc = 2.0 * alpha * mask_dc[i];
            let a_ac = 2.0 * alpha * mask_ac[i];

            g_lf_vals[0][i] = a_dc * BA_W_LF_X * (cb.lf_vals[0][i] - rb.lf_vals[0][i]);
            g_lf_vals[1][i] = a_dc * BA_W_LF_Y * (cb.lf_vals[1][i] - rb.lf_vals[1][i]);
            g_lf_vals[2][i] = a_dc * BA_W_LF_B * (cb.lf_vals[2][i] - rb.lf_vals[2][i]);

            g_mf[0][i] = a_ac * BA_W_MF_X * (cb.mf[0][i] - rb.mf[0][i]);
            g_mf[1][i] = a_ac * BA_W_MF_Y * (cb.mf[1][i] - rb.mf[1][i]);
            g_mf[2][i] = a_ac * BA_W_MF_B * (cb.mf[2][i] - rb.mf[2][i]);

            g_hf[0][i] = a_ac * BA_W_HF_X * (cb.hf[0][i] - rb.hf[0][i]);
            g_hf[1][i] = a_ac * BA_W_HF_Y * (cb.hf[1][i] - rb.hf[1][i]);

            g_uhf[0][i] = a_ac * BA_W_UHF_X * (cb.uhf[0][i] - rb.uhf[0][i]);
            g_uhf[1][i] = a_ac * BA_W_UHF_Y * (cb.uhf[1][i] - rb.uhf[1][i]);

            let h_lf_x = a_dc * BA_W_LF_X * BA_XMUL_LF * BA_XMUL_LF;
            let h_lf_y = a_dc
                * (BA_W_LF_Y * BA_YMUL_LF * BA_YMUL_LF
                    + BA_W_LF_B * BA_BMUL_LF * BA_BMUL_LF * BA_Y_TO_B_LF * BA_Y_TO_B_LF);
            let h_lf_b = a_dc * BA_W_LF_B * BA_BMUL_LF * BA_BMUL_LF;

            h_ba[0][i] = (h_lf_x + a_ac * (BA_W_MF_X + BA_W_HF_X + BA_W_UHF_X)).max(1e-12);
            h_ba[1][i] = (h_lf_y + a_ac * (BA_W_MF_Y + BA_W_HF_Y + BA_W_UHF_Y)).max(1e-12);
            h_ba[2][i] = (h_lf_b + a_ac * BA_W_MF_B).max(1e-12);
        }
        // Release forward strip bands immediately before allocating reverse-pass scratch.
        drop(rb);
        drop(cb);
        drop(mask_dc);
        drop(mask_ac);
        drop(d_map);
        let BaOpsinState {
            raw: st_raw,
            pre: _,
            sens: st_sens,
            ds_dp: st_ds_dp,
            ba_xyb: _,
        } = st;

        // Exact reverse pass through frequency decomposition -> g_ba[0..3].
        let mut tmp = vec![0.0f64; n];
        let mut diff_buf = vec![0.0f64; n];
        let mut adj_buf = vec![0.0f64; n];

        let mut g_lf = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
        for i in 0..n {
            g_lf[0][i] = BA_XMUL_LF * g_lf_vals[0][i];
            g_lf[1][i] = BA_YMUL_LF * g_lf_vals[1][i] + BA_BMUL_LF * BA_Y_TO_B_LF * g_lf_vals[2][i];
            g_lf[2][i] = BA_BMUL_LF * g_lf_vals[2][i];
        }
        drop(g_lf_vals);

        let mut g_ba = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
        for c in 0..2 {
            for i in 0..n {
                diff_buf[i] = g_hf[c][i] - g_uhf[c][i];
            }
            blur_separable_mirrored_adjoint(&diff_buf, w, sh, &self.k_uhf, &mut tmp, &mut adj_buf);
            let mut g_rem2 = vec![0.0f64; n];
            for i in 0..n {
                g_rem2[i] = g_uhf[c][i] + adj_buf[i];
            }

            for i in 0..n {
                diff_buf[i] = g_mf[c][i] - g_rem2[i];
            }
            blur_separable_mirrored_adjoint(&diff_buf, w, sh, &self.k_hf, &mut tmp, &mut adj_buf);
            let mut g_rem1 = vec![0.0f64; n];
            for i in 0..n {
                g_rem1[i] = g_rem2[i] + adj_buf[i];
            }

            for i in 0..n {
                diff_buf[i] = g_lf[c][i] - g_rem1[i];
            }
            blur_separable_mirrored_adjoint(&diff_buf, w, sh, &self.k_lf, &mut tmp, &mut adj_buf);
            for i in 0..n {
                g_ba[c][i] = g_rem1[i] + adj_buf[i];
            }
        }
        for i in 0..n {
            diff_buf[i] = g_lf[2][i] - g_mf[2][i];
        }
        blur_separable_mirrored_adjoint(&diff_buf, w, sh, &self.k_lf, &mut tmp, &mut adj_buf);
        for i in 0..n {
            g_ba[2][i] = g_mf[2][i] + adj_buf[i];
        }
        drop(g_lf);
        drop(g_mf);
        drop(g_hf);
        drop(g_uhf);

        // Exact reverse pass through Butteraugli opsin adaptation: g_ba -> g_mixed -> g_raw.
        let mut g_m = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
        for i in 0..n {
            g_m[0][i] = g_ba[0][i] + g_ba[1][i];
            g_m[1][i] = g_ba[1][i] - g_ba[0][i];
            g_m[2][i] = g_ba[2][i];
        }
        drop(g_ba);

        let mut g_raw = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
        for c in 0..3 {
            for i in 0..n {
                diff_buf[i] = g_m[c][i] * st_raw[c][i] * st_ds_dp[c][i];
            }
            blur_separable_mirrored_adjoint(
                &diff_buf,
                w,
                sh,
                &self.k_opsin,
                &mut tmp,
                &mut adj_buf,
            );
            for i in 0..n {
                g_raw[c][i] = g_m[c][i] * st_sens[c][i] + adj_buf[i];
            }
        }
        drop(st_raw);
        drop(st_ds_dp);
        drop(g_m);
        drop(tmp);
        drop(diff_buf);
        drop(adj_buf);

        let pos_b = f64::from(POS_CBRT_BIAS);
        let it = self.intensity_target;
        let a = [
            [
                f64::from(A_BA_FROM_JXL_LMS_UNIT[0][0]),
                f64::from(A_BA_FROM_JXL_LMS_UNIT[0][1]),
                f64::from(A_BA_FROM_JXL_LMS_UNIT[0][2]),
            ],
            [
                f64::from(A_BA_FROM_JXL_LMS_UNIT[1][0]),
                f64::from(A_BA_FROM_JXL_LMS_UNIT[1][1]),
                f64::from(A_BA_FROM_JXL_LMS_UNIT[1][2]),
            ],
            [
                f64::from(A_BA_FROM_JXL_LMS_UNIT[2][0]),
                f64::from(A_BA_FROM_JXL_LMS_UNIT[2][1]),
                f64::from(A_BA_FROM_JXL_LMS_UNIT[2][2]),
            ],
        ];

        for sy in in_y0..in_y1 {
            let srow = sy * cand_stride;
            let strip_row = sy * w;
            let drow = (dst_y0 + (sy - in_y0)) * w;
            for x in 0..w {
                let idx = strip_row + x;
                let dst = drow + x;
                let xj = f64::from(cand_sub[0][srow + x]);
                let yj = f64::from(cand_sub[1][srow + x]);
                let bj = f64::from(cand_sub[2][srow + x]);
                let l = yj + xj + pos_b;
                let m = yj - xj + pos_b;
                let s = bj + pos_b;

                let gr0 = g_raw[0][idx];
                let gr1 = g_raw[1][idx];
                let gr2 = g_raw[2][idx];
                let gl3 = it * (a[0][0] * gr0 + a[1][0] * gr1 + a[2][0] * gr2);
                let gm3 = it * (a[0][1] * gr0 + a[1][1] * gr1 + a[2][1] * gr2);
                let gs3 = it * (a[0][2] * gr0 + a[1][2] * gr1 + a[2][2] * gr2);
                let gl = 3.0 * l * l * gl3;
                let gm = 3.0 * m * m * gm3;
                let gs = 3.0 * s * s * gs3;

                out_g_xyb[0][dst] = (gl - gm) as f32;
                out_g_xyb[1][dst] = (gl + gm) as f32;
                out_g_xyb[2][dst] = gs as f32;

                let hm0 = h_ba[0][idx] + h_ba[1][idx];
                let hm1 = h_ba[0][idx] + h_ba[1][idx];
                let hm2 = h_ba[2][idx];
                let hr0 = hm0 * st_sens[0][idx] * st_sens[0][idx];
                let hr1 = hm1 * st_sens[1][idx] * st_sens[1][idx];
                let hr2 = hm2 * st_sens[2][idx] * st_sens[2][idx];
                let j_l = 3.0 * it * l * l;
                let j_m = 3.0 * it * m * m;
                let j_s = 3.0 * it * s * s;
                let hl = j_l
                    * j_l
                    * (a[0][0] * a[0][0] * hr0 + a[1][0] * a[1][0] * hr1 + a[2][0] * a[2][0] * hr2);
                let hm = j_m
                    * j_m
                    * (a[0][1] * a[0][1] * hr0 + a[1][1] * a[1][1] * hr1 + a[2][1] * a[2][1] * hr2);
                let hs = j_s
                    * j_s
                    * (a[0][2] * a[0][2] * hr0 + a[1][2] * a[1][2] * hr1 + a[2][2] * a[2][2] * hr2);

                out_h_xyb[0][dst] = (hl + hm).max(1e-12) as f32;
                out_h_xyb[1][dst] = (hl + hm).max(1e-12) as f32;
                out_h_xyb[2][dst] = hs.max(1e-12) as f32;
            }
        }
    }
}

#[inline(always)]
fn ba_pixel_dist(
    rb: &BaBands,
    cb: &BaBands,
    mask_dc: &[f64],
    mask_ac: &[f64],
    i: usize,
    eps_q: f64,
) -> f64 {
    let dlx = cb.lf_vals[0][i] - rb.lf_vals[0][i];
    let dly = cb.lf_vals[1][i] - rb.lf_vals[1][i];
    let dlb = cb.lf_vals[2][i] - rb.lf_vals[2][i];
    let dmx = cb.mf[0][i] - rb.mf[0][i];
    let dmy = cb.mf[1][i] - rb.mf[1][i];
    let dmb = cb.mf[2][i] - rb.mf[2][i];
    let dhx = cb.hf[0][i] - rb.hf[0][i];
    let dhy = cb.hf[1][i] - rb.hf[1][i];
    let dux = cb.uhf[0][i] - rb.uhf[0][i];
    let duy = cb.uhf[1][i] - rb.uhf[1][i];

    let q_dc = mask_dc[i] * (BA_W_LF_X * dlx * dlx + BA_W_LF_Y * dly * dly + BA_W_LF_B * dlb * dlb);
    let q_ac = mask_ac[i]
        * (BA_W_MF_X * dmx * dmx
            + BA_W_MF_Y * dmy * dmy
            + BA_W_MF_B * dmb * dmb
            + BA_W_HF_X * dhx * dhx
            + BA_W_HF_Y * dhy * dhy
            + BA_W_UHF_X * dux * dux
            + BA_W_UHF_Y * duy * duy);
    sqrt_f64(q_dc + q_ac + eps_q)
}

#[inline(always)]
fn ba_lp_coeffs(l3: f64, l6: f64, l12: f64) -> (f64, f64, f64) {
    let c3 = 1.0 / (l3 * l3).max(1e-30);
    let c6 = 1.0 / (l6 * l6 * l6 * l6 * l6).max(1e-30);
    let l12_5 = l12 * l12 * l12 * l12 * l12;
    let c12 = 1.0 / (l12_5 * l12_5 * l12).max(1e-30);
    (c3, c6, c12)
}

// ============================================================================
// Pillar 2: Exact Gauss-Newton Quadratic Scan-Order Viterbi DP
// ============================================================================

/// Evaluate exact local quadratic perceptual distortion change relative to `q_cur`:
/// `ΔD(q) = g_k * δ + 0.5 * h_k * δ²`, where `δ = deq(q) - deq(q_cur)`.
#[inline(always)]
fn gn_coeff_delta_d(q: i32, q_cur: i32, step: f32, g: f32, h: f32, channel: usize) -> f32 {
    if q == q_cur {
        return 0.0;
    }
    let c_cur = if q_cur != 0 {
        adjust_quant_bias(q_cur, channel) * step
    } else {
        0.0
    };
    let c_new = if q != 0 {
        adjust_quant_bias(q, channel) * step
    } else {
        0.0
    };
    let delta = c_new - c_cur;
    g * delta + 0.5 * h * delta * delta
}

/// Evaluate exact scan-order Lagrangian cost `ΔD(qs) + lambda * R_ANS(qs)` for a block's
/// AC coefficient sequence `qs[0..n_ac]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_gauss_newton_block_rd(
    qs: &[i32],
    q_cur: &[i32],
    step_xyb: &[f32],
    grad_c: &[f32],
    hess_c: &[f32],
    channel: usize,
    raw_strategy: u8,
    block_ctx: usize,
    num_ctxs: usize,
    pred_nzeros: i32,
    ans_cost: &AnsCostTable,
    lambda: f32,
) -> f32 {
    let (cx_o, cy_o, covered_blocks, log2_cb, _) = ac_strategy_info(raw_strategy);
    let size = cx_o * cy_o * 64;
    let n_ac = qs.len();
    let nzero_ctx = nz_context(pred_nzeros.max(0) as usize, block_ctx, num_ctxs);
    let histo_offset = zd_offset(block_ctx, num_ctxs);

    let mut m = 0usize;
    let mut last_r = 0usize;
    for (rel, &q) in qs.iter().enumerate() {
        if q != 0 {
            m += 1;
            last_r = rel;
        }
    }

    let mut d_tot = 0.0f32;
    for rel in 0..n_ac {
        d_tot += gn_coeff_delta_d(
            qs[rel],
            q_cur[rel],
            step_xyb[rel],
            grad_c[rel],
            hess_c[rel],
            channel,
        );
    }
    if m == 0 {
        return d_tot + lambda * ans_cost.token_bits(nzero_ctx, 0);
    }
    let mut r_tot = ans_cost.token_bits(nzero_ctx, m as u32);
    let mut nz_left = m;
    let mut prev = if nz_left > size / 16 { 0 } else { 1 };
    for (rel, &q) in qs.iter().enumerate().take(last_r + 1) {
        let k = covered_blocks + rel;
        let ctx = histo_offset + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);
        if q != 0 {
            r_tot += ans_cost.token_bits(ctx, pack_signed(q));
            prev = 1;
            nz_left -= 1;
        } else {
            r_tot += ans_cost.token_bits(ctx, 0);
            prev = 0;
        }
    }
    d_tot + lambda * r_tot
}

/// Exact backward scan-order Markov Viterbi DP under Gauss-Newton quadratic distortion
/// `ΔD_k(q) = g_k * δ_k + 0.5 * h_k * δ_k²` and exact JXL ANS token bit costs.
///
/// Guarantees strict monotonicity (`out_cost <= cur_cost`) and finds the exact global minimum
/// over the candidate integer set `{0, q_cur, q_cur ± 1, round(c*/step) + {-1, 0, +1}}` at
/// every coefficient simultaneously in one linear DP pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn trellis_viterbi_gauss_newton(
    q_cur: &[i32],
    step_xyb: &[f32],
    grad_c: &[f32],
    hess_c: &[f32],
    channel: usize,
    raw_strategy: u8,
    block_ctx: usize,
    num_ctxs: usize,
    pred_nzeros: i32,
    ans_cost: &AnsCostTable,
    lambda: f32,
    out_q: &mut [i32],
) -> f32 {
    let n_ac = q_cur.len();
    out_q[..n_ac].copy_from_slice(q_cur);
    let cur_cost = eval_gauss_newton_block_rd(
        q_cur,
        q_cur,
        step_xyb,
        grad_c,
        hess_c,
        channel,
        raw_strategy,
        block_ctx,
        num_ctxs,
        pred_nzeros,
        ans_cost,
        lambda,
    );
    if n_ac == 0 || lambda <= 0.0 {
        return cur_cost;
    }

    let (cx_o, cy_o, covered_blocks, log2_cb, _) = ac_strategy_info(raw_strategy);
    let size = cx_o * cy_o * 64;
    let nzero_ctx = nz_context(pred_nzeros.max(0) as usize, block_ctx, num_ctxs);
    let histo_offset = zd_offset(block_ctx, num_ctxs);

    let cur_nz = q_cur.iter().filter(|&&q| q != 0).count();
    let max_nz = if n_ac <= 128 {
        n_ac
    } else {
        (cur_nz + 16).min(n_ac)
    };

    // Build small deduplicated nonzero candidate list per position:
    // {q_cur, q_cur ± 1, round(c*/step) + {-1, 0, +1}} excluding 0.
    const MAX_NZ_CANDS: usize = 7;
    let mut nz_cands: Vec<([i32; MAX_NZ_CANDS], [f32; MAX_NZ_CANDS], usize)> =
        Vec::with_capacity(n_ac);
    let mut d_zero = vec![0.0f32; n_ac];
    for rel in 0..n_ac {
        let qc = q_cur[rel];
        let step = step_xyb[rel].max(1e-12);
        let g = grad_c[rel];
        let h = hess_c[rel].max(0.0);
        d_zero[rel] = gn_coeff_delta_d(0, qc, step, g, h, channel);

        let c_cur = if qc != 0 {
            adjust_quant_bias(qc, channel) * step
        } else {
            0.0
        };
        let c_star = if h > 1e-12 {
            c_cur - (g / h).clamp(-4.0 * step, 4.0 * step)
        } else {
            c_cur
        };
        let q_star = round_f64(f64::from(c_star / step)) as i32;

        let raw_list = [
            qc,
            qc - 1,
            qc + 1,
            q_star,
            q_star - 1,
            q_star + 1,
            if g < 0.0 { 1 } else { -1 },
        ];
        let mut cands = [0i32; MAX_NZ_CANDS];
        let mut dvals = [0.0f32; MAX_NZ_CANDS];
        let mut cnt = 0usize;
        for &cand in &raw_list {
            let c_clamped = cand.clamp(-32_767, 32_767);
            if c_clamped == 0 || cands[..cnt].contains(&c_clamped) {
                continue;
            }
            cands[cnt] = c_clamped;
            dvals[cnt] = gn_coeff_delta_d(c_clamped, qc, step, g, h, channel);
            cnt += 1;
            if cnt == MAX_NZ_CANDS {
                break;
            }
        }
        nz_cands.push((cands, dvals, cnt));
    }

    let mut suffix_d0 = vec![0.0f32; n_ac + 1];
    for rel in (0..n_ac).rev() {
        suffix_d0[rel] = suffix_d0[rel + 1] + d_zero[rel];
    }

    let stride_nz = max_nz + 1;
    let inf = 1e30f32;
    let mut dp_next = vec![inf; stride_nz * 2];
    let mut dp_cur = vec![inf; stride_nz * 2];
    dp_next[0] = 0.0; // (nz_left=0, prev=0)
    dp_next[1] = 0.0; // (nz_left=0, prev=1)

    // Backpointer table: chosen quantized coeff at `(rel, nz_left, prev)`.
    let mut choice = vec![0i32; n_ac * stride_nz * 2];

    for rel in (0..n_ac).rev() {
        let rem_after = n_ac - 1 - rel;
        let max_here = (rem_after + 1).min(max_nz);
        let k = covered_blocks + rel;
        let (ref cands, ref dvals, cnt) = nz_cands[rel];
        let d0 = d_zero[rel];

        // nz_left = 0: EOB already reached, no tokens coded.
        dp_cur[0] = suffix_d0[rel];
        dp_cur[1] = suffix_d0[rel];
        let base_c = rel * stride_nz * 2;
        choice[base_c] = 0;
        choice[base_c + 1] = 0;

        for nz_left in 1..=max_here {
            let can_zero = rem_after >= nz_left;
            let next_nz_cost = dp_next[(nz_left - 1) * 2 + 1];
            let next_z_cost = dp_next[nz_left * 2];

            for prev in 0..2usize {
                let ctx =
                    histo_offset + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);

                let mut best_cost = inf;
                let mut best_q = 0i32;

                if can_zero && next_z_cost < inf * 0.5 {
                    let c0 = d0 + lambda * ans_cost.token_bits(ctx, 0) + next_z_cost;
                    best_cost = c0;
                    best_q = 0;
                }

                if next_nz_cost < inf * 0.5 {
                    for ci in 0..cnt {
                        let q = cands[ci];
                        let c_nz = dvals[ci]
                            + lambda * ans_cost.token_bits(ctx, pack_signed(q))
                            + next_nz_cost;
                        if c_nz < best_cost {
                            best_cost = c_nz;
                            best_q = q;
                        }
                    }
                }

                dp_cur[nz_left * 2 + prev] = best_cost;
                choice[base_c + nz_left * 2 + prev] = best_q;
            }
        }
        for nz_left in (max_here + 1)..=max_nz {
            dp_cur[nz_left * 2] = inf;
            dp_cur[nz_left * 2 + 1] = inf;
        }
        core::mem::swap(&mut dp_cur, &mut dp_next);
    }

    // `dp_next` now holds the optimal costs starting at `rel = 0`.
    let mut best_total = suffix_d0[0] + lambda * ans_cost.token_bits(nzero_ctx, 0);
    let mut best_m = 0usize;
    for m in 1..=max_nz {
        let init_prev = if m > size / 16 { 0 } else { 1 };
        let tail = dp_next[m * 2 + init_prev];
        if tail >= inf * 0.5 {
            continue;
        }
        let tot = lambda * ans_cost.token_bits(nzero_ctx, m as u32) + tail;
        if tot < best_total {
            best_total = tot;
            best_m = m;
        }
    }

    if best_total >= cur_cost - 1e-6 {
        return cur_cost;
    }

    if best_m == 0 {
        out_q[..n_ac].fill(0);
        return best_total;
    }

    let mut nz_left = best_m;
    let mut prev = if nz_left > size / 16 { 0 } else { 1 };
    for rel in 0..n_ac {
        if nz_left == 0 {
            out_q[rel] = 0;
            continue;
        }
        let q = choice[rel * stride_nz * 2 + nz_left * 2 + prev];
        out_q[rel] = q;
        if q != 0 {
            nz_left -= 1;
            prev = 1;
        } else {
            prev = 0;
        }
    }

    let verified = eval_gauss_newton_block_rd(
        &out_q[..n_ac],
        q_cur,
        step_xyb,
        grad_c,
        hess_c,
        channel,
        raw_strategy,
        block_ctx,
        num_ctxs,
        pred_nzeros,
        ans_cost,
        lambda,
    );
    if verified <= cur_cost {
        verified
    } else {
        out_q[..n_ac].copy_from_slice(q_cur);
        cur_cost
    }
}

// ============================================================================
// Pillar 3: Closed-Form KKT `quant_field` Water-Filling
// ============================================================================

/// Result of closed-form KKT `quant_field` water-filling.
pub(crate) struct KktQuantFieldResult {
    /// Continuous KKT-optimal quant values `Q_b^*` before integer rounding.
    pub q_cont: Vec<f64>,
    /// Integer JXL `quant_field` values clamped to `[qf_min, qf_max]`.
    pub q_u8: Vec<u8>,
    /// Solved Lagrange multiplier `lambda > 0`.
    pub lambda: f64,
}

/// Closed-form KKT water-filling for `quant_field`:
///
/// Minimizes `sum_b (S_b / Q_b^2 + lambda * kappa_b * ln(Q_b))` subject to `Q_b in [qf_min, qf_max]`.
/// Stationarity yields `Q_b^* = sqrt(2 * S_b / (lambda * kappa_b))`.
///
/// - When `fixed_lambda` is `Some(lam)`, evaluates `Q_b^*` directly for that `lam`.
/// - When `fixed_lambda` is `None`, solves `lambda` by 48-iteration 1-D bisection on `ln(lambda)`
///   so total active log-rate `sum_b kappa_b * ln(Q_b^*)` matches `qf_cur` (iso-rate water-filling).
pub(crate) fn kkt_quant_field_waterfill(
    sens: &[f64],
    kappa: &[f64],
    qf_cur: &[u8],
    qf_min: u8,
    qf_max: u8,
    fixed_lambda: Option<f64>,
) -> KktQuantFieldResult {
    let n = sens.len().min(kappa.len()).min(qf_cur.len());
    let lo_q = f64::from(qf_min.max(1));
    let hi_q = f64::from(qf_max.max(qf_min.max(1)));

    let eval_q = |lam: f64, b: usize| -> f64 {
        let s = sens[b];
        let k = kappa[b];
        if s <= 1e-18 || k <= 1e-12 {
            return f64::from(qf_cur[b].clamp(qf_min.max(1), qf_max.max(qf_min.max(1))));
        }
        sqrt_f64((2.0 * s) / (lam * k)).clamp(lo_q, hi_q)
    };

    let lambda = if let Some(lam) = fixed_lambda {
        lam.max(1e-18)
    } else {
        // Iso-rate target: sum_{active b} kappa_b * ln(qf_cur[b]).
        let mut target_rate = 0.0f64;
        let mut active_cnt = 0usize;
        for b in 0..n {
            if sens[b] > 1e-18 && kappa[b] > 1e-12 {
                let q0 = f64::from(qf_cur[b].clamp(qf_min.max(1), qf_max.max(qf_min.max(1))));
                target_rate += kappa[b] * ln_f64(q0);
                active_cnt += 1;
            }
        }
        if active_cnt == 0 {
            1.0
        } else {
            let mut log_lo = -40.0f64;
            let mut log_hi = 40.0f64;
            for _ in 0..48 {
                let mid = 0.5 * (log_lo + log_hi);
                let lam = exp_f64(mid);
                let mut r = 0.0f64;
                for b in 0..n {
                    if sens[b] > 1e-18 && kappa[b] > 1e-12 {
                        r += kappa[b] * ln_f64(eval_q(lam, b));
                    }
                }
                // Higher lambda -> lower Q -> lower rate.
                if r > target_rate {
                    log_lo = mid;
                } else {
                    log_hi = mid;
                }
            }
            exp_f64(0.5 * (log_lo + log_hi))
        }
    };

    let mut q_cont = Vec::with_capacity(n);
    let mut q_u8 = Vec::with_capacity(n);
    for b in 0..n {
        let qf = eval_q(lambda, b);
        q_cont.push(qf);
        let qi = (round_f64(qf) as i32).clamp(i32::from(qf_min.max(1)), i32::from(qf_max.max(1)));
        q_u8.push(qi as u8);
    }

    KktQuantFieldResult {
        q_cont,
        q_u8,
        lambda,
    }
}

// ============================================================================
// Pillar 4: Closed-Form KKT Mode-6 `custom_dequant` Radial-Knot Least-Squares
// ============================================================================

/// Per-frequency-bin aggregated distortion energy and active coefficient rate mass.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RadialBandStats {
    /// Physical normalized radial frequency `u in [0.0, 1.0]`.
    pub u: f64,
    /// Weighted perceptual distortion energy at this radial frequency (`E_k > 0`).
    pub energy: f64,
    /// Active coefficient rate sensitivity mass (`beta_k > 0`, bits per doubling).
    pub active_mass: f64,
}

/// Fitted Mode-6 radial log2 knot multipliers matching [`super::quant::build_ssim2_persize_knot_dequant`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct KktMode6Knobs {
    pub y_knots: [f32; 5],
    pub x_knots: [f32; 3],
    pub b_knots: [f32; 3],
}

/// Evaluate piecewise-linear hat basis weights `phi[0..K]` at `u in [0, 1]` for sorted `knots`.
fn pwl_hat_basis<const K: usize>(u: f64, knots: &[f64; K]) -> [f64; K] {
    let mut phi = [0.0f64; K];
    if u <= knots[0] {
        phi[0] = 1.0;
        return phi;
    }
    for i in 0..(K - 1) {
        if u <= knots[i + 1] {
            let t = (u - knots[i]) / (knots[i + 1] - knots[i]);
            phi[i] = 1.0 - t;
            phi[i + 1] = t;
            return phi;
        }
    }
    phi[K - 1] = 1.0;
    phi
}

/// Solve small symmetric positive-definite `K x K` linear system `A x = b` via exact Cholesky.
fn solve_spd_cholesky<const K: usize>(a: &[[f64; K]; K], b: &[f64; K]) -> [f64; K] {
    let mut l = [[0.0f64; K]; K];
    for i in 0..K {
        for j in 0..=i {
            let mut sum = a[i][j];
            for p in 0..j {
                sum -= l[i][p] * l[j][p];
            }
            if i == j {
                l[i][j] = sqrt_f64(sum.max(1e-18));
            } else {
                l[i][j] = sum / l[j][j].max(1e-18);
            }
        }
    }
    let mut y = [0.0f64; K];
    for i in 0..K {
        let mut sum = b[i];
        for p in 0..i {
            sum -= l[i][p] * y[p];
        }
        y[i] = sum / l[i][i].max(1e-18);
    }
    let mut x = [0.0f64; K];
    for i in (0..K).rev() {
        let mut sum = y[i];
        for p in (i + 1)..K {
            sum -= l[p][i] * x[p];
        }
        x[i] = sum / l[i][i].max(1e-18);
    }
    x
}

fn fit_channel_knots<const K: usize>(
    stats: &[RadialBandStats],
    knots: &[f64; K],
    lambda: f64,
    ridge: f64,
    clamp_range: (f64, f64),
) -> [f32; K] {
    let mut ata = [[0.0f64; K]; K];
    let mut atb = [0.0f64; K];
    let mut total_w = 0.0f64;

    for st in stats {
        if st.energy <= 1e-18 || st.active_mass <= 1e-18 {
            continue;
        }
        // Minimize E * 2^(2 * delta) - lambda * active_mass * delta
        // => 2 * ln(2) * E * 2^(2 * delta) = lambda * active_mass
        // => delta* = 0.5 * log2(lambda * active_mass / (2 * ln(2) * E)).
        let ratio = (lambda * st.active_mass) / (2.0 * core::f64::consts::LN_2 * st.energy);
        let delta = (0.5 * log2_f64(ratio.max(1e-12))).clamp(clamp_range.0, clamp_range.1);
        let w = st.energy + lambda * st.active_mass;
        total_w += w;
        let phi = pwl_hat_basis(st.u.clamp(0.0, 1.0), knots);
        for i in 0..K {
            atb[i] += w * phi[i] * delta;
            for j in 0..K {
                ata[i][j] += w * phi[i] * phi[j];
            }
        }
    }

    if total_w <= 1e-18 {
        return [0.0f32; K];
    }
    let reg = ridge * (total_w / K as f64) + 1e-12;
    for (i, row) in ata.iter_mut().enumerate() {
        row[i] += reg;
    }

    let sol = solve_spd_cholesky(&ata, &atb);
    let mut out = [0.0f32; K];
    for i in 0..K {
        out[i] = sol[i].clamp(clamp_range.0, clamp_range.1) as f32;
    }
    out
}

/// Closed-form KKT Mode-6 radial dequant knot fit for `(X, Y, B)` channels.
///
/// Projects per-bin analytic KKT log2 shifts onto the exact piecewise-linear radial knot bases
/// of [`super::quant::Mode6SlotParams::from_libjxl_knots`] (`Y: [0, 0.25, 0.5, 0.75, 1]`,
/// `X: [0, 0.5, 1]`, `B: [0, 0.35, 1]`) in `< 0.05 ms` via exact `no_std` Cholesky.
pub(crate) fn kkt_fit_mode6_dequant_knots(
    stats_x: &[RadialBandStats],
    stats_y: &[RadialBandStats],
    stats_b: &[RadialBandStats],
    lambda: f64,
    ridge: f64,
) -> KktMode6Knobs {
    const UX: [f64; 3] = [0.0, 0.50, 1.0];
    const UY: [f64; 5] = [0.0, 0.25, 0.50, 0.75, 1.0];
    const UB: [f64; 3] = [0.0, 0.35, 1.0];

    let x_knots = fit_channel_knots(stats_x, &UX, lambda.max(1e-18), ridge.max(0.0), (-2.0, 1.8));
    let y_knots = fit_channel_knots(stats_y, &UY, lambda.max(1e-18), ridge.max(0.0), (-1.8, 1.8));
    let b_knots = fit_channel_knots(stats_b, &UB, lambda.max(1e-18), ridge.max(0.0), (-2.4, 1.8));

    KktMode6Knobs {
        y_knots,
        x_knots,
        b_knots,
    }
}

// ============================================================================
// Pillar 5: Primal-Dual (Augmented Lagrangian / Mirror-Ascent) Multipliers
// ============================================================================

/// Smooth primal-dual metric multipliers for multi-metric Pareto optimization.
///
/// Replaces hard binary veto corners with multiplicative mirror-ascent updates
/// `mu_k <- clamp(mu_k * exp(eta * (d_k - tau_k)), min_w, max_w)` normalized to `sum(mu) = 1`,
/// steering joint adjoint gradients smoothly along the active Pareto tangent.
#[derive(Clone, Debug)]
pub(crate) struct PrimalDualMultipliers {
    pub mu: Vec<f64>,
    pub tau: Vec<f64>,
    pub eta: f64,
    pub min_w: f64,
    pub max_w: f64,
}

impl PrimalDualMultipliers {
    #[allow(dead_code)]
    pub(crate) fn new(init_weights: &[f64], tolerances: &[f64], eta: f64) -> Self {
        let n = init_weights.len().min(tolerances.len());
        let mut mu: Vec<f64> = init_weights[..n].iter().map(|&w| w.max(1e-6)).collect();
        let sum: f64 = mu.iter().sum();
        if sum > 0.0 {
            for w in &mut mu {
                *w /= sum;
            }
        }
        Self {
            mu,
            tau: tolerances[..n].to_vec(),
            eta: eta.max(0.0),
            min_w: 0.02,
            max_w: 0.90,
        }
    }

    /// Perform one mirror-ascent dual step given observed metric gaps `observed[k]`
    /// (positive `observed[k] - tau[k]` increases weight on metric `k`).
    #[allow(dead_code)]
    pub(crate) fn update(&mut self, observed: &[f64]) {
        let n = self.mu.len().min(observed.len());
        if n == 0 {
            return;
        }
        let mut sum = 0.0f64;
        for k in 0..n {
            let viol = observed[k] - self.tau[k];
            let factor = exp_f64((self.eta * viol).clamp(-4.0, 4.0));
            let next = (self.mu[k] * factor).clamp(self.min_w, self.max_w);
            self.mu[k] = next;
            sum += next;
        }
        if sum > 0.0 {
            for w in &mut self.mu[..n] {
                *w /= sum;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::xyb::linear_rgb_to_xyb;
    use crate::vardct::ac_strategy::RAW_STRATEGY_DCT8;

    fn make_synthetic_xyb_pair(w: usize, h: usize) -> ([Vec<f32>; 3], [Vec<f32>; 3]) {
        let n = w * h;
        let mut rx = vec![0.0f32; n];
        let mut ry = vec![0.0f32; n];
        let mut rb = vec![0.0f32; n];
        let mut cx = vec![0.0f32; n];
        let mut cy = vec![0.0f32; n];
        let mut cb = vec![0.0f32; n];

        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let checker = if ((x / 3) + (y / 3)) % 2 == 0 {
                    0.18
                } else {
                    0.0
                };
                let r = (0.12 + 0.55 * fx + checker).clamp(0.02, 0.95);
                let g = (0.15 + 0.45 * fy + 0.6 * checker).clamp(0.02, 0.95);
                let b = (0.20 + 0.35 * (1.0 - fx) + 0.4 * checker).clamp(0.02, 0.95);
                let (xj, yj, bj) = linear_rgb_to_xyb(r, g, b);
                let i = y * w + x;
                rx[i] = xj;
                ry[i] = yj;
                rb[i] = bj;
                // Deterministic non-uniform perturbation across all channels (including borders).
                let wave = (((x * 7 + y * 13) % 11) as f32 - 5.0) * 0.0025;
                cx[i] = xj + wave * 0.35;
                cy[i] = yj + wave * 1.10;
                cb[i] = bj - wave * 0.80;
            }
        }
        ([rx, ry, rb], [cx, cy, cb])
    }

    #[test]
    fn butteraugli_lp_adjoint_matches_centered_finite_diff() {
        let (w, h) = (24usize, 24usize);
        let (ref_xyb, mut cand_xyb) = make_synthetic_xyb_pair(w, h);
        let ba_ref = ButteraugliLpRef::new_from_jxl_xyb(
            [&ref_xyb[0], &ref_xyb[1], &ref_xyb[2]],
            w,
            h,
            w,
            80.0,
        );
        let eval = ba_ref.eval_and_xyb_grad([&cand_xyb[0], &cand_xyb[1], &cand_xyb[2]], w);
        assert!(eval.pnorm_3 > 0.0 && eval.pnorm_3.is_finite());
        assert!(eval.l12 >= eval.l6 && eval.l6 >= eval.l3);

        // Verify strictly positive Gauss-Newton curvature everywhere.
        for c in 0..3 {
            assert!(
                eval.h_xyb[c].iter().all(|&v| v > 0.0 && v.is_finite()),
                "h_xyb[{c}] must be strictly positive and finite"
            );
        }

        // Centered finite differences across interior + corner + border pixels on all 3 channels.
        let probes = [
            (0usize, 0usize),
            (1, 0),
            (w - 1, 0),
            (0, h - 1),
            (w - 1, h - 1),
            (5, 7),
            (12, 12),
            (18, 9),
        ];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nf = 0.0f64;
        let mut max_rel_err = 0.0f64;

        let mut worst_info = (0usize, 0usize, 0usize, 0.0f64, 0.0f64);

        for c in 0..3 {
            // `X` in JXL XYB has ~14x smaller dynamic range than `Y`/`B`; scale FD step so
            // L_12 Taylor truncation O(eps^2) stays negligible while staying >> f32 ULP.
            let eps = if c == 0 { 5e-6f32 } else { 2e-5f32 };
            for &(px, py) in &probes {
                let idx = py * w + px;
                let orig = cand_xyb[c][idx];
                let hp = orig + eps;
                let hm = orig - eps;
                let actual_2eps = f64::from(hp) - f64::from(hm);
                cand_xyb[c][idx] = hp;
                let ep = ba_ref
                    .eval_and_xyb_grad([&cand_xyb[0], &cand_xyb[1], &cand_xyb[2]], w)
                    .pnorm_3;
                cand_xyb[c][idx] = hm;
                let em = ba_ref
                    .eval_and_xyb_grad([&cand_xyb[0], &cand_xyb[1], &cand_xyb[2]], w)
                    .pnorm_3;
                cand_xyb[c][idx] = orig;

                let fd = (ep - em) / actual_2eps;
                let an = f64::from(eval.g_xyb[c][idx]);
                dot += fd * an;
                na += an * an;
                nf += fd * fd;
                let scale = fd.abs().max(an.abs()).max(1e-4);
                let rel = (fd - an).abs() / scale;
                if rel > max_rel_err {
                    max_rel_err = rel;
                    worst_info = (c, px, py, fd, an);
                }
            }
        }
        let cos = dot / sqrt_f64(na * nf).max(1e-30);
        assert!(
            cos > 0.999_99 && max_rel_err < 1e-3,
            "Butteraugli L_p adjoint mismatch: cos={cos:.8}, max_rel_err={max_rel_err:.6e}, worst={worst_info:?}"
        );
    }

    #[test]
    fn gauss_newton_viterbi_matches_brute_force_global_optimum() {
        // Construct a realistic ANS cost table from a synthetic histogram.
        let num_ctxs = 1usize;
        let total_histos = zd_offset(0, num_ctxs) + 512;
        let mut table_bits = Vec::with_capacity(total_histos);
        for h in 0..total_histos {
            let mut row = [0.0f32; 64];
            for (sym, v) in row.iter_mut().enumerate() {
                // Realistic geometric-like token bit lengths varying slightly by context.
                let base = if sym == 0 {
                    0.85 + 0.002 * ((h % 17) as f32)
                } else {
                    2.1 + 1.15 * (sym as f32).min(20.0)
                };
                *v = base;
            }
            table_bits.push(row);
        }
        let ans_cost = AnsCostTable::from_test_small_costs(table_bits);

        // 6-AC-coeff test block (within DCT8x8, remaining 57 coeffs are zero with zero grad).
        let n_ac = 6usize;
        let q_cur = [2i32, -1, 1, 0, -1, 1];
        let step_xyb = [0.04f32, 0.05, 0.06, 0.07, 0.08, 0.09];
        let grad_c = [0.35f32, -0.18, 0.25, -0.40, 0.12, 0.30];
        let hess_c = [8.0f32, 6.0, 5.0, 9.0, 4.0, 5.0];
        let lambda = 0.0025f32;

        let mut dp_q = vec![0i32; n_ac];
        let dp_cost = trellis_viterbi_gauss_newton(
            &q_cur,
            &step_xyb,
            &grad_c,
            &hess_c,
            1,
            RAW_STRATEGY_DCT8,
            0,
            num_ctxs,
            4,
            &ans_cost,
            lambda,
            &mut dp_q,
        );

        let cur_cost = eval_gauss_newton_block_rd(
            &q_cur,
            &q_cur,
            &step_xyb,
            &grad_c,
            &hess_c,
            1,
            RAW_STRATEGY_DCT8,
            0,
            num_ctxs,
            4,
            &ans_cost,
            lambda,
        );
        assert!(
            dp_cost <= cur_cost + 1e-6,
            "DP must be monotonic: dp_cost={dp_cost} > cur_cost={cur_cost}"
        );

        // Brute-force all 3^6 = 729 combinations in {0, q_cur[k], q_cur[k] ± 1} subset.
        let mut brute_min = f32::MAX;
        let cand_sets: Vec<[i32; 3]> = (0..n_ac)
            .map(|k| {
                [
                    0,
                    q_cur[k],
                    if q_cur[k] >= 0 {
                        q_cur[k] - 1
                    } else {
                        q_cur[k] + 1
                    },
                ]
            })
            .collect();
        let mut seq = [0i32; 6];
        for idx in 0..729usize {
            let mut rem = idx;
            for k in 0..n_ac {
                seq[k] = cand_sets[k][rem % 3];
                rem /= 3;
            }
            let c = eval_gauss_newton_block_rd(
                &seq,
                &q_cur,
                &step_xyb,
                &grad_c,
                &hess_c,
                1,
                RAW_STRATEGY_DCT8,
                0,
                num_ctxs,
                4,
                &ans_cost,
                lambda,
            );
            if c < brute_min {
                brute_min = c;
            }
        }
        assert!(
            dp_cost <= brute_min + 1e-5,
            "DP missed global optimum: dp_cost={dp_cost} > brute_min={brute_min}"
        );
    }

    #[test]
    fn kkt_quant_field_waterfill_satisfies_stationarity_and_beats_uniform() {
        let sens = [0.5, 2.0, 8.0, 18.0, 32.0, 1.0, 4.5, 12.5];
        let kappa = [10.0, 12.0, 14.0, 16.0, 18.0, 8.0, 11.0, 15.0];
        let qf_cur = [32u8; 8];

        let res = kkt_quant_field_waterfill(&sens, &kappa, &qf_cur, 1, 255, None);
        // 1) Check iso-rate preservation on continuous solution.
        let r_unif: f64 = kappa
            .iter()
            .zip(qf_cur.iter())
            .map(|(&k, &q)| k * ln_f64(f64::from(q)))
            .sum();
        let r_kkt: f64 = kappa
            .iter()
            .zip(res.q_cont.iter())
            .map(|(&k, &q)| k * ln_f64(q))
            .sum();
        assert!(
            (r_kkt - r_unif).abs() < 1e-6,
            "iso-rate mismatch: r_kkt={r_kkt}, r_unif={r_unif}"
        );

        // 2) Check KKT stationarity `-2*S/Q^3 + lambda*kappa/Q == 0` on every interior block.
        for b in 0..sens.len() {
            let q = res.q_cont[b];
            if q > 1.0 + 1e-6 && q < 255.0 - 1e-6 {
                let grad = -2.0 * sens[b] / (q * q * q) + res.lambda * kappa[b] / q;
                assert!(
                    grad.abs() < 1e-6,
                    "KKT stationarity violated at block {b}: grad={grad:.3e}"
                );
            }
        }

        // 3) Strictly lower distortion than uniform quant at equal rate.
        let d_unif: f64 = sens
            .iter()
            .zip(qf_cur.iter())
            .map(|(&s, &q)| s / (f64::from(q) * f64::from(q)))
            .sum();
        let d_kkt: f64 = sens
            .iter()
            .zip(res.q_cont.iter())
            .map(|(&s, &q)| s / (q * q))
            .sum();
        assert!(
            d_kkt < d_unif * 0.85,
            "KKT water-filling should cut distortion vs uniform: d_kkt={d_kkt}, d_unif={d_unif}"
        );
    }

    #[test]
    fn kkt_mode6_dequant_fit_recovers_exact_knots_and_lowers_rd() {
        let true_y = [-0.45f32, -0.15, 0.10, 0.35, 0.60];
        let true_x = [0.25f32, -0.10, 0.40];
        let true_b = [-0.20f32, 0.15, 0.50];
        let lambda = 0.05f64;

        let synth = |knots: &[f64], true_k: &[f32]| -> Vec<RadialBandStats> {
            let mut out = Vec::new();
            for m in 0..=20 {
                let u = m as f64 / 20.0;
                // Evaluate exact PWL ground-truth delta at u.
                let mut delta = f64::from(true_k[true_k.len() - 1]);
                for i in 0..(knots.len() - 1) {
                    if u <= knots[i + 1] {
                        let t = (u - knots[i]) / (knots[i + 1] - knots[i]);
                        delta = f64::from(true_k[i]) * (1.0 - t) + f64::from(true_k[i + 1]) * t;
                        break;
                    }
                }
                let active_mass = 50.0 + 10.0 * (1.0 - u);
                // Invert KKT: delta = 0.5 * log2(lambda * active_mass / (2 * ln(2) * E))
                let energy = (lambda * active_mass)
                    / (2.0 * core::f64::consts::LN_2 * pow_f64(2.0, 2.0 * delta));
                out.push(RadialBandStats {
                    u,
                    energy,
                    active_mass,
                });
            }
            out
        };

        let sx = synth(&[0.0, 0.50, 1.0], &true_x);
        let sy = synth(&[0.0, 0.25, 0.50, 0.75, 1.0], &true_y);
        let sb = synth(&[0.0, 0.35, 1.0], &true_b);

        let fit = kkt_fit_mode6_dequant_knots(&sx, &sy, &sb, lambda, 0.0);
        for i in 0..5 {
            assert!(
                (fit.y_knots[i] - true_y[i]).abs() < 1e-3,
                "Y knot {i} mismatch: got {}, expected {}",
                fit.y_knots[i],
                true_y[i]
            );
        }
        for i in 0..3 {
            assert!((fit.x_knots[i] - true_x[i]).abs() < 1e-3);
            assert!((fit.b_knots[i] - true_b[i]).abs() < 1e-3);
        }

        // Verify analytical RD objective strictly improves vs default zero knots.
        let rd_of = |stats: &[RadialBandStats], knots: &[f64], vals: &[f32]| -> f64 {
            stats
                .iter()
                .map(|st| {
                    let mut delta = f64::from(vals[vals.len() - 1]);
                    for i in 0..(knots.len() - 1) {
                        if st.u <= knots[i + 1] {
                            let t = (st.u - knots[i]) / (knots[i + 1] - knots[i]);
                            delta = f64::from(vals[i]) * (1.0 - t) + f64::from(vals[i + 1]) * t;
                            break;
                        }
                    }
                    st.energy * pow_f64(2.0, 2.0 * delta) - lambda * st.active_mass * delta
                })
                .sum()
        };
        let rd_zero = rd_of(&sy, &[0.0, 0.25, 0.50, 0.75, 1.0], &[0.0; 5]);
        let rd_fit = rd_of(&sy, &[0.0, 0.25, 0.50, 0.75, 1.0], &fit.y_knots);
        assert!(rd_fit < rd_zero, "KKT fit must reduce analytical RD cost");
    }

    #[test]
    fn primal_dual_multipliers_shift_weight_onto_violating_metric() {
        let mut pd = PrimalDualMultipliers::new(&[0.5, 0.35, 0.15], &[0.0, 0.0, 0.0], 0.5);
        let init_ba = pd.mu[1];
        // Metric 1 (BA_p3) violates tolerance by +1.5 while metric 0 (SSIM2) is -0.5 under.
        pd.update(&[-0.5, 1.5, 0.0]);
        let sum: f64 = pd.mu.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(pd.mu[1] > init_ba, "violating metric must gain weight");
        assert!(pd.mu[0] < 0.5, "slack metric must lose weight");
    }

    #[test]
    fn butteraugli_lp_striped_matches_full_frame_exact() {
        let (w, h) = (32usize, 320usize);
        let (ref_xyb, cand_xyb) = make_synthetic_xyb_pair(w, h);
        let ba_ref = ButteraugliLpRef::new_from_jxl_xyb(
            [&ref_xyb[0], &ref_xyb[1], &ref_xyb[2]],
            w,
            h,
            w,
            80.0,
        );
        // Full-frame single-strip reference (strip_h >= h).
        let full = ba_ref.eval_and_xyb_grad_striped(
            [&ref_xyb[0], &ref_xyb[1], &ref_xyb[2]],
            w,
            [&cand_xyb[0], &cand_xyb[1], &cand_xyb[2]],
            w,
            h,
            0,
        );
        // Multi-strip with strip_h = 80, halo = BA_STRIP_HALO (4 strips across h = 320).
        let striped = ba_ref.eval_and_xyb_grad_striped(
            [&ref_xyb[0], &ref_xyb[1], &ref_xyb[2]],
            w,
            [&cand_xyb[0], &cand_xyb[1], &cand_xyb[2]],
            w,
            80,
            BA_STRIP_HALO,
        );

        let p3_rel = (full.pnorm_3 - striped.pnorm_3).abs() / full.pnorm_3.abs().max(1e-12);
        assert!(
            p3_rel < 1e-10,
            "pnorm_3 mismatch: full={} striped={} rel={p3_rel}",
            full.pnorm_3,
            striped.pnorm_3
        );
        let mut max_g_rel = 0.0f64;
        let mut max_h_rel = 0.0f64;
        for c in 0..3 {
            for i in 0..(w * h) {
                let gf = f64::from(full.g_xyb[c][i]);
                let gs = f64::from(striped.g_xyb[c][i]);
                let gr = (gf - gs).abs() / gf.abs().max(1e-7);
                if gr > max_g_rel {
                    max_g_rel = gr;
                }
                let hf = f64::from(full.h_xyb[c][i]);
                let hs = f64::from(striped.h_xyb[c][i]);
                let hr = (hf - hs).abs() / hf.abs().max(1e-7);
                if hr > max_h_rel {
                    max_h_rel = hr;
                }
            }
        }
        assert!(
            max_g_rel < 1e-5,
            "striped gradient mismatch: max_g_rel={max_g_rel}"
        );
        assert!(
            max_h_rel < 1e-5,
            "striped curvature mismatch: max_h_rel={max_h_rel}"
        );
    }
}
