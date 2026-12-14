// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Exact `no_std` algebraic bridges from frozen ISO/IEC 18181-1 JPEG XL XYB
//! (`X = 0.5*(L-M)`, `Y = 0.5*(L+M)`, `B = S`) directly into perceptual metric
//! domains, avoiding redundant `cbrt` and `sRGB` roundtrips inside encoder RDO loops.
//!
//! # Color-Space Divergence Summary
//!
//! Perceptual metrics do **not** share one generic XYB definition:
//!
//! 1. **`fast-ssim2` positive XYB:** shares the exact JXL opsin absorbance matrix and
//!    cube-root bias (`0.0037930734`). Converting from `jxl-xyb` is an **exact 3-op affine map**
//!    with zero `cbrt` (`X_s2 = 14*X + 0.42`, `Y_s2 = Y + 0.01`, `B_s2 = (B - Y) + 0.55`).
//! 2. **`zensim` positive XYB:** shares the exact JXL opsin matrix and bias, but omits
//!    `-cbrt(bias)` on the `B` channel (`zensim/src/color.rs`), shifting `B` by `+0.15595420054`
//!    relative to `fast-ssim2`. Still an **exact 3-op affine map** with zero `cbrt`.
//! 3. **`butteraugli` / `margarine` opsin dynamics:** uses a *different* opsin absorbance matrix
//!    `M_ba`, `intensity_target = 80.0` nits, and a **spatial** `sigma = 1.2` Gaussian blur for
//!    local Weber-law adaptation (`vals[c] = raw[c] * gamma(blur(raw)[c]) / blur(raw)[c]`).
//!    Dropping the `sigma = 1.2` blur via a pointwise polynomial fails by `82%..1000%` on sharp
//!    edges. Instead, cubing (`u * u * u`) inverts `cbrt` exactly and composes into a single
//!    compile-time matrix `A = M_ba @ inv(M_jxl)` (`6 muls + 9 FMAs`, exact to `4.26e-14` in
//!    `f64`). Because `blur_5x5` is linear (`blur(M_ba·rgb) == M_ba·blur(rgb)`), callers blur
//!    the returned `raw_ba` planes directly and apply `gamma(pre)/pre` without ever materializing
//!    `linear_rgb` or repeating the 3x3 matrix multiply.

#![allow(clippy::too_many_arguments)]
use super::xyb::NEG_OPSIN_ABSORBANCE_BIAS_CBRT;

/// `+cbrt(OPSIN_ABSORBANCE_BIAS[0])` (`0.15595420054`).
pub(crate) const POS_CBRT_BIAS: f32 = -NEG_OPSIN_ABSORBANCE_BIAS_CBRT[0];

/// `0.55 + cbrt(OPSIN_ABSORBANCE_BIAS[0])` for `zensim`'s positive-XYB B channel.
const ZENSIM_B_OFFSET: f32 = 0.55 + POS_CBRT_BIAS;

/// Exact composed matrix `A_unit = M_ba @ inv(M_jxl)` (per unit `intensity_target = 1.0`).
/// Scale by `intensity_target` (default `80.0` nits for Butteraugli/Margarine).
///
/// Computed in `f64` from exact frozen `OPSIN_ABSORBANCE_MATRIX` and libjxl `butteraugli.cc`
/// `MIXI0..MIXI10` (`max |A_unit * LMS_jxl_lin - M_ba * rgb| < 4.3e-14` across the sRGB cube).
pub(crate) const A_BA_FROM_JXL_LMS_UNIT: [[f32; 3]; 3] = [
    [0.958_109_9, 0.055_324_625, -0.002_432_526_4],
    [-0.174_890_49, 1.147_711, 0.041_411_61],
    [-0.593_789_16, 0.446_646_6, 0.391_943_72],
];

/// `-A_unit @ [bias_jxl, bias_jxl, bias_jxl]`, scaled by `intensity_target` and added to
/// `BUTTERAUGLI_OPSIN_BIAS`.
pub(crate) const BA_FROM_JXL_BIAS_TERM_UNIT: [f32; 3] =
    [-0.003_834_804_7, -0.003_847_064_3, -0.000_928_549_4];

/// Butteraugli / Margarine fixed opsin absorbance biases (`MIXI3`, `MIXI7`, `MIXI11`).
pub(crate) const BUTTERAUGLI_OPSIN_BIAS: [f32; 3] = [1.755_748_4, 1.755_748_4, 12.226_455];

/// Exact 3-op affine conversion from frozen JXL XYB (`X, Y, B`) to `fast-ssim2` positive XYB.
///
/// Interior sRGB pixels match `jxl_xyb -> linear_rgb -> fast_ssim2::linear_rgb_to_xyb`
/// without any `cbrt` or matrix multiply.
#[inline(always)]
pub(crate) fn jxl_xyb_to_ssim2_positive_xyb(x: f32, y: f32, b: f32) -> (f32, f32, f32) {
    (x.mul_add(14.0, 0.42), y + 0.01, (b - y) + 0.55)
}

/// Exact 3-op affine conversion from frozen JXL XYB (`X, Y, B`) to `zensim` positive XYB.
///
/// Accounts for `zensim`'s `B = (cbrt(M2·rgb + bias) - Y) + 0.55` convention (which differs
/// from `fast-ssim2` by `+cbrt(bias) = +0.1559542`).
#[inline(always)]
pub(crate) fn jxl_xyb_to_zensim_positive_xyb(x: f32, y: f32, b: f32) -> (f32, f32, f32) {
    (x.mul_add(14.0, 0.42), y + 0.01, (b - y) + ZENSIM_B_OFFSET)
}

/// Exact algebraic conversion from frozen JXL XYB (`X, Y, B`) to Butteraugli / Margarine
/// pre-adaptation opsin absorbance `raw = M_ba · (intensity_target · rgb) + bias_ba`.
///
/// Uses `6 muls + 9 FMAs` (cheaper than a degree-3 polynomial fit and exact up to `f32`
/// rounding). Callers must still apply Butteraugli's linear `sigma = 1.2` 5x5 blur directly
/// to the returned 3 planes to compute local adaptation `gamma(pre) / pre`.
#[inline(always)]
pub(crate) fn jxl_xyb_to_butteraugli_opsin_raw(
    x: f32,
    y: f32,
    b: f32,
    intensity_target: f32,
) -> (f32, f32, f32) {
    let l = y + x + POS_CBRT_BIAS;
    let m = y - x + POS_CBRT_BIAS;
    let s = b + POS_CBRT_BIAS;
    let l3 = l * l * l;
    let m3 = m * m * m;
    let s3 = s * s * s;

    let r0 = A_BA_FROM_JXL_LMS_UNIT[0][0].mul_add(
        l3,
        A_BA_FROM_JXL_LMS_UNIT[0][1].mul_add(
            m3,
            A_BA_FROM_JXL_LMS_UNIT[0][2].mul_add(s3, BA_FROM_JXL_BIAS_TERM_UNIT[0]),
        ),
    );
    let r1 = A_BA_FROM_JXL_LMS_UNIT[1][0].mul_add(
        l3,
        A_BA_FROM_JXL_LMS_UNIT[1][1].mul_add(
            m3,
            A_BA_FROM_JXL_LMS_UNIT[1][2].mul_add(s3, BA_FROM_JXL_BIAS_TERM_UNIT[1]),
        ),
    );
    let r2 = A_BA_FROM_JXL_LMS_UNIT[2][0].mul_add(
        l3,
        A_BA_FROM_JXL_LMS_UNIT[2][1].mul_add(
            m3,
            A_BA_FROM_JXL_LMS_UNIT[2][2].mul_add(s3, BA_FROM_JXL_BIAS_TERM_UNIT[2]),
        ),
    );

    (
        r0.mul_add(intensity_target, BUTTERAUGLI_OPSIN_BIAS[0]),
        r1.mul_add(intensity_target, BUTTERAUGLI_OPSIN_BIAS[1]),
        r2.mul_add(intensity_target, BUTTERAUGLI_OPSIN_BIAS[2]),
    )
}

/// Planar batch bridge: frozen JXL XYB planes → `fast-ssim2` positive XYB planes.
#[allow(dead_code)]
pub(crate) fn jxl_xyb_planes_to_ssim2_positive(
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    n: usize,
) {
    for i in 0..n {
        let (x, y, b) = jxl_xyb_to_ssim2_positive_xyb(xyb_x[i], xyb_y[i], xyb_b[i]);
        out_x[i] = x;
        out_y[i] = y;
        out_b[i] = b;
    }
}

/// Planar batch bridge: frozen JXL XYB planes → `zensim` positive XYB planes.
#[allow(dead_code)]
pub(crate) fn jxl_xyb_planes_to_zensim_positive(
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    n: usize,
) {
    for i in 0..n {
        let (x, y, b) = jxl_xyb_to_zensim_positive_xyb(xyb_x[i], xyb_y[i], xyb_b[i]);
        out_x[i] = x;
        out_y[i] = y;
        out_b[i] = b;
    }
}

/// Planar batch bridge: frozen JXL XYB planes → Butteraugli / Margarine pre-adaptation opsin planes.
#[allow(dead_code)]
pub(crate) fn jxl_xyb_planes_to_butteraugli_opsin_raw(
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    out_0: &mut [f32],
    out_1: &mut [f32],
    out_2: &mut [f32],
    n: usize,
    intensity_target: f32,
) {
    for i in 0..n {
        let (c0, c1, c2) =
            jxl_xyb_to_butteraugli_opsin_raw(xyb_x[i], xyb_y[i], xyb_b[i], intensity_target);
        out_0[i] = c0;
        out_1[i] = c1;
        out_2[i] = c2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::xyb::{OPSIN_ABSORBANCE_BIAS, OPSIN_ABSORBANCE_MATRIX, linear_rgb_to_xyb};

    fn srgb_to_lin_f64(u: f64) -> f64 {
        if u <= 0.04045 {
            u / 12.92
        } else {
            ((u + 0.055) / 1.055).powf(2.4)
        }
    }

    #[test]
    fn direct_xyb_bridges_match_exact_roundtrips_across_srgb_cube() {
        let mut max_s2_err = 0.0f64;
        let mut max_zs_err = 0.0f64;
        let mut max_ba_err = 0.0f64;

        let ba_m = [
            [
                0.299_565_503_400_583_19_f64,
                0.633_730_878_338_259_36,
                0.077_705_617_820_981_968,
            ],
            [
                0.221_586_911_045_747_74,
                0.693_913_880_441_161_42,
                0.098_731_358_842_2,
            ],
            [0.02, 0.02, 0.204_801_290_410_261_29],
        ];
        let ba_bias = [
            1.755_748_364_328_735_3_f64,
            1.755_748_364_328_735_3,
            12.226_454_707_163_354,
        ];
        let it = 80.0_f64;
        let bias = f64::from(OPSIN_ABSORBANCE_BIAS[0]);
        let ab = -bias.cbrt();

        for ir in 0..=16 {
            let r = srgb_to_lin_f64(ir as f64 / 16.0);
            for ig in 0..=16 {
                let g = srgb_to_lin_f64(ig as f64 / 16.0);
                for ib in 0..=16 {
                    let b = srgb_to_lin_f64(ib as f64 / 16.0);
                    let (xj, yj, bj) = linear_rgb_to_xyb(r as f32, g as f32, b as f32);

                    // Reference fast-ssim2 & zensim positive XYB from linear RGB directly
                    let m0 = f64::from(OPSIN_ABSORBANCE_MATRIX[0][0]) * r
                        + f64::from(OPSIN_ABSORBANCE_MATRIX[0][1]) * g
                        + f64::from(OPSIN_ABSORBANCE_MATRIX[0][2]) * b
                        + bias;
                    let m1 = f64::from(OPSIN_ABSORBANCE_MATRIX[1][0]) * r
                        + f64::from(OPSIN_ABSORBANCE_MATRIX[1][1]) * g
                        + f64::from(OPSIN_ABSORBANCE_MATRIX[1][2]) * b
                        + bias;
                    let m2 = f64::from(OPSIN_ABSORBANCE_MATRIX[2][0]) * r
                        + f64::from(OPSIN_ABSORBANCE_MATRIX[2][1]) * g
                        + f64::from(OPSIN_ABSORBANCE_MATRIX[2][2]) * b
                        + bias;
                    let t0 = m0.cbrt();
                    let t1 = m1.cbrt();
                    let t2 = m2.cbrt();
                    let c0 = t0 + ab;
                    let c1 = t1 + ab;
                    let c2 = t2 + ab;
                    let x_ref = 0.5 * (c0 - c1);
                    let y_ref = 0.5 * (c0 + c1);

                    let s2_ref = (x_ref * 14.0 + 0.42, y_ref + 0.01, (c2 - y_ref) + 0.55);
                    let zs_ref = (x_ref * 14.0 + 0.42, y_ref + 0.01, (t2 - y_ref) + 0.55);

                    let (sx, sy, sb) = jxl_xyb_to_ssim2_positive_xyb(xj, yj, bj);
                    max_s2_err = max_s2_err
                        .max((f64::from(sx) - s2_ref.0).abs())
                        .max((f64::from(sy) - s2_ref.1).abs())
                        .max((f64::from(sb) - s2_ref.2).abs());

                    let (zx, zy, zb) = jxl_xyb_to_zensim_positive_xyb(xj, yj, bj);
                    max_zs_err = max_zs_err
                        .max((f64::from(zx) - zs_ref.0).abs())
                        .max((f64::from(zy) - zs_ref.1).abs())
                        .max((f64::from(zb) - zs_ref.2).abs());

                    // Reference Butteraugli / Margarine pre-adaptation opsin absorbance
                    let ba_ref = [
                        it * (ba_m[0][0] * r + ba_m[0][1] * g + ba_m[0][2] * b) + ba_bias[0],
                        it * (ba_m[1][0] * r + ba_m[1][1] * g + ba_m[1][2] * b) + ba_bias[1],
                        it * (ba_m[2][0] * r + ba_m[2][1] * g + ba_m[2][2] * b) + ba_bias[2],
                    ];
                    let (b0, b1, b2) = jxl_xyb_to_butteraugli_opsin_raw(xj, yj, bj, it as f32);
                    max_ba_err = max_ba_err
                        .max((f64::from(b0) - ba_ref[0]).abs())
                        .max((f64::from(b1) - ba_ref[1]).abs())
                        .max((f64::from(b2) - ba_ref[2]).abs());
                }
            }
        }

        assert!(
            max_s2_err < 1e-5,
            "ssim2 bridge max err too large: {max_s2_err}"
        );
        assert!(
            max_zs_err < 1e-5,
            "zensim bridge max err too large: {max_zs_err}"
        );
        assert!(
            max_ba_err < 5e-4,
            "butteraugli opsin raw bridge max err too large: {max_ba_err}"
        );
    }
}
