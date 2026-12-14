// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Clean-room differentiable JXL-native XYB perceptual IQA (`jxl_psy`) and
//! zero-allocation fast local visibility estimator (`compute_fast_psy_block_err`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, `no_std + alloc`, zero external
//! dependencies). Designed specifically to close the three documented perceptual
//! blind spots of pure SSIMULACRA2 optimization inside JPEG XL VarDCT RDO:
//!
//! 1. **Scale 0..2 `Y` ringing asymmetry** (`SSIM2_WEIGHTS` has `w4_a == 0` at `s0`
//!    and `< 0.0012` at `s1..s2`, letting exact SSIM2 RDO overshoot HF edges to
//!    zero out `detail_lost` while regressing Butteraugli / CVVDP / Rev-7 `zensim-a`).
//! 2. **Fine/medium-scale luma-masked chroma (`X` at `s0..s1`, `B` at `s0..s2`)**
//!    via orthonormal `2×2` Haar bands weighted by cross-channel luma activity
//!    masking `1 / (1 + k * y_haar_mag)` (inspired by `ZensimProfile::B`, zero
//!    Gaussian blurs, compact quantized `i16`/`u16` reference footprint: ~71 MB at
//!    12 MP vs ~1,100 MB for `ButteraugliReference`).
//! 3. **Localized `L8` peak pooling** on `s0..s2` SSIM/ringing errors so isolated
//!    high-error hotspots that dominate Butteraugli `pnorm`/`max` and Margarine
//!    cannot hide beneath `L4`.
//!
//! Every term has an exact reverse-mode analytical gradient (`∂J_psy / ∂lin_rgb`)
//! and positive diagonal Gauss-Newton curvature verified against central finite
//! differences (`jxl_psy_adjoint_matches_finite_diff`).

#![allow(clippy::too_many_arguments)]
use alloc::vec;
use alloc::vec::Vec;

use super::ssim2_rdo::{
    BIAS, M00, M01, M02, M10, M11, M12, M20, M21, M22, RefChannel, cube_root_and_add,
    linear_rgb_to_pos_xyb, to_4th,
};
use super::tuning_policy::Ssim2TuneKnobs;

/// Scale-0..2 extra `Y` ringing (`d1 > 0`, L4) weights scaled by `y_art_w`.
pub(super) const Y_ART_SCALE_W: [f64; 3] = [12.0, 4.0, 2.0];

/// Scale-0..2 `L8` peak-pooling weights on `Y` ringing (`d1 > 0`) scaled by `l8_w * y_art_w.min(1.0)`.
pub(super) const L8_ART_SCALE_W: [f64; 3] = [6.0, 3.0, 1.5];

/// Coarse-scale `X` chroma `(w1_s, w4_s)` SSIM weights (`s0..s4`, active at `s1..s4`)
/// scaled by `chroma_dc_w`. Closes `SSIM2`'s blind spot where `w1_s(X) < 0.001` at all
/// scales and `w4_s(X, s4) < 0.0002`, protecting `X` DC fidelity at low bitrates with
/// zero extra reference RAM or Gaussian blurs.
pub(super) const CHROMA_DC_X_W: [(f64, f64); 5] = [
    (0.0, 0.0),
    (8.0, 2.0),
    (18.0, 4.0),
    (45.0, 10.0),
    (45.0, 10.0),
];

/// Coarse-scale `B` chroma `(w1_s, w4_s)` SSIM weights (`s0..s4`, active at `s3..s4`)
/// scaled by `chroma_dc_w`. Closes `SSIM2`'s `w1_s(B, s3) ≈ 0` and `w4_s(B, s4) ≈ 0`
/// blind spots on low-bitrate blue-yellow gradients with zero extra RAM or blurs.
pub(super) const CHROMA_DC_B_W: [(f64, f64); 5] = [
    (0.0, 0.0),
    (0.0, 0.0),
    (0.0, 0.0),
    (30.0, 6.0),
    (25.0, 12.0),
];

/// Zero-RAM fine-scale `s0..s1` `Y` `L1` SSIM weights scaled by `y_s01_w`.
/// Closes `SSIM2`'s `w1_s(Y, s0) = 0.0` and `w1_s(Y, s1) = 0.00062` blind spots
/// using the already-computed `Y` Gaussian reference pyramid.
pub(super) const Y_S01_W: [f64; 2] = [40.0, 80.0];

/// Independent `s0..s2` `B`-channel `2×2` Haar `(w1, w4, w_ll)` weights scaled by `b_haar_w`,
/// using gentle luma masking `m_b = 0.4 + 0.6 * mc` so `B` AC and `8×8`-block `B` DC (`s2 LL`)
/// are protected without over-weighting `14×`-scaled `X` (zero extra RAM).
const HAAR_B_IND_WEIGHTS: [(f64, f64, f64); 3] =
    [(1.5, 4.0, 0.80), (2.5, 6.0, 1.50), (4.0, 10.0, 2.50)];

/// Dimensionless normalization `1 / C_haar` bringing squared positive-XYB Haar errors
/// (`~1e-4`) onto the exact same `O(0.01..0.3)` scale as `1 - SSIM ≈ e^2 / (2*var + C2)`.
const HAAR_INV_C2: f64 = 200.0;

/// Per-scale `(w1, w4, w_ll)` weights for `2×2` Haar luma-masked `X` chroma (`s0..s1`).
const HAAR_X_WEIGHTS: [(f64, f64, f64); 3] = [(0.6, 2.0, 0.25), (0.5, 1.5, 0.0), (0.0, 0.0, 0.0)];

/// Per-scale `(w1, w4, w_ll)` weights for `2×2` Haar luma-masked `B` chroma (`s0..s2`).
const HAAR_B_WEIGHTS: [(f64, f64, f64); 3] = [(0.6, 2.0, 0.25), (0.8, 3.0, 0.50), (1.2, 4.0, 0.50)];

/// Per-scale `(w1, w4)` weights for `2×2` Haar luma-masked `Y` HF with `C^1` ringing boost (`s0..s1`).
const HAAR_Y_WEIGHTS: [(f64, f64); 3] = [(1.0, 4.0), (0.8, 3.0), (0.0, 0.0)];

/// Per-scale `(w1, w4)` weights for lightly-masked `2×2` `X` `LL` chroma fidelity (`s0..s1`).
const HAAR_X_LL_WEIGHTS: [(f64, f64); 3] = [(1.2, 3.0), (0.8, 2.0), (0.0, 0.0)];

/// Per-scale `(w1, w4)` weights for lightly-masked `2×2` `B` `LL` chroma fidelity (`s0..s2`).
const HAAR_B_LL_WEIGHTS: [(f64, f64); 3] = [(0.6, 1.5), (0.8, 2.0), (0.8, 2.0)];

/// Per-scale `(w1, w4)` weights for asymmetric `C^1` luma Gradient Magnitude Similarity (`s0..s1`).
const GMS_WEIGHTS: [(f64, f64); 2] = [(4.0, 8.0), (2.0, 4.0)];

/// Per-scale `L1` weights for `C^1` bounded Laplacian HF overshoot (`HF_gain`, `s0..s1`).
const HF_GAIN_WEIGHTS: [f64; 2] = [10.0, 5.0];

const GMS_EPS: f64 = 1e-10;
const GMS_C: f64 = 4e-4;
const GMS_ASYM: f64 = 1.6;
const HF_GAIN_C: f64 = 1e-4;

const HAAR_QUANT_SCALE: f32 = 4096.0;
const HAAR_DEQUANT_SCALE: f64 = 1.0 / 4096.0;
const MASK_QUANT_SCALE: f32 = 65535.0;
const MASK_DEQUANT_SCALE: f64 = 1.0 / 65535.0;
const K_CHROMA_MASK: f32 = 8.0;
const K_LUMA_MASK: f32 = 10.0;
const Y_RING_ASYM: f64 = 1.5;

/// Configuration for the differentiable `jxl_psy` perceptual companion terms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct JxlPsyConfig {
    /// Extra `s0..s2` `Y` ringing (`d1 > 0`, L4) weight multiplier.
    pub(crate) y_art_w: f64,
    /// `s0..s2` `L8` peak-pooling weight multiplier (SSIM + Y ringing).
    pub(crate) l8_w: f64,
    /// `s0..s2` `2×2` Haar cross-channel luma-masked `X`/`B` chroma weight multiplier.
    pub(crate) haar_xb_w: f64,
    /// `s0..s1` `2×2` Haar luma-masked `Y` HF + asymmetric ringing weight multiplier.
    pub(crate) haar_y_w: f64,
    /// `s0..s1` asymmetric `C^1` luma Gradient Magnitude Similarity (`GMS_Y`, L1+L4) weight multiplier.
    pub(crate) gms_w: f64,
    /// `s0..s1` `C^1` bounded Laplacian HF overshoot (`HF_gain`, L1) weight multiplier.
    pub(crate) hf_gain_w: f64,
    /// `s0..s2` lightly-masked `X`/`B` `2×2` `LL` chroma fidelity (`L1+L4`) weight multiplier.
    pub(crate) xb_ll_w: f64,
    /// `s1..s4` coarse-scale `X`/`B` DC chroma SSIM (`L1+L4`) weight multiplier.
    pub(crate) chroma_dc_w: f64,
    /// Independent `s0..s2` `B`-channel `2×2` Haar AC + `LL` chroma fidelity weight (zero extra RAM).
    pub(crate) b_haar_w: f64,
    /// Zero-RAM fine-scale `s0..s1` `Y` `L1` SSIM weight multiplier.
    pub(crate) y_s01_w: f64,
    /// Global multiplier on base `SSIM2_WEIGHTS` (`1.0` = default; `< 1.0` = perceptual-primary `jxl_psy`).
    pub(crate) ssim2_scale: f64,
    /// Scale factor applied when evaluating `jxl_psy` inside `compare_and_block_grad_with_sens`
    /// (`frame_opt_qm`, `frame_opt_mode6`, `frame_opt_dc`, EPF, AC strategy, QF RDO).
    pub(crate) frame_w: f64,
}

impl JxlPsyConfig {
    #[inline]
    pub(crate) fn from_knobs(k: &Ssim2TuneKnobs) -> Self {
        Self {
            y_art_w: (k.psy_y_art_w.max(0.0)) as f64,
            l8_w: (k.psy_l8_w.max(0.0)) as f64,
            haar_xb_w: (k.psy_haar_xb_w.max(0.0)) as f64,
            haar_y_w: (k.psy_haar_y_w.max(0.0)) as f64,
            gms_w: (k.psy_gms_w.max(0.0)) as f64,
            hf_gain_w: (k.psy_hf_gain_w.max(0.0)) as f64,
            xb_ll_w: (k.psy_xb_ll_w.max(0.0)) as f64,
            chroma_dc_w: (k.psy_chroma_dc_w.max(0.0)) as f64,
            b_haar_w: (k.psy_b_haar_w.max(0.0)) as f64,
            y_s01_w: (k.psy_y_s01_w.max(0.0)) as f64,
            ssim2_scale: (k.psy_ssim2_scale.max(0.0)) as f64,
            frame_w: (k.psy_frame_w.max(0.0)) as f64,
        }
    }

    #[inline]
    pub(crate) fn needs_haar_ref(self) -> bool {
        self.haar_xb_w > 0.0 || self.haar_y_w > 0.0 || self.xb_ll_w > 0.0 || self.b_haar_w > 0.0
    }

    #[inline]
    pub(crate) fn is_frame_active(self) -> bool {
        self.frame_w > 0.0
            && (self.y_art_w > 0.0
                || self.l8_w > 0.0
                || self.haar_xb_w > 0.0
                || self.haar_y_w > 0.0
                || self.gms_w > 0.0
                || self.hf_gain_w > 0.0
                || self.xb_ll_w > 0.0
                || self.chroma_dc_w > 0.0
                || self.b_haar_w > 0.0
                || self.y_s01_w > 0.0
                || (self.ssim2_scale - 1.0).abs() > 1e-9)
    }

    /// Return a `JxlPsyConfig` whose linear companion weights are scaled by `frame_w`.
    #[inline]
    pub(crate) fn haar_scaled_for_frame(self) -> Self {
        Self {
            y_art_w: self.y_art_w * self.frame_w,
            l8_w: self.l8_w * self.frame_w,
            haar_xb_w: self.haar_xb_w * self.frame_w,
            haar_y_w: self.haar_y_w * self.frame_w,
            gms_w: self.gms_w * self.frame_w,
            hf_gain_w: self.hf_gain_w * self.frame_w,
            xb_ll_w: self.xb_ll_w * self.frame_w,
            chroma_dc_w: self.chroma_dc_w * self.frame_w,
            b_haar_w: self.b_haar_w * self.frame_w,
            y_s01_w: self.y_s01_w * self.frame_w,
            ssim2_scale: self.ssim2_scale,
            frame_w: self.frame_w,
        }
    }
}

/// Compact quantized `2×2` Haar reference for a single pyramid scale (`s0..s2`).
pub(super) struct JxlPsyScaleRef {
    hw: usize,
    hh: usize,
    x_bands: Vec<[i16; 4]>,
    b_bands: Vec<[i16; 4]>,
    y_bands: Vec<[i16; 3]>,
    mask_c: Vec<u16>,
    mask_y: Vec<u16>,
}

/// Multi-scale `2×2` Haar reference (`s0..s2`) stored optionally inside `Ssim2Ref`.
pub(super) struct JxlPsyRef {
    pub(super) scales: Vec<JxlPsyScaleRef>,
}

#[inline(always)]
fn quant_haar(v: f32) -> i16 {
    (v * HAAR_QUANT_SCALE).clamp(-32767.0, 32767.0) as i16
}

#[inline(always)]
fn quant_mask(v: f32) -> u16 {
    (v * MASK_QUANT_SCALE).clamp(0.0, 65535.0) as u16
}

#[inline(always)]
fn haar2x2(p00: f64, p01: f64, p10: f64, p11: f64) -> (f64, f64, f64, f64) {
    let h = 0.5 * (p00 - p01 + p10 - p11);
    let v = 0.5 * (p00 + p01 - p10 - p11);
    let d = 0.5 * (p00 - p01 - p10 + p11);
    let ll = 0.5 * (p00 + p01 + p10 + p11);
    (h, v, d, ll)
}

#[inline(always)]
fn haar2x2_f32(p00: f32, p01: f32, p10: f32, p11: f32) -> (f32, f32, f32, f32) {
    let h = 0.5 * (p00 - p01 + p10 - p11);
    let v = 0.5 * (p00 + p01 - p10 - p11);
    let d = 0.5 * (p00 - p01 - p10 + p11);
    let ll = 0.5 * (p00 + p01 + p10 + p11);
    (h, v, d, ll)
}

#[inline(always)]
fn backprop_pos_xyb_pixel(
    r_in: f32,
    g_in: f32,
    b_in: f32,
    iscale: f32,
    gx: f32,
    gy: f32,
    gb: f32,
    gl_r: &mut f32,
    gl_g: &mut f32,
    gl_b: &mut f32,
) {
    let r = r_in * iscale;
    let g = g_in * iscale;
    let b = b_in * iscale;

    let mixed0 = M00.mul_add(r, M01.mul_add(g, M02.mul_add(b, BIAS)));
    let mixed1 = M10.mul_add(r, M11.mul_add(g, M12.mul_add(b, BIAS)));
    let mixed2 = if gb != 0.0 {
        M20.mul_add(r, M21.mul_add(g, M22.mul_add(b, BIAS)))
    } else {
        0.0
    };

    let d0 = if mixed0 > 0.0 {
        let c0 = cube_root_and_add(mixed0, 0.0).max(1e-3);
        iscale / (3.0 * c0 * c0)
    } else {
        0.0
    };
    let d1 = if mixed1 > 0.0 {
        let c1 = cube_root_and_add(mixed1, 0.0).max(1e-3);
        iscale / (3.0 * c1 * c1)
    } else {
        0.0
    };
    let d2 = if gb != 0.0 && mixed2 > 0.0 {
        let c2 = cube_root_and_add(mixed2, 0.0).max(1e-3);
        iscale / (3.0 * c2 * c2)
    } else {
        0.0
    };

    let g_m0 = (7.0 * gx + 0.5 * (gy - gb)) * d0;
    let g_m1 = (-7.0 * gx + 0.5 * (gy - gb)) * d1;
    let g_m2 = gb * d2;

    *gl_r += M00 * g_m0 + M10 * g_m1 + M20 * g_m2;
    *gl_g += M01 * g_m0 + M11 * g_m1 + M21 * g_m2;
    *gl_b += M02 * g_m0 + M12 * g_m1 + M22 * g_m2;
}

impl JxlPsyScaleRef {
    pub(super) fn build(
        lin_r: &[f32],
        lin_g: &[f32],
        lin_b: &[f32],
        w: usize,
        h: usize,
        iscale: f32,
        scale_idx: usize,
        cfg: JxlPsyConfig,
    ) -> Self {
        let hw = w / 2;
        let hh = h / 2;
        let m = hw * hh;
        let need_x = (cfg.haar_xb_w > 0.0 || cfg.xb_ll_w > 0.0) && scale_idx < 2;
        let need_b =
            (cfg.haar_xb_w > 0.0 || cfg.xb_ll_w > 0.0 || cfg.b_haar_w > 0.0) && scale_idx < 3;
        let need_y = cfg.haar_y_w > 0.0 && scale_idx < 2;

        let mut x_bands = if need_x {
            vec![[0i16; 4]; m]
        } else {
            Vec::new()
        };
        let mut b_bands = if need_b {
            vec![[0i16; 4]; m]
        } else {
            Vec::new()
        };
        let mut y_bands = if need_y {
            vec![[0i16; 3]; m]
        } else {
            Vec::new()
        };
        let mut mask_c = if need_x || need_b {
            vec![0u16; m]
        } else {
            Vec::new()
        };
        let mut mask_y = if need_y { vec![0u16; m] } else { Vec::new() };

        if !(need_x || need_b || need_y) || m == 0 {
            return Self {
                hw,
                hh,
                x_bands,
                b_bands,
                y_bands,
                mask_c,
                mask_y,
            };
        }

        for hy in 0..hh {
            let row0 = (2 * hy) * w;
            let row1 = row0 + w;
            for hx in 0..hw {
                let i00 = row0 + 2 * hx;
                let i01 = i00 + 1;
                let i10 = row1 + 2 * hx;
                let i11 = i10 + 1;

                let p00 = linear_rgb_to_pos_xyb(lin_r[i00], lin_g[i00], lin_b[i00], iscale);
                let p01 = linear_rgb_to_pos_xyb(lin_r[i01], lin_g[i01], lin_b[i01], iscale);
                let p10 = linear_rgb_to_pos_xyb(lin_r[i10], lin_g[i10], lin_b[i10], iscale);
                let p11 = linear_rgb_to_pos_xyb(lin_r[i11], lin_g[i11], lin_b[i11], iscale);

                let (yh, yv, yd, _) = haar2x2_f32(p00[1], p01[1], p10[1], p11[1]);
                let y_hf = (yh * yh + yv * yv + yd * yd).sqrt();
                let k = hy * hw + hx;

                if need_x || need_b {
                    mask_c[k] = quant_mask(1.0 / (1.0 + K_CHROMA_MASK * y_hf));
                }
                if need_x {
                    let (xh, xv, xd, xll) = haar2x2_f32(p00[0], p01[0], p10[0], p11[0]);
                    x_bands[k] = [
                        quant_haar(xh),
                        quant_haar(xv),
                        quant_haar(xd),
                        quant_haar(xll),
                    ];
                }
                if need_b {
                    let (bh, bv, bd, bll) = haar2x2_f32(p00[2], p01[2], p10[2], p11[2]);
                    b_bands[k] = [
                        quant_haar(bh),
                        quant_haar(bv),
                        quant_haar(bd),
                        quant_haar(bll),
                    ];
                }
                if need_y {
                    mask_y[k] = quant_mask(1.0 / (1.0 + K_LUMA_MASK * y_hf));
                    y_bands[k] = [quant_haar(yh), quant_haar(yv), quant_haar(yd)];
                }
            }
        }

        Self {
            hw,
            hh,
            x_bands,
            b_bands,
            y_bands,
            mask_c,
            mask_y,
        }
    }

    /// Evaluate `2×2` Haar cross-channel luma-masked loss at `scale_idx` directly
    /// from `lin_scales[scale_idx]` with zero heap scratch, optionally accumulating
    /// exact analytical reverse-mode gradients into `g_lin` and positive diagonal
    /// Gauss-Newton curvatures into `out_curv_lp` / `out_curv_hp`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn eval_and_accum(
        &self,
        scale_idx: usize,
        cfg: JxlPsyConfig,
        lr: &[f32],
        lg: &[f32],
        lb: &[f32],
        sw: usize,
        iscale: f32,
        grad_out: Option<(&mut [Vec<f32>; 3], &mut [Vec<f32>; 3], &mut [Vec<f32>; 3])>,
    ) -> f64 {
        let hw = self.hw;
        let hh = self.hh;
        let m = hw * hh;
        if m == 0 || scale_idx >= 3 {
            return 0.0;
        }
        let inv_m = 1.0 / m as f64;

        let (wx1_base, wx4_base, wx_ll) = HAAR_X_WEIGHTS[scale_idx];
        let (wb1_base, wb4_base, wb_ll) = HAAR_B_WEIGHTS[scale_idx];
        let (wbi1_base, wbi4_base, wbi_ll) = HAAR_B_IND_WEIGHTS[scale_idx];
        let (wy1_base, wy4_base) = HAAR_Y_WEIGHTS[scale_idx];
        let (wxl1_base, wxl4_base) = HAAR_X_LL_WEIGHTS[scale_idx];
        let (wbl1_base, wbl4_base) = HAAR_B_LL_WEIGHTS[scale_idx];

        let wx1 = cfg.haar_xb_w * wx1_base;
        let wx4 = cfg.haar_xb_w * wx4_base;
        let wb1 = cfg.haar_xb_w * wb1_base;
        let wb4 = cfg.haar_xb_w * wb4_base;
        let wbi1 = cfg.b_haar_w * wbi1_base;
        let wbi4 = cfg.b_haar_w * wbi4_base;
        let wy1 = cfg.haar_y_w * wy1_base;
        let wy4 = cfg.haar_y_w * wy4_base;
        let wxl1 = cfg.xb_ll_w * wxl1_base;
        let wxl4 = cfg.xb_ll_w * wxl4_base;
        let wbl1 = cfg.xb_ll_w * wbl1_base;
        let wbl4 = cfg.xb_ll_w * wbl4_base;

        let do_x = (wx1 > 0.0 || wx4 > 0.0) && self.x_bands.len() == m;
        let do_b = (wb1 > 0.0 || wb4 > 0.0) && self.b_bands.len() == m;
        let do_b_ind = (wbi1 > 0.0 || wbi4 > 0.0) && self.b_bands.len() == m;
        let do_y = (wy1 > 0.0 || wy4 > 0.0) && self.y_bands.len() == m;
        let do_xll = (wxl1 > 0.0 || wxl4 > 0.0) && self.x_bands.len() == m;
        let do_bll = (wbl1 > 0.0 || wbl4 > 0.0) && self.b_bands.len() == m;
        if !(do_x || do_b || do_b_ind || do_y || do_xll || do_bll) {
            return 0.0;
        }

        // Pass 1: streaming forward accumulation (0 heap bytes).
        let (mut sx1, mut sx4) = (0.0f64, 0.0f64);
        let (mut sb1, mut sb4) = (0.0f64, 0.0f64);
        let (mut sbi1, mut sbi4) = (0.0f64, 0.0f64);
        let (mut sy1, mut sy4) = (0.0f64, 0.0f64);
        let (mut sxl1, mut sxl4) = (0.0f64, 0.0f64);
        let (mut sbl1, mut sbl4) = (0.0f64, 0.0f64);

        for hy in 0..hh {
            let row0 = (2 * hy) * sw;
            let row1 = row0 + sw;
            for hx in 0..hw {
                let i00 = row0 + 2 * hx;
                let i01 = i00 + 1;
                let i10 = row1 + 2 * hx;
                let i11 = i10 + 1;

                let p00 = linear_rgb_to_pos_xyb(lr[i00], lg[i00], lb[i00], iscale);
                let p01 = linear_rgb_to_pos_xyb(lr[i01], lg[i01], lb[i01], iscale);
                let p10 = linear_rgb_to_pos_xyb(lr[i10], lg[i10], lb[i10], iscale);
                let p11 = linear_rgb_to_pos_xyb(lr[i11], lg[i11], lb[i11], iscale);

                let k = hy * hw + hx;
                if do_x || do_b || do_b_ind || do_xll || do_bll {
                    let mc = self.mask_c[k] as f64 * MASK_DEQUANT_SCALE;
                    let mc2 = mc * mc * HAAR_INV_C2;
                    let mcll = (0.5 + 0.5 * mc) * HAAR_INV_C2;
                    let mb = 0.4 + 0.6 * mc;
                    let mb2 = mb * mb * HAAR_INV_C2;
                    if do_x || do_xll {
                        let (h2, v2, d2, ll2) =
                            haar2x2(p00[0] as f64, p01[0] as f64, p10[0] as f64, p11[0] as f64);
                        let rb = self.x_bands[k];
                        let dll = ll2 - rb[3] as f64 * HAAR_DEQUANT_SCALE;
                        if do_x {
                            let dh = h2 - rb[0] as f64 * HAAR_DEQUANT_SCALE;
                            let dv = v2 - rb[1] as f64 * HAAR_DEQUANT_SCALE;
                            let dd = d2 - rb[2] as f64 * HAAR_DEQUANT_SCALE;
                            let u = mc2 * (dh * dh + dv * dv + dd * dd + wx_ll * dll * dll);
                            sx1 += u;
                            sx4 += to_4th(u);
                        }
                        if do_xll {
                            let u = mcll * (dll * dll);
                            sxl1 += u;
                            sxl4 += to_4th(u);
                        }
                    }
                    if do_b || do_b_ind || do_bll {
                        let (h2, v2, d2, ll2) =
                            haar2x2(p00[2] as f64, p01[2] as f64, p10[2] as f64, p11[2] as f64);
                        let rb = self.b_bands[k];
                        let dll = ll2 - rb[3] as f64 * HAAR_DEQUANT_SCALE;
                        let (dh, dv, dd) = if do_b || do_b_ind {
                            (
                                h2 - rb[0] as f64 * HAAR_DEQUANT_SCALE,
                                v2 - rb[1] as f64 * HAAR_DEQUANT_SCALE,
                                d2 - rb[2] as f64 * HAAR_DEQUANT_SCALE,
                            )
                        } else {
                            (0.0, 0.0, 0.0)
                        };
                        if do_b {
                            let u = mc2 * (dh * dh + dv * dv + dd * dd + wb_ll * dll * dll);
                            sb1 += u;
                            sb4 += to_4th(u);
                        }
                        if do_b_ind {
                            let u = mb2 * (dh * dh + dv * dv + dd * dd + wbi_ll * dll * dll);
                            sbi1 += u;
                            sbi4 += to_4th(u);
                        }
                        if do_bll {
                            let u = mcll * (dll * dll);
                            sbl1 += u;
                            sbl4 += to_4th(u);
                        }
                    }
                }
                if do_y {
                    let my = self.mask_y[k] as f64 * MASK_DEQUANT_SCALE;
                    let my2 = my * my * HAAR_INV_C2;
                    let (h2, v2, d2, _) =
                        haar2x2(p00[1] as f64, p01[1] as f64, p10[1] as f64, p11[1] as f64);
                    let rb = self.y_bands[k];
                    let h1 = rb[0] as f64 * HAAR_DEQUANT_SCALE;
                    let v1 = rb[1] as f64 * HAAR_DEQUANT_SCALE;
                    let d1 = rb[2] as f64 * HAAR_DEQUANT_SCALE;
                    let dh = h2 - h1;
                    let dv = v2 - v1;
                    let dd = d2 - d1;
                    let rh = (h2.abs() - h1.abs()).max(0.0);
                    let rv = (v2.abs() - v1.abs()).max(0.0);
                    let rd = (d2.abs() - d1.abs()).max(0.0);
                    let u = my2
                        * (dh * dh
                            + dv * dv
                            + dd * dd
                            + Y_RING_ASYM * (rh * rh + rv * rv + rd * rd));
                    sy1 += u;
                    sy4 += to_4th(u);
                }
            }
        }

        let lx1 = inv_m * sx1;
        let lx4 = (inv_m * sx4).sqrt().sqrt();
        let lb1 = inv_m * sb1;
        let lb4 = (inv_m * sb4).sqrt().sqrt();
        let lbi1 = inv_m * sbi1;
        let lbi4 = (inv_m * sbi4).sqrt().sqrt();
        let ly1 = inv_m * sy1;
        let ly4 = (inv_m * sy4).sqrt().sqrt();
        let lxl1 = inv_m * sxl1;
        let lxl4 = (inv_m * sxl4).sqrt().sqrt();
        let lbl1 = inv_m * sbl1;
        let lbl4 = (inv_m * sbl4).sqrt().sqrt();

        let loss = wx1 * lx1
            + wx4 * lx4
            + wb1 * lb1
            + wb4 * lb4
            + wbi1 * lbi1
            + wbi4 * lbi4
            + wy1 * ly1
            + wy4 * ly4
            + wxl1 * lxl1
            + wxl4 * lxl4
            + wbl1 * lbl1
            + wbl4 * lbl4;
        let Some((g_lin, curv_lp, curv_hp)) = grad_out else {
            return loss;
        };

        // Pass 2: exact reverse-mode analytical gradient + diagonal Gauss-Newton curvature.
        let wx1_m = wx1 * inv_m;
        let wx4_m = if wx4 > 0.0 && lx4 > 1e-12 {
            wx4 * inv_m / (lx4 * lx4 * lx4)
        } else {
            0.0
        };
        let wb1_m = wb1 * inv_m;
        let wb4_m = if wb4 > 0.0 && lb4 > 1e-12 {
            wb4 * inv_m / (lb4 * lb4 * lb4)
        } else {
            0.0
        };
        let wbi1_m = wbi1 * inv_m;
        let wbi4_m = if wbi4 > 0.0 && lbi4 > 1e-12 {
            wbi4 * inv_m / (lbi4 * lbi4 * lbi4)
        } else {
            0.0
        };
        let wy1_m = wy1 * inv_m;
        let wy4_m = if wy4 > 0.0 && ly4 > 1e-12 {
            wy4 * inv_m / (ly4 * ly4 * ly4)
        } else {
            0.0
        };
        let wxl1_m = wxl1 * inv_m;
        let wxl4_m = if wxl4 > 0.0 && lxl4 > 1e-12 {
            wxl4 * inv_m / (lxl4 * lxl4 * lxl4)
        } else {
            0.0
        };
        let wbl1_m = wbl1 * inv_m;
        let wbl4_m = if wbl4 > 0.0 && lbl4 > 1e-12 {
            wbl4 * inv_m / (lbl4 * lbl4 * lbl4)
        } else {
            0.0
        };

        let lx4_fl = lx4.max(1e-4);
        let lb4_fl = lb4.max(1e-4);
        let lbi4_fl = lbi4.max(1e-4);
        let ly4_fl = ly4.max(1e-4);
        let lxl4_fl = lxl4.max(1e-4);
        let lbl4_fl = lbl4.max(1e-4);
        let ux_clean = wx1_m + wx4_m * lx4_fl * lx4_fl * lx4_fl;
        let ub_clean = wb1_m + wb4_m * lb4_fl * lb4_fl * lb4_fl;
        let ubi_clean = wbi1_m + wbi4_m * lbi4_fl * lbi4_fl * lbi4_fl;
        let uy_clean = wy1_m + wy4_m * ly4_fl * ly4_fl * ly4_fl;
        let uxl_clean = wxl1_m + wxl4_m * lxl4_fl * lxl4_fl * lxl4_fl;
        let ubl_clean = wbl1_m + wbl4_m * lbl4_fl * lbl4_fl * lbl4_fl;

        let [ref mut gl_r, ref mut gl_g, ref mut gl_b] = *g_lin;
        let [ref mut olp_x, ref mut olp_y, ref mut olp_b] = *curv_lp;
        let [ref mut ohp_x, ref mut ohp_y, ref mut ohp_b] = *curv_hp;

        for hy in 0..hh {
            let row0 = (2 * hy) * sw;
            let row1 = row0 + sw;
            for hx in 0..hw {
                let i00 = row0 + 2 * hx;
                let i01 = i00 + 1;
                let i10 = row1 + 2 * hx;
                let i11 = i10 + 1;
                let idxs = [i00, i01, i10, i11];

                let p00 = linear_rgb_to_pos_xyb(lr[i00], lg[i00], lb[i00], iscale);
                let p01 = linear_rgb_to_pos_xyb(lr[i01], lg[i01], lb[i01], iscale);
                let p10 = linear_rgb_to_pos_xyb(lr[i10], lg[i10], lb[i10], iscale);
                let p11 = linear_rgb_to_pos_xyb(lr[i11], lg[i11], lb[i11], iscale);

                let k = hy * hw + hx;
                let mut gx4 = [0.0f32; 4];
                let mut gy4 = [0.0f32; 4];
                let mut gb4 = [0.0f32; 4];
                let mut chp_x = 0.0f32;
                let mut clp_x = 0.0f32;
                let mut chp_y = 0.0f32;
                let mut chp_b = 0.0f32;
                let mut clp_b = 0.0f32;

                if do_x || do_b || do_b_ind || do_xll || do_bll {
                    let mc = self.mask_c[k] as f64 * MASK_DEQUANT_SCALE;
                    let mc2 = mc * mc * HAAR_INV_C2;
                    let mcll = (0.5 + 0.5 * mc) * HAAR_INV_C2;
                    let mb = 0.4 + 0.6 * mc;
                    let mb2 = mb * mb * HAAR_INV_C2;
                    if do_x || do_xll {
                        let (h2, v2, d2, ll2) =
                            haar2x2(p00[0] as f64, p01[0] as f64, p10[0] as f64, p11[0] as f64);
                        let rb = self.x_bands[k];
                        let dll = ll2 - rb[3] as f64 * HAAR_DEQUANT_SCALE;
                        if do_x {
                            let dh = h2 - rb[0] as f64 * HAAR_DEQUANT_SCALE;
                            let dv = v2 - rb[1] as f64 * HAAR_DEQUANT_SCALE;
                            let dd = d2 - rb[2] as f64 * HAAR_DEQUANT_SCALE;
                            let u = mc2 * (dh * dh + dv * dv + dd * dd + wx_ll * dll * dll);
                            let alpha = wx1_m + wx4_m * u * u * u;
                            let gs = 2.0 * alpha * mc2;
                            let gh = gs * dh;
                            let gv = gs * dv;
                            let gd = gs * dd;
                            let gll = gs * wx_ll * dll;
                            gx4[0] += (0.5 * (gll + gh + gv + gd)) as f32;
                            gx4[1] += (0.5 * (gll - gh + gv - gd)) as f32;
                            gx4[2] += (0.5 * (gll + gh - gv - gd)) as f32;
                            gx4[3] += (0.5 * (gll - gh - gv + gd)) as f32;

                            let u_act = wx1_m + 7.0 * wx4_m * u * u * u;
                            let c_band = 2.0 * ux_clean.max(u_act) * mc2;
                            chp_x += (0.75 * c_band) as f32;
                            clp_x += (0.25 * wx_ll * c_band) as f32;
                        }
                        if do_xll {
                            let u = mcll * (dll * dll);
                            let alpha = wxl1_m + wxl4_m * u * u * u;
                            let gll = (alpha * mcll * dll) as f32; // 0.5 * 2.0 * alpha * mcll * dll
                            gx4[0] += gll;
                            gx4[1] += gll;
                            gx4[2] += gll;
                            gx4[3] += gll;

                            let u_act = wxl1_m + 7.0 * wxl4_m * u * u * u;
                            clp_x += (0.5 * uxl_clean.max(u_act) * mcll) as f32;
                        }
                    }
                    if do_b || do_b_ind || do_bll {
                        let (h2, v2, d2, ll2) =
                            haar2x2(p00[2] as f64, p01[2] as f64, p10[2] as f64, p11[2] as f64);
                        let rb = self.b_bands[k];
                        let dll = ll2 - rb[3] as f64 * HAAR_DEQUANT_SCALE;
                        let (dh, dv, dd) = if do_b || do_b_ind {
                            (
                                h2 - rb[0] as f64 * HAAR_DEQUANT_SCALE,
                                v2 - rb[1] as f64 * HAAR_DEQUANT_SCALE,
                                d2 - rb[2] as f64 * HAAR_DEQUANT_SCALE,
                            )
                        } else {
                            (0.0, 0.0, 0.0)
                        };
                        if do_b {
                            let u = mc2 * (dh * dh + dv * dv + dd * dd + wb_ll * dll * dll);
                            let alpha = wb1_m + wb4_m * u * u * u;
                            let gs = 2.0 * alpha * mc2;
                            let gh = gs * dh;
                            let gv = gs * dv;
                            let gd = gs * dd;
                            let gll = gs * wb_ll * dll;
                            gb4[0] += (0.5 * (gll + gh + gv + gd)) as f32;
                            gb4[1] += (0.5 * (gll - gh + gv - gd)) as f32;
                            gb4[2] += (0.5 * (gll + gh - gv - gd)) as f32;
                            gb4[3] += (0.5 * (gll - gh - gv + gd)) as f32;

                            let u_act = wb1_m + 7.0 * wb4_m * u * u * u;
                            let c_band = 2.0 * ub_clean.max(u_act) * mc2;
                            chp_b += (0.75 * c_band) as f32;
                            clp_b += (0.25 * wb_ll * c_band) as f32;
                        }
                        if do_b_ind {
                            let u = mb2 * (dh * dh + dv * dv + dd * dd + wbi_ll * dll * dll);
                            let alpha = wbi1_m + wbi4_m * u * u * u;
                            let gs = 2.0 * alpha * mb2;
                            let gh = gs * dh;
                            let gv = gs * dv;
                            let gd = gs * dd;
                            let gll = gs * wbi_ll * dll;
                            gb4[0] += (0.5 * (gll + gh + gv + gd)) as f32;
                            gb4[1] += (0.5 * (gll - gh + gv - gd)) as f32;
                            gb4[2] += (0.5 * (gll + gh - gv - gd)) as f32;
                            gb4[3] += (0.5 * (gll - gh - gv + gd)) as f32;

                            let u_act = wbi1_m + 7.0 * wbi4_m * u * u * u;
                            let c_band = 2.0 * ubi_clean.max(u_act) * mb2;
                            chp_b += (0.75 * c_band) as f32;
                            clp_b += (0.25 * wbi_ll * c_band) as f32;
                        }
                        if do_bll {
                            let u = mcll * (dll * dll);
                            let alpha = wbl1_m + wbl4_m * u * u * u;
                            let gll = (alpha * mcll * dll) as f32;
                            gb4[0] += gll;
                            gb4[1] += gll;
                            gb4[2] += gll;
                            gb4[3] += gll;

                            let u_act = wbl1_m + 7.0 * wbl4_m * u * u * u;
                            clp_b += (0.5 * ubl_clean.max(u_act) * mcll) as f32;
                        }
                    }
                }
                if do_y {
                    let my = self.mask_y[k] as f64 * MASK_DEQUANT_SCALE;
                    let my2 = my * my * HAAR_INV_C2;
                    let (h2, v2, d2, _) =
                        haar2x2(p00[1] as f64, p01[1] as f64, p10[1] as f64, p11[1] as f64);
                    let rb = self.y_bands[k];
                    let h1 = rb[0] as f64 * HAAR_DEQUANT_SCALE;
                    let v1 = rb[1] as f64 * HAAR_DEQUANT_SCALE;
                    let d1 = rb[2] as f64 * HAAR_DEQUANT_SCALE;
                    let dh = h2 - h1;
                    let dv = v2 - v1;
                    let dd = d2 - d1;
                    let rh = (h2.abs() - h1.abs()).max(0.0);
                    let rv = (v2.abs() - v1.abs()).max(0.0);
                    let rd = (d2.abs() - d1.abs()).max(0.0);
                    let u = my2
                        * (dh * dh
                            + dv * dv
                            + dd * dd
                            + Y_RING_ASYM * (rh * rh + rv * rv + rd * rd));
                    let alpha = wy1_m + wy4_m * u * u * u;
                    let gs = 2.0 * alpha * my2;
                    let gh = gs
                        * (dh
                            + if rh > 0.0 {
                                Y_RING_ASYM * rh * h2.signum()
                            } else {
                                0.0
                            });
                    let gv = gs
                        * (dv
                            + if rv > 0.0 {
                                Y_RING_ASYM * rv * v2.signum()
                            } else {
                                0.0
                            });
                    let gd = gs
                        * (dd
                            + if rd > 0.0 {
                                Y_RING_ASYM * rd * d2.signum()
                            } else {
                                0.0
                            });
                    gy4[0] = (0.5 * (gh + gv + gd)) as f32;
                    gy4[1] = (0.5 * (-gh + gv - gd)) as f32;
                    gy4[2] = (0.5 * (gh - gv - gd)) as f32;
                    gy4[3] = (0.5 * (-gh - gv + gd)) as f32;

                    let u_act = wy1_m + 7.0 * wy4_m * u * u * u;
                    let ring_mul = if rh > 0.0 || rv > 0.0 || rd > 0.0 {
                        1.0 + Y_RING_ASYM
                    } else {
                        1.0
                    };
                    chp_y = (0.75 * 2.0 * uy_clean.max(u_act) * my2 * ring_mul) as f32;
                }

                for (p, &idx) in idxs.iter().enumerate() {
                    backprop_pos_xyb_pixel(
                        lr[idx],
                        lg[idx],
                        lb[idx],
                        iscale,
                        gx4[p],
                        gy4[p],
                        gb4[p],
                        &mut gl_r[idx],
                        &mut gl_g[idx],
                        &mut gl_b[idx],
                    );
                    if do_x || do_xll {
                        ohp_x[idx] += 196.0 * chp_x;
                        olp_x[idx] += 196.0 * clp_x;
                    }
                    if do_y {
                        ohp_y[idx] += chp_y;
                    }
                    if do_b || do_b_ind || do_bll {
                        ohp_y[idx] += chp_b;
                        ohp_b[idx] += chp_b;
                        olp_y[idx] += clp_b;
                        olp_b[idx] += clp_b;
                    }
                }
            }
        }

        loss
    }
}

/// Zero-allocation differentiable `s0..s1` luma asymmetric Gradient Magnitude Similarity
/// (`GMS_Y`, `L1 + L4`) and `C^1` bounded Laplacian HF overshoot (`HF_gain`, `L1`).
///
/// Operates directly on positive-XYB luma planes `y1` (`RefChannel::xyb1`) and `y2`
/// (`xyb2[1]`), adding zero extra reference or scratch memory even at 21 MP. When
/// `grad_out` is `Some((g_y, h_y))`, accumulates exact reverse-mode gradients into
/// `g_pos[1]` and positive diagonal Gauss-Newton curvature into `h_hp_pos[1]`.
pub(super) fn eval_gms_hf_and_accum(
    scale_idx: usize,
    cfg: JxlPsyConfig,
    y1: &[f32],
    y2: &[f32],
    w: usize,
    h: usize,
    grad_out: Option<(&mut [f32], &mut [f32])>,
) -> f64 {
    if scale_idx >= 2 || w < 3 || h < 3 {
        return 0.0;
    }
    let (wg1_base, wg4_base) = GMS_WEIGHTS[scale_idx];
    let wg1 = cfg.gms_w * wg1_base;
    let wg4 = cfg.gms_w * wg4_base;
    let whf = cfg.hf_gain_w * HF_GAIN_WEIGHTS[scale_idx];
    let do_gms = wg1 > 0.0 || wg4 > 0.0;
    let do_hf = whf > 0.0;
    if !do_gms && !do_hf {
        return 0.0;
    }
    let n = w * h;
    if y1.len() < n || y2.len() < n {
        return 0.0;
    }

    let m = (w - 2) * (h - 2);
    let inv_m = 1.0 / m as f64;
    let mut sum_g1 = 0.0f64;
    let mut sum_g4 = 0.0f64;
    let mut sum_hf = 0.0f64;

    // Pass 1: streaming interior forward accumulation (0 heap bytes).
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let i = row + x;
            let l1 = y1[i - 1] as f64;
            let r1 = y1[i + 1] as f64;
            let u1 = y1[i - w] as f64;
            let d1 = y1[i + w] as f64;
            let l2 = y2[i - 1] as f64;
            let r2 = y2[i + 1] as f64;
            let u2 = y2[i - w] as f64;
            let d2 = y2[i + w] as f64;

            if do_gms {
                let gx1 = r1 - l1;
                let gy1 = d1 - u1;
                let g1 = (gx1 * gx1 + gy1 * gy1 + GMS_EPS).sqrt();
                let gx2 = r2 - l2;
                let gy2 = d2 - u2;
                let g2 = (gx2 * gx2 + gy2 * gy2 + GMS_EPS).sqrt();
                let dg = g2 - g1;
                let denom = g1 * g1 + g2 * g2 + GMS_C;
                let asym = if dg > 0.0 { GMS_ASYM } else { 1.0 };
                let u = asym * (dg * dg) / denom;
                sum_g1 += u;
                sum_g4 += to_4th(u);
            }
            if do_hf {
                let hf1 = y1[i] as f64 - 0.25 * (l1 + r1 + u1 + d1);
                let hf2 = y2[i] as f64 - 0.25 * (l2 + r2 + u2 + d2);
                let e1 = hf1 * hf1;
                let e2 = hf2 * hf2;
                if e2 > e1 {
                    let ex = (e2 - e1) / (e2 + e1 + HF_GAIN_C);
                    sum_hf += ex * ex;
                }
            }
        }
    }

    let l1_g = inv_m * sum_g1;
    let l4_g = (inv_m * sum_g4).sqrt().sqrt();
    let l1_hf = inv_m * sum_hf;
    let loss = wg1 * l1_g + wg4 * l4_g + whf * l1_hf;

    let Some((g_y, h_y)) = grad_out else {
        return loss;
    };
    if g_y.len() < n || h_y.len() < n {
        return loss;
    }

    // Pass 2: exact reverse-mode gradient into g_pos[1] + positive curvature into h_hp_pos[1].
    let wg1_m = wg1 * inv_m;
    let wg4_m = if wg4 > 0.0 && l4_g > 1e-12 {
        wg4 * inv_m / (l4_g * l4_g * l4_g)
    } else {
        0.0
    };
    let l4_g_fl = l4_g.max(1e-4);
    let ug_clean = wg1_m + wg4_m * l4_g_fl * l4_g_fl * l4_g_fl;
    let whf_m = whf * inv_m;

    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let i = row + x;
            let l1 = y1[i - 1] as f64;
            let r1 = y1[i + 1] as f64;
            let u1 = y1[i - w] as f64;
            let d1 = y1[i + w] as f64;
            let l2 = y2[i - 1] as f64;
            let r2 = y2[i + 1] as f64;
            let u2 = y2[i - w] as f64;
            let d2 = y2[i + w] as f64;

            if do_gms {
                let gx1 = r1 - l1;
                let gy1 = d1 - u1;
                let g1 = (gx1 * gx1 + gy1 * gy1 + GMS_EPS).sqrt();
                let gx2 = r2 - l2;
                let gy2 = d2 - u2;
                let g2 = (gx2 * gx2 + gy2 * gy2 + GMS_EPS).sqrt();
                let dg = g2 - g1;
                let denom = g1 * g1 + g2 * g2 + GMS_C;
                let asym = if dg > 0.0 { GMS_ASYM } else { 1.0 };
                let u = asym * (dg * dg) / denom;
                let alpha = wg1_m + wg4_m * u * u * u;
                let du_dg2 =
                    alpha * asym * 2.0 * dg * (g1 * g1 + g1 * g2 + GMS_C) / (denom * denom);
                let inv_g2 = 1.0 / g2;
                let ggx = (du_dg2 * gx2 * inv_g2) as f32;
                let ggy = (du_dg2 * gy2 * inv_g2) as f32;
                g_y[i + 1] += ggx;
                g_y[i - 1] -= ggx;
                g_y[i + w] += ggy;
                g_y[i - w] -= ggy;

                let u_act = wg1_m + 7.0 * wg4_m * u * u * u;
                let cg = (ug_clean.max(u_act) * asym / denom) as f32;
                h_y[i + 1] += cg;
                h_y[i - 1] += cg;
                h_y[i + w] += cg;
                h_y[i - w] += cg;
            }
            if do_hf {
                let hf1 = y1[i] as f64 - 0.25 * (l1 + r1 + u1 + d1);
                let hf2 = y2[i] as f64 - 0.25 * (l2 + r2 + u2 + d2);
                let e1 = hf1 * hf1;
                let e2 = hf2 * hf2;
                if e2 > e1 {
                    let sum_e = e2 + e1 + HF_GAIN_C;
                    let inv_sum_e = 1.0 / sum_e;
                    let ex = (e2 - e1) * inv_sum_e;
                    let dex_dhf2 = 2.0 * hf2 * (2.0 * e1 + HF_GAIN_C) * inv_sum_e * inv_sum_e;
                    let ghf = (whf_m * 2.0 * ex * dex_dhf2) as f32;
                    let gn4 = -0.25 * ghf;
                    g_y[i] += ghf;
                    g_y[i - 1] += gn4;
                    g_y[i + 1] += gn4;
                    g_y[i - w] += gn4;
                    g_y[i + w] += gn4;

                    let chf = (whf_m * 2.0 * dex_dhf2 * dex_dhf2) as f32;
                    let cn4 = 0.0625 * chf;
                    h_y[i] += chf;
                    h_y[i - 1] += cn4;
                    h_y[i + 1] += cn4;
                    h_y[i - w] += cn4;
                    h_y[i + w] += cn4;
                }
            }
        }
    }

    loss
}

/// Zero-allocation, pure `no_std` multi-channel `2×2` Haar + Weber-masked local
/// perceptual visibility error per `8×8` block, designed to replace
/// `ButteraugliReference` inside `ssim2_rdo_refine_quant_field` (`-1.1 GiB` peak
/// RSS at 12 MP, zero external crate dependencies).
///
/// Combines:
/// - `Y` pixel & `2×2` Haar HF error with Weber variance masking + `2.0×` asymmetric
///   ringing penalty when `|recon_hf| > |ref_hf|`
/// - `X` & `B` `2×2` Haar chroma error with cross-channel luma masking
///   `1 / (1 + 2.5 * y_haar_mag)` (matching `ZensimProfile::B`)
/// - Local `L4` block pooling (`mean(v^2)`) matching `Butteraugli`'s `gamma=2` scaling.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_fast_psy_block_err(
    linear_rgb: &[f32],
    recon_r: &[f32],
    recon_g: &[f32],
    recon_b: &[f32],
    yref0: &RefChannel,
    iscale: f32,
    weber_floor: f32,
    width: usize,
    height: usize,
    padded_width: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    vis_block_err: &mut [f32],
) {
    let mu1 = &yref0.mu1;
    let s11 = &yref0.s11;
    vis_block_err.fill(0.0);

    let mut ref_blk = [[0.0f32; 3]; 64];
    let mut rec_blk = [[0.0f32; 3]; 64];

    for by in 0..ysize_blocks {
        let y0 = by * 8;
        let y1 = (y0 + 8).min(height);
        let bh = y1 - y0;
        for bx in 0..xsize_blocks {
            let x0 = bx * 8;
            let x1 = (x0 + 8).min(width);
            let bw = x1 - x0;

            for dy in 0..bh {
                let y = y0 + dy;
                let ref_row = y * width;
                let rec_row = y * padded_width;
                for dx in 0..bw {
                    let x = x0 + dx;
                    let ri = (ref_row + x) * 3;
                    let di = rec_row + x;
                    let slot = dy * bw + dx;
                    ref_blk[slot] = linear_rgb_to_pos_xyb(
                        linear_rgb[ri],
                        linear_rgb[ri + 1],
                        linear_rgb[ri + 2],
                        iscale,
                    );
                    rec_blk[slot] =
                        linear_rgb_to_pos_xyb(recon_r[di], recon_g[di], recon_b[di], iscale);
                }
            }

            // Evaluate 2x2 Haar cells inside the block (4x4 = 16 cells for full 8x8).
            let cy_cnt = bh / 2;
            let cx_cnt = bw / 2;
            let mut acc = 0.0f64;
            let mut cells = 0usize;

            if cy_cnt > 0 && cx_cnt > 0 {
                for cy in 0..cy_cnt {
                    let ly0 = 2 * cy;
                    let ly1 = ly0 + 1;
                    let gy0 = y0 + ly0;
                    for cx in 0..cx_cnt {
                        let lx0 = 2 * cx;
                        let lx1 = lx0 + 1;
                        let gx0 = x0 + lx0;

                        let s00 = ly0 * bw + lx0;
                        let s01 = ly0 * bw + lx1;
                        let s10 = ly1 * bw + lx0;
                        let s11_i = ly1 * bw + lx1;

                        let r00 = ref_blk[s00];
                        let r01 = ref_blk[s01];
                        let r10 = ref_blk[s10];
                        let r11 = ref_blk[s11_i];

                        let d00 = rec_blk[s00];
                        let d01 = rec_blk[s01];
                        let d10 = rec_blk[s10];
                        let d11 = rec_blk[s11_i];

                        // Weber-Fechner contrast mask: linear `c / (sigma + c)` inside `ey`,
                        // giving true quadratic `(c / (sigma + c))^2` after `acc += v * v` pooling
                        // (protecting smooth gradients without starving sharp sparse-subject edges),
                        // or legacy `1 / (1 + 6 * sigma)` when `weber_floor <= 0`.
                        let gi = gy0 * width + gx0;
                        let m = mu1[gi];
                        let var = (s11[gi] - m * m).max(0.0);
                        let sigma = var.sqrt();
                        let weber_inv = if weber_floor > 0.0 {
                            weber_floor / (sigma + weber_floor)
                        } else {
                            1.0 / (1.0 + 6.0 * sigma)
                        };

                        // Y Haar + asymmetric ringing penalty.
                        let (yh1, yv1, yd1, yll1) = haar2x2_f32(r00[1], r01[1], r10[1], r11[1]);
                        let (yh2, yv2, yd2, yll2) = haar2x2_f32(d00[1], d01[1], d10[1], d11[1]);
                        let y_hf1 = (yh1 * yh1 + yv1 * yv1 + yd1 * yd1).sqrt();
                        let mask_c = 1.0 / (1.0 + K_CHROMA_MASK * y_hf1);
                        let mc2 = mask_c * mask_c;

                        let dyh = yh2 - yh1;
                        let dyv = yv2 - yv1;
                        let dyd = yd2 - yd1;
                        let dyll = yll2 - yll1;
                        let ryh = (yh2.abs() - yh1.abs()).max(0.0);
                        let ryv = (yv2.abs() - yv1.abs()).max(0.0);
                        let ryd = (yd2.abs() - yd1.abs()).max(0.0);
                        let ey = (0.5 * dyll * dyll
                            + dyh * dyh
                            + dyv * dyv
                            + dyd * dyd
                            + 1.5 * (ryh * ryh + ryv * ryv + ryd * ryd))
                            * weber_inv;

                        // X Haar (luma-masked).
                        let (xh1, xv1, xd1, xll1) = haar2x2_f32(r00[0], r01[0], r10[0], r11[0]);
                        let (xh2, xv2, xd2, xll2) = haar2x2_f32(d00[0], d01[0], d10[0], d11[0]);
                        let dxh = xh2 - xh1;
                        let dxv = xv2 - xv1;
                        let dxd = xd2 - xd1;
                        let dxll = xll2 - xll1;
                        let ex = mc2 * (dxh * dxh + dxv * dxv + dxd * dxd + 0.35 * dxll * dxll);

                        // B Haar (luma-masked).
                        let (bh1, bv1, bd1, bll1) = haar2x2_f32(r00[2], r01[2], r10[2], r11[2]);
                        let (bh2, bv2, bd2, bll2) = haar2x2_f32(d00[2], d01[2], d10[2], d11[2]);
                        let dbh = bh2 - bh1;
                        let dbv = bv2 - bv1;
                        let dbd = bd2 - bd1;
                        let dbll = bll2 - bll1;
                        let eb = mc2 * (dbh * dbh + dbv * dbv + dbd * dbd + 0.50 * dbll * dbll);

                        let v = (ey + 0.25 * ex + 0.25 * eb) as f64;
                        acc += v * v;
                        cells += 1;
                    }
                }
            } else {
                // Edge sliver (<2px in width or height): fallback to pixel L4.
                for dy in 0..bh {
                    let gy = y0 + dy;
                    for dx in 0..bw {
                        let slot = dy * bw + dx;
                        let gi = gy * width + (x0 + dx);
                        let m = mu1[gi];
                        let var = (s11[gi] - m * m).max(0.0);
                        let sigma = var.sqrt();
                        let weber_inv = if weber_floor > 0.0 {
                            weber_floor / (sigma + weber_floor)
                        } else {
                            1.0 / (1.0 + 6.0 * sigma)
                        };
                        let r = ref_blk[slot];
                        let d = rec_blk[slot];
                        let dy_e = d[1] - r[1];
                        let dx_e = d[0] - r[0];
                        let db_e = d[2] - r[2];
                        let v = ((dy_e * dy_e + 0.25 * dx_e * dx_e + 0.25 * db_e * db_e)
                            * weber_inv) as f64;
                        acc += v * v;
                        cells += 1;
                    }
                }
            }

            vis_block_err[by * xsize_blocks + bx] = (acc / cells.max(1) as f64) as f32;
        }
    }
}
