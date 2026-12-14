// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Clean-room Exact Rate-Distortion Multi-Block AC Strategy Selector for
//! [`crate::api::LossyTuning::Ssim2`].
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, `no_std + alloc`, zero external
//! dependencies).
//!
//! Replaces the Butteraugli-tuned heuristic transform search with true
//! bottom-up 2D dynamic programming over independent 4×4-block (32×32-pixel)
//! superblocks, minimizing:
//!
//! `J(T) = D_ssim2_local(T) + (rd_acs_lambda_mul * global_lambda) * R_ans(T)`
//!
//! across all 17 VarDCT strategies up to 32×32:
//! - 1×1: `DCT8`, `DCT4X8`, `DCT8X4`, `DCT4X4`, `AFV0..3`, `DCT2X2`, `IDENTITY`
//! - 2×1 / 1×2: `DCT8X16`, `DCT16X8`
//! - 2×2: `DCT16X16`
//! - 4×1 / 1×4: `DCT8X32`, `DCT32X8`
//! - 4×2 / 2×4: `DCT16X32`, `DCT32X16`
//! - 4×4: `DCT32X32`
//!
//! Both `D_ssim2_local` (linearized multi-scale `s0..s3` positive-XYB SSIM +
//! EdgeDiff in exact `wsum` units) and `R_ans` (exact JXL ANS token bit cost
//! from a trained [`AnsCostTable`] with exact backward EOB truncation +
//! per-transform `ACMetadata` signaling overhead) live on the exact same
//! `wsum / bit` scale as `ssim2_rdo`'s `global_lambda`.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::type_complexity)]
use alloc::vec;
use alloc::vec::Vec;

use super::ac_context::{BlockCtxMap, compute_block_ctx_map};
use super::ac_entropy_model::{AcEntropyModel, FirstOwnerPrediction, FrameAc};
use super::ac_group::{
    ac_strategy_info, collect_ac_coefficients_into, get_coeff_order, predict_from_top_and_left,
};
use super::ac_strategy::{
    AcStrategyMap, COVERED_X, COVERED_Y, RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV1, RAW_STRATEGY_AFV2,
    RAW_STRATEGY_AFV3, RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8,
    RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X4, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32,
    RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8,
    RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32,
    RAW_STRATEGY_DCT64X64, RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128,
    RAW_STRATEGY_IDENTITY, STRATEGY_CODE_LUT, apply_idct_for_strategy,
};
use super::ac_trellis::{AnsCostTable, luma_band, nz_context, zd_offset};
use super::chroma_from_luma::{CflMap, ytob_ratio, ytox_ratio};
use super::coeff_order::{
    compute_custom_orders_with_tuning, count_zero_coefficients, get_custom_order,
};
use super::common::{
    BLOCK_DIM, DCT_BLOCK_SIZE, GROUP_DIM_IN_BLOCKS, TILE_DIM_IN_BLOCKS, div_ceil, pack_signed,
};
use super::dc_coding::clamped_gradient;
use super::dct::{
    dc_from_dct_8x16, dc_from_dct_8x32, dc_from_dct_16x8, dc_from_dct_16x16, dc_from_dct_16x32,
    dc_from_dct_32x8, dc_from_dct_32x16, dc_from_dct_32x32, dc_from_dct_32x32_lj,
    dc_from_dct_32x64, dc_from_dct_64x32, dc_from_dct_64x64, dc_from_dct_64x128,
    dc_from_dct_128x64, dc_from_dct_128x128,
};
use super::encoder::VarDctEncoder;
use super::frame::DistanceParams;
use super::quant::quant_weights_for;
use super::quantize::adjust_quant_bias;
use super::reconstruct::{
    gab_smooth_visible, reconstruct_xyb, restore_llf_from_dc, xyb_to_linear_rgb_planar,
};
use super::ssim2_adjoint::{
    MultiScaleCurv, Ssim2AdjointScratch, apply_epf_recording, epf_step_adjoint,
};
use super::ssim2_rdo::{
    ACTIVE_CHANNELS, K_C2, SSIM2_WEIGHTS, Ssim2L4Norms, Ssim2Ref, Ssim2Scratch,
};
use super::transform::TransformOutput;
use super::tuning_policy::Ssim2TuneKnobs;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
};
use crate::entropy_coding::token::Token;
use crate::error::Result;

const SMALL_1X1_STRATEGIES: [u8; 10] = [
    RAW_STRATEGY_DCT8,
    RAW_STRATEGY_DCT4X8,
    RAW_STRATEGY_DCT8X4,
    RAW_STRATEGY_DCT4X4,
    RAW_STRATEGY_AFV0,
    RAW_STRATEGY_AFV1,
    RAW_STRATEGY_AFV2,
    RAW_STRATEGY_AFV3,
    RAW_STRATEGY_DCT2X2,
    RAW_STRATEGY_IDENTITY,
];

/// Precomputed per-(scale, channel) linearized SSIM2 weights in exact `wsum` units (s=0..5).
struct LinearizedSsim2Weights {
    u1_s: [[f64; 3]; 5],
    u4_s: [[f64; 3]; 5],
    u4_a: [[f64; 3]; 5],
    u4_d: [[f64; 3]; 5],
}

impl LinearizedSsim2Weights {
    fn from_ref_and_norms(sref: &Ssim2Ref, norms: &Ssim2L4Norms) -> Self {
        let mut u1_s = [[0.0f64; 3]; 5];
        let mut u4_s = [[0.0f64; 3]; 5];
        let mut u4_a = [[0.0f64; 3]; 5];
        let mut u4_d = [[0.0f64; 3]; 5];
        for s in 0..5.min(sref.scales.len()) {
            let sc = &sref.scales[s];
            let inv_n = 1.0 / (sc.w * sc.h).max(1) as f64;
            for c in 0..3 {
                let base = (c * 6 + s) * 6;
                let w1_s = SSIM2_WEIGHTS[base];
                let w4_s = SSIM2_WEIGHTS[base + 3];
                let w4_a = SSIM2_WEIGHTS[base + 4];
                let w4_d = SSIM2_WEIGHTS[base + 5];
                let m_s = norms.l4[s][c][0].max(0.015);
                let m_a = norms.l4[s][c][1].max(0.015);
                let m_d = norms.l4[s][c][2].max(0.015);
                u1_s[s][c] = w1_s * inv_n;
                u4_s[s][c] = w4_s * inv_n / (4.0 * m_s * m_s * m_s);
                u4_a[s][c] = w4_a * inv_n / (4.0 * m_a * m_a * m_a);
                u4_d[s][c] = w4_d * inv_n / (4.0 * m_d * m_d * m_d);
            }
        }
        Self {
            u1_s,
            u4_s,
            u4_a,
            u4_d,
        }
    }
}

/// Empirical causal Gradient-predictor DC rate model + Pass-1 DC borders + block-context
/// occupancy counts for apples-to-apples multi-scale RD comparisons (`DCT8..DCT128`).
struct DcRdCtx<'a> {
    pass1_qdc: &'a [Vec<Vec<i32>>; 3],
    /// Empirical `-log2 P(|res|)` (+ 1 sign bit for nonzero) learned from Pass-1 DC residuals.
    dc_bits_lut: [[f32; 65]; 3],
    dc_rate_mul: f64,
    /// Number of Pass-1 blocks that populated each `block_ctx` (used to fall back off empty
    /// `DCT64`/`DCT128` ANS histograms).
    bctx_counts: Vec<usize>,
}

impl<'a> DcRdCtx<'a> {
    fn from_pass1(
        pass1_qdc: &'a [Vec<Vec<i32>>; 3],
        xsize_blocks: usize,
        ysize_blocks: usize,
        dc_rate_mul: f64,
        bctx_counts: Vec<usize>,
    ) -> Self {
        let mut dc_bits_lut = [[0.0f32; 65]; 3];
        for c in 0..3 {
            let mut counts = [1u32; 65]; // Laplace-smoothed empirical histogram
            let mut total = 65u64;
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    let pred = if bx == 0 && by == 0 {
                        0
                    } else if by == 0 {
                        pass1_qdc[c][0][bx - 1]
                    } else if bx == 0 {
                        pass1_qdc[c][by - 1][0]
                    } else {
                        clamped_gradient(
                            pass1_qdc[c][by - 1][bx],
                            pass1_qdc[c][by][bx - 1],
                            pass1_qdc[c][by - 1][bx - 1],
                        )
                    };
                    let mag = (pass1_qdc[c][by][bx] - pred).unsigned_abs().min(64) as usize;
                    counts[mag] += 1;
                    total += 1;
                }
            }
            let log_tot = (total as f32).log2();
            dc_bits_lut[c][0] = (log_tot - (counts[0] as f32).log2()).max(0.15);
            for mag in 1..65 {
                // Magnitude entropy + 1 sign bit.
                dc_bits_lut[c][mag] = (log_tot - (counts[mag] as f32).log2()).max(0.5) + 1.0;
            }
        }
        Self {
            pass1_qdc,
            dc_bits_lut,
            dc_rate_mul,
            bctx_counts,
        }
    }

    #[inline(always)]
    fn res_bits(&self, c: usize, res: i32) -> f32 {
        let mag = res.unsigned_abs() as usize;
        if mag < 65 {
            self.dc_bits_lut[c][mag]
        } else {
            self.dc_bits_lut[c][64] + 2.0 * ((mag as f32) * (1.0 / 64.0)).log2()
        }
    }
}

/// Extract row-major `covered_x × covered_y` raw float DC grid from `dct_coeffs` for any
/// VarDCT strategy (matching `transform.rs`).
#[inline]
fn extract_dc_for_strategy(raw_strategy: u8, coeffs: &[f32], strict_dct: bool, out: &mut [f32]) {
    match raw_strategy {
        RAW_STRATEGY_DCT8
        | RAW_STRATEGY_DCT4X8
        | RAW_STRATEGY_DCT8X4
        | RAW_STRATEGY_DCT4X4
        | RAW_STRATEGY_AFV0
        | RAW_STRATEGY_AFV1
        | RAW_STRATEGY_AFV2
        | RAW_STRATEGY_AFV3
        | RAW_STRATEGY_IDENTITY
        | RAW_STRATEGY_DCT2X2 => {
            out[0] = coeffs[0];
        }
        RAW_STRATEGY_DCT16X8 => {
            let arr: &[f32; 128] = coeffs[..128].try_into().unwrap();
            out[..2].copy_from_slice(&dc_from_dct_16x8(arr));
        }
        RAW_STRATEGY_DCT8X16 => {
            let arr: &[f32; 128] = coeffs[..128].try_into().unwrap();
            out[..2].copy_from_slice(&dc_from_dct_8x16(arr));
        }
        RAW_STRATEGY_DCT16X16 => {
            let arr: &[f32; 256] = coeffs[..256].try_into().unwrap();
            out[..4].copy_from_slice(&dc_from_dct_16x16(arr));
        }
        RAW_STRATEGY_DCT32X8 => {
            let arr: &[f32; 256] = coeffs[..256].try_into().unwrap();
            out[..4].copy_from_slice(&dc_from_dct_32x8(arr));
        }
        RAW_STRATEGY_DCT8X32 => {
            let arr: &[f32; 256] = coeffs[..256].try_into().unwrap();
            out[..4].copy_from_slice(&dc_from_dct_8x32(arr));
        }
        RAW_STRATEGY_DCT32X16 => {
            let arr: &[f32; 512] = coeffs[..512].try_into().unwrap();
            out[..8].copy_from_slice(&dc_from_dct_32x16(arr));
        }
        RAW_STRATEGY_DCT16X32 => {
            let arr: &[f32; 512] = coeffs[..512].try_into().unwrap();
            out[..8].copy_from_slice(&dc_from_dct_16x32(arr));
        }
        RAW_STRATEGY_DCT32X32 => {
            let arr: &[f32; 1024] = coeffs[..1024].try_into().unwrap();
            let dcs = if strict_dct {
                dc_from_dct_32x32_lj(arr)
            } else {
                dc_from_dct_32x32(arr)
            };
            out[..16].copy_from_slice(&dcs);
        }
        RAW_STRATEGY_DCT64X64 => {
            out[..64].copy_from_slice(&dc_from_dct_64x64(coeffs));
        }
        RAW_STRATEGY_DCT64X32 => {
            out[..32].copy_from_slice(&dc_from_dct_64x32(coeffs));
        }
        RAW_STRATEGY_DCT32X64 => {
            out[..32].copy_from_slice(&dc_from_dct_32x64(coeffs));
        }
        RAW_STRATEGY_DCT128X128 => {
            out[..256].copy_from_slice(&dc_from_dct_128x128(coeffs));
        }
        RAW_STRATEGY_DCT128X64 => {
            out[..128].copy_from_slice(&dc_from_dct_128x64(coeffs));
        }
        RAW_STRATEGY_DCT64X128 => {
            out[..128].copy_from_slice(&dc_from_dct_64x128(coeffs));
        }
        _ => {
            out[0] = coeffs[0];
        }
    }
}

#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
pub(super) mod edge_isolation;
#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
#[path = "layout_hierarchy.rs"]
mod hierarchy;
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
pub(super) mod retained;

#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
mod causal_qf;
#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
mod metadata;
#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
mod texture;

/// Per-worker reusable heap-backed scratch for exact-RD transform candidate evaluation (up to 128x128).
struct RdEvalScratch {
    dct: [Vec<f32>; 3],
    forward: Option<ForwardDctCache>,
    err_coeffs: [Vec<f32>; 3],
    err_px: [Vec<f32>; 3],
    epf_tmp: [Vec<f32>; 3],
    llf_tmp: Vec<f32>,
    dc_float: [[f32; 256]; 3],
    dc_q: [[i32; 256]; 3],
    dc_deq_grid: [Vec<f32>; 3],
    dummy_qdc_by_w: [Vec<Vec<i32>>; 17],
    dq_y: Vec<f32>,
    q_scan: Vec<i32>,
    vals: Vec<f32>,
    nz_pos: Vec<usize>,
    tok_bits: Vec<f32>,
    zero_bits: Vec<f32>,
    // Downsampled error planes for s1 (max 64x64), s2 (max 32x32), s3 (max 16x16)
    e1_y: Vec<f32>,
    e1_x: Vec<f32>,
    e2_y: Vec<f32>,
    e2_x: Vec<f32>,
    e3_y: Vec<f32>,
    e3_x: Vec<f32>,
    e3_b: Vec<f32>,
    // Multi-scale spatial delta buffers for exact adjoint transform RD (s1..s5 across X/Y/B)
    dx1: [Vec<f32>; 3],
    dx2: [Vec<f32>; 3],
    dx3: [Vec<f32>; 3],
    dx4: [Vec<f32>; 3],
    dx5: [Vec<f32>; 3],
}

struct ForwardDctCache {
    // Worker scratch is created for a single frame and transform math profile.
    site: Option<(usize, usize, u8)>,
    chroma: [Vec<f32>; 2],
}

impl RdEvalScratch {
    fn new() -> Self {
        Self {
            dct: [vec![0.0; 16384], vec![0.0; 16384], vec![0.0; 16384]],
            forward: None,
            err_coeffs: [vec![0.0; 16384], vec![0.0; 16384], vec![0.0; 16384]],
            err_px: [vec![0.0; 16384], vec![0.0; 16384], vec![0.0; 16384]],
            epf_tmp: [vec![0.0; 16384], vec![0.0; 16384], vec![0.0; 16384]],
            llf_tmp: vec![0.0; 16384],
            dc_float: [[0.0; 256]; 3],
            dc_q: [[0; 256]; 3],
            dc_deq_grid: [vec![0.0; 256], vec![0.0; 256], vec![0.0; 256]],
            dummy_qdc_by_w: core::array::from_fn(|w| vec![vec![0i32; w.max(1)]]),
            dq_y: vec![0.0; 16384],
            q_scan: vec![0; 16384],
            vals: vec![0.0; 16384],
            nz_pos: Vec::with_capacity(512),
            tok_bits: Vec::with_capacity(16384),
            zero_bits: Vec::with_capacity(16384),
            e1_y: vec![0.0; 4096],
            e1_x: vec![0.0; 4096],
            e2_y: vec![0.0; 1024],
            e2_x: vec![0.0; 1024],
            e3_y: vec![0.0; 256],
            e3_x: vec![0.0; 256],
            e3_b: vec![0.0; 256],
            dx1: [vec![0.0; 4096], vec![0.0; 4096], vec![0.0; 4096]],
            dx2: [vec![0.0; 1024], vec![0.0; 1024], vec![0.0; 1024]],
            dx3: [vec![0.0; 256], vec![0.0; 256], vec![0.0; 256]],
            dx4: [vec![0.0; 64], vec![0.0; 64], vec![0.0; 64]],
            dx5: [vec![0.0; 16], vec![0.0; 16], vec![0.0; 16]],
        }
    }

    fn for_layout(reuse_forward: bool) -> Self {
        let mut scratch = Self::new();
        if reuse_forward {
            scratch.forward = Some(ForwardDctCache {
                site: None,
                chroma: core::array::from_fn(|_| vec![0.0; 16384]),
            });
        }
        scratch
    }
}

/// Exact 6-scale + `EPF^T` adjoint context computed once on the Pass-1 reconstruction,
/// enabling apples-to-apples multi-scale quadratic `Δwsum(T)` evaluation across ALL
/// transform sizes (`1×1` up to `8×8`) and ALL distances (`d = 0.5 .. 12.0`).
struct AdjointRdCtx {
    recon_xyb: [Vec<f32>; 3],
    dc_bias: [Vec<f32>; 3],
    g_xyb: [Vec<f32>; 3],
    curv: MultiScaleCurv,
    xsize_blocks: usize,
    kappa: f64,
}

/// Evaluate exact 6-scale + `EPF^T` quadratic distortion change `Δwsum(T)` relative to
/// the Pass-1 reconstruction for a candidate transform's `sc.err_px` over `(bx, by)`.
#[allow(clippy::too_many_arguments)]
fn eval_adjoint_delta_wsum(
    adj: &AdjointRdCtx,
    xyb: [&[f32]; 3],
    padded_width: usize,
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    covered_x: usize,
    covered_y: usize,
    has_exact_llf: bool,
    sc: &mut RdEvalScratch,
) -> f64 {
    let pix_w = covered_x * BLOCK_DIM;
    let pix_h = covered_y * BLOCK_DIM;
    let px0 = bx * BLOCK_DIM;
    let py0 = by * BLOCK_DIM;
    let vis_w = width.saturating_sub(px0).min(pix_w);
    let vis_h = height.saturating_sub(py0).min(pix_h);
    if vis_w == 0 || vis_h == 0 {
        return 0.0;
    }

    // 1) Convert `err_px` into exact pre-EPF delta `dx0 = recon_cand - recon_xyb`
    //    and accumulate exact 1st-order derivative `d_lin = <g_xyb, dx0>` across all 3 channels.
    //    When `has_exact_llf` is true, `err_px` ALREADY includes the candidate's quantized DC +
    //    `restore_llf_from_dc` error (so we omit Pass-1 `dc_bias` to avoid double counting!).
    let mut d_lin = 0.0f64;
    for c in 0..3 {
        let g_p = &adj.g_xyb[c];
        let rec_p = &adj.recon_xyb[c];
        let src_p = xyb[c];
        let bias_p = &adj.dc_bias[c];
        let dx0 = &mut sc.err_px[c];
        for y in 0..pix_h {
            let er = y * pix_w;
            if y < vis_h {
                let pr = (py0 + y) * padded_width + px0;
                if has_exact_llf {
                    for x in 0..vis_w {
                        let p = pr + x;
                        let dx = (src_p[p] + dx0[er + x]) - rec_p[p];
                        dx0[er + x] = dx;
                        d_lin += g_p[p] as f64 * dx as f64;
                    }
                } else {
                    let by_blk = by + (y >> 3);
                    let blk_row = by_blk * adj.xsize_blocks + bx;
                    for x in 0..vis_w {
                        let p = pr + x;
                        let blk = blk_row + (x >> 3);
                        let dx = (src_p[p] + bias_p[blk] + dx0[er + x]) - rec_p[p];
                        dx0[er + x] = dx;
                        d_lin += g_p[p] as f64 * dx as f64;
                    }
                }
                for x in vis_w..pix_w {
                    dx0[er + x] = 0.0;
                }
            } else {
                dx0[er..er + pix_w].fill(0.0);
            }
        }
    }

    // 2) Box-downsample `dx0` across scales s=1, 2, 3, 4, 5 (exact match to SSIMULACRA2 pyramid).
    let w1 = pix_w / 2;
    let h1 = pix_h / 2;
    let w2 = w1 / 2;
    let h2 = h1 / 2;
    let w3 = covered_x;
    let h3 = covered_y;
    let w4 = (w3 / 2).max(1);
    let h4 = (h3 / 2).max(1);
    let area4 = (w3.min(2) * h3.min(2)) as f64 * 0.25;
    let w5 = (w4 / 2).max(1);
    let h5 = (h4 / 2).max(1);
    let area5 = (w3.min(4) * h3.min(4)) as f64 * 0.0625;

    for c in 0..3 {
        let dx0 = &sc.err_px[c];
        let dx1 = &mut sc.dx1[c];
        for y in 0..h1 {
            let r0 = (2 * y) * pix_w;
            let r1 = r0 + pix_w;
            let dst = y * w1;
            for x in 0..w1 {
                let x2 = 2 * x;
                dx1[dst + x] =
                    0.25 * (dx0[r0 + x2] + dx0[r0 + x2 + 1] + dx0[r1 + x2] + dx0[r1 + x2 + 1]);
            }
        }
        let dx2 = &mut sc.dx2[c];
        for y in 0..h2 {
            let r0 = (2 * y) * w1;
            let r1 = r0 + w1;
            let dst = y * w2;
            for x in 0..w2 {
                let x2 = 2 * x;
                dx2[dst + x] =
                    0.25 * (dx1[r0 + x2] + dx1[r0 + x2 + 1] + dx1[r1 + x2] + dx1[r1 + x2 + 1]);
            }
        }
        let dx3 = &mut sc.dx3[c];
        for y in 0..h3 {
            let r0 = (2 * y) * w2;
            let r1 = r0 + w2;
            let dst = y * w3;
            for x in 0..w3 {
                let x2 = 2 * x;
                dx3[dst + x] =
                    0.25 * (dx2[r0 + x2] + dx2[r0 + x2 + 1] + dx2[r1 + x2] + dx2[r1 + x2 + 1]);
            }
        }
        let dx4 = &mut sc.dx4[c];
        for y in 0..h4 {
            let y0 = 2 * y;
            let y1 = (y0 + 1).min(h3 - 1);
            let dst = y * w4;
            for x in 0..w4 {
                let x0 = 2 * x;
                let x1 = (x0 + 1).min(w3 - 1);
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        acc += dx3[yy * w3 + xx];
                        cnt += 1.0;
                    }
                }
                dx4[dst + x] = acc / cnt;
            }
        }
        let dx5 = &mut sc.dx5[c];
        for y in 0..h5 {
            let y0 = 2 * y;
            let y1 = (y0 + 1).min(h4 - 1);
            let dst = y * w5;
            for x in 0..w5 {
                let x0 = 2 * x;
                let x1 = (x0 + 1).min(w4 - 1);
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        acc += dx4[yy * w4 + xx];
                        cnt += 1.0;
                    }
                }
                dx5[dst + x] = acc / cnt;
            }
        }
    }

    // 3) Accumulate exact per-scale LP/HP positive Gauss-Newton curvature across active scales s=0..6.
    let mut d_quad = 0.0f64;
    let n_sc = adj.curv.dims.len().min(6);
    let half_k = 0.5 * adj.kappa;

    // Scale 0 (1x): Y only
    if n_sc > 0 && ACTIVE_CHANNELS[0][1] {
        let (sw, sh) = adj.curv.dims[0];
        let hlp = &adj.curv.h_lp[0][1];
        let hhp = &adj.curv.h_hp[0][1];
        let dx0 = &sc.err_px[1];
        let dx1 = &sc.dx1[1];
        let vw = sw.saturating_sub(px0).min(vis_w);
        let vh = sh.saturating_sub(py0).min(vis_h);
        let mut acc = 0.0f64;
        for y in 0..vh {
            let sr = (py0 + y) * sw + px0;
            let dr = y * pix_w;
            let lr = (y >> 1) * w1;
            for x in 0..vw {
                let v = dx0[dr + x];
                let lp = dx1[lr + (x >> 1)];
                let hp = v - lp;
                let si = sr + x;
                acc += hlp[si] as f64 * (lp as f64 * lp as f64)
                    + hhp[si] as f64 * (hp as f64 * hp as f64);
            }
        }
        d_quad += half_k * acc;
    }

    // Scale 1 (2x): X, Y
    if n_sc > 1 {
        let (sw, sh) = adj.curv.dims[1];
        let sx0 = px0 >> 1;
        let sy0 = py0 >> 1;
        let vw = sw.saturating_sub(sx0).min(w1);
        let vh = sh.saturating_sub(sy0).min(h1);
        for c in 0..3 {
            if !ACTIVE_CHANNELS[1][c] {
                continue;
            }
            let hlp = &adj.curv.h_lp[1][c];
            let hhp = &adj.curv.h_hp[1][c];
            let dx1 = &sc.dx1[c];
            let dx2 = &sc.dx2[c];
            let mut acc = 0.0f64;
            for y in 0..vh {
                let sr = (sy0 + y) * sw + sx0;
                let dr = y * w1;
                let lr = (y >> 1) * w2;
                for x in 0..vw {
                    let v = dx1[dr + x];
                    let lp = dx2[lr + (x >> 1)];
                    let hp = v - lp;
                    let si = sr + x;
                    acc += hlp[si] as f64 * (lp as f64 * lp as f64)
                        + hhp[si] as f64 * (hp as f64 * hp as f64);
                }
            }
            d_quad += half_k * acc;
        }
    }

    // Scale 2 (4x): X, Y
    if n_sc > 2 {
        let (sw, sh) = adj.curv.dims[2];
        let sx0 = px0 >> 2;
        let sy0 = py0 >> 2;
        let vw = sw.saturating_sub(sx0).min(w2);
        let vh = sh.saturating_sub(sy0).min(h2);
        for c in 0..3 {
            if !ACTIVE_CHANNELS[2][c] {
                continue;
            }
            let hlp = &adj.curv.h_lp[2][c];
            let hhp = &adj.curv.h_hp[2][c];
            let dx2 = &sc.dx2[c];
            let dx3 = &sc.dx3[c];
            let mut acc = 0.0f64;
            for y in 0..vh {
                let sr = (sy0 + y) * sw + sx0;
                let dr = y * w2;
                let lr = (y >> 1) * w3;
                for x in 0..vw {
                    let v = dx2[dr + x];
                    let lp = dx3[lr + (x >> 1)];
                    let hp = v - lp;
                    let si = sr + x;
                    acc += hlp[si] as f64 * (lp as f64 * lp as f64)
                        + hhp[si] as f64 * (hp as f64 * hp as f64);
                }
            }
            d_quad += half_k * acc;
        }
    }

    // Scale 3 (8x): X, Y, B
    if n_sc > 3 {
        let (sw, sh) = adj.curv.dims[3];
        let sx0 = px0 >> 3;
        let sy0 = py0 >> 3;
        let vw = sw.saturating_sub(sx0).min(w3);
        let vh = sh.saturating_sub(sy0).min(h3);
        for c in 0..3 {
            if !ACTIVE_CHANNELS[3][c] {
                continue;
            }
            let hlp = &adj.curv.h_lp[3][c];
            let hhp = &adj.curv.h_hp[3][c];
            let dx3 = &sc.dx3[c];
            let dx4 = &sc.dx4[c];
            let mut acc = 0.0f64;
            for y in 0..vh {
                let sr = (sy0 + y) * sw + sx0;
                let dr = y * w3;
                let lr = (y >> 1).min(h4 - 1) * w4;
                for x in 0..vw {
                    let v = dx3[dr + x];
                    let lp = dx4[lr + (x >> 1).min(w4 - 1)];
                    let hp = v - lp;
                    let si = sr + x;
                    acc += hlp[si] as f64 * (lp as f64 * lp as f64)
                        + hhp[si] as f64 * (hp as f64 * hp as f64);
                }
            }
            d_quad += half_k * acc;
        }
    }

    // Scale 4 (16x): X, Y, B (huge B s4 = 266.4 + Y s4 = 79.6!)
    if n_sc > 4 {
        let (sw, sh) = adj.curv.dims[4];
        let sx0 = px0 >> 4;
        let sy0 = py0 >> 4;
        let vw = sw.saturating_sub(sx0).min(w4);
        let vh = sh.saturating_sub(sy0).min(h4);
        for c in 0..3 {
            if !ACTIVE_CHANNELS[4][c] {
                continue;
            }
            let hlp = &adj.curv.h_lp[4][c];
            let hhp = &adj.curv.h_hp[4][c];
            let dx4 = &sc.dx4[c];
            let dx5 = &sc.dx5[c];
            let mut acc = 0.0f64;
            if n_sc > 5 {
                for y in 0..vh {
                    let sr = (sy0 + y) * sw + sx0;
                    let dr = y * w4;
                    let lr = (y >> 1).min(h5 - 1) * w5;
                    for x in 0..vw {
                        let v = dx4[dr + x];
                        let lp = dx5[lr + (x >> 1).min(w5 - 1)];
                        let hp = v - lp;
                        let si = sr + x;
                        acc += hlp[si] as f64 * (lp as f64 * lp as f64)
                            + hhp[si] as f64 * (hp as f64 * hp as f64);
                    }
                }
            } else {
                for y in 0..vh {
                    let sr = (sy0 + y) * sw + sx0;
                    let dr = y * w4;
                    for x in 0..vw {
                        let v = dx4[dr + x] as f64;
                        let si = sr + x;
                        acc += (hlp[si] as f64 + hhp[si] as f64) * (v * v);
                    }
                }
            }
            d_quad += half_k * area4 * acc;
        }
    }

    // Scale 5 (32x): Y, B (critical on 1 MP..12 MP large smooth transforms DCT64/DCT128!)
    if n_sc > 5 {
        let (sw, sh) = adj.curv.dims[5];
        let sx0 = px0 >> 5;
        let sy0 = py0 >> 5;
        let vw = sw.saturating_sub(sx0).min(w5);
        let vh = sh.saturating_sub(sy0).min(h5);
        for c in 0..3 {
            if !ACTIVE_CHANNELS[5][c] {
                continue;
            }
            let hlp = &adj.curv.h_lp[5][c];
            let hhp = &adj.curv.h_hp[5][c];
            let dx5 = &sc.dx5[c];
            let mut acc = 0.0f64;
            for y in 0..vh {
                let sr = (sy0 + y) * sw + sx0;
                let dr = y * w5;
                for x in 0..vw {
                    let v = dx5[dr + x] as f64;
                    let si = sr + x;
                    acc += (hlp[si] as f64 + hhp[si] as f64) * (v * v);
                }
            }
            d_quad += half_k * area5 * acc;
        }
    }

    d_lin + d_quad
}

#[inline(never)]
fn apply_dct_noinline(
    plane: &[f32],
    padded_width: usize,
    bx: usize,
    by: usize,
    raw_strategy: u8,
    out: &mut [f32],
    strict_dct: bool,
) {
    VarDctEncoder::apply_dct(plane, padded_width, bx, by, raw_strategy, out, strict_dct);
}

#[inline(never)]
fn apply_idct_noinline(raw_strategy: u8, err_coeffs: &[f32], err_px: &mut [f32], strict_dct: bool) {
    apply_idct_for_strategy(raw_strategy, err_coeffs, err_px, strict_dct);
}

#[inline(always)]
fn pow4_f64(mut x: f64) -> f64 {
    x *= x;
    x *= x;
    x
}

/// Quantize one channel's AC coefficients (`sc.dct[channel]`) with fast exact-ANS
/// backward EOB truncation, writing `dq - orig` into `sc.err_coeffs[channel]`
/// and returning the estimated ANS bits and retained nonzero count.
#[allow(clippy::too_many_arguments)]
fn quantize_and_price_channel(
    weights: &[f32],
    qac_qm: f32,
    channel: usize,
    raw_strategy: u8,
    order: &[u32],
    block_ctx: usize,
    num_ctxs: usize,
    pred_nzeros: usize,
    ans_cost: &AnsCostTable,
    trellis_lambda: f32,
    init_dz: f32,
    save_dq_y: bool,
    luma_harmonics: Option<usize>,
    sc: &mut RdEvalScratch,
) -> (f64, usize) {
    let (cx_o, cy_o, covered_blocks, log2_cb, _) = ac_strategy_info(raw_strategy);
    let size = (cx_o * cy_o * DCT_BLOCK_SIZE).min(order.len());
    let n_ac = size.saturating_sub(covered_blocks);
    let inv_qac = 1.0 / qac_qm.max(1e-12);

    // Zero LLF error (DC is coded independently).
    for k in 0..covered_blocks {
        let pos = order[k] as usize;
        sc.err_coeffs[channel][pos] = 0.0;
    }

    let mut total_nz = 0usize;
    let mut last_nz_rel = 0usize;
    let llf = (cx_o.max(cy_o), cx_o.min(cy_o));
    let width = llf.0 * BLOCK_DIM;
    for rel in 0..n_ac {
        let pos = order[covered_blocks + rel] as usize;
        let c0 = sc.dct[channel][pos];
        let val = c0 * (qac_qm / weights[pos]);
        sc.vals[rel] = val;
        let aval = val.abs();
        if aval >= init_dz
            && luma_harmonics.is_none_or(|harmonics| {
                pos % width < luma_band::row_prefix(pos / width, llf, harmonics)
            })
        {
            let mag = (aval + 0.5).floor() as i32;
            let q = if val >= 0.0 { mag.max(1) } else { -mag.max(1) };
            sc.q_scan[rel] = q;
            total_nz += 1;
            last_nz_rel = rel;
        } else {
            sc.q_scan[rel] = 0;
        }
    }

    let nzero_ctx = nz_context(pred_nzeros, block_ctx, num_ctxs);
    let histo_offset = zd_offset(block_ctx, num_ctxs);

    let final_bits: f64;
    let retained;
    if total_nz == 0 {
        final_bits = ans_cost.token_bits(nzero_ctx, 0) as f64;
        retained = 0;
    } else {
        let end_rel = last_nz_rel + 1;
        sc.nz_pos.clear();
        sc.tok_bits.resize(end_rel, 0.0);
        sc.zero_bits.resize(end_rel, 0.0);

        let mut nz_left = total_nz;
        let mut prev = if nz_left > size / 16 { 0 } else { 1 };
        let mut total_tok_bits = 0.0f32;
        for rel in 0..end_rel {
            let k = covered_blocks + rel;
            let ctx = histo_offset
                + super::ac_context::zero_density_context(
                    nz_left,
                    k,
                    covered_blocks,
                    log2_cb,
                    prev,
                );
            let q = sc.q_scan[rel];
            if q != 0 {
                let b = ans_cost.token_bits(ctx, pack_signed(q));
                sc.tok_bits[rel] = b;
                total_tok_bits += b;
                sc.nz_pos.push(rel);
                prev = 1;
                nz_left -= 1;
            } else {
                let b = ans_cost.token_bits(ctx, 0);
                sc.zero_bits[rel] = b;
                total_tok_bits += b;
                prev = 0;
            }
        }
        let m = sc.nz_pos.len();
        let base_hdr = ans_cost.token_bits(nzero_ctx, m as u32);
        let mut best_keep = m;
        let mut best_saved_bits = 0.0f32;
        if trellis_lambda > 0.0 && m > 0 {
            let mut cum_delta_d = 0.0f32;
            let mut cum_saved_tok = 0.0f32;
            let mut best_gain = 0.0f32;
            for j in (0..m).rev() {
                let rel_j = sc.nz_pos[j];
                let v = sc.vals[rel_j];
                let deq = adjust_quant_bias(sc.q_scan[rel_j], channel);
                let d_keep = (v - deq) * (v - deq);
                cum_delta_d += v * v - d_keep;
                cum_saved_tok += sc.tok_bits[rel_j];
                let prev_end = if j == 0 { 0 } else { sc.nz_pos[j - 1] + 1 };
                for z_rel in prev_end..rel_j {
                    cum_saved_tok += sc.zero_bits[z_rel];
                }
                let new_hdr = ans_cost.token_bits(nzero_ctx, j as u32);
                let saved_bits = cum_saved_tok + (base_hdr - new_hdr);
                let gain = trellis_lambda * saved_bits - cum_delta_d;
                if gain > best_gain {
                    best_gain = gain;
                    best_keep = j;
                    best_saved_bits = saved_bits;
                }
            }
            if best_keep < m {
                for &rel_drop in &sc.nz_pos[best_keep..m] {
                    sc.q_scan[rel_drop] = 0;
                }
            }
        }
        final_bits = (base_hdr + total_tok_bits - best_saved_bits).max(0.0) as f64;
        retained = best_keep;
    }

    // Write dequantized error `dq - orig` (and optionally `dq_y` for CfL).
    if save_dq_y {
        for rel in 0..n_ac {
            let pos = order[covered_blocks + rel] as usize;
            let q = sc.q_scan[rel];
            let dq = if q != 0 {
                adjust_quant_bias(q, channel) * weights[pos] * inv_qac
            } else {
                0.0
            };
            sc.dq_y[pos] = dq;
            sc.err_coeffs[channel][pos] = dq - sc.dct[channel][pos];
        }
    } else {
        for rel in 0..n_ac {
            let pos = order[covered_blocks + rel] as usize;
            let q = sc.q_scan[rel];
            let dq = if q != 0 {
                adjust_quant_bias(q, channel) * weights[pos] * inv_qac
            } else {
                0.0
            };
            sc.err_coeffs[channel][pos] = dq - sc.dct[channel][pos];
        }
    }

    (final_bits, retained)
}

/// The original per-transform charge and strategy surcharge.
fn nominal_metadata_bits(
    raw_strategy: u8,
    per_transform: f64,
    large_meta_extra: f64,
) -> (f64, f64) {
    let strat_extra_meta = match raw_strategy {
        RAW_STRATEGY_DCT8 | RAW_STRATEGY_DCT8X16 | RAW_STRATEGY_DCT16X8 | RAW_STRATEGY_DCT16X16 => {
            0.0
        }
        RAW_STRATEGY_DCT8X32 | RAW_STRATEGY_DCT32X8 => {
            if super::tuning_policy::ssim2_knobs().rd_acs_strip_bonus > 0.0 {
                0.0
            } else {
                1.5
            }
        }
        RAW_STRATEGY_DCT16X32 | RAW_STRATEGY_DCT32X16 | RAW_STRATEGY_DCT32X32 => 1.5,
        RAW_STRATEGY_DCT64X64 | RAW_STRATEGY_DCT64X32 | RAW_STRATEGY_DCT32X64 => {
            2.5 + large_meta_extra
        }
        RAW_STRATEGY_DCT128X128 | RAW_STRATEGY_DCT128X64 | RAW_STRATEGY_DCT64X128 => {
            3.5 + large_meta_extra
        }
        RAW_STRATEGY_DCT4X8 | RAW_STRATEGY_DCT8X4 | RAW_STRATEGY_DCT4X4 => 3.0,
        _ => 5.5,
    };
    (per_transform, strat_extra_meta)
}

/// Evaluate distortion and rate for a single transform candidate.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_candidate_rd(
    xyb: [&[f32]; 3],
    padded_width: usize,
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    raw_strategy: u8,
    qf_u8: u8,
    params: &DistanceParams,
    x_qm_mul: f32,
    b_qm_mul: f32,
    cfl_map: &CflMap,
    block_ctx_map: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    ans_cost: &AnsCostTable,
    pred_nz_grid: &[Vec<Vec<u8>>; 3],
    sref: &Ssim2Ref,
    lin_w: &LinearizedSsim2Weights,
    lambda_wsum_per_bit: f64,
    trellis_lambda: f32,
    init_dz_y: f32,
    metadata_bits: (f64, f64),
    use_s4: bool,
    s3_scale: f64,
    use_local_epf: bool,
    exact_s2_floor: bool,
    strict_dct: bool,
    adj_ctx: Option<&AdjointRdCtx>,
    dc_ctx: Option<&DcRdCtx<'_>>,
    cost_ceiling: f64,
    max_hf_nonzeros: Option<usize>,
    luma_harmonics: Option<usize>,
    sc: &mut RdEvalScratch,
) -> f64 {
    let covered_x = COVERED_X[raw_strategy as usize];
    let covered_y = COVERED_Y[raw_strategy as usize];
    let (cx, cy) = if covered_y > covered_x {
        (covered_y, covered_x)
    } else {
        (covered_x, covered_y)
    };
    let block_width = cx * BLOCK_DIM;
    let block_height = cy * BLOCK_DIM;
    let size = block_width * block_height;
    let strategy_code = STRATEGY_CODE_LUT[raw_strategy as usize];
    let custom_dq = params.custom_dequant.as_deref();

    let qac = params.scale * qf_u8 as f32;
    let tx = bx / TILE_DIM_IN_BLOCKS;
    let ty_cfl = by / TILE_DIM_IN_BLOCKS;
    let x_factor = ytox_ratio(cfl_map.ytox_at(tx, ty_cfl));
    let b_factor = ytob_ratio(cfl_map.ytob_at(tx, ty_cfl));

    // All QF variants of a transform share the same source DCT. Only X/B
    // need restoring because the following quantizer subtracts AC CfL there.
    let site = Some((bx, by, raw_strategy));
    if let Some(cache) = sc.forward.as_ref().filter(|c| c.site == site) {
        sc.dct[0][..size].copy_from_slice(&cache.chroma[0][..size]);
        sc.dct[2][..size].copy_from_slice(&cache.chroma[1][..size]);
    } else {
        for &c in &[1usize, 0, 2] {
            apply_dct_noinline(
                xyb[c],
                padded_width,
                bx,
                by,
                raw_strategy,
                &mut sc.dct[c],
                strict_dct,
            );
        }
        if let Some(cache) = &mut sc.forward {
            cache.site = site;
            cache.chroma[0][..size].copy_from_slice(&sc.dct[0][..size]);
            cache.chroma[1][..size].copy_from_slice(&sc.dct[2][..size]);
        }
    }

    // Approximate causal predicted nzeros from Pass-1 nzeros grid (top/left of (bx, by)).
    let get_pred_nz = |c: usize| -> usize {
        let mut sum = 0usize;
        let mut cnt = 0usize;
        if bx > 0 {
            sum += pred_nz_grid[c][by][bx - 1] as usize;
            cnt += 1;
        }
        if by > 0 {
            sum += pred_nz_grid[c][by - 1][bx] as usize;
            cnt += 1;
        }
        (sum + cnt / 2).checked_div(cnt).unwrap_or(8)
    };

    // Resolve block context, falling back off empty Pass-1 contexts (e.g. DCT64/DCT128 when
    // Pass-1 emitted none under 15-ctx or rich BCM) so ANS bit pricing stays accurate.
    let resolve_bctx = |c: usize| -> usize {
        let mut b = block_ctx_map.block_context(c, strategy_code, qf_u8 as u32);
        if let Some(dc) = dc_ctx
            && dc.bctx_counts.get(b).copied().unwrap_or(0) < 8
        {
            for &fb_raw in &[
                RAW_STRATEGY_DCT32X32,
                RAW_STRATEGY_DCT16X16,
                RAW_STRATEGY_DCT8,
            ] {
                let fb_code = STRATEGY_CODE_LUT[fb_raw as usize];
                let fb = block_ctx_map.block_context(c, fb_code, qf_u8 as u32);
                if dc.bctx_counts.get(fb).copied().unwrap_or(0) >= 8 {
                    b = fb;
                    break;
                }
            }
        }
        b
    };

    // 1) Quantize & price Y, saving dequantized Y AC into `sc.dq_y` for exact CfL subtraction.
    let (bits_y, mut hf_nonzeros) = {
        let c = 1usize;
        let weights = quant_weights_for(custom_dq, raw_strategy as usize, c);
        let order = custom_orders
            .and_then(|o| get_custom_order(o, used_orders, strategy_code, c))
            .unwrap_or_else(|| get_coeff_order(strategy_code));
        let bctx = resolve_bctx(c);
        let pnz = get_pred_nz(c);
        quantize_and_price_channel(
            weights,
            qac,
            c,
            raw_strategy,
            order,
            bctx,
            block_ctx_map.num_ctxs,
            pnz,
            ans_cost,
            trellis_lambda,
            init_dz_y,
            true,
            luma_harmonics,
            sc,
        )
    };
    if max_hf_nonzeros.is_some_and(|limit| hf_nonzeros > limit) {
        return f64::INFINITY;
    }

    // 2) Subtract exact post-quant Y CfL from X and B AC positions.
    for y in 0..block_height {
        let x_start = if y < cy { cx } else { 0 };
        let row = y * block_width;
        for x in x_start..block_width {
            let idx = row + x;
            let yv = sc.dq_y[idx];
            sc.dct[0][idx] -= x_factor * yv;
            sc.dct[2][idx] -= b_factor * yv;
        }
    }

    // 3) Quantize & price X and B.
    let mut bits_xb = 0.0f64;
    for &(c, qm_mul) in &[(0usize, x_qm_mul), (2usize, b_qm_mul)] {
        let weights = quant_weights_for(custom_dq, raw_strategy as usize, c);
        let order = custom_orders
            .and_then(|o| get_custom_order(o, used_orders, strategy_code, c))
            .unwrap_or_else(|| get_coeff_order(strategy_code));
        let bctx = resolve_bctx(c);
        let pnz = get_pred_nz(c);
        let (bits, nonzeros) = quantize_and_price_channel(
            weights,
            qac * qm_mul,
            c,
            raw_strategy,
            order,
            bctx,
            block_ctx_map.num_ctxs,
            pnz,
            ans_cost,
            trellis_lambda,
            0.52,
            false,
            None,
            sc,
        );
        bits_xb += bits;
        hf_nonzeros += nonzeros;
        if max_hf_nonzeros.is_some_and(|limit| hf_nonzeros > limit) {
            return f64::INFINITY;
        }
    }

    // 3b) Exact candidate DC quantization, `restore_llf_from_dc` LLF error injection, and
    // empirical causal Gradient-predictor DC residual bit pricing (apples-to-apples DCT8..DCT128).
    let mut bits_dc = 0.0f64;
    let has_exact_llf = if let Some(dc) = dc_ctx {
        let cb = covered_x * covered_y;
        let dc_mul = (1u32 << params.extra_dc_precision) as f32;
        // Extract raw float DC for all 3 channels (LLF is untouched by AC CfL above).
        for &c in &[1usize, 0, 2] {
            extract_dc_for_strategy(
                raw_strategy,
                &sc.dct[c][..size],
                strict_dct,
                &mut sc.dc_float[c][..cb],
            );
        }
        // Quantize Y first, then X and B with exact DC CfL (matching transform.rs).
        let inv_y = params.inv_dc_quant[1] * params.scale_dc * dc_mul;
        let rcp_y = 1.0 / inv_y;
        for i in 0..cb {
            let qy = (sc.dc_float[1][i] * inv_y).round() as i32;
            sc.dc_q[1][i] = qy;
            sc.dc_deq_grid[1][i] = qy as f32 * rcp_y;
        }
        for &c in &[0usize, 2] {
            let inv_c = params.inv_dc_quant[c] * params.scale_dc * dc_mul;
            let rcp_c = 1.0 / inv_c;
            let cfl_c = params.dc_cfl_factor(c);
            for i in 0..cb {
                let qy_f = sc.dc_q[1][i] as f32;
                let qc = (sc.dc_float[c][i] * inv_c - qy_f * cfl_c).round() as i32;
                sc.dc_q[c][i] = qc;
                sc.dc_deq_grid[c][i] = (qc as f32 + qy_f * cfl_c) * rcp_c;
            }
        }
        // Restore quantized LLF via decoder-exact `restore_llf_from_dc` and inject true LLF error!
        let dummy_qdc = &sc.dummy_qdc_by_w[covered_x];
        for c in 0..3 {
            restore_llf_from_dc(
                &mut sc.llf_tmp[..size],
                dummy_qdc,
                dummy_qdc,
                c,
                params,
                raw_strategy,
                0,
                0,
                covered_x,
                covered_y,
                block_width,
                Some(&sc.dc_deq_grid),
            );
            for iy in 0..cy {
                let row = iy * block_width;
                for ix in 0..cx {
                    let pos = row + ix;
                    sc.err_coeffs[c][pos] = sc.llf_tmp[pos] - sc.dct[c][pos];
                }
            }
        }
        // Causal Gradient-predictor DC residual bit cost over the candidate's covered_x x covered_y grid.
        let mut dc_b = 0.0f64;
        for c in 0..3 {
            let p1 = &dc.pass1_qdc[c];
            let cand = &sc.dc_q[c];
            for iy in 0..covered_y {
                let gby = by + iy;
                for ix in 0..covered_x {
                    let gbx = bx + ix;
                    let q_cur = cand[iy * covered_x + ix];
                    let pred = if gbx == 0 && gby == 0 {
                        0
                    } else if gby == 0 {
                        if ix > 0 {
                            cand[iy * covered_x + (ix - 1)]
                        } else {
                            p1[0][gbx - 1]
                        }
                    } else if gbx == 0 {
                        if iy > 0 {
                            cand[(iy - 1) * covered_x + ix]
                        } else {
                            p1[gby - 1][0]
                        }
                    } else {
                        let w_v = if ix > 0 {
                            cand[iy * covered_x + (ix - 1)]
                        } else {
                            p1[gby][gbx - 1]
                        };
                        let n_v = if iy > 0 {
                            cand[(iy - 1) * covered_x + ix]
                        } else {
                            p1[gby - 1][gbx]
                        };
                        let nw_v = if ix > 0 && iy > 0 {
                            cand[(iy - 1) * covered_x + (ix - 1)]
                        } else {
                            p1[gby - 1][gbx - 1]
                        };
                        clamped_gradient(n_v, w_v, nw_v)
                    };
                    dc_b += dc.res_bits(c, q_cur - pred) as f64;
                }
            }
        }
        bits_dc = dc_b * dc.dc_rate_mul;
        true
    } else {
        false
    };

    let total_bits = bits_y + bits_xb + bits_dc + metadata_bits.0 + metadata_bits.1;
    let rate_cost = lambda_wsum_per_bit * total_bits;
    // Only the additive distortion path has a nonnegative lower bound.
    // Callers pass infinity for routes without that guarantee.
    if rate_cost > cost_ceiling {
        return f64::INFINITY;
    }

    // 4) Exact IDCT of coefficient errors → exact pixel errors in XYB space.
    for c in 0..3 {
        apply_idct_noinline(
            raw_strategy,
            &sc.err_coeffs[c][..size],
            &mut sc.err_px[c][..size],
            strict_dct,
        );
    }

    // Breakthrough #2: Exact 6-scale + EPF^T Adjoint Quadratic Transform Scoring!
    if let Some(adj) = adj_ctx {
        let d_adj = eval_adjoint_delta_wsum(
            adj,
            xyb,
            padded_width,
            width,
            height,
            bx,
            by,
            covered_x,
            covered_y,
            has_exact_llf,
            sc,
        );
        return d_adj + rate_cost;
    }

    // 5) Exact additive multi-scale SSIMULACRA2 distortion D_wsum across s0, s1, s2, s3!
    let pix_w = covered_x * BLOCK_DIM;
    let pix_h = covered_y * BLOCK_DIM;
    let px0 = bx * BLOCK_DIM;
    let py0 = by * BLOCK_DIM;
    let vis_w = width.saturating_sub(px0).min(pix_w);
    let vis_h = height.saturating_sub(py0).min(pix_h);
    if vis_w == 0 || vis_h == 0 {
        return rate_cost;
    }

    // Weapon 23B-2: Fast local 5-tap EPF inside eval_candidate_rd when EPF is active
    // so transform RD at d >= 4.0 sees true post-EPF distortion instead of raw pre-EPF noise!
    if use_local_epf && params.epf_iters > 0 {
        let sig_p = params.epf_sigma.unwrap_or_default();
        let inv_base_sigma = (qac * 0.65 / sig_p.quant_mul.max(0.05)).max(1e-3);
        let passes = if params.epf_iters >= 2 {
            2usize
        } else {
            1usize
        };
        for pass in 0..passes {
            let pass_scale = if pass == 0 && params.epf_iters >= 2 {
                sig_p.pass0_sigma_scale.max(0.5)
            } else {
                1.0
            };
            let inv_sig = (inv_base_sigma / pass_scale) * 0.25;
            for y in 0..vis_h {
                let py = py0 + y;
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(vis_h - 1);
                let row = y * pix_w;
                let row_m = ym * pix_w;
                let row_p = yp * pix_w;
                let src_r = py * padded_width + px0;
                let src_rm = (py0 + ym) * padded_width + px0;
                let src_rp = (py0 + yp) * padded_width + px0;
                for x in 0..vis_w {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(vis_w - 1);
                    let idx = row + x;
                    let cx0 = xyb[0][src_r + x] + sc.err_px[0][idx];
                    let cy0 = xyb[1][src_r + x] + sc.err_px[1][idx];
                    let cb0 = xyb[2][src_r + x] + sc.err_px[2][idx];
                    let mut sw = 1.0f32;
                    let mut ax = cx0;
                    let mut ay = cy0;
                    let mut ab = cb0;
                    let nbrs = [
                        (src_r + xm, row + xm),
                        (src_r + xp, row + xp),
                        (src_rm + x, row_m + x),
                        (src_rp + x, row_p + x),
                    ];
                    for &(si, ei) in &nbrs {
                        let nx = xyb[0][si] + sc.err_px[0][ei];
                        let ny = xyb[1][si] + sc.err_px[1][ei];
                        let nb = xyb[2][si] + sc.err_px[2][ei];
                        let sad = (nx - cx0).abs() * 40.0
                            + (ny - cy0).abs() * 5.0
                            + (nb - cb0).abs() * 3.0;
                        let w = (1.0 - sad * inv_sig).max(0.0);
                        sw += w;
                        ax += w * nx;
                        ay += w * ny;
                        ab += w * nb;
                    }
                    let inv_sw = 1.0 / sw;
                    sc.epf_tmp[0][idx] = ax * inv_sw - xyb[0][src_r + x];
                    sc.epf_tmp[1][idx] = ay * inv_sw - xyb[1][src_r + x];
                    sc.epf_tmp[2][idx] = ab * inv_sw - xyb[2][src_r + x];
                }
            }
            for c in 0..3 {
                for y in 0..vis_h {
                    let off = y * pix_w;
                    sc.err_px[c][off..off + vis_w]
                        .copy_from_slice(&sc.epf_tmp[c][off..off + vis_w]);
                }
            }
        }
    }

    let mut d_wsum = 0.0f64;

    // --- Scale 0 (1x, Y only): 4x4 sub-windows matching sigma=1.5 local SSIM + detail_lost ---
    {
        let u4_s = lin_w.u4_s[0][1];
        let u4_d = lin_w.u4_d[0][1];
        let mut wy = 0usize;
        while wy < vis_h {
            let y_end = (wy + 4).min(vis_h);
            let mut wx = 0usize;
            while wx < vis_w {
                let x_end = (wx + 4).min(vis_w);
                let cnt = ((y_end - wy) * (x_end - wx)) as f32;
                let inv_cnt = 1.0 / cnt;
                let mut sum1 = 0.0f32;
                let mut sum2 = 0.0f32;
                let mut sum11 = 0.0f32;
                let mut sum22 = 0.0f32;
                let mut sum12 = 0.0f32;
                for dy in wy..y_end {
                    let src_row = (py0 + dy) * padded_width + px0;
                    let err_row = dy * pix_w;
                    for dx in wx..x_end {
                        let s1 = xyb[1][src_row + dx] + 0.01;
                        let s2 = s1 + sc.err_px[1][err_row + dx];
                        sum1 += s1;
                        sum2 += s2;
                        sum11 += s1 * s1;
                        sum22 += s2 * s2;
                        sum12 += s1 * s2;
                    }
                }
                let m1 = sum1 * inv_cnt;
                let m2 = sum2 * inv_cnt;
                let v1 = (sum11 * inv_cnt - m1 * m1).max(0.0);
                let v2 = (sum22 * inv_cnt - m2 * m2).max(0.0);
                let cov = sum12 * inv_cnt - m1 * m2;
                let dm = m1 - m2;
                let q = (1.0 - dm * dm) * (2.0 * cov + K_C2) / (v1 + v2 + K_C2);
                let ssim_err = (1.0f64 - q as f64).max(0.0);

                // Detail-lost proxy (1 - (1 + sigma2)/(1 + sigma1))+, matches EdgeDiff sign & scale!
                let mut dev1 = 0.0f32;
                let mut dev2 = 0.0f32;
                for dy in wy..y_end {
                    let src_row = (py0 + dy) * padded_width + px0;
                    let err_row = dy * pix_w;
                    for dx in wx..x_end {
                        let s1 = xyb[1][src_row + dx] + 0.01;
                        let s2 = s1 + sc.err_px[1][err_row + dx];
                        dev1 += (s1 - m1).abs();
                        dev2 += (s2 - m2).abs();
                    }
                }
                let d1 = (1.0 + (dev2 * inv_cnt) as f64) / (1.0 + (dev1 * inv_cnt) as f64) - 1.0;
                let det = (-d1).max(0.0);
                d_wsum += (cnt as f64) * (u4_s * pow4_f64(ssim_err) + u4_d * pow4_f64(det));
                wx += 4;
            }
            wy += 4;
        }
    }

    // --- Scale 1 (2x downsample, X and Y) ---
    let w1_p = pix_w / 2;
    let h1_p = pix_h / 2;
    for y1 in 0..h1_p {
        let r0 = (2 * y1) * pix_w;
        let r1 = (2 * y1 + 1) * pix_w;
        for x1 in 0..w1_p {
            let c0 = 2 * x1;
            let c1 = c0 + 1;
            let ey = 0.25
                * (sc.err_px[1][r0 + c0]
                    + sc.err_px[1][r0 + c1]
                    + sc.err_px[1][r1 + c0]
                    + sc.err_px[1][r1 + c1]);
            let ex = 3.5
                * (sc.err_px[0][r0 + c0]
                    + sc.err_px[0][r0 + c1]
                    + sc.err_px[0][r1 + c0]
                    + sc.err_px[0][r1 + c1]);
            sc.e1_y[y1 * w1_p + x1] = ey;
            sc.e1_x[y1 * w1_p + x1] = ex;
        }
    }
    if sref.scales.len() > 1 {
        let sc1 = &sref.scales[1];
        let bx1 = px0 / 2;
        let by1 = py0 / 2;
        let vw1 = sc1.w.saturating_sub(bx1).min(w1_p);
        let vh1 = sc1.h.saturating_sub(by1).min(h1_p);
        if let Some(ref cy1) = sc1.channels[1] {
            let u4_sy = lin_w.u4_s[1][1];
            let u4_dy = lin_w.u4_d[1][1];
            let mut wy = 0usize;
            while wy < vh1 {
                let y_end = (wy + 4).min(vh1);
                let mut wx = 0usize;
                while wx < vw1 {
                    let x_end = (wx + 4).min(vw1);
                    let cnt = ((y_end - wy) * (x_end - wx)) as f32;
                    let inv_cnt = 1.0 / cnt;
                    let mut sum1 = 0.0f32;
                    let mut sum2 = 0.0f32;
                    let mut sum11 = 0.0f32;
                    let mut sum22 = 0.0f32;
                    let mut sum12 = 0.0f32;
                    for y1 in wy..y_end {
                        let rr = (by1 + y1) * sc1.w + bx1;
                        let er = y1 * w1_p;
                        for x1 in wx..x_end {
                            let s1 = cy1.xyb1[rr + x1];
                            let s2 = s1 + sc.e1_y[er + x1];
                            sum1 += s1;
                            sum2 += s2;
                            sum11 += s1 * s1;
                            sum22 += s2 * s2;
                            sum12 += s1 * s2;
                        }
                    }
                    let m1 = sum1 * inv_cnt;
                    let m2 = sum2 * inv_cnt;
                    let v1 = (sum11 * inv_cnt - m1 * m1).max(0.0);
                    let v2 = (sum22 * inv_cnt - m2 * m2).max(0.0);
                    let cov = sum12 * inv_cnt - m1 * m2;
                    let dm = m1 - m2;
                    let q = (1.0 - dm * dm) * (2.0 * cov + K_C2) / (v1 + v2 + K_C2);
                    let ssim_err = (1.0f64 - q as f64).max(0.0);

                    let mut dev1 = 0.0f32;
                    let mut dev2 = 0.0f32;
                    for y1 in wy..y_end {
                        let rr = (by1 + y1) * sc1.w + bx1;
                        let er = y1 * w1_p;
                        for x1 in wx..x_end {
                            let s1 = cy1.xyb1[rr + x1];
                            let s2 = s1 + sc.e1_y[er + x1];
                            dev1 += (s1 - m1).abs();
                            dev2 += (s2 - m2).abs();
                        }
                    }
                    let d1 =
                        (1.0 + (dev2 * inv_cnt) as f64) / (1.0 + (dev1 * inv_cnt) as f64) - 1.0;
                    let det = (-d1).max(0.0);
                    d_wsum += (cnt as f64) * (u4_sy * pow4_f64(ssim_err) + u4_dy * pow4_f64(det));
                    wx += 4;
                }
                wy += 4;
            }
        }
        if let Some(ref cx1) = sc1.channels[0] {
            let u4_sx = lin_w.u4_s[1][0];
            let mut wy = 0usize;
            while wy < vh1 {
                let y_end = (wy + 4).min(vh1);
                let mut wx = 0usize;
                while wx < vw1 {
                    let x_end = (wx + 4).min(vw1);
                    let cnt = ((y_end - wy) * (x_end - wx)) as f32;
                    let inv_cnt = 1.0 / cnt;
                    let mut sum1 = 0.0f32;
                    let mut sum2 = 0.0f32;
                    let mut sum11 = 0.0f32;
                    let mut sum22 = 0.0f32;
                    let mut sum12 = 0.0f32;
                    for y1 in wy..y_end {
                        let rr = (by1 + y1) * sc1.w + bx1;
                        let er = y1 * w1_p;
                        for x1 in wx..x_end {
                            let s1 = cx1.xyb1[rr + x1];
                            let s2 = s1 + sc.e1_x[er + x1];
                            sum1 += s1;
                            sum2 += s2;
                            sum11 += s1 * s1;
                            sum22 += s2 * s2;
                            sum12 += s1 * s2;
                        }
                    }
                    let m1 = sum1 * inv_cnt;
                    let m2 = sum2 * inv_cnt;
                    let v1 = (sum11 * inv_cnt - m1 * m1).max(0.0);
                    let v2 = (sum22 * inv_cnt - m2 * m2).max(0.0);
                    let cov = sum12 * inv_cnt - m1 * m2;
                    let dm = m1 - m2;
                    let q = (1.0 - dm * dm) * (2.0 * cov + K_C2) / (v1 + v2 + K_C2);
                    let ssim_err = (1.0f64 - q as f64).max(0.0);
                    d_wsum += (cnt as f64) * u4_sx * pow4_f64(ssim_err);
                    wx += 4;
                }
                wy += 4;
            }
        }
    }

    // --- Scale 2 (4x downsample, X and Y — includes giant 225.2 Y L1_s!) ---
    let w2_p = pix_w / 4;
    let h2_p = pix_h / 4;
    for y2 in 0..h2_p {
        let r0 = (2 * y2) * w1_p;
        let r1 = (2 * y2 + 1) * w1_p;
        for x2 in 0..w2_p {
            let c0 = 2 * x2;
            let c1 = c0 + 1;
            sc.e2_y[y2 * w2_p + x2] =
                0.25 * (sc.e1_y[r0 + c0] + sc.e1_y[r0 + c1] + sc.e1_y[r1 + c0] + sc.e1_y[r1 + c1]);
            sc.e2_x[y2 * w2_p + x2] =
                0.25 * (sc.e1_x[r0 + c0] + sc.e1_x[r0 + c1] + sc.e1_x[r1 + c0] + sc.e1_x[r1 + c1]);
        }
    }
    if sref.scales.len() > 2 {
        let sc2 = &sref.scales[2];
        let bx2 = px0 / 4;
        let by2 = py0 / 4;
        let vw2 = sc2.w.saturating_sub(bx2).min(w2_p);
        let vh2 = sc2.h.saturating_sub(by2).min(h2_p);
        if let Some(ref cy2) = sc2.channels[1] {
            let u1_sy = lin_w.u1_s[2][1];
            let u4_sy = lin_w.u4_s[2][1];
            let mut wy = 0usize;
            while wy < vh2 {
                let y_end = (wy + 2).min(vh2);
                let mut wx = 0usize;
                while wx < vw2 {
                    let x_end = (wx + 2).min(vw2);
                    let cnt = ((y_end - wy) * (x_end - wx)) as f32;
                    let inv_cnt = 1.0 / cnt;
                    let mut sum1 = 0.0f32;
                    let mut sum2 = 0.0f32;
                    let mut sum11 = 0.0f32;
                    let mut sum22 = 0.0f32;
                    let mut sum12 = 0.0f32;
                    let mut sum_vg = 0.0f32;
                    for y2 in wy..y_end {
                        let rr = (by2 + y2) * sc2.w + bx2;
                        let er = y2 * w2_p;
                        for x2 in wx..x_end {
                            let ri = rr + x2;
                            let s1 = cy2.xyb1[ri];
                            let s2 = s1 + sc.e2_y[er + x2];
                            sum1 += s1;
                            sum2 += s2;
                            sum11 += s1 * s1;
                            sum22 += s2 * s2;
                            sum12 += s1 * s2;
                            if exact_s2_floor {
                                let mg = cy2.mu1[ri];
                                sum_vg += (cy2.s11[ri] - mg * mg).max(0.0);
                            }
                        }
                    }
                    let m1 = sum1 * inv_cnt;
                    let m2 = sum2 * inv_cnt;
                    let v1 = (sum11 * inv_cnt - m1 * m1).max(0.0);
                    let v2 = (sum22 * inv_cnt - m2 * m2).max(0.0);
                    let cov = sum12 * inv_cnt - m1 * m2;
                    let v_pad = if exact_s2_floor {
                        (0.5 * sum_vg * inv_cnt - v1).max(0.0)
                    } else {
                        0.0
                    };
                    let dm = m1 - m2;
                    let q = (1.0 - dm * dm) * (2.0 * (cov + v_pad) + K_C2)
                        / (v1 + v2 + 2.0 * v_pad + K_C2);
                    let ssim_err = (1.0f64 - q as f64).max(0.0);
                    d_wsum += (cnt as f64) * (u1_sy * ssim_err + u4_sy * pow4_f64(ssim_err));
                    wx += 2;
                }
                wy += 2;
            }
        }
        if let Some(ref cx2) = sc2.channels[0] {
            let u4_sx = lin_w.u4_s[2][0];
            let u4_ax = lin_w.u4_a[2][0];
            let mut wy = 0usize;
            while wy < vh2 {
                let y_end = (wy + 2).min(vh2);
                let mut wx = 0usize;
                while wx < vw2 {
                    let x_end = (wx + 2).min(vw2);
                    let cnt = ((y_end - wy) * (x_end - wx)) as f32;
                    let inv_cnt = 1.0 / cnt;
                    let mut sum1 = 0.0f32;
                    let mut sum2 = 0.0f32;
                    let mut sum11 = 0.0f32;
                    let mut sum22 = 0.0f32;
                    let mut sum12 = 0.0f32;
                    let mut sum_vg = 0.0f32;
                    for y2 in wy..y_end {
                        let rr = (by2 + y2) * sc2.w + bx2;
                        let er = y2 * w2_p;
                        for x2 in wx..x_end {
                            let ri = rr + x2;
                            let s1 = cx2.xyb1[ri];
                            let s2 = s1 + sc.e2_x[er + x2];
                            sum1 += s1;
                            sum2 += s2;
                            sum11 += s1 * s1;
                            sum22 += s2 * s2;
                            sum12 += s1 * s2;
                            if exact_s2_floor {
                                let mg = cx2.mu1[ri];
                                sum_vg += (cx2.s11[ri] - mg * mg).max(0.0);
                            }
                        }
                    }
                    let m1 = sum1 * inv_cnt;
                    let m2 = sum2 * inv_cnt;
                    let v1 = (sum11 * inv_cnt - m1 * m1).max(0.0);
                    let v2 = (sum22 * inv_cnt - m2 * m2).max(0.0);
                    let cov = sum12 * inv_cnt - m1 * m2;
                    let v_pad = if exact_s2_floor {
                        (0.5 * sum_vg * inv_cnt - v1).max(0.0)
                    } else {
                        0.0
                    };
                    let dm = m1 - m2;
                    let q = (1.0 - dm * dm) * (2.0 * (cov + v_pad) + K_C2)
                        / (v1 + v2 + 2.0 * v_pad + K_C2);
                    let ssim_err = (1.0f64 - q as f64).max(0.0);
                    let mut dev1 = 0.0f32;
                    let mut dev2 = 0.0f32;
                    for y2 in wy..y_end {
                        let rr = (by2 + y2) * sc2.w + bx2;
                        let er = y2 * w2_p;
                        for x2 in wx..x_end {
                            let s1 = cx2.xyb1[rr + x2];
                            let s2 = s1 + sc.e2_x[er + x2];
                            dev1 += (s1 - m1).abs();
                            dev2 += (s2 - m2).abs();
                        }
                    }
                    let art = ((1.0 + (dev2 * inv_cnt) as f64) / (1.0 + (dev1 * inv_cnt) as f64)
                        - 1.0)
                        .max(0.0);
                    d_wsum += (cnt as f64) * (u4_sx * pow4_f64(ssim_err) + u4_ax * pow4_f64(art));
                    wx += 2;
                }
                wy += 2;
            }
        }
    }

    // --- Scale 3 (8x downsample = per 8x8 sub-block, X, Y, B) ---
    if s3_scale > 0.0 && sref.scales.len() > 3 && (covered_x > 1 || covered_y > 1) {
        let sc3 = &sref.scales[3];
        let vw3 = sc3.w.saturating_sub(bx).min(covered_x);
        let vh3 = sc3.h.saturating_sub(by).min(covered_y);
        for y3 in 0..vh3 {
            let r0 = (2 * y3) * w2_p;
            let r1 = (2 * y3 + 1) * w2_p;
            for x3 in 0..vw3 {
                let c0 = 2 * x3;
                let c1 = c0 + 1;
                let ey3 = 0.25
                    * (sc.e2_y[r0 + c0] + sc.e2_y[r0 + c1] + sc.e2_y[r1 + c0] + sc.e2_y[r1 + c1]);
                let ex3 = 0.25
                    * (sc.e2_x[r0 + c0] + sc.e2_x[r0 + c1] + sc.e2_x[r1 + c0] + sc.e2_x[r1 + c1]);
                // 8x8 mean of pos_b error (eb - ey)
                let mut sum_eb = 0.0f32;
                for dy in 0..8 {
                    let row = (y3 * 8 + dy) * pix_w + x3 * 8;
                    for dx in 0..8 {
                        sum_eb += sc.err_px[2][row + dx] - sc.err_px[1][row + dx];
                    }
                }
                let eb3 = sum_eb * (1.0 / 64.0);
                sc.e3_y[y3 * covered_x + x3] = ey3;
                sc.e3_x[y3 * covered_x + x3] = ex3;
                sc.e3_b[y3 * covered_x + x3] = eb3;
                let ri = (by + y3) * sc3.w + (bx + x3);

                if let Some(ref cy3) = sc3.channels[1] {
                    let m1 = cy3.mu1[ri];
                    let v1 = (cy3.s11[ri] - m1 * m1).max(0.0);
                    let d = ((ey3 * ey3) / (2.0 * v1 + ey3 * ey3 + K_C2)) as f64;
                    d_wsum += s3_scale * (lin_w.u1_s[3][1] * d + lin_w.u4_s[3][1] * pow4_f64(d));
                }
                if let Some(ref cx3) = sc3.channels[0] {
                    let m1 = cx3.mu1[ri];
                    let v1 = (cx3.s11[ri] - m1 * m1).max(0.0);
                    let d = ((ex3 * ex3) / (2.0 * v1 + ex3 * ex3 + K_C2)) as f64;
                    let src_d = (cx3.xyb1[ri] - m1).abs();
                    let rec_d = (cx3.xyb1[ri] + ex3 - m1).abs();
                    let art = ((1.0 + rec_d as f64) / (1.0 + src_d as f64) - 1.0).max(0.0);
                    d_wsum += s3_scale
                        * (lin_w.u4_s[3][0] * pow4_f64(d) + lin_w.u4_a[3][0] * pow4_f64(art));
                }
                if let Some(ref cb3) = sc3.channels[2] {
                    let m1 = cb3.mu1[ri];
                    let v1 = (cb3.s11[ri] - m1 * m1).max(0.0);
                    let d = ((eb3 * eb3) / (2.0 * v1 + eb3 * eb3 + K_C2)) as f64;
                    let src_d = (cb3.xyb1[ri] - m1).abs();
                    let rec_d = (cb3.xyb1[ri] + eb3 - m1).abs();
                    let art = ((1.0 + rec_d as f64) / (1.0 + src_d as f64) - 1.0).max(0.0);
                    d_wsum += s3_scale
                        * (lin_w.u4_s[3][2] * pow4_f64(d) + lin_w.u4_a[3][2] * pow4_f64(art));
                }
            }
        }

        // --- Scale 4 (16x downsample = per 2x2-block cell, Y_s4=79.6, B_s4=266.4!) ---
        if use_s4 && sref.scales.len() > 4 && vw3 >= 2 && vh3 >= 2 {
            let sc4 = &sref.scales[4];
            let bx4 = bx / 2;
            let by4 = by / 2;
            let vw4 = sc4.w.saturating_sub(bx4).min(vw3 / 2);
            let vh4 = sc4.h.saturating_sub(by4).min(vh3 / 2);
            for y4 in 0..vh4 {
                let r0 = (2 * y4) * covered_x;
                let r1 = (2 * y4 + 1) * covered_x;
                for x4 in 0..vw4 {
                    let c0 = 2 * x4;
                    let c1 = c0 + 1;
                    let ey4 = 0.25
                        * (sc.e3_y[r0 + c0]
                            + sc.e3_y[r0 + c1]
                            + sc.e3_y[r1 + c0]
                            + sc.e3_y[r1 + c1]);
                    let ex4 = 0.25
                        * (sc.e3_x[r0 + c0]
                            + sc.e3_x[r0 + c1]
                            + sc.e3_x[r1 + c0]
                            + sc.e3_x[r1 + c1]);
                    let eb4 = 0.25
                        * (sc.e3_b[r0 + c0]
                            + sc.e3_b[r0 + c1]
                            + sc.e3_b[r1 + c0]
                            + sc.e3_b[r1 + c1]);
                    let ri = (by4 + y4) * sc4.w + (bx4 + x4);
                    if let Some(ref cy4) = sc4.channels[1] {
                        let m1 = cy4.mu1[ri];
                        let v1 = (cy4.s11[ri] - m1 * m1).max(0.0);
                        let d = ((ey4 * ey4) / (2.0 * v1 + ey4 * ey4 + K_C2)) as f64;
                        let src_d = (cy4.xyb1[ri] - m1).abs();
                        let rec_d = (cy4.xyb1[ri] + ey4 - m1).abs();
                        let art = ((1.0 + rec_d as f64) / (1.0 + src_d as f64) - 1.0).max(0.0);
                        d_wsum += lin_w.u1_s[4][1] * d
                            + lin_w.u4_s[4][1] * pow4_f64(d)
                            + lin_w.u4_a[4][1] * pow4_f64(art);
                    }
                    if let Some(ref cx4) = sc4.channels[0] {
                        let m1 = cx4.mu1[ri];
                        let v1 = (cx4.s11[ri] - m1 * m1).max(0.0);
                        let d = ((ex4 * ex4) / (2.0 * v1 + ex4 * ex4 + K_C2)) as f64;
                        let src_d = (cx4.xyb1[ri] - m1).abs();
                        let rec_d = (cx4.xyb1[ri] + ex4 - m1).abs();
                        let art = ((1.0 + rec_d as f64) / (1.0 + src_d as f64) - 1.0).max(0.0);
                        d_wsum += lin_w.u4_s[4][0] * pow4_f64(d) + lin_w.u4_a[4][0] * pow4_f64(art);
                    }
                    if let Some(ref cb4) = sc4.channels[2] {
                        let m1 = cb4.mu1[ri];
                        let v1 = (cb4.s11[ri] - m1 * m1).max(0.0);
                        let d = ((eb4 * eb4) / (2.0 * v1 + eb4 * eb4 + K_C2)) as f64;
                        let src_d = (cb4.xyb1[ri] - m1).abs();
                        let rec_d = (cb4.xyb1[ri] + eb4 - m1).abs();
                        let art = ((1.0 + rec_d as f64) / (1.0 + src_d as f64) - 1.0).max(0.0);
                        d_wsum += lin_w.u1_s[4][2] * d
                            + lin_w.u4_s[4][2] * pow4_f64(d)
                            + lin_w.u4_a[4][2] * pow4_f64(art);
                    }
                }
            }
        }
    }

    d_wsum + rate_cost
}

/// Geometric mean `qf` over a `(cx x cy)` block rectangle (also testing scaled `qf` for
/// 32x8/8x32 strips whose default matrix is 1.6x finer, and `qf_hi` when spread > 1).
#[inline]
fn region_qf_candidates(
    quant_field: &[u8],
    xsize_blocks: usize,
    bx: usize,
    by: usize,
    cx: usize,
    cy: usize,
) -> ([u8; 3], usize) {
    let mut log_sum = 0.0f32;
    let mut q_min = 255u8;
    let mut q_max = 1u8;
    let n = (cx * cy) as f32;
    for dy in 0..cy {
        let row = (by + dy) * xsize_blocks + bx;
        for dx in 0..cx {
            let q = quant_field[row + dx].max(1);
            log_sum += (q as f32).ln();
            if q < q_min {
                q_min = q;
            }
            if q > q_max {
                q_max = q;
            }
        }
    }
    let q_geo = (log_sum / n).exp().round().clamp(1.0, 255.0) as u8;
    let mut out = [q_geo; 3];
    let mut nc = 1usize;
    if ((cx == 4 && cy == 1) || (cx == 1 && cy == 4)) && q_geo > 1 {
        let q_lo = ((q_geo as u16 * 2 + 1) / 3).max(1) as u8;
        if q_lo != q_geo {
            out[nc] = q_lo;
            nc += 1;
        }
    } else if (cx >= 8 || cy >= 8) && q_min < q_geo {
        out[nc] = q_min;
        nc += 1;
    }
    if q_max > q_geo.saturating_add(1) {
        let q_hi = ((q_geo as u16 + q_max as u16) / 2).clamp(1, 255) as u8;
        if q_hi != q_geo && (nc < 2 || q_hi != out[1]) {
            out[nc] = q_hi;
            nc += 1;
        }
    }
    (out, nc)
}

/// One placed transform inside a 4×4-block superblock.
#[derive(Clone, Copy)]
struct PlacedStrat {
    ox: u8,
    oy: u8,
    raw_strategy: u8,
    qf: u8,
}

#[derive(Clone)]
struct TilePlan {
    cost: f64,
    items: Vec<PlacedStrat>,
}

impl TilePlan {
    fn single(ox: usize, oy: usize, raw_strategy: u8, qf: u8, cost: f64) -> Self {
        Self {
            cost,
            items: vec![PlacedStrat {
                ox: ox as u8,
                oy: oy as u8,
                raw_strategy,
                qf,
            }],
        }
    }

    fn combine(a: &Self, b: &Self) -> Self {
        let mut items = Vec::with_capacity(a.items.len() + b.items.len());
        items.extend_from_slice(&a.items);
        items.extend_from_slice(&b.items);
        Self {
            cost: a.cost + b.cost,
            items,
        }
    }
}

#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
fn plan_frontier_tile(
    width: usize,
    height: usize,
    leaves: &[u8],
    allow_64: bool,
    bound_rate: bool,
    mut price: impl FnMut(usize, usize, u8, f64) -> (f64, u8),
) -> TilePlan {
    use super::layout_frontier::{Rectangle, select_cover};

    const RECTANGULAR: [u8; 11] = [
        RAW_STRATEGY_DCT8X16,
        RAW_STRATEGY_DCT16X8,
        RAW_STRATEGY_DCT16X16,
        RAW_STRATEGY_DCT8X32,
        RAW_STRATEGY_DCT32X8,
        RAW_STRATEGY_DCT16X32,
        RAW_STRATEGY_DCT32X16,
        RAW_STRATEGY_DCT32X32,
        RAW_STRATEGY_DCT32X64,
        RAW_STRATEGY_DCT64X32,
        RAW_STRATEGY_DCT64X64,
    ];
    // Bound the search in expanded occupancy states, independently of
    // the price model or the number of encoder workers.
    const TILE_STATE_LIMIT: usize = 4096;
    let mut candidates = Vec::new();
    let mut rectangles = Vec::new();
    let mut add = |x: usize, y: usize, raw: u8, cost: f64, qf: u8| {
        candidates.push(PlacedStrat {
            ox: x as u8,
            oy: y as u8,
            raw_strategy: raw,
            qf,
        });
        rectangles.push(Rectangle {
            x,
            y,
            width: COVERED_X[raw as usize],
            height: COVERED_Y[raw as usize],
            cost,
        });
    };

    let mut leaf_costs = [0.0; 64];
    for y in 0..height {
        for x in 0..width {
            let mut raw = leaves[0];
            let (mut best, mut qf) = price(x, y, raw, f64::INFINITY);
            for &candidate in &leaves[1..] {
                let (cost, q) = price(x, y, candidate, best);
                if cost < best {
                    (raw, best, qf) = (candidate, cost, q);
                }
            }
            leaf_costs[y * width + x] = best;
            add(x, y, raw, best, qf);
        }
    }
    let shapes = if allow_64 {
        &RECTANGULAR[..]
    } else {
        &RECTANGULAR[..8]
    };
    for &raw in shapes {
        let w = COVERED_X[raw as usize];
        let h = COVERED_Y[raw as usize];
        // Every origin, row-major, at which the shape lies inside the tile.
        let origins = (0..width * height)
            .map(|cell| (cell % width, cell / width))
            .filter(|&(x, y)| x + w <= width && y + h <= height);
        for (x, y) in origins {
            let ceiling = if bound_rate {
                let mut cost = 0.0;
                for row in leaf_costs.chunks_exact(width).skip(y).take(h) {
                    for &leaf in &row[x..x + w] {
                        cost += leaf;
                    }
                }
                cost
            } else {
                f64::INFINITY
            };
            let (cost, qf) = price(x, y, raw, ceiling);
            add(x, y, raw, cost, qf);
        }
    }

    let selected = select_cover(width, height, &rectangles, TILE_STATE_LIMIT)
        .unwrap_or_else(|| (0..width * height).collect());
    TilePlan {
        cost: selected.iter().map(|&i| rectangles[i].cost).sum(),
        items: selected.iter().map(|&i| candidates[i]).collect(),
    }
}

#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LayoutSearch {
    Legacy,
    Frontier,
    Hierarchical,
    HierarchicalUncached,
}

#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
impl LayoutSearch {
    fn for_frame(explicit: Option<Self>, strict_dct: bool) -> Self {
        if strict_dct {
            return Self::Legacy;
        }
        explicit.unwrap_or_else(
            || match std::env::var_os("IMAZEN_JXLRDO_LAYOUT").as_deref() {
                Some(arm) if arm == "hierarchical-v1" => Self::Hierarchical,
                Some(arm) if arm == "hierarchical-uncached-v1" => Self::HierarchicalUncached,
                Some(arm) if arm == "frontier-v1" => Self::Frontier,
                _ => Self::Legacy,
            },
        )
    }
}

impl VarDctEncoder {
    /// Clean-room Exact Rate-Distortion Multi-Block AC Strategy Selection for `LossyTuning::Ssim2`.
    ///
    /// Trains a real JXL ANS bit-cost model from the Pass-1 `TransformOutput`,
    /// linearizes multi-scale SSIMULACRA2 around the Pass-1 reconstruction,
    /// and solves exact bottom-up 2D DP per 4×4-block superblock in parallel.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::vardct) fn select_ac_strategy_rd(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        quant_field_float: &mut [f32],
        cfl_map: &CflMap,
        ac_strategy: &mut AcStrategyMap,
        pass1_out: &TransformOutput,
        global_lambda: f64,
        knobs: &Ssim2TuneKnobs,
        _allow_banded_merges: bool,
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))] layout_search: Option<
            LayoutSearch,
        >,
        #[cfg(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        ))]
        mut retained: Option<&mut retained::Plan>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<luma_band::Plan> {
        let mut luma_bands = luma_band::Plan::default();
        if !knobs.rd_acs_enable || xsize_blocks == 0 || ysize_blocks == 0 {
            return Ok(luma_bands);
        }
        crate::error::check_stop(stop)?;

        let Some(sref) =
            Ssim2Ref::new_interleaved(linear_rgb, width, height, self.intensity_target)
        else {
            return Ok(luma_bands);
        };

        // 1) Compute baseline L4 norms (and optionally exact 6-scale + EPF^T adjoint context)
        //    from Pass-1 reconstruction.
        let use_adj_rd = knobs.rd_acs_adjoint && params.distance >= knobs.rd_acs_adj_min_d;
        let padded_height = ysize_blocks * BLOCK_DIM;
        let padded_pixels = padded_width * padded_height;
        let mut recon_xyb = reconstruct_xyb(
            &pass1_out.quant_dc,
            &pass1_out.quant_ac,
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
        let (adj_ctx_opt, lin_w): (Option<AdjointRdCtx>, LinearizedSsim2Weights) = if use_adj_rd {
            let num_blocks = xsize_blocks * ysize_blocks;
            let xyb_src = [xyb_x, xyb_y, xyb_b];
            let mut dc_bias: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; num_blocks]);
            for c in 0..3 {
                for by in 0..ysize_blocks {
                    let py0 = by * BLOCK_DIM;
                    for bx in 0..xsize_blocks {
                        let px0 = bx * BLOCK_DIM;
                        let mut sum = 0.0f32;
                        let mut cnt = 0.0f32;
                        for dy in 0..BLOCK_DIM {
                            let y = py0 + dy;
                            if y >= height {
                                break;
                            }
                            let row = y * padded_width + px0;
                            for dx in 0..BLOCK_DIM {
                                if px0 + dx >= width {
                                    break;
                                }
                                sum += recon_xyb[c][row + dx] - xyb_src[c][row + dx];
                                cnt += 1.0;
                            }
                        }
                        dc_bias[c][by * xsize_blocks + bx] =
                            if cnt > 0.0 { sum / cnt } else { 0.0 };
                    }
                }
            }
            let mut filt = recon_xyb.clone();
            if self.enable_gaborish {
                gab_smooth_visible(&mut filt, padded_width, padded_height, width, height);
            }
            let sharp_uni = vec![7u8; num_blocks];
            let record_epf = params.epf_iters > 0;
            let (filt_epf, snaps) = apply_epf_recording(
                &filt,
                params,
                quant_field,
                &sharp_uni,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                padded_width,
                padded_height,
                width,
                height,
                record_epf,
                self.budget.as_ref(),
            )?;
            let mut g_xyb: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; padded_pixels]);
            let mut g_tmp: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; padded_pixels]);
            let mut curv = MultiScaleCurv::new(width, height, sref.scales.len());
            let mut adj_sc = Ssim2AdjointScratch::for_reference(&sref);
            {
                let [ref mut gx, ref mut gy, ref mut gb] = g_xyb;
                let _ = sref.eval_and_xyb_grad(
                    [&filt_epf[0], &filt_epf[1], &filt_epf[2]],
                    padded_width,
                    padded_height,
                    self.intensity_target,
                    true,
                    [gx, gy, gb],
                    &mut curv,
                    &mut adj_sc,
                );
            }
            if record_epf {
                let inv_sigma = super::epf::compute_inv_sigma_map_with_sigma(
                    quant_field,
                    &sharp_uni,
                    params.scale,
                    xsize_blocks,
                    ysize_blocks,
                    ac_strategy,
                    params.epf_sigma,
                );
                let epf_sp = params.epf_sigma.unwrap_or_default();
                for (step_id, snap) in snaps.iter().rev() {
                    epf_step_adjoint(
                        *step_id,
                        snap,
                        &inv_sigma,
                        xsize_blocks,
                        padded_width,
                        width,
                        height,
                        epf_sp,
                        &g_xyb,
                        &mut g_tmp,
                    );
                    core::mem::swap(&mut g_xyb, &mut g_tmp);
                }
            }
            if self.enable_gaborish {
                gab_smooth_visible(&mut g_xyb, padded_width, padded_height, width, height);
            }
            let dummy_lin = LinearizedSsim2Weights {
                u1_s: [[0.0; 3]; 5],
                u4_s: [[0.0; 3]; 5],
                u4_a: [[0.0; 3]; 5],
                u4_d: [[0.0; 3]; 5],
            };
            (
                Some(AdjointRdCtx {
                    recon_xyb,
                    dc_bias,
                    g_xyb,
                    curv,
                    xsize_blocks,
                    kappa: knobs.rd_acs_adj_kappa.max(0.1) as f64,
                }),
                dummy_lin,
            )
        } else {
            if knobs.rd_acs_local_epf && params.epf_iters > 0 {
                let sharp_uni = vec![7u8; xsize_blocks * ysize_blocks];
                super::epf::apply_epf_with_sigma(
                    &mut recon_xyb,
                    quant_field,
                    &sharp_uni,
                    params.scale,
                    params.epf_iters,
                    xsize_blocks,
                    ysize_blocks,
                    padded_width,
                    padded_height,
                    ac_strategy,
                    (width, height),
                    self.budget.as_ref(),
                    params.epf_sigma,
                )?;
            }
            let mut rr = vec![0.0f32; padded_pixels];
            let mut rg = vec![0.0f32; padded_pixels];
            let mut rb = vec![0.0f32; padded_pixels];
            xyb_to_linear_rgb_planar(
                &recon_xyb[0],
                &recon_xyb[1],
                &recon_xyb[2],
                &mut rr,
                &mut rg,
                &mut rb,
                padded_pixels,
            );
            super::reconstruct::normalize_metric_rgb(
                [&mut rr, &mut rg, &mut rb],
                width,
                height,
                padded_width,
                self.intensity_target,
            );
            let mut ssim_sc = Ssim2Scratch::new(width, height);
            let mut empty_a: [f32; 0] = [];
            let mut empty_b: [f32; 0] = [];
            let _ = sref.compare_and_block_grad(
                &rr,
                &rg,
                &rb,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                1.0,
                1.0,
                &[],
                &[],
                &mut empty_a,
                &mut empty_b,
                &mut ssim_sc,
            );
            let mut lin_w = LinearizedSsim2Weights::from_ref_and_norms(&sref, &ssim_sc.last_l4);
            // Weapon 21D: EPF-aware HF attenuation at d >= 2.5 so `select_ac_strategy_rd` accounts
            // for downstream 2-3 pass EPF smoothing of scale-0/1 HF quantization noise.
            if knobs.rd_acs_epf_s0_damp > 0.0 && params.epf_iters >= 2 {
                let s0_keep = (1.0 - knobs.rd_acs_epf_s0_damp as f64).clamp(0.10, 1.0);
                let s1_keep = (1.0 - 0.5 * knobs.rd_acs_epf_s0_damp as f64).clamp(0.25, 1.0);
                lin_w.u4_s[0][1] *= s0_keep;
                lin_w.u4_d[0][1] *= s0_keep;
                lin_w.u4_s[1][1] *= s1_keep;
                lin_w.u4_d[1][1] *= s1_keep;
                lin_w.u4_s[1][0] *= s1_keep;
            }
            (None, lin_w)
        };

        let frame_ac = FrameAc {
            blocks: (xsize_blocks, ysize_blocks),
            layout: ac_strategy,
            quant: quant_field,
            distance: params.distance,
        };
        #[cfg(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        ))]
        let prediction = if layout_search.is_some() {
            FirstOwnerPrediction::Emitted
        } else {
            FirstOwnerPrediction::Legacy
        };
        #[cfg(not(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        )))]
        let prediction = FirstOwnerPrediction::Legacy;
        let rates = AcEntropyModel::train(self, frame_ac, pass1_out, knobs, prediction, stop)?;
        let block_ctx_map = &rates.contexts;
        let custom_orders = &rates.orders;
        let used_orders = rates.used_orders;
        let ans_cost = &rates.costs;

        // 2b) Weapon 27C: Exact 2-probe frame tangent calibration `(w_lo - w_hi) / (bits_hi - bits_lo)`
        // in true `[wsum / bit]` units so `select_ac_strategy_rd` works cleanly across ALL distances!
        let exact_lam_opt: Option<f64> = if knobs.rd_acs_exact_lambda {
            let mut probe_out =
                TransformOutput::new(xsize_blocks, ysize_blocks, self.budget.as_ref())?;
            let mut qf_tmp = quant_field.to_vec();
            let sharp_uni = if params.epf_iters > 0 {
                vec![7u8; xsize_blocks * ysize_blocks]
            } else {
                Vec::new()
            };
            let mut rr_p = vec![0.0f32; padded_pixels];
            let mut rg_p = vec![0.0f32; padded_pixels];
            let mut rb_p = vec![0.0f32; padded_pixels];
            let mut ssim_p = Ssim2Scratch::new(width, height);
            let mut empty_a: [f32; 0] = [];
            let mut empty_b: [f32; 0] = [];
            let mut eval_probe = |scale_mul: f32| -> Result<(f64, f64)> {
                let mut cand = params.clone();
                cand.scale = params.scale * scale_mul;
                cand.inv_scale = 1.0 / cand.scale.max(1e-12);
                qf_tmp.copy_from_slice(quant_field);
                self.transform_and_quantize_into_rdoq(
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    &cand,
                    &mut qf_tmp,
                    cfl_map,
                    ac_strategy,
                    &mut probe_out,
                    None,
                    stop,
                );
                let mut rec = reconstruct_xyb(
                    &probe_out.quant_dc,
                    &probe_out.quant_ac,
                    &cand,
                    &qf_tmp,
                    cfl_map,
                    ac_strategy,
                    xsize_blocks,
                    ysize_blocks,
                    self.resolved_improvements.dc_adaptive_smoothing,
                    self.profile.quant_weights_libjxl,
                    self.profile.dct_pass_order_libjxl,
                );
                if self.enable_gaborish {
                    gab_smooth_visible(&mut rec, padded_width, padded_height, width, height);
                }
                if (use_adj_rd || knobs.rd_acs_local_epf) && cand.epf_iters > 0 {
                    super::epf::apply_epf_with_sigma(
                        &mut rec,
                        &qf_tmp,
                        &sharp_uni,
                        cand.scale,
                        cand.epf_iters,
                        xsize_blocks,
                        ysize_blocks,
                        padded_width,
                        padded_height,
                        ac_strategy,
                        (width, height),
                        self.budget.as_ref(),
                        cand.epf_sigma,
                    )?;
                }
                xyb_to_linear_rgb_planar(
                    &rec[0],
                    &rec[1],
                    &rec[2],
                    &mut rr_p,
                    &mut rg_p,
                    &mut rb_p,
                    padded_pixels,
                );
                super::reconstruct::normalize_metric_rgb(
                    [&mut rr_p, &mut rg_p, &mut rb_p],
                    width,
                    height,
                    padded_width,
                    self.intensity_target,
                );
                let (_score, wsum) = sref.compare_and_block_grad(
                    &rr_p,
                    &rg_p,
                    &rb_p,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    1.0,
                    1.0,
                    &[],
                    &[],
                    &mut empty_a,
                    &mut empty_b,
                    &mut ssim_p,
                );
                let p_groups = rates.tokens(frame_ac, &probe_out, stop)?;
                let bits: f64 = p_groups
                    .iter()
                    .map(|g| {
                        let mut s = 0.0f64;
                        for tok in g {
                            s += ans_cost.token_bits(tok.context() as usize, tok.value) as f64;
                        }
                        s
                    })
                    .sum();
                Ok((wsum, bits))
            };
            let (w_lo, b_lo) = eval_probe(0.90)?;
            let (w_hi, b_hi) = eval_probe(1.10)?;
            if w_lo > w_hi + 1e-9 && b_hi > b_lo + 10.0 {
                Some(((w_lo - w_hi) / (b_hi - b_lo)).clamp(1e-7, 1.0))
            } else {
                None
            }
        } else {
            None
        };

        let x_qm_mul = super::tuning_policy::qm_scale_mul(params.x_qm_scale);
        let b_qm_mul = super::tuning_policy::qm_scale_mul(params.b_qm_scale);
        let strict_dct = self.profile.dct_pass_order_libjxl;
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let layout_search = LayoutSearch::for_frame(layout_search, strict_dct);
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let reuse_forward = layout_search == LayoutSearch::Hierarchical;
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let use_hierarchy = matches!(
            layout_search,
            LayoutSearch::Hierarchical | LayoutSearch::HierarchicalUncached
        );
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let use_frontier = layout_search != LayoutSearch::Legacy;
        #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
        let (use_frontier, use_hierarchy, reuse_forward) = (false, false, false);
        let plan_side = if use_frontier && !use_hierarchy {
            TILE_DIM_IN_BLOCKS
        } else {
            4
        };
        let sb_cols = div_ceil(xsize_blocks, plan_side);
        let sb_rows = div_ceil(ysize_blocks, plan_side);
        let num_sbs = sb_cols * sb_rows;
        let d_log = (params.distance.max(1.0) as f64 / 2.0).ln().max(0.0);
        let lambda_rd = if let Some(lam_frame) = exact_lam_opt {
            lam_frame * knobs.rd_acs_lambda_mul as f64
        } else {
            (if global_lambda > 0.0 {
                global_lambda
            } else {
                2e-4
            }) * knobs.rd_acs_lambda_mul as f64
                * (1.0 + knobs.rd_acs_d_slope as f64 * d_log).max(0.25)
        };
        let exact_s2_floor = knobs.rd_acs_exact_lambda;
        let meta_bits = knobs.rd_acs_meta_bits as f64;
        let large_meta_extra = knobs.rd_acs_large_meta_extra as f64;
        let use_s4 = knobs.rd_acs_use_s4;
        let s3_scale = knobs.rd_acs_s3_scale as f64;
        let use_local_epf = knobs.rd_acs_local_epf;
        let allow_shifted = knobs.rd_acs_shifted;
        let allow_64 = knobs.rd_acs_allow_64 && !knobs.disable_dct64;
        let allow_128 = knobs.rd_acs_allow_128 && !knobs.disable_dct64;
        let dc_ctx_opt: Option<DcRdCtx<'_>> = if knobs.rd_acs_price_dc {
            let mut bctx_counts = vec![0usize; block_ctx_map.num_ctxs];
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    if !ac_strategy.is_first(bx, by) {
                        continue;
                    }
                    let scode = ac_strategy.strategy_code(bx, by);
                    let qf_val = quant_field[by * xsize_blocks + bx] as u32;
                    for c in 0..3 {
                        let b = block_ctx_map.block_context(c, scode, qf_val);
                        if b < bctx_counts.len() {
                            bctx_counts[b] += 1;
                        }
                    }
                }
            }
            Some(DcRdCtx::from_pass1(
                &pass1_out.quant_dc,
                xsize_blocks,
                ysize_blocks,
                knobs.rd_acs_dc_rate_mul.max(0.0) as f64,
                bctx_counts,
            ))
        } else {
            None
        };
        let trellis_lam = knobs.trellis_lambda.max(0.0);
        let init_dz_y = if trellis_lam > 0.0 {
            knobs.trellis_init_dz_y
        } else {
            0.56
        };
        let allow_small = knobs.rd_acs_allow_small && params.distance <= knobs.rd_acs_small_max_d;
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let exclude_strips = !strict_dct
            && self.effort >= 12
            && std::env::var_os("IMAZEN_JXLRDO_LAYOUT_STRIPS").is_some_and(|s| s == "off-v1");
        #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
        let exclude_strips = false;
        let xyb = [xyb_x, xyb_y, xyb_b];
        let qf_ro: &[u8] = quant_field;

        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let (bound_rate, coarse_quant, metadata_prices) = if use_hierarchy && self.effort >= 12 {
            let arm = std::env::var_os("IMAZEN_JXLRDO_LAYOUT_QUOTE");
            let use_metadata = arm.as_deref() == Some("metadata-v1".as_ref());
            let coarse = use_metadata || arm.as_deref() == Some("coarse-qf-v1".as_ref());
            let bound = (coarse || arm.as_deref() == Some("rate-bound-v1".as_ref()))
                && adj_ctx_opt.is_none()
                && s3_scale >= 0.0
                && [&lin_w.u1_s, &lin_w.u4_s, &lin_w.u4_a, &lin_w.u4_d]
                    .into_iter()
                    .flatten()
                    .flatten()
                    .all(|weight| *weight >= 0.0);
            let prices = if use_metadata {
                Some(metadata::MetadataPrices::new(
                    ac_strategy,
                    qf_ro,
                    (xsize_blocks, ysize_blocks),
                    AnsBuildOptions {
                        enhanced_clustering: self.profile.enhanced_clustering_vardct,
                        optimize_uint_configs: self.profile.optimize_uint_configs_vardct,
                        total_pixel_hint: None,
                        ans_strategy: self.profile.ans_histogram_strategy_vardct,
                        libjxl_params: false,
                    },
                    self.budget.as_ref(),
                    stop,
                )?)
            } else {
                None
            };
            (bound, coarse, prices)
        } else {
            (false, false, None)
        };
        #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
        let (bound_rate, coarse_quant) = (false, false);
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let edge_isolation = edge_isolation::EdgeIsolation::from_env(
            use_hierarchy && self.effort >= 12,
            linear_rgb,
            width,
            height,
        );
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let sparse_merges = use_hierarchy
            && self.effort >= 12
            && std::env::var_os("IMAZEN_JXLRDO_LAYOUT_HF_LIMIT")
                .is_some_and(|arm| arm == "merge-sparse-v1");
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let banded_merges = use_hierarchy
            && _allow_banded_merges
            && std::env::var_os("IMAZEN_JXLRDO_LAYOUT_PAYLOAD")
                .is_some_and(|arm| arm == "harmonic-luma-v1");
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let detail_leaves = texture::DetailLeaves::from_env(
            use_hierarchy && _allow_banded_merges && (allow_64 || allow_128),
            linear_rgb,
            (width, height),
            self.budget.as_ref(),
            stop,
        )?;
        let quote = |sc: &mut RdEvalScratch,
                     bx,
                     by,
                     raw,
                     q,
                     signaling,
                     ceiling,
                     max_hf_nonzeros,
                     luma_harmonics| {
            eval_candidate_rd(
                xyb,
                padded_width,
                width,
                height,
                bx,
                by,
                raw,
                q,
                params,
                x_qm_mul,
                b_qm_mul,
                cfl_map,
                block_ctx_map,
                custom_orders.as_deref(),
                used_orders,
                ans_cost,
                &pass1_out.nzeros,
                &sref,
                &lin_w,
                lambda_rd,
                trellis_lam,
                init_dz_y,
                signaling,
                use_s4,
                s3_scale,
                use_local_epf,
                exact_s2_floor,
                strict_dct,
                adj_ctx_opt.as_ref(),
                dc_ctx_opt.as_ref(),
                ceiling,
                max_hf_nonzeros,
                luma_harmonics,
                sc,
            )
        };
        let evaluate = |sc: &mut RdEvalScratch,
                        bx: usize,
                        by: usize,
                        raw: u8,
                        ceiling: f64,
                        luma_harmonics: Option<usize>|
         -> (f64, u8) {
            if exclude_strips && matches!(raw, RAW_STRATEGY_DCT32X8 | RAW_STRATEGY_DCT8X32) {
                return (f64::INFINITY, qf_ro[by * xsize_blocks + bx].max(1));
            }
            let cx = COVERED_X[raw as usize];
            let cy = COVERED_Y[raw as usize];
            #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
            let max_hf_nonzeros = if sparse_merges {
                hierarchy::hf_nonzero_limit(cx, cy)
            } else {
                None
            };
            #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
            let max_hf_nonzeros: Option<usize> = None;
            #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
            if edge_isolation
                .as_ref()
                .is_some_and(|mask| mask.excludes(bx, by, cx, cy))
            {
                return (f64::INFINITY, qf_ro[by * xsize_blocks + bx].max(1));
            }
            let (cands, nc) = if cx == 1 && cy == 1 {
                let q = qf_ro[by * xsize_blocks + bx].max(1);
                ([q, q, q], 1)
            } else {
                region_qf_candidates(qf_ro, xsize_blocks, bx, by, cx, cy)
            };
            let coarse = if coarse_quant && (cx >= 8 || cy >= 8) {
                let q = ((u16::from(cands[0]) * 3 + 2) / 4).max(1) as u8;
                (!cands[..nc].contains(&q)).then_some(q)
            } else {
                None
            };
            let mut best_j = f64::INFINITY;
            let mut best_q = cands[0];
            let nominal_signaling = nominal_metadata_bits(raw, meta_bits, large_meta_extra);
            let half = max_hf_nonzeros.and_then(|_| {
                let q = (cands[0] / 2).max(1);
                (!cands[..nc].contains(&q) && coarse != Some(q)).then_some(q)
            });
            for q in cands[..nc].iter().copied().chain(coarse).chain(half) {
                if half == Some(q) && best_j.is_finite() {
                    break;
                }
                let cost_ceiling = if bound_rate {
                    best_j.min(ceiling)
                } else {
                    f64::INFINITY
                };
                #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
                let signaling = metadata_prices
                    .as_ref()
                    .map_or(nominal_signaling, |prices| {
                        prices.quote(bx, by, STRATEGY_CODE_LUT[raw as usize], q)
                    });
                #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
                let signaling = nominal_signaling;
                let j = quote(
                    sc,
                    bx,
                    by,
                    raw,
                    q,
                    signaling,
                    cost_ceiling,
                    max_hf_nonzeros,
                    luma_harmonics,
                );
                if j < best_j {
                    best_j = j;
                    best_q = q;
                }
            }
            (best_j, best_q)
        };

        let mut sb_plans: Vec<(usize, usize, f64, Vec<PlacedStrat>)> =
            crate::parallel::parallel_map_with_scratch(
                num_sbs,
                || RdEvalScratch::for_layout(reuse_forward),
                |sc, sb_idx| {
                    let sbx = sb_idx % sb_cols;
                    let sby = sb_idx / sb_cols;
                    let bx0 = sbx * plan_side;
                    let by0 = sby * plan_side;
                    let w_sb = (xsize_blocks - bx0).min(plan_side);
                    let h_sb = (ysize_blocks - by0).min(plan_side);
                    if use_frontier && crate::error::check_stop(stop).is_err() {
                        return (bx0, by0, f64::INFINITY, Vec::new());
                    }

                    let small_list: &[u8] = if allow_small {
                        &SMALL_1X1_STRATEGIES
                    } else {
                        &SMALL_1X1_STRATEGIES[..1]
                    };
                    #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
                    if use_frontier {
                        let plan = plan_frontier_tile(
                            w_sb,
                            h_sb,
                            small_list,
                            allow_64 && !use_hierarchy,
                            bound_rate,
                            |ox, oy, raw, ceiling| {
                                evaluate(sc, bx0 + ox, by0 + oy, raw, ceiling, None)
                            },
                        );
                        return (bx0, by0, plan.cost, plan.items);
                    }
                    let mut eval_rect =
                        |ox, oy, raw| evaluate(sc, bx0 + ox, by0 + oy, raw, f64::INFINITY, None);

                    // Level 1: Best 1x1 transform for each (ox, oy) in 0..w_sb x 0..h_sb.
                    let mut p1: [[Option<TilePlan>; 4]; 4] = Default::default();
                    for oy in 0..h_sb {
                        for ox in 0..w_sb {
                            let mut best_j = f64::INFINITY;
                            let mut best_s = RAW_STRATEGY_DCT8;
                            let mut best_q = qf_ro[(by0 + oy) * xsize_blocks + (bx0 + ox)].max(1);
                            for &raw in small_list {
                                let (j, q) = eval_rect(ox, oy, raw);
                                if j < best_j {
                                    best_j = j;
                                    best_s = raw;
                                    best_q = q;
                                }
                            }
                            p1[oy][ox] = Some(TilePlan::single(ox, oy, best_s, best_q, best_j));
                        }
                    }

                    // Cache aligned 2x1 (at ox in {0,2}, oy in 0..h_sb) and 1x2 (at ox in 0..w_sb, oy in {0,2})
                    let mut p2x1: [[Option<TilePlan>; 2]; 4] = Default::default();
                    for oy in 0..h_sb {
                        for qx in 0..2 {
                            let ox = qx * 2;
                            if ox + 2 <= w_sb {
                                let split = TilePlan::combine(
                                    p1[oy][ox].as_ref().unwrap(),
                                    p1[oy][ox + 1].as_ref().unwrap(),
                                );
                                let (j, q) = eval_rect(ox, oy, RAW_STRATEGY_DCT8X16);
                                p2x1[oy][qx] = Some(if j < split.cost {
                                    TilePlan::single(ox, oy, RAW_STRATEGY_DCT8X16, q, j)
                                } else {
                                    split
                                });
                            }
                        }
                    }
                    let mut p1x2: [[Option<TilePlan>; 4]; 2] = Default::default();
                    for qy in 0..2 {
                        let oy = qy * 2;
                        if oy + 2 <= h_sb {
                            for ox in 0..w_sb {
                                let split = TilePlan::combine(
                                    p1[oy][ox].as_ref().unwrap(),
                                    p1[oy + 1][ox].as_ref().unwrap(),
                                );
                                let (j, q) = eval_rect(ox, oy, RAW_STRATEGY_DCT16X8);
                                p1x2[qy][ox] = Some(if j < split.cost {
                                    TilePlan::single(ox, oy, RAW_STRATEGY_DCT16X8, q, j)
                                } else {
                                    split
                                });
                            }
                        }
                    }

                    // Level 2: Best 2x2 quadrants (qx in {0,1}, qy in {0,1})
                    let mut p2x2: [[Option<TilePlan>; 2]; 2] = Default::default();
                    for qy in 0..2 {
                        let oy = qy * 2;
                        if oy + 2 > h_sb {
                            continue;
                        }
                        for qx in 0..2 {
                            let ox = qx * 2;
                            if ox + 2 > w_sb {
                                continue;
                            }
                            let horiz = TilePlan::combine(
                                p2x1[oy][qx].as_ref().unwrap(),
                                p2x1[oy + 1][qx].as_ref().unwrap(),
                            );
                            let vert = TilePlan::combine(
                                p1x2[qy][ox].as_ref().unwrap(),
                                p1x2[qy][ox + 1].as_ref().unwrap(),
                            );
                            let mut best = if horiz.cost <= vert.cost { horiz } else { vert };
                            let (j16, q16) = eval_rect(ox, oy, RAW_STRATEGY_DCT16X16);
                            if j16 < best.cost {
                                best = TilePlan::single(ox, oy, RAW_STRATEGY_DCT16X16, q16, j16);
                            }
                            p2x2[qy][qx] = Some(best);
                        }
                    }

                    // Handle partial edge superblocks (w_sb < 4 or h_sb < 4) cleanly.
                    if w_sb < 4 || h_sb < 4 {
                        let mut out_items = Vec::new();
                        let mut used = [[false; 4]; 4];
                        for qy in 0..2 {
                            for qx in 0..2 {
                                if let Some(ref tp) = p2x2[qy][qx] {
                                    out_items.extend_from_slice(&tp.items);
                                    for dy in 0..2 {
                                        for dx in 0..2 {
                                            used[qy * 2 + dy][qx * 2 + dx] = true;
                                        }
                                    }
                                }
                            }
                        }
                        for oy in 0..h_sb {
                            for ox in 0..w_sb {
                                if !used[oy][ox] {
                                    if ox + 1 < w_sb
                                        && !used[oy][ox + 1]
                                        && ox % 2 == 0
                                        && let Some(ref tp) = p2x1[oy][ox / 2]
                                    {
                                        out_items.extend_from_slice(&tp.items);
                                        used[oy][ox] = true;
                                        used[oy][ox + 1] = true;
                                        continue;
                                    }
                                    if oy + 1 < h_sb
                                        && !used[oy + 1][ox]
                                        && oy % 2 == 0
                                        && let Some(ref tp) = p1x2[oy / 2][ox]
                                    {
                                        out_items.extend_from_slice(&tp.items);
                                        used[oy][ox] = true;
                                        used[oy + 1][ox] = true;
                                        continue;
                                    }
                                    out_items
                                        .extend_from_slice(&p1[oy][ox].as_ref().unwrap().items);
                                    used[oy][ox] = true;
                                }
                            }
                        }
                        return (bx0, by0, f64::INFINITY, out_items);
                    }

                    // Full 4x4 superblock:
                    // Level 3a: 4x1 horizontal strips (DCT8X32) and 1x4 vertical strips (DCT32X8),
                    // optionally including shifted 1+2+1 merges (`ox=1` / `oy=1`).
                    let mut p4x1: [Option<TilePlan>; 4] = Default::default();
                    for oy in 0..4 {
                        let mut best_strip = TilePlan::combine(
                            p2x1[oy][0].as_ref().unwrap(),
                            p2x1[oy][1].as_ref().unwrap(),
                        );
                        if allow_shifted {
                            let (j_mid, q_mid) = eval_rect(1, oy, RAW_STRATEGY_DCT8X16);
                            let left = p1[oy][0].as_ref().unwrap();
                            let right = p1[oy][3].as_ref().unwrap();
                            let c_sh = left.cost + j_mid + right.cost;
                            if c_sh < best_strip.cost {
                                let mid =
                                    TilePlan::single(1, oy, RAW_STRATEGY_DCT8X16, q_mid, j_mid);
                                best_strip =
                                    TilePlan::combine(&TilePlan::combine(left, &mid), right);
                            }
                        }
                        let (j, q) = eval_rect(0, oy, RAW_STRATEGY_DCT8X32);
                        p4x1[oy] = Some(if j < best_strip.cost {
                            TilePlan::single(0, oy, RAW_STRATEGY_DCT8X32, q, j)
                        } else {
                            best_strip
                        });
                    }
                    let mut p1x4: [Option<TilePlan>; 4] = Default::default();
                    for ox in 0..4 {
                        let mut best_strip = TilePlan::combine(
                            p1x2[0][ox].as_ref().unwrap(),
                            p1x2[1][ox].as_ref().unwrap(),
                        );
                        if allow_shifted {
                            let (j_mid, q_mid) = eval_rect(ox, 1, RAW_STRATEGY_DCT16X8);
                            let top = p1[0][ox].as_ref().unwrap();
                            let bot = p1[3][ox].as_ref().unwrap();
                            let c_sh = top.cost + j_mid + bot.cost;
                            if c_sh < best_strip.cost {
                                let mid =
                                    TilePlan::single(ox, 1, RAW_STRATEGY_DCT16X8, q_mid, j_mid);
                                best_strip = TilePlan::combine(&TilePlan::combine(top, &mid), bot);
                            }
                        }
                        let (j, q) = eval_rect(ox, 0, RAW_STRATEGY_DCT32X8);
                        p1x4[ox] = Some(if j < best_strip.cost {
                            TilePlan::single(ox, 0, RAW_STRATEGY_DCT32X8, q, j)
                        } else {
                            best_strip
                        });
                    }

                    // Level 3b: 4x2 halves (DCT16X32 vs 2x(2x2) vs 2x(4x1))
                    let mut p4x2: [Option<TilePlan>; 2] = Default::default();
                    for qy in 0..2 {
                        let oy = qy * 2;
                        let from_2x2 = TilePlan::combine(
                            p2x2[qy][0].as_ref().unwrap(),
                            p2x2[qy][1].as_ref().unwrap(),
                        );
                        let from_4x1 = TilePlan::combine(
                            p4x1[oy].as_ref().unwrap(),
                            p4x1[oy + 1].as_ref().unwrap(),
                        );
                        let mut best = if from_2x2.cost <= from_4x1.cost {
                            from_2x2
                        } else {
                            from_4x1
                        };
                        let (j, q) = eval_rect(0, oy, RAW_STRATEGY_DCT16X32);
                        if j < best.cost {
                            best = TilePlan::single(0, oy, RAW_STRATEGY_DCT16X32, q, j);
                        }
                        p4x2[qy] = Some(best);
                    }

                    // Level 3c: 2x4 halves (DCT32X16 vs 2x(2x2) vs 2x(1x4))
                    let mut p2x4: [Option<TilePlan>; 2] = Default::default();
                    for qx in 0..2 {
                        let ox = qx * 2;
                        let from_2x2 = TilePlan::combine(
                            p2x2[0][qx].as_ref().unwrap(),
                            p2x2[1][qx].as_ref().unwrap(),
                        );
                        let from_1x4 = TilePlan::combine(
                            p1x4[ox].as_ref().unwrap(),
                            p1x4[ox + 1].as_ref().unwrap(),
                        );
                        let mut best = if from_2x2.cost <= from_1x4.cost {
                            from_2x2
                        } else {
                            from_1x4
                        };
                        let (j, q) = eval_rect(ox, 0, RAW_STRATEGY_DCT32X16);
                        if j < best.cost {
                            best = TilePlan::single(ox, 0, RAW_STRATEGY_DCT32X16, q, j);
                        }
                        p2x4[qx] = Some(best);
                    }

                    // Level 4: Full 4x4 (DCT32X32 vs 2x(4x2) vs 2x(2x4))
                    let h_split =
                        TilePlan::combine(p4x2[0].as_ref().unwrap(), p4x2[1].as_ref().unwrap());
                    let v_split =
                        TilePlan::combine(p2x4[0].as_ref().unwrap(), p2x4[1].as_ref().unwrap());
                    let mut best = if h_split.cost <= v_split.cost {
                        h_split
                    } else {
                        v_split
                    };
                    let (j32, q32) = eval_rect(0, 0, RAW_STRATEGY_DCT32X32);
                    if j32 < best.cost {
                        best = TilePlan::single(0, 0, RAW_STRATEGY_DCT32X32, q32, j32);
                    }

                    (bx0, by0, best.cost, best.items)
                },
            );
        if use_frontier {
            if sb_plans.iter().any(|(_, _, _, items)| items.is_empty()) {
                return Err(crate::error::Error::Cancelled);
            }
            crate::error::check_stop(stop)?;
        }

        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        if use_hierarchy && (allow_64 || allow_128) {
            let root = if allow_128 { 16 } else { 8 };
            let cols = xsize_blocks.div_ceil(root);
            let rows = ysize_blocks.div_ceil(root);
            let costs = sb_plans.iter().map(|p| p.2).collect::<Vec<_>>();
            let leaves = hierarchy::Leaves {
                frame_blocks: (xsize_blocks, ysize_blocks),
                costs: &costs,
                columns: sb_cols,
            };
            let merges = crate::parallel::parallel_map_with_scratch(
                cols * rows,
                || RdEvalScratch::for_layout(reuse_forward),
                |sc, index| {
                    let mut excluded = 0;
                    let merges = hierarchy::choose_merges(
                        &leaves,
                        (index % cols * root, index / cols * root),
                        root,
                        hierarchy::merge_shapes(allow_64, allow_128),
                        bound_rate,
                        |bx, by, strategy, ceiling| {
                            if crate::error::check_stop(stop).is_err() {
                                return (f64::INFINITY, 1, None);
                            }
                            let raw = usize::from(strategy);
                            if detail_leaves.as_ref().is_some_and(|guard| {
                                guard.excludes(bx, by, COVERED_X[raw], COVERED_Y[raw])
                            }) {
                                excluded += 1;
                                return (f64::INFINITY, 1, None);
                            }
                            let (full, qf) = evaluate(sc, bx, by, strategy, ceiling, None);
                            if banded_merges {
                                let band_ceiling = full.min(ceiling);
                                let (limited, reduced_qf) =
                                    evaluate(sc, bx, by, strategy, band_ceiling, Some(3));
                                if limited < full {
                                    return (limited, reduced_qf, Some(3));
                                }
                            }
                            (full, qf, None)
                        },
                    );
                    (merges, excluded)
                },
            );
            crate::error::check_stop(stop)?;
            let mut selected = [0; COVERED_X.len()];
            let mut banded = 0;
            let mut excluded = 0;
            for m in merges.into_iter().flat_map(|(merges, count)| {
                excluded += count;
                merges
            }) {
                let x = m.bx / hierarchy::CHILD_BLOCKS;
                let y = m.by / hierarchy::CHILD_BLOCKS;
                let w = COVERED_X[m.strategy as usize] / hierarchy::CHILD_BLOCKS;
                let h = COVERED_Y[m.strategy as usize] / hierarchy::CHILD_BLOCKS;
                #[cfg(feature = "ssim2-loop")]
                if let Some(plan) = retained.as_deref_mut()
                    && w.max(h) == 2
                {
                    let (parent_x, parent_y) = (m.bx, m.by);
                    let children = sb_plans
                        .chunks_exact(sb_cols)
                        .skip(y)
                        .take(h)
                        .flat_map(|row| &row[x..x + w])
                        .flat_map(|(bx, by, _, items)| {
                            items.iter().map(move |item| retained::Child {
                                x: (bx - parent_x) as u8 + item.ox,
                                y: (by - parent_y) as u8 + item.oy,
                                strategy: item.raw_strategy,
                                qf: item.qf,
                            })
                        });
                    plan.push(m.bx, m.by, m.strategy, children);
                }
                for row in sb_plans.chunks_exact_mut(sb_cols).skip(y).take(h) {
                    for child in &mut row[x..x + w] {
                        child.3.clear();
                    }
                }
                sb_plans[y * sb_cols + x].3.push(PlacedStrat {
                    ox: 0,
                    oy: 0,
                    raw_strategy: m.strategy,
                    qf: m.qf,
                });
                if let Some(harmonics) = m.luma_harmonics {
                    luma_bands.push(m.bx, m.by, m.strategy, harmonics);
                    banded += 1;
                }
                selected[m.strategy as usize] += 1;
            }
            #[cfg(feature = "ssim2-loop")]
            if let Some(plan) = retained {
                plan.sort();
            }
            if std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref()
                == Some("1".as_ref())
            {
                eprintln!(
                    "layout_hierarchical roots={} selected_by_strategy={selected:?}",
                    cols * rows
                );
                if sparse_merges {
                    eprintln!(
                        "layout_sparse_hf merged_64_budget_divisor=8 merged_128_budget_divisor=16"
                    );
                }
                if banded_merges {
                    eprintln!("layout_luma_band selected_owners={banded}");
                }
                if let Some(guard) = detail_leaves.as_ref() {
                    let (reserved, leaves, cutoff) = guard.summary();
                    eprintln!(
                        "layout_texture leaves={leaves} reserved={reserved} excluded={excluded} cutoff={cutoff:.9}"
                    );
                }
            }
        }

        // 3b) Optional Level-5 8x8-block pass (DCT64x32, DCT32x64, DCT64x64) and
        //     Level-6 16x16-block pass (DCT128x64, DCT64x128, DCT128x128) strictly within
        //     32x32-block pass-group boundaries.
        let plans_per_tile = TILE_DIM_IN_BLOCKS / plan_side;
        if !use_hierarchy
            && (allow_64 && !use_frontier || allow_128)
            && sb_cols >= 2
            && sb_rows >= 2
        {
            let t8_cols = sb_cols / plans_per_tile;
            let t8_rows = sb_rows / plans_per_tile;
            let num_t8 = t8_cols * t8_rows;
            let sb_costs: Vec<f64> = sb_plans.iter().map(|p| p.2).collect();
            let mut t8_costs = vec![f64::INFINITY; num_t8];
            for ty8 in 0..t8_rows {
                for tx8 in 0..t8_cols {
                    let sbx0 = tx8 * plans_per_tile;
                    let sby0 = ty8 * plans_per_tile;
                    if tx8 * 8 + 8 <= xsize_blocks && ty8 * 8 + 8 <= ysize_blocks {
                        let c00 = sb_costs[sby0 * sb_cols + sbx0];
                        if use_frontier {
                            t8_costs[ty8 * t8_cols + tx8] = c00;
                            continue;
                        }
                        let c10 = sb_costs[sby0 * sb_cols + sbx0 + 1];
                        let c01 = sb_costs[(sby0 + 1) * sb_cols + sbx0];
                        let c11 = sb_costs[(sby0 + 1) * sb_cols + sbx0 + 1];
                        if c00.is_finite() && c10.is_finite() && c01.is_finite() && c11.is_finite()
                        {
                            t8_costs[ty8 * t8_cols + tx8] = c00 + c10 + c01 + c11;
                        }
                    }
                }
            }
            if allow_64 && !use_frontier {
                let upgrades: Vec<(usize, usize, f64, Option<Vec<(usize, usize, u8, u8)>>)> =
                    crate::parallel::parallel_map_with_scratch(
                        num_t8,
                        RdEvalScratch::new,
                        |sc, t_idx| {
                            let tx8 = t_idx % t8_cols;
                            let ty8 = t_idx / t8_cols;
                            let sbx0 = tx8 * 2;
                            let sby0 = ty8 * 2;
                            let bx0 = sbx0 * 4;
                            let by0 = sby0 * 4;
                            let base_cost = t8_costs[t_idx];
                            if !base_cost.is_finite() {
                                return (sbx0, sby0, f64::INFINITY, None);
                            }
                            let c00 = sb_costs[sby0 * sb_cols + sbx0];
                            let c10 = sb_costs[sby0 * sb_cols + sbx0 + 1];
                            let c01 = sb_costs[(sby0 + 1) * sb_cols + sbx0];
                            let c11 = sb_costs[(sby0 + 1) * sb_cols + sbx0 + 1];
                            let mut eval64 = |bx: usize, by: usize, raw: u8| -> (f64, u8) {
                                let cx = COVERED_X[raw as usize];
                                let cy = COVERED_Y[raw as usize];
                                let (cands, nc) =
                                    region_qf_candidates(qf_ro, xsize_blocks, bx, by, cx, cy);
                                let mut bj = f64::INFINITY;
                                let mut bq = cands[0];
                                for &q in &cands[..nc] {
                                    let j = eval_candidate_rd(
                                        xyb,
                                        padded_width,
                                        width,
                                        height,
                                        bx,
                                        by,
                                        raw,
                                        q,
                                        params,
                                        x_qm_mul,
                                        b_qm_mul,
                                        cfl_map,
                                        block_ctx_map,
                                        custom_orders.as_deref(),
                                        used_orders,
                                        ans_cost,
                                        &pass1_out.nzeros,
                                        &sref,
                                        &lin_w,
                                        lambda_rd,
                                        trellis_lam,
                                        init_dz_y,
                                        nominal_metadata_bits(raw, meta_bits, large_meta_extra),
                                        use_s4,
                                        s3_scale,
                                        use_local_epf,
                                        exact_s2_floor,
                                        strict_dct,
                                        adj_ctx_opt.as_ref(),
                                        dc_ctx_opt.as_ref(),
                                        f64::INFINITY,
                                        None,
                                        None,
                                        sc,
                                    );
                                    if j < bj {
                                        bj = j;
                                        bq = q;
                                    }
                                }
                                (bj, bq)
                            };
                            let (jt, qt) = eval64(bx0, by0, RAW_STRATEGY_DCT32X64);
                            let (jb, qb) = eval64(bx0, by0 + 4, RAW_STRATEGY_DCT32X64);
                            let (jl, ql) = eval64(bx0, by0, RAW_STRATEGY_DCT64X32);
                            let (jr, qr) = eval64(bx0 + 4, by0, RAW_STRATEGY_DCT64X32);
                            let (jf, qf64) = eval64(bx0, by0, RAW_STRATEGY_DCT64X64);

                            let top_use = jt < c00 + c10;
                            let bot_use = jb < c01 + c11;
                            let cost_h = (if top_use { jt } else { c00 + c10 })
                                + (if bot_use { jb } else { c01 + c11 });
                            let left_use = jl < c00 + c01;
                            let right_use = jr < c10 + c11;
                            let cost_v = (if left_use { jl } else { c00 + c01 })
                                + (if right_use { jr } else { c10 + c11 });

                            let best_cost = base_cost.min(cost_h).min(cost_v).min(jf);
                            if best_cost >= base_cost - 1e-12 {
                                return (sbx0, sby0, base_cost, None);
                            }
                            if jf <= cost_h && jf <= cost_v {
                                return (
                                    sbx0,
                                    sby0,
                                    best_cost,
                                    Some(vec![(bx0, by0, RAW_STRATEGY_DCT64X64, qf64)]),
                                );
                            }
                            if cost_h <= cost_v {
                                let mut out = Vec::new();
                                if top_use {
                                    out.push((bx0, by0, RAW_STRATEGY_DCT32X64, qt));
                                }
                                if bot_use {
                                    out.push((bx0, by0 + 4, RAW_STRATEGY_DCT32X64, qb));
                                }
                                return (sbx0, sby0, best_cost, Some(out));
                            }
                            let mut out = Vec::new();
                            if left_use {
                                out.push((bx0, by0, RAW_STRATEGY_DCT64X32, ql));
                            }
                            if right_use {
                                out.push((bx0 + 4, by0, RAW_STRATEGY_DCT64X32, qr));
                            }
                            (sbx0, sby0, best_cost, Some(out))
                        },
                    );
                for (t_idx, (sbx0, sby0, best_cost, up_opt)) in upgrades.into_iter().enumerate() {
                    t8_costs[t_idx] = best_cost;
                    if let Some(items) = up_opt {
                        let i00 = sby0 * sb_cols + sbx0;
                        let i10 = sby0 * sb_cols + sbx0 + 1;
                        let i01 = (sby0 + 1) * sb_cols + sbx0;
                        let i11 = (sby0 + 1) * sb_cols + sbx0 + 1;
                        for &(bx, by, raw, q) in &items {
                            match raw {
                                RAW_STRATEGY_DCT64X64 => {
                                    sb_plans[i00].3 = vec![PlacedStrat {
                                        ox: 0,
                                        oy: 0,
                                        raw_strategy: raw,
                                        qf: q,
                                    }];
                                    sb_plans[i10].3.clear();
                                    sb_plans[i01].3.clear();
                                    sb_plans[i11].3.clear();
                                }
                                RAW_STRATEGY_DCT32X64 => {
                                    if by == sby0 * 4 {
                                        sb_plans[i00].3 = vec![PlacedStrat {
                                            ox: 0,
                                            oy: 0,
                                            raw_strategy: raw,
                                            qf: q,
                                        }];
                                        sb_plans[i10].3.clear();
                                    } else {
                                        sb_plans[i01].3 = vec![PlacedStrat {
                                            ox: 0,
                                            oy: 0,
                                            raw_strategy: raw,
                                            qf: q,
                                        }];
                                        sb_plans[i11].3.clear();
                                    }
                                }
                                RAW_STRATEGY_DCT64X32 => {
                                    if bx == sbx0 * 4 {
                                        sb_plans[i00].3 = vec![PlacedStrat {
                                            ox: 0,
                                            oy: 0,
                                            raw_strategy: raw,
                                            qf: q,
                                        }];
                                        sb_plans[i01].3.clear();
                                    } else {
                                        sb_plans[i10].3 = vec![PlacedStrat {
                                            ox: 0,
                                            oy: 0,
                                            raw_strategy: raw,
                                            qf: q,
                                        }];
                                        sb_plans[i11].3.clear();
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            // 3c) Optional Level-6 16x16-block pass: DCT64x128, DCT128x64, DCT128x128 over 2x2 t8 tiles.
            // Aligned to 16-block multiples so every transform stays strictly inside a 32x32 pass-group.
            if allow_128 && t8_cols >= 2 && t8_rows >= 2 {
                let t16_cols = t8_cols / 2;
                let t16_rows = t8_rows / 2;
                let num_t16 = t16_cols * t16_rows;
                let upgrades128: Vec<Option<Vec<(usize, usize, u8, u8)>>> =
                    crate::parallel::parallel_map_with_scratch(
                        num_t16,
                        RdEvalScratch::new,
                        |sc, idx16| {
                            let tx16 = idx16 % t16_cols;
                            let ty16 = idx16 / t16_cols;
                            let tx8_0 = tx16 * 2;
                            let ty8_0 = ty16 * 2;
                            let bx0 = tx16 * 16;
                            let by0 = ty16 * 16;
                            if bx0 + 16 > xsize_blocks || by0 + 16 > ysize_blocks {
                                return None;
                            }
                            let c00 = t8_costs[ty8_0 * t8_cols + tx8_0];
                            let c10 = t8_costs[ty8_0 * t8_cols + tx8_0 + 1];
                            let c01 = t8_costs[(ty8_0 + 1) * t8_cols + tx8_0];
                            let c11 = t8_costs[(ty8_0 + 1) * t8_cols + tx8_0 + 1];
                            if !(c00.is_finite()
                                && c10.is_finite()
                                && c01.is_finite()
                                && c11.is_finite())
                            {
                                return None;
                            }
                            let mut eval128 = |bx: usize, by: usize, raw: u8| -> (f64, u8) {
                                let cx = COVERED_X[raw as usize];
                                let cy = COVERED_Y[raw as usize];
                                let (cands, nc) =
                                    region_qf_candidates(qf_ro, xsize_blocks, bx, by, cx, cy);
                                let mut bj = f64::INFINITY;
                                let mut bq = cands[0];
                                for &q in &cands[..nc] {
                                    let j = eval_candidate_rd(
                                        xyb,
                                        padded_width,
                                        width,
                                        height,
                                        bx,
                                        by,
                                        raw,
                                        q,
                                        params,
                                        x_qm_mul,
                                        b_qm_mul,
                                        cfl_map,
                                        block_ctx_map,
                                        custom_orders.as_deref(),
                                        used_orders,
                                        ans_cost,
                                        &pass1_out.nzeros,
                                        &sref,
                                        &lin_w,
                                        lambda_rd,
                                        trellis_lam,
                                        init_dz_y,
                                        nominal_metadata_bits(raw, meta_bits, large_meta_extra),
                                        use_s4,
                                        s3_scale,
                                        use_local_epf,
                                        exact_s2_floor,
                                        strict_dct,
                                        adj_ctx_opt.as_ref(),
                                        dc_ctx_opt.as_ref(),
                                        f64::INFINITY,
                                        None,
                                        None,
                                        sc,
                                    );
                                    if j < bj {
                                        bj = j;
                                        bq = q;
                                    }
                                }
                                (bj, bq)
                            };
                            let base_cost = c00 + c10 + c01 + c11;
                            let (jt, qt) = eval128(bx0, by0, RAW_STRATEGY_DCT64X128);
                            let (jb, qb) = eval128(bx0, by0 + 8, RAW_STRATEGY_DCT64X128);
                            let (jl, ql) = eval128(bx0, by0, RAW_STRATEGY_DCT128X64);
                            let (jr, qr) = eval128(bx0 + 8, by0, RAW_STRATEGY_DCT128X64);
                            let (jf, qf128) = eval128(bx0, by0, RAW_STRATEGY_DCT128X128);

                            let top_use = jt < c00 + c10;
                            let bot_use = jb < c01 + c11;
                            let cost_h = (if top_use { jt } else { c00 + c10 })
                                + (if bot_use { jb } else { c01 + c11 });
                            let left_use = jl < c00 + c01;
                            let right_use = jr < c10 + c11;
                            let cost_v = (if left_use { jl } else { c00 + c01 })
                                + (if right_use { jr } else { c10 + c11 });

                            let best_cost = base_cost.min(cost_h).min(cost_v).min(jf);
                            if best_cost >= base_cost - 1e-12 {
                                return None;
                            }
                            if jf <= cost_h && jf <= cost_v {
                                return Some(vec![(bx0, by0, RAW_STRATEGY_DCT128X128, qf128)]);
                            }
                            if cost_h <= cost_v {
                                let mut out = Vec::new();
                                if top_use {
                                    out.push((bx0, by0, RAW_STRATEGY_DCT64X128, qt));
                                }
                                if bot_use {
                                    out.push((bx0, by0 + 8, RAW_STRATEGY_DCT64X128, qb));
                                }
                                return Some(out);
                            }
                            let mut out = Vec::new();
                            if left_use {
                                out.push((bx0, by0, RAW_STRATEGY_DCT128X64, ql));
                            }
                            if right_use {
                                out.push((bx0 + 8, by0, RAW_STRATEGY_DCT128X64, qr));
                            }
                            Some(out)
                        },
                    );
                for (bx, by, raw, q) in upgrades128.into_iter().flatten().flatten() {
                    let tile_x = bx / plan_side;
                    let tile_y = by / plan_side;
                    let tiles_w = COVERED_X[raw as usize] / plan_side;
                    let tiles_h = COVERED_Y[raw as usize] / plan_side;
                    for y in tile_y..tile_y + tiles_h {
                        for x in tile_x..tile_x + tiles_w {
                            sb_plans[y * sb_cols + x].3.clear();
                        }
                    }
                    sb_plans[tile_y * sb_cols + tile_x].3.push(PlacedStrat {
                        ox: 0,
                        oy: 0,
                        raw_strategy: raw,
                        qf: q,
                    });
                }
            }
        }

        if use_frontier {
            crate::error::check_stop(stop)?;
        }
        // 4) Scatter winning exact-RD strategies and aligned quant_field values!
        *ac_strategy = AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks);
        for (bx0, by0, _cost, items) in sb_plans {
            for item in items {
                let bx = bx0 + item.ox as usize;
                let by = by0 + item.oy as usize;
                let cx = COVERED_X[item.raw_strategy as usize];
                let cy = COVERED_Y[item.raw_strategy as usize];
                ac_strategy.set(bx, by, item.raw_strategy);
                let q_f = item.qf as f32 * params.scale;
                for dy in 0..cy {
                    let row = (by + dy) * xsize_blocks + bx;
                    for dx in 0..cx {
                        quant_field[row + dx] = item.qf;
                        quant_field_float[row + dx] = q_f;
                    }
                }
            }
        }

        luma_bands.sort();
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        if _allow_banded_merges
            && let Some(prices) = metadata_prices.as_ref()
            && let Some(policy) = causal_qf::Policy::from_env()
        {
            let result = causal_qf::refine(
                ac_strategy,
                quant_field,
                quant_field_float,
                (xsize_blocks, ysize_blocks),
                params.scale,
                policy,
                lambda_rd,
                self.budget.as_ref(),
                stop,
                |previous, qf| prices.quantizer_bits(previous, qf),
                |sc, bx, by, raw, qf| {
                    let raw_index = usize::from(raw);
                    let limit = if sparse_merges {
                        hierarchy::hf_nonzero_limit(COVERED_X[raw_index], COVERED_Y[raw_index])
                    } else {
                        None
                    };
                    quote(
                        sc,
                        bx,
                        by,
                        raw,
                        qf,
                        (0.0, 0.0),
                        f64::INFINITY,
                        limit,
                        luma_bands.harmonics_at(bx, by, raw),
                    )
                },
            );
            match result {
                Ok(stats) => {
                    if std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref()
                        == Some("1".as_ref())
                    {
                        eprintln!(
                            "layout_qf_chain policy={} owners={} eligible={} changed={} bits={:.3}->{:.3} cost_delta={:.9}",
                            policy.name(),
                            stats.owners,
                            stats.eligible,
                            stats.changed,
                            stats.before_bits,
                            stats.after_bits,
                            stats.cost_delta
                        );
                    }
                }
                Err(crate::error::Error::AllocationLimit { .. }) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(luma_bands)
    }

    /// Clean bottom-up exact-RD upgrade pass for `DCT64` (`64×64`, `64×32`, `32×64`)
    /// and pass-group-aligned `DCT128` (`128×128`, `128×64`, `64×128`).
    ///
    /// Preserves all existing `<= DCT32` transform decisions verbatim and only merges
    /// an `8×8`-block (`64×64` px) or `16×16`-block (`128×128` px) tile when the merged
    /// candidate strictly improves `ΔD_adjoint(6-scale + EPF^T + LLF) + λ * (ΔR_ac + ΔR_dc + ΔR_meta)`
    /// over the exact sum of the existing sub-transforms in that tile.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upgrade_ac_strategy_64_128_rd(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        quant_field_float: &mut [f32],
        cfl_map: &CflMap,
        ac_strategy: &mut AcStrategyMap,
        pass1_out: &TransformOutput,
        global_lambda: f64,
        knobs: &Ssim2TuneKnobs,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<usize> {
        if xsize_blocks < 8 || ysize_blocks < 8 {
            return Ok(0);
        }
        crate::error::check_stop(stop)?;

        let Some(sref) =
            Ssim2Ref::new_interleaved(linear_rgb, width, height, self.intensity_target)
        else {
            return Ok(0);
        };

        let padded_height = ysize_blocks * BLOCK_DIM;
        let padded_pixels = padded_width * padded_height;
        let num_blocks = xsize_blocks * ysize_blocks;

        // 1) Exact 6-scale + EPF^T + Gaborish^T adjoint context at the current `pass1_out` operating point.
        let recon_xyb = reconstruct_xyb(
            &pass1_out.quant_dc,
            &pass1_out.quant_ac,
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
        let mut filt = recon_xyb.clone();
        if self.enable_gaborish {
            gab_smooth_visible(&mut filt, padded_width, padded_height, width, height);
        }
        let sharp_uni = vec![7u8; num_blocks];
        let record_epf = params.epf_iters > 0;
        let (filt_epf, snaps) = apply_epf_recording(
            &filt,
            params,
            quant_field,
            &sharp_uni,
            ac_strategy,
            xsize_blocks,
            ysize_blocks,
            padded_width,
            padded_height,
            width,
            height,
            record_epf,
            self.budget.as_ref(),
        )?;
        let mut g_xyb: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; padded_pixels]);
        let mut g_tmp: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; padded_pixels]);
        let mut curv = MultiScaleCurv::new(width, height, sref.scales.len());
        let mut adj_sc = Ssim2AdjointScratch::for_reference(&sref);
        {
            let [ref mut gx, ref mut gy, ref mut gb] = g_xyb;
            let _ = sref.eval_and_xyb_grad(
                [&filt_epf[0], &filt_epf[1], &filt_epf[2]],
                padded_width,
                padded_height,
                self.intensity_target,
                true,
                [gx, gy, gb],
                &mut curv,
                &mut adj_sc,
            );
        }
        if record_epf {
            let inv_sigma = super::epf::compute_inv_sigma_map_with_sigma(
                quant_field,
                &sharp_uni,
                params.scale,
                xsize_blocks,
                ysize_blocks,
                ac_strategy,
                params.epf_sigma,
            );
            let epf_sp = params.epf_sigma.unwrap_or_default();
            for (step_id, snap) in snaps.iter().rev() {
                epf_step_adjoint(
                    *step_id,
                    snap,
                    &inv_sigma,
                    xsize_blocks,
                    padded_width,
                    width,
                    height,
                    epf_sp,
                    &g_xyb,
                    &mut g_tmp,
                );
                core::mem::swap(&mut g_xyb, &mut g_tmp);
            }
        }
        if self.enable_gaborish {
            gab_smooth_visible(&mut g_xyb, padded_width, padded_height, width, height);
        }
        drop(filt);
        drop(filt_epf);
        drop(snaps);
        drop(g_tmp);
        drop(adj_sc);

        let adj_ctx = AdjointRdCtx {
            recon_xyb,
            dc_bias: [Vec::new(), Vec::new(), Vec::new()],
            g_xyb,
            curv,
            xsize_blocks,
            kappa: knobs.rd_acs_adj_kappa.max(0.1) as f64,
        };
        let dummy_lin = LinearizedSsim2Weights {
            u1_s: [[0.0; 3]; 5],
            u4_s: [[0.0; 3]; 5],
            u4_a: [[0.0; 3]; 5],
            u4_d: [[0.0; 3]; 5],
        };

        // 2) Train real JXL ANS bit-cost table + empirical DC bit-cost LUT on `pass1_out`.
        let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
        let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
        let num_groups = xsize_groups * ysize_groups;

        let block_ctx_map = if knobs.bcm_15_ctx {
            BlockCtxMap::libjxl_default()
        } else {
            let bcm_dist = if knobs.bcm_no_dist_scale {
                1.0
            } else {
                params.distance
            };
            compute_block_ctx_map(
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
            let zc = count_zero_coefficients(
                &pass1_out.quant_ac,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                false,
            )?;
            let (orders, used) =
                compute_custom_orders_with_tuning(&zc, false, false, false, true, Some(0.40));
            if used != 0 {
                (Some(orders), used)
            } else {
                (None, 0u32)
            }
        } else {
            (None, 0u32)
        };

        let group_tokens: Vec<Vec<Token>> = crate::parallel::parallel_map(num_groups, |g| {
            let gx = g % xsize_groups;
            let gy = g / xsize_groups;
            let start_bx = gx * GROUP_DIM_IN_BLOCKS;
            let start_by = gy * GROUP_DIM_IN_BLOCKS;
            let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
            let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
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
                    let size = covered_blocks * DCT_BLOCK_SIZE;
                    let raw_strategy = ac_strategy.raw_strategy(bx, by);
                    let strategy_code = ac_strategy.strategy_code(bx, by);
                    let qf_val = quant_field[by * xsize_blocks + bx] as u32;
                    for &c in &[1usize, 0, 2] {
                        let custom_ord = custom_orders
                            .as_deref()
                            .and_then(|o| get_custom_order(o, used_orders, strategy_code, c));
                        let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);
                        let fb: &[i32] = if covered_blocks == 1 {
                            &pass1_out.quant_ac[c][by][bx]
                        } else {
                            let (cx, cy) = if covered_y > covered_x {
                                (covered_y, covered_x)
                            } else {
                                (covered_x, covered_y)
                            };
                            let transpose = covered_y > covered_x;
                            let stride = cx * BLOCK_DIM;
                            for coef_slot_y in 0..cy {
                                for pos_y in 0..BLOCK_DIM {
                                    let y = coef_slot_y * BLOCK_DIM + pos_y;
                                    for coef_slot_x in 0..cx {
                                        let (pr, pc) = if transpose {
                                            (coef_slot_x, coef_slot_y)
                                        } else {
                                            (coef_slot_y, coef_slot_x)
                                        };
                                        let cell = &pass1_out.quant_ac[c][by + pr][bx + pc];
                                        for pos_x in 0..BLOCK_DIM {
                                            let x = coef_slot_x * BLOCK_DIM + pos_x;
                                            full_block[y * stride + x] =
                                                cell[pos_y * BLOCK_DIM + pos_x];
                                        }
                                    }
                                }
                            }
                            &full_block[..size]
                        };
                        let nz = pass1_out.raw_nzeros[c][by][bx];
                        let local_bx = bx - start_bx;
                        let row_top = if by > start_by {
                            Some(&pass1_out.nzeros[c][by - 1][start_bx..end_bx])
                        } else {
                            None
                        };
                        let row_cur = &pass1_out.nzeros[c][by][start_bx..end_bx];
                        let predicted_nz = predict_from_top_and_left(row_top, row_cur, local_bx, 0);
                        collect_ac_coefficients_into(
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
        });
        let group_slices: Vec<&[Token]> = group_tokens.iter().map(|v| v.as_slice()).collect();
        let ans_code = build_entropy_code_ans_from_token_groups_with_strategy(
            &group_slices,
            block_ctx_map.num_ac_contexts(),
            None,
            AnsBuildOptions {
                enhanced_clustering: self.profile.enhanced_clustering_vardct,
                optimize_uint_configs: self.profile.optimize_uint_configs_vardct,
                total_pixel_hint: None,
                ans_strategy: self.profile.ans_histogram_strategy_vardct,
                libjxl_params: false,
            },
        );
        let ans_cost = AnsCostTable::from_ans(&ans_code);
        drop(group_tokens);
        drop(ans_code);

        let mut bctx_counts = vec![0usize; block_ctx_map.num_ctxs];
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                if !ac_strategy.is_first(bx, by) {
                    continue;
                }
                let scode = ac_strategy.strategy_code(bx, by);
                let qf_val = quant_field[by * xsize_blocks + bx] as u32;
                for c in 0..3 {
                    let b = block_ctx_map.block_context(c, scode, qf_val);
                    if b < bctx_counts.len() {
                        bctx_counts[b] += 1;
                    }
                }
            }
        }
        let dc_ctx = DcRdCtx::from_pass1(
            &pass1_out.quant_dc,
            xsize_blocks,
            ysize_blocks,
            knobs.rd_acs_dc_rate_mul.max(0.0) as f64,
            bctx_counts,
        );

        let x_qm_mul = super::tuning_policy::qm_scale_mul(params.x_qm_scale);
        let b_qm_mul = super::tuning_policy::qm_scale_mul(params.b_qm_scale);
        let strict_dct = self.profile.dct_pass_order_libjxl;
        let lambda_rd = (if global_lambda > 0.0 {
            global_lambda
        } else {
            2e-4
        }) * knobs.rd_acs_lambda_mul.max(0.25) as f64;
        let meta_bits = knobs.rd_acs_large_meta_bits as f64;
        let large_meta_extra = knobs.rd_acs_large_meta_extra as f64;
        let trellis_lam = knobs.trellis_lambda.max(0.0);
        let init_dz_y = if trellis_lam > 0.0 {
            knobs.trellis_init_dz_y
        } else {
            0.56
        };
        let xyb = [xyb_x, xyb_y, xyb_b];
        let qf_ro: &[u8] = quant_field;
        let acs_ro: &AcStrategyMap = ac_strategy;

        // 3) Stage 1: Parallel 8x8-block (`64x64` px) upgrade evaluation (`DCT64X64`, `DCT64X32`, `DCT32X64`).
        let t8_cols = xsize_blocks / 8;
        let t8_rows = ysize_blocks / 8;
        struct Tile8Res {
            valid: bool,
            best_cost: f64,
            upgrades: Vec<(usize, usize, u8, u8)>,
        }
        let tile8_res: Vec<Tile8Res> = crate::parallel::parallel_map_with_scratch(
            t8_cols * t8_rows,
            RdEvalScratch::new,
            |sc, idx| {
                let tx = idx % t8_cols;
                let ty = idx / t8_cols;
                let bx0 = tx * 8;
                let by0 = ty * 8;

                // Collect existing placed transforms inside each 4x4 quadrant, ensuring no boundary crosses.
                let mut q_items: [Vec<(usize, usize, u8, u8)>; 4] = Default::default();
                let mut covered_area = 0usize;
                for by in by0..by0 + 8 {
                    for bx in bx0..bx0 + 8 {
                        if !acs_ro.is_first(bx, by) {
                            continue;
                        }
                        let raw = acs_ro.raw_strategy(bx, by);
                        let cx = COVERED_X[raw as usize];
                        let cy = COVERED_Y[raw as usize];
                        let qx = (bx - bx0) / 4;
                        let qy = (by - by0) / 4;
                        if bx + cx > bx0 + (qx + 1) * 4 || by + cy > by0 + (qy + 1) * 4 {
                            return Tile8Res {
                                valid: false,
                                best_cost: f64::INFINITY,
                                upgrades: Vec::new(),
                            };
                        }
                        let q = qf_ro[by * xsize_blocks + bx].max(1);
                        q_items[qy * 2 + qx].push((bx, by, raw, q));
                        covered_area += cx * cy;
                    }
                }
                if covered_area != 64 {
                    return Tile8Res {
                        valid: false,
                        best_cost: f64::INFINITY,
                        upgrades: Vec::new(),
                    };
                }

                let eval_one =
                    |bx: usize, by: usize, raw: u8, q: u8, sc: &mut RdEvalScratch| -> f64 {
                        eval_candidate_rd(
                            xyb,
                            padded_width,
                            width,
                            height,
                            bx,
                            by,
                            raw,
                            q,
                            params,
                            x_qm_mul,
                            b_qm_mul,
                            cfl_map,
                            &block_ctx_map,
                            custom_orders.as_deref(),
                            used_orders,
                            &ans_cost,
                            &pass1_out.nzeros,
                            &sref,
                            &dummy_lin,
                            lambda_rd,
                            trellis_lam,
                            init_dz_y,
                            nominal_metadata_bits(raw, meta_bits, large_meta_extra),
                            false,
                            0.0,
                            false,
                            false,
                            strict_dct,
                            Some(&adj_ctx),
                            Some(&dc_ctx),
                            f64::INFINITY,
                            None,
                            None,
                            sc,
                        )
                    };

                let mut q_cost = [0.0f64; 4];
                for qi in 0..4 {
                    let mut sum = 0.0f64;
                    for &(bx, by, raw, q) in &q_items[qi] {
                        sum += eval_one(bx, by, raw, q, sc);
                    }
                    q_cost[qi] = sum;
                }
                let [c00, c10, c01, c11] = q_cost;
                let base_cost = c00 + c10 + c01 + c11;

                let qf_ratio_cap = knobs.rd_acs_large_qf_ratio;
                let eval_large =
                    |bx: usize, by: usize, raw: u8, sc: &mut RdEvalScratch| -> (f64, u8) {
                        let cx = COVERED_X[raw as usize];
                        let cy = COVERED_Y[raw as usize];
                        if qf_ratio_cap > 0.0 {
                            let mut qmin = u8::MAX;
                            let mut qmax = 0u8;
                            for dy in 0..cy {
                                let row = (by + dy) * xsize_blocks + bx;
                                for dx in 0..cx {
                                    let q = qf_ro[row + dx].max(1);
                                    qmin = qmin.min(q);
                                    qmax = qmax.max(q);
                                }
                            }
                            if (qmax as f32) > qf_ratio_cap * (qmin.max(1) as f32) {
                                return (f64::INFINITY, qmin.max(1));
                            }
                        }
                        let (cands, nc) = region_qf_candidates(qf_ro, xsize_blocks, bx, by, cx, cy);
                        let mut bj = f64::INFINITY;
                        let mut bq = cands[0];
                        for &q in &cands[..nc] {
                            let j = eval_one(bx, by, raw, q, sc);
                            if j < bj {
                                bj = j;
                                bq = q;
                            }
                        }
                        (bj, bq)
                    };

                // DCT32X64 = 8x4 wide (top/bottom halves); DCT64X32 = 4x8 tall (left/right halves).
                let (jt, qt) = eval_large(bx0, by0, RAW_STRATEGY_DCT32X64, sc);
                let (jb, qb) = eval_large(bx0, by0 + 4, RAW_STRATEGY_DCT32X64, sc);
                let (jl, ql) = eval_large(bx0, by0, RAW_STRATEGY_DCT64X32, sc);
                let (jr, qr) = eval_large(bx0 + 4, by0, RAW_STRATEGY_DCT64X32, sc);
                let (jf, qf64) = eval_large(bx0, by0, RAW_STRATEGY_DCT64X64, sc);

                let top_use = jt < c00 + c10;
                let bot_use = jb < c01 + c11;
                let cost_h =
                    (if top_use { jt } else { c00 + c10 }) + (if bot_use { jb } else { c01 + c11 });
                let left_use = jl < c00 + c01;
                let right_use = jr < c10 + c11;
                let cost_v = (if left_use { jl } else { c00 + c01 })
                    + (if right_use { jr } else { c10 + c11 });

                let best_cost = base_cost.min(cost_h).min(cost_v).min(jf);
                if best_cost >= base_cost - 1e-12 {
                    return Tile8Res {
                        valid: true,
                        best_cost: base_cost,
                        upgrades: Vec::new(),
                    };
                }
                if jf <= cost_h && jf <= cost_v {
                    return Tile8Res {
                        valid: true,
                        best_cost: jf,
                        upgrades: vec![(bx0, by0, RAW_STRATEGY_DCT64X64, qf64)],
                    };
                }
                if cost_h <= cost_v {
                    let mut out = Vec::new();
                    if top_use {
                        out.push((bx0, by0, RAW_STRATEGY_DCT32X64, qt));
                    }
                    if bot_use {
                        out.push((bx0, by0 + 4, RAW_STRATEGY_DCT32X64, qb));
                    }
                    return Tile8Res {
                        valid: true,
                        best_cost: cost_h,
                        upgrades: out,
                    };
                }
                let mut out = Vec::new();
                if left_use {
                    out.push((bx0, by0, RAW_STRATEGY_DCT64X32, ql));
                }
                if right_use {
                    out.push((bx0 + 4, by0, RAW_STRATEGY_DCT64X32, qr));
                }
                Tile8Res {
                    valid: true,
                    best_cost: cost_v,
                    upgrades: out,
                }
            },
        );

        let mut final_upgrades: Vec<Vec<(usize, usize, u8, u8)>> =
            tile8_res.iter().map(|r| r.upgrades.clone()).collect();

        // 4) Stage 2: Pass-group-aligned 16x16-block (`128x128` px) upgrade evaluation!
        if knobs.rd_acs_allow_128 && t8_cols >= 2 && t8_rows >= 2 {
            let t16_cols = t8_cols / 2;
            let t16_rows = t8_rows / 2;
            let tile8_ref = &tile8_res;
            let up128: Vec<(usize, usize, Option<Vec<(usize, usize, u8, u8)>>)> =
                crate::parallel::parallel_map_with_scratch(
                    t16_cols * t16_rows,
                    RdEvalScratch::new,
                    |sc, idx| {
                        let gx = idx % t16_cols;
                        let gy = idx / t16_cols;
                        let tx0 = gx * 2;
                        let ty0 = gy * 2;
                        let r00 = &tile8_ref[ty0 * t8_cols + tx0];
                        let r10 = &tile8_ref[ty0 * t8_cols + tx0 + 1];
                        let r01 = &tile8_ref[(ty0 + 1) * t8_cols + tx0];
                        let r11 = &tile8_ref[(ty0 + 1) * t8_cols + tx0 + 1];
                        if !(r00.valid && r10.valid && r01.valid && r11.valid) {
                            return (tx0, ty0, None);
                        }
                        let (c00, c10, c01, c11) =
                            (r00.best_cost, r10.best_cost, r01.best_cost, r11.best_cost);
                        let base_cost = c00 + c10 + c01 + c11;
                        let bx0 = tx0 * 8;
                        let by0 = ty0 * 8;

                        let qf_ratio_cap = knobs.rd_acs_large_qf_ratio;
                        let eval128 =
                            |bx: usize, by: usize, raw: u8, sc: &mut RdEvalScratch| -> (f64, u8) {
                                let cx = COVERED_X[raw as usize];
                                let cy = COVERED_Y[raw as usize];
                                if qf_ratio_cap > 0.0 {
                                    let mut qmin = u8::MAX;
                                    let mut qmax = 0u8;
                                    for dy in 0..cy {
                                        let row = (by + dy) * xsize_blocks + bx;
                                        for dx in 0..cx {
                                            let q = qf_ro[row + dx].max(1);
                                            qmin = qmin.min(q);
                                            qmax = qmax.max(q);
                                        }
                                    }
                                    if (qmax as f32) > qf_ratio_cap * (qmin.max(1) as f32) {
                                        return (f64::INFINITY, qmin.max(1));
                                    }
                                }
                                let (cands, nc) =
                                    region_qf_candidates(qf_ro, xsize_blocks, bx, by, cx, cy);
                                let mut bj = f64::INFINITY;
                                let mut bq = cands[0];
                                for &q in &cands[..nc] {
                                    let j = eval_candidate_rd(
                                        xyb,
                                        padded_width,
                                        width,
                                        height,
                                        bx,
                                        by,
                                        raw,
                                        q,
                                        params,
                                        x_qm_mul,
                                        b_qm_mul,
                                        cfl_map,
                                        &block_ctx_map,
                                        custom_orders.as_deref(),
                                        used_orders,
                                        &ans_cost,
                                        &pass1_out.nzeros,
                                        &sref,
                                        &dummy_lin,
                                        lambda_rd,
                                        trellis_lam,
                                        init_dz_y,
                                        nominal_metadata_bits(raw, meta_bits, large_meta_extra),
                                        false,
                                        0.0,
                                        false,
                                        false,
                                        strict_dct,
                                        Some(&adj_ctx),
                                        Some(&dc_ctx),
                                        f64::INFINITY,
                                        None,
                                        None,
                                        sc,
                                    );
                                    if j < bj {
                                        bj = j;
                                        bq = q;
                                    }
                                }
                                (bj, bq)
                            };

                        // DCT64X128 = 16x8 wide (top/bottom halves); DCT128X64 = 8x16 tall (left/right halves).
                        let (jt, qt) = eval128(bx0, by0, RAW_STRATEGY_DCT64X128, sc);
                        let (jb, qb) = eval128(bx0, by0 + 8, RAW_STRATEGY_DCT64X128, sc);
                        let (jl, ql) = eval128(bx0, by0, RAW_STRATEGY_DCT128X64, sc);
                        let (jr, qr) = eval128(bx0 + 8, by0, RAW_STRATEGY_DCT128X64, sc);
                        let (jf, qf128) = eval128(bx0, by0, RAW_STRATEGY_DCT128X128, sc);

                        let top_use = jt < c00 + c10;
                        let bot_use = jb < c01 + c11;
                        let cost_h = (if top_use { jt } else { c00 + c10 })
                            + (if bot_use { jb } else { c01 + c11 });
                        let left_use = jl < c00 + c01;
                        let right_use = jr < c10 + c11;
                        let cost_v = (if left_use { jl } else { c00 + c01 })
                            + (if right_use { jr } else { c10 + c11 });

                        let best_cost = base_cost.min(cost_h).min(cost_v).min(jf);
                        if best_cost >= base_cost - 1e-12 {
                            return (tx0, ty0, None);
                        }
                        if jf <= cost_h && jf <= cost_v {
                            return (
                                tx0,
                                ty0,
                                Some(vec![(bx0, by0, RAW_STRATEGY_DCT128X128, qf128)]),
                            );
                        }
                        if cost_h <= cost_v {
                            let mut out = Vec::new();
                            if top_use {
                                out.push((bx0, by0, RAW_STRATEGY_DCT64X128, qt));
                            }
                            if bot_use {
                                out.push((bx0, by0 + 8, RAW_STRATEGY_DCT64X128, qb));
                            }
                            return (tx0, ty0, Some(out));
                        }
                        let mut out = Vec::new();
                        if left_use {
                            out.push((bx0, by0, RAW_STRATEGY_DCT128X64, ql));
                        }
                        if right_use {
                            out.push((bx0 + 8, by0, RAW_STRATEGY_DCT128X64, qr));
                        }
                        (tx0, ty0, Some(out))
                    },
                );

            for (tx0, ty0, opt) in up128 {
                if let Some(items) = opt {
                    for &(bx, by, raw, q) in &items {
                        match raw {
                            RAW_STRATEGY_DCT128X128 => {
                                final_upgrades[ty0 * t8_cols + tx0].clear();
                                final_upgrades[ty0 * t8_cols + tx0 + 1].clear();
                                final_upgrades[(ty0 + 1) * t8_cols + tx0].clear();
                                final_upgrades[(ty0 + 1) * t8_cols + tx0 + 1].clear();
                                final_upgrades[ty0 * t8_cols + tx0].push((bx, by, raw, q));
                            }
                            RAW_STRATEGY_DCT64X128 => {
                                let row = if by == ty0 * 8 { ty0 } else { ty0 + 1 };
                                final_upgrades[row * t8_cols + tx0].clear();
                                final_upgrades[row * t8_cols + tx0 + 1].clear();
                                final_upgrades[row * t8_cols + tx0].push((bx, by, raw, q));
                            }
                            RAW_STRATEGY_DCT128X64 => {
                                let col = if bx == tx0 * 8 { tx0 } else { tx0 + 1 };
                                final_upgrades[ty0 * t8_cols + col].clear();
                                final_upgrades[(ty0 + 1) * t8_cols + col].clear();
                                final_upgrades[ty0 * t8_cols + col].push((bx, by, raw, q));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        // 5) Scatter ONLY upgraded large transforms into `ac_strategy` & `quant_field`.
        let mut upgraded = 0usize;
        for items in final_upgrades {
            for (bx, by, raw, q) in items {
                let cx = COVERED_X[raw as usize];
                let cy = COVERED_Y[raw as usize];
                ac_strategy.set(bx, by, raw);
                let q_f = q as f32 * params.scale;
                for dy in 0..cy {
                    let row = (by + dy) * xsize_blocks + bx;
                    for dx in 0..cx {
                        quant_field[row + dx] = q;
                        quant_field_float[row + dx] = q_f;
                    }
                }
                upgraded += 1;
            }
        }

        Ok(upgraded)
    }
}
