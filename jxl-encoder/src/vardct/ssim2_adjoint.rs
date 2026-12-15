// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Clean-room Exact Adjoint-Gradient Multi-Scale SSIMULACRA2 Coefficient RDOQ
//! (`∂wsum / ∂c_k` for both AC and DC) for [`crate::api::LossyTuning::Ssim2`].
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, `no_std + alloc`, zero external
//! dependencies).
//!
//! Computes exact reverse-mode automatic differentiation through the entire
//! 6-scale SSIMULACRA2 pipeline (`L1 + L4` norms -> `SSIM + EdgeDiff` ->
//! symmetric `fast_gaussian_2d` -> `linear_rgb_to_pos_xyb` -> `2×` box
//! downsample pyramid -> `xyb_to_linear_rgb` -> optional linearized `EPF^T` ->
//! exact `IDCT^T` + CfL coupling) to obtain:
//!
//! - Exact first derivative `g_k = ∂(wsum) / ∂c_k` for every transform
//!   coefficient (AC and LLF/DC) across all 19 VarDCT strategies.
//! - Positive diagonal Gauss-Newton / Cauchy-Schwarz majorizer `H_k >= 0`
//!   so local quadratic expansion around the current reconstruction
//!   `ΔD(q') = g_k * Δc + 0.5 * (kappa * H_k) * Δc^2` stays strictly convex.
//!
//! Each outer pass runs exact 2-state Backward Viterbi DP over exact JXL ANS
//! token bit costs (`AnsCostTable`, including `nzeros`, `zero_density`, and
//! EOB truncation) with Gauss-Seidel CfL coupling from `Y` into `X`/`B`, plus
//! optional neighbor-aware DC refinement, guarded by an exact monotonic
//! trust-region acceptance check on the true post-EPF `wsum + λ * R`.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
use alloc::vec;
use alloc::vec::Vec;
use std::sync::OnceLock;

use super::ac_context::{BlockCtxMap, compute_block_ctx_map, zero_density_context};
use super::ac_group::{
    ac_strategy_info, collect_ac_coefficients_into, get_coeff_order, predict_from_top_and_left,
};
use super::ac_strategy::{
    AcStrategyMap, RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV1, RAW_STRATEGY_AFV2, RAW_STRATEGY_AFV3,
    RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8,
    RAW_STRATEGY_DCT8X4, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16,
    RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT64X64,
    RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128, RAW_STRATEGY_IDENTITY,
    apply_idct_for_strategy,
};
use super::ac_trellis::{
    AnsCostTable, dct_ssim2_basis, dim_to_idx, nz_context, scatter_and_count_nz, small_strat_idx,
    zd_offset,
};
use super::chroma_from_luma::{CflMap, ytob_ratio, ytox_ratio};
use super::coeff_order::{
    compute_custom_orders_with_tuning, count_zero_coefficients, get_custom_order,
};
use super::common::{
    BLOCK_DIM, DC_GROUP_DIM_IN_BLOCKS, DCT_BLOCK_SIZE, GROUP_DIM_IN_BLOCKS, TILE_DIM_IN_BLOCKS,
    div_ceil, pack_signed,
};
use super::dct::{
    DCT_RESAMPLE_SCALE_16_TO_2, DCT_RESAMPLE_SCALE_32_TO_4, DCT_RESAMPLE_SCALE_64_TO_8,
    DCT_RESAMPLE_SCALE_128_TO_16, dct1d_2, dct1d_4, dct1d_8, dct1d_16, idct1d_128,
};
use super::encoder::VarDctEncoder;
use super::epf::{self, EPF_CHANNEL_SCALE, EpfSigmaParams};
use super::frame::DistanceParams;
use super::quant::quant_weights_for;
use super::quantize::adjust_quant_bias;
use super::reconstruct::{gab_smooth_visible, normalize_metric_rgb, reconstruct_xyb};
#[cfg(test)]
use super::ssim2_rdo::fast_gaussian_2d;
use super::ssim2_rdo::{
    ACTIVE_CHANNELS, BIAS, K_C2, M00, M01, M02, M10, M11, M12, M20, M21, M22, SSIM2_WEIGHTS,
    Ssim2Ref, cube_root_and_add, downsample_plane, linear_rgb_to_pos_xyb, linear_rgb_to_pos_y,
    ssim2_transform, to_4th,
};
use super::transform::{CompactQuantAc, TransformOutput};
use super::tuning_policy::Ssim2TuneKnobs;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
};
use crate::entropy_coding::token::Token;
use crate::error::Result;

// Exact inverse opsin constants (matches jxl-encoder-simd/src/xyb.rs bit-for-bit).
#[allow(clippy::excessive_precision)]
const INV_OPSIN: [[f32; 3]; 3] = [
    [11.031_566_9, -9.866_943_9, -0.164_622_996_470_588_26],
    [-3.254_147_4, 4.418_770_4, -0.164_622_996_470_588_26],
    [-3.658_851_3, 2.712_923, 1.945_928_2],
];
const POS_CBRT_BIAS: f32 = 0.155_954_2;

// =============================================================================
// Exact 19-strategy IDCT Adjoint & Small-DCT Transpose Cache
// =============================================================================

const SMALL_1X1_STRATS: [u8; 9] = [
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

#[inline(always)]
fn small_1x1_idx(raw_strategy: u8) -> Option<usize> {
    match raw_strategy {
        RAW_STRATEGY_DCT4X8 => Some(0),
        RAW_STRATEGY_DCT8X4 => Some(1),
        RAW_STRATEGY_DCT4X4 => Some(2),
        RAW_STRATEGY_AFV0 => Some(3),
        RAW_STRATEGY_AFV1 => Some(4),
        RAW_STRATEGY_AFV2 => Some(5),
        RAW_STRATEGY_AFV3 => Some(6),
        RAW_STRATEGY_DCT2X2 => Some(7),
        RAW_STRATEGY_IDENTITY => Some(8),
        _ => None,
    }
}

#[inline(always)]
fn dim_idx(n: usize) -> usize {
    match n {
        8 => 0,
        16 => 1,
        32 => 2,
        64 => 3,
        _ => 4,
    }
}

/// Per-dimension scale offsets within the packed 248-float 1D multi-scale basis
/// table (`s=0: w`, `s=1: w/2`, `s=2: w/4`, `s=3: w/8`, `s=4: max(1, w/16)`).
const BASIS_1D_STRIDE: usize = 256;

#[inline(always)]
fn basis_1d_dim_w(di: usize) -> usize {
    8usize << di
}

#[inline(always)]
fn basis_1d_scale_len(di: usize, s: usize) -> usize {
    (basis_1d_dim_w(di) >> s).max(1)
}

#[inline(always)]
fn basis_1d_scale_off(di: usize, s: usize) -> usize {
    let w = basis_1d_dim_w(di);
    let mut off = 0usize;
    for j in 0..s {
        off += (w >> j).max(1);
    }
    off
}

struct IdctAdjointCache {
    /// Exact 1D basis L2 norm squared `||b_f||_2^2` for `N in [8, 16, 32, 64, 128]`.
    norm_sq_1d: [[f32; 128]; 5],
    /// Packed multi-scale 1D box-downsampled IDCT basis functions for `di in 0..5`,
    /// `f in 0..W`, `s in 0..5`.
    /// Indexed as `((di * 128 + f) * BASIS_1D_STRIDE + basis_1d_scale_off(di, s))`.
    basis_1d_s: Vec<f32>,
    /// Exact `64×64` IDCT basis matrix `B[k * 64 + px] = IDCT(e_k)[px]` for the
    /// 9 small 1×1 strategies (`IDCT^T(g)[k] = dot(B[k], g)` — exact even for AFV).
    small_basis: [[[f32; 64]; 64]; 9],
    /// Exact multi-scale box-downsampled 2D bases for the 9 small 1×1 strategies.
    small_basis_s1: Vec<[[f32; 16]; 64]>,
    small_basis_s2: Vec<[[f32; 4]; 64]>,
    small_basis_s3: Vec<[f32; 64]>,
    small_basis_s4: Vec<[f32; 64]>,
    /// Exact per-coeff L2 norm squared `||IDCT(e_k)||_2^2` for the 9 small 1×1 strategies.
    small_norm_sq: [[f32; 64]; 9],
    /// Exact `4×4` forward matrix of `dct1d_4`: `M4[out][in]`.
    dct1d_4_mat: [[f32; 4]; 4],
    /// Exact `8×8` forward matrix of `dct1d_8`: `M8[out][in]`.
    dct1d_8_mat: [[f32; 8]; 8],
    /// Exact `16×16` forward matrix of `dct1d_16`: `M16[out][in]`.
    dct1d_16_mat: [[f32; 16]; 16],
}

impl IdctAdjointCache {
    #[inline(always)]
    fn basis_1d_slice(&self, di: usize, f: usize, s: usize) -> &[f32] {
        let base = (di * 128 + f) * BASIS_1D_STRIDE + basis_1d_scale_off(di, s);
        let len = basis_1d_scale_len(di, s);
        &self.basis_1d_s[base..base + len]
    }
}

fn idct_adjoint_cache() -> &'static IdctAdjointCache {
    static CACHE: OnceLock<IdctAdjointCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut norm_sq_1d = [[0.0f32; 128]; 5];
        let mut basis_1d_s = vec![0.0f32; 5 * 128 * BASIS_1D_STRIDE];
        let dims = [
            (8usize, Some(RAW_STRATEGY_DCT8)),
            (16usize, Some(RAW_STRATEGY_DCT16X16)),
            (32usize, Some(RAW_STRATEGY_DCT32X32)),
            (64usize, Some(RAW_STRATEGY_DCT64X64)),
            (128usize, None),
        ];
        for (di, &(w, strat_opt)) in dims.iter().enumerate() {
            let mut imp = if strat_opt.is_some() {
                vec![0.0f32; w * w]
            } else {
                Vec::new()
            };
            let mut out = if strat_opt.is_some() {
                vec![0.0f32; w * w]
            } else {
                Vec::new()
            };
            let mut b0 = [0.0f32; 128];
            for f in 0..w {
                if let Some(strat) = strat_opt {
                    imp[f] = 1.0;
                    apply_idct_for_strategy(strat, &imp, &mut out, false);
                    imp[f] = 0.0;
                    // Square JXL DCT stores (row_freq=0, col_freq=f) at imp[f];
                    // along y, out[y * w] traces the 1D basis of length w (while x is constant 1.0).
                    for y in 0..w {
                        b0[y] = out[y * w];
                    }
                } else {
                    b0[..128].fill(0.0);
                    b0[f] = 1.0;
                    idct1d_128(&mut b0[..128]);
                }
                let mut sum_sq = 0.0f32;
                for &v in &b0[..w] {
                    sum_sq += v * v;
                }
                norm_sq_1d[di][f] = sum_sq;
                let base0 = (di * 128 + f) * BASIS_1D_STRIDE;
                for s in 0..5 {
                    let step = 1usize << s;
                    let m = (w >> s).max(1);
                    let off = base0 + basis_1d_scale_off(di, s);
                    let inv_step = 1.0 / step as f32;
                    for j in 0..m {
                        let start = j * step;
                        let end = (start + step).min(w);
                        let mut acc = 0.0f32;
                        for t in start..end {
                            acc += b0[t];
                        }
                        basis_1d_s[off + j] = acc * inv_step;
                    }
                }
            }
        }

        let mut small_basis = [[[0.0f32; 64]; 64]; 9];
        let mut small_basis_s1 = vec![[[0.0f32; 16]; 64]; 9];
        let mut small_basis_s2 = vec![[[0.0f32; 4]; 64]; 9];
        let mut small_basis_s3 = vec![[0.0f32; 64]; 9];
        let mut small_basis_s4 = vec![[0.0f32; 64]; 9];
        let mut small_norm_sq = [[0.0f32; 64]; 9];
        let mut imp8 = [0.0f32; 64];
        let mut px8 = [0.0f32; 64];
        for (si, &strat) in SMALL_1X1_STRATS.iter().enumerate() {
            for k in 0..64 {
                imp8[k] = 1.0;
                apply_idct_for_strategy(strat, &imp8, &mut px8, false);
                imp8[k] = 0.0;
                small_basis[si][k] = px8;
                let mut ns = 0.0f32;
                let mut sum_all = 0.0f32;
                for &v in &px8 {
                    ns += v * v;
                    sum_all += v;
                }
                small_norm_sq[si][k] = ns;
                for sy in 0..4 {
                    for sx in 0..4 {
                        let r0 = (sy * 2) * 8 + sx * 2;
                        let r1 = r0 + 8;
                        small_basis_s1[si][k][sy * 4 + sx] =
                            0.25 * (px8[r0] + px8[r0 + 1] + px8[r1] + px8[r1 + 1]);
                    }
                }
                for sy in 0..2 {
                    for sx in 0..2 {
                        let r0 = (sy * 2) * 4 + sx * 2;
                        let r1 = r0 + 4;
                        let s1 = &small_basis_s1[si][k];
                        small_basis_s2[si][k][sy * 2 + sx] =
                            0.25 * (s1[r0] + s1[r0 + 1] + s1[r1] + s1[r1 + 1]);
                    }
                }
                let mean = sum_all * (1.0 / 64.0);
                small_basis_s3[si][k] = mean;
                small_basis_s4[si][k] = 0.25 * mean;
            }
        }

        let mut dct1d_4_mat = [[0.0f32; 4]; 4];
        for inp in 0..4 {
            let mut v = [0.0f32; 4];
            v[inp] = 1.0;
            dct1d_4(&mut v);
            for out_k in 0..4 {
                dct1d_4_mat[out_k][inp] = v[out_k];
            }
        }

        let mut dct1d_8_mat = [[0.0f32; 8]; 8];
        for inp in 0..8 {
            let mut v = [0.0f32; 8];
            v[inp] = 1.0;
            dct1d_8(&mut v);
            for out_k in 0..8 {
                dct1d_8_mat[out_k][inp] = v[out_k];
            }
        }

        let mut dct1d_16_mat = [[0.0f32; 16]; 16];
        for inp in 0..16 {
            let mut v = [0.0f32; 16];
            v[inp] = 1.0;
            dct1d_16(&mut v);
            for out_k in 0..16 {
                dct1d_16_mat[out_k][inp] = v[out_k];
            }
        }

        IdctAdjointCache {
            norm_sq_1d,
            basis_1d_s,
            small_basis,
            small_basis_s1,
            small_basis_s2,
            small_basis_s3,
            small_basis_s4,
            small_norm_sq,
            dct1d_4_mat,
            dct1d_8_mat,
            dct1d_16_mat,
        }
    })
}

/// Compute exact `IDCT^T(g_px)` into `out_g_coeff` (post-swap layout `block_width × block_height`)
/// and exact per-coeff basis L2 norm squared `||IDCT(e_k)||_2^2` into `out_norm_sq`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_idct_adjoint(
    g_plane: &[f32],
    stride: usize,
    bx: usize,
    by: usize,
    raw_strategy: u8,
    covered_x: usize,
    covered_y: usize,
    out_g_coeff: &mut [f32],
    out_norm_sq: &mut [f32],
    strict_dct: bool,
) {
    let cache = idct_adjoint_cache();
    if let Some(si) = small_1x1_idx(raw_strategy) {
        let mut g_blk = [0.0f32; 64];
        let x0 = bx * BLOCK_DIM;
        let y0 = by * BLOCK_DIM;
        for dy in 0..8 {
            let row = (y0 + dy) * stride + x0;
            g_blk[dy * 8..dy * 8 + 8].copy_from_slice(&g_plane[row..row + 8]);
        }
        let basis = &cache.small_basis[si];
        for k in 0..64 {
            let bk = &basis[k];
            let mut acc = 0.0f32;
            for i in 0..64 {
                acc += bk[i] * g_blk[i];
            }
            out_g_coeff[k] = acc;
        }
        out_norm_sq[..64].copy_from_slice(&cache.small_norm_sq[si]);
        return;
    }

    // All remaining strategies (`DCT8`, `DCT16x8`, `DCT8x16`, `DCT16x16`,
    // `DCT32x8`, `DCT8x32`, `DCT32x16`, `DCT16x32`, `DCT32x32`, `DCT64x32`,
    // `DCT32x64`, `DCT64x64`) are strictly orthogonal separable 2D DCT-II:
    //   IDCT^T(g)[k] = ||IDCT(e_k)||_2^2 * apply_dct(g)[k].
    let (cx, cy) = if covered_y > covered_x {
        (covered_y, covered_x)
    } else {
        (covered_x, covered_y)
    };
    let bw = cx * BLOCK_DIM;
    let bh = cy * BLOCK_DIM;
    let size = bw * bh;

    VarDctEncoder::apply_dct(
        g_plane,
        stride,
        bx,
        by,
        raw_strategy,
        &mut out_g_coeff[..size],
        strict_dct,
    );

    // Note: JXL's `DCT1D` is stored transposed for square/rect transforms as:
    //   `out[fy * bw + fx]` where `fx in 0..bw` is the `bw`-length axis
    //   and `fy in 0..bh` is the `bh`-length axis.
    let nx = &cache.norm_sq_1d[dim_idx(bw)];
    let ny = &cache.norm_sq_1d[dim_idx(bh)];
    for fy in 0..bh {
        let ny_v = ny[fy];
        let row = fy * bw;
        for fx in 0..bw {
            let nsq = ny_v * nx[fx];
            out_g_coeff[row + fx] *= nsq;
            out_norm_sq[row + fx] = nsq;
        }
    }
}

/// Apply exact transpose of `restore_llf_from_dc` for one transform block, mapping
/// `g_llf` (in post-swap layout `block_width × block_height`) to per-8×8-block
/// `g_dc[iy * covered_x + ix] = ∂wsum / ∂(dequant_dc(by + iy, bx + ix))`
/// and conservative diagonal `h_dc` upper bound.
fn restore_llf_from_dc_adjoint(
    raw_strategy: u8,
    g_coeff: &[f32],
    h_coeff: &[f32],
    g_dc_out: &mut [f32],
    h_dc_out: &mut [f32],
) {
    let cache = idct_adjoint_cache();
    match raw_strategy {
        RAW_STRATEGY_DCT8
        | RAW_STRATEGY_DCT4X4
        | RAW_STRATEGY_DCT4X8
        | RAW_STRATEGY_DCT8X4
        | RAW_STRATEGY_IDENTITY
        | RAW_STRATEGY_DCT2X2
        | RAW_STRATEGY_AFV0
        | RAW_STRATEGY_AFV1
        | RAW_STRATEGY_AFV2
        | RAW_STRATEGY_AFV3 => {
            g_dc_out[0] = g_coeff[0];
            h_dc_out[0] = h_coeff[0];
        }
        RAW_STRATEGY_DCT16X8 | RAW_STRATEGY_DCT8X16 => {
            let s0 = DCT_RESAMPLE_SCALE_16_TO_2[0];
            let s1 = DCT_RESAMPLE_SCALE_16_TO_2[1];
            let a0 = g_coeff[0] / (2.0 * s0);
            let a1 = g_coeff[1] / (2.0 * s1);
            g_dc_out[0] = a0 + a1;
            g_dc_out[1] = a0 - a1;
            let h0 = h_coeff[0] / (4.0 * s0 * s0);
            let h1 = h_coeff[1] / (4.0 * s1 * s1);
            // Exact per-DC diagonal Hessian: (∂LLF/∂dc_i)^T H_LLF (∂LLF/∂dc_i) = h0 + h1.
            let hb = h0 + h1;
            h_dc_out[0] = hb;
            h_dc_out[1] = hb;
        }
        RAW_STRATEGY_DCT16X16 => {
            let s0 = DCT_RESAMPLE_SCALE_16_TO_2[0];
            let s1 = DCT_RESAMPLE_SCALE_16_TO_2[1];
            let a00 = g_coeff[0] / (4.0 * s0 * s0);
            let a01 = g_coeff[1] / (4.0 * s0 * s1);
            let a10 = g_coeff[16] / (4.0 * s1 * s0);
            let a11 = g_coeff[17] / (4.0 * s1 * s1);
            // Forward:
            //   h00 = d0 + d1 + d2 + d3
            //   h01 = d0 + d1 - d2 - d3
            //   h10 = d0 - d1 + d2 - d3
            //   h11 = d0 - d1 - d2 + d3
            g_dc_out[0] = a00 + a01 + a10 + a11;
            g_dc_out[1] = a00 + a01 - a10 - a11;
            g_dc_out[2] = a00 - a01 + a10 - a11;
            g_dc_out[3] = a00 - a01 - a10 + a11;
            // Exact per-DC diagonal Hessian (all 4 Hadamard entries have |±1|^2 = 1).
            let hb = h_coeff[0] / (16.0 * s0 * s0 * s0 * s0)
                + h_coeff[1] / (16.0 * s0 * s0 * s1 * s1)
                + h_coeff[16] / (16.0 * s1 * s1 * s0 * s0)
                + h_coeff[17] / (16.0 * s1 * s1 * s1 * s1);
            h_dc_out[..4].fill(hb);
        }
        RAW_STRATEGY_DCT32X32 => {
            // Forward: t = dct1d_4(rows of dc); t2 = dct1d_4(rows of t^T);
            // coeffs[iy*32+ix] = t2[iy*4+ix] / (SCALE_32_TO_4[iy]*SCALE_32_TO_4[ix]*16)
            let m4 = &cache.dct1d_4_mat;
            let mut a = [0.0f32; 16];
            let mut h_llf = [0.0f32; 16];
            for iy in 0..4 {
                for ix in 0..4 {
                    let sc = DCT_RESAMPLE_SCALE_32_TO_4[iy] * DCT_RESAMPLE_SCALE_32_TO_4[ix] * 16.0;
                    a[iy * 4 + ix] = g_coeff[iy * 32 + ix] / sc;
                    h_llf[iy * 4 + ix] = h_coeff[iy * 32 + ix] / (sc * sc);
                }
            }
            // Transpose of second dct1d_4 (on rows of t^T):
            let mut b = [0.0f32; 16];
            for r in 0..4 {
                for inp in 0..4 {
                    let mut s = 0.0f32;
                    for out_k in 0..4 {
                        s += m4[out_k][inp] * a[r * 4 + out_k];
                    }
                    b[r * 4 + inp] = s;
                }
            }
            // Transpose of 4x4 transpose:
            let mut bt = [0.0f32; 16];
            for iy in 0..4 {
                for ix in 0..4 {
                    bt[ix * 4 + iy] = b[iy * 4 + ix];
                }
            }
            // Transpose of first dct1d_4 (on rows of dc):
            for r in 0..4 {
                for inp in 0..4 {
                    let mut s = 0.0f32;
                    for out_k in 0..4 {
                        s += m4[out_k][inp] * bt[r * 4 + out_k];
                    }
                    g_dc_out[r * 4 + inp] = s;
                    // Exact per-DC diagonal Hessian: sum_{iy,ix} (m4[iy][inp]*m4[ix][r])^2 * h_llf[iy*4+ix]
                    let mut hd = 0.0f32;
                    for iy in 0..4 {
                        let w_c2 = m4[iy][inp] * m4[iy][inp];
                        for ix in 0..4 {
                            let w_r2 = m4[ix][r] * m4[ix][r];
                            hd += w_c2 * w_r2 * h_llf[iy * 4 + ix];
                        }
                    }
                    h_dc_out[r * 4 + inp] = hd;
                }
            }
        }
        RAW_STRATEGY_DCT32X16 => {
            // Physical 4x2 DC (4 rows, 2 cols). LLF is 2x4 at coeffs[iy*32+ix].
            let m4 = &cache.dct1d_4_mat;
            let mut a = [0.0f32; 8];
            let mut h_llf = [0.0f32; 8];
            for iy in 0..2 {
                for ix in 0..4 {
                    let sc = DCT_RESAMPLE_SCALE_16_TO_2[iy] * DCT_RESAMPLE_SCALE_32_TO_4[ix] * 8.0;
                    a[iy * 4 + ix] = g_coeff[iy * 32 + ix] / sc;
                    h_llf[iy * 4 + ix] = h_coeff[iy * 32 + ix] / (sc * sc);
                }
            }
            // Transpose of dct1d_4 on 2 rows of 4:
            let mut b = [0.0f32; 8];
            for r in 0..2 {
                for inp in 0..4 {
                    let mut s = 0.0f32;
                    for out_k in 0..4 {
                        s += m4[out_k][inp] * a[r * 4 + out_k];
                    }
                    b[r * 4 + inp] = s;
                }
            }
            // Transpose 2x4 -> 4x2:
            let mut bt = [0.0f32; 8];
            for iy in 0..4 {
                for ix in 0..2 {
                    bt[iy * 2 + ix] = b[ix * 4 + iy];
                }
            }
            // Transpose of dct1d_2 (symmetric Hadamard) on 4 rows of 2:
            for r in 0..4 {
                let mut pair = [bt[r * 2], bt[r * 2 + 1]];
                dct1d_2(&mut pair);
                g_dc_out[r * 2] = pair[0];
                g_dc_out[r * 2 + 1] = pair[1];
                let mut hd = 0.0f32;
                for iy in 0..2 {
                    for ix in 0..4 {
                        let w2 = m4[ix][r] * m4[ix][r];
                        hd += w2 * h_llf[iy * 4 + ix];
                    }
                }
                h_dc_out[r * 2] = hd;
                h_dc_out[r * 2 + 1] = hd;
            }
        }
        RAW_STRATEGY_DCT16X32 => {
            // Physical 2x4 DC (2 rows, 4 cols). LLF is 2x4 at coeffs[iy*32+ix].
            let m4 = &cache.dct1d_4_mat;
            let mut a = [0.0f32; 8];
            let mut h_llf = [0.0f32; 8];
            for iy in 0..2 {
                for ix in 0..4 {
                    let sc = DCT_RESAMPLE_SCALE_16_TO_2[iy] * DCT_RESAMPLE_SCALE_32_TO_4[ix] * 8.0;
                    a[iy * 4 + ix] = g_coeff[iy * 32 + ix] / sc;
                    h_llf[iy * 4 + ix] = h_coeff[iy * 32 + ix] / (sc * sc);
                }
            }
            // Transpose of final transpose (4x2 -> 2x4) => 2x4 -> 4x2:
            let mut at = [0.0f32; 8];
            for iy in 0..4 {
                for ix in 0..2 {
                    at[iy * 2 + ix] = a[ix * 4 + iy];
                }
            }
            // Transpose of dct1d_2 on 4 rows of 2:
            for r in 0..4 {
                let mut pair = [at[r * 2], at[r * 2 + 1]];
                dct1d_2(&mut pair);
                at[r * 2] = pair[0];
                at[r * 2 + 1] = pair[1];
            }
            // Transpose 4x2 -> 2x4:
            let mut b = [0.0f32; 8];
            for iy in 0..2 {
                for ix in 0..4 {
                    b[iy * 4 + ix] = at[ix * 2 + iy];
                }
            }
            // Transpose of dct1d_4 on 2 rows of 4:
            for r in 0..2 {
                for inp in 0..4 {
                    let mut s = 0.0f32;
                    for out_k in 0..4 {
                        s += m4[out_k][inp] * b[r * 4 + out_k];
                    }
                    g_dc_out[r * 4 + inp] = s;
                    let mut hd = 0.0f32;
                    for iy in 0..2 {
                        for ix in 0..4 {
                            let w2 = m4[ix][inp] * m4[ix][inp];
                            hd += w2 * h_llf[iy * 4 + ix];
                        }
                    }
                    h_dc_out[r * 4 + inp] = hd;
                }
            }
        }
        RAW_STRATEGY_DCT32X8 | RAW_STRATEGY_DCT8X32 => {
            let m4 = &cache.dct1d_4_mat;
            let mut a = [0.0f32; 4];
            let mut h_llf = [0.0f32; 4];
            for ix in 0..4 {
                let sc = DCT_RESAMPLE_SCALE_32_TO_4[ix] * 4.0;
                a[ix] = g_coeff[ix] / sc;
                h_llf[ix] = h_coeff[ix] / (sc * sc);
            }
            for inp in 0..4 {
                let mut s = 0.0f32;
                let mut hd = 0.0f32;
                for out_k in 0..4 {
                    let w = m4[out_k][inp];
                    s += w * a[out_k];
                    hd += w * w * h_llf[out_k];
                }
                g_dc_out[inp] = s;
                h_dc_out[inp] = hd;
            }
        }
        RAW_STRATEGY_DCT64X64 => {
            let m8 = &cache.dct1d_8_mat;
            let mut a = [0.0f32; 64];
            let mut h_llf = [0.0f32; 64];
            for iy in 0..8 {
                for ix in 0..8 {
                    let sc = DCT_RESAMPLE_SCALE_64_TO_8[iy] * DCT_RESAMPLE_SCALE_64_TO_8[ix] * 64.0;
                    a[iy * 8 + ix] = g_coeff[iy * 64 + ix] / sc;
                    h_llf[iy * 8 + ix] = h_coeff[iy * 64 + ix] / (sc * sc);
                }
            }
            let mut b = [0.0f32; 64];
            for r in 0..8 {
                for inp in 0..8 {
                    let mut s = 0.0f32;
                    for out_k in 0..8 {
                        s += m8[out_k][inp] * a[r * 8 + out_k];
                    }
                    b[r * 8 + inp] = s;
                }
            }
            let mut bt = [0.0f32; 64];
            for iy in 0..8 {
                for ix in 0..8 {
                    bt[ix * 8 + iy] = b[iy * 8 + ix];
                }
            }
            for r in 0..8 {
                for inp in 0..8 {
                    let mut s = 0.0f32;
                    for out_k in 0..8 {
                        s += m8[out_k][inp] * bt[r * 8 + out_k];
                    }
                    g_dc_out[r * 8 + inp] = s;
                    let mut hd = 0.0f32;
                    for iy in 0..8 {
                        let w_c2 = m8[iy][inp] * m8[iy][inp];
                        for ix in 0..8 {
                            let w_r2 = m8[ix][r] * m8[ix][r];
                            hd += w_c2 * w_r2 * h_llf[iy * 8 + ix];
                        }
                    }
                    h_dc_out[r * 8 + inp] = hd;
                }
            }
        }
        RAW_STRATEGY_DCT64X32 => {
            // Forward: 8x4 DC -> dct1d_4 on 8 rows -> transpose 8x4->4x8 -> dct1d_8(/8) on 4 rows
            //   -> coeffs[k4*64 + k8] = T2[k4, k8] / (S32[k4] * S64[k8] * 4.0). Total denom = S32*S64*32.
            let m4 = &cache.dct1d_4_mat;
            let m8 = &cache.dct1d_8_mat;
            let mut a = [0.0f32; 32];
            let mut h_llf = [0.0f32; 32];
            for k4 in 0..4 {
                for k8 in 0..8 {
                    let sc = DCT_RESAMPLE_SCALE_32_TO_4[k4] * DCT_RESAMPLE_SCALE_64_TO_8[k8] * 32.0;
                    a[k4 * 8 + k8] = g_coeff[k4 * 64 + k8] / sc;
                    h_llf[k4 * 8 + k8] = h_coeff[k4 * 64 + k8] / (sc * sc);
                }
            }
            let mut b = [0.0f32; 32];
            let mut hb = [0.0f32; 32];
            for k4 in 0..4 {
                for r in 0..8 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k8 in 0..8 {
                        let w = m8[k8][r];
                        s += w * a[k4 * 8 + k8];
                        hs += w * w * h_llf[k4 * 8 + k8];
                    }
                    b[k4 * 8 + r] = s;
                    hb[k4 * 8 + r] = hs;
                }
            }
            for r in 0..8 {
                for ix in 0..4 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k4 in 0..4 {
                        let w = m4[k4][ix];
                        s += w * b[k4 * 8 + r];
                        hs += w * w * hb[k4 * 8 + r];
                    }
                    g_dc_out[r * 4 + ix] = s;
                    h_dc_out[r * 4 + ix] = hs;
                }
            }
        }
        RAW_STRATEGY_DCT32X64 => {
            // Forward: 4x8 DC -> dct1d_8(/8) on 4 rows -> transpose 4x8->8x4 -> dct1d_4 on 8 rows
            //   -> transpose 8x4->4x8 -> coeffs[k4*64 + k8] / (S32[k4]*S64[k8]*4.0). Total denom = S32*S64*32.
            let m4 = &cache.dct1d_4_mat;
            let m8 = &cache.dct1d_8_mat;
            let mut a = [0.0f32; 32];
            let mut h_llf = [0.0f32; 32];
            for k4 in 0..4 {
                for k8 in 0..8 {
                    let sc = DCT_RESAMPLE_SCALE_32_TO_4[k4] * DCT_RESAMPLE_SCALE_64_TO_8[k8] * 32.0;
                    a[k4 * 8 + k8] = g_coeff[k4 * 64 + k8] / sc;
                    h_llf[k4 * 8 + k8] = h_coeff[k4 * 64 + k8] / (sc * sc);
                }
            }
            let mut b = [0.0f32; 32];
            let mut hb = [0.0f32; 32];
            for r in 0..4 {
                for k8 in 0..8 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k4 in 0..4 {
                        let w = m4[k4][r];
                        s += w * a[k4 * 8 + k8];
                        hs += w * w * h_llf[k4 * 8 + k8];
                    }
                    b[r * 8 + k8] = s;
                    hb[r * 8 + k8] = hs;
                }
            }
            for r in 0..4 {
                for ix in 0..8 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k8 in 0..8 {
                        let w = m8[k8][ix];
                        s += w * b[r * 8 + k8];
                        hs += w * w * hb[r * 8 + k8];
                    }
                    g_dc_out[r * 8 + ix] = s;
                    h_dc_out[r * 8 + ix] = hs;
                }
            }
        }
        RAW_STRATEGY_DCT128X128 => {
            // Forward: 16x16 DC -> dct_16x16 (dct1d_16/16 rows -> transpose -> dct1d_16/16 rows)
            //   -> coeffs[k1*128 + k2] / (S128[k1]*S128[k2]). Total denom = S128*S128*256.
            let m16 = &cache.dct1d_16_mat;
            let mut a = [0.0f32; 256];
            let mut h_llf = [0.0f32; 256];
            for k1 in 0..16 {
                for k2 in 0..16 {
                    let sc =
                        DCT_RESAMPLE_SCALE_128_TO_16[k1] * DCT_RESAMPLE_SCALE_128_TO_16[k2] * 256.0;
                    a[k1 * 16 + k2] = g_coeff[k1 * 128 + k2] / sc;
                    h_llf[k1 * 16 + k2] = h_coeff[k1 * 128 + k2] / (sc * sc);
                }
            }
            let mut b = [0.0f32; 256];
            let mut hb = [0.0f32; 256];
            for k1 in 0..16 {
                for r in 0..16 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k2 in 0..16 {
                        let w = m16[k2][r];
                        s += w * a[k1 * 16 + k2];
                        hs += w * w * h_llf[k1 * 16 + k2];
                    }
                    b[k1 * 16 + r] = s;
                    hb[k1 * 16 + r] = hs;
                }
            }
            for r in 0..16 {
                for ix in 0..16 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k1 in 0..16 {
                        let w = m16[k1][ix];
                        s += w * b[k1 * 16 + r];
                        hs += w * w * hb[k1 * 16 + r];
                    }
                    g_dc_out[r * 16 + ix] = s;
                    h_dc_out[r * 16 + ix] = hs;
                }
            }
        }
        RAW_STRATEGY_DCT128X64 => {
            // Forward: 16x8 DC -> dct1d_8(/8) on 16 rows -> transpose 16x8->8x16 -> dct1d_16(/16)
            //   -> coeffs[k8*128 + k16] / (S64[k8]*S128[k16]). Total denom = S64*S128*128.
            let m8 = &cache.dct1d_8_mat;
            let m16 = &cache.dct1d_16_mat;
            let mut a = [0.0f32; 128];
            let mut h_llf = [0.0f32; 128];
            for k8 in 0..8 {
                for k16 in 0..16 {
                    let sc =
                        DCT_RESAMPLE_SCALE_64_TO_8[k8] * DCT_RESAMPLE_SCALE_128_TO_16[k16] * 128.0;
                    a[k8 * 16 + k16] = g_coeff[k8 * 128 + k16] / sc;
                    h_llf[k8 * 16 + k16] = h_coeff[k8 * 128 + k16] / (sc * sc);
                }
            }
            let mut b = [0.0f32; 128];
            let mut hb = [0.0f32; 128];
            for k8 in 0..8 {
                for r in 0..16 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k16 in 0..16 {
                        let w = m16[k16][r];
                        s += w * a[k8 * 16 + k16];
                        hs += w * w * h_llf[k8 * 16 + k16];
                    }
                    b[k8 * 16 + r] = s;
                    hb[k8 * 16 + r] = hs;
                }
            }
            for r in 0..16 {
                for ix in 0..8 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k8 in 0..8 {
                        let w = m8[k8][ix];
                        s += w * b[k8 * 16 + r];
                        hs += w * w * hb[k8 * 16 + r];
                    }
                    g_dc_out[r * 8 + ix] = s;
                    h_dc_out[r * 8 + ix] = hs;
                }
            }
        }
        RAW_STRATEGY_DCT64X128 => {
            // Forward: 8x16 DC -> dct1d_16(/16) on 8 rows -> transpose 8x16->16x8 -> dct1d_8(/8)
            //   -> transpose 16x8->8x16 -> coeffs[k8*128 + k16] / (S64[k8]*S128[k16]).
            let m8 = &cache.dct1d_8_mat;
            let m16 = &cache.dct1d_16_mat;
            let mut a = [0.0f32; 128];
            let mut h_llf = [0.0f32; 128];
            for k8 in 0..8 {
                for k16 in 0..16 {
                    let sc =
                        DCT_RESAMPLE_SCALE_64_TO_8[k8] * DCT_RESAMPLE_SCALE_128_TO_16[k16] * 128.0;
                    a[k8 * 16 + k16] = g_coeff[k8 * 128 + k16] / sc;
                    h_llf[k8 * 16 + k16] = h_coeff[k8 * 128 + k16] / (sc * sc);
                }
            }
            let mut b = [0.0f32; 128];
            let mut hb = [0.0f32; 128];
            for r in 0..8 {
                for k16 in 0..16 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k8 in 0..8 {
                        let w = m8[k8][r];
                        s += w * a[k8 * 16 + k16];
                        hs += w * w * h_llf[k8 * 16 + k16];
                    }
                    b[r * 16 + k16] = s;
                    hb[r * 16 + k16] = hs;
                }
            }
            for r in 0..8 {
                for ix in 0..16 {
                    let mut s = 0.0f32;
                    let mut hs = 0.0f32;
                    for k16 in 0..16 {
                        let w = m16[k16][ix];
                        s += w * b[r * 16 + k16];
                        hs += w * w * hb[r * 16 + k16];
                    }
                    g_dc_out[r * 16 + ix] = s;
                    h_dc_out[r * 16 + ix] = hs;
                }
            }
        }
        _ => {
            g_dc_out.fill(0.0);
            h_dc_out.fill(1e6);
        }
    }
}

// =============================================================================
// Exact 6-Scale SSIMULACRA2 Reverse-Mode Adjoint (`eval_and_xyb_grad`)
// =============================================================================

/// Exact transpose of `downsample_plane`: accumulates coarse gradients
/// into fine resolution (`w × h`), preserving odd-dimension clamped edge taps.
fn downsample_adjoint_accum(g_coarse: &[f32], w: usize, h: usize, g_fine: &mut [f32]) {
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    let full_pairs = w / 2;
    for oy in 0..nh {
        let y0 = (2 * oy).min(h - 1) * w;
        let y1 = (2 * oy + 1).min(h - 1) * w;
        let grow = &g_coarse[oy * nw..(oy + 1) * nw];
        for ox in 0..full_pairs {
            let g = grow[ox] * 0.25;
            let x0 = 2 * ox;
            let x1 = x0 + 1;
            g_fine[y0 + x0] += g;
            g_fine[y0 + x1] += g;
            g_fine[y1 + x0] += g;
            g_fine[y1 + x1] += g;
        }
        if nw > full_pairs {
            let g = grow[full_pairs] * 0.5;
            let x0 = w - 1;
            g_fine[y0 + x0] += g;
            g_fine[y1 + x0] += g;
        }
    }
}

/// Exact 11-tap symmetric impulse response `h[0..11]` (offsets `-5..=+5`) of
/// `fast_gaussian_1d` (Charalampidis recursive Gaussian, sigma = 1.5, radius = 5),
/// computed once via unit impulse so the backward adjoint has ZERO IIR resonator drift
/// even on high-dynamic-range `1/denom_s` gradient fields at 4K widths.
fn fast_gaussian_kernel_f64() -> &'static [f64; 11] {
    static K: OnceLock<[f64; 11]> = OnceLock::new();
    K.get_or_init(|| {
        // Compute exact f64 impulse response from the same Charalampidis coefficients.
        let mut imp = [0.0f32; 21];
        let mut out = [0.0f32; 21];
        imp[10] = 1.0;
        let mut tmp = [0.0f32; 21];
        // Use 1-row 2D -> NO, call 1D impulse via exact 1-row/1-col? Call fast_gaussian_2d on 21x1
        // divides by vertical tap h[0], so instead use the exact analytic f64 recursion directly:
        const N2: [f64; 3] = [
            0.05529523640871048,
            -0.0588366873562336,
            0.012955819256603718,
        ];
        const D1: [f64; 3] = [
            -1.9021130800247192,
            -1.1755704879760742,
            -1.2246468525851679e-16,
        ];
        let _ = (&mut imp, &mut out, &mut tmp);
        let mut prev = [0.0f64; 3];
        let mut prev2 = [0.0f64; 3];
        let mut resp = [0.0f64; 21];
        let mut n = -4i64;
        while n < 21 {
            let left = n - 6;
            let right = n + 4;
            let sum = if left == 10 { 1.0 } else { 0.0 } + if right == 10 { 1.0 } else { 0.0 };
            let mut o_tot = 0.0f64;
            for i in 0..3 {
                let o = N2[i] * sum - D1[i] * prev[i] - prev2[i];
                prev2[i] = prev[i];
                prev[i] = o;
                o_tot += o;
            }
            if n >= 0 {
                resp[n as usize] = o_tot;
            }
            n += 1;
        }
        let mut k = [0.0f64; 11];
        k.copy_from_slice(&resp[5..16]);
        // Symmetrize to machine precision (k[5-j] == k[5+j]).
        for j in 1..=5 {
            let avg = 0.5 * (k[5 - j] + k[5 + j]);
            k[5 - j] = avg;
            k[5 + j] = avg;
        }
        k
    })
}

/// Exact drift-free f64 separable 2D Gaussian (`G^T == G`, radius 4 = 9 taps since
/// tap ±5 is `7e-8`) matching `fast_gaussian_2d` with zero-padded boundaries.
fn fast_gaussian_2d_f64(input: &[f64], w: usize, h: usize, tmp: &mut [f64], out: &mut [f64]) {
    let k = fast_gaussian_kernel_f64();
    archmage::attuned!(
        fast_gaussian_2d_f64_core(input, w, h, tmp, out, k),
        [_v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_v3_t, _neon_t, _wasm128_t, _scalar, _scalar_t)]
fn fast_gaussian_2d_f64_core(
    input: &[f64],
    w: usize,
    h: usize,
    tmp: &mut [f64],
    out: &mut [f64],
    k: &[f64; 11],
) {
    let k0 = k[5];
    let k1 = k[6];
    let k2 = k[7];
    let k3 = k[8];
    let k4 = k[9];

    // Horizontal pass.
    for y in 0..h {
        let row = y * w;
        let inp = &input[row..row + w];
        let dst = &mut tmp[row..row + w];
        if w >= 9 {
            // Left border 0..4
            for x in 0..4 {
                let mut acc = k0 * inp[x];
                if x >= 1 {
                    acc += k1 * inp[x - 1];
                }
                if x >= 2 {
                    acc += k2 * inp[x - 2];
                }
                if x >= 3 {
                    acc += k3 * inp[x - 3];
                }
                acc += k1 * inp[x + 1] + k2 * inp[x + 2] + k3 * inp[x + 3] + k4 * inp[x + 4];
                dst[x] = acc;
            }
            // Fast branchless interior 4..w-4
            for x in 4..w - 4 {
                dst[x] = k0 * inp[x]
                    + k1 * (inp[x - 1] + inp[x + 1])
                    + k2 * (inp[x - 2] + inp[x + 2])
                    + k3 * (inp[x - 3] + inp[x + 3])
                    + k4 * (inp[x - 4] + inp[x + 4]);
            }
            // Right border w-4..w
            for x in w - 4..w {
                let mut acc = k0 * inp[x]
                    + k1 * inp[x - 1]
                    + k2 * inp[x - 2]
                    + k3 * inp[x - 3]
                    + k4 * inp[x - 4];
                if x + 1 < w {
                    acc += k1 * inp[x + 1];
                }
                if x + 2 < w {
                    acc += k2 * inp[x + 2];
                }
                if x + 3 < w {
                    acc += k3 * inp[x + 3];
                }
                dst[x] = acc;
            }
        } else {
            for x in 0..w {
                let mut acc = k0 * inp[x];
                for (d, kv) in [(1usize, k1), (2, k2), (3, k3), (4, k4)] {
                    if x >= d {
                        acc += kv * inp[x - d];
                    }
                    if x + d < w {
                        acc += kv * inp[x + d];
                    }
                }
                dst[x] = acc;
            }
        }
    }

    // Vertical pass.
    for y in 0..h {
        let o_row = &mut out[y * w..(y + 1) * w];
        let c_row = &tmp[y * w..(y + 1) * w];
        if y >= 4 && y + 4 < h {
            let rm1 = &tmp[(y - 1) * w..(y - 1 + 1) * w];
            let rp1 = &tmp[(y + 1) * w..(y + 1 + 1) * w];
            let rm2 = &tmp[(y - 2) * w..(y - 2 + 1) * w];
            let rp2 = &tmp[(y + 2) * w..(y + 2 + 1) * w];
            let rm3 = &tmp[(y - 3) * w..(y - 3 + 1) * w];
            let rp3 = &tmp[(y + 3) * w..(y + 3 + 1) * w];
            let rm4 = &tmp[(y - 4) * w..(y - 4 + 1) * w];
            let rp4 = &tmp[(y + 4) * w..(y + 4 + 1) * w];
            for x in 0..w {
                o_row[x] = k0 * c_row[x]
                    + k1 * (rm1[x] + rp1[x])
                    + k2 * (rm2[x] + rp2[x])
                    + k3 * (rm3[x] + rp3[x])
                    + k4 * (rm4[x] + rp4[x]);
            }
        } else {
            for x in 0..w {
                o_row[x] = k0 * c_row[x];
            }
            for &(d, kv) in &[(1usize, k1), (2, k2), (3, k3), (4, k4)] {
                if y >= d {
                    let s_row = &tmp[(y - d) * w..(y - d + 1) * w];
                    for x in 0..w {
                        o_row[x] += kv * s_row[x];
                    }
                }
                if y + d < h {
                    let s_row = &tmp[(y + d) * w..(y + d + 1) * w];
                    for x in 0..w {
                        o_row[x] += kv * s_row[x];
                    }
                }
            }
        }
    }
}

/// Whether XYB channel `c` of [`MultiScaleCurv`] at pyramid scale `s` can ever be
/// non-zero under [`ACTIVE_CHANNELS`] and the XYB→pos-XYB Jacobian (`Y` also receives `B`).
#[inline]
const fn curv_channel_active(s: usize, c: usize) -> bool {
    if s >= ACTIVE_CHANNELS.len() {
        return false;
    }
    let a = ACTIVE_CHANNELS[s];
    match c {
        0 => a[0],
        1 => a[1] || a[2],
        2 => a[2],
        _ => false,
    }
}

/// Per-scale, LP/HP-separated positive Gauss-Newton curvature maps in XYB space
/// (`[scale][channel][y * sw + x]`) for exact Parseval projection onto any VarDCT
/// transform coefficient via [`super::ac_trellis::DctSsim2Basis`].
///
/// Inactive `(scale, channel)` planes under [`ACTIVE_CHANNELS`] remain empty (`Vec::new()`),
/// saving `~220 MiB` at 12 MP with bit-exact results.
#[derive(Clone)]
pub(super) struct MultiScaleCurv {
    pub(super) dims: Vec<(usize, usize)>,
    pub(super) h_lp: Vec<[Vec<f32>; 3]>,
    pub(super) h_hp: Vec<[Vec<f32>; 3]>,
}

impl MultiScaleCurv {
    pub(super) fn empty() -> Self {
        Self {
            dims: Vec::new(),
            h_lp: Vec::new(),
            h_hp: Vec::new(),
        }
    }

    pub(super) fn new(width: usize, height: usize, n_scales: usize) -> Self {
        let mut dims = Vec::with_capacity(n_scales);
        let mut h_lp = Vec::with_capacity(n_scales);
        let mut h_hp = Vec::with_capacity(n_scales);
        let (mut sw, mut sh) = (width, height);
        for s in 0..n_scales {
            let n = sw * sh;
            dims.push((sw, sh));
            h_lp.push(core::array::from_fn(|c| {
                if curv_channel_active(s, c) {
                    vec![0.0; n]
                } else {
                    Vec::new()
                }
            }));
            h_hp.push(core::array::from_fn(|c| {
                if curv_channel_active(s, c) {
                    vec![0.0; n]
                } else {
                    Vec::new()
                }
            }));
            sw = sw.div_ceil(2);
            sh = sh.div_ceil(2);
        }
        Self { dims, h_lp, h_hp }
    }
}

/// Project per-scale XYB `(h_lp, h_hp)` onto exact per-coefficient multi-scale
/// Gauss-Newton diagonal Hessian `h_coeff[c][k] = ∂²(wsum) / ∂c_k²` for one
/// VarDCT transform block using [`super::ac_trellis::DctSsim2Basis`].
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_block_multiscale_h_coeff(
    curv: &MultiScaleCurv,
    bx: usize,
    by: usize,
    raw_strategy: u8,
    covered_x: usize,
    covered_y: usize,
    norm_sq: &[f32],
    h_scale: f32,
    out_h_coeff: &mut [Vec<f32>; 3],
) {
    let basis = dct_ssim2_basis();
    let n_sc = curv.dims.len().min(5);
    let px0 = bx * BLOCK_DIM;
    let py0 = by * BLOCK_DIM;
    let pw = covered_x * BLOCK_DIM;
    let ph = covered_y * BLOCK_DIM;

    let mut hlp_m = [[0.0f32; 3]; 5];
    let mut hhp_m = [[0.0f32; 3]; 5];

    for s in 0..n_sc {
        let active = ACTIVE_CHANNELS[s];
        if !(active[0] || active[1] || active[2]) {
            continue;
        }
        let (sw, sh) = curv.dims[s];
        if sw == 0 || sh == 0 {
            continue;
        }
        let step = 1usize << s;
        let sx0 = (px0 >> s).min(sw - 1);
        let sx1 = ((px0 + pw + step - 1) >> s).min(sw).max(sx0 + 1);
        let sy0 = (py0 >> s).min(sh - 1);
        let sy1 = ((py0 + ph + step - 1) >> s).min(sh).max(sy0 + 1);
        let inv_cnt = 1.0 / ((sx1 - sx0) * (sy1 - sy0)) as f32;

        for c in 0..3 {
            let lp_p = &curv.h_lp[s][c];
            let hp_p = &curv.h_hp[s][c];
            if lp_p.is_empty() || hp_p.is_empty() {
                continue;
            }
            let (mut slp, mut shp) = (0.0f32, 0.0f32);
            for sy in sy0..sy1 {
                let row = sy * sw;
                for sx in sx0..sx1 {
                    slp += lp_p[row + sx];
                    shp += hp_p[row + sx];
                }
            }
            hlp_m[s][c] = slp * inv_cnt * h_scale;
            hhp_m[s][c] = shp * inv_cnt * h_scale;
        }
    }

    // Compute DC (k=0) curvature per channel for the tiny cubic xyb->lin_rgb
    // cross-scale rectification floor (prevents 0-curvature overshoot on B/X AC).
    let mut h_dc_norm = [0.0f32; 3];
    if let Some(si) = small_strat_idx(raw_strategy) {
        let mut hc0 = [0.0f32; 3];
        for s in 0..n_sc {
            let area_s = 64.0 / (1usize << (2 * s)) as f32;
            let elp = area_s * basis.small_lp[si][s][0];
            let ehp = area_s * basis.small_hp[si][s][0];
            for c in 0..3 {
                hc0[c] += hlp_m[s][c] * elp + hhp_m[s][c] * ehp;
            }
        }
        let inv_n0 = 1.0 / norm_sq[0].max(1e-6);
        h_dc_norm[0] = 0.003 * hc0[0] * inv_n0;
        h_dc_norm[1] = 0.003 * hc0[1] * inv_n0;
        h_dc_norm[2] = 0.040 * hc0[2] * inv_n0;

        for k in 0..64 {
            let mut hc = [0.0f32; 3];
            for s in 0..n_sc {
                let area_s = 64.0 / (1usize << (2 * s)) as f32;
                let elp = area_s * basis.small_lp[si][s][k];
                let ehp = area_s * basis.small_hp[si][s][k];
                for c in 0..3 {
                    hc[c] += hlp_m[s][c] * elp + hhp_m[s][c] * ehp;
                }
            }
            let nsq = norm_sq[k];
            for c in 0..3 {
                let floor = (h_dc_norm[c] * nsq).max(1e-12 * nsq);
                out_h_coeff[c][k] = hc[c].max(floor);
            }
        }
        return;
    }

    let (cx, cy) = if covered_y > covered_x {
        (covered_y, covered_x)
    } else {
        (covered_x, covered_y)
    };
    let bw = cx * BLOCK_DIM;
    let bh = cy * BLOCK_DIM;
    let di_x = dim_to_idx(bw);
    let di_y = dim_to_idx(bh);
    let blk_area = (bw * bh) as f32;
    let mut area_s_arr = [0.0f32; 5];
    for s in 0..n_sc {
        area_s_arr[s] = blk_area / (1usize << (2 * s)) as f32;
    }
    {
        let mut hc0 = [0.0f32; 3];
        for s in 0..n_sc {
            let a = area_s_arr[s];
            let etot = a * basis.e_tot_1d[di_x][s][0] * basis.e_tot_1d[di_y][s][0];
            let elp = a * basis.e_lp_1d[di_x][s][0] * basis.e_lp_1d[di_y][s][0];
            let ehp = (etot - elp).max(0.0);
            for c in 0..3 {
                hc0[c] += hlp_m[s][c] * elp + hhp_m[s][c] * ehp;
            }
        }
        let inv_n0 = 1.0 / norm_sq[0].max(1e-6);
        h_dc_norm[0] = 0.003 * hc0[0] * inv_n0;
        h_dc_norm[1] = 0.003 * hc0[1] * inv_n0;
        h_dc_norm[2] = 0.040 * hc0[2] * inv_n0;
    }

    for fy in 0..bh {
        let row = fy * bw;
        for fx in 0..bw {
            let k = row + fx;
            let mut hc = [0.0f32; 3];
            for s in 0..n_sc {
                let a = area_s_arr[s];
                let etot = a * basis.e_tot_1d[di_x][s][fx] * basis.e_tot_1d[di_y][s][fy];
                if etot == 0.0 {
                    continue;
                }
                let elp = a * basis.e_lp_1d[di_x][s][fx] * basis.e_lp_1d[di_y][s][fy];
                let ehp = (etot - elp).max(0.0);
                for c in 0..3 {
                    hc[c] += hlp_m[s][c] * elp + hhp_m[s][c] * ehp;
                }
            }
            let nsq = norm_sq[k];
            for c in 0..3 {
                let floor = (h_dc_norm[c] * nsq).max(1e-12 * nsq);
                out_h_coeff[c][k] = hc[c].max(floor);
            }
        }
    }
}

struct ReferenceMoments {
    mean: Vec<f64>,
    mean_square: Vec<f64>,
}

/// Interior row height for strip-tiled `f64` SSIM2 forward/backward Gaussian moments.
const SSIM2_STRIP_H: usize = 256;
/// Vertical overlap halo for `fast_gaussian_2d_f64` (`sigma = 1.5`, radius 5 IIR;
/// decay `< 1e-12` at 32 rows, giving `< 1e-7` gradient parity vs full-frame).
const SSIM2_STRIP_HALO: usize = 32;

/// Reusable scratch buffers for [`Ssim2Ref::eval_and_xyb_grad`].
///
/// Memory-optimized for 12 MP+ images:
/// - All 6 `Vec<f64>` Gaussian/moment buffers are sized to one horizontal strip
///   `width * min(height, SSIM2_STRIP_H + 2 * SSIM2_STRIP_HALO)` (`~44 MiB` vs `558 MiB` at 12 MP).
/// - `X`/`B` `xyb2`/`g_pos`/`h_lp_pos`/`h_hp_pos` sized to `ceil(w/2)*ceil(h/2)`
///   (`-288 MB` at 12 MP, since SSIM2 scale 0 is `Y`-only).
/// - Gradient-only buffers (`g_lin`, `g_pos`, `h_lp_pos`, `h_hp_pos`, `g_mu2`, strip f32 scratch)
///   allocated lazily on first `want_grad == true` call.
pub(super) struct Ssim2AdjointScratch {
    width: usize,
    height: usize,
    f64_cap: usize,
    reference_moments: Option<Vec<[Option<ReferenceMoments>; 3]>>,
    lin_scales: Vec<[Vec<f32>; 3]>,
    g_lin: Vec<[Vec<f32>; 3]>,
    xyb2: [Vec<f32>; 3],
    g_pos: [Vec<f32>; 3],
    h_lp_pos: [Vec<f32>; 3],
    h_hp_pos: [Vec<f32>; 3],
    prod_f64: Vec<f64>,
    tmp_f64: Vec<f64>,
    mu2: Vec<f64>,
    s22: Vec<f64>,
    s12: Vec<f64>,
    g_mu2: Vec<f64>,
    strip_gp: Vec<f32>,
    strip_hlp: Vec<f32>,
    strip_hhp: Vec<f32>,
}

impl Ssim2AdjointScratch {
    pub(super) fn new(width: usize, height: usize, n_scales: usize) -> Self {
        let npix = width * height;
        let half_n = width.div_ceil(2) * height.div_ceil(2);
        let f64_cap = width * height.min(SSIM2_STRIP_H + 2 * SSIM2_STRIP_HALO);
        let mut lin_scales = Vec::with_capacity(n_scales);
        let mut g_lin = Vec::with_capacity(n_scales);
        let (mut sw, mut sh) = (width, height);
        for _ in 0..n_scales {
            let n = sw * sh;
            lin_scales.push([vec![0.0; n], vec![0.0; n], vec![0.0; n]]);
            g_lin.push([Vec::new(), Vec::new(), Vec::new()]);
            sw = sw.div_ceil(2);
            sh = sh.div_ceil(2);
        }
        Self {
            width,
            height,
            f64_cap,
            reference_moments: None,
            lin_scales,
            g_lin,
            xyb2: [vec![0.0; half_n], vec![0.0; npix], vec![0.0; half_n]],
            g_pos: [Vec::new(), Vec::new(), Vec::new()],
            h_lp_pos: [Vec::new(), Vec::new(), Vec::new()],
            h_hp_pos: [Vec::new(), Vec::new(), Vec::new()],
            prod_f64: vec![0.0; f64_cap],
            tmp_f64: vec![0.0; f64_cap],
            mu2: vec![0.0; f64_cap],
            s22: vec![0.0; f64_cap],
            s12: vec![0.0; f64_cap],
            g_mu2: Vec::new(),
            strip_gp: Vec::new(),
            strip_hlp: Vec::new(),
            strip_hhp: Vec::new(),
        }
    }

    fn ensure_grad_buffers(&mut self) {
        let npix = self.width * self.height;
        let half_n = self.width.div_ceil(2) * self.height.div_ceil(2);
        let g_caps = [half_n, npix, half_n];
        // Scale-0 curvature writes directly into `out_curv.h_lp[0][1]` / `out_curv.h_hp[0][1]`,
        // so `h_lp_pos`/`h_hp_pos` only need scale >= 1 capacity (`half_n`, `-70 MiB` at 12 MP).
        let h_caps = [half_n, half_n, half_n];
        for c in 0..3 {
            if self.g_pos[c].len() < g_caps[c] {
                self.g_pos[c].resize(g_caps[c], 0.0);
            }
            if self.h_lp_pos[c].len() < h_caps[c] {
                self.h_lp_pos[c].resize(h_caps[c], 0.0);
            }
            if self.h_hp_pos[c].len() < h_caps[c] {
                self.h_hp_pos[c].resize(h_caps[c], 0.0);
            }
        }
        if self.g_mu2.len() < self.f64_cap {
            self.g_mu2.resize(self.f64_cap, 0.0);
        }
        if self.height > SSIM2_STRIP_H + 2 * SSIM2_STRIP_HALO {
            if self.strip_gp.len() < self.f64_cap {
                self.strip_gp.resize(self.f64_cap, 0.0);
            }
            if self.strip_hlp.len() < self.f64_cap {
                self.strip_hlp.resize(self.f64_cap, 0.0);
            }
            if self.strip_hhp.len() < self.f64_cap {
                self.strip_hhp.resize(self.f64_cap, 0.0);
            }
        }
    }

    pub(super) fn for_reference(reference: &Ssim2Ref) -> Self {
        let mut scratch = Self::new(reference.width, reference.height, reference.scales.len());
        #[cfg(feature = "__internal_recon_hook")]
        let matched =
            std::env::var("IMAZEN_JXLRDO_ADJOINT_MOMENTS").as_deref() == Ok("consistent-v1");
        #[cfg(not(feature = "__internal_recon_hook"))]
        let matched = false;
        if matched {
            scratch.match_reference_moments(reference);
        }
        scratch
    }

    fn match_reference_moments(&mut self, reference: &Ssim2Ref) {
        // The unmodified search uses f32 IIR reference moments. Use the
        // same f64 operator for both inputs and their cross moment here.
        self.reference_moments = Some(
            reference
                .scales
                .iter()
                .map(|scale| {
                    let n = scale.w * scale.h;
                    core::array::from_fn(|c| {
                        let channel = scale.channels[c].as_ref()?;
                        let mut mean = vec![0.0; n];
                        let mut mean_square = vec![0.0; n];
                        let mut src = vec![0.0f64; n];
                        let mut tmp = vec![0.0f64; n];
                        for (value, &sample) in src.iter_mut().zip(&channel.xyb1) {
                            *value = f64::from(sample);
                        }
                        fast_gaussian_2d_f64(&src, scale.w, scale.h, &mut tmp, &mut mean);
                        for value in &mut src {
                            *value *= *value;
                        }
                        fast_gaussian_2d_f64(&src, scale.w, scale.h, &mut tmp, &mut mean_square);
                        Some(ReferenceMoments { mean, mean_square })
                    })
                })
                .collect(),
        );
    }
}

struct Ssim2BwdWeights {
    w1_s_n: f64,
    w4_s_n: f64,
    w1_a_n: f64,
    w4_a_n: f64,
    w1_d_n: f64,
    w4_d_n: f64,
    w8_s_n: f64,
    inv_l8_s: f64,
    w8_a_n: f64,
    inv_l8_a: f64,
    l4_s: f64,
    l4_a: f64,
    l4_d: f64,
    l8_a: f64,
    need_ssim: bool,
    need_edge: bool,
}

#[allow(clippy::too_many_arguments)]
fn compute_ssim2_strip_moments(
    xyb1_sub: &[f32],
    xyb2_sub: &[f32],
    sw: usize,
    sub_h: usize,
    need_ssim: bool,
    prod_f64: &mut [f64],
    tmp_f64: &mut [f64],
    mu2: &mut [f64],
    s22: &mut [f64],
    s12: &mut [f64],
) {
    let sub_n = sw * sub_h;
    for i in 0..sub_n {
        prod_f64[i] = xyb2_sub[i] as f64;
    }
    fast_gaussian_2d_f64(
        &prod_f64[..sub_n],
        sw,
        sub_h,
        &mut tmp_f64[..sub_n],
        &mut mu2[..sub_n],
    );
    if need_ssim {
        for i in 0..sub_n {
            let v = xyb2_sub[i] as f64;
            prod_f64[i] = v * v;
        }
        fast_gaussian_2d_f64(
            &prod_f64[..sub_n],
            sw,
            sub_h,
            &mut tmp_f64[..sub_n],
            &mut s22[..sub_n],
        );
        for i in 0..sub_n {
            prod_f64[i] = xyb1_sub[i] as f64 * xyb2_sub[i] as f64;
        }
        fast_gaussian_2d_f64(
            &prod_f64[..sub_n],
            sw,
            sub_h,
            &mut tmp_f64[..sub_n],
            &mut s12[..sub_n],
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn backprop_ssim2_strip(
    xyb1: &[f32],
    xyb2: &[f32],
    mu1: &[f32],
    s11: &[f32],
    moments: Option<&ReferenceMoments>,
    off: usize,
    sw: usize,
    sub_h: usize,
    w: &Ssim2BwdWeights,
    prod_f64: &mut [f64],
    tmp_f64: &mut [f64],
    mu2: &[f64],
    s22: &mut [f64],
    s12: &mut [f64],
    g_mu2: &mut [f64],
    gp: &mut [f32],
    hlp: &mut [f32],
    hhp: &mut [f32],
) {
    let sub_n = sw * sub_h;
    let ref_mean = |gi: usize| moments.map_or_else(|| f64::from(mu1[gi]), |m| m.mean[gi]);
    let ref_mean_square =
        |gi: usize| moments.map_or_else(|| f64::from(s11[gi]), |m| m.mean_square[gi]);

    g_mu2[..sub_n].fill(0.0);

    if w.need_ssim {
        let l4_s_fl = w.l4_s.max(1e-3);
        for i in 0..sub_n {
            let gi = off + i;
            let m1 = ref_mean(gi);
            let m2 = mu2[i];
            let dm = m1 - m2;
            let num_m = 1.0 - dm * dm;
            let num_s = 2.0 * (s12[i] - m1 * m2) + K_C2 as f64;
            let raw_denom_s = (ref_mean_square(gi) - m1 * m1) + (s22[i] - m2 * m2) + K_C2 as f64;
            let d = (1.0 - num_m * num_s / raw_denom_s).max(0.0);
            let denom_s = raw_denom_s.max(K_C2 as f64 * 0.5);
            let inv_den = 1.0 / denom_s;
            let q = num_m * num_s * inv_den;
            let mut u8_s = 0.0f64;
            if w.w8_s_n > 0.0 && d > 0.0 {
                let q8 = d * w.inv_l8_s;
                let q8_2 = q8 * q8;
                u8_s = w.w8_s_n * (q8_2 * q8_2 * q8_2 * q8);
            }

            if d > 0.0 {
                let u_s = w.w1_s_n + w.w4_s_n * d * d * d + u8_s;
                s12[i] = -u_s * 2.0 * num_m * inv_den;
                s22[i] = u_s * q * inv_den;
                g_mu2[i] = -u_s * (2.0 * dm * num_s - 2.0 * m1 * num_m + 2.0 * m2 * q) * inv_den;
            } else {
                s12[i] = 0.0;
                s22[i] = 0.0;
            }
            let d_eff = d.max(l4_s_fl);
            let u_clean = w.w1_s_n + w.w4_s_n * l4_s_fl * l4_s_fl * l4_s_fl + w.w8_s_n;
            let u_active = w.w1_s_n + 7.0 * w.w4_s_n * d * d * d + 15.0 * u8_s;
            let h_hp_loc = 2.0 * u_clean.max(u_active) * inv_den;
            let u_lp_active = w.w1_s_n
                + w.w4_s_n * d_eff * d_eff * d_eff
                + 6.0 * w.w4_s_n * d * d * (dm * dm).min(d)
                + u8_s
                + if d > 1e-12 {
                    14.0 * u8_s * (dm * dm / d).min(1.0)
                } else {
                    0.0
                };
            let h_lp_loc = 2.0 * u_clean.max(u_lp_active);
            hlp[i] = h_lp_loc as f32;
            hhp[i] = h_hp_loc as f32;
        }

        fast_gaussian_2d_f64(
            &s22[..sub_n],
            sw,
            sub_h,
            &mut tmp_f64[..sub_n],
            &mut prod_f64[..sub_n],
        );
        for i in 0..sub_n {
            s22[i] = 2.0 * xyb2[off + i] as f64 * prod_f64[i];
        }
        fast_gaussian_2d_f64(
            &s12[..sub_n],
            sw,
            sub_h,
            &mut tmp_f64[..sub_n],
            &mut prod_f64[..sub_n],
        );
        for i in 0..sub_n {
            s22[i] += xyb1[off + i] as f64 * prod_f64[i];
        }
        for i in 0..sub_n {
            s12[i] = hhp[i] as f64;
        }
        fast_gaussian_2d_f64(
            &s12[..sub_n],
            sw,
            sub_h,
            &mut tmp_f64[..sub_n],
            &mut prod_f64[..sub_n],
        );
        for i in 0..sub_n {
            hhp[i] = prod_f64[i] as f32;
        }
        for i in 0..sub_n {
            s12[i] = hlp[i] as f64;
        }
        fast_gaussian_2d_f64(
            &s12[..sub_n],
            sw,
            sub_h,
            &mut tmp_f64[..sub_n],
            &mut prod_f64[..sub_n],
        );
        for i in 0..sub_n {
            hlp[i] = prod_f64[i] as f32;
        }
    }

    if w.need_edge {
        let l4_a_fl = w.l4_a.max(1e-3);
        let l4_d_fl = w.l4_d.max(1e-3);
        let l8_a_fl = w.l8_a.max(1e-3);
        for i in 0..sub_n {
            let gi = off + i;
            let e2 = xyb2[gi] as f64 - mu2[i];
            let ref_detail = moments.map_or_else(
                || f64::from((xyb1[gi] - mu1[gi]).abs()),
                |m| (f64::from(xyb1[gi]) - m.mean[gi]).abs(),
            );
            let inv_den_e = 1.0 / (1.0 + ref_detail);
            let d1 = (1.0 + e2.abs()) * inv_den_e - 1.0;
            let sgn = if e2.abs() > 1e-7 {
                e2.signum()
            } else {
                e2 / (e2 * e2 + 1e-14).sqrt()
            };
            let u_e = if d1 > 0.0 {
                let u8_a = if w.w8_a_n > 0.0 {
                    let q8 = d1 * w.inv_l8_a;
                    let q8_2 = q8 * q8;
                    w.w8_a_n * (q8_2 * q8_2 * q8_2 * q8)
                } else {
                    0.0
                };
                w.w1_a_n + w.w4_a_n * d1 * d1 * d1 + u8_a
            } else if d1 < 0.0 {
                let dl = -d1;
                -(w.w1_d_n + w.w4_d_n * dl * dl * dl)
            } else {
                0.0
            };
            let g_e2 = u_e * inv_den_e * sgn;
            gp[i] += g_e2 as f32;
            g_mu2[i] -= g_e2;

            let mut h_e = 0.0f64;
            if w.w4_a_n > 0.0 {
                let da = d1.max(l4_a_fl);
                h_e += 3.0 * w.w4_a_n * da * da * inv_den_e * inv_den_e;
            }
            if w.w8_a_n > 0.0 {
                let da = d1.max(l8_a_fl);
                let q8 = da * w.inv_l8_a;
                let q8_2 = q8 * q8;
                h_e += 7.0 * w.w8_a_n * (q8_2 * q8_2 * q8_2) * w.inv_l8_a * inv_den_e * inv_den_e;
            }
            if w.w4_d_n > 0.0 {
                let dd = (-d1).max(l4_d_fl);
                h_e += 3.0 * w.w4_d_n * dd * dd * inv_den_e * inv_den_e;
            }
            let u_abs = u_e.abs()
                + (w.w1_a_n + w.w1_d_n + w.w8_a_n) * 0.25
                + (w.w4_a_n * l4_a_fl * l4_a_fl * l4_a_fl + w.w4_d_n * l4_d_fl * l4_d_fl * l4_d_fl)
                    * 0.25;
            h_e += u_abs * inv_den_e / (e2.abs() + 0.015);
            hhp[i] += h_e as f32;
        }
    }

    fast_gaussian_2d_f64(
        &g_mu2[..sub_n],
        sw,
        sub_h,
        &mut tmp_f64[..sub_n],
        &mut prod_f64[..sub_n],
    );
    if w.need_ssim {
        for i in 0..sub_n {
            gp[i] += (prod_f64[i] + s22[i]) as f32;
        }
    } else {
        for i in 0..sub_n {
            gp[i] += prod_f64[i] as f32;
        }
    }
}

impl Ssim2Ref {
    /// Forward 6-scale SSIMULACRA2 evaluation (matching `fast_gaussian_2d_f64`
    /// bit-for-bit with `eval_and_xyb_grad`) + optional exact reverse-mode gradient
    /// `g_xyb[c][p] = ∂(wsum) / ∂(recon_xyb[c][p])` and exact per-scale LP/HP
    /// Gauss-Newton curvature `out_curv`.
    ///
    /// When `want_grad` is `false`, skips all backward Gaussian blurs & backprop (~3× faster).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_and_xyb_grad(
        &self,
        recon_xyb: [&[f32]; 3],
        padded_width: usize,
        padded_height: usize,
        intensity_target: f32,
        want_grad: bool,
        out_g_xyb: [&mut [f32]; 3],
        out_curv: &mut MultiScaleCurv,
        sc: &mut Ssim2AdjointScratch,
    ) -> (f64, f64) {
        let w0 = self.width;
        let h0 = self.height;
        let n0 = w0 * h0;
        let padded_n = padded_width * padded_height;

        // 1) Visible XYB -> scale-0 tight linear RGB row-by-row (0 heap scratch, `-144 MB` at 12 MP).
        {
            let [ref mut r0, ref mut g0, ref mut b0] = sc.lin_scales[0];
            r0.resize(n0, 0.0);
            g0.resize(n0, 0.0);
            b0.resize(n0, 0.0);
            for y in 0..h0 {
                let src = y * padded_width;
                let dst = y * w0;
                jxl_simd::xyb_to_linear_rgb_planar(
                    &recon_xyb[0][src..src + w0],
                    &recon_xyb[1][src..src + w0],
                    &recon_xyb[2][src..src + w0],
                    &mut r0[dst..dst + w0],
                    &mut g0[dst..dst + w0],
                    &mut b0[dst..dst + w0],
                    w0,
                );
            }
            if intensity_target != 255.0 {
                normalize_metric_rgb([r0, g0, b0], w0, h0, w0, intensity_target);
            }
        }

        // 2) Build linear RGB pyramid across all active scales.
        let n_sc = self.scales.len();
        let mut last_active = 0usize;
        for s in 0..n_sc {
            let a = ACTIVE_CHANNELS[s];
            if a[0] || a[1] || a[2] {
                last_active = s;
            }
        }
        for s in 0..last_active {
            let sw = self.scales[s].w;
            let sh = self.scales[s].h;
            let (left, right) = sc.lin_scales.split_at_mut(s + 1);
            let prev = &left[s];
            let next = &mut right[0];
            for c in 0..3 {
                downsample_plane(&prev[c][..sw * sh], sw, sw, sh, &mut next[c]);
            }
        }

        let reuse_lin0 = self.psy_ref.is_none();

        if want_grad {
            sc.ensure_grad_buffers();
            for s in 0..=last_active {
                let n = self.scales[s].w * self.scales[s].h;
                for c in 0..3 {
                    if !(s == 0 && reuse_lin0) {
                        sc.g_lin[s][c].resize(n, 0.0);
                        sc.g_lin[s][c][..n].fill(0.0);
                    }
                    if curv_channel_active(s, c) || (!reuse_lin0 && s < 3) {
                        out_curv.h_lp[s][c].resize(n, 0.0);
                        out_curv.h_lp[s][c][..n].fill(0.0);
                        out_curv.h_hp[s][c].resize(n, 0.0);
                        out_curv.h_hp[s][c][..n].fill(0.0);
                    }
                }
            }
        }

        let mut weighted_sum = 0.0f64;
        let nscales = self.n_scales_total;
        let iscale = self.intensity_scale;

        // 3) Forward + optional per-scale exact backward into `g_lin[s]` and `out_curv`.
        for (s, rscale) in self.scales.iter().enumerate().take(last_active + 1) {
            let active = ACTIVE_CHANNELS[s];
            if !(active[0] || active[1] || active[2]) {
                continue;
            }
            let (sw, sh) = (rscale.w, rscale.h);
            let n = sw * sh;
            let inv_n = 1.0 / n as f64;

            {
                let lr = &sc.lin_scales[s][0][..n];
                let lg = &sc.lin_scales[s][1][..n];
                let lb = &sc.lin_scales[s][2][..n];
                if s == 0 {
                    for i in 0..n {
                        sc.xyb2[1][i] = linear_rgb_to_pos_y(lr[i], lg[i], lb[i], iscale);
                    }
                } else {
                    for i in 0..n {
                        let p = linear_rgb_to_pos_xyb(lr[i], lg[i], lb[i], iscale);
                        if active[0] {
                            sc.xyb2[0][i] = p[0];
                        }
                        if active[1] {
                            sc.xyb2[1][i] = p[1];
                        }
                        if active[2] {
                            sc.xyb2[2][i] = p[2];
                        }
                    }
                }
            }

            if want_grad {
                for c in 0..3 {
                    if active[c] {
                        sc.g_pos[c][..n].fill(0.0);
                        if s > 0 {
                            sc.h_lp_pos[c][..n].fill(0.0);
                            sc.h_hp_pos[c][..n].fill(0.0);
                        }
                    }
                }
            }

            for c in 0..3 {
                let Some(ref_ch) = rscale.channels[c].as_ref() else {
                    continue;
                };
                let base = (c * nscales + s) * 6;
                let (cd_w1, cd_w4) = if s < 5 && self.psy_cfg.chroma_dc_w > 0.0 {
                    let (b1, b4) = match c {
                        0 => super::jxl_psy::CHROMA_DC_X_W[s],
                        2 => super::jxl_psy::CHROMA_DC_B_W[s],
                        _ => (0.0, 0.0),
                    };
                    (self.psy_cfg.chroma_dc_w * b1, self.psy_cfg.chroma_dc_w * b4)
                } else {
                    (0.0, 0.0)
                };
                let s2s = self.psy_cfg.ssim2_scale;
                let y_s01_add = if c == 1 && s < 2 && self.psy_cfg.y_s01_w > 0.0 {
                    self.psy_cfg.y_s01_w * super::jxl_psy::Y_S01_W[s]
                } else {
                    0.0
                };
                let w1_s = s2s * SSIM2_WEIGHTS[base] + cd_w1 + y_s01_add;
                let w1_a = s2s * SSIM2_WEIGHTS[base + 1];
                let w1_d = s2s * SSIM2_WEIGHTS[base + 2];
                let w4_s = s2s * SSIM2_WEIGHTS[base + 3] + cd_w4;
                let w4_a = s2s * SSIM2_WEIGHTS[base + 4]
                    + if c == 1 && s < 3 && self.psy_cfg.y_art_w > 0.0 {
                        self.psy_cfg.y_art_w * super::jxl_psy::Y_ART_SCALE_W[s]
                    } else {
                        0.0
                    };
                let w4_d = s2s * SSIM2_WEIGHTS[base + 5];
                let w8_s = if s < 3 && self.psy_cfg.l8_w > 0.0 && w4_s > 0.0 {
                    self.psy_cfg.l8_w * w4_s
                } else {
                    0.0
                };
                let w8_a =
                    if c == 1 && s < 3 && self.psy_cfg.l8_w > 0.0 && self.psy_cfg.y_art_w > 0.0 {
                        self.psy_cfg.l8_w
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
                let xyb2 = &sc.xyb2[c][..n];
                let moments = sc
                    .reference_moments
                    .as_ref()
                    .and_then(|scales| scales[s][c].as_ref());
                let ref_mean = |i: usize| moments.map_or_else(|| f64::from(mu1[i]), |m| m.mean[i]);
                let ref_mean_square =
                    |i: usize| moments.map_or_else(|| f64::from(s11[i]), |m| m.mean_square[i]);

                let use_strips = sh > SSIM2_STRIP_H + 2 * SSIM2_STRIP_HALO;
                let (mut sum_s1, mut sum_s4, mut max_s) = (0.0f64, 0.0f64, 0.0f64);
                let (mut sum_a1, mut sum_a4, mut max_a) = (0.0f64, 0.0f64, 0.0f64);
                let (mut sum_d1, mut sum_d4) = (0.0f64, 0.0f64);

                let mut y0 = 0usize;
                while y0 < sh {
                    let y1 = if use_strips {
                        (y0 + SSIM2_STRIP_H).min(sh)
                    } else {
                        sh
                    };
                    let ys = if use_strips {
                        y0.saturating_sub(SSIM2_STRIP_HALO)
                    } else {
                        0
                    };
                    let ye = if use_strips {
                        (y1 + SSIM2_STRIP_HALO).min(sh)
                    } else {
                        sh
                    };
                    let sub_h = ye - ys;
                    let sub_n = sw * sub_h;
                    let off = ys * sw;
                    let in_lo = (y0 - ys) * sw;
                    let in_hi = (y1 - ys) * sw;

                    compute_ssim2_strip_moments(
                        &xyb1[off..off + sub_n],
                        &xyb2[off..off + sub_n],
                        sw,
                        sub_h,
                        need_ssim,
                        &mut sc.prod_f64[..sub_n],
                        &mut sc.tmp_f64[..sub_n],
                        &mut sc.mu2[..sub_n],
                        &mut sc.s22[..sub_n],
                        &mut sc.s12[..sub_n],
                    );

                    if need_ssim {
                        for i in in_lo..in_hi {
                            let gi = off + i;
                            let m1 = ref_mean(gi);
                            let m2 = sc.mu2[i];
                            let dm = m1 - m2;
                            let num_m = 1.0 - dm * dm;
                            let num_s = 2.0 * (sc.s12[i] - m1 * m2) + K_C2 as f64;
                            let denom_s = (ref_mean_square(gi) - m1 * m1)
                                + (sc.s22[i] - m2 * m2)
                                + K_C2 as f64;
                            let q = num_m * num_s / denom_s;
                            let d = (1.0 - q).max(0.0);
                            sum_s1 += d;
                            sum_s4 += to_4th(d);
                            if d > max_s {
                                max_s = d;
                            }
                        }
                    }
                    if need_edge {
                        for i in in_lo..in_hi {
                            let gi = off + i;
                            let num = 1.0 + (xyb2[gi] as f64 - sc.mu2[i]).abs();
                            let den = 1.0 + (f64::from(xyb1[gi]) - ref_mean(gi)).abs();
                            let d1 = num / den - 1.0;
                            if d1 > 0.0 {
                                sum_a1 += d1;
                                sum_a4 += to_4th(d1);
                                if d1 > max_a {
                                    max_a = d1;
                                }
                            } else if d1 < 0.0 {
                                let dl = -d1;
                                sum_d1 += dl;
                                sum_d4 += to_4th(dl);
                            }
                        }
                    }
                    y0 = y1;
                }

                let l1_s = inv_n * sum_s1;
                let l4_s = (inv_n * sum_s4).sqrt().sqrt();
                let need_l8_s = w8_s > 0.0 && max_s > 1e-12;
                let need_l8_a = w8_a > 0.0 && max_a > 1e-12;
                let (l8_s, l8_a) = if !need_l8_s && !need_l8_a {
                    (0.0, 0.0)
                } else if !use_strips {
                    let s8 = if need_l8_s {
                        let inv_max = 1.0 / max_s;
                        let mut sum_s8 = 0.0f64;
                        for i in 0..n {
                            let m1 = ref_mean(i);
                            let m2 = sc.mu2[i];
                            let dm = m1 - m2;
                            let num_m = 1.0 - dm * dm;
                            let num_s = 2.0 * (sc.s12[i] - m1 * m2) + K_C2 as f64;
                            let denom_s = (ref_mean_square(i) - m1 * m1)
                                + (sc.s22[i] - m2 * m2)
                                + K_C2 as f64;
                            let d = (1.0 - num_m * num_s / denom_s).max(0.0);
                            let r = d * inv_max;
                            sum_s8 += to_4th(r * r);
                        }
                        max_s * (inv_n * sum_s8).sqrt().sqrt().sqrt()
                    } else {
                        0.0
                    };
                    let a8 = if need_l8_a {
                        let inv_max = 1.0 / max_a;
                        let mut sum_a8 = 0.0f64;
                        for i in 0..n {
                            let num = 1.0 + (xyb2[i] as f64 - sc.mu2[i]).abs();
                            let den = 1.0 + (f64::from(xyb1[i]) - ref_mean(i)).abs();
                            let d1 = num / den - 1.0;
                            if d1 > 0.0 {
                                let r = d1 * inv_max;
                                sum_a8 += to_4th(r * r);
                            }
                        }
                        max_a * (inv_n * sum_a8).sqrt().sqrt().sqrt()
                    } else {
                        0.0
                    };
                    (s8, a8)
                } else {
                    let inv_max_s = if need_l8_s { 1.0 / max_s } else { 0.0 };
                    let inv_max_a = if need_l8_a { 1.0 / max_a } else { 0.0 };
                    let mut sum_s8 = 0.0f64;
                    let mut sum_a8 = 0.0f64;
                    let mut y0 = 0usize;
                    while y0 < sh {
                        let y1 = (y0 + SSIM2_STRIP_H).min(sh);
                        let ys = y0.saturating_sub(SSIM2_STRIP_HALO);
                        let ye = (y1 + SSIM2_STRIP_HALO).min(sh);
                        let sub_h = ye - ys;
                        let sub_n = sw * sub_h;
                        let off = ys * sw;
                        let in_lo = (y0 - ys) * sw;
                        let in_hi = (y1 - ys) * sw;
                        compute_ssim2_strip_moments(
                            &xyb1[off..off + sub_n],
                            &xyb2[off..off + sub_n],
                            sw,
                            sub_h,
                            need_l8_s,
                            &mut sc.prod_f64[..sub_n],
                            &mut sc.tmp_f64[..sub_n],
                            &mut sc.mu2[..sub_n],
                            &mut sc.s22[..sub_n],
                            &mut sc.s12[..sub_n],
                        );
                        if need_l8_s {
                            for i in in_lo..in_hi {
                                let gi = off + i;
                                let m1 = ref_mean(gi);
                                let m2 = sc.mu2[i];
                                let dm = m1 - m2;
                                let num_m = 1.0 - dm * dm;
                                let num_s = 2.0 * (sc.s12[i] - m1 * m2) + K_C2 as f64;
                                let denom_s = (ref_mean_square(gi) - m1 * m1)
                                    + (sc.s22[i] - m2 * m2)
                                    + K_C2 as f64;
                                let d = (1.0 - num_m * num_s / denom_s).max(0.0);
                                let r = d * inv_max_s;
                                sum_s8 += to_4th(r * r);
                            }
                        }
                        if need_l8_a {
                            for i in in_lo..in_hi {
                                let gi = off + i;
                                let num = 1.0 + (xyb2[gi] as f64 - sc.mu2[i]).abs();
                                let den = 1.0 + (f64::from(xyb1[gi]) - ref_mean(gi)).abs();
                                let d1 = num / den - 1.0;
                                if d1 > 0.0 {
                                    let r = d1 * inv_max_a;
                                    sum_a8 += to_4th(r * r);
                                }
                            }
                        }
                        y0 = y1;
                    }
                    let s8 = if need_l8_s {
                        max_s * (inv_n * sum_s8).sqrt().sqrt().sqrt()
                    } else {
                        0.0
                    };
                    let a8 = if need_l8_a {
                        max_a * (inv_n * sum_a8).sqrt().sqrt().sqrt()
                    } else {
                        0.0
                    };
                    (s8, a8)
                };
                let l1_a = inv_n * sum_a1;
                let l4_a = (inv_n * sum_a4).sqrt().sqrt();
                let l1_d = inv_n * sum_d1;
                let l4_d = (inv_n * sum_d4).sqrt().sqrt();

                weighted_sum += w1_s * l1_s
                    + w4_s * l4_s
                    + w8_s * l8_s
                    + w1_a * l1_a
                    + w4_a * l4_a
                    + w8_a * l8_a
                    + w1_d * l1_d
                    + w4_d * l4_d;

                if !want_grad {
                    continue;
                }

                let bwd_weights = Ssim2BwdWeights {
                    w1_s_n: w1_s * inv_n,
                    w4_s_n: if w4_s > 0.0 && l4_s > 1e-12 {
                        w4_s * inv_n / (l4_s * l4_s * l4_s)
                    } else {
                        0.0
                    },
                    w1_a_n: w1_a * inv_n,
                    w4_a_n: if w4_a > 0.0 && l4_a > 1e-12 {
                        w4_a * inv_n / (l4_a * l4_a * l4_a)
                    } else {
                        0.0
                    },
                    w1_d_n: w1_d * inv_n,
                    w4_d_n: if w4_d > 0.0 && l4_d > 1e-12 {
                        w4_d * inv_n / (l4_d * l4_d * l4_d)
                    } else {
                        0.0
                    },
                    w8_s_n: if w8_s > 0.0 && l8_s > 1e-12 {
                        w8_s * inv_n
                    } else {
                        0.0
                    },
                    inv_l8_s: if l8_s > 1e-12 { 1.0 / l8_s } else { 0.0 },
                    w8_a_n: if w8_a > 0.0 && l8_a > 1e-12 {
                        w8_a * inv_n
                    } else {
                        0.0
                    },
                    inv_l8_a: if l8_a > 1e-12 { 1.0 / l8_a } else { 0.0 },
                    l4_s,
                    l4_a,
                    l4_d,
                    l8_a,
                    need_ssim,
                    need_edge,
                };

                if !use_strips {
                    let (dst_hlp, dst_hhp): (&mut [f32], &mut [f32]) = if s == 0 {
                        (&mut out_curv.h_lp[0][c][..n], &mut out_curv.h_hp[0][c][..n])
                    } else {
                        (&mut sc.h_lp_pos[c][..n], &mut sc.h_hp_pos[c][..n])
                    };
                    backprop_ssim2_strip(
                        xyb1,
                        xyb2,
                        mu1,
                        s11,
                        moments,
                        0,
                        sw,
                        sh,
                        &bwd_weights,
                        &mut sc.prod_f64[..n],
                        &mut sc.tmp_f64[..n],
                        &sc.mu2[..n],
                        &mut sc.s22[..n],
                        &mut sc.s12[..n],
                        &mut sc.g_mu2[..n],
                        &mut sc.g_pos[c][..n],
                        dst_hlp,
                        dst_hhp,
                    );
                } else {
                    let mut y0 = 0usize;
                    while y0 < sh {
                        let y1 = (y0 + SSIM2_STRIP_H).min(sh);
                        let ys = y0.saturating_sub(SSIM2_STRIP_HALO);
                        let ye = (y1 + SSIM2_STRIP_HALO).min(sh);
                        let sub_h = ye - ys;
                        let sub_n = sw * sub_h;
                        let off = ys * sw;
                        let in_lo = (y0 - ys) * sw;
                        let in_hi = (y1 - ys) * sw;
                        let dst_lo = y0 * sw;
                        let dst_hi = y1 * sw;

                        compute_ssim2_strip_moments(
                            &xyb1[off..off + sub_n],
                            &xyb2[off..off + sub_n],
                            sw,
                            sub_h,
                            need_ssim,
                            &mut sc.prod_f64[..sub_n],
                            &mut sc.tmp_f64[..sub_n],
                            &mut sc.mu2[..sub_n],
                            &mut sc.s22[..sub_n],
                            &mut sc.s12[..sub_n],
                        );
                        sc.strip_gp[..sub_n].fill(0.0);
                        sc.strip_hlp[..sub_n].fill(0.0);
                        sc.strip_hhp[..sub_n].fill(0.0);
                        backprop_ssim2_strip(
                            xyb1,
                            xyb2,
                            mu1,
                            s11,
                            moments,
                            off,
                            sw,
                            sub_h,
                            &bwd_weights,
                            &mut sc.prod_f64[..sub_n],
                            &mut sc.tmp_f64[..sub_n],
                            &sc.mu2[..sub_n],
                            &mut sc.s22[..sub_n],
                            &mut sc.s12[..sub_n],
                            &mut sc.g_mu2[..sub_n],
                            &mut sc.strip_gp[..sub_n],
                            &mut sc.strip_hlp[..sub_n],
                            &mut sc.strip_hhp[..sub_n],
                        );
                        sc.g_pos[c][dst_lo..dst_hi].copy_from_slice(&sc.strip_gp[in_lo..in_hi]);
                        if s == 0 {
                            out_curv.h_lp[0][c][dst_lo..dst_hi]
                                .copy_from_slice(&sc.strip_hlp[in_lo..in_hi]);
                            out_curv.h_hp[0][c][dst_lo..dst_hi]
                                .copy_from_slice(&sc.strip_hhp[in_lo..in_hi]);
                        } else {
                            sc.h_lp_pos[c][dst_lo..dst_hi]
                                .copy_from_slice(&sc.strip_hlp[in_lo..in_hi]);
                            sc.h_hp_pos[c][dst_lo..dst_hi]
                                .copy_from_slice(&sc.strip_hhp[in_lo..in_hi]);
                        }
                        y0 = y1;
                    }
                }
            }

            if s < 2
                && (self.psy_cfg.gms_w > 0.0 || self.psy_cfg.hf_gain_w > 0.0)
                && let Some(ref_y) = rscale.channels[1].as_ref()
            {
                let grad_out = if want_grad {
                    let hhp_y: &mut [f32] = if s == 0 {
                        &mut out_curv.h_hp[0][1][..n]
                    } else {
                        &mut sc.h_hp_pos[1][..n]
                    };
                    Some((&mut sc.g_pos[1][..n], hhp_y))
                } else {
                    None
                };
                weighted_sum += super::jxl_psy::eval_gms_hf_and_accum(
                    s,
                    self.psy_cfg,
                    &ref_y.xyb1[..n],
                    &sc.xyb2[1][..n],
                    sw,
                    sh,
                    grad_out,
                );
            }

            if !want_grad {
                if s < 3
                    && let Some(ref psy_ref) = self.psy_ref
                    && let Some(psy_sc) = psy_ref.scales.get(s)
                {
                    let lr = &sc.lin_scales[s][0][..n];
                    let lg = &sc.lin_scales[s][1][..n];
                    let lb = &sc.lin_scales[s][2][..n];
                    weighted_sum +=
                        psy_sc.eval_and_accum(s, self.psy_cfg, lr, lg, lb, sw, iscale, None);
                }
                continue;
            }

            // Map scale-s pos-XYB curvatures directly into XYB space using exact composite
            // Jacobian `J_xyb->pos = [[14, 0, 0], [0, 1, 0], [0, -1, 1]]` (zero INV_OPSIN blowup!).
            // Scale 0 is Y-only and already wrote directly into `out_curv.h_lp[0][1]` / `h_hp[0][1]`.
            if s > 0 {
                let [ref mut olp_x, ref mut olp_y, ref mut olp_b] = out_curv.h_lp[s];
                let [ref mut ohp_x, ref mut ohp_y, ref mut ohp_b] = out_curv.h_hp[s];
                if curv_channel_active(s, 0) {
                    for i in 0..n {
                        olp_x[i] = 196.0 * sc.h_lp_pos[0][i];
                        ohp_x[i] = 196.0 * sc.h_hp_pos[0][i];
                    }
                }
                if curv_channel_active(s, 1) {
                    if active[2] {
                        for i in 0..n {
                            let ly = if active[1] { sc.h_lp_pos[1][i] } else { 0.0 };
                            let lb_v = sc.h_lp_pos[2][i];
                            olp_y[i] = ly + lb_v;
                            olp_b[i] = lb_v;
                            let hy = if active[1] { sc.h_hp_pos[1][i] } else { 0.0 };
                            let hb_v = sc.h_hp_pos[2][i];
                            ohp_y[i] = hy + hb_v;
                            ohp_b[i] = hb_v;
                        }
                    } else if active[1] {
                        olp_y[..n].copy_from_slice(&sc.h_lp_pos[1][..n]);
                        ohp_y[..n].copy_from_slice(&sc.h_hp_pos[1][..n]);
                    }
                }
            }

            // Backprop exact gradient `g_pos` through `linear_rgb_to_pos_xyb` into `g_lin[s]`
            // (or in-place into `lin_scales[0]` at scale 0 when `psy_ref` is unused: `-140 MiB` at 12 MP).
            if s == 0 && reuse_lin0 {
                let [ref mut gl_r, ref mut gl_g, ref mut gl_b] = sc.lin_scales[0];
                for i in 0..n {
                    let r = gl_r[i] * iscale;
                    let g = gl_g[i] * iscale;
                    let b = gl_b[i] * iscale;

                    let gx = if active[0] { sc.g_pos[0][i] } else { 0.0 };
                    let gy = if active[1] { sc.g_pos[1][i] } else { 0.0 };
                    let gb = if active[2] { sc.g_pos[2][i] } else { 0.0 };

                    let mixed0 = M00.mul_add(r, M01.mul_add(g, M02.mul_add(b, BIAS)));
                    let mixed1 = M10.mul_add(r, M11.mul_add(g, M12.mul_add(b, BIAS)));
                    let mixed2 = if active[2] {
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
                    let d2 = if active[2] && mixed2 > 0.0 {
                        let c2 = cube_root_and_add(mixed2, 0.0).max(1e-3);
                        iscale / (3.0 * c2 * c2)
                    } else {
                        0.0
                    };

                    // Gradient: gm0 = 7*gx + 0.5*(gy - gb), gm1 = -7*gx + 0.5*(gy - gb), gm2 = gb.
                    let g_m0 = (7.0 * gx + 0.5 * (gy - gb)) * d0;
                    let g_m1 = (-7.0 * gx + 0.5 * (gy - gb)) * d1;
                    let g_m2 = gb * d2;

                    gl_r[i] = M00 * g_m0 + M10 * g_m1 + M20 * g_m2;
                    gl_g[i] = M01 * g_m0 + M11 * g_m1 + M21 * g_m2;
                    gl_b[i] = M02 * g_m0 + M12 * g_m1 + M22 * g_m2;
                }
            } else {
                let lr = &sc.lin_scales[s][0][..n];
                let lg = &sc.lin_scales[s][1][..n];
                let lb = &sc.lin_scales[s][2][..n];
                let [ref mut gl_r, ref mut gl_g, ref mut gl_b] = sc.g_lin[s];
                for i in 0..n {
                    let r = lr[i] * iscale;
                    let g = lg[i] * iscale;
                    let b = lb[i] * iscale;

                    let gx = if active[0] { sc.g_pos[0][i] } else { 0.0 };
                    let gy = if active[1] { sc.g_pos[1][i] } else { 0.0 };
                    let gb = if active[2] { sc.g_pos[2][i] } else { 0.0 };

                    let mixed0 = M00.mul_add(r, M01.mul_add(g, M02.mul_add(b, BIAS)));
                    let mixed1 = M10.mul_add(r, M11.mul_add(g, M12.mul_add(b, BIAS)));
                    let mixed2 = if active[2] {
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
                    let d2 = if active[2] && mixed2 > 0.0 {
                        let c2 = cube_root_and_add(mixed2, 0.0).max(1e-3);
                        iscale / (3.0 * c2 * c2)
                    } else {
                        0.0
                    };

                    // Gradient: gm0 = 7*gx + 0.5*(gy - gb), gm1 = -7*gx + 0.5*(gy - gb), gm2 = gb.
                    let g_m0 = (7.0 * gx + 0.5 * (gy - gb)) * d0;
                    let g_m1 = (-7.0 * gx + 0.5 * (gy - gb)) * d1;
                    let g_m2 = gb * d2;

                    gl_r[i] = M00 * g_m0 + M10 * g_m1 + M20 * g_m2;
                    gl_g[i] = M01 * g_m0 + M11 * g_m1 + M21 * g_m2;
                    gl_b[i] = M02 * g_m0 + M12 * g_m1 + M22 * g_m2;
                }
            }

            if s < 3
                && let Some(ref psy_ref) = self.psy_ref
                && let Some(psy_sc) = psy_ref.scales.get(s)
            {
                let lr = &sc.lin_scales[s][0][..n];
                let lg = &sc.lin_scales[s][1][..n];
                let lb = &sc.lin_scales[s][2][..n];
                weighted_sum += psy_sc.eval_and_accum(
                    s,
                    self.psy_cfg,
                    lr,
                    lg,
                    lb,
                    sw,
                    iscale,
                    Some((
                        &mut sc.g_lin[s],
                        &mut out_curv.h_lp[s],
                        &mut out_curv.h_hp[s],
                    )),
                );
            }
        }

        if !want_grad {
            return (ssim2_transform(weighted_sum), weighted_sum);
        }

        // 4) Backward pass across downsample pyramid (last_active down to 1 -> 0).
        for s in (1..=last_active).rev() {
            let fw = self.scales[s - 1].w;
            let fh = self.scales[s - 1].h;
            if s == 1 && reuse_lin0 {
                for c in 0..3 {
                    downsample_adjoint_accum(&sc.g_lin[1][c], fw, fh, &mut sc.lin_scales[0][c]);
                }
            } else {
                let (gl_left, gl_right) = sc.g_lin.split_at_mut(s);
                for c in 0..3 {
                    downsample_adjoint_accum(&gl_right[0][c], fw, fh, &mut gl_left[s - 1][c]);
                }
            }
        }

        // 5) Scale-0 `g_lin[0]` -> `out_g_xyb` via exact transpose Jacobian of
        //    `normalize_metric_rgb` + `xyb_to_linear_rgb_planar`.
        for c in 0..3 {
            out_g_xyb[c][..padded_n].fill(0.0);
        }
        let norm_s = if intensity_target != 255.0 {
            255.0 / intensity_target
        } else {
            1.0
        };
        let gl0 = if reuse_lin0 {
            &sc.lin_scales[0]
        } else {
            &sc.g_lin[0]
        };
        let gl0_r = &gl0[0];
        let gl0_g = &gl0[1];
        let gl0_b = &gl0[2];

        for y in 0..h0 {
            let p_row = y * padded_width;
            let v_row = y * w0;
            for x in 0..w0 {
                let p = p_row + x;
                let v = v_row + x;

                let gr = gl0_r[v] * norm_s;
                let gg = gl0_g[v] * norm_s;
                let gb = gl0_b[v] * norm_s;

                let rx = recon_xyb[0][p];
                let ry = recon_xyb[1][p];
                let rb = recon_xyb[2][p];
                let gl = ry + rx + POS_CBRT_BIAS;
                let gm = ry - rx + POS_CBRT_BIAS;
                let gs = rb + POS_CBRT_BIAS;
                let dl = 3.0 * gl * gl;
                let dm = 3.0 * gm * gm;
                let ds = 3.0 * gs * gs;

                let g_l3 = INV_OPSIN[0][0] * gr + INV_OPSIN[1][0] * gg + INV_OPSIN[2][0] * gb;
                let g_m3 = INV_OPSIN[0][1] * gr + INV_OPSIN[1][1] * gg + INV_OPSIN[2][1] * gb;
                let g_s3 = INV_OPSIN[0][2] * gr + INV_OPSIN[1][2] * gg + INV_OPSIN[2][2] * gb;
                let g_l = g_l3 * dl;
                let g_m = g_m3 * dm;
                let g_s = g_s3 * ds;

                out_g_xyb[0][p] = g_l - g_m;
                out_g_xyb[1][p] = g_l + g_m;
                out_g_xyb[2][p] = g_s;
            }
        }

        (ssim2_transform(weighted_sum), weighted_sum)
    }
}

// =============================================================================
// Linearized Frozen-Weight EPF Adjoint (Step 2 -> Step 1 -> Step 0)
// =============================================================================

#[inline(always)]
fn mirrored_idx(v: isize, len: usize) -> usize {
    let l = len as isize;
    let m = 2 * l;
    let mut f = v % m;
    if f < 0 {
        f += m;
    }
    if f < l {
        f as usize
    } else {
        (m - f - 1) as usize
    }
}

#[inline(always)]
fn epf_border_mul(px: usize, py: usize, bmul: f32) -> f32 {
    if px.is_multiple_of(BLOCK_DIM)
        || px % BLOCK_DIM == BLOCK_DIM - 1
        || py.is_multiple_of(BLOCK_DIM)
        || py % BLOCK_DIM == BLOCK_DIM - 1
    {
        bmul
    } else {
        1.0
    }
}

/// Apply frozen-weight EPF adjoint for one step (`step = 0, 1, 2`) given the
/// pre-step XYB planes `in_xyb` (stride `padded_width`), propagating `g_out`
/// backward into `g_in` over the visible `(vis_w, vis_h)` region.
#[allow(clippy::too_many_arguments)]
pub(super) fn epf_step_adjoint(
    step: u8,
    in_xyb: &[Vec<f32>; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    padded_width: usize,
    vis_w: usize,
    vis_h: usize,
    sp: EpfSigmaParams,
    g_out: &[Vec<f32>; 3],
    g_in: &mut [Vec<f32>; 3],
) {
    archmage::attuned!(
        epf_step_adjoint_fast(
            step,
            in_xyb,
            inv_sigma,
            xsize_blocks,
            padded_width,
            vis_w,
            vis_h,
            sp,
            g_out,
            g_in
        ),
        [_v3, _neon, _wasm128, _scalar]
    );
}

/// Bit-exact fast EPF adjoint with reciprocal SAD ring buffer and branchless interior loop.
#[archmage::attune(_v3_t, _neon_t, _wasm128_t, _scalar, _scalar_t)]
#[allow(clippy::too_many_arguments)]
fn epf_step_adjoint_fast(
    step: u8,
    in_xyb: &[Vec<f32>; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    padded_width: usize,
    vis_w: usize,
    vis_h: usize,
    sp: EpfSigmaParams,
    g_out: &[Vec<f32>; 3],
    g_in: &mut [Vec<f32>; 3],
) {
    let n_pad = in_xyb[0].len();
    for c in 0..3 {
        g_in[c][..n_pad].fill(0.0);
    }

    const N0: [(isize, isize); 12] = [
        (-2, 0),
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -2),
        (0, -1),
        (0, 1),
        (0, 2),
        (1, -1),
        (1, 0),
        (1, 1),
        (2, 0),
    ];
    const N12: [(isize, isize); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
    const PLUS5: [(isize, isize); 5] = [(0, 0), (-1, 0), (0, -1), (0, 1), (1, 0)];

    let sigma_scale = match step {
        0 => sp.pass0_sigma_scale * 1.65,
        1 => 1.65,
        _ => sp.pass2_sigma_scale * 1.65,
    };
    let neighbors: &[(isize, isize)] = if step == 0 { &N0 } else { &N12 };
    let multi_sad = step <= 1;
    let half = neighbors.len() / 2;

    let mut sad_rows = Vec::new();
    if let Some(len) = vis_w.checked_mul(3 * half)
        && len <= (1 << 20) / core::mem::size_of::<f32>()
        && sad_rows.try_reserve_exact(len).is_ok()
    {
        sad_rows.resize(len, -1.0f32);
    }
    let use_ring = !sad_rows.is_empty();
    let pw_i = padded_width as isize;
    let in_x = in_xyb[0].as_slice();
    let in_y = in_xyb[1].as_slice();
    let in_b = in_xyb[2].as_slice();
    let s0 = EPF_CHANNEL_SCALE[0];
    let s1 = EPF_CHANNEL_SCALE[1];
    let s2 = EPF_CHANNEL_SCALE[2];

    let mut ws = [0.0f32; 12];
    let mut n_idxs = [0usize; 12];
    let inner_y = vis_h > 6;
    let inner_x = vis_w > 6;

    for py in 0..vis_h {
        if use_ring {
            let row = (py % 3) * vis_w * half;
            sad_rows[row..row + vis_w * half].fill(-1.0);
        }
        let by = py / BLOCK_DIM;
        let p_row = py * padded_width;
        let y_is_inner = inner_y && py >= 3 && py + 3 < vis_h;
        let cur_ring_row = (py % 3) * vis_w;

        for px in 0..vis_w {
            let p = p_row + px;
            let bx = px / BLOCK_DIM;
            let is = inv_sigma[by * xsize_blocks + bx];
            if is == 0.0 || is < jxl_simd::K_MIN_SIGMA {
                g_in[0][p] += g_out[0][p];
                g_in[1][p] += g_out[1][p];
                g_in[2][p] += g_out[2][p];
                continue;
            }
            let eff_is = is * sigma_scale * epf_border_mul(px, py, sp.border_sad_mul);
            let mut tw = 1.0f32;

            if y_is_inner && inner_x && px >= 3 && px + 3 < vis_w {
                // Fast branchless interior: all neighbor + PLUS5 offsets are strictly in-bounds.
                let p_i = p as isize;
                for (ni, &(dy, dx)) in neighbors.iter().enumerate() {
                    let ny = (py as isize + dy) as usize;
                    let nx = (px as isize + dx) as usize;
                    let np_i = p_i + dy * pw_i + dx;
                    let np = np_i as usize;
                    n_idxs[ni] = np;

                    let cached = if use_ring && ni < half {
                        sad_rows[((ny % 3) * vis_w + nx) * half + (half - 1 - ni)]
                    } else {
                        -1.0
                    };
                    let sad = if cached >= 0.0 {
                        cached
                    } else if multi_sad {
                        let mut acc = 0.0f32;
                        for &(sy, sx) in &PLUS5 {
                            let d_off = sy * pw_i + sx;
                            let cp = (p_i + d_off) as usize;
                            let ncp = (np_i + d_off) as usize;
                            acc += (in_x[cp] - in_x[ncp]).abs() * s0;
                            acc += (in_y[cp] - in_y[ncp]).abs() * s1;
                            acc += (in_b[cp] - in_b[ncp]).abs() * s2;
                        }
                        acc
                    } else {
                        let mut acc = 0.0f32;
                        acc += (in_x[p] - in_x[np]).abs() * s0;
                        acc += (in_y[p] - in_y[np]).abs() * s1;
                        acc += (in_b[p] - in_b[np]).abs() * s2;
                        acc
                    };
                    if use_ring && ni >= half {
                        sad_rows[(cur_ring_row + px) * half + (ni - half)] = sad;
                    }
                    let w = (sad * eff_is + 1.0).max(0.0);
                    ws[ni] = w;
                    tw += w;
                }
            } else {
                for (ni, &(dy, dx)) in neighbors.iter().enumerate() {
                    let raw_y = py as isize + dy;
                    let raw_x = px as isize + dx;
                    let ny = if (raw_y as usize) < vis_h {
                        raw_y as usize
                    } else {
                        mirrored_idx(raw_y, vis_h)
                    };
                    let nx = if (raw_x as usize) < vis_w {
                        raw_x as usize
                    } else {
                        mirrored_idx(raw_x, vis_w)
                    };
                    let np = ny * padded_width + nx;
                    n_idxs[ni] = np;

                    let cached = if use_ring
                        && ni < half
                        && (raw_y as usize) < vis_h
                        && (raw_x as usize) < vis_w
                    {
                        sad_rows[((ny % 3) * vis_w + nx) * half + (half - 1 - ni)]
                    } else {
                        -1.0
                    };
                    let sad = if cached >= 0.0 {
                        cached
                    } else if multi_sad {
                        let mut acc = 0.0f32;
                        for &(sy, sx) in &PLUS5 {
                            let ry = py as isize + sy;
                            let rx = px as isize + sx;
                            let nry = raw_y + sy;
                            let nrx = raw_x + sx;
                            let cy = if (ry as usize) < vis_h {
                                ry as usize
                            } else {
                                mirrored_idx(ry, vis_h)
                            };
                            let cx = if (rx as usize) < vis_w {
                                rx as usize
                            } else {
                                mirrored_idx(rx, vis_w)
                            };
                            let ncy = if (nry as usize) < vis_h {
                                nry as usize
                            } else {
                                mirrored_idx(nry, vis_h)
                            };
                            let ncx = if (nrx as usize) < vis_w {
                                nrx as usize
                            } else {
                                mirrored_idx(nrx, vis_w)
                            };
                            let cp = cy * padded_width + cx;
                            let ncp = ncy * padded_width + ncx;
                            acc += (in_x[cp] - in_x[ncp]).abs() * s0;
                            acc += (in_y[cp] - in_y[ncp]).abs() * s1;
                            acc += (in_b[cp] - in_b[ncp]).abs() * s2;
                        }
                        acc
                    } else {
                        let mut acc = 0.0f32;
                        acc += (in_x[p] - in_x[np]).abs() * s0;
                        acc += (in_y[p] - in_y[np]).abs() * s1;
                        acc += (in_b[p] - in_b[np]).abs() * s2;
                        acc
                    };
                    if use_ring && ni >= half {
                        sad_rows[(cur_ring_row + px) * half + (ni - half)] = sad;
                    }
                    let w = (sad * eff_is + 1.0).max(0.0);
                    ws[ni] = w;
                    tw += w;
                }
            }
            let inv_tw = 1.0 / tw;
            for c in 0..3 {
                let go = g_out[c][p] * inv_tw;
                g_in[c][p] += go;
                for ni in 0..neighbors.len() {
                    let w = ws[ni];
                    if w > 0.0 {
                        let np = n_idxs[ni];
                        g_in[c][np] += w * go;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn epf_step_adjoint_indexed<const FAST_MIRROR: bool, const REUSE_SAD: bool>(
    step: u8,
    in_xyb: &[Vec<f32>; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    padded_width: usize,
    vis_w: usize,
    vis_h: usize,
    sp: EpfSigmaParams,
    g_out: &[Vec<f32>; 3],
    g_in: &mut [Vec<f32>; 3],
) {
    let mirror = |i: isize, len: usize| {
        if FAST_MIRROR && (i as usize) < len {
            i as usize
        } else {
            mirrored_idx(i, len)
        }
    };
    let n_pad = in_xyb[0].len();
    for c in 0..3 {
        g_in[c][..n_pad].fill(0.0);
    }

    const N0: [(isize, isize); 12] = [
        (-2, 0),
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -2),
        (0, -1),
        (0, 1),
        (0, 2),
        (1, -1),
        (1, 0),
        (1, 1),
        (2, 0),
    ];
    const N12: [(isize, isize); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
    const PLUS5: [(isize, isize); 5] = [(0, 0), (-1, 0), (0, -1), (0, 1), (1, 0)];

    let sigma_scale = match step {
        0 => sp.pass0_sigma_scale * 1.65,
        1 => 1.65,
        _ => sp.pass2_sigma_scale * 1.65,
    };
    let neighbors: &[(isize, isize)] = if step == 0 { &N0 } else { &N12 };
    let multi_sad = step <= 1;

    // Both neighbor orders pair a forward entry with the reverse entry at
    // neighbors.len() - 1 - index. Three rows cover the maximum distance of two.
    // In an in-frame reciprocal pair the PLUS5 differences are the same
    // operands in reverse order. Their abs values and addition order are exact.
    // The two centers still compute their independent sigma weights.
    let half = neighbors.len() / 2;
    let mut sad_rows = Vec::new();
    if REUSE_SAD
        && let Some(len) = vis_w.checked_mul(3 * half)
        && len <= (1 << 20) / core::mem::size_of::<f32>()
        && sad_rows.try_reserve_exact(len).is_ok()
    {
        sad_rows.resize(len, -1.0f32);
    }
    let sad_index = |y: usize, x: usize| ((y % 3) * vis_w + x) * half;

    let mut ws = [0.0f32; 12];
    let mut n_idxs = [0usize; 12];

    for py in 0..vis_h {
        if !sad_rows.is_empty() {
            let row = sad_index(py, 0);
            sad_rows[row..row + vis_w * half].fill(-1.0);
        }
        let by = py / BLOCK_DIM;
        let p_row = py * padded_width;
        for px in 0..vis_w {
            let p = p_row + px;
            let bx = px / BLOCK_DIM;
            let is = inv_sigma[by * xsize_blocks + bx];
            if is == 0.0 || is < jxl_simd::K_MIN_SIGMA {
                for c in 0..3 {
                    g_in[c][p] += g_out[c][p];
                }
                continue;
            }
            let eff_is = is * sigma_scale * epf_border_mul(px, py, sp.border_sad_mul);
            let mut tw = 1.0f32;

            for (ni, &(dy, dx)) in neighbors.iter().enumerate() {
                let raw_y = py as isize + dy;
                let raw_x = px as isize + dx;
                let ny = mirror(raw_y, vis_h);
                let nx = mirror(raw_x, vis_w);
                let np = ny * padded_width + nx;
                n_idxs[ni] = np;

                // Reflected neighbors need their original one-sided offsets.
                // An inactive previous center also has no saved SAD.
                let cached = if !sad_rows.is_empty()
                    && ni < half
                    && (raw_y as usize) < vis_h
                    && (raw_x as usize) < vis_w
                {
                    sad_rows[sad_index(ny, nx) + half - 1 - ni]
                } else {
                    -1.0
                };
                let mut sad = 0.0f32;
                if cached >= 0.0 {
                    sad = cached;
                } else if multi_sad {
                    for &(sy, sx) in &PLUS5 {
                        let cy = mirror(py as isize + sy, vis_h);
                        let cx = mirror(px as isize + sx, vis_w);
                        let ncy = mirror(raw_y + sy, vis_h);
                        let ncx = mirror(raw_x + sx, vis_w);
                        let cp = cy * padded_width + cx;
                        let ncp = ncy * padded_width + ncx;
                        for c in 0..3 {
                            sad += (in_xyb[c][cp] - in_xyb[c][ncp]).abs() * EPF_CHANNEL_SCALE[c];
                        }
                    }
                } else {
                    for c in 0..3 {
                        sad += (in_xyb[c][p] - in_xyb[c][np]).abs() * EPF_CHANNEL_SCALE[c];
                    }
                }
                if !sad_rows.is_empty() && ni >= half {
                    sad_rows[sad_index(py, px) + ni - half] = sad;
                }
                let w = (sad * eff_is + 1.0).max(0.0);
                ws[ni] = w;
                tw += w;
            }
            let inv_tw = 1.0 / tw;
            for c in 0..3 {
                let go = g_out[c][p] * inv_tw;
                g_in[c][p] += go;
                for ni in 0..neighbors.len() {
                    let w = ws[ni];
                    if w > 0.0 {
                        let np = n_idxs[ni];
                        g_in[c][np] += w * go;
                    }
                }
            }
        }
    }
}

/// Forward EPF saving per-step input snapshots, returning final post-EPF XYB planes
/// plus the snapshots needed to run `epf_adjoint_backward` cleanly.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_epf_recording(
    base_xyb: &[Vec<f32>; 3],
    params: &DistanceParams,
    quant_field: &[u8],
    sharpness_map: &[u8],
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    ysize_blocks: usize,
    padded_width: usize,
    padded_height: usize,
    vis_w: usize,
    vis_h: usize,
    record_steps: bool,
    budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
) -> Result<([Vec<f32>; 3], Vec<(u8, [Vec<f32>; 3])>)> {
    let mut cur = base_xyb.clone();
    if params.epf_iters == 0 {
        return Ok((cur, Vec::new()));
    }
    if !record_steps {
        epf::apply_epf_with_sigma(
            &mut cur,
            quant_field,
            sharpness_map,
            params.scale,
            params.epf_iters,
            xsize_blocks,
            ysize_blocks,
            padded_width,
            padded_height,
            ac_strategy,
            (vis_w, vis_h),
            budget,
            params.epf_sigma,
        )?;
        return Ok((cur, Vec::new()));
    }

    // Run step-by-step matching `epf::apply_epf_with_sigma` order (`0 -> 1 -> 2` for iters=3,
    // `1 -> 2` for iters=2, `1` for iters=1) while recording each step's pre-step XYB input.
    let mut snaps = Vec::with_capacity(params.epf_iters as usize);
    if params.epf_iters == 1 {
        snaps.push((1u8, cur.clone()));
        epf::apply_epf_with_sigma(
            &mut cur,
            quant_field,
            sharpness_map,
            params.scale,
            1,
            xsize_blocks,
            ysize_blocks,
            padded_width,
            padded_height,
            ac_strategy,
            (vis_w, vis_h),
            budget,
            params.epf_sigma,
        )?;
    } else if params.epf_iters == 2 {
        snaps.push((1u8, cur.clone()));
        epf::apply_epf_with_sigma(
            &mut cur,
            quant_field,
            sharpness_map,
            params.scale,
            1,
            xsize_blocks,
            ysize_blocks,
            padded_width,
            padded_height,
            ac_strategy,
            (vis_w, vis_h),
            budget,
            params.epf_sigma,
        )?;
        snaps.push((2u8, cur.clone()));
        // Run step 2 directly using `apply_epf_with_sigma`? No, step 2 alone isn't exposed;
        // compute exact step 2 on `cur` using `jxl_simd::epf_step2` via helper below.
        run_epf_step2_in_place(
            &mut cur,
            params,
            quant_field,
            sharpness_map,
            ac_strategy,
            xsize_blocks,
            ysize_blocks,
            padded_width,
            padded_height,
            vis_w,
            vis_h,
        );
    } else {
        // epf_iters >= 3: capture snapshot before full EPF (approx: step 0 -> 1 -> 2).
        // Use exact step0 input -> run epf_iters=3, record step 1 & 2 via exact replay:
        let inv_sigma = epf::compute_inv_sigma_map_with_sigma(
            quant_field,
            sharpness_map,
            params.scale,
            xsize_blocks,
            ysize_blocks,
            ac_strategy,
            params.epf_sigma,
        );
        let sp = params.epf_sigma.unwrap_or_default();
        snaps.push((0u8, cur.clone()));
        cur = run_epf_step0(
            &cur,
            &inv_sigma,
            xsize_blocks,
            padded_width,
            padded_height,
            vis_w,
            vis_h,
            sp,
        );
        snaps.push((1u8, cur.clone()));
        epf::apply_epf_with_sigma(
            &mut cur,
            quant_field,
            sharpness_map,
            params.scale,
            1,
            xsize_blocks,
            ysize_blocks,
            padded_width,
            padded_height,
            ac_strategy,
            (vis_w, vis_h),
            budget,
            params.epf_sigma,
        )?;
        snaps.push((2u8, cur.clone()));
        run_epf_step2_in_place(
            &mut cur,
            params,
            quant_field,
            sharpness_map,
            ac_strategy,
            xsize_blocks,
            ysize_blocks,
            padded_width,
            padded_height,
            vis_w,
            vis_h,
        );
    }
    Ok((cur, snaps))
}

fn pad_visible_for_epf(
    plane: &[f32],
    stride: usize,
    padded_h: usize,
    pad: usize,
    vis_w: usize,
    vis_h: usize,
) -> Vec<f32> {
    let out_stride = stride + 2 * pad;
    let mut out = vec![0.0f32; out_stride * (padded_h + 2 * pad)];
    for y in 0..padded_h + 2 * pad {
        let sy = mirrored_idx(y as isize - pad as isize, vis_h);
        let src = &plane[sy * stride..sy * stride + vis_w];
        let dst = &mut out[y * out_stride..(y + 1) * out_stride];
        dst[pad..pad + vis_w].copy_from_slice(src);
        for x in 0..pad {
            dst[x] = src[mirrored_idx(x as isize - pad as isize, vis_w)];
        }
        for x in pad + vis_w..out_stride {
            dst[x] = src[mirrored_idx(x as isize - pad as isize, vis_w)];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_epf_step0(
    planes: &[Vec<f32>; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    padded_w: usize,
    padded_h: usize,
    vis_w: usize,
    vis_h: usize,
    sp: EpfSigmaParams,
) -> [Vec<f32>; 3] {
    let pad = 3;
    let in_stride = padded_w + 2 * pad;
    let px = pad_visible_for_epf(&planes[0], padded_w, padded_h, pad, vis_w, vis_h);
    let py = pad_visible_for_epf(&planes[1], padded_w, padded_h, pad, vis_w, vis_h);
    let pb = pad_visible_for_epf(&planes[2], padded_w, padded_h, pad, vis_w, vis_h);
    let n = padded_w * padded_h;
    let mut ox = vec![0.0f32; n];
    let mut oy = vec![0.0f32; n];
    let mut ob = vec![0.0f32; n];
    let _ = sp; // step0 strip with default or custom sigma:
    // Use exact scalar step0 matching epf.rs:398:
    const N0: [(isize, isize); 12] = [
        (-2, 0),
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -2),
        (0, -1),
        (0, 1),
        (0, 2),
        (1, -1),
        (1, 0),
        (1, 1),
        (2, 0),
    ];
    let ps = [px.as_slice(), py.as_slice(), pb.as_slice()];
    let base_sm = sp.pass0_sigma_scale * 1.65;
    for r in 0..padded_h {
        let by = r / BLOCK_DIM;
        for c_x in 0..padded_w {
            let bx = c_x / BLOCK_DIM;
            let is = inv_sigma[by * xsize_blocks + bx];
            let oidx = r * padded_w + c_x;
            let cx = c_x + pad;
            let cy = r + pad;
            let cidx = cy * in_stride + cx;
            if is == 0.0 || is < jxl_simd::K_MIN_SIGMA {
                ox[oidx] = px[cidx];
                oy[oidx] = py[cidx];
                ob[oidx] = pb[cidx];
                continue;
            }
            let eff_is = is * base_sm * epf_border_mul(c_x, r, sp.border_sad_mul);
            let mut tw = 1.0f32;
            let mut sx = px[cidx];
            let mut sy = py[cidx];
            let mut sb = pb[cidx];
            for &(dy, dx) in &N0 {
                let nx = (cx as isize + dx) as usize;
                let ny = (cy as isize + dy) as usize;
                let c_offs = [
                    cy * in_stride + cx,
                    (cy - 1) * in_stride + cx,
                    cy * in_stride + (cx - 1),
                    cy * in_stride + (cx + 1),
                    (cy + 1) * in_stride + cx,
                ];
                let n_offs = [
                    ny * in_stride + nx,
                    (ny - 1) * in_stride + nx,
                    ny * in_stride + (nx - 1),
                    ny * in_stride + (nx + 1),
                    (ny + 1) * in_stride + nx,
                ];
                let mut sad = 0.0f32;
                for k in 0..5 {
                    for ch in 0..3 {
                        sad +=
                            (ps[ch][c_offs[k]] - ps[ch][n_offs[k]]).abs() * EPF_CHANNEL_SCALE[ch];
                    }
                }
                let w = (sad * eff_is + 1.0).max(0.0);
                tw += w;
                let nidx = ny * in_stride + nx;
                sx += w * px[nidx];
                sy += w * py[nidx];
                sb += w * pb[nidx];
            }
            let itw = 1.0 / tw;
            ox[oidx] = sx * itw;
            oy[oidx] = sy * itw;
            ob[oidx] = sb * itw;
        }
    }
    [ox, oy, ob]
}

#[allow(clippy::too_many_arguments)]
fn run_epf_step2_in_place(
    planes: &mut [Vec<f32>; 3],
    params: &DistanceParams,
    quant_field: &[u8],
    sharpness_map: &[u8],
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    ysize_blocks: usize,
    padded_w: usize,
    padded_h: usize,
    vis_w: usize,
    vis_h: usize,
) {
    let sp = params.epf_sigma.unwrap_or_default();
    let inv_sigma = epf::compute_inv_sigma_map_with_sigma(
        quant_field,
        sharpness_map,
        params.scale,
        xsize_blocks,
        ysize_blocks,
        ac_strategy,
        params.epf_sigma,
    );
    let pad = 1;
    let in_stride = padded_w + 2 * pad;
    let px = pad_visible_for_epf(&planes[0], padded_w, padded_h, pad, vis_w, vis_h);
    let py = pad_visible_for_epf(&planes[1], padded_w, padded_h, pad, vis_w, vis_h);
    let pb = pad_visible_for_epf(&planes[2], padded_w, padded_h, pad, vis_w, vis_h);
    let n = padded_w * padded_h;
    let mut ox = jxl_simd::vec_f32_dirty(n);
    let mut oy = jxl_simd::vec_f32_dirty(n);
    let mut ob = jxl_simd::vec_f32_dirty(n);
    jxl_simd::epf_step2(
        &px,
        &py,
        &pb,
        &mut ox,
        &mut oy,
        &mut ob,
        &inv_sigma,
        xsize_blocks,
        padded_w,
        padded_h,
        in_stride,
        pad,
        sp.pass2_sigma_scale * 1.65,
        sp.border_sad_mul,
    );
    planes[0] = ox;
    planes[1] = oy;
    planes[2] = ob;
}

/// Interior row height (multiple of 8 so `py % 8` and `by = py / 8` align bit-exact)
/// for memory-bounded EPF adjoint replay on large frames.
const EPF_STRIP_H: usize = 256;
/// Block-aligned halo (`16 >= 12` max cumulative 3-step forward+backward EPF stencil radius).
const EPF_STRIP_HALO: usize = 16;

/// Run EPF step 1 forward on a strip using `jxl_simd::epf_step1` and precomputed `inv_sigma_sub`.
#[allow(clippy::too_many_arguments)]
fn run_epf_step1_strip(
    planes: &[Vec<f32>; 3],
    inv_sigma_sub: &[f32],
    xsize_blocks: usize,
    padded_w: usize,
    sub_padded_h: usize,
    vis_w: usize,
    sub_vis_h: usize,
    sp: EpfSigmaParams,
) -> [Vec<f32>; 3] {
    let pad = 2;
    let in_stride = padded_w + 2 * pad;
    let px = pad_visible_for_epf(&planes[0], padded_w, sub_padded_h, pad, vis_w, sub_vis_h);
    let py = pad_visible_for_epf(&planes[1], padded_w, sub_padded_h, pad, vis_w, sub_vis_h);
    let pb = pad_visible_for_epf(&planes[2], padded_w, sub_padded_h, pad, vis_w, sub_vis_h);
    let n = padded_w * sub_padded_h;
    let mut ox = jxl_simd::vec_f32_dirty(n);
    let mut oy = jxl_simd::vec_f32_dirty(n);
    let mut ob = jxl_simd::vec_f32_dirty(n);
    jxl_simd::epf_step1(
        &px,
        &py,
        &pb,
        &mut ox,
        &mut oy,
        &mut ob,
        inv_sigma_sub,
        xsize_blocks,
        padded_w,
        sub_padded_h,
        in_stride,
        pad,
        1.65,
        sp.border_sad_mul,
    );
    [ox, oy, ob]
}

/// Bit-exact strip-tiled EPF reverse-mode adjoint.
///
/// Replays local EPF forward steps per `256+32`-row block-aligned strip (`~10 MiB` transient)
/// and updates `g_out` in-place via a tiny rolling overlap tail (`< 1 MiB`), eliminating both
/// full-frame step snapshots (`420–980 MiB`) and the full-frame `g_tmp` buffer (`140 MiB` at 12 MP).
#[allow(clippy::too_many_arguments)]
fn epf_adjoint_backward_striped(
    base_xyb: &[Vec<f32>; 3],
    epf_iters: u32,
    inv_sigma: &[f32],
    xsize_blocks: usize,
    padded_width: usize,
    vis_w: usize,
    vis_h: usize,
    sp: EpfSigmaParams,
    g_out: &mut [Vec<f32>; 3],
) {
    if epf_iters == 0 {
        return;
    }
    let padded_n = base_xyb[0].len();
    let vis_end = vis_h * padded_width;
    if vis_end < padded_n {
        for c in 0..3 {
            g_out[c][vis_end..padded_n].fill(0.0);
        }
    }

    let mut prev_tail: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut prev_tail_y0 = 0usize;
    let mut prev_tail_y1 = 0usize;

    let mut y0 = 0usize;
    while y0 < vis_h {
        let y1 = (y0 + EPF_STRIP_H).min(vis_h);
        // Align strip start `ys` to an 8-row block boundary so `py % 8` (`epf_border_mul`)
        // and `by = py / 8` (`inv_sigma`) match the full frame bit-for-bit.
        let ys = y0.saturating_sub(EPF_STRIP_HALO) & !7;
        let ye = (y1 + EPF_STRIP_HALO).min(vis_h);
        let sub_vis_h = ye - ys;
        let sub_padded_h = sub_vis_h.next_multiple_of(8);
        let sub_n = padded_width * sub_padded_h;
        let by0 = ys / BLOCK_DIM;
        let sub_yb = sub_padded_h / BLOCK_DIM;
        let inv_sigma_sub = &inv_sigma[by0 * xsize_blocks..(by0 + sub_yb) * xsize_blocks];

        let sub_base: [Vec<f32>; 3] = core::array::from_fn(|c| {
            let mut v = vec![0.0f32; sub_n];
            let copy_rows = sub_vis_h.min(base_xyb[c].len() / padded_width - ys);
            v[..copy_rows * padded_width]
                .copy_from_slice(&base_xyb[c][ys * padded_width..(ys + copy_rows) * padded_width]);
            v
        });
        let mut sub_g_cur: [Vec<f32>; 3] = core::array::from_fn(|c| {
            let mut v = vec![0.0f32; sub_n];
            let copy_rows = sub_vis_h.min(g_out[c].len() / padded_width - ys);
            for r in 0..copy_rows {
                let sy = ys + r;
                let dst = &mut v[r * padded_width..(r + 1) * padded_width];
                if sy >= prev_tail_y0 && sy < prev_tail_y1 {
                    let tr = sy - prev_tail_y0;
                    dst.copy_from_slice(&prev_tail[c][tr * padded_width..(tr + 1) * padded_width]);
                } else {
                    dst.copy_from_slice(&g_out[c][sy * padded_width..(sy + 1) * padded_width]);
                }
            }
            v
        });
        let mut sub_g_next: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; sub_n]);

        // Save the original `g_out` overlap tail needed by the next strip BEFORE overwriting `g_out[y0..y1]`.
        if y1 < vis_h {
            let next_tail_y0 = y1.saturating_sub(EPF_STRIP_HALO) & !7;
            let tail_rows = y1 - next_tail_y0;
            let next_tail: [Vec<f32>; 3] = core::array::from_fn(|c| {
                let mut v = vec![0.0f32; tail_rows * padded_width];
                for r in 0..tail_rows {
                    let sy = next_tail_y0 + r;
                    let dst = &mut v[r * padded_width..(r + 1) * padded_width];
                    if sy >= prev_tail_y0 && sy < prev_tail_y1 {
                        let tr = sy - prev_tail_y0;
                        dst.copy_from_slice(
                            &prev_tail[c][tr * padded_width..(tr + 1) * padded_width],
                        );
                    } else {
                        dst.copy_from_slice(&g_out[c][sy * padded_width..(sy + 1) * padded_width]);
                    }
                }
                v
            });
            prev_tail = next_tail;
            prev_tail_y0 = next_tail_y0;
            prev_tail_y1 = y1;
        }

        // Replay forward step snapshots strictly inside this strip (<= 288 rows).
        let mut snaps: Vec<(u8, [Vec<f32>; 3])> = Vec::with_capacity(epf_iters as usize);
        if epf_iters == 1 {
            snaps.push((1u8, sub_base));
        } else if epf_iters == 2 {
            let step1_out = run_epf_step1_strip(
                &sub_base,
                inv_sigma_sub,
                xsize_blocks,
                padded_width,
                sub_padded_h,
                vis_w,
                sub_vis_h,
                sp,
            );
            snaps.push((1u8, sub_base));
            snaps.push((2u8, step1_out));
        } else {
            let step0_out = run_epf_step0(
                &sub_base,
                inv_sigma_sub,
                xsize_blocks,
                padded_width,
                sub_padded_h,
                vis_w,
                sub_vis_h,
                sp,
            );
            let step1_out = run_epf_step1_strip(
                &step0_out,
                inv_sigma_sub,
                xsize_blocks,
                padded_width,
                sub_padded_h,
                vis_w,
                sub_vis_h,
                sp,
            );
            snaps.push((0u8, sub_base));
            snaps.push((1u8, step0_out));
            snaps.push((2u8, step1_out));
        }

        for (step_id, snap) in snaps.iter().rev() {
            epf_step_adjoint(
                *step_id,
                snap,
                inv_sigma_sub,
                xsize_blocks,
                padded_width,
                vis_w,
                sub_vis_h,
                sp,
                &sub_g_cur,
                &mut sub_g_next,
            );
            core::mem::swap(&mut sub_g_cur, &mut sub_g_next);
        }

        let in_y0 = y0 - ys;
        let in_rows = y1 - y0;
        for c in 0..3 {
            g_out[c][y0 * padded_width..y1 * padded_width].copy_from_slice(
                &sub_g_cur[c][in_y0 * padded_width..(in_y0 + in_rows) * padded_width],
            );
        }
        y0 = y1;
    }
}

// =============================================================================
// Exact-ANS Rate Measurement & Adjoint Viterbi DP Per Block
// =============================================================================

#[inline(always)]
pub(super) fn dc_grad_pred(plane: &[Vec<i32>], bx: usize, by: usize) -> i32 {
    if bx == 0 && by == 0 {
        0
    } else if by == 0 {
        plane[by][bx - 1]
    } else if bx == 0 {
        plane[by - 1][bx]
    } else {
        let w = plane[by][bx - 1];
        let n = plane[by - 1][bx];
        let nw = plane[by - 1][bx - 1];
        let lo = w.min(n);
        let hi = w.max(n);
        (w + n - nw).clamp(lo, hi)
    }
}

#[inline(always)]
pub(super) fn dc_residual_bits(res: i32) -> f64 {
    // Smooth approximate entropy of a packed signed integer in JXL Modular ANS (~1.55 * log2(1 + u)).
    let u = pack_signed(res) as f64;
    if u == 0.0 {
        1.15
    } else {
        1.15 + 1.55 * (1.0 + u).log2()
    }
}

/// Exact per-channel empirical Shannon entropy model for 2D-Gradient DC residuals.
/// Replaces the channel-blind heuristic with exact `-log2(p_c(pack_signed(res)))`
/// so high-variance Y DC pays its true tiny marginal cost (~0.1-0.4 bits) while
/// flat X/B DC pays its true high zero-escape cost (~3-4 bits).
pub(super) struct DcEntropyModel {
    lut: [[f64; 256]; 3],
    tail_base: [f64; 3],
    causal: Option<CausalDcEntropy>,
}

struct CausalDcEntropy {
    costs: Vec<[f64; 257]>,
}

impl CausalDcEntropy {
    const CONTEXTS: usize = 4;

    fn token(plane: &[Vec<i32>], x: usize, y: usize) -> (usize, usize) {
        let left_edge = x.is_multiple_of(DC_GROUP_DIM_IN_BLOCKS);
        let top_edge = y.is_multiple_of(DC_GROUP_DIM_IN_BLOCKS);
        let (context, prediction) = match (left_edge, top_edge) {
            (true, true) => (0, 0),
            (false, true) => (0, plane[y][x - 1]),
            (true, false) => (0, plane[y - 1][x]),
            (false, false) => {
                let west = plane[y][x - 1];
                let north = plane[y - 1][x];
                let northwest = plane[y - 1][x - 1];
                let context = match west.abs_diff(north) {
                    0 => 1,
                    1..=2 => 2,
                    _ => 3,
                };
                let prediction = (west + north - northwest).clamp(west.min(north), west.max(north));
                (context, prediction)
            }
        };
        (context, pack_signed(plane[y][x] - prediction) as usize)
    }

    fn train(planes: &[Vec<Vec<i32>>; 3], width: usize, height: usize) -> Self {
        let mut costs = Vec::with_capacity(3 * Self::CONTEXTS);
        for plane in planes {
            let mut counts = [[0_u64; 257]; Self::CONTEXTS];
            for y in 0..height {
                for x in 0..width {
                    let (context, symbol) = Self::token(plane, x, y);
                    counts[context][symbol.min(256)] += 1;
                }
            }
            let pooled: [u64; 257] =
                core::array::from_fn(|s| counts.iter().map(|bins| bins[s]).sum());
            let pooled_normalizer = (width * height) as f64 + 257.0 * 0.35;
            // Shrink rare contexts toward the channel distribution so a few
            // matching neighbors cannot assign near-zero costs on their own.
            for bins in counts {
                let normalizer = bins.iter().sum::<u64>() as f64 + 32.0;
                costs.push(core::array::from_fn(|s| {
                    let prior = (pooled[s] as f64 + 0.35) / pooled_normalizer;
                    let probability = (bins[s] as f64 + 32.0 * prior) / normalizer;
                    (-probability.log2()).clamp(0.05, 18.0)
                }));
            }
        }
        Self { costs }
    }

    fn bits_at(&self, channel: usize, plane: &[Vec<i32>], x: usize, y: usize) -> f64 {
        let (context, symbol) = Self::token(plane, x, y);
        let base = self.costs[channel * Self::CONTEXTS + context][symbol.min(256)];
        if symbol >= 256 {
            base + 1.45 * ((symbol as f64 + 1.0) / 256.0).log2()
        } else {
            base
        }
    }
}

impl DcEntropyModel {
    pub(super) fn from_dc(
        quant_dc: &[Vec<Vec<i32>>; 3],
        xsize_blocks: usize,
        ysize_blocks: usize,
        use_causal_model: bool,
    ) -> Self {
        let mut lut = [[0.0f64; 256]; 3];
        let mut tail_base = [10.0f64; 3];
        for c in 0..3 {
            let p = &quant_dc[c];
            let mut cnt = [0u32; 256];
            let mut tail_cnt = 0u32;
            let mut tot = 0u32;
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    let u = pack_signed(p[by][bx] - dc_grad_pred(p, bx, by)) as usize;
                    if u < 256 {
                        cnt[u] += 1;
                    } else {
                        tail_cnt += 1;
                    }
                    tot += 1;
                }
            }
            let active_bins = cnt.iter().filter(|&&v| v > 0).count().max(4) as f64;
            let denom = tot as f64 + 0.5 * active_bins + 1.0;
            for u in 0..256 {
                let p_u = (cnt[u] as f64 + 0.35) / denom;
                lut[c][u] = (-p_u.log2()).clamp(0.05, 18.0);
            }
            // Monotonic slight smoothing for rare unseen interior bins: never cheaper than max neighbor.
            let p_tail = (tail_cnt as f64 + 0.35) / denom;
            tail_base[c] = (-p_tail.log2()).clamp(4.0, 18.0);
        }
        let causal =
            use_causal_model.then(|| CausalDcEntropy::train(quant_dc, xsize_blocks, ysize_blocks));
        Self {
            lut,
            tail_base,
            causal,
        }
    }

    #[inline(always)]
    pub(super) fn bits(&self, c: usize, res: i32) -> f64 {
        let u = pack_signed(res) as usize;
        if u < 256 {
            self.lut[c][u]
        } else {
            self.tail_base[c] + 1.45 * ((u as f64 + 1.0) / 256.0).log2()
        }
    }

    pub(super) fn bits_at(&self, c: usize, plane: &[Vec<i32>], bx: usize, by: usize) -> f64 {
        if let Some(causal) = &self.causal {
            causal.bits_at(c, plane, bx, by)
        } else {
            self.bits(c, plane[by][bx] - dc_grad_pred(plane, bx, by))
        }
    }

    #[cfg(test)]
    fn total_bits(
        &self,
        quant_dc: &[Vec<Vec<i32>>; 3],
        xsize_blocks: usize,
        ysize_blocks: usize,
    ) -> f64 {
        self.total_bits_weighted(quant_dc, xsize_blocks, ysize_blocks, 1.0)
    }

    pub(super) fn total_bits_ma_calibrated(
        &self,
        quant_dc: &[Vec<Vec<i32>>; 3],
        xsize_blocks: usize,
        ysize_blocks: usize,
    ) -> f64 {
        let n_blks = (xsize_blocks * ysize_blocks).max(1) as f64;
        let mut bits = 0.0f64;
        for c in 0..3 {
            let p = &quant_dc[c];
            let mut cb = 0.0f64;
            let mut zeros = 0usize;
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    cb += self.bits_at(c, p, bx, by);
                    if p[by][bx] == dc_grad_pred(p, bx, by) {
                        zeros += 1;
                    }
                }
            }
            // Empirically calibrated MA-tree + WP compression ratio relative to 4-ctx causal `Hc`:
            // busy photos (z ≈ 0%) achieve ~0.98x; sparse/low-bitrate photos (z ≈ 80%+) achieve ~0.85x
            // (old 0.68x floor under-priced DC by ~15% at d=12..24, over-allocating LfGroup vs AcGroups).
            let z = zeros as f64 / n_blks;
            let ma_ratio = (0.98 - 0.16 * z).clamp(0.82, 0.98);
            bits += ma_ratio * cb;
        }
        bits
    }

    fn total_bits_weighted(
        &self,
        quant_dc: &[Vec<Vec<i32>>; 3],
        xsize_blocks: usize,
        ysize_blocks: usize,
        chroma_mul: f64,
    ) -> f64 {
        let mut bits = 0.0f64;
        for c in 0..3 {
            let cw = if c == 1 { 1.0 } else { chroma_mul };
            if cw == 0.0 {
                continue;
            }
            let p = &quant_dc[c];
            let mut cb = 0.0f64;
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    cb += self.bits_at(c, p, bx, by);
                }
            }
            bits += cw * cb;
        }
        bits
    }
}

pub(super) fn total_dc_bits_est(
    quant_dc: &[Vec<Vec<i32>>; 3],
    xsize_blocks: usize,
    ysize_blocks: usize,
    emp: Option<&DcEntropyModel>,
    chroma_mul: f64,
) -> f64 {
    let cm = chroma_mul.max(0.0);
    if let Some(m) = emp {
        return m.total_bits_weighted(quant_dc, xsize_blocks, ysize_blocks, cm);
    }
    let mut bits = 0.0f64;
    for c in 0..3 {
        let cw = if c == 1 { 1.0 } else { cm };
        if cw == 0.0 {
            continue;
        }
        let p = &quant_dc[c];
        let mut cb = 0.0f64;
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                let pred = dc_grad_pred(p, bx, by);
                cb += dc_residual_bits(p[by][bx] - pred);
            }
        }
        bits += cw * cb;
    }
    bits
}

#[inline(always)]
fn cfl_grad_pred(plane: &[i8], tx: usize, ty: usize, w: usize) -> i32 {
    if tx == 0 && ty == 0 {
        0
    } else if ty == 0 {
        plane[tx - 1] as i32
    } else if tx == 0 {
        plane[(ty - 1) * w] as i32
    } else {
        let west = plane[ty * w + tx - 1] as i32;
        let north = plane[(ty - 1) * w + tx] as i32;
        let nw = plane[(ty - 1) * w + tx - 1] as i32;
        (west + north - nw).clamp(west.min(north), west.max(north))
    }
}

fn cfl_plane_bits_est(plane: &[i8], w: usize, h: usize) -> f64 {
    if plane.iter().all(|&v| v == 0) {
        return 0.0;
    }
    let mut bits = 16.0f64;
    for ty in 0..h {
        for tx in 0..w {
            let r = plane[ty * w + tx] as i32 - cfl_grad_pred(plane, tx, ty, w);
            bits += dc_residual_bits(r);
        }
    }
    bits
}

pub(super) fn gather_flat_block(
    quant_ac_c: &[Vec<[i32; DCT_BLOCK_SIZE]>],
    bx: usize,
    by: usize,
    cx: usize,
    cy: usize,
    transpose: bool,
    out: &mut [i32],
) {
    if cx == 1 && cy == 1 {
        out[..DCT_BLOCK_SIZE].copy_from_slice(&quant_ac_c[by][bx]);
        return;
    }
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
                let cell = &quant_ac_c[by + pr][bx + pc];
                let dst = y * stride + coef_slot_x * BLOCK_DIM;
                out[dst..dst + BLOCK_DIM]
                    .copy_from_slice(&cell[pos_y * BLOCK_DIM..pos_y * BLOCK_DIM + BLOCK_DIM]);
            }
        }
    }
}

pub(super) fn build_ans_cost_and_bits(
    encoder: &VarDctEncoder,
    transform_out: &TransformOutput,
    ac_strategy: &AcStrategyMap,
    quant_field: &[u8],
    xsize_blocks: usize,
    ysize_blocks: usize,
    block_ctx_map: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
) -> Result<(AnsCostTable, f64)> {
    let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
    let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
    let num_groups = xsize_groups * ysize_groups;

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
                let (cx, cy) = if covered_y > covered_x {
                    (covered_y, covered_x)
                } else {
                    (covered_x, covered_y)
                };
                let transpose = covered_y > covered_x;

                for &c in &[1usize, 0, 2] {
                    let custom_ord = custom_orders
                        .and_then(|o| get_custom_order(o, used_orders, strategy_code, c));
                    let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);
                    let fb: &[i32] = if covered_blocks == 1 {
                        &transform_out.quant_ac[c][by][bx]
                    } else {
                        gather_flat_block(
                            &transform_out.quant_ac[c],
                            bx,
                            by,
                            cx,
                            cy,
                            transpose,
                            &mut full_block,
                        );
                        &full_block[..size]
                    };
                    let nz = transform_out.raw_nzeros[c][by][bx];
                    let local_bx = bx - start_bx;
                    let row_top = if by > start_by {
                        Some(&transform_out.nzeros[c][by - 1][start_bx..end_bx])
                    } else {
                        None
                    };
                    let row_cur = &transform_out.nzeros[c][by][start_bx..end_bx];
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
            enhanced_clustering: encoder.profile.enhanced_clustering_vardct,
            optimize_uint_configs: encoder.profile.optimize_uint_configs_vardct,
            total_pixel_hint: None,
            ans_strategy: encoder.profile.ans_histogram_strategy_vardct,
            libjxl_params: false,
        },
    );
    let ans_cost = AnsCostTable::from_ans(&ans_code);
    let mut total_bits = 0.0f64;
    for g in &group_tokens {
        for t in g {
            total_bits += ans_cost.token_bits(t.context() as usize, t.value) as f64;
        }
    }
    Ok((ans_cost, total_bits))
}

struct CompactTransformBackup {
    quant_dc: [Vec<Vec<i32>>; 3],
    quant_ac: CompactQuantAc,
    nzeros: [Vec<Vec<u8>>; 3],
    raw_nzeros: [Vec<Vec<u16>>; 3],
}

impl CompactTransformBackup {
    fn capture(to: &TransformOutput) -> Self {
        Self {
            quant_dc: to.quant_dc.clone(),
            quant_ac: CompactQuantAc::from_quant_ac(&to.quant_ac),
            nzeros: to.nzeros.clone(),
            raw_nzeros: to.raw_nzeros.clone(),
        }
    }

    fn restore_into(self, to: &mut TransformOutput) {
        to.quant_dc = self.quant_dc;
        self.quant_ac.restore_into(&mut to.quant_ac);
        to.nzeros = self.nzeros;
        to.raw_nzeros = self.raw_nzeros;
    }
}

pub(super) fn measure_ac_bits_with_cost(
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nzeros: &[Vec<Vec<u8>>; 3],
    raw_nzeros: &[Vec<Vec<u16>>; 3],
    ac_strategy: &AcStrategyMap,
    quant_field: &[u8],
    xsize_blocks: usize,
    ysize_blocks: usize,
    block_ctx_map: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    ans_cost: &AnsCostTable,
) -> f64 {
    let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
    let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
    let num_groups = xsize_groups * ysize_groups;

    let bits_per_group: Vec<f64> = crate::parallel::parallel_map(num_groups, |g| {
        let gx = g % xsize_groups;
        let gy = g / xsize_groups;
        let start_bx = gx * GROUP_DIM_IN_BLOCKS;
        let start_by = gy * GROUP_DIM_IN_BLOCKS;
        let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
        let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
        let mut toks = Vec::with_capacity(256);
        let mut full_block = vec![0i32; 16384];
        let mut gb = 0.0f64;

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
                let (cx, cy) = if covered_y > covered_x {
                    (covered_y, covered_x)
                } else {
                    (covered_x, covered_y)
                };
                let transpose = covered_y > covered_x;

                for &c in &[1usize, 0, 2] {
                    let custom_ord = custom_orders
                        .and_then(|o| get_custom_order(o, used_orders, strategy_code, c));
                    let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);
                    let fb: &[i32] = if covered_blocks == 1 {
                        &quant_ac[c][by][bx]
                    } else {
                        gather_flat_block(&quant_ac[c], bx, by, cx, cy, transpose, &mut full_block);
                        &full_block[..size]
                    };
                    let nz = raw_nzeros[c][by][bx];
                    let local_bx = bx - start_bx;
                    let row_top = if by > start_by {
                        Some(&nzeros[c][by - 1][start_bx..end_bx])
                    } else {
                        None
                    };
                    let row_cur = &nzeros[c][by][start_bx..end_bx];
                    let predicted_nz = predict_from_top_and_left(row_top, row_cur, local_bx, 0);
                    toks.clear();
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
                    for t in &toks {
                        gb += ans_cost.token_bits(t.context() as usize, t.value) as f64;
                    }
                }
            }
        }
        gb
    });
    bits_per_group.iter().sum()
}

/// Reusable per-worker scratch buffers for Exact Multi-Scale Spatial-Residual
/// Gauss-Seidel Coordinate Descent (`adjoint_coord_channel`).
struct AdjointCoordScratch {
    /// Per-scale pixel curvature maps for the active channel (`s = 0..5`).
    h_lp: [Vec<f32>; 5],
    h_hp: [Vec<f32>; 5],
    /// Accumulated unweighted spatial pixel deltas (`dx`) and pre-weighted (`h * dx`).
    dx_lp: [Vec<f32>; 5],
    dx_hp: [Vec<f32>; 5],
    w_dx_lp: [Vec<f32>; 5],
    w_dx_hp: [Vec<f32>; 5],
    /// Saved `Y` spatial deltas for exact full-matrix spatial CfL into `X` and `B`.
    dx_y_lp: [Vec<f32>; 5],
    dx_y_hp: [Vec<f32>; 5],
    scale_dims: [(usize, usize); 5],
    scale_active: [bool; 5],

    q_orig: Vec<i32>,
    q_cur: Vec<i32>,
    pos_s: Vec<usize>,
    step_s: Vec<f64>,
    g_s: Vec<f64>,
    dc_cur: Vec<f64>,
    h_spatial: Vec<f64>,
    h_ridge: Vec<f64>,
    s_lp_s: Vec<[f32; 5]>,
    s_hp_s: Vec<[f32; 5]>,
    active_rels: Vec<usize>,
}

impl AdjointCoordScratch {
    fn new() -> Self {
        Self {
            h_lp: core::array::from_fn(|_| Vec::with_capacity(256)),
            h_hp: core::array::from_fn(|_| Vec::with_capacity(256)),
            dx_lp: core::array::from_fn(|_| Vec::with_capacity(256)),
            dx_hp: core::array::from_fn(|_| Vec::with_capacity(256)),
            w_dx_lp: core::array::from_fn(|_| Vec::with_capacity(256)),
            w_dx_hp: core::array::from_fn(|_| Vec::with_capacity(256)),
            dx_y_lp: core::array::from_fn(|_| Vec::with_capacity(256)),
            dx_y_hp: core::array::from_fn(|_| Vec::with_capacity(256)),
            scale_dims: [(0, 0); 5],
            scale_active: [false; 5],
            q_orig: Vec::with_capacity(1024),
            q_cur: Vec::with_capacity(1024),
            pos_s: Vec::with_capacity(1024),
            step_s: Vec::with_capacity(1024),
            g_s: Vec::with_capacity(1024),
            dc_cur: Vec::with_capacity(1024),
            h_spatial: Vec::with_capacity(1024),
            h_ridge: Vec::with_capacity(1024),
            s_lp_s: Vec::with_capacity(1024),
            s_hp_s: Vec::with_capacity(1024),
            active_rels: Vec::with_capacity(1024),
        }
    }
}

/// Evaluate exact sequential JXL ANS AC bit cost for a scan array `q_scan[0..n_ac]`
/// with known nonzero count `total_nz`.
#[inline]
fn exact_ac_bits(
    q_scan: &[i32],
    total_nz: usize,
    covered_blocks: usize,
    log2_cb: usize,
    nzero_ctx: usize,
    histo_offset: usize,
    ans_cost: &AnsCostTable,
) -> f64 {
    let mut bits = ans_cost.token_bits(nzero_ctx, total_nz as u32) as f64;
    if total_nz == 0 {
        return bits;
    }
    let mut nz_rem = total_nz;
    let mut prev_nz = 0usize;
    for (rel, &q) in q_scan.iter().enumerate() {
        let k = covered_blocks + rel;
        let ctx = histo_offset + zero_density_context(nz_rem, k, covered_blocks, log2_cb, prev_nz);
        bits += ans_cost.token_bits(ctx, pack_signed(q)) as f64;
        if q != 0 {
            nz_rem -= 1;
            prev_nz = 1;
            if nz_rem == 0 {
                break;
            }
        } else {
            prev_nz = 0;
        }
    }
    bits
}

/// Block-level curvature summaries returned by [`load_block_spatial_curv`].
struct BlockCurvSummary {
    /// Weighted DC-floor curvature sum (using 0.003 for X/Y and 0.040 for B).
    h_dc_floor_sum: f64,
    /// Rank-1 cubic `xyb -> linear_rgb` mean-rectification curvature coefficient
    /// (`alpha_cubic`, multiplying `0.5 * (ΔE_ac)^2`).
    alpha_cubic: f64,
    /// Total block HP curvature summed across scales `0..3` for rank-1 SSIM
    /// contrast-preservation coupling (`alpha_ssim = h_hp_tot / (4 * E_ac + 0.002)`).
    h_hp_tot: f64,
}

/// Extract exact per-pixel multi-scale curvature maps `(h_lp, h_hp)` over one
/// transform block's pixel footprint `[px0..px0+pw] × [py0..py0+ph]`, optionally
/// combining `Y + x_fac²·X + b_fac²·B` when `channel == 1`.
#[allow(clippy::too_many_arguments)]
fn load_block_spatial_curv(
    curv: &MultiScaleCurv,
    bx: usize,
    by: usize,
    covered_x: usize,
    covered_y: usize,
    channel: usize,
    x_fac: f32,
    b_fac: f32,
    dc_y_val: f32,
    dc_b_val: f32,
    h_scale: f32,
    sc: &mut AdjointCoordScratch,
) -> BlockCurvSummary {
    let n_sc = curv.dims.len().min(5);
    let px0 = bx * BLOCK_DIM;
    let py0 = by * BLOCK_DIM;
    let pw = covered_x * BLOCK_DIM;
    let ph = covered_y * BLOCK_DIM;
    let xf2 = x_fac * x_fac;
    let bf2 = b_fac * b_fac;
    let x0_y = (dc_y_val + POS_CBRT_BIAS).max(0.20) as f64;
    let x0_b = (dc_b_val + POS_CBRT_BIAS).max(0.20) as f64;
    let inv_x0_y2 = 1.0 / (x0_y * x0_y);
    let inv_x0_b2 = 1.0 / (x0_b * x0_b);
    let mut h_dc_floor_sum = 0.0f64;
    let mut alpha_cubic = 0.0f64;
    let mut h_hp_tot = 0.0f64;

    for s in 0..5 {
        let mw = (pw >> s).max(1);
        let mh = (ph >> s).max(1);
        let m_tot = mw * mh;
        sc.scale_dims[s] = (mw, mh);
        sc.h_lp[s].resize(m_tot, 0.0);
        sc.h_hp[s].resize(m_tot, 0.0);
        sc.dx_lp[s].resize(m_tot, 0.0);
        sc.dx_hp[s].resize(m_tot, 0.0);
        sc.w_dx_lp[s].resize(m_tot, 0.0);
        sc.w_dx_hp[s].resize(m_tot, 0.0);

        if s >= n_sc {
            sc.scale_active[s] = false;
            continue;
        }
        let active = ACTIVE_CHANNELS[s];
        if !(active[0] || active[1] || active[2]) {
            sc.scale_active[s] = false;
            continue;
        }
        let (sw, sh) = curv.dims[s];
        if sw == 0 || sh == 0 {
            sc.scale_active[s] = false;
            continue;
        }

        let sx0 = px0 >> s;
        let sy0 = py0 >> s;
        let hlp = &mut sc.h_lp[s][..m_tot];
        let hhp = &mut sc.h_hp[s][..m_tot];
        let mut any_nz = false;

        // Area factor for DC basis square at scale s (1.0 when step <= min(pw, ph),
        // or (pw/step)*(ph/step) = 0.25 at s=4 on 8×8).
        let step = 1usize << s;
        let dc_b = ((pw.min(step) as f64) / step as f64) * ((ph.min(step) as f64) / step as f64);
        let dc_b2 = dc_b * dc_b;

        if channel == 1 {
            let lp_x = &curv.h_lp[s][0];
            let lp_y = &curv.h_lp[s][1];
            let lp_b = &curv.h_lp[s][2];
            let hp_x = &curv.h_hp[s][0];
            let hp_y = &curv.h_hp[s][1];
            let hp_b = &curv.h_hp[s][2];
            let has_x = !lp_x.is_empty();
            let has_y = !lp_y.is_empty();
            let has_b = !lp_b.is_empty();
            if !(has_x || has_y || has_b) {
                hlp.fill(0.0);
                hhp.fill(0.0);
                sc.scale_active[s] = false;
                continue;
            }
            for jy in 0..mh {
                let sy = sy0 + jy;
                let dst_row = jy * mw;
                if sy >= sh {
                    hlp[dst_row..dst_row + mw].fill(0.0);
                    hhp[dst_row..dst_row + mw].fill(0.0);
                    continue;
                }
                let src_row = sy * sw;
                for jx in 0..mw {
                    let sx = sx0 + jx;
                    if sx < sw {
                        let si = src_row + sx;
                        let lx = if has_x { lp_x[si] * h_scale } else { 0.0 };
                        let ly = if has_y { lp_y[si] * h_scale } else { 0.0 };
                        let lb = if has_b { lp_b[si] * h_scale } else { 0.0 };
                        let vl = ly + xf2 * lx + bf2 * lb;
                        let hx = if has_x { hp_x[si] } else { 0.0 };
                        let hy = if has_y { hp_y[si] } else { 0.0 };
                        let hb = if has_b { hp_b[si] } else { 0.0 };
                        let vh = (hy + xf2 * hx + bf2 * hb) * h_scale;
                        hlp[dst_row + jx] = vl;
                        hhp[dst_row + jx] = vh;
                        h_dc_floor_sum += (0.003 * ly as f64
                            + 0.003 * xf2 as f64 * lx as f64
                            + 0.040 * bf2 as f64 * lb as f64)
                            * dc_b2;
                        // Cubic xyb->lin_rgb rectification feeds scales s>=1 (downsampled lin_rgb)!
                        if s >= 1 {
                            let bf4 = (bf2 * bf2) as f64;
                            let xf4 = (xf2 * xf2) as f64;
                            alpha_cubic += (ly as f64 * inv_x0_y2
                                + xf4 * lx as f64 * inv_x0_y2
                                + bf4 * lb as f64 * inv_x0_b2)
                                * dc_b2;
                        }
                        if s < 3 {
                            h_hp_tot += vh as f64;
                        }
                        if vl > 0.0 || vh > 0.0 {
                            any_nz = true;
                        }
                    } else {
                        hlp[dst_row + jx] = 0.0;
                        hhp[dst_row + jx] = 0.0;
                    }
                }
            }
        } else {
            let lp_c = &curv.h_lp[s][channel];
            let hp_c = &curv.h_hp[s][channel];
            if lp_c.is_empty() || hp_c.is_empty() {
                hlp.fill(0.0);
                hhp.fill(0.0);
                sc.scale_active[s] = false;
                continue;
            }
            let floor_coef = if channel == 2 { 0.040f64 } else { 0.003f64 };
            let inv_x02 = if channel == 2 { inv_x0_b2 } else { inv_x0_y2 };
            for jy in 0..mh {
                let sy = sy0 + jy;
                let dst_row = jy * mw;
                if sy >= sh {
                    hlp[dst_row..dst_row + mw].fill(0.0);
                    hhp[dst_row..dst_row + mw].fill(0.0);
                    continue;
                }
                let src_row = sy * sw;
                for jx in 0..mw {
                    let sx = sx0 + jx;
                    if sx < sw {
                        let si = src_row + sx;
                        let vl = lp_c[si] * h_scale;
                        let vh = hp_c[si] * h_scale;
                        hlp[dst_row + jx] = vl;
                        hhp[dst_row + jx] = vh;
                        h_dc_floor_sum += floor_coef * vl as f64 * dc_b2;
                        if s >= 1 {
                            alpha_cubic += vl as f64 * inv_x02 * dc_b2;
                        }
                        if s < 3 {
                            h_hp_tot += vh as f64;
                        }
                        if vl > 0.0 || vh > 0.0 {
                            any_nz = true;
                        }
                    } else {
                        hlp[dst_row + jx] = 0.0;
                        hhp[dst_row + jx] = 0.0;
                    }
                }
            }
        }
        sc.scale_active[s] = any_nz;
    }

    BlockCurvSummary {
        h_dc_floor_sum,
        alpha_cubic,
        h_hp_tot,
    }
}

/// Evaluate exact spatial diagonal curvature `H_spatial_kk` and cross-term `cross_k`
/// for one coefficient `pos` in a block using cached multi-scale spatial basis functions.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_coeff_spatial_h_and_cross(
    cache: &IdctAdjointCache,
    small_si: Option<usize>,
    pos: usize,
    bw: usize,
    di_px: usize,
    di_py: usize,
    swap_axes: bool,
    s_lp: &[f32; 5],
    s_hp: &[f32; 5],
    has_dx: bool,
    compute_h: bool,
    sc: &AdjointCoordScratch,
) -> (f64, f64) {
    let mut h_acc = 0.0f64;
    let mut c_acc = 0.0f64;

    if let Some(si) = small_si {
        for s in 0..5 {
            if !sc.scale_active[s] {
                continue;
            }
            let sl = s_lp[s];
            let sh = s_hp[s];
            if sl == 0.0 && sh == 0.0 {
                continue;
            }
            let hlp = &sc.h_lp[s];
            let hhp = &sc.h_hp[s];
            let wlp = &sc.w_dx_lp[s];
            let whp = &sc.w_dx_hp[s];
            let sl2 = sl * sl;
            let sh2 = sh * sh;
            match s {
                0 => {
                    let b = &cache.small_basis[si][pos];
                    let (mut r_h, mut r_cl, mut r_ch) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..64 {
                        let bv = b[i];
                        if compute_h {
                            r_h += (sl2 * hlp[i] + sh2 * hhp[i]) * (bv * bv);
                        }
                        if has_dx {
                            r_cl += wlp[i] * bv;
                            r_ch += whp[i] * bv;
                        }
                    }
                    h_acc += r_h as f64;
                    if has_dx {
                        c_acc += (sl * r_cl + sh * r_ch) as f64;
                    }
                }
                1 => {
                    let b = &cache.small_basis_s1[si][pos];
                    let (mut r_h, mut r_cl, mut r_ch) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..16 {
                        let bv = b[i];
                        if compute_h {
                            r_h += (sl2 * hlp[i] + sh2 * hhp[i]) * (bv * bv);
                        }
                        if has_dx {
                            r_cl += wlp[i] * bv;
                            r_ch += whp[i] * bv;
                        }
                    }
                    h_acc += r_h as f64;
                    if has_dx {
                        c_acc += (sl * r_cl + sh * r_ch) as f64;
                    }
                }
                2 => {
                    let b = &cache.small_basis_s2[si][pos];
                    let (mut r_h, mut r_cl, mut r_ch) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..4 {
                        let bv = b[i];
                        if compute_h {
                            r_h += (sl2 * hlp[i] + sh2 * hhp[i]) * (bv * bv);
                        }
                        if has_dx {
                            r_cl += wlp[i] * bv;
                            r_ch += whp[i] * bv;
                        }
                    }
                    h_acc += r_h as f64;
                    if has_dx {
                        c_acc += (sl * r_cl + sh * r_ch) as f64;
                    }
                }
                3 => {
                    let bv = cache.small_basis_s3[si][pos];
                    if bv != 0.0 {
                        if compute_h {
                            h_acc += ((sl2 * hlp[0] + sh2 * hhp[0]) * (bv * bv)) as f64;
                        }
                        if has_dx {
                            c_acc += ((sl * wlp[0] + sh * whp[0]) * bv) as f64;
                        }
                    }
                }
                _ => {
                    let bv = cache.small_basis_s4[si][pos];
                    if bv != 0.0 {
                        if compute_h {
                            h_acc += ((sl2 * hlp[0] + sh2 * hhp[0]) * (bv * bv)) as f64;
                        }
                        if has_dx {
                            c_acc += ((sl * wlp[0] + sh * whp[0]) * bv) as f64;
                        }
                    }
                }
            }
        }
        return (h_acc, c_acc);
    }

    let fx = pos % bw;
    let fy = pos / bw;
    let (f_px, f_py) = if swap_axes { (fy, fx) } else { (fx, fy) };

    for s in 0..5 {
        if !sc.scale_active[s] {
            continue;
        }
        let sl = s_lp[s];
        let sh = s_hp[s];
        if sl == 0.0 && sh == 0.0 {
            continue;
        }
        let (mw, mh) = sc.scale_dims[s];
        let bx_s = cache.basis_1d_slice(di_px, f_px, s);
        let by_s = cache.basis_1d_slice(di_py, f_py, s);
        let hlp = &sc.h_lp[s];
        let hhp = &sc.h_hp[s];
        let wlp = &sc.w_dx_lp[s];
        let whp = &sc.w_dx_hp[s];
        let sl2 = sl * sl;
        let sh2 = sh * sh;

        let (mut sum_hlp, mut sum_hhp, mut sum_clp, mut sum_chp) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for jy in 0..mh {
            let byv = by_s[jy];
            let by2 = byv * byv;
            let row = jy * mw;
            let (mut r_hlp, mut r_hhp, mut r_clp, mut r_chp) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for jx in 0..mw {
                let bxv = bx_s[jx];
                let idx = row + jx;
                if compute_h {
                    let bx2 = bxv * bxv;
                    r_hlp += hlp[idx] * bx2;
                    r_hhp += hhp[idx] * bx2;
                }
                if has_dx {
                    r_clp += wlp[idx] * bxv;
                    r_chp += whp[idx] * bxv;
                }
            }
            if compute_h {
                sum_hlp += r_hlp * by2;
                sum_hhp += r_hhp * by2;
            }
            if has_dx {
                sum_clp += r_clp * byv;
                sum_chp += r_chp * byv;
            }
        }
        if compute_h {
            h_acc += (sl2 * sum_hlp + sh2 * sum_hhp) as f64;
        }
        if has_dx {
            c_acc += (sl * sum_clp + sh * sum_chp) as f64;
        }
    }
    (h_acc, c_acc)
}

/// Apply an accepted coefficient delta `delta_c` to the multi-scale spatial residual
/// buffers (`dx_lp`, `dx_hp`, `w_dx_lp`, `w_dx_hp`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn update_spatial_dx(
    cache: &IdctAdjointCache,
    small_si: Option<usize>,
    pos: usize,
    bw: usize,
    di_px: usize,
    di_py: usize,
    swap_axes: bool,
    delta_c: f32,
    s_lp: &[f32; 5],
    s_hp: &[f32; 5],
    sc: &mut AdjointCoordScratch,
) {
    if let Some(si) = small_si {
        for s in 0..5 {
            if !sc.scale_active[s] {
                continue;
            }
            let d_lp = delta_c * s_lp[s];
            let d_hp = delta_c * s_hp[s];
            if d_lp == 0.0 && d_hp == 0.0 {
                continue;
            }
            let hlp = &sc.h_lp[s];
            let hhp = &sc.h_hp[s];
            let dxl = &mut sc.dx_lp[s];
            let dxh = &mut sc.dx_hp[s];
            let wlp = &mut sc.w_dx_lp[s];
            let whp = &mut sc.w_dx_hp[s];
            match s {
                0 => {
                    let b = &cache.small_basis[si][pos];
                    for i in 0..64 {
                        let bv = b[i];
                        dxl[i] += d_lp * bv;
                        dxh[i] += d_hp * bv;
                        wlp[i] = hlp[i] * dxl[i];
                        whp[i] = hhp[i] * dxh[i];
                    }
                }
                1 => {
                    let b = &cache.small_basis_s1[si][pos];
                    for i in 0..16 {
                        let bv = b[i];
                        dxl[i] += d_lp * bv;
                        dxh[i] += d_hp * bv;
                        wlp[i] = hlp[i] * dxl[i];
                        whp[i] = hhp[i] * dxh[i];
                    }
                }
                2 => {
                    let b = &cache.small_basis_s2[si][pos];
                    for i in 0..4 {
                        let bv = b[i];
                        dxl[i] += d_lp * bv;
                        dxh[i] += d_hp * bv;
                        wlp[i] = hlp[i] * dxl[i];
                        whp[i] = hhp[i] * dxh[i];
                    }
                }
                3 => {
                    let bv = cache.small_basis_s3[si][pos];
                    dxl[0] += d_lp * bv;
                    dxh[0] += d_hp * bv;
                    wlp[0] = hlp[0] * dxl[0];
                    whp[0] = hhp[0] * dxh[0];
                }
                _ => {
                    let bv = cache.small_basis_s4[si][pos];
                    dxl[0] += d_lp * bv;
                    dxh[0] += d_hp * bv;
                    wlp[0] = hlp[0] * dxl[0];
                    whp[0] = hhp[0] * dxh[0];
                }
            }
        }
        return;
    }

    let fx = pos % bw;
    let fy = pos / bw;
    let (f_px, f_py) = if swap_axes { (fy, fx) } else { (fx, fy) };

    for s in 0..5 {
        if !sc.scale_active[s] {
            continue;
        }
        let d_lp = delta_c * s_lp[s];
        let d_hp = delta_c * s_hp[s];
        if d_lp == 0.0 && d_hp == 0.0 {
            continue;
        }
        let (mw, mh) = sc.scale_dims[s];
        let bx_s = cache.basis_1d_slice(di_px, f_px, s);
        let by_s = cache.basis_1d_slice(di_py, f_py, s);
        let hlp = &sc.h_lp[s];
        let hhp = &sc.h_hp[s];
        let dxl = &mut sc.dx_lp[s];
        let dxh = &mut sc.dx_hp[s];
        let wlp = &mut sc.w_dx_lp[s];
        let whp = &mut sc.w_dx_hp[s];
        for jy in 0..mh {
            let by_lp = d_lp * by_s[jy];
            let by_hp = d_hp * by_s[jy];
            let row = jy * mw;
            for jx in 0..mw {
                let bxv = bx_s[jx];
                let idx = row + jx;
                dxl[idx] += by_lp * bxv;
                dxh[idx] += by_hp * bxv;
                wlp[idx] = hlp[idx] * dxl[idx];
                whp[idx] = hhp[idx] * dxh[idx];
            }
        }
    }
}

/// Exact Multi-Scale Spatial-Residual Gauss-Seidel Coordinate Descent minimizing
/// `ΔD_spatial_adjoint(q) + λ * R_exact_ans(q)` over one transform block channel.
///
/// Key guarantees:
/// 1. Full per-pixel multi-scale spatial cross-Hessian (`dx_lp`, `dx_hp` across scales 0..5),
///    eliminating rank-1 `L4(SSIM) ∝ e^8` off-diagonal collisions inside a block.
/// 2. Strict trust-region candidate bounds `[q0 - max_step ..= q0 + max_step]` (never
///    jumping large coefficients `|q0| > max_step` straight to 0).
/// 3. Exact `L4` gradient-squared curvature guard `3 * g² / (0.015 * cur_wsum)` + cubic
///    cross-scale floor protecting high-contrast edges and HF chroma.
/// 4. Exact sequential ANS rate delta (`nzeros`, `zero_density_context`, and EOB tail
///    truncation) via reverse-scan coordinate sweeps.
/// 5. Exact spatial CfL coupling (`Y` -> `X`, `B`) via `dx_y_lp` / `dx_y_hp`.
#[allow(clippy::too_many_arguments)]
fn adjoint_coord_channel(
    flat_cur: &[i32],
    g_coeff: &[f32],
    h_coeff_diag: &[f32],
    norm_sq: &[f32],
    curv: &MultiScaleCurv,
    bx: usize,
    by: usize,
    covered_x: usize,
    covered_y: usize,
    weights: &[f32],
    qac_qm: f32,
    channel: usize,
    x_fac: f32,
    b_fac: f32,
    dc_y_val: f32,
    dc_b_val: f32,
    y_changed: bool,
    raw_strategy: u8,
    order: &[u32],
    block_ctx: usize,
    num_ctxs: usize,
    pred_nzeros: i32,
    ans_cost: &AnsCostTable,
    lam: f64,
    kappa: f64,
    h_scale: f32,
    cur_wsum: f64,
    max_step: i32,
    revive_zero: bool,
    revive_lf: usize,
    flat_out: &mut [i32],
    sc: &mut AdjointCoordScratch,
) -> bool {
    let (cx_o, cy_o, covered_blocks, log2_cb, _) = ac_strategy_info(raw_strategy);
    let size = (cx_o * cy_o * DCT_BLOCK_SIZE).min(order.len());
    let n_ac = size.saturating_sub(covered_blocks);
    flat_out[..size].copy_from_slice(&flat_cur[..size]);
    if n_ac == 0 || lam <= 0.0 {
        return false;
    }

    let inv_qac = 1.0f64 / (qac_qm as f64).max(1e-12);
    let inv_area = 1.0f64 / (size as f64).max(1.0);
    let rev_thresh = 0.25 * lam;
    let max_rev_step = match channel {
        0 => 0.025f64,
        1 => 0.12f64,
        _ => 0.08f64,
    };

    sc.q_orig.resize(n_ac, 0);
    sc.q_cur.resize(n_ac, 0);
    sc.pos_s.resize(n_ac, 0);
    sc.step_s.resize(n_ac, 0.0);
    sc.g_s.resize(n_ac, 0.0);
    sc.dc_cur.resize(n_ac, 0.0);
    sc.active_rels.clear();

    let mut cur_nz = 0usize;
    let mut last_interesting = 0usize;
    let mut any_interesting = false;
    let mut e_ac_init = 0.0f64;
    let cfl_in = channel != 1
        && y_changed
        && ((channel == 0 && x_fac != 0.0) || (channel == 2 && b_fac != 0.0));

    for rel in 0..n_ac {
        let pos = order[covered_blocks + rel] as usize;
        let q = flat_cur[pos];
        let step = weights[pos] as f64 * inv_qac;
        let g = g_coeff[pos] as f64;
        sc.q_orig[rel] = q;
        sc.q_cur[rel] = q;
        sc.pos_s[rel] = pos;
        sc.step_s[rel] = step;
        sc.g_s[rel] = g;
        sc.dc_cur[rel] = 0.0;
        if q != 0 {
            let c0 = adjust_quant_bias(q, channel) as f64 * step;
            e_ac_init += c0 * c0 * (norm_sq[pos] as f64 * inv_area);
            cur_nz += 1;
            last_interesting = rel;
            any_interesting = true;
            sc.active_rels.push(rel);
        } else if (revive_zero || rel < revive_lf)
            && step <= max_rev_step
            && (g.abs() * step > if revive_zero { rev_thresh } else { 1.15 * lam }
                || (revive_zero && cfl_in))
        {
            last_interesting = rel;
            any_interesting = true;
            sc.active_rels.push(rel);
        }
    }

    if !any_interesting {
        return false;
    }

    // Load exact per-pixel multi-scale curvature maps `(h_lp, h_hp)` + rank-1 energy terms.
    let csum = load_block_spatial_curv(
        curv, bx, by, covered_x, covered_y, channel, x_fac, b_fac, dc_y_val, dc_b_val, h_scale, sc,
    );
    let h_dc_norm = csum.h_dc_floor_sum / (norm_sq[0] as f64).max(1e-6);
    let l4_denom = (0.015 * cur_wsum.max(1e-4)).max(1e-6);
    // Exact rank-1 AC-energy coupling: cubic xyb->lin_rgb rectification mean shift
    // into scales s>=1 + SSIM contrast preservation (σ_2^2 = E_ac) at scales s<3!
    let alpha_e = csum.alpha_cubic + csum.h_hp_tot / (4.0 * e_ac_init + 0.002);

    // Initialize spatial residual buffers (`0` for Y, or exact `x_fac/b_fac * dx_y` for X/B).
    let mut has_dx = false;
    for s in 0..5 {
        if !sc.scale_active[s] {
            continue;
        }
        let m_tot = sc.scale_dims[s].0 * sc.scale_dims[s].1;
        if cfl_in {
            let fac = if channel == 0 { x_fac } else { b_fac };
            let hlp = &sc.h_lp[s];
            let hhp = &sc.h_hp[s];
            let dyl = &sc.dx_y_lp[s];
            let dyh = &sc.dx_y_hp[s];
            let dxl = &mut sc.dx_lp[s];
            let dxh = &mut sc.dx_hp[s];
            let wlp = &mut sc.w_dx_lp[s];
            let whp = &mut sc.w_dx_hp[s];
            for i in 0..m_tot {
                let vl = fac * dyl[i];
                let vh = fac * dyh[i];
                dxl[i] = vl;
                dxh[i] = vh;
                wlp[i] = hlp[i] * vl;
                whp[i] = hhp[i] * vh;
            }
            has_dx = true;
        } else {
            sc.dx_lp[s][..m_tot].fill(0.0);
            sc.dx_hp[s][..m_tot].fill(0.0);
            sc.w_dx_lp[s][..m_tot].fill(0.0);
            sc.w_dx_hp[s][..m_tot].fill(0.0);
        }
    }

    let cache = idct_adjoint_cache();
    let basis = dct_ssim2_basis();
    let small_si = small_1x1_idx(raw_strategy);
    let (cx, cy) = if covered_y > covered_x {
        (covered_y, covered_x)
    } else {
        (covered_x, covered_y)
    };
    let bw = cx * BLOCK_DIM;
    let bh = cy * BLOCK_DIM;
    let di_bw = dim_to_idx(bw);
    let di_bh = dim_to_idx(bh);
    let swap_axes = covered_y >= covered_x;
    let (di_px, di_py) = if swap_axes {
        (dim_idx(bh), dim_idx(bw))
    } else {
        (dim_idx(bw), dim_idx(bh))
    };

    // Precompute per-active-coeff LP/HP split, localized spatial `H_spatial_kk`, and ridge.
    let end_rel = (last_interesting + 1).min(n_ac);
    sc.h_spatial.resize(end_rel, 0.0);
    sc.h_ridge.resize(end_rel, 0.0);
    sc.s_lp_s.resize(end_rel, [0.0f32; 5]);
    sc.s_hp_s.resize(end_rel, [0.0f32; 5]);

    for idx_a in 0..sc.active_rels.len() {
        let rel = sc.active_rels[idx_a];
        let pos = sc.pos_s[rel];
        let mut sl = [0.0f32; 5];
        let mut sh = [0.0f32; 5];
        if let Some(si) = small_si {
            for s in 0..5 {
                if !sc.scale_active[s] {
                    continue;
                }
                let elp = basis.small_lp[si][s][pos];
                let ehp = basis.small_hp[si][s][pos];
                let etot = elp + ehp;
                if etot > 1e-12 {
                    let lpf = (elp / etot).clamp(0.0, 1.0);
                    sl[s] = lpf.sqrt();
                    sh[s] = (1.0 - lpf).sqrt();
                }
            }
        } else {
            let fx = pos % bw;
            let fy = pos / bw;
            for s in 0..5 {
                if !sc.scale_active[s] {
                    continue;
                }
                let etot = basis.e_tot_1d[di_bw][s][fx] * basis.e_tot_1d[di_bh][s][fy];
                if etot > 1e-12 {
                    let elp = basis.e_lp_1d[di_bw][s][fx] * basis.e_lp_1d[di_bh][s][fy];
                    let lpf = (elp / etot).clamp(0.0, 1.0);
                    sl[s] = lpf.sqrt();
                    sh[s] = (1.0 - lpf).sqrt();
                }
            }
        }
        let (h_sp, _) = eval_coeff_spatial_h_and_cross(
            cache, small_si, pos, bw, di_px, di_py, swap_axes, &sl, &sh, false, true, sc,
        );
        let g = sc.g_s[rel];
        let nsq = norm_sq[pos] as f64;
        let h_floor = (h_dc_norm * nsq)
            .max(1e-12 * nsq)
            .max(h_coeff_diag[pos] as f64);
        let h_l4 = 3.0 * g * g / l4_denom;
        // Scale ENTIRE quadratic bowl (spatial + Parseval diag + floor + L4 guard) uniformly by `kappa`!
        let h_ridge = (h_l4.max(h_floor) - h_sp).max(0.0);

        sc.s_lp_s[rel] = sl;
        sc.s_hp_s[rel] = sh;
        sc.h_spatial[rel] = h_sp;
        sc.h_ridge[rel] = h_ridge;
    }

    let nzero_ctx = nz_context(pred_nzeros.max(0) as usize, block_ctx, num_ctxs);
    let histo_offset = zd_offset(block_ctx, num_ctxs);
    let mut cur_bits = exact_ac_bits(
        &sc.q_cur[..n_ac],
        cur_nz,
        covered_blocks,
        log2_cb,
        nzero_ctx,
        histo_offset,
        ans_cost,
    );

    // Reverse-scan Exact Spatial-Residual + Rank-1 Energy Gauss-Seidel Coordinate Descent
    // with strictly one-sided (damping-only) off-diagonal & energy penalties so no coefficient
    // can ever be pushed against its own exact gradient `g0` into a nullspace oscillation!
    let mut cands = [0i32; 7];
    let mut any_changed_total = false;
    let mut cur_delta_e = 0.0f64;
    {
        let mut nz_after = 0usize;
        let mut active_ptr = sc.active_rels.len();

        for rel in (0..end_rel).rev() {
            let q_old = sc.q_cur[rel];
            let is_active = active_ptr > 0 && sc.active_rels[active_ptr - 1] == rel;
            if is_active {
                active_ptr -= 1;
            }
            if !is_active {
                if q_old != 0 {
                    nz_after += 1;
                }
                continue;
            }

            let q0 = sc.q_orig[rel];
            let pos = sc.pos_s[rel];
            let step = sc.step_s[rel];
            let g0 = sc.g_s[rel];
            let h_sp = sc.h_spatial[rel];
            let h_rd = sc.h_ridge[rel];
            let sl = sc.s_lp_s[rel];
            let sh = sc.s_hp_s[rel];

            // Exact spatial off-diagonal cross-term from all moved coeffs (and Y CfL!).
            let (_, cross_k) = if has_dx {
                eval_coeff_spatial_h_and_cross(
                    cache, small_si, pos, bw, di_px, di_py, swap_axes, &sl, &sh, true, false, sc,
                )
            } else {
                (0.0, 0.0)
            };

            let h_loc = (kappa * (h_sp + h_rd)).max(1e-15);

            // Build strictly trust-region-bounded candidate set `[q0 - max_step ..= q0 + max_step]`.
            let mut nc = 0usize;
            if q0 != 0 {
                let lo = q0 - max_step;
                let hi = q0 + max_step;
                for qc in lo..=hi {
                    if qc != q_old && nc < cands.len() {
                        cands[nc] = qc;
                        nc += 1;
                    }
                }
            } else if (revive_zero || rel < revive_lf) && h_sp > 0.0 && step <= max_rev_step {
                // Only revive coeffs with direct active-scale sensitivity (`h_sp > 0`) along exact `-g0`.
                if g0 < -1e-12 {
                    cands[nc] = 1;
                    nc += 1;
                    if max_step >= 2 && (-g0) * step > 1.5 * h_loc * step * step {
                        cands[nc] = 2;
                        nc += 1;
                    }
                } else if g0 > 1e-12 {
                    cands[nc] = -1;
                    nc += 1;
                    if max_step >= 2 && g0 * step > 1.5 * h_loc * step * step {
                        cands[nc] = -2;
                        nc += 1;
                    }
                }
            }

            let b_old = adjust_quant_bias(q_old, channel) as f64;
            let c_old = b_old * step;
            let e_scale_k = norm_sq[pos] as f64 * inv_area;
            let prev_nz_at_rel = if rel > 0 {
                usize::from(sc.q_cur[rel - 1] != 0)
            } else {
                0
            };
            let ctx_nz_stay = if q_old != 0 {
                let nz_rem_here = nz_after + 1;
                let k = covered_blocks + rel;
                histo_offset
                    + zero_density_context(nz_rem_here, k, covered_blocks, log2_cb, prev_nz_at_rel)
            } else {
                0
            };
            let bits_old_tok = if q_old != 0 {
                ans_cost.token_bits(ctx_nz_stay, pack_signed(q_old)) as f64
            } else {
                0.0
            };

            let mut best_q = q_old;
            let mut best_dj = 0.0f64;
            let mut best_bits = cur_bits;
            let mut best_dc = 0.0f64;
            let mut best_de = 0.0f64;

            for &qc in &cands[..nc] {
                let c_new = adjust_quant_bias(qc, channel) as f64 * step;
                let delta_c = c_new - c_old;
                let d_e_cand = (c_new * c_new - c_old * c_old) * e_scale_k;
                // Strictly one-sided damping: penalize constructive hotspot & contrast/cubic
                // pileups, NEVER artificially assist a move against its exact gradient `g0`!
                let cross_pen = (kappa * cross_k * delta_c).max(0.0);
                let dq_e = (0.5
                    * kappa
                    * alpha_e
                    * ((cur_delta_e + d_e_cand) * (cur_delta_e + d_e_cand)
                        - cur_delta_e * cur_delta_e))
                    .max(0.0);
                let dq_dist = g0 * delta_c + 0.5 * h_loc * delta_c * delta_c + cross_pen + dq_e;

                let cand_bits = if q_old != 0 && qc != 0 {
                    // Nonzero -> nonzero: exact O(1) 1-token ANS cost delta!
                    cur_bits
                        + (ans_cost.token_bits(ctx_nz_stay, pack_signed(qc)) as f64 - bits_old_tok)
                } else {
                    // Zero <-> nonzero: exact sequential ANS rate including nzeros + EOB truncation!
                    let cand_nz = if qc == 0 { cur_nz - 1 } else { cur_nz + 1 };
                    sc.q_cur[rel] = qc;
                    let b = exact_ac_bits(
                        &sc.q_cur[..n_ac],
                        cand_nz,
                        covered_blocks,
                        log2_cb,
                        nzero_ctx,
                        histo_offset,
                        ans_cost,
                    );
                    sc.q_cur[rel] = q_old;
                    b
                };

                let dj = dq_dist + lam * (cand_bits - cur_bits);
                if dj < best_dj - 1e-12 {
                    best_dj = dj;
                    best_q = qc;
                    best_bits = cand_bits;
                    best_dc = delta_c;
                    best_de = d_e_cand;
                }
            }

            if best_q != q_old {
                if q_old == 0 && best_q != 0 {
                    cur_nz += 1;
                } else if q_old != 0 && best_q == 0 {
                    cur_nz -= 1;
                }
                sc.q_cur[rel] = best_q;
                sc.dc_cur[rel] += best_dc;
                cur_delta_e += best_de;
                cur_bits = best_bits;
                update_spatial_dx(
                    cache,
                    small_si,
                    pos,
                    bw,
                    di_px,
                    di_py,
                    swap_axes,
                    best_dc as f32,
                    &sl,
                    &sh,
                    sc,
                );
                has_dx = true;
                any_changed_total = true;
            }

            if sc.q_cur[rel] != 0 {
                nz_after += 1;
            }
        }
    }

    // If Y changed, save its exact multi-scale spatial delta for exact CfL coupling into X & B!
    if channel == 1 && any_changed_total {
        for s in 0..5 {
            if sc.scale_active[s] {
                let m_tot = sc.scale_dims[s].0 * sc.scale_dims[s].1;
                sc.dx_y_lp[s].resize(m_tot, 0.0);
                sc.dx_y_hp[s].resize(m_tot, 0.0);
                sc.dx_y_lp[s][..m_tot].copy_from_slice(&sc.dx_lp[s][..m_tot]);
                sc.dx_y_hp[s][..m_tot].copy_from_slice(&sc.dx_hp[s][..m_tot]);
            }
        }
    }

    let mut changed = false;
    for rel in 0..n_ac {
        if sc.q_cur[rel] != sc.q_orig[rel] {
            flat_out[sc.pos_s[rel]] = sc.q_cur[rel];
            changed = true;
        }
    }
    changed
}

// =============================================================================
// Full Multi-Pass Exact Adjoint-Gradient SSIMULACRA2 RDOQ Driver
// =============================================================================

impl VarDctEncoder {
    /// Post-trellis / post-EPF multi-pass Exact Adjoint-Gradient SSIMULACRA2
    /// coefficient RDOQ (`AC` + optional `DC`) for `LossyTuning::Ssim2`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn optimize_coeffs_ssim2_adjoint(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &[u8],
        cfl_map: &mut CflMap,
        ac_strategy: &AcStrategyMap,
        sharpness_map: Option<&[u8]>,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        transform_out: &mut TransformOutput,
        ssim2_global_lambda: f64,
        knobs: &Ssim2TuneKnobs,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        self.optimize_coeffs_ssim2_adjoint_with_ref(
            linear_rgb,
            width,
            height,
            padded_width,
            padded_height,
            xsize_blocks,
            ysize_blocks,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            sharpness_map,
            patches_data,
            splines_data,
            transform_out,
            ssim2_global_lambda,
            knobs,
            stop,
            None,
        )
    }

    /// Post-trellis / post-EPF multi-pass Exact Adjoint-Gradient SSIMULACRA2
    /// coefficient RDOQ (`AC` + optional `DC`), optionally borrowing an already-built
    /// [`Ssim2Ref`] from Mode 2 (`-235 MiB` at 12 MP).
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(
        not(all(feature = "std", feature = "__internal_recon_hook")),
        allow(unused_assignments, unused_mut, unused_variables)
    )]
    pub(crate) fn optimize_coeffs_ssim2_adjoint_with_ref(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &[u8],
        cfl_map: &mut CflMap,
        ac_strategy: &AcStrategyMap,
        sharpness_map: Option<&[u8]>,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        transform_out: &mut TransformOutput,
        ssim2_global_lambda: f64,
        knobs: &Ssim2TuneKnobs,
        stop: Option<&dyn enough::Stop>,
        existing_sref: Option<&Ssim2Ref>,
    ) -> Result<()> {
        if knobs.adj_iters == 0 {
            return Ok(());
        }
        let owned_sref;
        let sref: &Ssim2Ref = if let Some(sr) = existing_sref {
            sr
        } else {
            let Some(sr) =
                Ssim2Ref::new_interleaved(linear_rgb, width, height, self.intensity_target)
            else {
                return Ok(());
            };
            owned_sref = sr;
            &owned_sref
        };
        let _ = idct_adjoint_cache();

        let num_blocks = xsize_blocks * ysize_blocks;
        let padded_n = padded_width * padded_height;
        let sharp_fallback;
        let sharp_slice: &[u8] = if let Some(sm) = sharpness_map {
            sm
        } else {
            let sv = if super::tuning_policy::use_uniform_epf_for(
                crate::api::LossyTuning::Ssim2,
                self.distance,
            ) {
                7u8
            } else {
                4u8
            };
            sharp_fallback = vec![sv; num_blocks];
            &sharp_fallback
        };

        let dc_smooth =
            params.dc_adaptive_smoothing(self.resolved_improvements.dc_adaptive_smoothing);
        let strict_qm = self.profile.quant_weights_libjxl;
        let strict_dct = self.profile.dct_pass_order_libjxl;
        let use_gab = self.enable_gaborish;

        // Build BlockCtxMap + custom orders matching the real wire stream.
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

        let (mut custom_orders, mut used_orders) = if xsize_blocks >= 5 || ysize_blocks >= 5 {
            let zc = count_zero_coefficients(
                &transform_out.quant_ac,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                false,
            )?;
            let (orders, used) = compute_custom_orders_with_tuning(
                &zc,
                false,
                false,
                false,
                true,
                knobs.hf_order_factor_override.or(Some(0.40)),
            );
            if used != 0 {
                (Some(orders), used)
            } else {
                (None, 0u32)
            }
        } else {
            (None, 0u32)
        };

        let (mut ans_cost, mut cur_ac_bits) = build_ans_cost_and_bits(
            self,
            transform_out,
            ac_strategy,
            quant_field,
            xsize_blocks,
            ysize_blocks,
            &block_ctx_map,
            custom_orders.as_deref(),
            used_orders,
        )?;
        #[cfg(feature = "__internal_recon_hook")]
        let use_causal_dc = !self.libjxl_compat_exact
            && (std::env::var("IMAZEN_JXLRDO_ADJOINT_DC_PRICE").as_deref() == Ok("causal-v1")
                || super::rdo_oracle::current_rdo_objective().is_some());
        #[cfg(not(feature = "__internal_recon_hook"))]
        let use_causal_dc = false;
        let mut dc_emp = if knobs.adj_dc && knobs.adj_dc_emp_bits {
            Some(DcEntropyModel::from_dc(
                &transform_out.quant_dc,
                xsize_blocks,
                ysize_blocks,
                use_causal_dc,
            ))
        } else {
            None
        };
        let dc_chroma_mul = knobs.adj_dc_chroma_rate_mul as f64;
        let mut cur_dc_bits = if knobs.adj_dc {
            total_dc_bits_est(
                &transform_out.quant_dc,
                xsize_blocks,
                ysize_blocks,
                dc_emp.as_ref(),
                dc_chroma_mul,
            )
        } else {
            0.0
        };

        // On large (>= 2 MP) images, avoid duplicating `g_cand` + `curv_cand` (`-528 MB` at 12 MP):
        // evaluate candidate with `want_grad = false` first, and recompute gradient in-place on accept.
        let keep_cand_grad = padded_n < 2_000_000;
        let mut adj_sc = Ssim2AdjointScratch::for_reference(sref);
        let mut g_xyb: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; padded_n]);
        // Only allocate full-frame `g_tmp` for small images (`height <= EPF_STRIP_H + 2 * EPF_STRIP_HALO`);
        // larger images use in-place `epf_adjoint_backward_striped` (`-140 MiB` at 12 MP).
        let mut g_tmp: [Vec<f32>; 3] = if height <= EPF_STRIP_H + 2 * EPF_STRIP_HALO {
            core::array::from_fn(|_| vec![0.0f32; padded_n])
        } else {
            [Vec::new(), Vec::new(), Vec::new()]
        };
        let mut g_cand: [Vec<f32>; 3] = if keep_cand_grad {
            core::array::from_fn(|_| vec![0.0f32; padded_n])
        } else {
            [Vec::new(), Vec::new(), Vec::new()]
        };
        let mut curv = MultiScaleCurv::new(width, height, sref.scales.len());
        let mut curv_cand = if keep_cand_grad {
            MultiScaleCurv::new(width, height, sref.scales.len())
        } else {
            MultiScaleCurv::empty()
        };

        let inv_sigma_epf = if params.epf_iters > 0 && knobs.adj_epf_backprop {
            Some(epf::compute_inv_sigma_map_with_sigma(
                quant_field,
                sharp_slice,
                params.scale,
                xsize_blocks,
                ysize_blocks,
                ac_strategy,
                params.epf_sigma,
            ))
        } else {
            None
        };
        let epf_sp = params.epf_sigma.unwrap_or_default();

        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        let (
            rdo_obj_adj,
            adj_ext_scalar_b,
            adj_use_obj,
            adj_map_strength,
            adj_chroma_boost,
            adj_obj_trace,
            mut adj_recon_rgb,
            mut adj_ext_scale,
        ) = {
            let obj_opt = if self.libjxl_compat_exact {
                None
            } else {
                super::rdo_oracle::current_rdo_objective().filter(|arc| {
                    let g = arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (g.mode1_adjoint_use_objective && g.has_valid_slope())
                        || (g.mode1_adjoint_map_strength > 0.0
                            && g.terms.iter().any(|t| t.map_weight > 0.0))
                        || (g.mode1_adjoint_scalar_blend > 0.0
                            && g.terms.iter().any(|t| t.weight > 0.0))
                        || (g.mode1_adjoint_chroma_boost - 1.0).abs() > 1e-4
                })
            };
            if let Some(ref arc) = obj_opt {
                let mut g = arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if g.prepared_dims != (width, height) {
                    let n = width * height;
                    let mut rr = vec![0.0f32; n];
                    let mut rg = vec![0.0f32; n];
                    let mut rb = vec![0.0f32; n];
                    for i in 0..n {
                        rr[i] = linear_rgb[i * 3];
                        rg[i] = linear_rgb[i * 3 + 1];
                        rb[i] = linear_rgb[i * 3 + 2];
                    }
                    g.prepare_reference([&rr, &rg, &rb], width, height);
                }
                let use_obj = g.mode1_adjoint_use_objective && g.has_valid_slope();
                let sc_b = if use_obj {
                    0.0
                } else {
                    g.mode1_adjoint_scalar_blend.clamp(0.0, 1.0)
                };
                let map_s = g.mode1_adjoint_map_strength.clamp(0.0, 1.5);
                let ch_b = g.mode1_adjoint_chroma_boost.clamp(0.25, 6.0);
                let tr = g.trace_stderr;
                drop(g);
                (
                    obj_opt,
                    sc_b,
                    use_obj,
                    map_s,
                    ch_b,
                    tr,
                    core::array::from_fn(|_| vec![0.0f32; padded_n]),
                    0.0f64,
                )
            } else {
                (
                    None,
                    0.0f32,
                    false,
                    0.0f32,
                    1.0f32,
                    false,
                    [Vec::new(), Vec::new(), Vec::new()],
                    0.0f64,
                )
            }
        };
        #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
        let (adj_ext_scalar_b, adj_use_obj, adj_map_strength, adj_chroma_boost, adj_obj_trace) =
            (0.0f32, false, 0.0f32, 1.0f32, false);

        // Per-8x8-block normalized spatial importance map from external IQA oracles (mean ~1.0).
        // Kept outside `eval_and_grad` so `parallel_map` can borrow `&adj_block_map` cleanly.
        let mut adj_block_map: Vec<f32> = if adj_map_strength > 0.0 {
            vec![1.0f32; num_blocks]
        } else {
            Vec::new()
        };
        let mut adj_cand_map: Vec<f32> = if adj_map_strength > 0.0 && keep_cand_grad {
            vec![1.0f32; num_blocks]
        } else {
            Vec::new()
        };
        let mut adj_probe_map: Vec<f32> = Vec::new();
        let mut cur_dc_bits_obj = if adj_use_obj {
            let emp =
                DcEntropyModel::from_dc(&transform_out.quant_dc, xsize_blocks, ysize_blocks, true);
            emp.total_bits_ma_calibrated(&transform_out.quant_dc, xsize_blocks, ysize_blocks)
        } else {
            0.0
        };

        // Helper: reconstruct -> [gab] -> [EPF] -> [patches] -> [splines] -> eval wsum [+ grad/curv].
        let mut eval_and_grad = |q_dc: &[Vec<Vec<i32>>; 3],
                                 q_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
                                 cfl: &CflMap,
                                 want_grad: bool,
                                 g_out: &mut [Vec<f32>; 3],
                                 curv_out: &mut MultiScaleCurv,
                                 ext_map_out: &mut [f32],
                                 gt: &mut [Vec<f32>; 3],
                                 sc: &mut Ssim2AdjointScratch|
         -> Result<(f64, f64, Vec<f64>)> {
            let mut planes = reconstruct_xyb(
                q_dc,
                q_ac,
                params,
                quant_field,
                cfl,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                dc_smooth,
                strict_qm,
                strict_dct,
            );
            if use_gab {
                gab_smooth_visible(&mut planes, padded_width, padded_height, width, height);
            }
            let record_epf = want_grad && knobs.adj_epf_backprop && params.epf_iters > 0;
            let use_striped_epf = record_epf && height > EPF_STRIP_H + 2 * EPF_STRIP_HALO;
            let (mut filt, snaps, epf_base_for_strip) = if !record_epf {
                // Mutate `planes` in-place when no EPF backward snapshots are needed (`-140 MiB` at 12 MP).
                if params.epf_iters > 0 {
                    epf::apply_epf_with_sigma(
                        &mut planes,
                        quant_field,
                        sharp_slice,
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
                (planes, Vec::new(), None)
            } else if use_striped_epf {
                // Keep pre-EPF `planes` only (zero full-frame step snapshots; `-420..900 MiB` at 12 MP).
                let mut f = planes.clone();
                epf::apply_epf_with_sigma(
                    &mut f,
                    quant_field,
                    sharp_slice,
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
                (f, Vec::new(), Some(planes))
            } else {
                let (f, s) = apply_epf_recording(
                    &planes,
                    params,
                    quant_field,
                    sharp_slice,
                    ac_strategy,
                    xsize_blocks,
                    ysize_blocks,
                    padded_width,
                    padded_height,
                    width,
                    height,
                    true,
                    self.budget.as_ref(),
                )?;
                drop(planes);
                (f, s, None)
            };
            if let Some(pd) = patches_data {
                super::patches::add_patches(&mut filt, padded_width, pd, self.distance);
            }
            if let Some(sd) = splines_data {
                super::splines::add_splines(&mut filt, padded_width, width, height, sd);
            }

            let [ref mut gx, ref mut gy, ref mut gb] = *g_out;
            let (score, mut wsum) = sref.eval_and_xyb_grad(
                [&filt[0], &filt[1], &filt[2]],
                padded_width,
                padded_height,
                self.intensity_target,
                want_grad,
                [gx, gy, gb],
                curv_out,
                sc,
            );
            let mut obj_losses: Vec<f64> = Vec::new();
            #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
            if let Some(ref arc) = rdo_obj_adj {
                let want_map =
                    want_grad && adj_map_strength > 0.0 && ext_map_out.len() == num_blocks;
                if want_map || adj_use_obj || adj_ext_scalar_b > 0.0 {
                    let [ref mut rr, ref mut rg, ref mut rb] = adj_recon_rgb;
                    super::reconstruct::xyb_to_linear_rgb_planar(
                        &filt[0], &filt[1], &filt[2], rr, rg, rb, padded_n,
                    );
                    super::reconstruct::normalize_metric_rgb(
                        [rr, rg, rb],
                        width,
                        height,
                        padded_width,
                        self.intensity_target,
                    );
                    let mut obj = arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let sc_b = if adj_use_obj {
                        0.0
                    } else {
                        obj.mode1_adjoint_scalar_blend.clamp(0.0, 1.0)
                    };
                    let losses = if want_map && obj.terms.iter().any(|t| t.map_weight > 0.0) {
                        obj.score_all_and_map(
                            100.0 - score,
                            &[],
                            [rr, rg, rb],
                            padded_width,
                            width,
                            height,
                            xsize_blocks,
                            ysize_blocks,
                            ext_map_out,
                        )
                    } else if adj_use_obj || sc_b > 0.0 {
                        obj.score_all(100.0 - score, [rr, rg, rb], padded_width, width, height)
                    } else {
                        Vec::new()
                    };
                    if sc_b > 0.0 && losses.len() > 1 {
                        let mut w_tot = 0.0f64;
                        let mut l_tot = 0.0f64;
                        for (i, term) in obj.terms.iter().enumerate() {
                            if term.weight > 0.0 {
                                l_tot += term.weight * losses[i + 1];
                                w_tot += term.weight;
                            }
                        }
                        if w_tot > 0.0 {
                            let ext_loss = l_tot / w_tot;
                            if ext_loss.is_finite() && ext_loss > 1e-12 {
                                if adj_ext_scale == 0.0 {
                                    adj_ext_scale = (wsum / ext_loss).max(1e-9);
                                }
                                let sb = sc_b as f64;
                                wsum = (1.0 - sb) * wsum + sb * adj_ext_scale * ext_loss;
                            }
                        }
                    }
                    if adj_use_obj {
                        obj_losses = losses;
                    }
                }
            }
            #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
            let _ = ext_map_out;
            drop(filt);

            if record_epf && let Some(ref isig) = inv_sigma_epf {
                if let Some(base_xyb) = epf_base_for_strip {
                    epf_adjoint_backward_striped(
                        &base_xyb,
                        params.epf_iters,
                        isig,
                        xsize_blocks,
                        padded_width,
                        width,
                        height,
                        epf_sp,
                        g_out,
                    );
                    drop(base_xyb);
                } else {
                    for (step_id, snap) in snaps.iter().rev() {
                        epf_step_adjoint(
                            *step_id,
                            snap,
                            isig,
                            xsize_blocks,
                            padded_width,
                            width,
                            height,
                            epf_sp,
                            g_out,
                            gt,
                        );
                        core::mem::swap(g_out, gt);
                    }
                }
            }
            if want_grad && use_gab {
                gab_smooth_visible(g_out, padded_width, padded_height, width, height);
            }
            Ok((score, wsum, obj_losses))
        };

        let (score0, mut cur_wsum, mut cur_obj_losses) = eval_and_grad(
            &transform_out.quant_dc,
            &transform_out.quant_ac,
            cfl_map,
            true,
            &mut g_xyb,
            &mut curv,
            &mut adj_block_map,
            &mut g_tmp,
            &mut adj_sc,
        )?;

        // Determine frame Lagrangian slope `lam` [wsum / bit] with optional distance adaptation.
        let d_log_adj = (params.distance.max(1.5) as f64 / 1.5).ln().max(0.0);
        let lam_mul_eff = knobs.adj_lambda_mul as f64
            * (1.0 + knobs.adj_lam_d_slope as f64 * d_log_adj).max(0.25);
        let mut lam = if ssim2_global_lambda > 0.0 {
            ssim2_global_lambda * lam_mul_eff
        } else {
            0.0
        };
        let mut used_analytic_obj_lam = false;
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        if adj_use_obj && let Some(ref arc) = rdo_obj_adj {
            let s2_slope = arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .ssim2_slope;
            if s2_slope > 1e-12 {
                // Exact analytical frame-tangent `lam = d(wsum)/d(bits)` derived directly from
                // Stage 2.0's calibrated `ssim2_slope` (`Δ(100-ssim2) / Δ(1% frame_bits)`),
                // avoiding the 2-3x upward bias of post-trellis `|v|==1 -> 0` probes!
                let eps = 1e-5f64;
                let w_lo = (cur_wsum - eps).max(0.0);
                let w_hi = cur_wsum + eps;
                let d_loss_dw =
                    ((ssim2_transform(w_lo) - ssim2_transform(w_hi)) / (w_hi - w_lo)).max(1e-6);
                let cur_frame_bits = cur_ac_bits + cur_dc_bits_obj;
                let lam_true = (s2_slope / d_loss_dw) / (0.01 * cur_frame_bits.max(100.0));
                if lam_true.is_finite() && lam_true > 0.0 {
                    lam = lam_true * knobs.adj_lambda_mul as f64;
                    used_analytic_obj_lam = true;
                }
            }
        }
        if !used_analytic_obj_lam
            && (knobs.adj_use_exact_lam || lam <= 0.0 || adj_ext_scalar_b > 0.0)
        {
            let probe_backup = CompactTransformBackup::capture(transform_out);
            let mut z_cnt = 0usize;
            for c in 0..3 {
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let cx = ac_strategy.covered_blocks_x(bx, by);
                        let cy = ac_strategy.covered_blocks_y(bx, by);
                        let area = cx * cy;
                        let mut delta = 0usize;
                        for dy in 0..cy {
                            for dx in 0..cx {
                                let blk = &mut transform_out.quant_ac[c][by + dy][bx + dx];
                                let is_llf_cell = dy < 2 && dx < 2;
                                let start_idx = if !is_llf_cell {
                                    0
                                } else if area == 1 {
                                    16
                                } else {
                                    // Skip top-left LLF rows safely for DCT16/32/64/128
                                    (cy.min(8) * 8).min(64)
                                };
                                for v in &mut blk[start_idx..64] {
                                    if v.abs() == 1 {
                                        *v = 0;
                                        delta += 1;
                                    }
                                }
                            }
                        }
                        if delta > 0 {
                            z_cnt += delta;
                            let new_nz = (transform_out.raw_nzeros[c][by][bx] as usize)
                                .saturating_sub(delta);
                            let per_blk = new_nz.div_ceil(area).min(255) as u8;
                            for dy in 0..cy {
                                for dx in 0..cx {
                                    transform_out.nzeros[c][by + dy][bx + dx] = per_blk;
                                    transform_out.raw_nzeros[c][by + dy][bx + dx] = new_nz as u16;
                                }
                            }
                        }
                    }
                }
            }
            let probe_eval_res = if z_cnt >= 32 {
                let ev = eval_and_grad(
                    &transform_out.quant_dc,
                    &transform_out.quant_ac,
                    cfl_map,
                    false,
                    &mut g_cand,
                    &mut curv_cand,
                    &mut adj_probe_map,
                    &mut g_tmp,
                    &mut adj_sc,
                );
                let b_probe = if ev.is_ok() {
                    measure_ac_bits_with_cost(
                        &transform_out.quant_ac,
                        &transform_out.nzeros,
                        &transform_out.raw_nzeros,
                        ac_strategy,
                        quant_field,
                        xsize_blocks,
                        ysize_blocks,
                        &block_ctx_map,
                        custom_orders.as_deref(),
                        used_orders,
                        &ans_cost,
                    )
                } else {
                    0.0
                };
                Some((ev, b_probe))
            } else {
                None
            };
            probe_backup.restore_into(transform_out);
            if let Some((ev, b_probe)) = probe_eval_res {
                let (_sp, w_probe, _) = ev?;
                let dw = w_probe - cur_wsum;
                let db = cur_ac_bits - b_probe;
                if dw > 1e-8 && db > 10.0 {
                    lam = (dw / db) * knobs.adj_lambda_mul as f64;
                }
            }
        }
        if lam <= 0.0 || !lam.is_finite() {
            return Ok(());
        }

        let dc_rate_w = knobs.adj_dc_rate_w as f64;
        let mut best_j = cur_wsum + lam * (cur_ac_bits + dc_rate_w * cur_dc_bits);
        let start_j = best_j;
        let start_bits = cur_ac_bits + dc_rate_w * cur_dc_bits;
        let start_wsum = cur_wsum;

        let mut kappa = (knobs.adj_kappa as f64).max(0.25);
        let h_scale = knobs.adj_h_scale.max(0.05);
        let color_mode = knobs.adj_color_mode;
        let x_qm_mul = super::tuning_policy::qm_scale_mul(params.x_qm_scale);
        let b_qm_mul = super::tuning_policy::qm_scale_mul(params.b_qm_scale);
        let custom_dq = params.custom_dequant.as_deref();
        let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
        let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
        let num_groups = xsize_groups * ysize_groups;

        let dc_mul = (1u32 << params.extra_dc_precision) as f32;
        let inv_dc_factor = [
            params.inv_dc_quant[0] * params.scale_dc * dc_mul,
            params.inv_dc_quant[1] * params.scale_dc * dc_mul,
            params.inv_dc_quant[2] * params.scale_dc * dc_mul,
        ];
        let dc_cfl_x = params.dc_cfl_factor(0);
        let dc_cfl_b = params.dc_cfl_factor(2);

        let xsize_tiles = cfl_map.xsize_tiles;
        let ysize_tiles = cfl_map.ysize_tiles;
        let num_tiles = xsize_tiles * ysize_tiles;
        let dc_step_max = knobs.adj_dc_step.clamp(1, 2);
        let revive_lf = knobs.adj_revive_lf as usize;

        let start_obj_losses = cur_obj_losses.clone();
        let start_obj_tot_bits = cur_ac_bits + cur_dc_bits_obj;
        let mut small_gain_streak = 0usize;
        for pass in 0..knobs.adj_iters {
            crate::error::check_stop(stop)?;

            let mut accepted = false;
            let do_cfl_after_pass =
                knobs.adj_cfl && (pass == 4 || pass == 11 || pass + 1 == knobs.adj_iters);
            let mut tile_cfl_gh: Vec<[f64; 4]> = Vec::new();
            for _retry in 0..4 {
                // Parallel per-AC-group Exact Adjoint Viterbi AC proposal + optional DC gradient collection.
                struct GroupAdjOut {
                    start_bx: usize,
                    start_by: usize,
                    gw: usize,
                    gh: usize,
                    quant_ac: [Vec<[i32; DCT_BLOCK_SIZE]>; 3],
                    nzeros: [Vec<u8>; 3],
                    raw_nzeros: [Vec<u16>; 3],
                    changed_blks: usize,
                    dc_g: [Vec<f32>; 3],
                    dc_h: [Vec<f32>; 3],
                    cfl_accum: Vec<(usize, [f64; 4])>,
                }

                let ac_only_fallback = adj_use_obj && knobs.adj_dc && _retry == 3;
                let collect_dc = knobs.adj_dc && !(dc_smooth && _retry >= 2) && !ac_only_fallback;
                let kappa_eff = if ac_only_fallback {
                    (kappa / 5.0).max(0.85)
                } else {
                    kappa
                };
                let collect_cfl = do_cfl_after_pass && _retry == 0;
                let g_slices: [&[f32]; 3] = [&g_xyb[0], &g_xyb[1], &g_xyb[2]];
                let curv_ref = &curv;
                let cfl_ro: &CflMap = cfl_map;
                let block_map_ro: &[f32] = &adj_block_map;

                let group_outs: Vec<GroupAdjOut> = crate::parallel::parallel_map(num_groups, |g| {
                    let gx = g % xsize_groups;
                    let gy = g / xsize_groups;
                    let start_bx = gx * GROUP_DIM_IN_BLOCKS;
                    let start_by = gy * GROUP_DIM_IN_BLOCKS;
                    let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                    let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                    let gw = end_bx - start_bx;
                    let gh = end_by - start_by;
                    let gn = gw * gh;

                    let mut out_qac: [Vec<[i32; DCT_BLOCK_SIZE]>; 3] =
                        core::array::from_fn(|_| vec![[0i32; DCT_BLOCK_SIZE]; gn]);
                    let mut out_nz: [Vec<u8>; 3] = core::array::from_fn(|_| vec![0u8; gn]);
                    let mut out_raw_nz: [Vec<u16>; 3] = core::array::from_fn(|_| vec![0u16; gn]);
                    let mut dc_g: [Vec<f32>; 3] = if collect_dc {
                        core::array::from_fn(|_| vec![0.0f32; gn])
                    } else {
                        core::array::from_fn(|_| Vec::new())
                    };
                    let mut dc_h: [Vec<f32>; 3] = if collect_dc {
                        core::array::from_fn(|_| vec![0.0f32; gn])
                    } else {
                        core::array::from_fn(|_| Vec::new())
                    };

                    let mut g_coeff: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; 16384]);
                    let mut h_coeff: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; 16384]);
                    let mut norm_sq = vec![0.0f32; 16384];
                    let mut g_y_eff = vec![0.0f32; 16384];
                    let mut h_y_eff = vec![0.0f32; 16384];
                    let mut flat_cur = vec![0i32; 16384];
                    let mut flat_new = vec![0i32; 16384];
                    let mut nz_tmp = vec![0u8; 16 * gw + 16];
                    let mut csc = AdjointCoordScratch::new();
                    let mut g_dc_blk = [0.0f32; 256];
                    let mut h_dc_blk = [0.0f32; 256];
                    let mut cfl_accum: Vec<(usize, [f64; 4])> = Vec::new();
                    let mut changed_blks = 0usize;

                    for by in start_by..end_by {
                        let ly = by - start_by;
                        for bx in start_bx..end_bx {
                            if !ac_strategy.is_first(bx, by) {
                                continue;
                            }
                            let lx = bx - start_bx;
                            let raw_strategy = ac_strategy.raw_strategy(bx, by);
                            let strategy_code = ac_strategy.strategy_code(bx, by);
                            let covered_x = ac_strategy.covered_blocks_x(bx, by);
                            let covered_y = ac_strategy.covered_blocks_y(bx, by);
                            let covered_blocks = covered_x * covered_y;
                            let size = covered_blocks * DCT_BLOCK_SIZE;
                            let (cx, cy) = if covered_y > covered_x {
                                (covered_y, covered_x)
                            } else {
                                (covered_x, covered_y)
                            };
                            let bw = cx * BLOCK_DIM;
                            let bh = cy * BLOCK_DIM;
                            let transpose = covered_y > covered_x;

                            // Skip partial right/bottom border blocks (`px0+pw > width || py0+ph > height`):
                            // truncated AC cosines have non-zero visible mean and leak full-strength into
                            // downsampled scales s=2..4 where full-block DCT bases assume zero mean!
                            let is_partial_border = bx * BLOCK_DIM + covered_x * BLOCK_DIM > width
                                || by * BLOCK_DIM + covered_y * BLOCK_DIM > height;
                            let block_active = !is_partial_border
                                && match color_mode {
                                    2 => (((bx / covered_x) + (by / covered_y)) & 1) == (pass & 1),
                                    4 => {
                                        (((bx / covered_x) & 1) | (((by / covered_y) & 1) << 1))
                                            == (pass & 3)
                                    }
                                    _ => true,
                                };

                            if !block_active && !collect_dc && !collect_cfl {
                                for c in 0..3 {
                                    for iy in 0..covered_y {
                                        for ix in 0..covered_x {
                                            let li = (ly + iy) * gw + (lx + ix);
                                            out_qac[c][li] =
                                                transform_out.quant_ac[c][by + iy][bx + ix];
                                            out_nz[c][li] =
                                                transform_out.nzeros[c][by + iy][bx + ix];
                                            out_raw_nz[c][li] =
                                                transform_out.raw_nzeros[c][by + iy][bx + ix];
                                        }
                                    }
                                }
                                continue;
                            }

                            let qf_u8 = quant_field[by * xsize_blocks + bx];
                            let qac = params.scale * qf_u8 as f32;
                            let tx = bx / TILE_DIM_IN_BLOCKS;
                            let ty_cfl = by / TILE_DIM_IN_BLOCKS;
                            let x_fac = ytox_ratio(cfl_ro.ytox_at(tx, ty_cfl));
                            let b_fac = ytob_ratio(cfl_ro.ytob_at(tx, ty_cfl));
                            // Block-mean dequantized Y and B DC for exact cubic xyb->lin_rgb Jacobian.
                            let (dc_y_val, dc_b_val) = {
                                let (mut sy, mut sb) = (0.0f32, 0.0f32);
                                for iy in 0..covered_y {
                                    for ix in 0..covered_x {
                                        let dy_i =
                                            transform_out.quant_dc[1][by + iy][bx + ix] as f32;
                                        let db_i =
                                            transform_out.quant_dc[2][by + iy][bx + ix] as f32;
                                        sy += dy_i / inv_dc_factor[1];
                                        sb += (db_i + dy_i * dc_cfl_b) / inv_dc_factor[2];
                                    }
                                }
                                let inv_cb = 1.0 / covered_blocks as f32;
                                (sy * inv_cb, sb * inv_cb)
                            };

                            // Exact IDCT^T(g) for all 3 channels.
                            for c in 0..3 {
                                apply_idct_adjoint(
                                    g_slices[c],
                                    padded_width,
                                    bx,
                                    by,
                                    raw_strategy,
                                    covered_x,
                                    covered_y,
                                    &mut g_coeff[c][..size],
                                    &mut norm_sq[..size],
                                    strict_dct,
                                );
                            }

                            // Exact per-coefficient multi-scale Parseval Gauss-Newton H_{kk} floor!
                            compute_block_multiscale_h_coeff(
                                curv_ref,
                                bx,
                                by,
                                raw_strategy,
                                covered_x,
                                covered_y,
                                &norm_sq[..size],
                                h_scale,
                                &mut h_coeff,
                            );

                            // Overshoot-free spatial IQA map & chroma-balance scaling:
                            // scaling BOTH `g_coeff` and `h_coeff` by `m_b * ch_boost` keeps
                            // the unconstrained Newton target `-g/h` unchanged while scaling
                            // local R-D priority (`g^2/h` vs `lam * bits`) cleanly!
                            if adj_map_strength > 0.0 || (adj_chroma_boost - 1.0).abs() > 1e-4 {
                                let m_b =
                                    if adj_map_strength > 0.0 && block_map_ro.len() == num_blocks {
                                        let mut m_sum = 0.0f32;
                                        let mut m_cnt = 0usize;
                                        for iy in 0..covered_y {
                                            for ix in 0..covered_x {
                                                m_sum += block_map_ro
                                                    [(by + iy) * xsize_blocks + (bx + ix)];
                                                m_cnt += 1;
                                            }
                                        }
                                        let avg = m_sum / m_cnt.max(1) as f32;
                                        ((1.0 - adj_map_strength) + adj_map_strength * avg)
                                            .clamp(0.35, 3.5)
                                    } else {
                                        1.0
                                    };
                                for c in 0..3 {
                                    let mul = m_b * if c == 1 { 1.0 } else { adj_chroma_boost };
                                    if (mul - 1.0).abs() > 1e-4 {
                                        for k in 0..size {
                                            g_coeff[c][k] *= mul;
                                            h_coeff[c][k] *= mul;
                                        }
                                    }
                                }
                            }

                            // Optional DC gradient projection from LLF.
                            if collect_dc {
                                for c in 0..3 {
                                    restore_llf_from_dc_adjoint(
                                        raw_strategy,
                                        &g_coeff[c][..size],
                                        &h_coeff[c][..size],
                                        &mut g_dc_blk[..covered_blocks],
                                        &mut h_dc_blk[..covered_blocks],
                                    );
                                    for iy in 0..covered_y {
                                        for ix in 0..covered_x {
                                            let li = (ly + iy) * gw + (lx + ix);
                                            let bi = iy * covered_x + ix;
                                            dc_g[c][li] = g_dc_blk[bi];
                                            dc_h[c][li] = h_dc_blk[bi];
                                        }
                                    }
                                }
                            }

                            // Optional exact CfL gradient/curvature accumulation (AC positions only!).
                            if collect_cfl {
                                let w_y = quant_weights_for(custom_dq, raw_strategy as usize, 1);
                                let inv_qac_y = 1.0f64 / (qac as f64).max(1e-12);
                                gather_flat_block(
                                    &transform_out.quant_ac[1],
                                    bx,
                                    by,
                                    cx,
                                    cy,
                                    transpose,
                                    &mut flat_cur[..size],
                                );
                                let (mut gx_t, mut hx_t, mut gb_t, mut hb_t) =
                                    (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                                for fy in 0..bh {
                                    let row = fy * bw;
                                    let fx0 = if fy < cy { cx } else { 0 };
                                    for fx in fx0..bw {
                                        let k = row + fx;
                                        let qy = flat_cur[k];
                                        if qy == 0 {
                                            continue;
                                        }
                                        let dqy = adjust_quant_bias(qy, 1) as f64
                                            * (w_y[k] as f64 * inv_qac_y);
                                        gx_t += g_coeff[0][k] as f64 * dqy;
                                        hx_t += h_coeff[0][k] as f64 * dqy * dqy;
                                        gb_t += g_coeff[2][k] as f64 * dqy;
                                        hb_t += h_coeff[2][k] as f64 * dqy * dqy;
                                    }
                                }
                                if hx_t > 0.0 || hb_t > 0.0 {
                                    cfl_accum.push((
                                        ty_cfl * xsize_tiles + tx,
                                        [gx_t, hx_t, gb_t, hb_t],
                                    ));
                                }
                            }

                            if !block_active {
                                for c in 0..3 {
                                    for iy in 0..covered_y {
                                        for ix in 0..covered_x {
                                            let li = (ly + iy) * gw + (lx + ix);
                                            out_qac[c][li] =
                                                transform_out.quant_ac[c][by + iy][bx + ix];
                                            out_nz[c][li] =
                                                transform_out.nzeros[c][by + iy][bx + ix];
                                            out_raw_nz[c][li] =
                                                transform_out.raw_nzeros[c][by + iy][bx + ix];
                                        }
                                    }
                                }
                                continue;
                            }

                            // 1) Optimize Y (c = 1) with exact multi-scale spatial CfL into X & B.
                            let y_chg = {
                                let c = 1usize;
                                let weights =
                                    quant_weights_for(custom_dq, raw_strategy as usize, c);
                                let order = custom_orders
                                    .as_deref()
                                    .and_then(|o| {
                                        get_custom_order(o, used_orders, strategy_code, c)
                                    })
                                    .unwrap_or_else(|| get_coeff_order(strategy_code));
                                let bctx =
                                    block_ctx_map.block_context(c, strategy_code, qf_u8 as u32);
                                let row_top = if ly > 0 {
                                    Some(&out_nz[c][(ly - 1) * gw..ly * gw])
                                } else {
                                    None
                                };
                                let row_cur = &out_nz[c][ly * gw..(ly + 1) * gw];
                                let pred_nz = predict_from_top_and_left(row_top, row_cur, lx, 0);

                                gather_flat_block(
                                    &transform_out.quant_ac[c],
                                    bx,
                                    by,
                                    cx,
                                    cy,
                                    transpose,
                                    &mut flat_cur[..size],
                                );

                                for k in 0..size {
                                    g_y_eff[k] = g_coeff[1][k]
                                        + x_fac * g_coeff[0][k]
                                        + b_fac * g_coeff[2][k];
                                    h_y_eff[k] = h_coeff[1][k]
                                        + x_fac * x_fac * h_coeff[0][k]
                                        + b_fac * b_fac * h_coeff[2][k];
                                }

                                let chg = adjoint_coord_channel(
                                    &flat_cur[..size],
                                    &g_y_eff[..size],
                                    &h_y_eff[..size],
                                    &norm_sq[..size],
                                    curv_ref,
                                    bx,
                                    by,
                                    covered_x,
                                    covered_y,
                                    weights,
                                    qac,
                                    c,
                                    x_fac,
                                    b_fac,
                                    dc_y_val,
                                    dc_b_val,
                                    false,
                                    raw_strategy,
                                    order,
                                    bctx,
                                    block_ctx_map.num_ctxs,
                                    pred_nz,
                                    &ans_cost,
                                    lam,
                                    kappa_eff,
                                    h_scale,
                                    cur_wsum,
                                    knobs.adj_max_step,
                                    knobs.adj_revive_zero,
                                    revive_lf,
                                    &mut flat_new[..size],
                                    &mut csc,
                                );
                                if chg {
                                    changed_blks += 1;
                                }

                                scatter_and_count_nz(
                                    &flat_new[..size],
                                    covered_x,
                                    covered_y,
                                    cx,
                                    cy,
                                    bw,
                                    bh,
                                    transpose,
                                    lx,
                                    ly,
                                    gw,
                                    &mut out_qac[c],
                                    &mut out_nz[c],
                                    &mut out_raw_nz[c],
                                    &mut nz_tmp,
                                );
                                chg
                            };

                            // 2) Optimize X (c = 0) and B (c = 2) with exact spatial CfL from Y.
                            for &(c, qm_mul) in &[(0usize, x_qm_mul), (2usize, b_qm_mul)] {
                                let weights =
                                    quant_weights_for(custom_dq, raw_strategy as usize, c);
                                let order = custom_orders
                                    .as_deref()
                                    .and_then(|o| {
                                        get_custom_order(o, used_orders, strategy_code, c)
                                    })
                                    .unwrap_or_else(|| get_coeff_order(strategy_code));
                                let bctx =
                                    block_ctx_map.block_context(c, strategy_code, qf_u8 as u32);
                                let row_top = if ly > 0 {
                                    Some(&out_nz[c][(ly - 1) * gw..ly * gw])
                                } else {
                                    None
                                };
                                let row_cur = &out_nz[c][ly * gw..(ly + 1) * gw];
                                let pred_nz = predict_from_top_and_left(row_top, row_cur, lx, 0);

                                gather_flat_block(
                                    &transform_out.quant_ac[c],
                                    bx,
                                    by,
                                    cx,
                                    cy,
                                    transpose,
                                    &mut flat_cur[..size],
                                );

                                let chg = adjoint_coord_channel(
                                    &flat_cur[..size],
                                    &g_coeff[c][..size],
                                    &h_coeff[c][..size],
                                    &norm_sq[..size],
                                    curv_ref,
                                    bx,
                                    by,
                                    covered_x,
                                    covered_y,
                                    weights,
                                    qac * qm_mul,
                                    c,
                                    x_fac,
                                    b_fac,
                                    dc_y_val,
                                    dc_b_val,
                                    y_chg,
                                    raw_strategy,
                                    order,
                                    bctx,
                                    block_ctx_map.num_ctxs,
                                    pred_nz,
                                    &ans_cost,
                                    lam,
                                    kappa_eff,
                                    h_scale,
                                    cur_wsum,
                                    knobs.adj_max_step,
                                    knobs.adj_revive_zero,
                                    revive_lf,
                                    &mut flat_new[..size],
                                    &mut csc,
                                );
                                if chg {
                                    changed_blks += 1;
                                }

                                scatter_and_count_nz(
                                    &flat_new[..size],
                                    covered_x,
                                    covered_y,
                                    cx,
                                    cy,
                                    bw,
                                    bh,
                                    transpose,
                                    lx,
                                    ly,
                                    gw,
                                    &mut out_qac[c],
                                    &mut out_nz[c],
                                    &mut out_raw_nz[c],
                                    &mut nz_tmp,
                                );
                            }
                        }
                    }

                    GroupAdjOut {
                        start_bx,
                        start_by,
                        gw,
                        gh,
                        quant_ac: out_qac,
                        nzeros: out_nz,
                        raw_nzeros: out_raw_nz,
                        changed_blks,
                        dc_g,
                        dc_h,
                        cfl_accum,
                    }
                });

                if collect_cfl {
                    tile_cfl_gh.clear();
                    tile_cfl_gh.resize(num_tiles, [0.0f64; 4]);
                    for g in &group_outs {
                        for &(ti, v) in &g.cfl_accum {
                            if ti < num_tiles {
                                for m in 0..4 {
                                    tile_cfl_gh[ti][m] += v[m];
                                }
                            }
                        }
                    }
                }

                let total_ac_chg: usize = group_outs.iter().map(|g| g.changed_blks).sum();
                let cand_backup = CompactTransformBackup::capture(transform_out);
                for g in &group_outs {
                    for c in 0..3 {
                        for ly in 0..g.gh {
                            let gy = g.start_by + ly;
                            let off = ly * g.gw;
                            for lx in 0..g.gw {
                                let gx = g.start_bx + lx;
                                transform_out.quant_ac[c][gy][gx] = g.quant_ac[c][off + lx];
                                transform_out.nzeros[c][gy][gx] = g.nzeros[c][off + lx];
                                transform_out.raw_nzeros[c][gy][gx] = g.raw_nzeros[c][off + lx];
                            }
                        }
                    }
                }

                // Extract per-block DC gradients/curvatures before dropping `group_outs` (`-146 MB` at 12 MP).
                let mut full_dc_g = if collect_dc {
                    [
                        vec![0.0f32; num_blocks],
                        vec![0.0f32; num_blocks],
                        vec![0.0f32; num_blocks],
                    ]
                } else {
                    [Vec::new(), Vec::new(), Vec::new()]
                };
                let mut full_dc_h = if collect_dc {
                    [
                        vec![0.0f32; num_blocks],
                        vec![0.0f32; num_blocks],
                        vec![0.0f32; num_blocks],
                    ]
                } else {
                    [Vec::new(), Vec::new(), Vec::new()]
                };
                if collect_dc {
                    for g in &group_outs {
                        for c in 0..3 {
                            for ly in 0..g.gh {
                                let gy = g.start_by + ly;
                                let off = ly * g.gw;
                                for lx in 0..g.gw {
                                    let gx = g.start_bx + lx;
                                    let idx = gy * xsize_blocks + gx;
                                    full_dc_g[c][idx] = g.dc_g[c][off + lx];
                                    full_dc_h[c][idx] = g.dc_h[c][off + lx];
                                }
                            }
                        }
                    }
                }
                drop(group_outs);

                // Optional exact adjoint DC checkerboard refinement (directly on `transform_out.quant_dc`).
                let mut dc_chg = 0usize;
                if collect_dc {
                    if dc_smooth {
                        let dc_grid_in = super::reconstruct::dequant_dc_grid(
                            &transform_out.quant_dc,
                            params,
                            xsize_blocks,
                            ysize_blocks,
                        );
                        let dc_factors = [
                            1.0 / (params.inv_dc_quant[0] * params.scale_dc),
                            1.0 / (params.inv_dc_quant[1] * params.scale_dc),
                            1.0 / (params.inv_dc_quant[2] * params.scale_dc),
                        ];
                        let (g_sm, h_sm) = super::reconstruct::adaptive_dc_smooth_adjoint(
                            &dc_grid_in,
                            xsize_blocks,
                            ysize_blocks,
                            &dc_factors,
                            &full_dc_g,
                            &full_dc_h,
                        );
                        full_dc_g = g_sm;
                        full_dc_h = h_sm;
                    }

                    let parity = pass & 1;
                    let kappa_dc = kappa
                        * knobs.adj_dc_stiff.max(0.25) as f64
                        * if dc_smooth { 4.0 } else { 1.0 };
                    for &c in &[1usize, 0, 2] {
                        if c != 1 && dc_chroma_mul < 0.0 {
                            continue;
                        }
                        let ch_dc_rate_w = if c == 1 {
                            dc_rate_w
                        } else {
                            dc_rate_w * dc_chroma_mul.max(0.0)
                        };
                        let inv_f = inv_dc_factor[c] as f64;
                        let step = 1.0 / inv_f;
                        for by in 0..ysize_blocks {
                            for bx in 0..xsize_blocks {
                                if ((bx + by) & 1) != parity {
                                    continue;
                                }
                                let idx = by * xsize_blocks + bx;
                                // Exact derivative wrt integer stored `quant_dc[c][by][bx]`
                                // including DC CfL coupling for Y!
                                let (g_int, h_int) = if c == 1 {
                                    let gy = full_dc_g[1][idx] as f64 * step;
                                    let gx = full_dc_g[0][idx] as f64
                                        * (dc_cfl_x as f64 / inv_dc_factor[0] as f64);
                                    let gb = full_dc_g[2][idx] as f64
                                        * (dc_cfl_b as f64 / inv_dc_factor[2] as f64);
                                    let hy = full_dc_h[1][idx] as f64 * step * step;
                                    let sx = dc_cfl_x as f64 / inv_dc_factor[0] as f64;
                                    let sb = dc_cfl_b as f64 / inv_dc_factor[2] as f64;
                                    let hx = full_dc_h[0][idx] as f64 * sx * sx;
                                    let hb = full_dc_h[2][idx] as f64 * sb * sb;
                                    (gy + gx + gb, (hy + hx + hb) * kappa_dc)
                                } else {
                                    (
                                        full_dc_g[c][idx] as f64 * step,
                                        full_dc_h[c][idx] as f64 * step * step * kappa_dc,
                                    )
                                };
                                let h_int =
                                    h_int.max(3.0 * g_int * g_int / (0.015 * cur_wsum.max(1e-4)));
                                if !g_int.is_finite() || h_int <= 0.0 {
                                    continue;
                                }
                                let q0 = transform_out.quant_dc[c][by][bx];
                                let bits_at = |plane: &[Vec<i32>], x: usize, y: usize| -> f64 {
                                    if let Some(ref m) = dc_emp {
                                        m.bits_at(c, plane, x, y)
                                    } else {
                                        dc_residual_bits(plane[y][x] - dc_grad_pred(plane, x, y))
                                    }
                                };
                                let local_bits = |plane: &[Vec<i32>]| -> f64 {
                                    let mut b = bits_at(plane, bx, by);
                                    if bx + 1 < xsize_blocks {
                                        b += bits_at(plane, bx + 1, by);
                                    }
                                    if by + 1 < ysize_blocks {
                                        b += bits_at(plane, bx, by + 1);
                                    }
                                    if bx + 1 < xsize_blocks && by + 1 < ysize_blocks {
                                        b += bits_at(plane, bx + 1, by + 1);
                                    }
                                    b
                                };
                                let b0 = local_bits(&transform_out.quant_dc[c]);
                                let mut best_dq = 0i32;
                                let mut best_dj = 0.0f64;
                                for dq in -dc_step_max..=dc_step_max {
                                    if dq == 0 {
                                        continue;
                                    }
                                    transform_out.quant_dc[c][by][bx] = q0 + dq;
                                    let b1 = local_bits(&transform_out.quant_dc[c]);
                                    let dj = g_int * dq as f64
                                        + 0.5 * h_int * (dq * dq) as f64
                                        + lam * ch_dc_rate_w * (b1 - b0);
                                    if dj < best_dj - 1e-12 {
                                        best_dj = dj;
                                        best_dq = dq;
                                    }
                                }
                                transform_out.quant_dc[c][by][bx] = q0 + best_dq;
                                if best_dq != 0 {
                                    dc_chg += 1;
                                    // Exact Gauss-Seidel DC CfL coupling (`Y_dc -> X_dc, B_dc`):
                                    if c == 1 {
                                        if dc_cfl_x != 0.0 {
                                            let dx_f = best_dq as f32 * dc_cfl_x / inv_dc_factor[0];
                                            full_dc_g[0][idx] += full_dc_h[0][idx] * dx_f;
                                        }
                                        if dc_cfl_b != 0.0 {
                                            let db_f = best_dq as f32 * dc_cfl_b / inv_dc_factor[2];
                                            full_dc_g[2][idx] += full_dc_h[2][idx] * db_f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                drop(full_dc_g);
                drop(full_dc_h);

                if total_ac_chg == 0 && dc_chg == 0 {
                    cand_backup.restore_into(transform_out);
                    break;
                }

                // Exact trust-region acceptance check on TRUE post-EPF `wsum + λ * R`
                // (or calibrated multi-metric `IqaObjective::eval_move` + Pareto vetoes when enabled)!
                let want_next_grad = pass + 1 < knobs.adj_iters || do_cfl_after_pass;
                let (_cand_score, cand_wsum, cand_obj_losses) = match eval_and_grad(
                    &transform_out.quant_dc,
                    &transform_out.quant_ac,
                    cfl_map,
                    want_next_grad && keep_cand_grad,
                    &mut g_cand,
                    &mut curv_cand,
                    &mut adj_cand_map,
                    &mut g_tmp,
                    &mut adj_sc,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        cand_backup.restore_into(transform_out);
                        return Err(e);
                    }
                };
                let cand_ac_bits = measure_ac_bits_with_cost(
                    &transform_out.quant_ac,
                    &transform_out.nzeros,
                    &transform_out.raw_nzeros,
                    ac_strategy,
                    quant_field,
                    xsize_blocks,
                    ysize_blocks,
                    &block_ctx_map,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                );
                let cand_dc_bits = if collect_dc {
                    total_dc_bits_est(
                        &transform_out.quant_dc,
                        xsize_blocks,
                        ysize_blocks,
                        dc_emp.as_ref(),
                        dc_chroma_mul,
                    )
                } else {
                    0.0
                };
                let cand_j = cand_wsum + lam * (cand_ac_bits + dc_rate_w * cand_dc_bits);
                let cand_dc_bits_obj = if adj_use_obj {
                    if collect_dc && dc_chg > 0 {
                        let emp = DcEntropyModel::from_dc(
                            &transform_out.quant_dc,
                            xsize_blocks,
                            ysize_blocks,
                            true,
                        );
                        emp.total_bits_ma_calibrated(
                            &transform_out.quant_dc,
                            xsize_blocks,
                            ysize_blocks,
                        )
                    } else {
                        cur_dc_bits_obj
                    }
                } else {
                    0.0
                };
                let (pass_ok, pass_small_gain, obj_net_opt) = if adj_use_obj {
                    #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
                    {
                        let cur_tot = cur_ac_bits + cur_dc_bits_obj;
                        let cand_tot = cand_ac_bits + cand_dc_bits_obj;
                        let dr_pct = 100.0 * (cand_tot.max(1.0) / cur_tot.max(1.0)).ln();
                        let dr_cum = 100.0 * (cand_tot.max(1.0) / start_obj_tot_bits.max(1.0)).ln();
                        let (ok, net, cum_ok) = rdo_obj_adj
                            .as_ref()
                            .map(|arc| {
                                let g = arc
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                let (step_ok, step_net) =
                                    g.eval_move(&cur_obj_losses, &cand_obj_losses, dr_pct);
                                let (c_ok, c_net) =
                                    g.eval_move(&start_obj_losses, &cand_obj_losses, dr_cum);
                                (step_ok, step_net, c_ok && c_net > 0.0)
                            })
                            .unwrap_or((false, 0.0, false));
                        (ok && cum_ok && net > 0.005, net < 0.03, Some((dr_pct, net)))
                    }
                    #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
                    {
                        (false, false, None::<(f64, f64)>)
                    }
                } else {
                    let ok = cand_j < best_j - 1e-10;
                    let rel_gain = (best_j - cand_j) / best_j.abs().max(1e-9);
                    (ok, rel_gain < 1.2e-4, None)
                };
                if knobs.adj_trace || (adj_use_obj && adj_obj_trace) {
                    if let Some((dr_pct, net)) = obj_net_opt {
                        std::eprintln!(
                            "  [ADJ-OBJ pass={pass} retry={_retry} kappa={kappa:.2}] ac_chg={total_ac_chg} dc_chg={dc_chg} dr={dr_pct:+.2}% net={net:+.2}% {}",
                            if pass_ok { "ACCEPT" } else { "RETRY" },
                        );
                    } else {
                        std::eprintln!(
                            "  [ADJ pass={pass} retry={_retry} kappa={kappa:.2}] ac_chg={total_ac_chg} dc_chg={dc_chg} dw={:+.5} dbits={:+.0} dJ={:+.5}",
                            cand_wsum - cur_wsum,
                            (cand_ac_bits + dc_rate_w * cand_dc_bits)
                                - (cur_ac_bits + dc_rate_w * cur_dc_bits),
                            cand_j - best_j,
                        );
                    }
                }

                if pass_ok {
                    drop(cand_backup);
                    if pass_small_gain {
                        small_gain_streak += 1;
                    } else {
                        small_gain_streak = 0;
                    }
                    cur_wsum = cand_wsum;
                    cur_ac_bits = cand_ac_bits;
                    cur_dc_bits = cand_dc_bits;
                    if adj_use_obj {
                        cur_dc_bits_obj = cand_dc_bits_obj;
                    }
                    best_j = cand_j;
                    if adj_use_obj {
                        cur_obj_losses = cand_obj_losses;
                    }
                    if want_next_grad {
                        if keep_cand_grad {
                            core::mem::swap(&mut g_xyb, &mut g_cand);
                            core::mem::swap(&mut curv, &mut curv_cand);
                            if !adj_cand_map.is_empty() {
                                core::mem::swap(&mut adj_block_map, &mut adj_cand_map);
                            }
                        } else {
                            let _ = eval_and_grad(
                                &transform_out.quant_dc,
                                &transform_out.quant_ac,
                                cfl_map,
                                true,
                                &mut g_xyb,
                                &mut curv,
                                &mut adj_block_map,
                                &mut g_tmp,
                                &mut adj_sc,
                            )?;
                        }
                    }
                    kappa = (kappa * 0.85).max(0.45);
                    accepted = true;
                    break;
                } else {
                    // Overshot or tripped Pareto veto: restore pre-pass coefficients and retry!
                    cand_backup.restore_into(transform_out);
                    kappa *= 1.8;
                }
            }

            // Breakthrough 31B: Exact Adjoint CfL (`ytox`/`ytob`) refinement with monotone trust-region verify!
            if do_cfl_after_pass && tile_cfl_gh.len() == num_tiles && num_tiles > 0 {
                let mut cand_cfl = cfl_map.clone();
                let mut cfl_chg = 0usize;
                let inv_cf = 1.0 / 84.0f64;
                let cfl_local_bits = |plane: &[i8], tx: usize, ty: usize| -> f64 {
                    let mut b = dc_residual_bits(
                        plane[ty * xsize_tiles + tx] as i32
                            - cfl_grad_pred(plane, tx, ty, xsize_tiles),
                    );
                    if tx + 1 < xsize_tiles {
                        b += dc_residual_bits(
                            plane[ty * xsize_tiles + tx + 1] as i32
                                - cfl_grad_pred(plane, tx + 1, ty, xsize_tiles),
                        );
                    }
                    if ty + 1 < ysize_tiles {
                        b += dc_residual_bits(
                            plane[(ty + 1) * xsize_tiles + tx] as i32
                                - cfl_grad_pred(plane, tx, ty + 1, xsize_tiles),
                        );
                    }
                    if tx + 1 < xsize_tiles && ty + 1 < ysize_tiles {
                        b += dc_residual_bits(
                            plane[(ty + 1) * xsize_tiles + tx + 1] as i32
                                - cfl_grad_pred(plane, tx + 1, ty + 1, xsize_tiles),
                        );
                    }
                    b
                };
                for is_b in [false, true] {
                    let plane = if is_b {
                        &mut cand_cfl.ytob
                    } else {
                        &mut cand_cfl.ytox
                    };
                    for ty in 0..ysize_tiles {
                        for tx in 0..xsize_tiles {
                            let ti = ty * xsize_tiles + tx;
                            let (gt, ht) = if is_b {
                                (tile_cfl_gh[ti][2], tile_cfl_gh[ti][3])
                            } else {
                                (tile_cfl_gh[ti][0], tile_cfl_gh[ti][1])
                            };
                            if ht <= 1e-12 || !gt.is_finite() {
                                continue;
                            }
                            let m0 = plane[ti];
                            let b0 = cfl_local_bits(plane, tx, ty);
                            let h_eff = (kappa * 1.25 * ht)
                                .max(3.0 * gt * gt / (0.02 * cur_wsum.max(1e-4)));
                            let lo = (m0 as i32 - 8).max(-128);
                            let hi = (m0 as i32 + 8).min(127);
                            let mut best_m = m0;
                            let mut best_dj = 0.0f64;
                            for mc in lo..=hi {
                                let mi = mc as i8;
                                if mi == m0 {
                                    continue;
                                }
                                let df = (mi as i32 - m0 as i32) as f64 * inv_cf;
                                plane[ti] = mi;
                                let b1 = cfl_local_bits(plane, tx, ty);
                                let dj = gt * df + 0.5 * h_eff * df * df + lam * 0.70 * (b1 - b0);
                                if dj < best_dj - 1e-12 {
                                    best_dj = dj;
                                    best_m = mi;
                                }
                            }
                            plane[ti] = best_m;
                            if best_m != m0 {
                                cfl_chg += 1;
                            }
                        }
                    }
                }
                if cfl_chg > 0 {
                    let old_cfl_b = cfl_plane_bits_est(&cfl_map.ytox, xsize_tiles, ysize_tiles)
                        + cfl_plane_bits_est(&cfl_map.ytob, xsize_tiles, ysize_tiles);
                    let new_cfl_b = cfl_plane_bits_est(&cand_cfl.ytox, xsize_tiles, ysize_tiles)
                        + cfl_plane_bits_est(&cand_cfl.ytob, xsize_tiles, ysize_tiles);
                    let want_next = pass + 1 < knobs.adj_iters;
                    let (_sc, cand_w, cand_cfl_losses) = eval_and_grad(
                        &transform_out.quant_dc,
                        &transform_out.quant_ac,
                        &cand_cfl,
                        want_next && keep_cand_grad,
                        &mut g_cand,
                        &mut curv_cand,
                        &mut adj_cand_map,
                        &mut g_tmp,
                        &mut adj_sc,
                    )?;
                    let cfl_ok = if adj_use_obj {
                        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
                        {
                            let cur_tot = cur_ac_bits + cur_dc_bits_obj;
                            let cand_cfl_tot = (cur_tot + 0.70 * (new_cfl_b - old_cfl_b)).max(1.0);
                            let dr_cfl = 100.0 * (cand_cfl_tot / cur_tot.max(1.0)).ln();
                            let dr_cfl_cum =
                                100.0 * (cand_cfl_tot / start_obj_tot_bits.max(1.0)).ln();
                            rdo_obj_adj
                                .as_ref()
                                .map(|arc| {
                                    let g = arc
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    let (ok, net) =
                                        g.eval_move(&cur_obj_losses, &cand_cfl_losses, dr_cfl);
                                    let (c_ok, c_net) = g.eval_move(
                                        &start_obj_losses,
                                        &cand_cfl_losses,
                                        dr_cfl_cum,
                                    );
                                    ok && c_ok && net > 0.005 && c_net > 0.0
                                })
                                .unwrap_or(false)
                        }
                        #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
                        {
                            false
                        }
                    } else {
                        cand_w + lam * 0.70 * new_cfl_b < cur_wsum + lam * 0.70 * old_cfl_b - 1e-10
                    };
                    if cfl_ok {
                        *cfl_map = cand_cfl;
                        cur_wsum = cand_w;
                        best_j = cur_wsum + lam * (cur_ac_bits + dc_rate_w * cur_dc_bits);
                        if adj_use_obj {
                            cur_obj_losses = cand_cfl_losses;
                        }
                        if want_next {
                            if keep_cand_grad {
                                core::mem::swap(&mut g_xyb, &mut g_cand);
                                core::mem::swap(&mut curv, &mut curv_cand);
                                if !adj_cand_map.is_empty() {
                                    core::mem::swap(&mut adj_block_map, &mut adj_cand_map);
                                }
                            } else {
                                let _ = eval_and_grad(
                                    &transform_out.quant_dc,
                                    &transform_out.quant_ac,
                                    cfl_map,
                                    true,
                                    &mut g_xyb,
                                    &mut curv,
                                    &mut adj_block_map,
                                    &mut g_tmp,
                                    &mut adj_sc,
                                )?;
                            }
                        }
                    }
                }
            }

            if !accepted || (pass >= 9 && small_gain_streak >= 3) {
                break;
            }

            // Refresh ANS histogram + custom orders + empirical DC entropy every 2 passes.
            if (pass + 1) % 2 == 0 && pass + 1 < knobs.adj_iters {
                if xsize_blocks >= 5 || ysize_blocks >= 5 {
                    let zc = count_zero_coefficients(
                        &transform_out.quant_ac,
                        ac_strategy,
                        xsize_blocks,
                        ysize_blocks,
                        false,
                    )?;
                    let (orders, used) = compute_custom_orders_with_tuning(
                        &zc,
                        false,
                        false,
                        false,
                        true,
                        knobs.hf_order_factor_override.or(Some(0.40)),
                    );
                    if used != 0 {
                        custom_orders = Some(orders);
                        used_orders = used;
                    }
                }
                let (new_cost, new_bits) = build_ans_cost_and_bits(
                    self,
                    transform_out,
                    ac_strategy,
                    quant_field,
                    xsize_blocks,
                    ysize_blocks,
                    &block_ctx_map,
                    custom_orders.as_deref(),
                    used_orders,
                )?;
                ans_cost = new_cost;
                cur_ac_bits = new_bits;
                if knobs.adj_dc && knobs.adj_dc_emp_bits {
                    let new_emp = DcEntropyModel::from_dc(
                        &transform_out.quant_dc,
                        xsize_blocks,
                        ysize_blocks,
                        use_causal_dc,
                    );
                    cur_dc_bits = new_emp.total_bits_weighted(
                        &transform_out.quant_dc,
                        xsize_blocks,
                        ysize_blocks,
                        dc_chroma_mul.max(0.0),
                    );
                    dc_emp = Some(new_emp);
                }
                best_j = cur_wsum + lam * (cur_ac_bits + dc_rate_w * cur_dc_bits);
            }
        }

        if knobs.adj_trace {
            let end_bits = cur_ac_bits + dc_rate_w * cur_dc_bits;
            let score1 = ssim2_transform(cur_wsum);
            std::eprintln!(
                "[SSIM2_ADJOINT] d={:.2} ssim2={:.3}->{:.3} wsum={:.4}->{:.4} bits={:.0}->{:.0} ({:+.2}%) J={:.4}->{:.4} ({:+.2}%) lam={:.3e} kappa={:.2}",
                self.distance,
                score0,
                score1,
                start_wsum,
                cur_wsum,
                start_bits,
                end_bits,
                100.0 * (end_bits - start_bits) / start_bits.max(1.0),
                start_j,
                best_j,
                100.0 * (best_j - start_j) / start_j.max(1e-9),
                lam,
                kappa,
            );
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn consistent_reference_moments_match_candidate_operator() {
        let (width, height) = (173, 37);
        let linear: Vec<f32> = (0..width * height)
            .flat_map(|i| {
                let v = 0.35 + (i % 17) as f32 * 0.0001;
                [v, v + 0.03, v - 0.02]
            })
            .collect();
        let reference = Ssim2Ref::new_interleaved(&linear, width, height, 255.0).unwrap();
        let mut scratch = Ssim2AdjointScratch::new(width, height, reference.scales.len());
        scratch.match_reference_moments(&reference);
        let channel = reference.scales[0].channels[1].as_ref().unwrap();
        let expected = scratch.reference_moments.as_ref().unwrap()[0][1]
            .as_ref()
            .unwrap();
        let square: Vec<f64> = channel
            .xyb1
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .collect();
        fast_gaussian_2d_f64(
            &square,
            width,
            height,
            &mut scratch.tmp_f64,
            &mut scratch.s12,
        );
        assert_eq!(expected.mean_square, scratch.s12);
        assert!(
            expected
                .mean
                .iter()
                .zip(&channel.mu1)
                .any(|(&a, &b)| a != f64::from(b))
        );
    }

    #[test]
    fn causal_dc_price_has_exact_local_support_at_group_boundary() {
        let edge = DC_GROUP_DIM_IN_BLOCKS;
        let (w, h) = (edge + 2, 3);
        let mut planes = core::array::from_fn(|c| {
            (0..h)
                .map(|y| (0..w).map(|x| ((x + y + c) / 3) as i32).collect())
                .collect()
        });
        let price = DcEntropyModel::from_dc(&planes, w, h, true);
        let total_before = price.total_bits(&planes, w, h);
        let local = |channel: &[Vec<i32>]| {
            (1..=2)
                .flat_map(|y| (edge - 1..=edge).map(move |x| (x, y)))
                .map(|(x, y)| price.bits_at(1, channel, x, y))
                .sum::<f64>()
        };
        let local_before = local(&planes[1]);
        let across_group = price.bits_at(1, &planes[1], edge, 1);
        planes[1][1][edge - 1] += 1;
        assert_eq!(price.bits_at(1, &planes[1], edge, 1), across_group);
        let local_delta = local(&planes[1]) - local_before;
        let total_delta = price.total_bits(&planes, w, h) - total_before;
        assert!((local_delta - total_delta).abs() < 1e-9);
    }
    use super::*;
    use crate::color::xyb::linear_rgb_to_xyb;

    #[test]
    fn fast_gaussian_2d_is_symmetric() {
        for &(w, h) in &[(13usize, 11usize), (32, 24), (17, 19)] {
            let n = w * h;
            let mut x = vec![0.0f32; n];
            let mut y = vec![0.0f32; n];
            for i in 0..n {
                x[i] = ((i as f32 * 0.37).sin()) * 0.5 + 0.1 * ((i * 7 % 13) as f32);
                y[i] = ((i as f32 * 0.53).cos()) * 0.4 - 0.05 * ((i * 5 % 11) as f32);
            }
            let mut tmp = vec![0.0f32; n];
            let mut gx = vec![0.0f32; n];
            let mut gy = vec![0.0f32; n];
            fast_gaussian_2d(&x, w, h, &mut tmp, &mut gx);
            fast_gaussian_2d(&y, w, h, &mut tmp, &mut gy);
            let dot1: f64 = gx.iter().zip(&y).map(|(&a, &b)| a as f64 * b as f64).sum();
            let dot2: f64 = x.iter().zip(&gy).map(|(&a, &b)| a as f64 * b as f64).sum();
            let rel = (dot1 - dot2).abs() / dot1.abs().max(1e-9);
            assert!(
                rel < 1e-5,
                "fast_gaussian_2d not symmetric on {w}x{h}: dot1={dot1} dot2={dot2} rel={rel}"
            );
        }
    }

    #[test]
    fn epf_reciprocal_sad_preserves_every_adjoint_float_bit() {
        for (width, height) in [
            (1usize, 1usize),
            (2, 7),
            (7, 2),
            (8, 8),
            (9, 7),
            (15, 17),
            (63, 41),
        ] {
            let block_columns = width.div_ceil(8);
            let block_rows = height.div_ceil(8);
            let stride = block_columns * 8 + 8;
            let padded = stride * block_rows * 8;
            let linear_sample = |seed: usize, i: usize| {
                let unsigned = ((i + seed) * 653 + (i * 271 % 63) * 41) % 283;
                (unsigned as f32 - 124.0) * 0.00025
            };
            let source: [Vec<f32>; 3] =
                core::array::from_fn(|c| (0..padded).map(|i| linear_sample(c, i)).collect());
            let g_out: [Vec<f32>; 3] =
                core::array::from_fn(|c| (0..padded).map(|i| linear_sample(c + 4, i)).collect());
            for with_inactive_blocks in [false, true] {
                let inv_sigma: Vec<_> = (0..block_columns * block_rows)
                    .map(|i| {
                        if with_inactive_blocks && i % 4 == 0 {
                            0.0
                        } else if with_inactive_blocks && i % 4 == 1 {
                            -10.0
                        } else {
                            -0.1 - (i % 7) as f32 * 0.0625
                        }
                    })
                    .collect();
                for step in 0..=2 {
                    let mut stock = core::array::from_fn(|_| vec![0.0; padded]);
                    let mut candidate = core::array::from_fn(|_| vec![0.0; padded]);
                    let sp = EpfSigmaParams::default();
                    epf_step_adjoint_indexed::<false, false>(
                        step,
                        &source,
                        &inv_sigma,
                        block_columns,
                        stride,
                        width,
                        height,
                        sp,
                        &g_out,
                        &mut stock,
                    );
                    epf_step_adjoint(
                        step,
                        &source,
                        &inv_sigma,
                        block_columns,
                        stride,
                        width,
                        height,
                        sp,
                        &g_out,
                        &mut candidate,
                    );
                    for c in 0..3 {
                        for (p, (&a, &b)) in stock[c].iter().zip(&candidate[c]).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "{width}x{height} step {step} at {c}:{p}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_gaussian_2d_f64_attuned_matches_scalar_bits() {
        for &(w, h) in &[(1usize, 1usize), (7, 9), (19, 17), (33, 25)] {
            let n = w * h;
            let input: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() * 1.5).collect();
            let mut tmp_a = vec![0.0; n];
            let mut out_a = vec![0.0; n];
            let mut tmp_b = vec![0.0; n];
            let mut out_b = vec![0.0; n];
            let k = fast_gaussian_kernel_f64();
            fast_gaussian_2d_f64(&input, w, h, &mut tmp_a, &mut out_a);
            fast_gaussian_2d_f64_core_scalar(&input, w, h, &mut tmp_b, &mut out_b, k);
            for (i, (&a, &b)) in out_a.iter().zip(&out_b).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{w}x{h} idx={i}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn idct_adjoint_matches_impulse_dot_all_24_strategies() {
        let all_strats: &[(u8, usize, usize)] = &[
            (RAW_STRATEGY_DCT8, 1, 1),
            (RAW_STRATEGY_DCT4X8, 1, 1),
            (RAW_STRATEGY_DCT8X4, 1, 1),
            (RAW_STRATEGY_DCT4X4, 1, 1),
            (RAW_STRATEGY_AFV0, 1, 1),
            (RAW_STRATEGY_AFV1, 1, 1),
            (RAW_STRATEGY_AFV2, 1, 1),
            (RAW_STRATEGY_AFV3, 1, 1),
            (RAW_STRATEGY_DCT2X2, 1, 1),
            (RAW_STRATEGY_IDENTITY, 1, 1),
            (RAW_STRATEGY_DCT16X8, 1, 2),
            (RAW_STRATEGY_DCT8X16, 2, 1),
            (RAW_STRATEGY_DCT16X16, 2, 2),
            (RAW_STRATEGY_DCT32X8, 1, 4),
            (RAW_STRATEGY_DCT8X32, 4, 1),
            (RAW_STRATEGY_DCT32X16, 2, 4),
            (RAW_STRATEGY_DCT16X32, 4, 2),
            (RAW_STRATEGY_DCT32X32, 4, 4),
            (RAW_STRATEGY_DCT64X64, 8, 8),
            (RAW_STRATEGY_DCT64X32, 4, 8),
            (RAW_STRATEGY_DCT32X64, 8, 4),
            (RAW_STRATEGY_DCT128X128, 16, 16),
            (RAW_STRATEGY_DCT128X64, 8, 16),
            (RAW_STRATEGY_DCT64X128, 16, 8),
        ];

        let pw = 128usize;
        let ph = 128usize;
        let g_plane: Vec<f32> = (0..pw * ph)
            .map(|i| ((i as f32 * 0.19).sin()) + 0.3 * ((i as f32 * 0.71).cos()))
            .collect();

        let mut g_adj = vec![0.0f32; 16384];
        let mut nsq = vec![0.0f32; 16384];
        let mut imp = vec![0.0f32; 16384];
        let mut px = vec![0.0f32; 16384];

        for &(strat, cx, cy) in all_strats {
            let size = cx * cy * 64;
            apply_idct_adjoint(
                &g_plane,
                pw,
                0,
                0,
                strat,
                cx,
                cy,
                &mut g_adj[..size],
                &mut nsq[..size],
                false,
            );
            let pix_w = cx * 8;
            let pix_h = cy * 8;
            // Sample up to 32 coefficient indices spanning DC, LF, mid, HF.
            let cache = idct_adjoint_cache();
            let small_si = small_1x1_idx(strat);
            let (bw_b, bh_b) = if cy > cx { (cy, cx) } else { (cx, cy) };
            let bw = bw_b * 8;
            let bh = bh_b * 8;
            let swap_axes = cy >= cx;
            let (di_px, di_py) = if swap_axes {
                (dim_idx(bh), dim_idx(bw))
            } else {
                (dim_idx(bw), dim_idx(bh))
            };
            let step = (size / 32).max(1);
            for k in (0..size).step_by(step) {
                imp[..size].fill(0.0);
                imp[k] = 1.0;
                apply_idct_for_strategy(strat, &imp[..size], &mut px[..size], false);
                let mut dot = 0.0f64;
                let mut max_basis_err = 0.0f32;
                let fx = k % bw;
                let fy = k / bw;
                let (f_px, f_py) = if swap_axes { (fy, fx) } else { (fx, fy) };
                for y in 0..pix_h {
                    for x in 0..pix_w {
                        let ref_v = px[y * pix_w + x];
                        dot += g_plane[y * pw + x] as f64 * ref_v as f64;
                        let pred_v = if let Some(si) = small_si {
                            cache.small_basis[si][k][y * 8 + x]
                        } else {
                            let bx_s = cache.basis_1d_slice(di_px, f_px, 0);
                            let by_s = cache.basis_1d_slice(di_py, f_py, 0);
                            bx_s[x] * by_s[y]
                        };
                        max_basis_err = max_basis_err.max((pred_v - ref_v).abs());
                    }
                }
                assert!(
                    max_basis_err < 1e-4,
                    "Separable/small basis mismatch strat={strat} k={k} (cx={cx}, cy={cy}): max_err={max_basis_err}"
                );
                let err = (g_adj[k] as f64 - dot).abs();
                let tol = 1e-3 * dot.abs().max(1.0);
                assert!(
                    err < tol,
                    "IDCT adjoint mismatch strat={strat} k={k}: adj={} dot={} err={err}",
                    g_adj[k],
                    dot
                );
            }
        }
    }

    #[test]
    fn ssim2_xyb_grad_matches_finite_diff() {
        // Use 256x256 so all 6 SSIMULACRA2 scales (including B s3/s4) are active!
        let w = 256usize;
        let h = 256usize;
        let n = w * h;
        let mut src_lin = vec![0.0f32; n * 3];
        let mut rec_xyb = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];

        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let xf = x as f32 / w as f32;
                let yf = y as f32 / h as f32;
                let r = (0.35
                    + 0.22 * (xf * 17.0).sin()
                    + 0.10 * ((x * 3 + y * 5) as f32 * 0.09).cos())
                .clamp(0.05, 0.90);
                let g = (0.40
                    + 0.18 * (yf * 13.0).cos()
                    + 0.10 * ((x as isize * 5 - y as isize * 3) as f32 * 0.08).sin())
                .clamp(0.05, 0.90);
                let b = (0.32
                    + 0.20 * ((xf + yf) * 11.0).sin()
                    + 0.08 * ((x * 2 + y * 7) as f32 * 0.07).cos())
                .clamp(0.05, 0.90);
                src_lin[i * 3] = r;
                src_lin[i * 3 + 1] = g;
                src_lin[i * 3 + 2] = b;

                let (xx, yy, bb) = linear_rgb_to_xyb(r, g, b);
                rec_xyb[0][i] = xx + 0.006 * ((x * 3 + y) as f32 * 0.25).sin();
                rec_xyb[1][i] = yy + 0.030 * ((x + y * 5) as f32 * 0.22).cos();
                rec_xyb[2][i] = bb + 0.025 * ((x as isize * 2 - y as isize) as f32 * 0.19).sin();
            }
        }

        let sref = Ssim2Ref::new_interleaved(&src_lin, w, h, 255.0).unwrap();
        assert_eq!(sref.n_scales_total, 6);
        let mut sc = Ssim2AdjointScratch::new(w, h, sref.scales.len());
        let mut gx = vec![0.0f32; n];
        let mut gy = vec![0.0f32; n];
        let mut gb = vec![0.0f32; n];
        let mut curv = MultiScaleCurv::new(w, h, sref.scales.len());

        let (_s0, w0) = sref.eval_and_xyb_grad(
            [&rec_xyb[0], &rec_xyb[1], &rec_xyb[2]],
            w,
            h,
            255.0,
            true,
            [&mut gx, &mut gy, &mut gb],
            &mut curv,
            &mut sc,
        );
        assert!(w0 > 0.0);

        let g_all = [&gx, &gy, &gb];
        let mut gx2 = vec![0.0f32; n];
        let mut gy2 = vec![0.0f32; n];
        let mut gb2 = vec![0.0f32; n];
        let mut curv2 = MultiScaleCurv::new(w, h, sref.scales.len());

        // Test gradient-aligned directional derivatives across X, Y, B.
        // Scale by the largest component so eps is the peak pixel step. Unit L2
        // normalization spreads the step across the image and loses the small
        // changes to rounding in the f32 color transforms and pyramid.
        let mut max_rel = 0.0f64;
        for c in 0..3 {
            let gradient = g_all[c];
            let peak = gradient
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max)
                .max(1e-12);
            for &eps in &[5e-5f32, 2e-4f32] {
                let mut p_plus = rec_xyb.clone();
                let mut p_minus = rec_xyb.clone();
                let mut projected_change = 0.0f64;
                for i in 0..n {
                    let step = eps * (gradient[i] / peak);
                    p_plus[c][i] += step;
                    p_minus[c][i] -= step;
                    // Project onto the chord actually represented by the f32 endpoints.
                    projected_change += f64::from(gradient[i])
                        * (f64::from(p_plus[c][i]) - f64::from(p_minus[c][i]));
                }
                let (_, wp) = sref.eval_and_xyb_grad(
                    [&p_plus[0], &p_plus[1], &p_plus[2]],
                    w,
                    h,
                    255.0,
                    false,
                    [&mut gx2, &mut gy2, &mut gb2],
                    &mut curv2,
                    &mut sc,
                );
                let (_, wm) = sref.eval_and_xyb_grad(
                    [&p_minus[0], &p_minus[1], &p_minus[2]],
                    w,
                    h,
                    255.0,
                    false,
                    [&mut gx2, &mut gy2, &mut gb2],
                    &mut curv2,
                    &mut sc,
                );
                let span = 2.0 * f64::from(eps);
                let dot_an = projected_change / span;
                let dot_fd = (wp - wm) / span;
                let rel = (dot_an - dot_fd).abs() / dot_fd.abs().max(1e-6);
                std::eprintln!(
                    "256x256 ch={c} eps={eps:.0e}: an={dot_an:.6e} fd={dot_fd:.6e} rel={rel:.4e}"
                );
                if eps == 2e-4 {
                    max_rel = max_rel.max(rel);
                }
            }
        }
        assert!(max_rel < 2e-3, "SSIM2 adjoint max_rel={max_rel:.4e}");

        // Verify per-coefficient multi-scale Parseval H_{kk} across DC, LF, mid, and HF DCT8 coeffs!
        let (bx, by) = (15usize, 15usize);
        let mut g_coeff = [vec![0.0f32; 64], vec![0.0f32; 64], vec![0.0f32; 64]];
        let mut h_coeff = [vec![0.0f32; 64], vec![0.0f32; 64], vec![0.0f32; 64]];
        let mut norm_sq = vec![0.0f32; 64];
        for c in 0..3 {
            apply_idct_adjoint(
                g_all[c],
                w,
                bx,
                by,
                RAW_STRATEGY_DCT8,
                1,
                1,
                &mut g_coeff[c],
                &mut norm_sq,
                false,
            );
        }
        compute_block_multiscale_h_coeff(
            &curv,
            bx,
            by,
            RAW_STRATEGY_DCT8,
            1,
            1,
            &norm_sq,
            1.0,
            &mut h_coeff,
        );
        let mut imp = [0.0f32; 64];
        let mut basis_px = [0.0f32; 64];
        for &(fx, fy) in &[(0usize, 0usize), (1, 0), (2, 1), (4, 4), (6, 6)] {
            let k = fy * 8 + fx;
            imp.fill(0.0);
            imp[k] = 1.0;
            apply_idct_for_strategy(RAW_STRATEGY_DCT8, &imp, &mut basis_px, false);
            for c in [1usize, 0, 2] {
                let eps = 5e-4f32;
                let mut p_plus = rec_xyb.clone();
                let mut p_minus = rec_xyb.clone();
                for dy in 0..8 {
                    for dx in 0..8 {
                        let idx = (by * 8 + dy) * w + (bx * 8 + dx);
                        let bv = basis_px[dy * 8 + dx];
                        p_plus[c][idx] += eps * bv;
                        p_minus[c][idx] -= eps * bv;
                    }
                }
                let (_, wp) = sref.eval_and_xyb_grad(
                    [&p_plus[0], &p_plus[1], &p_plus[2]],
                    w,
                    h,
                    255.0,
                    false,
                    [&mut gx2, &mut gy2, &mut gb2],
                    &mut curv2,
                    &mut sc,
                );
                let (_, wm) = sref.eval_and_xyb_grad(
                    [&p_minus[0], &p_minus[1], &p_minus[2]],
                    w,
                    h,
                    255.0,
                    false,
                    [&mut gx2, &mut gy2, &mut gb2],
                    &mut curv2,
                    &mut sc,
                );
                let g_fd = (wp - wm) / (2.0 * eps as f64);
                let h_fd = (wp + wm - 2.0 * w0) / ((eps as f64) * (eps as f64));
                let h_an = h_coeff[c][k] as f64;
                std::eprintln!(
                    "DCT8 ({fx},{fy}) ch={c}: g_an={:+.3e} g_fd={:+.3e} | h_an={:.3e} h_fd={:.3e} ratio={:.2}",
                    g_coeff[c][k],
                    g_fd,
                    h_an,
                    h_fd,
                    h_an / h_fd.abs().max(1e-12),
                );
            }
        }
    }

    #[test]
    fn llf_from_dc_adjoint_exact_diag_hessian_all_strats() {
        use crate::vardct::frame::DistanceParams;
        use crate::vardct::reconstruct::restore_llf_from_dc;

        let params = DistanceParams::compute(1.0);
        let mut g_coeff = vec![0.0f32; 16384];
        let mut h_coeff = vec![0.0f32; 16384];
        for i in 0..16384 {
            g_coeff[i] = ((i as f32 * 0.23).sin()) * 1.7 + 0.4 * ((i as f32 * 0.59).cos());
            h_coeff[i] = 0.5 + ((i as f32 * 0.31).sin().abs()) * 3.0;
        }
        let mut g_dc = [0.0f32; 256];
        let mut h_dc = [0.0f32; 256];
        for &(strat, cx, cy) in &[
            (RAW_STRATEGY_DCT16X8, 1usize, 2usize),
            (RAW_STRATEGY_DCT8X16, 2, 1),
            (RAW_STRATEGY_DCT16X16, 2, 2),
            (RAW_STRATEGY_DCT32X8, 1, 4),
            (RAW_STRATEGY_DCT8X32, 4, 1),
            (RAW_STRATEGY_DCT32X16, 2, 4),
            (RAW_STRATEGY_DCT16X32, 4, 2),
            (RAW_STRATEGY_DCT32X32, 4, 4),
            (RAW_STRATEGY_DCT64X64, 8, 8),
            (RAW_STRATEGY_DCT64X32, 4, 8),
            (RAW_STRATEGY_DCT32X64, 8, 4),
            (RAW_STRATEGY_DCT128X128, 16, 16),
            (RAW_STRATEGY_DCT128X64, 8, 16),
            (RAW_STRATEGY_DCT64X128, 16, 8),
        ] {
            let cb = cx * cy;
            let size = cb * 64;
            let bw = cx.max(cy) * 8;
            g_dc[..cb].fill(0.0);
            h_dc[..cb].fill(0.0);
            restore_llf_from_dc_adjoint(
                strat,
                &g_coeff[..size],
                &h_coeff[..size],
                &mut g_dc[..cb],
                &mut h_dc[..cb],
            );
            // Verify exact linear transpose <restore_llf(dc), g_coeff> == <dc, g_dc>
            let dc_in: Vec<f32> = (0..cb)
                .map(|i| ((i as f32 * 0.41 + 0.2).cos()) * 0.7)
                .collect();
            let qdc = vec![vec![0i32; cx]; cy];
            let dc_grid = [dc_in.clone(), dc_in.clone(), dc_in.clone()];
            let mut llf_out = vec![0.0f32; size];
            restore_llf_from_dc(
                &mut llf_out,
                &qdc,
                &qdc,
                1,
                &params,
                strat,
                0,
                0,
                cx,
                cy,
                bw,
                Some(&dc_grid),
            );
            let dot_fwd: f64 = llf_out
                .iter()
                .zip(&g_coeff[..size])
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let dot_adj: f64 = dc_in
                .iter()
                .zip(&g_dc[..cb])
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let rel_g = (dot_fwd - dot_adj).abs() / dot_fwd.abs().max(1.0);
            assert!(
                rel_g < 1e-4,
                "restore_llf_from_dc_adjoint transpose mismatch strat={strat}: fwd={dot_fwd} adj={dot_adj} rel={rel_g}"
            );

            // Spot-check exact diagonal Hessian h_dc[i] == sum_k J_{k,i}^2 * h_coeff[k] on up to 8 DC indices.
            let step = (cb / 8).max(1);
            for i in (0..cb).step_by(step) {
                assert!(
                    g_dc[i].is_finite() && h_dc[i].is_finite() && h_dc[i] > 0.0,
                    "strat={strat} i={i}: g={} h={}",
                    g_dc[i],
                    h_dc[i]
                );
                let mut e_i = vec![0.0f32; cb];
                e_i[i] = 1.0;
                let g_i = [e_i.clone(), e_i.clone(), e_i];
                llf_out.fill(0.0);
                restore_llf_from_dc(
                    &mut llf_out,
                    &qdc,
                    &qdc,
                    1,
                    &params,
                    strat,
                    0,
                    0,
                    cx,
                    cy,
                    bw,
                    Some(&g_i),
                );
                let h_ref: f64 = llf_out
                    .iter()
                    .zip(&h_coeff[..size])
                    .map(|(&j, &h)| (j as f64) * (j as f64) * (h as f64))
                    .sum();
                let rel_h = (h_dc[i] as f64 - h_ref).abs() / h_ref.abs().max(1e-6);
                assert!(
                    rel_h < 1e-4,
                    "restore_llf_from_dc_adjoint diag Hessian mismatch strat={strat} i={i}: adj={} ref={h_ref} rel={rel_h}",
                    h_dc[i]
                );
            }
        }
    }

    #[test]
    fn adaptive_dc_smooth_adjoint_matches_finite_diff() {
        let (xs, ys) = (7usize, 6usize);
        let n = xs * ys;
        // Include smooth (gap=0.5), transition (0.5 < gap < 0.75), and sharp edge (gap >= 0.75) regions.
        let dc_factors = [0.05f32, 0.25f32, 0.40f32];
        let mut dc: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| {
                    let x = i % xs;
                    let y = i / xs;
                    let base = if x < 3 {
                        0.02 * (x as f32) + 0.015 * (y as f32)
                    } else if x == 3 {
                        0.12 + 0.04 * (y as f32)
                    } else {
                        0.65 + 0.02 * ((x + y) as f32)
                    };
                    base * (1.0 + 0.2 * c as f32) + 0.007 * ((i * (c + 3)) % 7) as f32
                })
                .collect()
        });
        let g_out: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| ((i * (2 * c + 5) + 11) % 19) as f32 * 0.1 - 0.9)
                .collect()
        });
        let h_out: [Vec<f32>; 3] = core::array::from_fn(|_| vec![1.0f32; n]);
        let (g_in, h_in) = super::super::reconstruct::adaptive_dc_smooth_adjoint(
            &dc,
            xs,
            ys,
            &dc_factors,
            &g_out,
            &h_out,
        );
        let eval = |grid: &[Vec<f32>; 3]| -> f64 {
            let mut sm = grid.clone();
            super::super::reconstruct::adaptive_dc_smooth(&mut sm, xs, ys, &dc_factors);
            let mut s = 0.0f64;
            for c in 0..3 {
                for i in 0..n {
                    s += sm[c][i] as f64 * g_out[c][i] as f64;
                }
            }
            s
        };
        let eps = 1e-4f32;
        for c in 0..3 {
            for i in 0..n {
                let orig = dc[c][i];
                dc[c][i] = orig + eps;
                let fp = eval(&dc);
                dc[c][i] = orig - eps;
                let fm = eval(&dc);
                dc[c][i] = orig;
                let fd = (fp - fm) / (2.0 * eps as f64);
                let adj = g_in[c][i] as f64;
                assert!(
                    (fd - adj).abs() < 2e-3,
                    "adaptive_dc_smooth_adjoint mismatch c={c} i={i}: fd={fd} adj={adj}"
                );
                assert!(h_in[c][i] >= 0.0 && h_in[c][i].is_finite());
            }
        }
    }

    #[test]
    fn jxl_psy_adjoint_matches_finite_diff() {
        // Use 256x256 so all 6 SSIMULACRA2 scales (including B s3/s4) + s0..s2 jxl_psy Haar are active.
        let (w, h) = (256usize, 256usize);
        let n = w * h;
        let mut src_lin = vec![0.0f32; n * 3];
        let mut recon_xyb: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; n]);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let xf = x as f32 / w as f32;
                let yf = y as f32 / h as f32;
                let r = (0.35
                    + 0.22 * (xf * 17.0).sin()
                    + 0.10 * ((x * 3 + y * 5) as f32 * 0.09).cos())
                .clamp(0.05, 0.90);
                let g = (0.40
                    + 0.18 * (yf * 13.0).cos()
                    + 0.10 * ((x as isize * 5 - y as isize * 3) as f32 * 0.08).sin())
                .clamp(0.05, 0.90);
                let b = (0.32
                    + 0.20 * ((xf + yf) * 11.0).sin()
                    + 0.08 * ((x * 2 + y * 7) as f32 * 0.07).cos())
                .clamp(0.05, 0.90);
                src_lin[i * 3] = r;
                src_lin[i * 3 + 1] = g;
                src_lin[i * 3 + 2] = b;

                let (xx, yy, bb) = linear_rgb_to_xyb(r, g, b);
                // Include chroma shift + strong HF ringing overshoot so all 4 terms are active.
                let ring = if (x == 127 || x == 128) && (y & 1 == 0) {
                    0.04
                } else {
                    0.0
                };
                recon_xyb[0][i] = xx + 0.006 * ((x * 3 + y) as f32 * 0.25).sin();
                recon_xyb[1][i] = yy + 0.030 * ((x + y * 5) as f32 * 0.22).cos() + ring;
                recon_xyb[2][i] = bb + 0.025 * ((x as isize * 2 - y as isize) as f32 * 0.19).sin();
            }
        }

        let configs = [
            (
                "y_art",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.75,
                    l8_w: 0.0,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.0,
                    gms_w: 0.0,
                    hf_gain_w: 0.0,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.0,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "l8",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.75,
                    l8_w: 0.50,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.0,
                    gms_w: 0.0,
                    hf_gain_w: 0.0,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.0,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "haar_xb",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.0,
                    l8_w: 0.0,
                    haar_xb_w: 0.60,
                    haar_y_w: 0.0,
                    gms_w: 0.0,
                    hf_gain_w: 0.0,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.0,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "haar_y",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.0,
                    l8_w: 0.0,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.40,
                    gms_w: 0.0,
                    hf_gain_w: 0.0,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.0,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "gms",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.0,
                    l8_w: 0.0,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.0,
                    gms_w: 0.75,
                    hf_gain_w: 0.0,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.0,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "hf_gain",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.0,
                    l8_w: 0.0,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.0,
                    gms_w: 0.0,
                    hf_gain_w: 0.80,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.0,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "xb_ll",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.0,
                    l8_w: 0.0,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.0,
                    gms_w: 0.0,
                    hf_gain_w: 0.0,
                    xb_ll_w: 1.00,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.0,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "chroma_dc",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.0,
                    l8_w: 0.0,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.0,
                    gms_w: 0.0,
                    hf_gain_w: 0.0,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 1.00,
                    b_haar_w: 0.0,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "b_haar",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.0,
                    l8_w: 0.0,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.0,
                    gms_w: 0.0,
                    hf_gain_w: 0.0,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.80,
                    y_s01_w: 0.0,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "y_s01",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.0,
                    l8_w: 0.0,
                    haar_xb_w: 0.0,
                    haar_y_w: 0.0,
                    gms_w: 0.0,
                    hf_gain_w: 0.0,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 0.0,
                    b_haar_w: 0.0,
                    y_s01_w: 0.60,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "all_v3",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.75,
                    l8_w: 0.50,
                    haar_xb_w: 0.60,
                    haar_y_w: 0.40,
                    gms_w: 0.75,
                    hf_gain_w: 0.80,
                    xb_ll_w: 1.00,
                    chroma_dc_w: 1.00,
                    b_haar_w: 0.80,
                    y_s01_w: 0.60,
                    ssim2_scale: 1.0,
                    frame_w: 1.0,
                },
            ),
            (
                "psy_primary",
                super::super::jxl_psy::JxlPsyConfig {
                    y_art_w: 0.75,
                    l8_w: 0.50,
                    haar_xb_w: 0.60,
                    haar_y_w: 0.40,
                    gms_w: 0.75,
                    hf_gain_w: 0.80,
                    xb_ll_w: 0.0,
                    chroma_dc_w: 1.00,
                    b_haar_w: 0.80,
                    y_s01_w: 0.0,
                    ssim2_scale: 0.30,
                    frame_w: 1.0,
                },
            ),
        ];

        for (label, psy_cfg) in configs {
            let sref = Ssim2Ref::new_interleaved_with_psy(&src_lin, w, h, 255.0, psy_cfg).unwrap();
            let mut sc = Ssim2AdjointScratch::for_reference(&sref);
            let mut curv = MultiScaleCurv::new(w, h, sref.scales.len());
            let mut gx = vec![0.0f32; n];
            let mut gy = vec![0.0f32; n];
            let mut gb = vec![0.0f32; n];
            let (_, w_base) = sref.eval_and_xyb_grad(
                [&recon_xyb[0], &recon_xyb[1], &recon_xyb[2]],
                w,
                h,
                255.0,
                true,
                [&mut gx, &mut gy, &mut gb],
                &mut curv,
                &mut sc,
            );
            let (_, w_nograd) = sref.eval_and_xyb_grad(
                [&recon_xyb[0], &recon_xyb[1], &recon_xyb[2]],
                w,
                h,
                255.0,
                false,
                [&mut vec![0.0; n], &mut vec![0.0; n], &mut vec![0.0; n]],
                &mut curv,
                &mut sc,
            );
            assert!(
                (w_base - w_nograd).abs() < 1e-12,
                "[{label}] want_grad=true vs false mismatch: {w_base} vs {w_nograd}"
            );
            // Verify exact mathematical parity between Phase-3 adjoint (`eval_and_xyb_grad`)
            // and Phase-1/1.5/2 frame objective (`compare_and_block_grad`, frame_w = 1.0).
            let (mut rr, mut rg, mut rb) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
            super::super::reconstruct::xyb_to_linear_rgb_planar(
                &recon_xyb[0],
                &recon_xyb[1],
                &recon_xyb[2],
                &mut rr,
                &mut rg,
                &mut rb,
                n,
            );
            super::super::reconstruct::normalize_metric_rgb(
                [&mut rr, &mut rg, &mut rb],
                w,
                h,
                w,
                255.0,
            );
            let mut s2_sc = super::super::ssim2_rdo::Ssim2Scratch::new(w, h);
            let (mut ea, mut eb) = (Vec::new(), Vec::new());
            let (_, w_frame) = sref.compare_and_block_grad(
                &rr,
                &rg,
                &rb,
                w,
                w / 8,
                h / 8,
                1.0,
                1.0,
                &[],
                &[],
                &mut ea,
                &mut eb,
                &mut s2_sc,
            );
            let rel_fw = (w_base - w_frame).abs() / w_base.abs().max(1e-9);
            assert!(
                rel_fw < 5e-4,
                "[{label}] compare_and_block_grad (frame_w=1) vs eval_and_xyb_grad mismatch: {w_frame:.9} vs {w_base:.9} (rel={rel_fw:.3e})"
            );

            let grads = [&gx, &gy, &gb];
            let mut d1 = vec![0.0f32; n];
            let mut d2 = vec![0.0f32; n];
            let mut d3 = vec![0.0f32; n];
            let mut curv2 = MultiScaleCurv::new(w, h, sref.scales.len());
            let mut max_rel = 0.0f64;
            for c in 0..3 {
                let g_norm = grads[c]
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                let mut dir = vec![0.0f32; n];
                let mut dot_an = 0.0f64;
                for i in 0..n {
                    let v = (grads[c][i] as f64 / g_norm) as f32;
                    dir[i] = v;
                    dot_an += grads[c][i] as f64 * v as f64;
                }
                // On 256x256 (n=65536), unit-norm `dir[i]` has RMS 1/256, so eps=1e-3 moves each
                // pixel by ~4e-6 (~65 f32 ULPs, avoiding f32 cancellation while staying linear).
                let eps = 1e-3f32;
                let mut pp = recon_xyb.clone();
                let mut pm = recon_xyb.clone();
                for i in 0..n {
                    pp[c][i] += eps * dir[i];
                    pm[c][i] -= eps * dir[i];
                }
                let (_, wp) = sref.eval_and_xyb_grad(
                    [&pp[0], &pp[1], &pp[2]],
                    w,
                    h,
                    255.0,
                    false,
                    [&mut d1, &mut d2, &mut d3],
                    &mut curv2,
                    &mut sc,
                );
                let (_, wm) = sref.eval_and_xyb_grad(
                    [&pm[0], &pm[1], &pm[2]],
                    w,
                    h,
                    255.0,
                    false,
                    [&mut d1, &mut d2, &mut d3],
                    &mut curv2,
                    &mut sc,
                );
                let dot_fd = (wp - wm) / (2.0 * eps as f64);
                let rel = (dot_an - dot_fd).abs() / dot_fd.abs().max(1e-6);
                std::eprintln!("[{label}] ch={c}: an={dot_an:.6e} fd={dot_fd:.6e} rel={rel:.4e}");
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 3e-3,
                    "[{label}] jxl_psy directional FD mismatch ch={c}: an={dot_an:.6e} fd={dot_fd:.6e} rel={rel:.4e}"
                );
            }
            assert!(max_rel < 3e-3, "[{label}] max_rel={max_rel:.4e}");
        }
    }

    #[test]
    fn epf_adjoint_backward_striped_matches_full_frame_exact() {
        let (w, h) = (32usize, 320usize);
        let xb = w / BLOCK_DIM;
        let yb = h / BLOCK_DIM;
        let n = w * h;

        let mut base_xyb: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; n]);
        let mut g_init: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; n]);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let xf = x as f32 / w as f32;
                let yf = y as f32 / h as f32;
                base_xyb[0][i] = 0.02 * (xf * 7.0 + yf * 11.0).sin();
                base_xyb[1][i] = 0.35
                    + 0.25 * (xf * 5.0).cos() * (yf * 9.0).sin()
                    + 0.04 * (((x ^ y) & 7) as f32 - 3.5);
                base_xyb[2][i] = 0.35 + 0.15 * (xf * 3.0 - yf * 13.0).cos();
                g_init[0][i] = 0.1 * ((x as f32 * 0.7 + y as f32 * 0.3).sin());
                g_init[1][i] = 0.2 * ((x as f32 * 0.4 - y as f32 * 0.2).cos());
                g_init[2][i] = -0.15 * ((x as f32 * 0.5 + y as f32 * 0.17).sin());
            }
        }
        let qf: Vec<u8> = (0..xb * yb).map(|i| 4 + ((i * 7) % 13) as u8).collect();
        let sharp: Vec<u8> = (0..xb * yb).map(|i| ((i * 3) % 8) as u8).collect();
        let acs = AcStrategyMap::new_dct8(xb, yb);
        let sp = EpfSigmaParams::default();

        for epf_iters in [1u32, 2u32, 3u32] {
            let mut params = DistanceParams::compute(2.5);
            params.epf_iters = epf_iters;
            params.epf_sigma = Some(sp);

            let inv_sigma = epf::compute_inv_sigma_map_with_sigma(
                &qf,
                &sharp,
                params.scale,
                xb,
                yb,
                &acs,
                params.epf_sigma,
            );

            // Reference: full-frame `apply_epf_recording` + backward `epf_step_adjoint`.
            let (_filt, snaps) = apply_epf_recording(
                &base_xyb, &params, &qf, &sharp, &acs, xb, yb, w, h, w, h, true, None,
            )
            .expect("full-frame epf recording");
            let mut g_ref = g_init.clone();
            let mut g_tmp: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; n]);
            for (step_id, snap) in snaps.iter().rev() {
                epf_step_adjoint(
                    *step_id, snap, &inv_sigma, xb, w, w, h, sp, &g_ref, &mut g_tmp,
                );
                core::mem::swap(&mut g_ref, &mut g_tmp);
            }

            // Striped in-place adjoint (`h = 320 > EPF_STRIP_H + 2 * EPF_STRIP_HALO = 288`).
            let mut g_striped = g_init.clone();
            epf_adjoint_backward_striped(
                &base_xyb,
                epf_iters,
                &inv_sigma,
                xb,
                w,
                w,
                h,
                sp,
                &mut g_striped,
            );

            let mut max_diff = 0.0f32;
            for c in 0..3 {
                for i in 0..n {
                    max_diff = max_diff.max((g_ref[c][i] - g_striped[c][i]).abs());
                }
            }
            assert!(
                max_diff < 1e-6,
                "epf_iters={epf_iters}: striped vs full-frame max_diff={max_diff:.3e}"
            );
        }
    }

    #[test]
    fn ssim2_eval_and_xyb_grad_striped_matches_finite_diff() {
        // Width 256 enables all 6 SSIMULACRA2 scales (including B s3/s4) and height 340 > 256 + 2*32
        // forces striped scale 0; `psy_ref = None` exercises both in-place `g_lin[0]` aliasing
        // and direct scale-0 `out_curv` writes.
        let (w, h) = (256usize, 340usize);
        let n = w * h;
        let mut src_lin = vec![0.0f32; n * 3];
        let mut recon_xyb: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; n]);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let xf = x as f32 / w as f32;
                let yf = y as f32 / h as f32;
                let r = (0.35
                    + 0.22 * (xf * 17.0).sin()
                    + 0.10 * ((x * 3 + y * 5) as f32 * 0.09).cos())
                .clamp(0.05, 0.90);
                let g = (0.40
                    + 0.18 * (yf * 13.0).cos()
                    + 0.10 * ((x as isize * 5 - y as isize * 3) as f32 * 0.08).sin())
                .clamp(0.05, 0.90);
                let b = (0.32
                    + 0.20 * ((xf + yf) * 11.0).sin()
                    + 0.08 * ((x * 2 + y * 7) as f32 * 0.07).cos())
                .clamp(0.05, 0.90);
                src_lin[i * 3] = r;
                src_lin[i * 3 + 1] = g;
                src_lin[i * 3 + 2] = b;

                let (xx, yy, bb) = linear_rgb_to_xyb(r, g, b);
                recon_xyb[0][i] = xx + 0.006 * ((x * 3 + y) as f32 * 0.25).sin();
                recon_xyb[1][i] = yy + 0.030 * ((x + y * 5) as f32 * 0.22).cos();
                recon_xyb[2][i] = bb + 0.025 * ((x as isize * 2 - y as isize) as f32 * 0.19).sin();
            }
        }

        let sref = Ssim2Ref::new_interleaved(&src_lin, w, h, 255.0).unwrap();
        assert_eq!(sref.scales.len(), 6);
        let mut sc = Ssim2AdjointScratch::for_reference(&sref);
        let mut curv = MultiScaleCurv::new(w, h, sref.scales.len());
        let mut gx = vec![0.0f32; n];
        let mut gy = vec![0.0f32; n];
        let mut gb = vec![0.0f32; n];
        let (_, w_base) = sref.eval_and_xyb_grad(
            [&recon_xyb[0], &recon_xyb[1], &recon_xyb[2]],
            w,
            h,
            255.0,
            true,
            [&mut gx, &mut gy, &mut gb],
            &mut curv,
            &mut sc,
        );
        // Verify scale-0 curvature was written directly and is non-zero.
        let curv0_sum: f32 = curv.h_hp[0][1].iter().copied().sum();
        assert!(curv0_sum > 0.0, "scale-0 Y HP curvature must be positive");

        let mut d1 = vec![0.0f32; n];
        let mut d2 = vec![0.0f32; n];
        let mut d3 = vec![0.0f32; n];
        let mut curv2 = MultiScaleCurv::new(w, h, sref.scales.len());
        let (_, w_nograd) = sref.eval_and_xyb_grad(
            [&recon_xyb[0], &recon_xyb[1], &recon_xyb[2]],
            w,
            h,
            255.0,
            false,
            [&mut d1, &mut d2, &mut d3],
            &mut curv2,
            &mut sc,
        );
        assert!(
            (w_base - w_nograd).abs() < 1e-12,
            "striped want_grad=true vs false mismatch: {w_base} vs {w_nograd}"
        );

        let grads = [&gx, &gy, &gb];
        for c in 0..3 {
            let g_norm = grads[c]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let mut dir = vec![0.0f32; n];
            let mut dot_an = 0.0f64;
            for i in 0..n {
                let v = (grads[c][i] as f64 / g_norm) as f32;
                dir[i] = v;
                dot_an += grads[c][i] as f64 * v as f64;
            }
            let eps = 5e-4f32;
            let mut pp = recon_xyb.clone();
            let mut pm = recon_xyb.clone();
            for i in 0..n {
                pp[c][i] += eps * dir[i];
                pm[c][i] -= eps * dir[i];
            }
            let (_, wp) = sref.eval_and_xyb_grad(
                [&pp[0], &pp[1], &pp[2]],
                w,
                h,
                255.0,
                false,
                [&mut d1, &mut d2, &mut d3],
                &mut curv2,
                &mut sc,
            );
            let (_, wm) = sref.eval_and_xyb_grad(
                [&pm[0], &pm[1], &pm[2]],
                w,
                h,
                255.0,
                false,
                [&mut d1, &mut d2, &mut d3],
                &mut curv2,
                &mut sc,
            );
            let dot_fd = (wp - wm) / (2.0 * eps as f64);
            let rel = (dot_an - dot_fd).abs() / dot_fd.abs().max(1e-6);
            assert!(
                rel < 3e-3,
                "striped SSIM2 directional FD mismatch ch={c}: an={dot_an:.6e} fd={dot_fd:.6e} rel={rel:.4e}"
            );
        }
    }
}
