// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

// archmage::arcane macro expansion doesn't propagate function-level allows.
#![allow(clippy::too_many_arguments)]

//! Encoder-side reconstruction pipeline.
//!
//! Simulates what the decoder produces from quantized coefficients, enabling:
//! - EPF sharpness selection (compare reconstruction vs original)
//! - Butteraugli quantization loop (iterative quality refinement)
//!
//! The pipeline: dequantize -> CfL restore -> LLF from DC -> IDCT -> [gab smooth] -> [EPF]

use super::ac_strategy::{
    AcStrategyMap, RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV1, RAW_STRATEGY_AFV2, RAW_STRATEGY_AFV3,
    RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8,
    RAW_STRATEGY_DCT8X4, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16,
    RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT64X64,
    RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128, RAW_STRATEGY_IDENTITY,
};
use super::chroma_from_luma::{CflMap, ytob_ratio, ytox_ratio};
use super::common::*;
use super::dct::*;
use super::frame::DistanceParams;
use super::quantize::adjust_quant_bias;

/// Undo the forward opsin transform's `intensity_target / 255` scale before
/// comparing with normalized linear-light reference pixels. Only visible
/// samples participate; row padding is not an image neighbor.
pub(crate) fn normalize_metric_rgb(
    planes: [&mut [f32]; 3],
    width: usize,
    height: usize,
    stride: usize,
    intensity_target: f32,
) {
    if intensity_target == 255.0 {
        return;
    }
    let scale = 255.0 / intensity_target;
    for plane in planes {
        if stride == width {
            for value in &mut plane[..width * height] {
                *value *= scale;
            }
        } else {
            for y in 0..height {
                for value in &mut plane[y * stride..y * stride + width] {
                    *value *= scale;
                }
            }
        }
    }
}

#[cfg(all(
    test,
    any(
        feature = "butteraugli-loop",
        feature = "ssim2-loop",
        feature = "zensim-loop"
    )
))]
mod metric_rgb_tests {
    #[test]
    fn normalization_preserves_padding_and_matches_packed_rows() {
        for intensity in [255.0, 1000.0, 10000.0] {
            let mut packed: [Vec<f32>; 3] =
                core::array::from_fn(|c| (0..6).map(|i| (i + c) as f32 * 0.125).collect());
            let mut strided: [Vec<f32>; 3] = core::array::from_fn(|c| {
                let mut plane = vec![f32::NAN; 10];
                plane[..3].copy_from_slice(&packed[c][..3]);
                plane[5..8].copy_from_slice(&packed[c][3..]);
                plane
            });
            let [r, g, b] = &mut packed;
            super::normalize_metric_rgb([r, g, b], 3, 2, 3, intensity);
            let [r, g, b] = &mut strided;
            super::normalize_metric_rgb([r, g, b], 3, 2, 5, intensity);
            for c in 0..3 {
                for y in 0..2 {
                    for x in 0..3 {
                        assert_eq!(
                            packed[c][y * 3 + x].to_bits(),
                            strided[c][y * 5 + x].to_bits()
                        );
                    }
                    assert!(strided[c][y * 5 + 3..y * 5 + 5].iter().all(|v| v.is_nan()));
                }
            }
        }
    }
}

/// Dequantize `quant_dc` into the post-CfL float DC grid
/// (`shared.dc_storage` equivalent — libjxl `DequantDC`,
/// compressed_dc.cc:201). Row-major flat `[c][by * xsize_blocks + bx]`.
///
/// Channel B applies the DC CfL term `(stored_b + stored_y * 0.5) /
/// inv_factor` — `0.5` = `kYToBRatio · INV_DC_QUANT[B] / INV_DC_QUANT[Y]`
/// = `1.0 · 256/512`, matching the decoder's `MulAdd(in_y, cfl_fac_b,
/// in_b)` in scaled units (verified W45-RECON 2026-09-22).
pub(crate) fn dequant_dc_grid(
    quant_dc: &[Vec<Vec<i32>>; 3],
    params: &DistanceParams,
    xsize_blocks: usize,
    ysize_blocks: usize,
) -> [Vec<f32>; 3] {
    let dc_mul = (1u32 << params.extra_dc_precision) as f32;
    let inv_factor = [
        params.inv_dc_quant[0] * params.scale_dc * dc_mul,
        params.inv_dc_quant[1] * params.scale_dc * dc_mul,
        params.inv_dc_quant[2] * params.scale_dc * dc_mul,
    ];
    let dc_cfl_factor_x = params.dc_cfl_factor(0);
    let dc_cfl_factor_b = params.dc_cfl_factor(2);
    let mut out = [
        vec![0.0f32; xsize_blocks * ysize_blocks],
        vec![0.0f32; xsize_blocks * ysize_blocks],
        vec![0.0f32; xsize_blocks * ysize_blocks],
    ];
    for (by, row) in quant_dc[0][..ysize_blocks].iter().enumerate() {
        for (bx, &dc_x) in row[..xsize_blocks].iter().enumerate() {
            let i = by * xsize_blocks + bx;
            let dc_y = quant_dc[1][by][bx] as f32;
            out[0][i] = (dc_x as f32 + dc_y * dc_cfl_factor_x) / inv_factor[0];
            out[1][i] = dc_y / inv_factor[1];
            out[2][i] = (quant_dc[2][by][bx] as f32 + dc_y * dc_cfl_factor_b) / inv_factor[2];
        }
    }
    out
}

/// libjxl `AdaptiveDCSmoothing` port (compressed_dc.cc:92-197,
/// `ComputePixel`). 3×3 weighted smooth of the dequantized DC grid,
/// gap-gated per pixel: `sm = w0·mc + w1·(4 sides) + w2·(4 corners)`,
/// `gap = max(0.5, max_c |mc−sm| / dc_factor[c])`,
/// `out = mc + (sm − mc) · max(0, 3 − 4·gap)`. Borders (first/last row
/// and column) pass through unchanged, matching libjxl's loop bounds.
///
/// `dc_factors[c]` is libjxl `MulDC()[c]` = the dequant step per
/// *base-precision* DC unit (`1 / (INV_DC_QUANT[c] · scale_dc)` — no
/// `extra_dc_precision` divisor; libjxl passes `MulDC()` bare, dec.cc
/// via `dec_modular.cc`/`enc_cache.cc`).
pub(crate) fn adaptive_dc_smooth(
    dc: &mut [Vec<f32>; 3],
    xsize: usize,
    ysize: usize,
    dc_factors: &[f32; 3],
) {
    const W1: f32 = 0.20345139757231578;
    const W2: f32 = 0.0334829185968739;
    const W0: f32 = 1.0 - 4.0 * (W1 + W2);
    if ysize <= 2 || xsize <= 2 {
        return;
    }
    let mut smoothed = dc.clone();
    for y in 1..ysize - 1 {
        for x in 1..xsize - 1 {
            let mut gap = 0.5f32;
            let mut mc = [0.0f32; 3];
            let mut sm = [0.0f32; 3];
            for (c, ch) in dc.iter().enumerate() {
                let i = y * xsize + x;
                let center = ch[i];
                let side = ch[i - 1] + ch[i + 1] + ch[i - xsize] + ch[i + xsize];
                let corner =
                    ch[i - xsize - 1] + ch[i - xsize + 1] + ch[i + xsize - 1] + ch[i + xsize + 1];
                mc[c] = center;
                sm[c] = center * W0 + side * W1 + corner * W2;
                gap = gap.max((center - sm[c]).abs() / dc_factors[c]);
            }
            let factor = (3.0 - 4.0 * gap).max(0.0);
            for c in 0..3 {
                smoothed[c][y * xsize + x] = mc[c] + (sm[c] - mc[c]) * factor;
            }
        }
    }
    *dc = smoothed;
}

/// Exact reverse-mode adjoint (and Gauss-Newton diagonal curvature transport)
/// of [`adaptive_dc_smooth`]. Maps `(g_out, h_out)` wrt smoothed DC back to
/// `(g_in, h_in)` wrt pre-smoothed dequantized DC, including the exact
/// piecewise-linear derivative through `factor = max(0, 3 - 4 * gap)` on
/// transition blocks (`0.5 < gap < 0.75`).
pub(crate) fn adaptive_dc_smooth_adjoint(
    dc_in: &[Vec<f32>; 3],
    xsize: usize,
    ysize: usize,
    dc_factors: &[f32; 3],
    g_out: &[Vec<f32>; 3],
    h_out: &[Vec<f32>; 3],
) -> ([Vec<f32>; 3], [Vec<f32>; 3]) {
    const W1: f32 = 0.20345139757231578;
    const W2: f32 = 0.0334829185968739;
    const W0: f32 = 1.0 - 4.0 * (W1 + W2);
    if ysize <= 2 || xsize <= 2 {
        return (g_out.clone(), h_out.clone());
    }
    let n = xsize * ysize;
    let mut g_in: [Vec<f32>; 3] = core::array::from_fn(|_| alloc::vec![0.0f32; n]);
    let mut h_in: [Vec<f32>; 3] = core::array::from_fn(|_| alloc::vec![0.0f32; n]);

    // Borders pass through unchanged.
    for y in 0..ysize {
        for x in 0..xsize {
            if y == 0 || y + 1 == ysize || x == 0 || x + 1 == xsize {
                let i = y * xsize + x;
                for c in 0..3 {
                    g_in[c][i] = g_out[c][i];
                    h_in[c][i] = h_out[c][i];
                }
            }
        }
    }

    for y in 1..ysize - 1 {
        for x in 1..xsize - 1 {
            let i = y * xsize + x;
            let sides = [i - 1, i + 1, i - xsize, i + xsize];
            let corners = [i - xsize - 1, i - xsize + 1, i + xsize - 1, i + xsize + 1];

            let mut gap = 0.5f32;
            let mut gap_ch: Option<usize> = None;
            let mut diff = [0.0f32; 3];
            for c in 0..3 {
                let ch = &dc_in[c];
                let center = ch[i];
                let side = ch[sides[0]] + ch[sides[1]] + ch[sides[2]] + ch[sides[3]];
                let corner = ch[corners[0]] + ch[corners[1]] + ch[corners[2]] + ch[corners[3]];
                let sm = center * W0 + side * W1 + corner * W2;
                let d = center - sm;
                diff[c] = d;
                let g_c = d.abs() / dc_factors[c];
                if g_c > gap {
                    gap = g_c;
                    gap_ch = Some(c);
                }
            }
            let factor = (3.0 - 4.0 * gap).max(0.0);
            let wc = (1.0 - factor) + factor * W0;
            let ws = factor * W1;
            let wk = factor * W2;
            let wc2 = wc * wc;
            let ws2 = ws * ws;
            let wk2 = wk * wk;

            for c in 0..3 {
                let go = g_out[c][i];
                let ho = h_out[c][i];
                g_in[c][i] += wc * go;
                h_in[c][i] += wc2 * ho;
                if factor > 0.0 {
                    for &s_idx in &sides {
                        g_in[c][s_idx] += ws * go;
                        h_in[c][s_idx] += ws2 * ho;
                    }
                    for &k_idx in &corners {
                        g_in[c][k_idx] += wk * go;
                        h_in[c][k_idx] += wk2 * ho;
                    }
                }
            }

            // Exact piecewise-linear derivative through `factor = 3 - 4 * gap` when 0.5 < gap < 0.75.
            if factor > 0.0
                && let Some(c_max) = gap_ch
            {
                let d_max = diff[c_max];
                if d_max != 0.0 {
                    let g_factor =
                        -(g_out[0][i] * diff[0] + g_out[1][i] * diff[1] + g_out[2][i] * diff[2]);
                    let g_dmax = (-4.0 * g_factor) * d_max.signum() / dc_factors[c_max];
                    g_in[c_max][i] += g_dmax * (1.0 - W0);
                    for &s_idx in &sides {
                        g_in[c_max][s_idx] -= g_dmax * W1;
                    }
                    for &k_idx in &corners {
                        g_in[c_max][k_idx] -= g_dmax * W2;
                    }
                }
            }
        }
    }
    (g_in, h_in)
}

/// Reconstruct XYB pixel planes from quantized coefficients.
///
/// This simulates the decoder's output BEFORE gaborish smooth and EPF.
/// Returns `(xyb_x, xyb_y, xyb_b)` as flat arrays of size `padded_width * padded_height`.
///
/// # Arguments
/// * `quant_dc` - Quantized DC per channel `[Vec<Vec<i32>>; 3]`
/// * `quant_ac` - Quantized AC per channel `[Vec<Vec<[i32; 64]>>; 3]`
/// * `params` - Distance parameters (scale, qm_scale, etc.)
/// * `quant_field` - Per-block raw quantization values (u8)
/// * `cfl_map` - Chroma-from-luma tile map
/// * `ac_strategy` - Per-block AC strategy map
/// * `xsize_blocks` - Image width in 8x8 blocks
/// * `ysize_blocks` - Image height in 8x8 blocks
/// * `dc_smoothing` - When true, model the decoder's
///   `AdaptiveDCSmoothing` pass on the dequantized DC grid (libjxl
///   `RoundtripImage` applies it because the frame header clears
///   `kSkipAdaptiveDCSmoothing`). Strict-libjxl parity only — the
///   shipped stream is identical either way; this changes only what
///   the internal metric measures.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_xyb(
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    params: &DistanceParams,
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    ysize_blocks: usize,
    dc_smoothing: bool,
    // W45-RECON part 14: strict `DequantBlock` parity — `DequantMatrix`
    // (1/qm f32 tables), `AdjustQuantBias` with the NEON
    // `ApproximateReciprocal`, `inv_global_scale/quant * dm_mul`
    // scaling, and fused `MulAdd` CfL (libjxl `dec_group.cc`).
    strict_qm: bool,
    // W45-RECON part 15: strict `ComputeScaledIDCT` pass order
    // (horizontal-frequency inverse first) via the `*_lj` wrappers.
    strict_dct_order: bool,
) -> [Vec<f32>; 3] {
    let num_pixels = xsize_blocks * ysize_blocks * BLOCK_DIM * BLOCK_DIM;
    let mut planes = core::array::from_fn(|_| jxl_simd::vec_f32_dirty(num_pixels));
    reconstruct_xyb_into(
        quant_dc,
        quant_ac,
        params,
        quant_field,
        cfl_map,
        ac_strategy,
        xsize_blocks,
        ysize_blocks,
        dc_smoothing,
        strict_qm,
        strict_dct_order,
        [0, 0, xsize_blocks, ysize_blocks],
        &mut planes,
    );
    planes
}

/// Replace the pixels of a transform-closed block rectangle in existing XYB
/// planes. Smoothing still reads the surrounding DC grid before reconstruction.
#[allow(clippy::too_many_arguments)]
pub(super) fn reconstruct_xyb_into(
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    params: &DistanceParams,
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    ysize_blocks: usize,
    dc_smoothing: bool,
    strict_qm: bool,
    strict_dct_order: bool,
    [x0, y0, x1, y1]: [usize; 4],
    planes: &mut [Vec<f32>; 3],
) {
    // 7b.1a (#74): band-parallel reconstruction. Bands of
    // TILE_DIM_IN_BLOCKS (8) block rows = 64 px — transforms are
    // tile-contained vertically (the AC strategy search selects within
    // 8-block tiles), so every transform's pixel output lands entirely
    // inside one band: disjoint writes, byte-identical under any
    // schedule. The per-band worker re-enters the SIMD target-feature
    // region via the arch token (Copy + Send), mirroring how libjxl
    // pool-threads ReconstructImage inside its EPF sharpness search.
    let padded_width = xsize_blocks * BLOCK_DIM;
    let mut crosses_8 = false;
    let mut crosses_32 = false;
    for by in y0..y1 {
        for bx in x0..x1 {
            if ac_strategy.is_first(bx, by) {
                let cy = ac_strategy.covered_blocks_y(bx, by);
                let end_by = by + cy - 1;
                if by / 8 != end_by / 8 {
                    crosses_8 = true;
                }
                if by / GROUP_DIM_IN_BLOCKS != end_by / GROUP_DIM_IN_BLOCKS {
                    crosses_32 = true;
                    break;
                }
            }
        }
        if crosses_32 {
            break;
        }
    }
    // 32-block (256px) bands match JXL AC groups so any legal DCT128/shifted transform is
    // band-contained; unaligned local crops fall back cleanly to a single band.
    let band_blocks = if crosses_32 {
        ysize_blocks.max(1)
    } else if crosses_8 {
        GROUP_DIM_IN_BLOCKS
    } else {
        8usize
    };
    let band_px_len = band_blocks * BLOCK_DIM * padded_width;

    // Decoder-faithful DC grid (strict libjxl parity): dequantize once,
    // then apply `AdaptiveDCSmoothing` — the gap gate needs the full
    // 3×3 neighborhood, so the grid must be computed before banding.
    let dc_grid = if dc_smoothing {
        let mut grid = dequant_dc_grid(quant_dc, params, xsize_blocks, ysize_blocks);
        // libjxl passes `quantizer.MulDC()` bare — the step per
        // *base-precision* DC unit (no `1 << extra_dc_precision`
        // divisor). At e8+ (edp=1) the gap is therefore measured in
        // units 2× coarser than the stored ints.
        let dc_factors = [
            1.0 / (params.inv_dc_quant[0] * params.scale_dc),
            1.0 / (params.inv_dc_quant[1] * params.scale_dc),
            1.0 / (params.inv_dc_quant[2] * params.scale_dc),
        ];
        adaptive_dc_smooth(&mut grid, xsize_blocks, ysize_blocks, &dc_factors);
        Some(grid)
    } else {
        None
    };
    let dc_grid = dc_grid.as_ref();

    let run_band = |band_idx: usize, band: &mut [&mut [f32]; 3]| {
        let band_start = band_idx * band_blocks;
        let by_start = band_start.max(y0);
        let by_end = (band_start + band_blocks).min(y1);
        if by_start >= by_end {
            return;
        }
        let offset = (by_start - band_start) * BLOCK_DIM * padded_width;
        let [a, b, c] = band;
        let band = &mut [&mut a[offset..], &mut b[offset..], &mut c[offset..]];
        #[cfg(target_arch = "x86_64")]
        {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V3Token::summon() {
                return reconstruct_xyb_avx2(
                    token,
                    quant_dc,
                    quant_ac,
                    dc_grid,
                    params,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    xsize_blocks,
                    (x0, x1),
                    by_start,
                    by_end,
                    band,
                    strict_qm,
                    strict_dct_order,
                );
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use archmage::SimdToken;
            if let Some(token) = archmage::NeonToken::summon() {
                return reconstruct_xyb_neon(
                    token,
                    quant_dc,
                    quant_ac,
                    dc_grid,
                    params,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    xsize_blocks,
                    (x0, x1),
                    by_start,
                    by_end,
                    band,
                    strict_qm,
                    strict_dct_order,
                );
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            use archmage::SimdToken;
            if let Some(token) = archmage::Wasm128Token::summon() {
                return reconstruct_xyb_wasm128(
                    token,
                    quant_dc,
                    quant_ac,
                    dc_grid,
                    params,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    xsize_blocks,
                    (x0, x1),
                    by_start,
                    by_end,
                    band,
                    strict_qm,
                    strict_dct_order,
                );
            }
        }
        reconstruct_xyb_impl(
            quant_dc,
            quant_ac,
            dc_grid,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            xsize_blocks,
            (x0, x1),
            by_start,
            by_end,
            band,
            strict_qm,
            strict_dct_order,
        )
    };

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let [p0, p1, p2] = planes;
        let c0: Vec<&mut [f32]> = p0.par_chunks_mut(band_px_len).collect();
        let c1: Vec<&mut [f32]> = p1.par_chunks_mut(band_px_len).collect();
        let c2: Vec<&mut [f32]> = p2.par_chunks_mut(band_px_len).collect();
        c0.into_par_iter()
            .zip(c1.into_par_iter())
            .zip(c2.into_par_iter())
            .enumerate()
            .for_each(|(band_idx, ((b0, b1), b2))| {
                let mut band: [&mut [f32]; 3] = [b0, b1, b2];
                run_band(band_idx, &mut band);
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        let [p0, p1, p2] = planes;
        for (band_idx, ((b0, b1), b2)) in p0
            .chunks_mut(band_px_len)
            .zip(p1.chunks_mut(band_px_len))
            .zip(p2.chunks_mut(band_px_len))
            .enumerate()
        {
            let mut band: [&mut [f32]; 3] = [b0, b1, b2];
            run_band(band_idx, &mut band);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn reconstruct_xyb_avx2(
    _token: archmage::X64V3Token,
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    dc_grid: Option<&[Vec<f32>; 3]>,
    params: &DistanceParams,
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    x_bounds: (usize, usize),
    by_start: usize,
    by_end: usize,
    planes: &mut [&mut [f32]; 3],
    strict_qm: bool,
    strict_dct_order: bool,
) {
    reconstruct_xyb_impl(
        quant_dc,
        quant_ac,
        dc_grid,
        params,
        quant_field,
        cfl_map,
        ac_strategy,
        xsize_blocks,
        x_bounds,
        by_start,
        by_end,
        planes,
        strict_qm,
        strict_dct_order,
    )
}

#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn reconstruct_xyb_neon(
    _token: archmage::NeonToken,
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    dc_grid: Option<&[Vec<f32>; 3]>,
    params: &DistanceParams,
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    x_bounds: (usize, usize),
    by_start: usize,
    by_end: usize,
    planes: &mut [&mut [f32]; 3],
    strict_qm: bool,
    strict_dct_order: bool,
) {
    reconstruct_xyb_impl(
        quant_dc,
        quant_ac,
        dc_grid,
        params,
        quant_field,
        cfl_map,
        ac_strategy,
        xsize_blocks,
        x_bounds,
        by_start,
        by_end,
        planes,
        strict_qm,
        strict_dct_order,
    )
}

#[cfg(target_arch = "wasm32")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn reconstruct_xyb_wasm128(
    _token: archmage::Wasm128Token,
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    dc_grid: Option<&[Vec<f32>; 3]>,
    params: &DistanceParams,
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    x_bounds: (usize, usize),
    by_start: usize,
    by_end: usize,
    planes: &mut [&mut [f32]; 3],
    strict_qm: bool,
    strict_dct_order: bool,
) {
    reconstruct_xyb_impl(
        quant_dc,
        quant_ac,
        dc_grid,
        params,
        quant_field,
        cfl_map,
        ac_strategy,
        xsize_blocks,
        x_bounds,
        by_start,
        by_end,
        planes,
        strict_qm,
        strict_dct_order,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_xyb_impl(
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    dc_grid: Option<&[Vec<f32>; 3]>,
    params: &DistanceParams,
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    x_bounds: (usize, usize),
    by_start: usize,
    by_end: usize,
    planes: &mut [&mut [f32]; 3],
    strict_qm: bool,
    strict_dct_order: bool,
) {
    // 7b.1a (#74): band variant. `planes` are BAND slices covering pixel
    // rows `by_start*8 .. by_end*8`; all writes are band-relative
    // (`by - by_start`), all reads (quant_*, cfl, strategy) stay
    // absolute. Transforms are 64px-tile-contained vertically (the AC
    // search selects within 8-block tiles), so bands aligned to
    // TILE_DIM_IN_BLOCKS never split a transform — every write lands in
    // this band. Disjoint bands => byte-identical under any schedule.
    let padded_width = xsize_blocks * BLOCK_DIM;

    let x_qm_mul = jxl_simd::fast_powf(1.25, params.x_qm_scale as f32 - 2.0);
    let b_qm_mul = jxl_simd::fast_powf(1.25, params.b_qm_scale as f32 - 2.0);
    // libjxl dec_cache.h: dm multipliers via `std::pow(1/1.25f, scale-2)`
    // — a true powf, not the `FastPowf` polynomial.
    let x_dm_mul = (1.0f32 / 1.25f32).powf(params.x_qm_scale as f32 - 2.0);
    let b_dm_mul = (1.0f32 / 1.25f32).powf(params.b_qm_scale as f32 - 2.0);

    // Pre-allocate scratch buffers to avoid per-block heap allocations.
    // Max block size is 16384 (DCT128x128 = 128x128 coefficients).
    const MAX_BLOCK_SIZE: usize = 16384;
    let mut dequant_scratch = [
        jxl_simd::vec_f32_dirty(MAX_BLOCK_SIZE),
        jxl_simd::vec_f32_dirty(MAX_BLOCK_SIZE),
        jxl_simd::vec_f32_dirty(MAX_BLOCK_SIZE),
    ];
    let mut transpose_scratch = jxl_simd::vec_f32_dirty(MAX_BLOCK_SIZE);
    let mut idct_scratch = jxl_simd::vec_f32_dirty(MAX_BLOCK_SIZE);

    // Process all first-blocks
    for by in by_start..by_end {
        for bx in x_bounds.0..x_bounds.1 {
            if !ac_strategy.is_first(bx, by) {
                continue;
            }

            let raw_strategy = ac_strategy.raw_strategy(bx, by);
            let covered_x = ac_strategy.covered_blocks_x(bx, by);
            let covered_y = ac_strategy.covered_blocks_y(bx, by);
            // Use PHYSICAL coverage for coefficient iteration and pixel output.
            // The IDCT expects coefficients in natural (pre-swap) layout.
            // Match the encoder's coefficient layout: swap cx/cy so cx >= cy.
            // This gives the same stride and block mapping as the encoder's
            // quantize_ac_block. After dequantizing, we transpose back to the
            // IDCT's expected (natural) layout.
            let transpose_slots = covered_y > covered_x;
            let (cx, cy) = if transpose_slots {
                (covered_y, covered_x)
            } else {
                (covered_x, covered_y)
            };
            let block_width = cx * BLOCK_DIM;
            let block_height = cy * BLOCK_DIM;
            let size = block_width * block_height;

            // CfL factors for this tile
            let tx = bx / TILE_DIM_IN_BLOCKS;
            let ty = by / TILE_DIM_IN_BLOCKS;
            let x_factor = ytox_ratio(cfl_map.ytox_at(tx, ty));
            let b_factor = ytob_ratio(cfl_map.ytob_at(tx, ty));

            // DCT8 fast path: SIMD dequant + CfL + IDCT in one optimized pass
            if raw_strategy == RAW_STRATEGY_DCT8 {
                let weights_x: &[f32; 64] = if strict_qm {
                    as_array_ref(
                        super::quant::dequant_matrix_lj(RAW_STRATEGY_DCT8 as usize, 0),
                        0,
                    )
                } else {
                    as_array_ref(
                        super::quant::quant_weights_for(
                            params.custom_dequant.as_deref(),
                            RAW_STRATEGY_DCT8 as usize,
                            0,
                        ),
                        0,
                    )
                };
                let weights_y: &[f32; 64] = if strict_qm {
                    as_array_ref(
                        super::quant::dequant_matrix_lj(RAW_STRATEGY_DCT8 as usize, 1),
                        0,
                    )
                } else {
                    as_array_ref(
                        super::quant::quant_weights_for(
                            params.custom_dequant.as_deref(),
                            RAW_STRATEGY_DCT8 as usize,
                            1,
                        ),
                        0,
                    )
                };
                let weights_b: &[f32; 64] = if strict_qm {
                    as_array_ref(
                        super::quant::dequant_matrix_lj(RAW_STRATEGY_DCT8 as usize, 2),
                        0,
                    )
                } else {
                    as_array_ref(
                        super::quant::quant_weights_for(
                            params.custom_dequant.as_deref(),
                            RAW_STRATEGY_DCT8 as usize,
                            2,
                        ),
                        0,
                    )
                };

                let mut dq_x = uninit_buf::<64>();
                let mut dq_y = uninit_buf::<64>();
                let mut dq_b = uninit_buf::<64>();

                if strict_qm {
                    // libjxl DequantBlock (dec_group.cc): scaled_dequant =
                    // inv_global_scale/quant * dm_mul; dq = bias*(mat*scaled);
                    // CfL via MulAdd.
                    let quant = quant_field[by * xsize_blocks + bx] as f32;
                    let s = params.inv_scale / quant;
                    let scaled = [s * x_dm_mul, s, s * b_dm_mul];
                    dq_x[0] = 0.0;
                    dq_y[0] = 0.0;
                    dq_b[0] = 0.0;
                    for i in 1..64 {
                        let dy = super::quantize::adjust_quant_bias_lj(quant_ac[1][by][bx][i], 1)
                            * (weights_y[i] * scaled[1]);
                        dq_y[i] = dy;
                        dq_x[i] = x_factor.mul_add(
                            dy,
                            super::quantize::adjust_quant_bias_lj(quant_ac[0][by][bx][i], 0)
                                * (weights_x[i] * scaled[0]),
                        );
                        dq_b[i] = b_factor.mul_add(
                            dy,
                            super::quantize::adjust_quant_bias_lj(quant_ac[2][by][bx][i], 2)
                                * (weights_b[i] * scaled[2]),
                        );
                    }
                } else {
                    let qac = params.scale * quant_field[by * xsize_blocks + bx] as f32;
                    let qac_qm = [qac * x_qm_mul, qac, qac * b_qm_mul];
                    jxl_simd::dequant_block_dct8(
                        &quant_ac[0][by][bx],
                        &quant_ac[1][by][bx],
                        &quant_ac[2][by][bx],
                        weights_x,
                        weights_y,
                        weights_b,
                        qac_qm,
                        x_factor,
                        b_factor,
                        &mut dq_x,
                        &mut dq_y,
                        &mut dq_b,
                    );
                }

                // Restore LLF (DC) for each channel
                // DC CfL uses dc_cfl_factor (0.5 for B channel, 0 for X/Y) —
                // this is separate from the AC-level CfL (x_factor, b_factor)
                // which is already applied by the SIMD kernel for AC positions.
                // DC is NOT subject to tile-level CfL (the generic path skips LLF
                // positions in the CfL loop).
                if let Some(g) = dc_grid {
                    // Decoder-faithful path: post-CfL, post-
                    // `AdaptiveDCSmoothing` dequantized DC (strict parity).
                    let di = by * xsize_blocks + bx;
                    dq_y[0] = g[1][di];
                    dq_x[0] = g[0][di];
                    dq_b[0] = g[2][di];
                } else {
                    let dc_cfl_factor_x: f32 = params.dc_cfl_factor(0);
                    let dc_cfl_factor_b: f32 = params.dc_cfl_factor(2);
                    // W44-AUDIT-8 Phase 5: symmetric inverse — multiply
                    // inv_factor by `dc_mul = 1 << extra_dc_precision` so
                    // the encoder-side reconstruction matches the decoder
                    // (`mul = 1.0 / dc_mul` applied to stored quant_dc).
                    let dc_mul = (1u32 << params.extra_dc_precision) as f32;
                    let inv_factor = [
                        params.inv_dc_quant[0] * params.scale_dc * dc_mul,
                        params.inv_dc_quant[1] * params.scale_dc * dc_mul,
                        params.inv_dc_quant[2] * params.scale_dc * dc_mul,
                    ];
                    let dc_stored = [
                        quant_dc[0][by][bx] as f32,
                        quant_dc[1][by][bx] as f32,
                        quant_dc[2][by][bx] as f32,
                    ];
                    dq_y[0] = dc_stored[1] / inv_factor[1];
                    dq_x[0] = (dc_stored[0] + dc_stored[1] * dc_cfl_factor_x) / inv_factor[0];
                    dq_b[0] = (dc_stored[2] + dc_stored[1] * dc_cfl_factor_b) / inv_factor[2];
                }

                // IDCT + write to output planes
                let pixel_x = bx * BLOCK_DIM;
                let pixel_y = (by - by_start) * BLOCK_DIM; // band-relative
                let out_base = pixel_y * padded_width + pixel_x;

                let mut px = [0.0f32; 64];
                idct_8x8(&dq_x, &mut px);
                for row in 0..BLOCK_DIM {
                    let src = row * BLOCK_DIM;
                    let dst = out_base + row * padded_width;
                    planes[0][dst..dst + BLOCK_DIM].copy_from_slice(&px[src..src + BLOCK_DIM]);
                }
                idct_8x8(&dq_y, &mut px);
                for row in 0..BLOCK_DIM {
                    let src = row * BLOCK_DIM;
                    let dst = out_base + row * padded_width;
                    planes[1][dst..dst + BLOCK_DIM].copy_from_slice(&px[src..src + BLOCK_DIM]);
                }
                idct_8x8(&dq_b, &mut px);
                for row in 0..BLOCK_DIM {
                    let src = row * BLOCK_DIM;
                    let dst = out_base + row * padded_width;
                    planes[2][dst..dst + BLOCK_DIM].copy_from_slice(&px[src..src + BLOCK_DIM]);
                }
                continue;
            }

            // Generic path for non-DCT8 strategies
            // Zero the scratch regions we'll use
            for ch in &mut dequant_scratch {
                ch[..size].fill(0.0);
            }

            for c in 0..3usize {
                let dm_mul = match c {
                    0 => x_dm_mul,
                    2 => b_dm_mul,
                    _ => 1.0,
                };
                let qm_mul = match c {
                    0 => x_qm_mul,
                    2 => b_qm_mul,
                    _ => 1.0,
                };

                // Dequantize AC coefficients
                let qac = params.scale * quant_field[by * xsize_blocks + bx] as f32;
                let weights = if strict_qm {
                    super::quant::dequant_matrix_lj(raw_strategy as usize, c)
                } else {
                    super::quant::quant_weights_for(
                        params.custom_dequant.as_deref(),
                        raw_strategy as usize,
                        c,
                    )
                };

                // Nested loops eliminate per-element integer divisions.
                // Pre-slice weights and dequant rows to eliminate inner bounds checks.
                let inv_qac_qm = 1.0 / (qac * qm_mul);
                // libjxl DequantBlock: scaled_dequant =
                // (inv_global_scale/quant) * dm_mul
                let scaled =
                    (params.inv_scale / quant_field[by * xsize_blocks + bx] as f32) * dm_mul;
                for coef_slot_y in 0..cy {
                    for pos_y in 0..BLOCK_DIM {
                        let y = coef_slot_y * BLOCK_DIM + pos_y;
                        let is_llf_row = y < cy;
                        let row_off = y * block_width;
                        let w_row = &weights[row_off..row_off + block_width];
                        let dq_row = &mut dequant_scratch[c][row_off..row_off + block_width];
                        for coef_slot_x in 0..cx {
                            let (phys_row_off, phys_col_off) = if transpose_slots {
                                (coef_slot_x, coef_slot_y)
                            } else {
                                (coef_slot_y, coef_slot_x)
                            };
                            let row = &quant_ac[c][by + phys_row_off][bx + phys_col_off];
                            for pos_x in 0..BLOCK_DIM {
                                let x = coef_slot_x * BLOCK_DIM + pos_x;
                                if is_llf_row && x < cx {
                                    continue;
                                }
                                let pos_in_8x8 = pos_y * BLOCK_DIM + pos_x;
                                let q_int = row[pos_in_8x8];
                                if q_int != 0 {
                                    dq_row[x] = if strict_qm {
                                        super::quantize::adjust_quant_bias_lj(q_int, c)
                                            * (w_row[x] * scaled)
                                    } else {
                                        adjust_quant_bias(q_int, c) * w_row[x] * inv_qac_qm
                                    };
                                }
                            }
                        }
                    }
                }

                // Restore LLF from DC
                restore_llf_from_dc(
                    &mut dequant_scratch[c][..size],
                    &quant_dc[c],
                    &quant_dc[1], // Y channel DC for CfL
                    c,
                    params,
                    raw_strategy,
                    bx,
                    by,
                    cx,
                    cy,
                    block_width,
                    dc_grid,
                );
            }

            // Step 2: Restore CfL (AC positions only, not LLF)
            // The decoder applies: X[k] += x_factor * Y[k], B[k] += b_factor * Y[k]
            // split_at_mut to get disjoint &mut references, then pre-slice rows.
            {
                let (dq_x, rest) = dequant_scratch.split_at_mut(1);
                let (dq_y, dq_b) = rest.split_at_mut(1);
                for y in 0..block_height {
                    let x_start = if y < cy { cx } else { 0 };
                    let row_off = y * block_width;
                    let yr = &dq_y[0][row_off..row_off + block_width];
                    let xr = &mut dq_x[0][row_off..row_off + block_width];
                    let br = &mut dq_b[0][row_off..row_off + block_width];
                    for x in x_start..block_width {
                        if strict_qm {
                            // libjxl DequantLane: fused MulAdd.
                            xr[x] = x_factor.mul_add(yr[x], xr[x]);
                            br[x] = b_factor.mul_add(yr[x], br[x]);
                        } else {
                            xr[x] += x_factor * yr[x];
                            br[x] += b_factor * yr[x];
                        }
                    }
                }
            }

            // Step 3: Transpose coefficients if needed, then IDCT.
            // The encoder stores coefficients in post-swap layout (cx >= cy, stride = cx*8).
            //
            // Most IDCT functions expect the post-swap layout directly (matching the
            // forward DCT output). But idct_16x8 uses a gather/scatter implementation
            // that expects the natural pixel layout (16×8, stride 8), so DCT16X8 needs
            // a transpose from the post-swap 8×16 layout.
            //
            // idct_32x16 and idct_64x32 use explicit internal transposes and expect
            // the post-swap layout — no transpose needed for those.
            let needs_transpose = raw_strategy == RAW_STRATEGY_DCT16X8;
            for c in 0..3usize {
                let idct_input = if needs_transpose {
                    // Transpose from post-swap to natural layout using scratch
                    for y in 0..block_height {
                        let src_row =
                            &dequant_scratch[c][y * block_width..y * block_width + block_width];
                        for x in 0..block_width {
                            transpose_scratch[x * block_height + y] = src_row[x];
                        }
                    }
                    &transpose_scratch[..size]
                } else {
                    &dequant_scratch[c][..size]
                };
                idct_for_strategy(
                    raw_strategy,
                    idct_input,
                    &mut idct_scratch[..size],
                    strict_dct_order,
                );

                // Write pixels to output plane using physical coverage dimensions
                let pixel_x = bx * BLOCK_DIM;
                let pixel_y = (by - by_start) * BLOCK_DIM; // band-relative
                let pix_w = covered_x * BLOCK_DIM;
                let pix_h = covered_y * BLOCK_DIM;

                for py in 0..pix_h {
                    let out_start = (pixel_y + py) * padded_width + pixel_x;
                    let in_start = py * pix_w;
                    planes[c][out_start..out_start + pix_w]
                        .copy_from_slice(&idct_scratch[in_start..in_start + pix_w]);
                }
            }
        }
    }
}

/// Restore LLF coefficients from quantized DC values.
///
/// The decoder's `LowestFrequenciesFromDC` takes the DC grid values,
/// applies a small forward DCT, scales by resample factors, and writes
/// into the LLF positions of the coefficient block.
#[allow(clippy::too_many_arguments)]
pub(super) fn restore_llf_from_dc(
    coeffs: &mut [f32],
    quant_dc_ch: &[Vec<i32>],
    quant_dc_y: &[Vec<i32>], // Y channel DC for CfL on B channel
    channel: usize,
    params: &DistanceParams,
    raw_strategy: u8,
    bx: usize,
    by: usize,
    _cx: usize,
    _cy: usize,
    _block_width: usize,
    dc_grid: Option<&[Vec<f32>; 3]>,
) {
    let dc_cfl_factor: f32 = params.dc_cfl_factor(channel);
    // W44-AUDIT-8 Phase 5: symmetric inverse — see other reconstruct.rs sites.
    let dc_mul = (1u32 << params.extra_dc_precision) as f32;
    let inv_factor = params.inv_dc_quant[channel] * params.scale_dc * dc_mul;
    let xsize_blocks = quant_dc_ch[0].len();

    // Helper: dequantize a DC value with CfL correction. When `dc_grid`
    // is present (strict libjxl parity) it already holds post-CfL,
    // post-`AdaptiveDCSmoothing` values.
    let dequant_dc = |iy: usize, ix: usize| -> f32 {
        if let Some(g) = dc_grid {
            return g[channel][(by + iy) * xsize_blocks + bx + ix];
        }
        let stored = quant_dc_ch[by + iy][bx + ix] as f32;
        let y_stored = quant_dc_y[by + iy][bx + ix] as f32;
        (stored + y_stored * dc_cfl_factor) / inv_factor
    };

    // Collect DC values and dequantize them
    // DC was stored as: quant_dc[c][by+iy][bx+ix] = (dc * inv_factor - y_dc * dc_cfl_factor).round()
    // Dequant: dc_float = (quant_dc + y_dc * dc_cfl_factor) / inv_factor
    // But we need Y channel DC for CfL restoration on X and B.
    // Actually, the LLF restoration happens BEFORE CfL restore in the decoder.
    // The decoder dequantizes DC → LowestFrequenciesFromDC → DequantBlock → (CfL is implicit in the prediction).
    // Wait - let me re-read the decoder flow more carefully.
    //
    // Decoder flow for each block:
    // 1. Read DC values (already dequantized via DC prediction + inverse quant)
    // 2. LowestFrequenciesFromDC: fill LLF positions from DC grid
    // 3. DequantBlock: multiply each AC coefficient by weight / (qac * qm_mul)
    //    (for non-LLF positions)
    // 4. After dequant, CfL is applied: X += ytox * Y, B += ytob * Y
    //
    // The DC values stored in the bitstream are:
    //   dc_stored = round(dc_float * inv_factor - y_dc_stored * dc_cfl_factor)
    // Where y_dc_stored is the Y channel's stored DC.
    //
    // The decoder reconstructs: dc_float = (dc_stored + y_dc_stored * dc_cfl_factor) / inv_factor
    //
    // For Y channel (dc_cfl_factor=0): dc_float = dc_stored / inv_factor
    // For X channel (dc_cfl_factor=0): dc_float = dc_stored / inv_factor
    // For B channel (dc_cfl_factor=0.5): dc_float = (dc_stored + y_dc * 0.5) / inv_factor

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
            // Single-block: LLF is just DC at position [0]
            coeffs[0] = dequant_dc(0, 0);
        }

        RAW_STRATEGY_DCT16X8 => {
            // 2 DC values in column (by, by+1)
            let dc0 = dequant_dc(0, 0);
            let dc1 = dequant_dc(1, 0);

            // Inverse of dc_from_dct_16x8:
            // Forward: dc[0] = llf0*s0 + llf1*s1, dc[1] = llf0*s0 - llf1*s1
            // Inverse: llf0 = (dc0+dc1) / (2*s0), llf1 = (dc0-dc1) / (2*s1)
            // Note: 2-point Hadamard H*H = 2*I, so inverse = H/2
            let s0 = DCT_RESAMPLE_SCALE_16_TO_2[0];
            let s1 = DCT_RESAMPLE_SCALE_16_TO_2[1];
            coeffs[0] = (dc0 + dc1) / (2.0 * s0);
            coeffs[1] = (dc0 - dc1) / (2.0 * s1);
        }

        RAW_STRATEGY_DCT8X16 => {
            // 2 DC values in row (bx, bx+1)
            let dc0 = dequant_dc(0, 0);
            let dc1 = dequant_dc(0, 1);

            let s0 = DCT_RESAMPLE_SCALE_16_TO_2[0];
            let s1 = DCT_RESAMPLE_SCALE_16_TO_2[1];
            coeffs[0] = (dc0 + dc1) / (2.0 * s0);
            coeffs[1] = (dc0 - dc1) / (2.0 * s1);
        }

        RAW_STRATEGY_DCT16X16 => {
            // 2x2 DC values
            let mut dc_grid = [0.0f32; 4];
            for iy in 0..2 {
                for ix in 0..2 {
                    dc_grid[iy * 2 + ix] = dequant_dc(iy, ix);
                }
            }

            // Inverse of dc_from_dct_16x16:
            // dc_from_dct_16x16 extracts LLF positions, scales by SCALE_16_TO_2, then
            // applies 2x2 Hadamard (dct1d_2 on rows, transpose, dct1d_2 on rows).
            // Hadamard is self-inverse: H*H = 4*I for 2x2.
            // So: coeffs_llf = H(dc_grid) / (4 * scale)
            let h00 = dc_grid[0] + dc_grid[1] + dc_grid[2] + dc_grid[3];
            let h01 = dc_grid[0] + dc_grid[1] - dc_grid[2] - dc_grid[3];
            let h10 = dc_grid[0] - dc_grid[1] + dc_grid[2] - dc_grid[3];
            let h11 = dc_grid[0] - dc_grid[1] - dc_grid[2] + dc_grid[3];

            let s0 = DCT_RESAMPLE_SCALE_16_TO_2[0];
            let s1 = DCT_RESAMPLE_SCALE_16_TO_2[1];

            coeffs[0] = h00 / (4.0 * s0 * s0);
            coeffs[1] = h01 / (4.0 * s0 * s1);
            coeffs[16] = h10 / (4.0 * s1 * s0);
            coeffs[17] = h11 / (4.0 * s1 * s1);
        }

        RAW_STRATEGY_DCT32X32 => {
            // 4x4 DC values
            let mut dc_grid = [0.0f32; 16];
            for iy in 0..4 {
                for ix in 0..4 {
                    dc_grid[iy * 4 + ix] = dequant_dc(iy, ix);
                }
            }

            // dc_from_dct_32x32 applies:
            //   block[iy*4+ix] = coeffs[iy*32+ix] * SCALE_32_TO_4[iy] * SCALE_32_TO_4[ix] * 16.0
            //   then matched 4x4 IDCT (idct1d_4 on rows, transpose, idct1d_4 on rows)
            //
            // Inverse: forward 4x4 DCT of dc_grid, then divide by (SCALE * 16)

            let mut block = dc_grid;
            // Forward 4pt DCT on rows
            dct1d_4(&mut block[0..4]);
            dct1d_4(&mut block[4..8]);
            dct1d_4(&mut block[8..12]);
            dct1d_4(&mut block[12..16]);
            // Transpose 4x4
            let mut transposed = [0.0f32; 16];
            for iy in 0..4 {
                for ix in 0..4 {
                    transposed[ix * 4 + iy] = block[iy * 4 + ix];
                }
            }
            // Forward 4pt DCT on rows
            dct1d_4(&mut transposed[0..4]);
            dct1d_4(&mut transposed[4..8]);
            dct1d_4(&mut transposed[8..12]);
            dct1d_4(&mut transposed[12..16]);

            // Write to LLF positions
            for iy in 0..4 {
                for ix in 0..4 {
                    let scale = DCT_RESAMPLE_SCALE_32_TO_4[iy] * DCT_RESAMPLE_SCALE_32_TO_4[ix];
                    coeffs[iy * 32 + ix] = transposed[iy * 4 + ix] / (scale * 16.0);
                }
            }
        }

        RAW_STRATEGY_DCT32X16 => {
            // 4x2 DC values (4 rows, 2 cols) — physical block layout
            let mut dc_grid = [0.0f32; 8];
            for iy in 0..4 {
                for ix in 0..2 {
                    dc_grid[iy * 2 + ix] = dequant_dc(iy, ix);
                }
            }

            // Inverse of dc_from_dct_32x16:
            //   Extraction reads 2×4 LLF at coeffs[iy*32+ix] for iy 0..2, ix 0..4
            //   Scales: SCALE_16_TO_2[iy] * SCALE_32_TO_4[ix] * 4.0
            //   IDCT: 4pt rows → transpose 2×4→4×2 → 2pt rows → 4×2 spatial output
            //
            // Reconstruction: forward DCT (inverse of IDCT), write to same LLF positions.

            // Forward 2pt DCT on rows (4 rows of 2)
            let mut block = dc_grid;
            for iy in 0..4 {
                dct1d_2(&mut block[iy * 2..(iy + 1) * 2]);
            }
            // Transpose 4x2 -> 2x4
            let mut transposed = [0.0f32; 8];
            for iy in 0..4 {
                for ix in 0..2 {
                    transposed[ix * 4 + iy] = block[iy * 2 + ix];
                }
            }
            // Forward 4pt DCT on rows (2 rows of 4)
            dct1d_4(&mut transposed[0..4]);
            dct1d_4(&mut transposed[4..8]);

            // Write to 2×4 LLF positions (rows 0..2, cols 0..4, stride 32)
            // Forward DCT gain: dct1d_2(2) × dct1d_4(4) = 8 → divide by 8
            for iy in 0..2 {
                for ix in 0..4 {
                    let scale = DCT_RESAMPLE_SCALE_16_TO_2[iy] * DCT_RESAMPLE_SCALE_32_TO_4[ix];
                    coeffs[iy * 32 + ix] = transposed[iy * 4 + ix] / (scale * 8.0);
                }
            }
        }

        RAW_STRATEGY_DCT16X32 => {
            // 2x4 DC values (2 rows, 4 cols)
            let mut dc_grid = [0.0f32; 8];
            for iy in 0..2 {
                for ix in 0..4 {
                    dc_grid[iy * 4 + ix] = dequant_dc(iy, ix);
                }
            }

            // Inverse of dc_from_dct_16x32 (ROWS<COLS branch):
            //   Extraction reads 2×4 LLF at coeffs[iy*32+ix] for iy 0..2, ix 0..4
            //   Scales: SCALE_16_TO_2[iy] * SCALE_32_TO_4[ix] * 4.0 (IDCT gain 1/4)
            //   IDCT: 4pt rows → transpose 2×4→4×2 → 2pt rows → transpose 4×2→2×4 → 2×4 spatial output
            //
            // Reconstruction: forward DCT gain = dct1d_4(4) × dct1d_2(2) = 8 → divide by 8
            let mut block = dc_grid;
            // Forward 4pt DCT on rows (2 rows of 4)
            dct1d_4(&mut block[0..4]);
            dct1d_4(&mut block[4..8]);
            // Transpose 2x4 -> 4x2
            let mut transposed = [0.0f32; 8];
            for iy in 0..2 {
                for ix in 0..4 {
                    transposed[ix * 2 + iy] = block[iy * 4 + ix];
                }
            }
            // Forward 2pt DCT on rows (4 rows of 2)
            for iy in 0..4 {
                dct1d_2(&mut transposed[iy * 2..(iy + 1) * 2]);
            }
            // Transpose back 4x2 -> 2x4
            let mut result = [0.0f32; 8];
            for iy in 0..4 {
                for ix in 0..2 {
                    result[ix * 4 + iy] = transposed[iy * 2 + ix];
                }
            }

            // Write to LLF positions (stride 32)
            for iy in 0..2 {
                for ix in 0..4 {
                    let scale = DCT_RESAMPLE_SCALE_16_TO_2[iy] * DCT_RESAMPLE_SCALE_32_TO_4[ix];
                    coeffs[iy * 32 + ix] = result[iy * 4 + ix] / (scale * 8.0);
                }
            }
        }

        RAW_STRATEGY_DCT32X8 => {
            // 4x1 DC values (4 rows, 1 col) -> 1x4 LLF at coeffs[0..4]
            let mut block = [
                dequant_dc(0, 0),
                dequant_dc(1, 0),
                dequant_dc(2, 0),
                dequant_dc(3, 0),
            ];
            dct1d_4(&mut block);
            for ix in 0..4 {
                coeffs[ix] = block[ix] / (DCT_RESAMPLE_SCALE_32_TO_4[ix] * 4.0);
            }
        }

        RAW_STRATEGY_DCT8X32 => {
            // 1x4 DC values (1 row, 4 cols) -> 1x4 LLF at coeffs[0..4]
            let mut block = [
                dequant_dc(0, 0),
                dequant_dc(0, 1),
                dequant_dc(0, 2),
                dequant_dc(0, 3),
            ];
            dct1d_4(&mut block);
            for ix in 0..4 {
                coeffs[ix] = block[ix] / (DCT_RESAMPLE_SCALE_32_TO_4[ix] * 4.0);
            }
        }

        RAW_STRATEGY_DCT64X64 => {
            // 8x8 DC values
            let mut dc_grid = [0.0f32; 64];
            for iy in 0..8 {
                for ix in 0..8 {
                    dc_grid[iy * 8 + ix] = dequant_dc(iy, ix);
                }
            }

            // dc_from_dct_64x64:
            //   block[iy*8+ix] = coeffs[iy*64+ix] * SCALE_64_TO_8[iy] * SCALE_64_TO_8[ix]
            //   8x8 IDCT
            //
            // Inverse: 8x8 forward DCT then divide by scale
            let mut output = [0.0f32; 64];
            dct_8x8(&dc_grid, &mut output);

            for iy in 0..8 {
                for ix in 0..8 {
                    let scale = DCT_RESAMPLE_SCALE_64_TO_8[iy] * DCT_RESAMPLE_SCALE_64_TO_8[ix];
                    coeffs[iy * 64 + ix] = output[iy * 8 + ix] / scale;
                }
            }
        }

        RAW_STRATEGY_DCT64X32 => {
            // 8x4 DC values (8 rows, 4 cols) — physical block layout
            let mut dc_grid = [0.0f32; 32];
            for iy in 0..8 {
                for ix in 0..4 {
                    dc_grid[iy * 4 + ix] = dequant_dc(iy, ix);
                }
            }

            // Inverse of dc_from_dct_64x32:
            //   Extraction reads 4×8 LLF at coeffs[iy*64+ix] for iy 0..4, ix 0..8
            //   Scales: SCALE_32_TO_4[iy] * SCALE_64_TO_8[ix] * 4.0
            //   IDCT: 8pt rows → transpose 4×8→8×4 → 4pt rows → 8×4 spatial output
            //
            // Reconstruction: forward DCT, write to same LLF positions.

            let mut block = dc_grid;
            // Forward 4pt DCT on rows (8 rows of 4)
            for iy in 0..8 {
                dct1d_4(&mut block[iy * 4..(iy + 1) * 4]);
            }
            // Transpose 8x4 -> 4x8
            let mut transposed = [0.0f32; 32];
            for iy in 0..8 {
                for ix in 0..4 {
                    transposed[ix * 8 + iy] = block[iy * 4 + ix];
                }
            }
            // Forward 8pt DCT on rows (4 rows of 8), compensate dct1d_8 gain
            for iy in 0..4 {
                let s = iy * 8;
                dct1d_8(&mut transposed[s..s + 8]);
                for i in 0..8 {
                    transposed[s + i] *= 1.0 / 8.0;
                }
            }

            // Write to 4×8 LLF positions (rows 0..4, cols 0..8, stride 64)
            // Forward DCT gain: dct1d_4(4) × dct1d_8/8(1) = 4 → divide by 4
            for iy in 0..4 {
                for ix in 0..8 {
                    let scale = DCT_RESAMPLE_SCALE_32_TO_4[iy] * DCT_RESAMPLE_SCALE_64_TO_8[ix];
                    coeffs[iy * 64 + ix] = transposed[iy * 8 + ix] / (scale * 4.0);
                }
            }
        }

        RAW_STRATEGY_DCT32X64 => {
            // 4x8 DC values (4 rows, 8 cols)
            let mut dc_grid = [0.0f32; 32];
            for iy in 0..4 {
                for ix in 0..8 {
                    dc_grid[iy * 8 + ix] = dequant_dc(iy, ix);
                }
            }

            // dc_from_dct_32x64 (ROWS<COLS branch):
            //   block[iy*8+ix] = coeffs[iy*64+ix] * SCALE_32_TO_4[iy] * SCALE_64_TO_8[ix] * 4.0
            //   4x8 IDCT: idct on 8-element rows, transpose 4x8->8x4, idct on 4-element rows, transpose back

            let mut block = dc_grid;
            // Forward 8pt DCT on rows (4 rows of 8)
            for iy in 0..4 {
                let s = iy * 8;
                dct1d_8(&mut block[s..s + 8]);
                for i in 0..8 {
                    block[s + i] *= 1.0 / 8.0;
                }
            }
            // Transpose 4x8 -> 8x4
            let mut transposed = [0.0f32; 32];
            for iy in 0..4 {
                for ix in 0..8 {
                    transposed[ix * 4 + iy] = block[iy * 8 + ix];
                }
            }
            // Forward 4pt DCT on rows (8 rows of 4)
            for iy in 0..8 {
                dct1d_4(&mut transposed[iy * 4..(iy + 1) * 4]);
            }
            // Transpose back 8x4 -> 4x8
            let mut result = [0.0f32; 32];
            for iy in 0..8 {
                for ix in 0..4 {
                    result[ix * 8 + iy] = transposed[iy * 4 + ix];
                }
            }

            for iy in 0..4 {
                for ix in 0..8 {
                    let scale = DCT_RESAMPLE_SCALE_32_TO_4[iy] * DCT_RESAMPLE_SCALE_64_TO_8[ix];
                    coeffs[iy * 64 + ix] = result[iy * 8 + ix] / (scale * 4.0);
                }
            }
        }

        RAW_STRATEGY_DCT128X128 => {
            // 16x16 DC values -> 16x16 forward DCT -> divide by S128[iy]*S128[ix]
            let mut dc_grid = [0.0f32; 256];
            for iy in 0..16 {
                for ix in 0..16 {
                    dc_grid[iy * 16 + ix] = dequant_dc(iy, ix);
                }
            }
            let mut output = [0.0f32; 256];
            dct_16x16(&dc_grid, &mut output);
            for iy in 0..16 {
                for ix in 0..16 {
                    let scale = DCT_RESAMPLE_SCALE_128_TO_16[iy] * DCT_RESAMPLE_SCALE_128_TO_16[ix];
                    coeffs[iy * 128 + ix] = output[iy * 16 + ix] / scale;
                }
            }
        }

        RAW_STRATEGY_DCT128X64 => {
            // 16x8 DC values (16 rows, 8 cols) — physical block layout.
            // Exact inverse of dc_from_dct_128x64:
            //   16 rows of dct1d_8 (/8) -> transpose 16x8->8x16 -> 8 rows of dct1d_16 (/16)
            //   -> write to 8x16 LLF at coeffs[iy*128 + ix] / (S64[iy]*S128[ix]).
            let mut block = [0.0f32; 128];
            for iy in 0..16 {
                for ix in 0..8 {
                    block[iy * 8 + ix] = dequant_dc(iy, ix);
                }
            }
            for iy in 0..16 {
                let s = iy * 8;
                dct1d_8(&mut block[s..s + 8]);
                for i in 0..8 {
                    block[s + i] *= 1.0 / 8.0;
                }
            }
            let mut transposed = [0.0f32; 128];
            for iy in 0..16 {
                for ix in 0..8 {
                    transposed[ix * 16 + iy] = block[iy * 8 + ix];
                }
            }
            for iy in 0..8 {
                let s = iy * 16;
                dct1d_16(&mut transposed[s..s + 16]);
                for i in 0..16 {
                    transposed[s + i] *= 1.0 / 16.0;
                }
            }
            for iy in 0..8 {
                for ix in 0..16 {
                    let scale = DCT_RESAMPLE_SCALE_64_TO_8[iy] * DCT_RESAMPLE_SCALE_128_TO_16[ix];
                    coeffs[iy * 128 + ix] = transposed[iy * 16 + ix] / scale;
                }
            }
        }

        RAW_STRATEGY_DCT64X128 => {
            // 8x16 DC values (8 rows, 16 cols) — physical block layout.
            // Exact inverse of dc_from_dct_64x128:
            //   8 rows of dct1d_16 (/16) -> transpose 8x16->16x8 -> 16 rows of dct1d_8 (/8)
            //   -> transpose back 16x8->8x16 -> write to coeffs[iy*128 + ix] / (S64[iy]*S128[ix]).
            let mut block = [0.0f32; 128];
            for iy in 0..8 {
                for ix in 0..16 {
                    block[iy * 16 + ix] = dequant_dc(iy, ix);
                }
            }
            for iy in 0..8 {
                let s = iy * 16;
                dct1d_16(&mut block[s..s + 16]);
                for i in 0..16 {
                    block[s + i] *= 1.0 / 16.0;
                }
            }
            let mut transposed = [0.0f32; 128];
            for iy in 0..8 {
                for ix in 0..16 {
                    transposed[ix * 8 + iy] = block[iy * 16 + ix];
                }
            }
            for iy in 0..16 {
                let s = iy * 8;
                dct1d_8(&mut transposed[s..s + 8]);
                for i in 0..8 {
                    transposed[s + i] *= 1.0 / 8.0;
                }
            }
            let mut result = [0.0f32; 128];
            for iy in 0..16 {
                for ix in 0..8 {
                    result[ix * 16 + iy] = transposed[iy * 8 + ix];
                }
            }
            for iy in 0..8 {
                for ix in 0..16 {
                    let scale = DCT_RESAMPLE_SCALE_64_TO_8[iy] * DCT_RESAMPLE_SCALE_128_TO_16[ix];
                    coeffs[iy * 128 + ix] = result[iy * 16 + ix] / scale;
                }
            }
        }

        _ => {
            // Unknown strategy — shouldn't happen
        }
    }
}

/// Apply IDCT for a given strategy, producing pixel-domain output.
fn idct_for_strategy(raw_strategy: u8, coeffs: &[f32], output: &mut [f32], strict_dct_order: bool) {
    match raw_strategy {
        RAW_STRATEGY_DCT8 => {
            let mut input = [0.0f32; 64];
            input.copy_from_slice(&coeffs[..64]);
            let mut tmp = [0.0f32; 64];
            idct_8x8(&input, &mut tmp);
            output[..64].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT4X4 if strict_dct_order => {
            // libjxl ComputeScaledIDCT<4,4> pass order: transpose-in →
            // idct_4x4_full (DC combine undo + sub-block IDCTs) →
            // transpose-out.
            idct_4x4_full_lj(as_array_ref(coeffs, 0), as_array_mut(output, 0));
        }
        RAW_STRATEGY_DCT4X8 if strict_dct_order => {
            idct_4x8_full_lj(as_array_ref(coeffs, 0), as_array_mut(output, 0));
        }
        RAW_STRATEGY_DCT8X4 if strict_dct_order => {
            idct_8x4_full_lj(as_array_ref(coeffs, 0), as_array_mut(output, 0));
        }
        RAW_STRATEGY_DCT4X4 => {
            // Inverse of dct_4x4_full: undo DC combining, de-interleave, apply idct_4x4
            let mut input = [0.0f32; 64];
            input.copy_from_slice(&coeffs[..64]);

            // Undo 2x2 DC combining (inverse of 2x2 Hadamard * 0.25)
            let dc00 = input[0];
            let dc01 = input[1];
            let dc10 = input[8];
            let dc11 = input[9];
            input[0] = dc00 + dc01 + dc10 + dc11;
            input[1] = dc00 + dc01 - dc10 - dc11;
            input[8] = dc00 - dc01 + dc10 - dc11;
            input[9] = dc00 - dc01 - dc10 + dc11;

            // All 64 positions written: 4 sub-blocks × 4×4 = 64 pixels
            for y in 0..2 {
                for x in 0..2 {
                    // De-interleave sub-block coefficients
                    let mut sub = [0.0f32; 16];
                    for iy in 0..4 {
                        for ix in 0..4 {
                            sub[iy * 4 + ix] = input[(y + iy * 2) * 8 + x + ix * 2];
                        }
                    }
                    // Apply base 4x4 IDCT
                    let mut pixels = [0.0f32; 16];
                    idct_4x4(&sub, &mut pixels);
                    // Place into output
                    for iy in 0..4 {
                        for ix in 0..4 {
                            output[(y * 4 + iy) * 8 + (x * 4 + ix)] = pixels[iy * 4 + ix];
                        }
                    }
                }
            }
        }
        RAW_STRATEGY_DCT4X8 => {
            // Inverse of dct_4x8_full: undo DC combining, de-interleave, apply idct_4x8
            let mut input = [0.0f32; 64];
            input.copy_from_slice(&coeffs[..64]);

            // Undo 2-point DC combining (inverse of Hadamard * 0.5)
            let dc0 = input[0];
            let dc1 = input[8];
            input[0] = dc0 + dc1;
            input[8] = dc0 - dc1;

            // All 64 positions written: 2 sub-blocks × 4×8 = 64 pixels
            for y in 0..2 {
                // De-interleave sub-block coefficients
                let mut sub = [0.0f32; 32];
                for iy in 0..4 {
                    for ix in 0..8 {
                        sub[iy * 8 + ix] = input[(y + iy * 2) * 8 + ix];
                    }
                }
                // Apply base 4x8 IDCT
                let mut pixels = [0.0f32; 32];
                idct_4x8(&sub, &mut pixels);
                // Place into output (4 rows, 8 cols)
                for iy in 0..4 {
                    for ix in 0..8 {
                        output[(y * 4 + iy) * 8 + ix] = pixels[iy * 8 + ix];
                    }
                }
            }
        }
        RAW_STRATEGY_DCT8X4 => {
            // Inverse of dct_8x4_full: undo DC combining, de-interleave, apply idct_8x4
            let mut input = [0.0f32; 64];
            input.copy_from_slice(&coeffs[..64]);

            // Undo 2-point DC combining (inverse of Hadamard * 0.5)
            let dc0 = input[0];
            let dc1 = input[8];
            input[0] = dc0 + dc1;
            input[8] = dc0 - dc1;

            // All 64 positions written: 2 sub-blocks × 8×4 = 64 pixels
            for x in 0..2 {
                // De-interleave sub-block coefficients
                let mut sub = [0.0f32; 32];
                for iy in 0..4 {
                    for ix in 0..8 {
                        sub[iy * 8 + ix] = input[(x + iy * 2) * 8 + ix];
                    }
                }
                // Apply base 8x4 IDCT
                let mut pixels = [0.0f32; 32];
                idct_8x4(&sub, &mut pixels);
                // Place into output (8 rows, 4 cols)
                for iy in 0..8 {
                    for ix in 0..4 {
                        output[iy * 8 + (x * 4 + ix)] = pixels[iy * 4 + ix];
                    }
                }
            }
        }
        RAW_STRATEGY_AFV0 | RAW_STRATEGY_AFV1 | RAW_STRATEGY_AFV2 | RAW_STRATEGY_AFV3 => {
            let afv_kind = (raw_strategy - RAW_STRATEGY_AFV0) as usize;
            let mut input = [0.0f32; 64];
            input.copy_from_slice(&coeffs[..64]);
            let mut tmp = [0.0f32; 64];
            super::afv::inverse_afv_transform(&input, afv_kind, &mut tmp);
            output[..64].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT16X8 => {
            let mut input = [0.0f32; 128];
            input.copy_from_slice(&coeffs[..128]);
            let mut tmp = [0.0f32; 128];
            idct_16x8(&input, &mut tmp);
            output[..128].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT8X16 => {
            let mut input = [0.0f32; 128];
            input.copy_from_slice(&coeffs[..128]);
            let mut tmp = [0.0f32; 128];
            idct_8x16(&input, &mut tmp);
            output[..128].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT16X16 => {
            let mut input = [0.0f32; 256];
            input.copy_from_slice(&coeffs[..256]);
            let mut tmp = [0.0f32; 256];
            if strict_dct_order {
                idct_16x16_lj(&input, &mut tmp);
            } else {
                idct_16x16(&input, &mut tmp);
            }
            output[..256].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT32X32 => {
            let mut input = [0.0f32; 1024];
            input.copy_from_slice(&coeffs[..1024]);
            let mut tmp = [0.0f32; 1024];
            if strict_dct_order {
                idct_32x32_lj(&input, &mut tmp);
            } else {
                idct_32x32(&input, &mut tmp);
            }
            output[..1024].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT32X16 => {
            let mut input = [0.0f32; 512];
            input.copy_from_slice(&coeffs[..512]);
            let mut tmp = [0.0f32; 512];
            if strict_dct_order {
                idct_32x16_lj(&input, &mut tmp);
            } else {
                idct_32x16(&input, &mut tmp);
            }
            output[..512].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT16X32 => {
            let mut input = [0.0f32; 512];
            input.copy_from_slice(&coeffs[..512]);
            let mut tmp = [0.0f32; 512];
            if strict_dct_order {
                idct_16x32_lj(&input, &mut tmp);
            } else {
                idct_16x32(&input, &mut tmp);
            }
            output[..512].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT32X8 => {
            let mut input = [0.0f32; 256];
            input.copy_from_slice(&coeffs[..256]);
            let mut tmp = [0.0f32; 256];
            if strict_dct_order {
                idct_32x8_lj(&input, &mut tmp);
            } else {
                idct_32x8(&input, &mut tmp);
            }
            output[..256].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT8X32 => {
            let mut input = [0.0f32; 256];
            input.copy_from_slice(&coeffs[..256]);
            let mut tmp = [0.0f32; 256];
            if strict_dct_order {
                idct_8x32_lj(&input, &mut tmp);
            } else {
                idct_8x32(&input, &mut tmp);
            }
            output[..256].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT64X64 => {
            // DCT64 uses stack arrays via the output parameter
            if strict_dct_order {
                idct_64x64_lj(&coeffs[..4096], &mut output[..4096]);
            } else {
                idct_64x64(&coeffs[..4096], &mut output[..4096]);
            }
        }
        RAW_STRATEGY_DCT64X32 => {
            if strict_dct_order {
                idct_64x32_lj(&coeffs[..2048], &mut output[..2048]);
            } else {
                idct_64x32(&coeffs[..2048], &mut output[..2048]);
            }
        }
        RAW_STRATEGY_DCT32X64 => {
            if strict_dct_order {
                idct_32x64_lj(&coeffs[..2048], &mut output[..2048]);
            } else {
                idct_32x64(&coeffs[..2048], &mut output[..2048]);
            }
        }
        RAW_STRATEGY_DCT128X128 => {
            if strict_dct_order {
                idct_128x128_lj(&coeffs[..16384], &mut output[..16384]);
            } else {
                idct_128x128(&coeffs[..16384], &mut output[..16384]);
            }
        }
        RAW_STRATEGY_DCT128X64 => {
            if strict_dct_order {
                idct_128x64_lj(&coeffs[..8192], &mut output[..8192]);
            } else {
                idct_128x64(&coeffs[..8192], &mut output[..8192]);
            }
        }
        RAW_STRATEGY_DCT64X128 => {
            if strict_dct_order {
                idct_64x128_lj(&coeffs[..8192], &mut output[..8192]);
            } else {
                idct_64x128(&coeffs[..8192], &mut output[..8192]);
            }
        }
        RAW_STRATEGY_IDENTITY => {
            let mut tmp = [0.0f32; 64];
            inverse_identity_transform(as_array_ref(coeffs, 0), &mut tmp);
            output[..64].copy_from_slice(&tmp);
        }
        RAW_STRATEGY_DCT2X2 => {
            let mut tmp = [0.0f32; 64];
            inverse_dct2x2_transform(as_array_ref(coeffs, 0), &mut tmp);
            output[..64].copy_from_slice(&tmp);
        }
        _ => {
            // Unknown strategy: output zeros
            output[..64].fill(0.0);
        }
    }
}

/// Apply decoder-side gaborish smooth (3x3 weighted blur).
///
/// This is the decoder's 3x3 convolution that compensates for the encoder's
/// 5x5 sharpening pre-filter. Applied per-channel independently.
///
/// Default gab weights (all channels same):
/// ```text
///   w2  w1  w2
///   w1  c   w1
///   w2  w1  w2
/// ```
/// where w1 = 0.115170, w2 = 0.061249, c = 1.0, normalized by 1/(1 + 4*(w1+w2)).
pub(crate) fn gab_smooth(planes: &mut [Vec<f32>; 3], width: usize, height: usize) {
    // Gab weights from libjxl epf.cc / loop_filter.h
    let w1_base = 0.104_699_57_f32 * 1.1;
    let w2_base = 0.055_680_54_f32 * 1.1;
    let div = 1.0 + 4.0 * (w1_base + w2_base);
    let w_center = 1.0 / div;
    let w1 = w1_base / div;
    let w2 = w2_base / div;

    // Reuse a single scratch buffer across all 3 channels to avoid 3x cloning
    let num_pixels = width * height;
    let mut scratch = vec![0.0f32; num_pixels];

    for plane in planes.iter_mut() {
        jxl_simd::gab_smooth_channel(plane, &mut scratch, width, height, w_center, w1, w2);
    }
}

/// Apply gaborish at the visible image boundary in block-padded planes.
/// The one-pixel filter halo repeats the final visible row/column. Transform
/// padding contains reconstructed coefficients and is not a decoder neighbor.
pub(crate) fn gab_smooth_visible(
    planes: &mut [Vec<f32>; 3],
    stride: usize,
    padded_height: usize,
    width: usize,
    height: usize,
) {
    if width < stride || height < padded_height {
        for plane in planes.iter_mut() {
            if width < stride {
                for row in plane[..height * stride].chunks_exact_mut(stride) {
                    row[width] = row[width - 1];
                }
            }
            if height < padded_height {
                plane.copy_within((height - 1) * stride..height * stride, height * stride);
            }
        }
    }
    gab_smooth(planes, stride, padded_height);
}

/// Convert XYB pixel planes to interleaved linear RGB.
///
/// Implements the inverse of the XYB color transform:
/// 1. Unmix: L = Y + X, M = Y - X, S = B
/// 2. Undo gamma: add cbrt(bias), then cube, then subtract bias
/// 3. Apply inverse opsin matrix to get linear RGB
///
/// Output: interleaved [R, G, B, R, G, B, ...] in linear light (0.0-1.0 range).
/// Values are NOT clamped — caller should clamp if needed.
#[cfg(any(test, feature = "butteraugli-loop"))]
#[allow(dead_code)] // Used by `test_xyb_to_linear_rgb_roundtrip` in this module.
pub(crate) fn xyb_to_linear_rgb(
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    width: usize,
    height: usize,
) -> Vec<f32> {
    let num_pixels = width * height;
    let mut linear_rgb = vec![0.0f32; num_pixels * 3];
    jxl_simd::xyb_to_linear_rgb_batch(xyb_x, xyb_y, xyb_b, &mut linear_rgb, num_pixels);
    linear_rgb
}

/// Converts XYB planes to planar linear RGB (3 separate channel buffers).
///
/// Avoids the interleave step when the consumer needs planar data (e.g., butteraugli).
/// Only consumers under `butteraugli-loop` / `ssim2-loop` / `zensim-loop` use
/// this; gated on the same set so non-loop builds don't trip dead-code warnings.
pub(crate) fn xyb_to_linear_rgb_planar(
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    out_r: &mut [f32],
    out_g: &mut [f32],
    out_b: &mut [f32],
    num_pixels: usize,
) {
    jxl_simd::xyb_to_linear_rgb_planar(xyb_x, xyb_y, xyb_b, out_r, out_g, out_b, num_pixels);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaborish_visible_pixels_ignore_transform_padding() {
        for (width, height) in [(1usize, 1usize), (9, 11), (17, 13), (259, 133)] {
            let stride = width.div_ceil(8) * 8;
            let padded_height = height.div_ceil(8) * 8;
            let mut tight: [Vec<f32>; 3] = core::array::from_fn(|c| {
                (0..width * height)
                    .map(|i| ((i * 17 + c * 29) % 101) as f32 * 0.001)
                    .collect()
            });
            let mut strided = core::array::from_fn(|_| vec![f32::NAN; stride * padded_height]);
            for c in 0..3 {
                for y in 0..height {
                    strided[c][y * stride..y * stride + width]
                        .copy_from_slice(&tight[c][y * width..(y + 1) * width]);
                }
            }
            gab_smooth(&mut tight, width, height);
            gab_smooth_visible(&mut strided, stride, padded_height, width, height);
            for c in 0..3 {
                for y in 0..height {
                    for x in 0..width {
                        assert_eq!(
                            strided[c][y * stride + x].to_bits(),
                            tight[c][y * width + x].to_bits(),
                            "{width}x{height} channel {c}, ({x},{y})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dct4x4_reconstruction_dc_basis_matches_libjxl() {
        // libjxl v0.12 dec_transforms-inl.h, Type::DCT4X4: the four
        // low-frequency coefficients form a 2x2 Hadamard over quadrant DCs.
        for (slot, quadrants) in [
            (0, [1.0_f32, 1.0, 1.0, 1.0]),
            (1, [1.0, 1.0, -1.0, -1.0]),
            (8, [1.0, -1.0, 1.0, -1.0]),
            (9, [1.0, -1.0, -1.0, 1.0]),
        ] {
            let mut coefficients = [0.0; 64];
            coefficients[slot] = 1.0;
            let mut pixels = [0.0; 64];
            idct_for_strategy(RAW_STRATEGY_DCT4X4, &coefficients, &mut pixels, false);
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!(
                        pixels[y * 8 + x],
                        quadrants[(y / 4) * 2 + x / 4],
                        "coefficient {slot}, pixel ({x}, {y})"
                    );
                }
            }
        }
    }

    /// Test that LLF restoration is the inverse of DC extraction for DCT16x16.
    #[test]
    fn test_llf_roundtrip_16x16() {
        // Create a test 16x16 block with known DCT coefficients
        let input: [f32; 256] = core::array::from_fn(|i| ((i as f32 * 0.7).sin()) * 50.0);
        let mut coeffs = [0.0f32; 256];
        dct_16x16(&input, &mut coeffs);

        // Extract DC values using the forward path
        let dcs = dc_from_dct_16x16(&coeffs);

        // Verify the Hadamard inverse recovers the original LLF coefficients
        let s0 = DCT_RESAMPLE_SCALE_16_TO_2[0];
        let s1 = DCT_RESAMPLE_SCALE_16_TO_2[1];

        // Original LLF
        let orig_llf = [coeffs[0], coeffs[1], coeffs[16], coeffs[17]];

        // DC values from extraction
        let dc_grid = dcs;

        // Hadamard of dc_grid
        let h00 = dc_grid[0] + dc_grid[1] + dc_grid[2] + dc_grid[3];
        let h01 = dc_grid[0] + dc_grid[1] - dc_grid[2] - dc_grid[3];
        let h10 = dc_grid[0] - dc_grid[1] + dc_grid[2] - dc_grid[3];
        let h11 = dc_grid[0] - dc_grid[1] - dc_grid[2] + dc_grid[3];

        let restored_llf = [
            h00 / (4.0 * s0 * s0),
            h01 / (4.0 * s0 * s1),
            h10 / (4.0 * s1 * s0),
            h11 / (4.0 * s1 * s1),
        ];

        for i in 0..4 {
            let err = (orig_llf[i] - restored_llf[i]).abs();
            assert!(
                err < 1e-3,
                "LLF16x16[{}]: orig={}, restored={}, err={}",
                i,
                orig_llf[i],
                restored_llf[i],
                err
            );
        }
    }

    /// Test that LLF restoration is the inverse of DC extraction for DCT32x32.
    #[test]
    fn test_llf_roundtrip_32x32() {
        let input: [f32; 1024] = core::array::from_fn(|i| ((i as f32 * 0.3).sin()) * 30.0);
        let mut coeffs = [0.0f32; 1024];
        dct_32x32(&input, &mut coeffs);

        let dcs = dc_from_dct_32x32(&coeffs);

        // Original LLF
        let mut orig_llf = [0.0f32; 16];
        for iy in 0..4 {
            for ix in 0..4 {
                orig_llf[iy * 4 + ix] = coeffs[iy * 32 + ix];
            }
        }

        // Restore: forward 4x4 DCT of dc_grid, divide by (scale * 16)
        let mut dc_grid = dcs;
        dct1d_4(&mut dc_grid[0..4]);
        dct1d_4(&mut dc_grid[4..8]);
        dct1d_4(&mut dc_grid[8..12]);
        dct1d_4(&mut dc_grid[12..16]);
        let mut transposed = [0.0f32; 16];
        for iy in 0..4 {
            for ix in 0..4 {
                transposed[ix * 4 + iy] = dc_grid[iy * 4 + ix];
            }
        }
        dct1d_4(&mut transposed[0..4]);
        dct1d_4(&mut transposed[4..8]);
        dct1d_4(&mut transposed[8..12]);
        dct1d_4(&mut transposed[12..16]);

        let mut restored_llf = [0.0f32; 16];
        for iy in 0..4 {
            for ix in 0..4 {
                let scale = DCT_RESAMPLE_SCALE_32_TO_4[iy] * DCT_RESAMPLE_SCALE_32_TO_4[ix];
                restored_llf[iy * 4 + ix] = transposed[iy * 4 + ix] / (scale * 16.0);
            }
        }

        for i in 0..16 {
            let err = (orig_llf[i] - restored_llf[i]).abs();
            assert!(
                err < 1e-2,
                "LLF32x32[{}]: orig={}, restored={}, err={}",
                i,
                orig_llf[i],
                restored_llf[i],
                err
            );
        }
    }

    /// Test gab_smooth produces reasonable output (no NaN, preserves constant).
    #[test]
    fn test_gab_smooth_constant() {
        let w = 16;
        let h = 16;
        let val = 42.0f32;
        let mut planes = [vec![val; w * h], vec![val; w * h], vec![val; w * h]];
        gab_smooth(&mut planes, w, h);

        // Constant input should produce constant output
        for (c, plane) in planes.iter().enumerate() {
            for (i, &v) in plane.iter().enumerate() {
                let err = (v - val).abs();
                assert!(
                    err < 1e-5,
                    "gab_smooth constant: c={} i={} got {} expected {}",
                    c,
                    i,
                    v,
                    val
                );
            }
        }
    }

    /// Test that XYB → linear RGB inverse is the inverse of linear RGB → XYB forward.
    #[cfg(feature = "butteraugli-loop")]
    #[test]
    fn test_xyb_to_linear_rgb_roundtrip() {
        use crate::color::xyb::linear_rgb_to_xyb;

        // Test several colors
        let test_colors: &[(f32, f32, f32)] = &[
            (1.0, 0.0, 0.0),    // red
            (0.0, 1.0, 0.0),    // green
            (0.0, 0.0, 1.0),    // blue
            (1.0, 1.0, 1.0),    // white
            (0.0, 0.0, 0.0),    // black
            (0.5, 0.3, 0.7),    // arbitrary
            (0.18, 0.18, 0.18), // mid-gray
        ];

        for &(r, g, b) in test_colors {
            let (x, y, b_xyb) = linear_rgb_to_xyb(r, g, b);

            // Inverse via xyb_to_linear_rgb
            let xyb_x = [x];
            let xyb_y = [y];
            let xyb_b = [b_xyb];
            let linear = xyb_to_linear_rgb(&xyb_x, &xyb_y, &xyb_b, 1, 1);

            let r2 = linear[0];
            let g2 = linear[1];
            let b2 = linear[2];

            let err_r = (r - r2).abs();
            let err_g = (g - g2).abs();
            let err_b = (b - b2).abs();

            assert!(
                err_r < 1e-5 && err_g < 1e-5 && err_b < 1e-5,
                "XYB roundtrip failed for ({}, {}, {}): got ({}, {}, {}), err=({}, {}, {})",
                r,
                g,
                b,
                r2,
                g2,
                b2,
                err_r,
                err_g,
                err_b
            );
        }
    }

    /// Test that full quantize→dequant→IDCT roundtrip works for DCT16x16.
    /// This isolates whether the reconstruction formula matches the encoder formula.
    #[test]
    fn test_full_roundtrip_dct16x16() {
        use super::super::dct::{dc_from_dct_16x16, dct_16x16};
        use super::super::frame::DistanceParams;
        use super::super::quant::quant_weights;

        // Create a 16x16 pixel block with varied content
        let pixels: [f32; 256] = core::array::from_fn(|i| {
            let x = (i % 16) as f32;
            let y = (i / 16) as f32;
            // A mix of low and high frequency content
            0.5 + 0.2 * (x * 0.5).sin() + 0.1 * (y * 0.3).cos() + 0.05 * ((x + y) * 0.7).sin()
        });

        // Forward DCT
        let mut coeffs = [0.0f32; 256];
        dct_16x16(&pixels, &mut coeffs);

        // Quantize: val = coeff * inv_w * qac * qm_mul, quantized = round(val)
        let strategy = 3; // DCT16x16
        let channel = 1; // Y channel (qm_mul = 1.0)
        let qf = 6u8;
        let params = DistanceParams::compute(1.0);
        let qac = params.scale * qf as f32;
        let weights = quant_weights(strategy, channel);
        let qm_mul = 1.0f32; // Y channel

        let mut quantized = [0i32; 256];
        // Skip LLF positions
        let cx = 2usize;
        let cy = 2usize;
        for idx in 0..256 {
            let y = idx / 16;
            let x = idx % 16;
            let slot_y = y / 8;
            let slot_x = x / 8;
            let is_llf = slot_y < cy && slot_x < cx && (y % 8) == 0 && (x % 8) == 0;
            if is_llf {
                continue;
            }
            let inv_w = 1.0 / weights[idx];
            let val = coeffs[idx] * inv_w * qac * qm_mul;
            quantized[idx] = val.round() as i32;
        }

        // Extract DC values (forward path)
        let dcs = dc_from_dct_16x16(&coeffs);
        let inv_factor = params.inv_dc_quant[channel] * params.scale_dc;
        let quant_dc: Vec<i32> = dcs
            .iter()
            .map(|&dc| (dc * inv_factor).round() as i32)
            .collect();

        // Now reconstruct: dequant AC + restore LLF from DC + IDCT
        let mut dequant = [0.0f32; 256];

        // Dequant AC
        for idx in 0..256 {
            let y = idx / 16;
            let x = idx % 16;
            let slot_y = y / 8;
            let slot_x = x / 8;
            let is_llf = slot_y < cy && slot_x < cx && (y % 8) == 0 && (x % 8) == 0;
            if is_llf {
                continue;
            }
            if quantized[idx] != 0 {
                let biased = adjust_quant_bias(quantized[idx], channel);
                let weight = weights[idx];
                dequant[idx] = biased * weight / (qac * qm_mul);
            }
        }

        // Restore LLF from DC (same as in restore_llf_from_dc for DCT16x16)
        let dc_grid: Vec<f32> = quant_dc.iter().map(|&v| v as f32 / inv_factor).collect();

        let s0 = super::super::dct::DCT_RESAMPLE_SCALE_16_TO_2[0];
        let s1 = super::super::dct::DCT_RESAMPLE_SCALE_16_TO_2[1];

        let h00 = dc_grid[0] + dc_grid[1] + dc_grid[2] + dc_grid[3];
        let h01 = dc_grid[0] + dc_grid[1] - dc_grid[2] - dc_grid[3];
        let h10 = dc_grid[0] - dc_grid[1] + dc_grid[2] - dc_grid[3];
        let h11 = dc_grid[0] - dc_grid[1] - dc_grid[2] + dc_grid[3];

        dequant[0] = h00 / (4.0 * s0 * s0);
        dequant[1] = h01 / (4.0 * s0 * s1);
        dequant[16] = h10 / (4.0 * s1 * s0);
        dequant[17] = h11 / (4.0 * s1 * s1);

        // IDCT
        let mut recon_pixels = [0.0f32; 256];
        super::super::dct::idct_16x16(&dequant, &mut recon_pixels);

        // Compare
        let mut max_err = 0.0f32;
        let mut sum_err = 0.0f32;
        for i in 0..256 {
            let err = (pixels[i] - recon_pixels[i]).abs();
            if err > max_err {
                max_err = err;
            }
            sum_err += err;
        }
        let mean_err = sum_err / 256.0;

        println!(
            "DCT16x16 roundtrip: mean_err={:.6}, max_err={:.6}, pixel range=[{:.3}, {:.3}]",
            mean_err,
            max_err,
            pixels.iter().cloned().fold(f32::INFINITY, f32::min),
            pixels.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        );

        // For lossy quantization at d=1.0, expect reasonable error
        assert!(
            max_err < 0.5,
            "DCT16x16 roundtrip max error too large: {} (mean: {})",
            max_err,
            mean_err
        );
    }
}
