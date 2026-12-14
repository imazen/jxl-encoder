// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Edge-Preserving Filter (EPF) for decoder-side reconstruction.
//!
//! The EPF is a bilateral filter that smooths flat regions while preserving edges.
//! It operates on XYB pixel data after IDCT and gaborish smooth.
//!
//! Three filter steps, controlled by `epf_iters`:
//! - epf_iters=1: Step 2 only (lightest)
//! - epf_iters=2: Step 1 + Step 2
//! - epf_iters=3: Step 0 + Step 1 + Step 2 (heaviest)

#![allow(clippy::needless_range_loop)]
use super::ac_strategy::AcStrategyMap;
use super::chroma_from_luma::CflMap;
use super::common::BLOCK_DIM;
use super::frame::DistanceParams;
use super::reconstruct::{gab_smooth, reconstruct_xyb};
use crate::budget::MemoryBudget;
use crate::error::Result;
use alloc::sync::Arc;
#[cfg(target_arch = "x86_64")]
use archmage::SimdToken;

/// Constants from libjxl epf.h
pub(crate) const K_INV_SIGMA_NUM: f32 = -1.171_572_9;

/// Default EPF parameters from libjxl loop_filter.cc
pub(crate) const EPF_QUANT_MUL: f32 = 0.46;
pub(crate) const EPF_PASS0_SIGMA_SCALE: f32 = 0.9;
pub(crate) const EPF_PASS2_SIGMA_SCALE: f32 = 6.5;
pub(crate) const EPF_BORDER_SAD_MUL: f32 = 2.0 / 3.0;

/// Channel importance weights for SAD computation
pub(crate) const EPF_CHANNEL_SCALE: [f32; 3] = [40.0, 5.0, 3.5];

/// Default per-block sharpness emitted by [`uniform_default_sharpness_map`]
/// and the [`crate::api::EpfDispatch::AlwaysDefault`] /
/// [`crate::api::EpfDispatch::Auto`] (smooth-region) paths. Matches the
/// initial value libjxl writes when `--epf -1` (auto) selects EPF iters
/// but the per-block search is skipped.
pub(crate) const EPF_DEFAULT_SHARPNESS: u8 = 4;

/// Per-region `mask1x1` smoothness threshold used by
/// [`crate::api::EpfDispatch::Auto`] to decide whether to skip the
/// per-block sharpness search. Higher `mask1x1` values mean smoother
/// content (mask is `1 / (log1p(neighbor_diff) + 0.01)` — saturated
/// at ~100 on flat input, drops to single digits on textured input).
///
/// A region whose mean post-blur `mask1x1` exceeds this value is
/// considered smooth enough that the per-block sharpness search
/// almost always picks the default — emit the uniform default map
/// and skip the search.
///
/// Threshold rationale: derived from the W36-1 phase profile +
/// W36-2 A/B sweep. Photos with strong texture sit at mean(mask) in
/// the 5-15 range; flat / smooth content (gradients, UI background,
/// blue sky) sits above 50; screenshot-class flat fills are >90.
/// A threshold of 60 keeps the per-block search active on every
/// textured photo region we measured while skipping it on smooth
/// regions that already converge to default sharpness.
pub(crate) const EPF_AUTO_SMOOTH_MASK_THRESHOLD: f32 = 60.0;

/// Build a uniform sharpness map (all entries =
/// [`EPF_DEFAULT_SHARPNESS`]) sized for the given block dimensions.
/// Used by the [`crate::api::EpfDispatch::AlwaysDefault`] and
/// [`crate::api::EpfDispatch::Auto`] (smooth-region) dispatch paths
/// when the per-block search is skipped.
/// Custom ISO/IEC 18181-1 `RestorationFilter` EPF sigma parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EpfSigmaParams {
    pub(crate) quant_mul: f32,
    pub(crate) pass0_sigma_scale: f32,
    pub(crate) pass2_sigma_scale: f32,
    pub(crate) border_sad_mul: f32,
}

impl Default for EpfSigmaParams {
    #[inline]
    fn default() -> Self {
        Self {
            quant_mul: EPF_QUANT_MUL,
            pass0_sigma_scale: EPF_PASS0_SIGMA_SCALE,
            pass2_sigma_scale: EPF_PASS2_SIGMA_SCALE,
            border_sad_mul: EPF_BORDER_SAD_MUL,
        }
    }
}

impl EpfSigmaParams {
    /// Atomically roundtrip all 4 fields through IEEE-754 binary16 so encoder
    /// reconstruction and decoder header parsing observe identical values.
    pub(crate) fn f16_roundtripped(self) -> Result<Self> {
        let rt = |v: f32, name: &str| -> Result<f32> {
            if !v.is_finite() || !(1e-3..=65000.0).contains(&v) {
                return Err(crate::error::Error::InvalidInput(alloc::format!(
                    "epf_sigma {name}={v} outside safe normal F16 range"
                )));
            }
            let out = crate::f16::f16_roundtrip(v)?;
            if !out.is_finite() || out <= 0.0 {
                return Err(crate::error::Error::InvalidInput(alloc::format!(
                    "epf_sigma f16 roundtrip non-positive {name}={out}"
                )));
            }
            Ok(out)
        };
        Ok(Self {
            quant_mul: rt(self.quant_mul, "quant_mul")?,
            pass0_sigma_scale: rt(self.pass0_sigma_scale, "pass0_sigma_scale")?,
            pass2_sigma_scale: rt(self.pass2_sigma_scale, "pass2_sigma_scale")?,
            border_sad_mul: rt(self.border_sad_mul, "border_sad_mul")?,
        })
    }

    #[inline]
    pub(crate) fn to_array(self) -> [f32; 4] {
        [
            self.quant_mul,
            self.pass0_sigma_scale,
            self.pass2_sigma_scale,
            self.border_sad_mul,
        ]
    }
}

pub(crate) fn uniform_default_sharpness_map(xsize_blocks: usize, ysize_blocks: usize) -> Vec<u8> {
    vec![EPF_DEFAULT_SHARPNESS; xsize_blocks * ysize_blocks]
}

/// Build a uniform sharpness map filled with explicit value `sharpness` (clamped to `0..=7`).
pub(crate) fn uniform_sharpness_map(
    xsize_blocks: usize,
    ysize_blocks: usize,
    sharpness: u8,
) -> Vec<u8> {
    vec![sharpness.min(7); xsize_blocks * ysize_blocks]
}

/// Compute the mean of `mask1x1` across the whole image. Cheap O(N)
/// scan; the encoder already pays the mask compute itself, this
/// helper is only the average.
pub(crate) fn mask1x1_mean(mask1x1: &[f32]) -> f32 {
    if mask1x1.is_empty() {
        return 0.0;
    }
    let sum: f64 = mask1x1.iter().map(|&v| v as f64).sum();
    (sum / mask1x1.len() as f64) as f32
}

/// `true` when the input `mask1x1` is smooth enough that the
/// per-block EPF sharpness search would converge on the default
/// sharpness value almost everywhere. Predicate for
/// [`crate::api::EpfDispatch::Auto`].
pub(crate) fn mask1x1_is_smooth_enough_to_skip_sharpness(mask1x1: &[f32]) -> bool {
    mask1x1_mean(mask1x1) >= EPF_AUTO_SMOOTH_MASK_THRESHOLD
}

/// Default sharpness LUT: epf_sharp_lut[i] = i / 7.0
pub(crate) const EPF_SHARP_LUT: [f32; 8] = [
    0.0,
    1.0 / 7.0,
    2.0 / 7.0,
    3.0 / 7.0,
    4.0 / 7.0,
    5.0 / 7.0,
    6.0 / 7.0,
    1.0,
];

/// Compute the inverse sigma map for EPF filtering.
///
/// Returns a 2D map of inv_sigma values, one per 8x8 block.
/// `inv_sigma = 1 / sigma` where `sigma = epf_quant_mul / (quant_scale * raw_quant * K_INV_SIGMA_NUM) * sharp_lut[sharpness]`
///
/// The sigma stays negative (K_INV_SIGMA_NUM is negative), so inv_sigma is negative.
#[allow(dead_code)]
pub(crate) fn compute_inv_sigma_map(
    quant_field: &[u8],
    sharpness_map: &[u8],
    quant_scale: f32,
    xsize_blocks: usize,
    ysize_blocks: usize,
    ac_strategy: &AcStrategyMap,
) -> Vec<f32> {
    compute_inv_sigma_map_with_sigma(
        quant_field,
        sharpness_map,
        quant_scale,
        xsize_blocks,
        ysize_blocks,
        ac_strategy,
        None,
    )
}

pub(crate) fn compute_inv_sigma_map_with_sigma(
    quant_field: &[u8],
    sharpness_map: &[u8],
    quant_scale: f32,
    xsize_blocks: usize,
    ysize_blocks: usize,
    ac_strategy: &AcStrategyMap,
    sigma_params: Option<EpfSigmaParams>,
) -> Vec<f32> {
    let quant_mul = sigma_params.map_or(EPF_QUANT_MUL, |sp| sp.quant_mul);
    let mut inv_sigma = vec![0.0f32; xsize_blocks * ysize_blocks];
    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            if !ac_strategy.is_first(bx, by) {
                continue;
            }
            // Only the first raw quantizer is serialized for a transform.
            // libjxl epf.cc::ComputeSigma broadcasts it over the covered
            // blocks, while each 8x8 block retains its own sharpness.
            let raw_quant = quant_field[by * xsize_blocks + bx] as f32;
            let sigma_quant = quant_mul / (quant_scale * raw_quant * K_INV_SIGMA_NUM);
            for iy in 0..ac_strategy.covered_blocks_y(bx, by) {
                for ix in 0..ac_strategy.covered_blocks_x(bx, by) {
                    let idx = (by + iy) * xsize_blocks + bx + ix;
                    // libjxl epf.cc::ComputeSigma clamps sigma to at most
                    // -1e-4 so a zero sharpness LUT entry (sigma = 0) yields
                    // inv_sigma = -10000 (no smoothing), not a disabled
                    // weight function.
                    let sigma = (sigma_quant * EPF_SHARP_LUT[sharpness_map[idx].min(7) as usize])
                        .min(-1e-4);
                    inv_sigma[idx] = 1.0 / sigma;
                }
            }
        }
    }
    inv_sigma
}

/// EPF weight function: w = max(0, sad * inv_sigma + 1)
#[inline(always)]
fn epf_weight(sad: f32, inv_sigma: f32) -> f32 {
    (sad * inv_sigma + 1.0).max(0.0)
}

/// Mirror the `offset`-th pixel beyond an edge, including the edge pixel.
/// libjxl's render pipeline uses this reflection before every EPF stage.
fn mirrored_edge(offset: usize, len: usize) -> usize {
    let folded = offset % (2 * len);
    if folded < len {
        folded
    } else {
        2 * len - folded - 1
    }
}

fn pad_plane(plane: &[f32], width: usize, height: usize, pad: usize) -> Vec<f32> {
    let mut out = jxl_simd::vec_f32_dirty((width + 2 * pad) * (height + 2 * pad));
    pad_plane_into(plane, width, height, pad, &mut out);
    out
}

/// Pad an EPF plane by reflection into an existing allocation.
/// `out` must hold `(width + 2*pad) * (height + 2*pad)` pixels.
fn pad_plane_into(plane: &[f32], width: usize, height: usize, pad: usize, out: &mut [f32]) {
    let stride = width + 2 * pad;
    for y in 0..height {
        let src_off = y * width;
        let row_off = (y + pad) * stride;
        out[row_off + pad..row_off + pad + width].copy_from_slice(&plane[src_off..src_off + width]);
        for p in 0..pad {
            let reflected = mirrored_edge(p, width);
            out[row_off + pad - p - 1] = plane[src_off + reflected];
            out[row_off + pad + width + p] = plane[src_off + width - reflected - 1];
        }
    }
    for p in 0..pad {
        let reflected = mirrored_edge(p, height);
        let top_src = (pad + reflected) * stride;
        out.copy_within(top_src..top_src + stride, (pad - p - 1) * stride);
        let bottom_src = (pad + height - reflected - 1) * stride;
        out.copy_within(bottom_src..bottom_src + stride, (pad + height + p) * stride);
    }
}

/// Mirror the visible image, excluding the transform's padded rows/columns.
#[cfg(test)]
fn pad_visible_plane(
    plane: &[f32],
    stride: usize,
    padded_height: usize,
    pad: usize,
    visible_size: (usize, usize),
) -> Vec<f32> {
    let (width, height) = visible_size;
    if (stride, padded_height) == visible_size {
        return pad_plane(plane, stride, padded_height, pad);
    }
    let out_stride = stride + 2 * pad;
    let mut out = jxl_simd::vec_f32_dirty(out_stride * (padded_height + 2 * pad));
    for y in 0..padded_height + 2 * pad {
        let sy = mirrored_edge(if y < pad { pad - y - 1 } else { y - pad }, height);
        let src = &plane[sy * stride..sy * stride + width];
        let dst = &mut out[y * out_stride..(y + 1) * out_stride];
        dst[pad..pad + width].copy_from_slice(src);
        for x in 0..pad {
            dst[x] = src[mirrored_edge(pad - x - 1, width)];
        }
        for x in pad + width..out_stride {
            dst[x] = src[mirrored_edge(x - pad, width)];
        }
    }
    out
}

/// Band height (rows, multiple of `BLOCK_DIM = 8`) for banded in-place `apply_epf_with_sigma`.
/// Gives 16 parallel 32-row SIMD strips per band while cutting 12 MP EPF transient memory from
/// ~293 MB (full-frame `padded` + `out`) down to ~19 MB (`-274 MB`, bit-exact).
const EPF_BAND_H: usize = 512;

/// Mirror-pad one horizontal band `[y0, y0 + rows)` of a visible plane into `out`,
/// reading any already-overwritten rows `< y0` from `prev_tail[prev_tail_y0..prev_tail_y1]`.
#[allow(clippy::too_many_arguments)]
fn pad_visible_band_into(
    plane: &[f32],
    prev_tail: &[f32],
    prev_tail_y0: usize,
    prev_tail_y1: usize,
    stride: usize,
    y0: usize,
    rows: usize,
    pad: usize,
    visible_size: (usize, usize),
    out: &mut [f32],
) {
    let (vis_w, vis_h) = visible_size;
    let out_stride = stride + 2 * pad;
    for r in 0..rows + 2 * pad {
        let gy = y0 + r;
        let sy = mirrored_edge(if gy < pad { pad - gy - 1 } else { gy - pad }, vis_h);
        let src = if sy >= prev_tail_y0 && sy < prev_tail_y1 {
            let tr = sy - prev_tail_y0;
            &prev_tail[tr * stride..tr * stride + vis_w]
        } else {
            &plane[sy * stride..sy * stride + vis_w]
        };
        let dst = &mut out[r * out_stride..(r + 1) * out_stride];
        dst[pad..pad + vis_w].copy_from_slice(src);
        for x in 0..pad {
            dst[x] = src[mirrored_edge(pad - x - 1, vis_w)];
        }
        for x in pad + vis_w..out_stride {
            dst[x] = src[mirrored_edge(x - pad, vis_w)];
        }
    }
}

/// Save the bottom `tail_rows` original rows ending at `y1` before overwriting `planes[y0..y1]`.
fn save_epf_tail_rows(
    planes: &[Vec<f32>; 3],
    prev_tail: &[Vec<f32>; 3],
    prev_tail_y0: usize,
    prev_tail_y1: usize,
    stride: usize,
    next_tail_y0: usize,
    y1: usize,
) -> [Vec<f32>; 3] {
    let tail_rows = y1 - next_tail_y0;
    core::array::from_fn(|c| {
        let mut v = jxl_simd::vec_f32_dirty(tail_rows * stride);
        for r in 0..tail_rows {
            let sy = next_tail_y0 + r;
            let dst = &mut v[r * stride..(r + 1) * stride];
            if sy >= prev_tail_y0 && sy < prev_tail_y1 {
                let tr = sy - prev_tail_y0;
                dst.copy_from_slice(&prev_tail[c][tr * stride..(tr + 1) * stride]);
            } else {
                dst.copy_from_slice(&planes[c][sy * stride..(sy + 1) * stride]);
            }
        }
        v
    })
}

/// Get the border SAD multiplier for a pixel position within a block.
///
/// Pixels at block edges (first/last row or column of an 8x8 block) use a
/// reduced multiplier to avoid filtering across block boundaries where
/// quantization may cause artificial edges.
#[inline(always)]
fn border_mul_with(px: usize, py: usize, border_sad_mul: f32) -> f32 {
    let at_border_x = px.is_multiple_of(BLOCK_DIM) || px % BLOCK_DIM == BLOCK_DIM - 1;
    let at_border_y = py.is_multiple_of(BLOCK_DIM) || py % BLOCK_DIM == BLOCK_DIM - 1;
    if at_border_x || at_border_y {
        border_sad_mul
    } else {
        1.0
    }
}

#[allow(dead_code)]
#[inline(always)]
fn border_mul(px: usize, py: usize) -> f32 {
    border_mul_with(px, py, EPF_BORDER_SAD_MUL)
}

/// Strip height for parallel EPF (multiple of BLOCK_DIM for border-mul alignment).
///
/// The per-strip processing reads padded input rows `[y0, y1+2*pad)` and writes
/// output rows `[y0, y1)`. Strip size is a tradeoff between parallelism and
/// cache reuse; 32 rows keeps padded input for a strip small enough to fit
/// comfortably in L2.
const EPF_STRIP_H: usize = 32;

/// 12 neighbor offsets for the 5x5 plus pattern used in step 0 (dy, dx).
const EPF0_NEIGHBORS: [(isize, isize); 12] = [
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

#[allow(clippy::too_many_arguments)]
fn epf_step0_strip_with_sigma(
    padded_planes: [&[f32]; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    py_start: usize,
    rows: usize,
    in_stride: usize,
    pad: usize,
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    sigma_params: Option<EpfSigmaParams>,
) {
    #[cfg(target_arch = "x86_64")]
    if width.is_multiple_of(BLOCK_DIM)
        && let Some(token) = archmage::X64V3Token::summon()
    {
        epf_step0_blocks_v3_t(
            token,
            padded_planes,
            inv_sigma,
            xsize_blocks,
            width,
            py_start,
            rows,
            in_stride,
            pad,
            [out_x, out_y, out_b],
            sigma_params.unwrap_or_default(),
        );
        return;
    }
    epf_step0_scalar(
        padded_planes,
        inv_sigma,
        xsize_blocks,
        width,
        py_start,
        rows,
        in_stride,
        pad,
        out_x,
        out_y,
        out_b,
        sigma_params,
    );
}

/// Process the eight pixels that share a block's inverse sigma. The lanes
/// retain the scalar SAD site order, channel order and unfused accumulation.
#[archmage::attune(_v3_t)]
#[allow(clippy::too_many_arguments, unused_mut)]
fn epf_step0_blocks(
    planes: [&[f32]; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    py_start: usize,
    rows: usize,
    stride: usize,
    pad: usize,
    mut out: [&mut [f32]; 3],
    sp: EpfSigmaParams,
) {
    let base_scale = sp.pass0_sigma_scale * 1.65;
    let border_scale = base_scale * sp.border_sad_mul;
    let inner_row = [
        border_scale,
        base_scale,
        base_scale,
        base_scale,
        base_scale,
        base_scale,
        base_scale,
        border_scale,
    ];
    let border_row = [border_scale; BLOCK_DIM];
    let plus = [0, -(stride as isize), -1, 1, stride as isize];
    for row in 0..rows {
        let py = py_start + row;
        let scale = if py.is_multiple_of(BLOCK_DIM) || py % BLOCK_DIM == BLOCK_DIM - 1 {
            &border_row
        } else {
            &inner_row
        };
        let sigma_row = py / BLOCK_DIM * xsize_blocks;
        for x in (0..width).step_by(BLOCK_DIM) {
            let center = (py + pad) * stride + x + pad;
            let start = row * width + x;
            let inverse = inv_sigma[sigma_row + x / BLOCK_DIM];
            if inverse == 0.0 || inverse < jxl_simd::K_MIN_SIGMA {
                for (dst, src) in out.iter_mut().zip(planes) {
                    dst[start..start + BLOCK_DIM].copy_from_slice(&src[center..center + BLOCK_DIM]);
                }
                continue;
            }
            let effective = scale.map(|s| inverse * s);
            let block = |c: usize, start: usize| -> &[f32; BLOCK_DIM] {
                planes[c][start..start + BLOCK_DIM].try_into().unwrap()
            };
            let reference = plus.map(|offset| {
                let i = center.wrapping_add_signed(offset);
                [block(0, i), block(1, i), block(2, i)]
            });
            let mut sums = reference[0].map(|values| *values);
            let mut weights = [1.0f32; BLOCK_DIM];
            for (dy, dx) in EPF0_NEIGHBORS {
                let neighbor = center.wrapping_add_signed(dy * stride as isize + dx);
                let mut sad = [0.0; BLOCK_DIM];
                for (offset, old) in plus.into_iter().zip(reference) {
                    for c in 0..3 {
                        let new = block(c, neighbor.wrapping_add_signed(offset));
                        for lane in 0..BLOCK_DIM {
                            sad[lane] += (old[c][lane] - new[lane]).abs() * EPF_CHANNEL_SCALE[c];
                        }
                    }
                }
                let weight =
                    core::array::from_fn::<_, BLOCK_DIM, _>(|i| epf_weight(sad[i], effective[i]));
                for i in 0..BLOCK_DIM {
                    weights[i] += weight[i];
                }
                for c in 0..3 {
                    let next = block(c, neighbor);
                    for i in 0..BLOCK_DIM {
                        sums[c][i] += weight[i] * next[i];
                    }
                }
            }
            let recip = weights.map(|weight| 1.0 / weight);
            for (dst, sum) in out.iter_mut().zip(sums) {
                for i in 0..BLOCK_DIM {
                    dst[start + i] = sum[i] * recip[i];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn epf_step0_scalar(
    padded_planes: [&[f32]; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    py_start: usize,
    rows: usize,
    in_stride: usize,
    pad: usize,
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    sigma_params: Option<EpfSigmaParams>,
) {
    let sp = sigma_params.unwrap_or_default();
    let base_sm = sp.pass0_sigma_scale * 1.65;

    for row in 0..rows {
        let py = py_start + row;
        let by = py / BLOCK_DIM;
        for px in 0..width {
            let bx = px / BLOCK_DIM;
            let sigma_idx = by * xsize_blocks + bx;
            let is = inv_sigma[sigma_idx];

            let oidx = row * width + px;

            if is == 0.0 || is < jxl_simd::K_MIN_SIGMA {
                // No filtering — copy from padded to unpadded output
                let padded_idx = (py + pad) * in_stride + (px + pad);
                out_x[oidx] = padded_planes[0][padded_idx];
                out_y[oidx] = padded_planes[1][padded_idx];
                out_b[oidx] = padded_planes[2][padded_idx];
                continue;
            }

            let sm = base_sm * border_mul_with(px, py, sp.border_sad_mul);
            let eff_inv_sigma = is * sm;

            // Coordinates in padded-buffer space
            let cx = px + pad;
            let cy = py + pad;

            let center_idx = cy * in_stride + cx;
            let mut total_weight = 1.0f32;
            let mut sum_x = padded_planes[0][center_idx];
            let mut sum_y = padded_planes[1][center_idx];
            let mut sum_b = padded_planes[2][center_idx];

            for &(dy, dx) in &EPF0_NEIGHBORS {
                let nx = (cx as isize + dx) as usize;
                let ny = (cy as isize + dy) as usize;
                let sad = sad_3x3_plus_padded_slices(padded_planes, cx, cy, nx, ny, in_stride);
                let w = epf_weight(sad, eff_inv_sigma);
                total_weight += w;
                let n_idx = ny * in_stride + nx;
                sum_x += w * padded_planes[0][n_idx];
                sum_y += w * padded_planes[1][n_idx];
                sum_b += w * padded_planes[2][n_idx];
            }

            let inv_tw = 1.0 / total_weight;
            out_x[oidx] = sum_x * inv_tw;
            out_y[oidx] = sum_y * inv_tw;
            out_b[oidx] = sum_b * inv_tw;
        }
    }
}

/// Free-function wrapper around `epf_step0_strip` for the
/// `__internals` cargo feature's downstream parity testing
/// (jxl-encoder-gpu's `examples/epf_step0_parity.rs`).
#[cfg(feature = "__internals")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn epf_step0_strip_free(
    padded_planes: [&[f32]; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    py_start: usize,
    rows: usize,
    in_stride: usize,
    pad: usize,
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    epf_step0_strip_with_sigma(
        padded_planes,
        inv_sigma,
        xsize_blocks,
        width,
        py_start,
        rows,
        in_stride,
        pad,
        out_x,
        out_y,
        out_b,
        None,
    );
}

/// Apply EPF Step 0: 5x5 plus kernel with 3x3-plus SAD.
///
/// This is the heaviest filter step, using 12 neighbor positions with
/// multi-point SAD comparison.
///
/// Input planes must be pre-padded with `pad_plane(plane, width, height, 3)`.
/// Output planes are unpadded (width * height).
///
/// Strip-parallel: when the `parallel` feature is enabled, the row range is
/// split into strips of `EPF_STRIP_H` rows and processed in parallel. Strip
/// boundaries are aligned to `BLOCK_DIM` so `border_mul` produces identical
/// results — floating-point output is bit-exact with the serial path.
#[allow(dead_code, clippy::too_many_arguments)]
fn epf_step0(
    padded_planes: &[Vec<f32>; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    height: usize,
    in_stride: usize,
    pad: usize,
    budget: Option<&Arc<MemoryBudget>>,
) -> Result<[Vec<f32>; 3]> {
    epf_step0_with_sigma(
        padded_planes,
        inv_sigma,
        xsize_blocks,
        width,
        height,
        in_stride,
        pad,
        budget,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn epf_step0_with_sigma(
    padded_planes: &[Vec<f32>; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    height: usize,
    in_stride: usize,
    pad: usize,
    budget: Option<&Arc<MemoryBudget>>,
    sigma_params: Option<EpfSigmaParams>,
) -> Result<[Vec<f32>; 3]> {
    // Three w*h f32 planes — transient against the budget. They live only for
    // this `epf_step0` call (the caller `apply_epf` then swaps them into
    // `*planes` and drops the old buffers, netting zero permanent change to
    // the caller's working set). Holding them as a `BudgetGuard` keeps the
    // peak high-water mark accurate (used briefly bumps by `n*4*3`) AND
    // releases on Drop so repeat `apply_epf` calls (e.g. from each buttloop
    // iter) don't accumulate leaked accounting. See W44-AUDIT-2 / d1c01c2f
    // root-cause for why the prior `reserve_permanent_opt` was wrong.
    //
    // NOTE on timing: the guard drops at the end of this function (when
    // `output` is moved into the returned `Result`). The caller then does
    // `*planes = result`, which drops the caller's OLD planes (n*4*3
    // freed) and stores the new ones (n*4*3 retained but already
    // accounted by the caller's upstream `xyb_planes` reservation). Net
    // permanent delta to caller: 0. The transient window above captures
    // the real peak (old + new + scratch simultaneously) correctly.
    let n = width
        .checked_mul(height)
        .ok_or(crate::error::Error::DimensionOverflow {
            width,
            height,
            channels: 3,
        })?;
    let _output_guard = MemoryBudget::reserve_opt(budget, (n as u64).saturating_mul(4 * 3))?;
    let mut output = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];

    let pad_slices: [&[f32]; 3] = [&padded_planes[0], &padded_planes[1], &padded_planes[2]];

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let strip_h = EPF_STRIP_H;
        let stride_out = strip_h * width;
        let [ref mut ox, ref mut oy, ref mut ob] = output;
        // Split the three output planes into matching row chunks, then zip them
        // so each parallel task receives one strip of each channel.
        let chunks_x: Vec<&mut [f32]> = ox.par_chunks_mut(stride_out).collect();
        let chunks_y: Vec<&mut [f32]> = oy.par_chunks_mut(stride_out).collect();
        let chunks_b: Vec<&mut [f32]> = ob.par_chunks_mut(stride_out).collect();

        chunks_x
            .into_par_iter()
            .zip(chunks_y.into_par_iter())
            .zip(chunks_b.into_par_iter())
            .enumerate()
            .for_each(|(strip_idx, ((cx, cy), cb))| {
                let py_start = strip_idx * strip_h;
                let rows = (strip_h).min(height - py_start);
                epf_step0_strip_with_sigma(
                    pad_slices,
                    inv_sigma,
                    xsize_blocks,
                    width,
                    py_start,
                    rows,
                    in_stride,
                    pad,
                    cx,
                    cy,
                    cb,
                    sigma_params,
                );
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        let [ref mut ox, ref mut oy, ref mut ob] = output;
        epf_step0_strip_with_sigma(
            pad_slices,
            inv_sigma,
            xsize_blocks,
            width,
            0,
            height,
            in_stride,
            pad,
            ox,
            oy,
            ob,
            sigma_params,
        );
    }

    Ok(output)
}

/// Parallel strip-dispatched EPF Step 0 writing directly into pre-allocated slices `out_x/y/b`.
#[allow(clippy::too_many_arguments)]
fn epf_step0_into_with_sigma(
    padded_planes: [&[f32]; 3],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    rows: usize,
    in_stride: usize,
    pad: usize,
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    sigma_params: Option<EpfSigmaParams>,
) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let strip_h = EPF_STRIP_H;
        let stride_out = strip_h * width;
        let chunks_x: Vec<&mut [f32]> = out_x.par_chunks_mut(stride_out).collect();
        let chunks_y: Vec<&mut [f32]> = out_y.par_chunks_mut(stride_out).collect();
        let chunks_b: Vec<&mut [f32]> = out_b.par_chunks_mut(stride_out).collect();

        chunks_x
            .into_par_iter()
            .zip(chunks_y.into_par_iter())
            .zip(chunks_b.into_par_iter())
            .enumerate()
            .for_each(|(strip_idx, ((cx, cy), cb))| {
                let py_start = strip_idx * strip_h;
                let strip_rows = strip_h.min(rows - py_start);
                epf_step0_strip_with_sigma(
                    padded_planes,
                    inv_sigma,
                    xsize_blocks,
                    width,
                    py_start,
                    strip_rows,
                    in_stride,
                    pad,
                    cx,
                    cy,
                    cb,
                    sigma_params,
                );
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        epf_step0_strip_with_sigma(
            padded_planes,
            inv_sigma,
            xsize_blocks,
            width,
            0,
            rows,
            in_stride,
            pad,
            out_x,
            out_y,
            out_b,
            sigma_params,
        );
    }
}

/// Strip-parallel wrapper for a SIMD EPF kernel (step 1 or step 2).
///
/// Calls `kernel` on horizontal strips of `EPF_STRIP_H` rows each. Strip
/// boundaries are aligned to `BLOCK_DIM`, and the kernel's internal
/// `py % BLOCK_DIM` border check is preserved because `py_start` is a multiple
/// of `BLOCK_DIM`. Output floats are bit-exact vs. the serial path because
/// each pixel's arithmetic is identical (only the order of independent rows
/// across threads changes).
#[allow(clippy::too_many_arguments)]
fn epf_simd_strip_parallel<F>(
    kernel: F,
    padded_x: &[f32],
    padded_y: &[f32],
    padded_b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    height: usize,
    in_stride: usize,
    pad: usize,
    sigma_scale: f32,
    border_sigma_mul: f32,
) where
    F: Fn(
            &[f32],
            &[f32],
            &[f32],
            &mut [f32],
            &mut [f32],
            &mut [f32],
            &[f32],
            usize,
            usize,
            usize,
            usize,
            usize,
            f32,
            f32,
        ) + Sync
        + Send,
{
    // strip_h is a multiple of BLOCK_DIM so that:
    //   - border_mul(px, py) (py % BLOCK_DIM == 0 or == BLOCK_DIM-1) is identical
    //     whether we use global or strip-local `py` (py_start is aligned).
    //   - inv_sigma row slicing (by * xsize_blocks) starts on a block boundary.
    debug_assert!(EPF_STRIP_H.is_multiple_of(BLOCK_DIM));
    debug_assert!(height.is_multiple_of(BLOCK_DIM));

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let strip_h = EPF_STRIP_H;
        let out_chunks_x: Vec<&mut [f32]> = out_x.par_chunks_mut(strip_h * width).collect();
        let out_chunks_y: Vec<&mut [f32]> = out_y.par_chunks_mut(strip_h * width).collect();
        let out_chunks_b: Vec<&mut [f32]> = out_b.par_chunks_mut(strip_h * width).collect();

        out_chunks_x
            .into_par_iter()
            .zip(out_chunks_y.into_par_iter())
            .zip(out_chunks_b.into_par_iter())
            .enumerate()
            .for_each(|(strip_idx, ((ox, oy), ob))| {
                let py_start = strip_idx * strip_h;
                let rows = strip_h.min(height - py_start);
                // Padded input for this strip: rows [py_start, py_start + rows + 2*pad).
                // When we pass a slice starting at `py_start * in_stride`, the kernel's
                // internal `(py_local + pad) * in_stride + (px + pad)` indexing lands
                // on the same global padded-buffer coordinates it would have with the
                // full buffer — because the slice's own row 0 IS global row `py_start`,
                // so `(py_local + pad) * stride` points to the correct padded row.
                //
                // But wait: the padded buffer's row 0 corresponds to global row
                // `-pad` (top padding). The original kernel treats its input as the
                // padded buffer where `py + pad` is the interior. So in the strip
                // view, row 0 of the slice should be the padded buffer's row
                // `py_start` — i.e., slice offset = `py_start * in_stride`.
                let in_start = py_start * in_stride;
                let in_len = (rows + 2 * pad) * in_stride;
                let px = &padded_x[in_start..in_start + in_len];
                let py = &padded_y[in_start..in_start + in_len];
                let pb = &padded_b[in_start..in_start + in_len];

                // inv_sigma row range: block rows [py_start/BLOCK_DIM, .. + rows/BLOCK_DIM).
                // Since rows is always a multiple of BLOCK_DIM (enforced by strip
                // size or the last-strip remainder also being a multiple of BLOCK_DIM
                // when height is a multiple of BLOCK_DIM), this is clean.
                let by_start = py_start / BLOCK_DIM;
                let by_rows = rows.div_ceil(BLOCK_DIM);
                let sig_start = by_start * xsize_blocks;
                let sig_len = by_rows * xsize_blocks;
                let sig = &inv_sigma[sig_start..sig_start + sig_len];

                kernel(
                    px,
                    py,
                    pb,
                    ox,
                    oy,
                    ob,
                    sig,
                    xsize_blocks,
                    width,
                    rows,
                    in_stride,
                    pad,
                    sigma_scale,
                    border_sigma_mul,
                );
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        kernel(
            padded_x,
            padded_y,
            padded_b,
            out_x,
            out_y,
            out_b,
            inv_sigma,
            xsize_blocks,
            width,
            height,
            in_stride,
            pad,
            sigma_scale,
            border_sigma_mul,
        );
    }
}

/// Variant of `sad_3x3_plus_padded` taking slices rather than a Vec array —
/// needed so parallel closures can pass `[&[f32]; 3]` without re-borrowing
/// the original Vec array.
#[inline(always)]
fn sad_3x3_plus_padded_slices(
    planes: [&[f32]; 3],
    cx: usize,
    cy: usize,
    nx: usize,
    ny: usize,
    stride: usize,
) -> f32 {
    let c_offsets = [
        cy * stride + cx,
        (cy - 1) * stride + cx,
        cy * stride + (cx - 1),
        cy * stride + (cx + 1),
        (cy + 1) * stride + cx,
    ];
    let n_offsets = [
        ny * stride + nx,
        (ny - 1) * stride + nx,
        ny * stride + (nx - 1),
        ny * stride + (nx + 1),
        (ny + 1) * stride + nx,
    ];

    let mut sad = 0.0f32;
    for i in 0..5 {
        for c in 0..3 {
            sad += (planes[c][c_offsets[i]] - planes[c][n_offsets[i]]).abs() * EPF_CHANNEL_SCALE[c];
        }
    }
    sad
}

/// Apply the full EPF pipeline to XYB pixel planes.
///
/// `epf_iters` controls filter strength:
/// - 0: no filtering
/// - 1: Step 2 only (lightest)
/// - 2: Step 1 + Step 2
/// - 3: Step 0 + Step 1 + Step 2 (heaviest)
///
/// Only the butteraugli loop (and tests in this module) call this;
/// gated on the same set so non-loop builds don't trip dead-code warnings.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn apply_epf(
    planes: &mut [Vec<f32>; 3],
    quant_field: &[u8],
    sharpness_map: &[u8],
    quant_scale: f32,
    epf_iters: u32,
    xsize_blocks: usize,
    ysize_blocks: usize,
    width: usize,
    height: usize,
    ac_strategy: &AcStrategyMap,
    visible_size: (usize, usize),
    budget: Option<&Arc<MemoryBudget>>,
) -> Result<()> {
    apply_epf_with_sigma(
        planes,
        quant_field,
        sharpness_map,
        quant_scale,
        epf_iters,
        xsize_blocks,
        ysize_blocks,
        width,
        height,
        ac_strategy,
        visible_size,
        budget,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_epf_with_sigma(
    planes: &mut [Vec<f32>; 3],
    quant_field: &[u8],
    sharpness_map: &[u8],
    quant_scale: f32,
    epf_iters: u32,
    xsize_blocks: usize,
    ysize_blocks: usize,
    width: usize,
    height: usize,
    ac_strategy: &AcStrategyMap,
    visible_size: (usize, usize),
    budget: Option<&Arc<MemoryBudget>>,
    sigma_params: Option<EpfSigmaParams>,
) -> Result<()> {
    if epf_iters == 0 {
        return Ok(());
    }
    let inv_sigma = compute_inv_sigma_map_with_sigma(
        quant_field,
        sharpness_map,
        quant_scale,
        xsize_blocks,
        ysize_blocks,
        ac_strategy,
        sigma_params,
    );
    apply_epf_banded(
        planes,
        &inv_sigma,
        epf_iters,
        xsize_blocks,
        width,
        height,
        visible_size,
        budget,
        sigma_params,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_epf_banded(
    planes: &mut [Vec<f32>; 3],
    inv_sigma: &[f32],
    epf_iters: u32,
    xsize_blocks: usize,
    width: usize,
    height: usize,
    visible_size: (usize, usize),
    budget: Option<&Arc<MemoryBudget>>,
    sigma_params: Option<EpfSigmaParams>,
) -> Result<()> {
    let sp = sigma_params.unwrap_or_default();
    // Step 0: heavy 5x5 plus (only at epf_iters >= 3), banded in-place (`~19 MB` vs `293 MB` at 12 MP).
    // Max reach ±3 pixels (±2 neighbor + ±1 SAD extension).
    if epf_iters >= 3 {
        let pad = 3;
        let in_stride = width + 2 * pad;
        let band_cap = EPF_BAND_H.min(height);
        let band_padded_len = in_stride.saturating_mul(band_cap + 2 * pad);
        let _step0_guard =
            MemoryBudget::reserve_opt(budget, (band_padded_len as u64).saturating_mul(4 * 3))?;
        let mut band_px = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut band_py = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut band_pb = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut prev_tail: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut prev_tail_y0 = 0usize;
        let mut prev_tail_y1 = 0usize;

        let mut y0 = 0usize;
        while y0 < height {
            let y1 = (y0 + EPF_BAND_H).min(height);
            let rows = y1 - y0;
            let cur_pad_len = in_stride * (rows + 2 * pad);
            pad_visible_band_into(
                &planes[0],
                &prev_tail[0],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_px[..cur_pad_len],
            );
            pad_visible_band_into(
                &planes[1],
                &prev_tail[1],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_py[..cur_pad_len],
            );
            pad_visible_band_into(
                &planes[2],
                &prev_tail[2],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_pb[..cur_pad_len],
            );
            if y1 < height {
                let tail_rows = (pad + 8).min(y1);
                let next_tail_y0 = y1 - tail_rows;
                prev_tail = save_epf_tail_rows(
                    planes,
                    &prev_tail,
                    prev_tail_y0,
                    prev_tail_y1,
                    width,
                    next_tail_y0,
                    y1,
                );
                prev_tail_y0 = next_tail_y0;
                prev_tail_y1 = y1;
            }
            let by0 = y0 / BLOCK_DIM;
            let by1 = y1 / BLOCK_DIM;
            let band_sig = &inv_sigma[by0 * xsize_blocks..by1 * xsize_blocks];
            let [ref mut px_out, ref mut py_out, ref mut pb_out] = *planes;
            epf_step0_into_with_sigma(
                [
                    &band_px[..cur_pad_len],
                    &band_py[..cur_pad_len],
                    &band_pb[..cur_pad_len],
                ],
                band_sig,
                xsize_blocks,
                width,
                rows,
                in_stride,
                pad,
                &mut px_out[y0 * width..y1 * width],
                &mut py_out[y0 * width..y1 * width],
                &mut pb_out[y0 * width..y1 * width],
                sigma_params,
            );
            y0 = y1;
        }
    }

    // Step 1 / EPF1: medium 3x3 cross with multi-point SAD (epf_iters >= 1), banded in-place.
    // Max reach ±2 pixels (±1 neighbor + ±1 SAD extension).
    if epf_iters >= 1 {
        let pad = 2;
        let in_stride = width + 2 * pad;
        let band_cap = EPF_BAND_H.min(height);
        let band_padded_len = in_stride.saturating_mul(band_cap + 2 * pad);
        let _step1_guard =
            MemoryBudget::reserve_opt(budget, (band_padded_len as u64).saturating_mul(4 * 3))?;
        let mut band_px = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut band_py = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut band_pb = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut prev_tail: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut prev_tail_y0 = 0usize;
        let mut prev_tail_y1 = 0usize;

        let mut y0 = 0usize;
        while y0 < height {
            let y1 = (y0 + EPF_BAND_H).min(height);
            let rows = y1 - y0;
            let cur_pad_len = in_stride * (rows + 2 * pad);
            pad_visible_band_into(
                &planes[0],
                &prev_tail[0],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_px[..cur_pad_len],
            );
            pad_visible_band_into(
                &planes[1],
                &prev_tail[1],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_py[..cur_pad_len],
            );
            pad_visible_band_into(
                &planes[2],
                &prev_tail[2],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_pb[..cur_pad_len],
            );
            if y1 < height {
                let tail_rows = (pad + 8).min(y1);
                let next_tail_y0 = y1 - tail_rows;
                prev_tail = save_epf_tail_rows(
                    planes,
                    &prev_tail,
                    prev_tail_y0,
                    prev_tail_y1,
                    width,
                    next_tail_y0,
                    y1,
                );
                prev_tail_y0 = next_tail_y0;
                prev_tail_y1 = y1;
            }
            let by0 = y0 / BLOCK_DIM;
            let by1 = y1 / BLOCK_DIM;
            let band_sig = &inv_sigma[by0 * xsize_blocks..by1 * xsize_blocks];
            let [ref mut px_out, ref mut py_out, ref mut pb_out] = *planes;
            epf_simd_strip_parallel(
                jxl_simd::epf_step1,
                &band_px[..cur_pad_len],
                &band_py[..cur_pad_len],
                &band_pb[..cur_pad_len],
                &mut px_out[y0 * width..y1 * width],
                &mut py_out[y0 * width..y1 * width],
                &mut pb_out[y0 * width..y1 * width],
                band_sig,
                xsize_blocks,
                width,
                rows,
                in_stride,
                pad,
                1.65, // sigma_scale for step 1
                sp.border_sad_mul,
            );
            y0 = y1;
        }
    }

    // Step 2 / EPF2: light 3x3 cross with single-pixel SAD (epf_iters >= 2), banded in-place.
    // Max reach ±1 pixel (±1 neighbor, no SAD extension).
    if epf_iters >= 2 {
        let pad = 1;
        let in_stride = width + 2 * pad;
        let band_cap = EPF_BAND_H.min(height);
        let band_padded_len = in_stride.saturating_mul(band_cap + 2 * pad);
        let _step2_guard =
            MemoryBudget::reserve_opt(budget, (band_padded_len as u64).saturating_mul(4 * 3))?;
        let mut band_px = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut band_py = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut band_pb = jxl_simd::vec_f32_dirty(band_padded_len);
        let mut prev_tail: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut prev_tail_y0 = 0usize;
        let mut prev_tail_y1 = 0usize;

        let mut y0 = 0usize;
        while y0 < height {
            let y1 = (y0 + EPF_BAND_H).min(height);
            let rows = y1 - y0;
            let cur_pad_len = in_stride * (rows + 2 * pad);
            pad_visible_band_into(
                &planes[0],
                &prev_tail[0],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_px[..cur_pad_len],
            );
            pad_visible_band_into(
                &planes[1],
                &prev_tail[1],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_py[..cur_pad_len],
            );
            pad_visible_band_into(
                &planes[2],
                &prev_tail[2],
                prev_tail_y0,
                prev_tail_y1,
                width,
                y0,
                rows,
                pad,
                visible_size,
                &mut band_pb[..cur_pad_len],
            );
            if y1 < height {
                let tail_rows = (pad + 8).min(y1);
                let next_tail_y0 = y1 - tail_rows;
                prev_tail = save_epf_tail_rows(
                    planes,
                    &prev_tail,
                    prev_tail_y0,
                    prev_tail_y1,
                    width,
                    next_tail_y0,
                    y1,
                );
                prev_tail_y0 = next_tail_y0;
                prev_tail_y1 = y1;
            }
            let by0 = y0 / BLOCK_DIM;
            let by1 = y1 / BLOCK_DIM;
            let band_sig = &inv_sigma[by0 * xsize_blocks..by1 * xsize_blocks];
            let [ref mut px_out, ref mut py_out, ref mut pb_out] = *planes;
            epf_simd_strip_parallel(
                jxl_simd::epf_step2,
                &band_px[..cur_pad_len],
                &band_py[..cur_pad_len],
                &band_pb[..cur_pad_len],
                &mut px_out[y0 * width..y1 * width],
                &mut py_out[y0 * width..y1 * width],
                &mut pb_out[y0 * width..y1 * width],
                band_sig,
                xsize_blocks,
                width,
                rows,
                in_stride,
                pad,
                sp.pass2_sigma_scale * 1.65, // sigma_scale for step 2
                sp.border_sad_mul,
            );
            y0 = y1;
        }
    }
    Ok(())
}

/// Apply EPF with pre-allocated scratch buffers and pre-computed inv_sigma.
///
/// This avoids repeated allocation when called multiple times with different
/// sharpness maps (e.g., EPF sharpness search). The caller provides:
/// - `scratch_x/y/b`: 3 pre-allocated output buffers (length >= width*height each)
/// - `padded_scratch`: pre-allocated buffer for padding (reused across steps)
/// - `inv_sigma`: pre-computed from `compute_inv_sigma_map`
#[allow(clippy::too_many_arguments)]
fn apply_epf_with_scratch(
    planes: &mut [Vec<f32>; 3],
    inv_sigma: &[f32],
    epf_iters: u32,
    xsize_blocks: usize,
    width: usize,
    height: usize,
    scratch_x: &mut Vec<f32>,
    scratch_y: &mut Vec<f32>,
    scratch_b: &mut Vec<f32>,
    padded_scratch: &mut [Vec<f32>; 3],
    budget: Option<&Arc<MemoryBudget>>,
    sigma_params: Option<EpfSigmaParams>,
) -> Result<()> {
    if epf_iters == 0 {
        return Ok(());
    }
    let sp = sigma_params.unwrap_or_default();

    // Step 0: heavy 5x5 plus (only at epf_iters >= 3)
    // Max reach ±3 pixels
    if epf_iters >= 3 {
        let pad = 3;
        let in_stride = width + 2 * pad;
        let padded_len = in_stride.saturating_mul(height + 2 * pad);
        // W44-AUDIT-2: transient — three padded planes built fresh each call,
        // dropped at end of this `if` block. epf_step0 already accounts its own
        // output internally (as transient). Was `reserve_permanent_opt`.
        let _padded_guard =
            MemoryBudget::reserve_opt(budget, (padded_len as u64).saturating_mul(4 * 3))?;
        let padded: [Vec<f32>; 3] =
            core::array::from_fn(|c| pad_plane(&planes[c], width, height, pad));
        let result = epf_step0_with_sigma(
            &padded,
            inv_sigma,
            xsize_blocks,
            width,
            height,
            in_stride,
            pad,
            budget,
            sigma_params,
        )?;
        *planes = result;
    }

    // Step 1 / EPF1: medium 3x3 cross with multi-point SAD (epf_iters >= 1)
    // Max reach ±2 pixels
    // libjxl dec_cache.cc:164: if (lf.epf_iters >= 1) AddStage(EPF1)
    if epf_iters >= 1 {
        let pad = 2;
        let in_stride = width + 2 * pad;
        let padded_len = in_stride * (height + 2 * pad);
        // Reuse padded_scratch buffers — resize if needed
        for ps in &mut *padded_scratch {
            ps.resize(padded_len, 0.0);
        }
        pad_plane_into(&planes[0], width, height, pad, &mut padded_scratch[0]);
        pad_plane_into(&planes[1], width, height, pad, &mut padded_scratch[1]);
        pad_plane_into(&planes[2], width, height, pad, &mut padded_scratch[2]);
        // No zeroing needed — EPF kernels write every output pixel
        epf_simd_strip_parallel(
            jxl_simd::epf_step1,
            &padded_scratch[0],
            &padded_scratch[1],
            &padded_scratch[2],
            scratch_x,
            scratch_y,
            scratch_b,
            inv_sigma,
            xsize_blocks,
            width,
            height,
            in_stride,
            pad,
            1.65,
            sp.border_sad_mul,
        );
        core::mem::swap(&mut planes[0], scratch_x);
        core::mem::swap(&mut planes[1], scratch_y);
        core::mem::swap(&mut planes[2], scratch_b);
    }

    // Step 2 / EPF2: light 3x3 cross with single-pixel SAD (epf_iters >= 2)
    // Max reach ±1 pixel
    // libjxl dec_cache.cc:165: if (lf.epf_iters >= 2) AddStage(EPF2)
    if epf_iters >= 2 {
        let pad = 1;
        let in_stride = width + 2 * pad;
        let padded_len = in_stride * (height + 2 * pad);
        for ps in &mut *padded_scratch {
            ps.resize(padded_len, 0.0);
        }
        pad_plane_into(&planes[0], width, height, pad, &mut padded_scratch[0]);
        pad_plane_into(&planes[1], width, height, pad, &mut padded_scratch[1]);
        pad_plane_into(&planes[2], width, height, pad, &mut padded_scratch[2]);
        // No zeroing needed — EPF kernels write every output pixel
        epf_simd_strip_parallel(
            jxl_simd::epf_step2,
            &padded_scratch[0],
            &padded_scratch[1],
            &padded_scratch[2],
            scratch_x,
            scratch_y,
            scratch_b,
            inv_sigma,
            xsize_blocks,
            width,
            height,
            in_stride,
            pad,
            sp.pass2_sigma_scale * 1.65,
            sp.border_sad_mul,
        );
        core::mem::swap(&mut planes[0], scratch_x);
        core::mem::swap(&mut planes[1], scratch_y);
        core::mem::swap(&mut planes[2], scratch_b);
    }
    Ok(())
}

/// Compute per-block masked L2 distance between original and reconstructed XYB.
///
/// Channel weights: X=12.34, Y=1.0, B=0.2 (from libjxl ComputeBlockL2Distance).
/// Uses SIMD-accelerated kernel (AVX2 on x86_64).
fn compute_block_l2_errors(
    original: [&[f32]; 3],
    reconstructed: [&[f32]; 3],
    mask1x1: &[f32],
    xsize_blocks: usize,
    ysize_blocks: usize,
) -> Vec<f32> {
    // Strip-parallel over block-rows. Each 8x8 block's error is an
    // independent function of its own pixels (no cross-block reduction) and
    // the SIMD kernel indexes pixels relative to its input slice, so running
    // a contiguous block-row range on a sliced view is bit-exact with the
    // whole-image call. This reclaims the per-candidate serial L2 cost the
    // sequential sharpness search (`compute_epf_sharpness`) would otherwise
    // pay 2-3x. Below the strip size we call the kernel directly (the
    // parallel split overhead would dominate).
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        const STRIP_BLOCK_ROWS: usize = 16; // 128-px-tall strips
        if ysize_blocks > STRIP_BLOCK_ROWS {
            let padded_width = xsize_blocks * 8;
            let mut errors = vec![0.0f32; xsize_blocks * ysize_blocks];
            errors
                .par_chunks_mut(STRIP_BLOCK_ROWS * xsize_blocks)
                .enumerate()
                .for_each(|(si, out)| {
                    let by0 = si * STRIP_BLOCK_ROWS;
                    let by_count = out.len() / xsize_blocks; // last strip may be short
                    let row0 = by0 * 8 * padded_width;
                    let rows = by_count * 8 * padded_width;
                    let orig_s: [&[f32]; 3] = [
                        &original[0][row0..row0 + rows],
                        &original[1][row0..row0 + rows],
                        &original[2][row0..row0 + rows],
                    ];
                    let recon_s: [&[f32]; 3] = [
                        &reconstructed[0][row0..row0 + rows],
                        &reconstructed[1][row0..row0 + rows],
                        &reconstructed[2][row0..row0 + rows],
                    ];
                    let strip = jxl_simd::compute_block_l2_errors(
                        orig_s,
                        recon_s,
                        &mask1x1[row0..row0 + rows],
                        xsize_blocks,
                        by_count,
                    );
                    out.copy_from_slice(&strip);
                });
            return errors;
        }
    }
    jxl_simd::compute_block_l2_errors(original, reconstructed, mask1x1, xsize_blocks, ysize_blocks)
}

/// Compute per-block EPF sharpness map using libjxl's two-pass algorithm.
///
/// The algorithm tests sharpness candidates [0, 2, 7] (or [0, 4] at high distance),
/// reconstructs with each, and selects the best per block via greedy + context refinement.
///
/// Returns a Vec<u8> of sharpness values (0-7), one per 8x8 block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_epf_sharpness(
    original_xyb: [&[f32]; 3],
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_ac: &[Vec<Vec<[i32; 64]>>; 3],
    quant_field: &[u8],
    mask1x1: &[f32],
    params: &DistanceParams,
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    enable_gaborish: bool,
    xsize_blocks: usize,
    ysize_blocks: usize,
    budget: Option<&Arc<MemoryBudget>>,
    dc_smoothing: bool,
    strict_qm: bool,
    strict_dct_order: bool,
) -> Result<Vec<u8>> {
    let nblocks = xsize_blocks * ysize_blocks;
    let padded_width = xsize_blocks * BLOCK_DIM;
    let padded_height = ysize_blocks * BLOCK_DIM;

    // Choose sharpness candidates based on distance
    let candidates: &[u8] = if params.distance > 4.5 {
        &[0, 4]
    } else {
        &[0, 2, 7]
    };

    // Reconstruct once — the dequant→CfL→IDCT→gab result is identical for all
    // sharpness candidates. Only the EPF pass differs.
    #[cfg(feature = "__env_var_diagnostics")]
    let _t_recon = crate::clock::Instant::now();
    let mut base_recon = reconstruct_xyb(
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
    );

    #[cfg(feature = "__env_var_diagnostics")]
    let _ms_recon = _t_recon.elapsed().as_secs_f64() * 1000.0;
    #[cfg(feature = "__env_var_diagnostics")]
    let _t_gab = crate::clock::Instant::now();
    if enable_gaborish {
        gab_smooth(&mut base_recon, padded_width, padded_height);
    }
    #[cfg(feature = "__env_var_diagnostics")]
    let _ms_gab = _t_gab.elapsed().as_secs_f64() * 1000.0;
    #[cfg(feature = "__env_var_diagnostics")]
    let _t_cands = crate::clock::Instant::now();

    // Size for the largest padding needed (pad=3 for step 0)
    let max_pad = if params.epf_iters >= 3 {
        3
    } else if params.epf_iters >= 1 {
        2
    } else {
        1
    };
    let max_padded_stride = padded_width + 2 * max_pad;
    let max_padded_len = max_padded_stride * (padded_height + 2 * max_pad);
    let n = padded_width * padded_height;

    // Compute per-candidate error maps SEQUENTIALLY, reusing one set of
    // scratch buffers across candidates. The candidates are independent
    // (each `error_map` is a pure function of its candidate, so order does
    // not matter — byte-identical to the prior `parallel_map` over
    // candidates), and `apply_epf_with_scratch` is already strip-parallel
    // internally, so it saturates all cores PER candidate. Running the 2-3
    // candidates as separate parallel tasks therefore bought little extra
    // throughput but multiplied the peak working set: each task cloned
    // `base_recon` (~144 MB at 12 MP) plus scratch + padded planes
    // (~432 MB/task total), so 3 candidates held ~1.3 GB simultaneously —
    // the single largest real-memory consumer in the encoder (heaptrack
    // peak attribution, 2026-06-13). Allocating the buffers once and
    // resetting `recon` from `base_recon` each iteration holds ~432 MB
    // instead, ≈ -860 MB at 3 candidates and closes most of the e7
    // memory gap vs libjxl `cjxl`. EPF kernels overwrite every output
    // pixel and `recon` is fully reset each iter, so reuse changes no
    // values.
    let scratch_bytes: u64 = (n as u64)
        .saturating_mul(4 * 3) // scratch_x/y/b
        .saturating_add((max_padded_len as u64).saturating_mul(4 * 3)) // padded_scratch
        .saturating_add((n as u64).saturating_mul(4 * 3)); // recon (reused base_recon copy)
    let _scratch_guard = MemoryBudget::reserve_opt(budget, scratch_bytes)?;
    let mut recon = base_recon.clone();
    let mut scratch_x = jxl_simd::vec_f32_dirty(n);
    let mut scratch_y = jxl_simd::vec_f32_dirty(n);
    let mut scratch_b = jxl_simd::vec_f32_dirty(n);
    let mut padded_scratch: [Vec<f32>; 3] =
        core::array::from_fn(|_| jxl_simd::vec_f32_dirty(max_padded_len));
    let mut error_maps: Vec<Vec<f32>> = Vec::with_capacity(candidates.len());
    for (ci, &sharpness_val) in candidates.iter().enumerate() {
        // Reset recon to the (immutable) base reconstruction for every
        // candidate after the first (the first reuses the `base_recon.clone()`
        // above). apply_epf is destructive and may swap/replace recon's plane
        // buffers, but every plane stays length `n`, so copy_from_slice always
        // matches.
        if ci > 0 {
            for c in 0..3 {
                recon[c].copy_from_slice(&base_recon[c]);
            }
        }

        let uniform_sharpness = vec![sharpness_val; nblocks];
        let inv_sigma = compute_inv_sigma_map_with_sigma(
            quant_field,
            &uniform_sharpness,
            params.scale,
            xsize_blocks,
            ysize_blocks,
            ac_strategy,
            params.epf_sigma,
        );
        apply_epf_with_scratch(
            &mut recon,
            &inv_sigma,
            params.epf_iters,
            xsize_blocks,
            padded_width,
            padded_height,
            &mut scratch_x,
            &mut scratch_y,
            &mut scratch_b,
            &mut padded_scratch,
            budget,
            params.epf_sigma,
        )?;

        error_maps.push(compute_block_l2_errors(
            original_xyb,
            [&recon[0], &recon[1], &recon[2]],
            mask1x1,
            xsize_blocks,
            ysize_blocks,
        ));

        #[cfg(feature = "__env_var_diagnostics")]
        if let Some(path) = std::env::var_os("JXL_EPF_RECON_DUMP") {
            let mut f = std::io::BufWriter::new(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .unwrap(),
            );
            use std::io::Write;
            for c in 0..3 {
                f.write_all(bytemuck::cast_slice(&recon[c][..])).unwrap();
            }
        }
    }

    #[cfg(feature = "__env_var_diagnostics")]
    if let Some(path) = std::env::var_os("JXL_EPF_RECON_DUMP") {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap(),
        );
        for c in 0..3 {
            f.write_all(bytemuck::cast_slice(&base_recon[c][..]))
                .unwrap();
        }
        for c in 0..3 {
            f.write_all(bytemuck::cast_slice(original_xyb[c])).unwrap();
        }
    }

    #[cfg(feature = "__env_var_diagnostics")]
    if std::env::var_os("__JXL_ENC_PHASE_TIMING").is_some() {
        eprintln!(
            "epf_sharpness: recon={_ms_recon:.1} gab={_ms_gab:.1} candidates={:.1} (n={})",
            _t_cands.elapsed().as_secs_f64() * 1000.0,
            candidates.len()
        );
    }

    // Map candidate index to sharpness LUT index for context computation
    let candidate_lut: Vec<usize> = candidates
        .iter()
        .map(|&v| match v {
            0 => 0,
            2 => 1,
            4 => 1,
            7 => 2,
            _ => 0,
        })
        .collect();

    // W45-RECON part 20 probe: per-candidate block-error maps.
    #[cfg(feature = "std")]
    if std::env::var_os("JXL_P20_EPF_ERR").is_some() {
        for (ci, m) in error_maps.iter().enumerate() {
            eprintln!("[P20EPF] cand {} (val {}): {:?}", ci, candidates[ci], m);
        }
    }

    // Pass 1: Greedy selection with neighbor preference
    const K_FAVOR_NO_SMOOTHING: f32 = 0.99;
    let mut sharpness_map = vec![4u8; nblocks]; // default 4
    let num_candidates = candidates.len();
    let num_contexts = num_candidates * num_candidates; // top * left contexts
    let mut histo = vec![vec![0u32; num_candidates]; num_contexts];
    // SA-C dump: save Pass1 sharpness before Pass2 overwrites it.
    #[cfg(feature = "__env_var_diagnostics")]
    let dump_path = std::env::var("JXL_SA_C_EPF_DUMP").ok();
    #[cfg(not(feature = "__env_var_diagnostics"))]
    let dump_path: Option<alloc::string::String> = None;
    let mut pass1_map: Vec<u8> = vec![4u8; nblocks];

    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            let block_idx = by * xsize_blocks + bx;

            // Get top and left neighbor info.
            // libjxl reads the error AT THE CURRENT BLOCK (by, bx) using the
            // NEIGHBOR's chosen sharpness as a context selector — not the
            // neighbor's own block-position error. See
            // `lib/jxl/enc_heuristics.cc:954-957`:
            //   float top_error  = error_images[top_val ].Row(by)[bx];
            //   float left_error = error_images[left_val].Row(by)[bx];
            // We were previously reading `error_maps[top_ci][top_idx]` (i.e.
            // the neighbor's POSITION error). Fixed to read at `block_idx`
            // (current block's position) so the downstream comparison
            // `best_err < min(top_err, left_err)` is apples-to-apples per
            // libjxl semantics. (#53, W44-2 F7.1.)
            let (top_val, top_err) = if by > 0 {
                let top_s = sharpness_map[(by - 1) * xsize_blocks + bx];
                let top_ci = candidates.iter().position(|&c| c == top_s).unwrap_or(0);
                (top_ci, error_maps[top_ci][block_idx])
            } else {
                (0, f32::MAX)
            };

            let (left_val, left_err) = if bx > 0 {
                let left_s = sharpness_map[by * xsize_blocks + bx - 1];
                let left_ci = candidates.iter().position(|&c| c == left_s).unwrap_or(0);
                (left_ci, error_maps[left_ci][block_idx])
            } else {
                (0, f32::MAX)
            };

            // Find best candidate for this block
            let mut best_ci = 0;
            let mut best_err = f32::MAX;
            for ci in 0..num_candidates {
                let mut err = error_maps[ci][block_idx];
                if candidates[ci] == 0 {
                    err *= K_FAVOR_NO_SMOOTHING;
                }
                if err < best_err {
                    best_err = err;
                    best_ci = ci;
                }
            }

            // Neighbor preference: if neighbor is better, use neighbor's sharpness
            let selected_ci = if best_err < top_err.min(left_err) {
                best_ci
            } else if top_err < left_err {
                top_val
            } else {
                left_val
            };

            sharpness_map[block_idx] = candidates[selected_ci];
            pass1_map[block_idx] = candidates[selected_ci];

            // Update histogram
            let ctx = candidate_lut[top_val] * num_candidates + candidate_lut[left_val];
            if ctx < num_contexts {
                histo[ctx][selected_ci] += 1;
            }
        }
    }

    // Pass 2: Context-based re-weighting
    let clamped_d = params.distance.clamp(0.5, 10.0);
    let c3base: f32 = 0.980_172;
    let c3clamp: f32 = 0.859_703_4;
    let c3 = c3clamp.max(jxl_simd::fast_powf(c3base, clamped_d));
    let c5: f32 = 0.108_769_04;

    // Compute totals per context (integer, matching libjxl's size_t)
    let mut totals = vec![1usize; num_contexts]; // init to 1 matching libjxl
    for ctx in 0..num_contexts {
        for &count in &histo[ctx][..num_candidates] {
            totals[ctx] += count as usize;
        }
    }

    // Compute multipliers
    // NOTE: libjxl uses size_t/size_t (integer division) for ctx_histo[val]/totals[context].
    // For count < total, integer division yields 0, so log1p(0)=0 and mul=1.0.
    // This makes the entropy-based refinement effectively a no-op for most contexts —
    // only the c3 bias for sharpness=0 has real effect. We match this exactly.
    let mut muls = vec![vec![1.0f32; num_candidates]; num_contexts];
    for ctx in 0..num_contexts {
        for ci in 0..num_candidates {
            let count = histo[ctx][ci] as usize;
            // Integer division to match libjxl's size_t / size_t
            let ratio = count / totals[ctx];
            let mut mul = 1.0 / (1.0 + c5 * (1.0 + ratio as f32).ln() / clamped_d);
            if candidates[ci] == 0 {
                mul *= c3;
            }
            muls[ctx][ci] = mul;
        }
    }

    // Re-scan all blocks with context multipliers
    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            let block_idx = by * xsize_blocks + bx;

            let top_ci = if by > 0 {
                let top_s = sharpness_map[(by - 1) * xsize_blocks + bx];
                candidates.iter().position(|&c| c == top_s).unwrap_or(0)
            } else {
                0
            };

            let left_ci = if bx > 0 {
                let left_s = sharpness_map[by * xsize_blocks + bx - 1];
                candidates.iter().position(|&c| c == left_s).unwrap_or(0)
            } else {
                0
            };

            let ctx = candidate_lut[top_ci] * num_candidates + candidate_lut[left_ci];

            let mut best_ci = 0;
            let mut best_err = f32::MAX;
            for ci in 0..num_candidates {
                let err = error_maps[ci][block_idx] * muls[ctx.min(num_contexts - 1)][ci];
                if err < best_err {
                    best_err = err;
                    best_ci = ci;
                }
            }

            sharpness_map[block_idx] = candidates[best_ci];
        }
    }

    // SA-C dump: emit per-block (bx, by, sharp_pass1, sharp_pass2, sigma_pass1,
    // sigma_pass2, err_c0, err_c1, [err_c2]). Sigma computed via the same
    // formula as compute_inv_sigma_map; positive sign for readability.
    if let Some(path) = dump_path {
        use std::io::Write;
        if let Ok(mut f) = std::fs::File::create(&path) {
            let _ = writeln!(
                f,
                "bx\tby\traw_quant\tmask1x1\tsharp_p1\tsharp_p2\tsigma_p1\tsigma_p2\terr_c0\terr_c1\terr_c2\tcandidate_c0\tcandidate_c1\tcandidate_c2"
            );
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    let idx = by * xsize_blocks + bx;
                    let rq = quant_field[idx] as f32;
                    // libjxl pattern: take mask1x1 sample at pixel (by*8, bx*8) center; use top-left.
                    let mask_y = by * BLOCK_DIM;
                    let mask_x = bx * BLOCK_DIM;
                    let mask_stride = xsize_blocks * BLOCK_DIM;
                    let mask_val = mask1x1
                        .get(mask_y * mask_stride + mask_x)
                        .copied()
                        .unwrap_or(0.0);
                    let s1 = pass1_map[idx].min(7) as usize;
                    let s2 = sharpness_map[idx].min(7) as usize;
                    let sigma_quant = EPF_QUANT_MUL / (params.scale * rq * K_INV_SIGMA_NUM);
                    let sigma_p1 = (sigma_quant * EPF_SHARP_LUT[s1]).abs();
                    let sigma_p2 = (sigma_quant * EPF_SHARP_LUT[s2]).abs();
                    let err_c0 = error_maps[0].get(idx).copied().unwrap_or(f32::NAN);
                    let err_c1 = error_maps
                        .get(1)
                        .and_then(|m| m.get(idx).copied())
                        .unwrap_or(f32::NAN);
                    let err_c2 = error_maps
                        .get(2)
                        .and_then(|m| m.get(idx).copied())
                        .unwrap_or(f32::NAN);
                    let c0 = candidates.first().copied().unwrap_or(255);
                    let c1 = candidates.get(1).copied().unwrap_or(255);
                    let c2 = candidates.get(2).copied().unwrap_or(255);
                    let _ = writeln!(
                        f,
                        "{}\t{}\t{}\t{:.4}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{}",
                        bx,
                        by,
                        rq as u32,
                        mask_val,
                        pass1_map[idx],
                        sharpness_map[idx],
                        sigma_p1,
                        sigma_p2,
                        err_c0,
                        err_c1,
                        err_c2,
                        c0,
                        c1,
                        c2
                    );
                }
            }
            eprintln!(
                "[SA-C dump] wrote {} blocks ({}x{}) to {}",
                nblocks, xsize_blocks, ysize_blocks, path
            );
        } else {
            eprintln!("[SA-C dump] failed to open {}", path);
        }
    }

    Ok(sharpness_map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_uses_first_transform_quantizer_and_each_blocks_sharpness() {
        let strategies =
            AcStrategyMap::force_strategy(2, 2, super::super::ac_strategy::RAW_STRATEGY_DCT16X8);
        let sharpness = [4, 5, 6, 7];
        let actual = compute_inv_sigma_map(&[2, 3, 200, 17], &sharpness, 1.0, 2, 2, &strategies);
        let expected = compute_inv_sigma_map(
            &[2, 3, 2, 3],
            &sharpness,
            1.0,
            2,
            2,
            &AcStrategyMap::new_dct8(2, 2),
        );
        assert_eq!(actual, expected);
        assert_ne!(
            actual[0], actual[2],
            "each covered block retains its own sharpness"
        );
    }

    #[test]
    fn epf_padding_matches_decoder_mirroring() {
        for (width, coordinates) in [
            (1, vec![0, 0, 0, 0, 0, 0, 0]),
            (2, vec![1, 1, 0, 0, 1, 1, 0, 0]),
            (4, vec![2, 1, 0, 0, 1, 2, 3, 3, 2, 1]),
        ] {
            let plane: Vec<f32> = (0..width * width).map(|v| v as f32).collect();
            let side = width + 6;
            let mut padded = vec![f32::NAN; side * side];
            pad_plane_into(&plane, width, width, 3, &mut padded);
            for (y, &source_y) in coordinates.iter().enumerate() {
                for (x, &source_x) in coordinates.iter().enumerate() {
                    assert_eq!(
                        padded[y * side + x],
                        plane[source_y * width + source_x],
                        "width={width}, ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn epf_visible_pixels_ignore_transform_padding() {
        // Independent port of libjxl v0.12 image_ops.h::Mirror. Its render
        // pipeline mirrors the visible image before running each SIMD stage.
        // Compare padding through the same kernel: stage_epf.cc uses MulAdd
        // and target-dependent reciprocal arithmetic, so scalar bit identity
        // is not the image-edge contract. SIMD accuracy has separate tests.
        fn reference_padding(
            plane: &[f32],
            stride: usize,
            padded_height: usize,
            visible: (usize, usize),
            pad: usize,
        ) -> Vec<f32> {
            fn mirror(mut x: isize, size: usize) -> usize {
                let size = size as isize;
                while x < 0 || x >= size {
                    if x < 0 {
                        x = -x - 1;
                    } else {
                        x = 2 * size - 1 - x;
                    }
                }
                x as usize
            }
            let out_stride = stride + 2 * pad;
            (0..out_stride * (padded_height + 2 * pad))
                .map(|i| {
                    let x = mirror((i % out_stride) as isize - pad as isize, visible.0);
                    let y = mirror((i / out_stride) as isize - pad as isize, visible.1);
                    plane[y * stride + x]
                })
                .collect()
        }
        type EpfKernel = fn(
            &[f32],
            &[f32],
            &[f32],
            &mut [f32],
            &mut [f32],
            &mut [f32],
            &[f32],
            usize,
            usize,
            usize,
            usize,
            usize,
            f32,
            f32,
        );
        for (width, height) in [(1usize, 1usize), (9, 11), (17, 13), (259, 133)] {
            let stride = width.div_ceil(8) * 8;
            let padded_height = height.div_ceil(8) * 8;
            let tight: [Vec<f32>; 3] = core::array::from_fn(|c| {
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
            let qf = vec![10; stride / 8 * (padded_height / 8)];
            let sharpness = vec![4; qf.len()];
            for steps in 1..=3 {
                let mut expected = strided.clone();
                let mut actual = strided.clone();
                // Invoke kernels directly, bypassing production padding and
                // strip scheduling. Keep block-aligned storage on both sides
                // so that every visible pixel uses the same SIMD lane.
                let sigma = compute_inv_sigma_map(
                    &qf,
                    &sharpness,
                    1.0,
                    stride / 8,
                    padded_height / 8,
                    &AcStrategyMap::new_dct8(stride / 8, padded_height / 8),
                );
                if steps == 3 {
                    let padded = core::array::from_fn(|c| {
                        reference_padding(&expected[c], stride, padded_height, (width, height), 3)
                    });
                    expected = epf_step0(
                        &padded,
                        &sigma,
                        stride / 8,
                        stride,
                        padded_height,
                        stride + 6,
                        3,
                        None,
                    )
                    .unwrap();
                }
                for (pad, scale, kernel) in [
                    (2, 1.65, jxl_simd::epf_step1 as EpfKernel),
                    (
                        1,
                        EPF_PASS2_SIGMA_SCALE * 1.65,
                        jxl_simd::epf_step2 as EpfKernel,
                    ),
                ] {
                    if pad == 1 && steps == 1 {
                        continue;
                    }
                    let input: [Vec<f32>; 3] = core::array::from_fn(|c| {
                        reference_padding(&expected[c], stride, padded_height, (width, height), pad)
                    });
                    let [x, y, b] = &mut expected;
                    kernel(
                        &input[0],
                        &input[1],
                        &input[2],
                        x,
                        y,
                        b,
                        &sigma,
                        stride / 8,
                        stride,
                        padded_height,
                        stride + 2 * pad,
                        pad,
                        scale,
                        EPF_BORDER_SAD_MUL,
                    );
                }
                apply_epf(
                    &mut actual,
                    &qf,
                    &sharpness,
                    1.0,
                    steps,
                    stride / 8,
                    padded_height / 8,
                    stride,
                    padded_height,
                    &AcStrategyMap::new_dct8(stride / 8, padded_height / 8),
                    (width, height),
                    None,
                )
                .unwrap();
                for c in 0..3 {
                    for y in 0..height {
                        for x in 0..width {
                            assert_eq!(
                                actual[c][y * stride + x].to_bits(),
                                expected[c][y * stride + x].to_bits(),
                                "{width}x{height} EPF{steps} channel {c}, ({x},{y})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// EPF on constant input should produce constant output.
    #[test]
    fn test_epf_constant_passthrough() {
        let w = 16;
        let h = 16;
        let val = 0.5f32;
        let mut planes = [vec![val; w * h], vec![val; w * h], vec![val; w * h]];

        let xsize_blocks = w / BLOCK_DIM;
        let ysize_blocks = h / BLOCK_DIM;
        let quant_field = vec![10u8; xsize_blocks * ysize_blocks];
        let sharpness_map = vec![4u8; xsize_blocks * ysize_blocks];

        apply_epf(
            &mut planes,
            &quant_field,
            &sharpness_map,
            1.0,
            3, // all 3 steps
            xsize_blocks,
            ysize_blocks,
            w,
            h,
            &AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks),
            (w, h),
            None,
        )
        .unwrap();

        // Constant input -> constant output
        for (c, plane) in planes.iter().enumerate() {
            for (i, &v) in plane.iter().enumerate() {
                let err = (v - val).abs();
                assert!(
                    err < 1e-5,
                    "EPF constant: c={} i={} got {} expected {}",
                    c,
                    i,
                    v,
                    val
                );
            }
        }
    }

    /// EPF with sharpness=0 should have no effect (sigma=0 -> skip).
    #[test]
    fn test_epf_sharpness_zero_noop() {
        let w = 16;
        let h = 16;
        let mut planes: [Vec<f32>; 3] =
            core::array::from_fn(|c| (0..w * h).map(|i| i as f32 * 0.01 + c as f32).collect());

        let original = planes.clone();

        let xsize_blocks = w / BLOCK_DIM;
        let ysize_blocks = h / BLOCK_DIM;
        let quant_field = vec![10u8; xsize_blocks * ysize_blocks];
        let sharpness_map = vec![0u8; xsize_blocks * ysize_blocks]; // sharpness=0

        apply_epf(
            &mut planes,
            &quant_field,
            &sharpness_map,
            1.0,
            2,
            xsize_blocks,
            ysize_blocks,
            w,
            h,
            &AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks),
            (w, h),
            None,
        )
        .unwrap();

        // sharpness=0 -> sharp_lut[0]=0 -> sigma=0 -> inv_sigma=0 -> no filtering
        for c in 0..3 {
            for i in 0..w * h {
                assert_eq!(
                    planes[c][i], original[c][i],
                    "EPF with sharpness=0 should be noop: c={} i={}",
                    c, i
                );
            }
        }
    }

    /// EPF should smooth high-frequency noise while preserving the mean.
    #[test]
    fn test_epf_smoothing() {
        let w = 16;
        let h = 16;

        // Create a plane with a constant base + random noise
        let base = 0.5f32;
        let mut planes = [vec![base; w * h], vec![base; w * h], vec![base; w * h]];

        // Add alternating noise to Y channel
        for py in 0..h {
            for px in 0..w {
                if (px + py) % 2 == 0 {
                    planes[1][py * w + px] += 0.01;
                } else {
                    planes[1][py * w + px] -= 0.01;
                }
            }
        }

        let original_mean: f32 = planes[1].iter().sum::<f32>() / (w * h) as f32;

        let xsize_blocks = w / BLOCK_DIM;
        let ysize_blocks = h / BLOCK_DIM;
        let quant_field = vec![5u8; xsize_blocks * ysize_blocks];
        let sharpness_map = vec![7u8; xsize_blocks * ysize_blocks]; // max sharpness

        apply_epf(
            &mut planes,
            &quant_field,
            &sharpness_map,
            1.0,
            2,
            xsize_blocks,
            ysize_blocks,
            w,
            h,
            &AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks),
            (w, h),
            None,
        )
        .unwrap();

        // Mean should be approximately preserved
        let filtered_mean: f32 = planes[1].iter().sum::<f32>() / (w * h) as f32;
        let mean_err = (original_mean - filtered_mean).abs();
        assert!(
            mean_err < 0.01,
            "EPF should preserve mean: orig={}, filtered={}, err={}",
            original_mean,
            filtered_mean,
            mean_err
        );

        // Variance should decrease (smoothing)
        let original_var: f32 = planes[1]
            .iter()
            .map(|&v| (v - filtered_mean).powi(2))
            .sum::<f32>()
            / (w * h) as f32;
        // The original had alternating +-0.01, so variance ~ 0.0001
        // After filtering, variance should be less
        assert!(
            original_var < 0.0001,
            "EPF should reduce variance: var={}",
            original_var
        );
    }

    /// EPF with epf_iters=0 should be a no-op.
    #[test]
    fn test_epf_iters_zero() {
        let w = 16;
        let h = 16;
        let mut planes: [Vec<f32>; 3] =
            core::array::from_fn(|c| (0..w * h).map(|i| i as f32 * 0.01 + c as f32).collect());

        let original = planes.clone();

        let xsize_blocks = w / BLOCK_DIM;
        let ysize_blocks = h / BLOCK_DIM;
        let quant_field = vec![10u8; xsize_blocks * ysize_blocks];
        let sharpness_map = vec![4u8; xsize_blocks * ysize_blocks];

        apply_epf(
            &mut planes,
            &quant_field,
            &sharpness_map,
            1.0,
            0, // no filtering
            xsize_blocks,
            ysize_blocks,
            w,
            h,
            &AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks),
            (w, h),
            None,
        )
        .unwrap();

        for c in 0..3 {
            for i in 0..w * h {
                assert_eq!(
                    planes[c][i], original[c][i],
                    "EPF iters=0 should be noop: c={} i={}",
                    c, i
                );
            }
        }
    }

    /// `uniform_default_sharpness_map` produces a map of the right
    /// shape filled with [`EPF_DEFAULT_SHARPNESS`].
    #[test]
    fn test_uniform_default_sharpness_map_shape() {
        let m = uniform_default_sharpness_map(7, 5);
        assert_eq!(m.len(), 7 * 5);
        for &v in &m {
            assert_eq!(v, EPF_DEFAULT_SHARPNESS);
        }
        // Empty edge case.
        let z = uniform_default_sharpness_map(0, 0);
        assert!(z.is_empty());
    }

    /// `mask1x1_mean` matches a straightforward mean on a known
    /// vector.
    #[test]
    fn test_mask1x1_mean_basic() {
        assert_eq!(mask1x1_mean(&[]), 0.0);
        assert!((mask1x1_mean(&[1.0, 2.0, 3.0, 4.0]) - 2.5).abs() < 1e-6);
        // 100-valued uniform (saturated mask) → 100.
        let smooth: Vec<f32> = vec![100.0; 1024];
        assert!((mask1x1_mean(&smooth) - 100.0).abs() < 1e-3);
        // Mixed: half saturated, half low.
        let mixed: Vec<f32> = (0..2048)
            .map(|i| if i < 1024 { 100.0 } else { 2.0 })
            .collect();
        assert!((mask1x1_mean(&mixed) - 51.0).abs() < 1e-3);
    }

    /// `mask1x1_is_smooth_enough_to_skip_sharpness` flips at the
    /// documented threshold.
    #[test]
    fn test_mask1x1_is_smooth_enough_predicate() {
        // Saturated mask = flat content → skip the per-block search.
        let smooth: Vec<f32> = vec![100.0; 1024];
        assert!(mask1x1_is_smooth_enough_to_skip_sharpness(&smooth));
        // Heavily textured content → mask ~3-10 → run the search.
        let textured: Vec<f32> = vec![5.0; 1024];
        assert!(!mask1x1_is_smooth_enough_to_skip_sharpness(&textured));
        // Right at the threshold.
        let at_threshold: Vec<f32> = vec![EPF_AUTO_SMOOTH_MASK_THRESHOLD; 1024];
        assert!(mask1x1_is_smooth_enough_to_skip_sharpness(&at_threshold));
        let just_below: Vec<f32> = vec![EPF_AUTO_SMOOTH_MASK_THRESHOLD - 0.1; 1024];
        assert!(!mask1x1_is_smooth_enough_to_skip_sharpness(&just_below));
    }

    #[test]
    fn apply_epf_with_sigma_banded_matches_full_frame_bit_exact() {
        // Tall non-mod-8 image (`vis = 37x603`, `padded = 40x608 > EPF_BAND_H = 512`)
        // forces 2 bands AND non-mod-8 bottom reflection across all 3 EPF steps.
        let (vis_w, vis_h) = (37usize, 603usize);
        let (w, h) = (40usize, 608usize);
        let xb = w / BLOCK_DIM;
        let yb = h / BLOCK_DIM;
        let n = w * h;

        let mut init_planes: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; n]);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                init_planes[0][i] = 0.03 * ((x as f32 * 0.41 + y as f32 * 0.17).sin());
                init_planes[1][i] = 0.40
                    + 0.25 * ((x as f32 * 0.29 - y as f32 * 0.13).cos())
                    + 0.05 * (((x ^ y) & 7) as f32 - 3.5);
                init_planes[2][i] = 0.35 + 0.15 * ((x as f32 * 0.19 + y as f32 * 0.23).sin());
            }
        }
        let qf: Vec<u8> = (0..xb * yb).map(|i| 4 + ((i * 7) % 15) as u8).collect();
        let sharp: Vec<u8> = (0..xb * yb).map(|i| ((i * 3) % 8) as u8).collect();
        let acs = AcStrategyMap::new_dct8(xb, yb);
        let sp = EpfSigmaParams::default();
        let quant_scale = 0.08f32;
        let inv_sigma =
            compute_inv_sigma_map_with_sigma(&qf, &sharp, quant_scale, xb, yb, &acs, Some(sp));

        for epf_iters in [1u32, 2u32, 3u32] {
            let mut ref_planes = init_planes.clone();
            if epf_iters >= 3 {
                let pad = 3;
                let in_stride = w + 2 * pad;
                let padded: [Vec<f32>; 3] = core::array::from_fn(|c| {
                    pad_visible_plane(&ref_planes[c], w, h, pad, (vis_w, vis_h))
                });
                ref_planes = epf_step0_with_sigma(
                    &padded,
                    &inv_sigma,
                    xb,
                    w,
                    h,
                    in_stride,
                    pad,
                    None,
                    Some(sp),
                )
                .unwrap();
            }
            if epf_iters >= 1 {
                let pad = 2;
                let in_stride = w + 2 * pad;
                let px = pad_visible_plane(&ref_planes[0], w, h, pad, (vis_w, vis_h));
                let py = pad_visible_plane(&ref_planes[1], w, h, pad, (vis_w, vis_h));
                let pb = pad_visible_plane(&ref_planes[2], w, h, pad, (vis_w, vis_h));
                let mut ox = vec![0.0f32; n];
                let mut oy = vec![0.0f32; n];
                let mut ob = vec![0.0f32; n];
                epf_simd_strip_parallel(
                    jxl_simd::epf_step1,
                    &px,
                    &py,
                    &pb,
                    &mut ox,
                    &mut oy,
                    &mut ob,
                    &inv_sigma,
                    xb,
                    w,
                    h,
                    in_stride,
                    pad,
                    1.65,
                    sp.border_sad_mul,
                );
                ref_planes = [ox, oy, ob];
            }
            if epf_iters >= 2 {
                let pad = 1;
                let in_stride = w + 2 * pad;
                let px = pad_visible_plane(&ref_planes[0], w, h, pad, (vis_w, vis_h));
                let py = pad_visible_plane(&ref_planes[1], w, h, pad, (vis_w, vis_h));
                let pb = pad_visible_plane(&ref_planes[2], w, h, pad, (vis_w, vis_h));
                let mut ox = vec![0.0f32; n];
                let mut oy = vec![0.0f32; n];
                let mut ob = vec![0.0f32; n];
                epf_simd_strip_parallel(
                    jxl_simd::epf_step2,
                    &px,
                    &py,
                    &pb,
                    &mut ox,
                    &mut oy,
                    &mut ob,
                    &inv_sigma,
                    xb,
                    w,
                    h,
                    in_stride,
                    pad,
                    sp.pass2_sigma_scale * 1.65,
                    sp.border_sad_mul,
                );
                ref_planes = [ox, oy, ob];
            }

            let mut banded_planes = init_planes.clone();
            apply_epf_with_sigma(
                &mut banded_planes,
                &qf,
                &sharp,
                quant_scale,
                epf_iters,
                xb,
                yb,
                w,
                h,
                &acs,
                (vis_w, vis_h),
                None,
                Some(sp),
            )
            .unwrap();

            for c in 0..3 {
                for i in 0..n {
                    assert_eq!(
                        banded_planes[c][i].to_bits(),
                        ref_planes[c][i].to_bits(),
                        "epf_iters={epf_iters} c={c} i={i}: banded={} ref={}",
                        banded_planes[c][i],
                        ref_planes[c][i]
                    );
                }
            }
        }
    }
}
