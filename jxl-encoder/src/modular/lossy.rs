// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Lossy Modular encoder (`LossyConfig::with_modular(true)` / `cjxl -m 1`).
//!
//! Provides two lossy modular engines controlled by `LossyConfig::with_modular_squeeze`:
//!
//! 1. **XYB Haar Squeeze + Subband Deadzone + Modular EPF + XYB Patches** (default
//!    for images with area `> 144` pixels, all float/HDR inputs, and
//!    `modular_squeeze = Some(true)`):
//!    - Converts linear RGB -> XYB (`xyb_encoded = true`), preserving Display P3,
//!      BT.2020, PQ/HLG HDR, and ICC metadata.
//!    - Uses fast content analysis (`Photo`, `ScreenUiText`, `FlatVectorArt`,
//!      `Hybrid`) to tune deadzone thresholds, per-group UI/photo deadzones,
//!      XYB patch dictionary extraction, LZ77 gating, and Modular EPF strength.
//!    - Applies SIMD Haar Squeeze (`jxl-encoder-simd`) + per-subband quantizers,
//!      parallel per-box MA-tree learning with cross-channel reference properties
//!      and homogeneous multi-predictor selection, and parallel section encoding
//!      across `LfGlobal`, `LfGroups`, and `PassGroups`.
//!
//! 2. **Closed-Loop Predictive Quantization** (default for tiny integer images
//!    with area `<= 144` pixels, or explicitly selected via
//!    `modular_squeeze = Some(false)` on integer pixel layouts):
//!    - Operates in native RGB/Gray (`xyb_encoded = false`) with lossless YCoCg RCT.
//!    - Quantizes in raster order using reconstructed neighbors
//!      (`pred = Gradient(recon_neighbors)`, `recon = pred + k * q`) so error
//!      does not drift across scanlines.

use super::channel::{Channel, ModularImage};
use super::encode::{write_rct_transform, write_squeeze_transform, write_tree, write_wp_header};
use super::lossy_tree::{LossySection, build_lossy_multiplier_tree, collect_lossy_section_tokens};
use super::predictor::{Predictor, WeightedPredictorParams, clamped_gradient};
use super::rct::RctType;
use super::squeeze::{SqueezeParams, apply_squeeze_stop, default_squeeze_params_for_groups_dims};
use crate::bit_writer::BitWriter;
use crate::entropy_coding::ans::ANSHistogramStrategy;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_coarse_stop,
    build_entropy_code_ans_from_token_groups_with_strategy_stop, write_entropy_code_ans,
    write_tokens_ans_stop,
};
use crate::entropy_coding::lz77::{Lz77Method, Lz77Params, apply_lz77_stop, write_lz77_header};
use crate::entropy_coding::token::Token as AnsToken;
use crate::error::{Error, Result};
use crate::headers::color_encoding::{ColorEncoding, ColorSpace, TransferFunction};
use crate::headers::extra_channels::ExtraChannelInfo;
use crate::headers::file_header::{BitDepth, FileHeader};
use crate::headers::frame_header::{BlendMode, Encoding, FrameHeader, FrameType, PATCHES_FLAG};
use crate::vardct::patches::PatchesData;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

/// Spec stream id offset for PassGroups (`Global + 3*LfGroups + 17 quant tables`).
const NUM_QUANT_TABLES: usize = 17;

/// XYB integer scaling factors `[X, Y, B]` (exact powers of 2 in F16!).
/// Matches libjxl `enc_modular.cc:755`: `dc_quant = [1/65536, 1/4096, 1/4096]`.
const XYB_ENC_FACTORS: [f32; 3] = [65536.0, 4096.0, 4096.0];

/// Base XYB subband quantization table `[component][shift]`.
/// Component 0 = Y, 1 = X, 2 = B-Y.
/// Calibrated perceptually: finer low/mid-frequency bands, slightly cleaner HF chroma.
const SQUEEZE_XYB_QTABLE: [[f32; 16]; 3] = [
    // Y
    [
        163.84, 81.92, 40.96, 20.48, 10.24, 5.12, 2.56, 1.28, 0.64, 0.32, 0.16, 0.08, 0.04, 0.02,
        0.01, 0.005,
    ],
    // X
    [
        1024.0, 512.0, 256.0, 128.0, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5,
    ],
    // B-Y
    [
        2048.0, 1024.0, 512.0, 256.0, 128.0, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.5, 0.5,
        0.5,
    ],
];

/// Content classification driving automatic Squeeze vs Closed-Loop routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LossyModularClass {
    Photo,
    ScreenUiText,
    FlatVectorArt,
    Hybrid,
}

/// Fast physical content summary computed in `< 0.5 ms` on source pixels.
#[derive(Debug, Clone)]
pub(crate) struct ContentAnalysis {
    pub class: LossyModularClass,
    pub group_is_ui: Vec<bool>,
    pub has_text_edges: bool,
}

/// Maximum rounded XYB integer magnitude before Squeeze (`2^25`), ensuring
/// `B - Y` stays within `±2^26` and multi-level Haar Squeeze stays well inside
/// `|v| < 2^28` without integer overflow even on extreme HDR floats.
const MAX_XYB_QUANT_I32: f32 = (1i32 << 25) as f32;

#[inline(always)]
fn round_clamp_xyb_i32(v: f32) -> i32 {
    let c = v.clamp(-MAX_XYB_QUANT_I32, MAX_XYB_QUANT_I32);
    if c < 0.0 {
        (c - 0.5) as i32
    } else {
        (c + 0.5) as i32
    }
}

/// Returns `true` if any sample in `ch` falls outside the signed 16-bit range.
#[inline]
fn channel_exceeds_i16(ch: &Channel) -> bool {
    ch.data()
        .iter()
        .any(|&v| v < i16::MIN as i32 || v > i16::MAX as i32)
}

/// Analyze raw 8-bit pixel data to classify content and identify
/// UI/text `group_dim × group_dim` tiles for hybrid per-group deadzones.
pub(crate) fn analyze_content_u8(
    pixels: &[u8],
    w: usize,
    h: usize,
    bpp: usize,
    is_gray: bool,
    group_dim: usize,
    stop: Option<&dyn enough::Stop>,
) -> Result<ContentAnalysis> {
    let num_groups_x = w.div_ceil(group_dim);
    let num_groups_y = h.div_ceil(group_dim);
    let num_groups = num_groups_x * num_groups_y;

    if w < 4 || h < 4 || pixels.len() < w * h * bpp {
        return Ok(ContentAnalysis {
            class: LossyModularClass::Photo,
            group_is_ui: vec![false; num_groups],
            has_text_edges: false,
        });
    }

    let c_len = if is_gray { 1 } else { 3.min(bpp) };
    // Subsample stride so even 4K images finish in < 0.3 ms.
    let step = if w * h > 1_000_000 {
        4
    } else if w * h > 250_000 {
        2
    } else {
        1
    };

    let mut exact_flat = 0u64;
    let mut sharp_adj_flat = 0u64;
    let mut pair_total = 0u64;

    let mut grp_flat = vec![0u32; num_groups];
    let mut grp_total = vec![0u32; num_groups];

    let luma_at = |off: usize| -> i32 {
        if is_gray {
            pixels[off] as i32
        } else {
            (pixels[off] as i32 + 2 * pixels[off + 1] as i32 + pixels[off + 2] as i32) >> 2
        }
    };

    let mut y = 0usize;
    let mut row_iter = 0usize;
    while y < h {
        if row_iter & 63 == 0 {
            crate::error::check_stop(stop)?;
        }
        row_iter += 1;
        let row_off = y * w * bpp;
        let gy = y / group_dim;
        let mut x = 1usize;
        while x < w {
            let cur = row_off + x * bpp;
            let prev = cur - bpp;
            let same = (0..c_len).all(|c| pixels[cur + c] == pixels[prev + c]);
            let gidx = gy * num_groups_x + (x / group_dim);
            grp_total[gidx] += 1;
            pair_total += 1;
            if same {
                exact_flat += 1;
                grp_flat[gidx] += 1;
            } else if x >= 2 {
                let prev2 = prev - bpp;
                let prev_same = (0..c_len).all(|c| pixels[prev + c] == pixels[prev2 + c]);
                if prev_same && (luma_at(cur) - luma_at(prev)).abs() >= 24 {
                    sharp_adj_flat += 1;
                }
            }
            x += step;
        }
        y += step;
    }

    // Check 8x8 flat blocks (strided over blocks for speed).
    let bw = w / 8;
    let bh = h / 8;
    let bstep = if bw * bh > 8192 { 2 } else { 1 };
    let mut flat_blocks = 0u64;
    let mut total_blocks = 0u64;
    let mut grp_flat_blk = vec![0u32; num_groups];
    let mut grp_tot_blk = vec![0u32; num_groups];

    let mut by = 0usize;
    let mut blk_row_iter = 0usize;
    while by < bh {
        if blk_row_iter & 31 == 0 {
            crate::error::check_stop(stop)?;
        }
        blk_row_iter += 1;
        let py0 = by * 8;
        let gy = py0 / group_dim;
        let mut bx = 0usize;
        while bx < bw {
            let px0 = bx * 8;
            let gidx = gy * num_groups_x + (px0 / group_dim);
            // Sample 16 points inside the 8x8 block (2x2 stride).
            let mut sum = 0i32;
            let mut sum_sq = 0i64;
            for dy in (0..8).step_by(2) {
                let row = (py0 + dy) * w * bpp;
                for dx in (0..8).step_by(2) {
                    let lv = luma_at(row + (px0 + dx) * bpp);
                    sum += lv;
                    sum_sq += (lv as i64) * (lv as i64);
                }
            }
            let mean_sq_16 = (sum as i64 * sum as i64) / 16;
            let var16 = sum_sq - mean_sq_16; // 16 * variance
            total_blocks += 1;
            grp_tot_blk[gidx] += 1;
            if var16 <= 64 {
                // variance <= 4.0
                flat_blocks += 1;
                grp_flat_blk[gidx] += 1;
            }
            bx += bstep;
        }
        by += bstep;
    }

    let exact_flat_ratio = exact_flat as f32 / pair_total.max(1) as f32;
    let flat_block_ratio = flat_blocks as f32 / total_blocks.max(1) as f32;
    let sharp_edge_ratio = sharp_adj_flat as f32 / pair_total.max(1) as f32;

    let mut group_is_ui = vec![false; num_groups];
    let mut ui_group_count = 0usize;
    for g in 0..num_groups {
        let gf = grp_flat[g] as f32 / grp_total[g].max(1) as f32;
        let gb = grp_flat_blk[g] as f32 / grp_tot_blk[g].max(1) as f32;
        if gf >= 0.30 && gb >= 0.35 {
            group_is_ui[g] = true;
            ui_group_count += 1;
        }
    }

    // Bounded unique-color probe only when image looks very flat (avoids overhead on photos).
    let unique_colors_capped = if !is_gray && exact_flat_ratio >= 0.45 && w * h <= 4_500_000 {
        let mut seen = hashbrown::HashSet::with_capacity(512);
        let mut exceeded = false;
        'outer: for py in 0..h {
            let row = py * w * bpp;
            for px in 0..w {
                let o = row + px * bpp;
                let key = ((pixels[o] as u32) << 16)
                    | ((pixels[o + 1] as u32) << 8)
                    | (pixels[o + 2] as u32);
                seen.insert(key);
                if seen.len() > 256 {
                    exceeded = true;
                    break 'outer;
                }
            }
        }
        if exceeded { None } else { Some(seen.len()) }
    } else {
        None
    };

    let ui_frac = ui_group_count as f32 / num_groups.max(1) as f32;
    let class = if unique_colors_capped.is_some_and(|u| u <= 256)
        || (exact_flat_ratio >= 0.55 && flat_block_ratio >= 0.65 && sharp_edge_ratio < 0.002)
    {
        LossyModularClass::FlatVectorArt
    } else if (flat_block_ratio >= 0.42 && exact_flat_ratio >= 0.32)
        || (flat_block_ratio >= 0.32 && exact_flat_ratio >= 0.25 && sharp_edge_ratio >= 0.015)
    {
        // Check if it's actually a Hybrid (has substantial photo groups alongside UI groups)
        if num_groups >= 4 && (0.15..=0.72).contains(&ui_frac) && exact_flat_ratio < 0.62 {
            LossyModularClass::Hybrid
        } else {
            LossyModularClass::ScreenUiText
        }
    } else if (num_groups >= 4 && ui_frac >= 0.12)
        || (flat_block_ratio >= 0.18 && exact_flat_ratio >= 0.12)
    {
        LossyModularClass::Hybrid
    } else {
        LossyModularClass::Photo
    };

    Ok(ContentAnalysis {
        class,
        group_is_ui,
        has_text_edges: sharp_edge_ratio >= 0.0018,
    })
}

/// Resolved request parameters passed into the lossy modular encoder.
pub(crate) struct LossyModularRequest<'a> {
    pub width: usize,
    pub height: usize,
    pub distance: f32,
    pub effort: u8,
    pub modular_squeeze: Option<bool>,
    pub group_size_shift: Option<u8>,
    pub alpha_distance: Option<f32>,
    pub epf_level: i32,
    pub patches_override: Option<bool>,
    pub lz77_override: Option<bool>,
    pub lz77_method: Lz77Method,
    pub is_grayscale: bool,
    pub bit_depth: u32,
    pub float_sample: bool,
    pub exponent_bits: u32,
    /// Original input float bit depth `(float_sample, bits_per_sample, exponent_bits)`
    /// when caller supplied float pixels (`Some` for f16/f32 layouts, `None` for integer).
    pub source_bit_depth: Option<(bool, u32, u32)>,
    pub color_encoding: ColorEncoding,
    pub icc_profile: Option<&'a [u8]>,
    pub orientation: crate::headers::file_header::Orientation,
    pub intensity_target: f32,
    pub min_nits: f32,
    pub relative_to_max_display: bool,
    pub linear_below: f32,
    pub intrinsic_size: Option<(u32, u32)>,
    pub extra_channel_infos: Vec<ExtraChannelInfo>,
    pub content_hint: Option<crate::effort::ImageContentClass>,
    pub budget: Option<&'a Arc<crate::budget::MemoryBudget>>,
    pub stop: Option<&'a dyn enough::Stop>,
}

/// Choose modular `group_size_shift` (`0=128, 1=256, 2=512, 3=1024`).
pub(crate) fn resolve_group_size_shift(w: usize, h: usize, explicit: Option<u8>) -> u32 {
    if let Some(s) = explicit {
        return (s.min(3)) as u32;
    }
    if w <= 128 && h <= 128 {
        0
    } else if w <= 256 && h <= 256 {
        1
    } else if w <= 400 && h <= 400 {
        2
    } else {
        1
    }
}

/// Input pixel source for XYB Squeeze encoding: either pre-linearized f32 RGB
/// (for 16-bit, float, HDR, Display P3/custom gamma, Gray, CMYK) or packed sRGB
/// `u8` directly (skips allocating a full-image `3 * 4 * w * h` f32 buffer!).
pub(crate) enum SqueezeRgbInput<'a> {
    LinearF32(&'a [f32]),
    SrgbU8 {
        data: &'a [u8],
        bpp: usize,
        bgr: bool,
    },
}

/// Compute per-subband XYB quantizer and deadzone ratio `(q, dz_ratio)` for Squeeze.
///
/// Monotonic across `distance ∈ [0.05, 25.0]`, adapting deadzone & luma weighting
/// to preserve crisp 1px edges on UI/text/vector content while suppressing noisy
/// high-frequency impulses on natural photography.
///
/// Note: on `Hybrid` images, `q` stays uniform across all PassGroups (preventing
/// multiplier-box shattering of the MA-tree skeleton), while `ui_tile` switches
/// the encoder-side deadzone to `0.50` on UI/text tiles for razor-sharp strokes
/// at ZERO extra tree/header cost!
fn compute_squeeze_xyb_quant_and_dz(
    component: usize,
    hshift: u32,
    vshift: u32,
    distance: f32,
    is_base_channel: bool,
    class: LossyModularClass,
    ui_tile: bool,
) -> (i32, f32) {
    let d = distance.max(0.01);
    let base_quantizer = 0.25 * jxl_simd::fast_powf(d, 1.2);
    let shift = ((hshift + vshift) as usize).saturating_sub(1).min(15);

    let mut q_f = base_quantizer * 4.0 * SQUEEZE_XYB_QTABLE[component.min(2)][shift];
    if matches!(class, LossyModularClass::ScreenUiText) {
        if component == 0 {
            q_f *= 1.34;
        } else if component == 1 {
            q_f *= 1.00;
        } else {
            q_f *= 1.02;
        }
    } else if matches!(class, LossyModularClass::FlatVectorArt) {
        if component == 0 {
            q_f *= 1.40;
        } else if component == 1 {
            q_f *= 1.02;
        } else {
            q_f *= 1.04;
        }
    } else {
        // Photo and Hybrid: unified perceptual CSF balance (uniform PassGroup multiplier!).
        if component == 0 {
            q_f *= 1.42;
        } else if component == 1 {
            q_f *= 1.04;
        } else {
            q_f *= 1.06;
        }
    }

    let q = (q_f as i32).max(1);

    // Subband-adaptive deadzone ratio:
    // - Base (DC) channels and ScreenUiText: exact 0.50 (preserves 1px anti-aliased glyphs).
    // - FlatVectorArt & Hybrid UI tiles: gentle HF deadzone (0.58/0.54) removes rendering/paper
    //   grain without softening crisp vector/text borders.
    // - Natural photography detail bands (shift <= 3): balanced perceptual deadzone
    //   eliminates noisy ±1 impulses while preserving micro-texture across all 6 judges.
    let dz = if is_base_channel || q <= 1 || matches!(class, LossyModularClass::ScreenUiText) {
        0.50
    } else if matches!(class, LossyModularClass::FlatVectorArt) || ui_tile {
        match shift {
            0 => {
                if component == 0 {
                    0.58
                } else {
                    0.62
                }
            }
            1 => 0.54,
            _ => 0.50,
        }
    } else {
        match shift {
            0 => {
                if component == 0 {
                    0.66
                } else {
                    0.70
                }
            }
            1 => {
                if component == 0 {
                    0.62
                } else {
                    0.66
                }
            }
            2 => 0.57,
            3 => 0.53,
            _ => 0.50,
        }
    };
    (q, dz)
}

/// Quantize a Squeeze channel in-place with SIMD deadzone quantization.
fn quantize_channel_with_dz(ch: &mut Channel, q: i32, dz_ratio: f32) {
    if q <= 1 {
        return;
    }
    let dz_thresh = ((q as f32 * dz_ratio) as i32).max((q + 1) / 2);
    // Keep non-zero quantization steps centered for unbiased reconstruction:
    // round_add = q / 2 (so |v| >= dz_thresh rounds to nearest multiple of q,
    // and ensure anything >= dz_thresh maps to at least k = 1).
    let round_add = q / 2;
    jxl_simd::quantize_deadzone_i32(ch.data_mut(), q, dz_thresh, round_add);
}

/// Compute extra-channel (e.g. Alpha) quantizer from `alpha_distance` and bit depth.
fn compute_extra_quantizer(
    alpha_distance: Option<f32>,
    bit_depth: u32,
    hshift: u32,
    vshift: u32,
) -> i32 {
    let Some(ad) = alpha_distance else {
        return 1;
    };
    if ad <= 0.0 {
        return 1;
    }
    let maxval = if bit_depth >= 32 {
        65535.0
    } else {
        ((1u64 << bit_depth) - 1) as f32
    };
    let bd_scale = maxval / 255.0;
    let shift = ((hshift + vshift) as usize).saturating_sub(1).min(15);
    if hshift == 0 && vshift == 0 {
        // Non-squeezed alpha: direct pixel-domain step
        let q = (ad * 2.5 * bd_scale).round() as i32;
        q.max(1)
    } else {
        // Squeezed alpha: matches libjxl luma squeeze scale
        let q = 0.25 * ad * bd_scale * 0.35 * 1.1 * SQUEEZE_XYB_QTABLE[0][shift];
        (q as i32).max(1)
    }
}

/// Choose EPF parameters `(epf_iters, epf_sigma_for_modular)` for XYB Squeeze frames.
fn resolve_modular_epf(
    distance: f32,
    epf_level: i32,
    class: LossyModularClass,
    is_xyb_squeeze: bool,
) -> (u32, f32) {
    if !is_xyb_squeeze {
        return (0, 1.0);
    }
    if epf_level >= 0 {
        let iters = (epf_level as u32).min(3);
        let sigma = (distance * 0.85).clamp(0.25, 16.0);
        return (iters, sigma);
    }
    // Auto EPF on XYB Squeeze photos/hybrids: smooths Haar stair-stepping for zero bits!
    // Calibrated to preserve micro-texture on ZA/CV while giving large BA/S2/ZB wins.
    if distance < 1.15
        || matches!(
            class,
            LossyModularClass::ScreenUiText | LossyModularClass::FlatVectorArt
        )
    {
        return (0, 1.0);
    }
    let iters = if matches!(class, LossyModularClass::Hybrid) {
        if distance >= 2.0 { 1 } else { 0 }
    } else if distance >= 3.5 {
        2
    } else {
        1
    };
    let sigma = if matches!(class, LossyModularClass::Hybrid) {
        (distance * 0.45).clamp(0.30, 5.0)
    } else {
        (distance * 0.62).clamp(0.35, 10.0)
    };
    (iters, sigma)
}

/// Build the JXL `FileHeader` for a lossy modular frame.
fn build_file_header(
    req: &LossyModularRequest<'_>,
    xyb_encoded: bool,
    force_modular_32bit: bool,
) -> FileHeader {
    let mut fh = if req.is_grayscale && !xyb_encoded {
        FileHeader::new_gray(req.width as u32, req.height as u32)
    } else {
        FileHeader::new_rgb(req.width as u32, req.height as u32)
    };
    fh.metadata.xyb_encoded = xyb_encoded;
    fh.metadata.bit_depth = if xyb_encoded {
        if let Some((float_sample, bits_per_sample, exponent_bits)) = req.source_bit_depth {
            BitDepth {
                float_sample,
                bits_per_sample,
                exponent_bits,
            }
        } else {
            BitDepth {
                float_sample: false,
                bits_per_sample: req.bit_depth.clamp(8, 16),
                exponent_bits: 0,
            }
        }
    } else {
        BitDepth {
            float_sample: req.float_sample,
            bits_per_sample: req.bit_depth,
            exponent_bits: req.exponent_bits,
        }
    };
    fh.metadata.force_modular_32bit = force_modular_32bit;
    fh.metadata.color_encoding = if req.is_grayscale && !xyb_encoded {
        ColorEncoding {
            color_space: ColorSpace::Gray,
            ..req.color_encoding.clone()
        }
    } else {
        req.color_encoding.clone()
    };
    if req.icc_profile.is_some() {
        fh.metadata.color_encoding.want_icc = true;
    }
    fh.metadata.orientation = req.orientation;
    fh.metadata.intensity_target = req.intensity_target;
    fh.metadata.min_nits = req.min_nits;
    fh.metadata.relative_to_max_display = req.relative_to_max_display;
    fh.metadata.linear_below = req.linear_below;
    if let Some((iw, ih)) = req.intrinsic_size {
        fh.metadata.have_intrinsic_size = true;
        fh.metadata.intrinsic_width = iw;
        fh.metadata.intrinsic_height = ih;
    }
    fh.metadata.extra_channels = req.extra_channel_infos.clone();
    fh
}

/// Build explicit Squeeze parameters for `num_squeeze_channels` using channel
/// geometry only (without cloning pixel buffers).
fn build_lossy_squeeze_params(
    image: &ModularImage,
    num_squeeze_channels: usize,
    group_dim: usize,
    fallible: bool,
) -> Result<Vec<SqueezeParams>> {
    let geom: Vec<(usize, usize, u32, u32)> = image.channels[..num_squeeze_channels]
        .iter()
        .map(|c| (c.width(), c.height(), c.hshift, c.vshift))
        .collect();
    default_squeeze_params_for_groups_dims(&geom, group_dim, fallible)
}

/// Write TOC + all encoded modular sections for single-group or multi-group frame.
#[allow(clippy::too_many_arguments)]
fn write_modular_frame_sections(
    writer: &mut BitWriter,
    frame_header: &FrameHeader,
    patches: Option<&PatchesData>,
    num_extra_channels: usize,
    dc_quant_custom: Option<[f32; 3]>,
    tree: &super::tree::Tree,
    num_contexts: usize,
    wp_params: &WeightedPredictorParams,
    global_transforms: &GlobalTransformSpec,
    sections: &[LossySection<'_>],
    num_lf_groups: usize,
    num_groups: usize,
    effort: u8,
    use_lz77: bool,
    lz77_method: Lz77Method,
    budget: Option<&Arc<crate::budget::MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    frame_header.write(writer)?;

    // Parallel token collection across all non-empty sections!
    let mut section_tokens: Vec<Vec<AnsToken>> =
        crate::parallel::parallel_map_result(sections.len(), |i| {
            if sections[i].channels.is_empty() {
                Ok(Vec::new())
            } else {
                collect_lossy_section_tokens(&sections[i], tree, stop)
            }
        })?;

    let total_pixels: usize = sections
        .iter()
        .flat_map(|s| s.channels.iter())
        .map(|c| c.width() * c.height())
        .sum();

    let is_tiny = total_pixels <= 32_768;
    let ans_opts = AnsBuildOptions {
        enhanced_clustering: effort >= 5 || (is_tiny && effort >= 3),
        optimize_uint_configs: effort >= 5 || (is_tiny && effort >= 3),
        total_pixel_hint: Some(total_pixels),
        ans_strategy: if effort >= 8 || (is_tiny && effort >= 5) {
            ANSHistogramStrategy::Precise
        } else if effort >= 7 {
            ANSHistogramStrategy::Approximate
        } else {
            ANSHistogramStrategy::Fast
        },
        libjxl_params: (effort >= 8 && total_pixels <= 1_048_576) || is_tiny,
    };

    let build_code = |groups: &[&[AnsToken]],
                      n_ctx: usize,
                      lz_p: Option<&Lz77Params>|
     -> Result<crate::entropy_coding::encode::OwnedAnsEntropyCode> {
        if effort <= 4 && !is_tiny {
            build_entropy_code_ans_from_token_groups_coarse_stop(
                groups, n_ctx, lz_p, ans_opts, stop,
            )
        } else {
            build_entropy_code_ans_from_token_groups_with_strategy_stop(
                groups, n_ctx, lz_p, ans_opts, stop,
            )
        }
    };

    // Optional LZ77 per section (parallelized!) — zero redundant 3rd ANS build!
    let mut lz77_params: Option<Lz77Params> = None;
    let mut prebuilt_code: Option<crate::entropy_coding::encode::OwnedAnsEntropyCode> = None;
    if use_lz77 && effort >= 3 {
        let lz_results: Vec<Option<Vec<AnsToken>>> =
            crate::parallel::parallel_map_result(sections.len(), |i| {
                if section_tokens[i].is_empty() {
                    return Ok(None);
                }
                let dm = sections[i]
                    .channels
                    .iter()
                    .map(|c| c.width())
                    .max()
                    .unwrap_or(0) as i32;
                if let Some((lz, _)) = apply_lz77_stop(
                    &section_tokens[i],
                    num_contexts,
                    false,
                    lz77_method,
                    dm,
                    budget,
                    stop,
                )? {
                    Ok(Some(lz))
                } else {
                    Ok(None)
                }
            })?;

        let any_lz = lz_results.iter().any(Option::is_some);
        if any_lz {
            if effort >= 8 {
                // Exact keep-best at e8+: build both ANS codes and REUSE the winning code!
                let plain_groups: Vec<&[AnsToken]> =
                    section_tokens.iter().map(Vec::as_slice).collect();
                let plain_code = build_code(&plain_groups, num_contexts, None)?;
                let mut plain_bits = {
                    let mut hdr_w = BitWriter::new();
                    write_entropy_code_ans(&plain_code, &mut hdr_w)?;
                    hdr_w.bits_written()
                };
                for grp in &plain_groups {
                    if !grp.is_empty() {
                        let mut w = BitWriter::new();
                        write_tokens_ans_stop(grp, &plain_code, None, &mut w, stop)?;
                        plain_bits += w.bits_written();
                    }
                }

                let mut lz_p = Lz77Params::new(num_contexts, false);
                lz_p.enabled = true;
                let lz_groups: Vec<&[AnsToken]> = section_tokens
                    .iter()
                    .enumerate()
                    .map(|(i, orig)| lz_results[i].as_deref().unwrap_or(orig.as_slice()))
                    .collect();
                let lz_code = build_code(&lz_groups, num_contexts + 1, Some(&lz_p))?;
                let mut lz_bits = {
                    let mut hdr_w = BitWriter::new();
                    write_lz77_header(Some(&lz_p), &mut hdr_w)?;
                    write_entropy_code_ans(&lz_code, &mut hdr_w)?;
                    hdr_w.bits_written()
                };
                for grp in &lz_groups {
                    if !grp.is_empty() {
                        let mut w = BitWriter::new();
                        write_tokens_ans_stop(grp, &lz_code, Some(&lz_p), &mut w, stop)?;
                        lz_bits += w.bits_written();
                    }
                }

                if lz_bits + 32 < plain_bits {
                    for (i, opt) in lz_results.into_iter().enumerate() {
                        if let Some(lz) = opt {
                            section_tokens[i] = lz;
                        }
                    }
                    lz77_params = Some(lz_p);
                    prebuilt_code = Some(lz_code);
                } else {
                    prebuilt_code = Some(plain_code);
                }
            } else {
                // Fast e5..e7: accept LZ77 directly when matches meaningfully shrink token count!
                let orig_tok_cnt: usize = section_tokens.iter().map(Vec::len).sum();
                let lz_tok_cnt: usize = section_tokens
                    .iter()
                    .enumerate()
                    .map(|(i, orig)| lz_results[i].as_ref().map_or(orig.len(), Vec::len))
                    .sum();
                if lz_tok_cnt + (orig_tok_cnt / 50).max(32) < orig_tok_cnt {
                    for (i, opt) in lz_results.into_iter().enumerate() {
                        if let Some(lz) = opt {
                            section_tokens[i] = lz;
                        }
                    }
                    let mut p = Lz77Params::new(num_contexts, false);
                    p.enabled = true;
                    lz77_params = Some(p);
                }
            }
        }
    }

    let ans_num_contexts = num_contexts + usize::from(lz77_params.is_some());
    let code = match prebuilt_code {
        Some(c) => c,
        None => {
            let token_groups: Vec<&[AnsToken]> = section_tokens.iter().map(Vec::as_slice).collect();
            build_code(&token_groups, ans_num_contexts, lz77_params.as_ref())?
        }
    };

    // Build LfGlobal (section 0): JXL spec order is patches -> lf_quant -> modular_global.
    let mut global_w = BitWriter::new();
    if let Some(pd) = patches {
        crate::vardct::patches::encode_patches_section(
            pd,
            num_extra_channels,
            true,
            &mut global_w,
        )?;
    }
    crate::f16::write_lf_quant(&mut global_w, dc_quant_custom)?;
    global_w.write(1, 1)?; // has_tree = true
    write_tree(&mut global_w, tree)?;
    if ans_num_contexts > 1 {
        write_lz77_header(lz77_params.as_ref(), &mut global_w)?;
        write_entropy_code_ans(&code, &mut global_w)?;
    } else {
        super::section::write_ans_modular_header(&mut global_w, &code)?;
    }
    global_w.write(1, 1)?; // use_global_tree = true
    write_wp_header(&mut global_w, wp_params)?;
    global_transforms.write(&mut global_w)?;
    write_tokens_ans_stop(
        &section_tokens[0],
        &code,
        lz77_params.as_ref(),
        &mut global_w,
        stop,
    )?;
    global_w.zero_pad_to_byte();
    let global_bytes = global_w.finish();

    if num_groups == 1 {
        // Single-group TOC: 1 entry.
        writer.write(1, 0)?; // permuted_toc = false
        writer.zero_pad_to_byte();
        crate::vardct::lf_frame::write_toc_entry(writer, global_bytes.len() as u32)?;
        writer.zero_pad_to_byte();
        writer.append_bytes(&global_bytes)?;
        return Ok(());
    }

    // Multi-group: encode LfGroups (1..=num_lf_groups) and PassGroups (1+num_lf_groups..)
    // in parallel via Rayon!
    let other_count = sections.len() - 1;
    let other_bytes: Vec<Vec<u8>> = crate::parallel::parallel_map_result(other_count, |idx| {
        let s_idx = idx + 1;
        if sections[s_idx].channels.is_empty() {
            return Ok(Vec::new());
        }
        let mut w = BitWriter::new();
        w.write(1, 1)?; // use_global_tree = true
        write_wp_header(&mut w, wp_params)?;
        w.write(2, 0)?; // nb_transforms = 0 (transforms live in LfGlobal)
        write_tokens_ans_stop(
            &section_tokens[s_idx],
            &code,
            lz77_params.as_ref(),
            &mut w,
            stop,
        )?;
        w.zero_pad_to_byte();
        Ok(w.finish())
    })?;

    // TOC order: LfGlobal | LfGroup[0..num_lf_groups] | HfGlobal (empty) | PassGroup[0..num_groups]
    let mut all_sections = Vec::with_capacity(2 + num_lf_groups + num_groups);
    all_sections.push(global_bytes);
    let mut other_iter = other_bytes.into_iter();
    all_sections.extend(other_iter.by_ref().take(num_lf_groups));
    all_sections.push(Vec::new()); // HfGlobal empty
    all_sections.extend(other_iter.take(num_groups));

    writer.write(1, 0)?; // permuted_toc = false
    writer.zero_pad_to_byte();
    for s in &all_sections {
        crate::vardct::lf_frame::write_toc_entry(writer, s.len() as u32)?;
    }
    writer.zero_pad_to_byte();
    for s in &all_sections {
        writer.append_bytes(s)?;
    }
    Ok(())
}

/// Global transforms written in `LfGlobal`'s GroupHeader.
enum GlobalTransformSpec {
    None,
    Rct(RctType),
    Squeeze(Vec<SqueezeParams>),
}

impl GlobalTransformSpec {
    fn write(&self, w: &mut BitWriter) -> Result<()> {
        match self {
            Self::None => {
                w.write(2, 0)?;
            }
            Self::Rct(rct) => {
                w.write(2, 1)?;
                write_rct_transform(w, 0, *rct)?;
            }
            Self::Squeeze(params) => {
                w.write(2, 1)?;
                write_squeeze_transform(w, params)?;
            }
        }
        Ok(())
    }
}

/// Owned section buffers used while building multi-group streams.
struct OwnedSection {
    stream_id: u32,
    channels: Vec<Channel>,
    quants: Vec<u32>,
    predictors: Vec<Predictor>,
}

// ────────────────────────────────────────────────────────────────────────────
// Engine 1: XYB + SIMD Squeeze + Subband Deadzone + EPF Loop Filter
// ────────────────────────────────────────────────────────────────────────────

/// Fill strip linear RGB planes `(rr, gg, bb)` for rows `y0..y0+rows` from either
/// pre-linearized f32 or packed sRGB u8 (zero full-image f32 allocation!).
#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_strip_linear_rgb(
    input: &SqueezeRgbInput<'_>,
    y0: usize,
    rows: usize,
    w: usize,
    intensity_mul: f32,
    primaries_matrix: Option<[[f32; 3]; 3]>,
    srgb_lut: &[f32; 256],
    rr: &mut [f32],
    gg: &mut [f32],
    bb: &mut [f32],
) {
    let count = rows * w;
    match *input {
        SqueezeRgbInput::LinearF32(linear_rgb) => {
            let src_start = y0 * w * 3;
            if let Some(m) = primaries_matrix {
                for i in 0..count {
                    let s = src_start + i * 3;
                    let r0 = linear_rgb[s] * intensity_mul;
                    let g0 = linear_rgb[s + 1] * intensity_mul;
                    let b0 = linear_rgb[s + 2] * intensity_mul;
                    rr[i] = m[0][0] * r0 + m[0][1] * g0 + m[0][2] * b0;
                    gg[i] = m[1][0] * r0 + m[1][1] * g0 + m[1][2] * b0;
                    bb[i] = m[2][0] * r0 + m[2][1] * g0 + m[2][2] * b0;
                }
            } else {
                for i in 0..count {
                    let s = src_start + i * 3;
                    rr[i] = linear_rgb[s] * intensity_mul;
                    gg[i] = linear_rgb[s + 1] * intensity_mul;
                    bb[i] = linear_rgb[s + 2] * intensity_mul;
                }
            }
        }
        SqueezeRgbInput::SrgbU8 { data, bpp, bgr } => {
            let src_start = y0 * w * bpp;
            let (ri, bi) = if bgr { (2, 0) } else { (0, 2) };
            if let Some(m) = primaries_matrix {
                for i in 0..count {
                    let s = src_start + i * bpp;
                    let r0 = srgb_lut[data[s + ri] as usize];
                    let g0 = srgb_lut[data[s + 1] as usize];
                    let b0 = srgb_lut[data[s + bi] as usize];
                    rr[i] = m[0][0] * r0 + m[0][1] * g0 + m[0][2] * b0;
                    gg[i] = m[1][0] * r0 + m[1][1] * g0 + m[1][2] * b0;
                    bb[i] = m[2][0] * r0 + m[2][1] * g0 + m[2][2] * b0;
                }
            } else {
                for i in 0..count {
                    let s = src_start + i * bpp;
                    rr[i] = srgb_lut[data[s + ri] as usize];
                    gg[i] = srgb_lut[data[s + 1] as usize];
                    bb[i] = srgb_lut[data[s + bi] as usize];
                }
            }
        }
    }
}

/// Encode a lossy modular frame using XYB color space + Haar Squeeze +
/// subband deadzone quantization + EPF restoration filter + optional XYB Patches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lossy_modular_squeeze_xyb(
    req: &LossyModularRequest<'_>,
    rgb_input: SqueezeRgbInput<'_>,
    extra_channels: &[Channel],
    analysis: &ContentAnalysis,
) -> Result<(Vec<u8>, bool, u8)> {
    let w = req.width;
    let h = req.height;
    let n = w * h;
    crate::error::check_stop(req.stop)?;

    // Convert linear RGB (in source primaries) -> linear sRGB -> XYB via SIMD!
    let primaries_matrix = if req.icc_profile.is_some() && req.color_encoding.want_icc {
        None
    } else {
        crate::vardct::xyb::primaries_to_srgb_matrix(&req.color_encoding)?
    };
    let intensity_mul = req.intensity_target / 255.0;
    let mut srgb_lut = [0.0f32; 256];
    if matches!(rgb_input, SqueezeRgbInput::SrgbU8 { .. }) {
        for (i, slot) in srgb_lut.iter_mut().enumerate() {
            *slot = crate::color::xyb::srgb_to_linear_value(i as f32) * intensity_mul;
        }
    }

    // Exact F16-roundtripped dc_quant so encoder & decoder share identical InvDCQuant!
    let dc_quant = [
        1.0 / XYB_ENC_FACTORS[0],
        1.0 / XYB_ENC_FACTORS[1],
        1.0 / XYB_ENC_FACTORS[2],
    ];
    let inv_x = 128.0 / crate::f16::f16_roundtrip(dc_quant[0] * 128.0)?;
    let inv_y = 128.0 / crate::f16::f16_roundtrip(dc_quant[1] * 128.0)?;
    let inv_b = 128.0 / crate::f16::f16_roundtrip(dc_quant[2] * 128.0)?;

    let eff_class = match req.content_hint {
        Some(crate::effort::ImageContentClass::Photo) => LossyModularClass::Photo,
        Some(crate::effort::ImageContentClass::Screenshot) => LossyModularClass::ScreenUiText,
        _ => analysis.class,
    };

    // Decide whether to scan for repeated XYB patches: honor explicit caller
    // override (`with_patches(Some(false|true))`), otherwise enable automatically
    // on ScreenUiText, Hybrid, and text-bearing FlatVectorArt at effort >= 5.
    let eligible_for_patches = !req.is_grayscale && w >= 64 && h >= 64 && req.bit_depth <= 16;
    let try_patches = eligible_for_patches
        && match req.patches_override {
            Some(explicit) => explicit,
            None => {
                req.effort >= 5
                    && (matches!(
                        eff_class,
                        LossyModularClass::ScreenUiText | LossyModularClass::Hybrid
                    ) || (eff_class == LossyModularClass::FlatVectorArt
                        && analysis.has_text_edges))
            }
        };

    const STRIP: usize = 32;
    let num_strips = h.div_ceil(STRIP);

    let mut ch_y = Channel::new_with_budget(w, h, req.budget)?;
    let mut ch_x = Channel::new_with_budget(w, h, req.budget)?;
    let mut ch_by = Channel::new_with_budget(w, h, req.budget)?;
    ch_y.component = 0;
    ch_x.component = 1;
    ch_by.component = 2;

    let mut patches_data: Option<PatchesData> = None;

    if try_patches {
        let mut xyb_x = crate::budget::try_alloc_vec_f32_dirty_permanent(req.budget, n)?;
        let mut xyb_y = crate::budget::try_alloc_vec_f32_dirty_permanent(req.budget, n)?;
        let mut xyb_b = crate::budget::try_alloc_vec_f32_dirty_permanent(req.budget, n)?;

        let strip_results: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> =
            crate::parallel::parallel_map_result(num_strips, |si| {
                crate::error::check_stop(req.stop)?;
                let y0 = si * STRIP;
                let rows = (h - y0).min(STRIP);
                let count = rows * w;
                let (mut rr, _gr) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                let (mut gg, _gg) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                let (mut bb, _gb) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                fill_strip_linear_rgb(
                    &rgb_input,
                    y0,
                    rows,
                    w,
                    intensity_mul,
                    primaries_matrix,
                    &srgb_lut,
                    &mut rr,
                    &mut gg,
                    &mut bb,
                );
                let (mut sx, _gx) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                let (mut sy, _gy) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                let (mut sb, _gz) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                jxl_simd::linear_rgb_to_xyb_batch(
                    jxl_simd::XybCubeRoot::Libjxl,
                    &rr,
                    &gg,
                    &bb,
                    &mut sx,
                    &mut sy,
                    &mut sb,
                );
                Ok((sx, sy, sb))
            })?;
        for (si, (sx, sy, sb)) in strip_results.into_iter().enumerate() {
            crate::error::check_stop(req.stop)?;
            let off = si * STRIP * w;
            let len = sx.len();
            xyb_x[off..off + len].copy_from_slice(&sx);
            xyb_y[off..off + len].copy_from_slice(&sy);
            xyb_b[off..off + len].copy_from_slice(&sb);
        }

        // Detect repeated text/UI glyph patches and subtract exact distance-quantized
        // patch templates from XYB before Haar Squeeze.
        let min_peak = if req.distance < 1.0 { 2 } else { 1 };
        let mut pd = crate::vardct::patches::find_and_build_with_per_patch_gate_stop(
            [&xyb_x, &xyb_y, &xyb_b],
            w,
            h,
            w,
            min_peak,
            Some(req.distance),
            true,
            req.budget,
            req.stop,
        )?;
        if let Some(ref p) = pd
            && !p.is_cost_effective_modular(req.distance, true, req.stop)?
        {
            pd = None;
        }
        if let Some(mut p) = pd {
            p.quantize_ref_image_for_distance(req.distance);
            let mut xyb_planes = [xyb_x, xyb_y, xyb_b];
            crate::vardct::patches::subtract_patches_stop(&mut xyb_planes, w, &p, req.stop)?;
            let [px, py, pb] = xyb_planes;
            xyb_x = px;
            xyb_y = py;
            xyb_b = pb;
            patches_data = Some(p);
        }

        {
            let dy = ch_y.data_mut();
            let dx = ch_x.data_mut();
            let dby = ch_by.data_mut();
            for i in 0..n {
                if i & 0xFFFF == 0 {
                    crate::error::check_stop(req.stop)?;
                }
                let yi = round_clamp_xyb_i32(xyb_y[i] * inv_y);
                let xi = round_clamp_xyb_i32(xyb_x[i] * inv_x);
                let bi = round_clamp_xyb_i32(xyb_b[i] * inv_b);
                dy[i] = yi;
                dx[i] = xi;
                dby[i] = bi.wrapping_sub(yi);
            }
        }
    } else {
        // Fused strip RGB -> XYB -> i32 [Y, X, B-Y]: avoids 3 full-image f32 buffers.
        let strip_i32: Vec<(Vec<i32>, Vec<i32>, Vec<i32>)> =
            crate::parallel::parallel_map_result(num_strips, |si| {
                crate::error::check_stop(req.stop)?;
                let y0 = si * STRIP;
                let rows = (h - y0).min(STRIP);
                let count = rows * w;
                let (mut rr, _gr) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                let (mut gg, _gg) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                let (mut bb, _gb) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                fill_strip_linear_rgb(
                    &rgb_input,
                    y0,
                    rows,
                    w,
                    intensity_mul,
                    primaries_matrix,
                    &srgb_lut,
                    &mut rr,
                    &mut gg,
                    &mut bb,
                );
                let (mut sx, _gx) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                let (mut sy, _gy) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                let (mut sb, _gz) = crate::budget::try_alloc_vec_f32_dirty(req.budget, count)?;
                jxl_simd::linear_rgb_to_xyb_batch(
                    jxl_simd::XybCubeRoot::Libjxl,
                    &rr,
                    &gg,
                    &bb,
                    &mut sx,
                    &mut sy,
                    &mut sb,
                );
                let (mut iy, _giy) = crate::budget::try_alloc_vec::<i32>(req.budget, count)?;
                let (mut ix, _gix) = crate::budget::try_alloc_vec::<i32>(req.budget, count)?;
                let (mut iby, _giby) = crate::budget::try_alloc_vec::<i32>(req.budget, count)?;
                for i in 0..count {
                    let yi = round_clamp_xyb_i32(sy[i] * inv_y);
                    let xi = round_clamp_xyb_i32(sx[i] * inv_x);
                    let bi = round_clamp_xyb_i32(sb[i] * inv_b);
                    iy[i] = yi;
                    ix[i] = xi;
                    iby[i] = bi.wrapping_sub(yi);
                }
                Ok((iy, ix, iby))
            })?;
        let dy = ch_y.data_mut();
        let dx = ch_x.data_mut();
        let dby = ch_by.data_mut();
        for (si, (iy, ix, iby)) in strip_i32.into_iter().enumerate() {
            crate::error::check_stop(req.stop)?;
            let off = si * STRIP * w;
            let len = iy.len();
            dy[off..off + len].copy_from_slice(&iy);
            dx[off..off + len].copy_from_slice(&ix);
            dby[off..off + len].copy_from_slice(&iby);
        }
    }

    let mut exceeds_i16 = channel_exceeds_i16(&ch_y)
        || channel_exceeds_i16(&ch_x)
        || channel_exceeds_i16(&ch_by)
        || extra_channels.iter().any(channel_exceeds_i16);

    let mut channels = Vec::with_capacity(3 + extra_channels.len());
    channels.push(ch_y);
    channels.push(ch_x);
    channels.push(ch_by);
    for (ec_idx, ec) in extra_channels.iter().enumerate() {
        let mut c = ec.clone();
        c.component = (3 + ec_idx) as i32;
        channels.push(c);
    }

    let mut image = ModularImage {
        channels,
        bit_depth: 12,
        is_grayscale: false,
        has_alpha: !extra_channels.is_empty(),
    };

    let group_size_shift = resolve_group_size_shift(w, h, req.group_size_shift);
    let group_dim = 128usize << group_size_shift;
    let lf_group_dim = group_dim * 8;
    let num_groups_x = w.div_ceil(group_dim);
    let num_groups = num_groups_x * h.div_ceil(group_dim);
    let num_lf_groups_x = w.div_ceil(lf_group_dim);
    let num_lf_groups = num_lf_groups_x * h.div_ceil(lf_group_dim);

    // Squeeze the 3 XYB channels (plus lossy alpha if alpha_distance > 0 and same dimensions).
    let lossy_alpha = req.alpha_distance.is_some_and(|d| d > 0.0);
    let squeeze_ch_count = if lossy_alpha
        && extra_channels.len() == 1
        && extra_channels[0].width() == w
        && extra_channels[0].height() == h
    {
        4
    } else {
        3
    };

    let fallible = req.budget.is_some_and(|b| b.is_fallible());
    let squeeze_params = build_lossy_squeeze_params(&image, squeeze_ch_count, group_dim, fallible)?;
    let has_squeeze = !squeeze_params.is_empty();
    if has_squeeze {
        apply_squeeze_stop(&mut image, &squeeze_params, req.stop)?;
    }

    // Track which channels are the base (DC / lowest-frequency) channels (indices 0..squeeze_ch_count).
    let is_hybrid = eff_class == LossyModularClass::Hybrid
        && num_groups > 1
        && analysis.group_is_ui.iter().any(|&v| v)
        && analysis.group_is_ui.iter().any(|&v| !v);

    // Compute base quantizers & deadzones per squeezed channel.
    let mut ch_quants = Vec::with_capacity(image.channels.len());
    let mut ch_dz = Vec::with_capacity(image.channels.len());
    for (i, ch) in image.channels.iter().enumerate() {
        let is_base = i < squeeze_ch_count;
        if (0..3).contains(&ch.component) {
            let (q, dz) = compute_squeeze_xyb_quant_and_dz(
                ch.component as usize,
                ch.hshift,
                ch.vshift,
                req.distance,
                is_base,
                eff_class,
                false,
            );
            ch_quants.push(q);
            ch_dz.push(dz);
        } else {
            let ec_idx = (ch.component - 3).max(0) as usize;
            let ec_bd = req
                .extra_channel_infos
                .get(ec_idx)
                .map_or(8, |info| info.bit_depth.bits_per_sample);
            let is_alpha = req.extra_channel_infos.get(ec_idx).is_some_and(|info| {
                info.ec_type == crate::headers::extra_channels::ExtraChannelType::Alpha
            });
            let q = if is_alpha {
                compute_extra_quantizer(req.alpha_distance, ec_bd, ch.hshift, ch.vshift)
            } else {
                1
            };
            ch_quants.push(q);
            ch_dz.push(if is_base || q <= 1 { 0.50 } else { 0.60 });
        }
    }

    // Partition channels into Global / LfGroups / PassGroups per JXL spec G.1.3.
    let global_cutoff = if num_groups == 1 {
        image.channels.len()
    } else {
        image
            .channels
            .iter()
            .position(|c| c.width() > group_dim || c.height() > group_dim)
            .unwrap_or(image.channels.len())
    };
    let (lf_indices, pass_indices): (Vec<usize>, Vec<usize>) = (global_cutoff
        ..image.channels.len())
        .partition(|&i| image.channels[i].hshift.min(image.channels[i].vshift) >= 3);

    // Quantize global & LfGroup channels directly; quantize PassGroup channels either
    // uniformly (Photo) or per-group (Hybrid: tighter q on UI/text groups!).
    for i in 0..global_cutoff {
        quantize_channel_with_dz(&mut image.channels[i], ch_quants[i], ch_dz[i]);
    }
    for &i in &lf_indices {
        quantize_channel_with_dz(&mut image.channels[i], ch_quants[i], ch_dz[i]);
    }
    if !is_hybrid {
        for &i in &pass_indices {
            quantize_channel_with_dz(&mut image.channels[i], ch_quants[i], ch_dz[i]);
        }
    }

    // Assemble owned sections.
    let mut owned_sections: Vec<OwnedSection> = Vec::with_capacity(if num_groups == 1 {
        1
    } else {
        1 + num_lf_groups + num_groups
    });

    // Section 0: Global
    {
        let mut g_ch = Vec::with_capacity(global_cutoff);
        let mut g_q = Vec::with_capacity(global_cutoff);
        let mut g_p = Vec::with_capacity(global_cutoff);
        for i in 0..global_cutoff {
            g_ch.push(image.channels[i].clone());
            let q = ch_quants[i] as u32;
            g_q.push(q);
            // DC base channels (0..squeeze_ch_count) ALWAYS use Gradient (homogeneous of degree 1
            // so (pixel - Gradient(q*neighbors)) is an exact multiple of q for any q >= 1!).
            g_p.push(if i < squeeze_ch_count || q == 1 {
                Predictor::Gradient
            } else {
                Predictor::Zero
            });
        }
        owned_sections.push(OwnedSection {
            stream_id: 0,
            channels: g_ch,
            quants: g_q,
            predictors: g_p,
        });
    }

    if num_groups > 1 {
        let lf_base = 1 + num_lf_groups;
        let hf_base = 1 + 3 * num_lf_groups + NUM_QUANT_TABLES;

        // LfGroups
        for lg in 0..num_lf_groups {
            let lx = lg % num_lf_groups_x;
            let ly = lg / num_lf_groups_x;
            let mut chans = Vec::new();
            let mut qs = Vec::new();
            let mut preds = Vec::new();
            for &i in &lf_indices {
                if let Some(c) = image.channels[i].extract_grid_cell(lx, ly, lf_group_dim) {
                    let q = ch_quants[i] as u32;
                    chans.push(c);
                    qs.push(q);
                    preds.push(if q > 1 {
                        Predictor::Zero
                    } else {
                        Predictor::Gradient
                    });
                }
            }
            owned_sections.push(OwnedSection {
                stream_id: (lf_base + lg) as u32,
                channels: chans,
                quants: qs,
                predictors: preds,
            });
        }

        // PassGroups (parallel extraction & hybrid quantization!).
        let pass_sections: Vec<OwnedSection> =
            crate::parallel::parallel_map_result(num_groups, |g| {
                let gx = g % num_groups_x;
                let gy = g / num_groups_x;
                let ui_g = is_hybrid && analysis.group_is_ui.get(g).copied().unwrap_or(false);
                let mut chans = Vec::new();
                let mut qs = Vec::new();
                let mut preds = Vec::new();
                for &i in &pass_indices {
                    if let Some(mut c) = image.channels[i].extract_grid_cell(gx, gy, group_dim) {
                        let (q, dz) = if is_hybrid && (0..3).contains(&c.component) {
                            compute_squeeze_xyb_quant_and_dz(
                                c.component as usize,
                                c.hshift,
                                c.vshift,
                                req.distance,
                                i < squeeze_ch_count,
                                eff_class,
                                ui_g,
                            )
                        } else {
                            (ch_quants[i], ch_dz[i])
                        };
                        if is_hybrid {
                            quantize_channel_with_dz(&mut c, q, dz);
                        }
                        chans.push(c);
                        qs.push(q as u32);
                        preds.push(if i < squeeze_ch_count || q <= 1 {
                            Predictor::Gradient
                        } else {
                            Predictor::Zero
                        });
                    }
                }
                Ok(OwnedSection {
                    stream_id: (hf_base + g) as u32,
                    channels: chans,
                    quants: qs,
                    predictors: preds,
                })
            })?;
        owned_sections.extend(pass_sections);
    }

    // Drop full squeezed channels now that sections hold all cropped tiles.
    drop(image);

    if !exceeds_i16 {
        exceeds_i16 = owned_sections
            .iter()
            .any(|s| s.channels.iter().any(channel_exceeds_i16));
    }

    let section_refs: Vec<LossySection<'_>> = owned_sections
        .iter()
        .map(|s| LossySection {
            stream_id: s.stream_id,
            channels: &s.channels,
            quants: &s.quants,
            predictors: &s.predictors,
        })
        .collect();

    let (tree, num_contexts) = build_lossy_multiplier_tree(&section_refs, req.effort, req.stop)?;
    let wp_params = WeightedPredictorParams::default();

    // Build FileHeader & FrameHeader (with Modular EPF restoration filter).
    let file_header = build_file_header(req, true, exceeds_i16);
    let (epf_iters, epf_sigma_mod) =
        resolve_modular_epf(req.distance, req.epf_level, eff_class, has_squeeze);
    let frame_header = FrameHeader {
        frame_type: FrameType::Regular,
        encoding: Encoding::Modular,
        xyb_encoded: true,
        flags: if patches_data.is_some() {
            PATCHES_FLAG
        } else {
            0
        },
        group_size_shift,
        gaborish: false,
        epf_iters,
        epf_sigma_for_modular: epf_sigma_mod,
        ec_upsampling: vec![1; req.extra_channel_infos.len()],
        ec_blend_modes: vec![BlendMode::Replace; req.extra_channel_infos.len()],
        ..Default::default()
    };

    let mut writer = BitWriter::new();
    file_header.write_with_icc(req.icc_profile, &mut writer)?;
    writer.zero_pad_to_byte();

    // Emit XYB patch reference frame right before the main modular frame!
    if let Some(ref pd) = patches_data {
        let extra_shifts: Vec<u32> = req
            .extra_channel_infos
            .iter()
            .map(|info| info.dim_shift)
            .collect();
        crate::vardct::patches::encode_reference_frame(
            pd,
            req.distance,
            true,
            req.effort >= 7,
            &extra_shifts,
            &mut writer,
            req.budget,
        )?;
        writer.zero_pad_to_byte();
    }

    // Content-adaptive LZ77: ScreenUiText benefits from e5+; Hybrid benefits from e8+;
    // Photo and smooth FlatVectorArt rarely clear ANS LZ77 overhead until e9 keep-best.
    let default_lz77 = match eff_class {
        LossyModularClass::ScreenUiText => req.effort >= 5,
        LossyModularClass::Hybrid => req.effort >= 8,
        LossyModularClass::FlatVectorArt | LossyModularClass::Photo => req.effort >= 9,
    };
    let use_lz77 = req.lz77_override.unwrap_or(default_lz77);
    let transforms = if has_squeeze {
        GlobalTransformSpec::Squeeze(squeeze_params)
    } else {
        GlobalTransformSpec::None
    };

    write_modular_frame_sections(
        &mut writer,
        &frame_header,
        patches_data.as_ref(),
        req.extra_channel_infos.len(),
        Some(dc_quant),
        &tree,
        num_contexts,
        &wp_params,
        &transforms,
        &section_refs,
        num_lf_groups,
        num_groups,
        req.effort,
        use_lz77,
        req.lz77_method,
        req.budget,
        req.stop,
    )?;

    let needs_32bit = !file_header.metadata.modular_16bit_buffer_sufficient();
    let frame_level = writer.frame_level(file_header.width, file_header.height, None)?;
    Ok((writer.finish_with_padding(), needs_32bit, frame_level))
}

// ────────────────────────────────────────────────────────────────────────────
// Engine 2: Closed-Loop Predictive Quantization (Non-Squeeze RGB / YCoCg RCT)
// ────────────────────────────────────────────────────────────────────────────

/// Compute closed-loop per-channel quantizers `(q_luma, q_co, q_cg)` and deadzone ratio.
fn compute_closed_loop_quants(
    distance: f32,
    bit_depth: u32,
    class: LossyModularClass,
) -> (i32, i32, i32, f32) {
    let d = distance.max(0.01);
    let maxval = ((1u64 << bit_depth.min(24)) - 1) as f32;
    let bd_scale = maxval / 255.0;

    // Empirically calibrated mapping from butteraugli distance -> YCoCg step size.
    // Smooth and strictly monotone across d ∈ [0.05, 25.0].
    let luma_scale = match class {
        LossyModularClass::FlatVectorArt => 5.2,
        LossyModularClass::ScreenUiText => 5.6,
        _ => 6.0,
    };
    let raw_y = ((luma_scale * jxl_simd::fast_powf(d, 0.92) * bd_scale).round() as i32).max(1);
    let snap_even = |q: i32| if q <= 2 { q } else { (q + 1) & !1 };
    let q_y = snap_even(raw_y);
    let q_co = snap_even(((q_y as f32 * 1.25).round() as i32).max(q_y));
    let q_cg = snap_even(((q_y as f32 * 1.15).round() as i32).max(q_y));

    // Keep closed-loop deadzone gentle so anti-aliased strokes & gradients stay crisp at d >= 2.
    let dz = if q_y <= 1 { 0.50 } else { 0.53 };
    (q_y, q_co, q_cg, dz)
}

/// Closed-loop deadzone quantization of one channel in-place using `Predictor::Gradient`.
///
/// Guarantees that at every pixel `(x, y)`:
/// - `recon[x, y] = clamped_gradient(N_recon, W_recon, NW_recon) + k * q`
/// - `(recon[x, y] - pred) % q == 0` (exact divisibility for the decoder)
/// - overshoots beyond `[min_v, max_v]` are kept when decoder output clamping
///   yields smaller real error than stepping back by `q` (preserving solid white
///   and black endpoints), and error does not drift across raster scanlines.
fn closed_loop_quantize_channel_gradient(
    ch: &mut Channel,
    q: i32,
    dz_ratio: f32,
    min_v: i32,
    max_v: i32,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    if q <= 1 {
        return Ok(());
    }
    let w = ch.width();
    let h = ch.height();
    if w == 0 || h == 0 {
        return Ok(());
    }
    let dz_thresh = ((q as f32 * dz_ratio) as i32).max((q + 1) / 2);
    let half = q / 2;
    let data = ch.data_mut();

    for y in 0..h {
        if y & 0x3F == 0 {
            crate::error::check_stop(stop)?;
        }
        let row_off = y * w;
        let prev_off = y.saturating_sub(1) * w;
        for x in 0..w {
            let orig = data[row_off + x];
            let w_px = if x > 0 {
                data[row_off + x - 1]
            } else if y > 0 {
                data[prev_off]
            } else {
                0
            };
            let n_px = if y > 0 { data[prev_off + x] } else { w_px };
            let nw_px = if x > 0 && y > 0 {
                data[prev_off + x - 1]
            } else {
                w_px
            };
            let pred = clamped_gradient(n_px, w_px, nw_px);
            // For non-negative output-clamped channels (luma/RGB/gray/alpha where
            // `min_v == 0`), preserve exact pure-black (`0`) and pure-white (`max_v`)
            // endpoints across all distances: keeping `rec >= max_v` (or `<= 0`)
            // clips to the exact endpoint on decode and lets subsequent endpoint
            // pixels code as `k = 0` with zero drift.
            let clip_endpoints = min_v == 0;
            let mut rec = if clip_endpoints && orig >= max_v {
                if pred >= max_v {
                    pred
                } else {
                    let k = (max_v - pred + q - 1) / q;
                    pred + k * q
                }
            } else if clip_endpoints && orig <= min_v {
                if pred <= min_v {
                    pred
                } else {
                    let k = (pred - min_v + q - 1) / q;
                    pred - k * q
                }
            } else {
                let err = orig - pred;
                let aerr = err.abs();
                let k = if aerr < dz_thresh {
                    0
                } else if err < 0 {
                    -((aerr + half) / q)
                } else {
                    (aerr + half) / q
                };
                pred + k * q
            };
            // Step back into `[min_v, max_v]` only when the in-range candidate is
            // closer to `orig` than the output-clamped endpoint (`min_v` / `max_v`).
            if rec < min_v {
                let steps = (min_v - rec + q - 1) / q;
                let cand = rec + steps * q;
                if cand <= max_v && (orig - cand).abs() < (orig - min_v).abs() {
                    rec = cand;
                }
            } else if rec > max_v {
                let steps = (rec - max_v + q - 1) / q;
                let cand = rec - steps * q;
                if cand >= min_v && (orig - cand).abs() < (max_v - orig).abs() {
                    rec = cand;
                }
            }
            data[row_off + x] = rec;
        }
    }
    Ok(())
}

/// Encode a lossy modular frame using Non-Squeeze Closed-Loop Predictive Quantization
/// in native RGB/YCoCg RCT (or Grayscale), `xyb_encoded = false`.
pub(crate) fn encode_lossy_modular_closed_loop(
    req: &LossyModularRequest<'_>,
    mut image: ModularImage,
    analysis: &ContentAnalysis,
) -> Result<(Vec<u8>, bool, u8)> {
    let w = req.width;
    let h = req.height;
    crate::error::check_stop(req.stop)?;

    let group_size_shift = resolve_group_size_shift(w, h, req.group_size_shift);
    let group_dim = 128usize << group_size_shift;
    let lf_group_dim = group_dim * 8;
    let num_groups_x = w.div_ceil(group_dim);
    let num_groups = num_groups_x * h.div_ceil(group_dim);
    let num_lf_groups_x = w.div_ceil(lf_group_dim);
    let num_lf_groups = num_lf_groups_x * h.div_ceil(lf_group_dim);

    let num_color = if image.is_grayscale { 1 } else { 3 };
    let use_rct = !image.is_grayscale
        && image.channels.len() >= 3
        && !req.float_sample
        && image.bit_depth < super::encode::RCT_BUDGET_LIMIT;

    if use_rct {
        super::rct::forward_rct_stop(&mut image.channels, 0, RctType::YCOCG, req.stop)?;
    }

    let (q_y, q_co, q_cg, dz) =
        compute_closed_loop_quants(req.distance, image.bit_depth, analysis.class);

    let maxval = ((1i64 << image.bit_depth.min(24)) - 1) as i32;
    let mut ch_quants = Vec::with_capacity(image.channels.len());
    let mut ch_bounds = Vec::with_capacity(image.channels.len());
    for i in 0..image.channels.len() {
        if i < num_color {
            if use_rct {
                match i {
                    0 => {
                        ch_quants.push(q_y);
                        ch_bounds.push((0, maxval));
                    }
                    1 => {
                        ch_quants.push(q_co);
                        ch_bounds.push((-maxval, maxval));
                    }
                    _ => {
                        ch_quants.push(q_cg);
                        ch_bounds.push((-maxval, maxval));
                    }
                }
            } else {
                ch_quants.push(q_y);
                ch_bounds.push((0, maxval));
            }
        } else {
            let ec_idx = i - num_color;
            let ec_bd = req
                .extra_channel_infos
                .get(ec_idx)
                .map_or(image.bit_depth, |info| info.bit_depth.bits_per_sample);
            let is_alpha = req.extra_channel_infos.get(ec_idx).is_some_and(|info| {
                info.ec_type == crate::headers::extra_channels::ExtraChannelType::Alpha
            });
            let ec_max = ((1i64 << ec_bd.min(24)) - 1) as i32;
            let q = if is_alpha {
                // Keep constant or binary (only 0 and max) alpha exact so opaque
                // alpha never turns translucent under lossy alpha quantization.
                let data = image.channels[i].data();
                let first = data.first().copied().unwrap_or(0);
                let constant_or_binary =
                    data.iter().all(|&v| v == first) || data.iter().all(|&v| v == 0 || v == ec_max);
                if constant_or_binary {
                    1
                } else {
                    compute_extra_quantizer(req.alpha_distance, ec_bd, 0, 0)
                }
            } else {
                1
            };
            ch_quants.push(q);
            ch_bounds.push((0, ec_max));
        }
    }

    // Partition into Global (single-group or small shifted extras) vs PassGroups.
    let global_cutoff = if num_groups == 1 {
        image.channels.len()
    } else {
        image
            .channels
            .iter()
            .position(|c| c.width() > group_dim || c.height() > group_dim)
            .unwrap_or(image.channels.len())
    };
    let (lf_indices, pass_indices): (Vec<usize>, Vec<usize>) = (global_cutoff
        ..image.channels.len())
        .partition(|&i| image.channels[i].hshift.min(image.channels[i].vshift) >= 3);

    let mut owned_sections: Vec<OwnedSection> = Vec::with_capacity(if num_groups == 1 {
        1
    } else {
        1 + num_lf_groups + num_groups
    });

    // Section 0: Global channels (closed-loop quantize in place!)
    {
        let mut g_ch = Vec::with_capacity(global_cutoff);
        let mut g_q = Vec::with_capacity(global_cutoff);
        let mut g_p = Vec::with_capacity(global_cutoff);
        for i in 0..global_cutoff {
            let mut ch = image.channels[i].clone();
            let q = ch_quants[i];
            let (lo, hi) = ch_bounds[i];
            closed_loop_quantize_channel_gradient(&mut ch, q, dz, lo, hi, req.stop)?;
            g_ch.push(ch);
            g_q.push(q as u32);
            g_p.push(Predictor::Gradient);
        }
        owned_sections.push(OwnedSection {
            stream_id: 0,
            channels: g_ch,
            quants: g_q,
            predictors: g_p,
        });
    }

    if num_groups > 1 {
        let lf_base = 1 + num_lf_groups;
        let hf_base = 1 + 3 * num_lf_groups + NUM_QUANT_TABLES;

        // LfGroups (typically empty for non-squeeze unless dim_shift >= 3 extras exist)
        for lg in 0..num_lf_groups {
            let lx = lg % num_lf_groups_x;
            let ly = lg / num_lf_groups_x;
            let mut chans = Vec::new();
            let mut qs = Vec::new();
            let mut preds = Vec::new();
            for &i in &lf_indices {
                if let Some(mut c) = image.channels[i].extract_grid_cell(lx, ly, lf_group_dim) {
                    let q = ch_quants[i];
                    let (lo, hi) = ch_bounds[i];
                    closed_loop_quantize_channel_gradient(&mut c, q, dz, lo, hi, req.stop)?;
                    chans.push(c);
                    qs.push(q as u32);
                    preds.push(Predictor::Gradient);
                }
            }
            owned_sections.push(OwnedSection {
                stream_id: (lf_base + lg) as u32,
                channels: chans,
                quants: qs,
                predictors: preds,
            });
        }

        // PassGroups: crop + closed-loop quantize ALL groups IN PARALLEL via Rayon!
        let pass_sections: Vec<OwnedSection> =
            crate::parallel::parallel_map_result(num_groups, |g| {
                let gx = g % num_groups_x;
                let gy = g / num_groups_x;
                let mut chans = Vec::new();
                let mut qs = Vec::new();
                let mut preds = Vec::new();
                for &i in &pass_indices {
                    if let Some(mut c) = image.channels[i].extract_grid_cell(gx, gy, group_dim) {
                        let q = ch_quants[i];
                        let (lo, hi) = ch_bounds[i];
                        closed_loop_quantize_channel_gradient(&mut c, q, dz, lo, hi, req.stop)?;
                        chans.push(c);
                        qs.push(q as u32);
                        preds.push(Predictor::Gradient);
                    }
                }
                Ok(OwnedSection {
                    stream_id: (hf_base + g) as u32,
                    channels: chans,
                    quants: qs,
                    predictors: preds,
                })
            })?;
        owned_sections.extend(pass_sections);
    }

    let mut exceeds_i16 = image.channels.iter().any(channel_exceeds_i16);
    drop(image);
    if !exceeds_i16 {
        exceeds_i16 = owned_sections
            .iter()
            .any(|s| s.channels.iter().any(channel_exceeds_i16));
    }

    let section_refs: Vec<LossySection<'_>> = owned_sections
        .iter()
        .map(|s| LossySection {
            stream_id: s.stream_id,
            channels: &s.channels,
            quants: &s.quants,
            predictors: &s.predictors,
        })
        .collect();

    let (tree, num_contexts) = build_lossy_multiplier_tree(&section_refs, req.effort, req.stop)?;
    let wp_params = WeightedPredictorParams::default();

    let file_header = build_file_header(req, false, exceeds_i16);
    let frame_header = FrameHeader {
        frame_type: FrameType::Regular,
        encoding: Encoding::Modular,
        xyb_encoded: false,
        do_ycbcr: false,
        flags: 0,
        group_size_shift,
        gaborish: false,
        epf_iters: 0,
        ec_upsampling: vec![1; req.extra_channel_infos.len()],
        ec_blend_modes: vec![BlendMode::Replace; req.extra_channel_infos.len()],
        ..Default::default()
    };

    let mut writer = BitWriter::new();
    file_header.write_with_icc(req.icc_profile, &mut writer)?;
    writer.zero_pad_to_byte();

    // LZ77 is HUGE on flat UI/text/vector art — enable from effort >= 3!
    let use_lz77 = req.lz77_override.unwrap_or(req.effort >= 3);
    let transforms = if use_rct {
        GlobalTransformSpec::Rct(RctType::YCOCG)
    } else {
        GlobalTransformSpec::None
    };

    write_modular_frame_sections(
        &mut writer,
        &frame_header,
        None,
        req.extra_channel_infos.len(),
        None,
        &tree,
        num_contexts,
        &wp_params,
        &transforms,
        &section_refs,
        num_lf_groups,
        num_groups,
        req.effort,
        use_lz77,
        req.lz77_method,
        req.budget,
        req.stop,
    )?;

    let needs_32bit = !file_header.metadata.modular_16bit_buffer_sufficient();
    let frame_level = writer.frame_level(file_header.width, file_header.height, None)?;
    Ok((writer.finish_with_padding(), needs_32bit, frame_level))
}

/// Choose whether to run Engine 1 (XYB Squeeze + Patches + EPF) or Engine 2
/// (Closed-Loop Predictive in native RGB/YCoCg).
pub(crate) fn should_use_squeeze_xyb(
    req: &LossyModularRequest<'_>,
    _analysis: &ContentAnalysis,
    has_integer_source: bool,
) -> bool {
    if let Some(forced) = req.modular_squeeze {
        return forced;
    }
    if !has_integer_source
        || req.float_sample
        || matches!(
            req.color_encoding.transfer_function,
            TransferFunction::Pq | TransferFunction::Hlg
        )
    {
        return true;
    }
    // Tiny images (area <= 144 px, including <= 12x12 and thin 1xN strips):
    // closed-loop predictive avoids multi-level Squeeze quality loss and overhead.
    if req.width.saturating_mul(req.height) <= 144 {
        return false;
    }
    // XYB Haar Squeeze + Patches + Cross-Channel Contexts + Per-Leaf Multi-Predictor
    // is the default lossy modular engine for larger images across all content classes.
    true
}

/// Convert `ExtraChannel` slices into modular `Channel` planes for lossy modular encoding.
pub(crate) fn extra_channels_to_modular(
    extras: &[crate::api::ExtraChannel<'_>],
    w: usize,
    h: usize,
    budget: Option<&Arc<crate::budget::MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<Channel>> {
    let mut out = Vec::with_capacity(extras.len());
    for ec in extras {
        crate::error::check_stop(stop)?;
        let (ec_w, ec_h) = ec.downsampled_dims(w, h);
        let shift = ec.info().dim_shift;
        let mut ch = Channel::new_with_budget(ec_w, ec_h, budget)?;
        ch.hshift = shift;
        ch.vshift = shift;
        let dst = ch.data_mut();
        match ec.data() {
            crate::api::ExtraChannelBuf::U8(d) => {
                if d.len() != ec_w * ec_h {
                    return Err(Error::InvalidInput(
                        "extra channel u8 length mismatch".into(),
                    ));
                }
                for (o, &v) in dst.iter_mut().zip(d.iter()) {
                    *o = v as i32;
                }
            }
            crate::api::ExtraChannelBuf::U16(d) => {
                if d.len() != ec_w * ec_h {
                    return Err(Error::InvalidInput(
                        "extra channel u16 length mismatch".into(),
                    ));
                }
                for (o, &v) in dst.iter_mut().zip(d.iter()) {
                    *o = v as i32;
                }
            }
            crate::api::ExtraChannelBuf::F32(d) => {
                if d.len() != ec_w * ec_h {
                    return Err(Error::InvalidInput(
                        "extra channel f32 length mismatch".into(),
                    ));
                }
                if ec.info().bit_depth.float_sample {
                    for (o, &v) in dst.iter_mut().zip(d.iter()) {
                        *o = super::float_pack::float_to_int_sample(
                            v,
                            ec.info().bit_depth.bits_per_sample,
                            ec.info().bit_depth.exponent_bits,
                        )
                        .map_err(|e| Error::InvalidInput(alloc::format!("{e:?}")))?;
                    }
                } else {
                    let scale = ((1u64 << ec.info().bit_depth.bits_per_sample.min(24)) - 1) as f32;
                    for (o, &v) in dst.iter_mut().zip(d.iter()) {
                        *o = (v.clamp(0.0, 1.0) * scale + 0.5) as i32;
                    }
                }
            }
        }
        out.push(ch);
    }
    Ok(out)
}
