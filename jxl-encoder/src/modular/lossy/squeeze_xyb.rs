// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Engine 1: XYB color space + SIMD Haar Squeeze + subband deadzone
//! quantization + XYB patch dictionary + Modular EPF restoration filter.

use super::framing::{
    GlobalTransformSpec, OwnedSection, SectionLayout, borrow_sections, build_file_header,
    write_modular_frame_sections,
};
use super::quant::{
    compute_extra_quantizer, compute_squeeze_xyb_quant_and_dz, quantize_channel_with_dz,
    resolve_modular_epf,
};
use super::tree_skeleton::build_lossy_multiplier_tree;
use super::{
    ContentAnalysis, LossyModularClass, LossyModularRequest, channel_exceeds_i16,
    resolve_group_size_shift,
};
use crate::bit_writer::BitWriter;
use crate::error::Result;
use crate::headers::frame_header::{BlendMode, Encoding, FrameHeader, FrameType, PATCHES_FLAG};
use crate::modular::channel::{Channel, ModularImage};
use crate::modular::predictor::{Predictor, WeightedPredictorParams};
use crate::modular::squeeze::{
    SqueezeParams, apply_squeeze_stop, default_squeeze_params_for_groups_dims,
};
use crate::vardct::patches::PatchesData;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

/// XYB integer scaling factors `[X, Y, B]` (exact powers of 2 in F16).
/// Matches libjxl `enc_modular.cc:755`: `dc_quant = [1/65536, 1/4096, 1/4096]`.
const XYB_ENC_FACTORS: [f32; 3] = [65536.0, 4096.0, 4096.0];

/// Maximum rounded XYB integer magnitude before Squeeze (`2^25`), ensuring
/// `B - Y` stays within `±2^26` and multi-level Haar Squeeze stays well inside
/// `|v| < 2^28` without integer overflow even on extreme HDR floats.
const MAX_XYB_QUANT_I32: f32 = (1i32 << 25) as f32;

/// Input pixel source for XYB Squeeze encoding: either pre-linearized f32 RGB
/// (for 16-bit, float, HDR, Display P3/custom gamma, Gray, CMYK) or packed sRGB
/// `u8` directly (skips allocating a full-image `3 * 4 * w * h` f32 buffer).
pub(crate) enum SqueezeRgbInput<'a> {
    LinearF32(&'a [f32]),
    SrgbU8 {
        data: &'a [u8],
        bpp: usize,
        bgr: bool,
    },
}

#[inline(always)]
fn round_clamp_xyb_i32(v: f32) -> i32 {
    let c = v.clamp(-MAX_XYB_QUANT_I32, MAX_XYB_QUANT_I32);
    if c < 0.0 {
        (c - 0.5) as i32
    } else {
        (c + 0.5) as i32
    }
}

/// Fill strip linear RGB planes `(rr, gg, bb)` for rows `y0..y0+rows` from either
/// pre-linearized f32 or packed sRGB u8.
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

/// Convert one horizontal strip `y0..y0+rows` into `(sx, sy, sb)` f32 XYB planes.
#[allow(clippy::too_many_arguments)]
fn convert_strip_to_xyb(
    input: &SqueezeRgbInput<'_>,
    y0: usize,
    rows: usize,
    w: usize,
    intensity_mul: f32,
    primaries_matrix: Option<[[f32; 3]; 3]>,
    srgb_lut: &[f32; 256],
    budget: Option<&Arc<crate::budget::MemoryBudget>>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let count = rows * w;
    let (mut rr, _gr) = crate::budget::try_alloc_vec_f32_dirty(budget, count)?;
    let (mut gg, _gg) = crate::budget::try_alloc_vec_f32_dirty(budget, count)?;
    let (mut bb, _gb) = crate::budget::try_alloc_vec_f32_dirty(budget, count)?;
    fill_strip_linear_rgb(
        input,
        y0,
        rows,
        w,
        intensity_mul,
        primaries_matrix,
        srgb_lut,
        &mut rr,
        &mut gg,
        &mut bb,
    );
    let (mut sx, _gx) = crate::budget::try_alloc_vec_f32_dirty(budget, count)?;
    let (mut sy, _gy) = crate::budget::try_alloc_vec_f32_dirty(budget, count)?;
    let (mut sb, _gz) = crate::budget::try_alloc_vec_f32_dirty(budget, count)?;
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

/// Encode a lossy modular frame using XYB color space + Haar Squeeze +
/// subband deadzone quantization + EPF restoration filter + optional XYB Patches.
pub(crate) fn encode_lossy_modular_squeeze_xyb(
    req: &LossyModularRequest<'_>,
    rgb_input: SqueezeRgbInput<'_>,
    extra_channels: Vec<Channel>,
    analysis: &ContentAnalysis,
) -> Result<(Vec<u8>, bool, u8)> {
    let w = req.width;
    let h = req.height;
    let n = w * h;
    crate::error::check_stop(req.stop)?;

    // Convert linear RGB (in source primaries) -> linear sRGB -> XYB via SIMD.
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

    // Exact F16-roundtripped dc_quant so encoder & decoder share identical InvDCQuant.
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

    // Honor explicit `with_patches(Some(false|true))`; otherwise enable automatically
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
                convert_strip_to_xyb(
                    &rgb_input,
                    y0,
                    rows,
                    w,
                    intensity_mul,
                    primaries_matrix,
                    &srgb_lut,
                    req.budget,
                )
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
    } else {
        // Fused strip RGB -> XYB -> i32 [Y, X, B-Y]: avoids 3 full-image f32 buffers.
        let strip_i32: Vec<(Vec<i32>, Vec<i32>, Vec<i32>)> =
            crate::parallel::parallel_map_result(num_strips, |si| {
                crate::error::check_stop(req.stop)?;
                let y0 = si * STRIP;
                let rows = (h - y0).min(STRIP);
                let count = rows * w;
                let (sx, sy, sb) = convert_strip_to_xyb(
                    &rgb_input,
                    y0,
                    rows,
                    w,
                    intensity_mul,
                    primaries_matrix,
                    &srgb_lut,
                    req.budget,
                )?;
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

    let has_alpha = !extra_channels.is_empty();
    let squeeze_alpha_ok = req.alpha_distance.is_some_and(|d| d > 0.0)
        && extra_channels.len() == 1
        && extra_channels[0].width() == w
        && extra_channels[0].height() == h;

    let mut channels = Vec::with_capacity(3 + extra_channels.len());
    channels.push(ch_y);
    channels.push(ch_x);
    channels.push(ch_by);
    for (ec_idx, mut ec) in extra_channels.into_iter().enumerate() {
        ec.component = (3 + ec_idx) as i32;
        channels.push(ec);
    }

    let mut image = ModularImage {
        channels,
        bit_depth: 12,
        is_grayscale: false,
        has_alpha,
    };

    let group_size_shift = resolve_group_size_shift(w, h, req.group_size_shift);
    let group_dim = 128usize << group_size_shift;
    let squeeze_ch_count = if squeeze_alpha_ok { 4 } else { 3 };

    let fallible = req.budget.is_some_and(|b| b.is_fallible());
    let squeeze_params = build_lossy_squeeze_params(&image, squeeze_ch_count, group_dim, fallible)?;
    let has_squeeze = !squeeze_params.is_empty();
    if has_squeeze {
        apply_squeeze_stop(&mut image, &squeeze_params, req.stop)?;
    }

    let layout = SectionLayout::partition(w, h, group_size_shift, &image.channels);

    let is_hybrid = eff_class == LossyModularClass::Hybrid
        && layout.num_groups > 1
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

    // Quantize global & LfGroup channels directly; quantize PassGroup channels either
    // uniformly (Photo) or per-group (Hybrid: tighter deadzone on UI/text groups).
    for i in 0..layout.global_cutoff {
        quantize_channel_with_dz(&mut image.channels[i], ch_quants[i], ch_dz[i]);
    }
    for &i in &layout.lf_indices {
        quantize_channel_with_dz(&mut image.channels[i], ch_quants[i], ch_dz[i]);
    }
    if !is_hybrid {
        for &i in &layout.pass_indices {
            quantize_channel_with_dz(&mut image.channels[i], ch_quants[i], ch_dz[i]);
        }
    }

    // Extract multi-group LfGroup and PassGroup tiles before moving global channels
    // out of `image.channels` (avoids cloning global channels).
    let (lf_sections, pass_sections) = if layout.num_groups > 1 {
        let lf_base = layout.lf_stream_base();
        let hf_base = layout.pass_stream_base();

        let mut lf_secs = Vec::with_capacity(layout.num_lf_groups);
        for lg in 0..layout.num_lf_groups {
            let lx = lg % layout.num_lf_groups_x;
            let ly = lg / layout.num_lf_groups_x;
            let mut chans = Vec::new();
            let mut qs = Vec::new();
            let mut preds = Vec::new();
            for &i in &layout.lf_indices {
                if let Some(c) = image.channels[i].extract_grid_cell(lx, ly, layout.lf_group_dim) {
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
            lf_secs.push(OwnedSection {
                stream_id: (lf_base + lg) as u32,
                channels: chans,
                quants: qs,
                predictors: preds,
            });
        }

        let pass_secs: Vec<OwnedSection> =
            crate::parallel::parallel_map_result(layout.num_groups, |g| {
                let gx = g % layout.num_groups_x;
                let gy = g / layout.num_groups_x;
                let ui_g = is_hybrid && analysis.group_is_ui.get(g).copied().unwrap_or(false);
                let mut chans = Vec::new();
                let mut qs = Vec::new();
                let mut preds = Vec::new();
                for &i in &layout.pass_indices {
                    if let Some(mut c) =
                        image.channels[i].extract_grid_cell(gx, gy, layout.group_dim)
                    {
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
        (lf_secs, pass_secs)
    } else {
        (Vec::new(), Vec::new())
    };

    // Move global channels directly into Section 0 without cloning.
    let mut g_q = Vec::with_capacity(layout.global_cutoff);
    let mut g_p = Vec::with_capacity(layout.global_cutoff);
    for (i, &q_i) in ch_quants.iter().enumerate().take(layout.global_cutoff) {
        let q = q_i as u32;
        g_q.push(q);
        // DC base channels (0..squeeze_ch_count) always use Gradient (homogeneous of degree 1
        // so (pixel - Gradient(q*neighbors)) is an exact multiple of q for any q >= 1).
        g_p.push(if i < squeeze_ch_count || q == 1 {
            Predictor::Gradient
        } else {
            Predictor::Zero
        });
    }
    image.channels.truncate(layout.global_cutoff);

    let mut owned_sections = Vec::with_capacity(layout.section_capacity());
    owned_sections.push(OwnedSection {
        stream_id: 0,
        channels: image.channels,
        quants: g_q,
        predictors: g_p,
    });
    owned_sections.extend(lf_sections);
    owned_sections.extend(pass_sections);

    if !exceeds_i16 {
        exceeds_i16 = owned_sections
            .iter()
            .any(|s| s.channels.iter().any(channel_exceeds_i16));
    }

    let section_refs = borrow_sections(&owned_sections);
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
        group_size_shift: layout.group_size_shift,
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

    // Emit XYB patch reference frame right before the main modular frame.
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
        layout.num_lf_groups,
        layout.num_groups,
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
