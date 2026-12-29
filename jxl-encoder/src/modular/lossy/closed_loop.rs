// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Engine 2: Non-Squeeze Closed-Loop Predictive Quantization in native
//! RGB/YCoCg RCT (or Grayscale), `xyb_encoded = false`.

use super::framing::{
    GlobalTransformSpec, OwnedSection, SectionLayout, borrow_sections, build_file_header,
    write_modular_frame_sections,
};
use super::quant::{
    closed_loop_quantize_channel_gradient, compute_closed_loop_quants, compute_extra_quantizer,
};
use super::tree_skeleton::build_lossy_multiplier_tree;
use super::{ContentAnalysis, LossyModularRequest, channel_exceeds_i16, resolve_group_size_shift};
use crate::bit_writer::BitWriter;
use crate::error::Result;
use crate::headers::frame_header::{BlendMode, Encoding, FrameHeader, FrameType};
use crate::modular::channel::ModularImage;
use crate::modular::predictor::{Predictor, WeightedPredictorParams};
use crate::modular::rct::RctType;
use alloc::vec;
use alloc::vec::Vec;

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

    let num_color = if image.is_grayscale { 1 } else { 3 };
    let use_rct = !image.is_grayscale
        && image.channels.len() >= 3
        && !req.float_sample
        && image.bit_depth < crate::modular::encode::RCT_BUDGET_LIMIT;

    if use_rct {
        crate::modular::rct::forward_rct_stop(&mut image.channels, 0, RctType::YCOCG, req.stop)?;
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

    let layout = SectionLayout::partition(w, h, group_size_shift, &image.channels);

    // Check pre-quantized channels (e.g. 16-bit YCoCg Co/Cg) before moving global channels out.
    let mut exceeds_i16 = image.channels.iter().any(channel_exceeds_i16);

    // Extract and quantize multi-group LfGroups and PassGroups before moving global channels.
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
                if let Some(mut c) =
                    image.channels[i].extract_grid_cell(lx, ly, layout.lf_group_dim)
                {
                    let q = ch_quants[i];
                    let (lo, hi) = ch_bounds[i];
                    closed_loop_quantize_channel_gradient(&mut c, q, dz, lo, hi, req.stop)?;
                    chans.push(c);
                    qs.push(q as u32);
                    preds.push(Predictor::Gradient);
                }
            }
            lf_secs.push(OwnedSection {
                stream_id: (lf_base + lg) as u32,
                channels: chans,
                quants: qs,
                predictors: preds,
            });
        }

        // PassGroups: crop + closed-loop quantize all groups in parallel via Rayon.
        let pass_secs: Vec<OwnedSection> =
            crate::parallel::parallel_map_result(layout.num_groups, |g| {
                let gx = g % layout.num_groups_x;
                let gy = g / layout.num_groups_x;
                let mut chans = Vec::new();
                let mut qs = Vec::new();
                let mut preds = Vec::new();
                for &i in &layout.pass_indices {
                    if let Some(mut c) =
                        image.channels[i].extract_grid_cell(gx, gy, layout.group_dim)
                    {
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
        (lf_secs, pass_secs)
    } else {
        (Vec::new(), Vec::new())
    };

    // Move global channels into Section 0 and closed-loop quantize in place (zero clones).
    image.channels.truncate(layout.global_cutoff);
    let mut g_q = Vec::with_capacity(layout.global_cutoff);
    let mut g_p = Vec::with_capacity(layout.global_cutoff);
    for (i, ch) in image.channels.iter_mut().enumerate() {
        let q = ch_quants[i];
        let (lo, hi) = ch_bounds[i];
        closed_loop_quantize_channel_gradient(ch, q, dz, lo, hi, req.stop)?;
        g_q.push(q as u32);
        g_p.push(Predictor::Gradient);
    }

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

    let file_header = build_file_header(req, false, exceeds_i16);
    let frame_header = FrameHeader {
        frame_type: FrameType::Regular,
        encoding: Encoding::Modular,
        xyb_encoded: false,
        do_ycbcr: false,
        flags: 0,
        group_size_shift: layout.group_size_shift,
        gaborish: false,
        epf_iters: 0,
        ec_upsampling: vec![1; req.extra_channel_infos.len()],
        ec_blend_modes: vec![BlendMode::Replace; req.extra_channel_infos.len()],
        ..Default::default()
    };

    let mut writer = BitWriter::new();
    file_header.write_with_icc(req.icc_profile, &mut writer)?;
    writer.zero_pad_to_byte();

    // LZ77 gives large gains on flat UI/text/vector art — enable from effort >= 3.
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
