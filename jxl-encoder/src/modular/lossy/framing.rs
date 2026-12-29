// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Shared frame header construction, group/section partitioning, and parallel
//! ANS + LZ77 section serialization for lossy modular frames.

use super::LossyModularRequest;
use super::tree_collect::collect_lossy_section_tokens;
use super::tree_skeleton::LossySection;
use crate::bit_writer::BitWriter;
use crate::entropy_coding::ans::ANSHistogramStrategy;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_coarse_stop,
    build_entropy_code_ans_from_token_groups_with_strategy_stop, write_entropy_code_ans,
    write_tokens_ans_stop,
};
use crate::entropy_coding::lz77::{Lz77Method, Lz77Params, apply_lz77_stop, write_lz77_header};
use crate::entropy_coding::token::Token as AnsToken;
use crate::error::Result;
use crate::headers::color_encoding::{ColorEncoding, ColorSpace};
use crate::headers::file_header::{BitDepth, FileHeader};
use crate::headers::frame_header::FrameHeader;
use crate::modular::channel::Channel;
use crate::modular::encode::{
    write_rct_transform, write_squeeze_transform, write_tree, write_wp_header,
};
use crate::modular::ma_libjxl::NUM_QUANT_TABLES;
use crate::modular::predictor::{Predictor, WeightedPredictorParams};
use crate::modular::rct::RctType;
use crate::modular::squeeze::SqueezeParams;
use crate::modular::tree::Tree;
use crate::vardct::patches::PatchesData;
use alloc::sync::Arc;
use alloc::vec::Vec;

/// Global transforms written in `LfGlobal`'s GroupHeader.
pub(super) enum GlobalTransformSpec {
    None,
    Rct(RctType),
    Squeeze(Vec<SqueezeParams>),
}

impl GlobalTransformSpec {
    pub(super) fn write(&self, w: &mut BitWriter) -> Result<()> {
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
pub(super) struct OwnedSection {
    pub stream_id: u32,
    pub channels: Vec<Channel>,
    pub quants: Vec<u32>,
    pub predictors: Vec<Predictor>,
}

/// Multi-group section grid geometry and spec G.1.3 channel partitioning.
pub(super) struct SectionLayout {
    pub group_size_shift: u32,
    pub group_dim: usize,
    pub lf_group_dim: usize,
    pub num_groups_x: usize,
    pub num_groups: usize,
    pub num_lf_groups_x: usize,
    pub num_lf_groups: usize,
    pub global_cutoff: usize,
    pub lf_indices: Vec<usize>,
    pub pass_indices: Vec<usize>,
}

impl SectionLayout {
    /// Compute group grid dimensions and partition `channels` into Global
    /// (`0..global_cutoff`), LfGroup (`lf_indices`), and PassGroup (`pass_indices`)
    /// per JXL spec G.1.3.
    pub(super) fn partition(
        w: usize,
        h: usize,
        group_size_shift: u32,
        channels: &[Channel],
    ) -> Self {
        let group_dim = 128usize << group_size_shift;
        let lf_group_dim = group_dim * 8;
        let num_groups_x = w.div_ceil(group_dim);
        let num_groups = num_groups_x * h.div_ceil(group_dim);
        let num_lf_groups_x = w.div_ceil(lf_group_dim);
        let num_lf_groups = num_lf_groups_x * h.div_ceil(lf_group_dim);

        let global_cutoff = if num_groups == 1 {
            channels.len()
        } else {
            channels
                .iter()
                .position(|c| c.width() > group_dim || c.height() > group_dim)
                .unwrap_or(channels.len())
        };
        let (lf_indices, pass_indices): (Vec<usize>, Vec<usize>) = (global_cutoff..channels.len())
            .partition(|&i| channels[i].hshift.min(channels[i].vshift) >= 3);

        Self {
            group_size_shift,
            group_dim,
            lf_group_dim,
            num_groups_x,
            num_groups,
            num_lf_groups_x,
            num_lf_groups,
            global_cutoff,
            lf_indices,
            pass_indices,
        }
    }

    #[inline]
    pub(super) fn section_capacity(&self) -> usize {
        if self.num_groups == 1 {
            1
        } else {
            1 + self.num_lf_groups + self.num_groups
        }
    }

    #[inline]
    pub(super) fn lf_stream_base(&self) -> usize {
        1 + self.num_lf_groups
    }

    #[inline]
    pub(super) fn pass_stream_base(&self) -> usize {
        1 + 3 * self.num_lf_groups + NUM_QUANT_TABLES
    }
}

/// Borrow `OwnedSection`s as [`LossySection`] views for tree learning and token collection.
pub(super) fn borrow_sections(owned: &[OwnedSection]) -> Vec<LossySection<'_>> {
    owned
        .iter()
        .map(|s| LossySection {
            stream_id: s.stream_id,
            channels: &s.channels,
            quants: &s.quants,
            predictors: &s.predictors,
        })
        .collect()
}

/// Build the JXL `FileHeader` for a lossy modular frame.
pub(super) fn build_file_header(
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

/// Write TOC + all encoded modular sections for a single-group or multi-group frame.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_modular_frame_sections(
    writer: &mut BitWriter,
    frame_header: &FrameHeader,
    patches: Option<&PatchesData>,
    num_extra_channels: usize,
    dc_quant_custom: Option<[f32; 3]>,
    tree: &Tree,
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

    // Parallel token collection across all non-empty sections.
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

    // Optional LZ77 per section (parallelized), reusing the winning ANS code at e8+.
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

        if lz_results.iter().any(Option::is_some) {
            if effort >= 8 {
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
        crate::modular::section::write_ans_modular_header(&mut global_w, &code)?;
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
        writer.write(1, 0)?; // permuted_toc = false
        writer.zero_pad_to_byte();
        crate::vardct::lf_frame::write_toc_entry(writer, global_bytes.len() as u32)?;
        writer.zero_pad_to_byte();
        writer.append_bytes(&global_bytes)?;
        return Ok(());
    }

    // Multi-group: encode LfGroups (1..=num_lf_groups) and PassGroups (1+num_lf_groups..)
    // in parallel via Rayon.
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
