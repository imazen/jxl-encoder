// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Request validation, color/metadata resolution, channel preparation, and
//! Engine 1 (XYB Squeeze) / Engine 2 (Closed-Loop Predictive) dispatch for
//! `LossyConfig::with_modular(true)`.

use super::*;
use crate::headers::color_encoding::{ColorEncoding, TransferFunction};
use crate::headers::extra_channels::{ExtraChannelInfo, ExtraChannelType};
use crate::headers::file_header::Orientation;
use crate::modular::channel::ModularImage;
use crate::modular::lossy::{
    ContentAnalysis, LossyModularRequest, SqueezeRgbInput, analyze_content_u8,
    encode_lossy_modular_closed_loop, encode_lossy_modular_squeeze_xyb, extra_channels_to_modular,
    resolve_group_size_shift, should_use_squeeze_xyb,
};

/// Admission & memory-budget preflight for `LossyConfig::with_modular(true)`.
///
/// Uses the exact same calibrated [`crate::heuristics::estimate_encode_lossy_modular_threaded`]
/// band as `LossyConfig::estimate_encode` / `LossyConfig::estimate_peak_memory_bytes`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_preflight_lossy_modular(
    width: u32,
    height: u32,
    input_bpp: u8,
    has_alpha: bool,
    effort: u8,
    requested_threads: usize,
    admission_only: bool,
    limits: Option<&Limits>,
) -> Result<EncodePreflight> {
    let budget_cap = limits
        .and_then(|l| l.max_memory_bytes())
        .unwrap_or(Limits::default_max_memory_bytes(false));
    let fallible = limits.is_some_and(|l| l.fallible_alloc());
    let overflow = || {
        at!(EncodeError::LimitExceeded {
            message: format!("image {width}x{height} too large for working-set estimate"),
        })
    };
    let est_at = |threads: usize| -> Result<u64> {
        crate::heuristics::estimate_encode_lossy_modular_threaded(
            width, height, input_bpp, has_alpha, effort, threads,
        )
        .map(|e| e.peak_memory_bytes)
        .ok_or_else(overflow)
    };
    let start = if requested_threads == 0 {
        ambient_thread_count()
    } else {
        requested_threads
    }
    .max(1);
    let est_t1 = est_at(1)?;
    if est_t1 > budget_cap {
        return Err(at!(EncodeError::LimitExceeded {
            message: format!(
                "estimated peak working set {est_t1} bytes for {width}x{height} \
                 lossy modular effort {effort} (minimum-thread floor) exceeds memory \
                 budget cap {budget_cap}; raise the cap via \
                 Limits::with_max_memory_bytes if this encode is intended"
            ),
        }));
    }
    let (threads, estimate_threads, estimated_peak_bytes) = if admission_only {
        (requested_threads, 1, est_t1)
    } else {
        preflight_thread_walkdown(requested_threads, start, budget_cap, est_at)?
    };
    Ok(EncodePreflight {
        budget: crate::budget::MemoryBudget::with_alloc_policy(budget_cap, fallible),
        threads,
        estimated_peak_bytes,
        effective_threads: if cfg!(feature = "parallel") {
            estimate_threads
        } else {
            1
        },
        sectioned_tree_estimate: false,
        bound: false,
    })
}

struct ResolvedModularMetadata<'a> {
    color_encoding: ColorEncoding,
    icc_profile: Option<&'a [u8]>,
    orientation: Orientation,
    intensity_target: f32,
    min_nits: f32,
    relative_to_max_display: bool,
    linear_below: f32,
    intrinsic_size: Option<(u32, u32)>,
}

impl<'a> EncodeRequest<'a> {
    pub(super) fn encode_lossy_modular(
        &self,
        cfg: &LossyConfig,
        pixels: &[u8],
        budget: &alloc::sync::Arc<crate::budget::MemoryBudget>,
    ) -> core::result::Result<(Vec<u8>, EncodeStats), EncodeError> {
        self.validate_lossy_modular_config(cfg)?;

        let w = self.width as usize;
        let h = self.height as usize;
        let meta = self.resolve_lossy_modular_metadata();
        let analysis = self.analyze_lossy_modular_content(cfg, pixels, w, h)?;

        let is_integer_sdr = matches!(
            self.layout,
            PixelLayout::Rgb8
                | PixelLayout::Rgba8
                | PixelLayout::Bgr8
                | PixelLayout::Bgra8
                | PixelLayout::Gray8
                | PixelLayout::GrayAlpha8
                | PixelLayout::Rgb16
                | PixelLayout::Rgba16
                | PixelLayout::Gray16
                | PixelLayout::GrayAlpha16
        );
        let bit_depth = self
            .bits_per_sample
            .unwrap_or(if self.layout.is_16bit() { 16 } else { 8 });
        let sbd = self.layout.source_bit_depth();
        let source_bit_depth = if sbd.0 { Some(sbd) } else { None };
        let (float_sample, exponent_bits) = self
            .layout
            .lossless_float_bit_depth()
            .map_or((false, 0), |(_, eb)| (true, eb));

        let lz77_method = cfg.lz77_method.unwrap_or(if cfg.effort >= 9 {
            Lz77Method::Optimal
        } else if cfg.effort >= 8 {
            Lz77Method::Greedy
        } else {
            Lz77Method::Rle
        });

        let mod_req = LossyModularRequest {
            width: w,
            height: h,
            distance: cfg.distance,
            effort: cfg.effort,
            modular_squeeze: cfg.modular_squeeze,
            group_size_shift: cfg.modular_group_size_shift,
            alpha_distance: cfg.alpha_distance,
            epf_level: cfg.epf_level as i32,
            patches_override: cfg.patches,
            lz77_override: cfg.lz77,
            lz77_method,
            is_grayscale: self.layout.is_grayscale(),
            bit_depth,
            float_sample,
            exponent_bits,
            source_bit_depth,
            color_encoding: meta.color_encoding,
            icc_profile: meta.icc_profile,
            orientation: meta.orientation,
            intensity_target: meta.intensity_target,
            min_nits: meta.min_nits,
            relative_to_max_display: meta.relative_to_max_display,
            linear_below: meta.linear_below,
            intrinsic_size: meta.intrinsic_size,
            extra_channel_infos: Vec::new(),
            content_hint: cfg.content_class,
            budget: Some(budget),
            stop: self.stop,
        };

        let (data, needs_modular_32bit, frame_level) =
            if should_use_squeeze_xyb(&mod_req, is_integer_sdr) {
                self.encode_lossy_modular_squeeze(
                    cfg, mod_req, pixels, w, h, bit_depth, &analysis, budget,
                )?
            } else {
                self.encode_lossy_modular_closed_loop_req(
                    cfg, mod_req, pixels, w, h, bit_depth, &analysis, budget,
                )?
            };

        let stats = EncodeStats {
            mode: EncodeMode::Lossy,
            needs_modular_32bit,
            needs_frame_level10: frame_level == 10,
            gaborish: false,
            ans: true,
            ..Default::default()
        };
        Ok((data, stats))
    }

    fn validate_lossy_modular_config(
        &self,
        cfg: &LossyConfig,
    ) -> core::result::Result<(), EncodeError> {
        if cfg.lossy_tuning == LossyTuning::AdaptiveRdo {
            return Err(EncodeError::InvalidConfig {
                message: "LossyConfig::with_modular(true) cannot be combined with AdaptiveRdo"
                    .into(),
            });
        }
        if !cfg.chroma_subsampling.is_full() {
            return Err(EncodeError::InvalidConfig {
                message: format!(
                    "LossyConfig::with_modular(true) does not support chroma subsampling {}",
                    cfg.chroma_subsampling.tag()
                ),
            });
        }
        if cfg.resampling > 1 || cfg.already_downsampled {
            return Err(EncodeError::InvalidConfig {
                message: "LossyConfig::with_modular(true) does not support resampling or \
                          already_downsampled"
                    .into(),
            });
        }
        if cfg.noise || cfg.photon_noise_iso.is_some() || cfg.manual_noise_lut.is_some() {
            return Err(EncodeError::InvalidConfig {
                message: "LossyConfig::with_modular(true) does not support noise synthesis".into(),
            });
        }
        if cfg.progressive != ProgressiveMode::Single {
            return Err(EncodeError::InvalidConfig {
                message:
                    "LossyConfig::with_modular(true) does not support VarDCT progressive modes"
                        .into(),
            });
        }
        if cfg.lf_frame || cfg.progressive_dc > 0 {
            return Err(EncodeError::InvalidConfig {
                message: "LossyConfig::with_modular(true) does not support LF frames / \
                          progressive_dc"
                    .into(),
            });
        }
        if cfg.group_order.is_some_and(|g| g != 0) || cfg.center_first {
            return Err(EncodeError::InvalidConfig {
                message: "LossyConfig::with_modular(true) does not support non-default group \
                          ordering"
                    .into(),
            });
        }
        #[cfg(feature = "rate-control")]
        if self.rate_control.is_some() {
            return Err(EncodeError::InvalidConfig {
                message: "LossyConfig::with_modular(true) requires distance-based encoding".into(),
            });
        }

        // Refuse duplicate Alpha extra channel alongside an alpha-carrying pixel layout
        // (mirrors VarDCT's check).
        if self.layout.has_alpha() {
            for ec in self.extra_channels.iter() {
                if matches!(ec.info().ec_type, ExtraChannelType::Alpha) {
                    return Err(EncodeError::InvalidInput {
                        message: "Alpha extra channel conflicts with the pixel layout's alpha \
                                 (use a non-Alpha layout or omit the extra)"
                            .to_string(),
                    });
                }
            }
        }
        Ok(())
    }

    fn resolve_lossy_modular_metadata(&self) -> ResolvedModularMetadata<'a> {
        let color_encoding = if let Some(ce) = self.color_encoding.clone() {
            ce
        } else if let Some(gamma) = self.source_gamma {
            if self.layout.is_grayscale() {
                ColorEncoding::gray_with_gamma(gamma)
            } else {
                ColorEncoding::with_gamma(gamma)
            }
        } else {
            match self.layout.implied_transfer_function() {
                Some(TransferFunction::Pq) => ColorEncoding::bt2100_pq(),
                Some(TransferFunction::Hlg) => ColorEncoding::bt2100_hlg(),
                Some(TransferFunction::Bt709) => ColorEncoding {
                    transfer_function: TransferFunction::Bt709,
                    ..ColorEncoding::srgb()
                },
                Some(TransferFunction::Linear) => {
                    if self.layout.is_grayscale() {
                        ColorEncoding {
                            transfer_function: TransferFunction::Linear,
                            ..ColorEncoding::gray()
                        }
                    } else {
                        ColorEncoding::linear_srgb()
                    }
                }
                _ => {
                    if self.layout.is_grayscale() {
                        ColorEncoding::gray()
                    } else {
                        ColorEncoding::srgb()
                    }
                }
            }
        };

        let mut intensity_target = match color_encoding.transfer_function {
            TransferFunction::Pq => 10_000.0,
            TransferFunction::Hlg => 1_000.0,
            _ => 255.0,
        };
        let mut orientation = Orientation::Identity;
        let mut min_nits = 0.0f32;
        let mut relative_to_max_display = false;
        let mut linear_below = 0.0f32;
        let mut intrinsic_size = None;
        let icc_profile = self.metadata.and_then(|m| m.icc_profile);
        if let Some(meta) = self.metadata {
            orientation = meta.orientation;
            if let Some(it) = meta.intensity_target {
                intensity_target = it;
            }
            if let Some(mn) = meta.min_nits {
                min_nits = mn;
            }
            if let Some(r) = meta.relative_to_max_display {
                relative_to_max_display = r;
            }
            if let Some(lb) = meta.linear_below {
                linear_below = lb;
            }
            if meta.intrinsic_size.is_some() {
                intrinsic_size = meta.intrinsic_size;
            }
        }
        if let Some(it) = self.intensity_target {
            intensity_target = it;
        }
        if let Some(mn) = self.min_nits {
            min_nits = mn;
        }
        if let Some(r) = self.relative_to_max_display {
            relative_to_max_display = r;
        }
        if let Some(lb) = self.linear_below {
            linear_below = lb;
        }

        ResolvedModularMetadata {
            color_encoding,
            icc_profile,
            orientation,
            intensity_target,
            min_nits,
            relative_to_max_display,
            linear_below,
            intrinsic_size,
        }
    }

    fn analyze_lossy_modular_content(
        &self,
        cfg: &LossyConfig,
        pixels: &[u8],
        w: usize,
        h: usize,
    ) -> core::result::Result<ContentAnalysis, EncodeError> {
        let gshift = resolve_group_size_shift(w, h, cfg.modular_group_size_shift) as usize;
        let group_dim = 128usize << gshift;
        match self.layout {
            PixelLayout::Rgb8 | PixelLayout::Bgr8 => {
                analyze_content_u8(pixels, w, h, 3, false, group_dim, self.stop)
            }
            PixelLayout::Rgba8 | PixelLayout::Bgra8 => {
                analyze_content_u8(pixels, w, h, 4, false, group_dim, self.stop)
            }
            PixelLayout::Gray8 => analyze_content_u8(pixels, w, h, 1, true, group_dim, self.stop),
            PixelLayout::GrayAlpha8 => {
                analyze_content_u8(pixels, w, h, 2, true, group_dim, self.stop)
            }
            _ => Ok(ContentAnalysis::photo(
                w.div_ceil(group_dim) * h.div_ceil(group_dim),
            )),
        }
        .map_err(EncodeError::from)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lossy_modular_squeeze(
        &self,
        cfg: &LossyConfig,
        mut mod_req: LossyModularRequest<'_>,
        pixels: &[u8],
        w: usize,
        h: usize,
        bit_depth: u32,
        analysis: &ContentAnalysis,
        budget: &alloc::sync::Arc<crate::budget::MemoryBudget>,
    ) -> core::result::Result<(Vec<u8>, bool, u8), EncodeError> {
        // Fast zero-allocation sRGB u8 path: skips allocating a full-image 12 B/px
        // `linear_rgb: Vec<f32>` buffer when input is pure sRGB-transfer u8 (no
        // custom gamma, no ICC, no row stride).
        let can_fast_srgb_u8 = matches!(self.layout, PixelLayout::Rgb8 | PixelLayout::Bgr8)
            && mod_req.color_encoding.transfer_function == TransferFunction::Srgb
            && mod_req.color_encoding.gamma.is_none()
            && self.source_gamma.is_none()
            && self.row_stride.is_none()
            && self.metadata.and_then(|m| m.icc_profile).is_none();

        if can_fast_srgb_u8 {
            mod_req.extra_channel_infos = self
                .extra_channels
                .iter()
                .map(|ec| ec.info.clone())
                .collect();
            let extra_mod =
                extra_channels_to_modular(self.extra_channels, w, h, Some(budget), self.stop)
                    .map_err(EncodeError::from)?;
            return encode_lossy_modular_squeeze_xyb(
                &mod_req,
                SqueezeRgbInput::SrgbU8 {
                    data: pixels,
                    bpp: 3,
                    bgr: matches!(self.layout, PixelLayout::Bgr8),
                },
                extra_mod,
                analysis,
            )
            .map_err(EncodeError::from);
        }

        let LossyPixels {
            mut linear_rgb,
            alpha,
            synthesised_black_u8,
            synthesised_black_u16,
            ..
        } = self.prepare_lossy_pixels(cfg, pixels, w, h, budget)?;

        // Honor `NonFiniteAction` identically to VarDCT.
        match cfg.non_finite_action {
            NonFiniteAction::Error => {
                if !jxl_simd::is_finite_plane(&linear_rgb) {
                    return Err(EncodeError::InvalidInput {
                        message: "non-finite (NaN / ±Inf) value detected in linear-RGB \
                                  input. Use LossyConfig::with_non_finite_action(\
                                  NonFiniteAction::Sanitize) to silently scrub non-finite \
                                  values to 0.0 instead."
                            .into(),
                    });
                }
            }
            NonFiniteAction::Sanitize => {
                let _ = jxl_simd::sanitize_finite(&mut linear_rgb);
            }
        }

        let lossy_alpha = cfg.alpha_distance.is_some_and(|d| d > 0.0);
        let (alpha_u16, alpha_float) = self.extract_lossy_alpha_planes(pixels, lossy_alpha, true);

        if cfg.simplify_invisible
            && !self.premultiplied_alpha
            && let Some(alpha_buf) =
                exact_alpha_visibility(self.layout, pixels, alpha_u16.as_deref())
                    .as_ref()
                    .or(alpha.as_ref())
            && crate::vardct::simplify_invisible::has_any_invisible_pixels(alpha_buf)
        {
            crate::vardct::simplify_invisible::simplify_invisible_rgb(
                &mut linear_rgb,
                alpha_buf,
                w,
                h,
                false,
            );
        }

        let mut extras_vec: Vec<ExtraChannel<'_>> = Vec::new();
        if let Some(ref k_u8) = synthesised_black_u8 {
            let mut black = ExtraChannel::black(k_u8);
            black.info.bit_depth.bits_per_sample = self.bits_per_sample.unwrap_or(8);
            extras_vec.push(black);
        }
        if let Some(ref k_u16) = synthesised_black_u16 {
            let mut black = ExtraChannel::black_u16(k_u16);
            black.info.bit_depth.bits_per_sample = self.bits_per_sample.unwrap_or(16);
            extras_vec.push(black);
        }
        if self.layout.has_alpha() {
            if let Some(ref a16) = alpha_u16 {
                extras_vec.push(ExtraChannel::from_alpha_u16(
                    a16,
                    self.premultiplied_alpha,
                    bit_depth,
                ));
            } else if let Some(ref af) = alpha_float {
                let ec = match af {
                    AlphaPlane::U16(a) => {
                        ExtraChannel::from_alpha_u16(a, self.premultiplied_alpha, 16)
                    }
                    AlphaPlane::F16(a) => ExtraChannel::from_alpha_f16(a, self.premultiplied_alpha),
                    AlphaPlane::F32(a) => ExtraChannel::from_alpha_f32(a, self.premultiplied_alpha),
                };
                extras_vec.push(ec);
            } else if let Some(ref a8) = alpha {
                extras_vec.push(ExtraChannel::from_alpha_buf(a8, self.premultiplied_alpha));
            }
        }
        for ec in self.extra_channels.iter() {
            extras_vec.push(ec.clone());
        }
        // Derive `extra_channel_infos` directly from `extras_vec` so FileHeader
        // bit-depth/type metadata and encoded sample buffers can never disagree.
        mod_req.extra_channel_infos = extras_vec.iter().map(|ec| ec.info.clone()).collect();

        let extra_mod = extra_channels_to_modular(&extras_vec, w, h, Some(budget), self.stop)
            .map_err(EncodeError::from)?;
        encode_lossy_modular_squeeze_xyb(
            &mod_req,
            SqueezeRgbInput::LinearF32(&linear_rgb),
            extra_mod,
            analysis,
        )
        .map_err(EncodeError::from)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lossy_modular_closed_loop_req(
        &self,
        cfg: &LossyConfig,
        mut mod_req: LossyModularRequest<'_>,
        pixels: &[u8],
        w: usize,
        h: usize,
        bit_depth: u32,
        analysis: &ContentAnalysis,
        budget: &alloc::sync::Arc<crate::budget::MemoryBudget>,
    ) -> core::result::Result<(Vec<u8>, bool, u8), EncodeError> {
        let budget_opt = Some(budget);
        let mut image = match self.layout {
            PixelLayout::Rgb8 => {
                ModularImage::from_rgb8_with_budget(pixels, w, h, budget_opt, self.stop)
            }
            PixelLayout::Rgba8 => {
                ModularImage::from_rgba8_with_budget(pixels, w, h, budget_opt, self.stop)
            }
            PixelLayout::Bgr8 => ModularImage::from_rgb8_with_budget(
                &bgr_to_rgb(pixels, 3, self.stop),
                w,
                h,
                budget_opt,
                self.stop,
            ),
            PixelLayout::Bgra8 => ModularImage::from_rgba8_with_budget(
                &bgr_to_rgb(pixels, 4, self.stop),
                w,
                h,
                budget_opt,
                self.stop,
            ),
            PixelLayout::Gray8 => ModularImage::from_gray8(pixels, w, h),
            PixelLayout::GrayAlpha8 => ModularImage::from_grayalpha8(pixels, w, h),
            PixelLayout::Rgb16 => ModularImage::from_rgb16_native_stop(pixels, w, h, self.stop),
            PixelLayout::Rgba16 => ModularImage::from_rgba16_native_stop(pixels, w, h, self.stop),
            PixelLayout::Gray16 => ModularImage::from_gray16_native(pixels, w, h),
            PixelLayout::GrayAlpha16 => ModularImage::from_grayalpha16_native(pixels, w, h),
            other => {
                return Err(EncodeError::UnsupportedPixelLayout(other));
            }
        }
        .map_err(EncodeError::from)?;
        image.bit_depth = bit_depth;

        // Build extra-channel info metadata list (layout alpha first, then caller extras).
        let mut extra_infos: Vec<ExtraChannelInfo> = Vec::new();
        if self.layout.has_alpha() {
            let mut ai = ExtraChannelInfo::alpha();
            ai.alpha_associated = self.premultiplied_alpha;
            if let Some((fb, fe)) = self.layout.lossless_float_bit_depth() {
                ai.bit_depth = crate::headers::file_header::BitDepth {
                    float_sample: true,
                    bits_per_sample: fb,
                    exponent_bits: fe,
                };
            } else {
                ai.bit_depth.bits_per_sample = bit_depth;
            }
            extra_infos.push(ai);
        }
        for ec in self.extra_channels.iter() {
            extra_infos.push(ec.info.clone());
        }
        mod_req.extra_channel_infos = extra_infos;

        // Simplify invisible pixels on straight RGBA/GrayAlpha for smaller closed-loop streams.
        if cfg.simplify_invisible && image.has_alpha && !self.premultiplied_alpha {
            let alpha_idx = image.channels.len() - 1;
            let alpha_plane: Vec<i32> = image.channels[alpha_idx].data().to_vec();
            if alpha_plane.contains(&0) {
                for ch in &mut image.channels[..alpha_idx] {
                    let plane = ch.data_mut();
                    let mut last_vis = 0i32;
                    for (px, &a) in plane.iter_mut().zip(alpha_plane.iter()) {
                        if a == 0 {
                            *px = last_vis;
                        } else {
                            last_vis = *px;
                        }
                    }
                }
            }
        }

        // Convert and append caller extra channels with full bit-depth, budget, and stop support.
        if !self.extra_channels.is_empty() {
            let extra_mod =
                extra_channels_to_modular(self.extra_channels, w, h, budget_opt, self.stop)
                    .map_err(EncodeError::from)?;
            image.channels.extend(extra_mod);
        }

        encode_lossy_modular_closed_loop(&mod_req, image, analysis).map_err(EncodeError::from)
    }
}
