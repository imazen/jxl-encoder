// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! General [`zenpsy_api`] integration for the VarDCT perceptual quantization loop.
//!
//! Adapts any [`zenpsy_api::PrepareReference`] metric to JXL's iterative
//! perceptual loop over [`zenpixels::PlanarView`] (zero-copy independently
//! strided planar f32 linear RGB, ignoring padded gutter samples), zero-copy
//! scratch lending ([`PreparedReference::with_evaluation`]), polarity
//! conversion ([`zenpsy_api::ScoreSpec::loss`]), arbitrary [`zenpsy_api::MapGrid`]
//! reduction, pre-allocation [`crate::Limits`] budget accounting, transient
//! scratch shedding ([`WarmReference::release_scratch`]), and
//! fixed-point early termination ([`WarmReference::is_deterministic`]).

use alloc::{
    borrow::Cow,
    format,
    string::{String, ToString},
    vec::Vec,
};
use zenpsy_api::{
    self as psy, ErrorKind, EvalOpts, FrameView, InputFormatPreference, MapView, MetricError,
    PrepareReference, PreparedReference, WarmReference,
    zenpixels::{
        ColorSpace, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView,
        Primaries as ZpPrimaries, SampleStride, SampleType, SignalRange, Transfer as ZpTransfer,
        formats,
    },
};

use super::{ExternalLoopMetric, ExternalMetric};
use crate::headers::color_encoding::{
    ColorEncoding, ColorSpace as JxlColorSpace, Primaries as JxlPrimaries,
    TransferFunction as JxlTransfer, WhitePoint as JxlWhitePoint,
};
use crate::vardct::ac_strategy::AcStrategyMap;
use crate::vardct::common::BLOCK_DIM;

/// Default butteraugli tile norm multiplier matching libjxl's `TileDistMap`.
const BUTTER_K_TILE_NORM: f32 = 1.2;

/// Calibrated Revision-7 `zensim-a` tile multiplier (L2 / linear amplitude).
const ZENSIM_A_K_TILE_NORM: f32 = 0.90;

/// How [`PsyLoopMetric`] maps a [`zenpsy_api`] metric's scalar score and
/// spatial map onto JXL's per-block quantizer refinement loop.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum PsySteeringPolicy {
    /// Inspect `Metric::id()` automatically:
    /// - `"butteraugli"` → [`Self::Butteraugli`] (bit-identical to native butteraugli)
    /// - `"margarine"` (with default `"diffmap"`) → [`Self::Butteraugli`] (row-streamed
    ///   Butteraugli-lineage `d` scale)
    /// - Any other ordered metric with finite `perfect()` → metric-agnostic
    ///   spread-calibrated RMS amplitude steering with active bit-mass centering
    ///   and closed-loop rate feedback (use [`PsyLoopMetric::with_policy`] with
    ///   [`Self::PowerLaw`] or [`Self::RelativeToScore`] to opt into manual steering)
    #[default]
    Auto,
    /// Native butteraugli distance scale (`L16` per-block norm, `k_tile_norm = 1.2`,
    /// direct JXL `target_distance`). Bit-identical to JXL's built-in CPU butteraugli
    /// backend for full-resolution pixel-aligned `f32` maps.
    Butteraugli,
    /// Calibrated Revision-7 `zensim-a` (`ZensimProfile::A`) steering policy:
    /// linear-amplitude (`sqrt`) `L2` block reduction with `k_tile_norm = 0.90`.
    ZensimA,
    /// Generic policy for any ordered metric with a finite `perfect()` value:
    /// uses `L2` block reduction and normalizes spatial map cells relative to
    /// the frame's headline loss so the loop steers uniformly regardless of
    /// native score range.
    RelativeToScore {
        /// Multiplier applied to each block's reduced distortion (`1.0` = neutral).
        tile_scale: f32,
        /// Optional target loss in the metric's lower-is-better loss units
        /// (`None` uses the encoder's `target_distance` or caller override).
        target_loss: Option<f32>,
    },
    /// Direct calibrated power-law block reduction onto JXL `target_distance` units:
    ///
    /// `tile_dist[block] = scale * (mean_{pixel in block} (loss^exponent)^block_p_norm)^(1 / block_p_norm)`
    ///
    /// Unlike [`Self::RelativeToScore`], this policy is strictly local and image-size
    /// invariant (no division by global `mean_rms` or rescaling by `frame_loss`), matching
    /// the equilibrium assumption (`tile_dist == target_distance`) of JXL's VarDCT loop.
    PowerLaw {
        /// Multiplier mapping compressed block amplitude onto JXL `target_distance` units.
        scale: f32,
        /// Per-sample amplitude compression exponent (`1.0` = linear, `0.5` = sqrt).
        exponent: f32,
        /// Per-block spatial Lp pooling order (`2.0` = RMS, `4.0` = L4, `8.0` = L8, `16.0` = L16).
        block_p_norm: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ResolvedSteering {
    Butteraugli,
    Lagrangian {
        block_p_norm: f32,
    },
    ZensimA,
    RelativeToScore {
        tile_scale: f32,
    },
    PowerLaw {
        scale: f32,
        exponent: f32,
        block_p_norm: f32,
    },
}

/// Adapter bridging any [`zenpsy_api::PrepareReference`] metric into
/// JXL's VarDCT perceptual quantization loop with zero-copy strided planar
/// ingress and zero-copy borrowed map reduction.
pub struct PsyLoopMetric<M: PrepareReference> {
    metric: M,
    prepared: Option<PreparedReference<M::Prepared>>,
    score_key: Option<Cow<'static, str>>,
    map_key: Option<Cow<'static, str>>,
    policy: PsySteeringPolicy,
    lagrangian_block_p_norm: f32,
    color: ColorSpace,
    is_sdr_srgb: bool,
    intensity_target: f32,
    f32_scratch: Vec<f32>,
}

impl<M: PrepareReference> PsyLoopMetric<M> {
    /// Wrap a [`zenpsy_api::PrepareReference`] metric with
    /// [`PsySteeringPolicy::Auto`].
    pub fn new(metric: M) -> Self {
        Self {
            metric,
            prepared: None,
            score_key: None,
            map_key: None,
            policy: PsySteeringPolicy::Auto,
            lagrangian_block_p_norm: 2.0,
            color: ColorSpace::LINEAR_SRGB,
            is_sdr_srgb: true,
            intensity_target: 80.0,
            f32_scratch: Vec::new(),
        }
    }

    /// Select a specific named scalar output instead of the metric's headline
    /// (first) score.
    pub fn with_score_key(mut self, key: impl Into<Cow<'static, str>>) -> Self {
        self.score_key = Some(key.into());
        self
    }

    /// Select a specific named spatial map instead of `Metric::primary_map_key()`
    /// / the first returned native map.
    pub fn with_map_key(mut self, key: impl Into<Cow<'static, str>>) -> Self {
        self.map_key = Some(key.into());
        self
    }

    /// Override how scalar scores and map samples are reduced into block
    /// quantizer updates.
    pub fn with_policy(mut self, policy: PsySteeringPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Override the per-block Minkowski spatial pooling order `p` used by
    /// generic Lagrangian (`PsySteeringPolicy::Auto`) steering (`2.0` = RMS,
    /// `4.0` = L4, `8.0` = L8, `16.0` = L16; clamped to `1.0..=16.0`).
    ///
    /// Preserves degree-1 amplitude homogeneity (`(mean(amp^p))^(1/p)`) while
    /// controlling intra-block sensitivity to localized peak ringing/blocking
    /// artifacts without altering the metric's own spatial map.
    pub fn with_block_p_norm(mut self, p: f32) -> Self {
        if p.is_finite() {
            self.lagrangian_block_p_norm = p.clamp(1.0, 16.0);
        }
        self
    }

    /// Convert into a handle for [`crate::EncodeRequest::with_external_metric`].
    pub fn into_external(self) -> ExternalMetric
    where
        M: Send + 'static,
        M::Prepared: Send,
    {
        ExternalMetric::new(self)
    }

    /// Borrow the underlying [`zenpsy_api`] metric factory.
    pub fn metric(&self) -> &M {
        &self.metric
    }

    fn effective_map_request(&self) -> Option<&str> {
        self.map_key
            .as_deref()
            .or_else(|| self.metric.primary_map_key())
    }

    fn is_default_diffmap_request(&self) -> bool {
        matches!(self.effective_map_request(), None | Some("diffmap"))
    }

    fn has_score_spec(&self, key: &str) -> bool {
        self.metric.score_specs().iter().any(|s| s.key() == key)
    }

    fn effective_score_key(&self) -> Option<&str> {
        if let Some(k) = self.score_key.as_deref() {
            return Some(k);
        }
        if matches!(self.policy, PsySteeringPolicy::Auto)
            && self
                .metric
                .id()
                .family()
                .eq_ignore_ascii_case("ssimulacra2")
            && self.is_default_diffmap_request()
            && self.has_score_spec("ssimulacra2.weighted_sum")
        {
            return Some("ssimulacra2.weighted_sum");
        }
        None
    }

    fn cvvdp_display_config_for_metric(&self) -> crate::api::DisplayConfig {
        let id = self.metric.id();
        if let Some(slug) = id.config_value("display") {
            let lower = slug.to_ascii_lowercase();
            if lower.contains("hdr") || lower.contains("pq") || lower.contains("eizo") {
                return crate::api::DisplayConfig::Tv;
            }
            if lower.contains("phone") || lower.contains("iphone") || lower.contains("ipad") {
                return crate::api::DisplayConfig::Phone;
            }
            return crate::api::DisplayConfig::WebSdr80;
        }
        if self.intensity_target >= 1500.0 {
            crate::api::DisplayConfig::Tv
        } else if self.intensity_target >= 500.0 {
            crate::api::DisplayConfig::Phone
        } else {
            crate::api::DisplayConfig::WebSdr80
        }
    }

    fn resolved_steering(&self) -> ResolvedSteering {
        match self.policy {
            PsySteeringPolicy::Butteraugli => ResolvedSteering::Butteraugli,
            PsySteeringPolicy::ZensimA => ResolvedSteering::ZensimA,
            PsySteeringPolicy::RelativeToScore { tile_scale, .. } => {
                ResolvedSteering::RelativeToScore { tile_scale }
            }
            PsySteeringPolicy::PowerLaw {
                scale,
                exponent,
                block_p_norm,
            } => ResolvedSteering::PowerLaw {
                scale,
                exponent,
                block_p_norm,
            },
            PsySteeringPolicy::Auto => {
                let id = self.metric.id();
                let family = id.family();
                if family.eq_ignore_ascii_case("butteraugli")
                    || (family.eq_ignore_ascii_case("margarine")
                        && self.is_default_diffmap_request())
                {
                    return ResolvedSteering::Butteraugli;
                }
                ResolvedSteering::Lagrangian {
                    block_p_norm: self.lagrangian_block_p_norm,
                }
            }
        }
    }

    fn is_zensim_family(family: &str) -> bool {
        family.eq_ignore_ascii_case("zensim")
            || family.eq_ignore_ascii_case("zensim-a")
            || family.eq_ignore_ascii_case("zensim-b")
    }

    fn is_zensim_profile_b(id: &psy::MetricId) -> bool {
        id.family().eq_ignore_ascii_case("zensim-b")
            || id.variant().is_some_and(|v| {
                v.eq_ignore_ascii_case("b")
                    || v.eq_ignore_ascii_case("zensim-b")
                    || v.eq_ignore_ascii_case("profile-b")
            })
    }

    fn target_from_metric_id(id: &psy::MetricId, target_distance: f32) -> Option<f32> {
        let scale: f32 = id.config_value("jxl.target.scale")?.parse().ok()?;
        let exponent: f32 = id.config_value("jxl.target.exponent")?.parse().ok()?;
        if scale.is_finite() && scale > 0.0 && exponent.is_finite() && exponent > 0.0 {
            let target = scale * target_distance.max(0.05).powf(exponent);
            (target.is_finite() && target > 0.0).then_some(target)
        } else {
            None
        }
    }

    fn active_input_format(&self) -> InputFormatPreference {
        // `preferred_input_format` is an optional SDR BT.709 speed hint.
        // Honor `LinearRgbF32Packed` only for SDR linear BT.709 (matching
        // `formats::RGBF32_LINEAR`). Keep `LinearRgbF32Planar` for wide-gamut,
        // PQ/HLG HDR, and `SrgbU8Packed` requests so >8-bit SDR, HDR, and
        // non-finite values are never clipped or quantized to 8-bit sRGB.
        if self.is_sdr_srgb
            && self.color == ColorSpace::LINEAR_SRGB
            && self.metric.preferred_input_format() == InputFormatPreference::LinearRgbF32Packed
        {
            return InputFormatPreference::LinearRgbF32Packed;
        }
        InputFormatPreference::LinearRgbF32Planar
    }

    fn fill_input_scratch(
        &mut self,
        planes: [&[f32]; 3],
        stride: usize,
        width: usize,
        height: usize,
    ) -> Result<InputFormatPreference, String> {
        let fmt = self.active_input_format();
        if fmt == InputFormatPreference::LinearRgbF32Packed {
            let needed = width
                .checked_mul(height)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| String::from("image dimensions overflow scratch buffer"))?;
            self.f32_scratch.clear();
            self.f32_scratch
                .try_reserve_exact(needed)
                .map_err(|_| format!("failed to allocate {needed} f32 input scratch samples"))?;
            let [rp, gp, bp] = planes;
            for y in 0..height {
                let row = y * stride;
                let rr = &rp[row..row + width];
                let gr = &gp[row..row + width];
                let br = &bp[row..row + width];
                for x in 0..width {
                    self.f32_scratch.push(rr[x]);
                    self.f32_scratch.push(gr[x]);
                    self.f32_scratch.push(br[x]);
                }
            }
        }
        Ok(fmt)
    }

    fn prepare_with_stop(
        &mut self,
        planes: [&[f32]; 3],
        stride: usize,
        width: usize,
        height: usize,
        stop: &dyn enough::Stop,
    ) -> Result<(), String> {
        let map_req = self.effective_map_request().map(|s| s.to_string());
        let fmt = self.fill_input_scratch(planes, stride, width, height)?;
        let view = build_metric_frame_view(
            fmt,
            &self.color,
            planes,
            stride,
            width,
            height,
            &self.f32_scratch,
        )?;
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop);
        let opts = match map_req.as_deref() {
            Some(key) => EvalOpts::new().with_pulse(&pulse).with_map(key),
            None => EvalOpts::new().with_pulse(&pulse).with_native_map(),
        };
        let prepared = psy::prepare_reference(&self.metric, &view, opts)
            .map_err(|e| format!("zenpsy prepare_reference: {e}"))?;
        self.prepared = Some(prepared);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_into_tiles(
        &mut self,
        planes: [&[f32]; 3],
        stride: usize,
        width: usize,
        height: usize,
        ac_strategy: &AcStrategyMap,
        tile_dist: &mut [f32],
        stop: &dyn enough::Stop,
        map_only: bool,
    ) -> Result<f64, String> {
        let steering = self.resolved_steering();
        let score_key = self.effective_score_key().map(ToString::to_string);
        let map_req = self.effective_map_request().map(ToString::to_string);
        let ssim2_auto_mode = if matches!(self.policy, PsySteeringPolicy::Auto)
            && self
                .metric
                .id()
                .family()
                .eq_ignore_ascii_case("ssimulacra2")
            && self.is_default_diffmap_request()
        {
            if score_key.as_deref() == Some("ssimulacra2.weighted_sum") {
                Ssim2AutoMapMode::WeightedSum
            } else if self.score_key.is_none() || self.score_key.as_deref() == Some("ssimulacra2") {
                Ssim2AutoMapMode::Deficit
            } else {
                Ssim2AutoMapMode::None
            }
        } else {
            Ssim2AutoMapMode::None
        };
        let skip_scores = map_only
            && !matches!(steering, ResolvedSteering::RelativeToScore { .. })
            && ssim2_auto_mode == Ssim2AutoMapMode::None;
        let fmt = self.fill_input_scratch(planes, stride, width, height)?;
        let view = build_metric_frame_view(
            fmt,
            &self.color,
            planes,
            stride,
            width,
            height,
            &self.f32_scratch,
        )?;
        let prepared = self
            .prepared
            .as_mut()
            .ok_or_else(|| String::from("zenpsy metric compared before set_reference"))?;
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop);
        let opts = match (map_req.as_deref(), skip_scores) {
            (Some(key), true) => EvalOpts::new().with_pulse(&pulse).with_map_only(key),
            (None, true) => EvalOpts::new().with_pulse(&pulse).with_native_map_only(),
            (Some(key), false) => EvalOpts::new().with_pulse(&pulse).with_map(key),
            (None, false) => EvalOpts::new().with_pulse(&pulse).with_native_map(),
        };

        let mut loss = None;
        prepared
            .with_evaluation(&view, opts, &mut |eval| {
                let frame_loss = if skip_scores {
                    0.0
                } else {
                    extract_frame_loss(eval, score_key.as_deref())?
                };
                let map = match map_req.as_deref() {
                    Some(k) => eval.map(k),
                    None => eval.primary_map(),
                }
                .ok_or_else(|| {
                    psy::whereat::at(
                        MetricError::new(ErrorKind::NoMap)
                            .with_message("evaluation returned no spatial steering map"),
                    )
                })?;

                let expected_ssim2_ws = match ssim2_auto_mode {
                    Ssim2AutoMapMode::None => None,
                    Ssim2AutoMapMode::WeightedSum => Some(frame_loss),
                    Ssim2AutoMapMode::Deficit => Some(ssim2_weighted_sum_from_deficit(frame_loss)),
                };
                reduce_map_view_to_tiles(
                    &map,
                    width,
                    height,
                    ac_strategy,
                    tile_dist,
                    steering,
                    frame_loss,
                    expected_ssim2_ws,
                )
                .map_err(|msg| {
                    psy::whereat::at(
                        MetricError::new(ErrorKind::UnsupportedInput).with_message(msg),
                    )
                })?;

                loss = Some(frame_loss);
                Ok(())
            })
            .map_err(|e| format!("zenpsy with_evaluation: {e}"))?;
        loss.ok_or_else(|| String::from("zenpsy evaluation did not provide a score"))
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_to_diffmap(
        &mut self,
        planes: [&[f32]; 3],
        stride: usize,
        width: usize,
        height: usize,
        diffmap: &mut Vec<f32>,
        stop: &dyn enough::Stop,
    ) -> Result<f64, String> {
        let score_key = self.effective_score_key().map(ToString::to_string);
        let map_req = self.effective_map_request().map(|s| s.to_string());
        let fmt = self.fill_input_scratch(planes, stride, width, height)?;
        let view = build_metric_frame_view(
            fmt,
            &self.color,
            planes,
            stride,
            width,
            height,
            &self.f32_scratch,
        )?;
        let prepared = self
            .prepared
            .as_mut()
            .ok_or_else(|| String::from("zenpsy metric compared before set_reference"))?;
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop);
        let opts = match map_req.as_deref() {
            Some(key) => EvalOpts::new().with_pulse(&pulse).with_map(key),
            None => EvalOpts::new().with_pulse(&pulse).with_native_map(),
        };

        let output = prepared
            .score(&view, opts)
            .map_err(|e| format!("zenpsy score: {e}"))?;
        let eval = psy::EvaluationRef::new(&output);
        let score_item = match score_key.as_deref() {
            Some(k) => eval
                .score(k)
                .ok_or_else(|| format!("zenpsy score key `{k}` missing"))?,
            None => eval
                .primary_score()
                .ok_or_else(|| String::from("zenpsy evaluation returned no scores"))?,
        };
        let frame_loss = score_item
            .loss()
            .ok_or_else(|| String::from("zenpsy score lacks finite ordered perfect value"))?;

        let map = match map_req.as_deref() {
            Some(k) => eval.map(k),
            None => eval.primary_map(),
        }
        .ok_or_else(|| String::from("zenpsy evaluation returned no spatial map"))?;

        export_loss_map(&map, width, height, diffmap)?;
        Ok(frame_loss)
    }
}

impl<M> ExternalLoopMetric for PsyLoopMetric<M>
where
    M: PrepareReference + Send + 'static,
    M::Prepared: Send,
{
    fn strict_failures(&self) -> bool {
        true
    }

    fn prefers_lagrangian_steering(&self) -> bool {
        matches!(
            self.resolved_steering(),
            ResolvedSteering::Lagrangian { .. }
        )
    }

    fn is_deterministic(&self) -> bool {
        self.prepared
            .as_ref()
            .is_some_and(PreparedReference::is_deterministic)
    }

    fn estimated_reference_bytes(&self, width: usize, height: usize) -> Option<usize> {
        let w = u32::try_from(width).ok()?;
        let h = u32::try_from(height).ok()?;
        let mut bytes =
            usize::try_from(self.metric.reference_memory(w, h)?.persistent_bytes).ok()?;
        if self.active_input_format() == InputFormatPreference::LinearRgbF32Packed {
            let scratch_bytes = width
                .checked_mul(height)?
                .checked_mul(3 * core::mem::size_of::<f32>())?;
            bytes = bytes.checked_add(scratch_bytes)?;
        }
        Some(bytes)
    }

    fn release_scratch(&mut self) {
        if let Some(p) = self.prepared.as_mut() {
            p.release_scratch();
        }
        self.f32_scratch.clear();
        self.f32_scratch.shrink_to_fit();
    }

    fn configure_color(
        &mut self,
        color: Option<&ColorEncoding>,
        intensity_target: f32,
    ) -> Result<(), String> {
        self.intensity_target = intensity_target;
        self.color = color_space_from_jxl(color, intensity_target)?;
        self.is_sdr_srgb = match color {
            None => (intensity_target - 80.0).abs() <= 0.5,
            Some(ce) => {
                ce.primaries == JxlPrimaries::Srgb
                    && !matches!(ce.transfer_function, JxlTransfer::Pq | JxlTransfer::Hlg)
                    && (intensity_target - 80.0).abs() <= 0.5
            }
        };
        Ok(())
    }

    fn configure_target(
        &mut self,
        target_distance: f32,
        target_score_override: Option<f32>,
    ) -> Result<Option<f32>, String> {
        if let Some(s) = target_score_override {
            if !s.is_finite() || s <= 0.0 {
                return Err(format!("invalid psy target score override: {s}"));
            }
            return Ok(Some(s));
        }
        if let PsySteeringPolicy::RelativeToScore {
            target_loss: Some(t),
            ..
        } = self.policy
        {
            if !t.is_finite() || t <= 0.0 {
                return Err(format!("invalid psy target loss: {t}"));
            }
            return Ok(Some(t));
        }
        if matches!(self.policy, PsySteeringPolicy::Auto) {
            if matches!(
                self.resolved_steering(),
                ResolvedSteering::Lagrangian { .. }
            ) {
                return Ok(None);
            }
            let id = self.metric.id();
            if let Some(target) = Self::target_from_metric_id(&id, target_distance) {
                return Ok(Some(target));
            }
            let family = id.family();
            if Self::is_zensim_family(family)
                && (self.score_key.is_none() || self.score_key.as_deref() == Some("zensim"))
            {
                let d = target_distance.max(0.05);
                let target = if Self::is_zensim_profile_b(&id) {
                    11.820 * d.powf(0.6569)
                } else {
                    12.611 * d.powf(0.6222)
                };
                return Ok(Some(target));
            }
            if family.eq_ignore_ascii_case("ssimulacra2") && self.is_default_diffmap_request() {
                if self.effective_score_key() == Some("ssimulacra2.weighted_sum") {
                    return Ok(Some(ssim2_weighted_sum_target_for_distance(
                        target_distance,
                    )));
                }
                if self.score_key.is_none() || self.score_key.as_deref() == Some("ssimulacra2") {
                    let deficit =
                        (100.0 - ssim2_target_score_for_distance(target_distance)).max(0.5) as f32;
                    return Ok(Some(deficit));
                }
            }
            if family.eq_ignore_ascii_case("cvvdp")
                && self.is_default_diffmap_request()
                && (self.score_key.is_none() || self.score_key.as_deref() == Some("cvvdp"))
            {
                let display = self.cvvdp_display_config_for_metric();
                return Ok(Some(
                    crate::vardct::cvvdp_targets::cvvdp_target_score_for_distance_and_display(
                        target_distance,
                        display,
                    ),
                ));
            }
        }
        Ok(None)
    }

    fn set_reference(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        width: usize,
        height: usize,
    ) -> Result<(), String> {
        self.prepare_with_stop([r, g, b], width, width, height, &enough::Unstoppable)
    }

    fn set_reference_with_stop(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        width: usize,
        height: usize,
        stop: &dyn enough::Stop,
    ) -> Result<(), String> {
        self.prepare_with_stop([r, g, b], width, width, height, stop)
    }

    fn compare(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        width: usize,
        height: usize,
        diffmap: &mut Vec<f32>,
    ) -> Result<f64, String> {
        self.evaluate_to_diffmap(
            [r, g, b],
            stride,
            width,
            height,
            diffmap,
            &enough::Unstoppable,
        )
    }

    fn compare_with_stop(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        width: usize,
        height: usize,
        diffmap: &mut Vec<f32>,
        stop: &dyn enough::Stop,
    ) -> Result<f64, String> {
        self.evaluate_to_diffmap([r, g, b], stride, width, height, diffmap, stop)
    }

    fn compare_with_tiles(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        width: usize,
        height: usize,
        ac_strategy: &AcStrategyMap,
        tile_dist: &mut [f32],
        stop: &dyn enough::Stop,
    ) -> Option<Result<f64, String>> {
        Some(self.evaluate_into_tiles(
            [r, g, b],
            stride,
            width,
            height,
            ac_strategy,
            tile_dist,
            stop,
            false,
        ))
    }

    fn compare_tiles_map_only(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        width: usize,
        height: usize,
        ac_strategy: &AcStrategyMap,
        tile_dist: &mut [f32],
        stop: &dyn enough::Stop,
    ) -> Option<Result<(), String>> {
        Some(
            self.evaluate_into_tiles(
                [r, g, b],
                stride,
                width,
                height,
                ac_strategy,
                tile_dist,
                stop,
                true,
            )
            .map(|_| ()),
        )
    }
}

fn extract_frame_loss(
    eval: &psy::EvaluationRef<'_>,
    score_key: Option<&str>,
) -> psy::MetricResult<f64> {
    let item = match score_key {
        Some(k) => eval.score(k).ok_or_else(|| {
            psy::whereat::at(
                MetricError::new(ErrorKind::Internal)
                    .with_message("requested score key missing from evaluation"),
            )
        })?,
        None => eval.primary_score().ok_or_else(|| {
            psy::whereat::at(
                MetricError::new(ErrorKind::Internal).with_message("evaluation returned no scores"),
            )
        })?,
    };
    item.loss().ok_or_else(|| {
        psy::whereat::at(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("score lacks finite ordered perfect value"),
        )
    })
}

/// CID22 piecewise-linear target SSIMULACRA2 score for a nominal Butteraugli distance
/// (matches `vardct::ssim2_loop::distance_to_target_ssim2`).
fn ssim2_target_score_for_distance(distance: f32) -> f64 {
    let d = f64::from(distance);
    if d <= 0.25 {
        94.0
    } else if d <= 0.5 {
        94.0 - (d - 0.25) * 12.0
    } else if d <= 1.0 {
        91.0 - (d - 0.5) * 8.0
    } else if d <= 2.0 {
        87.0 - (d - 1.0) * 8.0
    } else if d <= 3.0 {
        79.0 - (d - 2.0) * 7.0
    } else if d <= 5.0 {
        72.0 - (d - 3.0) * 5.5
    } else {
        (61.0 - (d - 5.0) * 4.0).max(20.0)
    }
}

/// Canonical SSIMULACRA2 mapping from pre-compression linear `weighted_sum` to `(-∞, 100]`.
fn ssim2_score_from_weighted_sum(s: f64) -> f64 {
    let u = s * 0.956_238_261_683_484_4;
    let g = 2.326_765_642_916_932 * u - 0.020_884_521_182_843_837 * u * u
        + 6.248_496_625_763_138e-05 * u * u * u;
    if g > 0.0 {
        100.0 - 10.0 * g.powf(0.627_633_646_783_138_7)
    } else {
        100.0
    }
}

/// Invert `ssim2_score_from_weighted_sum` to map a target SSIMULACRA2 score onto its
/// linear `ssimulacra2.weighted_sum` value.
fn ssim2_weighted_sum_for_target_score(target_ssim2: f64) -> f64 {
    if !target_ssim2.is_finite() || target_ssim2 >= 100.0 {
        return 0.0;
    }
    let mut lo = 0.0_f64;
    let mut hi = 50.0_f64;
    while ssim2_score_from_weighted_sum(hi) > target_ssim2 && hi < 1.0e5 {
        hi *= 2.0;
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if ssim2_score_from_weighted_sum(mid) > target_ssim2 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Invert a `100 - SSIMULACRA2` deficit loss back onto linear `ssimulacra2.weighted_sum`.
fn ssim2_weighted_sum_from_deficit(deficit: f64) -> f64 {
    if !deficit.is_finite() || deficit <= 0.0 {
        return 0.0;
    }
    ssim2_weighted_sum_for_target_score(100.0 - deficit)
}

/// Invert `ssim2_score_from_weighted_sum` to map a JXL distance onto a linear
/// `ssimulacra2.weighted_sum` target (degree-1 homogeneous in `d` across `[0.5, 5.0]`).
fn ssim2_weighted_sum_target_for_distance(distance: f32) -> f32 {
    let target_ssim2 = ssim2_target_score_for_distance(distance);
    ssim2_weighted_sum_for_target_score(target_ssim2).max(1e-4) as f32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ssim2AutoMapMode {
    None,
    WeightedSum,
    Deficit,
}

#[allow(clippy::too_many_arguments)]
fn build_metric_frame_view<'a>(
    fmt: InputFormatPreference,
    color: &'a ColorSpace,
    planes: [&'a [f32]; 3],
    stride: usize,
    width: usize,
    height: usize,
    f32_scratch: &'a [f32],
) -> Result<FrameView<'a>, String> {
    let w = u32::try_from(width).map_err(|_| String::from("image width exceeds u32"))?;
    let h = u32::try_from(height).map_err(|_| String::from("image height exceeds u32"))?;
    match fmt {
        InputFormatPreference::LinearRgbF32Packed => PixelView::from_bytes(
            bytemuck::cast_slice(f32_scratch),
            w,
            h,
            &formats::RGBF32_LINEAR,
        )
        .map(FrameView::from)
        .map_err(|e| format!("zenpixels RGBF32_LINEAR view: {e}")),
        _ => build_planar_view(color, planes, stride, width, height).map(FrameView::from),
    }
}

fn build_planar_view<'a>(
    color: &'a ColorSpace,
    planes: [&'a [f32]; 3],
    stride: usize,
    width: usize,
    height: usize,
) -> Result<PlanarView<'a>, String> {
    let w = u32::try_from(width).map_err(|_| String::from("image width exceeds u32"))?;
    let h = u32::try_from(height).map_err(|_| String::from("image height exceeds u32"))?;
    let plane_view = |plane, role| {
        PlaneView::from_samples_strided(
            plane,
            w,
            h,
            SampleStride(stride),
            PlaneFormat::new(role, SampleType::F32),
        )
        .map_err(|e| format!("zenpixels strided plane view: {e}"))
    };
    let [r, g, b] = planes;
    let views = [
        plane_view(r, PlaneRole::R)?,
        plane_view(g, PlaneRole::G)?,
        plane_view(b, PlaneRole::B)?,
    ];
    PlanarView::new(w, h, &views)
        .map(|v| {
            v.with_color_ref(color)
                .with_range_override(SignalRange::Full)
        })
        .map_err(|e| format!("zenpixels planar view: {e}"))
}

fn color_space_from_jxl(
    color: Option<&ColorEncoding>,
    intensity_target: f32,
) -> Result<ColorSpace, String> {
    if !intensity_target.is_finite() || intensity_target <= 0.0 {
        return Err(format!("invalid intensity_target: {intensity_target}"));
    }
    let Some(ce) = color else {
        return Ok(ColorSpace::LINEAR_SRGB);
    };
    if ce.want_icc {
        return Err(String::from(
            "zenpsy planar loop does not accept raw ICC profiles; convert to parametric color first",
        ));
    }
    if ce.color_space != JxlColorSpace::Rgb {
        return Err(format!(
            "zenpsy planar loop requires RGB color space, got {:?}",
            ce.color_space
        ));
    }
    if ce.white_point != JxlWhitePoint::D65 {
        return Err(format!(
            "zenpsy planar loop requires D65 white point, got {:?}",
            ce.white_point
        ));
    }
    if matches!(ce.transfer_function, JxlTransfer::Unknown) {
        return Err(String::from(
            "zenpsy planar loop refuses unknown transfer function",
        ));
    }
    let primaries = match ce.primaries {
        JxlPrimaries::Srgb => ZpPrimaries::Bt709,
        JxlPrimaries::P3 => ZpPrimaries::DisplayP3,
        JxlPrimaries::Bt2100 => ZpPrimaries::Bt2020,
        JxlPrimaries::Custom => {
            return Err(String::from(
                "zenpsy planar loop does not support custom primaries",
            ));
        }
    };
    Ok(ColorSpace::rgb_full(primaries, ZpTransfer::Linear))
}

#[inline]
fn power_law_term(loss: f64, exponent: f64, block_p_norm: f64) -> f64 {
    if loss <= 0.0 {
        return 0.0;
    }
    let amp = if (exponent - 1.0).abs() < 1e-7 {
        loss
    } else if (exponent - 0.5).abs() < 1e-7 {
        loss.sqrt()
    } else {
        loss.powf(exponent)
    };
    if (block_p_norm - 2.0).abs() < 1e-7 {
        amp * amp
    } else if (block_p_norm - 4.0).abs() < 1e-7 {
        let a2 = amp * amp;
        a2 * a2
    } else if (block_p_norm - 8.0).abs() < 1e-7 {
        let a2 = amp * amp;
        let a4 = a2 * a2;
        a4 * a4
    } else if (block_p_norm - 16.0).abs() < 1e-7 {
        let a2 = amp * amp;
        let a4 = a2 * a2;
        let a8 = a4 * a4;
        a8 * a8
    } else {
        amp.powf(block_p_norm)
    }
}

/// Detect whether an `ssimulacra2` `"diffmap"` uses extensive additive Euler pixel shares
/// (`sum(map) == weighted_sum`, as in `fast_ssim2::zenpsy::Ssimulacra2`) vs intensive
/// per-pixel density (`mean(map) == weighted_sum`, as in `Ssimulacra2Maps::diffmap()`).
///
/// Returns the pure geometric area factor `(width * height) as f64` for extensive share maps
/// (restoring exact crop- and resolution-invariant intensive density `d_p = (W * H) * m_p`),
/// or `1.0` otherwise.
fn resolve_extensive_pixel_gain(
    map: &MapView<'_>,
    width: usize,
    height: usize,
    expected_ssim2_ws: Option<f64>,
) -> Result<f64, &'static str> {
    let Some(ws) = expected_ssim2_ws else {
        return Ok(1.0);
    };
    let npix = width.saturating_mul(height);
    if !ws.is_finite() || ws <= 1e-12 || npix <= 16 {
        return Ok(1.0);
    }
    let mut map_sum = 0.0f64;
    if map.grid.is_pixel_aligned()
        && map.width() as usize >= width
        && map.height() as usize >= height
        && map.f32_row(0).is_some()
    {
        for py in 0..height {
            let row = map
                .f32_row(py as u32)
                .ok_or("map row unavailable on f32 fast path")?;
            for &raw in &row[..width] {
                let l = map.spec.loss(raw as f64).ok_or("non-finite map sample")?;
                map_sum += l;
            }
        }
    } else {
        for cy in 0..map.height() {
            for cx in 0..map.width() {
                let l = map
                    .loss_at(cx, cy)
                    .ok_or("unreadable or non-finite map cell")?;
                map_sum += l;
            }
        }
    }
    // Extensive share map has `map_sum == ws`; intensive density map has `map_sum == npix * ws`
    // (`>= 17 * ws`). Threshold `4.0 * ws` cleanly separates the two normalizations.
    if map_sum < 4.0 * ws {
        Ok(npix as f64)
    } else {
        Ok(1.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn reduce_map_view_to_tiles(
    map: &MapView<'_>,
    width: usize,
    height: usize,
    ac_strategy: &AcStrategyMap,
    tile_dist: &mut [f32],
    steering: ResolvedSteering,
    frame_loss: f64,
    expected_ssim2_ws: Option<f64>,
) -> Result<(), &'static str> {
    let xsize_blocks = ac_strategy.xsize_blocks;
    let ysize_blocks = ac_strategy.ysize_blocks;
    if tile_dist.len() < xsize_blocks * ysize_blocks {
        return Err("tile_dist buffer too small for AC strategy grid");
    }
    tile_dist.fill(0.0);

    if let ResolvedSteering::PowerLaw {
        scale,
        exponent,
        block_p_norm,
    } = steering
        && (!scale.is_finite()
            || scale <= 0.0
            || !exponent.is_finite()
            || exponent <= 0.0
            || !block_p_norm.is_finite()
            || block_p_norm < 1.0)
    {
        return Err("invalid PowerLaw steering parameters");
    }

    // Verify map spec defines valid ordered loss semantics up front.
    let perfect = map.spec.perfect().ok_or("map lacks perfect value")?;
    if !perfect.is_finite() {
        return Err("map perfect value must be finite");
    }
    if map.spec.direction() == psy::Direction::Unordered {
        return Err("map spec is unordered");
    }

    // Fast path: pixel-aligned full-resolution f32 map.
    if map.grid.is_pixel_aligned()
        && map.width() as usize >= width
        && map.height() as usize >= height
        && map.f32_row(0).is_some()
    {
        match steering {
            ResolvedSteering::Butteraugli => {
                // Bit-identical to `perceptual_loop.rs` 16-norm TileDistMap
                // when map is lower-is-better with perfect == 0.0.
                let identity_lower =
                    map.spec.direction() == psy::Direction::Lower && perfect == 0.0;
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let covered_x = ac_strategy.covered_blocks_x(bx, by);
                        let covered_y = ac_strategy.covered_blocks_y(bx, by);
                        let px_start_x = bx * BLOCK_DIM;
                        let px_start_y = by * BLOCK_DIM;
                        let px_end_x = ((bx + covered_x) * BLOCK_DIM).min(width);
                        let px_end_y = ((by + covered_y) * BLOCK_DIM).min(height);
                        if px_start_x >= width || px_start_y >= height {
                            continue;
                        }
                        let mut dist_norm = 0.0f64;
                        let mut pixels = 0.0f64;
                        for py in px_start_y..px_end_y {
                            let row = map
                                .f32_row(py as u32)
                                .ok_or("map row unavailable on f32 fast path")?;
                            for &raw in &row[px_start_x..px_end_x] {
                                let v = if identity_lower {
                                    if !raw.is_finite() || raw < 0.0 {
                                        return Err(
                                            "non-finite or negative butteraugli map sample",
                                        );
                                    }
                                    raw as f64
                                } else {
                                    map.spec.loss(raw as f64).ok_or("non-finite map sample")?
                                };
                                let v2 = v * v;
                                let v4 = v2 * v2;
                                let v8 = v4 * v4;
                                let v16 = v8 * v8;
                                dist_norm += v16;
                                pixels += 1.0;
                            }
                        }
                        if pixels == 0.0 {
                            pixels = 1.0;
                        }
                        let td = BUTTER_K_TILE_NORM
                            * (dist_norm / pixels).sqrt().sqrt().sqrt().sqrt() as f32;
                        for sy in 0..covered_y {
                            for sx in 0..covered_x {
                                tile_dist[(by + sy) * xsize_blocks + (bx + sx)] = td;
                            }
                        }
                    }
                }
                return Ok(());
            }
            ResolvedSteering::Lagrangian { block_p_norm } => {
                let linear_energy = map.spec.scale() == psy::ScoreScale::LinearEnergy;
                let p = f64::from(block_p_norm.clamp(1.0, 16.0));
                let is_l2 = (p - 2.0).abs() < 1e-6;
                let inv_p = 1.0 / p;
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let covered_x = ac_strategy.covered_blocks_x(bx, by);
                        let covered_y = ac_strategy.covered_blocks_y(bx, by);
                        let px_start_x = bx * BLOCK_DIM;
                        let px_start_y = by * BLOCK_DIM;
                        let px_end_x = ((bx + covered_x) * BLOCK_DIM).min(width);
                        let px_end_y = ((by + covered_y) * BLOCK_DIM).min(height);
                        if px_start_x >= width || px_start_y >= height {
                            continue;
                        }
                        let mut acc = 0.0f64;
                        let mut pixels = 0.0f64;
                        for py in px_start_y..px_end_y {
                            let row = map
                                .f32_row(py as u32)
                                .ok_or("map row unavailable on f32 fast path")?;
                            for &raw in &row[px_start_x..px_end_x] {
                                let l = map.spec.loss(raw as f64).ok_or("non-finite map sample")?;
                                if is_l2 {
                                    acc += if linear_energy { l } else { l * l };
                                } else {
                                    let exp = if linear_energy { 0.5 } else { 1.0 };
                                    acc += power_law_term(l, exp, p);
                                }
                                pixels += 1.0;
                            }
                        }
                        let mean_val = if pixels > 0.0 { acc / pixels } else { 0.0 };
                        let td = if mean_val > 0.0 {
                            if is_l2 {
                                mean_val.sqrt() as f32
                            } else {
                                mean_val.powf(inv_p) as f32
                            }
                        } else {
                            0.0
                        };
                        for sy in 0..covered_y {
                            for sx in 0..covered_x {
                                tile_dist[(by + sy) * xsize_blocks + (bx + sx)] = td;
                            }
                        }
                    }
                }
                return Ok(());
            }
            ResolvedSteering::ZensimA | ResolvedSteering::RelativeToScore { .. } => {
                let (use_sqrt, scale) = match steering {
                    ResolvedSteering::ZensimA => (true, ZENSIM_A_K_TILE_NORM),
                    ResolvedSteering::RelativeToScore { tile_scale } => (false, tile_scale),
                    ResolvedSteering::Butteraugli
                    | ResolvedSteering::Lagrangian { .. }
                    | ResolvedSteering::PowerLaw { .. } => {
                        unreachable!()
                    }
                };
                let mut sum_sq_all = 0.0f64;
                let mut count_all = 0.0f64;
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let covered_x = ac_strategy.covered_blocks_x(bx, by);
                        let covered_y = ac_strategy.covered_blocks_y(bx, by);
                        let px_start_x = bx * BLOCK_DIM;
                        let px_start_y = by * BLOCK_DIM;
                        let px_end_x = ((bx + covered_x) * BLOCK_DIM).min(width);
                        let px_end_y = ((by + covered_y) * BLOCK_DIM).min(height);
                        if px_start_x >= width || px_start_y >= height {
                            continue;
                        }
                        let mut sum_sq = 0.0f64;
                        let mut pixels = 0.0f64;
                        for py in px_start_y..px_end_y {
                            let row = map
                                .f32_row(py as u32)
                                .ok_or("map row unavailable on f32 fast path")?;
                            for &raw in &row[px_start_x..px_end_x] {
                                let l = map.spec.loss(raw as f64).ok_or("non-finite map sample")?;
                                let amp = if use_sqrt { l.sqrt() } else { l };
                                sum_sq += amp * amp;
                                pixels += 1.0;
                            }
                        }
                        sum_sq_all += sum_sq;
                        count_all += pixels;
                        let rms = if pixels > 0.0 {
                            (sum_sq / pixels).sqrt()
                        } else {
                            0.0
                        };
                        let td = (rms as f32) * scale;
                        for sy in 0..covered_y {
                            for sx in 0..covered_x {
                                tile_dist[(by + sy) * xsize_blocks + (bx + sx)] = td;
                            }
                        }
                    }
                }
                if matches!(steering, ResolvedSteering::RelativeToScore { .. }) {
                    let mean_rms = if count_all > 0.0 {
                        (sum_sq_all / count_all).sqrt()
                    } else {
                        0.0
                    };
                    if mean_rms > 1e-12 && frame_loss.is_finite() {
                        let gain = (frame_loss / mean_rms) as f32;
                        for td in &mut tile_dist[..xsize_blocks * ysize_blocks] {
                            *td *= gain;
                        }
                    }
                }
                return Ok(());
            }
            ResolvedSteering::PowerLaw {
                scale,
                exponent,
                block_p_norm,
            } => {
                let pixel_gain =
                    resolve_extensive_pixel_gain(map, width, height, expected_ssim2_ws)?;
                let exp = f64::from(exponent);
                let p = f64::from(block_p_norm);
                let inv_p = 1.0 / p;
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let covered_x = ac_strategy.covered_blocks_x(bx, by);
                        let covered_y = ac_strategy.covered_blocks_y(bx, by);
                        let px_start_x = bx * BLOCK_DIM;
                        let px_start_y = by * BLOCK_DIM;
                        let px_end_x = ((bx + covered_x) * BLOCK_DIM).min(width);
                        let px_end_y = ((by + covered_y) * BLOCK_DIM).min(height);
                        if px_start_x >= width || px_start_y >= height {
                            continue;
                        }
                        let mut acc = 0.0f64;
                        let mut pixels = 0.0f64;
                        for py in px_start_y..px_end_y {
                            let row = map
                                .f32_row(py as u32)
                                .ok_or("map row unavailable on f32 fast path")?;
                            for &raw in &row[px_start_x..px_end_x] {
                                let l = map.spec.loss(raw as f64).ok_or("non-finite map sample")?
                                    * pixel_gain;
                                acc += power_law_term(l, exp, p);
                                pixels += 1.0;
                            }
                        }
                        let mean_p = if pixels > 0.0 { acc / pixels } else { 0.0 };
                        let td = if mean_p > 0.0 {
                            scale * (mean_p.powf(inv_p) as f32)
                        } else {
                            0.0
                        };
                        for sy in 0..covered_y {
                            for sx in 0..covered_x {
                                tile_dist[(by + sy) * xsize_blocks + (bx + sx)] = td;
                            }
                        }
                    }
                }
                return Ok(());
            }
        }
    }

    // General path: arbitrary MapGrid (subsampled/offset) and/or non-f32 sample type.
    let pixel_gain = if matches!(steering, ResolvedSteering::PowerLaw { .. }) {
        resolve_extensive_pixel_gain(map, width, height, expected_ssim2_ws)?
    } else {
        1.0
    };
    let map_w = map.width();
    let map_h = map.height();
    let num_blocks = xsize_blocks * ysize_blocks;
    let mut accum = alloc::vec![0.0f64; num_blocks];
    let mut weight = alloc::vec![0.0f64; num_blocks];

    for cy in 0..map_h {
        for cx in 0..map_w {
            let loss = map
                .loss_at(cx, cy)
                .ok_or("unreadable or non-finite map cell")?;
            let (x0, y0, x1, y1) = map.grid.cell_bounds(cx, cy);
            let cx0 = x0.max(0).min(width as i64) as usize;
            let cy0 = y0.max(0).min(height as i64) as usize;
            let cx1 = x1.max(0).min(width as i64) as usize;
            let cy1 = y1.max(0).min(height as i64) as usize;
            if cx0 >= cx1 || cy0 >= cy1 {
                continue;
            }
            let bx0 = cx0 / BLOCK_DIM;
            let by0 = cy0 / BLOCK_DIM;
            let bx1 = (cx1 - 1) / BLOCK_DIM;
            let by1 = (cy1 - 1) / BLOCK_DIM;
            let val = match steering {
                ResolvedSteering::Butteraugli => {
                    let v2 = loss * loss;
                    let v4 = v2 * v2;
                    let v8 = v4 * v4;
                    v8 * v8
                }
                ResolvedSteering::Lagrangian { block_p_norm } => {
                    let exp = if map.spec.scale() == psy::ScoreScale::LinearEnergy {
                        0.5
                    } else {
                        1.0
                    };
                    power_law_term(loss, exp, f64::from(block_p_norm.clamp(1.0, 16.0)))
                }
                ResolvedSteering::ZensimA => {
                    let amp = loss.sqrt();
                    amp * amp
                }
                ResolvedSteering::RelativeToScore { .. } => loss * loss,
                ResolvedSteering::PowerLaw {
                    exponent,
                    block_p_norm,
                    ..
                } => power_law_term(
                    loss * pixel_gain,
                    f64::from(exponent),
                    f64::from(block_p_norm),
                ),
            };
            for by in by0..=by1.min(ysize_blocks - 1) {
                let oy0 = cy0.max(by * BLOCK_DIM);
                let oy1 = cy1.min((by + 1) * BLOCK_DIM);
                let oh = (oy1 - oy0) as f64;
                for bx in bx0..=bx1.min(xsize_blocks - 1) {
                    let ox0 = cx0.max(bx * BLOCK_DIM);
                    let ox1 = cx1.min((bx + 1) * BLOCK_DIM);
                    let area = oh * (ox1 - ox0) as f64;
                    let idx = by * xsize_blocks + bx;
                    accum[idx] += val * area;
                    weight[idx] += area;
                }
            }
        }
    }

    let mut total_accum = 0.0f64;
    let mut total_weight = 0.0f64;
    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            if !ac_strategy.is_first(bx, by) {
                continue;
            }
            let covered_x = ac_strategy.covered_blocks_x(bx, by);
            let covered_y = ac_strategy.covered_blocks_y(bx, by);
            let mut s = 0.0f64;
            let mut w = 0.0f64;
            for sy in 0..covered_y {
                for sx in 0..covered_x {
                    let idx = (by + sy) * xsize_blocks + (bx + sx);
                    s += accum[idx];
                    w += weight[idx];
                }
            }
            total_accum += s;
            total_weight += w;
            let td = if w > 0.0 {
                match steering {
                    ResolvedSteering::Butteraugli => {
                        BUTTER_K_TILE_NORM * (s / w).sqrt().sqrt().sqrt().sqrt() as f32
                    }
                    ResolvedSteering::Lagrangian { block_p_norm } => {
                        let p = f64::from(block_p_norm.clamp(1.0, 16.0));
                        let m = s / w;
                        if m > 0.0 {
                            if (p - 2.0).abs() < 1e-6 {
                                m.sqrt() as f32
                            } else {
                                m.powf(1.0 / p) as f32
                            }
                        } else {
                            0.0
                        }
                    }
                    ResolvedSteering::ZensimA => ZENSIM_A_K_TILE_NORM * (s / w).sqrt() as f32,
                    ResolvedSteering::RelativeToScore { tile_scale } => {
                        tile_scale * (s / w).sqrt() as f32
                    }
                    ResolvedSteering::PowerLaw {
                        scale,
                        block_p_norm,
                        ..
                    } => {
                        let m = s / w;
                        if m > 0.0 {
                            scale * (m.powf(1.0 / f64::from(block_p_norm)) as f32)
                        } else {
                            0.0
                        }
                    }
                }
            } else {
                0.0
            };
            for sy in 0..covered_y {
                for sx in 0..covered_x {
                    tile_dist[(by + sy) * xsize_blocks + (bx + sx)] = td;
                }
            }
        }
    }

    if matches!(steering, ResolvedSteering::RelativeToScore { .. }) && total_weight > 0.0 {
        let mean_rms = (total_accum / total_weight).sqrt();
        if mean_rms > 1e-12 && frame_loss.is_finite() {
            let gain = (frame_loss / mean_rms) as f32;
            for td in &mut tile_dist[..num_blocks] {
                *td *= gain;
            }
        }
    }
    Ok(())
}

fn export_loss_map(
    map: &MapView<'_>,
    width: usize,
    height: usize,
    diffmap: &mut Vec<f32>,
) -> Result<(), String> {
    let n = width
        .checked_mul(height)
        .ok_or_else(|| String::from("diffmap dimensions overflow"))?;
    diffmap.clear();
    diffmap.resize(n, 0.0);

    if map.grid.is_pixel_aligned()
        && map.width() as usize >= width
        && map.height() as usize >= height
        && map.f32_row(0).is_some()
    {
        for y in 0..height {
            let row = map
                .f32_row(y as u32)
                .ok_or_else(|| String::from("map row unavailable"))?;
            let dst = &mut diffmap[y * width..(y + 1) * width];
            for (out, &raw) in dst.iter_mut().zip(&row[..width]) {
                let loss = map
                    .spec
                    .loss(raw as f64)
                    .ok_or_else(|| String::from("non-finite or unordered map sample"))?;
                *out = loss as f32;
            }
        }
        return Ok(());
    }

    // General grid splat into pixel-resolution diffmap for trace/diagnostic export.
    let mut counts = alloc::vec![0u32; n];
    for cy in 0..map.height() {
        for cx in 0..map.width() {
            let loss = map
                .loss_at(cx, cy)
                .ok_or_else(|| String::from("unreadable or non-finite map cell"))?
                as f32;
            let (x0, y0, x1, y1) = map.grid.cell_bounds(cx, cy);
            let cx0 = x0.max(0).min(width as i64) as usize;
            let cy0 = y0.max(0).min(height as i64) as usize;
            let cx1 = x1.max(0).min(width as i64) as usize;
            let cy1 = y1.max(0).min(height as i64) as usize;
            for py in cy0..cy1 {
                for px in cx0..cx1 {
                    let idx = py * width + px;
                    diffmap[idx] += loss;
                    counts[idx] = counts[idx].saturating_add(1);
                }
            }
        }
    }
    for (v, c) in diffmap.iter_mut().zip(counts) {
        if c > 1 {
            *v /= c as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpsy_api::{
        Direction, Evaluation, Implementation, Metric, MetricId, MetricResult, Score, ScoreSpec,
        fail,
    };

    static DUMMY_SPEC: ScoreSpec = ScoreSpec::new("loss", Direction::Lower).with_perfect(0.0);
    static DUMMY_MAP_SPEC: ScoreSpec =
        ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0);

    struct DummyEval {
        skip_scores: bool,
        score: f64,
        map: Vec<f32>,
        w: u32,
        h: u32,
    }
    impl Evaluation for DummyEval {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            (!self.skip_scores)
                .then_some(Score::new(&DUMMY_SPEC, self.score))
                .into_iter()
        }
        fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
            (!self.map.is_empty())
                .then(|| {
                    let plane = PlaneView::from_samples(
                        &self.map,
                        self.w,
                        self.h,
                        PlaneFormat::new(PlaneRole::Y, SampleType::F32),
                    )
                    .unwrap();
                    MapView::new(
                        &DUMMY_MAP_SPEC,
                        plane,
                        psy::MapGrid::new(self.w, self.h).unwrap(),
                    )
                })
                .into_iter()
        }
    }

    static SSIM2_SPECS: [ScoreSpec; 2] = [
        ScoreSpec::new("ssimulacra2", Direction::Higher).with_perfect(100.0),
        ScoreSpec::new("ssimulacra2.weighted_sum", Direction::Lower).with_perfect(0.0),
    ];
    static SSIM2_ONLY_SPECS: [ScoreSpec; 1] =
        [ScoreSpec::new("ssimulacra2", Direction::Higher).with_perfect(100.0)];

    #[derive(Default)]
    struct DummyMetric {
        family: &'static str,
        variant: Option<&'static str>,
        map_key: Option<&'static str>,
        display: Option<&'static str>,
        steering_cfg: Option<(f32, f32, f32)>,
        target_cfg: Option<(f32, f32)>,
        specs: &'static [ScoreSpec],
        spy: Option<
            alloc::sync::Arc<(
                std::sync::atomic::AtomicUsize,
                std::sync::atomic::AtomicUsize,
            )>,
        >,
    }

    struct DummyPrepared {
        w: u32,
        h: u32,
        spy: Option<
            alloc::sync::Arc<(
                std::sync::atomic::AtomicUsize,
                std::sync::atomic::AtomicUsize,
            )>,
        >,
    }
    impl WarmReference for DummyPrepared {
        type Output = DummyEval;
        fn evaluate(
            &mut self,
            _: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            if let Some(spy) = &self.spy {
                let c = if opts.skip_scores() { &spy.0 } else { &spy.1 };
                c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            Ok(DummyEval {
                skip_scores: opts.skip_scores(),
                score: 4.0,
                map: alloc::vec![0.25; (self.w * self.h) as usize],
                w: self.w,
                h: self.h,
            })
        }
    }

    impl Metric for DummyMetric {
        type Output = DummyEval;
        fn id(&self) -> MetricId {
            let mut id = MetricId::new(self.family, Implementation::new("test", "0.1.0", 1));
            if let Some(v) = self.variant {
                id = id.with_variant(v);
            }
            if let Some(d) = self.display {
                id = id.with_config("display", d);
            }
            if let Some((scale, exponent, block_p_norm)) = self.steering_cfg {
                id = id
                    .with_config("jxl.steering.scale", scale)
                    .with_config("jxl.steering.exponent", exponent)
                    .with_config("jxl.steering.block_p_norm", block_p_norm);
            }
            if let Some((scale, exponent)) = self.target_cfg {
                id = id
                    .with_config("jxl.target.scale", scale)
                    .with_config("jxl.target.exponent", exponent);
            }
            id
        }
        fn primary_map_key(&self) -> Option<&str> {
            self.map_key
        }
        fn score_specs(&self) -> &[ScoreSpec] {
            self.specs
        }
        fn evaluate(
            &mut self,
            _: &FrameView<'_>,
            _: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            fail(MetricError::new(ErrorKind::UnsupportedInput))
        }
    }

    impl PrepareReference for DummyMetric {
        type Prepared = DummyPrepared;
        fn warm_reference(
            &self,
            r: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<Self::Prepared> {
            Ok(DummyPrepared {
                w: r.width(),
                h: r.height(),
                spy: self.spy.clone(),
            })
        }
    }

    fn dummy(family: &'static str) -> DummyMetric {
        DummyMetric {
            family,
            map_key: Some("diffmap"),
            ..Default::default()
        }
    }

    fn resolve(
        family: &'static str,
        variant: Option<&'static str>,
        map_key: Option<&'static str>,
        steering_cfg: Option<(f32, f32, f32)>,
    ) -> ResolvedSteering {
        PsyLoopMetric::new(DummyMetric {
            family,
            variant,
            map_key,
            steering_cfg,
            ..Default::default()
        })
        .resolved_steering()
    }

    #[test]
    fn auto_steering_resolves_custom_wavelet_metadata_and_fallback() {
        // Under Auto, non-Butteraugli/non-Margarine metrics always use
        // metric-agnostic spread-calibrated steering (even if legacy
        // `jxl.steering.*` config hints are attached on MetricId).
        assert_eq!(
            resolve(
                "custom-wavelet",
                Some("subband-v1"),
                Some("steering"),
                Some((95.0, 0.70, 4.0)),
            ),
            ResolvedSteering::Lagrangian { block_p_norm: 2.0 }
        );
        // Invalid metadata (block_p_norm < 1.0) also uses calibrated steering.
        assert_eq!(
            resolve(
                "custom-wavelet",
                Some("subband-v1"),
                Some("steering"),
                Some((95.0, 0.70, 0.5)),
            ),
            ResolvedSteering::Lagrangian { block_p_norm: 2.0 }
        );
        // Unknown family without metadata defaults to metric-agnostic calibrated steering.
        assert_eq!(
            resolve("custom-wavelet", Some("subband-v1"), Some("steering"), None),
            ResolvedSteering::Lagrangian { block_p_norm: 2.0 }
        );
        // Explicit PsySteeringPolicy::PowerLaw DI always overrides Auto.
        let explicit = PsyLoopMetric::new(DummyMetric {
            family: "custom-wavelet",
            variant: Some("subband-v1"),
            map_key: Some("steering"),
            ..Default::default()
        })
        .with_policy(PsySteeringPolicy::PowerLaw {
            scale: 42.0,
            exponent: 0.75,
            block_p_norm: 8.0,
        })
        .resolved_steering();
        assert_eq!(
            explicit,
            ResolvedSteering::PowerLaw {
                scale: 42.0,
                exponent: 0.75,
                block_p_norm: 8.0,
            }
        );
    }

    #[test]
    fn auto_steering_and_targets_calibrate_margarine_ssim2_and_cvvdp() {
        // Butteraugli & Margarine use Butteraugli d-scale steering with no target override.
        let mut margarine = PsyLoopMetric::new(DummyMetric {
            variant: Some("jxl-rdo-exact"),
            ..dummy("margarine")
        });
        assert_eq!(margarine.resolved_steering(), ResolvedSteering::Butteraugli);
        assert_eq!(margarine.configure_target(1.5, None).unwrap(), None);

        // SSIMULACRA2 with weighted_sum selects linear weighted_sum + metric-agnostic calibrated steering.
        let mut ssim2_linear = PsyLoopMetric::new(DummyMetric {
            specs: &SSIM2_SPECS,
            ..dummy("ssimulacra2")
        });
        assert_eq!(
            ssim2_linear.effective_score_key(),
            Some("ssimulacra2.weighted_sum")
        );
        assert_eq!(
            ssim2_linear.resolved_steering(),
            ResolvedSteering::Lagrangian { block_p_norm: 2.0 }
        );
        assert_eq!(ssim2_linear.configure_target(2.0, None).unwrap(), None);
        // Caller-supplied target_score override still passes through cleanly.
        assert_eq!(
            ssim2_linear.configure_target(2.0, Some(1.25)).unwrap(),
            Some(1.25)
        );

        // SSIMULACRA2 without weighted_sum also uses calibrated steering with no hardcoded target.
        let mut ssim2_deficit = PsyLoopMetric::new(DummyMetric {
            specs: &SSIM2_ONLY_SPECS,
            ..dummy("ssimulacra2")
        });
        assert_eq!(ssim2_deficit.effective_score_key(), None);
        assert_eq!(
            ssim2_deficit.resolved_steering(),
            ResolvedSteering::Lagrangian { block_p_norm: 2.0 }
        );
        assert_eq!(ssim2_deficit.configure_target(1.0, None).unwrap(), None);

        // CVVDP uses metric-agnostic calibrated steering under Auto (with explicit target override preserved).
        let mut cv_sdr = PsyLoopMetric::new(DummyMetric {
            variant: Some("spatial"),
            display: Some("standard_4k"),
            ..dummy("cvvdp")
        });
        assert_eq!(
            cv_sdr.resolved_steering(),
            ResolvedSteering::Lagrangian { block_p_norm: 2.0 }
        );
        assert_eq!(cv_sdr.configure_target(2.0, None).unwrap(), None);
        assert_eq!(
            cv_sdr.configure_target(2.0, Some(0.15)).unwrap(),
            Some(0.15)
        );

        // Extensive Euler share map (`sum == ws`) and intensive density map (`mean == ws`)
        // must reduce to identical `tile_dist` under `ssimulacra2` PowerLaw normalization.
        let (w, h) = (16usize, 16usize);
        let npix = (w * h) as f32;
        let intensive: alloc::vec::Vec<f32> = (0..w * h)
            .map(|i| 0.4 + 1.2 * ((i % 17) as f32 / 16.0))
            .collect();
        let extensive: alloc::vec::Vec<f32> = intensive.iter().map(|&v| v / npix).collect();
        let ws = intensive.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(npix);
        let map_spec = psy::ScoreSpec::new("diffmap", psy::Direction::Lower).with_perfect(0.0);
        let grid = psy::MapGrid::new(w as u32, h as u32).unwrap();
        let ac_strategy = AcStrategyMap::new_dct8(w / 8, h / 8);
        let steering = ResolvedSteering::PowerLaw {
            scale: 1.15,
            exponent: 1.0,
            block_p_norm: 4.0,
        };
        let mut td_intensive = [0.0f32; 4];
        let mut td_extensive = [0.0f32; 4];
        let m_int = psy::MapView::new(
            &map_spec,
            PlaneView::from_samples(
                &intensive,
                w as u32,
                h as u32,
                PlaneFormat::new(PlaneRole::Y, SampleType::F32),
            )
            .unwrap(),
            grid,
        );
        let m_ext = psy::MapView::new(
            &map_spec,
            PlaneView::from_samples(
                &extensive,
                w as u32,
                h as u32,
                PlaneFormat::new(PlaneRole::Y, SampleType::F32),
            )
            .unwrap(),
            grid,
        );
        reduce_map_view_to_tiles(
            &m_int,
            w,
            h,
            &ac_strategy,
            &mut td_intensive,
            steering,
            ws,
            Some(ws),
        )
        .unwrap();
        reduce_map_view_to_tiles(
            &m_ext,
            w,
            h,
            &ac_strategy,
            &mut td_extensive,
            steering,
            ws,
            Some(ws),
        )
        .unwrap();
        for (a, b) in td_intensive.iter().zip(td_extensive.iter()) {
            assert!(
                (*a - *b).abs() <= 1e-5,
                "extensive vs intensive tile_dist mismatch: {td_extensive:?} vs {td_intensive:?}"
            );
        }
    }

    #[test]
    fn zensim_profiles_and_metadata_priority_match_target_units() {
        // Under Auto, all zensim profiles (with or without legacy config hints)
        // use self-calibrated steering with no hardcoded target override.
        for (family, variant, steering_cfg, target_cfg) in [
            (
                "zensim",
                Some("a"),
                Some((777.0, 0.55, 4.0)),
                Some((15.0, 0.50)),
            ),
            ("zensim", Some("a"), None, None),
            ("zensim-b", None, None, None),
            ("zensim", Some("b"), None, None),
        ] {
            let mut zensim = PsyLoopMetric::new(DummyMetric {
                variant,
                steering_cfg,
                target_cfg,
                ..dummy(family)
            });
            assert_eq!(
                zensim.resolved_steering(),
                ResolvedSteering::Lagrangian { block_p_norm: 2.0 }
            );
            assert_eq!(zensim.configure_target(2.0, None).unwrap(), None);
        }
    }

    #[test]
    fn compare_tiles_map_only_sets_skip_scores_and_falls_back_for_relative() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let (w, h) = (8usize, 8usize);
        let plane = alloc::vec![0.5f32; w * h];
        let ac = AcStrategyMap::new_dct8(1, 1);

        let spy = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let mut pl = PsyLoopMetric::new(DummyMetric {
            spy: Some(Arc::clone(&spy)),
            ..dummy("spy")
        })
        .with_policy(PsySteeringPolicy::PowerLaw {
            scale: 2.0,
            exponent: 0.5,
            block_p_norm: 2.0,
        });
        pl.set_reference(&plane, &plane, &plane, w, h).unwrap();
        let mut td = [0.0f32; 1];
        pl.compare_tiles_map_only(
            &plane,
            &plane,
            &plane,
            w,
            w,
            h,
            &ac,
            &mut td,
            &enough::Unstoppable,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (spy.0.load(Ordering::SeqCst), spy.1.load(Ordering::SeqCst)),
            (1, 0)
        );
        assert!((td[0] - 1.0).abs() < 1e-5);

        // Calibrated Auto steering also allows map-only evaluation without scalar score overhead.
        let spy = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let mut auto_lag = PsyLoopMetric::new(DummyMetric {
            spy: Some(Arc::clone(&spy)),
            ..dummy("spy")
        });
        auto_lag
            .set_reference(&plane, &plane, &plane, w, h)
            .unwrap();
        let mut td_lag = [0.0f32; 1];
        auto_lag
            .compare_tiles_map_only(
                &plane,
                &plane,
                &plane,
                w,
                w,
                h,
                &ac,
                &mut td_lag,
                &enough::Unstoppable,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            (spy.0.load(Ordering::SeqCst), spy.1.load(Ordering::SeqCst)),
            (1, 0)
        );
        assert!((td_lag[0] - 0.25).abs() < 1e-5);

        // Explicit RelativeToScore requires scalar frame_loss so it falls back to full evaluation.
        let spy = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let mut rel = PsyLoopMetric::new(DummyMetric {
            spy: Some(Arc::clone(&spy)),
            ..dummy("spy")
        })
        .with_policy(PsySteeringPolicy::RelativeToScore {
            tile_scale: 1.0,
            target_loss: None,
        });
        rel.set_reference(&plane, &plane, &plane, w, h).unwrap();
        let mut td_rel = [0.0f32; 1];
        rel.compare_tiles_map_only(
            &plane,
            &plane,
            &plane,
            w,
            w,
            h,
            &ac,
            &mut td_rel,
            &enough::Unstoppable,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (spy.0.load(Ordering::SeqCst), spy.1.load(Ordering::SeqCst)),
            (0, 1)
        );
        assert!((td_rel[0] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn preferred_input_format_and_rdo_score_selection() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        use zenpsy_api::{ScoreScale, SpatialPooling};

        static MAX_DEAD: ScoreSpec = ScoreSpec::new("max_dead", Direction::Lower)
            .with_perfect(0.0)
            .with_spatial_pooling(SpatialPooling::Max);
        static LIN_ENERGY: ScoreSpec = ScoreSpec::new("lin_e", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::LinearEnergy)
            .with_spatial_pooling(SpatialPooling::Mean);
        static MAP_SPEC: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0);

        struct DualScoreEval {
            w: u32,
            h: u32,
            map: alloc::vec::Vec<f32>,
        }
        impl Evaluation for DualScoreEval {
            fn scores(&self) -> impl Iterator<Item = Score<'_>> {
                [Score::new(&MAX_DEAD, 9.5), Score::new(&LIN_ENERGY, 1.25)].into_iter()
            }
            fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
                let plane = PlaneView::from_samples(
                    &self.map,
                    self.w,
                    self.h,
                    PlaneFormat::new(PlaneRole::Y, SampleType::F32),
                )
                .unwrap();
                core::iter::once(MapView::new(
                    &MAP_SPEC,
                    plane,
                    zenpsy_api::MapGrid::new(self.w, self.h).unwrap(),
                ))
            }
        }

        // Format-checking mock: records observed FrameView variant kind:
        // 1 = RGB8_SRGB packed, 2 = RGBF32_LINEAR packed, 3 = Planar.
        struct FmtProbeMetric {
            family: &'static str,
            pref: InputFormatPreference,
            seen_ref: Arc<AtomicUsize>,
            seen_cand: Arc<AtomicUsize>,
        }
        struct FmtProbePrepared {
            w: u32,
            h: u32,
            seen_cand: Arc<AtomicUsize>,
        }

        fn classify_frame(f: &FrameView<'_>) -> usize {
            match f {
                FrameView::Packed(p) if p.format() == &formats::RGB8_SRGB => 1,
                FrameView::Packed(p) if p.format() == &formats::RGBF32_LINEAR => 2,
                FrameView::Planar(_) => 3,
                _ => 99,
            }
        }

        impl Metric for FmtProbeMetric {
            type Output = DualScoreEval;
            fn id(&self) -> MetricId {
                MetricId::new(self.family, Implementation::new("fmt-probe", "0.1.0", 1))
            }
            fn primary_map_key(&self) -> Option<&str> {
                Some("diffmap")
            }
            fn preferred_input_format(&self) -> InputFormatPreference {
                self.pref
            }
            fn evaluate(
                &mut self,
                _: &FrameView<'_>,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                fail(MetricError::new(ErrorKind::UnsupportedInput))
            }
        }
        impl PrepareReference for FmtProbeMetric {
            type Prepared = FmtProbePrepared;
            fn warm_reference(
                &self,
                r: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Prepared> {
                self.seen_ref.store(classify_frame(r), Ordering::SeqCst);
                Ok(FmtProbePrepared {
                    w: r.width(),
                    h: r.height(),
                    seen_cand: Arc::clone(&self.seen_cand),
                })
            }
        }
        impl WarmReference for FmtProbePrepared {
            type Output = DualScoreEval;
            fn evaluate(
                &mut self,
                c: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.seen_cand.store(classify_frame(c), Ordering::SeqCst);
                Ok(DualScoreEval {
                    w: self.w,
                    h: self.h,
                    map: alloc::vec![0.5; (self.w * self.h) as usize],
                })
            }
        }

        let (w, h) = (8usize, 8usize);
        let plane = alloc::vec![0.25f32; w * h];
        let ac = AcStrategyMap::new_dct8(1, 1);

        // 1. LinearRgbF32Packed is honored on SDR BT.709 while SrgbU8Packed preserves
        //    lossless LinearRgbF32Planar (never truncating >8-bit/HDR/NaN); headline
        //    primary_score (9.5) is preserved for target-score/RelativeToScore parity.
        for (pref, expected_kind) in [
            (InputFormatPreference::SrgbU8Packed, 3usize),
            (InputFormatPreference::LinearRgbF32Packed, 2usize),
            (InputFormatPreference::LinearRgbF32Planar, 3usize),
            (InputFormatPreference::Unspecified, 3usize),
        ] {
            let seen_ref = Arc::new(AtomicUsize::new(0));
            let seen_cand = Arc::new(AtomicUsize::new(0));
            let mut m = PsyLoopMetric::new(FmtProbeMetric {
                family: "custom-rdo",
                pref,
                seen_ref: Arc::clone(&seen_ref),
                seen_cand: Arc::clone(&seen_cand),
            });
            m.set_reference(&plane, &plane, &plane, w, h).unwrap();
            let mut td = [0.0f32; 1];
            let loss = m
                .compare_with_tiles(
                    &plane,
                    &plane,
                    &plane,
                    w,
                    w,
                    h,
                    &ac,
                    &mut td,
                    &enough::Unstoppable,
                )
                .unwrap()
                .unwrap();
            assert_eq!(seen_ref.load(Ordering::SeqCst), expected_kind);
            assert_eq!(seen_cand.load(Ordering::SeqCst), expected_kind);
            assert!(
                (loss - 9.5).abs() < 1e-6,
                "PsyLoopMetric must preserve headline primary_score (9.5), got {loss}"
            );
            let mut dm = alloc::vec::Vec::new();
            let dm_loss = m.compare(&plane, &plane, &plane, w, w, h, &mut dm).unwrap();
            assert!((dm_loss - 9.5).abs() < 1e-6);
            m.release_scratch();
        }

        // 2. Wide-gamut Display P3 and BT.709+PQ HDR both ignore SDR packed hints
        //    and preserve full linear PlanarView.
        for (ce, intensity) in [
            (
                ColorEncoding {
                    want_icc: false,
                    color_space: JxlColorSpace::Rgb,
                    white_point: JxlWhitePoint::D65,
                    primaries: JxlPrimaries::P3,
                    transfer_function: JxlTransfer::Srgb,
                    rendering_intent: crate::headers::color_encoding::RenderingIntent::Relative,
                    custom_white_point: None,
                    custom_primaries: None,
                    gamma: None,
                },
                80.0,
            ),
            (
                ColorEncoding {
                    want_icc: false,
                    color_space: JxlColorSpace::Rgb,
                    white_point: JxlWhitePoint::D65,
                    primaries: JxlPrimaries::Srgb,
                    transfer_function: JxlTransfer::Pq,
                    rendering_intent: crate::headers::color_encoding::RenderingIntent::Relative,
                    custom_white_point: None,
                    custom_primaries: None,
                    gamma: None,
                },
                1000.0,
            ),
        ] {
            let seen_ref_hdr = Arc::new(AtomicUsize::new(0));
            let seen_cand_hdr = Arc::new(AtomicUsize::new(0));
            let mut hm = PsyLoopMetric::new(FmtProbeMetric {
                family: "custom-rdo",
                pref: InputFormatPreference::LinearRgbF32Packed,
                seen_ref: Arc::clone(&seen_ref_hdr),
                seen_cand: Arc::clone(&seen_cand_hdr),
            });
            hm.configure_color(Some(&ce), intensity).unwrap();
            hm.set_reference(&plane, &plane, &plane, w, h).unwrap();
            let mut dm = alloc::vec::Vec::new();
            hm.compare(&plane, &plane, &plane, w, w, h, &mut dm)
                .unwrap();
            assert_eq!(seen_ref_hdr.load(Ordering::SeqCst), 3);
            assert_eq!(seen_cand_hdr.load(Ordering::SeqCst), 3);
        }

        // 3. ExternalMetric::new(PsyLoopMetric::new(m)) matches into_external()
        //    for both Lagrangian Auto metrics and Butteraugli steering.
        let ext_auto = ExternalMetric::new(PsyLoopMetric::new(FmtProbeMetric {
            family: "custom-rdo",
            pref: InputFormatPreference::LinearRgbF32Planar,
            seen_ref: Arc::new(AtomicUsize::new(0)),
            seen_cand: Arc::new(AtomicUsize::new(0)),
        }));
        assert!(ext_auto.uses_lagrangian_steering());
        let ext_bfly = ExternalMetric::new(PsyLoopMetric::new(FmtProbeMetric {
            family: "butteraugli",
            pref: InputFormatPreference::LinearRgbF32Planar,
            seen_ref: Arc::new(AtomicUsize::new(0)),
            seen_cand: Arc::new(AtomicUsize::new(0)),
        }));
        assert!(!ext_bfly.uses_lagrangian_steering());
    }

    #[test]
    fn lagrangian_block_p_norm_matches_exact_minkowski_across_fast_and_general_grids() {
        let base = PsyLoopMetric::new(dummy("custom-rdo"));
        assert_eq!(
            base.resolved_steering(),
            ResolvedSteering::Lagrangian { block_p_norm: 2.0 }
        );
        let clamped_low = PsyLoopMetric::new(dummy("custom-rdo"))
            .with_block_p_norm(0.25)
            .with_block_p_norm(f32::NAN);
        assert_eq!(
            clamped_low.resolved_steering(),
            ResolvedSteering::Lagrangian { block_p_norm: 1.0 }
        );
        let clamped_high = PsyLoopMetric::new(dummy("custom-rdo"))
            .with_block_p_norm(32.0)
            .with_block_p_norm(f32::INFINITY);
        assert_eq!(
            clamped_high.resolved_steering(),
            ResolvedSteering::Lagrangian { block_p_norm: 16.0 }
        );

        let ac = AcStrategyMap::new_dct8(1, 1);

        // Non-uniform 8x8 block: one localized 4.0 spike against 0.5 background.
        let mut amp_px = alloc::vec![0.5f32; 64];
        amp_px[0] = 4.0;
        let energy_px: alloc::vec::Vec<f32> = amp_px.iter().map(|&a| a * a).collect();

        // Equivalent 4x4 patch grid covering 8x8 (2x2 pixel cells -> general MapGrid path).
        let mut amp_patch = alloc::vec![0.5f32; 16];
        amp_patch[0] = 4.0;
        let energy_patch: alloc::vec::Vec<f32> = amp_patch.iter().map(|&a| a * a).collect();

        let spec_dist = psy::ScoreSpec::new("test.dist", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(psy::ScoreScale::PerceptualDistance);
        let spec_energy = psy::ScoreSpec::new("test.energy", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(psy::ScoreScale::LinearEnergy);

        let grid_px = psy::MapGrid::new(8, 8).unwrap();
        let grid_patch = psy::MapGrid::new(8, 8)
            .unwrap()
            .with_cells(0, 0, 2, 2)
            .unwrap();
        let fmt = PlaneFormat::new(PlaneRole::Y, SampleType::F32);

        let mut prev_px = 0.0f32;
        for p in [2.0f32, 4.0, 8.0, 16.0] {
            let steering = ResolvedSteering::Lagrangian { block_p_norm: p };
            let pf = f64::from(p);
            let expected_px =
                ((4.0f64.powf(pf) + 63.0 * 0.5f64.powf(pf)) / 64.0).powf(1.0 / pf) as f32;
            let expected_patch =
                ((4.0f64.powf(pf) + 15.0 * 0.5f64.powf(pf)) / 16.0).powf(1.0 / pf) as f32;

            // Fast path: pixel-aligned 8x8 PerceptualDistance & LinearEnergy must agree.
            let mut td_px_d = [0.0f32; 1];
            let map_px_d = MapView::new(
                &spec_dist,
                PlaneView::from_samples(&amp_px, 8, 8, fmt).unwrap(),
                grid_px,
            );
            reduce_map_view_to_tiles(&map_px_d, 8, 8, &ac, &mut td_px_d, steering, 0.0, None)
                .unwrap();

            let mut td_px_e = [0.0f32; 1];
            let map_px_e = MapView::new(
                &spec_energy,
                PlaneView::from_samples(&energy_px, 8, 8, fmt).unwrap(),
                grid_px,
            );
            reduce_map_view_to_tiles(&map_px_e, 8, 8, &ac, &mut td_px_e, steering, 0.0, None)
                .unwrap();

            assert!(
                (td_px_d[0] - expected_px).abs() < 1e-5,
                "p={p} fast dist: got {}, expected {expected_px}",
                td_px_d[0]
            );
            assert!(
                (td_px_e[0] - expected_px).abs() < 1e-5,
                "p={p} fast energy: got {}, expected {expected_px}",
                td_px_e[0]
            );
            assert!(
                td_px_d[0] > prev_px,
                "p={p} must strictly increase sensitivity to localized spike"
            );
            prev_px = td_px_d[0];

            // General MapGrid path: 4x4 patch grid over 8x8.
            let mut td_patch_d = [0.0f32; 1];
            let map_patch_d = MapView::new(
                &spec_dist,
                PlaneView::from_samples(&amp_patch, 4, 4, fmt).unwrap(),
                grid_patch,
            );
            reduce_map_view_to_tiles(
                &map_patch_d,
                8,
                8,
                &ac,
                &mut td_patch_d,
                steering,
                0.0,
                None,
            )
            .unwrap();

            let mut td_patch_e = [0.0f32; 1];
            let map_patch_e = MapView::new(
                &spec_energy,
                PlaneView::from_samples(&energy_patch, 4, 4, fmt).unwrap(),
                grid_patch,
            );
            reduce_map_view_to_tiles(
                &map_patch_e,
                8,
                8,
                &ac,
                &mut td_patch_e,
                steering,
                0.0,
                None,
            )
            .unwrap();

            assert!(
                (td_patch_d[0] - expected_patch).abs() < 1e-5,
                "p={p} general dist: got {}, expected {expected_patch}",
                td_patch_d[0]
            );
            assert!(
                (td_patch_e[0] - expected_patch).abs() < 1e-5,
                "p={p} general energy: got {}, expected {expected_patch}",
                td_patch_e[0]
            );
        }
    }
}
