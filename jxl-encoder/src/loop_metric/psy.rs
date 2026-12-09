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
    self as psy, ErrorKind, EvalOpts, FrameView, MapView, MetricError, PrepareReference,
    PreparedReference, WarmReference,
    zenpixels::{
        ColorSpace, PlanarView, PlaneFormat, PlaneRole, PlaneView, Primaries as ZpPrimaries,
        SampleStride, SampleType, SignalRange, Transfer as ZpTransfer,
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
    /// - `"zensim-a"` / `"zensim"` → [`Self::ZensimA`]
    /// - Any other ordered metric with finite `perfect()` → [`Self::RelativeToScore`]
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
}

#[derive(Clone, Copy, Debug)]
enum ResolvedSteering {
    Butteraugli,
    ZensimA,
    RelativeToScore { tile_scale: f32 },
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
    color: ColorSpace,
    intensity_target: f32,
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
            color: ColorSpace::LINEAR_SRGB,
            intensity_target: 80.0,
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

    fn resolved_steering(&self) -> ResolvedSteering {
        match self.policy {
            PsySteeringPolicy::Butteraugli => ResolvedSteering::Butteraugli,
            PsySteeringPolicy::ZensimA => ResolvedSteering::ZensimA,
            PsySteeringPolicy::RelativeToScore { tile_scale, .. } => {
                ResolvedSteering::RelativeToScore { tile_scale }
            }
            PsySteeringPolicy::Auto => {
                let family = self.metric.id().family();
                if family.eq_ignore_ascii_case("butteraugli") {
                    ResolvedSteering::Butteraugli
                } else if family.eq_ignore_ascii_case("zensim-a")
                    || family.eq_ignore_ascii_case("zensim")
                {
                    ResolvedSteering::ZensimA
                } else {
                    ResolvedSteering::RelativeToScore { tile_scale: 1.0 }
                }
            }
        }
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
        let view = FrameView::from(build_planar_view(
            &self.color,
            planes,
            stride,
            width,
            height,
        )?);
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
    ) -> Result<f64, String> {
        let steering = self.resolved_steering();
        let score_key = self.score_key.clone();
        let map_req = self.effective_map_request().map(|s| s.to_string());
        let view = FrameView::from(build_planar_view(
            &self.color,
            planes,
            stride,
            width,
            height,
        )?);
        let prepared = self
            .prepared
            .as_mut()
            .ok_or_else(|| String::from("zenpsy metric compared before set_reference"))?;
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop);
        let opts = match map_req.as_deref() {
            Some(key) => EvalOpts::new().with_pulse(&pulse).with_map(key),
            None => EvalOpts::new().with_pulse(&pulse).with_native_map(),
        };

        let mut loss = None;
        prepared
            .with_evaluation(&view, opts, &mut |eval| {
                let score_item = match score_key.as_deref() {
                    Some(k) => eval.score(k).ok_or_else(|| {
                        psy::whereat::at(
                            MetricError::new(ErrorKind::Internal)
                                .with_message("requested score key missing from evaluation"),
                        )
                    })?,
                    None => eval.primary_score().ok_or_else(|| {
                        psy::whereat::at(
                            MetricError::new(ErrorKind::Internal)
                                .with_message("evaluation returned no scores"),
                        )
                    })?,
                };
                let frame_loss = score_item.loss().ok_or_else(|| {
                    psy::whereat::at(
                        MetricError::new(ErrorKind::UnsupportedInput)
                            .with_message("score lacks finite ordered perfect value"),
                    )
                })?;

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

                reduce_map_view_to_tiles(
                    &map,
                    width,
                    height,
                    ac_strategy,
                    tile_dist,
                    steering,
                    frame_loss,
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
        let score_key = self.score_key.clone();
        let map_req = self.effective_map_request().map(|s| s.to_string());
        let view = FrameView::from(build_planar_view(
            &self.color,
            planes,
            stride,
            width,
            height,
        )?);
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

    fn is_deterministic(&self) -> bool {
        self.prepared
            .as_ref()
            .is_some_and(PreparedReference::is_deterministic)
    }

    fn estimated_reference_bytes(&self, width: usize, height: usize) -> Option<usize> {
        let w = u32::try_from(width).ok()?;
        let h = u32::try_from(height).ok()?;
        let bytes = self.metric.reference_memory(w, h)?.persistent_bytes;
        usize::try_from(bytes).ok()
    }

    fn release_scratch(&mut self) {
        if let Some(p) = self.prepared.as_mut() {
            p.release_scratch();
        }
    }

    fn configure_color(
        &mut self,
        color: Option<&ColorEncoding>,
        intensity_target: f32,
    ) -> Result<(), String> {
        self.intensity_target = intensity_target;
        self.color = color_space_from_jxl(color, intensity_target)?;
        Ok(())
    }

    fn configure_target(
        &mut self,
        _target_distance: f32,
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
        ))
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

fn reduce_map_view_to_tiles(
    map: &MapView<'_>,
    width: usize,
    height: usize,
    ac_strategy: &AcStrategyMap,
    tile_dist: &mut [f32],
    steering: ResolvedSteering,
    frame_loss: f64,
) -> Result<(), &'static str> {
    let xsize_blocks = ac_strategy.xsize_blocks;
    let ysize_blocks = ac_strategy.ysize_blocks;
    if tile_dist.len() < xsize_blocks * ysize_blocks {
        return Err("tile_dist buffer too small for AC strategy grid");
    }
    tile_dist.fill(0.0);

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
            ResolvedSteering::ZensimA | ResolvedSteering::RelativeToScore { .. } => {
                let (use_sqrt, scale) = match steering {
                    ResolvedSteering::ZensimA => (true, ZENSIM_A_K_TILE_NORM),
                    ResolvedSteering::RelativeToScore { tile_scale } => (false, tile_scale),
                    ResolvedSteering::Butteraugli => unreachable!(),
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
        }
    }

    // General path: arbitrary MapGrid (subsampled/offset) and/or non-f32 sample type.
    let map_w = map.width();
    let map_h = map.height();
    let num_blocks = xsize_blocks * ysize_blocks;
    let mut accum = alloc::vec![0.0f64; num_blocks];
    let mut weight = alloc::vec![0.0f64; num_blocks];
    let is_butter = matches!(steering, ResolvedSteering::Butteraugli);
    let use_sqrt = matches!(steering, ResolvedSteering::ZensimA);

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
            let val = if is_butter {
                let v2 = loss * loss;
                let v4 = v2 * v2;
                let v8 = v4 * v4;
                v8 * v8
            } else {
                let amp = if use_sqrt { loss.sqrt() } else { loss };
                amp * amp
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
                    ResolvedSteering::ZensimA => ZENSIM_A_K_TILE_NORM * (s / w).sqrt() as f32,
                    ResolvedSteering::RelativeToScore { tile_scale } => {
                        tile_scale * (s / w).sqrt() as f32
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
