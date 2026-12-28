// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Lock-free two-step type-erased [`zenpsy_api::PreparePatchSession`] adapters
//! for Role-5 closed-loop group polish (`GroupJudge`).
//!
//! Two-step erasure keeps the prepared group reference on each Rayon worker's
//! stack above the borrowing `PatchSession` ranker/veto with zero locks and
//! `#![forbid(unsafe_code)]`.

#![cfg_attr(not(feature = "adaptive-rdo"), allow(dead_code))]

use alloc::{borrow::Cow, boxed::Box, format, string::String, sync::Arc};
use zenpsy_api::{
    self as psy, ErrorKind, EvalOpts, EvaluationRef, FrameView, MetricError, MetricResult,
    PatchDecision, PatchSession, PreparePatchSession, PrepareReference, PreparedReference,
    zenpixels::{
        ColorSpace, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride,
        SampleType, SignalRange,
    },
};

use crate::error::{Error, Result, check_stop};

/// Configuration for plugging any [`zenpsy_api::PreparePatchSession`] metric
/// into Role-5 terminal RDO (`GroupJudge`) as a primary ranker or cross-metric
/// veto (**unstable**, `psy-loop` feature).
///
/// Construct via [`PsyJudgeConfig::new`] and refine with
/// [`Self::with_score_key`], [`Self::with_shortlist`], and
/// [`Self::with_veto_scale`], then attach to an [`crate::EncodeRequest`] via
/// [`crate::EncodeRequest::with_rdo_ranker_config`] or
/// [`crate::EncodeRequest::with_rdo_veto_config`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PsyJudgeConfig<M> {
    metric: M,
    score_key: Option<String>,
    shortlist: usize,
    veto_scale: f32,
}

impl<M> PsyJudgeConfig<M> {
    /// Wrap `metric` with default Role-5 judge settings:
    /// auto-detected linear loss key (or primary score), shortlist `2`, and
    /// `veto_scale = 1.0`.
    pub fn new(metric: M) -> Self {
        Self {
            metric,
            score_key: None,
            shortlist: 2,
            veto_scale: 1.0,
        }
    }

    /// Select a specific named scalar score key instead of auto-detecting a
    /// linear internal energy key / primary score.
    pub fn with_score_key(mut self, key: impl Into<String>) -> Self {
        self.score_key = Some(key.into());
        self
    }

    /// Maximum number of top primary-ranked candidate moves examined by this
    /// veto per coefficient site (clamped to `>= 1`; default `2`).
    pub fn with_shortlist(mut self, n: usize) -> Self {
        self.shortlist = n.max(1);
        self
    }

    /// Scale divisor applied to the calibrated veto rate weight (`> 0.0`,
    /// default `1.0`). Larger values tighten the veto against distortion
    /// regressions; smaller values relax it.
    pub fn with_veto_scale(mut self, scale: f32) -> Self {
        self.veto_scale = scale;
        self
    }

    /// Borrow the configured metric factory.
    pub fn metric(&self) -> &M {
        &self.metric
    }

    /// Configured explicit scalar score key, if any.
    pub fn score_key(&self) -> Option<&str> {
        self.score_key.as_deref()
    }

    /// Configured veto shortlist size (`>= 1`).
    pub fn shortlist(&self) -> usize {
        self.shortlist
    }

    /// Configured veto rate-weight scale divisor.
    pub fn veto_scale(&self) -> f32 {
        self.veto_scale
    }
}

/// Strided planar linear-RGB region descriptor exchanged across the Role-5
/// erasure boundary without pulling `mode2_loop` types into `loop_metric`.
#[derive(Clone, Copy)]
pub(crate) struct PatchRegion<'a> {
    pub(crate) pixels: [&'a [f32]; 3],
    pub(crate) stride: usize,
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) x1: usize,
    pub(crate) y1: usize,
}

impl PatchRegion<'_> {
    #[inline]
    pub(crate) fn width(&self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub(crate) fn height(&self) -> usize {
        self.y1.saturating_sub(self.y0)
    }
}

/// Type-erased incremental primary ranker borrowing a worker-local
/// [`ErasedPreparedGroup`].
pub(crate) trait ErasedLocalRanker {
    fn delta(
        &mut self,
        patch: PatchRegion<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32>;

    fn install(&mut self, patch: PatchRegion<'_>, stop: Option<&dyn enough::Stop>) -> Result<()>;
}

/// Type-erased incremental transactional veto borrowing a worker-local
/// [`ErasedPreparedGroup`].
pub(crate) trait ErasedLocalVeto {
    fn shortlist(&self) -> usize;

    fn accept(
        &mut self,
        patch: PatchRegion<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<bool>;

    fn install(&mut self, patch: PatchRegion<'_>, stop: Option<&dyn enough::Stop>) -> Result<()>;

    fn trials(&self) -> (usize, usize);
}

/// Step 2 of lock-free two-step erasure: owns the prepared reference for one
/// frame (calibration) or one Rayon AC group worker, and mints borrowing
/// ranker/veto sessions on that worker's stack.
pub(crate) trait ErasedPreparedGroup: Send {
    /// Score a full candidate against this prepared reference using the exact
    /// same score key resolution as [`Self::make_ranker`] / [`Self::make_veto`].
    #[cfg(feature = "adaptive-rdo-polish")]
    fn score_candidate(
        &mut self,
        candidate: PatchRegion<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f64>;

    /// Mint a borrowing incremental ranker session over `baseline`.
    fn make_ranker<'a>(
        &'a self,
        baseline: PatchRegion<'_>,
        lambda_bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Box<dyn ErasedLocalRanker + 'a>>;

    /// Mint a borrowing incremental transactional veto session over `baseline`.
    fn make_veto<'a>(
        &'a self,
        baseline: PatchRegion<'_>,
        rate_weight: Option<f32>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Box<dyn ErasedLocalVeto + 'a>>;
}

/// Step 1 of lock-free two-step erasure: immutable `Send + Sync` factory shared
/// via `Arc<dyn ErasedPatchJudge + Send + Sync>` across Rayon workers with zero
/// mutex contention.
pub(crate) trait ErasedPatchJudge: Send + Sync {
    fn prepare_group(
        &self,
        source: PatchRegion<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Box<dyn ErasedPreparedGroup + Send>>;

    fn veto_scale(&self) -> f32;

    fn min_size(&self) -> (u32, u32);
}

/// Role-5 veto configuration stored on `EncodeRequest` and `VarDctEncoder`.
#[derive(Clone, Default)]
pub(crate) enum RdoVetoPolicy {
    /// Use the encoder's built-in default veto policy (0-byte parity).
    #[default]
    Default,
    /// Explicitly disable the Role-5 veto ([`crate::EncodeRequest::without_rdo_veto`]).
    Disabled,
    /// Use a caller-injected [`zenpsy_api::PreparePatchSession`] veto.
    Custom(Arc<dyn ErasedPatchJudge + Send + Sync>),
}

impl RdoVetoPolicy {
    pub(crate) fn is_default(&self) -> bool {
        matches!(self, Self::Default)
    }
}

pub(crate) fn erase_patch_judge<M>(
    config: PsyJudgeConfig<M>,
) -> Arc<dyn ErasedPatchJudge + Send + Sync>
where
    M: PrepareReference + Send + Sync + 'static,
    M::Prepared: PreparePatchSession + Send,
{
    Arc::new(PsyJudgeAdapter { config })
}

const KNOWN_LINEAR_LOSS_KEYS: &[&str] = &["ssimulacra2.weighted_sum", "cvvdp.distortion"];

fn region_to_frame_view<'a>(
    region: PatchRegion<'a>,
    color: &'a ColorSpace,
) -> Result<FrameView<'a>> {
    let width = region.width();
    let height = region.height();
    let w = u32::try_from(width).map_err(|_| Error::InvalidImageDimensions(width, height))?;
    let h = u32::try_from(height).map_err(|_| Error::InvalidImageDimensions(width, height))?;
    let build_plane = |plane: &'a [f32], role: PlaneRole| -> Result<PlaneView<'a>> {
        PlaneView::from_samples_strided(
            plane,
            w,
            h,
            SampleStride(region.stride),
            PlaneFormat::new(role, SampleType::F32),
        )
        .map_err(|e| Error::InvalidInput(format!("zenpsy strided plane view: {e}")))
    };
    let [r, g, b] = region.pixels;
    let views = [
        build_plane(r, PlaneRole::R)?,
        build_plane(g, PlaneRole::G)?,
        build_plane(b, PlaneRole::B)?,
    ];
    PlanarView::new(w, h, &views)
        .map(|v| {
            FrameView::from(
                v.with_color_ref(color)
                    .with_range_override(SignalRange::Full),
            )
        })
        .map_err(|e| Error::InvalidInput(format!("zenpsy planar view: {e}")))
}

fn region_to_pixel_rect(region: PatchRegion<'_>) -> Result<PixelRect> {
    let to_u32 = |v: usize| -> Result<u32> {
        u32::try_from(v).map_err(|_| Error::InvalidImageDimensions(region.width(), region.height()))
    };
    Ok(PixelRect::new(
        to_u32(region.x0)?,
        to_u32(region.y0)?,
        to_u32(region.width())?,
        to_u32(region.height())?,
    ))
}

fn map_metric_err(err: psy::whereat::At<MetricError>) -> Error {
    if matches!(err.error().kind(), ErrorKind::Stopped(_)) {
        Error::Cancelled
    } else {
        Error::InvalidInput(format!("zenpsy group judge: {err}"))
    }
}

fn extract_loss(eval: &EvaluationRef<'_>, score_key: Option<&str>) -> MetricResult<f64> {
    let score = match score_key {
        Some(key) => eval.score(key).ok_or_else(|| {
            psy::whereat::at(
                MetricError::new(ErrorKind::Internal)
                    .with_message("requested score key missing from zenpsy evaluation"),
            )
        })?,
        None => eval.rdo_score().ok_or_else(|| {
            psy::whereat::at(
                MetricError::new(ErrorKind::Internal)
                    .with_message("zenpsy evaluation returned no scores"),
            )
        })?,
    };
    score.loss().ok_or_else(|| {
        psy::whereat::at(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("zenpsy score lacks finite ordered perfect value"),
        )
    })
}

fn resolve_auto_score_key(
    eval: &EvaluationRef<'_>,
    explicit: Option<&str>,
) -> Option<Cow<'static, str>> {
    if let Some(key) = explicit {
        return Some(Cow::Owned(String::from(key)));
    }
    for &key in KNOWN_LINEAR_LOSS_KEYS {
        if eval.score(key).is_some() {
            return Some(Cow::Borrowed(key));
        }
    }
    None
}

fn resolve_session_key_and_loss<S: PatchSession>(
    session: &S,
    explicit: Option<&str>,
) -> Result<(Option<Cow<'static, str>>, f64)> {
    let mut resolved_key = None;
    let mut base_loss = None;
    session
        .with_current(&mut |eval| {
            let key = resolve_auto_score_key(eval, explicit);
            let loss = extract_loss(eval, key.as_deref())?;
            resolved_key = key;
            base_loss = Some(loss);
            Ok(())
        })
        .map_err(map_metric_err)?;
    let loss = base_loss.ok_or_else(|| {
        Error::InvalidInput("zenpsy PatchSession::with_current did not invoke consumer".into())
    })?;
    Ok((resolved_key, loss))
}

struct PsyJudgeAdapter<M> {
    config: PsyJudgeConfig<M>,
}

impl<M> ErasedPatchJudge for PsyJudgeAdapter<M>
where
    M: PrepareReference + Send + Sync + 'static,
    M::Prepared: PreparePatchSession + Send,
{
    fn prepare_group(
        &self,
        source: PatchRegion<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Box<dyn ErasedPreparedGroup + Send>> {
        check_stop(stop)?;
        let color = ColorSpace::LINEAR_SRGB;
        let view = region_to_frame_view(source, &color)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let prepared =
            psy::prepare_reference(&self.config.metric, &view, opts).map_err(map_metric_err)?;
        if !prepared.supports_patch_session() {
            return Err(Error::InvalidInput(
                "zenpsy group judge: prepared reference does not support patch sessions".into(),
            ));
        }
        Ok(Box::new(PsyPreparedGroup {
            prepared,
            color,
            score_key: self.config.score_key.clone(),
            shortlist: self.config.shortlist,
        }))
    }

    fn veto_scale(&self) -> f32 {
        self.config.veto_scale
    }

    fn min_size(&self) -> (u32, u32) {
        self.config.metric.min_size().unwrap_or((1, 1))
    }
}

struct PsyPreparedGroup<P> {
    prepared: PreparedReference<P>,
    color: ColorSpace,
    score_key: Option<String>,
    shortlist: usize,
}

impl<P> ErasedPreparedGroup for PsyPreparedGroup<P>
where
    P: PreparePatchSession + Send + 'static,
{
    #[cfg(feature = "adaptive-rdo-polish")]
    fn score_candidate(
        &mut self,
        candidate: PatchRegion<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f64> {
        check_stop(stop)?;
        let view = region_to_frame_view(candidate, &self.color)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let explicit = self.score_key.as_deref();
        let mut loss = None;
        self.prepared
            .with_evaluation(&view, opts, &mut |eval| {
                let key = resolve_auto_score_key(eval, explicit);
                loss = Some(extract_loss(eval, key.as_deref())?);
                Ok(())
            })
            .map_err(map_metric_err)?;
        loss.ok_or_else(|| {
            Error::InvalidInput(
                "zenpsy PreparedReference::with_evaluation did not invoke consumer".into(),
            )
        })
    }

    fn make_ranker<'a>(
        &'a self,
        baseline: PatchRegion<'_>,
        lambda_bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Box<dyn ErasedLocalRanker + 'a>> {
        check_stop(stop)?;
        let view = region_to_frame_view(baseline, &self.color)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let session = self
            .prepared
            .prepare_patch_session(&view, opts)
            .map_err(map_metric_err)?;
        let (score_key, base_loss) =
            resolve_session_key_and_loss(&session, self.score_key.as_deref())?;
        Ok(Box::new(ErasedSessionRanker {
            session,
            color: self.color.clone(),
            score_key,
            lambda_bits,
            base_loss,
        }))
    }

    fn make_veto<'a>(
        &'a self,
        baseline: PatchRegion<'_>,
        rate_weight: Option<f32>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Box<dyn ErasedLocalVeto + 'a>> {
        check_stop(stop)?;
        let view = region_to_frame_view(baseline, &self.color)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let session = self
            .prepared
            .prepare_patch_session(&view, opts)
            .map_err(map_metric_err)?;
        let (score_key, base_loss) =
            resolve_session_key_and_loss(&session, self.score_key.as_deref())?;
        Ok(Box::new(ErasedSessionVeto {
            session,
            color: self.color.clone(),
            score_key,
            rate_weight,
            shortlist: self.shortlist,
            base_loss,
            examined: 0,
            rejected: 0,
        }))
    }
}

struct ErasedSessionRanker<S> {
    session: S,
    color: ColorSpace,
    score_key: Option<Cow<'static, str>>,
    lambda_bits: f32,
    base_loss: f64,
}

impl<S: PatchSession> ErasedLocalRanker for ErasedSessionRanker<S> {
    fn delta(
        &mut self,
        patch: PatchRegion<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32> {
        check_stop(stop)?;
        let view = region_to_frame_view(patch, &self.color)?;
        let roi = region_to_pixel_rect(patch)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let score_key = self.score_key.as_deref();
        let mut probed = None;
        self.session
            .with_probe_patch(roi, &view, opts, &mut |eval| {
                probed = Some(extract_loss(eval, score_key)?);
                Ok(())
            })
            .map_err(map_metric_err)?;
        let probed = probed.ok_or_else(|| {
            Error::InvalidInput("zenpsy with_probe_patch did not invoke consumer".into())
        })?;
        Ok((probed - self.base_loss) as f32 + self.lambda_bits * bits)
    }

    fn install(&mut self, patch: PatchRegion<'_>, stop: Option<&dyn enough::Stop>) -> Result<()> {
        check_stop(stop)?;
        let view = region_to_frame_view(patch, &self.color)?;
        let roi = region_to_pixel_rect(patch)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let score_key = self.score_key.as_deref();
        let mut updated = None;
        self.session
            .with_apply_patch(roi, &view, opts, &mut |eval| {
                updated = Some(extract_loss(eval, score_key)?);
                Ok(())
            })
            .map_err(map_metric_err)?;
        self.base_loss = updated.ok_or_else(|| {
            Error::InvalidInput("zenpsy with_apply_patch did not invoke consumer".into())
        })?;
        Ok(())
    }
}

struct ErasedSessionVeto<S> {
    session: S,
    color: ColorSpace,
    score_key: Option<Cow<'static, str>>,
    rate_weight: Option<f32>,
    shortlist: usize,
    base_loss: f64,
    examined: usize,
    rejected: usize,
}

impl<S: PatchSession> ErasedLocalVeto for ErasedSessionVeto<S> {
    fn shortlist(&self) -> usize {
        self.shortlist
    }

    fn accept(
        &mut self,
        patch: PatchRegion<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<bool> {
        check_stop(stop)?;
        self.examined += 1;
        let view = region_to_frame_view(patch, &self.color)?;
        let roi = region_to_pixel_rect(patch)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let before = self.base_loss;
        let rate_weight = self.rate_weight;
        let score_key = self.score_key.as_deref();
        let mut committed_loss = None;
        let decision = self
            .session
            .try_patch(roi, &view, opts, &mut |eval| {
                let after = extract_loss(eval, score_key)?;
                let keep = match rate_weight {
                    Some(weight) => (after - before) + f64::from(weight) * f64::from(bits) < 0.0,
                    None => after <= before,
                };
                if keep {
                    committed_loss = Some(after);
                    Ok(PatchDecision::Commit)
                } else {
                    Ok(PatchDecision::Rollback)
                }
            })
            .map_err(map_metric_err)?;
        match decision {
            PatchDecision::Commit => {
                if let Some(after) = committed_loss {
                    self.base_loss = after;
                }
                Ok(true)
            }
            PatchDecision::Rollback => {
                self.rejected += 1;
                Ok(false)
            }
        }
    }

    fn install(&mut self, patch: PatchRegion<'_>, stop: Option<&dyn enough::Stop>) -> Result<()> {
        check_stop(stop)?;
        let view = region_to_frame_view(patch, &self.color)?;
        let roi = region_to_pixel_rect(patch)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let score_key = self.score_key.as_deref();
        let mut updated = None;
        self.session
            .with_apply_patch(roi, &view, opts, &mut |eval| {
                updated = Some(extract_loss(eval, score_key)?);
                Ok(())
            })
            .map_err(map_metric_err)?;
        self.base_loss = updated.ok_or_else(|| {
            Error::InvalidInput("zenpsy with_apply_patch did not invoke consumer".into())
        })?;
        Ok(())
    }

    fn trials(&self) -> (usize, usize) {
        (self.examined, self.rejected)
    }
}
