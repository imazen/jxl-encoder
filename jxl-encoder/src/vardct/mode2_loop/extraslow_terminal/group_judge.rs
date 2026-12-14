// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::super::spatial_qf::{AdaptiveExchange, AdaptiveLoss};
use super::super::ssim2_checkpoint::{Checkpoint, FrameSsim2, Rect, Region, ScoreScratch};
use crate::budget::MemoryBudget;
use crate::error::Result;
use crate::vardct::ssim2_rdo::{Ssim2Ref, ssim2_transform};
use alloc::sync::Arc;

#[cfg(feature = "adaptive-rdo-cvvdp")]
mod cvvdp;
#[cfg(feature = "adaptive-rdo-cvvdp")]
pub(in crate::vardct::mode2_loop) use cvvdp::FrameCvvdp;
#[cfg(feature = "adaptive-rdo-polish")]
pub(in crate::vardct::mode2_loop) use cvvdp::active_display_preset;

/// Active secondary cross-metric veto for closed-loop terminal RDO.
#[cfg(feature = "adaptive-rdo-cvvdp")]
#[allow(clippy::large_enum_variant)]
pub(super) enum ActiveVeto {
    Cvvdp(cvvdp::CvvdpVeto),
}

#[cfg(feature = "adaptive-rdo-cvvdp")]
impl ActiveVeto {
    #[allow(dead_code)]
    pub(super) fn new(
        source: &[f32],
        baseline: Region<'_>,
        rate_weight: Option<f32>,
    ) -> Result<Self> {
        Ok(Self::Cvvdp(cvvdp::CvvdpVeto::new(
            source,
            baseline,
            rate_weight,
        )?))
    }

    #[cfg(feature = "adaptive-rdo-polish")]
    pub(super) fn new_planar(
        source: Region<'_>,
        baseline: Region<'_>,
        rate_weight: Option<f32>,
    ) -> Result<Self> {
        Ok(Self::Cvvdp(cvvdp::CvvdpVeto::new_planar(
            source,
            baseline,
            rate_weight,
        )?))
    }
}

#[cfg(feature = "adaptive-rdo-cvvdp")]
impl LocalVeto for ActiveVeto {
    fn shortlist(&self) -> usize {
        match self {
            Self::Cvvdp(v) => v.shortlist(),
        }
    }

    fn accept(&mut self, patch: Region<'_>, bits: f32) -> Result<bool> {
        match self {
            Self::Cvvdp(v) => v.accept(patch, bits),
        }
    }

    fn install(&mut self, patch: Region<'_>) -> Result<()> {
        match self {
            Self::Cvvdp(v) => v.install(patch),
        }
    }

    fn trials(&self) -> (usize, usize) {
        match self {
            Self::Cvvdp(v) => v.trials(),
        }
    }
}

#[cfg(not(feature = "adaptive-rdo-cvvdp"))]
pub(super) type ActiveVeto = NoVeto;

/// Ranks a decoded rectangle against the currently accepted group pixels.
pub(super) trait LocalRanker {
    fn delta(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32>;
    fn install(&mut self, patch: Region<'_>, stop: Option<&dyn enough::Stop>) -> Result<()>;
}

/// Reviews primary-ranked proposals. Rejections leave its incumbent intact.
pub(in crate::vardct::mode2_loop) trait LocalVeto {
    fn shortlist(&self) -> usize;
    fn accept(&mut self, patch: Region<'_>, bits: f32) -> Result<bool>;
    fn install(&mut self, patch: Region<'_>) -> Result<()>;
    fn accept_with_stop(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<bool> {
        crate::error::check_stop(stop)?;
        self.accept(patch, bits)
    }
    fn install_with_stop(
        &mut self,
        patch: Region<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        crate::error::check_stop(stop)?;
        self.install(patch)
    }
    fn trials(&self) -> (usize, usize) {
        (0, 0)
    }
}

impl<V: LocalVeto> LocalVeto for Option<V> {
    fn shortlist(&self) -> usize {
        self.as_ref().map_or(1, LocalVeto::shortlist)
    }

    fn accept(&mut self, patch: Region<'_>, bits: f32) -> Result<bool> {
        self.as_mut().map_or(Ok(true), |v| v.accept(patch, bits))
    }

    fn install(&mut self, patch: Region<'_>) -> Result<()> {
        self.as_mut().map_or(Ok(()), |v| v.install(patch))
    }

    fn accept_with_stop(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<bool> {
        self.as_mut()
            .map_or(Ok(true), |v| v.accept_with_stop(patch, bits, stop))
    }

    fn install_with_stop(
        &mut self,
        patch: Region<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        self.as_mut()
            .map_or(Ok(()), |v| v.install_with_stop(patch, stop))
    }

    fn trials(&self) -> (usize, usize) {
        self.as_ref().map_or((0, 0), LocalVeto::trials)
    }
}

/// Active group veto: native built-in veto or lock-free caller-injected
/// [`zenpsy_api::PreparePatchSession`] veto borrowing a worker-local prepared
/// reference.
#[allow(clippy::large_enum_variant)]
pub(super) enum ActiveGroupVeto<'a> {
    Native(ActiveVeto),
    #[cfg(feature = "psy-loop")]
    Custom(alloc::boxed::Box<dyn crate::loop_metric::ErasedLocalVeto + 'a>),
    #[cfg(not(feature = "psy-loop"))]
    _Marker(core::marker::PhantomData<&'a ()>),
}

#[cfg(feature = "psy-loop")]
#[inline]
pub(super) fn region_to_patch(region: Region<'_>) -> crate::loop_metric::PatchRegion<'_> {
    crate::loop_metric::PatchRegion {
        pixels: region.pixels,
        stride: region.stride,
        x0: region.rect.x0,
        y0: region.rect.y0,
        x1: region.rect.x1,
        y1: region.rect.y1,
    }
}

impl LocalVeto for ActiveGroupVeto<'_> {
    fn shortlist(&self) -> usize {
        match self {
            Self::Native(v) => v.shortlist(),
            #[cfg(feature = "psy-loop")]
            Self::Custom(v) => v.shortlist(),
            #[cfg(not(feature = "psy-loop"))]
            Self::_Marker(_) => 1,
        }
    }

    fn accept(&mut self, patch: Region<'_>, bits: f32) -> Result<bool> {
        self.accept_with_stop(patch, bits, None)
    }

    fn install(&mut self, patch: Region<'_>) -> Result<()> {
        self.install_with_stop(patch, None)
    }

    fn accept_with_stop(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<bool> {
        match self {
            Self::Native(v) => v.accept_with_stop(patch, bits, stop),
            #[cfg(feature = "psy-loop")]
            Self::Custom(v) => v.accept(region_to_patch(patch), bits, stop),
            #[cfg(not(feature = "psy-loop"))]
            Self::_Marker(_) => Ok(true),
        }
    }

    fn install_with_stop(
        &mut self,
        patch: Region<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        match self {
            Self::Native(v) => v.install_with_stop(patch, stop),
            #[cfg(feature = "psy-loop")]
            Self::Custom(v) => v.install(region_to_patch(patch), stop),
            #[cfg(not(feature = "psy-loop"))]
            Self::_Marker(_) => Ok(()),
        }
    }

    fn trials(&self) -> (usize, usize) {
        match self {
            Self::Native(v) => v.trials(),
            #[cfg(feature = "psy-loop")]
            Self::Custom(v) => v.trials(),
            #[cfg(not(feature = "psy-loop"))]
            Self::_Marker(_) => (0, 0),
        }
    }
}

/// Primary local ranker for the non-`polish_cross` fallback path (`Judge`).
#[allow(clippy::large_enum_variant)]
pub(super) enum ActiveLocalRanker<'a> {
    Native(Ssim2Ranker<'a>),
    #[cfg(feature = "psy-loop")]
    Custom(alloc::boxed::Box<dyn crate::loop_metric::ErasedLocalRanker + 'a>),
}

impl LocalRanker for ActiveLocalRanker<'_> {
    fn delta(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32> {
        match self {
            Self::Native(r) => r.delta(patch, bits, stop),
            #[cfg(feature = "psy-loop")]
            Self::Custom(r) => r.delta(region_to_patch(patch), bits, stop),
        }
    }

    fn install(&mut self, patch: Region<'_>, stop: Option<&dyn enough::Stop>) -> Result<()> {
        match self {
            Self::Native(r) => r.install(patch, stop),
            #[cfg(feature = "psy-loop")]
            Self::Custom(r) => r.install(region_to_patch(patch), stop),
        }
    }
}

#[cfg(not(feature = "adaptive-rdo-cvvdp"))]
pub(super) struct NoVeto;

#[cfg(not(feature = "adaptive-rdo-cvvdp"))]
impl LocalVeto for NoVeto {
    fn shortlist(&self) -> usize {
        1
    }

    fn accept(&mut self, _: Region<'_>, _: f32) -> Result<bool> {
        Ok(true)
    }

    fn install(&mut self, _: Region<'_>) -> Result<()> {
        Ok(())
    }
}

/// Both policies see the same decoded rectangle and follow the same commits.
/// Pixel coordinates at this boundary are relative to the group window.
pub(super) struct GroupJudge<P, V> {
    window: Rect,
    primary: P,
    veto: V,
}

impl<P: LocalRanker, V: LocalVeto> GroupJudge<P, V> {
    pub(super) fn new(window: Rect, primary: P, veto: V) -> Self {
        Self {
            window,
            primary,
            veto,
        }
    }

    fn local<'a>(&self, patch: Region<'a>) -> Region<'a> {
        let rect = patch.rect;
        debug_assert_eq!(rect.intersection(self.window), Some(rect));
        Region {
            rect: Rect {
                x0: rect.x0 - self.window.x0,
                x1: rect.x1 - self.window.x0,
                y0: rect.y0 - self.window.y0,
                y1: rect.y1 - self.window.y0,
            },
            ..patch
        }
    }

    pub(super) fn delta(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32> {
        let patch = self.local(patch);
        self.primary.delta(patch, bits, stop)
    }

    pub(super) fn accept(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<bool> {
        self.accept_distinct(patch, patch, bits, stop)
    }

    pub(super) fn accept_distinct(
        &mut self,
        primary: Region<'_>,
        veto: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<bool> {
        let primary = self.local(primary);
        let veto = self.local(veto);
        if self.veto.accept_with_stop(veto, bits, stop)? {
            self.primary.install(primary, stop)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub(super) fn install(
        &mut self,
        patch: Region<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        self.install_distinct(patch, patch, stop)
    }

    pub(super) fn install_distinct(
        &mut self,
        primary: Region<'_>,
        veto: Region<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        let primary = self.local(primary);
        let veto = self.local(veto);
        self.veto.install_with_stop(veto, stop)?;
        self.primary.install(primary, stop)
    }

    pub(super) fn shortlist(&self) -> usize {
        self.veto.shortlist()
    }

    pub(super) fn veto_trials(&self) -> (usize, usize) {
        self.veto.trials()
    }
}

pub(super) struct Ssim2Ranker<'a> {
    frame: FrameSsim2<'a>,
    score: ScoreScratch,
    checkpoint: Checkpoint,
    lambda_bits: f32,
    base_loss: f32,
}

impl<'a> Ssim2Ranker<'a> {
    pub(super) fn new(
        reference: &'a Ssim2Ref,
        baseline: Region<'_>,
        exchange: AdaptiveExchange,
        frame_area: usize,
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let frame = FrameSsim2::new(reference, baseline, budget, stop)?;
        let mut lambda_bits = exchange.slope * 100.0 / exchange.reference_bits as f32;
        if matches!(exchange.loss, AdaptiveLoss::WeightedSum) {
            let sum = frame.weighted_sum();
            let dx = (sum * 1e-4).max(1e-8);
            lambda_bits *= ((ssim2_transform(sum) - ssim2_transform(sum + dx)) / dx) as f32;
        }
        lambda_bits *= frame_area as f32 / (baseline.rect.width() * baseline.rect.height()) as f32;
        Ok(Self {
            base_loss: frame.loss() as f32,
            frame,
            score: ScoreScratch::default(),
            checkpoint: Checkpoint::default(),
            lambda_bits,
        })
    }
}

impl LocalRanker for Ssim2Ranker<'_> {
    fn delta(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32> {
        let loss = self.frame.score_region(patch, &mut self.score, stop)? as f32;
        Ok(loss - self.base_loss + self.lambda_bits * bits)
    }

    fn install(&mut self, patch: Region<'_>, stop: Option<&dyn enough::Stop>) -> Result<()> {
        self.frame.apply(patch, &mut self.checkpoint, stop)?;
        self.frame.keep(&mut self.checkpoint);
        self.base_loss = self.frame.loss() as f32;
        Ok(())
    }
}

#[cfg(feature = "psy-loop")]
#[allow(dead_code)]
mod psy_adapters {
    use super::{LocalRanker, LocalVeto, Rect, Region};
    use crate::budget::vec_with_capacity_fallible;
    use crate::error::{Error, Result};
    use alloc::{format, vec::Vec};
    use zenpsy_api::{
        self as psy, ErrorKind, EvalOpts, EvaluationRef, FrameView, MetricError, MetricResult,
        PatchDecision, PatchSession, PrepareRegion, PreparedReference, WarmReference,
        zenpixels::{
            ColorSpace, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride,
            SampleType, SignalRange,
        },
    };

    /// Build a zero-copy `zenpsy_api::FrameView` directly over `region`'s strided
    /// planar `f32` slices without copying pixels.
    pub(super) fn region_to_frame_view<'a>(
        region: Region<'a>,
        color: &'a ColorSpace,
    ) -> Result<FrameView<'a>> {
        let w = u32::try_from(region.rect.width()).map_err(|_| {
            Error::InvalidImageDimensions(region.rect.width(), region.rect.height())
        })?;
        let h = u32::try_from(region.rect.height()).map_err(|_| {
            Error::InvalidImageDimensions(region.rect.width(), region.rect.height())
        })?;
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

    /// Convert a window-local `Rect` into a `zenpixels::PixelRect`.
    pub(super) fn rect_to_pixel_rect(rect: Rect) -> Result<PixelRect> {
        let to_u32 = |v: usize| -> Result<u32> {
            u32::try_from(v).map_err(|_| Error::InvalidImageDimensions(rect.width(), rect.height()))
        };
        Ok(PixelRect::new(
            to_u32(rect.x0)?,
            to_u32(rect.y0)?,
            to_u32(rect.width())?,
            to_u32(rect.height())?,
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
            None => eval.primary_score().ok_or_else(|| {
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

    fn current_loss<S: PatchSession>(session: &S, score_key: Option<&str>) -> Result<f64> {
        let mut loss = None;
        session
            .with_current(&mut |eval| {
                loss = Some(extract_loss(eval, score_key)?);
                Ok(())
            })
            .map_err(map_metric_err)?;
        loss.ok_or_else(|| {
            Error::InvalidInput("zenpsy PatchSession::with_current did not invoke consumer".into())
        })
    }

    /// Generic primary ranker backed by any [`zenpsy_api::PatchSession`].
    pub(in crate::vardct::mode2_loop::extraslow_terminal) struct PsyPatchRanker<S> {
        session: S,
        color: ColorSpace,
        score_key: Option<&'static str>,
        lambda_bits: f32,
        base_loss: f64,
    }

    const KNOWN_LINEAR_LOSS_KEYS: &[&str] = &["ssimulacra2.weighted_sum", "cvvdp.distortion"];

    fn detect_linear_loss_key<S: PatchSession>(session: &S) -> Result<Option<&'static str>> {
        let mut found = None;
        session
            .with_current(&mut |eval| {
                for &key in KNOWN_LINEAR_LOSS_KEYS {
                    if eval.score(key).is_some() {
                        found = Some(key);
                        break;
                    }
                }
                Ok(())
            })
            .map_err(map_metric_err)?;
        Ok(found)
    }

    impl<S: PatchSession> PsyPatchRanker<S> {
        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn new(
            session: S,
            lambda_bits: f32,
        ) -> Result<Self> {
            let base_loss = current_loss(&session, None)?;
            Ok(Self {
                session,
                color: ColorSpace::LINEAR_SRGB,
                score_key: None,
                lambda_bits,
                base_loss,
            })
        }

        /// Construct a patch ranker that automatically selects the metric's
        /// pre-compression linear additive distortion key (`"ssimulacra2.weighted_sum"`,
        /// `"cvvdp.distortion"`) when exposed, falling back to the primary score.
        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn new_auto(
            session: S,
            lambda_bits: f32,
        ) -> Result<Self> {
            let linear_key = detect_linear_loss_key(&session)?;
            let ranker = Self::new(session, lambda_bits)?;
            match linear_key {
                Some(key) => ranker.with_score_key(key),
                None => Ok(ranker),
            }
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn score_key(
            &self,
        ) -> Option<&'static str> {
            self.score_key
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn with_color(
            mut self,
            color: ColorSpace,
        ) -> Self {
            self.color = color;
            self
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn with_score_key(
            mut self,
            key: &'static str,
        ) -> Result<Self> {
            self.base_loss = current_loss(&self.session, Some(key))?;
            self.score_key = Some(key);
            Ok(self)
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn base_loss(&self) -> f64 {
            self.base_loss
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn session(&self) -> &S {
            &self.session
        }
    }

    impl<S: PatchSession> LocalRanker for PsyPatchRanker<S> {
        fn delta(
            &mut self,
            patch: Region<'_>,
            bits: f32,
            stop: Option<&dyn enough::Stop>,
        ) -> Result<f32> {
            let view = region_to_frame_view(patch, &self.color)?;
            let roi = rect_to_pixel_rect(patch.rect)?;
            let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
            let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
            let opts = EvalOpts::new().with_pulse(&pulse);
            let score_key = self.score_key;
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

        fn install(&mut self, patch: Region<'_>, stop: Option<&dyn enough::Stop>) -> Result<()> {
            let view = region_to_frame_view(patch, &self.color)?;
            let roi = rect_to_pixel_rect(patch.rect)?;
            let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
            let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
            let opts = EvalOpts::new().with_pulse(&pulse);
            let score_key = self.score_key;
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

    /// Generic transactional veto backed by any [`zenpsy_api::PatchSession`].
    pub(in crate::vardct::mode2_loop::extraslow_terminal) struct PsyPatchVeto<S> {
        session: S,
        color: ColorSpace,
        score_key: Option<&'static str>,
        rate_weight: Option<f32>,
        shortlist: usize,
        base_loss: f64,
        examined: usize,
        rejected: usize,
    }

    impl<S: PatchSession> PsyPatchVeto<S> {
        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn new(
            session: S,
            rate_weight: Option<f32>,
        ) -> Result<Self> {
            let base_loss = current_loss(&session, None)?;
            Ok(Self {
                session,
                color: ColorSpace::LINEAR_SRGB,
                score_key: None,
                rate_weight,
                shortlist: 2,
                base_loss,
                examined: 0,
                rejected: 0,
            })
        }

        /// Construct a transactional patch veto that automatically selects the metric's
        /// pre-compression linear distortion key when exposed, falling back to primary score.
        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn new_auto(
            session: S,
            rate_weight: Option<f32>,
        ) -> Result<Self> {
            let linear_key = detect_linear_loss_key(&session)?;
            let veto = Self::new(session, rate_weight)?;
            match linear_key {
                Some(key) => veto.with_score_key(key),
                None => Ok(veto),
            }
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn score_key(
            &self,
        ) -> Option<&'static str> {
            self.score_key
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn with_color(
            mut self,
            color: ColorSpace,
        ) -> Self {
            self.color = color;
            self
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn with_shortlist(
            mut self,
            shortlist: usize,
        ) -> Self {
            self.shortlist = shortlist.max(1);
            self
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn with_score_key(
            mut self,
            key: &'static str,
        ) -> Result<Self> {
            self.base_loss = current_loss(&self.session, Some(key))?;
            self.score_key = Some(key);
            Ok(self)
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn base_loss(&self) -> f64 {
            self.base_loss
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn session(&self) -> &S {
            &self.session
        }
    }

    impl<S: PatchSession> LocalVeto for PsyPatchVeto<S> {
        fn shortlist(&self) -> usize {
            self.shortlist
        }

        fn accept(&mut self, patch: Region<'_>, bits: f32) -> Result<bool> {
            self.examined += 1;
            let view = region_to_frame_view(patch, &self.color)?;
            let roi = rect_to_pixel_rect(patch.rect)?;
            let pulse =
                psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, &enough::Unstoppable);
            let opts = EvalOpts::new().with_pulse(&pulse);
            let before = self.base_loss;
            let rate_weight = self.rate_weight;
            let score_key = self.score_key;
            let mut committed_loss = None;
            let decision = self
                .session
                .try_patch(roi, &view, opts, &mut |eval| {
                    let after = extract_loss(eval, score_key)?;
                    let keep = match rate_weight {
                        Some(weight) => {
                            (after - before) + f64::from(weight) * f64::from(bits) < 0.0
                        }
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

        fn install(&mut self, patch: Region<'_>) -> Result<()> {
            let view = region_to_frame_view(patch, &self.color)?;
            let roi = rect_to_pixel_rect(patch.rect)?;
            let pulse =
                psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, &enough::Unstoppable);
            let opts = EvalOpts::new().with_pulse(&pulse);
            let score_key = self.score_key;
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

    /// Generic region-scoped ranker backed by a [`zenpsy_api::PrepareRegion`] slice
    /// (`PreparedReference<P::Region<'_>>` or any [`WarmReference`]).
    ///
    /// Maintains a fallibly allocated planar candidate buffer for the local window and
    /// restores overwritten patch pixels unconditionally after every speculative `delta`
    /// probe or failed/cancelled `install`.
    pub(in crate::vardct::mode2_loop::extraslow_terminal) struct PsyRegionRanker<R> {
        region_ref: R,
        color: ColorSpace,
        score_key: Option<&'static str>,
        width: usize,
        height: usize,
        planes: [Vec<f32>; 3],
        backup: [Vec<f32>; 3],
        lambda_bits: f32,
        base_loss: f64,
    }

    impl<R: WarmReference> PsyRegionRanker<R> {
        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn new(
            mut region_ref: R,
            baseline: Region<'_>,
            lambda_bits: f32,
            stop: Option<&dyn enough::Stop>,
        ) -> Result<Self> {
            let width = baseline.rect.width();
            let height = baseline.rect.height();
            let n = width
                .checked_mul(height)
                .ok_or(Error::InvalidImageDimensions(width, height))?;
            let mut planes = [
                vec_with_capacity_fallible(true, n)?,
                vec_with_capacity_fallible(true, n)?,
                vec_with_capacity_fallible(true, n)?,
            ];
            for (dst, src) in planes.iter_mut().zip(baseline.pixels) {
                for y in 0..height {
                    let row = &src[y * baseline.stride..y * baseline.stride + width];
                    dst.extend_from_slice(row);
                }
            }
            let color = ColorSpace::LINEAR_SRGB;
            let base_loss =
                eval_buffer(&mut region_ref, &planes, width, height, &color, None, stop)?;
            Ok(Self {
                region_ref,
                color,
                score_key: None,
                width,
                height,
                planes,
                backup: [Vec::new(), Vec::new(), Vec::new()],
                lambda_bits,
                base_loss,
            })
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn with_color(
            mut self,
            color: ColorSpace,
        ) -> Self {
            self.color = color;
            self
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn with_score_key(
            mut self,
            key: &'static str,
            stop: Option<&dyn enough::Stop>,
        ) -> Result<Self> {
            self.base_loss = eval_buffer(
                &mut self.region_ref,
                &self.planes,
                self.width,
                self.height,
                &self.color,
                Some(key),
                stop,
            )?;
            self.score_key = Some(key);
            Ok(self)
        }

        pub(in crate::vardct::mode2_loop::extraslow_terminal) fn base_loss(&self) -> f64 {
            self.base_loss
        }

        fn stage_patch(&mut self, patch: Region<'_>) -> Result<()> {
            let r = patch.rect;
            if r.x1 > self.width || r.y1 > self.height || r.x0 > r.x1 || r.y0 > r.y1 {
                return Err(Error::InvalidInput(format!(
                    "patch rect {:?} outside region {}x{}",
                    r, self.width, self.height
                )));
            }
            let pw = r.width();
            let ph = r.height();
            let pn = pw
                .checked_mul(ph)
                .ok_or(Error::InvalidImageDimensions(pw, ph))?;
            for c in 0..3 {
                self.backup[c].clear();
                self.backup[c].reserve(pn);
                let dst = &mut self.planes[c];
                let src = patch.pixels[c];
                for py in 0..ph {
                    let dst_off = (r.y0 + py) * self.width + r.x0;
                    let src_off = py * patch.stride;
                    self.backup[c].extend_from_slice(&dst[dst_off..dst_off + pw]);
                    dst[dst_off..dst_off + pw].copy_from_slice(&src[src_off..src_off + pw]);
                }
            }
            Ok(())
        }

        fn restore_patch(&mut self, rect: Rect) {
            let pw = rect.width();
            let ph = rect.height();
            for c in 0..3 {
                let dst = &mut self.planes[c];
                let saved = &self.backup[c];
                for py in 0..ph {
                    let dst_off = (rect.y0 + py) * self.width + rect.x0;
                    let saved_off = py * pw;
                    dst[dst_off..dst_off + pw].copy_from_slice(&saved[saved_off..saved_off + pw]);
                }
            }
        }
    }

    /// Construct a [`PsyRegionRanker`] directly from a parent [`PreparedReference`]
    /// implementing [`zenpsy_api::PrepareRegion`].
    pub(in crate::vardct::mode2_loop::extraslow_terminal) fn prepare_region_ranker<
        'a,
        P: PrepareRegion,
    >(
        reference: &'a PreparedReference<P>,
        window: Rect,
        baseline: Region<'_>,
        lambda_bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<PsyRegionRanker<PreparedReference<P::Region<'a>>>> {
        let roi = rect_to_pixel_rect(window)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let region_ref = reference
            .prepare_region(roi, opts)
            .map_err(map_metric_err)?;
        PsyRegionRanker::new(region_ref, baseline, lambda_bits, stop)
    }

    fn eval_buffer<R: WarmReference>(
        region_ref: &mut R,
        planes: &[Vec<f32>; 3],
        width: usize,
        height: usize,
        color: &ColorSpace,
        score_key: Option<&str>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f64> {
        let full = Region {
            pixels: planes.each_ref().map(Vec::as_slice),
            stride: width,
            rect: Rect::full(width, height),
        };
        let view = region_to_frame_view(full, color)?;
        let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
        let pulse = psy::how_far::WithStop::borrowed(&psy::how_far::NoPulse, stop_ref);
        let opts = EvalOpts::new().with_pulse(&pulse);
        let mut out = None;
        region_ref
            .with_evaluation(&view, opts, &mut |eval| {
                out = Some(extract_loss(eval, score_key)?);
                Ok(())
            })
            .map_err(map_metric_err)?;
        out.ok_or_else(|| {
            Error::InvalidInput(
                "zenpsy WarmReference::with_evaluation did not invoke consumer".into(),
            )
        })
    }

    impl<R: WarmReference> LocalRanker for PsyRegionRanker<R> {
        fn delta(
            &mut self,
            patch: Region<'_>,
            bits: f32,
            stop: Option<&dyn enough::Stop>,
        ) -> Result<f32> {
            self.stage_patch(patch)?;
            let eval_res = eval_buffer(
                &mut self.region_ref,
                &self.planes,
                self.width,
                self.height,
                &self.color,
                self.score_key,
                stop,
            );
            self.restore_patch(patch.rect);
            let probed = eval_res?;
            Ok((probed - self.base_loss) as f32 + self.lambda_bits * bits)
        }

        fn install(&mut self, patch: Region<'_>, stop: Option<&dyn enough::Stop>) -> Result<()> {
            self.stage_patch(patch)?;
            match eval_buffer(
                &mut self.region_ref,
                &self.planes,
                self.width,
                self.height,
                &self.color,
                self.score_key,
                stop,
            ) {
                Ok(updated) => {
                    self.base_loss = updated;
                    Ok(())
                }
                Err(err) => {
                    self.restore_patch(patch.rect);
                    Err(err)
                }
            }
        }
    }
}

#[cfg(feature = "psy-loop")]
#[allow(unused_imports)]
pub(super) use psy_adapters::{
    PsyPatchRanker, PsyPatchVeto, PsyRegionRanker, prepare_region_ranker,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vetoed_patch_does_not_advance_the_group_ranker() {
        struct Ranker(usize);
        impl LocalRanker for Ranker {
            fn delta(
                &mut self,
                patch: Region<'_>,
                _: f32,
                _: Option<&dyn enough::Stop>,
            ) -> Result<f32> {
                assert_eq!(
                    patch.rect,
                    Rect {
                        x0: 2,
                        y0: 1,
                        x1: 4,
                        y1: 2
                    }
                );
                Ok(self.0 as f32)
            }
            fn install(&mut self, patch: Region<'_>, _: Option<&dyn enough::Stop>) -> Result<()> {
                assert_eq!(patch.pixels[0][..2], [0.125, 0.25]);
                self.0 += 1;
                Ok(())
            }
        }
        struct Veto;
        impl LocalVeto for Veto {
            fn shortlist(&self) -> usize {
                2
            }
            fn accept(&mut self, patch: Region<'_>, bits: f32) -> Result<bool> {
                assert_eq!((patch.rect.x0, patch.rect.y0), (2, 1));
                Ok(bits <= 0.0)
            }
            fn install(&mut self, _: Region<'_>) -> Result<()> {
                Ok(())
            }
        }
        let mut judge = GroupJudge::new(
            Rect {
                x0: 64,
                y0: 128,
                x1: 80,
                y1: 144,
            },
            Ranker(0),
            Veto,
        );
        let patch = Region {
            pixels: [&[0.125, 0.25]; 3],
            stride: 2,
            rect: Rect {
                x0: 66,
                y0: 129,
                x1: 68,
                y1: 130,
            },
        };
        assert_eq!(judge.delta(patch, 0.0, None).unwrap(), 0.0);
        assert!(!judge.accept(patch, 1.0, None).unwrap());
        assert_eq!(judge.delta(patch, 0.0, None).unwrap(), 0.0);
        assert!(judge.accept(patch, -1.0, None).unwrap());
        assert_eq!(judge.delta(patch, 0.0, None).unwrap(), 1.0);
        judge.install(patch, None).unwrap();
        assert_eq!(judge.delta(patch, 0.0, None).unwrap(), 2.0);
    }

    #[cfg(feature = "psy-loop")]
    #[test]
    fn psy_patch_session_group_judge_end_to_end_fast_ssim2_and_cvvdp() {
        use ::cvvdp::display::DisplayPreset;
        use zenpsy_api::{EvalOpts, prepare_reference, zenpixels::ColorSpace};

        let (width, height) = (48usize, 40usize);
        let stride = width + 4; // non-trivial row stride to exercise zero-copy striding
        let mut planes = core::array::from_fn(|c| {
            let mut buf = alloc::vec![0.0f32; stride * height];
            for y in 0..height {
                for x in 0..width {
                    let i = y * width + x;
                    buf[y * stride + x] = 0.22 + ((73 * i + 31 * c) % 337) as f32 / 650.0;
                }
            }
            buf
        });
        let full_region = Region {
            pixels: planes.each_ref().map(Vec::as_slice),
            stride,
            rect: Rect::full(width, height),
        };
        let color = ColorSpace::LINEAR_SRGB;
        let ref_view = psy_adapters::region_to_frame_view(full_region, &color).unwrap();

        // Primary ranker: published fast-ssim2 0.10.0 PatchSession
        let ssim_ref =
            prepare_reference(&fast_ssim2::zenpsy::Ssimulacra2, &ref_view, EvalOpts::new())
                .unwrap();
        let ssim_session = ssim_ref
            .prepare_patch_session(&ref_view, EvalOpts::new())
            .unwrap();
        let ranker = PsyPatchRanker::new(ssim_session, 0.0)
            .unwrap()
            .with_score_key(fast_ssim2::zenpsy::WEIGHTED_SUM_KEY)
            .unwrap();

        // Secondary veto: published cvvdp 0.1.0 PatchSession
        let cvvdp_ref = prepare_reference(
            &::cvvdp::zenpsy::Cvvdp::new(DisplayPreset::Standard4k),
            &ref_view,
            EvalOpts::new(),
        )
        .unwrap();
        let cvvdp_session = cvvdp_ref
            .prepare_patch_session(&ref_view, EvalOpts::new())
            .unwrap();
        let veto = PsyPatchVeto::new(cvvdp_session, None)
            .unwrap()
            .with_score_key(::cvvdp::zenpsy::DISTORTION_KEY)
            .unwrap();

        let init_ranker_loss = ranker.base_loss();
        let init_veto_loss = veto.base_loss();
        assert!(init_ranker_loss.abs() < 1e-9);
        assert!(init_veto_loss.abs() < 1e-9);

        // Place the group window at a non-zero frame origin so local coordinate translation runs.
        let origin = (128usize, 64usize);
        let window = Rect {
            x0: origin.0,
            y0: origin.1,
            x1: origin.0 + width,
            y1: origin.1 + height,
        };
        let mut judge = GroupJudge::new(window, ranker, veto);
        assert_eq!(judge.shortlist(), 2);

        let local_rect = Rect {
            x0: 16,
            y0: 12,
            x1: 32,
            y1: 28,
        };
        let frame_rect = Rect {
            x0: origin.0 + local_rect.x0,
            y0: origin.1 + local_rect.y0,
            x1: origin.0 + local_rect.x1,
            y1: origin.1 + local_rect.y1,
        };
        let pw = local_rect.width();
        let ph = local_rect.height();
        let bad = alloc::vec![0.95f32; pw * ph];
        let bad_patch = Region {
            pixels: [&bad; 3],
            stride: pw,
            rect: frame_rect,
        };

        // Speculative delta on a bad patch is strictly positive and leaves state unchanged.
        let d_bad = judge.delta(bad_patch, 0.0, None).unwrap();
        assert!(d_bad > 0.0, "expected positive SSIM2 delta, got {d_bad}");
        assert_eq!(
            judge.primary.base_loss().to_bits(),
            init_ranker_loss.to_bits()
        );

        // Veto rejects the degrading patch twice and rolls back bit-identically on both sides.
        for _ in 0..2 {
            assert!(!judge.accept(bad_patch, 0.0, None).unwrap());
            assert_eq!(
                judge.primary.base_loss().to_bits(),
                init_ranker_loss.to_bits()
            );
            assert_eq!(judge.veto.base_loss().to_bits(), init_veto_loss.to_bits());
        }
        assert_eq!(judge.veto_trials(), (2, 2));

        // Explicit install advances both primary ranker and veto sessions to degraded state.
        judge.install(bad_patch, None).unwrap();
        let degraded_ranker = judge.primary.base_loss();
        let degraded_veto = judge.veto.base_loss();
        assert!(degraded_ranker > init_ranker_loss);
        assert!(degraded_veto > init_veto_loss);

        // Restoring the clean pixels improves both metrics -> veto accepts and commits!
        let start = local_rect.y0 * stride + local_rect.x0;
        let restore_patch = Region {
            pixels: planes.each_ref().map(|p| &p[start..]),
            stride,
            rect: frame_rect,
        };
        let d_restore = judge.delta(restore_patch, 0.0, None).unwrap();
        assert!(
            d_restore < 0.0,
            "expected negative restore delta, got {d_restore}"
        );
        assert!(judge.accept(restore_patch, 0.0, None).unwrap());
        // fast-ssim2 maintains incremental L4 sums (`(sum e^4)^(1/4)`), so adding then
        // subtracting a large patch from an exact-0 baseline leaves 1-ULP f64 residual
        // (~1e-14)^(1/4) ~= 3e-4, >1000x below `degraded_ranker`.
        assert!(
            (judge.primary.base_loss() - init_ranker_loss).abs() < 1e-3
                && judge.primary.base_loss() < degraded_ranker * 1e-3,
            "primary loss did not return near init: got {} vs init {} (degraded {})",
            judge.primary.base_loss(),
            init_ranker_loss,
            degraded_ranker
        );
        assert!(
            (judge.veto.base_loss() - init_veto_loss).abs() < 1e-6,
            "veto loss did not return to init: got {} vs init {}",
            judge.veto.base_loss(),
            init_veto_loss
        );
        assert_eq!(judge.veto_trials(), (3, 2));

        // Ensure `planes` isn't mutated and verify cancellation propagation through WithStop.
        planes[0][0] += 0.0;
        struct AlwaysStopped;
        impl enough::Stop for AlwaysStopped {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                Err(enough::StopReason::Cancelled)
            }
        }
        let cancel_err = judge
            .delta(bad_patch, 0.0, Some(&AlwaysStopped))
            .unwrap_err();
        assert!(matches!(cancel_err, crate::error::Error::Cancelled));
    }

    #[cfg(feature = "psy-loop")]
    #[test]
    fn psy_prepare_region_ranker_probes_and_commits_cleanly() {
        use zenpsy_api::{EvalOpts, prepare_reference, zenpixels::ColorSpace};

        let (full_w, full_h) = (64usize, 64usize);
        let full_planes = core::array::from_fn(|c| {
            (0..full_w * full_h)
                .map(|i| 0.20 + ((59 * i + 17 * c) % 251) as f32 / 500.0)
                .collect::<Vec<_>>()
        });
        let color = ColorSpace::LINEAR_SRGB;
        let full_view = psy_adapters::region_to_frame_view(
            Region {
                pixels: full_planes.each_ref().map(Vec::as_slice),
                stride: full_w,
                rect: Rect::full(full_w, full_h),
            },
            &color,
        )
        .unwrap();
        let ssim_ref = prepare_reference(
            &fast_ssim2::zenpsy::Ssimulacra2,
            &full_view,
            EvalOpts::new(),
        )
        .unwrap();

        let window = Rect {
            x0: 16,
            y0: 16,
            x1: 56,
            y1: 56,
        };
        let win_start = window.y0 * full_w + window.x0;
        let baseline = Region {
            pixels: full_planes.each_ref().map(|p| &p[win_start..]),
            stride: full_w,
            rect: Rect::full(window.width(), window.height()),
        };

        let ranker: PsyRegionRanker<_> =
            prepare_region_ranker(&ssim_ref, window, baseline, 0.0, None)
                .unwrap()
                .with_score_key(fast_ssim2::zenpsy::WEIGHTED_SUM_KEY, None)
                .unwrap();
        let init_loss = ranker.base_loss();
        assert!(
            init_loss.is_finite() && init_loss >= 0.0,
            "unexpected initial region loss: {init_loss}"
        );

        struct AcceptAllVeto;
        impl LocalVeto for AcceptAllVeto {
            fn shortlist(&self) -> usize {
                1
            }
            fn accept(&mut self, _: Region<'_>, _: f32) -> Result<bool> {
                Ok(true)
            }
            fn install(&mut self, _: Region<'_>) -> Result<()> {
                Ok(())
            }
        }
        let mut judge = GroupJudge::new(window, ranker, AcceptAllVeto);
        let patch_rect = Rect {
            x0: 24,
            y0: 24,
            x1: 40,
            y1: 40,
        };
        let bad = alloc::vec![0.92f32; patch_rect.width() * patch_rect.height()];
        let bad_patch = Region {
            pixels: [&bad; 3],
            stride: patch_rect.width(),
            rect: patch_rect,
        };

        // Two consecutive speculative probes must produce identical positive deltas (backup restored!).
        let d1 = judge.delta(bad_patch, 0.0, None).unwrap();
        let d2 = judge.delta(bad_patch, 0.0, None).unwrap();
        assert!(d1 > 0.0, "expected positive region delta, got {d1}");
        assert_eq!(d1.to_bits(), d2.to_bits());
        assert_eq!(judge.primary.base_loss().to_bits(), init_loss.to_bits());

        // Committing the patch advances base_loss, and restoring brings it back to init_loss.
        assert!(judge.accept(bad_patch, 0.0, None).unwrap());
        assert!(judge.primary.base_loss() > init_loss);

        let restore_start = patch_rect.y0 * full_w + patch_rect.x0;
        let restore_patch = Region {
            pixels: full_planes.each_ref().map(|p| &p[restore_start..]),
            stride: full_w,
            rect: patch_rect,
        };
        assert!(judge.delta(restore_patch, 0.0, None).unwrap() < 0.0);
        judge.install(restore_patch, None).unwrap();
        assert!(
            (judge.primary.base_loss() - init_loss).abs() < 1e-9,
            "restored region loss {} != init {}",
            judge.primary.base_loss(),
            init_loss
        );
    }

    #[cfg(feature = "psy-loop")]
    #[test]
    fn psy_group_judge_auto_pairs_heterogeneous_iqa_rankers_and_vetoes() {
        use ::cvvdp::display::DisplayPreset;
        use zenpsy_api::{EvalOpts, prepare_reference, zenpixels::ColorSpace};

        let (full_w, full_h) = (64usize, 64usize);
        let ref_planes = core::array::from_fn(|c| {
            (0..full_w * full_h)
                .map(|i| {
                    let (x, y) = (i % full_w, i / full_w);
                    0.18 + ((37 * x + 53 * y + 29 * c) % 211) as f32 / 360.0
                })
                .collect::<Vec<_>>()
        });
        // Start from a moderately degraded reconstruction so restoring a patch improves both metrics.
        let mut init_planes = ref_planes.clone();
        for c in 0..3 {
            for y in 24..40 {
                for x in 24..40 {
                    init_planes[c][y * full_w + x] =
                        (init_planes[c][y * full_w + x] + 0.14).min(0.98);
                }
            }
        }
        let full = Rect::full(full_w, full_h);
        let color = ColorSpace::LINEAR_SRGB;
        let ref_view = psy_adapters::region_to_frame_view(
            Region {
                pixels: ref_planes.each_ref().map(Vec::as_slice),
                stride: full_w,
                rect: full,
            },
            &color,
        )
        .unwrap();
        let init_view = psy_adapters::region_to_frame_view(
            Region {
                pixels: init_planes.each_ref().map(Vec::as_slice),
                stride: full_w,
                rect: full,
            },
            &color,
        )
        .unwrap();

        let patch_rect = Rect {
            x0: 24,
            y0: 24,
            x1: 40,
            y1: 40,
        };
        let pw = patch_rect.width();
        let ph = patch_rect.height();
        let start = patch_rect.y0 * full_w + patch_rect.x0;
        let restore_patch = Region {
            pixels: ref_planes.each_ref().map(|p| &p[start..]),
            stride: full_w,
            rect: patch_rect,
        };
        let severe_buf = alloc::vec![0.02f32; pw * ph];
        let severe_patch = Region {
            pixels: [&severe_buf; 3],
            stride: pw,
            rect: patch_rect,
        };

        let ssim_ref =
            prepare_reference(&fast_ssim2::zenpsy::Ssimulacra2, &ref_view, EvalOpts::new())
                .unwrap();
        let cv_ref = prepare_reference(
            &::cvvdp::zenpsy::Cvvdp::new(DisplayPreset::Standard4k),
            &ref_view,
            EvalOpts::new(),
        )
        .unwrap();
        let marg_ref = prepare_reference(
            &margarine::zenpsy::MargarineMetric::default(),
            &ref_view,
            EvalOpts::new(),
        )
        .unwrap();

        // Pair 1: Ssimulacra2 (new_auto -> weighted_sum) ranker + Cvvdp (new_auto -> distortion) veto.
        {
            let ranker = PsyPatchRanker::new_auto(
                ssim_ref
                    .prepare_patch_session(&init_view, EvalOpts::new())
                    .unwrap(),
                0.0,
            )
            .unwrap();
            let veto = PsyPatchVeto::new_auto(
                cv_ref
                    .prepare_patch_session(&init_view, EvalOpts::new())
                    .unwrap(),
                None,
            )
            .unwrap();
            assert_eq!(
                ranker.score_key(),
                Some(fast_ssim2::zenpsy::WEIGHTED_SUM_KEY)
            );
            assert_eq!(veto.score_key(), Some(::cvvdp::zenpsy::DISTORTION_KEY));
            let mut judge = GroupJudge::new(full, ranker, veto);
            let before_r = judge.primary.base_loss();
            let before_v = judge.veto.base_loss();
            assert!(judge.delta(restore_patch, 0.0, None).unwrap() < 0.0);
            // Adversarial veto rejection rolls back cleanly without advancing ranker.
            assert!(
                !judge
                    .accept_distinct(restore_patch, severe_patch, 0.0, None)
                    .unwrap()
            );
            assert_eq!(judge.primary.base_loss().to_bits(), before_r.to_bits());
            assert!((judge.veto.base_loss() - before_v).abs() < 1e-12);
            // Valid restore passes both ranker and veto.
            assert!(
                judge
                    .accept_distinct(restore_patch, restore_patch, 0.0, None)
                    .unwrap()
            );
            assert!(judge.primary.base_loss() < before_r);
            assert!(judge.veto.base_loss() < before_v);
        }

        // Pair 2: Cvvdp (new_auto -> distortion) ranker + Ssimulacra2 (new_auto -> weighted_sum) veto.
        {
            let ranker = PsyPatchRanker::new_auto(
                cv_ref
                    .prepare_patch_session(&init_view, EvalOpts::new())
                    .unwrap(),
                0.0,
            )
            .unwrap();
            let veto = PsyPatchVeto::new_auto(
                ssim_ref
                    .prepare_patch_session(&init_view, EvalOpts::new())
                    .unwrap(),
                None,
            )
            .unwrap();
            assert_eq!(ranker.score_key(), Some(::cvvdp::zenpsy::DISTORTION_KEY));
            assert_eq!(veto.score_key(), Some(fast_ssim2::zenpsy::WEIGHTED_SUM_KEY));
            let mut judge = GroupJudge::new(full, ranker, veto);
            let before_r = judge.primary.base_loss();
            let before_v = judge.veto.base_loss();
            assert!(judge.delta(restore_patch, 0.0, None).unwrap() < 0.0);
            assert!(
                !judge
                    .accept_distinct(restore_patch, severe_patch, 0.0, None)
                    .unwrap()
            );
            assert_eq!(judge.primary.base_loss().to_bits(), before_r.to_bits());
            assert!((judge.veto.base_loss() - before_v).abs() < 1e-12);
            assert!(
                judge
                    .accept_distinct(restore_patch, restore_patch, 0.0, None)
                    .unwrap()
            );
            assert!(judge.primary.base_loss() < before_r);
            assert!(judge.veto.base_loss() < before_v);
        }

        // Pair 3: Margarine (zero-copy PrepareRegion over 40x40 window) ranker + Cvvdp PatchSession veto.
        {
            let window = Rect {
                x0: 12,
                y0: 12,
                x1: 52,
                y1: 52,
            };
            let win_start = window.y0 * full_w + window.x0;
            let win_baseline = Region {
                pixels: init_planes.each_ref().map(|p| &p[win_start..]),
                stride: full_w,
                rect: Rect::full(window.width(), window.height()),
            };
            let ranker = prepare_region_ranker(&marg_ref, window, win_baseline, 0.0, None).unwrap();
            let win_ref_view = psy_adapters::region_to_frame_view(
                Region {
                    pixels: ref_planes.each_ref().map(|p| &p[win_start..]),
                    stride: full_w,
                    rect: Rect::full(window.width(), window.height()),
                },
                &color,
            )
            .unwrap();
            let win_init_view = psy_adapters::region_to_frame_view(win_baseline, &color).unwrap();
            let win_cv_ref = prepare_reference(
                &::cvvdp::zenpsy::Cvvdp::new(DisplayPreset::Standard4k),
                &win_ref_view,
                EvalOpts::new(),
            )
            .unwrap();
            let veto = PsyPatchVeto::new_auto(
                win_cv_ref
                    .prepare_patch_session(&win_init_view, EvalOpts::new())
                    .unwrap(),
                None,
            )
            .unwrap();
            let mut judge = GroupJudge::new(window, ranker, veto);
            let before_r = judge.primary.base_loss();
            let before_v = judge.veto.base_loss();
            assert!(judge.delta(restore_patch, 0.0, None).unwrap() < 0.0);
            assert!(
                !judge
                    .accept_distinct(restore_patch, severe_patch, 0.0, None)
                    .unwrap()
            );
            assert_eq!(judge.primary.base_loss().to_bits(), before_r.to_bits());
            assert!((judge.veto.base_loss() - before_v).abs() < 1e-12);
            assert!(
                judge
                    .accept_distinct(restore_patch, restore_patch, 0.0, None)
                    .unwrap()
            );
            assert!(judge.primary.base_loss() < before_r);
            assert!(judge.veto.base_loss() < before_v);
        }
    }
}
