// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::vec::Vec;

use zencodec::ImageFormat;
use zencodec::encode::{
    ConflictPolicy, ConflictResolution, CustomCodecParams, CustomParamsError, DecodeComplexity,
    DecodeComplexityError, Effort, EffortError, EncodeParams, EncodeParamsError, EncoderConfig,
    Fidelity, FidelityTargetError, LossyTarget, ResolutionAdjustment, ResolutionAxis,
    custom_params_eq,
};

use super::job::{JxlEncoderConfig, Mode};
use super::{max_effort, resolve_effort};
use crate::{ProgressiveMode, calibrated_jxl_quality, quality_to_distance};

/// Native JPEG XL overrides for [`EncodeParams`].
///
/// Each field is optional. An omitted field inherits the encoder template or
/// the corresponding standard request. Modular mode is lossless. VarDCT-only
/// controls include distance, noise, progressive passes, EPF and gaborish.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct JxlCustomParams {
    lossless: Option<bool>,
    distance_bits: Option<u32>,
    effort: Option<i32>,
    faster_decoding: Option<u8>,
    noise: Option<bool>,
    progressive: Option<ProgressiveMode>,
    epf_level: Option<i8>,
    gaborish: Option<bool>,
}

impl JxlCustomParams {
    /// Create an empty patch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pin the coding mode. `true` selects lossless Modular.
    #[must_use]
    pub fn with_lossless(mut self, lossless: bool) -> Self {
        self.lossless = Some(lossless);
        self
    }

    /// Pin the VarDCT Butteraugli distance, bypassing quality calibration.
    #[must_use]
    pub fn with_distance(mut self, distance: f32) -> Self {
        self.distance_bits = Some(float_bits(distance));
        self
    }

    /// Pin the native encoder effort.
    #[must_use]
    pub fn with_effort(mut self, effort: i32) -> Self {
        self.effort = Some(effort);
        self
    }

    /// Pin a native faster-decoding tier in `0..=4`.
    #[must_use]
    pub fn with_faster_decoding(mut self, tier: u8) -> Self {
        self.faster_decoding = Some(tier);
        self
    }

    /// Set content-estimated noise synthesis for VarDCT.
    #[must_use]
    pub fn with_noise(mut self, enabled: bool) -> Self {
        self.noise = Some(enabled);
        self
    }

    /// Set the VarDCT progressive pass schedule.
    #[must_use]
    pub fn with_progressive(mut self, mode: ProgressiveMode) -> Self {
        self.progressive = Some(mode);
        self
    }

    /// Set VarDCT edge-preserving filter iterations. `-1` selects automatic EPF.
    #[must_use]
    pub fn with_epf_level(mut self, iterations: i8) -> Self {
        self.epf_level = Some(iterations);
        self
    }

    /// Override the VarDCT gaborish prefilter.
    #[must_use]
    pub fn with_gaborish(mut self, enabled: bool) -> Self {
        self.gaborish = Some(enabled);
        self
    }

    /// Requested coding mode, when pinned.
    pub const fn lossless(&self) -> Option<bool> {
        self.lossless
    }

    /// Requested native Butteraugli distance.
    pub fn distance(&self) -> Option<f32> {
        self.distance_bits.map(f32::from_bits)
    }

    /// Requested native effort.
    pub const fn effort(&self) -> Option<i32> {
        self.effort
    }

    /// Requested native faster-decoding tier.
    pub const fn faster_decoding(&self) -> Option<u8> {
        self.faster_decoding
    }

    /// Requested noise-synthesis override.
    pub const fn noise(&self) -> Option<bool> {
        self.noise
    }

    /// Requested progressive pass schedule.
    pub const fn progressive(&self) -> Option<ProgressiveMode> {
        self.progressive
    }

    /// Requested edge-preserving filter iterations.
    pub const fn epf_level(&self) -> Option<i8> {
        self.epf_level
    }

    /// Requested gaborish override.
    pub const fn gaborish(&self) -> Option<bool> {
        self.gaborish
    }

    fn lossy_field(&self) -> Option<&'static str> {
        [
            (self.distance_bits.is_some(), "distance"),
            (self.noise == Some(true), "noise"),
            (
                self.progressive
                    .is_some_and(|p| p != ProgressiveMode::Single),
                "progressive",
            ),
            (self.epf_level.is_some_and(|n| n >= 0), "epf_level"),
            (self.gaborish == Some(true), "gaborish"),
        ]
        .into_iter()
        .find_map(|(active, field)| active.then_some(field))
    }
}

impl CustomCodecParams for JxlCustomParams {
    fn format(&self) -> ImageFormat {
        ImageFormat::Jxl
    }

    fn dyn_eq(&self, other: &dyn CustomCodecParams) -> bool {
        custom_params_eq(self, other)
    }
}

pub(super) fn native_decode_level(tier: DecodeComplexity) -> Result<u8, DecodeComplexityError> {
    match tier {
        DecodeComplexity::Unconstrained => Ok(0),
        DecodeComplexity::Normal => Ok(1),
        DecodeComplexity::Fast => Ok(2),
        DecodeComplexity::Fastest => Ok(4),
        _ => Err(DecodeComplexityError::Unsupported),
    }
}

pub(super) fn decode_tier(native: u8) -> DecodeComplexity {
    match native {
        4 => DecodeComplexity::Fastest,
        2 | 3 => DecodeComplexity::Fast,
        1 => DecodeComplexity::Normal,
        _ => DecodeComplexity::Unconstrained,
    }
}

pub(super) fn describe(mode: &Mode, effort: u8) -> JxlCustomParams {
    let base = JxlCustomParams::new()
        .with_effort(i32::from(effort))
        .with_faster_decoding(mode.faster_decoding());
    match mode {
        Mode::Lossless(_) => base.with_lossless(true),
        Mode::Lossy(config) => {
            let params = base
                .with_lossless(false)
                .with_distance(config.distance())
                .with_noise(config.noise())
                .with_progressive(config.progressive())
                .with_epf_level(config.epf_level());
            if config.effective_distance() > 0.5 && config.faster_decoding() < 4 {
                params.with_gaborish(config.gaborish())
            } else {
                params
            }
        }
    }
}

impl JxlEncoderConfig {
    pub(super) fn apply_params(
        mut self,
        params: &EncodeParams,
        adjustments: &mut Vec<ResolutionAdjustment>,
    ) -> Result<Self, EncodeParamsError> {
        use ResolutionAxis::{
            AlphaQuality, Custom, DecodeComplexity as Decode, Effort as Work, Fidelity as Quality,
        };
        let policy = params.conflict_policy();
        let (custom, foreign) = policy.extract_custom::<JxlCustomParams>(params)?;
        adjustments.extend(foreign);
        let mut custom = custom.cloned().unwrap_or_default();
        let mut fidelity = params.fidelity();
        let mut effort = params.effort();
        let mut decode = params.decode_complexity();
        let mut alpha = params.alpha_quality();

        if let Some(value) = custom.distance()
            && (!value.is_finite() || !(0.0..=25.0).contains(&value))
        {
            return Err(invalid(Custom, "JXL distance must be finite and in 0..=25"));
        }
        if let Some(level) = custom.faster_decoding
            && level > 4
        {
            return Err(invalid(Custom, "JXL faster_decoding must be in 0..=4"));
        }
        if let Some(level) = custom.epf_level
            && !(-1..=3).contains(&level)
        {
            return Err(invalid(Custom, "JXL EPF level must be in -1..=3"));
        }
        if let Some(q) = alpha
            && (!q.is_finite() || !(0.0..=100.0).contains(&q))
        {
            return Err(invalid(
                AlphaQuality,
                "alpha_quality must be finite and in 0..=100",
            ));
        }

        if let Some(Fidelity::Lossy(LossyTarget::CodecSpecificQuality(quality))) = fidelity
            && quality.is_finite()
            && !(0.0..=100.0).contains(&quality)
        {
            if policy != ConflictPolicy::SnapToSupported {
                return Err(invalid(Quality, "JXL quality must be in 0..=100"));
            }
            fidelity = Some(Fidelity::codec_quality(quality.clamp(0.0, 100.0)));
            adjustments.push(ResolutionAdjustment::Clamped {
                axis: Quality,
                detail: "JXL quality clamped to 0..=100",
            });
        }
        if let Some(request) = fidelity {
            // Validate the standard request even when it conflicts with a native pin.
            match self.check_fidelity_target(request) {
                Ok(()) => {}
                Err(FidelityTargetError::Substituted { resolved })
                    if policy == ConflictPolicy::SnapToSupported
                        && matches!(
                            request,
                            Fidelity::Lossy(LossyTarget::ApproxButteraugli(_))
                        ) =>
                {
                    fidelity = Some(resolved);
                    adjustments.push(ResolutionAdjustment::Clamped {
                        axis: Quality,
                        detail: "JXL distance clamped to 0..=25",
                    });
                }
                Err(err) => return Err(err.into()),
            }
        }

        if custom.lossless == Some(true) && custom.lossy_field().is_some() {
            return Err(CustomParamsError::Conflict {
                axis: Quality,
                detail: "lossless Modular cannot use VarDCT overrides",
            }
            .into());
        }
        if let Some(request) = fidelity {
            let lossless = request == Fidelity::Lossless;
            if custom.lossless.is_some_and(|mode| mode != lossless) {
                if use_custom(
                    policy,
                    Quality,
                    "lossless",
                    "JXL coding mode conflicts with fidelity",
                    adjustments,
                )? {
                    fidelity = None;
                } else {
                    custom.lossless = None;
                }
            }
            if fidelity.is_some() && lossless {
                if let Some(field) = custom.lossy_field() {
                    if use_custom(
                        policy,
                        Quality,
                        field,
                        "lossless fidelity disables VarDCT controls",
                        adjustments,
                    )? {
                        fidelity = None;
                        custom.lossless = Some(false);
                    } else {
                        let JxlCustomParams {
                            lossless,
                            effort,
                            faster_decoding,
                            ..
                        } = custom;
                        custom = JxlCustomParams {
                            lossless,
                            effort,
                            faster_decoding,
                            ..JxlCustomParams::new()
                        };
                    }
                }
            } else if fidelity.is_some()
                && let Some(distance) = custom.distance()
                && Some(distance) != fidelity.and_then(distance_for_fidelity)
            {
                if use_custom(
                    policy,
                    Quality,
                    "distance",
                    "JXL distance conflicts with fidelity",
                    adjustments,
                )? {
                    fidelity = None;
                } else {
                    custom.distance_bits = None;
                }
            }
        }
        if let Some(request) = fidelity {
            self = self.try_with_fidelity(request)?;
        }
        if let Some(lossless) = custom.lossless {
            self = self.set_lossless(lossless);
        }
        if let Some(distance) = custom.distance() {
            self = self.with_fidelity(Fidelity::butteraugli(distance));
        }
        if self.is_lossless()
            && let Some(field) = custom.lossy_field()
        {
            if use_custom(
                policy,
                Quality,
                field,
                "lossless template disables VarDCT controls",
                adjustments,
            )? {
                self = self.set_lossless(false);
            } else {
                custom.noise = None;
                custom.progressive = None;
                custom.epf_level = None;
                custom.gaborish = None;
            }
        }

        if alpha.is_some() && self.is_lossless() {
            if policy == ConflictPolicy::Strict {
                return Err(EncodeParamsError::UnsupportedKnob {
                    axis: AlphaQuality,
                    detail: "independent alpha quality requires VarDCT",
                });
            }
            alpha = None;
            adjustments.push(ResolutionAdjustment::IgnoredUnsupported {
                axis: AlphaQuality,
                detail: "independent alpha quality requires VarDCT",
            });
        }
        if let Some(quality) = alpha {
            self = self.with_alpha_quality(quality);
        }

        if let Some(legacy) = params.generic_effort() {
            if effort.is_some() {
                if policy == ConflictPolicy::Strict {
                    return Err(CustomParamsError::Conflict {
                        axis: Work,
                        detail: "both generic_effort and algebraic effort were supplied",
                    }
                    .into());
                }
                adjustments.push(ResolutionAdjustment::StandardOverridden {
                    axis: Work,
                    detail: "algebraic effort took precedence over generic_effort",
                });
            } else {
                let native = legacy.clamp(1, 10);
                effort = Some(Effort::CodecSpecific(native));
                if native != legacy {
                    adjustments.push(ResolutionAdjustment::Clamped {
                        axis: Work,
                        detail: "legacy JXL effort clamped to 1..=10",
                    });
                }
            }
        }
        if let Some(request) = effort
            && let Err(err) = self.check_effort(request)
        {
            if err != EffortError::Unsupported || policy != ConflictPolicy::SnapToSupported {
                return Err(err.into());
            }
            effort = Some(match request {
                Effort::Fixed(_) => Effort::ARCHIVAL,
                Effort::Adaptive(_) => Effort::Adaptive(1.0),
                Effort::CodecSpecific(n) => {
                    Effort::CodecSpecific(n.clamp(1, max_effort(self.mode.kind())))
                }
                _ => return Err(err.into()),
            });
            adjustments.push(ResolutionAdjustment::Clamped {
                axis: Work,
                detail: "JXL effort clamped to the supported range",
            });
        }
        if let Some(native) = custom.effort {
            self.check_effort(Effort::CodecSpecific(native))?;
            let keep_native = match effort {
                None => true,
                Some(Effort::CodecSpecific(n)) if n == native => false,
                Some(Effort::Fixed(level))
                    if resolve_effort(
                        self.mode.kind(),
                        Effort::Fixed(level),
                        Effort::ADAPTIVE_REFERENCE_PIXELS,
                    )
                    .ok()
                    .map(i32::from)
                        == Some(native) =>
                {
                    false
                }
                Some(_) => use_custom(
                    policy,
                    Work,
                    "effort",
                    "JXL native effort conflicts with effort",
                    adjustments,
                )?,
            };
            if keep_native {
                effort = Some(Effort::CodecSpecific(native));
            }
        }
        if let Some(request) = effort {
            self = self.try_with_effort(request)?;
        }

        let mut native_decode = decode
            .map(native_decode_level)
            .transpose()?
            .unwrap_or_else(|| self.mode.faster_decoding());
        if let Some(native) = custom.faster_decoding
            && (decode.is_none()
                || decode == Some(decode_tier(native))
                || use_custom(
                    policy,
                    Decode,
                    "faster_decoding",
                    "JXL native tier conflicts with decode complexity",
                    adjustments,
                )?)
        {
            native_decode = native;
            decode = Some(decode_tier(native));
        }
        if custom.gaborish == Some(true) && native_decode == 4 && !self.is_lossless() {
            if use_custom(
                policy,
                Decode,
                "gaborish",
                "JXL tier 4 disables gaborish",
                adjustments,
            )? {
                native_decode = 3;
            } else {
                custom.gaborish = None;
            }
        }
        self.mode = self.mode.with_faster_decoding(native_decode);
        self.decode = decode.or(self.decode);
        if let Mode::Lossy(config) = self.mode {
            let mut config = config;
            if let Some(noise) = custom.noise {
                config = config.with_noise(noise);
            }
            if let Some(progressive) = custom.progressive {
                config = config.with_progressive(progressive);
            }
            if let Some(level) = custom.epf_level {
                config = config.with_epf_level(level);
            }
            if let Some(enabled) = custom.gaborish {
                config = config.with_gaborish(enabled);
            }
            self.mode = Mode::Lossy(config);
        }
        if params.prefer_streaming().is_some() {
            adjustments.push(ResolutionAdjustment::IgnoredUnsupported {
                axis: ResolutionAxis::Streaming,
                detail: "JXL still-image row encoding buffers the frame",
            });
        }
        Ok(self)
    }
}

fn invalid(axis: ResolutionAxis, detail: &'static str) -> EncodeParamsError {
    EncodeParamsError::InvalidValue { axis, detail }
}

fn use_custom(
    policy: ConflictPolicy,
    axis: ResolutionAxis,
    field: &'static str,
    detail: &'static str,
    adjustments: &mut Vec<ResolutionAdjustment>,
) -> Result<bool, CustomParamsError> {
    let (winner, adjustment) = policy.resolve_conflict(axis, field, detail)?;
    adjustments.push(adjustment);
    Ok(winner == ConflictResolution::UseCustom)
}

fn distance_for_fidelity(fidelity: Fidelity) -> Option<f32> {
    match fidelity {
        Fidelity::Lossy(LossyTarget::ApproxButteraugli(distance)) => Some(distance),
        Fidelity::Lossy(LossyTarget::CodecSpecificQuality(quality)) => {
            Some(quality_to_distance(calibrated_jxl_quality(quality)))
        }
        _ => None,
    }
}

fn float_bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LossyConfig, PixelLayout};
    use zencodec::estimate::ImageCharacteristics;
    use zenpixels::{PixelFormat, PixelView};

    #[test]
    fn checked_conflicts_report_and_execute_the_winning_native_settings() {
        let format = PixelFormat::RGB8_SRGB;
        let image = ImageCharacteristics::new(64, 64, format.clone());
        let pixels: Vec<_> = (0..64 * 64 * 3).map(|i| (i * 29 + i / 23) as u8).collect();
        let template = JxlEncoderConfig::from(LossyConfig::new(1.0).with_threads(1));
        let params = EncodeParams::new()
            .with_fidelity(Fidelity::butteraugli(2.0))
            .with_effort(Effort::CodecSpecific(2))
            .with_decode_complexity(DecodeComplexity::Fast)
            .with_custom(
                JxlCustomParams::new()
                    .with_distance(3.0)
                    .with_effort(5)
                    .with_faster_decoding(4),
            );
        assert!(matches!(
            template.clone().try_with_params(&params),
            Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
                axis: ResolutionAxis::Fidelity,
                ..
            }))
        ));
        for (policy, distance, effort, tier) in [
            (ConflictPolicy::PreferStandard, 2.0, 2, 2),
            (ConflictPolicy::SnapToSupported, 2.0, 2, 2),
            (ConflictPolicy::PreferCustom, 3.0, 5, 4),
        ] {
            let params = params.clone().with_conflict_policy(policy);
            let point = template
                .try_resolve_operating_point_with(&params, &image)
                .unwrap();
            assert_eq!(point.requested_fidelity(), Some(Fidelity::butteraugli(2.0)));
            assert_eq!(
                point.effective_fidelity(),
                Some(Fidelity::butteraugli(distance))
            );
            assert_eq!(point.effective_native_effort(), Some(i32::from(effort)));
            assert_eq!(point.effective_decode_level(), Some(i32::from(tier)));
            assert_eq!(point.adjustments().len(), 3);
            let actual = template
                .clone()
                .try_with_params(&params)
                .unwrap()
                .job()
                .encode(PixelView::new(&pixels, 64, 64, 192, &format).unwrap())
                .unwrap();
            let native = LossyConfig::new(distance)
                .with_effort(effort)
                .with_faster_decoding(tier)
                .with_threads(1)
                .encode_request(64, 64, PixelLayout::Rgb8)
                .encode(&pixels)
                .unwrap();
            assert_eq!(actual.data(), native);
        }
    }

    #[test]
    fn checked_effort_and_fidelity_snap_to_native_limits() {
        let image = ImageCharacteristics::new(32, 32, PixelFormat::RGB8_SRGB);
        let template = JxlEncoderConfig::new();
        let params = EncodeParams::new()
            .with_fidelity(Fidelity::butteraugli(26.0))
            .with_effort(Effort::Fixed(2.0))
            .with_conflict_policy(ConflictPolicy::SnapToSupported);
        let point = template
            .try_resolve_operating_point_with(&params, &image)
            .unwrap();
        assert_eq!(
            point.effective_fidelity(),
            Some(Fidelity::butteraugli(25.0))
        );
        assert_eq!(
            point.effective_native_effort(),
            Some(max_effort(crate::EncodeMode::Lossy))
        );
        assert_eq!(point.adjustments().len(), 2);
    }
}
