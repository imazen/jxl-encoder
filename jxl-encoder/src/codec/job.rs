// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::{borrow::Cow, string::ToString, vec::Vec};
use zencodec::encode::{
    DecodeComplexity, DecodeComplexityError, Effort, EffortError, EncodeCapabilities, EncodeJob,
    EncodeOutput, EncodeParams, EncodeParamsError, EncodePolicy, Encoder, EncoderConfig, Fidelity,
    LossyTarget, OperatingPoint,
};
use zencodec::errors::ErrorCategory;
use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics, ResourceEstimate};
use zencodec::how_far::{PhaseSpec, Stages, Total};
use zencodec::{
    CodecError, ImageFormat, Metadata, ResourceLimits, SharedPulse, ThreadingPolicy,
    UnsupportedOperation,
};
use zenpixels::{ChannelOrder, PixelFormat, PixelView, SampleType};

use super::common::{native_error, stop_error};
use super::operating::native_decode_level;
use super::{
    CodecFailure, JXL_ENCODE_CAPS, codec_error, estimate_resources, invalid, pixel_layout,
    prepare_pixel_metadata, resolve_effort, unsupported,
};
use crate::{EncodeError, EncodeMode, Limits, LosslessConfig, LossyConfig, PixelLayout, at};

/// Helper to construct a const [`PixelFormat`] for an RGB/RGBA/BGRA/RGBX/BGRX
/// layout with explicit JXL-native primaries and transfer function.
const fn rgb_format(
    sample: SampleType,
    order: ChannelOrder,
    primaries: zenpixels::Primaries,
    transfer: zenpixels::Transfer,
    alpha: zenpixels::AlphaMode,
) -> PixelFormat {
    PixelFormat::new_const(
        zenpixels::SampleLayout::new(sample, order),
        zenpixels::ColorSpace::rgb(
            primaries,
            transfer,
            zenpixels::SignalRange::Full,
            alpha,
            None,
        ),
    )
}

/// Supported pixel descriptors for encoding.
///
/// jxl-encoder supports U8/U16/F32 × RGB/RGBA/Gray/GrayAlpha + BGRA8/RGBX8/BGRX8
/// and signals sRGB, Display P3, and BT.2020/BT.2100 (sRGB/Linear/PQ/HLG)
/// directly via JXL's native codestream `ColorEncoding` enums without gamut
/// conversion (avoiding lossy P3→sRGB conversion during lossless encode, #29).
const GRAY_SRGB_ALPHA: zenpixels::ColorSpace = zenpixels::ColorSpace::gray(
    zenpixels::Transfer::Srgb,
    zenpixels::SignalRange::Full,
    zenpixels::AlphaMode::Straight,
    None,
);

const GRAY_LINEAR_ALPHA: zenpixels::ColorSpace = zenpixels::ColorSpace::gray(
    zenpixels::Transfer::Linear,
    zenpixels::SignalRange::Full,
    zenpixels::AlphaMode::Straight,
    None,
);

static FORMATS: &[PixelFormat] = &[
    // 8-bit sRGB
    PixelFormat::RGB8_SRGB,
    PixelFormat::RGBA8_SRGB,
    PixelFormat::BGRA8_SRGB,
    PixelFormat::RGBX8_SRGB,
    PixelFormat::BGRX8_SRGB,
    PixelFormat::GRAY8_SRGB,
    PixelFormat::GRAYA8_SRGB,
    // 8-bit Display P3 (sRGB transfer)
    rgb_format(
        SampleType::U8,
        ChannelOrder::Rgb,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::None,
    ),
    rgb_format(
        SampleType::U8,
        ChannelOrder::Rgba,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::Straight,
    ),
    rgb_format(
        SampleType::U8,
        ChannelOrder::Bgra,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::Straight,
    ),
    rgb_format(
        SampleType::U8,
        ChannelOrder::Rgbx,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::Undefined,
    ),
    rgb_format(
        SampleType::U8,
        ChannelOrder::Bgrx,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::Undefined,
    ),
    // 8-bit BT.2020 (sRGB transfer)
    rgb_format(
        SampleType::U8,
        ChannelOrder::Rgb,
        zenpixels::Primaries::Bt2020,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::None,
    ),
    rgb_format(
        SampleType::U8,
        ChannelOrder::Rgba,
        zenpixels::Primaries::Bt2020,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::Straight,
    ),
    // 16-bit sRGB
    PixelFormat::RGB16_SRGB,
    PixelFormat::RGBA16_SRGB,
    PixelFormat::GRAY16_SRGB,
    zenpixels::PixelFormat::new_const(
        zenpixels::SampleLayout::new(
            zenpixels::SampleType::U16,
            zenpixels::ChannelOrder::GrayAlpha,
        ),
        GRAY_SRGB_ALPHA,
    ),
    // 16-bit Display P3 (sRGB, PQ, HLG)
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgb,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::None,
    ),
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgba,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::Straight,
    ),
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgb,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Pq,
        zenpixels::AlphaMode::None,
    ),
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgba,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Pq,
        zenpixels::AlphaMode::Straight,
    ),
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgb,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Hlg(zenpixels::HlgMode::Scene),
        zenpixels::AlphaMode::None,
    ),
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgba,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Hlg(zenpixels::HlgMode::Scene),
        zenpixels::AlphaMode::Straight,
    ),
    // 16-bit BT.2020 / BT.2100 (sRGB, PQ, HLG)
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgb,
        zenpixels::Primaries::Bt2020,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::None,
    ),
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgba,
        zenpixels::Primaries::Bt2020,
        zenpixels::Transfer::Srgb,
        zenpixels::AlphaMode::Straight,
    ),
    PixelFormat::RGB16_BT2100_PQ,
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgba,
        zenpixels::Primaries::Bt2020,
        zenpixels::Transfer::Pq,
        zenpixels::AlphaMode::Straight,
    ),
    PixelFormat::RGB16_BT2100_HLG_SCENE,
    rgb_format(
        SampleType::U16,
        ChannelOrder::Rgba,
        zenpixels::Primaries::Bt2020,
        zenpixels::Transfer::Hlg(zenpixels::HlgMode::Scene),
        zenpixels::AlphaMode::Straight,
    ),
    // f32 linear (sRGB, Display P3, BT.2020)
    PixelFormat::RGBF32_LINEAR,
    PixelFormat::RGBAF32_LINEAR,
    rgb_format(
        SampleType::F32,
        ChannelOrder::Rgb,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Linear,
        zenpixels::AlphaMode::None,
    ),
    rgb_format(
        SampleType::F32,
        ChannelOrder::Rgba,
        zenpixels::Primaries::DisplayP3,
        zenpixels::Transfer::Linear,
        zenpixels::AlphaMode::Straight,
    ),
    rgb_format(
        SampleType::F32,
        ChannelOrder::Rgb,
        zenpixels::Primaries::Bt2020,
        zenpixels::Transfer::Linear,
        zenpixels::AlphaMode::None,
    ),
    rgb_format(
        SampleType::F32,
        ChannelOrder::Rgba,
        zenpixels::Primaries::Bt2020,
        zenpixels::Transfer::Linear,
        zenpixels::AlphaMode::Straight,
    ),
    PixelFormat::GRAYF32_LINEAR,
    zenpixels::PixelFormat::new_const(
        zenpixels::SampleLayout::new(
            zenpixels::SampleType::F32,
            zenpixels::ChannelOrder::GrayAlpha,
        ),
        GRAY_LINEAR_ALPHA,
    ),
];

#[derive(Clone, Debug)]
pub(super) enum Mode {
    Lossless(LosslessConfig),
    Lossy(LossyConfig),
}

impl Mode {
    pub(super) fn kind(&self) -> EncodeMode {
        match self {
            Self::Lossless(_) => EncodeMode::Lossless,
            Self::Lossy(_) => EncodeMode::Lossy,
        }
    }

    fn effort(&self) -> u8 {
        match self {
            Self::Lossless(config) => config.effort(),
            Self::Lossy(config) => config.effort(),
        }
    }

    fn with_effort(self, effort: u8) -> Self {
        match self {
            Self::Lossless(config) => Self::Lossless(config.with_effort(effort)),
            Self::Lossy(config) => Self::Lossy(config.with_effort(effort)),
        }
    }

    fn with_threads(self, threads: usize) -> Self {
        match self {
            Self::Lossless(config) => Self::Lossless(config.with_threads(threads)),
            Self::Lossy(config) => Self::Lossy(config.with_threads(threads)),
        }
    }

    fn threads(&self) -> usize {
        match self {
            Self::Lossless(config) => config.threads(),
            Self::Lossy(config) => config.threads(),
        }
    }

    pub(super) fn faster_decoding(&self) -> u8 {
        match self {
            Self::Lossless(config) => config.faster_decoding(),
            Self::Lossy(config) => config.faster_decoding(),
        }
    }

    pub(super) fn with_faster_decoding(self, tier: u8) -> Self {
        match self {
            Self::Lossless(config) => Self::Lossless(config.with_faster_decoding(tier)),
            Self::Lossy(config) => Self::Lossy(config.with_faster_decoding(tier)),
        }
    }

    pub(super) fn request(
        &self,
        width: u32,
        height: u32,
        layout: PixelLayout,
    ) -> crate::EncodeRequest<'_> {
        match self {
            Self::Lossless(config) => config.encode_request(width, height, layout),
            Self::Lossy(config) => config.encode_request(width, height, layout),
        }
    }
}

/// Reusable configuration for the native zencodec encoder.
#[derive(Clone, Debug)]
pub struct JxlEncoderConfig {
    pub(super) mode: Mode,
    effort: Option<Effort>,
    quality: Option<f32>,
    pub(super) decode: Option<DecodeComplexity>,
    alpha_quality: Option<f32>,
}

impl JxlEncoderConfig {
    /// The default JPEG XL still encoder at Butteraugli distance 1.
    pub fn new() -> Self {
        Self::from(LossyConfig::new(1.0))
    }

    /// Fingerprint the native settings represented by an operating point.
    ///
    /// This is the legacy sweep/settings fingerprint. Pixel bytes, job limits,
    /// and advanced native tools outside the operating-point controls need
    /// independent identity checks when caching encoded output.
    pub fn resolved_fingerprint(
        &self,
        image: &ImageCharacteristics,
        gain_map_payload: Option<&[u8]>,
    ) -> u64 {
        let effort = self.effective_effort(
            image
                .pixels()
                .saturating_mul(u64::from(image.frame_count())),
        );
        let mode = self.mode.clone().with_effort(effort);
        super::operating::fingerprint(&mode, image.pixel_format(), gain_map_payload)
    }

    fn with_distance(self, distance: f32) -> Self {
        let mut changed = self.set_lossless(false);
        if let Mode::Lossy(config) = changed.mode {
            changed.mode = Mode::Lossy(config.with_codec_distance(distance));
        }
        changed
    }

    fn effective_effort(&self, pixels: u64) -> u8 {
        self.effort
            .and_then(|effort| resolve_effort(self.mode.kind(), effort, pixels).ok())
            .unwrap_or_else(|| self.mode.effort())
    }

    pub(super) fn is_lossless(&self) -> bool {
        self.mode.kind() == EncodeMode::Lossless
    }

    pub(super) fn set_lossless(mut self, enabled: bool) -> Self {
        if self.is_lossless() != enabled {
            let tier = self.mode.faster_decoding();
            let effort = self.mode.effort();
            self.mode = if enabled {
                Mode::Lossless(LosslessConfig::new().with_faster_decoding(tier))
            } else {
                Mode::Lossy(LossyConfig::new(1.0).with_faster_decoding(tier))
            }
            .with_effort(effort.min(super::max_effort(if enabled {
                EncodeMode::Lossless
            } else {
                EncodeMode::Lossy
            }) as u8));
            self.quality = None;
            self.alpha_quality = None;
        }
        self
    }
}

impl Default for JxlEncoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl From<LossyConfig> for JxlEncoderConfig {
    fn from(config: LossyConfig) -> Self {
        Self {
            mode: Mode::Lossy(config),
            effort: None,
            quality: None,
            decode: None,
            alpha_quality: None,
        }
    }
}

impl From<LosslessConfig> for JxlEncoderConfig {
    fn from(config: LosslessConfig) -> Self {
        Self {
            mode: Mode::Lossless(config),
            effort: None,
            quality: None,
            decode: None,
            alpha_quality: None,
        }
    }
}

impl EncoderConfig for JxlEncoderConfig {
    type Error = CodecFailure;
    type Job = JxlEncodeJob;

    fn format() -> ImageFormat {
        ImageFormat::Jxl
    }

    fn supported_pixel_formats() -> &'static [PixelFormat] {
        FORMATS
    }

    fn capabilities() -> &'static EncodeCapabilities {
        &JXL_ENCODE_CAPS
    }

    fn with_generic_effort(mut self, effort: i32) -> Self {
        self.effort = Some(Effort::CodecSpecific(effort.clamp(1, 10)));
        self
    }

    fn generic_effort(&self) -> Option<i32> {
        match self.effort {
            None | Some(Effort::Adaptive(_)) => None,
            Some(_) => Some(i32::from(
                self.effective_effort(Effort::ADAPTIVE_REFERENCE_PIXELS),
            )),
        }
    }

    fn try_with_effort(mut self, effort: Effort) -> Result<Self, EffortError> {
        resolve_effort(self.mode.kind(), effort, Effort::ADAPTIVE_REFERENCE_PIXELS)?;
        self.effort = Some(effort);
        Ok(self)
    }

    fn effort(&self) -> Option<Effort> {
        self.effort
    }

    fn try_with_decode_complexity(
        mut self,
        complexity: DecodeComplexity,
    ) -> Result<Self, DecodeComplexityError> {
        let tier = native_decode_level(complexity)?;
        self.mode = self.mode.with_faster_decoding(tier);
        self.decode = Some(complexity);
        Ok(self)
    }

    fn decode_complexity(&self) -> Option<DecodeComplexity> {
        self.decode
    }

    fn with_alpha_quality(mut self, quality: f32) -> Self {
        if quality.is_finite()
            && (0.0..=100.0).contains(&quality)
            && let Mode::Lossy(config) = self.mode
        {
            let distance = crate::quality_to_distance(quality);
            self.mode =
                Mode::Lossy(config.with_alpha_distance((distance > 0.0).then_some(distance)));
            self.alpha_quality = Some(quality);
        }
        self
    }

    fn alpha_quality(&self) -> Option<f32> {
        self.alpha_quality
    }

    fn check_effort(&self, effort: Effort) -> Result<(), EffortError> {
        resolve_effort(self.mode.kind(), effort, Effort::ADAPTIVE_REFERENCE_PIXELS).map(|_| ())
    }

    fn check_decode_complexity(
        &self,
        complexity: DecodeComplexity,
    ) -> Result<(), DecodeComplexityError> {
        native_decode_level(complexity).map(|_| ())
    }

    fn supported_efforts(&self) -> zencodec::encode::EffortSupport {
        super::operating::effort_support(self.mode.kind())
    }

    fn supported_decode_complexities(
        &self,
    ) -> Cow<'static, [zencodec::encode::DecodeComplexityOption]> {
        super::operating::decode_options(self.is_lossless())
    }

    fn try_with_params(self, params: &EncodeParams) -> Result<Self, EncodeParamsError> {
        self.apply_params(params, &mut Vec::new())
    }

    fn try_resolve_operating_point_with(
        &self,
        params: &EncodeParams,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        let mut adjustments = Vec::new();
        let configured = self.clone().apply_params(params, &mut adjustments)?;
        let mut point = configured.try_resolve_operating_point(image)?;
        adjustments.extend_from_slice(point.adjustments());
        point = point.with_adjustments(adjustments);
        if let Some(request) = params.fidelity() {
            point = point.with_requested_fidelity(request);
        }
        if let Some(request) = params
            .effort()
            .or(params.generic_effort().map(Effort::CodecSpecific))
        {
            point = point.with_requested_effort(request);
        }
        if let Some(request) = params.decode_complexity() {
            point = point.with_requested_decode_complexity(request);
        }
        Ok(point)
    }

    fn with_fidelity(mut self, fidelity: Fidelity) -> Self {
        let quality = match fidelity {
            Fidelity::Lossless => {
                self = self.set_lossless(true);
                None
            }
            Fidelity::Lossy(LossyTarget::ApproxButteraugli(distance)) => {
                self = self.with_distance(distance.clamp(0.0, 25.0));
                None
            }
            Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q) | LossyTarget::ApproxSsim2(q)) => {
                let quality = crate::calibrated_jxl_quality(q);
                self = self.with_distance(crate::quality_to_distance(quality));
                Some(q)
            }
            _ => return self,
        };
        self.quality = quality;
        self
    }

    fn resolved_target_fidelity(&self) -> Option<Fidelity> {
        Some(match &self.mode {
            Mode::Lossless(_) => Fidelity::Lossless,
            Mode::Lossy(config) => self.quality.map_or_else(
                || Fidelity::butteraugli(config.distance()),
                Fidelity::codec_quality,
            ),
        })
    }

    fn try_resolve_operating_point(
        &self,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        let effort = self.effective_effort(
            image
                .pixels()
                .saturating_mul(u64::from(image.frame_count())),
        );
        let mode = self.mode.clone().with_effort(effort);
        let tier = mode.faster_decoding();
        let complexity = super::operating::decode_tier(tier);
        let fidelity = self
            .resolved_target_fidelity()
            .expect("native configs have a fidelity");
        let mut point = OperatingPoint::new(complexity)
            .with_requested_fidelity(fidelity)
            .with_effective_fidelity(match &self.mode {
                Mode::Lossless(_) => Fidelity::Lossless,
                Mode::Lossy(config) => Fidelity::butteraugli(config.distance()),
            })
            .with_effective_decode_level(i32::from(tier))
            .with_effective_native_effort(i32::from(effort))
            .with_effective_effort(Effort::CodecSpecific(i32::from(effort)))
            .with_resolved_custom(super::operating::describe(&mode, effort))
            .with_resolved_fingerprint(super::operating::fingerprint(
                &mode,
                image.pixel_format(),
                None,
            ));
        if let Some(effort) = self.effort {
            point = point.with_requested_effort(effort);
        }
        if let Some(decode) = self.decode {
            point = point.with_requested_decode_complexity(decode);
        }
        Ok(super::operating::add_evidence(
            point,
            &mode,
            effort,
            image,
            self.effort,
        ))
    }

    fn estimate_encode_resources(
        &self,
        image: &ImageCharacteristics,
        compute: &ComputeEnvironment,
    ) -> ResourceEstimate {
        let effort = self.effective_effort(
            image
                .pixels()
                .saturating_mul(u64::from(image.frame_count())),
        );
        let requested = self.mode.threads();
        let compute = if requested == 0 {
            *compute
        } else {
            compute.with_cores(compute.cores().min(requested))
        };
        estimate_resources(
            self.mode.kind(),
            effort,
            image,
            &compute,
            ThreadingPolicy::Parallel,
        )
    }

    fn job(self) -> JxlEncodeJob {
        JxlEncodeJob {
            config: self,
            pulse: None,
            limits: None,
            metadata: None,
            policy: EncodePolicy::none(),
            gain_map: None,
            retained_input_bytes: 0,
            loop_count: None,
        }
    }
}

/// A job carrying the limits, metadata, and progress for one native encode.
pub struct JxlEncodeJob {
    pub(super) config: JxlEncoderConfig,
    pub(super) pulse: Option<SharedPulse>,
    pub(super) limits: Option<ResourceLimits>,
    pub(super) metadata: Option<Metadata>,
    pub(super) policy: EncodePolicy,
    gain_map: Option<Vec<u8>>,
    pub(super) retained_input_bytes: u64,
    loop_count: Option<u32>,
}

impl JxlEncodeJob {
    pub(super) fn kind(&self) -> EncodeMode {
        self.config.mode.kind()
    }

    /// Encode one image using this job's limits, color policy and cancellation.
    pub fn encode(self, pixels: PixelView<'_>) -> Result<EncodeOutput, CodecFailure> {
        Encoder::encode(self, pixels)
    }

    /// Attach a serialized JPEG XL gain-map box payload.
    pub fn with_gain_map_payload(mut self, payload: Vec<u8>) -> Self {
        self.gain_map = Some(payload);
        self
    }

    pub(super) fn mode(&self, pixels: u64) -> Mode {
        let mode = self
            .config
            .mode
            .clone()
            .with_effort(self.config.effective_effort(pixels));
        match self.limits {
            Some(limits) if !limits.threading().is_parallel() => mode.with_threads(1),
            _ => mode,
        }
    }

    pub(super) fn native_limits(&self) -> Limits {
        self.native_limits_retaining(self.retained_input_bytes)
    }

    pub(super) fn memory_cap(&self) -> u64 {
        self.limits
            .and_then(|limits| limits.max_memory_bytes)
            .or_else(|| match &self.config.mode {
                Mode::Lossless(config) => config.limits().and_then(Limits::max_memory_bytes),
                Mode::Lossy(_) => None,
            })
            .unwrap_or_else(|| {
                Limits::default_max_memory_bytes(self.config.mode.kind() == EncodeMode::Lossless)
            })
    }

    pub(super) fn native_limits_retaining(&self, retained: u64) -> Limits {
        let mut native = match &self.config.mode {
            Mode::Lossless(config) => config.limits().cloned().unwrap_or_default(),
            Mode::Lossy(_) => Limits::new(),
        };
        if let Some(limits) = self.limits {
            use zencodec::resources::AllocPreference;
            if limits.prefer_fallible_allocations != AllocPreference::CodecDefault {
                native = native.with_fallible_alloc(
                    limits.prefer_fallible_allocations == AllocPreference::Fallible,
                );
            }
        }
        if retained != 0
            || self
                .limits
                .is_some_and(|limits| limits.max_memory_bytes.is_some())
        {
            native = native.with_max_memory_bytes(self.memory_cap().saturating_sub(retained));
        }
        native
    }

    pub(super) fn finish_output(&self, mut bytes: Vec<u8>) -> Result<EncodeOutput, CodecFailure> {
        if let Some(gain_map) = &self.gain_map {
            bytes = crate::append_gain_map_box(&bytes, gain_map).map_err(codec_error)?;
        }
        if let Some(limits) = self.limits {
            limits
                .check_output_size(bytes.len() as u64)
                .map_err(codec_error)?;
        }
        Ok(EncodeOutput::new(bytes, ImageFormat::Jxl)
            .with_mime_type("image/jxl")
            .with_extension("jxl"))
    }
}

impl EncodeJob for JxlEncodeJob {
    type Error = CodecFailure;
    type Enc = Self;
    type RowEnc = super::JxlRowEncoder;
    type AnimationFrameEnc = super::JxlAnimationFrameEncoder;

    fn with_pulse(mut self, pulse: SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = Some(limits);
        self
    }

    fn resource_limits(&self) -> Option<ResourceLimits> {
        self.limits
    }

    fn with_unfiltered_metadata(mut self, metadata: Metadata) -> Self {
        self.metadata = Some(metadata);
        self
    }

    fn with_loop_count(mut self, count: Option<u32>) -> Self {
        self.loop_count = count;
        self
    }

    fn try_set_policy(&mut self, policy: EncodePolicy) -> Result<(), UnsupportedOperation> {
        let mut accepted = EncodePolicy::none();
        accepted.color = policy.color;
        if accepted != policy {
            return Err(UnsupportedOperation::EncodePolicy);
        }
        self.policy = policy;
        Ok(())
    }

    fn encoder(self) -> Result<Self::Enc, Self::Error> {
        Ok(self)
    }

    fn plan_encode(
        &self,
        declaration: &zencodec::encode::EncodeDeclaration,
    ) -> Result<zencodec::encode::EncodePlan, alloc::boxed::Box<dyn core::error::Error + Send + Sync>>
    {
        self.row_plan(declaration)
            .map_err(|error| alloc::boxed::Box::new(error) as _)
    }

    fn row_encoder(
        self,
        declaration: &zencodec::encode::EncodeDeclaration,
    ) -> Result<Self::RowEnc, Self::Error> {
        self.start_rows(declaration)
    }

    fn animation_frame_encoder(self) -> Result<Self::AnimationFrameEnc, Self::Error> {
        let loop_count = self.loop_count;
        Ok(Self::AnimationFrameEnc::from_encoder(self, loop_count))
    }
}

impl Encoder for JxlEncodeJob {
    type Error = CodecFailure;

    fn reject(op: UnsupportedOperation) -> Self::Error {
        unsupported(op)
    }

    fn encode(self, pixels: PixelView<'_>) -> Result<EncodeOutput, Self::Error> {
        let pulse = self.pulse.as_ref().map_or(
            &zencodec::NoPulse as &'static dyn zencodec::Pulse,
            SharedPulse::as_pulse,
        );
        let mut stages = Stages::new(
            pulse,
            &[
                PhaseSpec::new("Input", 1, Total::Exact(u64::from(pixels.height()))).units("rows"),
                PhaseSpec::new("Encode", 8, Total::Exact(1)),
                PhaseSpec::new("Output", 1, Total::Exact(1)),
            ],
        );
        let stopped =
            |error: &CodecFailure| matches!(error.error().category(), ErrorCategory::Stopped(_));

        let (width, height) = (pixels.width(), pixels.height());
        let mode = self.mode(u64::from(width) * u64::from(height));
        let limits = self.native_limits();
        pulse.check().map_err(stop_error)?;
        if let Some(limits) = self.limits {
            limits
                .check_dimensions(width, height)
                .map_err(codec_error)?;
        }
        let format = pixels.format();
        let padding = match format.layout().order() {
            order @ (ChannelOrder::Rgbx | ChannelOrder::Bgrx)
                if format.layout().sample() == SampleType::U8 =>
            {
                Some(order)
            }
            _ => None,
        };
        let layout = match padding {
            Some(_) => PixelLayout::Rgb8,
            None => pixel_layout(format)?,
        };
        let prepared = prepare_pixel_metadata(
            layout,
            format.color(),
            pixels.origin(),
            self.metadata.as_ref(),
            pixels.hdr(),
            self.policy,
        )?;
        let metadata = prepared.metadata();
        let native_stop = crate::api::RequestStop::new(pulse);
        let mut request = mode
            .request(width, height, layout)
            .with_limits(&limits)
            .with_metadata(&metadata)
            .with_stop(&native_stop);
        if let Some(color) = prepared.color_encoding() {
            request = request.with_color_encoding(color.clone());
        }
        let resolved = request
            .resolve()
            .map_err(|error| native_error(&native_stop, error))?;
        let data = stages.run_classified(stopped, |stage| image_data(&pixels, padding, stage))?;
        let bytes = stages.run_classified(stopped, |stage| {
            let result = resolved
                .encode(&data)
                .map_err(|error| native_error(&native_stop, error))?
                .into_parts()
                .0;
            stage.advance(1);
            Ok(result)
        })?;
        stages.run_classified(stopped, |stage| {
            stage.check().map_err(stop_error)?;
            let output = self.finish_output(bytes)?;
            stage.check().map_err(stop_error)?;
            stage.advance(1);
            Ok(output)
        })
    }
}

fn image_data<'a>(
    pixels: &PixelView<'a>,
    padding: Option<ChannelOrder>,
    stage: &dyn zencodec::Pulse,
) -> Result<Cow<'a, [u8]>, CodecFailure> {
    stage.check().map_err(stop_error)?;
    let (width, height) = (pixels.width(), pixels.height());
    if let Some(order) = padding {
        let mut data = Vec::new();
        let bytes = (width as usize)
            .checked_mul(3)
            .and_then(|stride| stride.checked_mul(height as usize))
            .ok_or_else(|| invalid("RGB layout overflows buffer size".into()))?;
        data.try_reserve_exact(bytes)
            .map_err(|e| CodecError::of(at!(EncodeError::Oom(e))))?;
        for y in 0..height {
            stage.check().map_err(stop_error)?;
            for &[a, g, b, _] in pixels.row(y).as_chunks::<4>().0 {
                let channels = if order == ChannelOrder::Rgbx {
                    [a, g, b]
                } else {
                    [b, g, a]
                };
                data.extend_from_slice(&channels);
            }
            stage.advance(1);
        }
        return Ok(Cow::Owned(data));
    }
    let data = pixels
        .to_contiguous_bytes()
        .map_err(|error| invalid(error.to_string()))?;
    stage.advance(u64::from(height));
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_view_without_final_padding_matches_native_pixels() {
        let format = PixelFormat::RGB8_SRGB;
        let padded = [
            1, 20, 40, 60, 80, 100, 255, 255, 120, 140, 160, 180, 200, 220,
        ];
        let packed = [1, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220];
        let view = PixelView::new(&padded, 2, 2, 8, &format).unwrap();
        let config = LosslessConfig::new().with_threads(1);
        let expected = config
            .encode_request(2, 2, PixelLayout::Rgb8)
            .encode(&packed)
            .unwrap();
        let output = JxlEncoderConfig::from(config)
            .job()
            .encoder()
            .unwrap()
            .encode(view)
            .unwrap();
        assert_eq!(output.data(), expected);
    }

    #[test]
    fn adaptive_effort_preview_replays_fixed_effort() {
        let format = PixelFormat::RGB8_SRGB;
        let (width, height) = (160, 120);
        let pixels = [18, 108, 243].repeat((width * height) as usize);
        let view = || PixelView::new(&pixels, width, height, width as usize * 3, &format).unwrap();
        let config = JxlEncoderConfig::from(LossyConfig::new(1.0).with_threads(1));
        let adaptive = config
            .clone()
            .try_with_effort(Effort::Adaptive(0.8))
            .unwrap();
        let image = ImageCharacteristics::new(width, height, format.clone());
        let point = adaptive.try_resolve_operating_point(&image).unwrap();
        let effort = point.effective_native_effort().unwrap();
        let fixed = config
            .try_with_effort(Effort::CodecSpecific(effort))
            .unwrap();
        let observed = adaptive.job().encode(view()).unwrap();
        let expected = fixed.job().encode(view()).unwrap();
        assert_eq!(observed.data(), expected.data());
    }

    #[test]
    fn bound_job_inherits_native_cap_and_classifies_generic_limits() {
        let format = PixelFormat::RGB8_SRGB;
        let view = || PixelView::new(&[1, 2, 3], 1, 1, 3, &format).unwrap();
        let cap = Limits::new().with_max_memory_bytes(1);
        let native = LosslessConfig::new().with_limits(&cap);
        let error = JxlEncoderConfig::from(native)
            .job()
            .encode(view())
            .unwrap_err();
        assert!(matches!(
            error.error().category(),
            ErrorCategory::Resource(_)
        ));

        let error = JxlEncoderConfig::new()
            .job()
            .with_limits(ResourceLimits::none().with_max_output(0))
            .encode(view())
            .unwrap_err();
        assert!(matches!(
            error.error().category(),
            ErrorCategory::Resource(_)
        ));
    }
}
