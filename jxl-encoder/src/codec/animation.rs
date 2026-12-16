// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::{boxed::Box, string::String, vec::Vec};
use zencodec::encode::EncodeOutput;
use zencodec::errors::{ErrorCategory, InvalidKind, RequestError};
use zencodec::how_far::{PhaseSpec, Stages, Total, WithStop};
use zencodec::{CodecError, UnsupportedOperation};
use zenpixels::{
    ChannelOrder, ColorSpace, HdrMetadata, PixelFormat, PixelView, SampleType, Transfer,
};

use super::common::{native_error, stop_error};
use super::job::JxlEncodeJob;
use super::{
    CodecFailure, codec_error, invalid, pixel_layout, prepare_pixel_metadata, unsupported,
};
use crate::{AnimationFrame, AnimationParams, EncodeError, EncodeMode, PixelLayout, Stop, at};

// ── JxlAnimationFrameEncoder ──────────────────────────────────────────────

/// Animation JPEG XL encoder.
///
/// Buffers input frames with exact rational clock planning (`tps_numerator`
/// `1..=2^30`, `tps_denominator` `1..=1024`), cumulative admission checks
/// (`max_frames`, `max_total_pixels`, `max_animation_ms`, `max_memory`,
/// `max_output_bytes`), and per-row stop polling, then encodes through
/// `jxl-encoder`'s `EncodeRequest::encode_animation` with full color
/// signaling (CICP/ICC), HDR (`hCdR`/intensity target), EXIF/XMP metadata,
/// subtracted memory budget, and combined job/call cancellation.
pub struct JxlAnimationFrameEncoder {
    encoder: JxlEncodeJob,
    declaration: Option<(u32, u32, PixelFormat, Option<u32>)>,
    loop_count: Option<u32>,
    /// Duration per frame in ticks of `tps_numerator / tps_denominator`.
    frames: Vec<u32>,
    tps_numerator: u32,
    tps_denominator: u32,
    timing: zencodec::animation::TimingQuantizer,
    /// Raw pixel data for each frame (owned tightly packed copies).
    pixel_data: Vec<Vec<u8>>,
    /// Total accumulated pixel data in bytes (for memory limit checking).
    accumulated_bytes: u64,
    width: u32,
    height: u32,
    layout: Option<PixelLayout>,
    first_format: Option<PixelFormat>,
    first_origin: Option<zenpixels::ColorOrigin>,
    first_hdr: HdrMetadata,
}

impl JxlAnimationFrameEncoder {
    pub(super) fn from_encoder(encoder: JxlEncodeJob, loop_count: Option<u32>) -> Self {
        Self {
            encoder,
            declaration: None,
            loop_count,
            frames: Vec::new(),
            tps_numerator: 1,
            tps_denominator: 1,
            timing: zencodec::animation::TimingQuantizer::new(1000, u64::from(u32::MAX))
                .expect("valid millisecond clock"),
            pixel_data: Vec::new(),
            accumulated_bytes: 0,
            width: 0,
            height: 0,
            layout: None,
            first_format: None,
            first_origin: None,
            first_hdr: HdrMetadata::default(),
        }
    }

    /// Choose an exact native clock fitting the bitstream (`tps_numerator`
    /// in `1..=2^30`, `tps_denominator` in `1..=1024`, frame duration in
    /// `1..=u32::MAX`). Plans all rescaling atomically before accepting input.
    /// Zero denotes a native helper frame and is rejected for displayed frames.
    fn plan_clock(
        &self,
        duration: zencodec::animation::FrameDuration,
    ) -> Option<(u32, u32, u32, u32)> {
        fn gcd(mut a: u128, mut b: u128) -> u128 {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        }
        if duration.numerator() == 0 {
            return None;
        }
        let incoming_den = u128::from(duration.denominator());
        let (common_den, old_num, incoming_num, common_num) = if self.frames.is_empty() {
            let numerator = u128::from(duration.numerator());
            (incoming_den, numerator, numerator, numerator)
        } else {
            let old_den = u128::from(self.tps_numerator);
            let common_den = (old_den / gcd(old_den, incoming_den)).checked_mul(incoming_den)?;
            let old_num = u128::from(self.tps_denominator).checked_mul(common_den / old_den)?;
            let incoming_num =
                u128::from(duration.numerator()).checked_mul(common_den / incoming_den)?;
            (
                common_den,
                old_num,
                incoming_num,
                gcd(old_num, incoming_num),
            )
        };
        let reduce = gcd(common_num, common_den);
        let clock_num = common_den / reduce;
        if clock_num == 0 || clock_num > (1u128 << 30) {
            return None;
        }
        // Split a large tick period into a representable denominator
        // (`1..=1024`) and more ticks, admitting durations > `u32::MAX` s.
        let period_num = common_num / reduce;
        let clock_den = (1..=period_num.min(1024))
            .rev()
            .find(|d| period_num.is_multiple_of(*d))?;
        let tick_units = clock_den * reduce;
        let factor = u32::try_from(old_num / tick_units).ok()?;
        for &ticks in &self.frames {
            ticks.checked_mul(factor)?;
        }
        let incoming_ticks = u32::try_from(incoming_num / tick_units).ok()?;
        if incoming_ticks == 0 {
            return None;
        }
        Some((clock_num as u32, clock_den as u32, factor, incoming_ticks))
    }

    fn push_frame_planned(
        &mut self,
        pixels: PixelView<'_>,
        clock_plan: (u32, u32, u32, u32),
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<(), CodecFailure> {
        let (clock_num, clock_den, previous_factor, ticks) = clock_plan;
        let combined_stop;
        let active_stop: Option<&dyn Stop> = match (self.encoder.pulse.as_ref(), pulse) {
            (Some(retained), Some(step)) => {
                combined_stop = WithStop::borrowed(step, retained);
                Some(&combined_stop)
            }
            (Some(retained), None) => Some(retained),
            (None, Some(step)) => Some(step),
            (None, None) => None,
        };
        let check_stop = || -> Result<(), CodecFailure> {
            if let Some(s) = active_stop {
                s.check().map_err(stop_error)?;
            }
            Ok(())
        };
        check_stop()?;

        if let Some((width, height, format, count)) = &self.declaration
            && (pixels.width() != *width
                || pixels.height() != *height
                || pixels.format() != format
                || count.is_some_and(|n| self.frames.len() >= n as usize))
        {
            return Err(invalid(
                "frame differs from the animation declaration".into(),
            ));
        }

        let desc = pixels.format();
        let w = pixels.width();
        let h = pixels.height();
        if w == 0
            || h == 0
            || desc
                .color()
                .range()
                .is_some_and(|r| r != zenpixels::SignalRange::Full)
            || desc.color().alpha() == zenpixels::AlphaMode::Premultiplied
            || (self.encoder.kind() == EncodeMode::Lossless
                && desc.layout().sample() == SampleType::F32)
        {
            return Err(unsupported(UnsupportedOperation::PixelFormat));
        }
        if matches!(desc.color(), ColorSpace::Untagged { .. })
            || desc.color().transfer() == Some(Transfer::Unknown)
        {
            return Err(invalid(
                "animation input needs an explicit color interpretation".into(),
            ));
        }

        let pf = desc.layout().order();
        let strip_padding = desc.layout().sample() == SampleType::U8
            && matches!(pf, ChannelOrder::Rgbx | ChannelOrder::Bgrx);
        let layout = if strip_padding {
            PixelLayout::Rgb8
        } else {
            pixel_layout(desc)?
        };

        if self.pixel_data.is_empty() {
            if let Some(ref limits) = self.encoder.limits {
                limits.check_dimensions(w, h).map_err(codec_error)?;
            }
        } else if w != self.width || h != self.height {
            return Err(invalid(
                "animation frame dimensions must match first frame".into(),
            ));
        } else if self.layout != Some(layout) {
            return Err(invalid(
                "animation frame pixel layout must match first frame".into(),
            ));
        } else if self.first_format.as_ref() != Some(desc)
            || self.first_origin.as_ref() != pixels.origin()
            || self.first_hdr != pixels.hdr()
        {
            return Err(invalid(
                "animation frames must share precision and color interpretation".into(),
            ));
        }

        let count = u32::try_from(self.frames.len())
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("animation frame count overflow".into()))?;
        if let Some(ref limits) = self.encoder.limits {
            limits.check_frames(count).map_err(codec_error)?;
            limits
                .check_total_pixels(
                    u64::from(w)
                        .saturating_mul(u64::from(h))
                        .saturating_mul(u64::from(count)),
                )
                .map_err(codec_error)?;
            let total_ticks: u128 = self
                .frames
                .iter()
                .map(|&v| u128::from(v) * u128::from(previous_factor))
                .sum::<u128>()
                + u128::from(ticks);
            let total_ms =
                (total_ticks * u128::from(clock_den) * 1000).div_ceil(u128::from(clock_num));
            limits
                .check_animation_ms(u64::try_from(total_ms).unwrap_or(u64::MAX))
                .map_err(codec_error)?;
        }

        let frame_bytes = u64::from(w)
            .checked_mul(u64::from(h))
            .and_then(|px| px.checked_mul(layout.bytes_per_pixel() as u64))
            .ok_or_else(|| invalid("animation size overflow".into()))?;
        let accumulated_bytes = self
            .accumulated_bytes
            .checked_add(frame_bytes)
            .ok_or_else(|| invalid("animation size overflow".into()))?;
        zencodec::ResourceLimits::none()
            .with_max_memory(self.encoder.memory_cap())
            .check_memory(accumulated_bytes)
            .map_err(codec_error)?;

        if self.pixel_data.is_empty() {
            prepare_pixel_metadata(
                layout,
                desc.color(),
                pixels.origin(),
                self.encoder.metadata.as_ref(),
                pixels.hdr(),
                self.encoder.policy,
            )?;
        }

        let frame_bytes_usize =
            usize::try_from(frame_bytes).map_err(|_| invalid("frame byte size overflow".into()))?;
        let mut frame_data = Vec::new();
        frame_data
            .try_reserve_exact(frame_bytes_usize)
            .map_err(|error| CodecError::of(at!(EncodeError::Oom(error))))?;
        for y in 0..h {
            check_stop()?;
            let row = pixels.row(y);
            if strip_padding {
                if matches!(pf, ChannelOrder::Rgbx) {
                    for px in row.as_chunks::<4>().0 {
                        frame_data.extend_from_slice(&px[..3]);
                    }
                } else {
                    for px in row.as_chunks::<4>().0 {
                        frame_data.extend_from_slice(&[px[2], px[1], px[0]]);
                    }
                }
            } else {
                frame_data.extend_from_slice(row);
            }
        }
        self.frames
            .try_reserve(1)
            .map_err(|error| CodecError::of(at!(EncodeError::Oom(error))))?;
        self.pixel_data
            .try_reserve(1)
            .map_err(|error| CodecError::of(at!(EncodeError::Oom(error))))?;

        self.accumulated_bytes = accumulated_bytes;
        self.width = w;
        self.height = h;
        if self.layout.is_none() {
            self.layout = Some(layout);
            self.first_format = Some(desc.clone());
            self.first_origin = pixels.origin().cloned();
            self.first_hdr = pixels.hdr();
        }
        for previous in &mut self.frames {
            *previous *= previous_factor;
        }
        self.pixel_data.push(frame_data);
        self.frames.push(ticks);
        self.tps_numerator = clock_num;
        self.tps_denominator = clock_den;
        Ok(())
    }
}

impl zencodec::encode::AnimationFrameEncoder for JxlAnimationFrameEncoder {
    type Error = CodecFailure;

    fn reject(op: UnsupportedOperation) -> CodecFailure {
        unsupported(op)
    }

    fn begin(
        &mut self,
        width: u32,
        height: u32,
        format: PixelFormat,
        frame_count: Option<u32>,
    ) -> Result<zencodec::encode::AnimationOutputTiming, Self::Error> {
        if let Some(pulse) = &self.encoder.pulse {
            pulse.check().map_err(stop_error)?;
        }
        if self.declaration.is_some() || !self.frames.is_empty() {
            return Err(invalid_state("animation already started".into()));
        }
        if width == 0 || height == 0 || frame_count == Some(0) {
            return Err(invalid("empty animation".into()));
        }
        if format.layout().sample() != SampleType::U8
            || !matches!(
                format.layout().order(),
                ChannelOrder::Rgbx | ChannelOrder::Bgrx
            )
        {
            pixel_layout(&format)?;
        }
        if let Some(limits) = &self.encoder.limits {
            limits
                .check_dimensions(width, height)
                .and_then(|()| limits.check_frames(frame_count.unwrap_or(1)))
                .map_err(codec_error)?;
        }
        self.declaration = Some((width, height, format, frame_count));
        Ok(zencodec::encode::AnimationOutputTiming::AT_FINISH)
    }

    fn push_frame(
        &mut self,
        pixels: PixelView<'_>,
        duration: zencodec::animation::FrameDuration,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<zencodec::animation::FrameDuration, Self::Error> {
        let mut timing = self.timing.clone();
        let encoded = timing
            .quantize(duration)
            .map_err(|_| Self::reject(UnsupportedOperation::AnimationTiming))?;
        self.push_frame_exact(pixels, encoded, pulse)?;
        self.timing = timing;
        Ok(encoded)
    }

    fn push_frame_exact(
        &mut self,
        pixels: PixelView<'_>,
        duration: zencodec::animation::FrameDuration,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<(), Self::Error> {
        let plan = self
            .plan_clock(duration)
            .ok_or_else(|| Self::reject(UnsupportedOperation::AnimationTiming))?;
        self.push_frame_planned(pixels, plan, pulse)
    }

    fn finish(self, pulse: Option<&dyn zencodec::Pulse>) -> Result<EncodeOutput, CodecFailure> {
        let combined;
        let source = match (self.encoder.pulse.as_ref(), pulse) {
            (Some(retained), Some(step)) => {
                combined = WithStop::borrowed(step, retained);
                &combined as &dyn zencodec::Pulse
            }
            (Some(retained), None) => retained.as_pulse(),
            (None, Some(step)) => step,
            (None, None) => &zencodec::NoPulse,
        };
        source.check().map_err(stop_error)?;
        if let Some((_, _, _, Some(count))) = &self.declaration
            && self.frames.len() != *count as usize
        {
            return Err(invalid(
                "animation frame count differs from the declaration".into(),
            ));
        }

        // Calling `finish()` before any frames were pushed is an
        // out-of-sequence call, not a bad parameter value.
        let layout = self
            .layout
            .ok_or_else(|| invalid_state("no frames pushed".into()))?;

        let animation = AnimationParams {
            tps_numerator: self.tps_numerator,
            tps_denominator: self.tps_denominator,
            num_loops: self.loop_count.unwrap_or(0),
            ..AnimationParams::default()
        };

        let mut anim_frames = Vec::new();
        anim_frames
            .try_reserve_exact(self.frames.len())
            .map_err(|error| CodecError::of(at!(EncodeError::Oom(error))))?;
        anim_frames.extend(
            self.pixel_data
                .iter()
                .zip(&self.frames)
                .map(|(data, &duration)| AnimationFrame::new(data, duration)),
        );

        let total_pixels = (u64::from(self.width) * u64::from(self.height))
            .saturating_mul(self.frames.len() as u64);
        let mode = self.encoder.mode(total_pixels);
        let limits = self.encoder.native_limits_retaining(self.accumulated_bytes);
        let color = self
            .first_format
            .as_ref()
            .expect("accepted frames have a pixel format")
            .color();
        let prepared = prepare_pixel_metadata(
            layout,
            color,
            self.first_origin.as_ref(),
            self.encoder.metadata.as_ref(),
            self.first_hdr.clone(),
            self.encoder.policy,
        )?;
        let metadata = prepared.metadata();
        let mut stages = Stages::new(
            source,
            &[
                PhaseSpec::new("Encode animation", 9, Total::Exact(1)),
                PhaseSpec::new("Output", 1, Total::Exact(1)),
            ],
        );
        let stopped =
            |error: &CodecFailure| matches!(error.error().category(), ErrorCategory::Stopped(_));
        let encoded = stages.run_classified(stopped, |stage| {
            let native_stop = crate::api::RequestStop::new(stage);
            let mut request = mode
                .request(self.width, self.height, layout)
                .with_limits(&limits)
                .with_metadata(&metadata)
                .with_stop(&native_stop);
            if let Some(color) = prepared.color_encoding() {
                request = request.with_color_encoding(color.clone());
            }
            let bytes = request
                .encode_animation_job(&animation, &anim_frames)
                .map_err(|error| native_error(&native_stop, error))?;
            stage.advance(1);
            Ok(bytes)
        })?;
        stages.run_classified(stopped, |stage| {
            stage.check().map_err(stop_error)?;
            let output = self.encoder.finish_output(encoded)?;
            stage.check().map_err(stop_error)?;
            stage.advance(1);
            Ok(output)
        })
    }
}

fn invalid_state(message: String) -> CodecFailure {
    at!(CodecError::from_parts(
        Some("jxl-encoder"),
        ErrorCategory::Request(RequestError::Invalid(InvalidKind::State)),
        Box::new(EncodeError::InvalidInput { message }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LosslessConfig, LossyConfig, codec::JxlEncoderConfig};
    use zencodec::ResourceLimits;
    use zencodec::animation::FrameDuration;
    use zencodec::encode::{AnimationFrameEncoder, Effort, EncodeJob, EncoderConfig};

    #[test]
    fn exact_mixed_clock_and_loop_count_match_the_native_request() {
        let a = [19, 20, 200].repeat(4);
        let b = [250, 90, 13].repeat(4);
        let format = PixelFormat::RGB8_SRGB;
        let config = LosslessConfig::new().with_threads(1);
        let mut job = JxlEncoderConfig::from(config.clone())
            .job()
            .with_loop_count(Some(3))
            .animation_frame_encoder()
            .unwrap();
        job.begin(2, 2, format.clone(), Some(2)).unwrap();
        let view = |data| PixelView::new(data, 2, 2, 6, &format).unwrap();
        job.push_frame_exact(view(&a), FrameDuration::new(1, 30).unwrap(), None)
            .unwrap();
        assert!(
            job.push_frame_exact(view(&b), FrameDuration::from_millis(0), None)
                .is_err()
        );
        job.push_frame_exact(view(&b), FrameDuration::new(1, 24).unwrap(), None)
            .unwrap();
        let output = job.finish(None).unwrap();
        let expected = config
            .encode_request(2, 2, PixelLayout::Rgb8)
            .encode_animation(
                &AnimationParams {
                    tps_numerator: 120,
                    tps_denominator: 1,
                    num_loops: 3,
                    ..AnimationParams::default()
                },
                &[AnimationFrame::new(&a, 4), AnimationFrame::new(&b, 5)],
            )
            .unwrap();
        assert_eq!(output.data(), expected);
    }

    #[test]
    fn adaptive_animation_replays_fixed_effort_and_charges_all_frames() {
        let dims = (160, 120);
        let format = PixelFormat::RGB8_SRGB;
        let source = [17, 63, 222].repeat(dims.0 as usize * dims.1 as usize);
        let native = LossyConfig::new(1.0).with_threads(1);
        let config = JxlEncoderConfig::from(native.clone());
        let adaptive = Effort::Adaptive(0.8);
        let pixels = u64::from(dims.0 * dims.1 * 7);
        let effort = crate::codec::resolve_effort(EncodeMode::Lossy, adaptive, pixels).unwrap();
        let bytes = native
            .with_effort(effort)
            .encode_request(dims.0, dims.1, PixelLayout::Rgb8)
            .resolve()
            .unwrap()
            .admission()
            .estimated_peak_bytes();
        let cap = bytes + source.len() as u64 * 7;
        let run = |effort, cap| {
            let mut job = config
                .clone()
                .try_with_effort(effort)
                .unwrap()
                .job()
                .with_limits(ResourceLimits::none().with_max_memory(cap))
                .animation_frame_encoder()
                .unwrap();
            job.begin(dims.0, dims.1, format.clone(), Some(7)).unwrap();
            for _ in 0..7 {
                let view =
                    PixelView::new(&source, dims.0, dims.1, dims.0 as usize * 3, &format).unwrap();
                job.push_frame_exact(view, FrameDuration::from_millis(20), None)
                    .unwrap();
            }
            job.finish(None)
        };
        let error = run(adaptive, cap - 1).unwrap_err();
        assert!(matches!(
            error.error().category(),
            ErrorCategory::Resource(_)
        ));
        assert_eq!(
            run(adaptive, cap).unwrap().data(),
            run(Effort::CodecSpecific(i32::from(effort)), cap)
                .unwrap()
                .data(),
        );
    }
}
