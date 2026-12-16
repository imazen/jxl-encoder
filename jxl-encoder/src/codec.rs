// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Native JPEG XL operating-point helpers for the optional zencodec integration.

use zencodec::ThreadingPolicy;
use zencodec::encode::{Effort, EffortError};
use zencodec::estimate::{
    ComputeEnvironment, ImageCharacteristics, ResourceEstimate, ThreadingInformation,
};

use crate::EncodeMode;
mod animation;
mod color;
mod common;
mod fingerprint;
mod job;
mod operating;
mod rows;

pub use animation::JxlAnimationFrameEncoder;
pub use color::PreparedPixelMetadata;
use color::{native_pixel_layout, prepare_native_pixel_metadata};
pub use common::JxlJobError;
use common::codec_error;
use common::{CodecFailure, JXL_ENCODE_CAPS, invalid, unsupported};
pub use job::{JxlEncodeJob, JxlEncoderConfig};
pub use operating::JxlCustomParams;
pub use rows::JxlRowEncoder;

/// Map a shared pixel descriptor to a native JPEG XL pixel layout.
pub fn pixel_layout(
    desc: &zenpixels::PixelFormat,
) -> Result<crate::PixelLayout, crate::At<zencodec::CodecError>> {
    color::native_pixel_layout(desc).map_err(common::metadata_envelope)
}

/// Prepare color and caller metadata for use with a native JPEG XL request.
pub fn prepare_pixel_metadata<'a>(
    layout: crate::PixelLayout,
    color: &zenpixels::ColorSpace,
    origin: Option<&zenpixels::ColorOrigin>,
    metadata: Option<&'a zencodec::Metadata>,
    hdr: zenpixels::HdrMetadata,
    policy: zencodec::encode::EncodePolicy,
) -> Result<PreparedPixelMetadata<'a>, crate::At<zencodec::CodecError>> {
    color::prepare_native_pixel_metadata(layout, color, origin, metadata, hdr, policy)
        .map_err(common::metadata_envelope)
}

const PRACTICAL: [i32; 2] = [1, 10];
const ARCHIVAL: f32 = 1.5;

fn max_effort(mode: EncodeMode) -> i32 {
    match mode {
        EncodeMode::Lossless => 12,
        EncodeMode::Lossy if cfg!(feature = "butteraugli-loop") => 13,
        EncodeMode::Lossy => 12,
    }
}

/// Resolve a checked generic effort request for a JPEG XL workload.
///
/// For animation, pass the full-canvas pixel count multiplied by the number
/// of frames. Adaptive effort scales with that workload. Work budgets require
/// a separate control protocol.
pub fn resolve_effort(mode: EncodeMode, effort: Effort, pixels: u64) -> Result<u8, EffortError> {
    effort.validate()?;
    let level = match effort {
        Effort::Fixed(level) if level <= ARCHIVAL => level,
        Effort::Adaptive(base) if base <= 1.0 => Effort::adaptive_level_for_pixels(base, pixels),
        Effort::CodecSpecific(native) if (1..=max_effort(mode)).contains(&native) => {
            return Ok(native as u8);
        }
        _ => return Err(EffortError::Unsupported),
    };
    let native = if level > 1.0 {
        Effort::map_level_to_range((level - 1.0) / (ARCHIVAL - 1.0), [10, max_effort(mode)])
    } else {
        Effort::map_level_to_range(level, PRACTICAL)
    };
    Ok(native as u8)
}

/// Estimate encoding cost for one still or a fully retained animation.
///
/// This is a template preview. Native preflight resolves the memory cap, the
/// effective pool width and the sectioned-tree estimate when input is bound.
/// An animation preview includes all retained raw frames ahead of native work.
pub fn estimate_resources(
    mode: EncodeMode,
    effort: u8,
    image: &ImageCharacteristics,
    compute: &ComputeEnvironment,
    policy: ThreadingPolicy,
) -> ResourceEstimate {
    let input = image.pixel_format().layout();
    let lossless = mode == EncodeMode::Lossless;
    let Some(estimate) = crate::heuristics::estimate_encode(
        image.width(),
        image.height(),
        input.bytes_per_pixel() as u8,
        input.order().has_alpha_slot(),
        lossless,
        effort,
    ) else {
        return ResourceEstimate::conservative(image);
    };
    let frames = u64::from(image.frame_count());
    let retained = if frames > 1 {
        image.uncompressed_frame_bytes().saturating_mul(frames)
    } else {
        0
    };
    let threading = if cfg!(feature = "parallel") && policy.is_parallel() {
        ThreadingInformation::parallel(
            crate::heuristics::encode_threading_info(lossless, effort).max_useful_threads,
        )
    } else {
        ThreadingInformation::SERIAL
    };
    ResourceEstimate::new(
        estimate.peak_memory_bytes.saturating_add(retained),
        (estimate.time_ms as u64).saturating_mul(frames),
    )
    .with_peak_memory_bytes_max(estimate.peak_memory_bytes_max.saturating_add(retained))
    .with_threading(threading)
    .at_cores(compute.cores())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::PixelFormat;

    #[test]
    fn effort_preserves_bounds_and_adaptive_replay() {
        let mode = EncodeMode::Lossless;
        assert_eq!(
            resolve_effort(mode, Effort::Adaptive(0.1), 160 * 120),
            Ok(8)
        );
        assert_eq!(
            resolve_effort(mode, Effort::Adaptive(0.1), 640 * 480),
            Ok(4)
        );
        assert_eq!(
            resolve_effort(mode, Effort::Adaptive(0.1), 160 * 120 * 7),
            Ok(5)
        );
        assert_eq!(resolve_effort(mode, Effort::Fixed(1.5), 160 * 120), Ok(12));
        assert!(resolve_effort(mode, Effort::CodecSpecific(13), 160 * 120).is_err());
    }

    #[test]
    fn preview_counts_retained_frames_and_models_available_workers() {
        let still = ImageCharacteristics::new(160, 120, PixelFormat::RGB8_SRGB);
        let animation = still.clone().with_frame_count(7);
        let compute = ComputeEnvironment::conservative().with_cores(4);
        let estimate = |image: &ImageCharacteristics, policy| {
            estimate_resources(EncodeMode::Lossless, 5, image, &compute, policy)
        };
        let one = estimate(&still, ThreadingPolicy::Sequential);
        let seven = estimate(&animation, ThreadingPolicy::Sequential);
        assert_eq!(one.peak_memory_bytes_est(), Some(18_601_216));
        assert_eq!(seven.peak_memory_bytes_est(), Some(19_004_416));
        assert_eq!(seven.wall_ms(), one.wall_ms().map(|wall| wall * 7));
        let parallel = estimate(&still, ThreadingPolicy::Parallel);
        if cfg!(feature = "parallel") {
            assert!(parallel.wall_ms().unwrap() < one.wall_ms().unwrap());
        } else {
            assert_eq!(parallel.wall_ms(), one.wall_ms());
        }
    }
}
