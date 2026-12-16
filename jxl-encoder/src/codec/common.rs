// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use crate::{At, EncodeError, at};
use alloc::{boxed::Box, string::String};
use zencodec::encode::EncodeCapabilities;
use zencodec::errors::LimitKind;
use zencodec::errors::{
    CategorizedError, ErrorCategory, ImageError, InvalidKind, RequestError, ResourceError,
};
use zencodec::{CodecError, UnsupportedOperation};

pub(super) type CodecFailure = At<CodecError>;

pub(super) static JXL_ENCODE_CAPS: EncodeCapabilities = EncodeCapabilities::new()
    .with_lossy(true)
    .with_lossless(true)
    .with_hdr(true)
    .with_native_gray(true)
    .with_native_alpha(true)
    .with_native_16bit(true)
    .with_native_f32(true)
    .with_push_rows(true)
    .with_animation(true)
    .with_animation_timing(true)
    .with_effort_range(1, 10)
    .with_quality_range(0.0, 100.0)
    .with_icc(true)
    .with_exif(true)
    .with_xmp(true)
    .with_cicp(true)
    .with_cicp_is_valid_carrier(true)
    .with_cicp_safe_sole_carrier(true)
    .with_enforces_max_pixels(true);

#[track_caller]
pub(super) fn codec_error<E: CategorizedError + core::error::Error + Send + Sync + 'static>(
    error: E,
) -> CodecFailure {
    at!(CodecError::from_parts(
        Some("jxl-encoder"),
        error.category(),
        Box::new(error)
    ))
}

#[track_caller]
pub(super) fn unsupported(op: UnsupportedOperation) -> CodecFailure {
    codec_error(op)
}

#[track_caller]
pub(super) fn stop_error(reason: enough::StopReason) -> CodecFailure {
    at!(CodecError::new(Some("jxl-encoder"), reason.into()))
}

pub(super) fn native_error(
    stop: &crate::api::RequestStop<'_>,
    error: At<EncodeError>,
) -> CodecFailure {
    if matches!(error.error(), EncodeError::Cancelled)
        && let Some(reason) = stop.reason()
    {
        return error.map_error(|native| {
            CodecError::from_parts(Some("jxl-encoder"), reason.into(), Box::new(native))
        });
    }
    CodecError::of(error)
}

#[track_caller]
pub(super) fn invalid(message: String) -> CodecFailure {
    CodecError::of(at!(EncodeError::InvalidInput { message }))
}

impl CategorizedError for EncodeError {
    fn codec_name(&self) -> Option<&'static str> {
        Some("jxl-encoder")
    }

    fn category(&self) -> ErrorCategory {
        match self {
            Self::InvalidInput { .. } | Self::InvalidConfig { .. } => {
                ErrorCategory::Request(RequestError::Invalid(InvalidKind::Parameters))
            }
            Self::UnsupportedPixelLayout(_) => UnsupportedOperation::PixelFormat.category(),
            Self::LimitExceeded { .. } => {
                ErrorCategory::Resource(ResourceError::Limits(LimitKind::Memory))
            }
            Self::Oom(_) => ErrorCategory::Resource(ResourceError::OutOfMemory),
            Self::Cancelled => enough::StopReason::Cancelled.category(),
            Self::JpegParse { .. } => ErrorCategory::Image(ImageError::Malformed),
            #[cfg(feature = "std")]
            Self::Io(_) => ErrorCategory::Io(zencodec::errors::CodecIoKind::opaque()),
            Self::Internal { .. } => {
                ErrorCategory::Internal(zencodec::errors::InternalKind::Dependency)
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use zencodec::encode::{EncodeJob, EncoderConfig};
    use zencodec::how_far::{Child, Execution, PhaseSpec, PlanError, Pulse, Report};
    use zenpixels::{PixelFormat, PixelView};

    struct Deadline(AtomicUsize);

    impl crate::Stop for Deadline {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.fetch_add(1, Ordering::Relaxed) == 1 {
                return Err(enough::StopReason::TimedOut);
            }
            Ok(())
        }
    }

    impl Report for Deadline {
        fn advance(&self, _: u64) {}
    }

    impl Pulse for Deadline {
        fn split(
            &self,
            _: Execution,
            _: &[PhaseSpec<'_>],
        ) -> Result<alloc::vec::Vec<Child<'_>>, PlanError> {
            Err(PlanError::Unsupported)
        }
    }

    #[test]
    fn native_codec_admission_preserves_a_one_poll_timeout() {
        let format = PixelFormat::RGB8_SRGB;
        let pixels = PixelView::new(&[1, 2, 3], 1, 1, 3, &format).unwrap();
        let error = crate::codec::JxlEncoderConfig::new()
            .job()
            .with_pulse(zencodec::SharedPulse::new(Deadline(AtomicUsize::new(0))))
            .encode(pixels)
            .unwrap_err();
        assert_eq!(
            error.error().category(),
            ErrorCategory::Stopped(enough::StopReason::TimedOut)
        );
    }

    #[test]
    fn animation_native_execution_preserves_a_one_poll_timeout() {
        use zencodec::animation::FrameDuration;
        use zencodec::encode::AnimationFrameEncoder;

        let format = PixelFormat::RGB8_SRGB;
        let pixels = PixelView::new(&[1, 2, 3], 1, 1, 3, &format).unwrap();
        let mut animation = crate::codec::JxlEncoderConfig::new()
            .job()
            .animation_frame_encoder()
            .unwrap();
        animation
            .push_frame_exact(pixels, FrameDuration::from_millis(20), None)
            .unwrap();
        let deadline = Deadline(AtomicUsize::new(0));
        let error = animation.finish(Some(&deadline)).unwrap_err();
        assert_eq!(
            error.error().category(),
            ErrorCategory::Stopped(enough::StopReason::TimedOut)
        );
    }
}
