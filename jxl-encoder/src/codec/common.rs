// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use crate::{At, EncodeError, at};
use alloc::string::String;
use zencodec::encode::EncodeCapabilities;
use zencodec::errors::{
    CategorizedError, ErrorCategory, ImageError, InvalidKind, LimitKind, RequestError,
    ResourceError,
};
use zencodec::{LimitExceeded, UnsupportedOperation};

/// A native JPEG XL job failure before conversion to a generic codec envelope.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum JxlJobError {
    /// An error from resource admission or the native encoder.
    #[error(transparent)]
    Native(#[from] EncodeError),
    /// The job's input or declaration is invalid.
    #[error("{0}")]
    InvalidInput(String),
    /// The job was called out of sequence.
    #[error("{0}")]
    InvalidState(String),
    /// A shared resource limit was exceeded.
    #[error(transparent)]
    Limit(#[from] LimitExceeded),
    /// An unsupported job operation or input interpretation.
    #[error(transparent)]
    Unsupported(#[from] UnsupportedOperation),
    /// Cancellation or timeout reported by the job's stop policy.
    #[error("{0}")]
    Stopped(enough::StopReason),
    /// The shared pixel buffer could not be allocated or read.
    #[error(transparent)]
    Buffer(#[from] zenpixels::BufferError),
}

impl JxlJobError {
    /// The classification used by the generic codec interface.
    pub fn category(&self) -> ErrorCategory {
        match self {
            Self::Native(error) => error.category(),
            Self::InvalidInput(_) => {
                ErrorCategory::Request(RequestError::Invalid(InvalidKind::Parameters))
            }
            Self::InvalidState(_) => {
                ErrorCategory::Request(RequestError::Invalid(InvalidKind::State))
            }
            Self::Limit(error) => error.category(),
            Self::Unsupported(operation) => operation.category(),
            Self::Stopped(reason) => reason.category(),
            Self::Buffer(zenpixels::BufferError::AllocationFailed) => {
                ErrorCategory::Resource(ResourceError::OutOfMemory)
            }
            Self::Buffer(_) => {
                ErrorCategory::Request(RequestError::Invalid(InvalidKind::Parameters))
            }
        }
    }
}

impl CategorizedError for JxlJobError {
    fn codec_name(&self) -> Option<&'static str> {
        Some("jxl-encoder")
    }

    fn category(&self) -> ErrorCategory {
        self.category()
    }
}

pub(super) type CodecFailure = At<JxlJobError>;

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
pub(super) fn codec_error(error: impl Into<JxlJobError>) -> CodecFailure {
    at!(error.into())
}

#[track_caller]
pub(super) fn unsupported(op: UnsupportedOperation) -> CodecFailure {
    codec_error(op)
}

#[track_caller]
pub(super) fn stop_error(reason: enough::StopReason) -> CodecFailure {
    at!(JxlJobError::Stopped(reason))
}

pub(super) fn metadata_envelope(error: CodecFailure) -> At<zencodec::CodecError> {
    error.map_error(|error| match error {
        JxlJobError::InvalidInput(message) => {
            zencodec::CodecError::from_native(EncodeError::InvalidInput { message })
        }
        JxlJobError::Unsupported(op) => zencodec::CodecError::from_parts(
            Some("jxl-encoder"),
            op.category(),
            alloc::boxed::Box::new(op),
        ),
        other => zencodec::CodecError::from_native(other),
    })
}

pub(super) fn native_error(
    stop: &crate::api::RequestStop<'_>,
    error: At<EncodeError>,
) -> CodecFailure {
    error.map_error(|error| {
        if matches!(error, EncodeError::Cancelled)
            && let Some(reason) = stop.reason()
        {
            return JxlJobError::Stopped(reason);
        }
        JxlJobError::Native(error)
    })
}

#[track_caller]
pub(super) fn invalid(message: String) -> CodecFailure {
    at!(JxlJobError::InvalidInput(message))
}

#[track_caller]
pub(super) fn invalid_state(message: String) -> CodecFailure {
    at!(JxlJobError::InvalidState(message))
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

    #[test]
    fn job_failures_keep_owned_validation_native_and_resource_causes() {
        use zencodec::encode::EncodeDeclaration;
        use zencodec::{LimitExceeded, ResourceLimits};

        let format = PixelFormat::RGB8_SRGB;
        let config = crate::codec::JxlEncoderConfig::new();
        let row_error = config
            .clone()
            .job()
            .row_encoder(&EncodeDeclaration::new(0, 2, format.clone()))
            .err()
            .unwrap();
        assert!(matches!(row_error.error(), JxlJobError::InvalidInput(_)));

        use zencodec::encode::RowEncoder;
        let empty = config
            .clone()
            .job()
            .row_encoder(&EncodeDeclaration::new(1, 1, format.clone()))
            .unwrap();
        assert!(matches!(
            empty.finish().unwrap_err().error(),
            JxlJobError::InvalidState(_)
        ));

        let view = PixelView::new(&[1, 2, 3], 1, 1, 3, &format).unwrap();
        let limit_error = config
            .clone()
            .job()
            .with_limits(ResourceLimits::none().with_max_output(0))
            .encode(view.clone())
            .unwrap_err();
        assert!(matches!(
            limit_error.error(),
            JxlJobError::Limit(LimitExceeded::OutputSize { max: 0, .. })
        ));

        let invalid = crate::codec::JxlEncoderConfig::from(crate::LossyConfig::new(26.0))
            .job()
            .encode(view)
            .unwrap_err();
        let native = invalid.map_error(|error| match error {
            JxlJobError::Native(error) => error,
            other => panic!("expected an owned encoder cause, got {other:?}"),
        });
        assert!(matches!(
            native.error(),
            EncodeError::InvalidInput { .. } | EncodeError::InvalidConfig { .. }
        ));
    }
}
