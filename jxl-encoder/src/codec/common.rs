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
