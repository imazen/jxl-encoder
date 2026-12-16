// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use core::sync::atomic::{AtomicU8, Ordering};

use super::{ConfigRef, EncodeError, EncodeRequest, EncodeResult, PixelLayout, Result, Stop, at};

const FINISH_SOON: u8 = 1;
const CANCEL: u8 = 2;

/// Signals for one adaptive lossy still encode. Share this by reference or
/// in an `Arc` with the thread that requests an early finish or cancellation.
///
/// Requests are monotonic. Cancellation prevails over a finish request until
/// the encoder checks the signal before returning the complete result.
#[derive(Debug, Default)]
pub struct AdaptiveControl {
    signal: AtomicU8,
}

impl AdaptiveControl {
    /// Start with neither signal requested.
    pub const fn new() -> Self {
        Self {
            signal: AtomicU8::new(0),
        }
    }

    /// Stop optional work at the next safe checkpoint. The baseline still
    /// runs if the encoder has yet to produce a viable result.
    pub fn finish_soon(&self) {
        self.signal.fetch_max(FINISH_SOON, Ordering::AcqRel);
    }

    /// Request the ordinary [`EncodeError::Cancelled`] result.
    pub fn cancel(&self) {
        self.signal.store(CANCEL, Ordering::Release);
    }

    fn check(&self) -> core::result::Result<(), enough::StopReason> {
        if self.signal.load(Ordering::Acquire) == CANCEL {
            Err(enough::StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Per-encode settings for [`EncodeRequest::encode_adaptive`].
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveOptions<'a> {
    control: &'a AdaptiveControl,
}

impl<'a> AdaptiveOptions<'a> {
    /// Attach the control for this job.
    pub const fn new(control: &'a AdaptiveControl) -> Self {
        Self { control }
    }
}

struct AdaptiveStop<'a> {
    control: &'a AdaptiveControl,
    external: Option<&'a dyn Stop>,
}

impl Stop for AdaptiveStop<'_> {
    fn check(&self) -> core::result::Result<(), enough::StopReason> {
        if let Some(external) = self.external {
            external.check()?;
        }
        self.control.check()
    }
}

impl EncodeRequest<'_> {
    /// Encode a controlled opaque sRGB8 lossy still using the request's
    /// configured effort for the baseline. Returns a complete JXL file.
    ///
    /// A finish request allows mandatory work to complete. Both the control
    /// and an optional [`Self::with_stop`] token can cancel the encode. Source
    /// rows, limits and container metadata follow the ordinary still request.
    #[track_caller]
    pub fn encode_adaptive(
        self,
        pixels: &[u8],
        options: AdaptiveOptions<'_>,
    ) -> Result<EncodeResult> {
        let control = options.control;
        control.check().map_err(|_| at!(EncodeError::Cancelled))?;
        if !matches!(self.config, ConfigRef::Lossy(_))
            || !matches!(self.layout, PixelLayout::Rgb8)
            || !self.extra_channels.is_empty()
            || self.source_gamma.is_some()
            || self.color_encoding.as_ref().is_some_and(|ce| !ce.is_srgb())
            || self.metadata.is_some_and(|meta| meta.icc_profile.is_some())
        {
            return Err(at!(EncodeError::InvalidConfig {
                message: "adaptive encoding requires opaque sRGB8 lossy still input".into(),
            }));
        }
        let stop = AdaptiveStop {
            control,
            external: self.stop,
        };
        let result = self.with_stop(&stop).encode_with_stats(pixels);
        control.check().map_err(|_| at!(EncodeError::Cancelled))?;
        result
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::{ContainerMode, LosslessConfig, LossyConfig};

    #[test]
    fn finish_before_baseline_returns_the_complete_ordinary_file() {
        let config = LossyConfig::new(1.0)
            .with_effort(3)
            .with_container_mode(ContainerMode::Always);
        let pixels = [127; 11 * 9 * 3];
        let request = || config.encode_request(11, 9, PixelLayout::Rgb8);
        let expected = request().encode(&pixels).unwrap();
        let control = AdaptiveControl::new();
        control.finish_soon();
        let actual = request()
            .encode_adaptive(&pixels, AdaptiveOptions::new(&control))
            .unwrap();
        assert_eq!(actual.data().unwrap(), expected);
        for decode in [
            crate::test_helpers::decode_with_jxl_rs,
            crate::test_helpers::decode_with_djxl,
        ] {
            let image = decode(actual.data().unwrap()).unwrap();
            assert_eq!((image.width, image.height), (11, 9));
        }
    }

    #[test]
    fn cancellation_wins_over_concurrent_finish() {
        let control = AdaptiveControl::new();
        std::thread::scope(|scope| {
            scope.spawn(|| control.finish_soon());
            scope.spawn(|| control.cancel());
        });
        control.finish_soon();
        let err = LossyConfig::new(1.0)
            .encode_request(1, 1, PixelLayout::Rgb8)
            .encode_adaptive(&[0; 3], AdaptiveOptions::new(&control))
            .unwrap_err();
        assert!(matches!(err.error(), EncodeError::Cancelled));
    }

    #[test]
    fn controlled_entry_checks_ordinary_stop_and_input_scope() {
        let request = LossyConfig::new(1.0);
        let control = AdaptiveControl::new();
        struct Stopped;
        impl Stop for Stopped {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                Err(enough::StopReason::Cancelled)
            }
        }
        let err = request
            .encode_request(1, 1, PixelLayout::Rgb8)
            .with_stop(&Stopped)
            .encode_adaptive(&[0; 3], AdaptiveOptions::new(&control))
            .unwrap_err();
        assert!(matches!(err.error(), EncodeError::Cancelled));

        let err = LosslessConfig::new()
            .encode_request(1, 1, PixelLayout::Rgb8)
            .encode_adaptive(&[0; 3], AdaptiveOptions::new(&control))
            .unwrap_err();
        assert!(matches!(err.error(), EncodeError::InvalidConfig { .. }));
    }
}
