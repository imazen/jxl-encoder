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
    max_effort: Option<u8>,
}

impl<'a> AdaptiveOptions<'a> {
    /// Attach the control for this job.
    pub const fn new(control: &'a AdaptiveControl) -> Self {
        Self {
            control,
            max_effort: None,
        }
    }

    /// Set the upper effort bound (1–12). The request's configured effort
    /// supplies the lower bound. Each additional effort level allows one
    /// entropy trial, limited to the available refinements. An equal bound
    /// runs the baseline only.
    pub const fn with_max_effort(mut self, max_effort: u8) -> Self {
        self.max_effort = Some(max_effort);
        self
    }
}

/// Work performed by an adaptive lossy still encode.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct AdaptiveStats {
    baseline_effort: u8,
    trials_started: u8,
    trials_completed: u8,
    trials_accepted: u8,
}

impl AdaptiveStats {
    /// Effort used for the ordinary encoder's pixel and coefficient decisions.
    pub const fn baseline_effort(&self) -> u8 {
        self.baseline_effort
    }
    /// Number of speculative trials started.
    pub const fn trials_started(&self) -> u8 {
        self.trials_started
    }
    /// Number of trials evaluated to completion.
    pub const fn trials_completed(&self) -> u8 {
        self.trials_completed
    }
    /// Number of completed trials that made the stream smaller.
    pub const fn trials_accepted(&self) -> u8 {
        self.trials_accepted
    }
}

pub(crate) struct AdaptiveRun<'a> {
    control: &'a AdaptiveControl,
    max_trials: u8,
    started: AtomicU8,
    completed: AtomicU8,
    accepted: AtomicU8,
}

impl AdaptiveRun<'_> {
    pub(crate) fn finishing(&self) -> bool {
        self.control.signal.load(Ordering::Acquire) != 0
    }
    pub(crate) fn can_trial(&self) -> bool {
        self.started.load(Ordering::Relaxed) < self.max_trials && !self.finishing()
    }
    pub(crate) fn start_trial(&self) {
        self.started.fetch_add(1, Ordering::Relaxed);
    }
    pub(crate) fn complete_trial(&self, accepted: bool) {
        self.completed.fetch_add(1, Ordering::Relaxed);
        self.accepted
            .fetch_add(u8::from(accepted), Ordering::Relaxed);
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
    /// configured effort for the baseline. When a larger upper effort is
    /// requested, eligible one-pass ANS VarDCT frames can try alternative
    /// entropy codes for the same coefficients. A candidate must reduce the
    /// serialized size while retaining exactly the baseline's decoded pixels.
    /// Returns a complete JXL file.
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
        let ConfigRef::Lossy(config) = self.config else {
            return Err(at!(EncodeError::InvalidConfig {
                message: "adaptive encoding requires a lossy request".into(),
            }));
        };
        if !matches!(self.layout, PixelLayout::Rgb8)
            || config.chroma_subsampling() != super::ChromaSubsampling::Full444
            || !self.extra_channels.is_empty()
            || self.source_gamma.is_some()
            || self.color_encoding.as_ref().is_some_and(|ce| !ce.is_srgb())
            || self.metadata.is_some_and(|meta| meta.icc_profile.is_some())
        {
            return Err(at!(EncodeError::InvalidConfig {
                message: "adaptive encoding requires opaque sRGB8 lossy still input".into(),
            }));
        }
        let effort = config.effort();
        let max_effort = options.max_effort.unwrap_or(effort);
        if !(effort..=12).contains(&max_effort) {
            return Err(at!(EncodeError::InvalidConfig {
                message: "adaptive maximum effort must be between the baseline effort and 12"
                    .into(),
            }));
        }
        let run = AdaptiveRun {
            control,
            max_trials: max_effort - effort,
            started: AtomicU8::new(0),
            completed: AtomicU8::new(0),
            accepted: AtomicU8::new(0),
        };
        let stop = AdaptiveStop {
            control,
            external: self.stop,
        };
        let result = EncodeRequest {
            adaptive: Some(&run),
            ..self.with_stop(&stop)
        }
        .encode_with_stats(pixels);
        control.check().map_err(|_| at!(EncodeError::Cancelled))?;
        let mut result = result?;
        result.stats.adaptive = Some(AdaptiveStats {
            baseline_effort: effort,
            trials_started: run.started.into_inner(),
            trials_completed: run.completed.into_inner(),
            trials_accepted: run.accepted.into_inner(),
        });
        Ok(result)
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
            .encode_adaptive(&pixels, AdaptiveOptions::new(&control).with_max_effort(5))
            .unwrap();
        assert_eq!(actual.data().unwrap(), expected);
        assert_eq!(actual.stats().adaptive().unwrap().trials_started(), 0);
        for decode in [
            crate::test_helpers::decode_with_jxl_rs,
            crate::test_helpers::decode_with_djxl,
        ] {
            let image = decode(actual.data().unwrap()).unwrap();
            assert_eq!((image.width, image.height), (11, 9));
        }
    }

    #[test]
    fn effort_window_reuses_the_baseline_pixels_in_both_decoders() {
        let mut attempted = 0;
        let mut accepted = 0;
        for threads in [1, 4] {
            for (width, height) in [(157, 119), (275, 259)] {
                let pixels: Vec<u8> = (0..height)
                    .flat_map(|y| {
                        (0..width).flat_map(move |x| {
                            let v = x + 2 * y + (x * y % 37);
                            [v as u8, (v + y / 4) as u8, (v + x / 7) as u8]
                        })
                    })
                    .collect();
                let config = LossyConfig::new(1.5).with_effort(5).with_threads(threads);
                let request = || config.encode_request(width, height, PixelLayout::Rgb8);
                let ordinary = request().encode_with_stats(&pixels).unwrap();
                assert!(ordinary.stats().adaptive().is_none());
                let baseline = ordinary.data().unwrap();
                let control = AdaptiveControl::new();
                let options = AdaptiveOptions::new(&control);
                let mut best_size = baseline.len();
                for max in [5, 6, 7] {
                    let options = options.with_max_effort(max);
                    let actual = request().encode_adaptive(&pixels, options).unwrap();
                    let stats = actual.stats().adaptive().unwrap();
                    let candidate = actual.data().unwrap();
                    assert!(candidate.len() <= best_size);
                    best_size = candidate.len();
                    assert_eq!(stats.baseline_effort(), 5);
                    assert!(stats.trials_started() <= max - 5);
                    assert_eq!(stats.trials_started(), stats.trials_completed());
                    if stats.trials_accepted() == 0 {
                        assert_eq!(candidate, baseline);
                    } else {
                        assert!(candidate.len() < baseline.len());
                    }
                    attempted += u32::from(stats.trials_started());
                    accepted += u32::from(stats.trials_accepted());
                    assert_eq!(
                        request()
                            .encode_adaptive(&pixels, options)
                            .unwrap()
                            .data()
                            .unwrap(),
                        candidate
                    );
                    for decode in [
                        crate::test_helpers::decode_with_jxl_rs,
                        crate::test_helpers::decode_with_djxl,
                    ] {
                        let expected = decode(baseline).unwrap();
                        let decoded = decode(candidate).unwrap();
                        assert_eq!(
                            (decoded.width, decoded.height),
                            (width as usize, height as usize)
                        );
                        assert_eq!(decoded.pixels.len(), expected.pixels.len());
                        assert!(
                            decoded
                                .pixels
                                .iter()
                                .zip(expected.pixels)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                    }
                }
            }
        }
        assert!(attempted > 0, "test image never reached ANS trials");
        assert!(accepted > 0, "no trial won on the test image");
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
