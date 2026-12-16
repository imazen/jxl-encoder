// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use core::sync::atomic::{AtomicU8, Ordering};
use core::time::Duration;

mod deadline;
#[cfg(feature = "std")]
mod progress;
use deadline::Deadline;
pub(crate) use deadline::TrialTime;
#[cfg(feature = "std")]
pub(crate) use progress::Phase;
#[cfg(feature = "std")]
use progress::{Progress, ProgressEvents};

#[derive(Clone, Copy)]
pub(crate) enum TrialPermit {
    Untimed,
    Timed(TrialTime),
}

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
#[derive(Clone, Copy)]
pub struct AdaptiveOptions<'a> {
    control: &'a AdaptiveControl,
    max_effort: Option<u8>,
    time_budget: Option<Duration>,
    content_guidance: bool,
    #[cfg(feature = "std")]
    pulse: Option<&'a dyn how_far::Pulse>,
}

impl core::fmt::Debug for AdaptiveOptions<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AdaptiveOptions")
            .field("control", &self.control)
            .field("max_effort", &self.max_effort)
            .field("time_budget", &self.time_budget)
            .field("content_guidance", &self.content_guidance)
            .finish_non_exhaustive()
    }
}

impl<'a> AdaptiveOptions<'a> {
    /// Attach the control for this job.
    pub const fn new(control: &'a AdaptiveControl) -> Self {
        Self {
            control,
            max_effort: None,
            time_budget: None,
            content_guidance: false,
            #[cfg(feature = "std")]
            pulse: None,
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

    /// Set a soft time budget measured from the start of the encode through
    /// container assembly. Optional work leaves an estimated finalization
    /// reserve. A mandatory baseline or finalization can exceed this budget.
    #[cfg(all(
        feature = "std",
        not(all(target_arch = "wasm32", target_os = "unknown"))
    ))]
    pub const fn with_time_budget(mut self, time_budget: Duration) -> Self {
        self.time_budget = Some(time_budget);
        self
    }

    /// Opt in to ordering trials by source flatness when the encoder already
    /// has that measurement. The default tries integer coding first.
    pub const fn with_content_guidance(mut self, enabled: bool) -> Self {
        self.content_guidance = enabled;
        self
    }

    /// Report completed work and estimates through `how-far`. The pulse also
    /// participates in cancellation alongside the control and request token.
    #[cfg(feature = "std")]
    pub const fn with_progress(mut self, pulse: &'a dyn how_far::Pulse) -> Self {
        self.pulse = Some(pulse);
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
    timing: Option<AdaptiveTiming>,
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

    /// Measured wall times for a request with a soft time budget.
    pub const fn timing(&self) -> Option<&AdaptiveTiming> {
        self.timing.as_ref()
    }
}

/// Timing for an adaptive encode with an explicit soft time budget.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct AdaptiveTiming {
    elapsed: Duration,
    overrun: Duration,
    estimated_trial_time: Duration,
    actual_trial_time: Duration,
    deadline_limited: bool,
}

impl AdaptiveTiming {
    /// Elapsed wall time through final output assembly.
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }
    /// Time in excess of the requested budget, if any.
    pub const fn overrun(&self) -> Duration {
        self.overrun
    }
    /// Predicted total time for admitted optional trials.
    pub const fn estimated_trial_time(&self) -> Duration {
        self.estimated_trial_time
    }
    /// Measured total time spent on admitted trials, including interrupted trials.
    pub const fn actual_trial_time(&self) -> Duration {
        self.actual_trial_time
    }
    /// Whether the budget prevented an otherwise eligible trial from
    /// starting or completing.
    pub const fn deadline_limited(&self) -> bool {
        self.deadline_limited
    }
}

pub(crate) struct AdaptiveRun<'a> {
    control: &'a AdaptiveControl,
    max_trials: u8,
    started: AtomicU8,
    completed: AtomicU8,
    accepted: AtomicU8,
    deadline: Option<Deadline<'a>>,
    pub(crate) content_guidance: bool,
    #[cfg(feature = "std")]
    progress: Option<&'a dyn ProgressEvents>,
}

impl AdaptiveRun<'_> {
    pub(crate) fn finishing(&self) -> bool {
        self.control.signal.load(Ordering::Acquire) != 0
    }
    pub(crate) fn can_trial(&self) -> bool {
        self.started.load(Ordering::Relaxed) < self.max_trials && !self.finishing()
    }
    pub(crate) fn plan_trial(&self, estimated: Duration, reserve: Duration) -> Option<TrialPermit> {
        if !self.can_trial() {
            return None;
        }
        let timing = match self.deadline.as_ref() {
            Some(deadline) => TrialPermit::Timed(deadline.schedule(estimated, reserve)?),
            None => TrialPermit::Untimed,
        };
        Some(timing)
    }

    pub(crate) fn start_trial(&self, estimated: Duration) {
        if let Some(deadline) = &self.deadline {
            deadline.record_estimate(estimated);
        }
        self.started.fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "std")]
        self.progress_to(Phase::Refinement);
    }

    pub(crate) fn discard_trial(&self, timing: TrialPermit) -> bool {
        self.finishing()
            || matches!((timing, &self.deadline),
                (TrialPermit::Timed(trial), Some(deadline)) if deadline.expired(trial))
    }

    pub(crate) fn finish_trial(&self, timing: TrialPermit) {
        if let (TrialPermit::Timed(trial), Some(deadline)) = (timing, &self.deadline) {
            deadline.finish_trial(trial);
        }
    }
    pub(crate) fn complete_trial(&self, accepted: bool) {
        self.completed.fetch_add(1, Ordering::Relaxed);
        self.accepted
            .fetch_add(u8::from(accepted), Ordering::Relaxed);
        #[cfg(feature = "std")]
        if let Some(progress) = &self.progress {
            progress.trial_completed();
        }
    }

    #[cfg(feature = "std")]
    pub(crate) fn progress_to(&self, phase: Phase) {
        if let Some(progress) = &self.progress {
            progress.reach(phase);
        }
    }
}

struct AdaptiveStop<'a> {
    control: &'a AdaptiveControl,
    external: Option<&'a dyn Stop>,
    #[cfg(feature = "std")]
    pulse: Option<&'a dyn Stop>,
}

impl Stop for AdaptiveStop<'_> {
    fn check(&self) -> core::result::Result<(), enough::StopReason> {
        if let Some(external) = self.external {
            external.check()?;
        }
        #[cfg(feature = "std")]
        if let Some(pulse) = self.pulse {
            pulse.check()?;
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
        #[cfg(feature = "std")]
        let start = options.time_budget.map(|_| crate::clock::Instant::now());
        self.encode_adaptive_measured(pixels, options, &|| {
            #[cfg(feature = "std")]
            if let Some(start) = start {
                return start.elapsed();
            }
            Duration::ZERO
        })
    }

    #[track_caller]
    fn encode_adaptive_measured(
        self,
        pixels: &[u8],
        options: AdaptiveOptions<'_>,
        elapsed: &(dyn Fn() -> Duration + Sync),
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
        #[cfg(feature = "std")]
        let progress = options.pulse.and_then(|pulse| {
            Progress::new(pulse, u64::from(self.height), (max_effort - effort).min(2))
        });
        let run = AdaptiveRun {
            control,
            max_trials: max_effort - effort,
            content_guidance: options.content_guidance,
            #[cfg(feature = "std")]
            progress: progress
                .as_ref()
                .map(|progress| progress as &dyn ProgressEvents),
            started: AtomicU8::new(0),
            completed: AtomicU8::new(0),
            accepted: AtomicU8::new(0),
            deadline: options
                .time_budget
                .map(|limit| Deadline::new(limit, elapsed)),
        };
        let stop = AdaptiveStop {
            control,
            external: self.stop,
            #[cfg(feature = "std")]
            pulse: progress
                .as_ref()
                .map(|progress| progress as &dyn Stop)
                .or(options.pulse.map(|pulse| pulse as &dyn Stop)),
        };
        let mut result = EncodeRequest {
            adaptive: Some(&run),
            ..self.with_stop(&stop)
        }
        .resolve()
        .and_then(|job| job.encode(pixels));
        if control.check().is_err() {
            result = Err(at!(EncodeError::Cancelled));
        }
        #[cfg(feature = "std")]
        if let Some(progress) = &progress {
            let outcome = how_far::Outcome::from_result(&result, |error| {
                matches!(error.error(), EncodeError::Cancelled)
            });
            progress.complete(outcome);
        }
        let mut result = result?;
        result.stats.adaptive = Some(AdaptiveStats {
            baseline_effort: effort,
            trials_started: run.started.into_inner(),
            trials_completed: run.completed.into_inner(),
            trials_accepted: run.accepted.into_inner(),
            timing: run.deadline.as_ref().map(Deadline::stats),
        });
        Ok(result)
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::{ContainerMode, LosslessConfig, LossyConfig};

    fn textured_pixels(width: u32, height: u32) -> Vec<u8> {
        (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    let v = x + 2 * y + (x * y % 37);
                    [v as u8, (v + y / 4) as u8, (v + x / 7) as u8]
                })
            })
            .collect()
    }

    #[test]
    fn adaptive_baseline_uses_the_bound_resource_decision() {
        let (width, height) = (257, 259);
        let pixels = textured_pixels(width, height);
        let base = LossyConfig::new(1.0).with_effort(3).with_threads(1);
        let serial = base
            .encode_request(width, height, PixelLayout::Rgb8)
            .resolve()
            .unwrap();
        let cap = super::super::Limits::new()
            .with_max_memory_bytes(serial.admission().estimated_peak_bytes());
        let config = base.with_threads(4);
        let request = || {
            config
                .encode_request(width, height, PixelLayout::Rgb8)
                .with_limits(&cap)
        };
        let bound = request().resolve().unwrap();
        let decision = *bound.admission();
        assert_eq!(decision.effective_threads(), 1);
        let expected = bound.encode(&pixels).unwrap();
        let control = AdaptiveControl::new();
        control.finish_soon();
        let actual = request()
            .encode_adaptive(&pixels, AdaptiveOptions::new(&control))
            .unwrap();
        assert_eq!(
            actual.stats().threads_used() as usize,
            decision.effective_threads()
        );
        assert_eq!(
            actual.stats().estimated_peak_bytes(),
            decision.estimated_peak_bytes()
        );
        assert_eq!(actual.data(), expected.data());
        assert_eq!(actual.stats().adaptive().unwrap().trials_started(), 0);
    }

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
                let pixels = textured_pixels(width, height);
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
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn soft_deadline_can_decline_or_interrupt_an_optional_trial() {
        use core::sync::atomic::AtomicUsize;

        let (width, height) = (275, 259);
        let pixels = textured_pixels(width, height);
        let config = LossyConfig::new(1.5).with_effort(5).with_threads(1);
        let request = || config.encode_request(width, height, PixelLayout::Rgb8);
        let baseline = request().encode_with_stats(&pixels).unwrap();
        let control = AdaptiveControl::new();
        let limit = Duration::from_secs(10);
        let options = AdaptiveOptions::new(&control)
            .with_max_effort(7)
            .with_time_budget(limit);
        for (first_read, expected_attempts) in [(limit, 0), (Duration::ZERO, 1)] {
            let reads = AtomicUsize::new(0);
            let elapsed = || {
                if reads.fetch_add(1, Ordering::Relaxed) == 0 {
                    first_read
                } else {
                    limit + Duration::from_millis(1)
                }
            };
            let result = request()
                .encode_adaptive_measured(&pixels, options, &elapsed)
                .unwrap();
            assert_eq!(result.data(), baseline.data());
            let stats = result.stats().adaptive().unwrap();
            assert_eq!(stats.trials_started(), expected_attempts);
            assert_eq!(stats.trials_completed(), 0);
            if expected_attempts == 0 {
                assert_eq!(
                    result.stats().budget_peak_bytes(),
                    baseline.stats().budget_peak_bytes()
                );
                assert!(stats.timing().unwrap().estimated_trial_time().is_zero());
            }
            let timing = stats.timing().unwrap();
            assert!(timing.deadline_limited());
            assert_eq!(timing.overrun(), Duration::from_millis(1));
        }
    }

    #[test]
    fn effort_window_respects_faster_decoding() {
        let (width, height) = (275, 259);
        let pixels = textured_pixels(width, height);
        let config = LossyConfig::new(1.5).with_effort(5).with_faster_decoding(1);
        let request = || config.encode_request(width, height, PixelLayout::Rgb8);
        let expected = request().encode(&pixels).unwrap();
        let control = AdaptiveControl::new();
        let result = request()
            .encode_adaptive(&pixels, AdaptiveOptions::new(&control).with_max_effort(7))
            .unwrap();
        assert_eq!(result.data().unwrap(), expected);
        assert_eq!(result.stats().adaptive().unwrap().trials_started(), 0);
    }

    #[test]
    fn progress_observes_finish_during_trial_and_cancel_during_output() {
        use alloc::sync::Arc;
        use how_far::{Outcome, Total};
        use how_far_along::{FnPulse, Status};

        let (width, height) = (275, 259);
        let pixels = textured_pixels(width, height);
        for threads in [1, 4] {
            let config = LossyConfig::new(1.5).with_effort(5).with_threads(threads);
            let request = || config.encode_request(width, height, PixelLayout::Rgb8);
            let baseline = request().encode(&pixels).unwrap();
            for cancel_output in [false, true] {
                let control = Arc::new(AdaptiveControl::new());
                let signals = Arc::clone(&control);
                let pulse = FnPulse::new("still", move |checkpoint| {
                    let snapshot = checkpoint.snapshot();
                    if let [_, _, trial, output] = snapshot.children.as_slice() {
                        if trial.status == Status::Running {
                            signals.finish_soon();
                        }
                        if cancel_output && output.status == Status::Running {
                            signals.cancel();
                        }
                    }
                    Ok(())
                });
                let result = request().encode_adaptive(
                    &pixels,
                    AdaptiveOptions::new(&control)
                        .with_max_effort(7)
                        .with_progress(&pulse),
                );
                let observer = pulse.observer();
                let status = if cancel_output {
                    let err = result.unwrap_err();
                    assert!(matches!(err.error(), EncodeError::Cancelled));
                    Outcome::Cancelled
                } else {
                    let result = result.unwrap();
                    assert_eq!(result.data().unwrap(), baseline);
                    let stats = result.stats().adaptive().unwrap();
                    assert_eq!((stats.trials_started(), stats.trials_completed()), (1, 0));
                    Outcome::Succeeded
                };
                pulse.finish(status).unwrap();
                let snapshot = observer.snapshot();
                let [input, baseline, refinement, output] = snapshot.children.as_slice() else {
                    panic!("the adaptive request must publish four phases");
                };
                assert_eq!(input.completed, u64::from(height));
                assert_eq!(baseline.status, Status::Finished(Outcome::Succeeded));
                assert_eq!(refinement.initial_total, Total::Estimated(2));
                assert_eq!(refinement.total, Total::Exact(0));
                assert_eq!(refinement.status, Status::Finished(Outcome::Skipped));
                assert_eq!(output.status, Status::Finished(status));
                assert_eq!(output.completed, u64::from(!cancel_output));
            }
        }
    }

    #[test]
    fn cancels_an_adaptive_still_during_baseline_ans_clustering() {
        struct CancelClustering;

        impl Stop for CancelClustering {
            #[track_caller]
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                let caller = std::path::Path::new(core::panic::Location::caller().file());
                if caller.ends_with("entropy_coding/cluster.rs") {
                    return Err(enough::StopReason::Cancelled);
                }
                Ok(())
            }
        }

        let (width, height) = (275, 259);
        let pixels = textured_pixels(width, height);
        for threads in [1, 4] {
            let control = AdaptiveControl::new();
            let err = LossyConfig::new(1.5)
                .with_effort(5)
                .with_threads(threads)
                .encode_request(width, height, PixelLayout::Rgb8)
                .with_stop(&CancelClustering)
                .encode_adaptive(&pixels, AdaptiveOptions::new(&control))
                .unwrap_err();
            assert!(matches!(err.error(), EncodeError::Cancelled));
        }
    }

    #[test]
    fn progress_cancels_at_a_baseline_checkpoint() {
        use how_far::Outcome;
        use how_far_along::{FnPulse, Status};

        let (width, height) = (275, 259);
        let pixels = textured_pixels(width, height);
        for threads in [1, 4] {
            let pulse = FnPulse::new("still", |checkpoint| {
                if checkpoint.phase_name() == "baseline" {
                    return Err(enough::StopReason::Cancelled);
                }
                Ok(())
            });
            let control = AdaptiveControl::new();
            let err = LossyConfig::new(1.5)
                .with_effort(5)
                .with_threads(threads)
                .encode_request(width, height, PixelLayout::Rgb8)
                .encode_adaptive(
                    &pixels,
                    AdaptiveOptions::new(&control).with_progress(&pulse),
                )
                .unwrap_err();
            assert!(matches!(err.error(), EncodeError::Cancelled));
            let observer = pulse.observer();
            pulse.finish(Outcome::Cancelled).unwrap();
            let snapshot = observer.snapshot();
            assert_eq!(
                snapshot.children[1].status,
                Status::Finished(Outcome::Cancelled)
            );
            assert_eq!(snapshot.children[3].completed, 0);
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
