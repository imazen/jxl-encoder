// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Interleaved comparison on caller-supplied sRGB8 photos and graphics.
//!
//! Set JXL_ADAPTIVE_INPUTS to a path list with unique file stems. Optionally
//! set JXL_ADAPTIVE_ARTIFACTS to retain probe streams and timing receipts.

use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use how_far::{Outcome, Total, Unstoppable};
use how_far_along::{FnPulse, Phase, PulseTree, Status};
use how_far_really::diagnostics::DiagnosticPulse;
use how_far_really::profile::{Clock, Profiler, StdClock};
use jxl_encoder::{
    AdaptiveControl, AdaptiveOptions, EncodeRequest, EncodeResult, LossyConfig, PixelLayout,
};
use zenbench::prelude::*;

struct Cell {
    pixels: image::RgbImage,
    low: LossyConfig,
    high: LossyConfig,
}

impl Cell {
    fn request<'a>(&self, config: &'a LossyConfig) -> EncodeRequest<'a> {
        config.encode_request(self.pixels.width(), self.pixels.height(), PixelLayout::Rgb8)
    }

    fn encode(&self, arm: &str) -> EncodeResult {
        let control = AdaptiveControl::new();
        let baseline = self.request(&self.low);
        let options = AdaptiveOptions::new(&control);
        match arm {
            "fixed" => baseline.encode_with_stats(&self.pixels),
            "higher" => self.request(&self.high).encode_with_stats(&self.pixels),
            "control" => baseline.encode_adaptive(&self.pixels, options),
            "bounded" => baseline.encode_adaptive(&self.pixels, options.with_max_effort(7)),
            "guided" => baseline.encode_adaptive(
                &self.pixels,
                options.with_max_effort(6).with_content_guidance(true),
            ),
            "unguided" => baseline.encode_adaptive(
                &self.pixels,
                options.with_max_effort(6).with_content_guidance(false),
            ),
            "reported" => {
                let pulse = PulseTree::new(Phase::new("still", Total::Unknown), Unstoppable);
                let result = baseline.encode_adaptive(
                    &self.pixels,
                    options.with_max_effort(7).with_progress(&pulse),
                );
                pulse.finish(Outcome::Succeeded).unwrap();
                result
            }
            "timed" => baseline.encode_adaptive(
                &self.pixels,
                options
                    .with_max_effort(7)
                    .with_time_budget(Duration::from_millis(25)),
            ),
            _ => unreachable!("unknown benchmark arm"),
        }
        .unwrap()
    }

    fn probe(&self, label: &str, out: &Path) {
        let baseline = self.encode("fixed");
        for arm in [
            "fixed", "higher", "control", "bounded", "guided", "unguided", "reported", "timed",
        ] {
            let result = self.encode(arm);
            let bytes = result.data().unwrap();
            if arm != "higher" {
                assert!(bytes.len() <= baseline.data().unwrap().len());
            }
            if arm == "control" {
                assert_eq!(bytes, baseline.data().unwrap());
            }
            std::fs::write(out.join(format!("{label}-{arm}.jxl")), bytes).unwrap();
            let stats = result.stats();
            let adaptive = stats.adaptive();
            let timing = adaptive.and_then(|work| work.timing());
            println!(
                "stream,{label},{arm},{},{},{},{},{},{},{},{},{}",
                bytes.len(),
                stats.budget_peak_bytes(),
                adaptive.map_or(0, |work| work.trials_started()),
                adaptive.map_or(0, |work| work.trials_completed()),
                adaptive.map_or(0, |work| work.trials_accepted()),
                timing.map_or(0, |time| time.elapsed().as_micros()),
                timing.map_or(0, |time| time.actual_trial_time().as_micros()),
                timing.map_or(0, |time| time.estimated_trial_time().as_micros()),
                timing.map_or(0, |time| time.overrun().as_micros()),
            );
        }

        let control = AdaptiveControl::new();
        let profiler = Profiler::new(StdClock::new(), 16);
        let pulse = DiagnosticPulse::new(
            PulseTree::new(Phase::new("still", Total::Unknown), Unstoppable),
            &profiler,
        );
        self.request(&self.low)
            .encode_adaptive(
                &self.pixels,
                AdaptiveOptions::new(&control)
                    .with_max_effort(7)
                    .with_progress(&pulse),
            )
            .unwrap();
        pulse.finish(Outcome::Succeeded).unwrap();
        let trace = profiler.snapshot();
        assert!(
            trace.incidents.is_empty() && trace.dropped_spans == 0,
            "{trace:?}"
        );
        let longest = trace
            .spans
            .iter()
            .map(|span| span.stats.max_check_gap)
            .max();
        println!(
            "checkpoint,{label},{}",
            longest.unwrap_or_default().as_micros()
        );

        let control = Arc::new(AdaptiveControl::new());
        let requested = Arc::new(OnceLock::new());
        let clock = Arc::new(StdClock::new());
        let pulse = {
            let control = Arc::clone(&control);
            let requested = Arc::clone(&requested);
            let clock = Arc::clone(&clock);
            FnPulse::new("still", move |checkpoint| {
                if requested.get().is_none()
                    && checkpoint
                        .snapshot()
                        .children
                        .get(2)
                        .is_some_and(|phase| phase.status == Status::Running)
                {
                    let _ = requested.set(clock.now());
                    control.finish_soon();
                }
                Ok(())
            })
        };
        let stopped = self
            .request(&self.low)
            .encode_adaptive(
                &self.pixels,
                AdaptiveOptions::new(&control)
                    .with_max_effort(7)
                    .with_progress(&pulse),
            )
            .unwrap();
        let returned = clock.now();
        pulse.finish(Outcome::Succeeded).unwrap();
        assert_eq!(stopped.data(), baseline.data());
        if let Some(started) = requested.get() {
            println!("finish,{label},{}", (returned - *started).as_micros());
        }
    }
}

fn panel(suite: &mut Suite) {
    let inputs = std::env::var_os("JXL_ADAPTIVE_INPUTS").expect("supply an sRGB8 input path list");
    let artifacts = std::env::var_os("JXL_ADAPTIVE_ARTIFACTS").map(std::path::PathBuf::from);
    if let Some(out) = &artifacts {
        std::fs::create_dir_all(out).unwrap();
    }
    for path in std::env::split_paths(&inputs) {
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let pixels = image::open(&path).unwrap().into_rgb8();
        for distance in [1.0, 4.0] {
            for threads in [1, 4] {
                let label = format!("{stem}-d{distance}-t{threads}");
                let cell: &'static Cell = Box::leak(Box::new(Cell {
                    pixels: pixels.clone(),
                    low: LossyConfig::new(distance)
                        .with_threads(threads)
                        .with_effort(5),
                    high: LossyConfig::new(distance)
                        .with_threads(threads)
                        .with_effort(7),
                }));
                if let Some(out) = &artifacts {
                    cell.probe(&label, out);
                }
                suite.compare(&label, |group| {
                    for arm in [
                        "fixed", "higher", "control", "bounded", "guided", "unguided", "reported",
                        "timed",
                    ] {
                        group.bench(arm, move |b| {
                            b.with_input(|| ()).run(move |_| cell.encode(arm))
                        });
                    }
                });
            }
        }
    }
}

zenbench::main!(panel);
