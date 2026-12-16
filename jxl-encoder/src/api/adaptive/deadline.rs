// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::time::Duration;

pub(super) struct Deadline<'a> {
    limit: Duration,
    elapsed: &'a (dyn Fn() -> Duration + Sync),
    estimated_us: AtomicU64,
    actual_us: AtomicU64,
    limited: AtomicBool,
}

#[derive(Clone, Copy)]
pub(crate) struct TrialTime {
    started: Duration,
    cutoff: Duration,
}

impl<'a> Deadline<'a> {
    pub fn new(limit: Duration, elapsed: &'a (dyn Fn() -> Duration + Sync)) -> Self {
        Self {
            limit,
            elapsed,
            estimated_us: AtomicU64::new(0),
            actual_us: AtomicU64::new(0),
            limited: AtomicBool::new(false),
        }
    }

    pub fn schedule(&self, cost: Duration, reserve: Duration) -> Option<TrialTime> {
        let started = (self.elapsed)();
        let cutoff = self.limit.saturating_sub(reserve);
        if started.saturating_add(cost) > cutoff {
            self.limited.store(true, Ordering::Relaxed);
            return None;
        }
        Some(TrialTime { started, cutoff })
    }

    pub fn record_estimate(&self, estimate: Duration) {
        Self::record(&self.estimated_us, estimate);
    }

    pub fn expired(&self, trial: TrialTime) -> bool {
        if (self.elapsed)() >= trial.cutoff {
            self.limited.store(true, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    pub fn finish_trial(&self, trial: TrialTime) {
        Self::record(
            &self.actual_us,
            (self.elapsed)().saturating_sub(trial.started),
        );
    }

    pub fn stats(&self) -> super::AdaptiveTiming {
        let elapsed = (self.elapsed)();
        super::AdaptiveTiming {
            elapsed,
            overrun: elapsed.saturating_sub(self.limit),
            estimated_trial_time: Duration::from_micros(self.estimated_us.load(Ordering::Relaxed)),
            actual_trial_time: Duration::from_micros(self.actual_us.load(Ordering::Relaxed)),
            deadline_limited: self.limited.load(Ordering::Relaxed),
        }
    }

    fn record(total: &AtomicU64, duration: Duration) {
        let micros = u64::try_from(duration.as_micros()).unwrap_or(u64::MAX);
        // The trial coordinator alone updates accumulated durations.
        total.store(
            total.load(Ordering::Relaxed).saturating_add(micros),
            Ordering::Relaxed,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elapsed_clock_enforces_reserve_and_tallies_attempts() {
        let now = AtomicU64::new(30);
        let clock = || Duration::from_millis(now.load(Ordering::Relaxed));
        let deadline = Deadline::new(Duration::from_millis(100), &clock);
        let reserve = Duration::from_millis(20);
        assert!(
            deadline
                .schedule(Duration::from_millis(51), reserve)
                .is_none()
        );
        let trial = deadline
            .schedule(Duration::from_millis(50), reserve)
            .unwrap();
        deadline.record_estimate(Duration::from_millis(50));
        now.store(79, Ordering::Relaxed);
        assert!(!deadline.expired(trial));
        now.store(80, Ordering::Relaxed);
        assert!(deadline.expired(trial));
        deadline.finish_trial(trial);
        now.store(109, Ordering::Relaxed);
        let report = deadline.stats();
        assert!(report.deadline_limited);
        assert_eq!(report.elapsed, Duration::from_millis(109));
        assert_eq!(report.overrun, Duration::from_millis(9));
        assert_eq!(report.estimated_trial_time, Duration::from_millis(50));
        assert_eq!(report.actual_trial_time, Duration::from_millis(50));
    }
}
