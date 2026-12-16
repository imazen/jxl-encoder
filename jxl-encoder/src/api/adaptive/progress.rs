// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use how_far::{
    Child, Complete, Execution, Outcome, PhaseSpec, Pulse, Report, SharedPulse, Stop, Total,
};

#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Input,
    Baseline,
    Refinement,
    Output,
}

pub(super) trait ProgressEvents: Sync {
    fn reach(&self, phase: Phase);
    fn trial_completed(&self);
}

pub(super) struct Progress<'a> {
    pulse: &'a dyn Pulse,
    rows: u64,
    active: AtomicUsize,
    checkpoints: Vec<Option<SharedPulse>>,
    state: Mutex<State<'a>>,
}

struct State<'a> {
    phases: Vec<Option<Child<'a>>>,
    trials: u64,
}

impl<'a> Progress<'a> {
    pub fn new(pulse: &'a dyn Pulse, rows: u64, trials: u8) -> Option<Self> {
        if !pulse.may_report() {
            return None;
        }
        let parts = [
            PhaseSpec::new("input preparation", 1, Total::Exact(rows)).units("rows"),
            PhaseSpec::new("baseline", 7, Total::Estimated(1)).units("encode"),
            PhaseSpec::new(
                "optional refinement",
                u64::from(trials.max(1)),
                Total::Estimated(u64::from(trials)),
            )
            .units("trials"),
            PhaseSpec::new("output", 2, Total::Estimated(1)).units("file"),
        ];
        let phases = pulse.plan(Execution::Sequence, &parts);
        let checkpoints = phases
            .iter()
            .map(|child| {
                if child.may_stop() {
                    child.share().ok()
                } else {
                    None
                }
            })
            .collect();
        let progress = Self {
            pulse,
            rows,
            active: AtomicUsize::new(Phase::Input as usize),
            checkpoints,
            state: Mutex::new(State {
                phases: phases.into_iter().map(Some).collect(),
                trials: 0,
            }),
        };
        progress.start(
            progress
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .phases[0]
                .as_ref(),
        );
        Some(progress)
    }

    pub fn complete(&self, outcome: Outcome) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.complete_current(&mut state, outcome);
        for child in state.phases.iter_mut().filter_map(Option::take) {
            child.complete_inferred(Outcome::NotRun);
        }
    }

    fn start(&self, child: Option<&Child<'_>>) {
        if let Some(child) = child
            && let Err(error) = child.start()
        {
            self.pulse.record_issue(error);
        }
    }

    fn complete_current(&self, state: &mut State<'_>, mut outcome: Outcome) {
        let active = self.active.load(Ordering::Relaxed);
        let Some(child) = state.phases[active].take() else {
            return;
        };
        if outcome == Outcome::Succeeded {
            if active == Phase::Refinement as usize {
                if let Err(error) = child.set_total(Total::Exact(state.trials)) {
                    self.pulse.record_issue(error);
                }
                if state.trials == 0 {
                    outcome = Outcome::Skipped;
                }
            } else {
                child.advance(if active == Phase::Input as usize {
                    self.rows
                } else {
                    1
                });
            }
        }
        if let Err(error) = child.finish(outcome) {
            self.pulse.record_issue(error);
        }
    }
}

impl Stop for Progress<'_> {
    #[track_caller]
    fn check(&self) -> Result<(), enough::StopReason> {
        // A shared child keeps callbacks out of the progress-state lock.
        let active = self.active.load(Ordering::Acquire);
        if let Some(checkpoint) = self.checkpoints[active].as_ref() {
            checkpoint.check()
        } else {
            self.pulse.check()
        }
    }
}

impl ProgressEvents for Progress<'_> {
    fn reach(&self, phase: Phase) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let active = self.active.load(Ordering::Relaxed);
        let next = phase as usize;
        if active >= next {
            return;
        }
        self.complete_current(&mut state, Outcome::Succeeded);
        for index in active + 1..next {
            if let Some(child) = state.phases[index].take() {
                child.complete_as(Outcome::Skipped);
            }
        }
        self.start(state.phases[next].as_ref());
        self.active.store(next, Ordering::Release);
    }

    fn trial_completed(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.trials += 1;
        if let Some(child) = &state.phases[Phase::Refinement as usize] {
            child.advance(1);
        }
    }
}
