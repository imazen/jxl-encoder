// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Private scalar target tests for the external metric path.

#[derive(Clone, Copy)]
pub(super) struct GoalControl {
    pub signed_field: bool,
    pub nearest_goal: bool,
}

impl GoalControl {
    pub(super) fn selected(eligible: bool) -> Self {
        #[cfg(all(feature = "__internal_recon_hook", feature = "__external_metric"))]
        if eligible {
            let arm = std::env::var("IMAZEN_JXLRDO_NATIVE_GOAL");
            return Self {
                signed_field: matches!(arm.as_deref(), Ok("signed-field-v1" | "combined-v1")),
                nearest_goal: matches!(arm.as_deref(), Ok("nearest-goal-v1" | "combined-v1")),
            };
        }
        let _ = eligible;
        Self {
            signed_field: false,
            nearest_goal: false,
        }
    }
}

// Apply the existing spatial shape with a separate signed arithmetic mean
// update. Multiplying by a common factor exactly preserves the shape before
// the existing quantizer's min/max limits and wire snapping.
pub(super) fn correction(before: f64, after: f64, loss: f64, goal: f64) -> Option<f32> {
    if !(before.is_finite()
        && before > 0.0
        && after.is_finite()
        && after > 0.0
        && loss.is_finite()
        && loss >= 0.0
        && goal.is_finite()
        && goal > 0.0)
    {
        return None;
    }
    let mean_step = (loss / goal).sqrt().clamp(0.72, 1.39);
    Some(((before / after) * mean_step) as f32)
}

// Prefer the nearest measured loss at or below the target. If no seed is
// feasible, the minimum loss is the least miss. The mean field breaks ties
// and is never reported as a physical rate.
pub(super) fn choose(
    incumbent: usize,
    candidates: impl Iterator<Item = (usize, f64, f64)>,
    goal: f64,
) -> usize {
    let ranked = candidates.filter_map(|(index, loss, qf)| {
        (loss.is_finite() && loss >= 0.0 && qf.is_finite()).then_some((
            index,
            loss > goal,
            (loss - goal).abs(),
            qf,
        ))
    });
    ranked
        .min_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.3.total_cmp(&b.3))
                .then_with(|| (a.0 != incumbent).cmp(&(b.0 != incumbent)))
        })
        .map_or(incumbent, |r| r.0)
}

#[cfg(test)]
mod tests {
    use super::{choose, correction};

    #[test]
    fn scalar_controls_the_mean_and_preserves_positive_shape_at_goal() {
        let input = [2.0f32, 4.0];
        let spatial = [3.0f32, 5.0];
        for (loss, expected_mean) in [(4.0, 3.0), (1.0, 2.16), (9.0, 4.17)] {
            let factor = correction(3.0, 4.0, loss, 4.0).unwrap();
            let updated = spatial.map(|v| v * factor);
            let updated_mean = (updated[0] + updated[1]) / 2.0;
            assert!((updated_mean - expected_mean).abs() < 1e-6);
            assert!((updated[0] / updated[1] - spatial[0] / spatial[1]).abs() < 1e-6);
        }
        assert_eq!((input[0] + input[1]) / 2.0, 3.0);
        for invalid in [f64::NAN, -1.0, f64::INFINITY] {
            assert!(correction(3.0, 4.0, invalid, 4.0).is_none());
        }
        assert!(correction(3.0, 0.0, 4.0, 4.0).is_none());
    }

    #[test]
    fn goal_order_has_safe_side_preference_and_deterministic_ties() {
        let candidates = [(0, 4.2, 1.0), (1, 2.0, 3.0), (2, 3.0, 2.0), (3, 3.0, 2.0)];
        assert_eq!(choose(3, candidates.into_iter(), 4.0), 3);
        assert_eq!(choose(0, candidates.into_iter(), 2.1), 1);
        assert_eq!(choose(0, candidates.into_iter(), 1.0), 1);
        assert_eq!(choose(3, [(0, f64::NAN, 0.0)].into_iter(), 4.0), 3);
    }
}
