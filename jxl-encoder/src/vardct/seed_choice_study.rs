//! Private E13 experiment. Terminal observations are (Butteraugli score, mean field).
//! Forced indices let the measurement tool compare the complete files from all seeds.

pub(super) fn select(
    arm: &str,
    terminal: &[(f64, f64); 4],
    incumbent: usize,
    accept_bound: f64,
) -> usize {
    match arm {
        "probe-seed-0" => 0,
        "probe-seed-1" => 1,
        "probe-seed-2" => 2,
        "probe-seed-3" => 3,
        "min-accepted-field-v1" => {
            let (score, mut smallest_mean) = terminal[incumbent];
            if !(score.is_finite() && score <= accept_bound && smallest_mean.is_finite()) {
                return incumbent;
            }
            let mut selected = incumbent;
            for (index, &(score, mean)) in terminal.iter().enumerate() {
                if score.is_finite()
                    && score <= accept_bound
                    && mean.is_finite()
                    && mean < smallest_mean
                {
                    selected = index;
                    smallest_mean = mean;
                }
            }
            selected
        }
        _ => incumbent,
    }
}

#[cfg(test)]
mod tests {
    use super::select;

    #[test]
    fn only_accepted_finite_fields_compete_and_incumbent_wins_ties() {
        let arm = "min-accepted-field-v1";
        let terminal = [(1.0, 2.0), (1.1, 0.5), (1.05, 1.0), (0.9, 1.0)];
        assert_eq!(select(arm, &terminal, 0, 1.05), 2);
        assert_eq!(select(arm, &terminal, 3, 1.05), 3);
        assert_eq!(select(arm, &terminal, 3, 0.8), 3);
        let missing = [(1.0, 2.0), (0.9, f64::NAN), (f64::NAN, 0.2), (1.1, 0.1)];
        assert_eq!(select(arm, &missing, 0, 1.05), 0);
        assert_eq!(select(arm, &missing, 1, 1.05), 1);
    }

    #[test]
    fn diagnostic_labels_choose_the_requested_terminal() {
        let terminal = [(1.3, 4.0), (1.1, 3.0), (1.0, 2.0), (0.9, 1.0)];
        for (index, arm) in [
            "probe-seed-0",
            "probe-seed-1",
            "probe-seed-2",
            "probe-seed-3",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(select(arm, &terminal, 2, 1.05), index);
        }
        assert_eq!(select("unknown", &terminal, 2, 1.05), 2);
    }
}
