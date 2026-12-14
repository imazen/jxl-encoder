// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Reprice QF over the chosen transform owners in AC metadata raster order.

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::super::ac_strategy::{AcStrategyMap, COVERED_X, COVERED_Y};
use super::super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::RdEvalScratch;
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Result, check_stop};

#[derive(Clone, Copy)]
pub(super) enum Policy {
    Independent,
    Causal,
}

impl Policy {
    pub(super) fn from_env() -> Option<Self> {
        match std::env::var_os("IMAZEN_JXLRDO_LAYOUT_QF").as_deref() {
            Some(value) if value == "independent-v1" => Some(Self::Independent),
            Some(value) if value == "causal-v1" => Some(Self::Causal),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Causal => "causal",
        }
    }
}

struct Owner {
    x: usize,
    y: usize,
    strategy: u8,
    qf: [u8; 3],
    costs: [f64; 3],
    from: [usize; 3],
    choice: usize,
}

impl Owner {
    fn new(x: usize, y: usize, strategy: u8, seed: u8) -> Self {
        Self {
            x,
            y,
            strategy,
            qf: [seed; 3],
            costs: [0.0, f64::INFINITY, f64::INFINITY],
            from: [0; 3],
            choice: 0,
        }
    }

    fn level(&self, choice: usize) -> i32 {
        i32::from(self.qf[choice]) - 1
    }
}

fn choose(owners: &mut [Owner], first_level: i32, policy: Policy, price: &impl Fn(i32, u8) -> f64) {
    let mut before = [0.0, f64::INFINITY, f64::INFINITY];
    let mut levels = [first_level; 3];
    for owner in owners.iter_mut() {
        let mut current = [f64::INFINITY; 3];
        for (choice, value) in current.iter_mut().enumerate() {
            let qf = owner.qf[choice];
            let error_and_hf = owner.costs[choice];
            if !error_and_hf.is_finite() {
                continue;
            }
            match policy {
                Policy::Independent => *value = error_and_hf + price(levels[0], qf),
                Policy::Causal => {
                    for (past, (&prefix, &level)) in before.iter().zip(&levels).enumerate() {
                        if !prefix.is_finite() {
                            continue;
                        }
                        let cost = prefix + (error_and_hf + price(level, qf));
                        if cost < *value {
                            *value = cost;
                            owner.from[choice] = past;
                        }
                    }
                }
            }
        }
        owner.choice = best(current);
        before = current;
        levels = owner.qf.map(|q| i32::from(q) - 1);
    }
    if matches!(policy, Policy::Causal) {
        let mut selected = best(before);
        for owner in owners.iter_mut().rev() {
            owner.choice = selected;
            selected = owner.from[selected];
        }
    }
}

fn best(costs: [f64; 3]) -> usize {
    let mut winner = 0;
    for index in 1..costs.len() {
        if costs[index] < costs[winner] {
            winner = index;
        }
    }
    winner
}

#[derive(Default)]
pub(super) struct Stats {
    pub owners: usize,
    pub eligible: usize,
    pub changed: usize,
    pub before_bits: f64,
    pub after_bits: f64,
    pub cost_delta: f64,
}

/// Select every group before installing any change. Rejected or cancelled
/// allocation therefore leaves the selected layout and seed QFs intact.
#[allow(clippy::too_many_arguments)]
pub(super) fn refine(
    layout: &AcStrategyMap,
    field: &mut [u8],
    scaled: &mut [f32],
    (width, height): (usize, usize),
    scale: f32,
    policy: Policy,
    lambda: f64,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
    bits: impl Fn(i32, u8) -> f64 + Sync,
    quote: impl Fn(&mut RdEvalScratch, usize, usize, u8, u8) -> f64 + Sync,
) -> Result<Stats> {
    let span = DC_GROUP_DIM_IN_BLOCKS;
    let cols = width.div_ceil(span);
    let rows = height.div_ceil(span);
    let _memory = MemoryBudget::reserve_opt(budget, (width * height * size_of::<Owner>()) as u64)?;
    let groups = crate::parallel::parallel_map_with_scratch(
        rows * cols,
        || RdEvalScratch::for_layout(true),
        |scratch, group| -> Result<(Vec<Owner>, Stats)> {
            let x0 = group % cols * span;
            let y0 = group / cols * span;
            let x1 = (x0 + span).min(width);
            let y1 = (y0 + span).min(height);
            let mut owners = vec_with_capacity_fallible(budget.is_some(), (x1 - x0) * (y1 - y0))?;
            let mut stats = Stats::default();
            for y in y0..y1 {
                check_stop(stop)?;
                for x in x0..x1 {
                    if !layout.is_first(x, y) {
                        continue;
                    }
                    let strategy = layout.raw_strategy(x, y);
                    let seed = field[y * width + x];
                    let mut owner = Owner::new(x, y, strategy, seed);
                    let raw = usize::from(strategy);
                    if COVERED_X[raw].max(COVERED_Y[raw]) >= 4 {
                        let baseline = quote(scratch, x, y, strategy, seed);
                        if baseline.is_finite() {
                            stats.eligible += 1;
                            let step = (seed / 8).max(1);
                            for (index, qf) in
                                [seed.saturating_sub(step).max(1), seed.saturating_add(step)]
                                    .into_iter()
                                    .enumerate()
                            {
                                if qf != seed {
                                    let cost = quote(scratch, x, y, strategy, qf) - baseline;
                                    if cost.is_finite() {
                                        owner.qf[index + 1] = qf;
                                        owner.costs[index + 1] = cost;
                                    }
                                }
                            }
                        }
                    }
                    owners.push(owner);
                }
            }
            let first_level = i32::from(layout.strategy_code(x0, y0));
            choose(&mut owners, first_level, policy, &|left, qf| {
                lambda * bits(left, qf)
            });
            let mut before = first_level;
            let mut after = first_level;
            for owner in &owners {
                let qf = owner.qf[owner.choice];
                stats.owners += 1;
                stats.changed += usize::from(owner.qf[0] != qf);
                stats.before_bits += bits(before, owner.qf[0]);
                stats.after_bits += bits(after, qf);
                stats.cost_delta += owner.costs[owner.choice];
                before = owner.level(0);
                after = owner.level(owner.choice);
            }
            stats.cost_delta += lambda * (stats.after_bits - stats.before_bits);
            Ok((owners, stats))
        },
    );
    let groups: Vec<_> = groups.into_iter().collect::<Result<_>>()?;
    check_stop(stop)?;
    let mut stats = Stats::default();
    for (owners, group) in groups {
        stats.owners += group.owners;
        stats.eligible += group.eligible;
        stats.changed += group.changed;
        stats.before_bits += group.before_bits;
        stats.after_bits += group.after_bits;
        stats.cost_delta += group.cost_delta;
        for owner in owners {
            if owner.choice == 0 {
                continue;
            }
            let qf = owner.qf[owner.choice];
            let raw = usize::from(owner.strategy);
            for y in owner.y..owner.y + COVERED_Y[raw] {
                let index = y * width + owner.x;
                field[index..index + COVERED_X[raw]].fill(qf);
                scaled[index..index + COVERED_X[raw]].fill(qf as f32 * scale);
            }
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::{Owner, Policy, choose};

    #[test]
    fn causal_quantizers_match_an_exhaustive_group_and_keep_fixed_owners() {
        let price = |left: i32, qf: u8| f64::from((left - (i32::from(qf) - 1)).abs());
        let make = || {
            let mut group = [
                Owner::new(0, 0, 0, 1),
                Owner::new(1, 0, 0, 7),
                Owner::new(2, 0, 0, 7),
            ];
            group[1].qf[1] = 3;
            group[2].qf[1] = 3;
            group[1].costs[1] = 0.5;
            group[2].costs[1] = 0.5;
            group
        };
        let score = |owners: &[Owner], choices: [usize; 3]| {
            let mut left = 1;
            let mut cost = 0.0;
            for (owner, choice) in owners.iter().zip(choices) {
                cost += owner.costs[choice] + price(left, owner.qf[choice]);
                left = owner.level(choice);
            }
            cost
        };
        let mut group = make();
        let mut minimum = f64::INFINITY;
        for a in 0..3 {
            for b in 0..3 {
                minimum = minimum.min(score(&group, [0, a, b]));
            }
        }
        choose(&mut group, 1, Policy::Causal, &price);
        let choices = [group[0].choice, group[1].choice, group[2].choice];
        assert_eq!(choices, [0, 1, 1]);
        assert_eq!(score(&group, choices), minimum);

        let mut group = make();
        choose(&mut group, 1, Policy::Independent, &price);
        assert_eq!(
            [group[0].choice, group[1].choice, group[2].choice],
            [0, 1, 0]
        );
    }
}
