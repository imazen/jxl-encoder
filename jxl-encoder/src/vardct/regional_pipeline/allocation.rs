// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Exchange quantizer precision within independently coded AC groups.

use alloc::vec::Vec;

use crate::error::{Result, check_stop};
use crate::vardct::common::{GROUP_DIM_IN_BLOCKS, div_ceil};

#[derive(Clone, Copy)]
struct Move {
    owner: usize,
    target: f64,
    weight: f64,
    lower: f64,
    upper: f64,
}

impl Move {
    fn at(self, shift: f64) -> f64 {
        (self.target - shift).clamp(self.lower, self.upper)
    }
}

#[derive(Default)]
pub(in crate::vardct) struct AllocationStats {
    pub(in crate::vardct) groups: usize,
    pub(in crate::vardct) changed_owners: usize,
    pub(in crate::vardct) max_relative_drift: f64,
}

/// Shift every requested log-precision move in a group by a common amount.
/// With frozen rate derivatives, the clamped moves then sum to zero bits.
fn equilibrium(moves: &[Move]) -> f64 {
    let mut lo = moves
        .iter()
        .map(|m| m.target - m.upper)
        .fold(f64::INFINITY, f64::min);
    let mut hi = moves
        .iter()
        .map(|m| m.target - m.lower)
        .fold(f64::NEG_INFINITY, f64::max);
    for _ in 0..20 {
        let mid = (lo + hi) * 0.5;
        let drift = moves.iter().map(|m| m.weight * m.at(mid)).sum::<f64>();
        if drift > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}

pub(in crate::vardct) fn apply(
    field: &mut [f32],
    blocks: (usize, usize),
    owners: &[(usize, usize, usize, usize)],
    moves: &[f64],
    slopes: &[f64],
    bounds: (f32, f32),
    stop: Option<&dyn enough::Stop>,
) -> Result<AllocationStats> {
    let (xb, yb) = blocks;
    let cols = div_ceil(xb, GROUP_DIM_IN_BLOCKS);
    let rows = div_ceil(yb, GROUP_DIM_IN_BLOCKS);
    let mut groups = vec![Vec::new(); cols * rows];
    for (owner, (&(x, y, _, _), (&target, &weight))) in
        owners.iter().zip(moves.iter().zip(slopes)).enumerate()
    {
        let base = field[y * xb + x].max(1e-6);
        // Keeping the current point legal guarantees an attainable zero drift.
        let lower = f64::from(bounds.0 / base).ln().min(0.0);
        let upper = f64::from(bounds.1 / base).ln().max(0.0);
        let index = (y / GROUP_DIM_IN_BLOCKS) * cols + x / GROUP_DIM_IN_BLOCKS;
        groups[index].push(Move {
            owner,
            target,
            weight,
            lower,
            upper,
        });
    }
    let mut stats = AllocationStats::default();
    for moves in groups {
        check_stop(stop)?;
        let weight_sum: f64 = moves.iter().map(|m| m.weight).sum();
        if weight_sum <= 0.0 {
            continue;
        }
        stats.groups += 1;
        let shift = equilibrium(&moves);
        let mut drift = 0.0;
        for change in moves {
            let (x, y, w, h) = owners[change.owner];
            let base = field[y * xb + x];
            let next = (f64::from(base) * change.at(shift).exp()) as f32;
            stats.changed_owners += usize::from(next.to_bits() != base.to_bits());
            drift += change.weight * (f64::from(next) / f64::from(base)).ln();
            for dy in y..y + h {
                field[dy * xb + x..dy * xb + x + w].fill(next);
            }
        }
        stats.max_relative_drift = stats.max_relative_drift.max(drift.abs() / weight_sum);
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_coding_groups_each_keep_their_own_clamped_budget() {
        let mut field = [4.0; 34];
        let owners = [(0, 0, 16, 1), (16, 0, 16, 1), (32, 0, 1, 1), (33, 0, 1, 1)];
        let stats = apply(
            &mut field,
            (34, 1),
            &owners,
            &[0.9, -0.2, -0.1, 0.4],
            &[2.0, 3.0, 2.0, 1.0],
            (3.75, 4.4),
            None,
        )
        .unwrap();
        assert_eq!(stats.groups, 2);
        assert_eq!(stats.changed_owners, 4);
        assert!(stats.max_relative_drift < 2e-6);
        assert!(field[..16].iter().all(|&q| q == field[0] && q > 4.0));
        assert!(field[16..32].iter().all(|&q| q == field[16] && q < 4.0));
        assert!(field[32] < 4.0 && field[33] > 4.0);
    }
}
