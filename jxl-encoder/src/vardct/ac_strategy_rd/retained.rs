// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Child owners and quantizers saved before the initial 64-family merge.

use alloc::vec::Vec;

use crate::vardct::ac_strategy::{COVERED_X, COVERED_Y};

#[derive(Clone, Copy)]
pub(in crate::vardct) struct Child {
    pub(in crate::vardct) x: u8,
    pub(in crate::vardct) y: u8,
    pub(in crate::vardct) strategy: u8,
    pub(in crate::vardct) qf: u8,
}

pub(in crate::vardct) struct Cover {
    key: (usize, usize, u8),
    children: Vec<Child>,
    mean_qf: u32,
}

impl Cover {
    pub(in crate::vardct) fn children(&self) -> &[Child] {
        &self.children
    }

    /// Scale the entire retained field while preserving different child
    /// quantizers. The bracket value denotes the area-weighted mean.
    pub(in crate::vardct) fn scaled_qf(&self, child: Child, bracket_qf: u8) -> u8 {
        ((u32::from(child.qf) * u32::from(bracket_qf) + self.mean_qf / 2) / self.mean_qf)
            .clamp(1, 255) as u8
    }
}

#[derive(Default)]
pub(in crate::vardct) struct Plan {
    covers: Vec<Cover>,
}

impl Plan {
    pub(super) fn push(
        &mut self,
        x: usize,
        y: usize,
        strategy: u8,
        children: impl Iterator<Item = Child>,
    ) {
        let children = children.collect::<Vec<_>>();
        let parent_area = area(strategy);
        let weighted = children
            .iter()
            .map(|c| area(c.strategy) * u32::from(c.qf))
            .sum::<u32>();
        self.covers.push(Cover {
            key: (y, x, strategy),
            children,
            mean_qf: ((weighted + parent_area / 2) / parent_area).max(1),
        });
    }

    pub(super) fn sort(&mut self) {
        self.covers.sort_unstable_by_key(|cover| cover.key);
    }

    pub(in crate::vardct) fn get(&self, x: usize, y: usize, strategy: u8) -> Option<&Cover> {
        let index = self
            .covers
            .binary_search_by_key(&(y, x, strategy), |cover| cover.key)
            .ok()?;
        Some(&self.covers[index])
    }
}

fn area(strategy: u8) -> u32 {
    let raw = usize::from(strategy);
    (COVERED_X[raw] * COVERED_Y[raw]) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vardct::ac_strategy::{RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT64X32};

    #[test]
    fn retargets_saved_quantizers_without_flattening_them() {
        let mut plan = Plan::default();
        let left = Child {
            x: 0,
            y: 0,
            strategy: RAW_STRATEGY_DCT32X32,
            qf: 16,
        };
        let right = Child {
            x: 4,
            qf: 48,
            ..left
        };
        plan.push(8, 4, RAW_STRATEGY_DCT64X32, [left, right].into_iter());
        plan.push(0, 0, RAW_STRATEGY_DCT64X32, [left, right].into_iter());
        plan.sort();

        let cover = plan.get(8, 4, RAW_STRATEGY_DCT64X32).unwrap();
        assert_eq!((cover.children()[0].x, cover.children()[1].x), (0, 4));
        assert_eq!(
            (cover.scaled_qf(left, 64), cover.scaled_qf(right, 64)),
            (32, 96)
        );
        assert_eq!(
            (cover.scaled_qf(left, 1), cover.scaled_qf(right, 255)),
            (1, 255)
        );
        assert!(plan.get(8, 4, RAW_STRATEGY_DCT32X32).is_none());
    }
}
