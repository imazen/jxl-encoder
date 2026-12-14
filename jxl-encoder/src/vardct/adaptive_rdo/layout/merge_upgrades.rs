// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Score the original 16px shortlist against the layout left by subdivision.

use super::super::madd;
use super::{
    AcStrategyMap, BlockRegion, COVERED_X, COVERED_Y, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT16X16, Search, TILINGS, fine_pair, shapes_of,
};

pub(super) const MIN_DISTANCE: f32 = 2.0;

const SITES: [(usize, usize, u8); 5] = [
    (0, 0, RAW_STRATEGY_DCT16X16),
    (0, 0, RAW_STRATEGY_DCT16X8),
    (1, 0, RAW_STRATEGY_DCT16X8),
    (0, 0, RAW_STRATEGY_DCT8X16),
    (0, 1, RAW_STRATEGY_DCT8X16),
];

#[derive(Default)]
pub(super) struct Shortlist {
    // Five candidate bits per aligned 2×2 cell in the 8×8 tile.
    masks: [u8; 16],
}

impl Shortlist {
    pub(super) fn record(&mut self, x: usize, y: usize, raw: [f32; 5], incumbent: [f32; 5]) {
        let mut mask = 0;
        for (k, (raw, incumbent)) in raw.into_iter().zip(incumbent).enumerate() {
            mask |= u8::from(raw < incumbent) << k;
        }
        self.masks[(y % 8) / 2 * 4 + (x % 8) / 2] = mask;
    }

    pub(super) fn apply(
        &self,
        search: &mut Search<'_>,
        map: &mut AcStrategyMap,
        tile: BlockRegion,
        fine: &[fine_pair::Proposal],
    ) {
        let distance = search.costs.params.distance;
        let t = ((distance - MIN_DISTANCE) / (4.0 - MIN_DISTANCE)).clamp(0.0, 1.0);
        let margin = madd(t, 1.05 - 1.0, 1.0);
        for (cell, &mask) in self.masks.iter().enumerate() {
            if mask == 0 {
                continue;
            }
            let (x, y) = (tile.x + 2 * (cell % 4), tile.y + 2 * (cell / 4));
            debug_assert!(x + 2 <= tile.x + tile.w && y + 2 <= tile.y + tile.h);
            let mut costs = [None; 4];
            let gains = core::array::from_fn(|k| {
                let (dx, dy, strategy) = SITES[k];
                let region = BlockRegion {
                    x: x + dx,
                    y: y + dy,
                    w: COVERED_X[strategy as usize],
                    h: COVERED_Y[strategy as usize],
                };
                if mask & (1 << k) == 0
                    || (map.is_first(region.x, region.y)
                        && map.raw_strategy(region.x, region.y) == strategy)
                    || fine.iter().any(|p| p.overlaps(region))
                    || !self_contained(map, region)
                {
                    return f32::NEG_INFINITY;
                }
                let merged = search
                    .reconstruction(region.x, region.y, strategy)
                    .cost(distance);
                let mut incumbent = 0.0;
                for by in region.y..region.y + region.h {
                    for bx in region.x..region.x + region.w {
                        if map.is_first(bx, by) {
                            let slot = (by - y) * 2 + bx - x;
                            incumbent += *costs[slot].get_or_insert_with(|| {
                                search
                                    .reconstruction(bx, by, map.raw_strategy(bx, by))
                                    .cost(distance)
                            });
                        }
                    }
                }
                incumbent - merged / margin
            });
            let mask = choose_partition(gains);
            for shape in shapes_of(mask) {
                let (dx, dy, strategy) = SITES[shape];
                map.set(x + dx, y + dy, strategy);
            }
        }
    }
}

fn self_contained(map: &AcStrategyMap, region: BlockRegion) -> bool {
    let right = region.x + region.w;
    let bottom = region.y + region.h;
    let mut area = 0;
    for y in region.y..bottom {
        for x in region.x..right {
            if map.is_first(x, y) {
                let (w, h) = (map.covered_blocks_x(x, y), map.covered_blocks_y(x, y));
                if x + w > right || y + h > bottom {
                    return false;
                }
                area += w * h;
            }
        }
    }
    area == region.w * region.h
}

/// The non-overlapping set of shortlisted sites with the largest positive
/// total gain, or 0 when no set gains anything.
fn choose_partition(gains: [f32; 5]) -> u8 {
    let mut winner = (0, 0.0);
    for tiling in TILINGS {
        let total: f32 = shapes_of(tiling).map(|shape| gains[shape]).sum();
        if total > winner.1 {
            winner = (tiling, total);
        }
    }
    winner.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_can_outscore_the_square_and_keep_source_tie_order() {
        assert_eq!(choose_partition([10.0, 6.0, 5.0, 5.0, 6.0]), 6);
        assert_eq!(choose_partition([11.0, 6.0, 5.0, 5.0, 6.0]), 1);
        assert_eq!(choose_partition([0.0, -1.0, 0.0, -1.0, 0.0]), 0);
    }

    #[test]
    fn merge_cannot_overwrite_an_owner_crossing_its_boundary() {
        let mut map = AcStrategyMap::new_dct8(4, 4);
        map.set(0, 1, RAW_STRATEGY_DCT16X8);
        let between = BlockRegion {
            x: 0,
            y: 0,
            w: 2,
            h: 2,
        };
        let below = BlockRegion { y: 2, ..between };
        assert!(!self_contained(&map, between));
        assert!(!self_contained(&map, below));
        map.set(0, 0, RAW_STRATEGY_DCT16X8);
        map.set(0, 2, RAW_STRATEGY_DCT16X8);
        assert!(self_contained(&map, between));
        assert!(self_contained(&map, below));
    }

    #[test]
    fn shortlist_uses_unbiased_cost_and_strict_admission() {
        let mut shortlist = Shortlist::default();
        shortlist.record(10, 12, [4.0, 1.0, 2.0, 3.0, 2.0], [4.0, 2.0, 2.0, 2.0, 3.0]);
        assert_eq!(shortlist.masks[9], 0b1_0010);
        assert_eq!(shortlist.masks.iter().filter(|&&mask| mask != 0).count(), 1);
    }
}
