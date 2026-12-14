// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::fine_pair;
use super::{
    AcStrategyMap, BlockRegion, COVERED, COVERED_X, COVERED_Y, RAW_STRATEGY_DCT2X2,
    RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16,
    RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X16, RAW_STRATEGY_IDENTITY, Search, for_each_dyadic,
};
use crate::error::Result;
use alloc::vec::Vec;

#[derive(Clone, Copy)]
struct Plan {
    cost: f32,
    owners: [u8; 16],
}

impl Plan {
    const EMPTY: Self = Self {
        cost: f32::INFINITY,
        owners: [COVERED; 16],
    };

    fn join(self, rhs: Self) -> Self {
        let mut owners = self.owners;
        for (owner, other) in owners.iter_mut().zip(rhs.owners) {
            if other != COVERED {
                *owner = other;
            }
        }
        Self {
            cost: self.cost + rhs.cost,
            owners,
        }
    }
}

struct Subdivision {
    plans: [Plan; 9 * 16],
}

impl Subdivision {
    fn new() -> Self {
        Self {
            plans: [Plan::EMPTY; 9 * 16],
        }
    }

    fn slot(lx: usize, ly: usize, x: usize, y: usize) -> usize {
        (ly * 3 + lx) * 16 + y * 4 + x
    }

    fn offer(&mut self, x: usize, y: usize, w: usize, h: usize, cost: f32, strategy: u8) {
        let slot = Self::slot(w.ilog2() as usize, h.ilog2() as usize, x, y);
        if cost < self.plans[slot].cost {
            let mut plan = Plan::EMPTY;
            plan.cost = cost;
            plan.owners[y * 4 + x] = strategy;
            self.plans[slot] = plan;
        }
    }

    fn finish(mut self, width: usize, height: usize) -> Plan {
        for_each_dyadic(width, height, |lx, ly, x, y| {
            let here = Self::slot(lx, ly, x, y);
            // The two halves of the rectangle at `here`, each at level `(hx, hy)`,
            // the second one offset by `(dx, dy)`.
            let halves = |hx: usize, hy: usize, dx: usize, dy: usize| {
                self.plans[Self::slot(hx, hy, x, y)]
                    .join(self.plans[Self::slot(hx, hy, x + dx, y + dy)])
            };
            // Tie order: the vertical cut, then the horizontal cut, then the
            // direct transform; a later candidate must be strictly cheaper.
            let mut best = if lx > 0 {
                halves(lx - 1, ly, 1 << (lx - 1), 0)
            } else {
                Plan::EMPTY
            };
            if ly > 0 {
                let stacked = halves(lx, ly - 1, 0, 1 << (ly - 1));
                if stacked.cost < best.cost {
                    best = stacked;
                }
            }
            let direct = self.plans[here];
            self.plans[here] = if direct.cost < best.cost {
                direct
            } else {
                best
            };
        });
        self.plans[Self::slot(width.ilog2() as usize, height.ilog2() as usize, 0, 0)]
    }
}

fn fits(x: usize, y: usize, w: usize, h: usize, width: usize, height: usize) -> bool {
    x + w <= width
        && y + h <= height
        && x.is_multiple_of(w)
        && y.is_multiple_of(h)
        && (w, h) != (width, height)
}

fn subdivide(
    search: &mut Search<'_>,
    map: &mut AcStrategyMap,
    tile: BlockRegion,
    retained: &[u8; 64],
    owner: BlockRegion,
    strategy: u8,
) {
    let BlockRegion {
        x,
        y,
        w: width,
        h: height,
    } = owner;
    let distance = search.costs.params.distance;
    let merged = search.reconstruction(x, y, strategy).cost(distance);
    let mut subdivision = Subdivision::new();
    let mut tiled = 0.0;
    for dy in 0..height {
        for dx in 0..width {
            let (cx, cy) = (x + dx, y + dy);
            let cost = search
                .reconstruction(cx, cy, RAW_STRATEGY_DCT8)
                .cost(distance);
            tiled += cost;
            subdivision.offer(dx, dy, 1, 1, cost, RAW_STRATEGY_DCT8);
            let leaf = retained[(cy - tile.y) * 8 + cx - tile.x];
            for candidate in [
                leaf,
                RAW_STRATEGY_DCT16X8,
                RAW_STRATEGY_DCT8X16,
                RAW_STRATEGY_DCT16X16,
                RAW_STRATEGY_DCT32X16,
                RAW_STRATEGY_DCT16X32,
            ] {
                if candidate == RAW_STRATEGY_DCT8 {
                    continue;
                }
                let w = COVERED_X[candidate as usize];
                let h = COVERED_Y[candidate as usize];
                if fits(dx, dy, w, h, width, height) {
                    let score = search.reconstruction(cx, cy, candidate);
                    let cost = if matches!(candidate, RAW_STRATEGY_IDENTITY | RAW_STRATEGY_DCT2X2) {
                        score.fine_cost(distance, true)
                    } else {
                        score.cost(distance)
                    };
                    subdivision.offer(dx, dy, w, h, cost, candidate);
                }
            }
        }
    }
    let plan = subdivision.finish(width, height);
    if plan.cost < tiled {
        if plan.cost < merged {
            for (i, leaf) in plan.owners.into_iter().enumerate() {
                if leaf != COVERED {
                    map.set(x + i % 4, y + i / 4, leaf);
                }
            }
        }
    } else if tiled < merged {
        for dy in 0..height {
            for dx in 0..width {
                map.set(x + dx, y + dy, RAW_STRATEGY_DCT8);
            }
        }
    }
}

fn choose(merged_cost: f32, tiled_cost: f32, child_cost: f32, child: [u8; 2]) -> Option<[u8; 2]> {
    if child_cost < tiled_cost {
        (child_cost < merged_cost).then_some(child)
    } else {
        (tiled_cost < merged_cost).then_some([RAW_STRATEGY_DCT8; 2])
    }
}

/// Compare ordinary reconstruction subdivisions of original owners through 32 pixels.
pub(super) fn downgrade(
    search: &mut Search<'_>,
    map: &mut AcStrategyMap,
    tile: BlockRegion,
    retained: &[u8; 64],
    large: &mut super::recon64::Planner,
    fine_pairs: &mut Vec<fine_pair::Proposal>,
) -> Result<()> {
    let distance = search.costs.params.distance;
    let tile_fine_start = fine_pairs.len();
    let mut original = [COVERED; 64];
    for dy in 0..tile.h {
        for dx in 0..tile.w {
            if map.is_first(tile.x + dx, tile.y + dy) {
                original[dy * 8 + dx] = map.raw_strategy(tile.x + dx, tile.y + dy);
            }
        }
    }
    for y in tile.y..tile.y + tile.h {
        for x in tile.x..tile.x + tile.w {
            let strategy = original[(y - tile.y) * 8 + x - tile.x];
            if strategy == COVERED {
                continue;
            }
            let w = COVERED_X[strategy as usize];
            let h = COVERED_Y[strategy as usize];
            if w.max(h) == 8 {
                large.downgrade(
                    search,
                    map,
                    tile,
                    BlockRegion { x, y, w, h },
                    strategy,
                    retained,
                );
                continue;
            }
            if w * h > 2 && w <= 4 && h <= 4 {
                subdivide(
                    search,
                    map,
                    tile,
                    retained,
                    BlockRegion { x, y, w, h },
                    strategy,
                );
                continue;
            }
            if !matches!(strategy, RAW_STRATEGY_DCT16X8 | RAW_STRATEGY_DCT8X16) {
                continue;
            }

            let owner = BlockRegion { x, y, w, h };
            let mut merged_error = [[0.0; 128]; 3];
            let errors = (distance <= 3.0).then(|| {
                let [x, y, b] = &mut merged_error;
                [&mut x[..], &mut y[..], &mut b[..]]
            });
            let merged = search.reconstruction_with_error(x, y, strategy, errors);
            let merged_cost = merged.cost(distance);
            let second_x = x + COVERED_X[strategy as usize] - 1;
            let second_y = y + COVERED_Y[strategy as usize] - 1;
            let sites = [(x, y), (second_x, second_y)];
            let mut tiled = [0.0; 2];
            let mut child = [RAW_STRATEGY_DCT8; 2];
            let mut child_costs = [0.0; 2];
            let mut retained_costs = [merged; 2];
            for (i, (cx, cy)) in sites.into_iter().enumerate() {
                let baseline = search.reconstruction(cx, cy, RAW_STRATEGY_DCT8);
                let dct8 = baseline.cost(distance);
                retained_costs[i] = baseline;
                tiled[i] = dct8;
                child_costs[i] = dct8;
                let leaf = retained[(cy - tile.y) * 8 + cx - tile.x];
                if leaf == RAW_STRATEGY_DCT8 {
                    continue;
                }
                let score = search.reconstruction(cx, cy, leaf);
                retained_costs[i] = score;
                let cost = if matches!(leaf, RAW_STRATEGY_IDENTITY | RAW_STRATEGY_DCT2X2) {
                    score.fine_cost(distance, true)
                } else {
                    score.cost(distance)
                };
                if cost < dct8 {
                    child[i] = leaf;
                    child_costs[i] = cost;
                }
            }

            if distance <= 3.0
                && let Some((fine, benefit)) = fine_pair::choose(
                    owner,
                    search.costs.image,
                    distance,
                    merged,
                    &merged_error,
                    || {
                        sites.map(|(cx, cy)| {
                            fine_pair::STRATEGIES.map(|strategy| {
                                let mut error = [[0.0; 64]; 3];
                                let [x, y, b] = &mut error;
                                let cost = search.reconstruction_with_error(
                                    cx,
                                    cy,
                                    strategy,
                                    Some([x, y, b]),
                                );
                                fine_pair::Arm { cost, error }
                            })
                        })
                    },
                    retained_costs,
                )
            {
                fine_pairs.try_reserve(1)?;
                let proposal = fine_pair::Proposal {
                    region: owner,
                    merge: strategy,
                    merge_quant: search.group_quant(x, y, w, h),
                    fine,
                    benefit,
                };
                proposal.install(map);
                fine_pairs.push(proposal);
                continue;
            }
            if let Some(plan) = choose(
                merged_cost,
                tiled[0] + tiled[1],
                child_costs[0] + child_costs[1],
                child,
            ) {
                for ((cx, cy), leaf) in sites.into_iter().zip(plan) {
                    map.set(cx, cy, leaf);
                }
            }
        }
    }

    // A split may expose DCT8 again even though its original structural
    // selection was overwritten by the merge. ExtraSlow readmits the fine
    // family only on these newly available owners.
    if distance <= 5.0 {
        for (i, strategy) in original.into_iter().enumerate() {
            if strategy == COVERED {
                continue;
            }
            let w = COVERED_X[strategy as usize];
            let h = COVERED_Y[strategy as usize];
            if w * h == 1 || w.max(h) > 4 {
                continue;
            }
            let (x, y) = (tile.x + i % 8, tile.y + i / 8);
            for dy in 0..h {
                for dx in 0..w {
                    let (bx, by) = (x + dx, y + dy);
                    let site = BlockRegion {
                        x: bx,
                        y: by,
                        w: 1,
                        h: 1,
                    };
                    if map.raw_strategy(bx, by) == RAW_STRATEGY_DCT8
                        && !fine_pairs[tile_fine_start..]
                            .iter()
                            .any(|p| p.overlaps(site))
                    {
                        map.set(bx, by, search.leaf(bx, by).strategy);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vardct::ac_strategy::RAW_STRATEGY_DCT8X4;

    #[test]
    fn adaptive_rdo_reconstruction_subdivision_replays_reference_plan() {
        // The extracted ExtraSlow planner used these costs in candidate order.
        // The last case ties every tiling; a mixed plan is selected in case 3.
        const E: u8 = COVERED;
        let cases = [
            (
                4,
                2,
                1,
                11.875f32,
                [3, E, 3, E, E, E, E, E, E, E, E, E, E, E, E, E],
            ),
            (
                2,
                4,
                2,
                16.5,
                [3, E, E, E, E, E, E, E, 3, E, E, E, E, E, E, E],
            ),
            (
                4,
                4,
                3,
                19.125,
                [5, E, 1, E, E, E, 1, E, E, E, 1, E, E, E, 1, E],
            ),
            (4, 4, 4, 48.0, [0; 16]),
        ];
        for (width, height, seed, cost, expected) in cases {
            let mut subdivision = Subdivision::new();
            for y in 0..height {
                for x in 0..width {
                    subdivision.offer(x, y, 1, 1, 3.0, 0);
                    for (id, w, h) in [(1, 2, 1), (2, 1, 2), (3, 2, 2), (4, 4, 2), (5, 2, 4)] {
                        if !fits(x, y, w, h, width, height) {
                            continue;
                        }
                        let cost = if seed == 4 {
                            (w * h) as f32 * 3.0
                        } else {
                            ((x * 13 + y * 3 + id as usize * 7 + seed * 5) % 47) as f32 / 8.0
                                + (w * h) as f32
                        };
                        subdivision.offer(x, y, w, h, cost, id);
                    }
                }
            }
            let plan = subdivision.finish(width, height);
            assert_eq!(plan.cost.to_bits(), cost.to_bits());
            assert_eq!(plan.owners, expected);
        }
    }

    #[test]
    fn adaptive_rdo_pair_rerank_replays_reference_costs_in_both_orientations() {
        // Pinned ExtraSlow 11612-medium owner costs, at distance 1.
        let cases = [
            ([0x40890264, 0x4085f833, 0x4085f833], [0, 0], Some([0, 0])),
            ([0x408afba1, 0x40655211, 0x40655211], [0, 0], Some([0, 0])),
            (
                [0x4044a8e8, 0x40731fb3, 0x40414154],
                [RAW_STRATEGY_DCT8X4, 0],
                Some([RAW_STRATEGY_DCT8X4, 0]),
            ),
            (
                [0x40a5d93b, 0x40b35c3c, 0x409b7fe0],
                [RAW_STRATEGY_DCT8X4, 0],
                Some([RAW_STRATEGY_DCT8X4, 0]),
            ),
            ([0x408afb74, 0x408b81f8, 0x408b81f8], [0, 0], None),
            ([0x402c0268, 0x4053e764, 0x4053e764], [0, 0], None),
        ];
        for (costs, child, expected) in cases {
            let [merged, tiled, split] = costs.map(f32::from_bits);
            assert_eq!(choose(merged, tiled, split, child), expected);
        }
        assert_eq!(choose(1.0, 1.0, 1.0, [1, 2]), None);
        assert_eq!(choose(2.0, 1.0, 1.0, [1, 2]), Some([0, 0]));
    }
}
