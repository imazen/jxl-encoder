// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Bottom-up 2D guillotine split/merge retile planner over a transform-closed CfL tile.
//!
//! Covers an `<= 8x8`-block tile using flat L1-resident DP arrays (`36 * 36 = 1296`
//! sub-rectangles, zero inner-loop heap allocations) across all native `AcStrategy`
//! shapes (`DCT8`, retained 1x1 leaves, `16x8`, `8x16`, `16x16`, `32x8`, `8x32`,
//! `32x16`, `16x32`, `32x32`, and larger incumbent tiles).

use alloc::vec::Vec;

use super::super::super::ac_strategy::{
    AcStrategyMap, COVERED_X, COVERED_Y, NUM_RAW_STRATEGIES, RAW_STRATEGY_DCT2X2,
    RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16,
    RAW_STRATEGY_DCT32X32, RAW_STRATEGY_IDENTITY,
};
use super::{BlockRegion, Search};
use crate::error::{Result, check_stop};

const MAX_SIDE: usize = 8;
const MAX_CELLS: usize = MAX_SIDE * MAX_SIDE;
const AXIS_SPANS: usize = MAX_SIDE * (MAX_SIDE + 1) / 2; // 36
const SUBRECT_SLOTS: usize = AXIS_SPANS * AXIS_SPANS; // 1296

/// Action tag encoding for the guillotine DP table:
/// - `0`: infeasible
/// - `1..=TILE_TAG_LIMIT`: single tile index `tag - 1`
/// - `VERT_CUT_BASE + cut`: vertical split at relative offset `cut in 1..w`
/// - `HORIZ_CUT_BASE + cut`: horizontal split at relative offset `cut in 1..h`
const TILE_TAG_LIMIT: u16 = 512;
const VERT_CUT_BASE: u16 = TILE_TAG_LIMIT + 1;
const HORIZ_CUT_BASE: u16 = VERT_CUT_BASE + MAX_SIDE as u16;

/// Multi-block rectangular & square DCT strategies evaluated at all fitting positions.
const MULTI_BLOCK_STRATEGIES: [u8; 8] = [
    RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT8X16,
    RAW_STRATEGY_DCT16X16,
    RAW_STRATEGY_DCT32X8,
    RAW_STRATEGY_DCT8X32,
    RAW_STRATEGY_DCT32X16,
    RAW_STRATEGY_DCT16X32,
    RAW_STRATEGY_DCT32X32,
];

/// Map a 1D interval `(start, len)` within `0..=MAX_SIDE` to a unique index in `0..36`.
#[inline]
const fn span_id(start: usize, len: usize) -> usize {
    // Prefix sum of counts for lengths `1..(len)`: sum_{k=1}^{len-1} (MAX_SIDE + 1 - k).
    let prev = len - 1;
    prev * (2 * MAX_SIDE + 2 - len) / 2 + start
}

/// Flat index in `0..1296` for sub-rectangle `(x, y, w, h)` within an `<= 8x8` tile.
#[inline]
const fn rect_slot(x: usize, y: usize, w: usize, h: usize) -> usize {
    span_id(y, h) * AXIS_SPANS + span_id(x, w)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlacedTile {
    x: u8,
    y: u8,
    raw: u8,
    cost_bits: u32,
}

impl PlacedTile {
    #[inline]
    fn new(x: usize, y: usize, raw: u8, cost: f32) -> Self {
        Self {
            x: x as u8,
            y: y as u8,
            raw,
            cost_bits: cost.to_bits(),
        }
    }

    #[inline]
    fn cost(self) -> f32 {
        f32::from_bits(self.cost_bits)
    }

    #[inline]
    fn w(self) -> usize {
        COVERED_X[usize::from(self.raw)]
    }

    #[inline]
    fn h(self) -> usize {
        COVERED_Y[usize::from(self.raw)]
    }

    #[inline]
    fn cell_index(self) -> usize {
        usize::from(self.y) * MAX_SIDE + usize::from(self.x)
    }
}

/// A complete non-overlapping tiling of one transform-closed CfL tile.
pub(in crate::vardct) struct TileTrial {
    pub(in crate::vardct) origin: (usize, usize),
    #[cfg_attr(
        not(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        )),
        allow(dead_code)
    )]
    pub(in crate::vardct) shape: (usize, usize),
    owners: [u8; MAX_CELLS],
}

impl TileTrial {
    pub(in crate::vardct) fn owners(&self) -> impl Iterator<Item = (usize, usize, u8)> + '_ {
        self.owners
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, raw)| raw != u8::MAX)
            .map(|(cell, raw)| {
                (
                    self.origin.0 + cell % MAX_SIDE,
                    self.origin.1 + cell / MAX_SIDE,
                    raw,
                )
            })
    }

    pub(super) fn uses_tables(&self, mask: u32) -> bool {
        self.owners()
            .any(|(_, _, raw)| crate::vardct::quant::matrix_slot_mask(raw) & mask != 0)
    }
}

/// Reusable bottom-up 2D guillotine DP planner (zero per-tile heap allocations).
pub(super) struct Planner {
    tiles: Vec<PlacedTile>,
    incumbent: Vec<PlacedTile>,
    selected: Vec<PlacedTile>,
    dp_cost: [f64; SUBRECT_SLOTS],
    dp_action: [u16; SUBRECT_SLOTS],
}

impl Planner {
    pub(super) fn new() -> Self {
        Self {
            tiles: Vec::with_capacity(416),
            incumbent: Vec::with_capacity(MAX_CELLS),
            selected: Vec::with_capacity(MAX_CELLS),
            dp_cost: [f64::INFINITY; SUBRECT_SLOTS],
            dp_action: [0; SUBRECT_SLOTS],
        }
    }

    fn reset(&mut self) {
        self.tiles.clear();
        self.incumbent.clear();
        self.selected.clear();
    }

    #[inline]
    fn push_tile(&mut self, tile: PlacedTile) {
        self.tiles.push(tile);
    }

    /// Solve optimal 2D guillotine partition over `(0..width, 0..height)` in flat L1 tables.
    fn solve_guillotine(&mut self, width: usize, height: usize) -> f64 {
        debug_assert!((1..=MAX_SIDE).contains(&width) && (1..=MAX_SIDE).contains(&height));
        debug_assert!(self.tiles.len() <= usize::from(TILE_TAG_LIMIT));

        // Reset only sub-rectangles inside `(width, height)`.
        for h in 1..=height {
            for w in 1..=width {
                for y in 0..=height - h {
                    for x in 0..=width - w {
                        let s = rect_slot(x, y, w, h);
                        self.dp_cost[s] = f64::INFINITY;
                        self.dp_action[s] = 0;
                    }
                }
            }
        }

        // Seed each rectangle with its cheapest single-tile cover.
        for (idx, &tile) in self.tiles.iter().enumerate() {
            let cost = f64::from(tile.cost());
            if !cost.is_finite() {
                continue;
            }
            let s = rect_slot(usize::from(tile.x), usize::from(tile.y), tile.w(), tile.h());
            if cost < self.dp_cost[s] {
                self.dp_cost[s] = cost;
                self.dp_action[s] = (idx + 1) as u16;
            }
        }

        // Bottom-up merge over increasing rectangle dimensions.
        for h in 1..=height {
            for w in 1..=width {
                if w == 1 && h == 1 {
                    continue;
                }
                for y in 0..=height - h {
                    for x in 0..=width - w {
                        let s = rect_slot(x, y, w, h);
                        let mut best_cost = self.dp_cost[s];
                        let mut best_act = self.dp_action[s];

                        for cut in 1..w {
                            let c = self.dp_cost[rect_slot(x, y, cut, h)]
                                + self.dp_cost[rect_slot(x + cut, y, w - cut, h)];
                            if c < best_cost {
                                best_cost = c;
                                best_act = VERT_CUT_BASE + cut as u16;
                            }
                        }
                        for cut in 1..h {
                            let c = self.dp_cost[rect_slot(x, y, w, cut)]
                                + self.dp_cost[rect_slot(x, y + cut, w, h - cut)];
                            if c < best_cost {
                                best_cost = c;
                                best_act = HORIZ_CUT_BASE + cut as u16;
                            }
                        }

                        self.dp_cost[s] = best_cost;
                        self.dp_action[s] = best_act;
                    }
                }
            }
        }

        self.dp_cost[rect_slot(0, 0, width, height)]
    }

    /// Reconstruct the winning non-overlapping tiles iteratively using a small stack.
    fn extract_solution(&mut self, width: usize, height: usize) {
        self.selected.clear();
        let mut stack = [(0usize, 0usize, 0usize, 0usize); MAX_CELLS];
        let mut sp = 1usize;
        stack[0] = (0, 0, width, height);

        while sp > 0 {
            sp -= 1;
            let (x, y, w, h) = stack[sp];
            let act = self.dp_action[rect_slot(x, y, w, h)];
            debug_assert!(act != 0, "infeasible sub-rectangle in finite DP solution");
            if act <= TILE_TAG_LIMIT {
                self.selected.push(self.tiles[usize::from(act - 1)]);
            } else if act >= HORIZ_CUT_BASE {
                let cut = usize::from(act - HORIZ_CUT_BASE);
                stack[sp] = (x, y + cut, w, h - cut);
                stack[sp + 1] = (x, y, w, cut);
                sp += 2;
            } else {
                let cut = usize::from(act - VERT_CUT_BASE);
                stack[sp] = (x + cut, y, w - cut, h);
                stack[sp + 1] = (x, y, cut, h);
                sp += 2;
            }
        }
    }

    pub(super) fn retile(
        &mut self,
        search: &mut Search<'_>,
        map: &AcStrategyMap,
        region: BlockRegion,
        retained: &[u8; MAX_CELLS],
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Option<TileTrial>> {
        self.reset();
        let distance = search.costs.params.distance;
        let (width, height) = (region.w, region.h);

        let eval_tile = |search: &mut Search<'_>, x: usize, y: usize, raw: u8| -> PlacedTile {
            let entry = search.reconstruction(region.x + x, region.y + y, raw);
            let cost = if matches!(raw, RAW_STRATEGY_IDENTITY | RAW_STRATEGY_DCT2X2) {
                entry.fine_cost(distance, true)
            } else {
                entry.cost(distance)
            };
            PlacedTile::new(x, y, raw, cost)
        };

        let mut evaluated_mask = [0u64; NUM_RAW_STRATEGIES];

        // 1. Evaluate 1x1 block candidates (DCT8, incumbent 1x1, and retained leaf).
        for y in 0..height {
            check_stop(stop)?;
            for x in 0..width {
                let inc_raw = map.raw_strategy(region.x + x, region.y + y);
                let is_anchor = map.is_first(region.x + x, region.y + y);
                let leaf_raw = retained[y * MAX_SIDE + x];

                let mut best_1x1 = eval_tile(search, x, y, RAW_STRATEGY_DCT8);
                let mut inc_1x1 = (inc_raw == RAW_STRATEGY_DCT8).then_some(best_1x1);

                for cand_raw in [inc_raw, leaf_raw] {
                    if cand_raw == RAW_STRATEGY_DCT8
                        || COVERED_X[usize::from(cand_raw)] * COVERED_Y[usize::from(cand_raw)] != 1
                    {
                        continue;
                    }
                    let tile = eval_tile(search, x, y, cand_raw);
                    if cand_raw == inc_raw {
                        inc_1x1 = Some(tile);
                    }
                    if tile.cost() < best_1x1.cost() {
                        best_1x1 = tile;
                    }
                    if inc_raw == leaf_raw {
                        break;
                    }
                }
                if is_anchor && let Some(t) = inc_1x1 {
                    self.incumbent.push(t);
                }
                self.push_tile(best_1x1);
                evaluated_mask[usize::from(best_1x1.raw)] |= 1u64 << (y * MAX_SIDE + x);
            }
        }

        // 2. Evaluate all fitting multi-block DCT shapes up to 32x32.
        for &raw in &MULTI_BLOCK_STRATEGIES {
            check_stop(stop)?;
            let tw = COVERED_X[usize::from(raw)];
            let th = COVERED_Y[usize::from(raw)];
            if tw > width || th > height {
                continue;
            }
            for y in 0..=height - th {
                for x in 0..=width - tw {
                    let tile = eval_tile(search, x, y, raw);
                    if map.is_first(region.x + x, region.y + y)
                        && map.raw_strategy(region.x + x, region.y + y) == raw
                    {
                        self.incumbent.push(tile);
                    }
                    self.push_tile(tile);
                    evaluated_mask[usize::from(raw)] |= 1u64 << (y * MAX_SIDE + x);
                }
            }
        }

        // 3. Include any larger incumbent strategy (e.g. 64x64 / 64x32) at its existing origin.
        for y in 0..height {
            for x in 0..width {
                let raw = map.raw_strategy(region.x + x, region.y + y);
                let bit = 1u64 << (y * MAX_SIDE + x);
                if COVERED_X[usize::from(raw)] * COVERED_Y[usize::from(raw)] <= 1
                    || (evaluated_mask[usize::from(raw)] & bit) != 0
                    || !map.is_first(region.x + x, region.y + y)
                {
                    continue;
                }
                let tile = eval_tile(search, x, y, raw);
                self.incumbent.push(tile);
                self.push_tile(tile);
            }
        }

        debug_assert_eq!(
            self.incumbent.iter().map(|t| t.w() * t.h()).sum::<usize>(),
            width * height
        );

        let incumbent_total: f64 = self.incumbent.iter().map(|t| f64::from(t.cost())).sum();
        let best_total = self.solve_guillotine(width, height);
        if !best_total.is_finite() || best_total >= incumbent_total {
            return Ok(None);
        }

        self.extract_solution(width, height);

        // Compare only changed tiles so identical shared owners cancel cleanly in f32.
        let tile_masks = |list: &[PlacedTile]| -> [u64; NUM_RAW_STRATEGIES] {
            let mut m = [0u64; NUM_RAW_STRATEGIES];
            for &t in list {
                m[usize::from(t.raw)] |= 1u64 << t.cell_index();
            }
            m
        };
        let old_mask = tile_masks(&self.incumbent);
        let new_mask = tile_masks(&self.selected);
        let diff_sum = |list: &[PlacedTile], other: &[u64; NUM_RAW_STRATEGIES]| -> f32 {
            list.iter()
                .filter(|t| ((other[usize::from(t.raw)] >> t.cell_index()) & 1) == 0)
                .map(|t| t.cost())
                .sum()
        };
        let gain = diff_sum(&self.incumbent, &new_mask) - diff_sum(&self.selected, &old_mask);
        if gain <= 0.0 {
            return Ok(None);
        }

        let mut owners = [u8::MAX; MAX_CELLS];
        for &tile in &self.selected {
            owners[tile.cell_index()] = tile.raw;
        }
        Ok(Some(TileTrial {
            origin: (region.x, region.y),
            shape: (width, height),
            owners,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guillotine_dp_solves_non_overlapping_optimal_cover() {
        let mut planner = Planner::new();
        planner.reset();
        for y in 0..2 {
            for x in 0..3 {
                planner.push_tile(PlacedTile::new(x, y, RAW_STRATEGY_DCT8, 3.0));
            }
        }
        // `DCT8X16` (2x1) overlaps `DCT16X16` (2x2 at x=1); optimal is 2xDCT8 (x=0) + DCT16X16 = 8.0.
        planner.push_tile(PlacedTile::new(0, 0, RAW_STRATEGY_DCT8X16, 1.0));
        planner.push_tile(PlacedTile::new(1, 0, RAW_STRATEGY_DCT16X16, 2.0));

        let cost = planner.solve_guillotine(3, 2);
        assert_eq!(cost, 8.0);
        planner.extract_solution(3, 2);

        let mut covered = 0u64;
        for &tile in &planner.selected {
            for y in usize::from(tile.y)..usize::from(tile.y) + tile.h() {
                let row_bits = ((1u64 << tile.w()) - 1) << (y * MAX_SIDE + usize::from(tile.x));
                assert_eq!(covered & row_bits, 0, "overlapping tiles produced");
                covered |= row_bits;
            }
        }
        assert_eq!(covered, 0x0707);
    }

    #[test]
    fn guillotine_dp_combines_horizontal_and_vertical_merges_on_8x8() {
        let mut planner = Planner::new();
        planner.reset();
        for y in 0..8 {
            for x in 0..8 {
                planner.push_tile(PlacedTile::new(x, y, RAW_STRATEGY_DCT8, 2.0));
            }
        }
        // Four cheap 4x4 (32x32) quadrants costing 5.0 each beat 64xDCT8 (128.0).
        for qy in [0, 4] {
            for qx in [0, 4] {
                planner.push_tile(PlacedTile::new(qx, qy, RAW_STRATEGY_DCT32X32, 5.0));
            }
        }
        let cost = planner.solve_guillotine(8, 8);
        assert_eq!(cost, 20.0);
        planner.extract_solution(8, 8);
        assert_eq!(planner.selected.len(), 4);
    }
}
