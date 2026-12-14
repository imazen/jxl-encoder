// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::super::super::ac_strategy::{
    AcStrategyMap, COVERED_X, COVERED_Y, RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT8,
    RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16,
    RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT32X32,
    RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32, RAW_STRATEGY_IDENTITY,
};
use super::{BlockRegion, Search, for_each_dyadic};
use alloc::vec::Vec;

const SIDE: usize = 8;
const CELLS: usize = SIDE * SIDE;
const NODES: usize = CELLS * 4 * 4;
const ABSENT: u8 = u8::MAX;
const NO_TILE: u16 = u16::MAX;
// The reference allows up to 0.001 weighted rounding error per 8x8 SSIM window.
const ROUNDING: f32 = 0.001 * (0.30 + 1.0 + 0.28);
const SPLITS: [Split; 2] = [Split::X, Split::Y];

#[derive(Clone, Copy)]
struct Region {
    x: usize,
    y: usize,
    lx: usize,
    ly: usize,
}

impl Region {
    fn new(x: usize, y: usize, w: usize, h: usize) -> Self {
        Self {
            x,
            y,
            lx: w.ilog2() as usize,
            ly: h.ilog2() as usize,
        }
    }

    fn slot(self) -> usize {
        (self.ly * 4 + self.lx) * CELLS + self.y * SIDE + self.x
    }

    fn split(self, axis: Split) -> Option<(Self, Self)> {
        match axis {
            Split::X if self.lx > 0 => {
                let left = Self {
                    lx: self.lx - 1,
                    ..self
                };
                Some((
                    left,
                    Self {
                        x: self.x + (1 << left.lx),
                        ..left
                    },
                ))
            }
            Split::Y if self.ly > 0 => {
                let top = Self {
                    ly: self.ly - 1,
                    ..self
                };
                Some((
                    top,
                    Self {
                        y: self.y + (1 << top.ly),
                        ..top
                    },
                ))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
enum Split {
    X,
    Y,
}

#[derive(Clone, Copy)]
enum Decision {
    Split(Split),
    Tile(u16),
    Empty,
}

impl Decision {
    fn priority(self) -> u8 {
        match self {
            Self::Split(Split::X) => 0,
            Self::Split(Split::Y) => 1,
            Self::Tile(_) => 2,
            Self::Empty => 3,
        }
    }
}

#[derive(Clone, Copy)]
struct Winner {
    score: f32,
    decision: Decision,
}

const EMPTY: Winner = Winner {
    score: f32::INFINITY,
    decision: Decision::Empty,
};

struct Tile {
    strategy: u8,
    region: Region,
    score: f32,
}

#[derive(Clone, Copy)]
struct Node {
    direct: [u16; 2],
    best: Winner,
    lower: f32,
    failed: f32,
}

const NODE: Node = Node {
    direct: [NO_TILE; 2],
    best: EMPTY,
    lower: f32::INFINITY,
    failed: f32::NEG_INFINITY,
};

#[derive(Default)]
pub(super) struct Planner {
    nodes: Vec<Node>,
    tiles: Vec<Tile>,
}

impl Planner {
    fn reset(&mut self) {
        self.nodes.resize(NODES, NODE);
        self.nodes.fill(NODE);
        self.tiles.clear();
    }

    fn add(&mut self, strategy: u8, region: Region, lower: f32) {
        let node = &mut self.nodes[region.slot()];
        let arm = usize::from(node.direct[0] != NO_TILE);
        debug_assert_eq!(node.direct[arm], NO_TILE);
        node.direct[arm] = self.tiles.len() as u16;
        node.lower = node.lower.min(lower);
        self.tiles.push(Tile {
            strategy,
            region,
            score: f32::NAN,
        });
    }

    fn bound(&mut self, width: usize, height: usize) {
        for_each_dyadic(width, height, |lx, ly, x, y| {
            let r = Region { x, y, lx, ly };
            let mut lower = self.nodes[r.slot()].lower;
            for axis in SPLITS {
                if let Some((a, b)) = r.split(axis) {
                    lower = lower
                        .min((self.nodes[a.slot()].lower + self.nodes[b.slot()].lower).next_down());
                }
            }
            self.nodes[r.slot()].lower = lower;
        });
    }

    fn search(&mut self, r: Region, cap: f32, score: &mut impl FnMut(u8, Region) -> f32) -> Winner {
        let node = self.nodes[r.slot()];
        if node.best.score.is_finite() {
            return if node.best.score <= cap {
                node.best
            } else {
                EMPTY
            };
        }
        if node.lower > cap || node.failed >= cap {
            return EMPTY;
        }
        let mut best = EMPTY;
        for i in node.direct.into_iter().filter(|&i| i != NO_TILE) {
            let tile = &mut self.tiles[usize::from(i)];
            if tile.score.is_nan() {
                tile.score = score(tile.strategy, tile.region);
                debug_assert!(tile.score >= node.lower, "rate bound exceeds measured cost");
            }
            if tile.score <= cap && tile.score < best.score {
                best = Winner {
                    score: tile.score,
                    decision: Decision::Tile(i),
                };
            }
        }
        // Retain the published split-X, split-Y, then direct-transform tie order.
        // Slack covers f32 rounding when subtracting one half from the cap.
        let remaining = |limit: f32, other: f32| {
            (limit - other).next_up().next_up() + (limit.abs() + other.abs()) * (4.0 * f32::EPSILON)
        };
        for axis in SPLITS {
            let Some((a, b)) = r.split(axis) else {
                continue;
            };
            let limit = cap.min(best.score);
            let lower_a = self.nodes[a.slot()].lower;
            let lower_b = self.nodes[b.slot()].lower;
            if lower_a + lower_b > limit {
                continue;
            }
            let first = self.search(a, remaining(limit, lower_b), score).score;
            if !first.is_finite() {
                continue;
            }
            let second = self.search(b, remaining(limit, first), score).score;
            let score = first + second;
            let decision = Decision::Split(axis);
            if score <= cap
                && (score < best.score
                    || (score == best.score && decision.priority() < best.decision.priority()))
            {
                best = Winner { score, decision };
            }
        }
        let node = &mut self.nodes[r.slot()];
        if best.score.is_finite() {
            node.best = best;
            node.lower = best.score;
        } else {
            node.failed = cap;
        }
        best
    }

    fn write(&self, r: Region, origin: (usize, usize), map: &mut AcStrategyMap) {
        match self.nodes[r.slot()].best.decision {
            Decision::Tile(i) => map.set(
                origin.0 + r.x,
                origin.1 + r.y,
                self.tiles[usize::from(i)].strategy,
            ),
            Decision::Split(axis) => {
                let (a, b) = r.split(axis).expect("partition split");
                self.write(a, origin, map);
                self.write(b, origin, map);
            }
            Decision::Empty => unreachable!("complete partition"),
        }
    }

    pub(super) fn downgrade(
        &mut self,
        search: &mut Search<'_>,
        map: &mut AcStrategyMap,
        tile: BlockRegion,
        owner: BlockRegion,
        strategy: u8,
        leaves: &[u8; CELLS],
    ) {
        self.reset();
        let distance = search.costs.params.distance;
        let incumbent = search
            .reconstruction(owner.x, owner.y, strategy)
            .cost(distance);
        let lambda = super::super::reconstruction::lambda(distance);
        let metadata = lambda * super::super::reconstruction::METADATA_BITS;
        for dy in 0..owner.h {
            for dx in 0..owner.w {
                let (x, y) = (owner.x + dx, owner.y + dy);
                let leaf = leaves[(y - tile.y) * SIDE + x - tile.x];
                for raw in [
                    RAW_STRATEGY_DCT8,
                    if leaf == RAW_STRATEGY_DCT8 {
                        ABSENT
                    } else {
                        leaf
                    },
                    RAW_STRATEGY_DCT16X8,
                    RAW_STRATEGY_DCT8X16,
                    RAW_STRATEGY_DCT16X16,
                    RAW_STRATEGY_DCT32X16,
                    RAW_STRATEGY_DCT16X32,
                    RAW_STRATEGY_DCT32X32,
                    RAW_STRATEGY_DCT32X8,
                    RAW_STRATEGY_DCT8X32,
                    RAW_STRATEGY_DCT64X32,
                    RAW_STRATEGY_DCT32X64,
                ] {
                    if raw == ABSENT {
                        continue;
                    }
                    let (w, h) = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
                    if dx + w > owner.w
                        || dy + h > owner.h
                        || (w, h) == (owner.w, owner.h)
                        || !dx.is_multiple_of(w)
                        || !dy.is_multiple_of(h)
                    {
                        continue;
                    }
                    let q = search.group_quant(x, y, w, h);
                    let min_rate = search
                        .rates
                        .as_ref()
                        .and_then(|rates| rates.quote(raw, q, distance))
                        .map_or(0.0, |quote| quote.minimum(w * h));
                    let lower =
                        (metadata + lambda * min_rate - ROUNDING * (w * h) as f32).next_down();
                    self.add(raw, Region::new(dx, dy, w, h), lower);
                }
            }
        }
        self.bound(owner.w, owner.h);
        let root = Region::new(0, 0, owner.w, owner.h);
        let best = self.search(root, incumbent, &mut |raw, r| {
            let arm = search.reconstruction(owner.x + r.x, owner.y + r.y, raw);
            if matches!(raw, RAW_STRATEGY_IDENTITY | RAW_STRATEGY_DCT2X2) {
                arm.fine_cost(distance, true)
            } else {
                arm.cost(distance)
            }
        });
        if best.score < incumbent {
            self.write(root, (owner.x, owner.y), map);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_search_uses_the_same_tie_order_with_or_without_pruning() {
        for (w, h) in [(8, 4), (4, 8), (8, 8)] {
            let root = Region::new(0, 0, w, h);
            let mut planner = Planner::default();
            planner.reset();
            for y in 0..h {
                for x in 0..w {
                    planner.add(RAW_STRATEGY_DCT8, Region::new(x, y, 1, 1), 1.0);
                    if x % 2 == 0 {
                        planner.add(RAW_STRATEGY_DCT8X16, Region::new(x, y, 2, 1), 2.0);
                    }
                }
            }
            let mut calls = 0;
            planner.bound(w, h);
            let score = &mut |_, r: Region| {
                calls += 1;
                (1usize << (r.lx + r.ly)) as f32
            };
            assert!(
                !planner
                    .search(root, (w * h - 1) as f32, score)
                    .score
                    .is_finite()
            );
            assert_eq!(calls, 0);
            let best = planner.search(root, (w * h) as f32, &mut |_, r| {
                (1usize << (r.lx + r.ly)) as f32
            });
            assert_eq!(best.score, (w * h) as f32);
            let mut map = AcStrategyMap::new_dct8(w, h);
            planner.write(root, (0, 0), &mut map);
            assert!((0..h).all(|y| (0..w).all(|x| map.raw_strategy(x, y) == RAW_STRATEGY_DCT8)));
        }
    }
}
