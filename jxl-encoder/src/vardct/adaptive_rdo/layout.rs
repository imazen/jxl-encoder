// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! The ExtraSlow coefficient layout hierarchy.

mod fine_pair;
mod matrix_overhead;
mod merge_upgrades;
mod pilot;
mod qf_refine;
mod rates;
mod recon64;
mod reconstruction_rerank;
mod retile;
mod strips;

use alloc::sync::Arc;

pub(super) use rates::Quote;
use rates::Rates;
pub(in crate::vardct) use retile::TileTrial;

use super::super::ac_strategy::{
    AcStrategyMap, COVERED_X, COVERED_Y, RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV3, RAW_STRATEGY_DCT2X2,
    RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X4,
    RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32,
    RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32,
    RAW_STRATEGY_DCT64X64, RAW_STRATEGY_IDENTITY,
};
use super::super::chroma_from_luma::CflMap;
use super::super::frame::DistanceParams;
use super::Opsin;
use super::layout_cost::Costs;
use crate::budget::MemoryBudget;
use crate::error::{Result, check_stop};

const COVERED: u8 = u8::MAX;

/// The four quadrants of an aligned 2×2 cell, as bits in raster order
/// (bit 0 top left, bit 3 bottom right), covered by each merge shape. Every
/// per-shape array (`merges`, `accept`, merge sites, upgrade gains) uses this
/// order: the square, the left and right columns, the top and bottom rows.
const SHAPE_QUADRANTS: [u8; 5] = [0b1111, 0b0101, 0b1010, 0b0011, 0b1100];

/// Every non-empty combination of merge shapes (bit `k` set = shape `k`
/// used) in which no two shapes share a quadrant, in increasing bit order.
/// That order is also the tie order: an earlier tiling keeps an equal score.
const TILINGS: [u8; 7] = disjoint_tilings();

const fn disjoint_tilings() -> [u8; 7] {
    let mut found = [0; 7];
    let mut used = 0;
    let mut set = 1u8;
    while set < 1 << SHAPE_QUADRANTS.len() {
        let (mut covered, mut overlap, mut shape) = (0u8, false, 0);
        while shape < SHAPE_QUADRANTS.len() {
            if set >> shape & 1 == 1 {
                overlap |= covered & SHAPE_QUADRANTS[shape] != 0;
                covered |= SHAPE_QUADRANTS[shape];
            }
            shape += 1;
        }
        if !overlap {
            found[used] = set;
            used += 1;
        }
        set += 1;
    }
    assert!(used == found.len());
    found
}

/// Shape indices present in a tiling, ascending.
fn shapes_of(tiling: u8) -> impl Iterator<Item = usize> {
    (0..SHAPE_QUADRANTS.len()).filter(move |&shape| tiling >> shape & 1 == 1)
}

/// Quadrants a tiling replaces with merged transforms.
fn quadrants_of(tiling: u8) -> u8 {
    shapes_of(tiling).fold(0, |covered, shape| covered | SHAPE_QUADRANTS[shape])
}

/// Add `values` over the quadrants in `quadrants` onto `start`, in raster order.
fn quadrant_sum(start: f32, values: [f32; 4], quadrants: u8) -> f32 {
    let mut sum = start;
    for (quadrant, value) in values.into_iter().enumerate() {
        if quadrants >> quadrant & 1 == 1 {
            sum += value;
        }
    }
    sum
}

/// Visit every dyadic sub-rectangle of a `width`×`height` grid (both powers of
/// two) as `(lx, ly, x, y)`, where the rectangle is `2^lx`×`2^ly` at `(x, y)`.
/// Rectangles come in increasing order of `lx + ly`, so both halves of any
/// rectangle, whichever way it is cut, are visited before it.
fn for_each_dyadic(width: usize, height: usize, mut visit: impl FnMut(usize, usize, usize, usize)) {
    debug_assert!(width.is_power_of_two() && height.is_power_of_two());
    let (wide, tall) = (width.ilog2() as usize, height.ilog2() as usize);
    for level in 0..=wide + tall {
        for lx in level.saturating_sub(tall)..=level.min(wide) {
            let ly = level - lx;
            let across = width >> lx;
            for index in 0..across * (height >> ly) {
                visit(lx, ly, (index % across) << lx, (index / across) << ly);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Leaf {
    strategy: u8,
    cost: f32,
}

fn fine_candidate(identity: f32, dct2: f32, incumbent: f32) -> Option<Leaf> {
    // ExtraSlow uses the full reconstruction rerank. Testing the
    // coefficient runner-up is a substitute for tiers without that pass.
    let (strategy, cost) = if identity < dct2 {
        (RAW_STRATEGY_IDENTITY, identity)
    } else {
        (RAW_STRATEGY_DCT2X2, dct2)
    };
    (cost < incumbent).then_some(Leaf { strategy, cost })
}

struct SuperPlan {
    grid: [u8; 4],
    cost: f32,
    leaf_total: f32,
}

#[derive(Clone, Copy)]
struct Merge {
    bias: [f32; 4],
    accept: [f32; 4],
    risk: bool,
    accept_64: [f32; 2],
}

impl Merge {
    fn at(distance: f32) -> Self {
        let fraction = (distance - 0.5).clamp(0.0, 1.0);
        let fade = ((distance - 1.0) / 3.0).clamp(0.0, 1.0);
        let lerp = |(fine, base): (f32, f32)| fine + fraction * (base - fine);
        let mut bias = [
            (1.026_200_7, 0.915),
            (1.205_927_5, 1.05),
            (1.326_520_2, 1.02),
            (1.205_927_5, 1.06),
        ]
        .map(lerp);
        let mut accept = [
            (0.014_500_806, 0.0288),
            (0.192_438_88, 0.048),
            (0.161_916_72, 0.29),
            (0.213_985_08, 0.234),
        ]
        .map(|endpoints| 1.0 - lerp(endpoints) * (1.0 - fade * (1.0 - 0.82)));
        let vlq = ((distance - 4.0) / 3.5).clamp(0.0, 1.0);
        let blend = |a: f32, b: f32| a + vlq * (b - a);
        let loosen = if distance >= 1.5 { 0.94 } else { 1.0 };
        // The source applies the square loosening after interpolation.
        bias = core::array::from_fn(|i| blend(bias[i], [0.86, 0.880, 1.180, 0.867][i]));
        bias[3] *= loosen;
        accept = core::array::from_fn(|i| blend(accept[i], [1.002, 0.933, 0.637, 0.97075][i]));
        Self {
            bias,
            accept,
            risk: distance < 1.75,
            accept_64: [blend(0.945, 0.973), blend(0.642, 0.736)],
        }
    }

    fn gate(self, kind: usize, minimum: f32, maximum: f32, area: f32) -> f32 {
        let accept = self.accept[kind];
        if self.risk && minimum > 0.0 {
            let spread = maximum / minimum - 1.0;
            accept * jxl_simd::fast_pow2f(-core::f32::consts::LOG2_E * area * spread)
        } else {
            accept
        }
    }
}

struct Search<'a> {
    costs: Costs<'a>,
    quant: &'a [u8],
    width: usize,
    merge: Merge,
    afv_bias: f32,
    structural_leaves: bool,
    rectangles: bool,
    merge_32: bool,
    dct64: bool,
    fine_mosaic: bool,
    rates: Option<Arc<Rates>>,
}

impl Search<'_> {
    fn merged_quant(&self, x: usize, y: usize, width: usize, height: usize) -> (u8, u8, u32) {
        let (mut min, mut max, mut sum) = (u8::MAX, u8::MIN, 0);
        for iy in y..y + height {
            let start = iy * self.width + x;
            for &q in &self.quant[start..start + width] {
                min = min.min(q);
                max = max.max(q);
                sum += u32::from(q);
            }
        }
        (min, max, sum)
    }

    fn group_quant(&self, x: usize, y: usize, w: usize, h: usize) -> u8 {
        let (_, max, sum) = self.merged_quant(x, y, w, h);
        super::aq::aggregate(max, sum, w * h, self.costs.params.distance)
    }

    fn evaluate(&mut self, x: usize, y: usize, strategy: u8) -> f32 {
        let w = COVERED_X[strategy as usize];
        let h = COVERED_Y[strategy as usize];
        let raw = self.group_quant(x, y, w, h);
        let quote = self
            .rates
            .as_ref()
            .and_then(|rates| rates.quote(strategy, raw, self.costs.params.distance));
        self.costs.evaluate(x, y, strategy, raw, quote)
    }

    fn reconstruction(&mut self, x: usize, y: usize, strategy: u8) -> super::reconstruction::Recon {
        self.reconstruction_with_error(x, y, strategy, None)
    }

    fn reconstruction_with_error(
        &mut self,
        x: usize,
        y: usize,
        strategy: u8,
        error: Option<[&mut [f32]; 3]>,
    ) -> super::reconstruction::Recon {
        let w = COVERED_X[strategy as usize];
        let h = COVERED_Y[strategy as usize];
        let raw = self.group_quant(x, y, w, h);
        let quote = self
            .rates
            .as_ref()
            .and_then(|rates| rates.quote(strategy, raw, self.costs.params.distance));
        self.costs
            .reconstruction_with_error(x, y, strategy, raw, quote, error)
    }

    fn leaf(&mut self, bx: usize, by: usize) -> Leaf {
        let dct8 = self.evaluate(bx, by, RAW_STRATEGY_DCT8);
        let mut best = Leaf {
            strategy: RAW_STRATEGY_DCT8,
            cost: dct8,
        };
        if self.structural_leaves {
            for (strategy, bias) in [
                (RAW_STRATEGY_DCT4X4, 1.33),
                (RAW_STRATEGY_DCT4X8, 1.09),
                (RAW_STRATEGY_DCT8X4, 1.09),
                (RAW_STRATEGY_AFV0, self.afv_bias),
                (RAW_STRATEGY_AFV0 + 1, self.afv_bias),
                (RAW_STRATEGY_AFV0 + 2, self.afv_bias),
                (RAW_STRATEGY_AFV0 + 3, self.afv_bias),
            ] {
                let cost = bias * self.evaluate(bx, by, strategy);
                if cost < best.cost {
                    best = Leaf { strategy, cost };
                }
            }
        }
        if self.fine_mosaic
            && self.rates.is_some()
            && let Some(fine) = self.fine_leaf(bx, by, best.cost)
        {
            best = fine;
        }
        best
    }

    fn fine_leaf(&mut self, bx: usize, by: usize, incumbent: f32) -> Option<Leaf> {
        let distance = self.costs.params.distance;
        if distance > 5.0 {
            return None;
        }
        let favor = (5.0 - distance) * 0.2;
        let favor = 0.4 * favor * favor * (distance / 1.75).clamp(0.0, 1.0);
        let identity = (1.042_754_3 / 0.8 - favor) * self.evaluate(bx, by, RAW_STRATEGY_IDENTITY);
        let dct2 = (0.95 / 0.8 - favor) * self.evaluate(bx, by, RAW_STRATEGY_DCT2X2);
        let leaf = fine_candidate(identity, dct2, incumbent)?;
        let dct8 = self
            .reconstruction(bx, by, RAW_STRATEGY_DCT8)
            .leaf_cost(distance);
        let cost = self
            .reconstruction(bx, by, leaf.strategy)
            .fine_leaf_cost(distance, self.rates.is_some());
        (cost < dct8 * 0.98).then_some(leaf)
    }

    fn super_block(
        &mut self,
        x: usize,
        y: usize,
        leaves: [Leaf; 4],
        upgrades: Option<&mut merge_upgrades::Shortlist>,
    ) -> SuperPlan {
        let [a, b, c, d] = leaves.map(|leaf| leaf.cost);
        let costs = [a + c, b + d, a + b, c + d];
        let leaf_total = costs[0] + costs[1];
        if !self.rectangles {
            let square_raw = self.evaluate(x, y, RAW_STRATEGY_DCT16X16);
            let square = self.merge.bias[1] * square_raw;
            let (min, max, _) = self.merged_quant(x, y, 2, 2);
            let scale = self.costs.params.scale;
            let gate = self
                .merge
                .gate(1, f32::from(min) * scale, f32::from(max) * scale, 1.0);
            if square < leaf_total && square < leaf_total * gate {
                return SuperPlan {
                    grid: [RAW_STRATEGY_DCT16X16, COVERED, COVERED, COVERED],
                    leaf_total,
                    cost: square,
                };
            }
            return SuperPlan {
                grid: leaves.map(|leaf| leaf.strategy),
                cost: leaf_total,
                leaf_total,
            };
        }
        let sites = [
            (x, y, RAW_STRATEGY_DCT16X8),
            (x + 1, y, RAW_STRATEGY_DCT16X8),
            (x, y, RAW_STRATEGY_DCT8X16),
            (x, y + 1, RAW_STRATEGY_DCT8X16),
        ];
        let raw = sites.map(|(x, y, strategy)| self.evaluate(x, y, strategy));
        let rects = raw.map(|cost| self.merge.bias[0] * cost);
        let place: [bool; 4] = core::array::from_fn(|i| rects[i] < costs[i] * self.merge.accept[0]);
        let arms: [f32; 4] = core::array::from_fn(|i| if place[i] { rects[i] } else { costs[i] });
        let vertical = arms[0] + arms[1];
        let horizontal = arms[2] + arms[3];

        let square_raw = self.evaluate(x, y, RAW_STRATEGY_DCT16X16);
        let square = self.merge.bias[1] * square_raw;
        if let Some(upgrades) = upgrades {
            let [left, right, top, bottom] = raw;
            let [lc, rc, tc, bc] = costs;
            upgrades.record(
                x,
                y,
                [square_raw, left, right, top, bottom],
                [leaf_total, lc, rc, tc, bc],
            );
        }
        let (min, max, _) = self.merged_quant(x, y, 2, 2);
        let scale = self.costs.params.scale;
        let gate = self
            .merge
            .gate(1, f32::from(min) * scale, f32::from(max) * scale, 1.0);
        let cost = vertical.min(horizontal);
        if square < cost && square < leaf_total * gate {
            return SuperPlan {
                grid: [RAW_STRATEGY_DCT16X16, COVERED, COVERED, COVERED],
                leaf_total,
                cost: square,
            };
        }
        let mut grid = leaves.map(|leaf| leaf.strategy);
        if vertical <= horizontal {
            for i in 0..2 {
                if place[i] {
                    grid[i] = RAW_STRATEGY_DCT16X8;
                    grid[i + 2] = COVERED;
                }
            }
        } else {
            for i in 0..2 {
                if place[i + 2] {
                    grid[i * 2] = RAW_STRATEGY_DCT8X16;
                    grid[i * 2 + 1] = COVERED;
                }
            }
        }
        SuperPlan {
            grid,
            cost,
            leaf_total,
        }
    }

    fn region_32(
        &mut self,
        x: usize,
        y: usize,
        children: &[SuperPlan; 4],
        map: &mut AcStrategyMap,
    ) -> f32 {
        let child_costs = children.each_ref().map(|plan| plan.cost);
        if !self.merge_32 {
            for (i, plan) in children.iter().enumerate() {
                commit_super_block(map, x + (i % 2) * 2, y + (i / 2) * 2, plan);
            }
            return child_costs.into_iter().sum();
        }
        if !self.rectangles {
            let square = self.merge.bias[3] * self.evaluate(x, y, RAW_STRATEGY_DCT32X32);
            let (min, max, _) = self.merged_quant(x, y, 4, 4);
            let accept = self.merge.gate(3, f32::from(min), f32::from(max), 2.0);
            let incumbent: f32 = child_costs.into_iter().sum();
            let leaf_total: f32 = children.iter().map(|p| p.leaf_total).sum();
            if square < incumbent && square < leaf_total * accept {
                map.set(x, y, RAW_STRATEGY_DCT32X32);
                return square;
            }
            for (i, plan) in children.iter().enumerate() {
                commit_super_block(map, x + (i % 2) * 2, y + (i / 2) * 2, plan);
            }
            return incumbent;
        }
        let sites = [
            (x, y, RAW_STRATEGY_DCT32X32),
            (x, y, RAW_STRATEGY_DCT32X16),
            (x + 2, y, RAW_STRATEGY_DCT32X16),
            (x, y, RAW_STRATEGY_DCT16X32),
            (x, y + 2, RAW_STRATEGY_DCT16X32),
        ];
        let mut merges = sites.map(|(x, y, strategy)| self.evaluate(x, y, strategy));
        merges[0] *= self.merge.bias[3];
        for cost in &mut merges[1..] {
            *cost *= self.merge.bias[2];
        }
        let (min, max, _) = self.merged_quant(x, y, 4, 4);
        let accept = |kind| self.merge.gate(kind, f32::from(min), f32::from(max), 2.0);
        let mask = choose_partition(
            child_costs,
            children.each_ref().map(|plan| plan.leaf_total),
            merges,
            [accept(3), accept(2), accept(2), accept(2), accept(2)],
        );
        let merged = quadrants_of(mask);
        for (i, plan) in children.iter().enumerate() {
            if merged >> i & 1 == 0 {
                commit_super_block(map, x + (i % 2) * 2, y + (i / 2) * 2, plan);
            }
        }
        for shape in shapes_of(mask) {
            let (mx, my, strategy) = sites[shape];
            map.set(mx, my, strategy);
        }
        tiling_cost(child_costs, merges, mask)
    }

    fn region_64(&mut self, x: usize, y: usize, costs: [f32; 4], map: &mut AcStrategyMap) {
        let [a, b, c, d] = costs;
        let incumbent = [a + c, b + d, a + b, c + d];
        let baseline = a + b + c + d;
        let sites = [
            (x, y, RAW_STRATEGY_DCT64X32),
            (x + 4, y, RAW_STRATEGY_DCT64X32),
            (x, y, RAW_STRATEGY_DCT32X64),
            (x, y + 4, RAW_STRATEGY_DCT32X64),
        ];
        let rects = sites.map(|(x, y, strategy)| self.evaluate(x, y, strategy));
        let [square_accept, rect_accept] = self.merge.accept_64;
        let place: [bool; 4] = core::array::from_fn(|i| rects[i] < incumbent[i] * rect_accept);
        let arms: [f32; 4] = core::array::from_fn(|i| {
            if place[i] {
                rects[i] / rect_accept
            } else {
                incumbent[i]
            }
        });
        let tall = arms[0] + arms[1];
        let wide = arms[2] + arms[3];
        let square = self.evaluate(x, y, RAW_STRATEGY_DCT64X64) / square_accept;

        if square < baseline && square <= tall && square <= wide {
            map.set(x, y, RAW_STRATEGY_DCT64X64);
        } else {
            let selected = if tall < baseline && tall <= wide {
                0..2
            } else if wide < baseline {
                2..4
            } else {
                0..0
            };
            for index in selected.filter(|&index| place[index]) {
                let (x, y, strategy) = sites[index];
                map.set(x, y, strategy);
            }
        }
    }

    fn select_quad(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        map: &mut AcStrategyMap,
        retained: &mut [u8; 64],
        mut upgrades: Option<&mut merge_upgrades::Shortlist>,
    ) -> Option<f32> {
        let mut leaves = [[Leaf {
            strategy: RAW_STRATEGY_DCT8,
            cost: 0.0,
        }; 4]; 4];
        for (dy, row) in leaves[..h].iter_mut().enumerate() {
            for (dx, leaf) in row[..w].iter_mut().enumerate() {
                *leaf = self.leaf(x + dx, y + dy);
                retained[((y % 8) + dy) * 8 + x % 8 + dx] = leaf.strategy;
            }
        }
        let quad = |dx: usize, dy: usize| {
            [
                leaves[dy][dx],
                leaves[dy][dx + 1],
                leaves[dy + 1][dx],
                leaves[dy + 1][dx + 1],
            ]
        };
        if w == 4 && h == 4 {
            let children = [(0, 0), (2, 0), (0, 2), (2, 2)].map(|(dx, dy)| {
                self.super_block(x + dx, y + dy, quad(dx, dy), upgrades.as_deref_mut())
            });
            return Some(self.region_32(x, y, &children, map));
        }
        for dy in (0..h / 2 * 2).step_by(2) {
            for dx in (0..w / 2 * 2).step_by(2) {
                let plan = self.super_block(x + dx, y + dy, quad(dx, dy), upgrades.as_deref_mut());
                commit_super_block(map, x + dx, y + dy, &plan);
            }
        }
        for (dy, row) in leaves[..h].iter().enumerate() {
            for (dx, leaf) in row[..w].iter().enumerate() {
                if dx >= w / 2 * 2 || dy >= h / 2 * 2 {
                    map.set(x + dx, y + dy, leaf.strategy);
                }
            }
        }
        None
    }
}

/// Cost of a cell under `tiling`: its merged shapes plus every quadrant they
/// leave to the child plan.
fn tiling_cost(children: [f32; 4], merges: [f32; 5], tiling: u8) -> f32 {
    let merged = shapes_of(tiling).fold(0.0, |sum, shape| sum + merges[shape]);
    quadrant_sum(merged, children, !quadrants_of(tiling))
}

/// Pick the cheapest admissible tiling of a 2×2 cell of child plans, or 0 to
/// keep the children. A tiling is admissible when its merged shapes together
/// beat both the child plans they replace and the leaf baseline under each
/// shape's acceptance factor; only then does its full-cell cost compete.
fn choose_partition(
    children: [f32; 4],
    baseline: [f32; 4],
    merges: [f32; 5],
    accept: [f32; 5],
) -> u8 {
    let admissible = |tiling: u8| {
        let over_shapes = |price: &dyn Fn(usize) -> f32| {
            shapes_of(tiling).fold(0.0, |sum, shape| sum + price(shape))
        };
        let merged = over_shapes(&|shape| merges[shape]);
        merged < over_shapes(&|shape| quadrant_sum(0.0, children, SHAPE_QUADRANTS[shape]))
            && merged
                < over_shapes(&|shape| {
                    quadrant_sum(0.0, baseline, SHAPE_QUADRANTS[shape]) * accept[shape]
                })
    };
    let keep = (0, quadrant_sum(0.0, children, 0b1111));
    TILINGS
        .into_iter()
        .filter(|&tiling| admissible(tiling))
        .map(|tiling| (tiling, tiling_cost(children, merges, tiling)))
        .fold(
            keep,
            |best, offer| if offer.1 < best.1 { offer } else { best },
        )
        .0
}

fn commit_super_block(map: &mut AcStrategyMap, x: usize, y: usize, plan: &SuperPlan) {
    for (i, code) in plan.grid.into_iter().enumerate() {
        if code != COVERED {
            map.set(x + i % 2, y + i / 2, code);
        }
    }
}

#[derive(Clone, Copy)]
struct BlockRegion {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl<'a> Search<'a> {
    fn new(image: Opsin<'a>, quant: &'a [u8], params: &'a DistanceParams, cfl: &'a CflMap) -> Self {
        Self {
            costs: Costs::new(image, params, cfl),
            quant,
            width: image.width.div_ceil(8),
            merge: Merge::at(params.distance),
            afv_bias: 1.15 + (params.distance - 0.5).clamp(0.0, 1.0) * (1.25 - 1.15),
            structural_leaves: params.distance <= 1.5,
            rectangles: true,
            merge_32: true,
            dct64: true,
            fine_mosaic: true,
            rates: None,
        }
    }

    fn fork(&self) -> Self {
        Self {
            costs: Costs::new(self.costs.image, self.costs.params, self.costs.cfl),
            quant: self.quant,
            width: self.width,
            merge: self.merge,
            afv_bias: self.afv_bias,
            structural_leaves: self.structural_leaves,
            rectangles: self.rectangles,
            merge_32: self.merge_32,
            dct64: self.dct64,
            fine_mosaic: self.fine_mosaic,
            rates: self.rates.clone(),
        }
    }

    fn select_tile_rows(
        &mut self,
        region: BlockRegion,
        y_start: usize,
        y_end: usize,
        result: &mut AcStrategyMap,
        mut leaf_map: Option<&mut [u8]>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Vec<fine_pair::Proposal>> {
        let right = region.x + region.w;
        let bottom = region.y + region.h;
        let mut large = recon64::Planner::default();
        let mut fine_pairs = Vec::new();
        let upgrade_merges =
            self.rates.is_some() && self.costs.params.distance >= merge_upgrades::MIN_DISTANCE;
        // One aligned tile is the entire dependency footprint of this pass.
        for y in (y_start..y_end).step_by(8) {
            for x in (region.x..right).step_by(8) {
                check_stop(stop)?;
                let mut retained = [RAW_STRATEGY_DCT8; 64];
                let mut upgrades = upgrade_merges.then(merge_upgrades::Shortlist::default);
                let costs = [(0, 0), (4, 0), (0, 4), (4, 4)].map(|(dx, dy)| {
                    let (x, y) = (x + dx, y + dy);
                    if x < right && y < bottom {
                        self.select_quad(
                            x,
                            y,
                            (right - x).min(4),
                            (bottom - y).min(4),
                            result,
                            &mut retained,
                            upgrades.as_mut(),
                        )
                    } else {
                        None
                    }
                });
                if self.dct64
                    && self.costs.params.distance >= 1.0
                    && let [Some(a), Some(b), Some(c), Some(d)] = costs
                {
                    self.region_64(x, y, [a, b, c, d], result);
                }
                let tile = BlockRegion {
                    x,
                    y,
                    w: (right - x).min(8),
                    h: (bottom - y).min(8),
                };
                if self.rates.is_some() {
                    let fine_start = fine_pairs.len();
                    reconstruction_rerank::downgrade(
                        self,
                        result,
                        tile,
                        &retained,
                        &mut large,
                        &mut fine_pairs,
                    )?;
                    if let Some(upgrades) = upgrades {
                        upgrades.apply(self, result, tile, &fine_pairs[fine_start..]);
                    }
                }
                if let Some(leaf_map) = leaf_map.as_deref_mut() {
                    for (dy, row) in retained.as_chunks::<8>().0.iter().take(tile.h).enumerate() {
                        let start = (tile.y + dy) * self.width + tile.x;
                        leaf_map[start..start + tile.w].copy_from_slice(&row[..tile.w]);
                    }
                }
            }
        }
        Ok(fine_pairs)
    }

    fn select_region(
        &mut self,
        region: BlockRegion,
        result: &mut AcStrategyMap,
        mut leaf_map: Option<&mut [u8]>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Vec<fine_pair::Proposal>> {
        let right = region.x + region.w;
        let bottom = region.y + region.h;
        let tile_rows = region.h.div_ceil(8);
        let workers = crate::parallel::effective_threads().min(tile_rows);
        let fine_pairs = if workers > 1 && tile_rows >= 2 {
            let tile_rows_per_band = tile_rows.div_ceil(workers);
            let bands = tile_rows.div_ceil(tile_rows_per_band);
            let want_leaves = leaf_map.is_some();
            let (map_w, map_h) = (result.xsize_blocks, result.ysize_blocks);
            let band_results = crate::parallel::parallel_map(bands, |band| {
                let y0 = region.y + band * tile_rows_per_band * 8;
                let y1 = (y0 + tile_rows_per_band * 8).min(bottom);
                let mut local = self.fork();
                let mut local_map = AcStrategyMap::new_dct8(map_w, map_h);
                let mut local_leaves =
                    want_leaves.then(|| alloc::vec![RAW_STRATEGY_DCT8; map_w * map_h]);
                let pairs = local.select_tile_rows(
                    region,
                    y0,
                    y1,
                    &mut local_map,
                    local_leaves.as_deref_mut(),
                    stop,
                )?;
                Ok::<_, crate::error::Error>((y0, y1, local_map, local_leaves, pairs))
            });
            let mut fine_pairs = Vec::new();
            for band in band_results {
                let (y0, y1, local_map, local_leaves, pairs) = band?;
                for by in y0..y1 {
                    for bx in region.x..right {
                        if local_map.is_first(bx, by) {
                            result.set(bx, by, local_map.raw_strategy(bx, by));
                        }
                    }
                }
                if let (Some(dst), Some(src)) = (leaf_map.as_deref_mut(), local_leaves.as_deref()) {
                    for by in y0..y1 {
                        let start = by * self.width + region.x;
                        dst[start..start + region.w].copy_from_slice(&src[start..start + region.w]);
                    }
                }
                fine_pairs.extend(pairs);
            }
            fine_pairs
        } else {
            self.select_tile_rows(region, region.y, bottom, result, leaf_map, stop)?
        };

        // With no learned table the source places structural leaves after
        // the merge hierarchy in the second half of the sub-8 band.
        if self.rectangles && !self.structural_leaves && self.costs.params.distance <= 2.0 {
            self.structural_leaves = true;
            let refine: Result<()> = (|| {
                for y in region.y..bottom {
                    check_stop(stop)?;
                    for x in region.x..right {
                        if result.raw_strategy(x, y) == RAW_STRATEGY_DCT8 {
                            let leaf = self.leaf(x, y);
                            result.set(x, y, leaf.strategy);
                        }
                    }
                }
                Ok(())
            })();
            self.structural_leaves = false;
            refine?;
        }
        // The fixed-rate pilot defers fine transforms until the structural
        // merges have decided which 8x8 footprints survive.
        if self.fine_mosaic && self.rates.is_none() && self.costs.params.distance <= 5.0 {
            for y in region.y..bottom {
                check_stop(stop)?;
                for x in region.x..right {
                    let strategy = result.raw_strategy(x, y);
                    if COVERED_X[strategy as usize] != 1 || COVERED_Y[strategy as usize] != 1 {
                        continue;
                    }
                    let bias = match strategy {
                        RAW_STRATEGY_DCT4X4 => 1.33,
                        RAW_STRATEGY_DCT4X8 | RAW_STRATEGY_DCT8X4 => 1.09,
                        RAW_STRATEGY_AFV0..=RAW_STRATEGY_AFV3 => self.afv_bias,
                        _ => 1.0,
                    };
                    let incumbent = bias * self.evaluate(x, y, strategy);
                    if let Some(fine) = self.fine_leaf(x, y, incumbent) {
                        result.set(x, y, fine.strategy);
                    }
                }
            }
        }
        Ok(fine_pairs)
    }
}

pub(in crate::vardct) struct SeedField<'a> {
    pub quant: &'a mut [u8],
    pub floats: &'a mut [f32],
    pub x_heavy: bool,
}

#[allow(dead_code)]
pub(in crate::vardct) fn select(
    image: Opsin<'_>,
    seed: SeedField<'_>,
    params: &DistanceParams,
    cfl: &CflMap,
    budget: Option<&Arc<MemoryBudget>>,
    trials: Option<&mut Vec<TileTrial>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<AcStrategyMap> {
    let policy = super::policy::OperatingPolicy::for_tier(super::policy::PresetTier::ExtraSlow);
    select_with_policy(image, seed, params, cfl, &policy, budget, trials, stop)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::vardct) fn select_with_policy(
    image: Opsin<'_>,
    seed: SeedField<'_>,
    params: &DistanceParams,
    cfl: &CflMap,
    policy: &super::policy::OperatingPolicy,
    budget: Option<&Arc<MemoryBudget>>,
    mut trials: Option<&mut Vec<TileTrial>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<AcStrategyMap> {
    use super::super::common::DC_GROUP_DIM_IN_BLOCKS;

    let (width, height) = (image.width.div_ceil(8), image.height.div_ceil(8));
    let mut result = AcStrategyMap::new_dct8(width, height);
    if !policy.candidates.square_merges {
        return Ok(result);
    }
    let SeedField {
        quant,
        floats,
        x_heavy,
    } = seed;
    let (mut initial_quant, _initial_quant_budget) =
        crate::budget::try_alloc_vec::<u8>(budget, quant.len())?;
    initial_quant.copy_from_slice(quant);
    let mut search = Search::new(image, quant, params, cfl);
    search.rectangles = policy.candidates.rectangles;
    search.merge_32 = policy.candidates.merge_32;
    search.dct64 = policy.candidates.dct64;
    search.fine_mosaic = policy.candidates.fine_mosaic;
    let dim = DC_GROUP_DIM_IN_BLOCKS;
    let refine = policy.budgets.qf_refine && qf_refine::steps(params.distance) != 0;
    let direct_retile = trials.is_none() && policy.candidates.layout_retile;
    let want_retile = trials.is_some() || direct_retile;
    let mut leaf_map = want_retile
        .then(|| crate::budget::try_alloc_vec::<u8>(budget, width * height))
        .transpose()?;
    let mut planner = want_retile.then(retile::Planner::new);
    let retain_prices = refine || planner.is_some();
    let mut rate_banks = crate::budget::vec_with_capacity_fallible(
        budget.is_some(),
        if retain_prices {
            width.div_ceil(dim) * height.div_ceil(dim)
        } else {
            0
        },
    )?;
    let mut strip_plan = strips::Plan::default();
    let mut fine_banks = Vec::new();
    for y in (0..height).step_by(dim) {
        for x in (0..width).step_by(dim) {
            let region = BlockRegion {
                x,
                y,
                w: (width - x).min(dim),
                h: (height - y).min(dim),
            };
            let visible = BlockRegion {
                w: region.w.min(image.width / 8 - x.min(image.width / 8)),
                h: region.h.min(image.height / 8 - y.min(image.height / 8)),
                ..region
            };
            if policy.rate_model.learned_pilot_rate {
                search.structural_leaves = policy.candidates.rectangles && params.distance <= 1.5;
                let rates = pilot::learn(&mut search, region, visible, &mut result, budget, stop)?;
                search.rates = Some(Arc::new(rates));
            } else {
                search.rates = None;
            }
            search.structural_leaves = policy.candidates.rectangles && params.distance <= 2.0;
            let fine = search.select_region(
                region,
                &mut result,
                leaf_map.as_mut().map(|(leaves, _)| leaves.as_mut_slice()),
                stop,
            )?;
            if policy.candidates.strips {
                strip_plan.add_region(
                    &result,
                    region,
                    &fine,
                    |x, y, raw| search.evaluate(x, y, raw),
                    stop,
                )?;
            }
            if !fine.is_empty() {
                fine_banks.try_reserve(1)?;
                fine_banks.push((region, fine));
            }
            let rates = search.rates.take();
            if retain_prices {
                rate_banks.push((region, rates));
            }
        }
    }
    if policy.candidates.strips {
        strip_plan.apply(&mut result, params.custom_dequant.as_deref())?;
    }
    let mut edits = Vec::new();
    let mut direct_trials = Vec::new();
    for (region, rates) in rate_banks {
        search.rates = rates;
        let fine = fine_banks
            .iter()
            .find(|(group, _)| group.x == region.x && group.y == region.y)
            .map_or(&[][..], |(_, fine)| fine.as_slice());
        let active_trials = if let Some(out) = trials.as_deref_mut() {
            Some(out)
        } else if direct_retile {
            Some(&mut direct_trials)
        } else {
            None
        };
        if let (Some(planner), Some(trials), Some((leaves, _))) =
            (&mut planner, active_trials, &leaf_map)
        {
            // ExtraSlow proposes layouts from the settled strip map and the
            // unrefined field. The later rate loop owns acceptance.
            let tile_rows = region.h.div_ceil(8);
            let workers = crate::parallel::effective_threads().min(tile_rows);
            if workers > 1 && tile_rows >= 2 {
                let rows_per_band = tile_rows.div_ceil(workers);
                let bands = tile_rows.div_ceil(rows_per_band);
                let band_trials = crate::parallel::parallel_map(bands, |band| {
                    let y0 = region.y + band * rows_per_band * 8;
                    let y1 = (y0 + rows_per_band * 8).min(region.y + region.h);
                    let mut local_search = search.fork();
                    let mut local_planner = retile::Planner::new();
                    let mut local_trials = Vec::new();
                    for y in (y0..y1).step_by(8) {
                        for x in (region.x..region.x + region.w).step_by(8) {
                            let tile = BlockRegion {
                                x,
                                y,
                                w: (region.x + region.w - x).min(8),
                                h: (region.y + region.h - y).min(8),
                            };
                            if fine_pair::overlaps_in_tile(fine, tile) {
                                continue;
                            }
                            let mut retained = [RAW_STRATEGY_DCT8; 64];
                            for (dy, row) in retained
                                .as_chunks_mut::<8>()
                                .0
                                .iter_mut()
                                .take(tile.h)
                                .enumerate()
                            {
                                let start = (y + dy) * width + x;
                                row[..tile.w].copy_from_slice(&leaves[start..start + tile.w]);
                            }
                            if let Some(proposal) = local_planner.retile(
                                &mut local_search,
                                &result,
                                tile,
                                &retained,
                                stop,
                            )? {
                                local_trials.push(proposal);
                            }
                        }
                    }
                    Ok::<_, crate::error::Error>(local_trials)
                });
                for local_trials in band_trials {
                    trials.extend(local_trials?);
                }
            } else {
                for y in (region.y..region.y + region.h).step_by(8) {
                    for x in (region.x..region.x + region.w).step_by(8) {
                        let tile = BlockRegion {
                            x,
                            y,
                            w: (region.x + region.w - x).min(8),
                            h: (region.y + region.h - y).min(8),
                        };
                        if fine_pair::overlaps_in_tile(fine, tile) {
                            continue;
                        }
                        let mut retained = [RAW_STRATEGY_DCT8; 64];
                        for (dy, row) in retained
                            .as_chunks_mut::<8>()
                            .0
                            .iter_mut()
                            .take(tile.h)
                            .enumerate()
                        {
                            let start = (y + dy) * width + x;
                            row[..tile.w].copy_from_slice(&leaves[start..start + tile.w]);
                        }
                        if let Some(proposal) =
                            planner.retile(&mut search, &result, tile, &retained, stop)?
                        {
                            trials.push(proposal);
                        }
                    }
                }
            }
        }
        if direct_retile {
            for trial in direct_trials.drain(..) {
                for (bx, by, raw) in trial.owners() {
                    result.set(bx, by, raw);
                }
            }
        }
        if refine {
            let group = qf_refine::refine(
                &mut search,
                &result,
                region,
                x_heavy,
                budget.is_some(),
                stop,
            )?;
            if budget.is_some() {
                edits
                    .try_reserve(group.len())
                    .map_err(crate::error::Error::from)?;
            }
            edits.extend(group);
        }
    }
    drop(search);
    for edit in edits {
        edit.install(width, quant, floats, params.scale);
    }
    if !fine_banks.is_empty() {
        let (mut priced, _priced) = crate::budget::try_alloc_vec::<u8>(budget, quant.len())?;
        priced.copy_from_slice(quant);
        super::super::ac_strategy::adjust_quant_field_with_distance(
            &result,
            &mut priced,
            params.distance,
        );
        for (region, fine) in fine_banks {
            check_stop(stop)?;
            fine_pair::admit(
                &mut result,
                &mut priced,
                quant,
                floats,
                params.scale,
                cfl,
                region,
                &fine,
                params.distance,
            )?;
        }
    }
    if policy.candidates.matrix_overhead {
        let mut base = Search::new(image, &initial_quant, params, cfl);
        let unpaid = matrix_overhead::apply(&mut base, &mut result, quant, floats, stop)?;
        if unpaid != 0
            && let Some(trials) = trials
        {
            // Small layout trials compete under the frame's settled tables.
            // A regional coefficient quote cannot pay a new frame header.
            trials.retain(|trial| !trial.uses_tables(unpaid));
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extraslow_reconstructs_only_the_coefficient_winner() {
        let shape = |identity, dct2, incumbent| {
            fine_candidate(identity, dct2, incumbent).map(|leaf| leaf.strategy)
        };
        assert_eq!(shape(100.0, 104.0, 110.0), Some(RAW_STRATEGY_IDENTITY));
        assert_eq!(shape(100.0, 104.0, 100.0), None);
        assert_eq!(shape(100.0, 100.0, 110.0), Some(RAW_STRATEGY_DCT2X2));
        // Independent ExtraSlow trace at block (38,62) on the 1 MP witness.
        let pick = shape(
            f32::from_bits(0x40da_8262),
            f32::from_bits(0x40d7_a8d2),
            f32::from_bits(0x4100_64ef),
        );
        assert_eq!(pick, Some(RAW_STRATEGY_DCT2X2));
    }

    #[test]
    fn admissible_halves_survive_a_cheaper_rejected_square() {
        let children = [12.0; 4];
        let baseline = [13.0; 4];
        let merges = [23.0, 15.0, 15.0, 17.0, 17.0];
        assert_eq!(
            choose_partition(children, baseline, merges, [0.4, 0.8, 0.8, 0.8, 0.8]),
            6
        );
    }

    #[test]
    fn zero_gain_preserves_children_and_vertical_wins_merge_ties() {
        let children = [10.0; 4];
        assert_eq!(
            choose_partition(children, children, [40.0, 20.0, 20.0, 20.0, 20.0], [1.0; 5]),
            0
        );
        assert_eq!(
            choose_partition(children, children, [40.0, 18.0, 18.0, 18.0, 18.0], [1.0; 5]),
            6
        );
    }
}
