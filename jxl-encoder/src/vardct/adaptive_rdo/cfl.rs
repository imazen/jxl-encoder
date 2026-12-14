// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::opsin::Opsin;
use super::{horizontal_sum, madd};
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Result, check_stop};
use crate::vardct::ac_strategy::{AcStrategyMap, COVERED_X, COVERED_Y};
use crate::vardct::chroma_from_luma::CflMap;
use crate::vardct::common::{DC_GROUP_DIM_IN_BLOCKS, TILE_DIM_IN_BLOCKS};
use crate::vardct::frame::DistanceParams;
use crate::vardct::quant::quant_weights_for;
use crate::vardct::transform::SourceDct;

const COLOR_FACTOR: f32 = 84.0;
const LAMBDA: f32 = 0.080_867_17 * 0.25 * 1.5;
const CHROMA_WEIGHT: [f32; 2] = [0.30, 0.28];
const ONE: [f32; 2] = [1.0 - 0.05465007330715401, 1.0 - 0.049935103337343655];
const NUMERATOR: f32 = 0.145;
const COLOR_TILES_PER_DC_GROUP: usize = DC_GROUP_DIM_IN_BLOCKS / TILE_DIM_IN_BLOCKS;

#[derive(Clone, Copy)]
pub(super) struct Frame<'a> {
    pub(super) opsin: Opsin<'a>,
    pub(super) quant: &'a [u8],
    pub(super) params: &'a DistanceParams,
}

impl Frame<'_> {
    fn block_shape(self) -> (usize, usize) {
        (self.opsin.width.div_ceil(8), self.opsin.height.div_ceil(8))
    }

    fn dct_weights(&self, strategy: u8) -> [&[f32]; 2] {
        let tables = self.params.custom_dequant.as_deref();
        [
            quant_weights_for(tables, strategy as usize, 0),
            quant_weights_for(tables, strategy as usize, 2),
        ]
    }

    fn weights(self) -> [f32; 2] {
        let t = ((self.params.distance - 2.25) / (4.0 - 2.25)).clamp(0.0, 1.0);
        let weight = 2.0 + t * (1.0 - 2.0);
        CHROMA_WEIGHT.map(|w| w * weight)
    }

    fn scales(self) -> [f32; 2] {
        let x = 1.25f32.powf(self.params.x_qm_scale as f32 - 2.0);
        let b = crate::vardct::tuning_policy::qm_scale_mul(self.params.b_qm_scale);
        [x, b]
    }
}

struct TileScratch {
    x: Vec<[f32; 2]>,
    b: Vec<[f32; 2]>,
}

fn prediction(map: &[i8], stride: usize, tx: usize, ty: usize) -> i32 {
    let north = !ty.is_multiple_of(COLOR_TILES_PER_DC_GROUP);
    let west = !tx.is_multiple_of(COLOR_TILES_PER_DC_GROUP);
    let k = ty * stride + tx;
    match (north, west) {
        (true, true) => {
            let n = i32::from(map[k - stride]);
            let w = i32::from(map[k - 1]);
            let nw = i32::from(map[k - stride - 1]);
            (n + w - nw).clamp(n.min(w), n.max(w))
        }
        (true, false) => i32::from(map[k - stride]),
        (false, true) => i32::from(map[k - 1]),
        (false, false) => 0,
    }
}

#[inline(always)]
fn cost_term([luma, chroma]: [f32; 2], slope: f32, w: f32, bias: f32) -> f32 {
    let residual = chroma - slope * luma;
    let zero = w * residual * residual;
    let level = residual.round();
    if level == 0.0 {
        return zero;
    }
    let abs_level = level.abs();
    let decoded = if abs_level == 1.0 {
        bias.copysign(level)
    } else {
        level - NUMERATOR / level
    };
    let err = residual - decoded;
    let bits = LAMBDA * (4.0 + 1.5 * jxl_simd::fast_log2f(abs_level));
    zero.min(w * err * err + bits)
}

#[archmage::attune(_*, dispatch)]
fn price(row: &[[f32; 2]], slope: f32, w: f32, bias: f32, rate: f32, cutoff: f32) -> f32 {
    let mut lanes = [0.0; 8];
    let (chunks, tail) = row.as_chunks::<8>();
    for (i, chunk) in chunks.iter().enumerate() {
        for (acc, &coeff) in lanes.iter_mut().zip(chunk) {
            *acc += cost_term(coeff, slope, w, bias);
        }
        if (i + 1).is_multiple_of(8) && horizontal_sum(lanes) + rate > cutoff {
            return f32::INFINITY;
        }
    }
    let mut rest = 0.0;
    for &coeff in tail {
        rest += cost_term(coeff, slope, w, bias);
    }
    horizontal_sum(lanes) + rest
}

#[archmage::attune(_*, dispatch)]
fn target(row: &[[f32; 2]], base: f32) -> i32 {
    // Least-squares chroma-from-luma slope, accumulated in f64.
    let (mut lm, mut ll) = (0.0f64, 0.0f64);
    for &[luma, chroma] in row {
        lm += f64::from(luma) * f64::from(chroma);
        ll += f64::from(luma) * f64::from(luma);
    }
    let factor = if ll > 1e-6 { (lm / ll) as f32 } else { base };
    ((factor - base) * COLOR_FACTOR)
        .round()
        .clamp(-128.0, 127.0) as i32
}

fn residual_bits(residual: i32) -> f32 {
    match residual.unsigned_abs() {
        0 => 0.8,
        1 => 2.0,
        other => 2.5 + jxl_simd::fast_log2f(other as f32),
    }
}

fn optimize(
    row: &[[f32; 2]],
    weight: f32,
    pred: i32,
    base: f32,
    bias: f32,
    incumbent: Option<i8>,
) -> i8 {
    if row.is_empty() {
        return if pred.abs() <= 4 { pred as i8 } else { 0 };
    }
    let seed = target(row, base);
    let mut candidates = [0; 28];
    let mut len = 0;
    let mut add = |candidate: i32| {
        let candidate = candidate.clamp(-128, 127);
        if !candidates[..len].contains(&candidate) {
            candidates[len] = candidate;
            len += 1;
        }
    };

    add(0);
    add(pred);
    add(seed);
    for delta in 1..=4 {
        add(seed - delta);
        add(seed + delta);
        add(pred - delta);
        add(pred + delta);
    }
    if let Some(incumbent) = incumbent.map(i32::from) {
        add(incumbent);
        for delta in 1..=4 {
            add(incumbent - delta);
            add(incumbent + delta);
        }
    }

    let candidates = &candidates[..len];
    let first = candidates
        .iter()
        .position(|&c| c == incumbent.map_or(seed, i32::from))
        .unwrap_or(0);
    let mut best = (f32::MAX, 0);
    for i in core::iter::once(first).chain((0..len).filter(|&i| i != first)) {
        let c = candidates[i];
        let slope = madd(c as f32, 1.0 / COLOR_FACTOR, base);
        let rate = LAMBDA * residual_bits(c - pred);
        let cost = price(row, slope, weight, bias, rate, best.0) + rate;
        if cost < best.0 || (cost == best.0 && i < best.1) {
            best = (cost, i);
        }
    }
    candidates[best.1] as i8
}

#[derive(Clone, Copy)]
struct SourceBlock {
    bx: usize,
    by: usize,
    strategy: u8,
}

fn append_coeffs(
    frame: Frame<'_>,
    block: SourceBlock,
    scratch: &mut TileScratch,
    planes: &mut [Vec<f32>; 3],
    refit: bool,
) {
    let SourceBlock { bx, by, strategy } = block;
    let coeff_width = COVERED_X[strategy as usize].max(COVERED_Y[strategy as usize]) * 8;
    let low_width = coeff_width / 8;
    let low_height = COVERED_X[strategy as usize].min(COVERED_Y[strategy as usize]);
    let count = low_height * coeff_width * 8;
    for (channel, plane) in planes.iter_mut().enumerate() {
        SourceDct::ADAPTIVE.apply(
            frame.opsin.plane(channel),
            frame.opsin.stride(),
            bx,
            by,
            strategy,
            plane,
        );
    }

    let scales = frame.scales();
    let q_block = frame.params.scale * f32::from(frame.quant[by * frame.block_shape().0 + bx]);
    let [x_qm, b_qm] = frame.dct_weights(strategy);
    let [x, y, b] = planes;
    for i in 0..count {
        if i / coeff_width < low_height && i % coeff_width < low_width {
            continue;
        }
        let qx = x_qm[i].recip() * q_block;
        let qb = b_qm[i].recip() * q_block;
        if refit {
            let qx = qx * scales[0];
            let qb = qb * scales[1];
            scratch.x.push([y[i] * qx, x[i] * qx]);
            scratch.b.push([y[i] * qb, b[i] * qb]);
        } else {
            scratch
                .x
                .push([(y[i] * qx) * scales[0], (x[i] * qx) * scales[0]]);
            scratch
                .b
                .push([(y[i] * qb) * scales[1], (b[i] * qb) * scales[1]]);
        }
    }
}

pub(super) fn fit(
    frame: Frame<'_>,
    layout: Option<&AcStrategyMap>,
    mut map: CflMap,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<CflMap> {
    let (cols, rows) = frame.block_shape();
    let tile_dim = TILE_DIM_IN_BLOCKS;
    let refit = layout.is_some();
    let block_cap = if refit { 128 * 128 } else { 64 };
    // Origins in a color tile can reach 120 pixels past its last 8x8 origin.
    // Their transforms form a disjoint cover of that bounded rectangle.
    let coefficient_cap = if refit {
        (tile_dim * 8 + 120).pow(2)
    } else {
        (tile_dim * 8).pow(2)
    };
    let _reservation = MemoryBudget::reserve_opt(
        budget,
        (coefficient_cap as u64 * 4 + block_cap as u64 * 3) * 4,
    )?;
    let fallible = budget.is_some_and(|b| b.is_fallible());
    let mut scratch = TileScratch {
        x: vec_with_capacity_fallible(fallible, coefficient_cap)?,
        b: vec_with_capacity_fallible(fallible, coefficient_cap)?,
    };
    let mut planes = [
        vec_with_capacity_fallible(fallible, block_cap)?,
        vec_with_capacity_fallible(fallible, block_cap)?,
        vec_with_capacity_fallible(fallible, block_cap)?,
    ];
    for plane in &mut planes {
        plane.resize(block_cap, 0.0);
    }
    let [x_weight, b_weight] = frame.weights();
    for ty in 0..map.ysize_tiles {
        for tx in 0..map.xsize_tiles {
            check_stop(stop)?;
            scratch.x.clear();
            scratch.b.clear();
            for by in ty * tile_dim..(ty * tile_dim + tile_dim).min(rows) {
                for bx in tx * tile_dim..(tx * tile_dim + tile_dim).min(cols) {
                    let strategy = match layout {
                        Some(layout) if layout.is_first(bx, by) => layout.raw_strategy(bx, by),
                        Some(_) => continue,
                        None if bx * 8 + 8 <= frame.opsin.width
                            && by * 8 + 8 <= frame.opsin.height =>
                        {
                            0
                        }
                        None => continue,
                    };
                    append_coeffs(
                        frame,
                        SourceBlock { bx, by, strategy },
                        &mut scratch,
                        &mut planes,
                        refit,
                    );
                }
            }
            let i = ty * map.xsize_tiles + tx;
            let px = prediction(&map.ytox, map.xsize_tiles, tx, ty);
            let pb = prediction(&map.ytob, map.xsize_tiles, tx, ty);
            map.ytox[i] = optimize(
                &scratch.x,
                x_weight,
                px,
                0.0,
                ONE[0],
                refit.then_some(map.ytox[i]),
            );
            map.ytob[i] = optimize(
                &scratch.b,
                b_weight,
                pb,
                1.0,
                ONE[1],
                refit.then_some(map.ytob[i]),
            );
        }
    }
    Ok(map)
}

pub(super) fn initial(
    frame: Frame<'_>,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<CflMap> {
    let (cols, rows) = frame.block_shape();
    let xsize_tiles = cols.div_ceil(TILE_DIM_IN_BLOCKS);
    let ysize_tiles = rows.div_ceil(TILE_DIM_IN_BLOCKS);
    let len = xsize_tiles * ysize_tiles;
    let fallible = budget.is_some_and(|b| b.is_fallible());
    MemoryBudget::reserve_permanent_opt(budget, (2 * len) as u64)?;
    let mut ytox = vec_with_capacity_fallible(fallible, len)?;
    let mut ytob = vec_with_capacity_fallible(fallible, len)?;
    ytox.resize(len, 0);
    ytob.resize(len, 0);
    fit(
        frame,
        None,
        CflMap {
            ytox,
            ytob,
            xsize_tiles,
            ysize_tiles,
        },
        budget,
        stop,
    )
}
