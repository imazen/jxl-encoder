// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! ExtraSlow's initial AC field. DC groups own erosion boundaries while
//! the masking prefilter reads pixels across group edges.

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::opsin::Opsin;
use super::{chroma::Chroma, madd};
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Result, check_stop};

const K_AC_QUANT: f32 = 0.8294;
const KNOTS: [f32; 4] = [0.5, 1.0, 1.4, 1.75];
const STRENGTH: [f32; 4] = [0.26565, 0.275459, 0.058287, 0.0];
const BASE_LEVEL: [f32; 4] = [0.636493, 0.648351, 0.606759, 0.48];
const BLUE_LIMIT: f32 = 0.010474084867598155;
const BLUE_OFFSET: f32 = 0.0031994768654636393;
const BLUE_MAX: f32 = 15.463398341612438 * BLUE_LIMIT;
const EXP_MUL: f32 = core::f32::consts::LOG2_E;

fn schedule(values: &[f32; 4], distance: f32) -> f32 {
    if distance <= KNOTS[0] {
        return values[0];
    }
    for i in 1..KNOTS.len() {
        if distance <= KNOTS[i] {
            let t = (distance - KNOTS[i - 1]) / (KNOTS[i] - KNOTS[i - 1]);
            return values[i - 1] + t * (values[i] - values[i - 1]);
        }
    }
    values[3]
}

#[inline(always)]
fn gamma_ratio<const INVERT: bool>(v: f32) -> f32 {
    const SG_MUL: f32 = 226.77216153508914;
    const SG_MUL2: f32 = 1.0 / 73.377132366608819;
    const LOG2: f32 = core::f32::consts::LN_2;
    const SG_RET: f32 = SG_MUL2 * 18.6580932135 * LOG2;
    const V_OFFSET: f32 = 7.7825991679894591;
    let v = v.max(0.0);
    let vv = v * v;
    let num = (SG_RET * 3.0 * SG_MUL) * vv + 1e-2;
    let den = ((LOG2 * SG_MUL) * v) * vv + (V_OFFSET * LOG2 + 1e-2);
    if INVERT { num / den } else { den / num }
}

#[inline(always)]
fn pixel_mask([row, above, below]: [&[f32]; 3], x: usize) -> f32 {
    let last = row.len() - 1;
    let center = x.min(last);
    let left = x.saturating_sub(1).min(last);
    let right = (x + 1).min(last);
    let value = row[center];
    let avg = 0.25 * (below[center] + above[center] + row[left] + row[right]);
    let diff = gamma_ratio::<false>(value + 0.019) * (value - avg);
    let squared = (diff * diff).min(0.2);
    let mul = (211.66567973503678f32 * 1e8).sqrt();
    0.25 * madd(squared, mul, 27.505837037000106).sqrt()
}

fn pre_pixel(rows: &[[&[f32]; 3]; 4], x: usize) -> f32 {
    let cols = core::array::from_fn::<_, 4, _>(|dx| {
        let mut col = 0.0;
        for &triplet in rows {
            col += pixel_mask(triplet, x + dx);
        }
        col
    });
    let [a, b, c, d] = cols;
    (a + b + c + d) * 0.25
}

fn prefilter(
    opsin: Opsin<'_>,
    x: usize,
    y: usize,
    width: usize,
    pre: &mut [f32],
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let rows_total = pre.len() / width;
    if rows_total >= 32 && crate::parallel::effective_threads() > 1 {
        const STRIP: usize = 16;
        let strips = rows_total.div_ceil(STRIP);
        let parts = crate::parallel::parallel_map(strips, |s| {
            let py0 = s * STRIP;
            let py1 = (py0 + STRIP).min(rows_total);
            let mut buf = vec![0.0f32; (py1 - py0) * width];
            for (local, py) in (py0..py1).enumerate() {
                check_stop(stop)?;
                let rows = core::array::from_fn(|dy| {
                    let y = y + py * 4 + dy;
                    [
                        opsin.row(1, y),
                        opsin.row(1, y.saturating_sub(1)),
                        opsin.row(1, y + 1),
                    ]
                });
                let output = &mut buf[local * width..(local + 1) * width];
                for (px, slot) in output.iter_mut().enumerate() {
                    *slot = pre_pixel(&rows, x + px * 4);
                }
            }
            Ok::<_, crate::error::Error>(buf)
        });
        for (s, part) in parts.into_iter().enumerate() {
            let part = part?;
            let py0 = s * STRIP;
            pre[py0 * width..py0 * width + part.len()].copy_from_slice(&part);
        }
        return Ok(());
    }
    for (py, output) in pre.chunks_exact_mut(width).enumerate() {
        check_stop(stop)?;
        let rows = core::array::from_fn(|dy| {
            let y = y + py * 4 + dy;
            [
                opsin.row(1, y),
                opsin.row(1, y.saturating_sub(1)),
                opsin.row(1, y + 1),
            ]
        });
        for (px, slot) in output.iter_mut().enumerate() {
            *slot = pre_pixel(&rows, x + px * 4);
        }
    }
    Ok(())
}

fn erosion_weights(distance: f32) -> [f32; 4] {
    let mix = if distance < 2.0 {
        (2.0 - distance) * 0.5
    } else {
        0.0
    };
    let weights = [0.125, 0.1, 0.09, 0.06];
    let add = [0.0, -0.1, -0.09, -0.06];
    let weights = core::array::from_fn::<_, 4, _>(|i| weights[i] + mix * add[i]);
    let gain = 0.29959705784054957 / weights.iter().sum::<f32>();
    weights.map(|value| value * gain)
}

#[inline]
fn erosion([top, row, bottom]: [&[f32]; 3], x: usize, k: [f32; 4]) -> f32 {
    let left = x.saturating_sub(1);
    let right = (x + 1).min(row.len() - 1);
    let mut mins = [f32::INFINITY; 4];
    for data in [top, row, bottom] {
        for mut value in [data[left], data[x], data[right]] {
            for current in &mut mins {
                let low = current.min(value);
                value = current.max(value);
                *current = low;
            }
        }
    }
    k[0] * mins[0] + k[1] * mins[1] + k[2] * mins[2] + k[3] * mins[3]
}

fn erosion_row(pre: &[f32], width: usize, by: usize, k: [f32; 4], aq: &mut [f32]) {
    let rows = pre.len() / width;
    let get_row = |y: usize| &pre[y * width..(y + 1) * width];
    let fy = by * 2;
    let above = [get_row(fy.saturating_sub(1)), get_row(fy), get_row(fy + 1)];
    let below = [
        get_row(fy),
        get_row(fy + 1),
        get_row((fy + 2).min(rows - 1)),
    ];
    for (bx, value) in aq.iter_mut().enumerate() {
        let fx = 2 * bx;
        let first = erosion(above, fx, k) + erosion(above, fx + 1, k);
        *value = first + erosion(below, fx, k) + erosion(below, fx + 1, k);
    }
}

#[inline(always)]
fn compute_mask(value: f32) -> f32 {
    let v = (value * 1.07267).max(1e-3);
    let vv = v * v;
    let term2 = (v + 302.59587815579727).recip();
    let term3 = (vv + 3.7179635626140772).recip();
    let term4 = (vv + 0.25 * 3.7179635626140772).recip();
    let base = madd(6.7943250517376494, term3, -0.699765);
    let base = madd(17.35036561631863, term2, base);
    madd(9.4708735624378946, term4, base)
}

#[inline(always)]
fn modulate(opsin: Opsin<'_>, px: usize, py: usize, aq: f32, hf: f32) -> f32 {
    let px = px.min(opsin.width.saturating_sub(8));
    let py = py.min(opsin.height.saturating_sub(8));
    let mut gamma = 0.0;
    let mut gradient = 0.0;
    let mut blue = 0.0;
    for dy in 0..8 {
        let [xs, ys, bs] = [
            opsin.row(0, py + dy),
            opsin.row(1, py + dy),
            opsin.row(2, py + dy),
        ];
        let next_y = opsin.row(1, py + (dy + 1).min(7));
        for dx in 0..8 {
            let x = (px + dx).min(opsin.width - 1);
            let xx = xs[x];
            let y = ys[x];
            let b = bs[x];
            let gamma_r = gamma_ratio::<true>((y + 0.16) - xx);
            let gamma_g = gamma_ratio::<true>((y + 0.16) + xx);
            let right = if dx < 7 {
                (y - ys[(x + 1).min(opsin.width - 1)]).abs().min(0.0206)
            } else {
                0.0
            };
            let down = (y - next_y[x]).abs().min(0.0206);
            let blue_excess = (b - (y + BLUE_OFFSET + xx.abs())).clamp(0.0, BLUE_LIMIT);
            gamma = madd(0.5, gamma_r + gamma_g, gamma);
            gradient += right;
            gradient += down;
            blue += blue_excess;
        }
    }
    let mask = madd(
        0.119146,
        jxl_simd::fast_log2f(gamma * (1.0 / 64.0)),
        compute_mask(aq),
    );
    if blue >= 32.0 * BLUE_LIMIT {
        blue = 64.0 * BLUE_LIMIT - blue;
    }
    let blue = blue.min(BLUE_MAX);
    let hf_mask = madd(gradient, -0.506626 * hf, 0.655866) + mask;
    let blue_mask = blue * 0.127191 + mask;
    hf_mask.min(blue_mask)
}

#[derive(Clone, Copy)]
struct Schedule {
    mul: f32,
    add: f32,
    hf: f32,
    inv_scale: f32,
}

impl Schedule {
    fn for_frame(distance: f32, inv_scale: f32) -> Self {
        let dampen = schedule(&STRENGTH, distance);
        let scale = K_AC_QUANT / distance;
        Self {
            mul: scale * dampen,
            add: (1.0 - dampen) * (schedule(&BASE_LEVEL, distance) * scale),
            hf: (1.06836 * distance).clamp(0.1, 0.890398),
            inv_scale,
        }
    }

    #[inline]
    fn write(self, opsin: Opsin<'_>, px: usize, py: usize, aq: f32) -> (f32, u8) {
        let exponent = modulate(opsin, px, py, aq, self.hf) * EXP_MUL;
        let q = jxl_simd::fast_pow2f(exponent) * self.mul + self.add;
        let raw = madd(q, self.inv_scale, 0.5) as i32;
        (q, raw.clamp(1, 255) as u8)
    }
}

pub(super) fn initial_field(
    input: Opsin<'_>,
    chroma: Chroma,
    floats: &mut [f32],
    distance: f32,
    inv_scale: f32,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<u8>> {
    let cols = input.width.div_ceil(8);
    let rows = input.height.div_ceil(8);
    debug_assert_eq!(floats.len(), cols * rows);
    let tune = Schedule::for_frame(distance, inv_scale);
    MemoryBudget::reserve_permanent_opt(budget, floats.len() as u64)?;
    let fallible = budget.is_some_and(|budget| budget.is_fallible());
    let mut field = vec_with_capacity_fallible(fallible, floats.len())?;
    let flat = (tune.add.mul_add(inv_scale, 0.5) as i32).clamp(1, 255) as u8;
    field.resize(floats.len(), flat);
    if tune.mul == 0.0 {
        floats.fill(tune.add);
    } else {
        let side = crate::vardct::common::DC_GROUP_DIM_IN_BLOCKS;
        let cap = cols.min(side) * rows.min(side) * 4;
        let _scratch = MemoryBudget::reserve_opt(budget, (cap as u64 + side as u64) * 4)?;
        let mut pre = vec_with_capacity_fallible(fallible, cap)?;
        let mut aq = vec_with_capacity_fallible(fallible, side)?;
        let k = erosion_weights(distance);
        for by in (0..rows).step_by(side) {
            let bh = (rows - by).min(side);
            for bx in (0..cols).step_by(side) {
                let bw = (cols - bx).min(side);
                pre.resize(bw * bh * 4, 0.0);
                aq.resize(bw, 0.0);
                prefilter(input, bx * 8, by * 8, bw * 2, &mut pre, stop)?;
                if bh >= 32 && crate::parallel::effective_threads() > 1 {
                    const STRIP: usize = 16;
                    let strips = bh.div_ceil(STRIP);
                    let pre_ref: &[f32] = &pre;
                    let parts = crate::parallel::parallel_map(strips, |s| {
                        let y0 = s * STRIP;
                        let y1 = (y0 + STRIP).min(bh);
                        let mut local_aq = vec![0.0f32; bw];
                        let mut out_q = vec![0.0f32; (y1 - y0) * bw];
                        let mut out_raw = vec![0u8; (y1 - y0) * bw];
                        for (local, y) in (y0..y1).enumerate() {
                            check_stop(stop)?;
                            erosion_row(pre_ref, bw * 2, y, k, &mut local_aq);
                            let iy = (by + y) * 8;
                            let row_off = local * bw;
                            for x in 0..bw {
                                let (q, raw) = tune.write(input, (bx + x) * 8, iy, local_aq[x]);
                                out_q[row_off + x] = q;
                                out_raw[row_off + x] = raw;
                            }
                        }
                        Ok::<_, crate::error::Error>((y0, y1, out_q, out_raw))
                    });
                    for part in parts {
                        let (y0, y1, out_q, out_raw) = part?;
                        for (local, y) in (y0..y1).enumerate() {
                            let start = (by + y) * cols + bx;
                            let row_off = local * bw;
                            floats[start..start + bw]
                                .copy_from_slice(&out_q[row_off..row_off + bw]);
                            field[start..start + bw]
                                .copy_from_slice(&out_raw[row_off..row_off + bw]);
                        }
                    }
                } else {
                    for y in 0..bh {
                        check_stop(stop)?;
                        erosion_row(&pre, bw * 2, y, k, &mut aq);
                        let iy = (by + y) * 8;
                        let start = (by + y) * cols + bx;
                        for x in 0..bw {
                            let (q, raw) = tune.write(input, (bx + x) * 8, iy, aq[x]);
                            (floats[start + x], field[start + x]) = (q, raw);
                        }
                    }
                }
            }
        }
    }
    chroma.protect_quant_field(input, distance, inv_scale, &mut field, floats, stop)?;
    Ok(field)
}

pub(in crate::vardct) fn aggregate(max: u8, sum: u32, count: usize, distance: f32) -> u8 {
    if count < 4 {
        return max;
    }
    let mixer = (1.0 - (distance - 1.54138).max(0.0) * 0.56391).max(0.0);
    let mean = sum as f32 / count as f32;
    (f32::from(max) * mixer + mean * (1.0 - mixer) + 0.5).clamp(1.0, 255.0) as u8
}

/// Adaptive aggregates the transmitted integers over the selected transform.
/// Work in that domain and publish the matching continuous values to RDO.
pub(super) fn apply_layout(
    layout: &crate::vardct::ac_strategy::AcStrategyMap,
    quant: &mut [u8],
    floats: &mut [f32],
    distance: f32,
    scale: f32,
) {
    let width = layout.xsize_blocks;
    for by in 0..layout.ysize_blocks {
        for bx in 0..width {
            if !layout.is_first(bx, by) {
                continue;
            }
            let cx = layout.covered_blocks_x(bx, by);
            let cy = layout.covered_blocks_y(bx, by);
            if cx == 1 && cy == 1 {
                continue;
            }
            let span = |y| ((by + y) * width + bx)..((by + y) * width + bx + cx);
            let (mut max, mut sum) = (0, 0u32);
            for y in 0..cy {
                for &q in &quant[span(y)] {
                    max = max.max(q);
                    sum += u32::from(q);
                }
            }
            let q = aggregate(max, sum, cx * cy, distance);
            for y in 0..cy {
                quant[span(y)].fill(q);
                floats[span(y)].fill(f32::from(q) * scale);
            }
        }
    }
}
