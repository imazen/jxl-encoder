// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Choose the signaled blue DC correlation using the selected luma grid.
//! The prediction walk restarts at each LF group just as the writer does.

use super::super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::super::dc_coding::clamped_gradient;
use super::super::dc_rate_model::weighted_bits;
use super::super::dc_tree_learn::build_wp_fixed_dc_tree;
use super::super::frame::DistanceParams;
use super::super::transform::TransformOutput;
use super::MAX_LEVEL;
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Result, check_stop};
use crate::modular::predictor::WeightedPredictorState;
use alloc::sync::Arc;

const LIMIT: i32 = 127;
const WINDOW: i32 = 6;
const HEADER_BITS: f64 = 50.0;

pub(in crate::vardct) fn enabled() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_DC_CFL").is_some_and(|s| s == "weighted-b-v1")
}

pub(in crate::vardct) fn refine_blue(
    transform: &mut TransformOutput,
    params: &mut DistanceParams,
    (width, height): (usize, usize),
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let count = width * height;
    if count < 16 {
        return Ok(());
    }
    let _working = MemoryBudget::reserve_opt(budget, (count as u64) * 8)?;
    let fallible = budget.is_some_and(|b| b.is_fallible());
    let mut levels = vec_with_capacity_fallible(fallible, count)?;
    let mut best_levels = vec_with_capacity_fallible(fallible, count)?;
    let src = &transform.float_dc[2][..count];
    let [_, luma, blue] = &mut transform.quant_dc;
    let inv_b =
        params.inv_dc_quant[2] * params.scale_dc * (1u32 << params.extra_dc_precision) as f32;
    let ratio = params.inv_dc_quant[2] / params.inv_dc_quant[1];
    let quantize = |dst: &mut alloc::vec::Vec<i32>, slope: i32| -> Result<()> {
        dst.clear();
        let factor = (1.0 + slope as f32 / 84.0) * ratio;
        for (row, y) in src.chunks_exact(width).zip(luma.iter()) {
            check_stop(stop)?;
            dst.extend(
                row.iter()
                    .zip(y)
                    .map(|(&b, &y)| (b * inv_b - y as f32 * factor).round() as i32),
            );
        }
        Ok(())
    };
    quantize(&mut levels, 0)?;
    let center = median_slope(&levels, luma, width, ratio / 84.0, stop)?;

    let (tree, _) = build_wp_fixed_dc_tree(count * 3, 8);
    let mut wp = WeightedPredictorState::with_defaults_and_budget(
        width.min(DC_GROUP_DIM_IN_BLOCKS),
        budget,
    )?;
    let header = |slope| {
        if params.ytox_lf == 0 && slope != 0 {
            HEADER_BITS
        } else {
            0.0
        }
    };
    let stock = i32::from(params.ytob_lf);
    let mut best = stock;
    for row in &*blue {
        best_levels.extend_from_slice(&row[..width]);
    }
    let old_bits = weighted_bits(&best_levels, width, &tree, &mut wp) + header(stock);
    let mut best_bits = old_bits;
    let window = (center - WINDOW).max(-LIMIT)..=(center + WINDOW).min(LIMIT);
    for slope in core::iter::once(0).chain(window.filter(|&slope| slope != 0)) {
        if slope == stock {
            continue;
        }
        quantize(&mut levels, slope)?;
        if levels.iter().any(|level| level.unsigned_abs() > MAX_LEVEL) {
            continue;
        }
        let bits = weighted_bits(&levels, width, &tree, &mut wp) + header(slope);
        if bits < best_bits {
            best = slope;
            best_bits = bits;
            core::mem::swap(&mut levels, &mut best_levels);
        }
    }

    if best != stock {
        params.ytob_lf = best as i8;
        for (row, selected) in blue.iter_mut().zip(best_levels.chunks_exact(width)) {
            row[..width].copy_from_slice(selected);
        }
    }
    if super::super::regional_pipeline::trace_enabled() {
        eprintln!("dc-cfl blue slope={stock}->{best} predicted_bits={old_bits:.1}->{best_bits:.1}");
    }
    Ok(())
}

fn median_slope(
    blue: &[i32],
    luma: &[alloc::vec::Vec<i32>],
    width: usize,
    step: f32,
    stop: Option<&dyn enough::Stop>,
) -> Result<i32> {
    const GROUP: usize = DC_GROUP_DIM_IN_BLOCKS;
    let mut weights = [0u64; 2 * LIMIT as usize + 1];
    for (y, row) in blue.chunks_exact(width).enumerate() {
        check_stop(stop)?;
        let y_row = &luma[y];
        let north = (y % GROUP != 0).then(|| (&blue[(y - 1) * width..y * width], &luma[y - 1]));
        for x in 0..width {
            let residual = |row: &[i32], north: Option<&[i32]>| {
                let has_left = x % GROUP != 0;
                let pred = match (north, has_left) {
                    (Some(top), true) => clamped_gradient(top[x], row[x - 1], top[x - 1]),
                    (Some(top), false) => top[x],
                    (None, true) => row[x - 1],
                    (None, false) => 0,
                };
                row[x] - pred
            };
            let dy = residual(y_row, north.map(|(_, y)| y.as_slice()));
            if dy == 0 {
                continue;
            }
            let db = residual(row, north.map(|(b, _)| b));
            let slope = (db as f32 / (dy as f32 * step)).round_ties_even() as i32;
            weights[(slope.clamp(-LIMIT, LIMIT) + LIMIT) as usize] += u64::from(dy.unsigned_abs());
        }
    }
    let half = weights.iter().sum::<u64>() / 2;
    let mut cumulative = 0;
    Ok(weights
        .iter()
        .position(|&weight| {
            cumulative += weight;
            cumulative > half
        })
        .map_or(0, |bin| bin as i32 - LIMIT))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blue_correlation_uses_the_final_luma_across_lf_groups() {
        let (width, height) = (259, 7);
        let mut transform = TransformOutput::new(width, height, None).unwrap();
        let mut params = DistanceParams::compute(4.0);
        params.scale_dc = 1.0;
        params.extra_dc_precision = 0;
        params.ytob_lf = 0;
        params.inv_dc_quant = [4096.0, 512.0, 256.0];
        let mut state = 7u32;
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let luma = 4 * (1 + ((state >> 24) & 127) as i32);
                transform.quant_dc[1][y][x] = luma;
                transform.quant_dc[2][y][x] = luma / 4;
                transform.float_dc[2][y * width + x] = (3 * luma) as f32 / 1024.0;
            }
        }
        let luma = transform.quant_dc[1].clone();
        refine_blue(&mut transform, &mut params, (width, height), None, None).unwrap();
        assert_eq!(params.ytob_lf, 42);
        assert_eq!(transform.quant_dc[1], luma);
        assert!(
            transform.quant_dc[2]
                .iter()
                .flatten()
                .all(|&level| level == 0)
        );
    }
}
