// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Frame X-DC quantizer search. Distortion is the low-frequency energy of
//! decoded DC error. The caller supplies the predictive rate model.

#![allow(clippy::too_many_arguments)]
use super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::dc_haar::MAX_LEVEL;
use super::rdo_math::{blur_separable_mirrored, gaussian_half_kernel};
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Result, check_stop};
use alloc::sync::Arc;
use alloc::vec::Vec;

const GROUP: usize = DC_GROUP_DIM_IN_BLOCKS;

fn blurred_error(
    targets: &[f32],
    levels: &[i32],
    width: usize,
    ratio: f32,
    kernel: &[f64],
    [errors, horizontal, blurred]: &mut [Vec<f64>; 3],
    stop: Option<&dyn enough::Stop>,
) -> Result<f64> {
    let height = targets.len() / width;
    let mut energy = 0.0;
    for y in (0..height).step_by(GROUP) {
        check_stop(stop)?;
        let h = (height - y).min(GROUP);
        for x in (0..width).step_by(GROUP) {
            let w = (width - x).min(GROUP);
            for (row, dst) in errors[..w * h].chunks_exact_mut(w).enumerate() {
                let start = (y + row) * width + x;
                for (i, error) in dst.iter_mut().enumerate() {
                    *error = f64::from(targets[start + i] - levels[start + i] as f32 * ratio);
                }
            }
            blur_separable_mirrored(errors, w, h, kernel, horizontal, blurred);
            energy += blurred[..w * h]
                .iter()
                .map(|&error| error * error)
                .sum::<f64>();
        }
    }
    Ok(energy)
}

/// Return the physical F16-roundtripped step and leave its levels in `best`.
/// `trial` initially holds the retained coarse-lattice levels.
pub(super) fn choose_x_step(
    targets: &[f32],
    width: usize,
    base: f32,
    trial: &mut Vec<i32>,
    best: &mut Vec<i32>,
    mut price: impl FnMut(&[i32], usize) -> f64,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<f32>> {
    const RATE_PENALTY: f64 = 0.02;
    if targets.iter().any(|target| !target.is_finite())
        || trial.iter().any(|level| level.unsigned_abs() > MAX_LEVEL)
    {
        return Ok(None);
    }
    let area = width.min(GROUP) * (targets.len() / width).min(GROUP);
    let _guard = MemoryBudget::reserve_opt(budget, 3 * area as u64 * size_of::<f64>() as u64)?;
    let fallible = budget.is_some_and(|budget| budget.is_fallible());
    let make_scratch = || -> Result<Vec<f64>> {
        let mut plane = vec_with_capacity_fallible(fallible, area)?;
        plane.resize(area, 0.0);
        Ok(plane)
    };
    let mut scratch = [make_scratch()?, make_scratch()?, make_scratch()?];
    let kernel = gaussian_half_kernel(3.0, 9);
    let mut best_cost = blurred_error(targets, trial, width, 1.0, &kernel, &mut scratch, stop)?
        + RATE_PENALTY * price(trial, width);
    let mut best_step = None;
    let mut last = base;
    for n in 1..=25 {
        check_stop(stop)?;
        let multiplier = 1.0 - 0.02 * n as f32;
        let step = crate::f16::f16_roundtrip(base * multiplier * 128.0)? / 128.0;
        if step <= 0.0 || step >= last {
            continue;
        }
        last = step;
        let ratio = step / base;
        let inverse = ratio.recip();
        for (level, &source) in trial.iter_mut().zip(targets) {
            *level = (source * inverse).round() as i32;
        }
        if trial.iter().any(|level| level.unsigned_abs() > MAX_LEVEL) {
            continue;
        }
        let error = blurred_error(targets, trial, width, ratio, &kernel, &mut scratch, stop)?;
        let cost = error + RATE_PENALTY * price(trial, width);
        if cost < best_cost {
            best_cost = cost;
            best_step = Some(step);
            core::mem::swap(trial, best);
        }
    }
    Ok(best_step)
}
