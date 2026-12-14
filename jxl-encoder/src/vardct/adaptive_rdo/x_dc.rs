// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Choose the X step from weighted prediction rate and low-passed error.

use super::super::common::DC_GROUP_DIM_IN_BLOCKS as GROUP_SIDE;
use super::super::frame::DistanceParams;
use super::super::quant::DC_QUANT;
use super::super::transform::TransformOutput;
use super::dc_price::DcPlanePrice;
use super::{f16_bits_to_f32, nearest_half};
use crate::budget::{MemoryBudget, try_alloc_vec};
use crate::error::{Result, check_stop};
use crate::modular::predictor::WeightedPredictorState;
use alloc::sync::Arc;

const RADIUS: usize = 9;
const TAPS: usize = 2 * RADIUS + 1;

fn mirrored(index: isize, count: usize) -> usize {
    let count = count as isize;
    let t = index.rem_euclid(2 * count);
    t.min(2 * count - 1 - t) as usize
}

fn taps() -> [f32; TAPS] {
    const SIGMA: f32 = 3.0;
    let mut filter = core::array::from_fn(|index| {
        let x = index as isize - RADIUS as isize;
        (-(x * x) as f32 / (2.0 * SIGMA * SIGMA)).exp()
    });
    let sum = filter.iter().sum::<f32>();
    for tap in &mut filter {
        *tap /= sum;
    }
    filter
}

fn energy(
    errors: &[f32],
    width: usize,
    height: usize,
    taps: &[f32; TAPS],
    horizontal: &mut [f32],
    padded: &mut [f32],
    accumulator: &mut [f32],
    stop: Option<&dyn enough::Stop>,
) -> Result<f64> {
    for (input, output) in errors
        .chunks_exact(width)
        .zip(horizontal.chunks_exact_mut(width))
    {
        check_stop(stop)?;
        for (x, v) in padded[..width + TAPS - 1].iter_mut().enumerate() {
            *v = input[mirrored(x as isize - RADIUS as isize, width)];
        }
        output.fill(0.0);
        for (i, &tap) in taps.iter().enumerate() {
            for (dst, &src) in output.iter_mut().zip(&padded[i..i + width]) {
                *dst = src.mul_add(tap, *dst);
            }
        }
    }
    let mut distortion = 0.0;
    for y in 0..height {
        check_stop(stop)?;
        let row = &mut accumulator[..width];
        row.fill(0.0);
        for (j, &tap) in taps.iter().enumerate() {
            let y = mirrored(y as isize + j as isize - RADIUS as isize, height);
            for (dst, &src) in row.iter_mut().zip(&horizontal[y * width..(y + 1) * width]) {
                *dst = src.mul_add(tap, *dst);
            }
        }
        distortion = row
            .iter()
            .fold(distortion, |sum, &v| sum + f64::from(v) * f64::from(v));
    }
    Ok(distortion)
}

pub(in crate::vardct) fn refine(
    transform: &mut TransformOutput,
    params: &mut DistanceParams,
    (width, height): (usize, usize),
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let dims = (width.min(GROUP_SIDE), height.min(GROUP_SIDE));
    let area = dims.0 * dims.1;
    let (mut trial, _trial) = try_alloc_vec::<i32>(budget, width * height)?;
    let (mut best, _best) = try_alloc_vec::<i32>(budget, width * height)?;
    let (mut levels, _levels) = try_alloc_vec::<i32>(budget, area)?;
    let (mut errors, _errors) = try_alloc_vec::<f32>(budget, area)?;
    let (mut horizontal, _horizontal) = try_alloc_vec::<f32>(budget, area)?;
    let (mut padded, _padded) = try_alloc_vec::<f32>(budget, dims.0 + TAPS - 1)?;
    let (mut accumulator, _accumulator) = try_alloc_vec::<f32>(budget, dims.0)?;
    let mut wp = WeightedPredictorState::with_defaults_and_budget(dims.0, budget)?;
    let kernel = taps();
    let mut steps = params.dc_quant_custom.unwrap_or(DC_QUANT);
    let base = steps[0] / DC_QUANT[0];
    let step_y = DC_QUANT[1] * (steps[1] / DC_QUANT[1]);
    let factor_x = f32::from(params.ytox_lf) / 84.0;
    let mut best_cost = f64::INFINITY;
    let mut best_id = 0;
    let mut best_step = steps[0];
    let mut base_cost = 0.0;
    for index in 0..=25 {
        check_stop(stop)?;
        let wanted = 1.0 - 0.02 * index as f32;
        let unit = DC_QUANT[0] * 128.0;
        let m = if index == 0 {
            1.0
        } else {
            (f16_bits_to_f32(nearest_half(unit * (base * wanted))?) / unit) / base
        };
        let relative_step = base * m;
        let inverse = DC_QUANT[0].recip() / relative_step;
        let factor = (inverse * step_y) * factor_x;
        let scale = inverse * params.scale_dc;
        let mut rate = DcPlanePrice::new();
        let mut distortion = 0.0;
        for y0 in (0..height).step_by(GROUP_SIDE) {
            let h = (height - y0).min(GROUP_SIDE);
            for x0 in (0..width).step_by(GROUP_SIDE) {
                let w = (width - x0).min(GROUP_SIDE);
                for y in 0..h {
                    check_stop(stop)?;
                    let at = (y0 + y) * width + x0;
                    for x in 0..w {
                        let qy = transform.quant_dc[1][y0 + y][x0 + x] as f32;
                        let source = transform.float_dc[0][at + x];
                        let target = source.mul_add(scale, -qy * factor);
                        let rounded = target.round_ties_even();
                        if !rounded.is_finite()
                            || rounded < i16::MIN as f32
                            || rounded > i16::MAX as f32
                        {
                            return Ok(());
                        }
                        let q = rounded as i32;
                        trial[at + x] = q;
                        levels[y * w + x] = q;
                        errors[y * w + x] = (target - rounded) * m;
                    }
                }
                rate.add(&levels[..w * h], w, h, &mut wp);
                distortion += energy(
                    &errors[..w * h],
                    w,
                    h,
                    &kernel,
                    &mut horizontal[..w * h],
                    &mut padded,
                    &mut accumulator,
                    stop,
                )?;
            }
        }
        let cost = distortion + 0.02 * rate.bits();
        if index == 0 {
            base_cost = cost;
        }
        if cost < best_cost {
            best_cost = cost;
            best_id = index;
            best_step = f16_bits_to_f32(nearest_half(unit * relative_step)?) / 128.0;
            core::mem::swap(&mut best, &mut trial);
        }
    }
    if std::env::var_os("IMAZEN_JXLRDO_CHROMA_DC_TRACE").as_deref() == Some("1".as_ref()) {
        eprintln!(
            "adaptive_x_dc_step selected={best_id} stock={} wire_step={best_step} cost={base_cost:.8}->{best_cost:.8}",
            steps[0]
        );
    }
    if best_id != 0 {
        steps[0] = best_step;
        params.dc_quant_custom = Some(steps);
        params.inv_dc_quant[0] = best_step.recip();
        for (dst, src) in transform.quant_dc[0]
            .iter_mut()
            .zip(best.chunks_exact(width))
        {
            dst[..width].copy_from_slice(src);
        }
    }
    Ok(())
}
