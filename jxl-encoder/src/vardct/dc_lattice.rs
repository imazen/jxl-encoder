// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Independent DC seed and coupled Y/B refinement from fractional source DC.

use super::dc_haar::MAX_LEVEL;
use super::dc_rate_model::gradient_bits;
use super::frame::DistanceParams;
use super::quant::DC_QUANT;
use super::quantize_wp::requantize_dc_from_float;
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::color::xyb::linear_to_srgb_value;
use crate::error::{Error, Result, check_stop};
use alloc::sync::Arc;

const PHASES: usize = 9;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Trial {
    Seed,
    Coupled,
    Luma,
}

impl Trial {
    pub(super) fn from_env() -> Option<Self> {
        match std::env::var("IMAZEN_JXLRDO_DC_LATTICE").as_deref() {
            Ok("independent-seed-v1") => Some(Self::Seed),
            Ok("coupled-phase-v1") => Some(Self::Coupled),
            Ok("luma-seed-v1") => Some(Self::Luma),
            _ => None,
        }
    }
}

fn wire_step(step: f32) -> Result<f32> {
    Ok(crate::f16::f16_roundtrip(step * 128.0)? / 128.0)
}

pub(super) fn install_steps(params: &mut DistanceParams, steps: [f32; 3]) {
    params.dc_quant_custom = Some(steps);
    params.inv_dc_quant = steps.map(f32::recip);
}

/// Set the effective DC lattice independently of the AC scale and field.
/// Channel weights carry the change through adaptive global-scale updates.
pub(super) fn seed(params: &mut DistanceParams, trial: Trial) -> Result<()> {
    if trial == Trial::Luma {
        let mut steps = params.dc_quant_custom.unwrap_or(DC_QUANT);
        let luma = wire_step(1.5 * steps[1])?;
        if luma > steps[1] {
            steps[1] = luma;
            install_steps(params, steps);
        }
        return Ok(());
    }

    let d = params.distance;
    let refinement = 1.35 - 0.35 * ((d - 3.0) / 2.0).clamp(0.0, 1.0);
    let very_low_quality = 1.0 - 0.30 * ((d - 8.0) / 7.0).clamp(0.0, 1.0);
    let fine = |d: f32| {
        let effective = (2.9 * (d / 2.9).powf(0.57)).clamp(0.5 * d, d);
        (1.12 / effective).min(50.0)
    };
    let nominal = fine(d) * refinement * very_low_quality;
    let luma_band = ((d - 1.25) / 0.5).min((5.0 - d) / 0.75).clamp(0.0, 1.0);
    let luma_coarsen = 1.0 + 0.15 * luma_band;
    let growth = ((fine(3.5) * 1.2625) / nominal).max(1.0);
    let scale = params.scale_dc * ((1u32 << params.extra_dc_precision) as f32) / nominal;
    let steps = [
        wire_step(DC_QUANT[0] * scale * 2.0 * growth.powf(-0.25))?,
        wire_step(DC_QUANT[1] * scale * luma_coarsen)?,
        wire_step(DC_QUANT[2] * scale * growth.powf(-0.5))?,
    ];
    if steps.iter().all(|&step| step.is_finite() && step > 0.0) {
        install_steps(params, steps);
    }
    Ok(())
}

fn phases(base: f32) -> Result<[f32; PHASES]> {
    let mut steps = [base; PHASES];
    for (index, step) in steps.iter_mut().enumerate().skip(1) {
        let candidate = wire_step(base * (1.0 - 0.01 * index as f32))?;
        if candidate > 0.0 {
            *step = candidate;
        }
    }
    Ok(steps)
}

fn valid(levels: &[i32]) -> bool {
    levels.iter().all(|q| q.unsigned_abs() <= MAX_LEVEL)
}

fn display_error(
    source: &[alloc::vec::Vec<f32>; 3],
    count: usize,
    y: f32,
    b: f32,
    cfl: f32,
) -> f64 {
    const STRIP: usize = 128;
    let mut original_rgb = [0.0; 3 * STRIP];
    let mut coded_rgb = [0.0; 3 * STRIP];
    let mut y_recon = [0.0; STRIP];
    let mut b_recon = [0.0; STRIP];
    let mut loss = 0.0;
    for start in (0..count).step_by(STRIP) {
        let end = (start + STRIP).min(count);
        let n = end - start;
        let x = &source[0][start..end];
        let luma = &source[1][start..end];
        let blue = &source[2][start..end];
        for i in 0..n {
            let qy = (luma[i] * y).round();
            y_recon[i] = qy / y;
            let cb = qy * cfl;
            b_recon[i] = ((blue[i] * b - cb).round() + cb) / b;
        }
        jxl_simd::xyb_to_linear_rgb_batch(x, luma, blue, &mut original_rgb[..n * 3], n);
        jxl_simd::xyb_to_linear_rgb_batch(
            x,
            &y_recon[..n],
            &b_recon[..n],
            &mut coded_rgb[..n * 3],
            n,
        );
        for (&a, &z) in original_rgb[..n * 3].iter().zip(&coded_rgb[..n * 3]) {
            let error = f64::from(linear_to_srgb_value(a) - linear_to_srgb_value(z));
            loss += error * error;
        }
    }
    loss
}

/// Find fine Y/B phase adjustments on the physical lattice. Visit B, Y,
/// and B again, retaining the price table and the most recent Y raster.
/// Confirm the bit gain against the source DC reconstructed in display RGB.
pub(super) fn refine(
    float_dc: &[Vec<f32>; 3],
    quant_dc: &mut [Vec<Vec<i32>>; 3],
    params: &mut DistanceParams,
    width: usize,
    height: usize,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    if let Some(steps) = choose_steps(float_dc, params, width, height, budget, stop)? {
        install_steps(params, steps);
        requantize_dc_from_float(quant_dc, float_dc, width, height, params);
    }
    Ok(())
}

pub(super) fn choose_steps(
    float_dc: &[Vec<f32>; 3],
    params: &DistanceParams,
    width: usize,
    height: usize,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<[f32; 3]>> {
    if width < 2 || height < 2 {
        return Ok(None);
    }
    let Some(base) = params.dc_quant_custom else {
        return Ok(None);
    };
    let count = width.checked_mul(height).ok_or(Error::DimensionOverflow {
        width,
        height,
        channels: 3,
    })?;
    let _guard = MemoryBudget::reserve_opt(budget, count as u64 * 8)?;
    let fallible = budget.is_some_and(|b| b.is_fallible());
    let mut y_levels = vec_with_capacity_fallible(fallible, count)?;
    let mut b_levels = vec_with_capacity_fallible(fallible, count)?;
    let ys = phases(base[1])?;
    let bs = phases(base[2])?;
    let dc = float_dc;
    let precision = (1u32 << params.extra_dc_precision) as f32;
    let cfl = 1.0 + params.ytob_lf as f32 / 84.0;
    let y_recip = ys.map(f32::recip);
    let b_recip = bs.map(f32::recip);
    let y_inv = y_recip.map(|r| r * params.scale_dc * precision);
    let b_inv = b_recip.map(|r| r * params.scale_dc * precision);
    let cfl_at = |y: usize, b: usize| cfl * (b_recip[b] / y_recip[y]);
    let mut active_y = None;
    let mut y_bits = 0.0;
    let mut price = |y: usize, b: usize| -> f64 {
        if active_y != Some(y) {
            y_levels.clear();
            y_levels.extend(
                dc[1][..count]
                    .iter()
                    .map(|&v| (v * y_inv[y]).round() as i32),
            );
            y_bits = if valid(&y_levels) {
                gradient_bits(&y_levels, width)
            } else {
                f64::INFINITY
            };
            active_y = Some(y);
        }
        let b_cfl = cfl_at(y, b);
        b_levels.clear();
        b_levels.extend(
            dc[2][..count]
                .iter()
                .zip(&y_levels)
                .map(|(&v, &y_mode)| (v * b_inv[b] - y_mode as f32 * b_cfl).round() as i32),
        );
        if valid(&b_levels) {
            y_bits + gradient_bits(&b_levels, width)
        } else {
            f64::INFINITY
        }
    };
    let stock_bits = price(0, 0);
    if !stock_bits.is_finite() || stock_bits == 0.0 {
        return Ok(None);
    }
    let mut quotes = [[None; PHASES]; PHASES];
    quotes[0][0] = Some(stock_bits);
    let mut best_bits = stock_bits;
    let (mut best_y, mut best_b) = (0, 0);
    for channel in [2, 1, 2] {
        for phase in 0..PHASES {
            check_stop(stop)?;
            let (y, b) = if channel == 1 {
                (phase, best_b)
            } else {
                (best_y, phase)
            };
            let bits = *quotes[y][b].get_or_insert_with(|| price(y, b));
            if bits < best_bits {
                (best_y, best_b, best_bits) = (y, b, bits);
            }
        }
    }
    if best_bits >= 0.98 * stock_bits {
        return Ok(None);
    }
    let stock_loss = display_error(dc, count, y_inv[0], b_inv[0], cfl_at(0, 0));
    let loss = display_error(
        dc,
        count,
        y_inv[best_y],
        b_inv[best_b],
        cfl_at(best_y, best_b),
    );
    if !loss.is_finite() || !stock_loss.is_finite() {
        return Ok(None);
    }
    let penalty = if loss <= stock_loss {
        0.0
    } else {
        0.5 * count as f64 * (loss / stock_loss).log2()
    };
    if stock_bits - best_bits > penalty {
        let steps = [base[0], ys[best_y], bs[best_b]];
        if std::env::var_os("IMAZEN_JXLRDO_DC_LATTICE_TRACE").as_deref() == Some("1".as_ref()) {
            std::eprintln!(
                "dc-lattice y_phase={best_y} b_phase={best_b} wire_steps={steps:?} bits={stock_bits:.2}->{best_bits:.2} error={stock_loss:.8}->{loss:.8}"
            );
        }
        return Ok(Some(steps));
    }
    Ok(None)
}
