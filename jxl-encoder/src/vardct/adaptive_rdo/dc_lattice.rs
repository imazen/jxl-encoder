// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! The reference's three-round Y/B step race, on the selected source DC planes.

use alloc::sync::Arc;

use super::super::common::{DC_GROUP_DIM_IN_BLOCKS, pack_signed};
use super::super::dc_coding::clamped_gradient;
use super::super::frame::DistanceParams;
use super::super::quant::DC_QUANT;
use super::super::transform::TransformOutput;
use crate::budget::{MemoryBudget, try_alloc_vec, try_alloc_vec_f32};
use crate::color::xyb::linear_to_srgb_value;
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::error::{Result, check_stop};
use crate::f16::f16_bits_to_f32;

const CANDIDATES: usize = 9;
const HEADER_BITS: f64 = 48.0;
const MIN_GAIN: f64 = 0.02;
const CONFIG: HybridUintConfig = HybridUintConfig::new(4, 2, 0);

pub(super) struct GradPrice {
    hist: [u64; 64],
    extra: u64,
    count: u64,
}

impl GradPrice {
    pub(super) fn new() -> Self {
        Self {
            hist: [0; 64],
            extra: 0,
            count: 0,
        }
    }

    pub(super) fn push(&mut self, level: i32, predictor: i32) {
        let (symbol, _, bypass) = CONFIG.encode(pack_signed(level - predictor));
        self.hist[(symbol as usize).min(self.hist.len() - 1)] += 1;
        self.extra += u64::from(bypass);
        self.count += 1;
    }

    pub(super) fn bits(&self) -> f64 {
        let inv = (self.count.max(1) as f64).recip();
        self.hist
            .iter()
            .copied()
            .filter(|&n| n != 0)
            .fold(self.extra as f64, |sum, n| {
                sum - n as f64 * (n as f64 * inv).log2()
            })
    }
}

#[derive(Clone, Copy)]
struct Lattice {
    levels: [f32; 3],
    ytox: f32,
    ytob: f32,
}

impl Lattice {
    fn new(step: [f32; 3], params: &DistanceParams) -> Self {
        let inv = step.map(f32::recip);
        Self {
            levels: inv.map(|inv| inv * params.scale_dc),
            ytox: (params.ytox_lf as f32 / 84.0) * (inv[0] * step[1]),
            ytob: (1.0 + params.ytob_lf as f32 / 84.0) * (inv[2] * step[1]),
        }
    }

    fn y(self, y: f32) -> i32 {
        (y * self.levels[1]).round_ties_even() as i32
    }

    fn b(self, b: f32, y: i32) -> i32 {
        (-self.ytob)
            .mul_add(y as f32, b * self.levels[2])
            .round_ties_even() as i32
    }

    fn x(self, x: f32, y: i32) -> i32 {
        (-self.ytox)
            .mul_add(y as f32, x * self.levels[0])
            .round_ties_even() as i32
    }
}

struct Frame<'a> {
    source: [&'a [f32]; 3],
    width: usize,
    height: usize,
    budget: Option<&'a Arc<MemoryBudget>>,
}

impl Frame<'_> {
    fn rate(
        &self,
        lattice: Lattice,
        get_y: bool,
        rows: &mut [i32],
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f64> {
        let (mut prev, mut current) = rows.split_at_mut(self.width);
        let mut price = GradPrice::new();
        for y in 0..self.height {
            check_stop(stop)?;
            let has_north = y % DC_GROUP_DIM_IN_BLOCKS != 0;
            for x in 0..self.width {
                let offset = y * self.width + x;
                let luma = lattice.y(self.source[1][offset]);
                let value = if get_y {
                    luma
                } else {
                    lattice.b(self.source[2][offset], luma)
                };
                let has_west = x % DC_GROUP_DIM_IN_BLOCKS != 0;
                let prediction = match (has_west, has_north) {
                    (true, true) => clamped_gradient(prev[x], current[x - 1], prev[x - 1]),
                    (true, false) => current[x - 1],
                    (false, true) => prev[x],
                    (false, false) => 0,
                };
                price.push(value, prediction);
                current[x] = value;
            }
            core::mem::swap(&mut prev, &mut current);
        }
        Ok(price.bits())
    }

    fn error(&self, lattice: Lattice, stop: Option<&dyn enough::Stop>) -> Result<f64> {
        let (mut original, _orig) = try_alloc_vec_f32(self.budget, self.width * 3)?;
        let (mut decoded, _deco) = try_alloc_vec_f32(self.budget, self.width * 3)?;
        let (mut luma, _y) = try_alloc_vec_f32(self.budget, self.width)?;
        let (mut blue, _b) = try_alloc_vec_f32(self.budget, self.width)?;
        let mut error = 0.0;
        for y in 0..self.height {
            check_stop(stop)?;
            let span = y * self.width..(y + 1) * self.width;
            let [sx, sy, sb] = self.source.map(|plane| &plane[span.clone()]);
            for i in 0..self.width {
                let qy = lattice.y(sy[i]);
                let qb = lattice.b(sb[i], qy);
                luma[i] = qy as f32 / lattice.levels[1];
                blue[i] = (qb as f32 + qy as f32 * lattice.ytob) / lattice.levels[2];
            }
            jxl_simd::xyb_to_linear_rgb_batch(sx, sy, sb, &mut original, self.width);
            jxl_simd::xyb_to_linear_rgb_batch(sx, &luma, &blue, &mut decoded, self.width);
            for (&src, &output) in original.iter().zip(decoded.iter()) {
                let delta = f64::from(linear_to_srgb_value(src) - linear_to_srgb_value(output));
                error += delta * delta;
            }
        }
        Ok(error)
    }
}

fn canonical_step(step: f32) -> Result<f32> {
    super::nearest_half(128.0 * step).map(|wire| f16_bits_to_f32(wire) / 128.0)
}

pub(in crate::vardct) fn refine(
    output: &mut TransformOutput,
    params: &mut DistanceParams,
    (width, height): (usize, usize),
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let frame = Frame {
        source: output.float_dc.each_ref().map(|p| p.as_slice()),
        width,
        height,
        budget,
    };
    let base_steps = params.dc_quant_custom.unwrap_or(DC_QUANT);
    let mut steps = [[0.0; CANDIDATES]; 2];
    for (i, channel) in [1, 2].into_iter().enumerate() {
        steps[i][0] = base_steps[channel];
        for (j, step) in steps[i].iter_mut().enumerate().skip(1) {
            *step = canonical_step(base_steps[channel] * (1.0 - 0.01 * j as f32))?;
        }
    }
    let step_pair = |y, b| [base_steps[0], steps[0][y], steps[1][b]];
    let lattice = |y, b| Lattice::new(step_pair(y, b), params);
    let (mut rows, _rows) = try_alloc_vec::<i32>(budget, width * 2)?;
    let mut y_rate = [None; CANDIDATES];
    let mut pair_rate = [[None; CANDIDATES]; CANDIDATES];
    let mut cost = |y: usize, b: usize| -> Result<f64> {
        if let Some(bits) = pair_rate[y][b] {
            return Ok(bits);
        }
        let current = lattice(y, b);
        let y_bits = match y_rate[y] {
            Some(rate) => rate,
            None => {
                let rate = frame.rate(current, true, &mut rows, stop)?;
                y_rate[y] = Some(rate);
                rate
            }
        };
        let bits = y_bits + frame.rate(current, false, &mut rows, stop)?;
        pair_rate[y][b] = Some(bits);
        Ok(bits)
    };

    let baseline = cost(0, 0)?;
    let (mut best, mut y, mut b) = (baseline, 0, 0);
    for round in 0..3 {
        for candidate in 0..CANDIDATES {
            let (trial_y, trial_b) = if round == 1 {
                (candidate, b)
            } else {
                (y, candidate)
            };
            let price = cost(trial_y, trial_b)?;
            if price < best {
                (best, y, b) = (price, trial_y, trial_b);
            }
        }
    }
    let header = if params.dc_quant_custom.is_none() {
        HEADER_BITS
    } else {
        0.0
    };
    if best + header + MIN_GAIN * baseline >= baseline {
        return Ok(());
    }
    let chosen = lattice(y, b);
    let chosen_error = frame.error(chosen, stop)?;
    let default_error = frame.error(lattice(0, 0), stop)?;
    if chosen_error > default_error {
        let price = (width * height) as f64 / (2.0 * core::f64::consts::LN_2)
            * (chosen_error - default_error)
            / default_error;
        if baseline - best <= price {
            return Ok(());
        }
    }

    let chosen_steps = step_pair(y, b);
    for row in 0..height {
        check_stop(stop)?;
        for column in 0..width {
            let offset = row * width + column;
            let yq = chosen.y(frame.source[1][offset]);
            output.quant_dc[1][row][column] = yq;
            output.quant_dc[0][row][column] = chosen.x(frame.source[0][offset], yq);
            output.quant_dc[2][row][column] = chosen.b(frame.source[2][offset], yq);
        }
    }
    params.dc_quant_custom = Some(chosen_steps);
    params.inv_dc_quant = chosen_steps.map(f32::recip);
    Ok(())
}
