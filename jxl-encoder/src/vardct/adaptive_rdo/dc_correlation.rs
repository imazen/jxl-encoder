// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Price X and B luma correlation against the retained source DC and wire steps.

use super::super::common::DC_GROUP_DIM_IN_BLOCKS as GROUP;
use super::super::frame::DistanceParams;
use super::super::transform::TransformOutput;
use super::dc_lattice::GradPrice;
use super::dc_price::DcPlanePrice;
use crate::budget::{MemoryBudget, try_alloc_vec};
use crate::error::{Result, check_stop};
use crate::modular::predictor::{WeightedPredictorState, clamped_gradient};
use alloc::sync::Arc;

const BLUE_LIMIT: i32 = 127;
const WINDOW: i32 = 6;
const HEADER_BITS: f64 = 50.0;

struct Plane<'a> {
    width: usize,
    height: usize,
    stock: &'a [Vec<i32>],
    luma: &'a [Vec<i32>],
    source: &'a [f32],
    scale: f32,
    ratio: f32,
    channel: usize,
    budget: Option<&'a Arc<MemoryBudget>>,
    stop: Option<&'a dyn enough::Stop>,
}

impl Plane<'_> {
    fn groups(&self) -> impl Iterator<Item = (usize, usize, usize, usize)> + '_ {
        (0..self.height).step_by(GROUP).flat_map(move |y| {
            (0..self.width).step_by(GROUP).map(move |x| {
                (
                    x,
                    y,
                    (self.width - x).min(GROUP),
                    (self.height - y).min(GROUP),
                )
            })
        })
    }

    fn target(&self, x: usize, y: usize, k: i32) -> f32 {
        let base = if self.channel == 2 { 1.0 } else { 0.0 };
        let cfl = self.ratio * (base + k as f32 / 84.0);
        self.source[y * self.width + x].mul_add(self.scale, -(self.luma[y][x] as f32 * cfl))
    }

    fn level(&self, x: usize, y: usize, k: i32) -> i32 {
        if k == 0 && self.channel == 0 {
            self.stock[y][x]
        } else {
            self.target(x, y, k).round_ties_even() as i32
        }
    }

    fn blue_seed(&self) -> Result<i32> {
        let mut weights = [0u64; 2 * BLUE_LIMIT as usize + 1];
        let step = self.ratio / 84.0;
        for (x0, y0, w, h) in self.groups() {
            for y in y0..y0 + h {
                check_stop(self.stop)?;
                for x in x0..x0 + w {
                    let residual = |p: &[Vec<i32>]| {
                        let sample = p[y][x];
                        let north = if y > y0 { p[y - 1][x] } else { 0 };
                        let west = if x > x0 { p[y][x - 1] } else { north };
                        let northwest = if x > x0 && y > y0 {
                            p[y - 1][x - 1]
                        } else {
                            west
                        };
                        sample
                            - if y > y0 {
                                clamped_gradient(north, west, northwest)
                            } else {
                                west
                            }
                    };
                    let ry = residual(self.luma);
                    if ry == 0 {
                        continue;
                    }
                    let rb = residual(self.stock);
                    let k = (rb as f32 / (ry as f32 * step)).round_ties_even() as i32;
                    weights[(k.clamp(-BLUE_LIMIT, BLUE_LIMIT) + BLUE_LIMIT) as usize] +=
                        u64::from(ry.unsigned_abs());
                }
            }
        }
        let half = weights.iter().sum::<u64>() / 2;
        let mut cumulative = 0;
        Ok(weights
            .iter()
            .position(|&n| {
                cumulative += n;
                cumulative > half
            })
            .map_or(0, |i| i as i32 - BLUE_LIMIT))
    }

    fn price_weighted(
        &self,
        k: i32,
        levels: &mut [i32],
        state: &mut WeightedPredictorState,
    ) -> Result<f64> {
        let mut frame = DcPlanePrice::new();
        let mut cost = 0.0;
        for (x0, y0, w, h) in self.groups() {
            let group = &mut levels[..w * h];
            for (dy, row) in group.chunks_exact_mut(w).enumerate() {
                check_stop(self.stop)?;
                for (dx, level) in row.iter_mut().enumerate() {
                    *level = self.level(x0 + dx, y0 + dy, k);
                }
            }
            if self.channel == 0 {
                let mut local = DcPlanePrice::new();
                local.add(group, w, h, state);
                cost += local.bits();
            } else {
                frame.add(group, w, h, state);
            }
        }
        Ok(if self.channel == 0 {
            cost
        } else {
            frame.bits()
        })
    }

    fn price_x(&self, k: i32, [top, current]: &mut [Vec<i32>; 2]) -> Result<(f64, f64)> {
        let mut rate = GradPrice::new();
        let mut error = 0.0;
        for (x0, y0, w, h) in self.groups() {
            let (mut above, mut row) = (&mut top[..w], &mut current[..w]);
            for y in y0..y0 + h {
                check_stop(self.stop)?;
                for x in 0..w {
                    let (n, w, nw) = if y == y0 {
                        let w = if x == 0 { 0 } else { row[x - 1] };
                        (w, w, w)
                    } else if x == 0 {
                        (above[x], above[x], above[x])
                    } else {
                        (above[x], row[x - 1], above[x - 1])
                    };
                    let level = self.level(x0 + x, y, k);
                    let d = self.target(x0 + x, y, k) - level as f32;
                    error += f64::from(d) * f64::from(d);
                    rate.push(level, clamped_gradient(n, w, nw));
                    row[x] = level;
                }
                core::mem::swap(&mut above, &mut row);
            }
        }
        Ok((rate.bits(), error))
    }

    fn pick(&self, header: f64) -> Result<i32> {
        let group_width = self.width.min(GROUP);
        let area = group_width * self.height.min(GROUP);
        let (mut levels, _levels) = try_alloc_vec::<i32>(self.budget, area)?;
        let mut state = WeightedPredictorState::with_defaults_and_budget(group_width, self.budget)?;
        if self.channel == 2 {
            let seed = self.blue_seed()?;
            let mut best = self.price_weighted(0, &mut levels, &mut state)?;
            let mut picked = 0;
            for k in (seed - WINDOW).max(-BLUE_LIMIT)..=(seed + WINDOW).min(BLUE_LIMIT) {
                if k == 0 {
                    continue;
                }
                let price = self.price_weighted(k, &mut levels, &mut state)? + header;
                if price < best {
                    best = price;
                    picked = k;
                }
            }
            return Ok(picked);
        }

        let (a, _a) = try_alloc_vec::<i32>(self.budget, group_width)?;
        let (b, _b) = try_alloc_vec::<i32>(self.budget, group_width)?;
        let (base, distortion) = self.price_x(0, &mut [a, b])?;
        let slopes = crate::parallel::parallel_map(255, |index| {
            let k = if index < 128 {
                index as i32 - 128
            } else {
                index as i32 - 127
            };
            let (a, _a) = try_alloc_vec::<i32>(self.budget, group_width)?;
            let (b, _b) = try_alloc_vec::<i32>(self.budget, group_width)?;
            let (bits, error) = self.price_x(k, &mut [a, b])?;
            Ok::<_, crate::error::Error>((k, bits, error))
        });
        let (mut best, mut picked) = (base, 0);
        for candidate in slopes {
            let (k, bits, error) = candidate?;
            if error <= distortion && bits + header < best {
                best = bits + header;
                picked = k;
            }
        }
        if picked != 0 {
            let base = self.price_weighted(0, &mut levels, &mut state)?;
            let refined = self.price_weighted(picked, &mut levels, &mut state)?;
            if refined + header >= base {
                picked = 0;
            }
        }
        Ok(picked)
    }
}

pub(in crate::vardct) fn refine(
    transform: &mut TransformOutput,
    params: &mut DistanceParams,
    (width, height): (usize, usize),
    channel: usize,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let slope = if channel == 0 {
        params.ytox_lf
    } else {
        params.ytob_lf
    };
    if slope != 0 || width == 0 || height == 0 {
        return Ok(());
    }
    let other = if channel == 0 {
        params.ytob_lf
    } else {
        params.ytox_lf
    };
    let plane = Plane {
        width,
        height,
        stock: &transform.quant_dc[channel],
        luma: &transform.quant_dc[1],
        source: &transform.float_dc[channel],
        scale: params.scale_dc * params.inv_dc_quant[channel],
        ratio: params.inv_dc_quant[channel] / params.inv_dc_quant[1],
        channel,
        budget,
        stop,
    };
    let picked = plane.pick(if other == 0 { HEADER_BITS } else { 0.0 })?;
    if std::env::var_os("IMAZEN_JXLRDO_CHROMA_DC_TRACE").as_deref() == Some("1".as_ref()) {
        eprintln!("adaptive_dc_correlation plane={channel} slope={slope}->{picked}");
    }
    if picked != 0 {
        let (mut levels, _working) = try_alloc_vec::<i32>(budget, width * height)?;
        for (y, row) in levels.chunks_exact_mut(width).enumerate() {
            check_stop(stop)?;
            for (x, level) in row.iter_mut().enumerate() {
                let q = plane.level(x, y, picked);
                if i16::try_from(q).is_err() {
                    return Ok(());
                }
                *level = q;
            }
        }
        for (dst, src) in transform.quant_dc[channel]
            .iter_mut()
            .zip(levels.chunks_exact(width))
        {
            dst[..width].copy_from_slice(src);
        }
        if channel == 0 {
            params.ytox_lf = picked as i8;
        } else {
            params.ytob_lf = picked as i8;
        }
    }
    Ok(())
}
