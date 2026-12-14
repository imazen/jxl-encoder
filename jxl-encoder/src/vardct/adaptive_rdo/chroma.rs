// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::opsin::Opsin;
use super::{horizontal_sum, madd};
use crate::error::{Result, check_stop};

#[derive(Clone, Copy)]
pub(super) struct Chroma {
    pub(super) x_heavy: bool,
    pub(super) b_heavy: bool,
    pub(super) saturated: bool,
    pub(super) pair_b_fine: bool,
    pub(super) point_chroma: bool,
    pub(super) x_floor: u32,
    pub(super) b_scale: u32,
}

impl Chroma {
    pub(super) fn classify(
        image: Opsin<'_>,
        distance: f32,
        x_seed: u32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let [x_gradient, y_gradient, b_gradient] = gradient_sums(image, stop)?;
        let y_nonzero = y_gradient > f32::EPSILON;
        let x_heavy = y_nonzero && x_gradient / y_gradient >= 0.04;
        let b_heavy = y_nonzero && b_gradient / y_gradient >= 0.45;
        let content = chroma_content(image, stop)?;
        let pairs = (image.height.div_ceil(4) * image.width.saturating_sub(1)) as f32;
        let pair_b_fine = (1.25..2.25).contains(&distance)
            && pairs > 0.0
            && content.saturation > 1e-9
            && (x_gradient + b_gradient) / pairs / content.saturation >= 0.12;
        let point_chroma = !x_heavy && content.point_chroma;
        // Below 1.25 neither count changes the frame scale, except the
        // separate X-heavy B floor in the reference.
        let (x_steps, b_steps) = if distance >= 1.25 || x_heavy {
            pixel_steps(image, stop)?
        } else {
            (0, 0)
        };
        let mut x_floor = 2;
        let mut b_scale = 2;
        if distance >= 1.25 {
            x_floor += x_steps;
            b_scale += b_steps;
        }
        if x_heavy && b_steps > 0 {
            b_scale = 7;
        }
        if point_chroma && distance < 2.25 {
            x_floor = (x_floor.max(x_seed) + u32::from(distance >= 0.299)).min(7);
            b_scale = (b_scale + 1).min(7);
        }
        Ok(Self {
            x_heavy,
            b_heavy,
            saturated: content.saturation >= 0.055,
            pair_b_fine,
            point_chroma,
            x_floor,
            b_scale,
        })
    }

    pub(super) fn apply_scales(self, params: &mut crate::vardct::frame::DistanceParams) {
        if self.x_heavy && params.x_qm_scale == 2 {
            params.x_qm_scale = 3;
        }
        params.x_qm_scale = params.x_qm_scale.max(self.x_floor);
        params.b_qm_scale = self.b_scale;
    }
}

fn gradient_sums(image: Opsin<'_>, stop: Option<&dyn enough::Stop>) -> Result<[f32; 3]> {
    let mut sums = [[0.0; 8]; 3];
    for y in (0..image.height).step_by(4) {
        check_stop(stop)?;
        let [x, y, b] = [0, 1, 2].map(|c| image.row(c, y));
        for i in 0..image.width - 1 {
            let lane = i % 8;
            sums[0][lane] += (x[i + 1] - x[i]).abs();
            sums[1][lane] += (y[i + 1] - y[i]).abs();
            sums[2][lane] += ((b[i + 1] - y[i + 1]) - (b[i] - y[i])).abs();
        }
    }
    Ok(sums.map(horizontal_sum))
}

fn pixel_steps(image: Opsin<'_>, stop: Option<&dyn enough::Stop>) -> Result<(u32, u32)> {
    let mut x_counts = [0u64; 3];
    let mut b_counts = [0u64; 3];
    let mut exposed = false;
    let total_rows = image.height.saturating_sub(1);
    if total_rows >= 128 && crate::parallel::effective_threads() > 1 {
        const STRIP: usize = 64;
        let strips = total_rows.div_ceil(STRIP);
        let parts = crate::parallel::parallel_map(strips, |s| {
            let y0 = 1 + s * STRIP;
            let y1 = (y0 + STRIP).min(image.height);
            let mut lx = [0u64; 3];
            let mut lb = [0u64; 3];
            let mut lexp = false;
            for y in y0..y1 {
                check_stop(stop)?;
                let [xp, yp, bp] = [0, 1, 2].map(|c| image.row(c, y - 1));
                let [xr, yr, br] = [0, 1, 2].map(|c| image.row(c, y));
                for x in 1..image.width {
                    let x_step = (xr[x] - xr[x - 1]).abs().max((xr[x] - xp[x]).abs());
                    let b = br[x] - yr[x];
                    let b_step = (b - (br[x - 1] - yr[x - 1]))
                        .abs()
                        .max((b - (bp[x] - yp[x])).abs());
                    for (count, level) in lx.iter_mut().zip([0.015, 0.022, 0.026]) {
                        *count += u64::from(x_step >= level);
                    }
                    for (count, level) in lb.iter_mut().zip([0.28, 0.33, 0.38]) {
                        *count += u64::from(b_step > level);
                    }
                    let step = (br[x] - br[x - 1]).abs() + (br[x] - bp[x]).abs();
                    lexp |= (br[x] - yr[x] * 1.2) * step >= 0.13;
                }
            }
            Ok::<_, crate::error::Error>((lx, lb, lexp))
        });
        for part in parts {
            let (lx, lb, lexp) = part?;
            for i in 0..3 {
                x_counts[i] += lx[i];
                b_counts[i] += lb[i];
            }
            exposed |= lexp;
        }
    } else {
        for y in 1..image.height {
            check_stop(stop)?;
            let [xp, yp, bp] = [0, 1, 2].map(|c| image.row(c, y - 1));
            let [xr, yr, br] = [0, 1, 2].map(|c| image.row(c, y));
            for x in 1..image.width {
                let x_step = (xr[x] - xr[x - 1]).abs().max((xr[x] - xp[x]).abs());
                let b = br[x] - yr[x];
                let b_step = (b - (br[x - 1] - yr[x - 1]))
                    .abs()
                    .max((b - (bp[x] - yp[x])).abs());
                for (count, level) in x_counts.iter_mut().zip([0.015, 0.022, 0.026]) {
                    *count += u64::from(x_step >= level);
                }
                for (count, level) in b_counts.iter_mut().zip([0.28, 0.33, 0.38]) {
                    *count += u64::from(b_step > level);
                }
                let step = (br[x] - br[x - 1]).abs() + (br[x] - bp[x]).abs();
                exposed |= (br[x] - yr[x] * 1.2) * step >= 0.13;
            }
        }
    }
    let min_pixels = (((image.width * image.height) / 65_536).max(1) as u64) * 4;
    let level = |counts: [u64; 3]| counts.iter().filter(|&&n| n >= min_pixels).count() as u32;
    let b = match level(b_counts) {
        0 => 0,
        n => n - 1 + u32::from(exposed),
    };
    Ok((level(x_counts), b))
}

struct Content {
    saturation: f32,
    point_chroma: bool,
}

/// How much of a sample's luma deviation from its four axial neighbours at
/// one radius is an isolated maximum standing above all four of them,
/// accumulated as an energy ratio over many samples.
#[derive(Default)]
struct Isolation {
    /// Squared height of the sample above its brightest neighbour.
    above: f64,
    /// Squared deviation of the sample from the neighbour mean.
    deviation: f64,
}

impl Isolation {
    /// Accumulate one sample; returns its height above the brightest
    /// neighbour (negative when a neighbour is brighter) and the neighbour mean.
    fn add(&mut self, centre: f32, neighbours: [f32; 4]) -> (f32, f32) {
        let mean = neighbours.into_iter().sum::<f32>() * 0.25;
        let height = centre - neighbours.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let above = f64::from(height.max(0.0));
        let deviation = f64::from(centre - mean);
        self.above += above * above;
        self.deviation += deviation * deviation;
        (height, mean)
    }

    fn share(&self) -> f32 {
        if self.deviation > 1e-15 {
            (self.above / self.deviation) as f32
        } else {
            0.0
        }
    }
}

/// Statistics of a 1-in-4 grid of samples. A frame shows point chroma when it
/// is mostly dark, mildly coloured, and its luma detail is concentrated in a
/// sparse set of isolated bright points, both one pixel and four pixels out.
#[derive(Default)]
struct Census {
    samples: u32,
    dark: u32,
    colour: f32,
    /// Grid samples whose four-pixel cross fits inside the frame.
    interior: u32,
    /// Interior samples that are bright points on a dark background.
    points: u32,
    near: Isolation,
    far: Isolation,
}

impl Census {
    const DARK: f32 = 0.3;
    const POINT_HEIGHT: f32 = 0.1;
    const POINT_BACKGROUND: f32 = 0.35;

    fn point_chroma(&self) -> bool {
        let share = |n: u32| n as f32 / self.interior.max(1) as f32;
        self.colour / self.samples as f32 >= 0.005
            && self.dark as f32 / self.samples as f32 >= 0.5
            && (0.003..0.05).contains(&share(self.points))
            && self.far.share() >= 0.35
            && self.near.share() >= 0.12
    }
}

fn chroma_content(image: Opsin<'_>, stop: Option<&dyn enough::Stop>) -> Result<Content> {
    let mut census = Census::default();
    let (w, h) = (image.width, image.height);
    for row in 0..h.div_ceil(4) {
        check_stop(stop)?;
        let py = 4 * row;
        let [xs, ys, bs] = [0, 1, 2].map(|c| image.row(c, py));
        let inner_row = (4..h.saturating_sub(4)).contains(&py);
        for px in (0..w).step_by(4) {
            let y = ys[px];
            census.samples += 1;
            census.dark += u32::from(y < Census::DARK);
            census.colour += xs[px].abs() + (bs[px] - y).abs();
            if !inner_row || !(4..w.saturating_sub(4)).contains(&px) {
                continue;
            }
            let axial = |r: usize| {
                [
                    ys[px - r],
                    ys[px + r],
                    image.row(1, py - r)[px],
                    image.row(1, py + r)[px],
                ]
            };
            census.near.add(y, axial(1));
            let (height, background) = census.far.add(y, axial(4));
            census.interior += 1;
            census.points +=
                u32::from(height > Census::POINT_HEIGHT && background < Census::POINT_BACKGROUND);
        }
    }
    Ok(Content {
        saturation: census.colour / census.samples as f32,
        point_chroma: census.point_chroma(),
    })
}

impl Chroma {
    pub(super) fn protect_quant_field(
        self,
        image: Opsin<'_>,
        distance: f32,
        inv_scale: f32,
        raw: &mut [u8],
        floats: &mut [f32],
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        let fade_in = ((distance - 0.35) / 0.40).clamp(0.0, 1.0);
        let fade_out = 1.0 - (distance - 1.0).clamp(0.0, 1.0);
        let strength = 0.40 * fade_in * fade_out;
        if !(self.x_heavy || self.b_heavy) || strength <= 0.0 {
            return Ok(());
        }
        let cols = image.width.div_ceil(8);
        let rows = raw.len() / cols;
        if rows >= 16 && crate::parallel::effective_threads() > 1 {
            const STRIP: usize = 8;
            let strips = rows.div_ceil(STRIP);
            let raw_ref: &[u8] = raw;
            let parts = crate::parallel::parallel_map(strips, |s| {
                let by0 = s * STRIP;
                let by1 = (by0 + STRIP).min(rows);
                let mut edits = alloc::vec::Vec::new();
                for by in by0..by1 {
                    check_stop(stop)?;
                    let py = by * 8;
                    let h = (image.height - py).min(8);
                    for bx in 0..cols {
                        let px = bx * 8;
                        let w = (image.width - px).min(8);
                        let edges = (w - 1) * h + (h - 1) * w;
                        if edges == 0 {
                            continue;
                        }
                        let [chroma, chroma_grad, luma_grad] = block_stats(image, px, py, w, h);
                        let colour = knee(chroma / (w * h) as f32, 0.025, 0.1);
                        let structure = knee(chroma_grad / edges as f32, 0.006, 0.036);
                        let share = knee(chroma_grad / (chroma_grad + luma_grad + 1e-4), 0.25, 0.8);
                        let lift = madd(1.0 - MIXED_FLOOR, share * share, MIXED_FLOOR);
                        let boost = colour * structure * share * lift;
                        if boost > 0.0 {
                            let idx = by * cols + bx;
                            let cur = raw_ref[idx];
                            let gain = madd(PEAK_BOOST * strength, boost, 1.0);
                            let new_raw = (f32::from(cur) * gain).round().clamp(1.0, 255.0) as u8;
                            if new_raw != cur {
                                edits.push((idx, new_raw, f32::from(new_raw) / inv_scale));
                            }
                        }
                    }
                }
                Ok::<_, crate::error::Error>(edits)
            });
            for part in parts {
                for (idx, new_raw, new_float) in part? {
                    raw[idx] = new_raw;
                    floats[idx] = new_float;
                }
            }
            return Ok(());
        }
        for (by, (raw_row, float_row)) in raw
            .chunks_exact_mut(cols)
            .zip(floats.chunks_exact_mut(cols))
            .enumerate()
        {
            check_stop(stop)?;
            let py = by * 8;
            let h = (image.height - py).min(8);
            for (bx, (raw, float)) in raw_row.iter_mut().zip(float_row).enumerate() {
                let px = bx * 8;
                let w = (image.width - px).min(8);
                let edges = (w - 1) * h + (h - 1) * w;
                if edges == 0 {
                    continue;
                }
                let [chroma, chroma_grad, luma_grad] = block_stats(image, px, py, w, h);
                // Chroma detail the luma-driven field under-prices: a colourful
                // block with real chroma structure whose edge energy is mostly
                // chromatic. The boost scales with that chromatic share and is
                // lifted from `MIXED_FLOOR` toward the full `PEAK_BOOST` with
                // the share squared: mixed blocks get a gentle nudge, structure
                // luma cannot see at all gets the whole boost.
                let colour = knee(chroma / (w * h) as f32, 0.025, 0.1);
                let structure = knee(chroma_grad / edges as f32, 0.006, 0.036);
                let share = knee(chroma_grad / (chroma_grad + luma_grad + 1e-4), 0.25, 0.8);
                let lift = madd(1.0 - MIXED_FLOOR, share * share, MIXED_FLOOR);
                let boost = colour * structure * share * lift;
                if boost > 0.0 {
                    let gain = madd(PEAK_BOOST * strength, boost, 1.0);
                    let new_raw = (f32::from(*raw) * gain).round().clamp(1.0, 255.0) as u8;
                    if new_raw != *raw {
                        *raw = new_raw;
                        *float = f32::from(new_raw) / inv_scale;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Largest relative raise of a block's quantizer at full strength.
const PEAK_BOOST: f32 = 1.75;

/// Fraction of `PEAK_BOOST` available to a block that is only barely chromatic.
const MIXED_FLOOR: f32 = 0.2;

/// Weight rising linearly from 0 at `low` to 1 at `high`.
fn knee(value: f32, low: f32, high: f32) -> f32 {
    ((value - low) / (high - low)).clamp(0.0, 1.0)
}

fn block_stats(image: Opsin<'_>, px: usize, py: usize, w: usize, h: usize) -> [f32; 3] {
    let mut magnitude = [0.0; 8];
    let mut h_chroma = [0.0; 8];
    let mut h_luma = [0.0; 8];
    let mut v_chroma = [0.0; 8];
    let mut v_luma = [0.0; 8];
    for dy in 0..h {
        let [xs, ys, bs] = [0, 1, 2].map(|c| image.row(c, py + dy));
        let [nx, ny, nb] = [0, 1, 2].map(|c| image.row(c, py + dy + 1));
        for dx in 0..w {
            let x = px + dx;
            let cb = bs[x] - ys[x];
            magnitude[dx] += xs[x].abs() + cb.abs();
            if dx + 1 < w {
                let right_cb = bs[x + 1] - ys[x + 1];
                h_chroma[dx] += (xs[x + 1] - xs[x]).abs() + (right_cb - cb).abs();
                h_luma[dx] += (ys[x + 1] - ys[x]).abs();
            }
            if dy + 1 < h {
                let below_cb = nb[x] - ny[x];
                v_chroma[dx] += (nx[x] - xs[x]).abs() + (below_cb - cb).abs();
                v_luma[dx] += (ny[x] - ys[x]).abs();
            }
        }
    }
    [
        horizontal_sum(magnitude),
        horizontal_sum(h_chroma) + horizontal_sum(v_chroma),
        horizontal_sum(h_luma) + horizontal_sum(v_luma),
    ]
}

#[cfg(feature = "adaptive-rdo-polish")]
pub(in crate::vardct) fn polish_area_budget(
    image: Opsin<'_>,
    distance: f32,
    stop: Option<&dyn enough::Stop>,
) -> Result<bool> {
    if !(1.5..=4.0).contains(&distance) {
        return Ok(false);
    }
    let pairs = image.height.div_ceil(4) * image.width.saturating_sub(1);
    if pairs == 0
        || gradient_sums(image, stop)?[1] / (pairs as f32) < 0.06
        || chroma_content(image, stop)?.saturation < 0.055
    {
        return Ok(false);
    }
    let (bw, bh) = (image.width / 8, image.height / 8);
    let mut constant = 0;
    for by in 0..bh {
        check_stop(stop)?;
        for bx in 0..bw {
            let x = bx * 8;
            let y = by * 8;
            constant += usize::from((0..3).all(|c| {
                let value = image.row(c, y)[x];
                (y..y + 8).all(|y| image.row(c, y)[x..x + 8].iter().all(|&p| p == value))
            }));
        }
    }
    Ok(bw == 0 || bh == 0 || (constant as f32) / ((bw * bh) as f32) < 0.15)
}
