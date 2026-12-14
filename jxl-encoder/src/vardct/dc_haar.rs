// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! 2x2 source-band quantization and bounded candidate selection.

#![allow(clippy::too_many_arguments)]
use alloc::vec::Vec;

const DETAIL_STEPS: [f32; 4] = [0.5, 0.75, 1.0, 1.5];
pub(super) const MAX_LEVEL: u32 = 24_000;

/// All four values are in units of the current chroma DC lattice, with CfL
/// folded out using the final integer luma plane.
fn quantize_tile([a, b, c, d]: [f32; 4], fine_step: f32, detail_step: f32) -> [f32; 4] {
    let average = ((a + b + c + d) * 0.25 / fine_step).round() * fine_step;
    let detail = |v: f32| {
        if v.abs() < 0.75 * detail_step {
            0.0
        } else {
            (v / detail_step).round() * detail_step
        }
    };
    let horizontal = detail(((a - b) + (c - d)) * 0.25);
    let vertical = detail(((a - c) + (b - d)) * 0.25);
    let diagonal = detail(((a - b) - (c - d)) * 0.25);
    [
        average + horizontal + vertical + diagonal,
        average - horizontal + vertical - diagonal,
        average + horizontal - vertical - diagonal,
        average - horizontal - vertical + diagonal,
    ]
}

fn band_levels(target: &[f32], width: usize, fine_step: f32, detail_step: f32, out: &mut [i32]) {
    let inv = fine_step.recip();
    transform_bands(
        target,
        width,
        out,
        |tile| quantize_tile(tile, fine_step, detail_step),
        |value, _, _| (value * inv).round() as i32,
    );
}

fn transform_bands(
    target: &[f32],
    width: usize,
    out: &mut [i32],
    tile: impl Fn([f32; 4]) -> [f32; 4],
    quantize: impl Fn(f32, usize, usize) -> i32,
) {
    for (pair, (input, output)) in target
        .chunks_exact(2 * width)
        .zip(out.chunks_exact_mut(2 * width))
        .enumerate()
    {
        let (top, bottom) = input.split_at(width);
        let (top_out, bottom_out) = output.split_at_mut(width);
        let y = 2 * pair;
        for x in (0..width - 1).step_by(2) {
            let [a, b, c, d] = tile([top[x], top[x + 1], bottom[x], bottom[x + 1]]);
            top_out[x] = quantize(a, x, y);
            top_out[x + 1] = quantize(b, x + 1, y);
            bottom_out[x] = quantize(c, x, y + 1);
            bottom_out[x + 1] = quantize(d, x + 1, y + 1);
        }
        if !width.is_multiple_of(2) {
            let x = width - 1;
            top_out[x] = quantize(top[x], x, y);
            bottom_out[x] = quantize(bottom[x], x, y + 1);
        }
    }
    let height = target.len() / width;
    if !height.is_multiple_of(2) {
        let last = target.len() - width;
        for (x, (level, &value)) in out[last..].iter_mut().zip(&target[last..]).enumerate() {
            *level = quantize(value, x, height - 1);
        }
    }
}

fn source_haar_tile([a, b, c, d]: [f32; 4], detail_step: f32) -> [f32; 4] {
    let average = ((a + b + c + d) * 0.5).round() * 0.5;
    let detail = |v: f32| ((v.abs() / detail_step + (1.0 - 0.7)).floor() * detail_step).copysign(v);
    let horizontal = detail((a - b + c - d) * 0.25);
    let vertical = detail((a + b - c - d) * 0.25);
    let diagonal = detail((a - b - c + d) * 0.25);
    [
        average + horizontal + vertical + diagonal,
        average - horizontal + vertical - diagonal,
        average + horizontal - vertical - diagonal,
        average - horizontal - vertical + diagonal,
    ]
}

/// The source search smooths on an exact half lattice, then rounds and measures
/// error using the actual F16-signaled step and its corresponding CfL.
pub(super) enum BandLattice<'a> {
    Native(f32),
    Source {
        ratio: f32,
        luma: &'a [Vec<i32>],
        coarse_cfl: f32,
        fine_cfl: f32,
    },
}

impl BandLattice<'_> {
    fn trial_levels(&self, targets: &[f32], width: usize, detail: f32, trial: &mut [i32]) {
        match *self {
            Self::Native(step) => band_levels(targets, width, step, detail, trial),
            Self::Source {
                ratio,
                luma,
                coarse_cfl,
                fine_cfl,
            } => {
                transform_bands(
                    targets,
                    width,
                    trial,
                    |tile| source_haar_tile(tile, detail),
                    |value, x, y| {
                        let y = luma[y][x] as f32;
                        ((value + y * coarse_cfl) / ratio - y * fine_cfl).round() as i32
                    },
                );
            }
        }
    }

    fn trial_error(&self, targets: &[f32], levels: &[i32], width: usize) -> f64 {
        match *self {
            Self::Native(step) => squared_error(targets, levels, step),
            Self::Source {
                ratio,
                luma,
                coarse_cfl,
                fine_cfl,
            } => targets
                .chunks_exact(width)
                .zip(levels.chunks_exact(width))
                .zip(luma)
                .flat_map(|((targets, levels), luma)| targets.iter().zip(levels).zip(luma))
                .map(|((&target, &level), &y)| {
                    let y = y as f32;
                    let decoded = (level as f32 + y * fine_cfl) * ratio - y * coarse_cfl;
                    let error = f64::from(target - decoded);
                    error * error
                })
                .sum(),
        }
    }
}

fn squared_error(targets: &[f32], levels: &[i32], step: f32) -> f64 {
    targets
        .iter()
        .zip(levels)
        .map(|(&target, &level)| {
            let error = f64::from(target - level as f32 * step);
            error * error
        })
        .sum()
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BandChoice {
    pub(super) detail: f32,
    pub(super) error: f64,
    pub(super) bits: f64,
}

/// Keep the transform independent of the coding price and the frame policy.
pub(super) fn choose_bands<E>(
    targets: &[f32],
    width: usize,
    lattice: BandLattice<'_>,
    error_ratio: f64,
    trial: &mut Vec<i32>,
    best: &mut Vec<i32>,
    mut price: impl FnMut(&[i32], usize) -> Result<f64, E>,
    mut check: impl FnMut() -> Result<(), E>,
    mut observe: impl FnMut(Option<f32>, f64, Option<f64>),
) -> Result<Option<BandChoice>, E> {
    if trial.iter().any(|level| level.unsigned_abs() > MAX_LEVEL) {
        return Ok(None);
    }
    let base_error = squared_error(targets, trial, 1.0);
    if !base_error.is_finite() || base_error <= 0.0 {
        return Ok(None);
    }
    let base_bits = price(trial, width)?;
    observe(None, base_error, Some(base_bits));
    if base_bits <= 0.0 {
        return Ok(None);
    }
    let lambda = base_bits / base_error;
    let source = matches!(lattice, BandLattice::Source { .. });
    let mut limit = if source {
        (base_bits + lambda * base_error) * 0.98
    } else {
        1.96 * base_bits
    };
    let mut choice = None;
    for detail in DETAIL_STEPS {
        check()?;
        lattice.trial_levels(targets, width, detail, trial);
        let error = lattice.trial_error(targets, trial, width);
        if error > base_error * error_ratio
            || trial.iter().any(|level| level.unsigned_abs() > MAX_LEVEL)
        {
            observe(Some(detail), error, None);
            continue;
        }
        let bits = price(trial, width)?;
        observe(Some(detail), error, Some(bits));
        let cost = bits + lambda * error;
        if (bits < base_bits || (source && bits == base_bits)) && cost < limit {
            choice = Some(BandChoice {
                detail,
                error,
                bits,
            });
            limit = cost;
            core::mem::swap(trial, best);
        }
    }
    Ok(choice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_deadzone_retains_the_band_above_seventy_percent() {
        assert_eq!(
            source_haar_tile([0.72, -0.72, 0.72, -0.72], 1.0),
            [1.0, -1.0, 1.0, -1.0],
        );
        assert_eq!(
            source_haar_tile([1.6, -1.6, 1.6, -1.6], 1.0),
            [1.0, -1.0, 1.0, -1.0],
        );
    }

    #[test]
    fn source_band_reprojects_an_odd_edge_through_both_cfl_steps() {
        let luma = vec![vec![0, 0, 8], vec![0, 0, -8], vec![8, 0, -8]];
        let lattice = BandLattice::Source {
            ratio: 0.5,
            luma: &luma,
            coarse_cfl: 0.75,
            fine_cfl: 1.375,
        };
        let targets = [0.0, 0.0, 0.49, 0.0, 0.0, -0.49, 0.49, 0.0, -0.49];
        let mut levels = [0; 9];
        lattice.trial_levels(&targets, 3, 1.0, &mut levels);
        assert_eq!(levels, [0, 0, 2, 0, 0, -2, 2, 0, -2]);
        let residual = f64::from(0.49_f32 - 0.5_f32);
        assert_eq!(
            lattice.trial_error(&targets, &levels, 3),
            4.0 * residual * residual
        );
    }

    #[test]
    fn source_band_allows_equal_rate_when_error_improves() {
        let luma = vec![vec![0; 2]; 2];
        let mut stock = vec![0, 1, 0, 1];
        let mut best = vec![0; 4];
        let choice = choose_bands(
            &[0.49, 0.51, 0.49, 0.51],
            2,
            BandLattice::Source {
                ratio: 0.5,
                luma: &luma,
                coarse_cfl: 0.0,
                fine_cfl: 0.0,
            },
            1.0,
            &mut stock,
            &mut best,
            |_, _| Ok(10.0),
            || Ok::<_, core::convert::Infallible>(()),
            |_, _, _| {},
        )
        .unwrap()
        .unwrap();
        assert_eq!(choice.bits, 10.0);
        assert_eq!(best, [1; 4]);
    }

    fn price(levels: &[i32], _width: usize) -> f64 {
        let first = levels[0].unsigned_abs();
        f64::from(
            first
                + levels
                    .windows(2)
                    .map(|pair| pair[0].abs_diff(pair[1]))
                    .sum::<u32>(),
        )
    }

    #[test]
    fn flat_detail_is_removed_and_edge_samples_remain() {
        let mut levels = [0; 9];
        band_levels(
            &[0.49, 0.51, 5.5, 0.51, 0.49, -5.0, 1.0, -1.5, 0.5],
            3,
            0.5,
            0.75,
            &mut levels,
        );
        assert_eq!(levels, [1, 1, 11, 1, 1, -10, 2, -3, 1]);
    }

    #[test]
    fn strong_detail_is_retained() {
        assert_eq!(
            quantize_tile([2.5, -1.5, 2.5, -1.5], 0.5, 1.0),
            [2.5, -1.5, 2.5, -1.5],
        );
    }

    #[test]
    fn finer_lattice_makes_nearly_flat_source_cheaper_and_closer() {
        let targets = [0.49, 0.51].repeat(8);
        let mut stock = [0, 1].repeat(8);
        let mut best = vec![0; stock.len()];
        let base_error = squared_error(&targets, &stock, 1.0);
        let base_bits = price(&stock, 4);
        let choice = choose_bands(
            &targets,
            4,
            BandLattice::Native(0.5),
            1.0,
            &mut stock,
            &mut best,
            |levels, width| Ok(price(levels, width)),
            || Ok::<_, core::convert::Infallible>(()),
            |_, _, _| {},
        )
        .unwrap()
        .unwrap();
        assert!(choice.error < base_error && choice.bits < base_bits);
        assert_eq!(best, vec![1; 16]);
    }

    #[test]
    fn exact_stock_levels_are_retained() {
        let mut stock = vec![0, 1, 2, 3];
        let mut best = vec![0; 4];
        assert!(
            choose_bands(
                &[0.0, 1.0, 2.0, 3.0],
                2,
                BandLattice::Native(0.5),
                1.0,
                &mut stock,
                &mut best,
                |levels, width| Ok(price(levels, width)),
                || Ok::<_, core::convert::Infallible>(()),
                |_, _, _| {},
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(stock, [0, 1, 2, 3]);
    }
}
