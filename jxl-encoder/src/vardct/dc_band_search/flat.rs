// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Requantize flat chroma neighborhoods on the existing signaled DC lattice.
//! Three rolling rows of source block averages suffice, even across LF groups.

#![allow(clippy::too_many_arguments)]
use super::super::common::BLOCK_DIM;
use super::super::frame::DistanceParams;
use super::super::transform::DcLevels;
use super::{MAX_LEVEL, SourceBlueTarget};
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Result, check_stop};
use alloc::sync::Arc;

pub(in crate::vardct) fn enabled() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_DC_FLATTEN").is_some_and(|s| s == "flat-v1")
}

pub(in crate::vardct) fn apply(
    source: [&[f32]; 3],
    stride: usize,
    visible: (usize, usize),
    levels: &mut DcLevels,
    params: &DistanceParams,
    source_dc: Option<&[Vec<f32>; 3]>,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let (width, height) = visible;
    let (xb, yb) = (width.div_ceil(BLOCK_DIM), height.div_ceil(BLOCK_DIM));
    let blue = SourceBlueTarget::new(params);
    if let Some(source_dc) = source_dc {
        let cfl = params.dc_cfl_factor(2);
        let inv =
            params.inv_dc_quant[2] * params.scale_dc * (1u32 << params.extra_dc_precision) as f32;
        let [_, y, b] = &mut *levels;
        for row in 0..yb {
            check_stop(stop)?;
            for x in 0..xb {
                let index = row * xb + x;
                let luma = y[row][x];
                let target = super::super::adaptive_rdo::madd(
                    source_dc[2][index],
                    inv,
                    -(luma as f32) * cfl,
                );
                let level = blue.adjust(target, luma, source_dc[1][index]).round() as i32;
                if level.unsigned_abs() <= MAX_LEVEL {
                    b[row][x] = level;
                }
            }
        }
    }
    if xb < 3 || yb < 3 {
        return Ok(());
    }
    let _working = MemoryBudget::reserve_opt(budget, xb as u64 * 5 * size_of::<f32>() as u64)?;
    let fallible = budget.is_some_and(|b| b.is_fallible());
    let row = || {
        let mut values = vec_with_capacity_fallible(fallible, xb)?;
        values.resize(xb, 0.0f32);
        Ok::<_, crate::error::Error>(values)
    };
    let mut means = [row()?, row()?, row()?];
    let mut columns = vec_with_capacity_fallible(fallible, xb)?;
    columns.resize(xb, [0.0f32; 2]);
    let trace = super::super::regional_pipeline::trace_enabled();
    let [x, y, b] = levels;
    for (channel, chroma) in [(0, x), (2, b)] {
        let inv = params.inv_dc_quant[channel]
            * params.scale_dc
            * (1u32 << params.extra_dc_precision) as f32;
        let step = inv.recip();
        let spread = 0.35 * step;
        let cutoff = spread * spread;
        let cfl = params.dc_cfl_factor(channel);
        let mut changed = 0;
        block_row(source[channel], stride, visible, 0, &mut means[0]);
        block_row(source[channel], stride, visible, 1, &mut means[1]);
        for by in 1..yb - 1 {
            check_stop(stop)?;
            block_row(
                source[channel],
                stride,
                visible,
                by + 1,
                &mut means[(by + 1) % 3],
            );
            let rows = core::array::from_fn::<_, 3, _>(|i| &means[(by - 1 + i) % 3]);
            for (bx, column) in columns.iter_mut().enumerate() {
                let [a, b, c] = rows.map(|row| row[bx]);
                *column = [(a + b) + c, (a * a + b * b) + c * c];
            }
            for (bx, span) in columns.windows(3).enumerate() {
                let bx = bx + 1;
                let [left, center, right] = [span[0], span[1], span[2]];
                let mean = ((left[0] + center[0]) + right[0]) * (1.0 / 9.0);
                let sq_mean = ((left[1] + center[1]) + right[1]) * (1.0 / 9.0);
                if sq_mean - mean * mean >= cutoff {
                    continue;
                }
                let inherited = -(y[by][bx] as f32) * cfl;
                let inv_step = step.recip();
                let target = if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
                    mean.mul_add(inv_step, inherited)
                } else {
                    mean * inv_step + inherited
                };
                let target = if channel == 2
                    && let Some(source_dc) = source_dc
                {
                    blue.adjust(target, y[by][bx], source_dc[1][by * xb + bx])
                } else {
                    target
                };
                let level = target.round() as i32;
                if target.is_finite() && level.unsigned_abs() <= MAX_LEVEL {
                    changed += usize::from(chroma[by][bx] != level);
                    chroma[by][bx] = level;
                }
            }
        }
        if trace {
            eprintln!("dc-flat channel={channel} changed={changed}");
        }
    }
    Ok(())
}

fn block_row(
    source: &[f32],
    stride: usize,
    (width, height): (usize, usize),
    by: usize,
    means: &mut [f32],
) {
    means.fill(0.0);
    for dy in 0..BLOCK_DIM {
        let y = (by * BLOCK_DIM + dy).min(height - 1);
        let row = &source[y * stride..y * stride + width];
        let (blocks, tail) = row.as_chunks::<BLOCK_DIM>();
        for (dst, block) in means.iter_mut().zip(blocks) {
            let [a, b, c, d, e, f, g, h] = *block;
            *dst += ((a + b) + (c + d)) + ((e + f) + (g + h));
        }
        if !tail.is_empty() {
            let n = BLOCK_DIM - tail.len();
            *means.last_mut().expect("partial block") +=
                tail.iter().sum::<f32>() + row[width - 1] * n as f32;
        }
    }
    for sample in means {
        *sample *= 1.0 / 64.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_flat_blue_keeps_luma_compensation() {
        let size = (40, 40);
        let mut params = DistanceParams::compute(1.0);
        params.scale_dc = 1.0;
        params.extra_dc_precision = 0;
        params.ytob_lf = 0;
        params.inv_dc_quant = [4096.0, 512.0, 256.0];
        let source_dc = [
            vec![0.0; 25],
            vec![0.51 / 512.0; 25],
            vec![0.99 / 256.0; 25],
        ];
        let source: [Vec<f32>; 3] =
            core::array::from_fn(|c| vec![source_dc[c][0]; size.0 * size.1]);
        let input = || {
            [
                vec![vec![0; 5]; 5],
                vec![vec![1; 5]; 5],
                vec![vec![0; 5]; 5],
            ]
        };
        let mut stock = input();
        let mut coupled = input();
        let planes = source.each_ref().map(Vec::as_slice);
        apply(planes, size.0, size, &mut stock, &params, None, None, None).unwrap();
        apply(
            planes,
            size.0,
            size,
            &mut coupled,
            &params,
            Some(&source_dc),
            None,
            None,
        )
        .unwrap();
        assert_eq!(stock[2][2][2], 0);
        assert_eq!(coupled[2][2][2], 1);
        assert_eq!(coupled[1], stock[1]);
    }
}
