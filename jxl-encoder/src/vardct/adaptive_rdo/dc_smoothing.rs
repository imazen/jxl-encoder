// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Choose the existing DC smoothing flag from the source luma block means.

use super::super::common::BLOCK_DIM;
use super::super::frame::DistanceParams;
use super::super::reconstruct::dequant_dc_grid;
use super::super::transform::DcLevels;
use crate::budget::MemoryBudget;
use crate::error::{Result, check_stop};
use alloc::sync::Arc;

fn sum8(a: &[f32]) -> f32 {
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

fn smooth(plane: &[f32], i: usize, width: usize) -> f32 {
    const CROSS: f32 = 0.20345139757231578;
    const CORNER: f32 = 0.0334829185968739;
    const CENTER: f32 = 1.0 - 4.0 * (CROSS + CORNER);
    let up = i - width;
    let down = i + width;
    let side = plane[up] + plane[down] + plane[i - 1] + plane[i + 1];
    let corner = plane[up - 1] + plane[up + 1] + plane[down - 1] + plane[down + 1];
    corner * CORNER + side * CROSS + plane[i] * CENTER
}

pub(in crate::vardct) fn select(
    source_y: &[f32],
    stride: usize,
    (width, height): (usize, usize),
    quant: &DcLevels,
    params: &DistanceParams,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<bool> {
    if width <= 2 || height <= 2 {
        return Ok(false);
    }
    let _dc = MemoryBudget::reserve_opt(budget, width as u64 * height as u64 * 12)?;
    let dc = dequant_dc_grid(quant, params, width, height);
    let scale = params
        .inv_dc_quant
        .map(|inv| inv * params.scale_dc * (1u32 << params.extra_dc_precision) as f32);
    let band_rows = 16.max(1024usize.div_ceil(width - 2));
    let bands = (height - 2).div_ceil(band_rows);
    let compare = |band: usize| -> Result<f32> {
        let first = 1 + band * band_rows;
        let mut result = 0.0;
        for y in first..(first + band_rows).min(height - 1) {
            check_stop(stop)?;
            for x in 1..width - 1 {
                let i = y * width + x;
                let value = dc[1][i];
                let filtered = smooth(&dc[1], i, width);
                let gap = [0, 2].into_iter().fold(0.5f32, |gap, c| {
                    gap.max((dc[c][i] - smooth(&dc[c], i, width)).abs() * scale[c])
                });
                let gap = gap.max((value - filtered).abs() * scale[1]);
                let next = value + (filtered - value) * (3.0 - 4.0 * gap).max(0.0);
                if value == next {
                    continue;
                }
                let sums: [f32; BLOCK_DIM] = core::array::from_fn(|dy| {
                    let start = (y * BLOCK_DIM + dy) * stride + x * BLOCK_DIM;
                    sum8(&source_y[start..start + BLOCK_DIM])
                });
                let mean = sum8(&sums) * (1.0 / 64.0);
                result += (next - value) * ((next - mean) + (value - mean));
            }
        }
        Ok(result)
    };
    let delta = if (width - 2) * (height - 2) >= 8192 {
        crate::parallel::parallel_map(bands, compare)
            .into_iter()
            .sum::<Result<f32>>()?
    } else {
        (0..bands).map(compare).sum::<Result<f32>>()?
    };
    if std::env::var_os("IMAZEN_JXLRDO_CHROMA_DC_TRACE").as_deref() == Some("1".as_ref()) {
        eprintln!(
            "adaptive_dc_smoothing enabled={} luma_error_change={delta:.9}",
            delta < 0.0
        );
    }
    Ok(delta < 0.0)
}
