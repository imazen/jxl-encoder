// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Keep dense local detail in the retained children of the large layout search.

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::hierarchy::CHILD_BLOCKS;
use crate::budget::{MemoryBudget, try_alloc_vec_f32_dirty, vec_with_capacity_fallible};
use crate::error::{Error, Result, check_stop};
use crate::vardct::common::BLOCK_DIM;

pub(super) struct DetailLeaves {
    columns: usize,
    reserved: Vec<bool>,
    cutoff: f32,
}

impl DetailLeaves {
    pub(super) fn from_env(
        eligible: bool,
        rgb: &[f32],
        size: (usize, usize),
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Option<Self>> {
        if !eligible
            || !std::env::var_os("IMAZEN_JXLRDO_LAYOUT_TEXTURE")
                .is_some_and(|v| v == "leaf-guard-v1")
        {
            return Ok(None);
        }
        match Self::detect(rgb, size, budget, stop) {
            Err(Error::AllocationLimit { .. }) => Ok(None),
            result => result.map(Some),
        }
    }

    fn detect(
        rgb: &[f32],
        (width, height): (usize, usize),
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let (xb, yb) = (width.div_ceil(BLOCK_DIM), height.div_ceil(BLOCK_DIM));
        let columns = xb.div_ceil(CHILD_BLOCKS);
        let rows = yb.div_ceil(CHILD_BLOCKS);
        let (mut luma, _luma_budget) = try_alloc_vec_f32_dirty(budget, width * height)?;
        for (row, rgb) in luma
            .chunks_exact_mut(width)
            .zip(rgb.chunks_exact(3 * width))
        {
            check_stop(stop)?;
            for (value, pixel) in row.iter_mut().zip(rgb.as_chunks::<3>().0) {
                *value = 0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2];
            }
        }

        let _detail_budget =
            MemoryBudget::reserve_opt(budget, (8 * xb * yb + columns * rows) as u64)?;
        let mut detail = vec_with_capacity_fallible(budget.is_some(), xb * yb)?;
        for by in 0..yb {
            check_stop(stop)?;
            let y0 = by * BLOCK_DIM;
            let y1 = (y0 + BLOCK_DIM).min(height);
            for bx in 0..xb {
                let x0 = bx * BLOCK_DIM;
                let x1 = (x0 + BLOCK_DIM).min(width);
                let mut sum = 0.0;
                for y in y0..y1 {
                    let row = y * width;
                    let up = y.saturating_sub(1) * width;
                    let down = (y + 1).min(height - 1) * width;
                    for x in x0..x1 {
                        let center = 2.0 * luma[row + x];
                        let left = luma[row + x.saturating_sub(1)];
                        let right = luma[row + (x + 1).min(width - 1)];
                        sum += (left + right - center).abs()
                            + (luma[up + x] + luma[down + x] - center).abs();
                    }
                }
                detail.push(sum / ((x1 - x0) * (y1 - y0)) as f32);
            }
        }

        let mut ordered = vec_with_capacity_fallible(budget.is_some(), detail.len())?;
        ordered.extend_from_slice(&detail);
        let quartile = 3 * (ordered.len() - 1) / 4;
        let cutoff = *ordered.select_nth_unstable_by(quartile, f32::total_cmp).1;
        let mut reserved = vec_with_capacity_fallible(budget.is_some(), columns * rows)?;
        for leaf_y in 0..rows {
            check_stop(stop)?;
            let y0 = leaf_y * CHILD_BLOCKS;
            let y1 = (y0 + CHILD_BLOCKS).min(yb);
            for leaf_x in 0..columns {
                let x0 = leaf_x * CHILD_BLOCKS;
                let x1 = (x0 + CHILD_BLOCKS).min(xb);
                let hot = (y0..y1)
                    .map(|y| {
                        detail[y * xb + x0..y * xb + x1]
                            .iter()
                            .filter(|&&v| v > cutoff)
                            .count()
                    })
                    .sum::<usize>();
                reserved.push(2 * hot >= (y1 - y0) * (x1 - x0));
            }
        }
        Ok(Self {
            columns,
            reserved,
            cutoff,
        })
    }

    pub(super) fn excludes(&self, x: usize, y: usize, w: usize, h: usize) -> bool {
        let left = x / CHILD_BLOCKS;
        let right = (x + w).div_ceil(CHILD_BLOCKS);
        let top = y / CHILD_BLOCKS;
        let bottom = (y + h).div_ceil(CHILD_BLOCKS);
        (top..bottom).any(|y| {
            self.reserved[y * self.columns + left..y * self.columns + right]
                .iter()
                .any(|&leaf| leaf)
        })
    }

    pub(super) fn summary(&self) -> (usize, usize, f32) {
        (
            self.reserved.iter().filter(|&&leaf| leaf).count(),
            self.reserved.len(),
            self.cutoff,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::DetailLeaves;

    #[test]
    fn detailed_leaf_prevents_a_crossing_parent() {
        let (w, h) = (109, 99);
        let flat = vec![0.5; 3 * w * h];
        let unmarked = DetailLeaves::detect(&flat, (w, h), None, None).unwrap();
        assert_eq!(unmarked.summary().0, 0);
        let mut source = flat;
        for y in 32..64 {
            for x in 32..64 {
                source[3 * (y * w + x)..][..3].fill(((x + y) % 2) as f32);
            }
        }
        let guard = DetailLeaves::detect(&source, (w, h), None, None).unwrap();
        assert!(guard.excludes(0, 0, 8, 8));
        assert!(guard.excludes(4, 0, 4, 8));
        assert!(!guard.excludes(8, 8, 6, 5));
    }
}
