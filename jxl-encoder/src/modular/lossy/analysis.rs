// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fast subsampled physical content analysis for lossy modular encoding.
//!
//! Classifies 8-bit inputs into [`LossyModularClass`] (`Photo`, `ScreenUiText`,
//! `FlatVectorArt`, `Hybrid`) and tags per-group UI/text tiles in `< 0.5 ms`
//! so downstream stages can adapt deadzones, XYB patches, EPF, and LZ77.

use super::{ContentAnalysis, LossyModularClass};
use crate::error::Result;
use alloc::vec;

/// Analyze raw 8-bit pixel data to classify content and identify
/// UI/text `group_dim × group_dim` tiles for hybrid per-group deadzones.
pub(crate) fn analyze_content_u8(
    pixels: &[u8],
    w: usize,
    h: usize,
    bpp: usize,
    is_gray: bool,
    group_dim: usize,
    stop: Option<&dyn enough::Stop>,
) -> Result<ContentAnalysis> {
    let num_groups_x = w.div_ceil(group_dim);
    let num_groups_y = h.div_ceil(group_dim);
    let num_groups = num_groups_x * num_groups_y;

    if w < 4 || h < 4 || pixels.len() < w * h * bpp {
        return Ok(ContentAnalysis::photo(num_groups));
    }

    let c_len = if is_gray { 1 } else { 3.min(bpp) };
    // Subsample stride so even 4K images finish in < 0.3 ms.
    let step = if w * h > 1_000_000 {
        4
    } else if w * h > 250_000 {
        2
    } else {
        1
    };

    let mut exact_flat = 0u64;
    let mut sharp_adj_flat = 0u64;
    let mut pair_total = 0u64;

    let mut grp_flat = vec![0u32; num_groups];
    let mut grp_total = vec![0u32; num_groups];

    let luma_at = |off: usize| -> i32 {
        if is_gray {
            pixels[off] as i32
        } else {
            (pixels[off] as i32 + 2 * pixels[off + 1] as i32 + pixels[off + 2] as i32) >> 2
        }
    };

    let mut y = 0usize;
    let mut row_iter = 0usize;
    while y < h {
        if row_iter & 63 == 0 {
            crate::error::check_stop(stop)?;
        }
        row_iter += 1;
        let row_off = y * w * bpp;
        let gy = y / group_dim;
        let mut x = 1usize;
        while x < w {
            let cur = row_off + x * bpp;
            let prev = cur - bpp;
            let same = (0..c_len).all(|c| pixels[cur + c] == pixels[prev + c]);
            let gidx = gy * num_groups_x + (x / group_dim);
            grp_total[gidx] += 1;
            pair_total += 1;
            if same {
                exact_flat += 1;
                grp_flat[gidx] += 1;
            } else if x >= 2 {
                let prev2 = prev - bpp;
                let prev_same = (0..c_len).all(|c| pixels[prev + c] == pixels[prev2 + c]);
                if prev_same && (luma_at(cur) - luma_at(prev)).abs() >= 24 {
                    sharp_adj_flat += 1;
                }
            }
            x += step;
        }
        y += step;
    }

    // Check 8x8 flat blocks (strided over blocks for speed).
    let bw = w / 8;
    let bh = h / 8;
    let bstep = if bw * bh > 8192 { 2 } else { 1 };
    let mut flat_blocks = 0u64;
    let mut total_blocks = 0u64;
    let mut grp_flat_blk = vec![0u32; num_groups];
    let mut grp_tot_blk = vec![0u32; num_groups];

    let mut by = 0usize;
    let mut blk_row_iter = 0usize;
    while by < bh {
        if blk_row_iter & 31 == 0 {
            crate::error::check_stop(stop)?;
        }
        blk_row_iter += 1;
        let py0 = by * 8;
        let gy = py0 / group_dim;
        let mut bx = 0usize;
        while bx < bw {
            let px0 = bx * 8;
            let gidx = gy * num_groups_x + (px0 / group_dim);
            // Sample 16 points inside the 8x8 block (2x2 stride).
            let mut sum = 0i32;
            let mut sum_sq = 0i64;
            for dy in (0..8).step_by(2) {
                let row = (py0 + dy) * w * bpp;
                for dx in (0..8).step_by(2) {
                    let lv = luma_at(row + (px0 + dx) * bpp);
                    sum += lv;
                    sum_sq += (lv as i64) * (lv as i64);
                }
            }
            let mean_sq_16 = (sum as i64 * sum as i64) / 16;
            let var16 = sum_sq - mean_sq_16; // 16 * variance
            total_blocks += 1;
            grp_tot_blk[gidx] += 1;
            if var16 <= 64 {
                // variance <= 4.0
                flat_blocks += 1;
                grp_flat_blk[gidx] += 1;
            }
            bx += bstep;
        }
        by += bstep;
    }

    let exact_flat_ratio = exact_flat as f32 / pair_total.max(1) as f32;
    let flat_block_ratio = flat_blocks as f32 / total_blocks.max(1) as f32;
    let sharp_edge_ratio = sharp_adj_flat as f32 / pair_total.max(1) as f32;

    let mut group_is_ui = vec![false; num_groups];
    let mut ui_group_count = 0usize;
    for g in 0..num_groups {
        let gf = grp_flat[g] as f32 / grp_total[g].max(1) as f32;
        let gb = grp_flat_blk[g] as f32 / grp_tot_blk[g].max(1) as f32;
        if gf >= 0.30 && gb >= 0.35 {
            group_is_ui[g] = true;
            ui_group_count += 1;
        }
    }

    // Bounded unique-color probe only when image looks very flat (avoids overhead on photos).
    let unique_colors_capped = if !is_gray && exact_flat_ratio >= 0.45 && w * h <= 4_500_000 {
        let mut seen = hashbrown::HashSet::with_capacity(512);
        let mut exceeded = false;
        'outer: for py in 0..h {
            if py & 63 == 0 {
                crate::error::check_stop(stop)?;
            }
            let row = py * w * bpp;
            for px in 0..w {
                let o = row + px * bpp;
                let key = ((pixels[o] as u32) << 16)
                    | ((pixels[o + 1] as u32) << 8)
                    | (pixels[o + 2] as u32);
                seen.insert(key);
                if seen.len() > 256 {
                    exceeded = true;
                    break 'outer;
                }
            }
        }
        if exceeded { None } else { Some(seen.len()) }
    } else {
        None
    };

    let ui_frac = ui_group_count as f32 / num_groups.max(1) as f32;
    let class = if unique_colors_capped.is_some_and(|u| u <= 256)
        || (exact_flat_ratio >= 0.55 && flat_block_ratio >= 0.65 && sharp_edge_ratio < 0.002)
    {
        LossyModularClass::FlatVectorArt
    } else if (flat_block_ratio >= 0.42 && exact_flat_ratio >= 0.32)
        || (flat_block_ratio >= 0.32 && exact_flat_ratio >= 0.25 && sharp_edge_ratio >= 0.015)
    {
        // Check if it's actually a Hybrid (has substantial photo groups alongside UI groups)
        if num_groups >= 4 && (0.15..=0.72).contains(&ui_frac) && exact_flat_ratio < 0.62 {
            LossyModularClass::Hybrid
        } else {
            LossyModularClass::ScreenUiText
        }
    } else if (num_groups >= 4 && ui_frac >= 0.12)
        || (flat_block_ratio >= 0.18 && exact_flat_ratio >= 0.12)
    {
        LossyModularClass::Hybrid
    } else {
        LossyModularClass::Photo
    };

    Ok(ContentAnalysis {
        class,
        group_is_ui,
        has_text_edges: sharp_edge_ratio >= 0.0018,
    })
}
