// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Predictive rate estimates for VarDCT DC planes.

// The writer and trials use the same symbol walks; the estimates exclude
// tree serialization, ANS histogram headers, and LZ77.

use super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::dc_coding::{gradient_dc_symbol, walk_wp_dc_symbols};
use super::dc_tree_learn::DcTree;
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::modular::predictor::WeightedPredictorState;

const TOKENS: usize = 128;

/// Entropy of the native gradient coder's context/HybridUint symbols plus
/// bypass bits. Reset prediction at LF-group boundaries as the writer does.
/// Learned trees, histogram headers, and LZ costs are measured on the output.
pub(super) fn gradient_bits(levels: &[i32], width: usize) -> f64 {
    const GROUP: usize = DC_GROUP_DIM_IN_BLOCKS;
    let mut counts = [[0u32; TOKENS]; 34];
    let config = HybridUintConfig::default_config();
    let mut extra = 0u64;
    for (y, row) in levels.chunks_exact(width).enumerate() {
        let prior = (y % GROUP != 0).then(|| &levels[(y - 1) * width..y * width]);
        for (x, &sample) in row.iter().enumerate() {
            let new_group = x % GROUP == 0;
            let west = if new_group {
                prior.map_or(0, |above| above[x])
            } else {
                row[x - 1]
            };
            let north = prior.map_or(west, |above| above[x]);
            let northwest = prior
                .filter(|_| !new_group)
                .map_or(west, |above| above[x - 1]);
            let (context, residual) = gradient_dc_symbol(sample, north, west, northwest);
            let (token, _, bypass) = config.encode(residual);
            counts[context as usize - 11][token as usize] += 1;
            extra += u64::from(bypass);
        }
    }
    entropy_bits(&counts, extra)
}

pub(super) fn weighted_bits(
    levels: &[i32],
    width: usize,
    tree: &DcTree,
    state: &mut WeightedPredictorState,
) -> f64 {
    const GROUP: usize = DC_GROUP_DIM_IN_BLOCKS;
    let height = levels.len() / width;
    let config = HybridUintConfig::default_config();
    let mut counts = [[0u32; TOKENS]; 34];
    let mut extra = 0u64;
    for y in (0..height).step_by(GROUP) {
        for x in (0..width).step_by(GROUP) {
            state.clear();
            walk_wp_dc_symbols(
                |row| &levels[row * width..(row + 1) * width],
                x..(x + GROUP).min(width),
                y..(y + GROUP).min(height),
                tree,
                state,
                |context, residual| {
                    let (token, _, bypass) = config.encode(residual);
                    counts[context as usize][token as usize] += 1;
                    extra += u64::from(bypass);
                },
            );
        }
    }
    entropy_bits(&counts, extra)
}

/// ExtraSlow's chroma-band price normalizes each DC group's residual
/// populations separately, with its static weighted-predictor contexts.
#[cfg(feature = "adaptive-rdo")]
pub(super) fn source_weighted_bits(
    levels: &[i32],
    width: usize,
    state: &mut WeightedPredictorState,
    stop: Option<&dyn enough::Stop>,
) -> crate::error::Result<f64> {
    use super::adaptive_rdo::dc_rounding::{CONTEXT_COUNT, static_context};
    use super::dc_coding::walk_wp_dc_residuals;
    use crate::entropy_coding::extraslow_prices::f_log2;
    const GROUP: usize = DC_GROUP_DIM_IN_BLOCKS;
    let height = levels.len() / width;
    let config = HybridUintConfig::default_config();
    let mut bits = 0.0;
    for y in (0..height).step_by(GROUP) {
        for x in (0..width).step_by(GROUP) {
            crate::error::check_stop(stop)?;
            let mut counts = [[0u32; TOKENS]; CONTEXT_COUNT];
            let mut bypass = 0u64;
            state.clear();
            walk_wp_dc_residuals(
                |row| &levels[row * width..(row + 1) * width],
                x..(x + GROUP).min(width),
                y..(y + GROUP).min(height),
                state,
                |error, residual| {
                    let (symbol, _, extra) = config.encode(residual);
                    counts[static_context(error)][symbol as usize] += 1;
                    bypass += u64::from(extra);
                },
            );
            let mut group_bits = bypass as f64;
            for context in counts {
                let total = f64::from(context.iter().sum::<u32>());
                group_bits += context
                    .into_iter()
                    .filter(|&n| n != 0)
                    .map(|n| f64::from(n) * f_log2(total / f64::from(n)))
                    .sum::<f64>();
            }
            bits += group_bits;
        }
    }
    Ok(bits)
}

fn entropy_bits(counts: &[[u32; TOKENS]], extra: u64) -> f64 {
    let self_information = |count: u64| {
        let count = count as f64;
        count * count.log2()
    };
    extra as f64
        + counts
            .iter()
            .map(|histogram| {
                let total: u64 = histogram.iter().map(|&count| u64::from(count)).sum();
                if total == 0 {
                    return 0.0;
                }
                self_information(total)
                    - histogram
                        .iter()
                        .filter(|&&count| count != 0)
                        .map(|&count| self_information(u64::from(count)))
                        .sum::<f64>()
            })
            .sum::<f64>()
}

#[cfg(all(test, feature = "adaptive-rdo"))]
mod source_tests {
    use super::*;

    #[test]
    fn source_plane_prices_each_dc_group_independently() {
        let w = DC_GROUP_DIM_IN_BLOCKS;
        let left: Vec<i32> = (0..4 * w).map(|i| (i % 7) as i32).collect();
        let right: Vec<i32> = (0..4 * w).map(|i| (i % 31) as i32 - 16).collect();
        let joined = left
            .chunks_exact(w)
            .zip(right.chunks_exact(w))
            .flat_map(|(a, b)| a.iter().chain(b).copied())
            .collect::<Vec<_>>();
        let mut state = WeightedPredictorState::with_defaults(w);
        let left_bits = source_weighted_bits(&left, w, &mut state, None).unwrap();
        let right_bits = source_weighted_bits(&right, w, &mut state, None).unwrap();
        let joined_bits = source_weighted_bits(&joined, 2 * w, &mut state, None).unwrap();
        assert_eq!(joined_bits.to_bits(), (left_bits + right_bits).to_bits());
    }
}
