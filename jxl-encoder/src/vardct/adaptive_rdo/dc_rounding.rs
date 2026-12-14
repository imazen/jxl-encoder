// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Round X and B under frozen static-context prices before learning the LF tree.

use super::dc_price::ERROR_SPLITS;
pub(in crate::vardct) use super::dc_price::{CONTEXT_COUNT, error_context as static_context};
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::entropy_coding::{
    extraslow_prices::{f_log2, shannon_bits_u32},
    hybrid_uint::HybridUintConfig,
    token::Token,
};
use crate::error::{Result, check_stop};
use crate::modular::{
    channel::Channel,
    predictor::{
        Neighbors, Predictor, WeightedPredictorParams, WeightedPredictorState, pack_signed,
    },
    tree::{PropertyDecisionNode, Tree},
    tree_revisit::TreeRaster,
    tree_trellis::search_channel_with_predictor_levels,
};
use crate::vardct::{
    bitstream::build_vardct_dc_stream_image,
    common::DC_GROUP_DIM_IN_BLOCKS,
    dc_band_search::compensate_blue_target,
    dc_entropy_refit::adaptive::{offer, trial_levels},
    frame::DistanceParams,
    transform::TransformOutput,
};
use alloc::{sync::Arc, vec::Vec};

const ALPHABET: usize = 128;
const CONFIG: HybridUintConfig = HybridUintConfig::new(4, 2, 0);

#[derive(Clone, Copy)]
struct Population {
    counts: [u32; ALPHABET],
    extra: u64,
}

impl Population {
    const EMPTY: Self = Self {
        counts: [0; ALPHABET],
        extra: 0,
    };

    fn add(&mut self, token: Token) {
        let (symbol, _, bits) = CONFIG.encode(token.value);
        self.counts[symbol as usize] += 1;
        self.extra += u64::from(bits);
    }

    fn merge(&mut self, other: &Self) {
        for (sum, &n) in self.counts.iter_mut().zip(&other.counts) {
            *sum += n;
        }
        self.extra += other.extra;
    }

    fn bits(&self) -> f64 {
        shannon_bits_u32(&self.counts) + self.extra as f64
    }

    fn prices(&self) -> [f32; ALPHABET] {
        let total: u32 = self.counts.iter().sum();
        let total = f64::from(total) + 0.5 * ALPHABET as f64;
        self.counts
            .map(|n| f_log2(total / (f64::from(n) + 0.5)) as f32)
    }
}

fn walk(
    channel: &Channel,
    mut emit: impl FnMut(usize, [Token; 2]),
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let width = channel.width();
    let mut wp = WeightedPredictorState::with_defaults(width);
    for y in 0..channel.height() {
        check_stop(stop)?;
        for (x, &value) in channel.row(y).iter().enumerate() {
            let near = Neighbors::gather(channel, x, y);
            let (weighted, error) = wp.predict_and_property(x, y, width, &near);
            let gradient = Predictor::Gradient.predict_from_neighbors(&near);
            let ctx = static_context(error);
            emit(
                ctx,
                [weighted as i32, gradient]
                    .map(|pred| Token::new(ctx as u32, pack_signed(value - pred))),
            );
            wp.update_errors(value, x, y, width);
        }
    }
    Ok(())
}

/// An encoder-side balanced binary MA tree reproducing the static signed-log2
/// context lookup in the shared row trellis. The final learned tree is trained
/// and signaled independently.
fn search_tree(gradient: &[bool; CONTEXT_COUNT]) -> Tree {
    fn build(tree: &mut Tree, lo: usize, hi: usize, gradient: &[bool; CONTEXT_COUNT]) -> usize {
        let id = tree.len();
        if lo == hi {
            tree.push(PropertyDecisionNode {
                context_id: lo as u32,
                predictor: if gradient[lo] {
                    Predictor::Gradient
                } else {
                    Predictor::Weighted
                },
                ..Default::default()
            });
        } else {
            let mid = lo + (hi - lo) / 2;
            tree.push(PropertyDecisionNode {
                property: 15,
                splitval: ERROR_SPLITS[mid],
                ..Default::default()
            });
            tree[id].lchild = build(tree, lo, mid, gradient);
            tree[id].rchild = build(tree, mid + 1, hi, gradient);
        }
        id
    }
    let mut tree = Vec::with_capacity(2 * CONTEXT_COUNT - 1);
    build(&mut tree, 0, CONTEXT_COUNT - 1, gradient);
    tree
}

struct Trial {
    levels: Channel,
    error: [f64; 2],
}

pub(in crate::vardct) fn refine(
    transform: &mut TransformOutput,
    params: &DistanceParams,
    (width, height): (usize, usize),
    compensate_blue: bool,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let blocks = width * height;
    if transform.float_dc.iter().any(|p| p.len() != blocks) {
        return Ok(());
    }
    let dim = DC_GROUP_DIM_IN_BLOCKS;
    let columns = width.div_ceil(dim);
    let count = columns * height.div_ceil(dim);
    let _guard = MemoryBudget::reserve_opt(
        budget,
        blocks as u64 * 32 + 12 * CONTEXT_COUNT as u64 * size_of::<Population>() as u64,
    )?;
    let images = (0..count)
        .map(|g| build_vardct_dc_stream_image(&transform.quant_dc, g, columns, width, height))
        .collect::<Result<Vec<_>>>()?;
    if images
        .iter()
        .flat_map(|g| &g.channels)
        .flat_map(Channel::data)
        .any(|&v| i16::try_from(v).is_err())
    {
        return Ok(());
    }

    let fallible = budget.is_some_and(|b| b.is_fallible());
    let mut models = vec_with_capacity_fallible(fallible, 6 * CONTEXT_COUNT)?;
    models.resize(6 * CONTEXT_COUNT, Population::EMPTY);
    let slot = |mode, channel, ctx| (mode * 3 + channel) * CONTEXT_COUNT + ctx;
    for group in &images {
        for (c, plane) in group.channels.iter().enumerate() {
            walk(
                plane,
                |ctx, tokens| {
                    for (mode, token) in tokens.into_iter().enumerate() {
                        models[slot(mode, c, ctx)].add(token);
                    }
                },
                stop,
            )?;
        }
    }
    let gradient = core::array::from_fn(|ctx| {
        let mut pooled = [Population::EMPTY; 2];
        for (i, sum) in pooled.iter_mut().enumerate() {
            for c in 0..3 {
                sum.merge(&models[slot(i, c, ctx)]);
            }
        }
        pooled[0].counts.iter().sum::<u32>() >= 256 && pooled[1].bits() < 0.995 * pooled[0].bits()
    });
    let tree = search_tree(&gradient);

    let precision = (1u32 << params.extra_dc_precision) as f32;
    let scales = params.inv_dc_quant.map(|q| q * params.scale_dc * precision);
    let lambda = 0.04 + (0.15 - 0.04) * (params.distance - 1.0).clamp(0.0, 1.0);
    for (stream, c, weight) in [(1, 0, 1.5 * lambda), (2, 2, lambda)] {
        let baseline_bits: f64 = (0..CONTEXT_COUNT)
            .map(|ctx| models[slot(0, stream, ctx)].bits())
            .sum();
        let prices: Vec<_> = (0..CONTEXT_COUNT)
            .map(|ctx| models[slot(usize::from(gradient[ctx]), stream, ctx)].prices())
            .collect();
        let cfl = params.dc_cfl_factor(c);
        let results = crate::parallel::parallel_map(count, |g| {
            let group = &images[g];
            let mut levels = group.channels[stream].clone();
            let (left, top) = (g % columns * dim, g / columns * dim);
            let target = |x: usize, y: usize| {
                let i = (top + y) * width + left + x;
                let luma = group.channels[0].get(x, y);
                let source = transform.float_dc[c][i];
                let ideal = source.mul_add(scales[c], -(luma as f32 * cfl));
                if c == 2 && compensate_blue {
                    compensate_blue_target(
                        ideal,
                        luma,
                        transform.float_dc[1][i],
                        scales[c],
                        scales[1],
                    )
                } else {
                    ideal
                }
            };
            let raster = TreeRaster {
                tree: &tree,
                group_id: g as u32 + 1,
            };
            let updated = search_channel_with_predictor_levels(
                &mut levels,
                &[],
                raster,
                &WeightedPredictorParams::default(),
                budget,
                stop,
                |x, y, stock| trial_levels(stock, target(x, y)),
                |x, y, stock, pred| offer(stock, target(x, y), pred),
                |token| {
                    let (symbol, _, extra) = CONFIG.encode(token.value);
                    Some(
                        weight * (prices[token.context() as usize][symbol as usize] + extra as f32),
                    )
                },
            )?;
            let mut error = [0.0; 2];
            if updated.is_none() {
                return Ok::<_, crate::error::Error>(None);
            }
            for y in 0..levels.height() {
                check_stop(stop)?;
                for (x, (&old, &new)) in group.channels[stream]
                    .row(y)
                    .iter()
                    .zip(levels.row(y))
                    .enumerate()
                {
                    let ideal = target(x, y);
                    error[0] += f64::from(ideal - old as f32).powi(2);
                    error[1] += f64::from(ideal - new as f32).powi(2);
                }
            }
            Ok(Some(Trial { levels, error }))
        })
        .into_iter()
        .collect::<Result<Option<Vec<_>>>>()?;
        let Some(results) = results else {
            continue;
        };
        let mut populations = vec_with_capacity_fallible(fallible, CONTEXT_COUNT)?;
        populations.resize(CONTEXT_COUNT, Population::EMPTY);
        let mut error = [0.0; 2];
        for item in &results {
            walk(
                &item.levels,
                |ctx, tokens| populations[ctx].add(tokens[0]),
                stop,
            )?;
            error[0] += item.error[0];
            error[1] += item.error[1];
        }
        let bits: f64 = populations.iter().map(Population::bits).sum();
        let keep = bits + 8.0 < baseline_bits
            && error[1] + f64::from(weight) * bits < error[0] + f64::from(weight) * baseline_bits;
        if crate::vardct::regional_pipeline::trace_enabled() {
            eprintln!(
                "adaptive_dc_static_rounding channel={c} bits={baseline_bits:.2}->{bits:.2} error={error:?} kept={keep}"
            );
        }
        if keep {
            for (g, item) in results.iter().enumerate() {
                let (left, top) = (g % columns * dim, g / columns * dim);
                for (y, row) in (top..top + item.levels.height()).enumerate() {
                    transform.quant_dc[c][row][left..left + item.levels.width()]
                        .copy_from_slice(item.levels.row(y));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_trellis_uses_the_original_contexts_and_predictors() {
        let gradient = core::array::from_fn(|ctx| ctx % 2 == 0);
        let tree = search_tree(&gradient);
        for error in -1_024..=1_024 {
            let mut node = &tree[0];
            while node.property >= 0 {
                assert_eq!(node.property, 15);
                node = &tree[if error <= node.splitval {
                    node.lchild
                } else {
                    node.rchild
                }];
            }
            assert_eq!(node.context_id as usize, static_context(error));
            assert_eq!(
                node.predictor == Predictor::Gradient,
                gradient[static_context(error)]
            );
        }
    }
}
