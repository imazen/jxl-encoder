// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fit DC leaf predictors under the actual clustered ANS literal prices.

use super::dc_entropy_refit::LiteralPrices;
use super::mode2_loop::dc_spatial::SelectedModel;
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Result, check_stop};
use crate::modular::channel::ModularImage;
use crate::modular::predictor::{Predictor, WeightedPredictorState, pack_signed};
use crate::modular::tree::{Tree, collect_tree_tokens};
use crate::modular::tree_revisit::TreeRaster;
use alloc::sync::Arc;

const PREDICTORS: usize = Predictor::Average4 as usize + 1;

pub(super) struct FittedTree {
    pub(super) tree: Tree,
    pub(super) wire: Vec<(u32, u32)>,
    pub(super) changed: usize,
    pub(super) protected: usize,
}

/// Samples and tree splits stay fixed, so each pixel can price every leaf
/// predictor from the same raster state. AC metadata is coded under the same
/// tree, so its leaves must keep their original predictors.
pub(super) fn repick(
    tree: &Tree,
    images: &[ModularImage],
    model: &SelectedModel<'_>,
    adaptive: bool,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<FittedTree>> {
    let leaves = tree.iter().filter(|node| node.property < 0).count();
    let _scratch = MemoryBudget::reserve_opt(
        budget,
        leaves as u64 * (size_of::<[f64; PREDICTORS]>() + size_of::<bool>()) as u64
            + (model.code.distributions.len() << model.code.log_alpha_size) as u64 * 4,
    )?;
    let mut costs = vec_with_capacity_fallible(budget.is_some(), leaves)?;
    costs.resize(leaves, [0.0_f64; PREDICTORS]);
    let mut protected = vec_with_capacity_fallible(budget.is_some(), leaves)?;
    protected.resize(leaves, false);
    for token in model.metadata.iter().flatten() {
        let Some(leaf) = protected.get_mut(token.context() as usize) else {
            return Ok(None);
        };
        *leaf = true;
    }
    if images.len() != model.dc_tokens.len() {
        return Ok(None);
    }
    #[cfg(not(feature = "adaptive-rdo"))]
    let prices = LiteralPrices::new(model.code);
    #[cfg(feature = "adaptive-rdo")]
    let prices = if adaptive {
        LiteralPrices::for_adaptive(model.code)
    } else {
        LiteralPrices::new(model.code)
    };
    for (group, (image, expected)) in images.iter().zip(model.dc_tokens).enumerate() {
        let raster = TreeRaster {
            tree,
            group_id: group as u32 + 1,
        };
        let mut expected = expected.iter();
        for (c, channel) in image.channels.iter().enumerate() {
            let width = channel.width();
            let mut state = WeightedPredictorState::new_with_budget(model.wp, width, budget)?;
            for y in 0..channel.height() {
                check_stop(stop)?;
                let mut gradient = 0;
                for (x, &value) in channel.row(y).iter().enumerate() {
                    let pred = raster.leaf_prediction(
                        channel,
                        &image.channels[..c],
                        x,
                        y,
                        &mut state,
                        &mut gradient,
                        None,
                    );
                    let Some(token) = pred.using(pred.leaf.predictor).token(value) else {
                        return Ok(None);
                    };
                    if !expected.next().is_some_and(|old| {
                        !old.is_lz77_length()
                            && old.context() == token.context()
                            && old.value == token.value
                    }) {
                        return Ok(None);
                    }
                    let leaf = token.context() as usize;
                    if !protected[leaf] {
                        pred.price_predictors(
                            value,
                            &mut costs[leaf],
                            |t| prices.cost(t),
                            adaptive,
                        );
                    }
                    state.update_errors(value, x, y, width);
                }
            }
        }
        if expected.next().is_some() {
            return Ok(None);
        }
    }

    let mut changed = 0;
    let mut tree = tree.clone();
    for leaf in tree.iter_mut().filter(|node| node.property < 0) {
        let c = leaf.context_id as usize;
        if !protected[c] {
            let mut best = leaf.predictor;
            for &predictor in Predictor::all_simple() {
                if costs[c][predictor as usize] < costs[c][best as usize] {
                    best = predictor;
                }
            }
            changed += usize::from(best != leaf.predictor);
            leaf.predictor = best;
        }
    }
    if changed == 0 {
        return Ok(None);
    }
    let wire = collect_tree_tokens(&tree)
        .into_iter()
        .map(|t| {
            let value = if t.is_signed {
                pack_signed(t.value)
            } else {
                t.value as u32
            };
            (t.context as u32, value)
        })
        .collect();
    Ok(Some(FittedTree {
        tree,
        wire,
        changed,
        protected: protected.into_iter().filter(|v| *v).count(),
    }))
}
