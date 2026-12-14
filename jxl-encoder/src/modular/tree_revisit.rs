// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Causal sample selection under an already chosen Modular predictor tree.

use super::channel::Channel;
use super::predictor::{
    Neighbors, Predictor, RowPredictorSample, WeightedPredictorParams, WeightedPredictorState,
    pack_signed,
};
use super::tree::{PropertyDecisionNode, Tree};
use super::tree_learn::{compute_spec_properties_into, reference_properties};
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::entropy_coding::token::Token;
use crate::error::{Error, Result, check_stop};
use alloc::sync::Arc;

#[derive(Clone, Copy)]
pub(crate) struct Prediction {
    context: u32,
    value: i32,
    multiplier: i32,
}

impl Prediction {
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub(crate) fn zero_residual_level(self) -> i32 {
        self.value
    }

    pub(crate) fn token(self, sample: i32) -> Option<Token> {
        let residual = sample.checked_sub(self.value)?;
        if residual % self.multiplier != 0 {
            return None;
        }
        Some(Token::new(
            self.context,
            pack_signed(residual / self.multiplier),
        ))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TreeRaster<'a> {
    pub(crate) tree: &'a Tree,
    pub(crate) group_id: u32,
}

pub(crate) struct LeafPrediction<'a> {
    pub(crate) leaf: &'a PropertyDecisionNode,
    neighbors: Neighbors,
    weighted: i32,
}

impl LeafPrediction<'_> {
    #[inline]
    pub(crate) fn using(&self, predictor: Predictor) -> Prediction {
        let base = if predictor == Predictor::Weighted {
            self.weighted
        } else {
            predictor.predict_from_neighbors(&self.neighbors)
        };
        self.with_base(base)
    }

    #[inline]
    fn with_base(&self, base: i32) -> Prediction {
        Prediction {
            context: self.leaf.context_id,
            value: base.wrapping_add(self.leaf.predictor_offset),
            multiplier: self.leaf.multiplier,
        }
    }

    #[cfg(feature = "ssim2-loop")]
    #[inline]
    pub(crate) fn price_predictors(
        &self,
        sample: i32,
        costs: &mut [f64],
        price: impl Fn(Token) -> Option<f32>,
        accumulate_f32: bool,
    ) {
        let mut bases = [0; 16];
        Predictor::predict_all_canonical(&self.neighbors, self.weighted, &mut bases);
        for (&base, cost) in bases.iter().zip(costs) {
            let bits = self
                .with_base(base)
                .token(sample)
                .and_then(&price)
                .unwrap_or(f32::INFINITY);
            if accumulate_f32 {
                *cost = f64::from(*cost as f32 + bits);
            } else {
                *cost += f64::from(bits);
            }
        }
    }
}

impl<'a> TreeRaster<'a> {
    /// The caller starts each row with a zero gradient and advances the
    /// weighted predictor with the chosen value before visiting the next cell.
    #[inline]
    pub(crate) fn predict(
        self,
        channel: &Channel,
        references: &[Channel],
        x: usize,
        y: usize,
        state: &mut WeightedPredictorState,
        gradient: &mut i32,
    ) -> Prediction {
        self.predict_in_row(channel, references, x, y, state, gradient, None)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_in_row(
        self,
        channel: &Channel,
        references: &[Channel],
        x: usize,
        y: usize,
        state: &mut WeightedPredictorState,
        gradient: &mut i32,
        history: Option<&[RowPredictorSample; 2]>,
    ) -> Prediction {
        let prediction = self.leaf_prediction(channel, references, x, y, state, gradient, history);
        prediction.using(prediction.leaf.predictor)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn leaf_prediction(
        self,
        channel: &Channel,
        references: &[Channel],
        x: usize,
        y: usize,
        state: &mut WeightedPredictorState,
        gradient: &mut i32,
        history: Option<&[RowPredictorSample; 2]>,
    ) -> LeafPrediction<'a> {
        let neighbors = Neighbors::gather_in_row(channel, x, y, history);
        let (weighted, max_error) =
            state.predict_in_row(x, y, channel.width(), &neighbors, history);
        let mut properties = [0; 16];
        compute_spec_properties_into(
            &mut properties,
            references.len() as u32,
            self.group_id,
            x,
            y,
            &neighbors,
            *gradient,
            max_error,
        );
        *gradient = properties[9];
        let mut leaf = &self.tree[0];
        while leaf.property >= 0 {
            let property = leaf.property as usize;
            let value = if let Some(value) = properties.get(property) {
                *value
            } else {
                let index = property - properties.len();
                references
                    .iter()
                    .rev()
                    .nth(index / 4)
                    .map_or(0, |r| reference_properties(r, x, y)[index % 4])
            };
            leaf = &self.tree[if value > leaf.splitval {
                leaf.rchild
            } else {
                leaf.lchild
            }];
        }
        LeafPrediction {
            leaf,
            neighbors,
            weighted: weighted as i32,
        }
    }
}

/// Select a sample before updating the weighted state and use that same sample
/// for the emitted token and all subsequent neighbors. References are the
/// already finalized, congruent earlier channels, in stream order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn revisit_channel(
    channel: &mut Channel,
    references: &[Channel],
    group_id: u32,
    tree: &Tree,
    wp: &WeightedPredictorParams,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
    mut choose: impl FnMut(usize, usize, i32, Prediction) -> i32,
) -> Result<Vec<Token>> {
    let width = channel.width();
    let height = channel.height();
    let raster = TreeRaster { tree, group_id };
    let mut state = WeightedPredictorState::new_with_budget(wp, width, budget)?;
    let mut tokens = vec_with_capacity_fallible(budget.is_some(), width * height)?;
    for y in 0..height {
        check_stop(stop)?;
        let mut gradient = 0;
        for x in 0..width {
            let prediction = raster.predict(channel, references, x, y, &mut state, &mut gradient);
            let original = channel.get(x, y);
            let sample = choose(x, y, original, prediction);
            let token = prediction.token(sample).ok_or_else(|| {
                Error::InvalidInput(
                    "DC candidate cannot be represented by its predictor leaf".into(),
                )
            })?;
            tokens.push(token);
            channel.set(x, y, sample);
            state.update_errors(sample, x, y, width);
        }
    }
    Ok(tokens)
}
