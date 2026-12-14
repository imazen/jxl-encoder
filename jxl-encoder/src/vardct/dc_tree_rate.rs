// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Incremental literal-rate quotes for one VarDCT DC group. The checkpoints
//! use the decoder's full weighted-predictor state at the start of each strip.

use super::dc_entropy_refit::LiteralPrices;
use crate::budget::MemoryBudget;
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};
use crate::modular::channel::{Channel, ModularImage};
use crate::modular::predictor::{WeightedPredictorParams, WeightedPredictorState};
use crate::modular::tree_revisit::{Prediction, TreeRaster};
use alloc::sync::Arc;
use core::ops::Range;

#[cfg(feature = "adaptive-rdo-polish")]
pub(in crate::vardct) mod local;

const CHECKPOINT_ROWS: usize = 8;

struct Strip {
    start: WeightedPredictorState,
    bits: f64,
}

pub(super) struct DcTreeRate<'a> {
    prices: &'a LiteralPrices<'a>,
    raster: TreeRaster<'a>,
    channels: [Vec<Strip>; 3],
}

pub(super) struct RateUpdate {
    first: usize,
    channels: [Vec<Strip>; 3],
    pub(super) delta_bits: f64,
    pub(super) changes: usize,
}

impl<'a> DcTreeRate<'a> {
    pub(super) fn new(
        prices: &'a LiteralPrices<'a>,
        raster: TreeRaster<'a>,
        image: &ModularImage,
        tokens: &[Token],
        wp: &WeightedPredictorParams,
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Option<Self>> {
        let mut channels = core::array::from_fn(|_| Vec::new());
        let mut expected = tokens.iter();
        for (c, strips) in channels.iter_mut().enumerate() {
            let plane = &image.channels[c];
            let width = plane.width();
            let mut state = WeightedPredictorState::new_with_budget(wp, width, budget)?;
            for y0 in (0..plane.height()).step_by(CHECKPOINT_ROWS) {
                check_stop(stop)?;
                let mut strip = Strip {
                    start: state.clone(),
                    bits: 0.0,
                };
                for y in y0..(y0 + CHECKPOINT_ROWS).min(plane.height()) {
                    let mut gradient = 0;
                    for x in 0..width {
                        let pred = raster.predict(
                            plane,
                            &image.channels[..c],
                            x,
                            y,
                            &mut state,
                            &mut gradient,
                        );
                        let level = plane.get(x, y);
                        let Some(token) = pred.token(level) else {
                            return Ok(None);
                        };
                        if !expected.next().is_some_and(|old| {
                            !old.is_lz77_length()
                                && old.context() == token.context()
                                && old.value == token.value
                        }) {
                            return Ok(None);
                        }
                        let Some(bits) = prices.cost(token) else {
                            return Ok(None);
                        };
                        strip.bits += f64::from(bits);
                        state.update_errors(level, x, y, width);
                    }
                }
                strips.push(strip);
            }
        }
        Ok(expected.next().is_none().then_some(Self {
            prices,
            raster,
            channels,
        }))
    }

    /// Run the candidate in a separate group buffer. The caller can discard
    /// it at any point, or accept the image and its replacement checkpoints
    /// together. Preceding planes are evaluated before dependent chroma.
    pub(super) fn quote(
        &self,
        image: &mut ModularImage,
        xs: Range<usize>,
        ys: Range<usize>,
        stop: Option<&dyn enough::Stop>,
        mut select: impl FnMut(usize, usize, usize, i32, &[Channel], Prediction) -> i32,
    ) -> Result<Option<RateUpdate>> {
        let first = ys.start / CHECKPOINT_ROWS;
        let mut update = RateUpdate {
            first,
            channels: core::array::from_fn(|_| Vec::new()),
            delta_bits: 0.0,
            changes: 0,
        };
        for (c, strips) in self.channels.iter().enumerate() {
            let (previous, tail) = image.channels.split_at_mut(c);
            let plane = &mut tail[0];
            let width = plane.width();
            let mut state = strips[first].start.clone();
            for (i, original) in strips.iter().enumerate().skip(first) {
                check_stop(stop)?;
                let y0 = i * CHECKPOINT_ROWS;
                // Both spatial neighbor rows must be back outside the edit.
                // The reference-channel properties also read at most one previous row.
                if y0 >= ys.end + 2 && state.same_history(&original.start) {
                    break;
                }
                let mut strip = Strip {
                    start: state.clone(),
                    bits: 0.0,
                };
                for y in y0..(y0 + CHECKPOINT_ROWS).min(plane.height()) {
                    let mut gradient = 0;
                    for x in 0..width {
                        let pred =
                            self.raster
                                .predict(plane, previous, x, y, &mut state, &mut gradient);
                        let stock = plane.get(x, y);
                        let level = if ys.contains(&y) && xs.contains(&x) {
                            select(c, x, y, stock, previous, pred)
                        } else {
                            stock
                        };
                        let Some(bits) = pred.token(level).and_then(|t| self.prices.cost(t)) else {
                            return Ok(None);
                        };
                        strip.bits += f64::from(bits);
                        if level != stock {
                            plane.set(x, y, level);
                            update.changes += 1;
                        }
                        state.update_errors(level, x, y, width);
                    }
                }
                update.delta_bits += strip.bits - original.bits;
                update.channels[c].push(strip);
            }
        }
        Ok(Some(update))
    }

    pub(super) fn accept(&mut self, update: RateUpdate) {
        for (strips, replacements) in self.channels.iter_mut().zip(update.channels) {
            for (old, new) in strips[update.first..].iter_mut().zip(replacements) {
                *old = new;
            }
        }
    }
}
