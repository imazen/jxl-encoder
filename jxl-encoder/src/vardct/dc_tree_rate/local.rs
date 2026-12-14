// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Local rate quotes for a unit change under the selected Modular tree.

use super::{Channel, LiteralPrices, ModularImage, Token, TreeRaster};
use crate::budget::{BudgetGuard, MemoryBudget};
use crate::error::{Result, check_stop};
use crate::modular::predictor::{Neighbors, WeightedPredictorParams, WeightedPredictorState};
use alloc::sync::Arc;
use core::ops::Range;

const BEFORE: usize = 3;
const AFTER: usize = 6;
const EXTRA_ROWS: usize = 4;

struct PlaneRates {
    rows: Vec<WeightedPredictorState>,
    costs: Vec<f32>,
}

/// Checkpoints of the incumbent at every row. Trials read these checkpoints
/// and change no shared state. Tiles take a private window from one baseline.
pub(in crate::vardct) struct LocalDcRates<'a> {
    prices: &'a LiteralPrices<'a>,
    raster: TreeRaster<'a>,
    planes: [PlaneRates; 3],
    row0: usize,
    row1: usize,
    width: usize,
    height: usize,
    _memory: BudgetGuard,
}

impl<'a> LocalDcRates<'a> {
    pub(in crate::vardct) fn new(
        prices: &'a LiteralPrices<'a>,
        raster: TreeRaster<'a>,
        image: &ModularImage,
        tokens: &[Token],
        wp: &WeightedPredictorParams,
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Option<Self>> {
        let (width, height) = (image.channels[0].width(), image.channels[0].height());
        let _memory = Self::reserve(width, height, budget)?;
        let mut expected = tokens.iter();
        let mut planes = Vec::with_capacity(3);
        for c in 0..3 {
            let mut state = WeightedPredictorState::new_with_budget(wp, width, budget)?;
            let mut rows = Vec::with_capacity(height + 1);
            let mut costs = Vec::with_capacity(width * height);
            rows.push(state.clone());
            for y in 0..height {
                check_stop(stop)?;
                let valid = Self::walk(
                    raster,
                    prices,
                    &image.channels[..=c],
                    &mut state,
                    y,
                    0..width,
                    |_, token, bits| {
                        costs.push(bits);
                        expected.next().is_some_and(|old| {
                            !old.is_lz77_length()
                                && old.context() == token.context()
                                && old.value == token.value
                        })
                    },
                );
                if !valid {
                    return Ok(None);
                }
                rows.push(state.clone());
            }
            planes.push(PlaneRates { rows, costs });
        }
        let planes = planes.try_into().ok().expect("three Modular DC planes");
        Ok(expected.next().is_none().then_some(Self {
            prices,
            raster,
            planes,
            row0: 0,
            row1: height,
            width,
            height,
            _memory,
        }))
    }

    fn reserve(
        width: usize,
        rows: usize,
        budget: Option<&Arc<MemoryBudget>>,
    ) -> Result<BudgetGuard> {
        let snapshot = 2 * (width + 2) * 5 * size_of::<u32>() + size_of::<WeightedPredictorState>();
        let cell_costs = rows * width * size_of::<f32>();
        MemoryBudget::reserve_opt(budget, (3 * ((rows + 1) * snapshot + cell_costs)) as u64)
    }

    pub(in crate::vardct) fn tile(
        &self,
        rows: Range<usize>,
        budget: Option<&Arc<MemoryBudget>>,
    ) -> Result<Self> {
        debug_assert!(rows.start >= self.row0 && rows.end <= self.row1);
        let row0 = rows.start;
        let row1 = (rows.end + 2 + EXTRA_ROWS).min(self.row1);
        let _memory = Self::reserve(self.width, row1 - row0, budget)?;
        let start = row0 - self.row0;
        let end = row1 - self.row0;
        Ok(Self {
            prices: self.prices,
            raster: self.raster,
            planes: core::array::from_fn(|c| PlaneRates {
                rows: self.planes[c].rows[start..=end].to_vec(),
                costs: self.planes[c].costs[start * self.width..end * self.width].to_vec(),
            }),
            row0,
            row1,
            width: self.width,
            height: self.height,
            _memory,
        })
    }

    fn reached_rows(&self, moved: usize, c: usize, y: usize) -> Range<usize> {
        y..(y + if c == moved { 3 } else { 2 }).min(self.height)
    }

    pub(in crate::vardct) fn scratch(&self) -> WeightedPredictorState {
        self.planes[0].rows[0].clone()
    }

    /// `image` already contains the trial level. Refresh the local window
    /// in the edited channel and every channel that references it.
    pub(in crate::vardct) fn quote(
        &self,
        image: &ModularImage,
        c: usize,
        x: usize,
        y: usize,
        state: &mut WeightedPredictorState,
    ) -> Option<f64> {
        let cols = x.saturating_sub(BEFORE)..(x + AFTER).min(self.width);
        let prev_start = cols.start.saturating_sub(1);
        let prev_end = (cols.end + 1).min(self.width);
        let mut delta = 0.0;
        for m in c..3 {
            let plane = &self.planes[m];
            let rows = self.reached_rows(c, m, y);
            state.copy_prev_row_window(
                &plane.rows[y - self.row0],
                y,
                self.width,
                prev_start,
                prev_end,
            );
            for row in rows.clone() {
                let local = row - self.row0;
                let next = &plane.rows[local + 1];
                state.restore_row_prefix_window(next, row, self.width, cols.start);
                if !Self::walk(
                    self.raster,
                    self.prices,
                    &image.channels[..=m],
                    state,
                    row,
                    cols.clone(),
                    |_, _, bits| {
                        delta += f64::from(bits);
                        true
                    },
                ) {
                    return None;
                }
                if row + 1 < rows.end {
                    state.restore_row_suffix_cell(next, row, self.width, cols.end);
                }
                delta -= plane.costs[local * self.width..][cols.clone()]
                    .iter()
                    .map(|&bits| f64::from(bits))
                    .sum::<f64>();
            }
        }
        Some(delta)
    }

    pub(in crate::vardct) fn accept(
        &mut self,
        image: &ModularImage,
        c: usize,
        x: usize,
        y: usize,
        state: &mut WeightedPredictorState,
    ) -> bool {
        let width = self.width;
        for m in c..3 {
            let reached = self.reached_rows(c, m, y).end;
            let plane = &mut self.planes[m];
            state.clone_from(&plane.rows[y - self.row0]);
            let mut prev_dirty_end: Option<usize> = None;
            for row in y..(reached + EXTRA_ROWS).min(self.row1) {
                let d = row - y;
                let local = row - self.row0;
                let x_start = x.saturating_sub(d);
                let local_input_end = match d {
                    0 => x.saturating_add(2),
                    1 => x.saturating_add(1),
                    2 => x,
                    _ => 0,
                };
                let stop_min = prev_dirty_end.map_or(local_input_end, |p| {
                    local_input_end.max(p.saturating_add(1))
                });
                let next = &plane.rows[local + 1];
                state.copy_accepted_prefix_from(next, row, width, x_start);

                let (ch, refs) = image.channels[..=m]
                    .split_last()
                    .expect("one current channel");
                let mut gradient = x_start.checked_sub(1).map_or(0, |gx| {
                    let n = Neighbors::gather(ch, gx, row);
                    n.w.wrapping_add(n.n).wrapping_sub(n.nw)
                });
                let costs = &mut plane.costs[local * width..][..width];
                let mut cur_dirty_end: Option<usize> = None;
                let mut stop_x = width;
                for (ix, cost) in costs.iter_mut().enumerate().take(width).skip(x_start) {
                    let cur_settled = cur_dirty_end.is_none_or(|cd| ix > cd.saturating_add(2));
                    if ix > stop_min && cur_settled {
                        stop_x = ix;
                        break;
                    }
                    let prediction = self.raster.predict(ch, refs, ix, row, state, &mut gradient);
                    let level = ch.get(ix, row);
                    let Some(token) = prediction.token(level) else {
                        return false;
                    };
                    let Some(bits) = self.prices.cost(token) else {
                        return false;
                    };
                    *cost = bits;
                    state.update_errors(level, ix, row, width);
                    if state.cur_cell_differs(next, ix, row, width) {
                        cur_dirty_end = Some(ix);
                    }
                }
                if stop_x < width {
                    state.copy_accepted_suffix_from(next, row, width, stop_x);
                }
                let next_mut = &mut plane.rows[local + 1];
                state.copy_accepted_span_to(next_mut, row, width, x_start, stop_x);
                if row + 1 >= reached && cur_dirty_end.is_none() && prev_dirty_end.is_none() {
                    break;
                }
                prev_dirty_end = cur_dirty_end;
            }
        }
        true
    }

    fn walk(
        raster: TreeRaster<'_>,
        prices: &LiteralPrices<'_>,
        channels: &[Channel],
        state: &mut WeightedPredictorState,
        row: usize,
        cols: Range<usize>,
        mut visit: impl FnMut(usize, Token, f32) -> bool,
    ) -> bool {
        let (plane, refs) = channels.split_last().expect("one current channel");
        let mut gradient = cols.start.checked_sub(1).map_or(0, |x| {
            let n = Neighbors::gather(plane, x, row);
            n.w.wrapping_add(n.n).wrapping_sub(n.nw)
        });
        for x in cols {
            let prediction = raster.predict(plane, refs, x, row, state, &mut gradient);
            let level = plane.get(x, row);
            let Some(token) = prediction.token(level) else {
                return false;
            };
            let Some(bits) = prices.cost(token) else {
                return false;
            };
            if !visit(x, token, bits) {
                return false;
            }
            state.update_errors(level, x, row, plane.width());
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entropy_coding::ans::ANSHistogramStrategy;
    use crate::entropy_coding::encode_ans::{
        AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
    };
    use crate::modular::predictor::Predictor;
    use crate::modular::tree::PropertyDecisionNode;

    #[test]
    fn local_prices_include_dependent_channels_and_keep_rejected_state() {
        let (width, height) = (19, 13);
        let mut image = ModularImage {
            channels: (0..3)
                .map(|c| {
                    let values = (0..width * height)
                        .map(|i| ((i * 13 + i / width * 7 + c * 17) % 37) as i32 - 18)
                        .collect();
                    Channel::from_vec(values, width, height).unwrap()
                })
                .collect(),
            bit_depth: 16,
            is_grayscale: false,
            has_alpha: false,
        };
        let tree = vec![
            PropertyDecisionNode {
                property: 16,
                splitval: 7,
                lchild: 1,
                rchild: 2,
                ..Default::default()
            },
            PropertyDecisionNode::default(),
            PropertyDecisionNode {
                predictor: Predictor::Left,
                context_id: 1,
                ..Default::default()
            },
        ];
        let raster = TreeRaster {
            tree: &tree,
            group_id: 1,
        };
        let wp = WeightedPredictorParams::default();
        let emit = |image: &ModularImage| -> Vec<Token> {
            let mut tokens = Vec::new();
            for c in 0..3 {
                let plane = &image.channels[c];
                let mut state = WeightedPredictorState::new(&wp, width);
                for y in 0..height {
                    let mut gradient = 0;
                    for x in 0..width {
                        let prediction = raster.predict(
                            plane,
                            &image.channels[..c],
                            x,
                            y,
                            &mut state,
                            &mut gradient,
                        );
                        let sample = plane.get(x, y);
                        tokens.push(prediction.token(sample).unwrap());
                        state.update_errors(sample, x, y, width);
                    }
                }
            }
            tokens
        };
        let baseline = emit(&image);
        let code = build_entropy_code_ans_from_token_groups_with_strategy(
            &[&baseline],
            2,
            None,
            AnsBuildOptions {
                enhanced_clustering: false,
                optimize_uint_configs: true,
                total_pixel_hint: None,
                ans_strategy: ANSHistogramStrategy::Fast,
                libjxl_params: false,
            },
        );
        let prices = LiteralPrices::for_adaptive(&code);
        let full_price = |tokens: &[Token]| {
            tokens
                .iter()
                .map(|&t| f64::from(prices.cost(t).unwrap()))
                .sum::<f64>()
        };
        let full = LocalDcRates::new(&prices, raster, &image, &baseline, &wp, None, None)
            .unwrap()
            .unwrap();
        let mut tile = full.tile(3..8, None).unwrap();
        let mut scratch = tile.scratch();
        let initial = full_price(&baseline);

        let (x, y) = (9, 5);
        let old = image.channels[0].get(x, y);
        image.channels[0].set(x, y, old + 1);
        let measured = tile.quote(&image, 0, x, y, &mut scratch).unwrap();
        assert_eq!(measured, full_price(&emit(&image)) - initial);
        assert_eq!(tile.quote(&image, 0, x, y, &mut scratch).unwrap(), measured);
        image.channels[0].set(x, y, old - 1);
        let next = full_price(&emit(&image));
        assert_eq!(
            tile.quote(&image, 0, x, y, &mut scratch).unwrap(),
            next - initial
        );
        assert!(tile.accept(&image, 0, x, y, &mut scratch));

        let (x, y) = (10, 6);
        let old = image.channels[1].get(x, y);
        image.channels[1].set(x, y, old + 1);
        assert_eq!(
            tile.quote(&image, 1, x, y, &mut scratch).unwrap(),
            full_price(&emit(&image)) - next,
        );
    }

    #[test]
    fn windowed_quote_and_causal_accept_match_full_row_reference() {
        let (width, height) = (29, 14);
        let mut image = ModularImage {
            channels: (0..3)
                .map(|c| {
                    let values = (0..width * height)
                        .map(|i| ((i * 19 + i / width * 11 + c * 23) % 41) as i32 - 20)
                        .collect();
                    Channel::from_vec(values, width, height).unwrap()
                })
                .collect(),
            bit_depth: 16,
            is_grayscale: false,
            has_alpha: false,
        };
        let tree = vec![
            PropertyDecisionNode {
                property: 15,
                splitval: 2,
                lchild: 1,
                rchild: 2,
                ..Default::default()
            },
            PropertyDecisionNode {
                predictor: Predictor::Weighted,
                context_id: 0,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: 16,
                splitval: 3,
                lchild: 3,
                rchild: 4,
                ..Default::default()
            },
            PropertyDecisionNode {
                predictor: Predictor::Weighted,
                context_id: 1,
                ..Default::default()
            },
            PropertyDecisionNode {
                predictor: Predictor::Gradient,
                context_id: 2,
                ..Default::default()
            },
        ];
        let raster = TreeRaster {
            tree: &tree,
            group_id: 1,
        };
        let wp = WeightedPredictorParams::default();
        let emit = |img: &ModularImage| -> Vec<Token> {
            let mut tokens = Vec::new();
            for c in 0..3 {
                let plane = &img.channels[c];
                let mut state = WeightedPredictorState::new(&wp, width);
                for y in 0..height {
                    let mut gradient = 0;
                    for x in 0..width {
                        let prediction = raster.predict(
                            plane,
                            &img.channels[..c],
                            x,
                            y,
                            &mut state,
                            &mut gradient,
                        );
                        let sample = plane.get(x, y);
                        tokens.push(prediction.token(sample).unwrap());
                        state.update_errors(sample, x, y, width);
                    }
                }
            }
            tokens
        };
        let baseline = emit(&image);
        let code = build_entropy_code_ans_from_token_groups_with_strategy(
            &[&baseline],
            3,
            None,
            AnsBuildOptions {
                enhanced_clustering: false,
                optimize_uint_configs: true,
                total_pixel_hint: None,
                ans_strategy: ANSHistogramStrategy::Fast,
                libjxl_params: false,
            },
        );
        let prices = LiteralPrices::for_adaptive(&code);
        let mut rates = LocalDcRates::new(&prices, raster, &image, &baseline, &wp, None, None)
            .unwrap()
            .unwrap();
        let mut scratch = rates.scratch();

        // Chained edits across edges, interior, and all 3 channels.
        for &(c, x, y, delta) in &[
            (0usize, 0usize, 0usize, 1i32),
            (0, 1, 0, -1),
            (0, 2, 1, 1),
            (0, width - 2, 2, -1),
            (0, width - 1, 2, 1),
            (0, 14, 4, 1),
            (1, 13, 4, -1),
            (2, 15, 5, 1),
            (0, 12, 6, -1),
            (1, 0, 7, 1),
            (2, width - 1, height - 1, -1),
        ] {
            let old = image.channels[c].get(x, y);
            image.channels[c].set(x, y, old + delta);
            let q = rates.quote(&image, c, x, y, &mut scratch).unwrap();
            assert!(q.is_finite());
            // Verify fast accept produces bit-identical costs and row states
            // to rebuilding LocalDcRates from scratch on every updated row.
            assert!(rates.accept(&image, c, x, y, &mut scratch));
            let fresh_toks = emit(&image);
            let fresh = LocalDcRates::new(&prices, raster, &image, &fresh_toks, &wp, None, None)
                .unwrap()
                .unwrap();
            for m in 0..3 {
                let reached_end = (y + if m == c { 3 } else { 2 } + EXTRA_ROWS).min(height);
                for row in y..reached_end {
                    let row_slice = row * width..(row + 1) * width;
                    assert_eq!(
                        rates.planes[m].costs[row_slice.clone()],
                        fresh.planes[m].costs[row_slice],
                        "cost mismatch at edit ({c},{x},{y}) m={m} row={row}"
                    );
                    assert!(
                        rates.planes[m].rows[row + 1].same_history(&fresh.planes[m].rows[row + 1]),
                        "WP history mismatch at edit ({c},{x},{y}) m={m} row={row}"
                    );
                }
            }
            // Refresh tail beyond EXTRA_ROWS before chaining next distant edit.
            rates = fresh;
        }
    }
}
