// Copyright (c) Imazen LLC.
// Clean-room causal Weighted Predictor (WP) chroma DC residual pricing.
// Preserves the entropy tree syntax and luma Y integer DC plane untouched.

use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::vardct::common::pack_signed;

pub(super) struct Prices {
    counts: [[u32; 128]; 2],
    config: HybridUintConfig,
}

impl Prices {
    pub(super) fn new() -> Self {
        Self {
            counts: [[1; 128]; 2],
            config: HybridUintConfig::default_config(),
        }
    }

    pub(super) fn choose(&mut self, target: f32, pred: i32, stock: i32, flat: bool) -> i32 {
        let table = &mut self.counts[usize::from(flat)];
        let Some(stock_residual) = stock.checked_sub(pred) else {
            return stock;
        };
        let (stock_token, _, stock_extra) = self.config.encode(pack_signed(stock_residual));
        let stock_freq = table[stock_token as usize];
        let stock_error = (target - stock as f32).abs();
        let mut best = stock;
        let mut best_cost = (stock_freq, stock_extra);
        let mut best_error = stock_error;
        let mut best_token = stock_token;

        for alternative in [stock.checked_sub(1), stock.checked_add(1)]
            .into_iter()
            .flatten()
        {
            let Some(residual) = alternative.checked_sub(pred) else {
                continue;
            };
            let error = (target - alternative as f32).abs();
            // Under nearest-integer rounding, admit crossover only in [3/8, 5/8].
            let excess = error * error - stock_error * stock_error;
            if !excess.is_finite() || excess > 0.25 || error >= 1.0 {
                continue;
            }
            let (token, _, extra) = self.config.encode(pack_signed(residual));
            let (freq, best_extra) = best_cost;
            // Common context total cancels out of ideal token cost comparison.
            let alternative_odds = u64::from(table[token as usize]) << best_extra;
            let best_odds = u64::from(freq) << extra;
            if alternative_odds > best_odds || (alternative_odds == best_odds && error < best_error)
            {
                best = alternative;
                best_cost = (table[token as usize], extra);
                best_error = error;
                best_token = token;
            }
        }

        let count = &mut table[best_token as usize];
        *count = count.saturating_add(1);
        best
    }
}
