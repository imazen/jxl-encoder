// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Modular DC residual entropy pricing using a symmetric signed-log2 error context partition.
//!
//! Property 15 of JPEG XL's Modular weighted predictor (ISO/IEC 18181-1 Annex H) supplies
//! the signed local prediction error estimate. Mapping that signed error onto 33 strictly
//! monotone, odd-symmetric dyadic + half-octave buckets (`ctx(-e) == 32 - ctx(e)`, centered
//! at bucket `16` for `e == 0`) models both residual variance and sign bias with an O(1)
//! bit-scan and a balanced depth-5 binary MA tree.

use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::modular::predictor::{Neighbors, WeightedPredictorState};

#[cfg(feature = "adaptive-rdo-polish")]
use crate::{
    budget::MemoryBudget,
    error::{Result, check_stop},
    modular::{
        channel::ModularImage,
        predictor::{WeightedPredictorParams, clamped_gradient},
    },
};

use super::super::common::pack_signed;

const DC_UINT_CONFIG: HybridUintConfig = HybridUintConfig::new(4, 2, 0);
const SYMBOL_CAP: usize = 128;

/// Number of symmetric signed-log2 prediction-error contexts (`0..=32`, center `16` at `0`).
pub(in crate::vardct) const CONTEXT_COUNT: usize = 33;
const CENTER_CONTEXT: usize = CONTEXT_COUNT / 2;

/// Ascending property-15 split thresholds (`error <= splitval` selects the left subtree)
/// defining the exact 33-leaf Modular MA tree matching [`error_context`].
#[cfg(any(test, feature = "adaptive-rdo"))]
pub(super) const ERROR_SPLITS: [i32; CONTEXT_COUNT - 1] = [
    -512, -256, -128, -96, -64, -48, -32, -24, -16, -12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 5, 7,
    11, 15, 23, 31, 47, 63, 95, 127, 255, 511,
];

/// Map a positive magnitude `a >= 1` to offset `1..=16` via dyadic + half-octave binning.
#[inline]
const fn magnitude_offset(a: u32) -> usize {
    if a <= 3 {
        a as usize
    } else if a < 128 {
        let msb = (u32::BITS - 1 - a.leading_zeros()) as usize; // 2..=6
        let half = ((a >> (msb - 1)) & 1) as usize;
        2 * msb + half // 4..=13
    } else if a < 256 {
        14
    } else if a < 512 {
        15
    } else {
        16
    }
}

/// Strictly monotone, odd-symmetric signed-log2 context bucket (`0..CONTEXT_COUNT`) for a
/// Modular weighted-predictor property-15 error value.
#[inline]
pub(in crate::vardct) const fn error_context(error: i32) -> usize {
    if error == 0 {
        CENTER_CONTEXT
    } else if error > 0 {
        CENTER_CONTEXT + magnitude_offset(error as u32)
    } else {
        CENTER_CONTEXT - magnitude_offset(error.unsigned_abs())
    }
}

/// Division-free Shannon entropy `N * log2(N) - sum(c_i * log2(c_i))` in bits.
#[inline]
fn histogram_entropy_bits(counts: &[u32]) -> f64 {
    #[cfg(feature = "adaptive-rdo")]
    {
        crate::entropy_coding::extraslow_prices::shannon_bits_u32(counts)
    }
    #[cfg(not(feature = "adaptive-rdo"))]
    {
        let mut total = 0u64;
        let mut sum_clgc = 0.0f64;
        for &c in counts {
            if c != 0 {
                let cf = f64::from(c);
                total += u64::from(c);
                sum_clgc += cf * cf.log2();
            }
        }
        if total <= 1 {
            0.0
        } else {
            let tf = total as f64;
            (tf * tf.log2() - sum_clgc).max(0.0)
        }
    }
}

pub(super) struct DcPlanePrice {
    counts: [[u32; SYMBOL_CAP]; CONTEXT_COUNT],
    bypass: [u64; CONTEXT_COUNT],
}

impl DcPlanePrice {
    pub(super) fn new() -> Self {
        Self {
            counts: [[0; SYMBOL_CAP]; CONTEXT_COUNT],
            bypass: [0; CONTEXT_COUNT],
        }
    }

    #[inline]
    fn record(&mut self, context: usize, residual: i32) {
        let (symbol, _, extra_bits) = DC_UINT_CONFIG.encode(pack_signed(residual));
        self.counts[context][symbol as usize] += 1;
        self.bypass[context] += u64::from(extra_bits);
    }

    /// Accumulate one DC group plane into the shared per-context symbol counts.
    /// Weighted prediction resets per group while literal entropy tables are shared.
    pub(super) fn add(
        &mut self,
        levels: &[i32],
        width: usize,
        height: usize,
        state: &mut WeightedPredictorState,
    ) {
        state.clear();
        for y in 0..height {
            let row = &levels[y * width..(y + 1) * width];
            let up = &levels[y.saturating_sub(1) * width..(y.saturating_sub(1) + 1) * width];
            let up2 = &levels[y.saturating_sub(2) * width..(y.saturating_sub(2) + 1) * width];
            for (x, &sample) in row.iter().enumerate() {
                let w = if x > 0 {
                    row[x - 1]
                } else if y > 0 {
                    up[x]
                } else {
                    0
                };
                let n = if y > 0 { up[x] } else { w };
                let nw = if x > 0 && y > 0 { up[x - 1] } else { w };
                let ne = if y > 0 && x + 1 < width { up[x + 1] } else { n };
                let nn = if y > 1 { up2[x] } else { n };
                let neighbors = Neighbors {
                    n,
                    w,
                    nw,
                    ne,
                    nn,
                    ww: 0,
                    nee: 0,
                };
                let (pred, err) = state.predict_and_property(x, y, width, &neighbors);
                self.record(error_context(err), sample.wrapping_sub(pred as i32));
                state.update_errors(sample, x, y, width);
            }
        }
    }

    pub(super) fn bits(&self) -> f64 {
        let mut total = self.bypass.iter().sum::<u64>() as f64;
        for hist in &self.counts {
            total += histogram_entropy_bits(hist);
        }
        total
    }
}

#[cfg(feature = "adaptive-rdo-polish")]
fn evaluate_wp_cost(
    groups: &[ModularImage],
    wp: &WeightedPredictorParams,
    budget: Option<&alloc::sync::Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<f64> {
    let mut wp_stats = DcPlanePrice::new();
    let mut grad_stats = DcPlanePrice::new();

    for group in groups {
        for plane in &group.channels {
            let width = plane.width();
            let mut state = WeightedPredictorState::new_with_budget(wp, width, budget)?;
            for y in 0..plane.height() {
                check_stop(stop)?;
                for (x, &sample) in plane.row(y).iter().enumerate() {
                    let nb = Neighbors::gather(plane, x, y);
                    let (pred, err) = state.predict_and_property(x, y, width, &nb);
                    let ctx = error_context(err);
                    wp_stats.record(ctx, sample.wrapping_sub(pred as i32));
                    grad_stats.record(
                        ctx,
                        sample.wrapping_sub(clamped_gradient(nb.n, nb.w, nb.nw)),
                    );
                    state.update_errors(sample, x, y, width);
                }
            }
        }
    }

    let mut total_bits = 0.0f64;
    for ctx in 0..CONTEXT_COUNT {
        let wp_hist = &wp_stats.counts[ctx];
        let wp_n: u32 = wp_hist.iter().sum();
        if wp_n == 0 {
            continue;
        }
        let wp_ent = histogram_entropy_bits(wp_hist);
        let grad_ent = histogram_entropy_bits(&grad_stats.counts[ctx]);
        let wp_cost = wp_ent + wp_stats.bypass[ctx] as f64;
        let grad_cost = grad_ent + grad_stats.bypass[ctx] as f64;

        let use_grad = wp_n >= 256 && grad_cost < 0.995 * wp_cost;
        let (chosen_hist, chosen_ent, chosen_bypass) = if use_grad {
            (&grad_stats.counts[ctx], grad_ent, grad_stats.bypass[ctx])
        } else {
            (wp_hist, wp_ent, wp_stats.bypass[ctx])
        };

        let tail: u32 = chosen_hist[64..].iter().sum();
        let sym_bits = if tail == 0 {
            chosen_ent
        } else {
            let mut folded = [0u32; 64];
            folded.copy_from_slice(&chosen_hist[..64]);
            folded[63] += tail;
            histogram_entropy_bits(&folded)
        };
        total_bits += sym_bits + chosen_bypass as f64;
    }
    Ok(total_bits)
}

#[cfg(feature = "adaptive-rdo-polish")]
#[inline]
fn wp_param_mut(params: &mut WeightedPredictorParams, idx: usize) -> (&mut u32, u32) {
    match idx {
        0 => (&mut params.p1c, 31),
        1 => (&mut params.p2c, 31),
        2 => (&mut params.p3ca, 31),
        3 => (&mut params.p3cb, 31),
        4 => (&mut params.p3cc, 31),
        5 => (&mut params.p3cd, 31),
        6 => (&mut params.p3ce, 31),
        7 => (&mut params.w0, 15),
        8 => (&mut params.w1, 15),
        9 => (&mut params.w2, 15),
        _ => (&mut params.w3, 15),
    }
}

/// Optimize the 11 Modular weighted-predictor parameters by coordinate descent under
/// the static symmetric signed-log2 error context model.
#[cfg(feature = "adaptive-rdo-polish")]
pub(in crate::vardct) fn fit_weighted_predictor(
    groups: &[ModularImage],
    mut best: WeightedPredictorParams,
    budget: Option<&alloc::sync::Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<WeightedPredictorParams> {
    let mut best_bits = evaluate_wp_cost(groups, &best, budget, stop)?;
    for _ in 0..3 {
        let mut improved = false;
        for coord in 0..11 {
            for step in [-1i32, 1i32] {
                let mut cand = best;
                let (slot, limit) = wp_param_mut(&mut cand, coord);
                let Some(next) = slot.checked_add_signed(step).filter(|&v| v <= limit) else {
                    continue;
                };
                *slot = next;
                let bits = evaluate_wp_cost(groups, &cand, budget, stop)?;
                if bits < best_bits {
                    best = cand;
                    best_bits = bits;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_log2_error_contexts_are_monotone_and_odd_symmetric() {
        assert_eq!(error_context(0), CENTER_CONTEXT);
        let mut prev = error_context(-2048);
        for err in -2048..=2048 {
            let ctx = error_context(err);
            assert!(ctx < CONTEXT_COUNT);
            assert!(ctx >= prev, "non-monotone at err={err}: {prev} -> {ctx}");
            assert_eq!(
                ctx + error_context(-err),
                CONTEXT_COUNT - 1,
                "broken odd symmetry at err={err}"
            );
            // Verify exact agreement with ERROR_SPLITS partition.
            let split_ctx = ERROR_SPLITS.partition_point(|&s| err > s);
            assert_eq!(ctx, split_ctx, "split mismatch at err={err}");
            prev = ctx;
        }
    }

    #[cfg(feature = "adaptive-rdo-polish")]
    #[test]
    fn static_predictor_fit_preserves_exact_ties() {
        use crate::modular::channel::Channel;

        let group = ModularImage {
            channels: (0..3)
                .map(|_| Channel::from_vec(vec![0; 31 * 19], 31, 19).unwrap())
                .collect(),
            bit_depth: 16,
            is_grayscale: false,
            has_alpha: false,
        };
        let start = WeightedPredictorParams::for_mode(2);
        assert_eq!(
            evaluate_wp_cost(core::slice::from_ref(&group), &start, None, None).unwrap(),
            0.0
        );
        assert_eq!(
            fit_weighted_predictor(&[group], start, None, None).unwrap(),
            start
        );
    }
}
