// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Predictor implementations for modular encoding.
//!
//! Predictors estimate the value of a pixel based on its neighbors.
//! The prediction residual (actual - predicted) is what gets entropy coded.

use super::channel::Channel;

/// Available predictors for modular encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Predictor {
    /// Always predicts 0.
    #[default]
    Zero = 0,
    /// Uses the left neighbor (west).
    Left = 1,
    /// Uses the top neighbor (north).
    Top = 2,
    /// Average of left and top.
    Average0 = 3,
    /// Select between left/top based on top-left.
    Select = 4,
    /// Gradient: left + top - topleft (clamped).
    Gradient = 5,
    /// Weighted average favoring left.
    Weighted = 6,
    /// Top-right neighbor.
    TopRight = 7,
    /// Top-left neighbor.
    TopLeft = 8,
    /// Left-left neighbor (2 pixels left).
    LeftLeft = 9,
    /// Average of west and north-west: (W + NW) / 2
    Average1 = 10,
    /// Average of north and north-west: (N + NW) / 2
    Average2 = 11,
    /// Average of north and north-east: (N + NE) / 2
    Average3 = 12,
    /// Weighted average: (6N - 2NN + 7W + WW + NE2 + 3NE + 8) / 16
    Average4 = 13,
}

/// libjxl `ClampedGradient` (`modular/encoding/context_predict.h:385`),
/// transcribed exactly.
///
/// `grad = n + w - l` is computed in **wrapping** 32-bit arithmetic, and the
/// result is selected by where `l` sits relative to `[min(n,w), max(n,w)]`
/// rather than by clamping `grad`. That is not an optimisation detail — it is
/// what makes the predictor correct for samples that use the full `i32` range
/// (float-packed samples do; see [`super::float_pack`]). When `l` is inside
/// the interval, `grad` is provably inside it too, so the wrap cannot have
/// mattered; when `l` is outside, the answer is a bound and `grad` is never
/// read.
///
/// The previous implementation was `w.saturating_add(n).saturating_sub(nw)`
/// followed by `.clamp(min, max)`. That agrees with this for every input that
/// does not overflow — hence byte-identical on 8/16-bit content — but not in
/// general: with `w = 2^31-1, n = 2^30, nw = 2^30` the exact answer is
/// `2^31-1` while saturate-then-clamp yields `2^30`, because the first
/// saturation loses the magnitude the subtraction would have given back.
#[inline]
pub fn clamped_gradient(n: i32, w: i32, l: i32) -> i32 {
    let m = n.min(w);
    let big_m = n.max(w);
    let grad = (n as u32).wrapping_add(w as u32).wrapping_sub(l as u32) as i32;
    let grad_clamp_m = if l < m { big_m } else { grad };
    if l > big_m { m } else { grad_clamp_m }
}

/// Mean of two samples, `(a + b) / 2`, truncating toward zero.
///
/// libjxl evaluates this in `pixel_type_w` (`int64_t`), so the sum cannot
/// overflow for any `i32` pair; ours previously summed in `i32` and would
/// overflow once samples exceed ~2^30. Byte-identical wherever the `i32` sum
/// did not overflow, i.e. on all 8/16-bit content.
#[inline]
pub fn average2(a: i32, b: i32) -> i32 {
    ((a as i64 + b as i64) / 2) as i32
}

impl Predictor {
    /// Map a libjxl predictor id (`cjxl -P N` / `--modular_predictor`)
    /// to a [`Predictor`] variant.
    ///
    /// Accepts `0..=13` directly. `14` (libjxl `Best`) and `15`
    /// (libjxl `Variable`) are encoder-only meta-modes that fall back
    /// to the per-leaf tree-learner path; this helper returns `None`
    /// for those so callers can route them separately.
    /// Out-of-range ids (`>= 16`) also return `None`.
    pub fn from_id(id: u8) -> Option<Predictor> {
        match id {
            0 => Some(Predictor::Zero),
            1 => Some(Predictor::Left),
            2 => Some(Predictor::Top),
            3 => Some(Predictor::Average0),
            4 => Some(Predictor::Select),
            5 => Some(Predictor::Gradient),
            6 => Some(Predictor::Weighted),
            7 => Some(Predictor::TopRight),
            8 => Some(Predictor::TopLeft),
            9 => Some(Predictor::LeftLeft),
            10 => Some(Predictor::Average1),
            11 => Some(Predictor::Average2),
            12 => Some(Predictor::Average3),
            13 => Some(Predictor::Average4),
            _ => None,
        }
    }

    /// Returns all simple predictors.
    pub fn all_simple() -> &'static [Predictor] {
        &[
            Predictor::Zero,
            Predictor::Left,
            Predictor::Top,
            Predictor::Average0,
            Predictor::Select,
            Predictor::Gradient,
            Predictor::Weighted,
            Predictor::TopRight,
            Predictor::TopLeft,
            Predictor::LeftLeft,
            Predictor::Average1,
            Predictor::Average2,
            Predictor::Average3,
            Predictor::Average4,
        ]
    }

    /// Predicts from pre-gathered neighbor values.
    #[inline]
    pub fn predict_from_neighbors(self, n: &Neighbors) -> i32 {
        match self {
            Predictor::Zero => 0,
            Predictor::Left => n.w,
            Predictor::Top => n.n,
            Predictor::Average0 => average2(n.w, n.n),
            Predictor::Select => {
                // Select predictor (matches JXL spec):
                // p = W + N - NW
                // if abs(p - W) < abs(p - N) then W else N
                // Since p - W = N - NW and p - N = W - NW:
                // if abs(N - NW) < abs(W - NW) then W else N
                if n.n.abs_diff(n.nw) < n.w.abs_diff(n.nw) {
                    n.w
                } else {
                    n.n
                }
            }
            Predictor::Gradient => clamped_gradient(n.n, n.w, n.nw),
            Predictor::Weighted => {
                // Simplified weighted predictor (full version uses adaptive weights)
                // This is a placeholder - full weighted uses WP state
                clamped_gradient(n.n, n.w, n.nw)
            }
            Predictor::TopRight => n.ne,
            Predictor::TopLeft => n.nw,
            Predictor::LeftLeft => n.ww,
            Predictor::Average1 => average2(n.w, n.nw),
            Predictor::Average2 => average2(n.n, n.nw),
            Predictor::Average3 => average2(n.n, n.ne),
            Predictor::Average4 => {
                // AverageAll: (6*N - 2*NN + 7*W + WW + NEE + 3*NE + 8) / 16
                // where NEE = toprightright = pixel at (x+2, y-1)
                // Use i64 intermediates to prevent overflow (libjxl PR #4574)
                ((6i64 * n.n as i64 - 2 * n.nn as i64
                    + 7 * n.w as i64
                    + n.ww as i64
                    + n.nee as i64
                    + 3 * n.ne as i64
                    + 8)
                    / 16) as i32
            }
        }
    }

    /// Issue #41 queue item 1: all 14 canonical predictions in one
    /// straight-line pass, written in `CANDIDATE_PREDICTORS` order
    /// (Zero, Left, Top, Average0, Select, Gradient, Weighted, TopRight,
    /// TopLeft, LeftLeft, Average1, Average2, Average3, Average4).
    ///
    /// Replaces 14 per-pixel `match` dispatches in the gather hot loop
    /// with branch-free-ish straight-line code (Select/Gradient compile
    /// to cmovs) so the formulas' ILP overlaps. The expressions are
    /// copied VERBATIM from [`Predictor::predict_from_neighbors`] —
    /// byte-identical results, proven by
    /// `test_predict_all_canonical_matches_dispatch` plus the gather
    /// hash-locks. Lane 6 (Weighted) takes the caller's true WP
    /// prediction (the dispatch loop never used the placeholder arm).
    #[inline]
    pub fn predict_all_canonical(n: &Neighbors, wp_pred: i32, out: &mut [i32; 16]) {
        out[0] = 0; // Zero
        out[1] = n.w; // Left
        out[2] = n.n; // Top
        out[3] = average2(n.w, n.n); // Average0
        out[4] = if n.n.abs_diff(n.nw) < n.w.abs_diff(n.nw) {
            n.w
        } else {
            n.n
        }; // Select
        out[5] = clamped_gradient(n.n, n.w, n.nw); // Gradient
        out[6] = wp_pred; // Weighted (true WP prediction)
        out[7] = n.ne; // TopRight
        out[8] = n.nw; // TopLeft
        out[9] = n.ww; // LeftLeft
        out[10] = average2(n.w, n.nw); // Average1
        out[11] = average2(n.n, n.nw); // Average2
        out[12] = average2(n.n, n.ne); // Average3
        out[13] = ((6i64 * n.n as i64 - 2 * n.nn as i64
            + 7 * n.w as i64
            + n.ww as i64
            + n.nee as i64
            + 3 * n.ne as i64
            + 8)
            / 16) as i32; // Average4
        out[14] = 0;
        out[15] = 0;
    }
}

/// Neighbor values for prediction.
#[derive(Debug, Clone, Copy, Default)]
pub struct Neighbors {
    /// North (top) neighbor.
    pub n: i32,
    /// West (left) neighbor.
    pub w: i32,
    /// Northwest (top-left) neighbor.
    pub nw: i32,
    /// Northeast (top-right) neighbor.
    pub ne: i32,
    /// North-north (2 pixels above) neighbor.
    pub nn: i32,
    /// West-west (2 pixels left) neighbor.
    pub ww: i32,
    /// Northeast-east (top-right of top-right, pixel at x+2, y-1). Used by AverageAll predictor.
    pub nee: i32,
}

impl Neighbors {
    /// Gathers neighbor values from a channel, matching the JXL spec's edge handling.
    ///
    /// Edge clamping rules (from jxl-rs PredictionData::get_rows):
    /// - left: `x>0 ? row[x-1] : (y>0 ? top_row[0] : 0)`
    /// - top: `y>0 ? top_row[x] : left`
    /// - topleft: `x>0 && y>0 ? top_row[x-1] : left`
    /// - topright: `x+1 < width && y>0 ? top_row[x+1] : top`
    /// - leftleft: `x>1 ? row[x-2] : left`
    /// - toptop: `y>1 ? toptop_row[x] : top`
    #[inline]
    pub fn gather(channel: &Channel, x: usize, y: usize) -> Self {
        Self::gather_in_row(channel, x, y, None)
    }

    #[inline]
    pub(crate) fn gather_in_row(
        channel: &Channel,
        x: usize,
        y: usize,
        history: Option<&[RowPredictorSample; 2]>,
    ) -> Self {
        let width = channel.width();

        let w = if x > 0 {
            history.map_or_else(|| channel.get(x - 1, y), |h| h[0].level)
        } else if y > 0 {
            channel.get(0, y - 1)
        } else {
            0
        };

        let n = if y > 0 { channel.get(x, y - 1) } else { w };

        let nw = if x > 0 && y > 0 {
            channel.get(x - 1, y - 1)
        } else {
            w
        };

        let ne = if x + 1 < width && y > 0 {
            channel.get(x + 1, y - 1)
        } else {
            n
        };

        let ww = if x > 1 {
            history.map_or_else(|| channel.get(x - 2, y), |h| h[1].level)
        } else {
            w
        };

        let nn = if y > 1 { channel.get(x, y - 2) } else { n };

        let nee = if x + 2 < width && y > 0 {
            channel.get(x + 2, y - 1)
        } else {
            ne
        };

        Self {
            n,
            w,
            nw,
            ne,
            nn,
            ww,
            nee,
        }
    }
}

/// Number of sub-predictors in weighted predictor.
const NUM_WP_PREDICTORS: usize = 4;
/// Extra precision bits for weighted predictor.
const PRED_EXTRA_BITS: i64 = 3;
/// Rounding value for weighted predictor.
const PREDICTION_ROUND: i64 = ((1 << PRED_EXTRA_BITS) >> 1) - 1;

/// Division lookup table for fast approximate division by 1-64.
/// `DIVLOOKUP[i] = (1 << 24) / (i + 1)`
const DIVLOOKUP: [u32; 64] = [
    16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152, 1864135, 1677721,
    1525201, 1398101, 1290555, 1198372, 1118481, 1048576, 986895, 932067, 883011, 838860, 798915,
    762600, 729444, 699050, 671088, 645277, 621378, 599186, 578524, 559240, 541200, 524288, 508400,
    493447, 479349, 466033, 453438, 441505, 430185, 419430, 409200, 399457, 390167, 381300, 372827,
    364722, 356962, 349525, 342392, 335544, 328965, 322638, 316551, 310689, 305040, 299593, 294337,
    289262, 284359, 279620, 275036, 270600, 266305, 262144,
];

/// Parameters for the weighted predictor (from bitstream header).
#[derive(Debug, Clone, Copy)]
pub struct WeightedPredictorParams {
    /// Correction parameter for predictor 1.
    pub p1c: u32,
    /// Correction parameter for predictor 2.
    pub p2c: u32,
    /// Correction parameters for predictor 3.
    pub p3ca: u32,
    pub p3cb: u32,
    pub p3cc: u32,
    pub p3cd: u32,
    pub p3ce: u32,
    /// Weight multipliers for error weighting.
    pub w0: u32,
    pub w1: u32,
    pub w2: u32,
    pub w3: u32,
}

impl Default for WeightedPredictorParams {
    fn default() -> Self {
        // Default values from JXL spec
        Self {
            p1c: 16,
            p2c: 10,
            p3ca: 7,
            p3cb: 7,
            p3cc: 7,
            p3cd: 0,
            p3ce: 0,
            w0: 0xd,
            w1: 0xc,
            w2: 0xc,
            w3: 0xc,
        }
    }
}

impl WeightedPredictorParams {
    /// Get weight multiplier by index.
    pub fn w(&self, i: usize) -> u32 {
        match i {
            0 => self.w0,
            1 => self.w1,
            2 => self.w2,
            3 => self.w3,
            _ => panic!("Invalid weight index"),
        }
    }

    /// Returns true if all parameters are at default values.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Get parameter set by mode index (0–4), matching libjxl's PredictorMode().
    ///
    /// - Mode 0: Default (lossless16)
    /// - Mode 1: lossless8 variant
    /// - Mode 2: West-biased lossless8
    /// - Mode 3: North-biased lossless8
    /// - Mode 4: Generic/balanced
    pub fn for_mode(mode: u8) -> Self {
        match mode {
            0 => Self::default(),
            1 => Self {
                p1c: 8,
                p2c: 8,
                p3ca: 4,
                p3cb: 0,
                p3cc: 3,
                p3cd: 23,
                p3ce: 2,
                w0: 0xd,
                w1: 0xc,
                w2: 0xc,
                w3: 0xb,
            },
            2 => Self {
                p1c: 10,
                p2c: 9,
                p3ca: 7,
                p3cb: 0,
                p3cc: 0,
                p3cd: 16,
                p3ce: 9,
                w0: 0xd,
                w1: 0xc,
                w2: 0xd,
                w3: 0xc,
            },
            3 => Self {
                p1c: 16,
                p2c: 8,
                p3ca: 0,
                p3cb: 16,
                p3cc: 0,
                p3cd: 23,
                p3ce: 0,
                w0: 0xd,
                w1: 0xd,
                w2: 0xc,
                w3: 0xc,
            },
            _ => Self {
                p1c: 10,
                p2c: 10,
                p3ca: 5,
                p3cb: 5,
                p3cc: 5,
                p3cd: 12,
                p3ce: 4,
                w0: 0xd,
                w1: 0xc,
                w2: 0xc,
                w3: 0xc,
            },
        }
    }
}

impl PartialEq for WeightedPredictorParams {
    fn eq(&self, other: &Self) -> bool {
        self.p1c == other.p1c
            && self.p2c == other.p2c
            && self.p3ca == other.p3ca
            && self.p3cb == other.p3cb
            && self.p3cc == other.p3cc
            && self.p3cd == other.p3cd
            && self.p3ce == other.p3ce
            && self.w0 == other.w0
            && self.w1 == other.w1
            && self.w2 == other.w2
            && self.w3 == other.w3
    }
}

/// Floor log2 for non-zero values.
#[inline]
fn floor_log2_nonzero(x: u64) -> u32 {
    63 - x.leading_zeros()
}

/// Add extra precision bits.
#[inline]
fn add_bits(x: i32) -> i64 {
    (x as i64) << PRED_EXTRA_BITS
}

/// Compute error weight from accumulated error.
#[inline]
fn error_weight(x: u32, maxweight: u32) -> u32 {
    let shift = floor_log2_nonzero(x as u64 + 1) as i32 - 5;
    if shift < 0 {
        4u32 + maxweight * DIVLOOKUP[x as usize & 63]
    } else {
        4u32 + ((maxweight * DIVLOOKUP[(x as usize >> shift) & 63]) >> shift)
    }
}

/// Compute weighted average of predictions.
fn weighted_average(
    pixels: &[i64; NUM_WP_PREDICTORS],
    weights: &mut [u32; NUM_WP_PREDICTORS],
) -> i64 {
    let log_weight = floor_log2_nonzero(weights.iter().fold(0u64, |sum, el| sum + *el as u64));
    let weight_sum = weights.iter_mut().fold(0, |sum, el| {
        *el >>= log_weight - 4;
        sum + *el
    });
    let sum = weights
        .iter()
        .enumerate()
        .fold(((weight_sum >> 1) - 1) as i64, |sum, (i, weight)| {
            sum + pixels[i] * *weight as i64
        });
    (sum * DIVLOOKUP[(weight_sum - 1) as usize] as i64) >> 24
}

/// The sample and exact weighted-predictor update produced by a row path.
#[derive(Clone, Copy, Default)]
pub(crate) struct RowPredictorSample {
    pub(crate) level: i32,
    error: i32,
    sub_errors: [u32; NUM_WP_PREDICTORS],
}

/// The predictor at one trellis transition, before the selected value is known.
#[derive(Clone, Copy)]
pub(crate) struct RowPredictorQuote {
    prediction: [i64; NUM_WP_PREDICTORS],
    weighted: i64,
}

impl RowPredictorQuote {
    #[inline]
    pub(crate) fn sample_update(self, level: i32) -> RowPredictorSample {
        let value = add_bits(level);
        RowPredictorSample {
            level,
            error: (self.weighted - value) as i32,
            sub_errors: self
                .prediction
                .map(|p| (((p - value).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32),
        }
    }
}

/// Full weighted predictor state for adaptive prediction.
/// Matches libjxl/jxl-rs implementation for encoding parity.
#[derive(Debug, Clone)]
pub struct WeightedPredictorState {
    /// Current predictions from each sub-predictor.
    prediction: [i64; NUM_WP_PREDICTORS],
    /// Final weighted prediction.
    pred: i64,
    /// Per-position error buffer (position-major layout).
    /// Layout: [pos0: p0,p1,p2,p3] [pos1: p0,p1,p2,p3] ...
    pred_errors_buffer: Vec<u32>,
    /// Prediction errors per position.
    error: Vec<i32>,
    /// Weighted predictor parameters.
    params: WeightedPredictorParams,
}

impl WeightedPredictorState {
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub(crate) fn same_history(&self, other: &Self) -> bool {
        if self.error.len() != other.error.len()
            || self.pred_errors_buffer.len() != other.pred_errors_buffer.len()
        {
            return false;
        }
        let stride = self.error.len() / 2;
        let width = stride.saturating_sub(2);
        let row0 = 0..width;
        let row1 = stride..stride + width;
        let e0 = 0..width * NUM_WP_PREDICTORS;
        let e1 = stride * NUM_WP_PREDICTORS..(stride + width) * NUM_WP_PREDICTORS;
        self.error[row0.clone()] == other.error[row0]
            && self.error[row1.clone()] == other.error[row1]
            && self.pred_errors_buffer[e0.clone()] == other.pred_errors_buffer[e0]
            && self.pred_errors_buffer[e1.clone()] == other.pred_errors_buffer[e1]
    }

    /// Copy only the previous-row window `[start..end]` needed to start a
    /// local quote on row `y`, avoiding a full-row state clone.
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(crate) fn copy_prev_row_window(
        &mut self,
        src: &Self,
        y: usize,
        width: usize,
        start: usize,
        end: usize,
    ) {
        let prev = if y & 1 != 0 { width + 2 } else { 0 };
        let range = prev + start..prev + end;
        self.error[range.clone()].copy_from_slice(&src.error[range.clone()]);
        let entries = range.start * NUM_WP_PREDICTORS..range.end * NUM_WP_PREDICTORS;
        self.pred_errors_buffer[entries.clone()].copy_from_slice(&src.pred_errors_buffer[entries]);
    }

    /// Enter a local quote with only the two prefix columns `[end-2..end]`
    /// whose `apply_sample` updates reach `cur_row[end-1]` or
    /// `prev_row[end-1..=end]`. Earlier columns never affect `[end..]` on
    /// `y` or any subsequent row in the same window.
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(crate) fn restore_row_prefix_window(
        &mut self,
        next: &Self,
        y: usize,
        width: usize,
        end: usize,
    ) {
        let current = if y & 1 != 0 { 0 } else { width + 2 };
        for x in end.saturating_sub(2)..end {
            let sample = RowPredictorSample {
                level: 0,
                error: next.error[current + x],
                sub_errors: *next.get_errors_at_pos(current + x),
            };
            self.apply_sample(sample, x, y, width);
        }
    }

    /// Carry the single east-boundary cell `col` of row `y` into the next row's
    /// north-east tap (`pos_ne` at `x = col - 1`).
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(crate) fn restore_row_suffix_cell(
        &mut self,
        next: &Self,
        y: usize,
        width: usize,
        col: usize,
    ) {
        if col >= width {
            return;
        }
        let current = if y & 1 != 0 { 0 } else { width + 2 };
        let pos = current + col;
        self.error[pos] = next.error[pos];
        *self.get_errors_at_pos_mut(pos) = *next.get_errors_at_pos(pos);
    }

    /// Copy the invariant prefix `[0..end)` of `cur_row` and `[0..=end]` of
    /// `prev_row` from the post-row snapshot `next` when re-walking a row from
    /// column `end` inside `LocalDcRates::accept`.
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(crate) fn copy_accepted_prefix_from(
        &mut self,
        next: &Self,
        y: usize,
        width: usize,
        end: usize,
    ) {
        if end == 0 {
            return;
        }
        let (cur_row, prev_row) = if y & 1 != 0 {
            (0, width + 2)
        } else {
            (width + 2, 0)
        };
        let cur_range = cur_row..cur_row + end;
        self.error[cur_range.clone()].copy_from_slice(&next.error[cur_range.clone()]);
        let cur_entries = cur_range.start * NUM_WP_PREDICTORS..cur_range.end * NUM_WP_PREDICTORS;
        self.pred_errors_buffer[cur_entries.clone()]
            .copy_from_slice(&next.pred_errors_buffer[cur_entries]);

        let prev_end = (end + 1).min(width);
        let prev_range = prev_row..prev_row + prev_end;
        self.error[prev_range.clone()].copy_from_slice(&next.error[prev_range.clone()]);
        let prev_entries = prev_range.start * NUM_WP_PREDICTORS..prev_range.end * NUM_WP_PREDICTORS;
        self.pred_errors_buffer[prev_entries.clone()]
            .copy_from_slice(&next.pred_errors_buffer[prev_entries]);
    }

    /// Copy the converged suffix `[start..width)` of `cur_row` and `prev_row`
    /// from `next` into `self` when an accepted row's walk stops early at `start`.
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(crate) fn copy_accepted_suffix_from(
        &mut self,
        next: &Self,
        y: usize,
        width: usize,
        start: usize,
    ) {
        if start >= width {
            return;
        }
        let (cur_row, prev_row) = if y & 1 != 0 {
            (0, width + 2)
        } else {
            (width + 2, 0)
        };
        let cur_range = cur_row + start..cur_row + width;
        self.error[cur_range.clone()].copy_from_slice(&next.error[cur_range.clone()]);
        let cur_entries = cur_range.start * NUM_WP_PREDICTORS..cur_range.end * NUM_WP_PREDICTORS;
        self.pred_errors_buffer[cur_entries.clone()]
            .copy_from_slice(&next.pred_errors_buffer[cur_entries]);

        let prev_range = prev_row + start..prev_row + width;
        self.error[prev_range.clone()].copy_from_slice(&next.error[prev_range.clone()]);
        let prev_entries = prev_range.start * NUM_WP_PREDICTORS..prev_range.end * NUM_WP_PREDICTORS;
        self.pred_errors_buffer[prev_entries.clone()]
            .copy_from_slice(&next.pred_errors_buffer[prev_entries]);
    }

    /// True if column `x` on `cur_row(y)` differs from `next` in either
    /// transmission error or sub-predictor errors.
    #[cfg(feature = "adaptive-rdo-polish")]
    #[inline]
    pub(crate) fn cur_cell_differs(&self, next: &Self, x: usize, y: usize, width: usize) -> bool {
        let cur_row = if y & 1 != 0 { 0 } else { width + 2 };
        let pos = cur_row + x;
        self.error[pos] != next.error[pos]
            || self.get_errors_at_pos(pos) != next.get_errors_at_pos(pos)
    }

    /// Copy the modified span `[start..end)` of `cur_row(y)` and
    /// `[start..=end]` (clamped to `width`) of `prev_row(y)` from `self` into `dst`.
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(crate) fn copy_accepted_span_to(
        &self,
        dst: &mut Self,
        y: usize,
        width: usize,
        start: usize,
        end: usize,
    ) {
        if start >= end {
            return;
        }
        let (cur_row, prev_row) = if y & 1 != 0 {
            (0, width + 2)
        } else {
            (width + 2, 0)
        };
        let cur_range = cur_row + start..cur_row + end;
        dst.error[cur_range.clone()].copy_from_slice(&self.error[cur_range.clone()]);
        let cur_entries = cur_range.start * NUM_WP_PREDICTORS..cur_range.end * NUM_WP_PREDICTORS;
        dst.pred_errors_buffer[cur_entries.clone()]
            .copy_from_slice(&self.pred_errors_buffer[cur_entries]);

        let prev_end = (end + 1).min(width);
        let prev_range = prev_row + start..prev_row + prev_end;
        dst.error[prev_range.clone()].copy_from_slice(&self.error[prev_range.clone()]);
        let prev_entries = prev_range.start * NUM_WP_PREDICTORS..prev_range.end * NUM_WP_PREDICTORS;
        dst.pred_errors_buffer[prev_entries.clone()]
            .copy_from_slice(&self.pred_errors_buffer[prev_entries]);
    }

    /// Enter a local quote with the records left by the unchanged prefix.
    /// The following row's snapshot contains the completed current row.
    #[cfg(feature = "adaptive-rdo-polish")]
    #[allow(dead_code)]
    pub(crate) fn restore_row_prefix(&mut self, next: &Self, y: usize, width: usize, end: usize) {
        let current = if y & 1 != 0 { 0 } else { width + 2 };
        for x in 0..end {
            let sample = RowPredictorSample {
                level: 0,
                error: next.error[current + x],
                sub_errors: *next.get_errors_at_pos(current + x),
            };
            self.apply_sample(sample, x, y, width);
        }
    }

    /// Carry the original suffix into the next row after a local quote.
    /// Its effect on the previous row is outside the local rate window.
    #[cfg(feature = "adaptive-rdo-polish")]
    #[allow(dead_code)]
    pub(crate) fn restore_row_suffix(&mut self, next: &Self, y: usize, width: usize, start: usize) {
        let current = if y & 1 != 0 { 0 } else { width + 2 };
        let range = current + start..current + width;
        self.error[range.clone()].copy_from_slice(&next.error[range.clone()]);
        let entries = range.start * NUM_WP_PREDICTORS..range.end * NUM_WP_PREDICTORS;
        self.pred_errors_buffer[entries.clone()].copy_from_slice(&next.pred_errors_buffer[entries]);
    }

    /// Creates a new weighted predictor state.
    pub fn new(params: &WeightedPredictorParams, xsize: usize) -> Self {
        let num_errors = (xsize + 2) * 2;
        Self {
            prediction: [0; NUM_WP_PREDICTORS],
            pred: 0,
            pred_errors_buffer: vec![0; num_errors * NUM_WP_PREDICTORS],
            error: vec![0; num_errors],
            params: *params,
        }
    }

    /// Creates a new weighted predictor state with an optional allocation
    /// budget. The two scratch buffers (`pred_errors_buffer` of
    /// `(xsize + 2) * 2 * NUM_WP_PREDICTORS` u32 and `error` of
    /// `(xsize + 2) * 2` i32) are width-driven and therefore charged
    /// against the per-encode cap. Returns
    /// [`crate::error::Error::AllocationLimit`] when the cap is exceeded;
    /// callers convert to `EncodeError` upstream.
    ///
    /// `budget = None` is zero-overhead — equivalent to [`Self::new`].
    pub(crate) fn new_with_budget(
        params: &WeightedPredictorParams,
        xsize: usize,
        budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
    ) -> crate::error::Result<Self> {
        let num_errors = (xsize + 2) * 2;
        let buffer_bytes = (num_errors as u64)
            .checked_mul(NUM_WP_PREDICTORS as u64)
            .and_then(|n| n.checked_mul(core::mem::size_of::<u32>() as u64))
            .ok_or(crate::error::Error::AllocationLimit {
                requested: u64::MAX,
                used: 0,
                cap: 0,
            })?;
        let error_bytes = (num_errors as u64)
            .checked_mul(core::mem::size_of::<i32>() as u64)
            .ok_or(crate::error::Error::AllocationLimit {
                requested: u64::MAX,
                used: 0,
                cap: 0,
            })?;
        crate::budget::MemoryBudget::reserve_permanent_opt(budget, buffer_bytes)?;
        crate::budget::MemoryBudget::reserve_permanent_opt(budget, error_bytes)?;
        Ok(Self {
            prediction: [0; NUM_WP_PREDICTORS],
            pred: 0,
            pred_errors_buffer: vec![0; num_errors * NUM_WP_PREDICTORS],
            error: vec![0; num_errors],
            params: *params,
        })
    }

    /// Creates with default parameters.
    pub fn with_defaults(xsize: usize) -> Self {
        Self::new(&WeightedPredictorParams::default(), xsize)
    }

    /// Creates with default parameters and an optional allocation budget.
    /// Counterpart to [`Self::new_with_budget`].
    pub(crate) fn with_defaults_and_budget(
        xsize: usize,
        budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
    ) -> crate::error::Result<Self> {
        Self::new_with_budget(&WeightedPredictorParams::default(), xsize, budget)
    }

    /// Begin an independent crop or LF group using the allocated row scratch.
    #[cfg(feature = "std")]
    pub(crate) fn clear(&mut self) {
        self.prediction.fill(0);
        self.pred = 0;
        self.pred_errors_buffer.fill(0);
        self.error.fill(0);
    }

    /// Get all predictor errors for a given position (contiguous in memory).
    #[inline(always)]
    fn get_errors_at_pos(&self, pos: usize) -> &[u32; NUM_WP_PREDICTORS] {
        let start = pos * NUM_WP_PREDICTORS;
        self.pred_errors_buffer[start..start + NUM_WP_PREDICTORS]
            .try_into()
            .unwrap()
    }

    /// Get mutable reference to all predictor errors for a given position.
    #[inline(always)]
    fn get_errors_at_pos_mut(&mut self, pos: usize) -> &mut [u32; NUM_WP_PREDICTORS] {
        let start = pos * NUM_WP_PREDICTORS;
        (&mut self.pred_errors_buffer[start..start + NUM_WP_PREDICTORS])
            .try_into()
            .unwrap()
    }

    /// Compute prediction and property value.
    /// Returns (prediction, max_error_property).
    #[inline]
    pub fn predict_and_property(
        &mut self,
        x: usize,
        y: usize,
        xsize: usize,
        neighbors: &Neighbors,
    ) -> (i64, i32) {
        self.predict_in_row(x, y, xsize, neighbors, None)
    }

    /// Preview a path with `[west, west-west]` while the buffers still hold
    /// the state before this row. Earlier updates only touch columns west of
    /// the three north taps, so the full prefix is unnecessary for prediction.
    #[inline]
    pub(crate) fn predict_in_row(
        &mut self,
        x: usize,
        y: usize,
        xsize: usize,
        neighbors: &Neighbors,
        history: Option<&[RowPredictorSample; 2]>,
    ) -> (i64, i32) {
        let (cur_row, prev_row) = if y & 1 != 0 {
            (0, xsize + 2)
        } else {
            (xsize + 2, 0)
        };
        let pos_n = prev_row + x;
        let pos_ne = if x < xsize - 1 { pos_n + 1 } else { pos_n };
        let pos_nw = if x > 0 { pos_n - 1 } else { pos_n };

        // Get errors at neighboring positions
        let errors_n = self.get_errors_at_pos(pos_n);
        let errors_ne = self.get_errors_at_pos(pos_ne);
        let errors_nw = self.get_errors_at_pos(pos_nw);
        let west_errors = history
            .filter(|_| x > 0)
            .map_or([0; NUM_WP_PREDICTORS], |h| h[0].sub_errors);
        let west_west_errors = history
            .filter(|_| x > 1)
            .map_or([0; NUM_WP_PREDICTORS], |h| h[1].sub_errors);

        // Compute weights from errors
        let mut weights = [0u32; NUM_WP_PREDICTORS];
        for i in 0..NUM_WP_PREDICTORS {
            weights[i] = error_weight(
                errors_n[i]
                    .wrapping_add(errors_ne[i])
                    .wrapping_add(errors_nw[i])
                    .wrapping_add(west_errors[i])
                    .wrapping_add(if pos_ne == pos_n { west_errors[i] } else { 0 })
                    .wrapping_add(west_west_errors[i]),
                self.params.w(i),
            );
        }

        // Convert neighbors to higher precision
        let n = add_bits(neighbors.n);
        let w = add_bits(neighbors.w);
        let ne = add_bits(neighbors.ne);
        let nw = add_bits(neighbors.nw);
        let nn = add_bits(neighbors.nn);

        // Get transmission errors from neighboring positions
        let te_w = if x == 0 {
            0
        } else {
            i64::from(history.map_or_else(|| self.error[cur_row + x - 1], |h| h[0].error))
        };
        let te_n = self.error[pos_n] as i64;
        let te_nw = self.error[pos_nw] as i64;
        let sum_wn = te_n + te_w;
        let te_ne = self.error[pos_ne] as i64;

        // Find max absolute error for property
        let mut p = te_w;
        if te_n.abs() > p.abs() {
            p = te_n;
        }
        if te_nw.abs() > p.abs() {
            p = te_nw;
        }
        if te_ne.abs() > p.abs() {
            p = te_ne;
        }

        // Compute 4 sub-predictions with corrections
        self.prediction[0] = w + ne - n;
        self.prediction[1] = n - (((sum_wn + te_ne) * self.params.p1c as i64) >> 5);
        self.prediction[2] = w - (((sum_wn + te_nw) * self.params.p2c as i64) >> 5);
        self.prediction[3] = n
            - ((te_nw * (self.params.p3ca as i64)
                + (te_n * (self.params.p3cb as i64))
                + (te_ne * (self.params.p3cc as i64))
                + ((nn - n) * (self.params.p3cd as i64))
                + ((nw - w) * (self.params.p3ce as i64)))
                >> 5);

        // Compute weighted average
        self.pred = weighted_average(&self.prediction, &mut weights);

        // Apply clamping when errors have consistent signs
        if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            let mx = w.max(ne.max(n));
            let mn = w.min(ne.min(n));
            self.pred = mn.max(mx.min(self.pred));
        }

        ((self.pred + PREDICTION_ROUND) >> PRED_EXTRA_BITS, p as i32)
    }

    /// Update error buffers after seeing actual value.
    #[inline]
    pub fn update_errors(&mut self, actual: i32, x: usize, y: usize, xsize: usize) {
        self.apply_sample(self.sample_update(actual), x, y, xsize);
    }

    #[inline]
    pub(crate) fn sample_update(&self, level: i32) -> RowPredictorSample {
        self.row_quote().sample_update(level)
    }

    #[inline]
    pub(crate) fn row_quote(&self) -> RowPredictorQuote {
        RowPredictorQuote {
            prediction: self.prediction,
            weighted: self.pred,
        }
    }

    #[inline]
    pub(crate) fn apply_sample(
        &mut self,
        sample: RowPredictorSample,
        x: usize,
        y: usize,
        xsize: usize,
    ) {
        let (cur_row, prev_row) = if y & 1 != 0 {
            (0, xsize + 2)
        } else {
            (xsize + 2, 0)
        };
        self.error[cur_row + x] = sample.error;
        *self.get_errors_at_pos_mut(cur_row + x) = sample.sub_errors;

        // Update previous row position
        let prev_errors = self.get_errors_at_pos_mut(prev_row + x + 1);
        for (error, added) in prev_errors.iter_mut().zip(sample.sub_errors) {
            *error = error.wrapping_add(added);
        }
    }

    /// Simple predict method for compatibility.
    pub fn predict(&mut self, x: usize, y: usize, xsize: usize, neighbors: &Neighbors) -> i32 {
        let (pred, _) = self.predict_and_property(x, y, xsize, neighbors);
        pred as i32
    }

    /// Issue #41 queue item 2 (decomposed): fused predict + error-update
    /// for the gather/collect hot loops, which always call the two back
    /// to back with nothing touching WP state in between. Identical
    /// values and state sequence by construction (straight composition);
    /// the fusion lets LLVM share the row-parity / position math and the
    /// `add_bits` widening across the pair inside ONE non-inlined symbol
    /// instead of two call edges per pixel.
    ///
    /// Cross-pixel BATCHING (the original item-2 ask) is
    /// semantics-blocked, not just unimplemented: the prediction at `x`
    /// reads the CURRENT row's transmission error at `x - 1` (`te_w`),
    /// which is written by the update for `x - 1` — a strict
    /// left-to-right serial dependency that matches libjxl's WP
    /// definition. Any cross-`x` batching would change decoded-spec
    /// semantics (different predictions), i.e. it is not an optimization
    /// of this algorithm but a different algorithm.
    #[inline]
    pub fn predict_property_update(
        &mut self,
        actual: i32,
        x: usize,
        y: usize,
        xsize: usize,
        neighbors: &Neighbors,
    ) -> (i64, i32) {
        let r = self.predict_and_property(x, y, xsize, neighbors);
        self.update_errors(actual, x, y, xsize);
        r
    }
}

impl Default for WeightedPredictorState {
    fn default() -> Self {
        Self::with_defaults(256)
    }
}

/// Packs a signed integer for entropy coding (zig-zag: `X` → `2X`,
/// `-X` → `2X - 1`).
///
/// Transcribed from libjxl `PackSigned` (`lib/jxl/pack_signed.h:18`), which is
/// branchless and **deliberately wrapping** — it carries
/// `JXL_NO_SANITIZE("unsigned-integer-overflow")`.
///
/// The previous form was `if value >= 0 { value as u32 * 2 } else { (-value) as
/// u32 * 2 - 1 }`. It agrees with this one for every value in
/// `-2^31 + 1 ..= 2^31 - 1`, but **panics in debug builds on `i32::MIN`**,
/// where `-value` overflows. That is unreachable while samples are ≤ 16-bit
/// (residuals are then bounded by ±65535) and becomes reachable the moment
/// wide samples exist: a float-packed `-0.0f32` is the bit pattern
/// `0x8000_0000`, i.e. exactly `i32::MIN` (see [`super::float_pack`]).
///
/// Note the wire format is **not** widened for wide samples — libjxl computes
/// the residual in `pixel_type_w` (`int64_t`) and then narrows it to `int32_t`
/// at the `PackSigned` call (`modular/encoding/enc_encoding.cc:397-399`). The
/// round trip is exact because encode subtracts and decode adds, both modulo
/// 2^32, and the sample itself is 32-bit.
#[inline]
pub fn pack_signed(value: i32) -> u32 {
    ((value as u32) << 1) ^ (((!value as u32) >> 31).wrapping_sub(1))
}

/// Inverse of [`pack_signed`]. Transcribed from libjxl `UnpackSigned`
/// (`lib/jxl/pack_signed.h:30`); total over the whole `u32` range, where the
/// previous form's `-((value / 2) as i32) - 1` overflowed near `u32::MAX`.
#[inline]
#[cfg(any(test, all(feature = "std", feature = "__internal_recon_hook")))]
pub(crate) fn unpack_signed(value: u32) -> i32 {
    ((value >> 1) ^ ((!value & 1).wrapping_sub(1))) as i32
}

/// Estimate the total encoding cost of using a WP parameter set on the given channels.
///
/// Runs the weighted predictor over every pixel, computes residuals, and
/// estimates Shannon entropy + HybridUint extra bits as a cost proxy.
/// Matching libjxl's EstimateWPCost (enc_modular.cc:238-287).
#[allow(dead_code)] // public wrapper retained for API stability
pub fn estimate_wp_cost(channels: &[super::Channel], params: &WeightedPredictorParams) -> f64 {
    estimate_wp_cost_stop(channels, params, None)
        .expect("stop-less estimate_wp_cost cannot be Cancelled")
}

/// [`estimate_wp_cost`] with cancellation polling (one check per row).
/// No-op / byte-identical under `None`.
pub(crate) fn estimate_wp_cost_stop(
    channels: &[super::Channel],
    params: &WeightedPredictorParams,
    stop: Option<&dyn enough::Stop>,
) -> crate::error::Result<f64> {
    // Use 256-bin histogram for entropy estimation
    const NUM_BINS: usize = 256;
    let mut histogram = [0u32; NUM_BINS];
    let mut total_extra_bits = 0u64;
    let mut total_samples = 0u64;

    for channel in channels {
        let width = channel.width();
        let height = channel.height();
        if width == 0 || height == 0 {
            continue;
        }

        let mut wp_state = WeightedPredictorState::new(params, width);

        for y in 0..height {
            crate::error::check_stop(stop)?;
            for x in 0..width {
                let pixel = channel.get(x, y);
                let neighbors = Neighbors::gather(channel, x, y);
                let prediction = wp_state.predict(x, y, width, &neighbors);

                let residual = pixel.wrapping_sub(prediction);
                let packed = pack_signed(residual);

                // Bin the packed residual for histogram
                let bin = if packed < NUM_BINS as u32 {
                    packed as usize
                } else {
                    // For large residuals, count extra bits needed
                    let bits = 32 - packed.leading_zeros();
                    total_extra_bits += bits as u64;
                    NUM_BINS - 1
                };
                histogram[bin] += 1;
                total_samples += 1;

                wp_state.update_errors(pixel, x, y, width);
            }
        }
    }

    if total_samples == 0 {
        return Ok(0.0);
    }

    // Estimate Shannon entropy from histogram
    let total_f = total_samples as f64;
    let mut entropy = 0.0f64;
    for &count in &histogram {
        if count > 0 {
            let p = count as f64 / total_f;
            entropy -= p * jxl_simd::fast_log2f(p as f32) as f64;
        }
    }

    // Total cost = entropy bits + extra bits for large values
    Ok(entropy * total_f + total_extra_bits as f64)
}

/// Find the best WP parameter set by trying `num_sets` modes (0..num_sets).
///
/// Returns the best `WeightedPredictorParams` and whether it differs from default.
/// At effort 8 (kKitten): `num_sets=2` (modes 0-1).
/// At effort 9+ (kTortoise): `num_sets=5` (modes 0-4).
///
/// Mode evaluations are independent and parallelized via [`crate::parallel::parallel_map`]
/// when the `parallel` feature is enabled. At e9 with 5 modes on a multicore
/// machine this is a 2-3× speedup of the WP search phase — meaningful because
/// the search is a non-trivial fraction (3-6%) of total lossless wall-clock
/// at higher efforts on photo content. Deterministic: on tie cost we keep the
/// lowest mode index, matching the prior `<` (strict) sequential tie-break.
pub fn find_best_wp_params(channels: &[super::Channel], num_sets: u8) -> WeightedPredictorParams {
    find_best_wp_params_stop(channels, num_sets, None)
        .expect("stop-less find_best_wp_params cannot be Cancelled")
}

/// [`find_best_wp_params`] with cancellation polling. No-op /
/// byte-identical under `None`.
pub(crate) fn find_best_wp_params_stop(
    channels: &[super::Channel],
    num_sets: u8,
    stop: Option<&dyn enough::Stop>,
) -> crate::error::Result<WeightedPredictorParams> {
    if num_sets <= 1 {
        return Ok(WeightedPredictorParams::default());
    }

    let max_mode = num_sets.min(5);

    // Evaluate each mode independently. Each call constructs its own
    // `WeightedPredictorState` per channel internally — no shared mutable
    // state, safe to fan out.
    let costs: Vec<f64> = crate::parallel::parallel_map(max_mode as usize, |mode_i| {
        let params = WeightedPredictorParams::for_mode(mode_i as u8);
        estimate_wp_cost_stop(channels, &params, stop).unwrap_or(0.0)
    });
    crate::error::check_stop(stop)?;

    // Pick the lowest-cost mode; on tie, keep the lowest index. Use a manual
    // scan with `<` to preserve the same tie-break as the previous serial
    // loop (so the bit-identical hash-lock holds).
    let mut best_cost = f64::MAX;
    let mut best_mode = 0u8;
    for (i, &cost) in costs.iter().enumerate() {
        if cost < best_cost {
            best_cost = cost;
            best_mode = i as u8;
        }
    }

    Ok(WeightedPredictorParams::for_mode(best_mode))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predictors() {
        let mut channel = Channel::new(4, 4).unwrap();

        // Set up a simple gradient pattern
        for y in 0..4 {
            for x in 0..4 {
                channel.set(x, y, (x + y * 4) as i32);
            }
        }

        // Test at position (2, 2)
        // Pattern: 0  1  2  3
        //          4  5  6  7
        //          8  9 [10] 11
        //         12 13 14 15

        let neighbors = Neighbors::gather(&channel, 2, 2);
        assert_eq!(neighbors.n, 6); // Top
        assert_eq!(neighbors.w, 9); // Left
        assert_eq!(neighbors.nw, 5); // Top-left
        assert_eq!(neighbors.ne, 7); // Top-right

        // Test Zero predictor
        assert_eq!(Predictor::Zero.predict_from_neighbors(&neighbors), 0);

        // Test Left predictor
        assert_eq!(Predictor::Left.predict_from_neighbors(&neighbors), 9);

        // Test Top predictor
        assert_eq!(Predictor::Top.predict_from_neighbors(&neighbors), 6);

        // Test Gradient predictor: 9 + 6 - 5 = 10, clamped to [6, 9] = 9
        assert_eq!(Predictor::Gradient.predict_from_neighbors(&neighbors), 9);
    }

    #[test]
    fn test_pack_signed() {
        assert_eq!(pack_signed(0), 0);
        assert_eq!(pack_signed(1), 2);
        assert_eq!(pack_signed(-1), 1);
        assert_eq!(pack_signed(2), 4);
        assert_eq!(pack_signed(-2), 3);
    }

    /// F1 (imazen/jxl-encoder#95 chunk 1 / #109): `pack_signed` was rewritten
    /// to libjxl's branchless wrapping form. Prove it agrees with the previous
    /// implementation everywhere the previous one was DEFINED — and that it is
    /// additionally total at `i32::MIN`, where the old one panicked in debug
    /// (`-i32::MIN` overflows). That value becomes reachable with float-packed
    /// samples: `-0.0f32` is the bit pattern `0x8000_0000`.
    #[test]
    fn pack_signed_matches_the_previous_implementation_and_is_total() {
        fn previous(value: i32) -> u32 {
            // Verbatim pre-F1 body. Not called at i32::MIN, which is the point.
            if value >= 0 {
                (value as u32) * 2
            } else {
                ((-value) as u32) * 2 - 1
            }
        }

        // Exhaustive over the ranges that matter, plus a deterministic sweep of
        // the rest: every 8/16-bit residual, both i32 extremes' neighbourhoods.
        let mut checked = 0u64;
        let check = |v: i32| {
            assert_eq!(pack_signed(v), previous(v), "pack_signed diverged at {v}");
            assert_eq!(unpack_signed(pack_signed(v)), v, "round trip failed at {v}");
        };
        for v in -70_000i32..=70_000 {
            check(v);
            checked += 1;
        }
        for v in (i32::MIN + 1)..(i32::MIN + 1000) {
            check(v);
            checked += 1;
        }
        for v in (i32::MAX - 1000)..=i32::MAX {
            check(v);
            checked += 1;
        }
        let mut x: u32 = 0x9e37_79b9;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let v = x as i32;
            if v != i32::MIN {
                check(v);
                checked += 1;
            }
        }
        assert!(checked > 300_000, "sweep too small: {checked}");

        // The case the old code could not express at all.
        assert_eq!(pack_signed(i32::MIN), u32::MAX);
        assert_eq!(unpack_signed(u32::MAX), i32::MIN);
    }

    /// `clamped_gradient` must equal the previous saturate-then-clamp form for
    /// every input where that form was correct (no intermediate overflow), and
    /// must be exact where it was not. The second half is the reason for the
    /// change, so it is asserted with a witness rather than left implicit.
    #[test]
    fn clamped_gradient_matches_the_previous_form_in_range_and_fixes_it_outside() {
        fn previous(n: i32, w: i32, l: i32) -> i32 {
            let gradient = w.saturating_add(n).saturating_sub(l);
            gradient.clamp(w.min(n), w.max(n))
        }

        // In-range: every combination of small magnitudes, plus 16-bit-scale
        // values, where no i32 intermediate can overflow.
        for n in [-4000i32, -255, -1, 0, 1, 255, 4000, 65535] {
            for w in [-4000i32, -255, -1, 0, 1, 255, 4000, 65535] {
                for l in [-4000i32, -255, -1, 0, 1, 255, 4000, 65535] {
                    assert_eq!(
                        clamped_gradient(n, w, l),
                        previous(n, w, l),
                        "diverged in the non-overflowing domain at n={n} w={w} l={l}"
                    );
                }
            }
        }

        // Out of range: the witness from the module docs. The exact answer is
        // n + w - l = 2^31-1, which lies inside [m, M], so it is returned as-is;
        // saturate-then-clamp loses it.
        let (n, w, l) = (1i32 << 30, i32::MAX, 1i32 << 30);
        assert_eq!(clamped_gradient(n, w, l), i32::MAX);
        assert_eq!(previous(n, w, l), 1i32 << 30);
        assert_ne!(clamped_gradient(n, w, l), previous(n, w, l));

        // And the defining property, over the full i32 range: the result is
        // always within [min(n,w), max(n,w)], and equals the exact gradient
        // whenever that gradient is in range.
        let mut x: u32 = 0x1234_5678;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let n = x as i32;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let w = x as i32;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let l = x as i32;

            let got = clamped_gradient(n, w, l);
            let (m, big_m) = (n.min(w), n.max(w));
            assert!(
                got >= m && got <= big_m,
                "clamped_gradient escaped [{m}, {big_m}] at n={n} w={w} l={l}: {got}"
            );
            let exact = n as i64 + w as i64 - l as i64;
            if exact >= m as i64 && exact <= big_m as i64 {
                assert_eq!(got as i64, exact, "not exact in range at n={n} w={w} l={l}");
            }
        }
    }

    /// `average2` must agree with the previous `(a + b) / 2` wherever that did
    /// not overflow, and must be exact (libjxl evaluates it in `int64_t`)
    /// where it did.
    #[test]
    fn average2_matches_the_previous_form_in_range_and_fixes_it_outside() {
        for a in [-70_000i32, -65535, -1, 0, 1, 3, 65535, 70_000] {
            for b in [-70_000i32, -65535, -1, 0, 1, 3, 65535, 70_000] {
                assert_eq!(average2(a, b), (a + b) / 2, "diverged at a={a} b={b}");
            }
        }
        // Truncation is toward zero on both sides, including odd negative sums.
        assert_eq!(average2(-1, -2), -1);
        assert_eq!(average2(1, 2), 1);
        // The overflowing case: exact, where `(a + b) / 2` would have wrapped.
        assert_eq!(average2(i32::MAX, i32::MAX), i32::MAX);
        assert_eq!(average2(i32::MIN, i32::MIN), i32::MIN);
        assert_eq!(average2(i32::MAX, 1), 1 << 30);
    }

    #[test]
    fn test_unpack_signed() {
        assert_eq!(unpack_signed(0), 0);
        assert_eq!(unpack_signed(1), -1);
        assert_eq!(unpack_signed(2), 1);
        assert_eq!(unpack_signed(3), -2);
        assert_eq!(unpack_signed(4), 2);
    }

    #[test]
    fn test_pack_unpack_roundtrip() {
        for i in -1000..=1000 {
            assert_eq!(unpack_signed(pack_signed(i)), i);
        }
    }

    #[test]
    fn test_weighted_predictor_params_default() {
        let params = WeightedPredictorParams::default();
        assert_eq!(params.p1c, 16);
        assert_eq!(params.p2c, 10);
        assert_eq!(params.w0, 0xd);
        assert!(params.is_default());
    }

    #[test]
    fn test_weighted_predictor_state() {
        let xsize = 8;
        let mut wp = WeightedPredictorState::with_defaults(xsize);

        // Test prediction on uniform data
        let neighbors = Neighbors {
            n: 100,
            w: 100,
            nw: 100,
            ne: 100,
            nn: 100,
            ww: 100,
            nee: 100,
        };

        let (pred, _prop) = wp.predict_and_property(4, 2, xsize, &neighbors);
        // For uniform data, prediction should be close to 100
        assert!((pred - 100).abs() <= 2);

        // Update with actual value
        wp.update_errors(100, 4, 2, xsize);
    }

    #[test]
    fn test_weighted_predictor_adapts() {
        let xsize = 8;
        let mut wp = WeightedPredictorState::with_defaults(xsize);

        // Simulate processing a row with gradient pattern
        for x in 0..xsize {
            let actual = (x * 10) as i32;
            let neighbors = Neighbors {
                n: if x > 0 { ((x - 1) * 10) as i32 } else { 0 },
                w: if x > 0 { ((x - 1) * 10) as i32 } else { 0 },
                nw: if x > 1 { ((x - 2) * 10) as i32 } else { 0 },
                ne: (x * 10) as i32,
                nn: 0,
                ww: if x > 1 { ((x - 2) * 10) as i32 } else { 0 },
                nee: 0,
            };

            let (_pred, _prop) = wp.predict_and_property(x, 1, xsize, &neighbors);
            wp.update_errors(actual, x, 1, xsize);
        }
        // Just verify it doesn't panic
    }

    /// Reproduce jxl-rs golden-number test to verify bit-exactness.
    #[test]
    fn test_wp_matches_jxl_rs_golden() {
        struct SimpleRandom {
            out: i64,
        }
        impl SimpleRandom {
            fn new() -> Self {
                Self { out: 1 }
            }
            fn next(&mut self) -> i64 {
                self.out = self.out * 48271 % 0x7fffffff;
                self.out
            }
        }

        let mut rng = SimpleRandom::new();
        let params = WeightedPredictorParams {
            p1c: rng.next() as u32 % 32,
            p2c: rng.next() as u32 % 32,
            p3ca: rng.next() as u32 % 32,
            p3cb: rng.next() as u32 % 32,
            p3cc: rng.next() as u32 % 32,
            p3cd: rng.next() as u32 % 32,
            p3ce: rng.next() as u32 % 32,
            w0: rng.next() as u32 % 16,
            w1: rng.next() as u32 % 16,
            w2: rng.next() as u32 % 16,
            w3: rng.next() as u32 % 16,
        };
        let xsize = 8;
        let ysize = 8;
        let mut state = WeightedPredictorState::new(&params, xsize);

        // Helper: one step of predict + update
        let step = |rng: &mut SimpleRandom, state: &mut WeightedPredictorState| -> (i64, i32) {
            let x = rng.next() as usize % xsize;
            let y = rng.next() as usize % ysize;
            let neighbors = Neighbors {
                n: rng.next() as i32 % 256,  // top
                w: rng.next() as i32 % 256,  // left
                ne: rng.next() as i32 % 256, // topright
                nw: rng.next() as i32 % 256, // topleft
                nn: rng.next() as i32 % 256, // toptop
                ww: 0,
                nee: 0,
            };
            let res = state.predict_and_property(x, y, xsize, &neighbors);
            state.update_errors((rng.next() % 256) as i32, x, y, xsize);
            res
        };

        // Golden numbers from libjxl (verified in jxl-rs test)
        assert_eq!(step(&mut rng, &mut state), (135, 0), "step 1");
        assert_eq!(step(&mut rng, &mut state), (110, -60), "step 2");
        assert_eq!(step(&mut rng, &mut state), (165, 0), "step 3");
        assert_eq!(step(&mut rng, &mut state), (153, -60), "step 4");
    }
}

#[cfg(test)]
mod predict_all_canonical_tests {
    use super::*;

    /// Issue #41 item 1 proof: the straight-line all-14 computation is
    /// value-identical to the per-predictor dispatch for every canonical
    /// lane, across random and saturation-edge neighbor values.
    #[test]
    fn test_predict_all_canonical_matches_dispatch() {
        const CANONICAL: [Predictor; 14] = [
            Predictor::Zero,
            Predictor::Left,
            Predictor::Top,
            Predictor::Average0,
            Predictor::Select,
            Predictor::Gradient,
            Predictor::Weighted,
            Predictor::TopRight,
            Predictor::TopLeft,
            Predictor::LeftLeft,
            Predictor::Average1,
            Predictor::Average2,
            Predictor::Average3,
            Predictor::Average4,
        ];
        // Deterministic LCG + edge battery over the REAL neighbor domain
        // (pixel-derived values, |v| <= ~2^20 — channel data plus RCT
        // headroom; full-i32 extremes overflow `(w + n) / 2` identically
        // in BOTH implementations, which is out-of-domain by design).
        let edge = [
            0i32,
            1,
            -1,
            255,
            -255,
            65535,
            -65536,
            (1 << 20) - 1,
            -(1 << 20),
        ];
        let mut state = 0x2545F491u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 33) as i32) & 0x1F_FFFF) - 0x10_0000
        };
        let mut cases: Vec<Neighbors> = Vec::new();
        for _ in 0..10_000 {
            cases.push(Neighbors {
                n: next(),
                w: next(),
                nw: next(),
                ne: next(),
                nn: next(),
                ww: next(),
                nee: next(),
            });
        }
        for &a in &edge {
            for &b in &edge {
                cases.push(Neighbors {
                    n: a,
                    w: b,
                    nw: a ^ b,
                    ne: b,
                    nn: a,
                    ww: b,
                    nee: a,
                });
            }
        }
        for (ci, n) in cases.iter().enumerate() {
            let wp_pred = next();
            let mut out = [0i32; 16];
            Predictor::predict_all_canonical(n, wp_pred, &mut out);
            for (lane, &pred) in CANONICAL.iter().enumerate() {
                let expected = if pred == Predictor::Weighted {
                    wp_pred
                } else {
                    pred.predict_from_neighbors(n)
                };
                assert_eq!(
                    out[lane], expected,
                    "case {ci} lane {lane} ({pred:?}) diverged: {} vs {}",
                    out[lane], expected
                );
            }
        }
    }
}
