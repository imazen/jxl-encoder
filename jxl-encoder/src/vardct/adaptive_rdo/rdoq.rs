// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Zero-allocation Lagrangian AC coefficient trellis optimizer (RDOQ).
//!
//! Minimizes `sum_k w_k * (ideal_k - dequant(q_k))^2 + lambda * R(q)` over the
//! JPEG XL AC scan order with exact zero-density and nonzero-count context
//! transitions:
//! - Single forward pre-pass computes `ideal`, weighted candidate distortions,
//!   and prunes deadzone/opposite-sign restore candidates analytically via
//!   `adjust_quant_bias(1, c)` odd symmetry (`|ideal| <= 0.5 * b1` strictly
//!   prefers `0` over `+/-1`).
//! - Trailing pruned zeros (when the fixed suffix is all-zero) are truncated
//!   before the backward DP, skipping redundant tail work and exiting in O(n)
//!   on all-zero blocks.
//! - Backtracking reads precomputed candidates straight from reusable scratch
//!   buffers with zero per-block heap allocations and zero candidate recomputation.

use alloc::vec::Vec;

pub(in crate::vardct) use crate::vardct::ac_context::zero_density_context;
pub(in crate::vardct) use crate::vardct::ac_trellis::{nz_context, zd_offset};
pub(in crate::vardct) use crate::vardct::common::pack_signed;
pub(in crate::vardct) use crate::vardct::quantize::adjust_quant_bias;

pub(in crate::vardct) mod polish;

/// Maximum +/- nonzero-count deviation around the initial quantized count tracked by the DP.
const NZ_BAND_RADIUS: usize = 6;
/// Number of distinct nonzero-count slots per DP row (`2 * radius + 2 = 14`).
const NZ_BAND_SLOTS: usize = 2 * NZ_BAND_RADIUS + 2;
/// Width of one DP row (`(prev == 0, prev == 1)` per slot = 28 floats).
const DP_ROW_WIDTH: usize = 2 * NZ_BAND_SLOTS;
/// Dense-block skip cap for single-block (8x8) transforms.
const SINGLE_BLOCK_MAX_NZ: usize = 256;

/// Relative XYB channel distortion weights `[X, Y, B]`.
pub(in crate::vardct) const CHANNEL_WEIGHT: [f32; 3] = [0.30, 1.0, 0.28];

const CHROMA_BOOST_LOW_D: f32 = 2.0;
const CHROMA_BOOST_D_START: f32 = 2.25;
const CHROMA_BOOST_D_END: f32 = 4.0;

#[inline]
fn chroma_distance_gain(distance: f32) -> f32 {
    let t = ((distance - CHROMA_BOOST_D_START) / (CHROMA_BOOST_D_END - CHROMA_BOOST_D_START))
        .clamp(0.0, 1.0);
    t.mul_add(1.0 - CHROMA_BOOST_LOW_D, CHROMA_BOOST_LOW_D)
}

#[derive(Clone, Copy)]
pub(in crate::vardct) struct Channel<'a> {
    pub channel: usize,
    pub scan: &'a [u32],
    pub source: &'a [f32],
    pub inv_qm: &'a [f32],
    pub q_scaled: f32,
    pub block_context: usize,
    pub predicted: usize,
}

impl Channel<'_> {
    #[inline]
    pub(in crate::vardct) fn weight(self, distance: f32) -> f32 {
        let base = CHANNEL_WEIGHT[self.channel];
        if self.channel == 1 {
            base
        } else {
            base * chroma_distance_gain(distance)
        }
    }
}

/// Caller-owned flat scratch buffers reused across all blocks in a worker thread.
#[derive(Default)]
pub(in crate::vardct) struct Scratch {
    cands: Vec<[i32; 5]>,
    cand_dist: Vec<[f32; 5]>,
    cand_len: Vec<u8>,
    scan_idx: Vec<u16>,
    orig_nz: Vec<u8>,
    choices: Vec<u8>,
    // Generation-stamped open-addressing color set for O(1) clear in `restore_penalty`.
    color_keys: Vec<u64>,
    color_stamps: Vec<u32>,
    color_gen: u32,
}

impl Scratch {
    #[inline]
    fn ensure_window(&mut self, len: usize) {
        if self.cands.len() < len {
            self.cands.resize(len, [0; 5]);
            self.cand_dist.resize(len, [0.0; 5]);
            self.cand_len.resize(len, 0);
            self.scan_idx.resize(len, 0);
            self.orig_nz.resize(len, 0);
        }
        let needed_choices = len * DP_ROW_WIDTH;
        if self.choices.len() < needed_choices {
            self.choices.resize(needed_choices, 0);
        }
    }

    /// Estimate whether a spatial patch has few distinct quantized colors (palette/graphics),
    /// returning a higher restore penalty (`2.0`) to avoid ringing on flat graphic regions,
    /// or `1.0` for photographic regions exceeding `24 * blocks` distinct quantized colors.
    pub(in crate::vardct) fn restore_penalty(
        &mut self,
        planes: [&[f32]; 3],
        stride: usize,
        xs: core::ops::Range<usize>,
        ys: core::ops::Range<usize>,
        blocks: usize,
    ) -> f32 {
        let limit = 24 * blocks;
        let cap = (2 * (limit + 1)).next_power_of_two();
        if self.color_keys.len() < cap {
            self.color_keys.resize(cap, 0);
            self.color_stamps.resize(cap, 0);
        }
        self.color_gen = self.color_gen.wrapping_add(1);
        if self.color_gen == 0 {
            self.color_stamps.fill(0);
            self.color_gen = 1;
        }
        let epoch = self.color_gen;
        let shift = 64 - cap.trailing_zeros();
        let mask = cap - 1;
        let [p0, p1, p2] = planes;

        let mut distinct = 0usize;
        for y in ys {
            let row_off = y * stride;
            for x in xs.clone() {
                let idx = row_off + x;
                let k0 = ((p0[idx].mul_add(1024.0, 0.5) as i64) as u64) & 0x1f_ffff;
                let k1 = ((p1[idx].mul_add(1024.0, 0.5) as i64) as u64) & 0x1f_ffff;
                let k2 = ((p2[idx].mul_add(1024.0, 0.5) as i64) as u64) & 0x1f_ffff;
                let key = (k0 << 42) | (k1 << 21) | k2;
                let mut slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize;
                loop {
                    if self.color_stamps[slot] != epoch {
                        if distinct == limit {
                            return 1.0;
                        }
                        self.color_stamps[slot] = epoch;
                        self.color_keys[slot] = key;
                        distinct += 1;
                        break;
                    }
                    if self.color_keys[slot] == key {
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
        2.0
    }
}

/// Search window `(total_ac_window, restore_prefix)` for a transform covering `covered_blocks` 8x8 tiles.
#[inline]
const fn search_limits(covered_blocks: usize) -> (usize, usize) {
    if covered_blocks == 1 {
        (63, 20)
    } else {
        let win = 64 * covered_blocks;
        let rst = 24 * covered_blocks;
        (
            if win < 1024 { win } else { 1024 },
            if rst < 256 { rst } else { 256 },
        )
    }
}

/// Build the deduplicated candidate level list for one AC scan position.
///
/// Uses the exact Lagrangian deadzone bound (`dw * b1 * (b1 - 2*|ideal|) > 6 * lambda`)
/// and sign dominance when `orig == 0 && rounded == 0` in the restore prefix.
#[inline]
fn build_candidates(
    ideal: f32,
    orig: i32,
    allow_restore: bool,
    deadzone_cutoff: f32,
) -> ([i32; 5], usize) {
    if !allow_restore {
        if orig == 0 {
            return ([0; 5], 1);
        }
        let stepped = orig - orig.signum();
        return if stepped == 0 {
            ([orig, 0, 0, 0, 0], 2)
        } else {
            ([orig, stepped, 0, 0, 0], 3)
        };
    }

    let rounded = super::ac_quant::round_ties_away(ideal) as i32;
    let abs_ideal = ideal.abs();
    if orig == 0 && rounded == 0 {
        if abs_ideal <= deadzone_cutoff {
            // `ΔD = dw * b1 * (b1 - 2*|ideal|) > 6*lambda`: zero strictly dominates +/-1.
            return ([0; 5], 1);
        }
        let same_sign = if ideal >= 0.0 { 1 } else { -1 };
        return ([0, same_sign, 0, 0, 0], 2);
    }

    if abs_ideal > 2.5 && (ideal - rounded as f32).abs() < 0.25 {
        return ([orig; 5], 1);
    }

    let mut out = [orig; 5];
    let mut len = 1usize;
    for lvl in [
        0,
        rounded,
        rounded.saturating_sub(1),
        rounded.saturating_add(1),
    ] {
        if !out[..len].contains(&lvl) {
            out[len] = lvl;
            len += 1;
        }
    }
    (out, len)
}

/// Optimize quantized AC coefficients in-place via banded backward trellis DP.
#[allow(clippy::too_many_arguments)]
pub(in crate::vardct) fn optimize(
    channel: Channel<'_>,
    covered_blocks: usize,
    distance: f32,
    lambda: f32,
    restore_penalty: f32,
    block_contexts: usize,
    price: impl Fn(usize, u32) -> f32,
    block: &mut [i32],
    scratch: &mut Scratch,
) {
    let c = channel.channel;
    let scan = channel.scan;
    let source = channel.source;
    let inv_qm = channel.inv_qm;
    let q_scaled = channel.q_scaled;

    let available = block
        .len()
        .checked_sub(covered_blocks)
        .expect("LLF positions fit in the block");
    let (win_cap, restore_len) = search_limits(covered_blocks);
    let window_len = win_cap.min(available);
    if window_len == 0 {
        return;
    }

    let search_end = covered_blocks + window_len;
    let suffix_nz = (search_end..block.len())
        .filter(|&k| block[scan[k] as usize] != 0)
        .count();

    if win_cap <= 64 && suffix_nz + window_len > SINGLE_BLOCK_MAX_NZ {
        return;
    }

    let block_ctx = channel.block_context;
    let histo_base = zd_offset(block_ctx, block_contexts);
    let log2_cov = covered_blocks.trailing_zeros() as usize;
    let zd_ctx = |rem: usize, k: usize, prev: usize| -> usize {
        histo_base + zero_density_context(rem, k, covered_blocks, log2_cov, prev)
    };

    // 1. Forward pre-pass: compute ideals, analytically pruned candidate sets, and weighted MSE.
    scratch.ensure_window(window_len);
    let base_w = channel.weight(distance);
    let dist_boost = (distance - 2.0).clamp(0.0, 1.0);
    let base_window = (24 * covered_blocks).min(64).min(available);
    let inv_base_w = 1.0 / base_window.max(1) as f32;
    let unit_bias = adjust_quant_bias(1, c);
    let half_unit_bias = 0.5 * unit_bias;
    // Conservative division-free block-level Lagrangian deadzone bound (`dw >= base_w`).
    let deadzone_cutoff = if base_w > 0.0 {
        (half_unit_bias - 3.0 * lambda.max(0.0) / (base_w * unit_bias)).max(0.0)
    } else {
        0.0
    };

    for pos in 0..window_len {
        let idx = scan[covered_blocks + pos] as usize;
        let orig = block[idx];
        let ideal = source[idx] * inv_qm[idx] * q_scaled;
        let t = 1.0 - (pos.min(base_window) as f32) * inv_base_w;
        let dw = base_w * (t * t).mul_add(dist_boost, 1.0);

        let (cands, len) = build_candidates(ideal, orig, pos < restore_len, deadzone_cutoff);
        scratch.scan_idx[pos] = idx as u16;
        scratch.orig_nz[pos] = u8::from(orig != 0);
        scratch.cands[pos] = cands;
        scratch.cand_len[pos] = len as u8;

        let dists = &mut scratch.cand_dist[pos];
        if len == 1 && cands[0] == 0 {
            dists[0] = dw * ideal * ideal;
        } else {
            for m in 0..len {
                let err = ideal - adjust_quant_bias(cands[m], c);
                dists[m] = dw * err * err;
            }
        }
    }

    // 2. Trailing-zero truncation: when the suffix has no nonzeros, trailing positions whose
    // sole candidate is 0 add a constant distortion to every path and never affect choices.
    let mut active_len = window_len;
    if suffix_nz == 0 {
        while active_len > 0
            && scratch.cand_len[active_len - 1] == 1
            && scratch.cands[active_len - 1][0] == 0
        {
            active_len -= 1;
        }
        if active_len == 0 {
            return;
        }
    }

    // 3. Price fixed suffix (beyond `search_end`) for both entry `prev` states.
    let mut suffix_cost = [0.0f32; 2];
    if suffix_nz > 0 {
        for (init_prev, out) in suffix_cost.iter_mut().enumerate() {
            let mut rem = suffix_nz;
            let mut prev = init_prev;
            let mut k = search_end;
            let mut acc = 0.0f32;
            while k < block.len() && rem > 0 {
                let coef = block[scan[k] as usize];
                acc = lambda.mul_add(price(zd_ctx(rem, k, prev), pack_signed(coef)), acc);
                let nz = usize::from(coef != 0);
                prev = nz;
                rem -= nz;
                k += 1;
            }
            *out = acc;
        }
    }

    // 4. Banded backward trellis DP over `0..active_len` using stack ping-pong rows.
    let max_nz = suffix_nz + active_len;
    let mut next_buf = [f32::INFINITY; DP_ROW_WIDTH];
    let mut curr_buf = [f32::INFINITY; DP_ROW_WIDTH];
    next_buf[0] = suffix_cost[0];
    next_buf[1] = suffix_cost[1];
    let mut next_lo = suffix_nz;
    let mut next_hi = suffix_nz;
    let mut orig_after_nz = 0usize;

    let price_pair =
        |ctx0: usize, val: u32| -> [f32; 2] { [price(ctx0, val), price(ctx0 + 1, val)] };

    for pos in (0..active_len).rev() {
        let k = covered_blocks + pos;
        let len = usize::from(scratch.cand_len[pos]);
        let cands = scratch.cands[pos];
        let dists = scratch.cand_dist[pos];
        let is_orig_zero = scratch.orig_nz[pos] == 0;

        let after_count = active_len - 1 - pos;
        let band_lo = suffix_nz + orig_after_nz.saturating_sub(NZ_BAND_RADIUS);
        let band_hi = suffix_nz + (orig_after_nz + NZ_BAND_RADIUS).min(after_count);
        let row_offset = pos * DP_ROW_WIDTH;

        if len == 1 {
            let lvl = cands[0];
            let is_nz = usize::from(lvl != 0);
            if is_nz == 0 && next_lo == 0 && next_hi == 0 && band_lo == 0 {
                let tail = next_buf[0];
                let cost = if tail.is_finite() {
                    dists[0] + tail
                } else {
                    f32::INFINITY
                };
                next_buf[0] = cost;
                next_buf[1] = cost;
                if cost.is_finite() {
                    scratch.choices[row_offset] = 0;
                    scratch.choices[row_offset + 1] = 0;
                }
                orig_after_nz += usize::from(!is_orig_zero);
                continue;
            }

            let src_lo = band_lo.max(next_lo);
            let src_hi = band_hi.min(next_hi).min(max_nz.saturating_sub(is_nz));
            if src_lo > src_hi || src_lo + is_nz > max_nz {
                return;
            }
            let cur_lo = src_lo + is_nz;
            let cur_hi = src_hi + is_nz;
            let packed = pack_signed(lvl);
            let rate = if is_orig_zero && is_nz != 0 {
                lambda * restore_penalty
            } else {
                lambda
            };

            curr_buf[..(cur_hi - cur_lo + 1) * 2].fill(f32::INFINITY);
            let mut cached_ctx = usize::MAX;
            let mut local = [0.0f32; 2];

            for next_rem in src_lo..=src_hi {
                let tail = next_buf[(next_rem - next_lo) * 2 + is_nz];
                if !tail.is_finite() {
                    continue;
                }
                let rem = next_rem + is_nz;
                let ctx0 = if rem == 0 {
                    usize::MAX - 1
                } else {
                    zd_ctx(rem, k, 0)
                };
                if ctx0 != cached_ctx {
                    cached_ctx = ctx0;
                    local = if rem == 0 {
                        [dists[0], dists[0]]
                    } else {
                        let b = price_pair(ctx0, packed);
                        [rate.mul_add(b[0], dists[0]), rate.mul_add(b[1], dists[0])]
                    };
                }
                let dst = (rem - cur_lo) * 2;
                let choice_dst = row_offset + (rem - band_lo) * 2;
                for prev in 0..2 {
                    let cost = local[prev] + tail;
                    if cost.is_finite() {
                        curr_buf[dst + prev] = cost;
                        scratch.choices[choice_dst + prev] = 0;
                    }
                }
            }
            core::mem::swap(&mut curr_buf, &mut next_buf);
            next_lo = cur_lo;
            next_hi = cur_hi;
            orig_after_nz += usize::from(!is_orig_zero);
            continue;
        }

        // General multi-candidate transition (`2 <= len <= 5`).
        let src_lo = band_lo.max(next_lo);
        let src_hi = band_hi.min(next_hi);
        let zero_pos = cands[..len].iter().position(|&v| v == 0);
        let cur_lo = if zero_pos.is_some() {
            src_lo
        } else {
            src_lo + 1
        };
        let cur_hi = (src_hi + 1).min(max_nz);
        if src_lo > src_hi || cur_lo > cur_hi {
            return;
        }

        let mut packed = [0u32; 5];
        let mut rates = [lambda; 5];
        for m in 0..len {
            packed[m] = pack_signed(cands[m]);
            if is_orig_zero && cands[m] != 0 {
                rates[m] = lambda * restore_penalty;
            }
        }

        let mut cached_ctx = usize::MAX;
        let mut zero_local = [f32::INFINITY; 2];
        let mut best_nz_local = [f32::INFINITY; 2];
        let mut best_nz_choice = [0u8; 2];

        for rem in cur_lo..=cur_hi {
            let zero_tail = if zero_pos.is_some() && rem >= src_lo && rem <= src_hi {
                next_buf[(rem - next_lo) * 2]
            } else {
                f32::INFINITY
            };
            let nz_tail = if rem > src_lo && rem - 1 <= src_hi {
                next_buf[(rem - 1 - next_lo) * 2 + 1]
            } else {
                f32::INFINITY
            };
            let dst = (rem - cur_lo) * 2;
            if !zero_tail.is_finite() && !nz_tail.is_finite() {
                curr_buf[dst] = f32::INFINITY;
                curr_buf[dst + 1] = f32::INFINITY;
                continue;
            }

            let ctx0 = if rem == 0 {
                usize::MAX - 1
            } else {
                zd_ctx(rem, k, 0)
            };
            if ctx0 != cached_ctx {
                cached_ctx = ctx0;
                zero_local = [f32::INFINITY; 2];
                best_nz_local = [f32::INFINITY; 2];
                best_nz_choice = [0u8; 2];
                for m in 0..len {
                    let lvl = cands[m];
                    let d = dists[m];
                    let costs = if rem == 0 {
                        [d, d]
                    } else {
                        let b = price_pair(ctx0, packed[m]);
                        let r = rates[m];
                        [r.mul_add(b[0], d), r.mul_add(b[1], d)]
                    };
                    if lvl == 0 {
                        zero_local = costs;
                    } else {
                        for prev in 0..2 {
                            if costs[prev] < best_nz_local[prev] {
                                best_nz_local[prev] = costs[prev];
                                best_nz_choice[prev] = m as u8;
                            }
                        }
                    }
                }
            }

            let choice_dst = row_offset + (rem - band_lo) * 2;
            for prev in 0..2 {
                let mut best_cost = if nz_tail.is_finite() {
                    best_nz_local[prev] + nz_tail
                } else {
                    f32::INFINITY
                };
                let mut best_ch = best_nz_choice[prev];

                if let Some(zp) = zero_pos
                    && zero_tail.is_finite()
                {
                    let z_cost = zero_local[prev] + zero_tail;
                    if z_cost < best_cost {
                        best_cost = z_cost;
                        best_ch = zp as u8;
                    }
                }

                curr_buf[dst + prev] = best_cost;
                if best_cost.is_finite() {
                    scratch.choices[choice_dst + prev] = best_ch;
                }
            }
        }

        core::mem::swap(&mut curr_buf, &mut next_buf);
        next_lo = cur_lo;
        next_hi = cur_hi;
        orig_after_nz += usize::from(!is_orig_zero);
    }

    // 5. Add nonzero-count token cost and select the globally optimal total count.
    let nzero_ctx = nz_context(channel.predicted, block_ctx, block_contexts);
    let low_nz_thresh = block.len() / 16;
    let mut best_rem = 0usize;
    let mut best_total = f32::INFINITY;
    for rem in next_lo..=next_hi {
        let init_prev = usize::from(rem <= low_nz_thresh);
        let tail = next_buf[(rem - next_lo) * 2 + init_prev];
        if !tail.is_finite() {
            continue;
        }
        let total = lambda.mul_add(price(nzero_ctx, rem as u32), tail);
        if total < best_total {
            best_total = total;
            best_rem = rem;
        }
    }
    if !best_total.is_finite() {
        return;
    }

    // 6. Direct backtracking from precomputed scratch candidates (no ideal recomputation).
    let mut rem = best_rem;
    let mut prev = usize::from(rem <= low_nz_thresh);
    let mut orig_rem = orig_after_nz;
    for pos in 0..active_len {
        orig_rem -= usize::from(scratch.orig_nz[pos]);
        let row_lo = suffix_nz + orig_rem.saturating_sub(NZ_BAND_RADIUS);
        let ch = usize::from(scratch.choices[pos * DP_ROW_WIDTH + (rem - row_lo) * 2 + prev]);
        debug_assert!(ch < usize::from(scratch.cand_len[pos]));
        let level = scratch.cands[pos][ch];
        block[usize::from(scratch.scan_idx[pos])] = level;
        let nz = usize::from(level != 0);
        rem -= nz;
        prev = nz;
    }
}

/// Rate-distortion Lagrangian multiplier scaled by local quantizer ratio and visibility.
#[inline]
pub(in crate::vardct) fn rate_lambda(quant: u8, threshold: u32, visible: f32) -> f32 {
    const BASE_LAMBDA: f32 = 0.080_867_17 * 0.375;
    let q_ratio = (f32::from(quant) / threshold.max(1) as f32).clamp(0.5, 2.0);
    BASE_LAMBDA * q_ratio / visible
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_deadzone_prunes_below_half_unit_bias_and_keeps_same_sign_above() {
        let half_y = 0.5 * adjust_quant_bias(1, 1);
        let (c_lo, len_lo) = build_candidates(half_y * 0.9, 0, true, half_y);
        assert_eq!(len_lo, 1);
        assert_eq!(c_lo[0], 0);

        let (c_pos, len_pos) = build_candidates(half_y + 0.02, 0, true, half_y);
        assert_eq!(&c_pos[..len_pos], &[0, 1]);

        let (c_neg, len_neg) = build_candidates(-(half_y + 0.02), 0, true, half_y);
        assert_eq!(&c_neg[..len_neg], &[0, -1]);
    }

    #[test]
    fn restore_penalty_generation_table_distinguishes_palette_vs_photo() {
        let mut scratch = Scratch::default();
        let flat = vec![0.5f32; 64];
        assert_eq!(
            scratch.restore_penalty([&flat, &flat, &flat], 8, 0..8, 0..8, 1),
            2.0
        );
        let ramp: Vec<f32> = (0..64).map(|i| i as f32 / 64.0).collect();
        assert_eq!(
            scratch.restore_penalty([&ramp, &flat, &flat], 8, 0..8, 0..8, 1),
            1.0
        );
        // Re-running flat immediately verifies O(1) generation stamp cleared prior keys.
        assert_eq!(
            scratch.restore_penalty([&flat, &flat, &flat], 8, 0..8, 0..8, 1),
            2.0
        );
        // Growing table capacity (blocks=1 -> blocks=4) must not resurrect stale epoch entries.
        let flat16 = vec![0.5f32; 256];
        let ramp16: Vec<f32> = (0..256).map(|i| i as f32 / 256.0).collect();
        assert_eq!(
            scratch.restore_penalty([&ramp16, &flat16, &flat16], 16, 0..16, 0..16, 4),
            1.0
        );
        assert_eq!(
            scratch.restore_penalty([&flat16, &flat16, &flat16], 16, 0..16, 0..16, 4),
            2.0
        );
    }
}
