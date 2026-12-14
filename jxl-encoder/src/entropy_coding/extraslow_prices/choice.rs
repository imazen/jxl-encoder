// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! ISO/IEC 18181-1 §7.2 ANS vs Huffman prefix-code cost comparison for frozen AC prices.
//!
//! Compares exact Huffman length-15 code cost against serialized ANS distribution
//! cost (uniform, degenerate 0/1/2-symbol, full-precision, and coarse precision-shifted
//! distributions) using stack-only buffers and zero per-histogram heap allocations.

use super::super::encode_huffman::{create_huffman_tree, store_huffman_tree};
use super::log2::f_log2;
use super::{Population, normalize_price_counts};
use crate::bit_writer::BitWriter;
use crate::error::{Result, check_stop};
use alloc::vec;
use alloc::vec::Vec;

const ALPHABET_CAP: usize = 128;
const ANS_LOG_SUM: u32 = 12;
const ANS_SUM: u32 = 1 << ANS_LOG_SUM;

/// ISO/IEC 18181-1 Table C.2 static prefix bit-lengths for quantized ANS count widths `0..=12`
/// plus index `13` for the run-length repeat marker (`>= 5` consecutive identical entries).
const WIDTH_CODE_BITS: [u8; 14] = [5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 6, 7, 7];
const RLE_THRESHOLD: usize = 5;

#[inline]
const fn u32_bit_width(v: u32) -> u32 {
    u32::BITS - v.leading_zeros()
}

/// Bit count of ISO/IEC 18181-1 `U8()` variable-length integer encoding (`0..=255`).
#[inline]
const fn varlen_u8_bits(v: usize) -> usize {
    if v == 0 {
        1
    } else {
        // 1 flag bit + 3 exponent bits + floor(log2(v)) mantissa bits.
        4 + (usize::BITS - 1 - v.leading_zeros()) as usize
    }
}

/// Mantissa precision bits retained for a count of bit-length `log + 1` at `shift`.
#[inline]
const fn mantissa_precision(log_count: u32, shift: u32) -> u32 {
    let half_gap = (ANS_LOG_SUM - log_count) >> 1;
    let raw = shift.saturating_sub(half_gap);
    if raw < log_count { raw } else { log_count }
}

/// Quantization granularity `1 << step_log` for `count` at `shift` (`0..=12`).
#[inline]
const fn quantization_step_log(count: u16, shift: u32) -> u32 {
    if count == 0 {
        0
    } else {
        let log_count = u32_bit_width(count as u32) - 1;
        log_count - mantissa_precision(log_count, shift)
    }
}

/// Round `count` down onto the representable grid for `shift`.
#[inline]
const fn snap_to_grid(count: u16, shift: u32) -> u16 {
    let drop_bits = quantization_step_log(count, shift);
    count & !((1u16 << drop_bits) - 1)
}

/// Next strictly larger representable frequency above `cur` (up to `ANS_SUM - 1`), if any.
#[inline]
const fn next_grid_up(cur: u16, shift: u32) -> Option<u16> {
    if cur >= (ANS_SUM - 1) as u16 {
        return None;
    }
    if cur == 0 {
        return Some(1);
    }
    let step = 1u16 << quantization_step_log(cur, shift);
    let cand = cur.saturating_add(step);
    if cand < ANS_SUM as u16 {
        Some(cand)
    } else {
        None
    }
}

/// Next strictly smaller representable frequency below `cur` (down to `1`), if any.
#[inline]
const fn next_grid_down(cur: u16, shift: u32) -> Option<u16> {
    if cur <= 1 {
        return None;
    }
    let below = cur - 1;
    let snapped = snap_to_grid(below, shift);
    if snapped >= 1 { Some(snapped) } else { None }
}

/// ANS data bits `sum_i counts[i] * (12 - log2(freqs[i]))`.
fn ans_payload_bits(
    counts: &[u32; ALPHABET_CAP],
    freqs: &[u16; ALPHABET_CAP],
    alpha: usize,
) -> f64 {
    let mut bits = 0.0f64;
    for i in 0..alpha {
        let c = counts[i];
        if c != 0 {
            let f = f64::from(freqs[i].max(1));
            bits = f64::from(c).mul_add(f64::from(ANS_LOG_SUM) - f_log2(f), bits);
        }
    }
    bits
}

/// Exact ISO/IEC 18181-1 ANS histogram header size in bits for a general (`>= 3` symbols)
/// precision-`shift` table with dominant symbol `omit_pos`.
fn general_ans_header_bits(
    freqs: &[u16; ALPHABET_CAP],
    alpha: usize,
    omit_pos: usize,
    shift: u32,
) -> usize {
    // 2 flag bits (non-small, non-flat) + method code `shift + 1` in 1..=12.
    let method = shift + 1;
    let method_log = u32_bit_width(method) - 1;
    let max_log = u32_bit_width(ANS_LOG_SUM + 1) - 1; // 3
    let method_bits = 2 * method_log as usize + usize::from(method_log != max_log);

    let mut header = 2 + method_bits + varlen_u8_bits(alpha - 3);

    // Omitted symbol width must exceed all earlier widths and be >= all later widths (min 10).
    let mut omit_width = 10u32;
    for (i, &f) in freqs[..alpha].iter().enumerate() {
        if i != omit_pos && f > 0 {
            let w = u32_bit_width(f as u32);
            omit_width = omit_width.max(w + u32::from(i < omit_pos));
        }
    }
    header += usize::from(WIDTH_CODE_BITS[omit_width as usize]);

    // Walk segments before and after `omit_pos` (RLE runs cannot span `omit_pos`).
    let mut add_segment = |range: core::ops::Range<usize>| {
        let mut idx = range.start;
        while idx < range.end {
            let f = freqs[idx];
            let mut run = 1usize;
            while idx + run < range.end && freqs[idx + run] == f {
                run += 1;
            }
            let w = u32_bit_width(f as u32);
            let width_bits = usize::from(WIDTH_CODE_BITS[w as usize]);
            let mant_bits = if w > 1 && shift > 0 {
                mantissa_precision(w - 1, shift) as usize
            } else {
                0
            };
            if run >= RLE_THRESHOLD {
                // One coded entry + RLE marker + varlen run excess + one mantissa.
                header += width_bits
                    + usize::from(WIDTH_CODE_BITS[ANS_LOG_SUM as usize + 1])
                    + varlen_u8_bits(run - RLE_THRESHOLD)
                    + mant_bits;
            } else {
                header += run * (width_bits + mant_bits);
            }
            idx += run;
        }
    };

    add_segment(0..omit_pos);
    add_segment((omit_pos + 1)..alpha);
    header
}

/// Quantize `counts[..alpha]` to a valid ANS table at precision `shift` (`0..=11`)
/// using zero heap allocations, then return total (payload + header) bits if feasible.
fn try_shifted_ans_cost(
    counts: &[u32; ALPHABET_CAP],
    alpha: usize,
    total: u64,
    shift: u32,
) -> Option<f64> {
    let mut freqs = [0u16; ALPHABET_CAP];
    let mut omit_pos = 0usize;
    let mut max_count = 0u32;
    let scale = f64::from(ANS_SUM) / total as f64;
    let mut other_sum = 0i32;

    for i in 0..alpha {
        let c = counts[i];
        if c > max_count {
            max_count = c;
            omit_pos = i;
        }
        if c == 0 {
            continue;
        }
        let approx = (f64::from(c) * scale)
            .round()
            .clamp(1.0, (ANS_SUM - 1) as f64) as u16;
        let snapped = snap_to_grid(approx, shift).max(1);
        freqs[i] = snapped;
        other_sum += i32::from(snapped);
    }
    other_sum -= i32::from(freqs[omit_pos]);
    let mut rest = ANS_SUM as i32 - other_sum;

    // Collect adjustable non-omitted active bins on the stack.
    let mut active = [0u8; ALPHABET_CAP];
    let mut active_len = 0usize;
    for (i, &c) in counts.iter().enumerate().take(alpha) {
        if i != omit_pos && c != 0 {
            active[active_len] = i as u8;
            active_len += 1;
        }
    }

    // Phase 1: if initial snapping over-allocated (`rest <= 0`), step down bins with
    // smallest log-likelihood penalty per unit until the omitted bin has `rest >= 1`.
    while rest <= 0 {
        let mut best_pen = f64::INFINITY;
        let mut best_step: Option<(usize, u16, i32)> = None;
        for &idx_u8 in &active[..active_len] {
            let idx = usize::from(idx_u8);
            let cur = freqs[idx];
            if let Some(down) = next_grid_down(cur, shift) {
                let delta = i32::from(cur - down);
                let pen = f64::from(counts[idx])
                    * (f_log2(f64::from(cur)) - f_log2(f64::from(down)))
                    / f64::from(delta);
                if pen < best_pen {
                    best_pen = pen;
                    best_step = Some((idx, down, rest + delta));
                }
            }
        }
        let (idx, new_f, new_rest) = best_step?;
        freqs[idx] = new_f;
        rest = new_rest;
    }

    // Phase 2: coordinate ascent on log-likelihood `sum c_i * log2(f_i)` along the
    // representable grid while keeping `1 <= rest < ANS_SUM`.
    for _ in 0..256 {
        let mut best_gain = 0.0f64;
        let mut best_move: Option<(usize, u16, i32)> = None;
        let omit_c = f64::from(max_count);
        let omit_log = if rest < ANS_SUM as i32 {
            f_log2(f64::from(rest))
        } else {
            0.0
        };

        for &idx_u8 in &active[..active_len] {
            let idx = usize::from(idx_u8);
            let cur = freqs[idx];
            let cur_log = f_log2(f64::from(cur));
            let c = f64::from(counts[idx]);

            // Try stepping up (consumes `delta` from `rest`).
            if let Some(up) = next_grid_up(cur, shift) {
                let delta = i32::from(up - cur);
                let new_rest = rest - delta;
                if new_rest >= 1 && new_rest < ANS_SUM as i32 {
                    let gain = if rest >= ANS_SUM as i32 {
                        c * (f_log2(f64::from(up)) - cur_log)
                    } else {
                        c * (f_log2(f64::from(up)) - cur_log)
                            + omit_c * (f_log2(f64::from(new_rest)) - omit_log)
                    };
                    let gain_per_unit = gain / f64::from(delta);
                    if gain_per_unit > best_gain {
                        best_gain = gain_per_unit;
                        best_move = Some((idx, up, new_rest));
                    }
                }
            }

            // Try stepping down (returns `delta` to `rest`).
            if let Some(down) = next_grid_down(cur, shift) {
                let delta = i32::from(cur - down);
                let new_rest = rest + delta;
                if new_rest >= 1 && new_rest < ANS_SUM as i32 && rest < ANS_SUM as i32 {
                    let gain = c * (f_log2(f64::from(down)) - cur_log)
                        + omit_c * (f_log2(f64::from(new_rest)) - omit_log);
                    let gain_per_unit = gain / f64::from(delta);
                    if gain_per_unit > best_gain {
                        best_gain = gain_per_unit;
                        best_move = Some((idx, down, new_rest));
                    }
                }
            }
        }

        if let Some((idx, new_f, new_rest)) = best_move {
            freqs[idx] = new_f;
            rest = new_rest;
        } else {
            break;
        }
    }

    if !(1..ANS_SUM as i32).contains(&rest) {
        return None;
    }
    freqs[omit_pos] = rest as u16;
    // ISO/IEC 18181-1 allows omitting an earlier bin with weight >= 2048 if present.
    for (i, &f) in freqs[..omit_pos].iter().enumerate() {
        if f >= (ANS_SUM / 2) as u16 {
            omit_pos = i;
            break;
        }
    }
    let header = general_ans_header_bits(&freqs, alpha, omit_pos, shift) as f64;
    Some(ans_payload_bits(counts, &freqs, alpha) + header)
}

/// Minimum serialized ANS cost (payload + ISO/IEC 18181-1 table header) for one histogram.
fn best_ans_bits(counts: &[u32; ALPHABET_CAP]) -> f64 {
    let alpha = counts.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
    if alpha == 0 {
        return 3.0;
    }

    let mut total = 0u64;
    let mut nonzero_count = 0usize;
    let mut first_sym = 0usize;
    let mut second_sym = 0usize;
    for (i, &c) in counts[..alpha].iter().enumerate() {
        if c != 0 {
            if nonzero_count == 0 {
                first_sym = i;
            } else if nonzero_count == 1 {
                second_sym = i;
            }
            nonzero_count += 1;
            total += u64::from(c);
        }
    }

    // 1. Single-symbol small tree: 2 flag bits + varlen symbol, 0 payload bits.
    if nonzero_count == 1 {
        return (2 + varlen_u8_bits(first_sym)) as f64;
    }

    // 2. Flat (uniform) distribution over `0..alpha`.
    let base = (ANS_SUM as usize / alpha) as u16;
    let rem = ANS_SUM as usize % alpha;
    let mut flat_freqs = [0u16; ALPHABET_CAP];
    for (i, slot) in flat_freqs[..alpha].iter_mut().enumerate() {
        *slot = base + u16::from(i < rem);
    }
    let flat_header = (2 + varlen_u8_bits(alpha - 1)) as f64;
    let mut best = ans_payload_bits(counts, &flat_freqs, alpha) + flat_header;

    // 3. Two-symbol small tree: exact normalized 12-bit split.
    if nonzero_count == 2 {
        let precise = normalize_price_counts(counts);
        let small_header =
            (2 + varlen_u8_bits(first_sym) + varlen_u8_bits(second_sym) + ANS_LOG_SUM as usize)
                as f64;
        let cost = ans_payload_bits(counts, &precise, alpha) + small_header;
        return best.min(cost);
    }

    // 4. Full-precision ANS table (method 12, shift = 11).
    let precise = normalize_price_counts(counts);
    let max_freq = precise[..alpha].iter().copied().max().unwrap_or(0);
    let omit_pos = precise[..alpha]
        .iter()
        .position(|&f| f == max_freq)
        .unwrap_or(0);
    let precise_header = general_ans_header_bits(&precise, alpha, omit_pos, ANS_LOG_SUM - 1) as f64;
    best = best.min(ans_payload_bits(counts, &precise, alpha) + precise_header);

    // 5. Coarse precision probes (`shift = 0` power-of-two counts, `shift = 6` half precision).
    for shift in [0u32, ANS_LOG_SUM / 2] {
        if let Some(cost) = try_shifted_ans_cost(counts, alpha, total, shift) {
            best = best.min(cost);
        }
    }
    best
}

/// Exact ISO/IEC 18181-1 Huffman prefix code cost (data + alphabet length + tree header).
fn exact_prefix_bits(
    counts: &[u32; ALPHABET_CAP],
    depth: &[u8; ALPHABET_CAP],
    scratch: &mut BitWriter,
) -> f64 {
    let mut used = 0usize;
    let mut alpha = 1usize;
    let mut huff_data = 0.0f64;
    for (i, (&c, &d)) in counts.iter().zip(depth.iter()).enumerate() {
        if d != 0 {
            used += 1;
            alpha = i + 1;
            huff_data = f64::from(c).mul_add(f64::from(d), huff_data);
        }
    }
    // `create_huffman_tree` sets a sentinel depth of 1 for singleton histograms,
    // which ISO/IEC 18181-1 codes as a zero-data-bit simple prefix tree.
    if used <= 1 {
        huff_data = 0.0;
    }

    // Alphabet size header: WriteVarLenUint16(alpha - 1).
    let n = alpha - 1;
    let alpha_bits = if n == 0 {
        1usize
    } else {
        5 + (usize::BITS - 1 - n.leading_zeros()) as usize
    };
    let max_bits = if alpha <= 1 {
        0usize
    } else {
        (usize::BITS - (alpha - 1).leading_zeros()) as usize
    };
    let tree_bits = match used {
        0 | 1 => 4 + max_bits,
        2 => 4 + 2 * max_bits,
        3 => 4 + 3 * max_bits,
        4 => 4 + 4 * max_bits + 1,
        _ => {
            let before = scratch.bits_written();
            if store_huffman_tree(depth, alpha, scratch).is_ok() {
                scratch.bits_written() - before
            } else {
                used * 4 + 8
            }
        }
    };
    huff_data + (alpha_bits + tree_bits) as f64
}

/// Compare Huffman prefix coding against ANS across all clustered histograms.
/// Returns per-cluster Huffman bit lengths if prefix coding is cheaper or equal.
pub(super) fn prefix_depths_if_cheaper(
    populations: &[Population],
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<Vec<[u8; ALPHABET_CAP]>>> {
    let mut depths = vec![[0u8; ALPHABET_CAP]; populations.len()];
    let mut scratch = BitWriter::with_capacity(ALPHABET_CAP * 2);
    // Stream-level flag overhead: 1 bit for `use_prefix_code = 1` vs 3 bits for ANS (`0` + 2-bit log_alpha).
    let mut prefix_total = 1.0f64;
    let mut ans_total = 3.0f64;

    for (pop, depth) in populations.iter().zip(&mut depths) {
        check_stop(stop)?;
        create_huffman_tree(&pop.counts, ALPHABET_CAP, 15, depth);
        prefix_total += exact_prefix_bits(&pop.counts, depth, &mut scratch);
        ans_total += best_ans_bits(&pop.counts);
    }

    Ok((prefix_total <= ans_total).then_some(depths))
}
