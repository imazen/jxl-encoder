// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Custom coefficient ordering for AC coefficients.
//!
//! Reorders AC coefficients per-strategy-type so frequently-zero positions
//! appear last. The encoder stops writing at the last non-zero, so pushing
//! zeros to the end saves bits.
//!
//! The permutation is encoded as Lehmer codes in the HF global section,
//! using a separate 8-context entropy code.

use super::ac_group::ac_strategy_info;
use super::ac_strategy::AcStrategyMap;
use super::common::{BLOCK_DIM, DCT_BLOCK_SIZE, ceil_log2_nonzero, floor_log2_nonzero};
use crate::bit_writer::BitWriter;
use crate::entropy_coding::encode::{
    UintConfigMethod, build_entropy_code_ans_with_options, write_entropy_code_ans, write_tokens_ans,
};
use crate::entropy_coding::token::Token;
use crate::error::Result;

/// Number of order buckets used by our encoder.
/// Bucket 0 = DCT8, Bucket 2 = DCT16x16, Bucket 3 = DCT32x32, Bucket 4 = DCT8x16/DCT16x8.
/// Total 13 buckets exist in the spec.
pub const NUM_ORDER_BUCKETS: usize = 13;

/// Number of contexts for permutation entropy coding.
pub const NUM_PERMUTATION_CONTEXTS: usize = 8;

/// Strategy code to order bucket mapping.
/// Matches libjxl's kStrategyOrder for the strategies we support.
pub const STRATEGY_TO_BUCKET: [u8; 27] = [
    0, 1, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 1, 1, 1, 1, 1, 1, 7, 8, 8, 9, 10, 10, 11, 12, 12,
];

/// Get the order bucket for a raw strategy code.
#[inline]
pub fn strategy_bucket(raw_strategy: u8) -> u8 {
    STRATEGY_TO_BUCKET[raw_strategy as usize]
}

/// Generate the natural (zig-zag) coefficient order for a transform with
/// cx x cy covered blocks. Matches jxl-rs `natural_coeff_order`.
///
/// The natural order is a zig-zag scan of the coefficient grid, where
/// CoefficientLayout ensures cx >= cy (transpose if needed).
pub fn natural_coeff_order(cx: usize, cy: usize) -> Vec<u32> {
    // CoefficientLayout: ensure cx >= cy
    let (cx, cy) = if cx >= cy { (cx, cy) } else { (cy, cx) };

    let xsize = cx * 8;
    let total = cx * cy * DCT_BLOCK_SIZE;

    // xs = cx/cy ratio, for skipping rows in rectangular transforms
    let xs = cx / cy;
    let xsm = xs - 1;
    let xss = if xs <= 1 {
        0
    } else {
        ceil_log2_nonzero(xs) as usize
    };

    let mut out = vec![0u32; total];

    // First half of the block (upper-left triangle + main diagonal)
    let mut cur = cx * cy; // skip LLF positions
    for i in 0..xsize {
        for j in 0..=i {
            let (x, mut y) = if i % 2 != 0 { (i - j, j) } else { (j, i - j) };
            if (y & xsm) != 0 {
                continue;
            }
            y >>= xss;

            let val = if x < cx && y < cy {
                y * cx + x
            } else {
                let v = cur;
                cur += 1;
                v
            };

            if val < total {
                out[val] = (y * xsize + x) as u32;
            }
        }
    }

    // Second half (lower-right triangle)
    for ir in 1..xsize {
        let ip = xsize - ir;
        let i = ip - 1;
        for j in 0..=i {
            let (x, mut y) = if i % 2 != 0 {
                (xsize - 1 - j, xsize - 1 - (i - j))
            } else {
                (xsize - 1 - (i - j), xsize - 1 - j)
            };
            if (y & xsm) != 0 {
                continue;
            }
            y >>= xss;

            if cur < total {
                out[cur] = (y * xsize + x) as u32;
            }
            cur += 1;
        }
    }

    out
}

/// Generate the inverse lookup table for a natural coefficient order.
/// `lut[natural_order[i]] = i` for all i.
pub fn natural_coeff_order_lut(cx: usize, cy: usize) -> Vec<u32> {
    let order = natural_coeff_order(cx, cy);
    let mut lut = vec![0u32; order.len()];
    for (i, &pos) in order.iter().enumerate() {
        lut[pos as usize] = i as u32;
    }
    lut
}

/// Compute the context for a permutation value.
/// Uses HybridUint(0,0,0) semantics: token = 1 + floor_log2(val) for val>=1, else 0.
/// Clamped to [0, 7].
#[inline]
pub fn coeff_order_context(val: u32) -> usize {
    if val == 0 {
        0
    } else {
        ((1 + floor_log2_nonzero(val)) as usize).min(NUM_PERMUTATION_CONTEXTS - 1)
    }
}

/// Compute the Lehmer code of a permutation using a Fenwick tree.
/// O(n log n) time.
///
/// The permutation must contain unique indices in [0..n).
/// The output code[i] represents how many elements smaller than
/// permutation[i] appear after position i.
pub fn compute_lehmer_code(permutation: &[u32]) -> Vec<u32> {
    let n = permutation.len();
    let mut code = vec![0u32; n];
    let mut temp = vec![0u32; n + 1];

    for idx in 0..n {
        let s = permutation[idx];

        // Compute prefix sum in Fenwick tree (count of used elements <= s)
        let mut penalty = 0u32;
        let mut i = s as usize + 1;
        while i != 0 {
            penalty += temp[i];
            i &= i - 1; // clear lowest bit
        }

        debug_assert!(s >= penalty, "Lehmer code: s={} < penalty={}", s, penalty);
        code[idx] = s - penalty;

        // Update Fenwick tree: mark s as used
        i = s as usize + 1;
        while i < n + 1 {
            temp[i] += 1;
            i += i & i.wrapping_neg(); // add lowest bit
        }
    }

    code
}

/// Shared per-bucket count-grid initialization for
/// [`count_zero_coefficients`] and
/// [`count_zero_coefficients_libjxl_sampled`].
fn init_order_buckets(fallible: bool) -> Result<Vec<Vec<Vec<i64>>>> {
    let mut counts: Vec<Vec<Vec<i64>>> = (0..NUM_ORDER_BUCKETS)
        .map(|_| vec![Vec::new(); 3])
        .collect();
    // Pre-allocate for buckets we use (sized to each strategy's coeff count).
    for ch in &mut counts[0] {
        *ch = crate::budget::vec_i64_zeroed_fallible(fallible, 64)?;
    }
    for ch in &mut counts[2] {
        *ch = crate::budget::vec_i64_zeroed_fallible(fallible, 256)?;
    }
    for ch in &mut counts[3] {
        *ch = crate::budget::vec_i64_zeroed_fallible(fallible, 1024)?;
    }
    for ch in &mut counts[4] {
        *ch = crate::budget::vec_i64_zeroed_fallible(fallible, 128)?;
    }
    for ch in &mut counts[5] {
        *ch = crate::budget::vec_i64_zeroed_fallible(fallible, 256)?;
    }
    for ch in &mut counts[6] {
        *ch = crate::budget::vec_i64_zeroed_fallible(fallible, 512)?;
    }
    for ch in &mut counts[7] {
        *ch = crate::budget::vec_i64_zeroed_fallible(fallible, 4096)?;
    }
    for ch in &mut counts[8] {
        *ch = crate::budget::vec_i64_zeroed_fallible(fallible, 2048)?;
    }
    // Buckets 9 (DCT128x128: 16384) and 10 (DCT128x64/DCT64x128: 8192) are resized lazily
    // when encountered so frames without DCT128 pay zero extra allocation.
    Ok(counts)
}

/// libjxl `ComputeCoeffOrder` subsampled counting
/// (`enc_coeff_order.cc:74-145` in v0.12). When
/// `speed >= SpeedTier::kSquirrel` (effort <= 7) and
/// `current_used_orders == 1` (only the DCT8 bucket is customized —
/// always true at effort <= 3 where `ComputeUsedOrders` early-returns
/// `{1,1}`), libjxl counts zeros over a deterministic ~50%
/// xorshift128+ subsample of strategy anchors.
///
/// Two subtleties are replicated exactly:
///
/// 1. The RNG is consumed once per anchor block in group-major order
///    (32x32-block groups scanned row-major, anchors row-major within
///    the clipped group rect), with fixed seeds
///    `{0x94D049BB133111EB, 0xBF58476D1CE4E5B9}` and threshold
///    `(u64::MAX >> 32) * 0.5`.
/// 2. `ac_offset` — the read cursor into the group's coefficient array —
///    advances ONLY on sampled anchors (`ac_offset += size` sits after
///    the `use_sample` early-continue). The n-th sampled anchor therefore
///    reads the coefficients of the n-th anchor *in group scan order*,
///    not its own; for uniform-DCT8 groups this counts exactly the first
///    N anchors' coefficient blocks, where N is the RNG-decided sample
///    count.
///
/// Returns `None` when the subsample does not apply (effort > 7, or a
/// customizable non-DCT8 bucket is present at effort > 3); the caller
/// then falls back to full counting.
pub fn count_zero_coefficients_libjxl_sampled(
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    ysize_blocks: usize,
    effort: u8,
) -> Option<Vec<Vec<Vec<i64>>>> {
    // speed_tier = 10 - effort; speed >= kSquirrel(3) <=> effort <= 7.
    if effort > 7 {
        return None;
    }
    // current_used_orders == ComputeUsedOrders' ret_customize: forced to
    // 1 at effort <= 3 (tier >= kFalcon); otherwise the OR of (1 << ord)
    // over strategy buckets ord <= 6 present in the map.
    if effort > 3 {
        let mut ret_customize = 0u32;
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                if !ac_strategy.is_first(bx, by) {
                    continue;
                }
                let ord = strategy_bucket(ac_strategy.strategy_code(bx, by)) as u32;
                if ord <= 6 {
                    ret_customize |= 1 << ord;
                }
            }
        }
        if ret_customize != 1 {
            return None;
        }
    }

    // threshold = (u64::MAX >> 32) * 0.5 truncated = 2147483647.
    const THRESHOLD: u64 = 2_147_483_647;
    let mut s = [0x94D0_49BB_1331_11EBu64, 0xBF58_476D_1CE4_E5B9u64];
    let mut use_sample = || {
        let s1 = s[0];
        let s0 = s[1];
        let bits = s1.wrapping_add(s0);
        s[0] = s0;
        let s1 = s1 ^ (s1 << 23);
        s[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
        (bits >> 32) <= THRESHOLD
    };

    const GROUP_DIM_BLOCKS: usize = 32;
    let xsize_groups = xsize_blocks.div_ceil(GROUP_DIM_BLOCKS);
    let ysize_groups = ysize_blocks.div_ceil(GROUP_DIM_BLOCKS);
    let mut counts = init_order_buckets(false).ok()?;

    for gy in 0..ysize_groups {
        for gx in 0..xsize_groups {
            let x0 = gx * GROUP_DIM_BLOCKS;
            let y0 = gy * GROUP_DIM_BLOCKS;
            let xs = (xsize_blocks - x0).min(GROUP_DIM_BLOCKS);
            let ys = (ysize_blocks - y0).min(GROUP_DIM_BLOCKS);

            // Anchor list in group scan order + per-channel flat
            // coefficient array (libjxl's ac_image layout: anchors'
            // coefficients concatenated in virtual-raster order).
            let mut anchors: Vec<(usize, usize)> = Vec::new(); // (bucket, size)
            let mut flat: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for by in 0..ys {
                for bx in 0..xs {
                    let x = x0 + bx;
                    let y = y0 + by;
                    if !ac_strategy.is_first(x, y) {
                        continue;
                    }
                    let raw = ac_strategy.raw_strategy(x, y);
                    let bucket = strategy_bucket(ac_strategy.strategy_code(x, y)) as usize;
                    let cov_x = super::ac_strategy::COVERED_X[raw as usize];
                    let cov_y = super::ac_strategy::COVERED_Y[raw as usize];
                    let size = cov_x * cov_y * DCT_BLOCK_SIZE;
                    anchors.push((bucket, size));
                    for c in 0..3 {
                        let f = &mut flat[c];
                        if cov_x * cov_y == 1 {
                            f.extend_from_slice(&quant_ac[c][y][x]);
                        } else {
                            // Virtual-raster layout matching the
                            // tokenize path's full_block assembly
                            // (CoefficientLayout cy,cx swap).
                            let (cx, cy) = if cov_y > cov_x {
                                (cov_y, cov_x)
                            } else {
                                (cov_x, cov_y)
                            };
                            let transpose = cov_y > cov_x;
                            for vy in 0..cy * 8 {
                                for vx in 0..cx * 8 {
                                    let (pr, pc) = if transpose {
                                        (vx / 8, vy / 8)
                                    } else {
                                        (vy / 8, vx / 8)
                                    };
                                    f.push(quant_ac[c][y + pr][x + pc][(vy % 8) * 8 + (vx % 8)]);
                                }
                            }
                        }
                    }
                }
            }

            let mut ac_offset = 0usize;
            for &(bucket, size) in &anchors {
                if !use_sample() {
                    continue;
                }
                for c in 0..3 {
                    let cnt = &mut counts[bucket][c];
                    if cnt.len() < size {
                        cnt.resize(size, 0);
                    }
                    let src = &flat[c];
                    for (k, count) in cnt[..size].iter_mut().enumerate() {
                        // libjxl reads flat[ac_offset + k] — can run past
                        // the group array only if sizes mismatch anchor
                        // layout; clamp defensively (libjxl would UB).
                        if src.get(ac_offset + k).copied().unwrap_or(0) == 0 {
                            *count += 1;
                        }
                    }
                    // Ensure LLFs sort first (idempotent -1 marks).
                    let (bcx, bcy) = bucket_to_cx_cy(bucket);
                    let (lcx, lcy) = if bcx >= bcy { (bcx, bcy) } else { (bcy, bcx) };
                    for iy in 0..lcy {
                        for ix in 0..lcx {
                            cnt[iy * lcx * 8 + ix] = -1;
                        }
                    }
                }
                ac_offset += size;
            }
        }
    }
    Some(counts)
}

/// Count zero coefficients per position for each (bucket, channel)
/// combination.
///
/// Returns a map: `zero_counts[bucket][channel][position] = count`.
/// LLF positions get count = -1 to ensure they sort first.
///
/// `fallible` selects the allocation policy for the (small, transient,
/// content-independent) per-band scratch buckets — see
/// [`crate::budget::vec_i64_zeroed_fallible`]. `false` (the default
/// call shape) is byte-and-behaviour-identical to the pre-fallible
/// code; `true` returns [`crate::error::Error::OutOfMemory`] instead of
/// aborting the process when the allocator is genuinely starved (issue
/// found via the 2026-08-25 fleetbench `encoder_panic` investigation —
/// this function's small scratch buckets were the allocation that
/// happened to fail under artificial memory pressure; the fix here does
/// not change how much memory is used, only what happens when an
/// allocation cannot be satisfied).
pub fn count_zero_coefficients(
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    ac_strategy: &AcStrategyMap,
    xsize_blocks: usize,
    ysize_blocks: usize,
    fallible: bool,
) -> Result<Vec<Vec<Vec<i64>>>> {
    // Accumulate zeros for a horizontal band of rows into a freshly
    // allocated counts grid. Each band's grid is independent so the
    // bands can run in parallel and merge associatively at the end.
    let accumulate_band = |y0: usize, y1: usize| -> Result<Vec<Vec<Vec<i64>>>> {
        let mut counts = init_order_buckets(fallible)?;
        for by in y0..y1 {
            for bx in 0..xsize_blocks {
                if !ac_strategy.is_first(bx, by) {
                    continue;
                }
                let raw_strategy = ac_strategy.raw_strategy(bx, by);
                let strategy_code = super::ac_strategy::STRATEGY_CODE_LUT[raw_strategy as usize];
                let bucket = strategy_bucket(strategy_code) as usize;
                let (_, _, covered_blocks, _, _) = ac_strategy_info(raw_strategy);
                let size = covered_blocks * DCT_BLOCK_SIZE;
                for ch in &mut counts[bucket] {
                    if ch.len() < size {
                        crate::budget::resize_i64_zeroed_fallible(ch, size, fallible)?;
                    }
                }
                for c in 0..3 {
                    let cnt = &mut counts[bucket][c];
                    if covered_blocks == 1 {
                        let block = &quant_ac[c][by][bx];
                        let cnt_slice = &mut cnt[..DCT_BLOCK_SIZE];
                        for k in 0..DCT_BLOCK_SIZE {
                            if block[k] == 0 {
                                cnt_slice[k] += 1;
                            }
                        }
                    } else {
                        // Multi-block anchors count in virtual-raster
                        // index space — the same layout the tokenize
                        // path's `full_block` assembly and the emitted
                        // coefficient order use (CoefficientLayout
                        // cy,cx swap → cx >= cy, index y*(cx*8)+x).
                        let covered_x_local = super::ac_strategy::COVERED_X[raw_strategy as usize];
                        let covered_y_local = super::ac_strategy::COVERED_Y[raw_strategy as usize];
                        let (vcx, vcy) = if covered_y_local > covered_x_local {
                            (covered_y_local, covered_x_local)
                        } else {
                            (covered_x_local, covered_y_local)
                        };
                        let transpose = covered_y_local > covered_x_local;
                        let stride = vcx * BLOCK_DIM;
                        for vy in 0..vcy * BLOCK_DIM {
                            for vx in 0..vcx * BLOCK_DIM {
                                let (pr, pc) = if transpose {
                                    (vx / BLOCK_DIM, vy / BLOCK_DIM)
                                } else {
                                    (vy / BLOCK_DIM, vx / BLOCK_DIM)
                                };
                                if quant_ac[c][by + pr][bx + pc]
                                    [(vy % BLOCK_DIM) * BLOCK_DIM + (vx % BLOCK_DIM)]
                                    == 0
                                {
                                    cnt[vy * stride + vx] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(counts)
    };

    fn merge_into(
        dst: &mut [Vec<Vec<i64>>],
        src: Vec<Vec<Vec<i64>>>,
        fallible: bool,
    ) -> Result<()> {
        for (bucket_idx, src_bucket) in src.into_iter().enumerate() {
            for (ch, src_ch) in src_bucket.into_iter().enumerate() {
                if src_ch.is_empty() {
                    continue;
                }
                let dst_ch = &mut dst[bucket_idx][ch];
                if dst_ch.len() < src_ch.len() {
                    crate::budget::resize_i64_zeroed_fallible(dst_ch, src_ch.len(), fallible)?;
                }
                for (d, s) in dst_ch.iter_mut().zip(src_ch.iter()) {
                    *d += *s;
                }
            }
        }
        Ok(())
    }

    let mut counts = if ysize_blocks <= 1 {
        accumulate_band(0, ysize_blocks)?
    } else {
        // Multi-band parallel reduce. Bands are horizontal strips —
        // safe because multi-block strategies' is_first only matches
        // at the top-left sub-block, and the loop reads sub-blocks
        // strictly below/right of that anchor (so a band that starts
        // mid-strategy will skip is_first and not double-count).
        let n_bands = ysize_blocks.min(16);
        let band_size = ysize_blocks.div_ceil(n_bands);
        let bands: Vec<(usize, usize)> = (0..n_bands)
            .map(|i| (i * band_size, ((i + 1) * band_size).min(ysize_blocks)))
            .filter(|(a, b)| a < b)
            .collect();
        let per_band: Vec<Vec<Vec<Vec<i64>>>> =
            crate::parallel::parallel_map_result(bands.len(), |i| {
                accumulate_band(bands[i].0, bands[i].1)
            })?;
        let mut counts = init_order_buckets(fallible)?;
        for band in per_band {
            merge_into(&mut counts, band, fallible)?;
        }
        counts
    };

    // Mark LLF positions with -1 so they sort first (ascending).
    // Done once per bucket after all blocks are processed, instead of per-block.
    for (bucket, bucket_counts) in counts.iter_mut().enumerate().take(NUM_ORDER_BUCKETS) {
        let size = match bucket {
            0 | 1 => 64, // DCT8 / bucket-1 (IDENTITY, DCT2X2, DCT4X4, AFV…)
            2 => 256,    // DCT16x16
            3 => 1024,   // DCT32x32
            4 => 128,    // DCT8x16/DCT16x8
            5 => 256,    // DCT32x8/DCT8x32
            6 => 512,    // DCT32x16/DCT16x32
            7 => 4096,   // DCT64x64
            8 => 2048,   // DCT64x32/DCT32x64
            9 => 16384,  // DCT128x128
            10 => 8192,  // DCT128x64/DCT64x128
            _ => continue,
        };
        if bucket_counts[0].len() < size {
            continue; // Bucket not used
        }
        let (cx, cy) = bucket_to_cx_cy(bucket);
        let (layout_cx, layout_cy) = if cx >= cy { (cx, cy) } else { (cy, cx) };
        for channel_counts in bucket_counts.iter_mut().take(3) {
            for iy in 0..layout_cy {
                for ix in 0..layout_cx {
                    channel_counts[iy * layout_cx * 8 + ix] = -1;
                }
            }
        }
    }

    Ok(counts)
}

/// Compute custom coefficient orders from zero counts.
///
/// Returns `(orders, used_orders)` where:
/// - `orders[bucket][channel]` is the custom order (positions sorted by ascending zero count)
/// - `used_orders` is a bitmask of buckets that have non-default orders
///
/// Calls [`compute_custom_orders_with_options`] with both bucket-disable
/// gates `false` for backwards-compatible behaviour. Production VarDCT
/// callers go through the options variant with
/// `resolved_improvements.coeff_orders_disable_{large,medium}_buckets`;
/// the JPEG transcode encoder and unit tests use this entry.
#[cfg(any(test, feature = "jpeg-reencoding"))]
pub fn compute_custom_orders(zero_counts: &[Vec<Vec<i64>>]) -> (Vec<Vec<Vec<u32>>>, u32) {
    compute_custom_orders_with_options(zero_counts, false, false, false)
}

/// EX-J29 (2026-05-28): libjxl-EXACT custom-order admission for the JPEG
/// transcode path.
///
/// libjxl `enc_coeff_order.cc:198-237` emits a custom coefficient order for a
/// bucket whenever the computed order differs from the natural order at all
/// (`is_nondefault`) — there is NO Lehmer cost-benefit gate. Our default
/// [`compute_custom_orders`] applies such a gate, which was calibrated on
/// VarDCT *lossy* cells (W44-82: the `1420710 e7 d=4` CID22 photo). On the
/// JPEG transcode path (all-DCT8, lossless real-JPEG quantized coefficients)
/// the statistics differ, and the gate can suppress bucket-0 custom orders
/// that libjxl would emit — costing the per-channel AC savings on every block.
///
/// This wrapper sets `unconditional_emit=true`, replicating libjxl's
/// `is_nondefault`-only decision. Used by the JPEG transcode encoder.
#[cfg(feature = "jpeg-reencoding")]
pub fn compute_custom_orders_unconditional(
    zero_counts: &[Vec<Vec<i64>>],
) -> (Vec<Vec<Vec<u32>>>, u32) {
    compute_custom_orders_with_options(zero_counts, false, false, true)
}

/// W44-201 + W44-205: extended entry that exposes the
/// `coeff_orders_disable_large_buckets` + `coeff_orders_disable_medium_buckets`
/// gates.
///
/// When `disable_large_buckets` (W44-201) is `true`, the cost-benefit
/// admission loop skips buckets 3 (DCT32x32) and 6 (DCT32x16/DCT16x32) —
/// the W44-200 measurement on `3637739.png` e7 d=4 traced the +6.24%
/// bytes Pareto-loser to a 488 B `coeff_orders` overspend dominated by
/// DCT32x32 Y emitting 308 nonzero Lehmer codes (vs cjxl's ~5). See
/// [`crate::gate_registry::CustomEncoderImprovements.coeff_orders_disable_large_buckets`]
/// for the bench narrative.
///
/// When `disable_medium_buckets` (W44-205) is `true`, additionally
/// skips buckets 2 (DCT16x16) and 4 (DCT16x8/DCT8x16). W44-204 audit
/// ranked this as the #1 EV follow-on to W44-201 because the W44-82
/// cost-model overshoot is per-bucket and the same root-cause
/// over-admission applies to medium buckets when per-position zero
/// counts span 3+ quantized bins. W44-205 Phase-1 probe
/// (`benchmarks/w44_205_bucket_probe_2026-05-22.tsv`, 27 cells)
/// measured -0.97% total bytes vs W44-201 baseline with ZERO PROTECT
/// regressions; worst regression +0.14% noise on `SCRN_terminal_d4.0`.
pub fn compute_custom_orders_with_options(
    zero_counts: &[Vec<Vec<i64>>],
    disable_large_buckets: bool,
    disable_medium_buckets: bool,
    unconditional_emit: bool,
) -> (Vec<Vec<Vec<u32>>>, u32) {
    compute_custom_orders_with_tuning(
        zero_counts,
        disable_large_buckets,
        disable_medium_buckets,
        unconditional_emit,
        false,
        None,
    )
}

pub(crate) fn compute_custom_orders_with_tuning(
    zero_counts: &[Vec<Vec<i64>>],
    disable_large_buckets: bool,
    disable_medium_buckets: bool,
    unconditional_emit: bool,
    allow_bucket1: bool,
    savings_factor_override: Option<f64>,
) -> (Vec<Vec<Vec<u32>>>, u32) {
    let mut orders: Vec<Vec<Vec<u32>>> = (0..NUM_ORDER_BUCKETS)
        .map(|_| vec![Vec::new(); 3])
        .collect();
    let mut used_orders = 0u32;

    // W44-201: env-gated dump of per-(bucket, channel, position) zero
    // counts to discriminate whether the scan-order divergence between
    // Zenjxl and Libjxl modes comes from:
    //   (a) different per-position zero counts (i.e. upstream divergence
    //       in coefficient values), OR
    //   (b) identical per-position counts but different sort outcome
    //       (i.e. compute_custom_orders divergence).
    #[cfg(all(feature = "std", feature = "__env_var_diagnostics"))]
    if let Ok(dump_path) = std::env::var("JXL_W44_201_ZEROCOUNTS_DUMP") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&dump_path)
        {
            let _ = writeln!(f, "# W44-201 per-(bucket,channel,position) zero counts");
            let _ = writeln!(f, "bucket\tchannel\tposition\tzero_count");
            for (bucket, by_chan) in zero_counts.iter().enumerate() {
                for (c, counts) in by_chan.iter().enumerate() {
                    for (pos, &cnt) in counts.iter().enumerate() {
                        if cnt != 0 {
                            let _ = writeln!(f, "{}\t{}\t{}\t{}", bucket, c, pos, cnt);
                        }
                    }
                }
            }
            let _ = f.flush();
        }
    }

    for bucket in 0..NUM_ORDER_BUCKETS {
        // libjxl's ComputeUsedOrders (enc_coeff_order.cc:53-58) skips buckets > 6.
        // Buckets 7+ (DCT64x64, DCT64x32/DCT32x64) are never customized.
        if bucket > 6 {
            continue;
        }

        // Bucket 1 (IDENTITY/DCT2X2/DCT4X4/DCT4X8/DCT8X4/AFV0-3) is only
        // reachable under libjxl-parity admission: the Zenjxl cost-benefit
        // gate below is not calibrated for bucket-1 stats (flat noise
        // content admits orders that cost more than they save — e.g.
        // +226 B on mg_rgb_f16 noise e7), while strict parity must emit
        // whatever `is_nondefault` produces.
        if bucket == 1 && !unconditional_emit && !allow_bucket1 {
            continue;
        }

        if zero_counts[bucket][0].is_empty() {
            continue;
        }

        let size = zero_counts[bucket][0].len();
        let inv_sqrt_sz = 1.0 / (size as f64).sqrt();

        // Get natural order for comparison
        let (cx, cy) = bucket_to_cx_cy(bucket);
        if cx == 0 {
            continue;
        }
        let natural = natural_coeff_order(cx, cy);

        let mut bucket_has_custom = false;

        for c in 0..3 {
            let counts = &zero_counts[bucket][c];
            if counts.is_empty() {
                continue;
            }

            // Build (position, sort_key) array
            // sort_key = (quantized_count << 16) | natural_index for stable sort
            let mut pos_and_count: Vec<(u32, u64)> = Vec::with_capacity(size);
            for (i, &pos) in natural.iter().enumerate().take(size) {
                let raw_count = counts[pos as usize];
                // Quantize count to reduce distinct values (matching C++ line 210)
                let quantized = if raw_count < 0 {
                    0u64 // LLF: keep at front
                } else {
                    // raw_count * inv_sqrt_sz + 0.1, truncated
                    (raw_count as f64 * inv_sqrt_sz + 0.1) as u64
                };
                pos_and_count.push((pos, (quantized << 16) | (i as u64)));
            }

            // Stable sort by count (ascending), preserving natural order for ties
            pos_and_count.sort_by_key(|&(_, key)| key);

            // Extract the order
            let order: Vec<u32> = pos_and_count.iter().map(|&(pos, _)| pos).collect();

            // Check if different from natural order
            let is_different = order.iter().zip(natural.iter()).any(|(a, b)| a != b);
            if is_different {
                bucket_has_custom = true;
            }

            orders[bucket][c] = order;
        }

        // W44-201: env-gated dump of the FINAL computed scan order per
        // bucket/channel, with natural order alongside for diff.
        #[cfg(all(feature = "std", feature = "__env_var_diagnostics"))]
        if let Ok(dump_path) = std::env::var("JXL_W44_201_ORDERS_DUMP") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&dump_path)
            {
                let _ = writeln!(f, "# bucket={} cx={} cy={} size={}", bucket, cx, cy, size);
                let _ = writeln!(f, "# bucket\tchannel\tpos\tcustom_order\tnatural_order");
                for (c, order) in orders[bucket].iter().enumerate() {
                    if order.is_empty() {
                        continue;
                    }
                    for i in 0..size {
                        let _ =
                            writeln!(f, "{}\t{}\t{}\t{}\t{}", bucket, c, i, order[i], natural[i]);
                    }
                }
                let _ = f.flush();
            }
        }

        if bucket_has_custom && unconditional_emit {
            // EX-J29: libjxl-exact admission — emit the custom order whenever
            // it differs from natural (enc_coeff_order.cc `is_nondefault`),
            // with NO cost-benefit gate. Used by the JPEG transcode path.
            used_orders |= 1 << bucket;
        } else if bucket_has_custom {
            // Cost-benefit check: estimate whether the Lehmer code encoding
            // overhead is justified by AC savings from reordering.
            //
            // **W44-82 (2026-05-19, issue #60) RULED OUT removal of this
            // gate.** The W44-81 audit hypothesized that libjxl's
            // unconditional `ComputeCoeffOrder` path
            // (enc_coeff_order.cc:198-237 — only `is_nondefault` is the
            // gate) would save bytes on F-D OPEN cells because our gate was
            // rejecting custom orders too aggressively. **Paired bench on
            // 20 F-D + photo cells showed +1595 B total regression** with
            // the gate removed; worst cell `1420710 e7 d=4` +1682 B
            // (+6.28%). 0 OPEN→FIXED flips, 1 FIXED→OPEN regression. The
            // gate is load-bearing: at high d on smooth content, the
            // Lehmer-code overhead really does exceed the per-position
            // zero-rate savings, and libjxl is implicitly paying that cost.
            // See `benchmarks/w44_82_custom_orders_gate_ab_2026-05-19.tsv`.
            //
            // At high distances, zero counts become uniform (most
            // coefficients are zero regardless of position), so reordering
            // provides minimal benefit while the Lehmer code still costs
            // bits to encode.
            //
            // We estimate:
            // - Cost: bits to encode the Lehmer code for all 3 channels
            // - Savings: expected increase in trailing zeros per block ×
            //   num_blocks (each extra trailing zero saves ~1 bit in
            //   nzeros coding)
            let (cx_n, cy_n) = if cx >= cy { (cx, cy) } else { (cy, cx) };
            let llf = cx_n * cy_n;
            let natural_lut = natural_coeff_order_lut(cx, cy);

            let mut total_lehmer_cost = 0.0f64;
            let mut total_savings_bits = 0.0f64;

            for c in 0..3 {
                let order = &orders[bucket][c];
                let counts = &zero_counts[bucket][c];
                if order.is_empty() || counts.len() < size {
                    continue;
                }

                // Compute Lehmer code and estimate its encoding cost
                let order_zigzag: Vec<u32> =
                    order.iter().map(|&pos| natural_lut[pos as usize]).collect();
                let lehmer = compute_lehmer_code(&order_zigzag);

                let end = lehmer[llf..size]
                    .iter()
                    .rposition(|&v| v != 0)
                    .map_or(llf, |p| llf + p + 1);

                // End marker token: ~log2(size) bits
                total_lehmer_cost += (size as f64).log2();
                // Per-entry cost: ~0.5 bits for zero, ~1.5 + log2(1+v) for non-zero
                for &val in &lehmer[llf..end] {
                    if val == 0 {
                        total_lehmer_cost += 0.5;
                    } else {
                        total_lehmer_cost += 1.5 + (val as f64 + 1.0).log2();
                    }
                }

                // Estimate savings from reordering.
                // The savings come from increased trailing zeros in each block.
                // Compute expected trailing zeros under both orders using
                // per-position zero rates (zero_count / max_count).
                let max_count = counts.iter().copied().max().unwrap_or(0);
                if max_count <= 0 {
                    continue;
                }

                let zero_rates: Vec<f64> = counts
                    .iter()
                    .map(|&c| {
                        if c < 0 {
                            0.0
                        } else {
                            c as f64 / max_count as f64
                        }
                    })
                    .collect();

                let nzeros_custom = expected_trailing_zeros(order, &zero_rates, llf, size);
                let nzeros_natural = expected_trailing_zeros(&natural, &zero_rates, llf, size);

                // Each additional trailing zero saves ~1 bit per block
                total_savings_bits += (nzeros_custom - nzeros_natural) * max_count as f64;
            }

            // W44-201 probe: tighten the cost-benefit gate by scaling the
            // savings estimate. The empirical AC encoding cost per trailing
            // zero is closer to 0.3-0.5 bits (run-length) than the model's
            // implicit 1.0 bit. Env-gated for diagnostic A/B; production
            // ships `disable_large_buckets` instead (cleaner narrative,
            // no calibration to maintain).
            #[cfg(feature = "std")]
            let savings_factor = std::env::var("JXL_W44_201_SAVINGS_FACTOR")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0);
            #[cfg(not(feature = "std"))]
            let savings_factor: f64 = 1.0;
            let savings_factor = savings_factor_override.unwrap_or(savings_factor);

            // W44-201 production gate: skip buckets 3 (DCT32x32) and 6
            // (DCT32x16/DCT16x32) from custom-order admission when the
            // Zenjxl-default `disable_large_buckets` is set. The cost
            // model overshoots on these buckets when the per-position
            // zero distribution spans 3+ quantized bins — a Lehmer
            // permutation up to 308 codes for DCT32x32 Y is emitted
            // where cjxl emits ~5. Variant C in the 53-cell bench:
            // -0.65% total bytes, zero regressions.
            //
            // W44-205 production gate: same mechanism extended to medium
            // buckets 2 (DCT16x16) and 4 (DCT16x8/DCT8x16). Phase-1
            // probe (`benchmarks/w44_205_bucket_probe_2026-05-22.tsv`)
            // measured -0.97% total bytes vs W44-201 baseline (variant
            // B = additionally disable buckets 2+4 via env hook), ZERO
            // PROTECT regressions, worst noise +0.14% on
            // `SCRN_terminal_d4.0`.
            //
            // Env hooks:
            // - `JXL_W44_201_FORCE_LEGACY_LARGE_BUCKETS=1` restores the
            //   pre-W44-201 behaviour (always admit buckets 3+6) for
            //   diagnostic A/B benching from outside the production path.
            // - `JXL_W44_205_FORCE_LEGACY_MEDIUM_BUCKETS=1` restores the
            //   pre-W44-205 behaviour (always admit buckets 2+4) for
            //   the same purpose.
            #[cfg(feature = "std")]
            let disable_large_resolved =
                if std::env::var_os("JXL_W44_201_FORCE_LEGACY_LARGE_BUCKETS").is_some() {
                    false
                } else {
                    disable_large_buckets
                };
            #[cfg(not(feature = "std"))]
            let disable_large_resolved = disable_large_buckets;
            #[cfg(feature = "std")]
            let disable_medium_resolved =
                if std::env::var_os("JXL_W44_205_FORCE_LEGACY_MEDIUM_BUCKETS").is_some() {
                    false
                } else {
                    disable_medium_buckets
                };
            #[cfg(not(feature = "std"))]
            let disable_medium_resolved = disable_medium_buckets;
            let skip_large = disable_large_resolved && (bucket == 3 || bucket == 6);
            let skip_medium = disable_medium_resolved && (bucket == 2 || bucket == 4);
            let skip_bucket = skip_large || skip_medium;

            if !skip_bucket && total_savings_bits * savings_factor > total_lehmer_cost {
                used_orders |= 1 << bucket;
            }
        }
    }

    // W44-201: env-gated probe to disable specific buckets in used_orders.
    // Comma-separated bucket numbers, e.g. `JXL_W44_201_DISABLE_BUCKETS=3`
    // disables bucket 3 (DCT32x32). Applied AFTER the cost-benefit gate
    // so the bench can A/B-compare against the production gate. The
    // production `disable_large_buckets` does the same for buckets {3, 6}
    // (W44-201) and `disable_medium_buckets` for buckets {2, 4} (W44-205)
    // — this env var is retained as a diagnostic to test other bucket
    // combinations.
    #[cfg(feature = "std")]
    if let Ok(spec) = std::env::var("JXL_W44_201_DISABLE_BUCKETS") {
        for s in spec.split(',') {
            if let Ok(b) = s.trim().parse::<u32>() {
                used_orders &= !(1u32 << b);
            }
        }
    }

    (orders, used_orders)
}

/// Compute expected number of trailing zeros for a scan order.
///
/// For each position from the end of the scan, accumulates the probability
/// that all positions from there to the end are zero. The sum of these
/// probabilities is the expected number of trailing zeros.
fn expected_trailing_zeros(order: &[u32], zero_rates: &[f64], llf: usize, size: usize) -> f64 {
    let mut expected = 0.0;
    let mut prob_all_zero = 1.0;
    for i in (llf..size).rev() {
        let pos = order[i] as usize;
        prob_all_zero *= zero_rates[pos];
        expected += prob_all_zero;
        if prob_all_zero < 1e-10 {
            break; // negligible contribution from here on
        }
    }
    expected
}

/// ExtraSlow adopts a scan only when its expected shorter token walk pays
/// for the permutation. The first-pass tally uses unrounded counts and
/// preserves natural scan order on ties.
#[cfg(feature = "adaptive-rdo")]
pub(super) fn extraslow_orders(
    zero_counts: &[Vec<Vec<i64>>],
    layout: &AcStrategyMap,
    blocks: (usize, usize),
) -> (Vec<Vec<Vec<u32>>>, u32) {
    let counts = extraslow_block_counts(layout, blocks);
    derive_extraslow_orders(zero_counts, &counts)
}

/// Frequency candidate for the writer's lossless size comparison. The
/// estimated permutation gate remains confined to provisional trellis prices.
#[cfg(feature = "adaptive-rdo")]
pub(super) fn extraslow_order_proposal(
    zero_counts: &[Vec<Vec<i64>>],
    layout: &AcStrategyMap,
    blocks: (usize, usize),
) -> (Vec<Vec<Vec<u32>>>, u32) {
    let counts = extraslow_block_counts(layout, blocks);
    let mut map = vec![vec![Vec::new(); 3]; NUM_ORDER_BUCKETS];
    let mut mask = 0;
    for bucket in 0..=6 {
        if counts[bucket] < 64 {
            continue;
        }
        let (cx, cy) = bucket_to_cx_cy(bucket);
        let natural = natural_coeff_order(cx, cy);
        let llf = cx * cy;
        for (c, order) in map[bucket].iter_mut().enumerate() {
            order.clone_from(&natural);
            order[llf..].sort_by_key(|&raw| zero_counts[bucket][c][raw as usize]);
            if *order != natural {
                mask |= 1 << bucket;
            }
        }
    }
    (map, mask)
}

#[cfg(feature = "adaptive-rdo")]
fn extraslow_block_counts(
    layout: &AcStrategyMap,
    blocks: (usize, usize),
) -> [u32; NUM_ORDER_BUCKETS] {
    let mut counts = [0u32; NUM_ORDER_BUCKETS];
    for y in 0..blocks.1 {
        for x in 0..blocks.0 {
            if layout.is_first(x, y) {
                counts[strategy_bucket(layout.strategy_code(x, y)) as usize] += 1;
            }
        }
    }
    counts
}

#[cfg(feature = "adaptive-rdo")]
fn derive_extraslow_orders(
    zero_counts: &[Vec<Vec<i64>>],
    blocks: &[u32; NUM_ORDER_BUCKETS],
) -> (Vec<Vec<Vec<u32>>>, u32) {
    const MIN_BLOCKS: u32 = 64;
    const SAVING_PER_SKIPPED_SYMBOL: f64 = 0.2;
    const BITS_PER_PERMUTATION_SYMBOL: f64 = 5.0;
    const ADMISSION_MARGIN: f64 = 1.5;

    let mut orders = vec![vec![Vec::new(); 3]; NUM_ORDER_BUCKETS];
    let mut mask = 0;
    for bucket in 0..=6 {
        let blocks = blocks[bucket];
        if blocks < MIN_BLOCKS {
            continue;
        }
        let (cx, cy) = bucket_to_cx_cy(bucket);
        let llf = cx * cy;
        let natural = natural_coeff_order(cx, cy);
        let positions = natural_coeff_order_lut(cx, cy);
        let inv_blocks = 1.0 / f64::from(blocks);
        let mut saved = 0.0;
        let mut cost = 0.0;
        let mut adopted = false;
        let candidate = core::array::from_fn::<_, 3, _>(|channel| {
            let zeros = &zero_counts[bucket][channel];
            let mut sorted = natural.clone();
            sorted[llf..].sort_by_key(|&raw| zeros[raw as usize]);
            let walk = |order: &[u32]| {
                let mut no_later_nonzero = 1.0;
                let mut symbols = 0.0;
                for &raw in order[llf..].iter().rev() {
                    symbols += 1.0 - no_later_nonzero;
                    let nonzeros = i64::from(blocks) - zeros[raw as usize];
                    let p = (nonzeros as f64 * inv_blocks).clamp(0.0, 1.0);
                    no_later_nonzero *= 1.0 - p;
                }
                symbols
            };
            let gain = walk(&natural) - walk(&sorted);
            let delta = gain * f64::from(blocks) * SAVING_PER_SKIPPED_SYMBOL;
            let zigzag: Vec<_> = sorted.iter().map(|&raw| positions[raw as usize]).collect();
            let headers = tokenize_permutation(&zigzag, llf, zigzag.len()).len() as f64
                * BITS_PER_PERMUTATION_SYMBOL;
            if gain > 0.0 && delta > headers * ADMISSION_MARGIN {
                adopted = true;
                saved += delta;
                cost += headers;
                sorted
            } else {
                natural.clone()
            }
        });
        if adopted && saved > cost * ADMISSION_MARGIN {
            mask |= 1 << bucket;
            orders[bucket] = Vec::from(candidate);
        }
    }
    (orders, mask)
}

/// Convert order bucket index to (cx, cy) for natural order generation.
fn bucket_to_cx_cy(bucket: usize) -> (usize, usize) {
    match bucket {
        0 => (1, 1), // DCT8: 1x1 blocks
        // libjxl kStrategyOrder bucket 1: IDENTITY/DCT2X2/DCT4X4/DCT4X8/
        // DCT8X4/AFV0-3 — all 1x1-block strategies sharing the 8x8 zigzag.
        1 => (1, 1),
        2 => (2, 2),   // DCT16x16: 2x2 blocks
        3 => (4, 4),   // DCT32x32: 4x4 blocks
        4 => (2, 1),   // DCT8x16/DCT16x8: 2x1 blocks (after CoefficientLayout)
        5 => (4, 1),   // DCT32x8/DCT8x32: 4x1 blocks (after CoefficientLayout) — not implemented
        6 => (4, 2),   // DCT32x16/DCT16x32: 4x2 blocks (after CoefficientLayout)
        7 => (8, 8),   // DCT64x64: 8x8 blocks
        8 => (8, 4),   // DCT64x32/DCT32x64: 8x4 blocks (after CoefficientLayout)
        9 => (16, 16), // DCT128x128: 16x16 blocks
        10 => (16, 8), // DCT128x64/DCT64x128: 16x8 blocks (after CoefficientLayout)
        _ => (0, 0),   // Not supported by our encoder
    }
}

#[cfg(all(test, feature = "adaptive-rdo"))]
#[test]
fn adaptive_rdo_prices_admit_frequent_late_coefficients() {
    let mut counts = vec![vec![Vec::new(); 3]; NUM_ORDER_BUCKETS];
    let mut blocks = [0; NUM_ORDER_BUCKETS];
    blocks[0] = 1024;
    blocks[1] = 63;
    for bucket in [0, 1] {
        counts[bucket] = vec![vec![i64::from(blocks[bucket]); 64]; 3];
        counts[bucket][1][63] = 0;
    }
    let (orders, mask) = derive_extraslow_orders(&counts, &blocks);
    let natural = natural_coeff_order(1, 1);
    let mut luma = vec![0, 63];
    luma.extend_from_slice(&natural[1..63]);
    assert_eq!(mask, 1);
    assert_eq!(orders[0], [natural.clone(), luma, natural]);
    assert!(orders[1].iter().all(Vec::is_empty));
    assert!(orders[9].iter().all(Vec::is_empty));
    assert!(orders[10].iter().all(Vec::is_empty));
}

/// Tokenize coefficient orders as Lehmer codes.
///
/// For each (bucket, channel) with its bit set in `used_orders`:
/// 1. Convert the custom order to natural-order-index space (order_zigzag)
/// 2. Compute the Lehmer code
/// 3. Trim trailing zeros
/// 4. Emit tokens with coeff_order_context
pub fn tokenize_coeff_orders(orders: &[Vec<Vec<u32>>], used_orders: u32) -> Vec<Token> {
    let mut tokens = Vec::new();

    // W44-200: env-var-gated per-bucket per-channel token-count dump.
    // `JXL_W44_200_COEFFORDER_DUMP=<file>` captures end-llf (token count
    // proportional to Lehmer code length) per bucket+channel.
    #[cfg(feature = "__env_var_diagnostics")]
    let w44_200_co_dump: Option<String> = std::env::var("JXL_W44_200_COEFFORDER_DUMP").ok();
    #[cfg(not(feature = "__env_var_diagnostics"))]
    let w44_200_co_dump: Option<String> = None;
    #[cfg(feature = "__env_var_diagnostics")]
    let w44_200_label: String =
        std::env::var("JXL_W44_200_LABEL").unwrap_or_else(|_| "unlabeled".into());
    #[cfg(not(feature = "__env_var_diagnostics"))]
    let w44_200_label: String = String::from("unlabeled");

    for (bucket, bucket_orders) in orders.iter().enumerate().take(NUM_ORDER_BUCKETS) {
        if used_orders & (1 << bucket) == 0 {
            continue;
        }

        let (cx, cy) = bucket_to_cx_cy(bucket);
        if cx == 0 {
            continue;
        }

        let natural_lut = natural_coeff_order_lut(cx, cy);
        let llf = cx * cy; // CoefficientLayout normalized
        let (cx_norm, cy_norm) = if cx >= cy { (cx, cy) } else { (cy, cx) };
        let llf_norm = cx_norm * cy_norm;
        let size = llf_norm * DCT_BLOCK_SIZE;

        for (channel, order) in bucket_orders.iter().enumerate() {
            if order.is_empty() {
                continue;
            }

            // Convert to natural-order-index space: order_zigzag[i] = natural_lut[order[i]]
            let order_zigzag: Vec<u32> =
                order.iter().map(|&pos| natural_lut[pos as usize]).collect();

            // Compute Lehmer code
            let lehmer = compute_lehmer_code(&order_zigzag);

            // Find the last non-zero Lehmer code entry (past the skip region)
            let mut end = size;
            while end > llf && lehmer[end - 1] == 0 {
                end -= 1;
            }

            // W44-200 dump per bucket+channel.
            if let Some(path) = w44_200_co_dump.as_ref() {
                let new_file = !std::path::Path::new(path).exists();
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    use std::io::Write as _;
                    if new_file {
                        let _ = writeln!(
                            f,
                            "label\tbucket\tchannel\tsize\tllf\tend\tlehmer_codes_count\t\
                             nonzero_lehmer_count"
                        );
                    }
                    let nonzero = lehmer[llf..end].iter().filter(|&&v| v != 0).count();
                    let _ = writeln!(
                        f,
                        "{label}\t{b}\t{c}\t{sz}\t{lf}\t{e}\t{lc}\t{nz}",
                        label = w44_200_label,
                        b = bucket,
                        c = channel,
                        sz = size,
                        lf = llf,
                        e = end,
                        lc = end.saturating_sub(llf),
                        nz = nonzero,
                    );
                }
            }

            // First token: end - skip (how many Lehmer codes to read)
            tokens.push(Token::new(
                coeff_order_context(size as u32) as u32,
                (end - llf) as u32,
            ));

            // Remaining tokens: Lehmer codes with context from previous value
            let mut last = 0u32;
            for &val in &lehmer[llf..end] {
                tokens.push(Token::new(coeff_order_context(last) as u32, val));
                last = val;
            }
        }
    }

    tokens
}

/// Tokenize a single permutation as Lehmer codes (centerfirst, group
/// reordering, etc). Generalized version of the per-bucket loop in
/// `tokenize_coeff_orders` — used by callers that have ONE permutation
/// rather than 13 per-bucket ones (e.g., the TOC group permutation
/// for libjxl's centerfirst feature, see #14).
///
/// `order` is a permutation: `order[i]` is the original index that
/// goes at position `i` in the permuted output. Length must be `size`.
/// `skip` is the number of leading positions to skip during Lehmer
/// encoding (the spec emits the count `end - skip` as the first token,
/// then the trimmed Lehmer codes from `skip..end`).
///
/// Output tokens are interleaved with the existing permutation entropy
/// code (8 contexts via [`coeff_order_context`]) so the same
/// [`build_and_write_coeff_orders`] writer handles them.
pub fn tokenize_permutation(order: &[u32], skip: usize, size: usize) -> Vec<Token> {
    debug_assert_eq!(
        order.len(),
        size,
        "tokenize_permutation: order.len() != size"
    );
    debug_assert!(skip <= size, "tokenize_permutation: skip > size");
    let mut tokens = Vec::new();
    let lehmer = compute_lehmer_code(order);

    // Trim trailing zeros past `skip` so we encode the smallest count.
    let mut end = size;
    while end > skip && lehmer[end - 1] == 0 {
        end -= 1;
    }

    // First token: end - skip (how many Lehmer codes follow).
    tokens.push(Token::new(
        coeff_order_context(size as u32) as u32,
        (end - skip) as u32,
    ));

    // Remaining tokens: Lehmer codes with context from previous value.
    let mut last = 0u32;
    for &val in &lehmer[skip..end] {
        tokens.push(Token::new(coeff_order_context(last) as u32, val));
        last = val;
    }
    tokens
}

/// Compute libjxl-style center-first AC group permutation (#14).
///
/// Sorts AC group indices by concentric-square distance from the
/// image center, with ties broken by clockwise angle. Mirrors
/// libjxl `enc_frame.cc:1688-1766` (`PermuteGroups`) for the
/// AC-group sub-portion (the global DC/AC and DC group prefix is
/// identity — left as-is by the libjxl algorithm too).
///
/// Returns a `Vec<u32>` of length `num_ac_groups` where
/// `result[on_disk_position] = original_group_index`. Caller
/// reorders the on-disk AC group sections to match.
///
/// `xsize_groups` × `ysize_groups` = `num_ac_groups`. Group dimension
/// is fixed at 256 pixels (matching libjxl `frame_dim.group_dim`).
///
/// `(center_x, center_y)` are pixel coordinates of the image center
/// (typically `(width/2, height/2)`); accept arbitrary points to
/// match libjxl's `cparams.center_x / center_y` overrides.
pub fn compute_center_first_ac_permutation(
    xsize_groups: usize,
    ysize_groups: usize,
    center_x: u32,
    center_y: u32,
) -> Vec<u32> {
    use core::cmp::Ordering;
    const GROUP_DIM: u32 = 256;
    let num_ac_groups = xsize_groups * ysize_groups;
    if num_ac_groups <= 1 {
        return (0..num_ac_groups as u32).collect();
    }
    // Center of the GROUP containing the image center.
    let cx = ((center_x / GROUP_DIM) * GROUP_DIM + GROUP_DIM / 2) as i64;
    let cy = ((center_y / GROUP_DIM) * GROUP_DIM + GROUP_DIM / 2) as i64;
    // Direction within the central group; mirrors libjxl's
    // `direction = -atan2(imag_cy - cy, imag_cx - cx)` and
    // `side = floor(((direction + 5*pi/4) mod 2pi) * 2 / pi)`.
    let dx_c = center_x as f64 - cx as f64;
    let dy_c = center_y as f64 - cy as f64;
    let direction = -dy_c.atan2(dx_c);
    let side = ((direction + 5.0 * core::f64::consts::PI / 4.0)
        .rem_euclid(2.0 * core::f64::consts::PI)
        * 2.0
        / core::f64::consts::PI)
        .floor() as i64;
    // libjxl uses (max(|dx|, |dy|), angle_with_side_offset). Tie-break
    // by angle. Total ordering uses partial_cmp + .unwrap_or(Equal).
    let key = |gid: u32| -> (i64, f64) {
        let bx = (gid as usize % xsize_groups) as i64;
        let by = (gid as usize / xsize_groups) as i64;
        let gcx = bx * GROUP_DIM as i64 + GROUP_DIM as i64 / 2;
        let gcy = by * GROUP_DIM as i64 + GROUP_DIM as i64 / 2;
        let dx = gcx - cx;
        let dy = gcy - cy;
        let angle = ((dy as f64).atan2(dx as f64)
            + core::f64::consts::PI / 4.0
            + side as f64 * core::f64::consts::PI / 2.0)
            .rem_euclid(2.0 * core::f64::consts::PI);
        (dx.abs().max(dy.abs()), angle)
    };
    let mut order: Vec<u32> = (0..num_ac_groups as u32).collect();
    order.sort_by(|a, b| {
        let (ka, aa) = key(*a);
        let (kb, ab) = key(*b);
        ka.cmp(&kb)
            .then_with(|| aa.partial_cmp(&ab).unwrap_or(Ordering::Equal))
    });
    order
}

/// libjxl `use_prefix_code` rule applied to the permutation token stream
/// (`enc_ans.cc` `initialize_global_state`): with default
/// `HistogramParams` (as `EncodeCoeffOrders` uses), the stream is
/// prefix-coded when it has < 100 tokens or every context is
/// deterministic (single distinct symbol — `ShannonEntropy < 1e-5`).
pub fn perm_stream_prefers_prefix(tokens: &[Token]) -> bool {
    if tokens.len() < 100 {
        return true;
    }
    let mut first_seen = [u32::MAX; NUM_PERMUTATION_CONTEXTS];
    tokens.iter().all(|t| {
        let c = t.context() as usize;
        if c >= NUM_PERMUTATION_CONTEXTS {
            return false;
        }
        if first_seen[c] == u32::MAX {
            first_seen[c] = t.value;
            true
        } else {
            first_seen[c] == t.value
        }
    })
}

/// Build entropy code and write coefficient orders to the bitstream.
///
/// This writes the permutation entropy code header followed by all the
/// permutation tokens, matching the format expected by decoders.
pub fn build_and_write_coeff_orders(
    tokens: &[Token],
    use_ans: bool,
    writer: &mut BitWriter,
    libjxl_parity: bool,
) -> Result<()> {
    if tokens.is_empty() {
        return Ok(());
    }

    // Diagnostic: raw permutation-token dump for libjxl `EncodeCoeffOrders`
    // parity work. `JXL_CO_DUMP=<file>` writes "ctx value" lines.
    #[cfg(feature = "std")]
    if let Ok(path) = std::env::var("JXL_CO_DUMP")
        && let Ok(mut f) = std::fs::File::create(path)
    {
        use std::io::Write as _;
        for t in tokens {
            let _ = writeln!(f, "{} {}", t.context(), t.value);
        }
    }

    // libjxl `EncodeCoeffOrders` builds the stream under default
    // `HistogramParams` (`enc_ans_params.h`): `kBest` clustering, `kBest`
    // uint, `kRLE` LZ77, `kPrecise` ANS. Strict-parity callers therefore
    // attempt the RLE pass; historical callers keep `lz77 disabled`.
    let lz77 = if libjxl_parity {
        crate::entropy_coding::lz77::apply_lz77_rle(
            tokens,
            NUM_PERMUTATION_CONTEXTS,
            /*force_huffman=*/ false,
            /*distance_multiplier=*/ 0,
        )
    } else {
        None
    };
    #[cfg(feature = "std")]
    if std::env::var("JXL_CO_DUMP").is_ok() {
        eprintln!(
            "[CO-OURS] use_ans={} lz77={} n_tokens={}",
            use_ans,
            lz77.is_some(),
            tokens.len()
        );
    }
    let (lz_tokens, lz_params) = match &lz77 {
        Some((t, p)) => (t.as_slice(), Some(p)),
        None => (tokens, None),
    };
    #[cfg(feature = "std")]
    if let Ok(path) = std::env::var("JXL_CO_LZ_DUMP")
        && let Ok(mut f) = std::fs::File::create(path)
    {
        use std::io::Write as _;
        for t in lz_tokens {
            let _ = writeln!(
                f,
                "{} {} {}",
                t.is_lz77_length() as u8,
                t.context(),
                t.value
            );
        }
    }
    #[cfg(feature = "std")]
    let lz_header_bits = writer.bits_written();
    crate::entropy_coding::lz77::write_lz77_header(lz_params, writer)?;
    #[cfg(feature = "std")]
    let pre_code_bits = writer.bits_written();

    if use_ans {
        let code = if libjxl_parity {
            let num_ctx = NUM_PERMUTATION_CONTEXTS + lz77.is_some() as usize;
            crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_with_strategy(
                &[lz_tokens],
                num_ctx,
                lz_params,
                crate::entropy_coding::encode::AnsBuildOptions {
                    enhanced_clustering: true,
                    optimize_uint_configs: true,
                    total_pixel_hint: None,
                    ans_strategy: crate::entropy_coding::ans::ANSHistogramStrategy::Precise,
                    libjxl_params: true,
                },
            )
        } else {
            build_entropy_code_ans_with_options(
                tokens,
                NUM_PERMUTATION_CONTEXTS,
                false, // no enhanced clustering for permutation
                true,  // optimize uint configs
                None,  // no LZ77 for permutation data
                None,  // no pixel hint for permutation data
            )
        };
        write_entropy_code_ans(&code, writer)?;
        #[cfg(feature = "std")]
        if std::env::var("JXL_CO_DUMP").is_ok() {
            eprintln!(
                "[CO-OURS] lz_header={} header_bits={} n_histos={}",
                pre_code_bits - lz_header_bits,
                writer.bits_written() - pre_code_bits,
                code.histograms.len()
            );
        }
        #[cfg(feature = "std")]
        let pre_tok = writer.bits_written();
        write_tokens_ans(lz_tokens, &code, lz_params, writer)?;
        #[cfg(feature = "std")]
        if std::env::var("JXL_CO_DUMP").is_ok() {
            eprintln!("[CO-OURS] token_bits={}", writer.bits_written() - pre_tok);
        }
    } else {
        // libjxl builds the permutation code under default `HistogramParams`
        // → `uint_method = kBest` (`enc_ans_params.h`), so prefix streams get
        // per-histogram HybridUint optimization too.
        let mut code = crate::entropy_coding::encode::build_entropy_code_with_uint_method(
            lz_tokens,
            NUM_PERMUTATION_CONTEXTS + lz77.is_some() as usize,
            false,
            lz_params,
            UintConfigMethod::Best,
        );
        code.libjxl_log_alpha = libjxl_parity;
        // Owned path: an optimized wide-direct config can exceed the
        // fixed ALPHABET_SIZE=64 `PrefixCode` alphabet.
        code.write_header(writer)?;
        code.write_tokens_owned(lz_tokens, lz_params, writer)?;
    }

    Ok(())
}

/// Get the custom order for a specific (bucket, channel) from the orders map.
/// Returns None if no custom order exists for this combination.
pub fn get_custom_order(
    orders: &[Vec<Vec<u32>>],
    used_orders: u32,
    raw_strategy: u8,
    channel: usize,
) -> Option<&[u32]> {
    let bucket = strategy_bucket(raw_strategy) as usize;
    if used_orders & (1 << bucket) == 0 {
        return None;
    }
    let order = &orders[bucket][channel];
    if order.is_empty() {
        return None;
    }
    Some(order)
}

/// Build a generalized TOC permutation for single- or multi-pass VarDCT frames.
///
/// Returns `permutation[logical_index] = on_disk_position` matching ISO/IEC 18181-1:
/// - `permutation[0] = 0` (`LfGlobal` ALWAYS first)
/// - `permutation[1..1+num_dc_groups]`: optional DC-group permutation (or identity)
/// - `permutation[1 + num_dc_groups] = 1 + num_dc_groups` (`HfGlobal` ALWAYS ahead
///   of every `HfGroup`, preserving the streaming progressive-decode contract)
/// - For each pass `p in 0..num_passes`, permutes that pass's `num_groups` AC
///   sections according to `ac_group_order` (`ac_group_order[on_disk] = orig_gid`).
pub(crate) fn build_multi_pass_toc_permutation(
    num_dc_groups: usize,
    num_groups: usize,
    num_passes: usize,
    dc_group_order: Option<&[u32]>,
    ac_group_order: &[u32],
) -> Vec<u32> {
    debug_assert_eq!(
        ac_group_order.len(),
        num_groups,
        "ac_group_order must cover every AC group"
    );
    let mut inv_ac = vec![0u32; num_groups];
    for (on_disk_pos, &orig_idx) in ac_group_order.iter().enumerate() {
        inv_ac[orig_idx as usize] = on_disk_pos as u32;
    }

    let prefix_len = 2 + num_dc_groups;
    let total = prefix_len + num_passes * num_groups;
    let mut permutation = Vec::with_capacity(total);

    // 0: LfGlobal
    permutation.push(0);

    // 1..1+num_dc_groups: LfGroups
    if let Some(dc_order) = dc_group_order {
        debug_assert_eq!(
            dc_order.len(),
            num_dc_groups,
            "dc_group_order must cover every DC group"
        );
        let mut inv_dc = vec![0u32; num_dc_groups];
        for (on_disk_pos, &orig_idx) in dc_order.iter().enumerate() {
            inv_dc[orig_idx as usize] = on_disk_pos as u32;
        }
        for &val in &inv_dc {
            permutation.push(1 + val);
        }
    } else {
        for g in 0..num_dc_groups {
            permutation.push((1 + g) as u32);
        }
    }

    // 1 + num_dc_groups: HfGlobal (must precede all HfGroups)
    permutation.push((1 + num_dc_groups) as u32);

    // Per-pass HfGroups
    for pass in 0..num_passes {
        let base = (prefix_len + pass * num_groups) as u32;
        for &val in &inv_ac {
            permutation.push(base + val);
        }
    }
    permutation
}

/// Build the TOC permutation for center-first AC group ordering.
///
/// Returns `permutation[logical_index] = on_disk_position`, matching libjxl's
/// permutation array: an **identity prefix** covering
/// `[dc_global, dc_groups.., ac_global]` followed by the inverse of
/// `ac_group_order`, offset past that prefix.
///
/// # The identity prefix is load-bearing, not incidental
///
/// `ac_global` (`HfGlobal`) sits at logical index `1 + num_dc_groups`, inside
/// the prefix, so it is never moved behind the AC groups. That ordering is a
/// **decoder-visible contract**, measured from the decoder side and recorded in
/// [`docs/STREAMING_CONTAINER_CONSTRAINTS.md`](../../../docs/STREAMING_CONTAINER_CONSTRAINTS.md)
/// (Finding 3): a decoder's `process_sections` cannot start ANY HF group until
/// `HfGlobal` arrives, so emitting it last collapses the whole frame into one
/// uninterruptible batch. Measured there on a 25 MP photo fed 4 KiB at a time:
/// the largest single `process()` call became 58 ms of a 73 ms decode, and
/// callers lost mid-frame cancellation and progressive rendering entirely.
/// With `HfGlobal` early the same file yields 1-5 groups per call.
///
/// So do not "simplify" this into a permutation over all sections. The
/// streaming work (refactor #11 chunk 8) permutes the TOC for its seek-back
/// path and must preserve this prefix.
#[allow(dead_code)]
pub(crate) fn build_center_first_toc_permutation(
    num_dc_groups: usize,
    num_groups: usize,
    ac_group_order: &[u32],
) -> Vec<u32> {
    build_multi_pass_toc_permutation(num_dc_groups, num_groups, 1, None, ac_group_order)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ─── #14 center-first foundations ─────────────────────────────

    #[test]
    fn test_tokenize_permutation_identity_emits_only_count() {
        // Identity permutation (already sorted) → all Lehmer codes
        // are 0. After trim, end == skip == 0, so only the
        // count-token is emitted (value 0).
        let order = vec![0u32, 1, 2, 3, 4];
        let tokens = tokenize_permutation(&order, 0, 5);
        assert_eq!(tokens.len(), 1, "identity permutation → 1 count token");
        assert_eq!(tokens[0].value, 0, "count = 0 for identity");
    }

    #[test]
    fn test_tokenize_permutation_reverse_emits_all_codes() {
        // Reverse permutation [4, 3, 2, 1, 0]: Lehmer codes are
        // [4, 3, 2, 1, 0]. After trimming the trailing 0 (idx 4):
        // end = 4, count = 4, then 4 codes [4, 3, 2, 1].
        let order = vec![4u32, 3, 2, 1, 0];
        let tokens = tokenize_permutation(&order, 0, 5);
        assert_eq!(tokens.len(), 5, "reverse permutation → 1 count + 4 codes");
        assert_eq!(tokens[0].value, 4, "count = 4 (trimmed)");
        assert_eq!(tokens[1].value, 4);
        assert_eq!(tokens[2].value, 3);
        assert_eq!(tokens[3].value, 2);
        assert_eq!(tokens[4].value, 1);
    }

    #[test]
    fn test_tokenize_permutation_skip() {
        // skip=2 → first 2 positions are not Lehmer-encoded.
        // Permutation [0, 1, 3, 2]: Lehmer codes [0, 0, 1, 0].
        // After skip=2, codes are [1, 0]. Trim trailing 0 → end=3,
        // count = end - skip = 1, codes = [1].
        let order = vec![0u32, 1, 3, 2];
        let tokens = tokenize_permutation(&order, 2, 4);
        assert_eq!(tokens.len(), 2, "1 count + 1 code");
        assert_eq!(tokens[0].value, 1);
        assert_eq!(tokens[1].value, 1);
    }

    #[test]
    fn test_compute_center_first_ac_permutation_single_group_identity() {
        // 1x1 grid → identity (always-position-0 group).
        let perm = compute_center_first_ac_permutation(1, 1, 128, 128);
        assert_eq!(perm, vec![0u32]);
    }

    #[test]
    fn test_compute_center_first_ac_permutation_2x2_center_in_middle() {
        // 2x2 grid (= 4 AC groups), image center at (256, 256) — the
        // exact corner where all 4 groups meet. Result is a valid
        // permutation of [0..4) (all 4 groups appear exactly once).
        let perm = compute_center_first_ac_permutation(2, 2, 256, 256);
        assert_eq!(perm.len(), 4);
        let mut sorted = perm.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0u32, 1, 2, 3]);
    }

    #[test]
    fn test_compute_center_first_ac_permutation_3x3_center_first() {
        // 3x3 grid (= 9 AC groups), center at (384, 384) (middle of
        // the central group). The center group (index 4) MUST appear
        // first in the permutation (zero distance from center).
        let perm = compute_center_first_ac_permutation(3, 3, 384, 384);
        assert_eq!(perm.len(), 9);
        assert_eq!(perm[0], 4, "center group should be first; got {:?}", perm);
        // Permutation property: every index in [0..9) appears exactly once.
        let mut sorted = perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0u32..9).collect::<Vec<_>>());
    }

    #[test]
    fn test_natural_coeff_order_8x8() {
        // Must match jxl-rs golden data and our COEFF_ORDER_8X8
        let order = natural_coeff_order(1, 1);
        assert_eq!(order.len(), 64);

        let expected: [u32; 64] = [
            0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34,
            27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37,
            44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
        ];
        assert_eq!(order, expected);

        // Must match our existing COEFF_ORDER_8X8
        let existing = super::super::ac_group::COEFF_ORDER_8X8;
        assert_eq!(order, &existing[..]);
    }

    #[test]
    fn test_natural_coeff_order_8x16() {
        // 2x1 covered blocks (after CoefficientLayout normalization)
        let order = natural_coeff_order(2, 1);
        assert_eq!(order.len(), 128);

        let expected: [u32; 128] = [
            0, 1, 16, 2, 3, 17, 32, 18, 4, 5, 19, 33, 48, 34, 20, 6, 7, 21, 35, 49, 64, 50, 36, 22,
            8, 9, 23, 37, 51, 65, 80, 66, 52, 38, 24, 10, 11, 25, 39, 53, 67, 81, 96, 82, 68, 54,
            40, 26, 12, 13, 27, 41, 55, 69, 83, 97, 112, 98, 84, 70, 56, 42, 28, 14, 15, 29, 43,
            57, 71, 85, 99, 113, 114, 100, 86, 72, 58, 44, 30, 31, 45, 59, 73, 87, 101, 115, 116,
            102, 88, 74, 60, 46, 47, 61, 75, 89, 103, 117, 118, 104, 90, 76, 62, 63, 77, 91, 105,
            119, 120, 106, 92, 78, 79, 93, 107, 121, 122, 108, 94, 95, 109, 123, 124, 110, 111,
            125, 126, 127,
        ];
        assert_eq!(order, expected);

        // Must match our existing COEFF_ORDER_8X16
        let existing = super::super::ac_group::COEFF_ORDER_8X16;
        assert_eq!(order, &existing[..]);
    }

    #[test]
    fn test_natural_coeff_order_16x16() {
        // 2x2 covered blocks
        let order = natural_coeff_order(2, 2);
        assert_eq!(order.len(), 256);

        // Must match our existing COEFF_ORDER_16X16
        let existing = super::super::ac_group::COEFF_ORDER_16X16;
        assert_eq!(order, &existing[..]);
    }

    #[test]
    fn test_natural_coeff_order_lut_inverse() {
        // LUT must be inverse of order
        for &(cx, cy) in &[(1, 1), (2, 1), (2, 2)] {
            let order = natural_coeff_order(cx, cy);
            let lut = natural_coeff_order_lut(cx, cy);
            assert_eq!(order.len(), lut.len());

            for (i, &pos) in order.iter().enumerate() {
                assert_eq!(
                    lut[pos as usize], i as u32,
                    "LUT inverse failed at i={}, pos={} for {}x{}",
                    i, pos, cx, cy
                );
            }
        }
    }

    #[test]
    fn test_coeff_order_context() {
        assert_eq!(coeff_order_context(0), 0);
        assert_eq!(coeff_order_context(1), 1); // 1 + floor_log2(1) = 1 + 0 = 1
        assert_eq!(coeff_order_context(2), 2); // 1 + floor_log2(2) = 1 + 1 = 2
        assert_eq!(coeff_order_context(3), 2); // 1 + floor_log2(3) = 1 + 1 = 2
        assert_eq!(coeff_order_context(4), 3); // 1 + floor_log2(4) = 1 + 2 = 3
        assert_eq!(coeff_order_context(7), 3);
        assert_eq!(coeff_order_context(8), 4);
        assert_eq!(coeff_order_context(15), 4);
        assert_eq!(coeff_order_context(16), 5);
        assert_eq!(coeff_order_context(31), 5);
        assert_eq!(coeff_order_context(32), 6);
        assert_eq!(coeff_order_context(63), 6);
        assert_eq!(coeff_order_context(64), 7);
        assert_eq!(coeff_order_context(128), 7); // clamped to 7
        assert_eq!(coeff_order_context(1000), 7);
    }

    #[test]
    fn test_lehmer_code_identity() {
        // Identity permutation [0,1,2,3,4] -> all-zero Lehmer code
        let perm: Vec<u32> = (0..5).collect();
        let code = compute_lehmer_code(&perm);
        assert_eq!(code, vec![0, 0, 0, 0, 0]);
    }

    #[test]
    fn test_lehmer_code_reverse() {
        // Reverse permutation [4,3,2,1,0]
        let perm = vec![4u32, 3, 2, 1, 0];
        let code = compute_lehmer_code(&perm);
        assert_eq!(code, vec![4, 3, 2, 1, 0]);
    }

    #[test]
    fn test_lehmer_code_known() {
        // Known example from jxl-rs tests:
        // Permutation [2, 4, 0, 1, 3] has Lehmer code [2, 3, 0, 0, 0]
        let perm = vec![2u32, 4, 0, 1, 3];
        let code = compute_lehmer_code(&perm);
        assert_eq!(code, vec![2, 3, 0, 0, 0]);
    }

    #[test]
    fn test_lehmer_code_jxl_rs_golden() {
        // From jxl-rs test: expected permutation [0,1,2,3,5,6,8,10,11,15,4,9,7,12,13,14]
        // The Lehmer code of the part after skip=4 is:
        // Permuted slice [5,6,8,10,11,15,4,9,7,12,13,14] with Lehmer code [1,1,2,3,3,6,0,1]
        // But compute_lehmer_code operates on the full permutation as indices [0..n)
        // So we need to set up the test correctly.
        //
        // The full permutation is [0,1,2,3,5,6,8,10,11,15,4,9,7,12,13,14]
        let full_perm = vec![0u32, 1, 2, 3, 5, 6, 8, 10, 11, 15, 4, 9, 7, 12, 13, 14];
        let code = compute_lehmer_code(&full_perm);
        // First 4 are identity, so their Lehmer codes are 0
        assert_eq!(code[0], 0);
        assert_eq!(code[1], 0);
        assert_eq!(code[2], 0);
        assert_eq!(code[3], 0);
        // Elements 4-11 should have Lehmer code [1,1,2,3,3,6,0,1]
        assert_eq!(&code[4..12], &[1, 1, 2, 3, 3, 6, 0, 1]);
    }

    #[test]
    fn test_tokenize_natural_order_produces_minimal_tokens() {
        // When order equals natural order, Lehmer code is all-zeros.
        // Tokenization should produce one token (end=0) per channel.
        let natural = natural_coeff_order(1, 1);
        let mut orders = vec![vec![Vec::new(); 3]; NUM_ORDER_BUCKETS];
        for order in &mut orders[0] {
            *order = natural.clone();
        }
        let used_orders = 1u32; // bucket 0

        let tokens = tokenize_coeff_orders(&orders, used_orders);
        // 3 channels, each should have exactly 1 token (end=0)
        assert_eq!(tokens.len(), 3);
        for t in &tokens {
            assert_eq!(t.value, 0, "Natural order should produce end=0");
        }
    }

    #[test]
    fn test_strategy_bucket() {
        assert_eq!(strategy_bucket(0), 0); // DCT8 -> bucket 0
        assert_eq!(strategy_bucket(4), 2); // DCT16X16 -> bucket 2
        assert_eq!(strategy_bucket(6), 4); // DCT8X16 -> bucket 4
        assert_eq!(strategy_bucket(7), 4); // DCT16X8 -> bucket 4
    }

    #[test]
    fn test_compute_custom_orders_all_zero_image() {
        // For an all-zero quantized image, all positions have the same zero count.
        // Stable sort should preserve natural order, so no custom order is needed.
        let xsize_blocks = 8;
        let ysize_blocks = 8;

        // Create all-zero quantized blocks
        let quant_ac: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3] = [
            vec![vec![[0i32; DCT_BLOCK_SIZE]; xsize_blocks]; ysize_blocks],
            vec![vec![[0i32; DCT_BLOCK_SIZE]; xsize_blocks]; ysize_blocks],
            vec![vec![[0i32; DCT_BLOCK_SIZE]; xsize_blocks]; ysize_blocks],
        ];

        // All DCT8 strategy
        let ac_strategy = AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks);

        let counts =
            count_zero_coefficients(&quant_ac, &ac_strategy, xsize_blocks, ysize_blocks, false)
                .expect("infallible-alloc path never returns Err");
        let (_, used_orders) = compute_custom_orders(&counts);

        // All-zero should produce natural order (no custom needed)
        assert_eq!(
            used_orders, 0,
            "All-zero image should not need custom orders"
        );
    }

    /// Synthetic regression coverage for the 2026-08-25 fleetbench
    /// `encoder_panic` investigation: a coredump-verified backtrace showed
    /// the process aborting (SIGABRT, "memory allocation of N bytes
    /// failed") inside this function's small per-band scratch buckets when
    /// the allocator was genuinely starved (reproduced locally via
    /// `ulimit -v`, not a data-dependent blowup — the buckets are fixed,
    /// tiny sizes regardless of image content). `count_zero_coefficients`
    /// now takes a `fallible` flag; this test exercises the multi-band
    /// path (>16 block-rows, so it goes through
    /// `crate::parallel::parallel_map_result` + `merge_into`, not just
    /// the single-band shortcut) with mixed AC strategies and confirms:
    /// (1) `fallible=false` and `fallible=true` are byte-identical on a
    ///     small image with plenty of memory (the toggle changes only the
    ///     allocation *mechanism*, matching
    ///     `test_standard_encode_fallible_alloc_toggle` in `api/tests.rs`);
    /// (2) the underlying helpers return `Err` instead of aborting when an
    ///     allocation genuinely cannot be satisfied.
    #[test]
    fn fallible_alloc_toggle_is_byte_identical_multiband() {
        // 24 block-rows / 12 block-cols so xsize_blocks/ysize_blocks >= 5
        // (fires the caller's gate) AND ysize_blocks > 16 (fires the
        // multi-band parallel_map_result + merge_into path, not just the
        // ysize_blocks <= 1 shortcut).
        let xsize_blocks = 12;
        let ysize_blocks = 24;

        // Deterministic pseudo-random-ish AC coefficients so buckets get a
        // realistic mix of zero and nonzero positions (an all-zero image
        // exercises less of the code than a content-bearing one).
        let mut quant_ac: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3] = [
            vec![vec![[0i32; DCT_BLOCK_SIZE]; xsize_blocks]; ysize_blocks],
            vec![vec![[0i32; DCT_BLOCK_SIZE]; xsize_blocks]; ysize_blocks],
            vec![vec![[0i32; DCT_BLOCK_SIZE]; xsize_blocks]; ysize_blocks],
        ];
        let mut seed = 0x1234_5678u32;
        for plane in &mut quant_ac {
            for row in plane.iter_mut() {
                for block in row.iter_mut() {
                    for coeff in block.iter_mut() {
                        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                        *coeff = ((seed >> 16) % 3) as i32 - 1; // -1, 0, or 1
                    }
                }
            }
        }

        // All DCT8 strategy keeps this test focused on the fallible-alloc
        // plumbing rather than AC-strategy dispatch.
        let ac_strategy = AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks);

        let infallible =
            count_zero_coefficients(&quant_ac, &ac_strategy, xsize_blocks, ysize_blocks, false)
                .expect("infallible-alloc path never returns Err");
        let fallible =
            count_zero_coefficients(&quant_ac, &ac_strategy, xsize_blocks, ysize_blocks, true)
                .expect("fallible-alloc path has plenty of memory here — must still succeed");

        assert_eq!(
            infallible, fallible,
            "fallible-alloc toggle must not change count_zero_coefficients output"
        );
    }

    #[test]
    fn vec_i64_zeroed_fallible_errors_instead_of_aborting_on_absurd_size() {
        // A size this large can never be satisfied regardless of real
        // available memory (it overflows well past any real machine's
        // address space) — `try_reserve` detects this deterministically
        // via a capacity-overflow check before ever asking the OS
        // allocator, so this is a portable, environment-independent way
        // to prove the fallible path returns `Err` instead of the
        // infallible path's `handle_alloc_error` abort.
        let huge = usize::MAX / 4;
        let err = crate::budget::vec_i64_zeroed_fallible(true, huge)
            .expect_err("an unsatisfiable size must error, not abort, when fallible=true");
        // Sanity: it's actually the OOM variant, not some unrelated error.
        assert!(
            matches!(err, crate::error::Error::OutOfMemory(_)),
            "expected Error::OutOfMemory, got {err:?}"
        );
    }

    #[test]
    fn resize_i64_zeroed_fallible_errors_instead_of_aborting_on_absurd_size() {
        let mut v: Vec<i64> = vec![0; 4];
        let huge = usize::MAX / 4;
        let err = crate::budget::resize_i64_zeroed_fallible(&mut v, huge, true)
            .expect_err("an unsatisfiable resize must error, not abort, when fallible=true");
        assert!(
            matches!(err, crate::error::Error::OutOfMemory(_)),
            "expected Error::OutOfMemory, got {err:?}"
        );
        // The vec must be left in a valid (if unchanged) state — no
        // partial/corrupted resize.
        assert_eq!(v, vec![0i64; 4]);
    }
}

#[cfg(test)]
mod toc_permutation_contract {
    use super::*;

    /// Finding 3 of docs/STREAMING_CONTAINER_CONSTRAINTS.md: `HfGlobal` must
    /// stay ahead of every AC group. Pinned here because nothing asserted it
    /// before, and the streaming refactor (#11 chunk 8) permutes this TOC.
    #[test]
    fn hf_global_never_moves_behind_the_ac_groups() {
        for (gx, gy) in [(1usize, 1usize), (2, 2), (3, 3), (4, 2), (5, 7)] {
            let num_groups = gx * gy;
            for num_dc_groups in [1usize, 2, 4, 30] {
                let order = compute_center_first_ac_permutation(
                    gx,
                    gy,
                    (gx as u32 * 256) / 2,
                    (gy as u32 * 256) / 2,
                );
                let perm = build_center_first_toc_permutation(num_dc_groups, num_groups, &order);

                let prefix_len = 2 + num_dc_groups;
                assert_eq!(perm.len(), prefix_len + num_groups);

                // 1. The prefix is identity: dc_global, every dc_group, and
                //    ac_global (HfGlobal) keep their logical positions.
                for (i, &at) in perm.iter().enumerate().take(prefix_len) {
                    assert_eq!(
                        at, i as u32,
                        "{gx}x{gy} dc={num_dc_groups}: prefix index {i} moved -- \
                         this breaks progressive decode and mid-frame cancellation"
                    );
                }

                // 2. HfGlobal specifically lands before EVERY AC group on disk.
                let hf_global_on_disk = perm[1 + num_dc_groups];
                for (logical, &on_disk) in perm.iter().enumerate().skip(prefix_len) {
                    assert!(
                        hf_global_on_disk < on_disk,
                        "{gx}x{gy} dc={num_dc_groups}: HfGlobal at {hf_global_on_disk} \
                         is not before AC group (logical {logical}) at {on_disk}"
                    );
                }

                // 3. It is a genuine bijection -- a permutation that dropped or
                //    duplicated a slot would silently corrupt the TOC.
                let mut seen = perm.clone();
                seen.sort_unstable();
                assert!(
                    seen.iter().enumerate().all(|(i, &v)| v == i as u32),
                    "{gx}x{gy} dc={num_dc_groups}: permutation is not a bijection"
                );
            }
        }
    }
}
