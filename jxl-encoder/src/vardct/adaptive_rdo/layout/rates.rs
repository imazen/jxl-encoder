// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Learn transform prices from a fixed-cost pilot using the VarDCT token walk.

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::super::super::ac_context::{
    NON_ZERO_BUCKETS, NUM_BLOCK_CTXS, ZERO_DENSITY_CONTEXT_COUNT, non_zero_context,
    zero_density_context,
};
use super::super::super::ac_strategy::{AcStrategyMap, COVERED_X, COVERED_Y, NUM_RAW_STRATEGIES};
use super::super::super::coeff_order::{
    natural_coeff_order, natural_coeff_order_lut, tokenize_permutation,
};
use super::super::super::common::pack_signed;
use super::{BlockRegion, Search};
use crate::budget::{BudgetGuard, MemoryBudget, vec_with_capacity_fallible};
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::error::{Result, check_stop};

const SYMBOLS: usize = 64;
const CONTEXTS: usize = NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT;
const ROWS: usize = 3 * 2 * CONTEXTS;
const COUNT_SEPARATION: usize = NON_ZERO_BUCKETS * SYMBOLS;
const POOL_WEIGHT: f32 = 64.0;
const POOL_FLOOR: f32 = 0.5;
const PRIOR_BLOCKS: usize = 256;
const HYBRID_UINT: HybridUintConfig = HybridUintConfig::new(4, 2, 0);

struct Table {
    bits: Vec<f32>,
    rows: Vec<u16>,
    scans: [Vec<u32>; 3],
    minimum: std::sync::OnceLock<[[f32; 2]; 3]>,
    _budget: BudgetGuard,
}

pub(super) struct Rates {
    tables: [Option<Table>; NUM_RAW_STRATEGIES],
    threshold: u8,
    norm: f32,
}

#[derive(Clone, Copy)]
pub(in crate::vardct::adaptive_rdo) struct Quote<'a> {
    table: &'a Table,
    hi: bool,
    norm: f32,
    calibration: f32,
}

impl Quote<'_> {
    pub(in crate::vardct::adaptive_rdo) fn channel(
        self,
        c: usize,
        levels: &[i32],
        covered: usize,
    ) -> f32 {
        self.table.channel_bits(c, levels, covered, self.hi)
    }

    pub(in crate::vardct::adaptive_rdo) fn scale_bits(self, bits: f32) -> f32 {
        (bits * self.norm) * self.calibration
    }

    pub(super) fn minimum(self, covered: usize) -> f32 {
        let bits = self.table.minimum.get_or_init(|| {
            core::array::from_fn(|c| {
                core::array::from_fn(|hi| self.table.minimum_channel(c, hi, covered))
            })
        });
        self.scale_bits(
            bits.iter()
                .map(|by_class| by_class[usize::from(self.hi)])
                .sum::<f32>(),
        )
        .next_down()
    }
}

impl Rates {
    pub(super) fn learn(
        source: &mut Search<'_>,
        region: BlockRegion,
        layout: &AcStrategyMap,
        strategies: &[u8],
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let mut histogram = [0; 256];
        for y in region.y..region.y + region.h {
            let offset = y * source.width + region.x;
            for &q in &source.quant[offset..offset + region.w] {
                histogram[q as usize] += 1;
            }
        }
        let half = region.w * region.h / 2;
        let mut below = 0;
        let threshold = histogram
            .iter()
            .position(|&count| {
                below += count;
                below > half
            })
            .unwrap_or(0) as u8;
        let mut prices = Self {
            tables: core::array::from_fn(|_| None),
            threshold,
            norm: 1.0,
        };
        for &strategy in strategies {
            check_stop(stop)?;
            if let Some((table, normalization)) =
                learn_table(source, region, layout, strategy, threshold, budget, stop)?
            {
                prices.tables[strategy as usize] = Some(table);
                if strategy == 0 {
                    prices.norm = normalization;
                }
            }
        }
        Ok(prices)
    }

    pub(super) fn quote(&self, strategy: u8, raw: u8, distance: f32) -> Option<Quote<'_>> {
        Some(Quote {
            table: self.tables[strategy as usize].as_ref()?,
            hi: raw > self.threshold,
            norm: self.norm,
            calibration: calibration(strategy, distance),
        })
    }
}

impl Table {
    fn row(&self, context: usize) -> &[f32] {
        &self.bits[usize::from(self.rows[context]) * SYMBOLS..][..SYMBOLS]
    }

    fn minimum_channel(&self, channel: usize, hi: usize, covered: usize) -> f32 {
        let base = (channel * 2 + hi) * CONTEXTS;
        let min_coefficient = (NON_ZERO_BUCKETS..CONTEXTS)
            .flat_map(|context| self.row(base + context)[1..].iter().copied())
            .fold(f32::INFINITY, f32::min) as f64;
        let max_nonzero = 63 * covered;
        let rounding = 1.0 - (max_nonzero + 2) as f64 * f64::from(f32::EPSILON);
        let mut minimum = self.row(base)[0];
        for count in 1..=max_nonzero {
            let contribution = count as f64 * min_coefficient;
            if contribution * rounding >= f64::from(minimum) {
                break;
            }
            let predicted = count.div_ceil(covered).min(32);
            let ctx = non_zero_context(predicted, 0) / NUM_BLOCK_CTXS;
            let (symbol, extra) = token(count as u32);
            let price = self.row(base + ctx)[symbol] + extra;
            let bound = (((f64::from(price) + contribution) * rounding) as f32).next_down();
            minimum = minimum.min(bound);
        }
        minimum
    }

    fn channel_bits(&self, channel: usize, levels: &[i32], covered: usize, hi: bool) -> f32 {
        let base = (channel * 2 + usize::from(hi)) * CONTEXTS;
        let mut bits = 0.0;
        walk(levels, covered, &self.scans[channel], |context, value| {
            let (symbol, extra) = token(value);
            bits += self.bits[usize::from(self.rows[base + context]) * SYMBOLS + symbol] + extra;
        });
        bits
    }
}

fn token(value: u32) -> (usize, f32) {
    let (symbol, _, extra) = HYBRID_UINT.encode(value);
    ((symbol as usize).min(SYMBOLS - 1), extra as f32)
}

fn walk(levels: &[i32], covered: usize, scan: &[u32], mut emit: impl FnMut(usize, u32)) {
    // The quantizer already cleared the DC and LF prefix.
    let nonzeros = levels.iter().filter(|&&value| value != 0).count();
    let predicted = nonzeros.div_ceil(covered).min(32);
    emit(
        non_zero_context(predicted, 0) / NUM_BLOCK_CTXS,
        nonzeros as u32,
    );
    let log = covered.trailing_zeros() as usize;
    let mut prev = usize::from(nonzeros <= levels.len() / 16);
    let mut remaining = nonzeros;
    for (position, &i) in scan.iter().enumerate().skip(covered) {
        if remaining == 0 {
            break;
        }
        let q = levels[i as usize];
        let context = zero_density_context(remaining, position, covered, log, prev);
        emit(NON_ZERO_BUCKETS + context, pack_signed(q));
        prev = usize::from(q != 0);
        remaining -= prev;
    }
}

fn too_few(samples: usize, covered: usize) -> bool {
    samples < 4 || samples * covered < 16
}

fn sample_budget(covered: usize) -> usize {
    (1024 / covered).max(32)
}

/// Knuth's multiplicative-hashing constant, 2^32 divided by the golden ratio.
const FIBONACCI_HASH: u32 = 2_654_435_769;

/// Stratified pick of sample `index` out of `count` from `0..total`: split
/// the range into `count` equal strata and pick inside stratum `index` by
/// the high half of the index's Fibonacci hash, which scatters the relative
/// offset from one stratum to the next instead of sampling a fixed phase.
pub(super) fn sample_position(index: usize, count: usize, total: usize) -> usize {
    let first = index * total / count;
    let span = ((index + 1) * total / count - first).max(1);
    let jitter = (index as u32).wrapping_mul(FIBONACCI_HASH) >> 16;
    first + jitter as usize % span
}

#[allow(clippy::too_many_arguments)]
fn learn_table(
    source: &mut Search<'_>,
    region: BlockRegion,
    layout: &AcStrategyMap,
    strategy: u8,
    threshold: u8,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<(Table, f32)>> {
    let w = COVERED_X[strategy as usize];
    let h = COVERED_Y[strategy as usize];
    let (columns, rows) = (region.w / w, region.h / h);
    let (cx, cy) = (w.max(h), w.min(h));
    let covered = w * h;
    let size = covered * 64;
    let total = columns * rows;
    if too_few(total.min(sample_budget(covered)), covered) {
        return Ok(None);
    }
    let mut chosen = vec_with_capacity_fallible(budget.is_some(), (region.w * region.h) / covered)?;
    for y in region.y..region.y + region.h {
        for x in region.x..region.x + region.w {
            if x + w <= region.x + region.w
                && y + h <= region.y + region.h
                && layout.is_first(x, y)
                && layout.raw_strategy(x, y) == strategy
            {
                chosen.push((x, y));
            }
        }
    }
    if too_few(chosen.len(), covered) {
        chosen.clear();
    }
    let available = if chosen.is_empty() {
        total
    } else {
        chosen.len()
    };
    let samples = available.min(sample_budget(covered));
    let any_site = |index| {
        (
            region.x + index % columns * w,
            region.y + index / columns * h,
        )
    };
    let temporary = (samples + 1) * 3 * size * size_of::<i32>();
    let _temporary = MemoryBudget::reserve_opt(budget, temporary as u64)?;
    let mut levels = vec_with_capacity_fallible(budget.is_some(), samples * 3 * size)?;
    levels.resize(samples * 3 * size, 0);
    let mut classes = vec_with_capacity_fallible(budget.is_some(), samples)?;
    for (i, block) in levels.chunks_exact_mut(3 * size).enumerate() {
        if i % 8 == 0 {
            check_stop(stop)?;
        }
        let index = sample_position(i, samples, available);
        let (x, y) = chosen
            .get(index)
            .copied()
            .unwrap_or_else(|| any_site(index));
        let raw = source.group_quant(x, y, w, h);
        source.costs.levels(x, y, strategy, raw, block);
        classes.push(raw > threshold);
    }
    let scans = derive_scans(&levels, samples, cx, cy);
    let bytes = ROWS * (SYMBOLS * size_of::<f32>() + size_of::<u16>());
    let price_budget = MemoryBudget::reserve_opt(budget, bytes as u64)?;
    let mut bits = vec_with_capacity_fallible(budget.is_some(), ROWS * SYMBOLS)?;
    bits.resize(ROWS * SYMBOLS, 0.0);
    let mut tally = |block: &[i32], hi: bool, weight: f32| {
        for (channel, values) in block.chunks_exact(size).enumerate() {
            let base = (channel * 2 + usize::from(hi)) * CONTEXTS;
            walk(values, covered, &scans[channel], |context, value| {
                bits[(base + context) * SYMBOLS + token(value).0] += weight;
            });
        }
    };
    for (block, &hi) in levels.chunks_exact(3 * size).zip(&classes) {
        tally(block, hi, 1.0);
    }
    if !chosen.is_empty() {
        let prior = total.min(PRIOR_BLOCKS).min(sample_budget(covered));
        let weight = PRIOR_BLOCKS as f32 / (covered * prior) as f32;
        let mut block = vec_with_capacity_fallible(budget.is_some(), 3 * size)?;
        block.resize(3 * size, 0);
        for i in 0..prior {
            if i % 8 == 0 {
                check_stop(stop)?;
            }
            let (x, y) = any_site(sample_position(i, prior, total));
            let raw = source.group_quant(x, y, w, h);
            source.costs.levels(x, y, strategy, raw, &mut block);
            tally(&block, raw > threshold, weight);
        }
    }
    let rows = price_and_compact(&mut bits, budget)?;
    let table = Table {
        bits,
        rows,
        scans,
        minimum: std::sync::OnceLock::new(),
        _budget: price_budget,
    };
    let mut norm = 1.0;
    if strategy == 0 {
        let inverse = natural_coeff_order_lut(1, 1);
        let (mut fixed, mut learned) = (0.0f64, 0.0f64);
        for (block, &hi) in levels.chunks_exact(3 * size).zip(&classes) {
            for (channel, values) in block.chunks_exact(size).enumerate() {
                fixed += f64::from(fixed_bits(values, &inverse));
                learned += f64::from(table.channel_bits(channel, values, covered, hi));
            }
        }
        if fixed > 1.0 && learned > 1.0 {
            norm = (fixed / learned) as f32;
        }
    }
    Ok(Some((table, norm)))
}

fn fixed_bits(levels: &[i32], scan: &[u32]) -> f32 {
    let (mut nonzeros, mut magnitude, mut last) = (0, 0.0, 0);
    for (&q, &position) in levels.iter().zip(scan) {
        if q != 0 {
            nonzeros += 1;
            magnitude += jxl_simd::fast_log2f(1.0 + q.unsigned_abs() as f32);
            last = last.max(position as usize);
        }
    }
    nonzeros as f32 * 1.6
        + magnitude
        + 0.4 * (1.0 + nonzeros as f32).log2()
        + 0.5 * (last + 1).saturating_sub(1 + nonzeros) as f32
}

fn derive_scans(levels: &[i32], samples: usize, cx: usize, cy: usize) -> [Vec<u32>; 3] {
    let natural = natural_coeff_order(cx, cy);
    let covered = cx * cy;
    if samples < 64 || covered > 16 {
        return [natural.clone(), natural.clone(), natural];
    }
    let area = natural.len();
    let inverse = natural_coeff_order_lut(cx, cy);
    let mut counts: [Vec<u32>; 3] = core::array::from_fn(|_| alloc::vec![0; area]);
    for block in levels.chunks_exact(area * 3) {
        for (channel, values) in block.chunks_exact(area).enumerate() {
            for (count, &value) in counts[channel].iter_mut().zip(values) {
                *count += u32::from(value != 0);
            }
        }
    }
    counts.map(|counts| {
        let mut derived = natural.clone();
        // Sort by descending count; the unique natural rank breaks ties.
        derived[covered..]
            .sort_unstable_by_key(|&i| (u32::MAX - counts[i as usize], inverse[i as usize]));
        let expected_walk = |order: &[u32]| {
            let mut none_after = 1.0;
            let mut expected = 0.0;
            let inverse_count = (samples as f64).recip();
            for &raw in order[covered..].iter().rev() {
                expected += 1.0 - none_after;
                none_after *=
                    1.0 - (f64::from(counts[raw as usize]) * inverse_count).clamp(0.0, 1.0);
            }
            expected
        };
        let gain = expected_walk(&natural) - expected_walk(&derived);
        let zigzag: Vec<_> = derived.iter().map(|&i| inverse[i as usize]).collect();
        let cost = 7.5 * tokenize_permutation(&zigzag, covered, area).len() as f64;
        if gain > 0.0 && gain * samples as f64 * 0.2 > cost {
            derived
        } else {
            natural.clone()
        }
    })
}

fn price_and_compact(bits: &mut Vec<f32>, budget: Option<&Arc<MemoryBudget>>) -> Result<Vec<u16>> {
    let mut empty = [false; ROWS];
    for (empty, row) in empty.iter_mut().zip(bits.as_chunks::<SYMBOLS>().0) {
        *empty = row.iter().all(|&count| count == 0.0);
    }
    for slot in bits.as_chunks_mut::<{ CONTEXTS * SYMBOLS }>().0 {
        let (counts, coefficients) = slot.split_at_mut(COUNT_SEPARATION);
        price_pool(counts);
        price_pool(coefficients);
    }
    let rows = share_empty_rows(&empty, budget)?;
    // Storage indices are handed out in row order, so the rows that own
    // storage move down in place.
    let mut owners = 0;
    for (row, &index) in rows.iter().enumerate() {
        if usize::from(index) == owners {
            bits.copy_within(row * SYMBOLS..(row + 1) * SYMBOLS, owners * SYMBOLS);
            owners += 1;
        }
    }
    bits.truncate(owners * SYMBOLS);
    bits.shrink_to_fit();
    Ok(rows)
}

/// Map each price row to a storage index. All-zero rows carry no evidence,
/// so after pooling every empty row of one channel, class and context half
/// (non-zero counts or coefficient tokens) prices identically and they all
/// share the storage of the first such row.
fn share_empty_rows(empty: &[bool; ROWS], budget: Option<&Arc<MemoryBudget>>) -> Result<Vec<u16>> {
    let mut rows = vec_with_capacity_fallible(budget.is_some(), ROWS)?;
    let mut shared = [u16::MAX; 3 * 2 * 2];
    let mut next = 0u16;
    for (row, &is_empty) in empty.iter().enumerate() {
        let (group, context) = (row / CONTEXTS, row % CONTEXTS);
        let half = 2 * group + usize::from(context >= NON_ZERO_BUCKETS);
        let index = if is_empty && shared[half] != u16::MAX {
            shared[half]
        } else {
            if is_empty {
                shared[half] = next;
            }
            next += 1;
            next - 1
        };
        rows.push(index);
    }
    Ok(rows)
}

fn price_pool(counts: &mut [f32]) {
    let mut pool = [POOL_FLOOR; SYMBOLS];
    for row in counts.as_chunks::<SYMBOLS>().0 {
        for (pooled, &count) in pool.iter_mut().zip(row) {
            *pooled += count;
        }
    }
    let pool_total: f32 = pool.iter().sum();
    for pooled in &mut pool {
        *pooled *= POOL_WEIGHT / pool_total;
    }
    for row in counts.as_chunks_mut::<SYMBOLS>().0 {
        let total = row.iter().sum::<f32>() + POOL_WEIGHT;
        for (count, &pooled) in row.iter_mut().zip(&pool) {
            *count = jxl_simd::fast_log2f(total / (*count + pooled));
        }
    }
}

fn calibration(strategy: u8, distance: f32) -> f32 {
    use super::super::super::ac_strategy::*;
    use super::super::madd;
    let row: [f32; 3] = match strategy {
        RAW_STRATEGY_DCT16X16 | RAW_STRATEGY_DCT32X8 | RAW_STRATEGY_DCT8X32 => [0.98, 0.99, 0.92],
        RAW_STRATEGY_DCT32X32 | RAW_STRATEGY_DCT32X16 | RAW_STRATEGY_DCT16X32 => [1.0, 0.93, 0.83],
        RAW_STRATEGY_DCT64X64 | RAW_STRATEGY_DCT64X32 | RAW_STRATEGY_DCT32X64 => [0.98, 0.88, 0.74],
        _ => return 1.0,
    };
    if distance <= 1.5 {
        row[0]
    } else if distance <= 2.5 {
        madd(distance - 1.5, row[1] - row[0], row[0])
    } else if distance <= 4.75 {
        madd((distance - 2.5) / 2.25, row[2] - row[1], row[1])
    } else {
        row[2]
    }
}
