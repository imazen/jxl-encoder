// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Content-adaptive VarDCT block-context split/merge planner (ISO/IEC 18181-1 §7.3).
//!
//! Starts from the 15-context default `(channel, order_id)` partition, evaluates
//! splitting each base context across a single quantization-field threshold using
//! exact division-free Shannon entropy over all `(nonzero_bucket + zero_density)`
//! sub-contexts, and dynamically merges the minimum-KL-divergence pair of unsplit
//! chroma contexts whenever the 16-context spec ceiling is reached.

use super::{
    BlockCtxMap, LIBJXL_DEFAULT_CTX_MAP, MAX_BLOCK_CTXS, NON_ZERO_BUCKETS,
    NUM_BLOCK_CTXS_LIBJXL_DEFAULT as BASE_CTXS, ZERO_DENSITY_CONTEXT_COUNT,
};
use crate::budget::{MemoryBudget, try_alloc_vec};
use crate::entropy_coding::{
    extraslow_prices::shannon_bits_u64, hybrid_uint::HybridUintConfig, token::Token,
};
use crate::error::{Result, check_stop};
use alloc::{sync::Arc, vec::Vec};

/// Two quantization-field classes (`<= qf_threshold` and `> qf_threshold`) per base context.
const FINE_CTXS: usize = BASE_CTXS * 2;
const SUB_CTXS_PER_BLOCK: usize = NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT;
const FINE_NZ_COUNT: usize = FINE_CTXS * NON_ZERO_BUCKETS;
const TOTAL_FINE_SUB_CTXS: usize = FINE_CTXS * SUB_CTXS_PER_BLOCK;

/// Base contexts `0..7` belong to luma (Y); `7..15` belong to chroma (X, B).
const LUMA_FINE_MASK: u32 = (1u32 << (7 * 2)) - 1;
const EVEN_BITS_MASK: u32 = 0x5555_5555;
const ODD_BITS_MASK: u32 = 0xAAAA_AAAA;

const ALPHABET_SIZE: usize = 128;
const TOKEN_STRIDE: usize = 4;

/// Overhead margins hedging Shannon proxy entropy against final ANS clustering cost.
const SPLIT_SIGNALLING_BITS: f64 = 800.0;
const MERGE_CHURN_BITS: f64 = 300.0;
const GAIN_SAFETY_FACTOR: f64 = 1.3;
const MIN_PROPOSAL_NET_BITS: f64 = 4096.0;

/// Finalized block-context plan mapping 30 fine `(base, qf_class)` IDs into `<= 16` contexts.
pub(in crate::vardct) struct Plan {
    num_final: usize,
    fine_to_final: [u8; FINE_CTXS],
    qf_threshold: Option<u32>,
}

impl Plan {
    pub(in crate::vardct) fn baseline() -> Self {
        Self {
            num_final: BASE_CTXS,
            fine_to_final: core::array::from_fn(|fine| (fine >> 1) as u8),
            qf_threshold: None,
        }
    }

    pub(in crate::vardct) fn block_map(&self) -> BlockCtxMap {
        let qf_classes = if self.qf_threshold.is_some() { 2 } else { 1 };
        let mut ctx_map = Vec::with_capacity(LIBJXL_DEFAULT_CTX_MAP.len() * qf_classes);
        for &base in &LIBJXL_DEFAULT_CTX_MAP {
            let offset = usize::from(base) * 2;
            ctx_map.extend_from_slice(&self.fine_to_final[offset..offset + qf_classes]);
        }
        BlockCtxMap {
            dc_thresholds: Default::default(),
            qf_thresholds: self.qf_threshold.into_iter().collect(),
            ctx_map,
            num_dc_ctxs: 1,
            num_ctxs: self.num_final,
        }
    }

    #[inline]
    pub(in crate::vardct) fn remap(&self, fine_ac_ctx: u32) -> u32 {
        let idx = fine_ac_ctx as usize;
        if idx < FINE_NZ_COUNT {
            let nz_bucket = idx / FINE_CTXS;
            let fine_blk = idx % FINE_CTXS;
            (nz_bucket * self.num_final + usize::from(self.fine_to_final[fine_blk])) as u32
        } else {
            let zd_rel = idx - FINE_NZ_COUNT;
            let fine_blk = zd_rel / ZERO_DENSITY_CONTEXT_COUNT;
            let zd_slot = zd_rel % ZERO_DENSITY_CONTEXT_COUNT;
            (self.num_final * NON_ZERO_BUCKETS
                + usize::from(self.fine_to_final[fine_blk]) * ZERO_DENSITY_CONTEXT_COUNT
                + zd_slot) as u32
        }
    }
}

/// True when `mask` contains exactly one unsplit `(2*b, 2*b + 1)` fine-context pair.
#[inline]
const fn is_splittable_pair(mask: u32) -> bool {
    if mask.count_ones() != 2 {
        return false;
    }
    let lo = mask.trailing_zeros();
    (lo & 1) == 0 && (mask >> lo) == 0b11
}

/// True when `mask` is a nonempty union of whole unsplit chroma pairs (`fine >= 14`).
#[inline]
const fn is_unsplit_chroma(mask: u32) -> bool {
    mask != 0
        && (mask & LUMA_FINE_MASK) == 0
        && ((mask & EVEN_BITS_MASK) << 1) == (mask & ODD_BITS_MASK)
}

/// Sampled per-(fine AC sub-context, HybridUint symbol) token histogram.
/// Extra bits are omitted because they depend only on token values and cancel
/// identically in every context split gain or merge KL-divergence loss.
struct SubContextHistograms {
    counts: Vec<u32>,
}

impl SubContextHistograms {
    fn accumulate(&mut self, stream: &[Token], stop: Option<&dyn enough::Stop>) -> Result<()> {
        let cfg = HybridUintConfig::default_config();
        for chunk in stream.chunks(4096) {
            check_stop(stop)?;
            for tok in chunk.iter().step_by(TOKEN_STRIDE) {
                let (sym, _, _) = cfg.encode(tok.value);
                let base = tok.context() as usize * ALPHABET_SIZE;
                self.counts[base + sym as usize] += 1;
            }
        }
        Ok(())
    }

    /// Exact Shannon entropy (bits, on the sampled stream) of pooling all fine
    /// block contexts in `fine_mask` across all 495 AC sub-context slots.
    fn pooled_entropy_bits(&self, fine_mask: u32) -> f64 {
        let mut total_bits = 0.0f64;
        let mut merged = [0u64; ALPHABET_SIZE];

        // 1. Nonzero-count bucket sub-contexts (`0..NON_ZERO_BUCKETS`).
        for nz in 0..NON_ZERO_BUCKETS {
            let row_base = nz * FINE_CTXS;
            total_bits += self.slot_entropy(fine_mask, &mut merged, |fine| row_base + fine);
        }

        // 2. Zero-density sub-contexts (`0..ZERO_DENSITY_CONTEXT_COUNT`).
        for zd in 0..ZERO_DENSITY_CONTEXT_COUNT {
            total_bits += self.slot_entropy(fine_mask, &mut merged, |fine| {
                FINE_NZ_COUNT + fine * ZERO_DENSITY_CONTEXT_COUNT + zd
            });
        }
        total_bits
    }

    #[inline]
    fn slot_entropy(
        &self,
        mut mask: u32,
        merged: &mut [u64; ALPHABET_SIZE],
        sub_ctx: impl Fn(usize) -> usize,
    ) -> f64 {
        if mask.count_ones() == 1 {
            let fine = mask.trailing_zeros() as usize;
            let ctx = sub_ctx(fine);
            let row = &self.counts[ctx * ALPHABET_SIZE..(ctx + 1) * ALPHABET_SIZE];
            return crate::entropy_coding::extraslow_prices::shannon_bits_u32(row);
        }
        merged.fill(0);
        let mut nonempty = false;
        while mask != 0 {
            let fine = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let ctx = sub_ctx(fine);
            let row = &self.counts[ctx * ALPHABET_SIZE..(ctx + 1) * ALPHABET_SIZE];
            for (dst, &src) in merged.iter_mut().zip(row) {
                if src != 0 {
                    *dst += u64::from(src);
                    nonempty = true;
                }
            }
        }
        if nonempty {
            shannon_bits_u64(merged)
        } else {
            0.0
        }
    }
}

/// Propose a content-adaptive VarDCT block-context map if greedy split/merge
/// improves predicted AC entropy by at least [`MIN_PROPOSAL_NET_BITS`].
pub(in crate::vardct) fn propose(
    streams: &[Vec<Token>],
    qf_threshold: u32,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<Plan>> {
    let slices: Vec<&[Token]> = streams.iter().map(Vec::as_slice).collect();
    propose_slices(&slices, qf_threshold, budget, stop)
}

pub(in crate::vardct) fn propose_slices(
    streams: &[&[Token]],
    qf_threshold: u32,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<Plan>> {
    let (counts, _guard) = try_alloc_vec(budget, TOTAL_FINE_SUB_CTXS * ALPHABET_SIZE)?;
    let mut hists = SubContextHistograms { counts };
    for &stream in streams {
        hists.accumulate(stream, stop)?;
    }

    // Active groups stored on the stack as bitmasks over the 30 fine contexts.
    let mut groups = [0u32; MAX_BLOCK_CTXS];
    let mut group_bits = [0.0f64; MAX_BLOCK_CTXS];
    let mut num_groups = BASE_CTXS;
    for base in 0..BASE_CTXS {
        let mask = 0b11u32 << (base * 2);
        groups[base] = mask;
        group_bits[base] = hists.pooled_entropy_bits(mask);
    }

    // Precompute singleton fine-context entropies once.
    let singleton_bits: [f64; FINE_CTXS] =
        core::array::from_fn(|fine| hists.pooled_entropy_bits(1u32 << fine));

    // Cache pooled entropy for dynamically evaluated chroma union masks.
    let mut pair_cache: Vec<(u32, f64)> = Vec::with_capacity(32);
    let mut total_net_bits = 0.0f64;

    loop {
        check_stop(stop)?;

        // Find the splittable base pair with maximum Shannon entropy reduction.
        let mut best_split: Option<(usize, f64)> = None;
        for idx in 0..num_groups {
            let mask = groups[idx];
            if !is_splittable_pair(mask) {
                continue;
            }
            let lo = mask.trailing_zeros() as usize;
            let gain = group_bits[idx] - singleton_bits[lo] - singleton_bits[lo + 1];
            if gain > 0.0 && best_split.is_none_or(|(_, g)| gain > g) {
                best_split = Some((idx, gain));
            }
        }
        let Some((split_idx, raw_gain)) = best_split else {
            break;
        };
        let scaled_gain = raw_gain * TOKEN_STRIDE as f64;

        // If at the 16-context spec ceiling, find the minimum-KL-divergence pair
        // of distinct unsplit chroma groups to merge so we free one context slot.
        let merge_plan = if num_groups < MAX_BLOCK_CTXS {
            None
        } else {
            let mut best_merge: Option<(usize, usize, f64, f64)> = None;
            for i in 0..num_groups {
                if i == split_idx || !is_unsplit_chroma(groups[i]) {
                    continue;
                }
                for j in (i + 1)..num_groups {
                    if j == split_idx || !is_unsplit_chroma(groups[j]) {
                        continue;
                    }
                    let union_mask = groups[i] | groups[j];
                    let union_bits = if let Some(&(_, cached)) =
                        pair_cache.iter().find(|&&(m, _)| m == union_mask)
                    {
                        cached
                    } else {
                        let bits = hists.pooled_entropy_bits(union_mask);
                        pair_cache.push((union_mask, bits));
                        bits
                    };
                    let kl_loss =
                        (union_bits - group_bits[i] - group_bits[j]) * TOKEN_STRIDE as f64;
                    if best_merge.is_none_or(|(_, _, best_loss, _)| kl_loss < best_loss) {
                        best_merge = Some((i, j, kl_loss, union_bits));
                    }
                }
            }
            match best_merge {
                Some(m) => Some(m),
                None => break,
            }
        };

        let net_gain = match merge_plan {
            None => scaled_gain - SPLIT_SIGNALLING_BITS * GAIN_SAFETY_FACTOR,
            Some((_, _, kl_loss, _)) => {
                scaled_gain - kl_loss - MERGE_CHURN_BITS * GAIN_SAFETY_FACTOR
            }
        };
        if net_gain <= 0.0 {
            break;
        }
        total_net_bits += net_gain;

        // Apply optional chroma merge (i < j), replacing slot `i` and compacting `j`.
        let split_mask = groups[split_idx];
        if let Some((i, j, _, union_bits)) = merge_plan {
            groups[i] |= groups[j];
            group_bits[i] = union_bits;
            num_groups -= 1;
            groups[j] = groups[num_groups];
            group_bits[j] = group_bits[num_groups];
        }

        // Split the chosen pair into its two singletons.
        let cur_pos = groups[..num_groups]
            .iter()
            .position(|&m| m == split_mask)
            .expect("split mask remains active");
        let lo = split_mask.trailing_zeros() as usize;
        groups[cur_pos] = 1u32 << lo;
        group_bits[cur_pos] = singleton_bits[lo];
        groups[num_groups] = 1u32 << (lo + 1);
        group_bits[num_groups] = singleton_bits[lo + 1];
        num_groups += 1;
    }

    if total_net_bits < MIN_PROPOSAL_NET_BITS {
        return Ok(None);
    }

    // Order final context IDs canonically by smallest member fine context.
    groups[..num_groups].sort_unstable_by_key(|&mask| mask.trailing_zeros());
    let mut fine_to_final = [0u8; FINE_CTXS];
    for (final_id, &mask) in groups[..num_groups].iter().enumerate() {
        let mut m = mask;
        while m != 0 {
            let fine = m.trailing_zeros() as usize;
            m &= m - 1;
            fine_to_final[fine] = final_id as u8;
        }
    }

    Ok(Some(Plan {
        num_final: num_groups,
        fine_to_final,
        qf_threshold: Some(qf_threshold),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_context_remap_matches_signaled_contexts() {
        let lo = vec![Token::new(0, 0); 32_768];
        let hi = vec![Token::new(1, 9); 32_768];
        let plan = propose(&[lo, hi], 5, None, None)
            .unwrap()
            .expect("separated populations repay one context split");
        let fine = BlockCtxMap::extraslow_price_contexts(&[5, 5, 6, 6]);
        for plan in [Plan::baseline(), plan] {
            let emitted = plan.block_map();
            for channel in 0..3 {
                for raw in 0..24 {
                    for q in [5, 6] {
                        let from = fine.block_context(channel, raw, q);
                        let to = emitted.block_context(channel, raw, q);
                        for nz in 0..NON_ZERO_BUCKETS {
                            let ctx = nz * FINE_CTXS + from;
                            assert_eq!(plan.remap(ctx as u32) as usize, nz * plan.num_final + to);
                        }
                        for density in 0..ZERO_DENSITY_CONTEXT_COUNT {
                            let ctx = fine.zero_density_contexts_offset(from) + density;
                            assert_eq!(
                                plan.remap(ctx as u32) as usize,
                                emitted.zero_density_contexts_offset(to) + density
                            );
                        }
                    }
                }
            }
        }
        assert!(propose(&[], 5, None, None).unwrap().is_none());
    }

    #[test]
    fn dynamic_chroma_merge_allows_multiple_luma_splits_within_spec_cap() {
        // Two strongly separated luma base contexts (0 and 1) require 17 contexts
        // without merging, triggering dynamic minimum-KL chroma merging to stay <= 16.
        let mut stream = Vec::with_capacity(4 * 32_768);
        stream.extend(core::iter::repeat_n(Token::new(0, 0), 32_768));
        stream.extend(core::iter::repeat_n(Token::new(1, 15), 32_768));
        stream.extend(core::iter::repeat_n(Token::new(2, 0), 32_768));
        stream.extend(core::iter::repeat_n(Token::new(3, 15), 32_768));
        let plan = propose(&[stream], 10, None, None)
            .unwrap()
            .expect("two luma splits should merge two chroma contexts");
        let map = plan.block_map();
        assert!(map.num_ctxs <= MAX_BLOCK_CTXS);
        assert_ne!(plan.fine_to_final[0], plan.fine_to_final[1]);
        assert_ne!(plan.fine_to_final[2], plan.fine_to_final[3]);
    }
}
