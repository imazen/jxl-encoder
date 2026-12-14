// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fit legal AC block contexts from the coefficient symbols the writer will
//! code. A fine map records distinct channel, transform order and quant-field
//! classes. The writer can evaluate compact plans by remapping these tokens.

use alloc::collections::BinaryHeap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::ac_context::{
    BlockCtxMap, MAX_BLOCK_CTXS, NON_ZERO_BUCKETS, ZERO_DENSITY_CONTEXT_COUNT,
};
use super::coeff_order::{
    NUM_ORDER_BUCKETS, compute_custom_orders_with_options, tokenize_coeff_orders,
};
use super::common::DCT_BLOCK_SIZE;
use super::entropy_code::{AcCodingMode, BuiltEntropyCode};
use crate::budget::{MemoryBudget, try_alloc_vec, vec_with_capacity_fallible};
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::entropy_coding::token::Token;
use crate::error::{Error, Result, check_stop};

const SYMBOLS: usize = 128;
const SUBCONTEXTS: usize = NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT;

pub(super) struct Candidate {
    pub(super) map_and_groups: Option<(BlockCtxMap, Vec<Vec<Token>>)>,
    pub(super) code: BuiltEntropyCode<'static>,
    pub(super) scan: Option<Scan>,
}

struct Selection {
    bits: usize,
    candidate: Option<Candidate>,
}

/// An alternate scan and its permutation header. Group tokenization uses
/// this same scan before any block-context model is fitted.
pub(super) struct Scan {
    pub(super) orders: Option<Vec<Vec<Vec<u32>>>>,
    pub(super) mask: u32,
    pub(super) header: Option<Vec<Token>>,
}

impl Scan {
    pub(super) fn alternate(mask: u32, zeros: Option<&[Vec<Vec<i64>>]>) -> Option<Self> {
        if mask != 0 {
            return Some(Self {
                orders: None,
                mask: 0,
                header: None,
            });
        }
        // The complete bundle now pays for its own permutation. A scan
        // that differs from natural needs no independent proxy gate.
        let (orders, mask) = compute_custom_orders_with_options(zeros?, false, false, true);
        (mask != 0).then(|| Self {
            header: Some(tokenize_coeff_orders(&orders, mask)),
            orders: Some(orders),
            mask,
        })
    }

    fn as_ref(&self) -> ScanRef<'_> {
        ScanRef {
            orders: self.orders.as_deref(),
            mask: self.mask,
            header: self.header.as_deref(),
            optimized_header: true,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ScanRef<'a> {
    pub(super) orders: Option<&'a [Vec<Vec<u32>>]>,
    pub(super) mask: u32,
    pub(super) header: Option<&'a [Token]>,
    pub(super) optimized_header: bool,
}

pub(super) struct Scans<'a> {
    pub(super) current: ScanRef<'a>,
    pub(super) alternate: Option<Scan>,
}

#[derive(Clone, Copy)]
pub(super) struct Trial<'a> {
    pub(super) map: &'a BlockCtxMap,
    pub(super) codes: &'a [BuiltEntropyCode<'static>],
    pub(super) passes: &'a [Vec<Vec<Token>>],
    pub(super) budget: Option<&'a Arc<MemoryBudget>>,
    pub(super) stop: Option<&'a dyn enough::Stop>,
    pub(super) allow_ans: bool,
    pub(super) trace: bool,
}

/// Complete the current scan and, when requested, fit an independent entropy
/// bundle for an alternate scan. Only installed bundles reach the writer.
pub(super) fn finalize(
    trial: Trial<'_>,
    scans: Scans<'_>,
    field: &[u8],
    tokenize: impl Fn(&BlockCtxMap, ScanRef<'_>) -> Vec<Vec<Token>>,
    build: impl Fn(&[Vec<Vec<Token>>], usize, AcCodingMode) -> Option<BuiltEntropyCode<'static>>,
    measure_header: impl Fn(&BlockCtxMap) -> Result<usize>,
    measure_ac: impl Fn(&[BuiltEntropyCode<'static>], &[Vec<Vec<Token>>], ScanRef<'_>) -> Result<usize>,
) -> Result<Option<Candidate>> {
    let token_count: usize = trial.passes[0].iter().map(Vec::len).sum();
    let _working = MemoryBudget::reserve_opt(
        trial.budget,
        (size_of::<Token>() + size_of::<u16>()) as u64 * token_count as u64,
    )?;
    let fine = fine_map(field);
    let fixed = select(
        trial,
        &fine,
        tokenize(&fine, scans.current),
        &build,
        &measure_header,
        |codes, passes| measure_ac(codes, passes, scans.current),
    )?;
    let Some(alternate) = scans.alternate else {
        return Ok(fixed.candidate);
    };

    let try_alternate = || {
        check_stop(trial.stop)?;
        // Alternate scans may emit more zero tokens before the last nonzero.
        // Bound both token buffers and saved contexts by the padded grid.
        let max_tokens = field.len() as u64 * (3 * DCT_BLOCK_SIZE) as u64;
        let _working = MemoryBudget::reserve_opt(
            trial.budget,
            max_tokens * (2 * size_of::<Token>() + size_of::<u16>()) as u64,
        )?;
        let scan = alternate.as_ref();
        let passes = [tokenize(trial.map, scan)];
        let contexts = trial.map.num_ac_contexts();
        let code = build(&passes, contexts, AcCodingMode::Automatic)
            .or_else(|| build(&passes, contexts, AcCodingMode::Prefix));
        let Some(code) = code else {
            return Ok(None);
        };
        let codes = [code];
        let other = select(
            Trial {
                codes: &codes,
                passes: &passes,
                ..trial
            },
            &fine,
            tokenize(&fine, scan),
            &build,
            &measure_header,
            |codes, passes| measure_ac(codes, passes, scan),
        )?;
        let keep = fixed.bits.saturating_sub(other.bits) >= 8;
        if trial.trace {
            eprintln!(
                "ac_scan_bundle current={:#x} alternate={:#x} current_bits={} alternate_bits={} selected={keep}",
                scans.current.mask, alternate.mask, fixed.bits, other.bits,
            );
        }
        if !keep {
            return Ok(None);
        }

        let [groups] = passes;
        let [code] = codes;
        let mut selected = other.candidate.unwrap_or(Candidate {
            map_and_groups: None,
            code,
            scan: None,
        });
        if selected.map_and_groups.is_none() {
            selected.map_and_groups = Some((trial.map.clone(), groups));
        }
        Ok(Some(selected))
    };
    match try_alternate() {
        Ok(Some(mut selected)) => {
            selected.scan = Some(alternate);
            Ok(Some(selected))
        }
        Ok(None) => Ok(fixed.candidate),
        Err(Error::AllocationLimit { .. }) => {
            if trial.trace {
                eprintln!("ac_scan_bundle deferred=memory_budget");
            }
            Ok(fixed.candidate)
        }
        Err(err) => Err(err),
    }
}

/// Race the current map and learned maps. The writer supplies the price of
/// their serialized context headers, code tables, sections and TOC entries.
fn select(
    trial: Trial<'_>,
    fine: &BlockCtxMap,
    fine_groups: Vec<Vec<Token>>,
    mut build: impl FnMut(&[Vec<Vec<Token>>], usize, AcCodingMode) -> Option<BuiltEntropyCode<'static>>,
    mut measure_header: impl FnMut(&BlockCtxMap) -> Result<usize>,
    mut measure_ac: impl FnMut(&[BuiltEntropyCode<'static>], &[Vec<Vec<Token>>]) -> Result<usize>,
) -> Result<Selection> {
    let plans = fit(fine, &fine_groups, trial.budget, trial.stop)?;
    let mut working = [fine_groups];
    let mut saved = SavedContexts::new(&working[0], trial.budget)?;
    let incumbent_header = measure_header(trial.map)?;
    let source_bits = incumbent_header + measure_ac(trial.codes, trial.passes)?;
    let mut best_bits = source_bits;
    let mut best = None;

    let mut evaluate = |map: &BlockCtxMap, passes: &[Vec<Vec<Token>>], header, mode, plan| {
        check_stop(trial.stop)?;
        let Some(code) = build(passes, map.num_ac_contexts(), mode) else {
            return Ok(());
        };
        let bits = header + measure_ac(core::slice::from_ref(&code), passes)?;
        // A full byte also covers final TOC alignment with invariant entries.
        let keep = best_bits.saturating_sub(bits) >= 8;
        if trial.trace {
            let prefix = matches!(mode, AcCodingMode::Prefix);
            eprintln!(
                "ac_token_plan contexts={} qf_splits={} plan={plan:?} prefix={prefix} original={source_bits} bits={bits} keep={keep}",
                map.num_ctxs,
                map.qf_thresholds.len(),
            );
        }
        if keep {
            best_bits = bits;
            best = Some((plan, code));
        }
        Ok::<_, Error>(())
    };

    if matches!(trial.codes[0], BuiltEntropyCode::Ans(_)) {
        evaluate(
            trial.map,
            trial.passes,
            incumbent_header,
            AcCodingMode::Prefix,
            None,
        )?;
    } else if trial.allow_ans {
        evaluate(
            trial.map,
            trial.passes,
            incumbent_header,
            AcCodingMode::Ans,
            None,
        )?;
    }
    for (index, plan) in plans.iter().enumerate() {
        check_stop(trial.stop)?;
        if plan.map.ctx_map == trial.map.ctx_map
            && plan.map.qf_thresholds == trial.map.qf_thresholds
        {
            continue;
        }
        saved.apply(plan, &mut working[0], trial.stop)?;
        let header = measure_header(&plan.map)?;
        evaluate(
            &plan.map,
            &working,
            header,
            AcCodingMode::Prefix,
            Some(index),
        )?;
        if trial.allow_ans {
            evaluate(&plan.map, &working, header, AcCodingMode::Ans, Some(index))?;
        }
    }

    if trial.trace {
        eprintln!(
            "ac_token_plan selected={} original={source_bits} final={best_bits}",
            best.is_some()
        );
    }
    let Some((index, code)) = best else {
        return Ok(Selection {
            bits: source_bits,
            candidate: None,
        });
    };
    let map_and_groups = if let Some(index) = index {
        let plan = plans.into_iter().nth(index).expect("selected plan");
        saved.apply(&plan, &mut working[0], trial.stop)?;
        let [groups] = working;
        Some((plan.map, groups))
    } else {
        None
    };
    Ok(Selection {
        bits: best_bits,
        candidate: Some(Candidate {
            map_and_groups,
            code,
            scan: None,
        }),
    })
}

fn fine_map(field: &[u8]) -> BlockCtxMap {
    let mut histogram = [0usize; 256];
    for &q in field {
        histogram[q as usize] += 1;
    }
    let mut mass = 0;
    let median = histogram.iter().position(|n| {
        mass += n;
        mass >= field.len().div_ceil(2)
    });
    let threshold = median.filter(|&q| q != 0 && histogram[q + 1..].iter().any(|&n| n != 0));
    let num_ctxs = 3 * NUM_ORDER_BUCKETS * (1 + usize::from(threshold.is_some()));
    BlockCtxMap {
        dc_thresholds: core::array::from_fn(|_| Vec::new()),
        qf_thresholds: threshold.into_iter().map(|q| q as u32).collect(),
        ctx_map: (0..num_ctxs as u8).collect(),
        num_dc_ctxs: 1,
        num_ctxs,
    }
}

/// Count headers are interleaved by block context. Coefficient contexts
/// instead occupy one contiguous range per block context.
fn local_context(context: usize, num_block_ctxs: usize) -> (usize, usize) {
    let count_span = NON_ZERO_BUCKETS * num_block_ctxs;
    if context < count_span {
        (context % num_block_ctxs, context / num_block_ctxs)
    } else {
        let offset = context - count_span;
        (
            offset / ZERO_DENSITY_CONTEXT_COUNT,
            NON_ZERO_BUCKETS + offset % ZERO_DENSITY_CONTEXT_COUNT,
        )
    }
}

struct Plan {
    map: BlockCtxMap,
    fine_labels: Vec<u8>,
}

impl Plan {
    fn remap(&self, context: u32) -> u32 {
        let (fine, sub) = local_context(context as usize, self.fine_labels.len());
        let block = usize::from(self.fine_labels[fine]);
        let n = self.map.num_ctxs;
        let rebased = if sub < NON_ZERO_BUCKETS {
            sub * n + block
        } else {
            NON_ZERO_BUCKETS * n + block * ZERO_DENSITY_CONTEXT_COUNT + sub - NON_ZERO_BUCKETS
        };
        rebased as u32
    }
}

/// Keep a single set of coefficient tokens while evaluating several plans.
struct SavedContexts {
    original: Vec<Vec<u16>>,
    remap: Vec<u32>,
}

impl SavedContexts {
    fn new(groups: &[Vec<Token>], budget: Option<&Arc<MemoryBudget>>) -> Result<Self> {
        const {
            assert!(
                NON_ZERO_BUCKETS * 6 * NUM_ORDER_BUCKETS
                    + 6 * NUM_ORDER_BUCKETS * ZERO_DENSITY_CONTEXT_COUNT
                    <= 1 << 16
            )
        };
        let fallible = budget.is_some_and(|m| m.is_fallible());
        let mut original = vec_with_capacity_fallible(fallible, groups.len())?;
        for group in groups {
            let mut contexts = vec_with_capacity_fallible(fallible, group.len())?;
            contexts.extend(group.iter().map(|token| token.context() as u16));
            original.push(contexts);
        }
        let remap = vec_with_capacity_fallible(fallible, 6 * NUM_ORDER_BUCKETS * SUBCONTEXTS)?;
        Ok(Self { original, remap })
    }

    fn apply(
        &mut self,
        plan: &Plan,
        groups: &mut [Vec<Token>],
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        self.remap.clear();
        self.remap
            .extend((0..(plan.fine_labels.len() * SUBCONTEXTS) as u32).map(|ctx| plan.remap(ctx)));
        for (contexts, group) in self.original.iter().zip(groups) {
            check_stop(stop)?;
            for (&context, token) in contexts.iter().zip(group) {
                token.set_context(self.remap[usize::from(context)]);
            }
        }
        Ok(())
    }
}

// Sorted sparse symbol counts, and counts summed over the alphabet of each
// subcontext. The latter keep unrelated token distributions separate during
// merging. Empty subcontexts pay no entropy cost.
type Counts = Vec<(u16, u32)>;

struct Cluster {
    members: Vec<u8>,
    symbols: Counts,
    totals: Counts,
}

fn xlog(n: u32) -> f64 {
    if n <= 1 {
        0.0
    } else {
        f64::from(n) * f64::from(n).log2()
    }
}

fn joint_excess(a: &Counts, b: &Counts) -> f64 {
    let (mut i, mut j) = (0, 0);
    let mut sum = 0.0;
    while let (Some(&(ka, na)), Some(&(kb, nb))) = (a.get(i), b.get(j)) {
        match ka.cmp(&kb) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                sum += xlog(na.saturating_add(nb)) - xlog(na) - xlog(nb);
                i += 1;
                j += 1;
            }
        }
    }
    sum
}

fn pool(a: Counts, b: Counts, fallible: bool) -> Result<Counts> {
    let mut out = vec_with_capacity_fallible(fallible, a.len() + b.len())?;
    let (mut i, mut j) = (0, 0);
    while let (Some(&(ka, na)), Some(&(kb, nb))) = (a.get(i), b.get(j)) {
        match ka.cmp(&kb) {
            Ordering::Less => {
                out.push((ka, na));
                i += 1;
            }
            Ordering::Greater => {
                out.push((kb, nb));
                j += 1;
            }
            Ordering::Equal => {
                out.push((ka, na.saturating_add(nb)));
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    Ok(out)
}

struct Merge {
    extra_bits: f64,
    a: usize,
    b: usize,
}

impl Merge {
    fn new(a: usize, b: usize, states: &[Option<Cluster>]) -> Self {
        let (left, right) = (states[a].as_ref().unwrap(), states[b].as_ref().unwrap());
        let extra_bits =
            joint_excess(&left.totals, &right.totals) - joint_excess(&left.symbols, &right.symbols);
        Self { extra_bits, a, b }
    }
}

impl Ord for Merge {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .extra_bits
            .total_cmp(&self.extra_bits)
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
    }
}
impl PartialOrd for Merge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Merge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Merge {}

fn plan(fine: &BlockCtxMap, states: &[Option<Cluster>], n: usize) -> Plan {
    let mut clusters: Vec<_> = states.iter().flatten().collect();
    clusters.sort_unstable_by_key(|node| *node.members.iter().min().unwrap());
    let mut assigned = vec![None; fine.num_ctxs];
    for (id, cluster) in clusters.into_iter().enumerate() {
        for &member in &cluster.members {
            assigned[member as usize] = Some(id as u8);
        }
    }
    // Unused QF bins can share the populated side's label without changing a
    // token. A threshold with no distinct labels needs no wire representation.
    let mut map = fine.clone();
    let fine_labels = if fine.qf_thresholds.is_empty() {
        assigned
            .into_iter()
            .map(|v| v.unwrap_or(0))
            .collect::<Vec<_>>()
    } else {
        assigned
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|s| [s[0].or(s[1]).unwrap_or(0), s[1].or(s[0]).unwrap_or(0)])
            .collect()
    };
    if !fine.qf_thresholds.is_empty() && fine_labels.as_chunks::<2>().0.iter().all(|p| p[0] == p[1])
    {
        map.qf_thresholds.clear();
        map.ctx_map = fine_labels.iter().step_by(2).copied().collect();
    } else {
        map.ctx_map.clone_from(&fine_labels);
    }
    map.num_ctxs = n;
    Plan { map, fine_labels }
}

fn fit(
    fine: &BlockCtxMap,
    tokens: &[Vec<Token>],
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<Plan>> {
    const { assert!(SUBCONTEXTS * SYMBOLS <= u16::MAX as usize + 1) };
    let width = SUBCONTEXTS * SYMBOLS;
    let (mut counts, count_guard) = try_alloc_vec::<u32>(budget, fine.num_ctxs * width)?;
    let config = HybridUintConfig::default_config();
    for g in tokens {
        check_stop(stop)?;
        for t in g {
            debug_assert!(!t.is_lz77_length());
            let (class, sub) = local_context(t.context() as usize, fine.num_ctxs);
            let (symbol, _, _) = config.encode(t.value);
            debug_assert!((symbol as usize) < SYMBOLS);
            let slot = &mut counts[class * width + sub * SYMBOLS + symbol as usize];
            *slot = slot.saturating_add(1);
        }
    }
    let populated = counts.iter().filter(|&&n| n != 0).count();
    // The current labels and one unclipped merge may be alive together.
    let _sparse = MemoryBudget::reserve_opt(
        budget,
        populated as u64 * (4 * size_of::<(u16, u32)>()) as u64,
    )?;
    let fallible = budget.is_some_and(|m| m.is_fallible());
    let mut states = Vec::new();
    for (class, row) in counts.chunks_exact(width).enumerate() {
        let nonempty = row.iter().filter(|&&v| v != 0).count();
        if nonempty == 0 {
            continue;
        }
        let mut symbols = vec_with_capacity_fallible(fallible, nonempty)?;
        let mut totals = Vec::new();
        for (sub, histogram) in row.as_chunks::<SYMBOLS>().0.iter().enumerate() {
            let mut total = 0u32;
            for (sym, &n) in histogram.iter().enumerate() {
                if n != 0 {
                    symbols.push(((sub * SYMBOLS + sym) as u16, n));
                    total = total.saturating_add(n);
                }
            }
            if total != 0 {
                totals.push((sub as u16, total));
            }
        }
        states.push(Some(Cluster {
            members: vec![class as u8],
            symbols,
            totals,
        }));
    }
    drop(counts);
    drop(count_guard);
    let mut n = states.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut candidates = Vec::new();
    if n <= MAX_BLOCK_CTXS {
        candidates.push(plan(fine, &states, n));
    }
    if n <= 4 {
        return Ok(candidates);
    }
    let mut heap = BinaryHeap::new();
    for b in 1..n {
        check_stop(stop)?;
        for a in 0..b {
            heap.push(Merge::new(a, b, &states));
        }
    }
    while n > 4 {
        check_stop(stop)?;
        let Merge { a, b, .. } = heap.pop().expect("candidate merge");
        if states[a].is_none() || states[b].is_none() {
            continue;
        }
        let (mut a, b) = (states[a].take().unwrap(), states[b].take().unwrap());
        a.members.extend(b.members);
        a.symbols = pool(a.symbols, b.symbols, fallible)?;
        a.totals = pool(a.totals, b.totals, fallible)?;
        let last = states.len();
        states.push(Some(a));
        n -= 1;
        if [MAX_BLOCK_CTXS, 8, 4].contains(&n) {
            candidates.push(plan(fine, &states, n));
        }
        for i in 0..last {
            if states[i].is_some() {
                heap.push(Merge::new(i, last, &states));
            }
        }
    }
    Ok(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn winning_scan_carries_its_own_map_and_tokens() {
        let map = BlockCtxMap::default();
        let token = |mask| vec![vec![Token::new(0, 7 + mask)]];
        let code =
            || BuiltEntropyCode::StaticHuffman(super::super::static_codes::get_ac_entropy_code());
        let passes = [token(1)];
        let codes = [code()];
        let trial = Trial {
            map: &map,
            codes: &codes,
            passes: &passes,
            budget: None,
            stop: None,
            allow_ans: false,
            trace: false,
        };
        let candidate = finalize(
            trial,
            Scans {
                current: ScanRef {
                    orders: None,
                    mask: 1,
                    header: None,
                    optimized_header: true,
                },
                alternate: Scan::alternate(1, None),
            },
            &[4],
            |_, scan| token(scan.mask),
            |_, _, _| Some(code()),
            |map| Ok(map.num_ctxs * 8),
            |_, passes, scan| {
                assert_eq!(passes[0][0][0].value, 7 + scan.mask);
                Ok(100 + scan.mask as usize * 16)
            },
        )
        .unwrap()
        .unwrap();

        assert_eq!(candidate.scan.unwrap().mask, 0);
        let (chosen_map, groups) = candidate.map_and_groups.unwrap();
        assert_eq!(chosen_map.num_ctxs, 1);
        assert_eq!(groups[0][0].value, 7);
    }

    #[test]
    fn learned_plans_preserve_every_context_bucket_and_symbol() {
        let fine = fine_map(&[7, 9, 10, 12]);
        let groups = vec![
            (0..fine.num_ctxs)
                .flat_map(|class| {
                    (0..3).flat_map(move |sample| {
                        let header = ((1 + sample) * fine.num_ctxs + class) as u32;
                        let coeff = (NON_ZERO_BUCKETS * fine.num_ctxs
                            + class * ZERO_DENSITY_CONTEXT_COUNT
                            + sample) as u32;
                        [
                            Token::new(header, sample as u32),
                            Token::new(coeff, (class * 8 + sample) as u32),
                        ]
                    })
                })
                .collect::<Vec<_>>(),
        ];
        let plans = fit(&fine, &groups, None, None).unwrap();
        assert_eq!(
            plans.iter().map(|p| p.map.num_ctxs).collect::<Vec<_>>(),
            [16, 8, 4]
        );
        let mut remapped = groups.clone();
        let mut saved = SavedContexts::new(&groups, None).unwrap();
        for plan in plans
            .into_iter()
            .chain(fit(&fine, &groups, None, None).unwrap())
        {
            saved.apply(&plan, &mut remapped, None).unwrap();
            for (a, b) in groups[0].iter().zip(&remapped[0]) {
                let (fine_id, old_sub) = local_context(a.context() as usize, fine.num_ctxs);
                let (class, new_sub) = local_context(b.context() as usize, plan.map.num_ctxs);
                let map_id = if plan.map.qf_thresholds.is_empty() {
                    fine_id / 2
                } else {
                    fine_id
                };
                assert_eq!(old_sub, new_sub);
                assert_eq!(class, plan.map.ctx_map[map_id] as usize);
                assert_eq!(a.value, b.value);
            }
        }
    }

    #[test]
    fn entropy_penalty_only_counts_shared_subcontexts() {
        let left = Cluster {
            members: vec![0],
            symbols: vec![(0, 3), (128, 4)],
            totals: vec![(0, 3), (1, 4)],
        };
        let right = Cluster {
            members: vec![1],
            symbols: vec![(1, 3), (128, 7)],
            totals: vec![(0, 3), (1, 7)],
        };
        let states = vec![Some(left), Some(right)];
        let penalty = Merge::new(0, 1, &states).extra_bits;
        assert!((penalty - 6.0).abs() < 1e-12);
    }
}
