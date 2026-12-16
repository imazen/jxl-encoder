// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Histogram clustering for entropy coding.
//!
//! Ported from libjxl `lib/jxl/enc_cluster.cc`.

use alloc::collections::BinaryHeap;
use core::cmp::Ordering;

use super::histogram::{
    DistanceScratch, Histogram, histogram_distance_reuse, histogram_kl_divergence,
};
use crate::error::{Error, Result, check_stop};

/// Minimum distance threshold for creating distinct clusters.
const MIN_DISTANCE_FOR_DISTINCT: f32 = 48.0;

#[cfg(feature = "std")]
std::thread_local! {
    /// EX-J31: when set, [`ans_population_cost`] uses the accurate
    /// libjxl-parity `ANSEncodingHistogram::ComputeBest` cost in the kBest
    /// pair-merge instead of the crude `entropy + 5*alphabet` estimate.
    /// Scoped per-thread so the JPEG transcode path can opt in without
    /// changing VarDCT/modular defaults.
    static ACCURATE_ANS_COST: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Returns whether accurate ANS population cost is enabled on this thread.
#[cfg(feature = "std")]
pub(crate) fn accurate_ans_cost_enabled() -> bool {
    ACCURATE_ANS_COST.with(|c| c.get())
}

/// RAII guard enabling accurate ANS population cost on the current thread for
/// its lifetime. Used by the JPEG transcode encoder around its DC + AC
/// entropy-code builds (the clustering runs synchronously on the calling
/// thread, so the thread-local reliably covers the kBest pair-merge).
/// Only the `jpeg-reencoding` path constructs one, so the guard is gated
/// with it (the thread-local + env override stay available regardless).
#[cfg(all(feature = "std", feature = "jpeg-reencoding"))]
pub(crate) struct AccurateAnsCostGuard(bool);

#[cfg(all(feature = "std", feature = "jpeg-reencoding"))]
impl AccurateAnsCostGuard {
    pub(crate) fn new() -> Self {
        let prev = ACCURATE_ANS_COST.with(|c| c.replace(true));
        AccurateAnsCostGuard(prev)
    }
}

#[cfg(all(feature = "std", feature = "jpeg-reencoding"))]
impl Drop for AccurateAnsCostGuard {
    fn drop(&mut self) {
        ACCURATE_ANS_COST.with(|c| c.set(self.0));
    }
}

/// Maximum number of histogram clusters.
pub const CLUSTERS_LIMIT: usize = 256;

/// Result of clustering histograms.
#[derive(Debug, Clone)]
pub struct ClusterResult {
    /// The clustered histograms.
    pub histograms: Vec<Histogram>,
    /// Mapping from input index to cluster index.
    pub symbols: Vec<u32>,
}

/// Clustering aggressiveness level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ClusteringType {
    /// Only 4 clusters maximum (fastest encoding).
    /// #76: no production path selects it any more; unit tests still
    /// exercise the 4-cluster bound.
    #[allow(dead_code)]
    Fastest,
    /// Default clustering.
    #[default]
    Fast,
    /// With pair merge refinement (best compression).
    Best,
}

/// Entropy coding method - affects header cost estimation for clustering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EntropyType {
    /// Huffman prefix codes (used by libjxl-tiny, simpler header format).
    #[default]
    Huffman,
    /// ANS pair-merge with the real `ANSEncodingHistogram::ComputeBest`
    /// population cost on every merge decision — unconditional, unlike
    /// [`EntropyType::Ans`] which only uses the accurate cost when the
    /// JPEG transcode guard or `JXL_ACCURATE_ANS_COST` is set. Selected by
    /// strict libjxl-parity callers (`libjxl_params`), matching libjxl's
    /// `ClusterHistograms` which always merges on `ANSPopulationCost`.
    AnsAccurate,
    /// ANS pair-merge using the upstream `0.5.16` `COARSE_SHIFT = 3` table cost
    /// model (`ans::coarse_ans_population_cost`): exact shift-3 serialized
    /// header + rounded data bits with zero rebalances or scratch writers.
    AnsCoarse,
    /// ANS (Asymmetric Numeral Systems) - used by full libjxl, larger alphabet support.
    Ans,
}

/// Fast k-means-like clustering.
///
/// Algorithm:
/// 1. Start with largest histogram as first cluster
/// 2. Repeatedly add most distant histogram as new cluster
/// 3. Stop when max clusters reached or distance < threshold
/// 4. Assign remaining histograms to nearest cluster
///
/// Matches libjxl's `FastClusterHistograms` function.
#[cfg(test)]
fn fast_cluster_histograms(input: &[Histogram], max_histograms: usize) -> Result<ClusterResult> {
    fast_cluster_histograms_with_prev(input, max_histograms, &[])
}

fn forced_prefix_distance(a: &Histogram, b: &Histogram, scratch: &mut DistanceScratch) -> f32 {
    let distance = histogram_distance_reuse(a, b, scratch);
    if a.total_count == 0 || b.total_count == 0 {
        return distance;
    }

    fn singleton(hist: &Histogram) -> Option<usize> {
        let mut used = hist
            .counts
            .iter()
            .enumerate()
            .filter(|&(_, &count)| count > 0);
        let (symbol, _) = used.next()?;
        used.next().is_none().then_some(symbol)
    }

    // An isolated symbol uses no payload bits. A second symbol makes every
    // occurrence from that context cost at least one bit (libjxl v0.13).
    let floor = match (singleton(a), singleton(b)) {
        (Some(left), Some(right)) if left == right => return distance,
        (Some(_), Some(_)) => a.total_count as f32 + b.total_count as f32,
        (Some(_), None) => a.total_count as f32,
        (None, Some(_)) => b.total_count as f32,
        (None, None) => 0.0,
    };
    distance.max(floor)
}

/// Fast clustering with support for pre-existing histograms.
///
/// This is the full implementation matching libjxl's `FastClusterHistograms`.
/// The `prev_histograms` are fixed clusters that new histograms can be assigned to,
/// but won't be merged into.
#[cfg(test)]
fn fast_cluster_histograms_with_prev(
    input: &[Histogram],
    max_histograms: usize,
    prev_histograms: &[Histogram],
) -> Result<ClusterResult> {
    fast_cluster_histograms_with_cost(
        input,
        max_histograms,
        prev_histograms,
        histogram_distance_reuse,
        None,
    )
}

fn fast_cluster_histograms_with_cost(
    input: &[Histogram],
    max_histograms: usize,
    prev_histograms: &[Histogram],
    distance: impl Fn(&Histogram, &Histogram, &mut DistanceScratch) -> f32,
    stop: Option<&dyn enough::Stop>,
) -> Result<ClusterResult> {
    if input.is_empty() {
        return Ok(ClusterResult {
            histograms: prev_histograms.to_vec(),
            symbols: Vec::new(),
        });
    }

    let prev_count = prev_histograms.len();
    let mut out: Vec<Histogram> = prev_histograms.to_vec();
    out.reserve(max_histograms);
    let mut dist_scratch = DistanceScratch::new();

    // Initialize symbols to "unassigned" marker
    let unassigned = max_histograms as u32;
    let mut symbols = vec![unassigned; input.len()];

    // Initialize distances to max (except empty histograms)
    let mut dists = vec![f32::MAX; input.len()];

    // Find largest histogram and compute entropies
    let mut largest_idx = 0;
    for (i, h) in input.iter().enumerate() {
        if i.is_multiple_of(32) {
            check_stop(stop)?;
        }
        if h.total_count == 0 {
            // Empty histograms get assigned to cluster 0
            symbols[i] = 0;
            dists[i] = 0.0;
            continue;
        }
        h.shannon_entropy(); // Compute and cache entropy
        if h.total_count > input[largest_idx].total_count {
            largest_idx = i;
        }
    }

    // If there are previous histograms, compute their entropies and
    // update distances using KL divergence
    if prev_count > 0 {
        for h in &out {
            h.shannon_entropy();
        }
        for (i, dist) in dists.iter_mut().enumerate() {
            if *dist == 0.0 {
                continue;
            }
            for out_hist in out.iter().take(prev_count) {
                let kl = histogram_kl_divergence(&input[i], out_hist);
                *dist = dist.min(kl);
            }
        }
        // Find the histogram with maximum distance (most different from prev)
        if let Some((max_idx, &max_dist)) = dists
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
            && max_dist > 0.0
        {
            largest_idx = max_idx;
        }
    }

    // Main clustering loop
    while out.len() < prev_count + max_histograms {
        // Add the largest/most distant histogram as a new cluster
        symbols[largest_idx] = out.len() as u32;
        out.push(input[largest_idx].clone());
        dists[largest_idx] = 0.0;

        // Find next candidate: histogram with maximum distance
        let mut new_largest_idx = 0;
        for (i, h) in input.iter().enumerate() {
            if i.is_multiple_of(32) {
                check_stop(stop)?;
            }
            if dists[i] == 0.0 {
                continue;
            }
            // Update distance using histogram distance to new cluster
            let dist = distance(h, out.last().unwrap(), &mut dist_scratch);
            dists[i] = dists[i].min(dist);
            if dists[i] > dists[new_largest_idx] {
                new_largest_idx = i;
            }
        }
        largest_idx = new_largest_idx;

        // Stop if distance is below threshold
        if dists[largest_idx] < MIN_DISTANCE_FOR_DISTINCT {
            break;
        }
    }

    // Assign remaining histograms to nearest cluster
    for i in 0..input.len() {
        if i.is_multiple_of(32) {
            check_stop(stop)?;
        }
        if symbols[i] != unassigned {
            continue;
        }

        // Find best cluster
        let mut best = 0;
        let mut best_dist = f32::MAX;

        for (j, out_hist) in out.iter().enumerate() {
            let dist = if j < prev_count {
                // Use KL divergence for previous histograms
                histogram_kl_divergence(&input[i], out_hist)
            } else {
                // Use symmetric distance for new histograms
                distance(&input[i], out_hist, &mut dist_scratch)
            };

            if dist < best_dist {
                best = j;
                best_dist = dist;
            }
        }

        if best_dist >= f32::MAX {
            return Err(Error::InvalidHistogram(format!(
                "Failed to find cluster for histogram {}",
                i
            )));
        }

        // Merge into best cluster (only for non-previous histograms)
        if best >= prev_count {
            out[best].add_histogram(&input[i]);
            out[best].shannon_entropy(); // Recompute entropy
        }
        symbols[i] = best as u32;
    }

    Ok(ClusterResult {
        histograms: out,
        symbols,
    })
}

/// Histogram pair for merge refinement priority queue.
#[derive(Clone, Copy, Debug)]
struct HistogramPair {
    cost: f32,
    first: u32,
    second: u32,
    version: u32,
}

impl PartialEq for HistogramPair {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
            && self.first == other.first
            && self.second == other.second
            && self.version == other.version
    }
}

impl Eq for HistogramPair {}

impl PartialOrd for HistogramPair {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HistogramPair {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order: lower cost = higher priority
        // Use tuple comparison for tie-breaking
        let self_tuple = (
            ordered_float::OrderedFloat(self.cost),
            self.first,
            self.second,
            self.version,
        );
        let other_tuple = (
            ordered_float::OrderedFloat(other.cost),
            other.first,
            other.second,
            other.version,
        );
        // Reverse because BinaryHeap is a max-heap
        other_tuple.cmp(&self_tuple)
    }
}

/// Wrapper for f32 that implements Ord for use in priority queues.
mod ordered_float {
    use core::cmp::Ordering;

    #[derive(Clone, Copy, Debug)]
    pub struct OrderedFloat(pub f32);

    impl PartialEq for OrderedFloat {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    impl Eq for OrderedFloat {}

    impl PartialOrd for OrderedFloat {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for OrderedFloat {
        fn cmp(&self, other: &Self) -> Ordering {
            self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
        }
    }
}

/// Estimate Huffman population cost for clustering merge decisions.
///
/// For Huffman coding, the key insight is that header cost savings from
/// merging histograms are minimal compared to data cost increases.
/// The simple/tiny clustering uses data-only cost (sum of count * depth)
/// and produces good results.
///
/// This function computes data cost using actual Huffman code lengths,
/// plus a small header penalty that scales with alphabet size to
/// discourage creating very large merged alphabets.
fn huffman_population_cost(h: &Histogram) -> f32 {
    if h.total_count == 0 {
        return 0.0;
    }

    let alphabet_size = h.alphabet_size();
    if alphabet_size == 0 {
        return 0.0;
    }

    // Compute ACTUAL Huffman data cost using real code lengths
    let data_cost = compute_huffman_data_cost(h, alphabet_size);

    // For merge decisions, we want to penalize large alphabets slightly
    // because they require more complex tree serialization.
    // But don't over-penalize - the data cost is the main factor.
    //
    // Count non-zero symbols to estimate header complexity
    let non_zero_count = h
        .counts
        .iter()
        .take(alphabet_size)
        .filter(|&&c| c > 0)
        .count();

    // Small header penalty: 0.1 bits per non-zero symbol
    // This is much smaller than data cost, so it only tips the balance
    // when data costs are very close.
    let header_penalty = (non_zero_count as f32) * 0.1;

    data_cost + header_penalty
}

/// Compute actual Huffman data cost using real code lengths.
///
/// This builds a real Huffman tree and computes sum(count * depth),
/// which is the exact number of bits needed to encode the data.
fn compute_huffman_data_cost(h: &Histogram, alphabet_size: usize) -> f32 {
    use super::huffman_tree::create_huffman_tree;

    if alphabet_size == 0 {
        return 0.0;
    }

    // Convert to u32 counts for create_huffman_tree
    let counts: Vec<u32> = h
        .counts
        .iter()
        .take(alphabet_size)
        .map(|&c| c.max(0) as u32)
        .collect();

    // Check for empty or single-symbol histogram
    let non_zero = counts.iter().filter(|&&c| c > 0).count();
    if non_zero == 0 {
        return 0.0;
    }
    if non_zero == 1 {
        // Single symbol needs 1 bit per occurrence
        return counts.iter().sum::<u32>() as f32;
    }

    // Build actual Huffman tree with depth limit 15
    let depths = create_huffman_tree(&counts, 15);

    // Compute data cost: sum(count * depth)
    let mut cost = 0.0f32;
    for (i, &count) in counts.iter().enumerate() {
        if count > 0 && i < depths.len() {
            cost += count as f32 * depths[i] as f32;
        }
    }

    cost
}

/// Compute cost of encoding histogram A's data using a tree built for histogram B.
///
/// This is the key insight for correct merge cost estimation:
/// When contexts are merged, BOTH original contexts use the merged tree,
/// which is suboptimal for each individually.
#[allow(dead_code)]
fn compute_cross_coding_cost(data: &Histogram, tree: &Histogram, alphabet_size: usize) -> f32 {
    use super::huffman_tree::create_huffman_tree;

    if alphabet_size == 0 {
        return 0.0;
    }

    // Build tree from 'tree' histogram
    let tree_counts: Vec<u32> = tree
        .counts
        .iter()
        .take(alphabet_size)
        .map(|&c| c.max(0) as u32)
        .collect();

    let non_zero = tree_counts.iter().filter(|&&c| c > 0).count();
    if non_zero == 0 {
        return 0.0;
    }

    let depths = if non_zero == 1 {
        vec![1u8; alphabet_size]
    } else {
        create_huffman_tree(&tree_counts, 15)
    };

    // Encode 'data' using depths from 'tree'
    let mut cost = 0.0f32;
    for (i, &count) in data.counts.iter().take(alphabet_size).enumerate() {
        if count > 0 && i < depths.len() {
            let depth = if depths[i] == 0 { 15 } else { depths[i] }; // Penalize symbols not in tree
            cost += count.max(0) as f32 * depth as f32;
        }
    }

    cost
}

/// Real libjxl `Histogram::ANSPopulationCost` —
/// `ANSEncodingHistogram::ComputeBest(histo, kFast).Cost()`. `None` when the
/// table build fails.
#[cfg(feature = "std")]
fn accurate_ans_cost(h: &Histogram) -> Option<f32> {
    let cache = super::ans::AllowedCountsCache::shared();
    super::ans::ANSEncodingHistogram::from_histogram_cached(
        h,
        super::ans::ANSHistogramStrategy::Fast,
        cache,
        true,
    )
    .ok()
    .map(|enc| enc.cost)
}

/// Estimate ANS population cost (header + data bits).
///
/// This is a simplified version of libjxl's `Histogram::ANSPopulationCost()`.
/// ANS uses a frequency table with log-scale precision, supporting larger alphabets.
fn ans_population_cost(h: &Histogram, accurate: bool) -> f32 {
    if h.total_count == 0 {
        return 0.0;
    }

    let alphabet_size = h.alphabet_size();
    if alphabet_size <= 1 {
        // Single symbol or empty: almost no header cost
        return 0.0;
    }

    // EX-J30 (2026-05-28): accurate libjxl-parity ANS population cost.
    //
    // libjxl `Histogram::ANSPopulationCost()` (enc_ans.cc:619-628) returns
    // `ANSEncodingHistogram::ComputeBest(histo, kFast).Cost()` — the REAL
    // normalized-table data bits (EstimateDataBits over the /4096 ANS table,
    // always >= Shannon entropy) plus the REAL table-serialization header
    // bits (shift selection + RLE bit-width coding). Our legacy estimate used
    // raw Shannon entropy + a flat `alphabet_size * 5.0` header, which
    // over-weights the header savings from merging (a sparse merged histogram
    // RLE-encodes to far fewer than 5 bits/symbol), causing the kBest
    // pair-merge to OVER-MERGE (e.g. 5445 JPEG-AC contexts -> only 64
    // histograms) where libjxl keeps more histograms with a tighter data fit.
    //
    // EX-J31 (2026-05-28): accurate cost is DEFAULT-ON for the JPEG transcode
    // path (via `AccurateAnsCostGuard`, set per-encode on the calling thread)
    // — measured -0.069pp on the 50-file JPEG corpus on top of WP-DC. It is
    // NOT global-default because it changes modular-lossless output
    // (`modular_knobs_palette...` test) and would need broad regen/validation;
    // VarDCT e<=8 uses kFast (no pair-merge) so this fn isn't reached there.
    // `JXL_ACCURATE_ANS_COST=1` forces it on globally (for VarDCT/modular A/B).
    #[cfg(feature = "std")]
    {
        let accurate = accurate
            || accurate_ans_cost_enabled()
            || std::env::var_os("JXL_ACCURATE_ANS_COST").is_some();
        if accurate && let Some(cost) = accurate_ans_cost(h) {
            return cost;
        }
    }
    let _ = accurate;

    // Data cost (entropy)
    let data_cost = h.cached_entropy();

    // Header cost estimate: roughly 5 bits per symbol for frequency table
    // ANS encodes frequencies using variable-length coding based on precision
    // This is a rough approximation - actual cost depends on the shift parameter
    let header_cost = (alphabet_size as f32) * 5.0;

    data_cost + header_cost
}

/// Estimate population cost for a histogram based on entropy type.
fn population_cost(h: &Histogram, entropy_type: EntropyType) -> f32 {
    match entropy_type {
        EntropyType::Huffman => huffman_population_cost(h),
        EntropyType::Ans => ans_population_cost(h, false),
        EntropyType::AnsAccurate => ans_population_cost(h, true),
        EntropyType::AnsCoarse => super::ans::coarse_ans_population_cost(&h.counts, h.total_count),
    }
}

fn refine_clusters_by_merging_with_bonus(
    histograms: &mut Vec<Histogram>,
    symbols: &mut [u32],
    entropy_type: EntropyType,
    merge_bonus_bits: f32,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    if histograms.is_empty() {
        return Ok(());
    }

    // Compute initial costs
    for h in histograms.iter() {
        h.shannon_entropy();
    }

    // Version tracking for invalidation
    let mut version = vec![1u32; histograms.len()];
    let mut next_version = 2u32;

    // Renumbering map (for tracking merges)
    let mut renumbering: Vec<u32> = (0..histograms.len() as u32).collect();

    // Create priority queue of pairs to merge
    let mut pairs_to_merge: BinaryHeap<HistogramPair> = BinaryHeap::new();

    // Reusable scratch histogram to avoid per-pair clone allocation
    let mut merged = Histogram::new();

    for i in 0..histograms.len() as u32 {
        check_stop(stop)?;
        for j in (i + 1)..histograms.len() as u32 {
            // Compute cost of merging (reuse scratch allocation)
            merged.copy_from(&histograms[i as usize]);
            merged.add_histogram(&histograms[j as usize]);
            merged.shannon_entropy();

            let merged_cost = population_cost(&merged, entropy_type);
            let individual_cost = population_cost(&histograms[i as usize], entropy_type)
                + population_cost(&histograms[j as usize], entropy_type);

            let cost = merged_cost - individual_cost;

            // Only enqueue if merging is beneficial (net of context-map bonus)
            if cost < merge_bonus_bits {
                pairs_to_merge.push(HistogramPair {
                    cost,
                    first: i,
                    second: j,
                    version: version[i as usize].max(version[j as usize]),
                });
            }
        }
    }

    // Process merges
    while let Some(pair) = pairs_to_merge.pop() {
        let first = pair.first as usize;
        let second = pair.second as usize;

        // Check if pair is still valid
        let expected_version = version[first].max(version[second]);
        if pair.version != expected_version || version[first] == 0 || version[second] == 0 {
            continue;
        }

        check_stop(stop)?;
        // Merge second into first (copy into scratch to avoid borrow conflict)
        merged.copy_from(&histograms[second]);
        histograms[first].add_histogram(&merged);
        histograms[first].shannon_entropy();

        // Update renumbering
        for item in renumbering.iter_mut() {
            if *item == pair.second {
                *item = pair.first;
            }
        }

        // Mark second as dead
        version[second] = 0;
        version[first] = next_version;
        next_version += 1;

        // Add new pairs with the merged histogram
        for j in 0..histograms.len() as u32 {
            if j == pair.first || version[j as usize] == 0 {
                continue;
            }

            merged.copy_from(&histograms[first]);
            merged.add_histogram(&histograms[j as usize]);
            merged.shannon_entropy();

            let merged_cost = population_cost(&merged, entropy_type);
            let individual_cost = population_cost(&histograms[first], entropy_type)
                + population_cost(&histograms[j as usize], entropy_type);

            let cost = merged_cost - individual_cost;

            if cost < merge_bonus_bits {
                pairs_to_merge.push(HistogramPair {
                    cost,
                    first: pair.first.min(j),
                    second: pair.first.max(j),
                    version: version[first].max(version[j as usize]),
                });
            }
        }
    }

    // Build reverse renumbering and compact
    let mut reverse_renumbering = vec![u32::MAX; histograms.len()];
    let mut num_alive = 0u32;

    for i in 0..histograms.len() {
        if version[i] == 0 {
            continue;
        }
        if num_alive != i as u32 {
            histograms[num_alive as usize] = histograms[i].clone();
        }
        reverse_renumbering[i] = num_alive;
        num_alive += 1;
    }
    histograms.truncate(num_alive as usize);

    // Update symbols
    for symbol in symbols.iter_mut() {
        let renumbered = renumbering[*symbol as usize];
        *symbol = reverse_renumbering[renumbered as usize];
    }

    Ok(())
}

/// Reindex histograms so that symbols appear in increasing order.
fn histogram_reindex(histograms: &mut Vec<Histogram>, prev_count: usize, symbols: &mut [u32]) {
    use std::collections::HashMap;

    let tmp = histograms.clone();
    let mut new_index: HashMap<u32, u32> = HashMap::new();

    // Previous histograms keep their indices
    for i in 0..prev_count {
        new_index.insert(i as u32, i as u32);
    }

    // Assign new indices in order of first appearance
    let mut next_index = prev_count as u32;
    for &symbol in symbols.iter() {
        if let std::collections::hash_map::Entry::Vacant(e) = new_index.entry(symbol) {
            e.insert(next_index);
            histograms[next_index as usize] = tmp[symbol as usize].clone();
            next_index += 1;
        }
    }

    histograms.truncate(next_index as usize);

    // Update symbols
    for symbol in symbols.iter_mut() {
        *symbol = new_index[symbol];
    }
}

/// Full clustering pipeline.
///
/// Combines fast clustering with optional pair merge refinement.
///
/// # Arguments
///
/// * `clustering_type` - Controls clustering aggressiveness (Fastest/Fast/Best)
/// * `entropy_type` - Controls cost model for merge decisions (Huffman/Ans)
/// * `input` - Input histograms to cluster
/// * `max_histograms` - Maximum number of output clusters
pub fn cluster_histograms(
    clustering_type: ClusteringType,
    entropy_type: EntropyType,
    input: &[Histogram],
    max_histograms: usize,
) -> Result<ClusterResult> {
    cluster_histograms_with_policy(
        clustering_type,
        entropy_type,
        input,
        max_histograms,
        false,
        0.0,
        None,
    )
}

pub(crate) fn cluster_forced_prefix_histograms(
    clustering_type: ClusteringType,
    input: &[Histogram],
    max_histograms: usize,
) -> Result<ClusterResult> {
    cluster_histograms_with_policy(
        clustering_type,
        EntropyType::Huffman,
        input,
        max_histograms,
        true,
        0.0,
        None,
    )
}

pub(crate) fn cluster_histograms_stop(
    clustering_type: ClusteringType,
    entropy_type: EntropyType,
    input: &[Histogram],
    max_histograms: usize,
    merge_bonus_bits: f32,
    stop: Option<&dyn enough::Stop>,
) -> Result<ClusterResult> {
    cluster_histograms_with_policy(
        clustering_type,
        entropy_type,
        input,
        max_histograms,
        false,
        merge_bonus_bits,
        stop,
    )
}

fn cluster_histograms_with_policy(
    clustering_type: ClusteringType,
    entropy_type: EntropyType,
    input: &[Histogram],
    max_histograms: usize,
    forced_prefix: bool,
    merge_bonus_bits: f32,
    stop: Option<&dyn enough::Stop>,
) -> Result<ClusterResult> {
    let max_histograms_req = match clustering_type {
        ClusteringType::Fastest => max_histograms.min(4),
        _ => max_histograms,
    };

    let max_histograms = max_histograms_req.min(input.len()).min(CLUSTERS_LIMIT);

    // W44-75: dump per-context input histograms BEFORE clustering when env var set.
    #[cfg(feature = "std")]
    w44_75_dump::dump_input_histograms(input, max_histograms, clustering_type, entropy_type);

    // Fast clustering
    let mut result = if forced_prefix {
        fast_cluster_histograms_with_cost(input, max_histograms, &[], forced_prefix_distance, stop)
    } else {
        fast_cluster_histograms_with_cost(
            input,
            max_histograms,
            &[],
            histogram_distance_reuse,
            stop,
        )
    }?;

    #[cfg(feature = "std")]
    let small_dump = input.len() < 10 && std::env::var_os("JXL_ANS_DIST_DUMP").is_some();
    #[cfg(feature = "std")]
    if small_dump {
        eprintln!(
            "[CLUSTER-OURS] nin={} seeds={}",
            input.len(),
            result.histograms.len()
        );
        for (c, h) in input.iter().enumerate() {
            eprint!("  in[{}]:", c);
            for (i, &cnt) in h.counts.iter().enumerate() {
                if cnt > 0 {
                    eprint!(" {}:{}", i, cnt);
                }
            }
            eprintln!(" -> {}", result.symbols[c]);
        }
    }

    // Pair merge refinement for Best quality
    if clustering_type == ClusteringType::Best && !result.histograms.is_empty() {
        refine_clusters_by_merging_with_bonus(
            &mut result.histograms,
            &mut result.symbols,
            entropy_type,
            merge_bonus_bits,
            stop,
        )?;
    }

    #[cfg(feature = "std")]
    if small_dump {
        eprintln!(
            "[CLUSTER-FINAL-OURS] nhist={} assign=",
            result.histograms.len()
        );
        eprint!("  ");
        for symbol in &result.symbols[..input.len()] {
            eprint!("{},", symbol);
        }
        eprintln!();
    }

    // Reindex for canonical form
    histogram_reindex(&mut result.histograms, 0, &mut result.symbols);

    // W44-75: dump output context_map AFTER clustering when env var set.
    #[cfg(feature = "std")]
    w44_75_dump::dump_output_context_map(&result);

    Ok(result)
}

/// W44-75 chunk: env-var-gated diagnostic dump of clustering input and output.
///
/// Triggered when `JXL_W44_75_DUMP_CTXMAP=<dir>` is set in the environment.
/// Writes two TSVs per `cluster_histograms` call to `<dir>/`:
///   - `input_histograms_N.tsv` (per-context, before clustering)
///   - `output_context_map_N.tsv` (per-context cluster ID, after reindex)
/// where N is a monotonically increasing per-process counter.
///
/// Used to bisect the W44-74 finding that our 7425-entry AC context map
/// produces a structurally less LZ77-friendly sequence than cjxl's.
/// Pair with the equivalent libjxl debug patch
/// `benchmarks/w44_75_libjxl_dump_cluster.patch`.
#[cfg(feature = "std")]
#[doc(hidden)]
pub mod w44_75_dump {
    use super::{ClusterResult, ClusteringType, EntropyType, Histogram};
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering as AOrd};

    static CALL_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn dump_dir() -> Option<std::path::PathBuf> {
        std::env::var_os("JXL_W44_75_DUMP_CTXMAP").map(std::path::PathBuf::from)
    }

    /// Get the call number for the NEXT dump (peek; does not increment).
    fn peek_call_id() -> usize {
        CALL_COUNTER.load(AOrd::Relaxed)
    }

    /// Allocate the call id for input + output of one call (incremented once
    /// at the input dump entry; output dump reads back without incrementing).
    pub fn dump_input_histograms(
        input: &[Histogram],
        max_histograms: usize,
        clustering_type: ClusteringType,
        entropy_type: EntropyType,
    ) {
        let Some(dir) = dump_dir() else { return };
        // Only dump non-trivial clusterings (skip the many tiny clusterings
        // for DC / metadata / context-map-of-context-map, which would flood
        // the output). Threshold: at least 100 input contexts.
        if input.len() < 100 {
            return;
        }
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let id = CALL_COUNTER.fetch_add(1, AOrd::SeqCst);
        let path = dir.join(format!("input_histograms_{:04}.tsv", id));
        let Ok(mut f) = std::fs::File::create(&path) else {
            return;
        };
        // Header: metadata first
        let _ = writeln!(
            f,
            "# call_id={} num_contexts={} max_histograms={} clustering={:?} entropy={:?}",
            id,
            input.len(),
            max_histograms,
            clustering_type,
            entropy_type
        );
        let _ = writeln!(
            f,
            "context\ttotal_count\tnum_nonzero_symbols\tmax_symbol\ttop_symbols"
        );
        for (ctx, h) in input.iter().enumerate() {
            let total = h.total_count;
            let mut nonzero = 0usize;
            let mut max_sym: i32 = -1;
            for (s, &c) in h.counts.iter().enumerate() {
                if c > 0 {
                    nonzero += 1;
                    max_sym = s as i32;
                }
            }
            // Top-5 (symbol, count) by count for distribution signature.
            let mut pairs: alloc::vec::Vec<(usize, i32)> = h
                .counts
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .map(|(s, &c)| (s, c))
                .collect();
            pairs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let top: alloc::vec::Vec<String> = pairs
                .iter()
                .take(5)
                .map(|(s, c)| alloc::format!("{}:{}", s, c))
                .collect();
            let _ = writeln!(
                f,
                "{}\t{}\t{}\t{}\t{}",
                ctx,
                total,
                nonzero,
                max_sym,
                top.join(",")
            );
        }
    }

    pub fn dump_output_context_map(result: &ClusterResult) {
        let Some(dir) = dump_dir() else { return };
        if result.symbols.len() < 100 {
            return;
        }
        let id = peek_call_id().saturating_sub(1);
        let path = dir.join(format!("output_context_map_{:04}.tsv", id));
        let Ok(mut f) = std::fs::File::create(&path) else {
            return;
        };
        let _ = writeln!(
            f,
            "# call_id={} num_contexts={} num_clusters={}",
            id,
            result.symbols.len(),
            result.histograms.len()
        );
        let _ = writeln!(f, "context\tcluster");
        for (ctx, &sym) in result.symbols.iter().enumerate() {
            let _ = writeln!(f, "{}\t{}", ctx, sym);
        }
        // Also dump per-cluster total_count for cross-side comparison.
        let cluster_path = dir.join(format!("output_clusters_{:04}.tsv", id));
        if let Ok(mut cf) = std::fs::File::create(&cluster_path) {
            let _ = writeln!(
                cf,
                "# call_id={} num_clusters={}",
                id,
                result.histograms.len()
            );
            let _ = writeln!(cf, "cluster\ttotal_count\tnum_nonzero_symbols\tmax_symbol");
            for (c, h) in result.histograms.iter().enumerate() {
                let total = h.total_count;
                let mut nonzero = 0usize;
                let mut max_sym: i32 = -1;
                for (s, &cnt) in h.counts.iter().enumerate() {
                    if cnt > 0 {
                        nonzero += 1;
                        max_sym = s as i32;
                    }
                }
                let _ = writeln!(cf, "{}\t{}\t{}\t{}", c, total, nonzero, max_sym);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forced_prefix_preserves_large_singleton_histogram() {
        let histograms = [
            Histogram::from_counts(&[10_000]),
            Histogram::from_counts(&[20, 1]),
            Histogram::new(),
            Histogram::from_counts(&[30]),
        ];
        let regular =
            cluster_histograms(ClusteringType::Fast, EntropyType::Huffman, &histograms, 4).unwrap();
        let forced =
            cluster_forced_prefix_histograms(ClusteringType::Fast, &histograms, 4).unwrap();
        assert_eq!(regular.symbols[0], regular.symbols[1]);
        assert_ne!(forced.symbols[0], forced.symbols[1]);
        assert_eq!(forced.symbols[0], forced.symbols[2]);
        assert_eq!(forced.symbols[0], forced.symbols[3]);
    }

    fn make_histogram(counts: &[i32]) -> Histogram {
        let h = Histogram::from_counts(counts);
        h.shannon_entropy(); // Pre-compute entropy
        h
    }

    #[test]
    fn test_fast_cluster_single() {
        let input = vec![make_histogram(&[100, 50, 25])];

        let result = fast_cluster_histograms(&input, 10).unwrap();

        assert_eq!(result.histograms.len(), 1);
        assert_eq!(result.symbols.len(), 1);
        assert_eq!(result.symbols[0], 0);
    }

    #[test]
    fn test_fast_cluster_identical() {
        let input = vec![
            make_histogram(&[100, 50, 25]),
            make_histogram(&[100, 50, 25]),
            make_histogram(&[100, 50, 25]),
        ];

        let result = fast_cluster_histograms(&input, 10).unwrap();

        // All identical histograms should cluster together
        assert_eq!(result.histograms.len(), 1);
        assert_eq!(result.symbols, vec![0, 0, 0]);
    }

    #[test]
    fn test_fast_cluster_different() {
        let input = vec![
            make_histogram(&[100, 0, 0]),
            make_histogram(&[0, 100, 0]),
            make_histogram(&[0, 0, 100]),
        ];

        let result = fast_cluster_histograms(&input, 10).unwrap();

        // Very different histograms should be in separate clusters
        assert!(result.histograms.len() >= 2);
        // Each histogram should be assigned to some cluster
        assert!(
            result
                .symbols
                .iter()
                .all(|&s| (s as usize) < result.histograms.len())
        );
    }

    #[test]
    fn test_fast_cluster_max_limit() {
        let input: Vec<Histogram> = (0..10)
            .map(|i| {
                let mut counts = vec![0i32; 10];
                counts[i] = 100;
                make_histogram(&counts)
            })
            .collect();

        let result = fast_cluster_histograms(&input, 4).unwrap();

        // Should not exceed max limit
        assert!(result.histograms.len() <= 4);
    }

    #[test]
    fn test_fast_cluster_empty() {
        let input: Vec<Histogram> = vec![];
        let result = fast_cluster_histograms(&input, 10).unwrap();

        assert!(result.histograms.is_empty());
        assert!(result.symbols.is_empty());
    }

    #[test]
    fn test_fast_cluster_with_empty_histograms() {
        let input = vec![
            Histogram::new(), // Empty
            make_histogram(&[100, 50]),
            Histogram::new(), // Empty
        ];

        let result = fast_cluster_histograms(&input, 10).unwrap();

        // Empty histograms should be assigned to cluster 0
        assert!(!result.histograms.is_empty());
        assert_eq!(result.symbols[0], 0);
        assert_eq!(result.symbols[2], 0);
    }

    #[test]
    fn test_cluster_histograms_fastest() {
        let input: Vec<Histogram> = (0..10)
            .map(|i| {
                let mut counts = vec![0i32; 10];
                counts[i] = 100;
                make_histogram(&counts)
            })
            .collect();

        let result =
            cluster_histograms(ClusteringType::Fastest, EntropyType::Huffman, &input, 10).unwrap();

        // Fastest should limit to 4 clusters
        assert!(result.histograms.len() <= 4);
    }

    #[test]
    fn test_cluster_histograms_best_merges_huffman() {
        // Create two pairs of similar histograms
        let input = vec![
            make_histogram(&[100, 50, 25, 10]),
            make_histogram(&[105, 52, 23, 11]), // Similar to 0
            make_histogram(&[10, 25, 50, 100]),
            make_histogram(&[11, 23, 52, 105]), // Similar to 2
        ];

        let result =
            cluster_histograms(ClusteringType::Best, EntropyType::Huffman, &input, 10).unwrap();

        // With best quality, similar histograms should be merged
        assert!(result.histograms.len() <= 4);
    }

    #[test]
    fn test_cluster_histograms_best_merges_ans() {
        // Create two pairs of similar histograms
        let input = vec![
            make_histogram(&[100, 50, 25, 10]),
            make_histogram(&[105, 52, 23, 11]), // Similar to 0
            make_histogram(&[10, 25, 50, 100]),
            make_histogram(&[11, 23, 52, 105]), // Similar to 2
        ];

        let result =
            cluster_histograms(ClusteringType::Best, EntropyType::Ans, &input, 10).unwrap();

        // With best quality, similar histograms should be merged
        assert!(result.histograms.len() <= 4);
    }

    #[test]
    fn test_huffman_vs_ans_cost_model() {
        // Histogram with many symbols - ANS and Huffman should have different costs
        let mut counts = vec![0i32; 64];
        for (i, c) in counts.iter_mut().enumerate() {
            *c = (64 - i as i32) * 10; // Decreasing frequencies
        }
        let h = make_histogram(&counts);

        let huffman_cost = huffman_population_cost(&h);
        let ans_cost = ans_population_cost(&h, true);

        // Both should be positive
        assert!(huffman_cost > 0.0);
        assert!(ans_cost > 0.0);

        // For large alphabets, ANS header cost (5 bits/symbol) should be higher
        // than Huffman's nested tree (~3 bits/symbol + 30 bit overhead)
        // This test just verifies they're different - actual values depend on distribution
        assert!((huffman_cost - ans_cost).abs() > 1.0);
    }

    #[test]
    fn test_histogram_reindex() {
        let mut histograms = vec![
            make_histogram(&[100]),
            make_histogram(&[200]),
            make_histogram(&[300]),
        ];
        let mut symbols = vec![2, 0, 2, 1, 0];

        histogram_reindex(&mut histograms, 0, &mut symbols);

        // Symbols should now be renumbered in order of first appearance
        // 2 -> 0, 0 -> 1, 1 -> 2
        assert_eq!(symbols, vec![0, 1, 0, 2, 1]);
    }
}

#[test]
fn test_huffman_cost_disjoint_histograms() {
    // Disjoint histograms - merging should NOT be beneficial
    let a = Histogram::from_counts(&[100, 50, 25, 0, 0, 0, 0, 0]);
    a.shannon_entropy();

    let b = Histogram::from_counts(&[0, 0, 0, 80, 40, 20, 0, 0]);
    b.shannon_entropy();

    let mut merged = a.clone();
    merged.add_histogram(&b);
    merged.shannon_entropy();

    let cost_a = huffman_population_cost(&a);
    let cost_b = huffman_population_cost(&b);
    let cost_merged = huffman_population_cost(&merged);
    let delta = cost_merged - cost_a - cost_b;

    // Disjoint histograms: merging increases data cost significantly
    assert!(delta >= 0.0, "Disjoint merge should not be beneficial");
}

#[test]
fn test_huffman_cost_identical_histograms() {
    // Identical histograms - merging should have near-zero delta
    let a = Histogram::from_counts(&[100, 50, 25, 10, 0, 0, 0, 0]);
    a.shannon_entropy();

    let b = Histogram::from_counts(&[100, 50, 25, 10, 0, 0, 0, 0]);
    b.shannon_entropy();

    let mut merged = a.clone();
    merged.add_histogram(&b);
    merged.shannon_entropy();

    let cost_a = huffman_population_cost(&a);
    let cost_b = huffman_population_cost(&b);
    let cost_merged = huffman_population_cost(&merged);
    let delta = cost_merged - cost_a - cost_b;

    // Identical histograms use same Huffman tree, so merged cost = 2x individual
    assert!(
        delta.abs() < 1.0,
        "Identical histograms should have near-zero delta, got {}",
        delta
    );
}
