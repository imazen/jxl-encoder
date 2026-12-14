// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

mod choice;
mod log2;
pub(crate) use log2::{f_log2, shannon_bits_u32, shannon_bits_u64};

use super::encode_huffman::create_huffman_tree;
use super::hybrid_uint::HybridUintConfig;
use super::token::Token;
use crate::budget::{BudgetGuard, MemoryBudget};
use crate::error::{Result, check_stop};
use alloc::{sync::Arc, vec::Vec};

pub(crate) struct FrozenPrices {
    pub(crate) context_map: Vec<u8>,
    pub(crate) symbols: Vec<Vec<f32>>,
}

pub(crate) fn train(
    groups: &[&[Token]],
    num_contexts: usize,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<FrozenPrices> {
    let (context_map, dense, _working) = cluster_populations(groups, num_contexts, budget, stop)?;
    let depths = choice::prefix_depths_if_cheaper(&dense, stop)?;
    let symbols = if let Some(depths) = depths {
        depths
            .iter()
            .map(|depths| {
                let single = depths.iter().filter(|&&depth| depth != 0).count() == 1;
                depths
                    .iter()
                    .map(|&depth| match depth {
                        0 => 15.0,
                        _ if single => 0.0,
                        _ => f32::from(depth),
                    })
                    .collect()
            })
            .collect()
    } else {
        dense
            .iter()
            .map(|hist| {
                normalize_price_counts(&hist.counts)
                    .iter()
                    .map(|&freq| {
                        if freq == 0 {
                            15.0
                        } else {
                            12.0 - f_log2(f64::from(freq)) as f32
                        }
                    })
                    .collect()
            })
            .collect()
    };
    Ok(FrozenPrices {
        context_map,
        symbols,
    })
}

pub(crate) fn literal_cluster_map(
    groups: &[&[Token]],
    num_contexts: usize,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<(Vec<u8>, usize)> {
    let (context_map, populations, _working) =
        cluster_populations(groups, num_contexts, budget, stop)?;
    Ok((context_map, populations.len()))
}

fn cluster_populations(
    groups: &[&[Token]],
    num_contexts: usize,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<(Vec<u8>, Vec<Population>, BudgetGuard)> {
    let working = MemoryBudget::reserve_opt(
        budget,
        (num_contexts * (size_of::<Population>() + 12) + 4 * CLUSTERS * size_of::<Population>())
            as u64,
    )?;
    let mut input = vec![Population::EMPTY; num_contexts];
    let config = HybridUintConfig::default_config();
    for group in groups {
        for chunk in group.chunks(4096) {
            check_stop(stop)?;
            for token in chunk {
                let population = &mut input[token.context() as usize];
                let (symbol, _, _) = config.encode(token.value);
                population.counts[symbol as usize] += 1;
                population.total += 1;
            }
        }
    }
    let (mut clusters, mut context_map) = seed_and_assign(&input, stop)?;
    merge_exact(&mut clusters, &mut context_map, stop)?;
    let n = stable_first_use(&mut context_map, clusters.len());
    let mut dense = vec![Population::EMPTY; n as usize];
    for (pop, &id) in input.iter().zip(&context_map) {
        dense[id as usize].add(pop);
    }
    Ok((context_map, dense, working))
}

const CLUSTERS: usize = 128;
const UNASSIGNED: u8 = 255;
const HEADER_BITS: f32 = 64.0;

#[derive(Clone)]
struct Population {
    counts: [u32; 128],
    total: u32,
}

impl Population {
    const EMPTY: Self = Self {
        counts: [0; 128],
        total: 0,
    };

    fn add(&mut self, other: &Self) {
        for (lhs, rhs) in self.counts.iter_mut().zip(&other.counts) {
            *lhs += rhs;
        }
        self.total += other.total;
    }

    fn exact_bits(&self) -> f32 {
        match self
            .counts
            .iter()
            .filter(|&&count| count != 0)
            .take(3)
            .count()
        {
            0 | 1 => 0.0,
            2 => self.total as f32,
            _ => {
                let mut depths = [0; 128];
                create_huffman_tree(&self.counts, self.counts.len(), 15, &mut depths);
                self.counts
                    .iter()
                    .zip(depths)
                    .map(|(&n, depth)| n as f32 * f32::from(depth))
                    .sum()
            }
        }
    }

    fn shannon_bits(&self) -> f32 {
        match self
            .counts
            .iter()
            .filter(|&&count| count != 0)
            .take(3)
            .count()
        {
            0 | 1 => 0.0,
            2 => self.total as f32,
            _ => shannon_bits_u32(&self.counts) as f32,
        }
    }
}

fn distance(input: &Population, cluster: &Population, input_bits: f32, cluster_bits: f32) -> f32 {
    if input.total == 0 || cluster.total == 0 {
        return 0.0;
    }
    let mut merged = input.clone();
    merged.add(cluster);
    merged.shannon_bits() - input_bits - cluster_bits
}

fn seed_and_assign(
    input: &[Population],
    stop: Option<&dyn enough::Stop>,
) -> Result<(Vec<Population>, Vec<u8>)> {
    let input_bits: Vec<_> = input.iter().map(|p| p.shannon_bits()).collect();
    let mut distances = vec![f32::MAX; input.len()];
    let mut assigned = vec![UNASSIGNED; input.len()];
    let mut next = 0;
    let mut largest_count = 0;
    for (i, p) in input.iter().enumerate() {
        if p.total == 0 {
            distances[i] = 0.0;
            assigned[i] = 0;
        }
        if p.total > largest_count {
            largest_count = p.total;
            next = i;
        }
    }
    if largest_count == 0 {
        return Ok((vec![Population::EMPTY], assigned));
    }

    let mut clusters = Vec::new();
    let mut bits = Vec::new();
    while clusters.len() < CLUSTERS.min(input.len()) {
        let seed = next;
        let mut saving = if distances[seed] == f32::MAX {
            f32::INFINITY
        } else {
            distances[seed]
        };
        let mut farthest = 0.0;
        distances[seed] = 0.0;
        for (i, d) in distances.iter_mut().enumerate() {
            if i % 64 == 0 {
                check_stop(stop)?;
            }
            if *d == 0.0 {
                continue;
            }
            let candidate = distance(&input[i], &input[seed], input_bits[i], input_bits[seed]);
            if candidate < *d {
                if *d != f32::MAX {
                    saving += *d - candidate;
                }
                *d = candidate;
            }
            if *d > farthest {
                next = i;
                farthest = *d;
            }
        }
        if !clusters.is_empty() && saving < HEADER_BITS {
            break;
        }
        assigned[seed] = clusters.len() as u8;
        clusters.push(input[seed].clone());
        bits.push(input_bits[seed]);
        if farthest == 0.0 {
            break;
        }
    }

    for (i, (p, slot)) in input.iter().zip(&mut assigned).enumerate() {
        if i % 64 == 0 {
            check_stop(stop)?;
        }
        if *slot != UNASSIGNED {
            continue;
        }
        let mut best = 0;
        let mut best_cost = distance(p, &clusters[0], input_bits[i], bits[0]);
        for j in 1..clusters.len() {
            let cost = distance(p, &clusters[j], input_bits[i], bits[j]);
            if cost < best_cost {
                best = j;
                best_cost = cost;
            }
        }
        clusters[best].add(p);
        bits[best] = clusters[best].shannon_bits();
        *slot = best as u8;
    }
    Ok((clusters, assigned))
}

fn quote_merge(a: usize, b: usize, clusters: &[Population], bits: &[f32]) -> f32 {
    let mut sum = clusters[a].clone();
    sum.add(&clusters[b]);
    sum.exact_bits() - bits[a] - bits[b] - HEADER_BITS
}

fn merge_exact(
    clusters: &mut [Population],
    assigned: &mut [u8],
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let n = clusters.len();
    let mut costs: Vec<_> = clusters.iter().map(Population::exact_bits).collect();
    let mut prices = vec![f32::INFINITY; n * n];
    for i in 0..n {
        check_stop(stop)?;
        if clusters[i].total != 0 {
            for j in i + 1..n {
                if clusters[j].total != 0 {
                    prices[i * n + j] = quote_merge(i, j, clusters, &costs);
                }
            }
        }
    }
    loop {
        check_stop(stop)?;
        let mut best = None;
        let mut best_delta = -0.01f32;
        for i in 0..n {
            if clusters[i].total == 0 {
                continue;
            }
            for j in i + 1..n {
                let delta = prices[i * n + j];
                if clusters[j].total != 0 && delta < best_delta {
                    best_delta = delta;
                    best = Some((i, j));
                }
            }
        }
        let Some((keep, remove)) = best else {
            break;
        };
        let removed = core::mem::replace(&mut clusters[remove], Population::EMPTY);
        clusters[keep].add(&removed);
        costs[keep] = clusters[keep].exact_bits();
        for id in assigned.iter_mut() {
            if usize::from(*id) == remove {
                *id = keep as u8;
            }
        }
        for j in 0..n {
            if j == keep || clusters[j].total == 0 {
                continue;
            }
            let a = keep.min(j);
            let b = keep.max(j);
            prices[a * n + b] = quote_merge(a, b, clusters, &costs);
        }
    }
    Ok(())
}

fn stable_first_use(assigned: &mut [u8], len: usize) -> u8 {
    let mut dense = vec![UNASSIGNED; len];
    let mut count = 0;
    for id in assigned {
        let slot = &mut dense[*id as usize];
        if *slot == UNASSIGNED {
            *slot = count;
            count += 1;
        }
        *id = *slot;
    }
    count
}
fn normalize_price_counts(counts: &[u32; 128]) -> [u16; 128] {
    let total: u64 = counts.iter().map(|&x| u64::from(x)).sum();
    if total == 0 {
        return [0; 128];
    }
    let mut freqs =
        counts.map(|count| ((u64::from(count) * 4096 / total) as u16).max(u16::from(count != 0)));
    let mut sum: u32 = freqs.iter().map(|&freq| u32::from(freq)).sum();
    while sum != 4096 {
        let maximum = *freqs.iter().max().unwrap();
        let at = freqs.iter().position(|&value| value == maximum).unwrap();
        if sum < 4096 {
            freqs[at] += (4096 - sum) as u16;
            break;
        }
        assert!(maximum > 1);
        freqs[at] -= 1;
        sum -= 1;
    }
    freqs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_rdo_prefix_selection_keeps_unused_symbols_expensive() {
        let mut tokens = Vec::new();
        // Default HybridUint maps these values to symbols 10, 70, and 127.
        for (value, count) in [(10, 10), (196_608, 8), (u32::MAX, 5)] {
            tokens.extend(core::iter::repeat_n(Token::new(0, value), count));
        }
        let prices = train(&[&tokens], 1, None, None).unwrap();
        let mut expected = [15.0; 128];
        expected[10] = 1.0;
        expected[70] = 2.0;
        expected[127] = 2.0;
        assert_eq!(prices.context_map, [0]);
        assert_eq!(prices.symbols, [expected]);
    }
}
