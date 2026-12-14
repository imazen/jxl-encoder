// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Refine a finalist's integer coding and normalized distributions without
//! changing its scan, context map, or coefficient token values.

use super::{
    OwnedAnsEntropyCode, count_token_groups_ans_stop, write_context_map_for_ans,
    write_entropy_code_ans_with_context_map, write_hybrid_uint_config_value,
};
use crate::bit_writer::BitWriter;
use crate::entropy_coding::ans::{
    ANSEncodingHistogram, ANSHistogramStrategy, AllowedCountsCache, AnsDistribution,
};
use crate::entropy_coding::extraslow_prices::f_log2;
use crate::entropy_coding::histogram::Histogram;
use crate::entropy_coding::hybrid_uint::HybridUintConfig as Config;
use crate::entropy_coding::lz77::{Lz77Params, write_lz77_header};
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};
use alloc::collections::BTreeMap;

const BASE_STD: [Config; 12] = [
    Config::new(0, 0, 0),
    Config::new(1, 0, 0),
    Config::new(2, 0, 0),
    Config::new(3, 0, 0),
    Config::new(4, 0, 0),
    Config::new(4, 1, 0),
    Config::new(4, 2, 0),
    Config::new(4, 1, 1),
    Config::new(5, 0, 0),
    Config::new(5, 1, 0),
    Config::new(5, 2, 0),
    Config::new(6, 1, 0),
];

const BASE_WIDE: [Config; 15] = [
    Config::new(0, 0, 0),
    Config::new(1, 0, 0),
    Config::new(2, 0, 0),
    Config::new(3, 0, 0),
    Config::new(4, 0, 0),
    Config::new(4, 1, 0),
    Config::new(4, 2, 0),
    Config::new(4, 1, 1),
    Config::new(4, 2, 1),
    Config::new(5, 0, 0),
    Config::new(5, 1, 0),
    Config::new(5, 2, 0),
    Config::new(5, 1, 1),
    Config::new(6, 1, 0),
    Config::new(6, 2, 0),
];

type Frequencies = BTreeMap<u32, u32>;

fn fields(config: Config) -> [u32; 3] {
    [
        config.split_exponent,
        config.msb_in_token,
        config.lsb_in_token,
    ]
}

fn fits(config: Config, maximum: u32, alpha: usize) -> bool {
    config.split_exponent as usize <= alpha
        && (config.encode(maximum).0 | ((1 << config.lsb_in_token) - 1)) < 1 << alpha
}

fn rebin(freqs: &Frequencies, config: Config, alpha: usize) -> (Histogram, u64) {
    let mut counts = vec![0i32; 1 << alpha];
    let mut extra = 0;
    for (&value, &n) in freqs {
        let (symbol, _, bits) = config.encode(value);
        counts[symbol as usize] += n as i32;
        extra += u64::from(n) * u64::from(bits);
    }
    (Histogram::from_counts(&counts), extra)
}

fn config_bits(config: Config, alpha: usize) -> Result<f64> {
    let mut writer = BitWriter::new();
    write_hybrid_uint_config_value(alpha, &config, &mut writer)?;
    Ok(writer.bits_written() as f64)
}

fn proposal(
    freqs: &Frequencies,
    incumbent: Config,
    alpha: usize,
    libjxl: bool,
    wide: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<(Config, ANSEncodingHistogram)> {
    let base: &[Config] = if wide { &BASE_WIDE } else { &BASE_STD };
    let shortlist = if wide { 8 } else { 4 };
    let maximum = freqs.last_key_value().map_or(0, |(&v, _)| v);
    let cache = AllowedCountsCache::shared();
    let exact = |config| {
        let (hist, extra) = rebin(freqs, config, alpha);
        let table = ANSEncodingHistogram::from_histogram_cached(
            &hist,
            ANSHistogramStrategy::Precise,
            cache,
            libjxl,
        )?;
        let bits = f64::from(table.cost) + extra as f64 + config_bits(config, alpha)?;
        Ok::<_, crate::error::Error>((bits, table))
    };
    let (mut best_cost, mut table) = exact(incumbent)?;
    let mut best = incumbent;
    for config in base.iter().copied().filter(|&c| fits(c, maximum, alpha)) {
        let (cost, replacement) = exact(config)?;
        if cost < best_cost {
            best = config;
            best_cost = cost;
            table = replacement;
        }
    }
    let mut ranked = Vec::new();
    for split in 0..=alpha.min(7) as u32 {
        check_stop(stop)?;
        for msb in 0..=split {
            for lsb in 0..=split - msb {
                let config = Config::new(split, msb, lsb);
                let key = fields(config);
                if !fits(config, maximum, alpha)
                    || base.iter().copied().any(|c| fields(c) == key)
                    || key == fields(incumbent)
                {
                    continue;
                }
                let (hist, extra) = rebin(freqs, config, alpha);
                let mut cost = extra as f64 + config_bits(config, alpha)? + 15.0;
                for n in hist.counts.iter().copied().filter(|&n| n > 0) {
                    cost += 8.0 + f64::from(n) * f_log2(hist.total_count as f64 / f64::from(n));
                }
                ranked.push((cost, config));
            }
        }
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, config) in ranked.into_iter().take(shortlist) {
        let (cost, replacement) = exact(config)?;
        if cost < best_cost {
            best = config;
            best_cost = cost;
            table = replacement;
        }
    }
    Ok((best, table))
}

fn frequencies<'a>(
    context_map: &[u8],
    cluster_count: usize,
    groups: impl IntoIterator<Item = &'a [Token]>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<Vec<Frequencies>>> {
    let mut freqs = vec![Frequencies::new(); cluster_count];
    for group in groups {
        for (i, token) in group.iter().enumerate() {
            if i & 0x3fff == 0 {
                check_stop(stop)?;
            }
            if token.is_lz77_length() {
                return Ok(None);
            }
            let index = context_map[token.context() as usize] as usize;
            *freqs[index].entry(token.value).or_default() += 1;
        }
    }
    Ok(Some(freqs))
}

fn context_map_tokens(symbols: &[u8], runs: bool) -> Vec<Token> {
    if !runs {
        return symbols
            .iter()
            .map(|&v| Token::new(0, u32::from(v)))
            .collect();
    }
    let mut tokens = Vec::with_capacity(symbols.len());
    for run in symbols.chunk_by(|a, b| a == b) {
        let literal = Token::new(0, u32::from(run[0]));
        tokens.push(literal);
        let repeat = run.len() - 1;
        if repeat >= 3 {
            tokens.push(Token::lz77_length(0, (repeat - 3) as u32));
            tokens.push(Token::new(1, 0));
        } else {
            tokens.extend(core::iter::repeat_n(literal, repeat));
        }
    }
    tokens
}

/// Prefix-coded raw or move-to-front map with the source's distance-one runs.
/// Keep the incumbent when its exact serialized map is shorter.
pub(crate) fn source_context_map(
    code: &OwnedAnsEntropyCode,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<(Vec<u8>, usize)>> {
    use crate::entropy_coding::encode::{
        PrefixClustering, UintConfigMethod, build_entropy_code_from_token_groups_with_clustering,
    };
    let entries = &code.context_map;
    if entries.len() <= 1 || code.histograms.len() <= 1 {
        return Ok(None);
    }
    let mut incumbent = BitWriter::new();
    write_context_map_for_ans(code, &mut incumbent)?;
    let mut best_bits = incumbent.bits_written();
    let mut best = None;
    let mtf = super::move_to_front_transform(entries);
    for (symbols, use_mtf) in [(entries.as_slice(), false), (mtf.as_slice(), true)] {
        // A two-context outer map cannot use LZ77.
        for runs in [false, true] {
            check_stop(stop)?;
            if runs && symbols.len() <= 2 {
                continue;
            }
            let tokens = context_map_tokens(symbols, runs);
            if runs && tokens.len() == symbols.len() {
                continue;
            }
            let lz77 = runs.then_some(Lz77Params {
                enabled: true,
                min_symbol: 64,
                min_length: 3,
                distance_context: 1,
            });
            let inner = build_entropy_code_from_token_groups_with_clustering(
                &[&tokens],
                if runs { 2 } else { 1 },
                PrefixClustering::Legacy,
                lz77.as_ref(),
                UintConfigMethod::None,
                2,
            );
            let mut wire = BitWriter::new();
            wire.write(1, 0)?;
            wire.write(1, u64::from(use_mtf))?;
            write_lz77_header(lz77.as_ref(), &mut wire)?;
            inner.write_header(&mut wire)?;
            inner.write_tokens_owned(&tokens, lz77.as_ref(), &mut wire)?;
            let bits = wire.bits_written();
            if bits < best_bits {
                best_bits = bits;
                best = Some((wire.finish_with_padding(), bits));
            }
        }
    }
    Ok(best)
}

/// Repeat the preceding cluster for contexts that emit no tokens. Only the
/// serialized context map can change. The caller supplies literal streams.
pub(crate) fn fill_unused_contexts<'a>(
    code: &mut OwnedAnsEntropyCode,
    groups: impl IntoIterator<Item = &'a [Token]>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<(usize, usize)>> {
    if code.context_map.len() <= 1 || code.histograms.len() <= 1 {
        return Ok(None);
    }
    let mut used = vec![false; code.context_map.len()];
    for group in groups {
        for chunk in group.chunks(4096) {
            check_stop(stop)?;
            for token in chunk {
                if token.is_lz77_length() {
                    return Ok(None);
                }
                used[token.context() as usize] = true;
            }
        }
    }
    let mut previous = 0;
    let filled: Vec<_> = code
        .context_map
        .iter()
        .zip(used)
        .map(|(&cluster, used)| {
            if used {
                previous = cluster;
            }
            previous
        })
        .collect();
    // The decoder infers the number of tables from the largest cluster ID.
    if filled == code.context_map
        || filled.iter().copied().max().map(usize::from) != Some(code.histograms.len() - 1)
    {
        return Ok(None);
    }

    let bits = |code: &OwnedAnsEntropyCode| -> Result<usize> {
        let mut writer = BitWriter::new();
        write_context_map_for_ans(code, &mut writer)?;
        Ok(writer.bits_written())
    };
    let before = bits(code)?;
    let original = core::mem::replace(&mut code.context_map, filled);
    match bits(code) {
        Ok(after) if after < before => Ok(Some((before, after))),
        result => {
            code.context_map = original;
            result.map(|_| None)
        }
    }
}

/// Raw extra bits following a hybrid-uint symbol under `config`.
#[inline]
fn hybrid_symbol_extra_bits(symbol: u32, config: Config) -> u32 {
    let split = 1u32 << config.split_exponent;
    if symbol < split {
        return 0;
    }
    let in_token = config.msb_in_token + config.lsb_in_token;
    config.split_exponent + ((symbol - split) >> in_token) - in_token
}

/// Per-context symbol histograms under one hybrid-uint config, packed to the
/// populated prefix of each context. Tracks whether any value in a context
/// exceeds `config`'s legal alphabet under `alpha`.
struct ContextSymbolRows {
    offsets: Vec<usize>,
    counts: Vec<u32>,
    overflows: Vec<bool>,
}

impl ContextSymbolRows {
    fn count(
        groups: &[&[Token]],
        num_contexts: usize,
        configs: &[Config],
        alpha: usize,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Option<Vec<Self>>> {
        const DIRECT_VALUES: usize = 64;
        let limit = 1usize << alpha;
        let mut slots = vec![u32::MAX; num_contexts];
        let mut direct: Vec<u32> = Vec::new();
        let mut large: Vec<(u32, u32)> = Vec::new();
        let mut max_val = vec![0u32; num_contexts];
        for group in groups {
            for (i, token) in group.iter().enumerate() {
                if i & 0x3fff == 0 {
                    check_stop(stop)?;
                }
                if token.is_lz77_length() {
                    return Ok(None);
                }
                let ctx = token.context() as usize;
                if ctx >= num_contexts {
                    return Ok(None);
                }
                if token.value > max_val[ctx] {
                    max_val[ctx] = token.value;
                }
                if (token.value as usize) < DIRECT_VALUES {
                    let slot = &mut slots[ctx];
                    if *slot == u32::MAX {
                        *slot = (direct.len() / DIRECT_VALUES) as u32;
                        direct.resize(direct.len() + DIRECT_VALUES, 0);
                    }
                    direct[*slot as usize * DIRECT_VALUES + token.value as usize] += 1;
                } else {
                    large.push((token.context(), token.value));
                }
            }
        }
        let mut out = Vec::with_capacity(configs.len());
        for &config in configs {
            check_stop(stop)?;
            let overflows: Vec<bool> = (0..num_contexts)
                .map(|ctx| {
                    (slots[ctx] != u32::MAX || max_val[ctx] != 0)
                        && !fits(config, max_val[ctx], alpha)
                })
                .collect();
            let direct_syms: [usize; DIRECT_VALUES] =
                core::array::from_fn(|v| (config.encode(v as u32).0 as usize).min(limit - 1));
            let mut widths = vec![0usize; num_contexts];
            for (ctx, &slot) in slots.iter().enumerate() {
                if slot != u32::MAX && !overflows[ctx] {
                    let vals = &direct[slot as usize * DIRECT_VALUES..][..DIRECT_VALUES];
                    widths[ctx] = vals
                        .iter()
                        .zip(&direct_syms)
                        .filter(|(c, _)| **c != 0)
                        .map(|(_, &sym)| sym + 1)
                        .max()
                        .unwrap_or(0);
                }
            }
            for &(ctx, val) in &large {
                let c = ctx as usize;
                if !overflows[c] {
                    let sym = (config.encode(val).0 as usize).min(limit - 1);
                    widths[c] = widths[c].max(sym + 1);
                }
            }
            let mut offset = 0usize;
            let mut offsets = Vec::with_capacity(num_contexts + 1);
            offsets.push(0);
            for &w in &widths {
                offset += w;
                offsets.push(offset);
            }
            let mut counts = vec![0u32; offset];
            for (ctx, &slot) in slots.iter().enumerate() {
                if slot != u32::MAX && !overflows[ctx] {
                    let vals = &direct[slot as usize * DIRECT_VALUES..][..DIRECT_VALUES];
                    let row = &mut counts[offsets[ctx]..offsets[ctx + 1]];
                    for (&count, &sym) in vals.iter().zip(&direct_syms) {
                        if count != 0 {
                            row[sym] += count;
                        }
                    }
                }
            }
            for &(ctx, val) in &large {
                let c = ctx as usize;
                if !overflows[c] {
                    let sym = (config.encode(val).0 as usize).min(limit - 1);
                    counts[offsets[c] + sym] += 1;
                }
            }
            out.push(Self {
                offsets,
                counts,
                overflows,
            });
        }
        Ok(Some(out))
    }

    #[inline]
    fn row(&self, context: usize) -> &[u32] {
        &self.counts[self.offsets[context]..self.offsets[context + 1]]
    }
}

/// Trade cluster purity for longer context-map runs using a Viterbi shortest
/// path over `(used_context, cluster)`.
///
/// Only adopts a replacement when the exact serialized entropy header (trying
/// both the standard and source context-map encodings) plus exact ANS payload
/// bits strictly decreases. Returns `Some((before_bits, after_bits))` on
/// adoption; leaves `code` untouched otherwise.
pub(crate) fn smooth_context_map(
    code: &mut OwnedAnsEntropyCode,
    groups: &[&[Token]],
    align_bytes: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<(usize, usize)>> {
    const MAX_CLUSTERS: usize = 64;
    const ROUNDS: usize = 3;
    let num_contexts = code.context_map.len();
    let num_clusters = code.histograms.len();
    if num_contexts <= 1 || !(2..=MAX_CLUSTERS).contains(&num_clusters) {
        return Ok(None);
    }
    let breaks = |map: &[u8]| map.windows(2).filter(|w| w[0] != w[1]).count();
    let initial_breaks = breaks(&code.context_map);
    if initial_breaks < num_clusters {
        return Ok(None);
    }
    let alpha = code.log_alpha_size;
    let limit = 1usize << alpha;
    let mut group_configs: Vec<Config> = Vec::new();
    let mut group_of: Vec<usize> = Vec::with_capacity(num_clusters);
    for i in 0..num_clusters {
        let cfg = code.uint_configs.get(i).copied().unwrap_or_default();
        let key = fields(cfg);
        let pos = group_configs
            .iter()
            .position(|&g| fields(g) == key)
            .unwrap_or_else(|| {
                let idx = group_configs.len();
                group_configs.push(cfg);
                idx
            });
        group_of.push(pos);
    }
    let Some(rows) = ContextSymbolRows::count(groups, num_contexts, &group_configs, alpha, stop)?
    else {
        return Ok(None);
    };
    let used: Vec<usize> = (0..num_contexts)
        .filter(|&ctx| {
            let own_group = group_of[usize::from(code.context_map[ctx])];
            !rows[own_group].row(ctx).is_empty()
        })
        .collect();
    if used.is_empty() {
        return Ok(None);
    }

    // Estimate the map's cost per run break from its serialized bit length.
    let run_bits = {
        let mut map_writer = BitWriter::new();
        write_context_map_for_ans(code, &mut map_writer)?;
        let map_bits = source_context_map(code, stop)?
            .map_or(map_writer.bits_written(), |(_, b)| {
                b.min(map_writer.bits_written())
            });
        (map_bits as f32 / (1 + initial_breaks) as f32).clamp(2.0, 24.0)
    };

    let mut map = code.context_map.clone();
    let mut first: Option<Vec<u8>> = None;
    let mut cost = vec![0.0f32; used.len() * num_clusters];
    let mut from = vec![0u8; used.len() * num_clusters];
    let mut cluster_counts = vec![vec![0u32; limit]; num_clusters];
    let mut cluster_totals = vec![0u32; num_clusters];

    for round in 0..ROUNDS {
        check_stop(stop)?;
        for c in 0..num_clusters {
            cluster_counts[c].fill(0);
            cluster_totals[c] = 0;
        }
        for &ctx in &used {
            let cl = usize::from(map[ctx]);
            let row = rows[group_of[cl]].row(ctx);
            for (dst, &n) in cluster_counts[cl].iter_mut().zip(row) {
                *dst += n;
                cluster_totals[cl] += n;
            }
        }
        let prices: Vec<Vec<f32>> = (0..num_clusters)
            .map(|cl| {
                let total = cluster_totals[cl];
                if total == 0 {
                    return vec![f32::INFINITY; limit];
                }
                let cfg = code.uint_configs.get(cl).copied().unwrap_or_default();
                let log_total = f_log2(f64::from(total));
                (0..limit)
                    .map(|sym| {
                        let count = cluster_counts[cl][sym];
                        let coded = log_total
                            - if count == 0 {
                                -1.0
                            } else {
                                f_log2(f64::from(count))
                            };
                        (coded + f64::from(hybrid_symbol_extra_bits(sym as u32, cfg))) as f32
                    })
                    .collect()
            })
            .collect();

        for (row_cost, &ctx) in cost.chunks_exact_mut(num_clusters).zip(&used) {
            let own = usize::from(map[ctx]);
            for (cl, ((out, price), &grp)) in
                row_cost.iter_mut().zip(&prices).zip(&group_of).enumerate()
            {
                *out = if rows[grp].overflows[ctx] && cl != own {
                    f32::INFINITY
                } else {
                    rows[grp]
                        .row(ctx)
                        .iter()
                        .zip(price)
                        .map(|(&count, &bits)| count as f32 * bits)
                        .sum()
                };
            }
        }

        let mut dp = vec![0.0f32; num_clusters];
        for (step, (back, row_cost)) in from
            .chunks_exact_mut(num_clusters)
            .zip(cost.chunks_exact(num_clusters))
            .enumerate()
        {
            let (best, best_cost) = dp
                .iter()
                .copied()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            for (cl, ((d, b), &c)) in dp.iter_mut().zip(back).zip(row_cost).enumerate() {
                if step != 0 && best_cost + run_bits < *d {
                    *d = best_cost + run_bits;
                    *b = best as u8;
                } else {
                    *b = cl as u8;
                }
                *d += c;
            }
        }
        let mut cl = dp
            .iter()
            .copied()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0;
        let mut next = vec![0u8; num_contexts];
        let mut end = num_contexts;
        for (step, &ctx) in used.iter().enumerate().rev() {
            let start = if step == 0 { 0 } else { ctx };
            next[start..end].fill(cl as u8);
            end = start;
            cl = usize::from(from[step * num_clusters + cl]);
        }
        if next == map {
            break;
        }
        map = next;
        if round == 0 {
            first = Some(map.clone());
        }
    }
    if map == code.context_map {
        return Ok(None);
    }

    let exact_total = |candidate: &OwnedAnsEntropyCode| -> Result<usize> {
        let map_override = source_context_map(candidate, stop)?;
        let mut hdr = BitWriter::with_capacity(1024);
        write_entropy_code_ans_with_context_map(
            candidate,
            map_override.as_ref().map(|(b, bits)| (b.as_slice(), *bits)),
            &mut hdr,
        )?;
        let hdr_bits = if align_bytes {
            hdr.bits_written().div_ceil(8) * 8
        } else {
            hdr.bits_written()
        };
        let payload = count_token_groups_ans_stop(groups, candidate, None, align_bytes, stop)?;
        Ok(hdr_bits + payload)
    };

    let old_bits = exact_total(code)?;
    let cache = AllowedCountsCache::shared();
    let mut best_bits = old_bits;
    let mut best_code: Option<OwnedAnsEntropyCode> = None;

    for cand_map in [Some(map), first].into_iter().flatten() {
        check_stop(stop)?;
        // Aggregate populated histograms under `cand_map` and compact out empty clusters.
        let mut raw_counts = vec![vec![0i32; limit]; num_clusters];
        let mut totals = vec![0u32; num_clusters];
        for &ctx in &used {
            let cl = usize::from(cand_map[ctx]);
            let row = rows[group_of[cl]].row(ctx);
            for (dst, &n) in raw_counts[cl].iter_mut().zip(row) {
                *dst += n as i32;
                totals[cl] += n;
            }
        }
        let mut remap = vec![u8::MAX; num_clusters];
        let mut compact_configs = Vec::new();
        let mut compact_hists = Vec::new();
        for cl in 0..num_clusters {
            if totals[cl] == 0 {
                continue;
            }
            let new_id = compact_configs.len() as u8;
            remap[cl] = new_id;
            compact_configs.push(code.uint_configs.get(cl).copied().unwrap_or_default());
            let hist = Histogram::from_counts(&raw_counts[cl]);
            compact_hists.push(ANSEncodingHistogram::from_histogram_cached(
                &hist,
                ANSHistogramStrategy::Precise,
                cache,
                code.libjxl_log_alpha,
            )?);
        }
        if compact_hists.is_empty() {
            continue;
        }
        let compacted_map: Vec<u8> = cand_map
            .iter()
            .map(|&cl| {
                let mapped = remap[usize::from(cl)];
                if mapped == u8::MAX { 0 } else { mapped }
            })
            .collect();
        // Decoder infers table count from max(context_map) + 1.
        if compacted_map.iter().copied().max().map(usize::from) != Some(compact_hists.len() - 1) {
            continue;
        }
        let distributions = compact_hists
            .iter()
            .map(|h| AnsDistribution::from_normalized_counts_with_log_alpha(&h.counts, alpha))
            .collect::<Result<Vec<_>>>()?;
        let candidate = OwnedAnsEntropyCode {
            context_map: compacted_map,
            histograms: compact_hists,
            distributions,
            log_alpha_size: alpha,
            uint_configs: compact_configs,
            libjxl_log_alpha: code.libjxl_log_alpha,
        };
        let cand_bits = exact_total(&candidate)?;
        if cand_bits < best_bits {
            best_bits = cand_bits;
            best_code = Some(candidate);
        }
    }

    if let Some(winner) = best_code {
        *code = winner;
        Ok(Some((old_bits, best_bits)))
    } else {
        Ok(None)
    }
}

/// The source prefix-cost partition can supply ANS distributions for the
/// exact wire race without changing the coefficient scans or group tokens.
pub(crate) fn build_source_partition(
    groups: &[&[Token]],
    num_contexts: usize,
    budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<OwnedAnsEntropyCode>> {
    build_source_partition_inner(groups, num_contexts, false, budget, stop)
}

/// Wider HybridUint search variant for AdaptiveRdo LF/HF entropy coding.
pub(crate) fn build_source_partition_wide(
    groups: &[&[Token]],
    num_contexts: usize,
    budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<OwnedAnsEntropyCode>> {
    build_source_partition_inner(groups, num_contexts, true, budget, stop)
}

fn build_source_partition_inner(
    groups: &[&[Token]],
    num_contexts: usize,
    wide: bool,
    budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<OwnedAnsEntropyCode>> {
    let (context_map, clusters) = crate::entropy_coding::extraslow_prices::literal_cluster_map(
        groups,
        num_contexts,
        budget,
        stop,
    )?;
    let Some(freqs) = frequencies(&context_map, clusters, groups.iter().copied(), stop)? else {
        return Ok(None);
    };
    const ALPHA: usize = 7;
    let choices = crate::parallel::parallel_map(freqs.len(), |i| {
        proposal(&freqs[i], Config::default(), ALPHA, true, wide, stop)
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let (uint_configs, histograms): (Vec<_>, Vec<_>) = choices.into_iter().unzip();
    let distributions = histograms
        .iter()
        .map(|h| AnsDistribution::from_normalized_counts_with_log_alpha(&h.counts, ALPHA))
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(OwnedAnsEntropyCode {
        context_map,
        histograms,
        distributions,
        log_alpha_size: ALPHA,
        uint_configs,
        libjxl_log_alpha: true,
    }))
}

pub(crate) fn refine<'a>(
    code: &OwnedAnsEntropyCode,
    groups: impl IntoIterator<Item = &'a [Token]>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<OwnedAnsEntropyCode>> {
    let Some(freqs) = frequencies(&code.context_map, code.histograms.len(), groups, stop)? else {
        return Ok(None);
    };
    let alpha = code.log_alpha_size;
    let choices = crate::parallel::parallel_map(freqs.len(), |i| {
        let current = code.uint_configs.get(i).copied().unwrap_or_default();
        if freqs[i].is_empty() {
            return Ok((current, code.histograms[i].clone()));
        }
        proposal(&freqs[i], current, alpha, code.libjxl_log_alpha, true, stop)
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let (uint_configs, histograms): (Vec<_>, Vec<_>) = choices.into_iter().unzip();
    if uint_configs
        .iter()
        .copied()
        .map(fields)
        .eq(code.uint_configs.iter().copied().map(fields))
    {
        return Ok(None);
    }
    let distributions = histograms
        .iter()
        .map(|h| AnsDistribution::from_normalized_counts_with_log_alpha(&h.counts, alpha))
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(OwnedAnsEntropyCode {
        context_map: code.context_map.clone(),
        histograms,
        distributions,
        log_alpha_size: alpha,
        uint_configs,
        libjxl_log_alpha: code.libjxl_log_alpha,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_map_run_tokens_use_distance_one_and_length_three() {
        let symbols = [8, 8, 8, 3, 3, 3, 3, 6, 7, 7, 7, 7, 7];
        let tokens = context_map_tokens(&symbols, true);
        let mut reconstructed = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            let token = tokens[i];
            assert_eq!(token.context(), 0);
            if token.is_lz77_length() {
                let distance = tokens[i + 1];
                assert_eq!(distance.context(), 1);
                assert_eq!(distance.value, 0);
                let prev = *reconstructed.last().unwrap();
                reconstructed.extend(core::iter::repeat_n(prev, token.value as usize + 3));
                i += 2;
            } else {
                reconstructed.push(token.value as u8);
                i += 1;
            }
        }
        assert_eq!(reconstructed, symbols);
        assert_eq!(
            tokens
                .iter()
                .filter(|t| t.is_lz77_length())
                .map(|t| t.value)
                .collect::<Vec<_>>(),
            [0, 1]
        );
    }

    #[test]
    fn unused_context_runs_keep_occupied_ids_and_payload_bits() {
        fn make_group(context: u32, value: u32) -> Vec<Token> {
            (0..1024).map(|_| Token::new(context, value)).collect()
        }
        let first = make_group(0, 0);
        let second = make_group(1, 24);
        let mut code = super::super::build_entropy_code_ans(
            &[first.as_slice(), second.as_slice()].concat(),
            2,
        );
        let a = code.context_map[0];
        let b = code.context_map[1];
        assert_ne!(a, b);
        // Alternating IDs are already compressible by move-to-front.
        // Leave a less regular pattern in the unused entries.
        let mut state = 0xbe3d_042fu32;
        code.context_map = (0..512)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                [a, b][(state & 1) as usize]
            })
            .collect();
        code.context_map[511] = a;
        let mut group = Vec::new();
        for i in (0..512).step_by(2) {
            code.context_map[i] = b;
            group.push(Token::new(i as u32, 24));
        }
        group.push(Token::new(511, 0));
        let source = [&group[..]];
        let mut before = BitWriter::new();
        super::super::write_tokens_ans(&group, &code, None, &mut before).unwrap();
        let receipt = fill_unused_contexts(&mut code, source, None)
            .unwrap()
            .unwrap();
        assert!(receipt.1 < receipt.0);
        assert_eq!(code.context_map[..511], vec![b; 511]);
        assert_eq!(code.context_map[511], a);
        assert!(
            fill_unused_contexts(&mut code, source, None)
                .unwrap()
                .is_none()
        );
        let mut after = BitWriter::new();
        super::super::write_tokens_ans(&group, &code, None, &mut after).unwrap();
        assert_eq!(before.bits_written(), after.bits_written());
        assert_eq!(before.finish_with_padding(), after.finish_with_padding());
    }

    #[test]
    fn unused_context_runs_preserve_the_signaled_table_count() {
        let left: Vec<_> = (0..1024).map(|_| Token::new(0, 0)).collect();
        let right: Vec<_> = (0..1024).map(|_| Token::new(1, 24)).collect();
        let mut code =
            super::super::build_entropy_code_ans(&[left.as_slice(), right.as_slice()].concat(), 2);
        assert_eq!(code.histograms.len(), 2);
        let value = if code.context_map[0] == 0 { 0 } else { 24 };
        code.context_map = [0, 1].repeat(256);
        let used: Vec<_> = (0..512).step_by(2).map(|i| Token::new(i, value)).collect();
        let original = code.context_map.clone();
        assert!(
            fill_unused_contexts(&mut code, [used.as_slice()], None)
                .unwrap()
                .is_none()
        );
        assert_eq!(code.context_map, original);
    }

    #[test]
    fn source_partition_preserves_every_group_literal() {
        let groups = vec![
            (0..768)
                .map(|i| Token::new(i % 3, i % 32))
                .collect::<Vec<_>>(),
            (0..768)
                .map(|i| Token::new(i % 3, (i % 64) * 1024))
                .collect::<Vec<_>>(),
        ];
        let slices = groups.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let code = build_source_partition(&slices, 4, None, None)
            .unwrap()
            .unwrap();
        let clustered = frequencies(&code.context_map, code.histograms.len(), slices, None)
            .unwrap()
            .unwrap();
        assert_eq!(clustered.iter().flat_map(|f| f.values()).sum::<u32>(), 1536);
        for (cluster, values) in clustered.iter().enumerate() {
            for &value in values.keys() {
                let (symbol, _, _) = code.uint_configs[cluster].encode(value);
                assert!(code.histograms[cluster].counts[symbol as usize] > 0);
            }
        }
        let mut wire = BitWriter::new();
        super::super::write_entropy_code_ans(&code, &mut wire).unwrap();
        for group in groups {
            super::super::write_tokens_ans(&group, &code, None, &mut wire).unwrap();
        }
        assert!(wire.bits_written() > 0);
    }

    #[test]
    fn smooth_context_map_shrinks_fragmented_small_streams_and_preserves_decode() {
        // Construct a fragmented 4-cluster context map over 128 contexts where
        // each context carries only a few tokens from nearly identical distributions:
        // smoothing collapses fragmented runs and strictly reduces exact total wire bits.
        let num_contexts = 128usize;
        let mut group = Vec::new();
        for ctx in 0..num_contexts {
            let val = (ctx % 3) as u32;
            group.push(Token::new(ctx as u32, val));
            group.push(Token::new(ctx as u32, 0));
        }
        let mut code = super::super::build_entropy_code_ans(&group, num_contexts);
        // Synthesize a fragmented 4-cluster map with valid distributions covering {0,1,2}.
        let base_hist = Histogram::from_counts(&[200, 50, 50, 1]);
        let cache = AllowedCountsCache::shared();
        let h0 = ANSEncodingHistogram::from_histogram_cached(
            &base_hist,
            ANSHistogramStrategy::Precise,
            cache,
            true,
        )
        .unwrap();
        let d0 = AnsDistribution::from_normalized_counts_with_log_alpha(&h0.counts, 7).unwrap();
        let mut state = 0x1357_9bdfu32;
        code.context_map = (0..num_contexts)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state & 3) as u8
            })
            .collect();
        code.context_map[0] = 0;
        code.context_map[1] = 1;
        code.context_map[2] = 2;
        code.context_map[3] = 3;
        code.histograms = vec![h0.clone(), h0.clone(), h0.clone(), h0];
        code.distributions = vec![d0.clone(), d0.clone(), d0.clone(), d0];
        code.uint_configs = vec![Config::default(); 4];
        code.log_alpha_size = 7;
        code.libjxl_log_alpha = true;

        let slices = [group.as_slice()];
        let (before, after) = smooth_context_map(&mut code, &slices, false, None)
            .unwrap()
            .expect("fragmented identical-distribution map must shrink");
        assert!(after < before, "expected {after} < {before}");
        // Verify every token still encodes cleanly under the smoothed code and
        // matches exact counted bits.
        let mut wire = BitWriter::new();
        super::super::write_tokens_ans(&group, &code, None, &mut wire).unwrap();
        let counted = super::super::count_tokens_ans_stop(&group, &code, None, None).unwrap();
        assert_eq!(wire.bits_written(), counted);
        // Second call must be a no-op (never increases bits).
        assert!(
            smooth_context_map(&mut code, &slices, false, None)
                .unwrap()
                .is_none()
        );
    }
}
