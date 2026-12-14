// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Select reconstruction-scored quantizers with the coded QF residual chain.

use super::{AcStrategyMap, BlockRegion, COVERED_X, COVERED_Y, Search};
use crate::budget::vec_with_capacity_fallible;
use crate::error::{Result, check_stop};
use crate::vardct::dc_coding::ac_quant_field_token;
use alloc::vec::Vec;

const STATES: usize = 4;
const PRIOR_WEIGHT: f32 = 2.0;
const ROUNDS: usize = 2;
type Prices = [[f32; 512]; 4];

struct Owner {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    candidates: [(u8, f32); STATES],
    len: usize,
}

pub(super) struct Edit {
    region: BlockRegion,
    quant: u8,
}

impl Edit {
    pub(super) fn install(self, pitch: usize, quant: &mut [u8], floats: &mut [f32], scale: f32) {
        let BlockRegion { x, y, w, h } = self.region;
        for row in y..y + h {
            let start = row * pitch + x;
            quant[start..start + w].fill(self.quant);
            floats[start..start + w].fill(f32::from(self.quant) * scale);
        }
    }
}

pub(super) fn steps(distance: f32) -> u8 {
    if distance < 1.5 {
        0
    } else if distance < 2.0 {
        1
    } else {
        2
    }
}

fn candidates(current: u8, down: u8, x_heavy: bool) -> ([u8; STATES], usize) {
    let mut values = [current; STATES];
    let mut len = 1;
    if current > 1 {
        for q in (1..=down).filter_map(|delta| current.checked_sub(delta)) {
            if q != 0 {
                values[len] = q;
                len += 1;
            }
        }
        if x_heavy && current != u8::MAX {
            values[len] = current + 1;
            len += 1;
        }
    }
    (values, len)
}

pub(super) fn refine(
    search: &mut Search<'_>,
    layout: &AcStrategyMap,
    region: BlockRegion,
    x_heavy: bool,
    fallible: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<Edit>> {
    let down = steps(search.costs.params.distance);
    debug_assert_ne!(down, 0);
    let workers = crate::parallel::effective_threads().min(region.h);
    let owners = if workers > 1 && region.h >= 8 {
        let rows_per_band = region.h.div_ceil(workers);
        let bands = region.h.div_ceil(rows_per_band);
        let band_results = crate::parallel::parallel_map(bands, |band| {
            let y0 = region.y + band * rows_per_band;
            let y1 = (y0 + rows_per_band).min(region.y + region.h);
            let mut local = search.fork();
            score_owner_rows(
                &mut local,
                layout,
                region.x,
                region.x + region.w,
                y0,
                y1,
                down,
                x_heavy,
                fallible,
                stop,
            )
        });
        let mut owners = vec_with_capacity_fallible(fallible, region.w * region.h)?;
        for band in band_results {
            let band = band?;
            if fallible {
                owners
                    .try_reserve(band.len())
                    .map_err(crate::error::Error::from)?;
            }
            owners.extend(band);
        }
        owners
    } else {
        score_owner_rows(
            search,
            layout,
            region.x,
            region.x + region.w,
            region.y,
            region.y + region.h,
            down,
            x_heavy,
            fallible,
            stop,
        )?
    };

    let distance = search.costs.params.distance;
    let lambda = super::super::reconstruction::lambda(distance);
    let first_left = i32::from(layout.strategy_code(region.x, region.y));
    let n = owners.len();
    let mut chain = vec_with_capacity_fallible(fallible, n)?;
    chain.extend(
        owners
            .iter()
            .map(|owner| independent(&owner.candidates[..owner.len])),
    );
    let mut back = vec_with_capacity_fallible(fallible, n)?;
    back.resize(n, [0; STATES]);
    let mut prices = [[0.0; 512]; 4];
    for _ in 0..ROUNDS {
        check_stop(stop)?;
        reprice(first_left, &chain, &mut prices);
        resolve(first_left, &owners, lambda, &prices, &mut back, &mut chain);
    }
    let mut edits = vec_with_capacity_fallible(fallible, n)?;
    edits.extend(owners.into_iter().zip(chain).filter_map(|(owner, quant)| {
        (quant != owner.candidates[0].0).then_some(Edit {
            region: BlockRegion {
                x: owner.x,
                y: owner.y,
                w: owner.w,
                h: owner.h,
            },
            quant,
        })
    }));
    Ok(edits)
}

#[allow(clippy::too_many_arguments)]
fn score_owner_rows(
    search: &mut Search<'_>,
    layout: &AcStrategyMap,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    down: u8,
    x_heavy: bool,
    fallible: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<Owner>> {
    let mut owners = vec_with_capacity_fallible(fallible, (x1 - x0) * (y1 - y0))?;
    for y in y0..y1 {
        check_stop(stop)?;
        for x in x0..x1 {
            if x.is_multiple_of(8) {
                check_stop(stop)?;
            }
            if !layout.is_first(x, y) {
                continue;
            }
            let strategy = layout.raw_strategy(x, y);
            let (w, h) = (COVERED_X[strategy as usize], COVERED_Y[strategy as usize]);
            let current = search.group_quant(x, y, w, h);
            let (q, len) = if w.max(h) < 8 {
                candidates(current, down, x_heavy)
            } else {
                ([current; STATES], 1)
            };
            let mut owner = Owner {
                x,
                y,
                w,
                h,
                candidates: [(current, 0.0); STATES],
                len,
            };
            if len > 1 {
                let rates = search.rates.as_deref();
                let distance = search.costs.params.distance;
                search.costs.reconstruction_arms(
                    (x, y),
                    strategy,
                    &q[..len],
                    |raw| rates.and_then(|rates| rates.quote(strategy, raw, distance)),
                    &mut owner.candidates[..len],
                );
            }
            owners.push(owner);
        }
    }
    Ok(owners)
}

fn independent(candidates: &[(u8, f32)]) -> u8 {
    let mut best = candidates[0];
    for &candidate in &candidates[1..] {
        if candidate.1 < best.1 {
            best = candidate;
        }
    }
    best.0
}

#[inline]
fn residual(previous: i32, q: u8) -> (usize, usize) {
    let token = ac_quant_field_token(i32::from(q) - 1, previous);
    (
        (token.context() - 3) as usize,
        (token.value as usize).min(511),
    )
}

fn reprice(first_left: i32, chain: &[u8], prices: &mut Prices) {
    let mut counts = [[0u32; 512]; 4];
    let mut totals = [0u32; 4];
    let mut previous = first_left;
    for &q in chain {
        let (context, value) = residual(previous, q);
        counts[context][value] += 1;
        totals[context] += 1;
        previous = i32::from(q) - 1;
    }
    for c in 0..4 {
        let denom = totals[c] as f32 + PRIOR_WEIGHT;
        for v in 0..512 {
            // Exactly 2^-(min(v, 99) + 1), built from the exponent bits.
            let prior = PRIOR_WEIGHT * f32::from_bits((126 - (v as u32).min(99)) << 23);
            let ratio = (counts[c][v] as f32 + prior) / denom;
            prices[c][v] = -jxl_simd::fast_log2f(ratio);
        }
    }
}

fn resolve(
    first_left: i32,
    owners: &[Owner],
    lambda: f32,
    prices: &Prices,
    back: &mut [[u8; STATES]],
    chain: &mut [u8],
) {
    let mut prev_q = [0; STATES];
    let mut prev_cost = [0.0; STATES];
    let mut prev_len = 0;
    let price = |previous, q| {
        let (c, v) = residual(previous, q);
        lambda * prices[c][v]
    };
    for (i, owner) in owners.iter().enumerate() {
        let current = &owner.candidates[..owner.len];
        let mut cost = [f32::INFINITY; STATES];
        for (s, &(q, distortion)) in current.iter().enumerate() {
            if i == 0 {
                cost[s] = distortion + price(first_left, q);
            } else {
                for p in 0..prev_len {
                    let total = prev_cost[p] + distortion + price(i32::from(prev_q[p]) - 1, q);
                    if total < cost[s] {
                        cost[s] = total;
                        back[i][s] = p as u8;
                    }
                }
            }
        }
        let floor = cost[..owner.len]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        for (s, &(q, _)) in current.iter().enumerate() {
            prev_q[s] = q;
            cost[s] -= floor;
        }
        prev_cost = cost;
        prev_len = owner.len;
    }
    let mut state = (0..prev_len)
        .min_by(|&a, &b| prev_cost[a].total_cmp(&prev_cost[b]))
        .unwrap_or(0);
    for i in (0..owners.len()).rev() {
        chain[i] = owners[i].candidates[state].0;
        state = back[i][state] as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_order_matches_extra_slow() {
        assert_eq!(candidates(4, 2, true), ([4, 3, 2, 5], 4));
        assert_eq!(candidates(4, 1, false), ([4, 3, 4, 4], 2));
        assert_eq!(candidates(2, 2, true), ([2, 1, 3, 2], 3));
        assert_eq!(candidates(1, 2, true), ([1; 4], 1));
        assert_eq!(candidates(255, 2, true), ([255, 254, 253, 255], 3));
    }

    #[test]
    fn normalized_chain_keeps_small_cost_differences() {
        // ExtraSlow's long-chain arithmetic witness.
        let n = 65_536;
        let owners: Vec<_> = (0..n)
            .map(|x| Owner {
                x,
                y: 0,
                w: 1,
                h: 1,
                candidates: [(14, 100.0), (13, 99.99), (0, 0.0), (0, 0.0)],
                len: 2,
            })
            .collect();
        let mut chain = vec![14; n];
        resolve(
            13,
            &owners,
            1.0,
            &[[0.1; 512]; 4],
            &mut vec![[0; 4]; n],
            &mut chain,
        );
        assert!(chain.iter().all(|&q| q == 13));
    }
}
