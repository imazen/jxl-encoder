// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::{Channel, adjust_quant_bias, nz_context, pack_signed, zd_offset, zero_density_context};
use alloc::vec::Vec;

const MAX_POSITIONS: usize = 256;
const PER_CHANNEL: usize = 4;
const PRICE_CAP: usize = PER_CHANNEL * 6;
pub(in crate::vardct) const MAX_COST_BITS: f32 = 2.0;

/// Search effort for one transform. Busy, saturated ExtraSlow frames
/// use the area-scaled schedule when their layout selector is active.
#[derive(Clone, Copy)]
pub(in crate::vardct) struct Budget {
    pub rounds: usize,
    pub cv_tries: usize,
    pub extra_tries: usize,
    positions: usize,
    per_channel: usize,
}

impl Budget {
    pub(in crate::vardct) fn for_block(covered: usize, area: bool) -> Self {
        let per_channel = if area {
            (PER_CHANNEL * covered).div_ceil(16).clamp(1, PER_CHANNEL)
        } else {
            PER_CHANNEL
        };
        Self {
            rounds: if area && covered <= 2 { 1 } else { 2 },
            cv_tries: 2.min(per_channel),
            extra_tries: if area { (4 * covered / 16).min(4) } else { 4 },
            positions: if area {
                MAX_POSITIONS.min((63 * covered).div_ceil(4))
            } else {
                MAX_POSITIONS
            },
            per_channel,
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::vardct) struct Move {
    pub channel: usize,
    pub index: usize,
    pub from: i32,
    pub to: i32,
    pub bits: f32,
    position: usize,
    distortion: f32,
    proxy: f32,
}

impl Move {
    pub(in crate::vardct) fn nonzero_after(self, count: usize) -> usize {
        count + usize::from(self.to != 0) - usize::from(self.from != 0)
    }

    fn count_kind(self) -> usize {
        self.nonzero_after(1)
    }
}

pub(in crate::vardct) struct Quote<'a, F> {
    pub input: Channel<'a>,
    pub covered: usize,
    pub contexts: usize,
    pub price: F,
}

#[derive(Clone, Copy)]
struct Prefix {
    bits: f32,
    remaining: usize,
    previous: usize,
}

impl<F: Fn(usize, u32) -> f32> Quote<'_, F> {
    fn start(&self, size: usize, nonzero: usize) -> Prefix {
        Prefix {
            bits: (self.price)(
                nz_context(
                    self.input.predicted,
                    self.input.block_context,
                    self.contexts,
                ),
                nonzero as u32,
            ),
            remaining: nonzero,
            previous: usize::from(nonzero <= size / 16),
        }
    }

    fn token(&self, prefix: Prefix, k: usize, level: i32) -> f32 {
        let context = zd_offset(self.input.block_context, self.contexts)
            + zero_density_context(
                prefix.remaining,
                k,
                self.covered,
                self.covered.trailing_zeros() as usize,
                prefix.previous,
            );
        (self.price)(context, pack_signed(level))
    }

    fn append(&self, prefix: &mut Prefix, k: usize, level: i32) {
        if prefix.remaining != 0 {
            prefix.bits += self.token(*prefix, k, level);
            prefix.previous = usize::from(level != 0);
            prefix.remaining -= prefix.previous;
        }
    }

    pub(in crate::vardct) fn bits(
        &self,
        levels: &[i32],
        nonzero: usize,
        change: Option<Move>,
    ) -> f32 {
        let mut prefix = self.start(
            levels.len(),
            change.map_or(nonzero, |m| m.nonzero_after(nonzero)),
        );
        for (k, &index) in self.input.scan.iter().enumerate().skip(self.covered) {
            if prefix.remaining == 0 {
                break;
            }
            let level = change
                .filter(|m| m.position == k)
                .map_or(levels[index as usize], |m| m.to);
            self.append(&mut prefix, k, level);
        }
        prefix.bits
    }

    /// Share every prefix up to the edit, retaining the original f32 order.
    fn price_moves(
        &self,
        levels: &[i32],
        nonzero: usize,
        options: &[Move],
    ) -> ([f32; PRICE_CAP], f32) {
        let mut last = [0; 3];
        let mut order = [0; PRICE_CAP];
        let order = &mut order[..options.len()];
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i;
            let m = options[i];
            last[m.count_kind()] = last[m.count_kind()].max(m.position);
        }
        order.sort_unstable_by_key(|&i| (options[i].position, i));
        let mut prefixes =
            [0, 1, 2].map(|kind| self.start(levels.len(), (nonzero + kind).saturating_sub(1)));
        let mut quotes = [prefixes[1]; PRICE_CAP];
        let mut next = 0;
        for (k, &index) in self.input.scan.iter().enumerate().skip(self.covered) {
            if next == order.len() && prefixes[1].remaining == 0 {
                break;
            }
            let level = levels[index as usize];
            let base = (prefixes[1].remaining != 0).then(|| self.token(prefixes[1], k, level));
            // Two positions past an edit the count and previous symbol
            // have both rejoined the unedited walk.
            for &i in &order[..next] {
                if k == options[i].position + 1 {
                    self.append(&mut quotes[i], k, level);
                } else if let Some(bits) = base {
                    quotes[i].bits += bits;
                }
            }
            while let Some(&i) = order.get(next) {
                let m = options[i];
                if m.position != k {
                    break;
                }
                quotes[i] = prefixes[m.count_kind()];
                self.append(&mut quotes[i], k, m.to);
                next += 1;
            }
            if let Some(bits) = base {
                prefixes[1].bits += bits;
                prefixes[1].previous = usize::from(level != 0);
                prefixes[1].remaining -= prefixes[1].previous;
            }
            for kind in [0, 2] {
                if k < last[kind] {
                    self.append(&mut prefixes[kind], k, level);
                }
            }
        }
        (quotes.map(|p| p.bits), prefixes[1].bits)
    }

    pub(in crate::vardct) fn nominate(
        &self,
        levels: &[i32],
        nonzero: usize,
        distance: f32,
        lambda: f32,
        budget: Budget,
        scratch: &mut Vec<Move>,
        ranked: &mut Vec<Move>,
    ) {
        scratch.clear();
        let input = self.input;
        let weight = input.weight(distance);
        for (position, &index) in input
            .scan
            .iter()
            .enumerate()
            .skip(self.covered)
            .take(budget.positions)
        {
            let index = index as usize;
            let from = levels[index];
            let ideal = input.source[index] * input.inv_qm[index] * input.q_scaled;
            let base = (ideal - adjust_quant_bias(from, input.channel)).powi(2);
            let mut push = |to| {
                let distortion =
                    weight * ((ideal - adjust_quant_bias(to, input.channel)).powi(2) - base);
                scratch.push(Move {
                    channel: input.channel,
                    index,
                    from,
                    to,
                    position,
                    distortion,
                    bits: 0.0,
                    proxy: 0.0,
                });
            };
            if from != 0 {
                push(from - from.signum());
                push(from + from.signum());
            } else if ideal.abs() >= 0.25 {
                push(if ideal > 0.0 { 1 } else { -1 });
            }
        }
        let price_cap = 6 * budget.per_channel;
        if scratch.len() > price_cap {
            let compare = |a: &Move, b: &Move| {
                a.distortion
                    .total_cmp(&b.distortion)
                    .then_with(|| a.position.cmp(&b.position))
                    .then_with(|| a.to.unsigned_abs().cmp(&b.to.unsigned_abs()))
            };
            scratch.select_nth_unstable_by(price_cap, compare);
            scratch.truncate(price_cap);
            scratch.sort_unstable_by(compare);
        }
        let (quotes, base) = self.price_moves(levels, nonzero, scratch);
        for (m, bits) in scratch.iter_mut().zip(quotes) {
            m.bits = bits - base;
            m.proxy = m.distortion + lambda * m.bits;
        }
        scratch.retain(|m| m.bits <= MAX_COST_BITS);
        scratch.sort_by(|a, b| a.proxy.total_cmp(&b.proxy));
        ranked.extend(scratch.iter().take(budget.per_channel).copied());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_quotes_preserve_full_token_walk() {
        let scan: Vec<_> = (0..64).collect();
        let quote = Quote {
            input: Channel {
                channel: 1,
                scan: &scan,
                source: &[1.0; 64],
                inv_qm: &[1.0; 64],
                q_scaled: 1.0,
                block_context: 0,
                predicted: 32,
            },
            covered: 1,
            contexts: 1,
            price: |ctx: usize, value: u32| (ctx ^ value as usize) as f32 / 37.0 + 0.75,
        };
        for count in [0, 1, 4, 7, 20] {
            let mut levels = [0; 64];
            for k in 0..count {
                levels[1 + k * 3] = if k % 2 == 0 { 1 } else { -2 };
            }
            let options: Vec<_> = [1, 4, 8, 18, 63]
                .into_iter()
                .flat_map(|position| {
                    [0, 1].map(|to| Move {
                        channel: 1,
                        index: position,
                        from: levels[position],
                        to,
                        position,
                        distortion: 0.0,
                        bits: 0.0,
                        proxy: 0.0,
                    })
                })
                .filter(|m| m.to != m.from)
                .collect();
            let (prices, base) = quote.price_moves(&levels, count, &options);
            assert_eq!(base.to_bits(), quote.bits(&levels, count, None).to_bits());
            for (&m, bits) in options.iter().zip(prices) {
                assert_eq!(
                    bits.to_bits(),
                    quote.bits(&levels, count, Some(m)).to_bits()
                );
            }
        }
    }
}
