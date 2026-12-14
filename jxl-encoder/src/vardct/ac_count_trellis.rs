// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! VarDCT coefficient search under frozen entropy prices. A state specifies
//! the number of nonzeros still to code and the previous coefficient's flag.
//! Tail costs depend on those states. The neighbor-dependent count header is
//! priced separately so the same solved tail can answer a different head.

use alloc::vec::Vec;

use super::common::pack_signed;

const WINDOW: usize = 1024;
const RADIUS: usize = 6;
const STATES: usize = 2 * RADIUS + 1;

#[derive(Clone, Default)]
struct Step {
    first: usize,
    levels: [i32; 3],
    choices: [[u8; 2]; STATES],
}

struct Costs {
    first: usize,
    pairs: [[f32; 2]; STATES],
}

impl Costs {
    fn empty(first: usize) -> Self {
        Self {
            first,
            pairs: [[f32::INFINITY; 2]; STATES],
        }
    }

    #[inline]
    fn get(&self, remaining: usize, previous: usize) -> f32 {
        self.pairs
            .get(remaining.wrapping_sub(self.first))
            .map_or(f32::INFINITY, |pair| pair[previous])
    }
}

/// Scratch and backpointers owned by one group's coefficient quantizer.
#[derive(Default)]
pub(super) struct CountTrellis {
    steps: Vec<Step>,
    suffix_count: usize,
    head: Option<Costs>,
}

impl CountTrellis {
    /// Each nonzero level carries its distortion relative to setting that slot
    /// to zero. Unused entries have level zero. The seed determines the count
    /// band and the fixed high-frequency suffix on large transforms.
    pub(super) fn solve(
        &mut self,
        seed: &[i32],
        levels: impl Fn(usize) -> [(i32, f32); 3],
        context: impl Fn(usize, usize) -> usize,
        price: impl Fn(usize, u32) -> [f32; 2],
        lambda: f32,
    ) {
        let window = seed.len().min(WINDOW);
        self.steps.resize_with(window, Step::default);
        self.suffix_count = seed[window..].iter().filter(|&&q| q != 0).count();

        // The fixed suffix has identical distortion for every path. Its first
        // symbol still depends on how the adjustable prefix ends.
        let mut tail_costs = [0.0; 2];
        let mut remaining = self.suffix_count;
        let mut previous = None;
        for (position, &q) in seed.iter().enumerate().skip(window) {
            if remaining == 0 {
                break;
            }
            let mut pair = price(context(position, remaining), pack_signed(q));
            if let Some(p) = previous {
                pair = [pair[p]; 2];
            }
            for (tail, bits) in tail_costs.iter_mut().zip(pair) {
                *tail += lambda * bits;
            }
            let flag = usize::from(q != 0);
            previous = Some(flag);
            remaining -= flag;
        }

        let mut tails = Costs::empty(self.suffix_count);
        tails.pairs[0] = tail_costs;
        let mut center = self.suffix_count;
        let mut possible = self.suffix_count;
        for (position, step) in self.steps.iter_mut().enumerate().rev() {
            center += usize::from(seed[position] != 0);
            let levels = levels(position);
            step.levels = levels.map(|(q, _)| q);
            let symbols = step.levels.map(pack_signed);
            possible += usize::from(symbols[0] != 0);
            let start = self.suffix_count.max(center.saturating_sub(RADIUS));
            let end = possible.min(center + RADIUS);
            step.first = start;
            let mut current = Costs::empty(start);

            // Neighboring counts often share a JPEG XL histogram context for
            // multi-block transforms. Price the levels once for that context.
            let mut priced_context = usize::MAX;
            let mut zero = [0.0; 2];
            let mut nonzero = [f32::INFINITY; 2];
            let mut nonzero_choice = [0; 2];
            for count in start..=end {
                let i = count - start;
                if count == 0 {
                    current.pairs[i] = [0.0; 2];
                    continue;
                }

                let zero_tail = tails.get(count, 0);
                let nonzero_tail = if count == 1 && self.suffix_count == 0 {
                    // After the last nonzero there are no more AC tokens.
                    0.0
                } else {
                    tails.get(count - 1, 1)
                };
                if !zero_tail.is_finite() && !nonzero_tail.is_finite() {
                    continue;
                }
                let ctx = context(position, count);
                if ctx != priced_context {
                    priced_context = ctx;
                    zero = price(ctx, 0).map(|p| p * lambda);
                    nonzero = [f32::INFINITY; 2];
                    for (level, (&symbol, (_, delta))) in symbols.iter().zip(levels).enumerate() {
                        if symbol == 0 {
                            break;
                        }
                        for (p, bits) in price(ctx, symbol).into_iter().enumerate() {
                            let cost = delta + lambda * bits;
                            if cost < nonzero[p] {
                                nonzero[p] = cost;
                                nonzero_choice[p] = (level + 1) as u8;
                            }
                        }
                    }
                }
                for p in 0..2 {
                    let keep = nonzero[p] + nonzero_tail;
                    let drop = zero[p] + zero_tail;
                    let (cost, choice) = if keep < drop {
                        (keep, nonzero_choice[p])
                    } else {
                        (drop, 0)
                    };
                    current.pairs[i][p] = cost;
                    step.choices[i][p] = choice;
                }
            }
            tails = current;
        }
        self.head = Some(tails);
    }

    /// Select the cheapest count under this block's nonzero header and write
    /// its path. The remainder outside the search window stays in place.
    pub(super) fn apply(
        &self,
        coefficients: &mut [i32],
        previous_one_limit: usize,
        header: impl Fn(usize) -> f32,
    ) -> usize {
        let head = self.head.as_ref().expect("solve the AC trellis first");
        let (mut best, mut count) = if self.suffix_count == 0 {
            (header(0), 0)
        } else {
            (f32::INFINITY, self.suffix_count)
        };
        for (offset, pair) in head.pairs.iter().enumerate() {
            let n = head.first + offset;
            let tail = pair[usize::from(n <= previous_one_limit)];
            if tail.is_finite() {
                let cost = header(n) + tail;
                if cost < best {
                    (best, count) = (cost, n);
                }
            }
        }
        if !best.is_finite() {
            return coefficients.iter().filter(|&&q| q != 0).count();
        }

        let mut remaining = count;
        let mut previous = usize::from(count <= previous_one_limit);
        for (q, step) in coefficients.iter_mut().zip(&self.steps) {
            if remaining == 0 {
                *q = 0;
                continue;
            }
            let choice = step.choices[remaining - step.first][previous];
            *q = if choice == 0 {
                0
            } else {
                step.levels[usize::from(choice) - 1]
            };
            previous = usize::from(*q != 0);
            remaining -= previous;
        }
        debug_assert_eq!(remaining, self.suffix_count);
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context(position: usize, count: usize) -> usize {
        position * 11 + count
    }

    fn price(ctx: usize, symbol: u32) -> [f32; 2] {
        let s = symbol as usize;
        [
            ((ctx * 3 + s * 4) % 19) as f32 * 0.5,
            ((ctx * 7 + s * 3) % 13) as f32 * 0.5,
        ]
    }

    fn direct(q: &[i32], delta: impl Fn(usize, i32) -> f32, header: impl Fn(usize) -> f32) -> f32 {
        let mut remaining = q.iter().filter(|&&v| v != 0).count();
        let mut cost = header(remaining);
        let mut previous = usize::from(remaining <= 2);
        for (pos, &q) in q.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            cost += delta(pos, q) + price(context(pos, remaining), pack_signed(q))[previous];
            previous = usize::from(q != 0);
            remaining -= previous;
        }
        cost
    }

    #[test]
    fn counts_predecessor_and_early_end_match_exhaustive_paths() {
        for fixture in 0..17 {
            let delta = |i, q| {
                if q == 0 {
                    0.0
                } else {
                    (((i * 13 + (q + 2) as usize * 9 + fixture) % 31) as f32 - 23.0) * 0.5
                }
            };
            let seed = [1, 0, 0, -2, 1];
            let mut trellis = CountTrellis::default();
            trellis.solve(
                &seed,
                |i| [(1, delta(i, 1)), (-2, delta(i, -2)), (0, 0.0)],
                context,
                price,
                1.0,
            );
            // Changing the count price leaves the solved coefficient tail live.
            for preferred in 0..=seed.len() {
                let header = |count| usize::abs_diff(preferred, count) as f32 * 4.0;
                let mut chosen = seed;
                let count = trellis.apply(&mut chosen, 2, header);
                assert_eq!(count, chosen.iter().filter(|&&q| q != 0).count());
                let mut optimum = f32::INFINITY;
                for path in 0..3usize.pow(seed.len() as u32) {
                    let q: [i32; 5] =
                        core::array::from_fn(|i| [0, 1, -2][path / 3usize.pow(i as u32) % 3]);
                    optimum = optimum.min(direct(&q, delta, header));
                }
                assert_eq!(direct(&chosen, delta, header), optimum);
            }
        }
    }

    #[test]
    fn fixed_suffix_is_priced_for_both_predecessors() {
        let mut seed = [0; WINDOW + 5];
        seed[WINDOW] = -2;
        seed[WINDOW + 3] = 1;
        seed[WINDOW - 1] = 1;
        let delta = |pos, q| {
            if pos == WINDOW - 1 && q != 0 {
                -3.0
            } else {
                0.0
            }
        };
        let header = |count| count as f32;
        let mut trellis = CountTrellis::default();
        trellis.solve(
            &seed,
            |pos| {
                if pos == WINDOW - 1 {
                    [(1, -3.0), (0, 0.0), (0, 0.0)]
                } else {
                    [(0, 0.0); 3]
                }
            },
            context,
            price,
            1.0,
        );
        let mut chosen = seed;
        trellis.apply(&mut chosen, 2, header);
        assert_eq!(&chosen[WINDOW..], &seed[WINDOW..]);
        let mut alternative = seed;
        alternative[WINDOW - 1] = 0;
        assert_eq!(
            direct(&chosen, delta, header),
            direct(&seed, delta, header).min(direct(&alternative, delta, header))
        );
    }
}
