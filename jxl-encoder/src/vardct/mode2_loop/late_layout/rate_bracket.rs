// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Choose the next legal quantizer to quote at an incumbent rate.

pub(super) struct RateBracket {
    target: f64,
    seed: u8,
    quotes: Vec<(u8, f64)>,
}

impl RateBracket {
    pub(super) fn new(target: f64, seed: u8) -> Self {
        Self {
            target,
            seed,
            quotes: Vec::new(),
        }
    }

    pub(super) fn next(&self) -> Option<u8> {
        let Some(&(first, first_bits)) = self.quotes.first() else {
            return Some(self.seed);
        };
        if self.quotes.iter().any(|&(_, cost)| cost == self.target) {
            return None;
        }
        // Entropy and context changes can make rates nonmonotone. Examine
        // observed adjacent pairs in both directions before expanding.
        let tightest = self
            .quotes
            .windows(2)
            .filter(|pair| (pair[0].1 < self.target) != (pair[1].1 < self.target))
            .min_by_key(|pair| pair[1].0 - pair[0].0);
        if let Some(pair) = tightest {
            let (lo, hi) = (pair[0].0, pair[1].0);
            return (hi - lo > 1).then(|| lo + (hi - lo) / 2);
        }
        if first_bits > self.target {
            (first > 1).then(|| (first / 2).max(1))
        } else {
            let last = self.quotes.last().expect("nonempty bracket").0;
            (last < u8::MAX).then(|| last.saturating_mul(2))
        }
    }

    pub(super) fn observe(&mut self, qf: u8, bits: f64) {
        let index = self.quotes.partition_point(|&(prior, _)| prior < qf);
        debug_assert!(self.quotes.get(index).is_none_or(|&(prior, _)| prior != qf));
        self.quotes.insert(index, (qf, bits));
    }
}

#[cfg(test)]
mod tests {
    use super::RateBracket;

    #[test]
    fn finds_both_sides_and_stops_on_adjacent_quantizers() {
        let mut bracket = RateBracket::new(20.0, 12);
        for (qf, bits) in [(12, 36.0), (6, 16.0), (9, 26.0), (7, 21.0)] {
            assert_eq!(bracket.next(), Some(qf));
            bracket.observe(qf, bits);
        }
        assert_eq!(bracket.next(), None);
    }

    #[test]
    fn expands_to_wire_limits_and_handles_nonmonotone_quotes() {
        let mut upper = RateBracket::new(20.0, 140);
        upper.observe(140, 12.0);
        assert_eq!(upper.next(), Some(255));
        upper.observe(255, 15.0);
        assert_eq!(upper.next(), None);

        let mut lower = RateBracket::new(20.0, 2);
        lower.observe(2, 25.0);
        assert_eq!(lower.next(), Some(1));
        lower.observe(1, 29.0);
        assert_eq!(lower.next(), None);

        let mut inverted = RateBracket::new(20.0, 6);
        inverted.observe(2, 32.0);
        inverted.observe(6, 10.0);
        assert_eq!(inverted.next(), Some(4));
        inverted.observe(4, 20.0);
        assert_eq!(inverted.next(), None);
    }
}
