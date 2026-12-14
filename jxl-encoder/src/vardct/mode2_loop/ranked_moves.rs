// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use core::cmp::Ordering;
use std::collections::BinaryHeap;

struct Entry<T> {
    priority: f32,
    ordinal: usize,
    value: T,
}

impl<T> Ord for Entry<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .priority
            .partial_cmp(&self.priority)
            .unwrap_or(Ordering::Equal)
            .then(self.ordinal.cmp(&other.ordinal))
    }
}

impl<T> PartialOrd for Entry<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> PartialEq for Entry<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<T> Eq for Entry<T> {}

/// Keep the same prefix as a stable descending-priority sort. Each crop
/// retains only the moves its budget allows it to evaluate.
pub(super) struct RankedMoves<T> {
    entries: BinaryHeap<Entry<T>>,
    limit: usize,
    ordinal: usize,
}

impl<T> RankedMoves<T> {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            entries: BinaryHeap::new(),
            limit,
            ordinal: 0,
        }
    }

    pub(super) fn push(&mut self, priority: f32, value: T) {
        debug_assert!(!priority.is_nan());
        let entry = Entry {
            priority,
            ordinal: self.ordinal,
            value,
        };
        self.ordinal += 1;
        if self.entries.len() < self.limit {
            self.entries.push(entry);
        } else if let Some(mut worst) = self.entries.peek_mut()
            && entry < *worst
        {
            *worst = entry;
        }
    }

    pub(super) fn into_rank_order(self) -> impl Iterator<Item = T> {
        self.entries
            .into_sorted_vec()
            .into_iter()
            .map(|entry| entry.value)
    }
}

#[cfg(test)]
mod tests {
    use super::RankedMoves;

    #[test]
    fn retained_order_matches_full_stable_sort() {
        let input = (0..4000)
            .map(|i| (((i * 109 + 133) % 127) as f32, i))
            .collect::<Vec<_>>();
        let mut reference = input.clone();
        reference.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for budget in [0, 1, 16, 48, 65, input.len() + 1] {
            let mut best = RankedMoves::new(budget);
            for &(priority, rank) in &input {
                best.push(priority, rank);
            }
            assert!(
                best.into_rank_order()
                    .eq(reference.iter().take(budget).map(|p| p.1))
            );
        }
    }
}
