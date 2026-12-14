// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Complete rectangular covers of one VarDCT tile. The caller prices each
//! placement in a common rate-distortion objective before searching.

use alloc::vec::Vec;
use hashbrown::HashMap;

#[path = "layout_slicing.rs"]
mod slicing;

#[derive(Clone, Copy)]
pub(super) struct Rectangle {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub cost: f64,
}

#[derive(Clone, Copy)]
struct Placement {
    index: usize,
    cells: u64,
    saving: f64,
}

#[derive(Clone, Copy)]
struct Decision {
    saving: f64,
    next: Option<Placement>,
}

struct Frontier {
    full: u64,
    by_anchor: [Vec<Placement>; 64],
    memo: HashMap<u64, Decision>,
    states_left: usize,
}

impl Frontier {
    fn best_saving(&mut self, mut occupied: u64) -> f64 {
        // A first uncovered cell without a rectangle of its own must be
        // covered by its singleton. Keep that forced step out of the memo.
        let anchor = loop {
            if occupied == self.full {
                return 0.0;
            }
            let anchor = (self.full & !occupied).trailing_zeros() as usize;
            if !self.by_anchor[anchor].is_empty() {
                break anchor;
            }
            occupied |= 1u64 << anchor;
        };
        if let Some(node) = self.memo.get(&occupied) {
            return node.saving;
        }
        if self.states_left == 0 {
            // Finish with singleton transforms. This remains a legal
            // complete plan at every budget and for partial edge tiles.
            return 0.0;
        }
        self.states_left -= 1;

        let mut best = Decision {
            saving: 0.0,
            next: None,
        };
        for i in 0..self.by_anchor[anchor].len() {
            let piece = self.by_anchor[anchor][i];
            if occupied & piece.cells == 0 {
                let saving = piece.saving + self.best_saving(occupied | piece.cells);
                if saving > best.saving {
                    best = Decision {
                        saving,
                        next: Some(piece),
                    };
                }
            }
        }
        self.memo.insert(occupied, best);
        best.saving
    }
}

/// Choose at most one placement at each occupied cell in a tile up to 8×8.
/// Each cell must have a finite singleton cost. `state_limit` caps the
/// number of expanded states. A full search gives the minimum additive
/// cost, including covers that have no straight horizontal or vertical cut.
/// On exhaustion the best slicing cover also competes at the same prices.
pub(super) fn select_cover(
    width: usize,
    height: usize,
    rectangles: &[Rectangle],
    state_limit: usize,
) -> Option<Vec<usize>> {
    if !(1..=8).contains(&width) || !(1..=8).contains(&height) {
        return None;
    }
    let count = width * height;
    let mut leaves = [None; 64];
    for (index, rect) in rectangles.iter().enumerate() {
        if rect.width == 0
            || rect.height == 0
            || rect.width > width
            || rect.height > height
            || rect.x > width - rect.width
            || rect.y > height - rect.height
        {
            return None;
        }
        if rect.width == 1 && rect.height == 1 && rect.cost.is_finite() {
            let leaf: &mut Option<usize> = &mut leaves[rect.y * width + rect.x];
            if leaf.is_none_or(|old| rect.cost < rectangles[old].cost) {
                *leaf = Some(index);
            }
        }
    }
    if leaves[..count].iter().any(Option::is_none) {
        return None;
    }

    let mut search = Frontier {
        full: u64::MAX >> (64 - count),
        by_anchor: core::array::from_fn(|_| Vec::new()),
        memo: HashMap::new(),
        states_left: state_limit,
    };
    // Removing a rectangle with no saving is exact: its singleton fallback
    // covers the same cells without taking any space from other rectangles.
    for (index, rect) in rectangles.iter().enumerate() {
        if rect.width * rect.height == 1 || !rect.cost.is_finite() {
            continue;
        }
        let mut base_cost = 0.0;
        let mut cells = 0;
        for y in rect.y..rect.y + rect.height {
            for x in rect.x..rect.x + rect.width {
                let cell = y * width + x;
                base_cost += rectangles[leaves[cell]?].cost;
                cells |= 1u64 << cell;
            }
        }
        let saving = base_cost - rect.cost;
        if saving.is_finite() && saving > 0.0 {
            search.by_anchor[rect.y * width + rect.x].push(Placement {
                index,
                cells,
                saving,
            });
        }
    }
    for (anchor, choices) in search.by_anchor[..count].iter_mut().enumerate() {
        // Explore the largest local savings before the leaf. Distinct costs
        // and input order give deterministic traversal at the work limit.
        choices.sort_by(|a, b| b.saving.total_cmp(&a.saving).then(a.index.cmp(&b.index)));
        if !choices.is_empty() {
            choices.push(Placement {
                index: leaves[anchor]?,
                cells: 1 << anchor,
                saving: 0.0,
            });
        }
    }

    search.best_saving(0);
    let mut selected = Vec::with_capacity(count);
    let mut occupied = 0;
    while occupied != search.full {
        let anchor = (search.full & !occupied).trailing_zeros() as usize;
        if search.by_anchor[anchor].is_empty() {
            selected.push(leaves[anchor]?);
            occupied |= 1u64 << anchor;
        } else if let Some(piece) = search.memo.get(&occupied).and_then(|node| node.next) {
            selected.push(piece.index);
            occupied |= piece.cells;
        } else {
            for (cell, leaf) in leaves[..count].iter().enumerate().skip(anchor) {
                if occupied & (1u64 << cell) == 0 {
                    selected.push((*leaf)?);
                }
            }
            break;
        }
    }
    if search.states_left == 0
        && let Some(fallback) = slicing::cover(width, height, rectangles)
    {
        let cost = |cover: &[usize]| cover.iter().map(|&i| rectangles[i].cost).sum::<f64>();
        if cost(&fallback) < cost(&selected) {
            return Some(fallback);
        }
    }
    Some(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn singles(width: usize, height: usize) -> Vec<Rectangle> {
        (0..width * height)
            .map(|i| Rectangle {
                x: i % width,
                y: i / width,
                width: 1,
                height: 1,
                cost: 4.0,
            })
            .collect()
    }

    fn verified_cost(width: usize, height: usize, pieces: &[Rectangle], cover: &[usize]) -> f64 {
        let mut seen = [false; 64];
        let mut cost = 0.0;
        for &index in cover {
            let p = pieces[index];
            cost += p.cost;
            for y in p.y..p.y + p.height {
                for x in p.x..p.x + p.width {
                    assert!(x < width && y < height);
                    assert!(!core::mem::replace(&mut seen[y * width + x], true));
                }
            }
        }
        assert!(seen[..width * height].iter().all(|&occupied| occupied));
        cost
    }

    #[test]
    fn finds_a_cover_with_no_guillotine_cut() {
        let mut pieces = singles(3, 3);
        for (x, y, width, height) in [(0, 0, 2, 1), (2, 0, 1, 2), (1, 2, 2, 1), (0, 1, 1, 2)] {
            pieces.push(Rectangle {
                x,
                y,
                width,
                height,
                cost: 1.0,
            });
        }
        let cover = select_cover(3, 3, &pieces, 256).unwrap();
        assert_eq!(verified_cost(3, 3, &pieces, &cover), 8.0);
        assert_eq!(cover.len(), 5);
        let slicing = select_cover(3, 3, &pieces, 0).unwrap();
        assert_eq!(verified_cost(3, 3, &pieces, &slicing), 15.0);
    }

    #[test]
    fn maximizes_combined_savings_over_the_best_local_move() {
        let mut pieces = singles(4, 1);
        for (x, cost) in [(1, 1.0), (0, 2.0), (2, 2.0)] {
            pieces.push(Rectangle {
                x,
                y: 0,
                width: 2,
                height: 1,
                cost,
            });
        }
        let cover = select_cover(4, 1, &pieces, 32).unwrap();
        assert_eq!(cover, [5, 6]);
        assert_eq!(verified_cost(4, 1, &pieces, &cover), 4.0);
    }

    #[test]
    fn bounded_search_always_covers_partial_and_full_tiles() {
        for width in 1..=8 {
            for height in 1..=8 {
                let mut pieces = singles(width, height);
                pieces.push(Rectangle {
                    x: 0,
                    y: 0,
                    width,
                    height,
                    cost: -3.0,
                });
                for limit in [0, 1, 8] {
                    let cover = select_cover(width, height, &pieces, limit).unwrap();
                    let cost = verified_cost(width, height, &pieces, &cover);
                    assert_eq!(cost, -3.0);
                }
            }
        }
    }

    #[test]
    fn agrees_with_exhaustive_covers_on_small_signed_cost_tables() {
        fn exhaustive(pieces: &[Rectangle], occupied: u16) -> f64 {
            let hole = (!occupied & 0x1ff).trailing_zeros() as usize;
            if hole >= 9 {
                return 0.0;
            }
            let mut best = f64::INFINITY;
            for rect in pieces.iter().filter(|r| r.y * 3 + r.x == hole) {
                let mut cells = 0;
                for y in rect.y..rect.y + rect.height {
                    for x in rect.x..rect.x + rect.width {
                        cells |= 1u16 << (y * 3 + x);
                    }
                }
                if cells & occupied == 0 {
                    best = best.min(rect.cost + exhaustive(pieces, occupied | cells));
                }
            }
            best
        }

        for seed in 0..24 {
            let mut pieces = singles(3, 3);
            for y in 0..3 {
                for x in 0..3 {
                    for (width, height) in [(1, 2), (2, 1), (2, 2)] {
                        if x + width <= 3 && y + height <= 3 {
                            let cost = ((seed + (x * 3) + (y * 7) + width * 5 + height * 11) % 19)
                                as f64
                                - 3.0;
                            pieces.push(Rectangle {
                                x,
                                y,
                                width,
                                height,
                                cost,
                            });
                        }
                    }
                }
            }
            let result = select_cover(3, 3, &pieces, 4096).unwrap();
            assert_eq!(
                verified_cost(3, 3, &pieces, &result),
                exhaustive(&pieces, 0)
            );
        }
    }
}
