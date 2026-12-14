// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Plan the large layouts over retained 32×32-pixel child plans. A 64×64
//! merge and a wider split compete in one cover under the same prices.

use super::super::layout_frontier::{Rectangle, select_cover};
use super::{COVERED_X, COVERED_Y};
use super::{
    RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT64X64, RAW_STRATEGY_DCT64X128,
    RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128,
};

pub(super) const CHILD_BLOCKS: usize = 4;
const STATE_LIMIT: usize = 4096;
const MEDIUM: [u8; 3] = [
    RAW_STRATEGY_DCT32X64,
    RAW_STRATEGY_DCT64X32,
    RAW_STRATEGY_DCT64X64,
];
const LARGE: [u8; 3] = [
    RAW_STRATEGY_DCT64X128,
    RAW_STRATEGY_DCT128X64,
    RAW_STRATEGY_DCT128X128,
];

pub(super) struct Leaves<'a> {
    pub(super) frame_blocks: (usize, usize),
    pub(super) costs: &'a [f64],
    pub(super) columns: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Merge {
    pub(super) bx: usize,
    pub(super) by: usize,
    pub(super) strategy: u8,
    pub(super) qf: u8,
    pub(super) luma_harmonics: Option<usize>,
}

/// Large parents compete as low-frequency covers. Dense HF stays in the
/// retained children unless the parent can be quantized sparsely.
pub(super) fn hf_nonzero_limit(width: usize, height: usize) -> Option<usize> {
    let area = width * height;
    match width.max(height) {
        8 => Some(area.div_ceil(8)),
        16 => Some(area.div_ceil(16)),
        _ => None,
    }
}

pub(super) fn choose_merges(
    leaves: &Leaves<'_>,
    origin: (usize, usize),
    root_blocks: usize,
    candidates: impl Iterator<Item = u8>,
    bound_rate: bool,
    mut evaluate: impl FnMut(usize, usize, u8, f64) -> (f64, u8, Option<usize>),
) -> Vec<Merge> {
    let (bx0, by0) = origin;
    let w = (leaves.frame_blocks.0 - bx0).min(root_blocks);
    let h = (leaves.frame_blocks.1 - by0).min(root_blocks);
    let wc = w.div_ceil(CHILD_BLOCKS);
    let hc = h.div_ceil(CHILD_BLOCKS);
    let mut pieces = Vec::new();
    for y in 0..hc {
        for x in 0..wc {
            let leaf = (by0 / CHILD_BLOCKS + y) * leaves.columns + bx0 / CHILD_BLOCKS + x;
            pieces.push(Rectangle {
                x,
                y,
                width: 1,
                height: 1,
                cost: leaves.costs[leaf],
            });
        }
    }
    let mut moves = Vec::new();
    for strategy in candidates {
        let cx = COVERED_X[usize::from(strategy)];
        let cy = COVERED_Y[usize::from(strategy)];
        if cx > w || cy > h {
            continue;
        }
        for dy in (0..=h - cy).step_by(CHILD_BLOCKS) {
            for dx in (0..=w - cx).step_by(CHILD_BLOCKS) {
                let (bx, by) = (bx0 + dx, by0 + dy);
                let x = dx / CHILD_BLOCKS;
                let y = dy / CHILD_BLOCKS;
                let child_w = cx / CHILD_BLOCKS;
                let child_h = cy / CHILD_BLOCKS;
                let ceiling = if bound_rate {
                    let mut cost = 0.0;
                    for row in pieces[..wc * hc].chunks_exact(wc).skip(y).take(child_h) {
                        for child in &row[x..x + child_w] {
                            cost += child.cost;
                        }
                    }
                    cost
                } else {
                    f64::INFINITY
                };
                let (cost, qf, luma_harmonics) = evaluate(bx, by, strategy, ceiling);
                pieces.push(Rectangle {
                    x,
                    y,
                    width: child_w,
                    height: child_h,
                    cost,
                });
                moves.push(Merge {
                    bx,
                    by,
                    strategy,
                    qf,
                    luma_harmonics,
                });
            }
        }
    }
    select_cover(wc, hc, &pieces, STATE_LIMIT)
        .into_iter()
        .flatten()
        .filter_map(|piece| piece.checked_sub(wc * hc).map(|i| moves[i]))
        .collect()
}

pub(super) fn merge_shapes(medium: bool, large: bool) -> impl Iterator<Item = u8> {
    MEDIUM
        .into_iter()
        .filter(move |_| medium)
        .chain(LARGE.into_iter().filter(move |_| large))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_large_families_take_the_sparse_limit() {
        assert_eq!(hf_nonzero_limit(4, 4), None);
        assert_eq!(hf_nonzero_limit(8, 4), Some(4));
        assert_eq!(hf_nonzero_limit(4, 8), Some(4));
        assert_eq!(hf_nonzero_limit(8, 8), Some(8));
        assert_eq!(hf_nonzero_limit(16, 8), Some(8));
        assert_eq!(hf_nonzero_limit(16, 16), Some(16));
    }

    #[test]
    fn retained_children_compete_with_a_crossing_parent() {
        let leaves = Leaves {
            frame_blocks: (16, 16),
            costs: &[5.0; 16],
            columns: 4,
        };
        let merges = choose_merges(
            &leaves,
            (0, 0),
            16,
            merge_shapes(true, true),
            true,
            |x, y, shape, ceiling| {
                assert_eq!(
                    ceiling,
                    (COVERED_X[shape as usize] * COVERED_Y[shape as usize]) as f64 * 5.0 / 16.0
                );
                let cost = match (x, y, shape) {
                    (0, 0, RAW_STRATEGY_DCT64X64) => 19.0,
                    (0, 4, RAW_STRATEGY_DCT64X128) => 30.0,
                    (0, 12, RAW_STRATEGY_DCT32X64) => 8.0,
                    _ => 500.0,
                };
                (cost, 17, None)
            },
        );
        assert_eq!(merges.len(), 2);
        assert_eq!(
            (merges[0].bx, merges[0].by, merges[0].strategy),
            (0, 4, RAW_STRATEGY_DCT64X128)
        );
        assert_eq!((merges[1].bx, merges[1].by, merges[1].qf), (0, 12, 17));
    }

    #[test]
    fn partial_child_remains_a_complete_edge_plan() {
        let leaves = Leaves {
            frame_blocks: (13, 7),
            costs: &[5.0; 8],
            columns: 4,
        };
        let merges = choose_merges(
            &leaves,
            (0, 0),
            16,
            merge_shapes(true, true),
            true,
            |x, y, shape, ceiling| {
                assert!(ceiling.is_finite());
                assert!(x + COVERED_X[usize::from(shape)] <= 13);
                assert!(y + COVERED_Y[usize::from(shape)] <= 7);
                (1.0, 12, Some(3))
            },
        );
        assert_eq!(merges.len(), 1);
        assert_eq!(merges[0].strategy, RAW_STRATEGY_DCT32X64);
        assert_eq!(merges[0].luma_harmonics, Some(3));
    }
}
