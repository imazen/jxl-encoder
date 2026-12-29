// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Shared MA-tree primitives, merged `(channel, stream_id)` multiplier boxes,
//! min-crossing forced-split skeleton construction, and parallel tree assembly.

use super::tree_learn::learn_box_subtree;
use crate::error::Result;
use crate::modular::channel::Channel;
use crate::modular::predictor::{Predictor, clamped_gradient};
use crate::modular::tree::{
    MAX_TREE_DEPTH, PropertyDecisionNode, Tree, count_contexts, validate_tree_djxl,
};
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

/// Maximum reference channels tracked per channel (`refs[0] = c-1`, `refs[1] = c-2`).
pub(super) const MAX_LOSSY_REFS: usize = 2;

/// Total property slots supported by the fast lossy collector (`0..16` + `2*4` refs).
pub(super) const LOSSY_NUM_PROPS: usize = 16 + MAX_LOSSY_REFS * 4;

/// Homogeneous predictors preserving `(pixel - pred) % mult == 0` for any `mult >= 1`.
pub(super) const HOMOG_PREDICTORS_4: [Predictor; 4] = [
    Predictor::Zero,
    Predictor::Gradient,
    Predictor::Left,
    Predictor::Top,
];

pub(super) const HOMOG_PREDICTORS_5: [Predictor; 5] = [
    Predictor::Zero,
    Predictor::Gradient,
    Predictor::Left,
    Predictor::Top,
    Predictor::Select,
];

/// Fast exact signed integer divider by a runtime constant `d >= 1` using a
/// precomputed reciprocal multiply-shift (replaces ~25-cycle `idiv` with ~3 cycles).
#[derive(Clone, Copy, Debug)]
pub(super) struct FastDiv {
    d: i32,
    mul: u64,
    shift: u32,
    is_pow2: bool,
}

impl FastDiv {
    #[inline]
    pub(super) fn new(d: i32) -> Self {
        debug_assert!(d >= 1);
        if d <= 1 {
            return Self {
                d: 1,
                mul: 1,
                shift: 0,
                is_pow2: true,
            };
        }
        let du = d as u64;
        if du.is_power_of_two() {
            return Self {
                d,
                mul: 1,
                shift: du.trailing_zeros(),
                is_pow2: true,
            };
        }
        // shift = 31 + ceil(log2(d)): guarantees mul <= 2^32 and u * mul < 2^63
        // for all |v| <= 2^30, with 100% exact quotient for all |v| < 2^30.
        let extra = 64 - (du - 1).leading_zeros();
        let shift = 31 + extra;
        let mul = (1u128 << shift).div_ceil(du as u128);
        Self {
            d,
            mul: mul as u64,
            shift,
            is_pow2: false,
        }
    }

    #[inline(always)]
    pub(super) fn div(self, v: i32) -> i32 {
        if self.d <= 1 {
            return v;
        }
        let av = v.unsigned_abs();
        let q = if self.is_pow2 {
            (av >> self.shift) as i32
        } else if av < (1u32 << 30) {
            ((av as u64 * self.mul) >> self.shift) as i32
        } else {
            return v / self.d;
        };
        if v < 0 { -q } else { q }
    }
}

/// Evaluate one homogeneous predictor.
#[inline(always)]
pub(super) fn eval_homog_predictor(pred: Predictor, n: i32, w: i32, nw: i32) -> i32 {
    match pred {
        Predictor::Zero => 0,
        Predictor::Gradient => clamped_gradient(n, w, nw),
        Predictor::Left => w,
        Predictor::Top => n,
        Predictor::Select => {
            // Exact JXL spec Select predictor (matches `Predictor::predict_from_neighbors`):
            // p = W + N - NW; |p - W| = |N - NW|, |p - N| = |W - NW|;
            // if |N - NW| < |W - NW| then W else N.
            if n.abs_diff(nw) < w.abs_diff(nw) {
                w
            } else {
                n
            }
        }
        _ => clamped_gradient(n, w, nw),
    }
}

/// Fetch `(W, N, NW)` neighbors at `(x, y)` per JXL modular border rules.
#[inline(always)]
pub(super) fn fetch_wnw(row: &[i32], row_m1: Option<&[i32]>, x: usize) -> (i32, i32, i32) {
    let w_px = if x > 0 {
        row[x - 1]
    } else if let Some(rm1) = row_m1 {
        rm1[0]
    } else {
        0
    };
    let n_px = if let Some(rm1) = row_m1 { rm1[x] } else { w_px };
    let nw_px = if x > 0 {
        if let Some(rm1) = row_m1 {
            rm1[x - 1]
        } else {
            w_px
        }
    } else {
        w_px
    };
    (w_px, n_px, nw_px)
}

/// Compute the 4 JXL spec reference properties for reference channel `ref_ch` at `(x, y)`:
/// `[|v|, v, |v - grad|, v - grad]`.
#[inline(always)]
pub(super) fn eval_ref_props(ref_ch: &Channel, x: usize, y: usize, need_grad: bool) -> [i32; 4] {
    let row = ref_ch.row(y);
    let v = row[x];
    if !need_grad {
        return [v.wrapping_abs(), v, 0, 0];
    }
    let left = if x > 0 { row[x - 1] } else { 0 };
    let (top, tl) = if y > 0 {
        let rm1 = ref_ch.row(y - 1);
        (rm1[x], if x > 0 { rm1[x - 1] } else { left })
    } else {
        (left, left)
    };
    let pred = clamped_gradient(top, left, tl);
    let diff = v.wrapping_sub(pred);
    [v.wrapping_abs(), v, diff.wrapping_abs(), diff]
}

/// One encoded modular section (Global, LfGroup, or PassGroup) feeding the
/// lossy tree learner and token collector.
pub(super) struct LossySection<'a> {
    pub stream_id: u32,
    pub channels: &'a [Channel],
    pub quants: &'a [u32],
    pub predictors: &'a [Predictor],
}

/// Merged `(channel_range, stream_range)` box with uniform `(multiplier, default_predictor)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MulBox {
    pub ch_lo: u32,
    pub ch_hi: u32,
    pub s_lo: u32,
    pub s_hi: u32,
    pub multiplier: u32,
    pub predictor: Predictor,
    pub allow_multi_pred: bool,
}

/// Find up to `MAX_LOSSY_REFS` preceding channels in `channels` with identical
/// `(width, height, hshift, vshift)`, matching JXL spec `PrecomputeReferences`.
#[inline]
pub(super) fn find_section_refs(
    channels: &[Channel],
    ch_idx: usize,
) -> [Option<usize>; MAX_LOSSY_REFS] {
    let mut out = [None; MAX_LOSSY_REFS];
    let target = &channels[ch_idx];
    let w = target.width();
    let h = target.height();
    let hs = target.hshift;
    let vs = target.vshift;
    let mut found = 0usize;
    for j in (0..ch_idx).rev() {
        let rc = &channels[j];
        if rc.width() == w && rc.height() == h && rc.hshift == hs && rc.vshift == vs {
            out[found] = Some(j);
            found += 1;
            if found == MAX_LOSSY_REFS {
                break;
            }
        }
    }
    out
}

/// Merge `(stream_id, local_channel)` entries into minimal contiguous `MulBox`es.
///
/// Keeps channels with distinct `(ch_idx)` separate when `effort >= 5` if they
/// have different reference channel counts (e.g. `Y` vs `X` vs `B-Y` when `q == 1`),
/// so cross-channel reference properties (`16..=23`) stay clean per color plane.
fn merge_multiplier_boxes(sections: &[LossySection<'_>], effort: u8) -> Vec<MulBox> {
    let split_by_ref_count = effort >= 5;
    let mut raw: Vec<(MulBox, usize)> = Vec::new();
    for s in sections {
        for (k, (&q, &pred)) in s.quants.iter().zip(s.predictors.iter()).enumerate() {
            let ref_cnt = if split_by_ref_count {
                find_section_refs(s.channels, k)
                    .iter()
                    .filter(|r| r.is_some())
                    .count()
            } else {
                0
            };
            let k = k as u32;
            let q = q.max(1);
            // Only allow multi-predictor switching on Squeeze/lossy channels;
            // closed-loop quantized channels rely strictly on their quantized predictor.
            let allow_multi = pred == Predictor::Zero || q == 1;
            if let Some((last, last_rc)) = raw.last_mut()
                && last.s_lo == s.stream_id
                && last.s_hi == s.stream_id + 1
                && last.ch_hi == k
                && last.multiplier == q
                && last.predictor == pred
                && last.allow_multi_pred == allow_multi
                && *last_rc == ref_cnt
            {
                last.ch_hi = k + 1;
                continue;
            }
            raw.push((
                MulBox {
                    ch_lo: k,
                    ch_hi: k + 1,
                    s_lo: s.stream_id,
                    s_hi: s.stream_id + 1,
                    multiplier: q,
                    predictor: pred,
                    allow_multi_pred: allow_multi,
                },
                ref_cnt,
            ));
        }
    }
    raw.sort_unstable_by_key(|(b, rc)| {
        (
            b.ch_lo,
            b.ch_hi,
            b.multiplier,
            b.predictor as u8,
            b.allow_multi_pred,
            *rc,
            b.s_lo,
        )
    });
    let mut merged: Vec<MulBox> = Vec::with_capacity(raw.len());
    for (b, _rc) in raw {
        if let Some(last) = merged.last_mut()
            && last.ch_lo == b.ch_lo
            && last.ch_hi == b.ch_hi
            && last.multiplier == b.multiplier
            && last.predictor == b.predictor
            && last.allow_multi_pred == b.allow_multi_pred
            && last.s_hi == b.s_lo
        {
            last.s_hi = b.s_hi;
            continue;
        }
        merged.push(b);
    }
    merged
}

/// Skeleton node: either an internal static split on property `0` (channel) or
/// `1` (stream_id), or a box slot referencing `box_idx` (or `None` for empty gaps).
#[derive(Debug, Clone)]
enum SkeletonNode {
    Split {
        axis: usize, // 0 = channel, 1 = stream_id
        splitval: i32,
        left: usize,  // <= splitval
        right: usize, // > splitval
    },
    BoxSlot {
        box_idx: Option<usize>,
        depth: usize,
    },
}

/// Build a balanced binary forced-split skeleton over `boxes` on `(channel, stream_id)`.
fn build_forced_skeleton(boxes: &[MulBox], max_ch: u32, max_stream: u32) -> Vec<SkeletonNode> {
    let mut nodes = Vec::new();
    let initial = [[0u32, max_ch.max(1)], [0u32, max_stream.max(1)]];
    build_skeleton_rec(boxes, initial, 0, &mut nodes);
    nodes
}

fn box_overlaps(b: &MulBox, r: [[u32; 2]; 2]) -> bool {
    b.ch_lo < r[0][1] && b.ch_hi > r[0][0] && b.s_lo < r[1][1] && b.s_hi > r[1][0]
}

fn box_covers(b: &MulBox, r: [[u32; 2]; 2]) -> bool {
    b.ch_lo <= r[0][0] && b.ch_hi >= r[0][1] && b.s_lo <= r[1][0] && b.s_hi >= r[1][1]
}

fn build_skeleton_rec(
    boxes: &[MulBox],
    range: [[u32; 2]; 2],
    depth: usize,
    nodes: &mut Vec<SkeletonNode>,
) -> usize {
    let mut overlapping: Vec<usize> = Vec::new();
    for (i, b) in boxes.iter().enumerate() {
        if box_covers(b, range) {
            let idx = nodes.len();
            nodes.push(SkeletonNode::BoxSlot {
                box_idx: Some(i),
                depth,
            });
            return idx;
        }
        if box_overlaps(b, range) {
            overlapping.push(i);
        }
    }

    if overlapping.is_empty() {
        let idx = nodes.len();
        nodes.push(SkeletonNode::BoxSlot {
            box_idx: None,
            depth,
        });
        return idx;
    }

    if overlapping.len() == 1 {
        let idx = nodes.len();
        nodes.push(SkeletonNode::BoxSlot {
            box_idx: Some(overlapping[0]),
            depth,
        });
        return idx;
    }

    // Choose a cut across BOTH axes (0 = channel, 1 = stream_id) that minimizes:
    // 1. `crossings`: number of overlapping boxes split by the cut (0 = zero duplication).
    // 2. `imbalance`: max(left_cnt, right_cnt) to keep skeleton depth shallow.
    // 3. Tie-break: prefer axis 1 (stream_id) when crossings == 0 so top splits
    //    cleanly isolate LfGlobal / LfGroups / PassGroups before per-channel splits.
    let mut chosen: Option<(usize, u32)> = None;
    let mut best_key = (usize::MAX, usize::MAX, usize::MAX);
    let mut cuts: Vec<u32> = Vec::new();
    for axis in [1usize, 0usize] {
        let lo = range[axis][0];
        let hi = range[axis][1];
        cuts.clear();
        for &i in &overlapping {
            let (blo, bhi) = if axis == 0 {
                (boxes[i].ch_lo, boxes[i].ch_hi)
            } else {
                (boxes[i].s_lo, boxes[i].s_hi)
            };
            if blo > lo && blo < hi {
                cuts.push(blo - 1);
            }
            if bhi > lo && bhi < hi {
                cuts.push(bhi - 1);
            }
        }
        if cuts.is_empty() {
            continue;
        }
        cuts.sort_unstable();
        cuts.dedup();
        let axis_pref = usize::from(axis == 0);
        for &c in &cuts {
            let mut left_cnt = 0usize;
            let mut right_cnt = 0usize;
            let mut crossings = 0usize;
            for &i in &overlapping {
                let (blo, bhi) = if axis == 0 {
                    (boxes[i].ch_lo, boxes[i].ch_hi)
                } else {
                    (boxes[i].s_lo, boxes[i].s_hi)
                };
                let in_left = blo <= c;
                let in_right = bhi > c + 1;
                if in_left {
                    left_cnt += 1;
                }
                if in_right {
                    right_cnt += 1;
                }
                if in_left && in_right {
                    crossings += 1;
                }
            }
            if left_cnt == 0 || right_cnt == 0 {
                continue;
            }
            let imbalance = left_cnt.max(right_cnt);
            let key = (crossings, imbalance, axis_pref);
            if key < best_key {
                best_key = key;
                chosen = Some((axis, c));
            }
        }
    }

    let Some((axis, splitval)) = chosen else {
        let idx = nodes.len();
        nodes.push(SkeletonNode::BoxSlot {
            box_idx: Some(overlapping[0]),
            depth,
        });
        return idx;
    };

    let idx = nodes.len();
    nodes.push(SkeletonNode::BoxSlot {
        box_idx: None,
        depth,
    });

    let mut left_range = range;
    left_range[axis][1] = splitval + 1;
    let mut right_range = range;
    right_range[axis][0] = splitval + 1;

    let left = build_skeleton_rec(boxes, left_range, depth + 1, nodes);
    let right = build_skeleton_rec(boxes, right_range, depth + 1, nodes);
    nodes[idx] = SkeletonNode::Split {
        axis,
        splitval: splitval as i32,
        left,
        right,
    };
    idx
}

fn emit_subtree(sub: &Tree, sub_idx: usize, out: &mut Tree) -> usize {
    let node = &sub[sub_idx];
    if node.property < 0 {
        let idx = out.len();
        out.push(node.clone());
        return idx;
    }
    let idx = out.len();
    out.push(PropertyDecisionNode::default());
    let l = emit_subtree(sub, node.lchild, out);
    let r = emit_subtree(sub, node.rchild, out);
    out[idx] = PropertyDecisionNode {
        property: node.property,
        splitval: node.splitval,
        lchild: l,
        rchild: r,
        ..Default::default()
    };
    idx
}

fn emit_skeleton(
    skeleton: &[SkeletonNode],
    skel_idx: usize,
    subtrees: &[Tree],
    out: &mut Tree,
) -> usize {
    match skeleton[skel_idx] {
        SkeletonNode::BoxSlot { box_idx: None, .. } => {
            let idx = out.len();
            out.push(PropertyDecisionNode {
                property: -1,
                predictor: Predictor::Zero,
                multiplier: 1,
                ..Default::default()
            });
            idx
        }
        SkeletonNode::BoxSlot {
            box_idx: Some(bi), ..
        } => emit_subtree(&subtrees[bi], 0, out),
        SkeletonNode::Split {
            axis,
            splitval,
            left,
            right,
        } => {
            let idx = out.len();
            out.push(PropertyDecisionNode::default());
            let l = emit_skeleton(skeleton, left, subtrees, out);
            let r = emit_skeleton(skeleton, right, subtrees, out);
            out[idx] = PropertyDecisionNode {
                property: axis as i32,
                splitval,
                lchild: l,
                rchild: r,
                ..Default::default()
            };
            idx
        }
    }
}

/// Assign sequential BFS context IDs to all reachable leaves (matching decoder).
fn assign_bfs_contexts(tree: &mut Tree) {
    let mut queue = VecDeque::new();
    queue.push_back(0usize);
    let mut next_ctx = 0u32;
    while let Some(idx) = queue.pop_front() {
        if tree[idx].property < 0 {
            tree[idx].context_id = next_ctx;
            next_ctx += 1;
        } else {
            queue.push_back(tree[idx].rchild);
            queue.push_back(tree[idx].lchild);
        }
    }
}

/// Build the complete lossy modular MA-tree across all sections with merged
/// multiplier boxes and parallel per-box context + predictor learning.
pub(super) fn build_lossy_multiplier_tree(
    sections: &[LossySection<'_>],
    effort: u8,
    stop: Option<&dyn enough::Stop>,
) -> Result<(Tree, usize)> {
    let boxes = merge_multiplier_boxes(sections, effort);
    if boxes.is_empty() {
        return Ok((
            vec![PropertyDecisionNode {
                property: -1,
                predictor: Predictor::Zero,
                multiplier: 1,
                context_id: 0,
                ..Default::default()
            }],
            1,
        ));
    }

    let max_ch = sections
        .iter()
        .map(|s| s.channels.len() as u32)
        .max()
        .unwrap_or(1);
    let max_stream = sections.iter().map(|s| s.stream_id + 1).max().unwrap_or(1);

    let skeleton = build_forced_skeleton(&boxes, max_ch, max_stream);

    let mut box_max_depth = vec![0usize; boxes.len()];
    let mut box_slot_count = vec![0usize; boxes.len()];
    for node in &skeleton {
        if let SkeletonNode::BoxSlot {
            box_idx: Some(bi),
            depth,
        } = *node
        {
            box_max_depth[bi] = box_max_depth[bi].max(depth);
            box_slot_count[bi] += 1;
        }
    }

    // Learn each box's context subtree in parallel via Rayon (deterministic order).
    let subtrees: Vec<Tree> = crate::parallel::parallel_map_result(boxes.len(), |bi| {
        let skel_d = box_max_depth[bi];
        let avail_depth = MAX_TREE_DEPTH.saturating_sub(skel_d + 2).min(12);
        let allow_stream_split = box_slot_count[bi] == 1;
        learn_box_subtree(
            boxes[bi],
            sections,
            effort,
            avail_depth,
            allow_stream_split,
            stop,
        )
    })?;

    let mut final_tree: Tree =
        Vec::with_capacity(skeleton.len() + subtrees.iter().map(Vec::len).sum::<usize>());
    emit_skeleton(&skeleton, 0, &subtrees, &mut final_tree);
    assign_bfs_contexts(&mut final_tree);

    debug_assert!(
        validate_tree_djxl(&final_tree).is_ok(),
        "lossy modular tree failed djxl validation: {:?}",
        validate_tree_djxl(&final_tree)
    );

    let num_contexts = count_contexts(&final_tree) as usize;
    Ok((final_tree, num_contexts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_div_exact_parity() {
        let divisors = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 23, 31, 32, 33, 63, 64, 65, 100,
            127, 128, 255, 256, 257, 511, 512, 1000, 1024, 4096, 16384, 65535, 65536, 100_000,
        ];
        for &d in &divisors {
            let fd = FastDiv::new(d);
            for v in -2048..=2048 {
                assert_eq!(fd.div(v), v / d, "mismatch for {v} / {d}");
            }
            for &v in &[
                i32::MIN,
                i32::MIN + 1,
                -(1 << 30),
                1 << 30,
                i32::MAX - 1,
                i32::MAX,
            ] {
                assert_eq!(fd.div(v), v / d, "extreme mismatch for {v} / {d}");
            }
            for k in [-500_000i32, -12345, -1, 0, 1, 12345, 500_000] {
                let v = k.saturating_mul(d);
                assert_eq!(fd.div(v), v / d, "mismatch for multiple {v} / {d}");
                if v > i32::MIN + 1 && v < i32::MAX - 1 {
                    assert_eq!(fd.div(v - 1), (v - 1) / d, "mismatch for {v}-1 / {d}");
                    assert_eq!(fd.div(v + 1), (v + 1) / d, "mismatch for {v}+1 / {d}");
                }
            }
        }
    }

    #[test]
    fn homog_predictors_match_canonical() {
        use crate::modular::predictor::Neighbors;
        let vals = [-1000, -17, -1, 0, 1, 17, 1000];
        for &n in &vals {
            for &w in &vals {
                for &nw in &vals {
                    let nb = Neighbors {
                        n,
                        w,
                        nw,
                        ne: 0,
                        nn: 0,
                        ww: 0,
                        nee: 0,
                    };
                    for &p in &HOMOG_PREDICTORS_5 {
                        assert_eq!(
                            eval_homog_predictor(p, n, w, nw),
                            p.predict_from_neighbors(&nb),
                            "mismatch for {p:?} on n={n} w={w} nw={nw}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn skeleton_avoids_duplicating_uniform_channels_on_ragged_edges() {
        // Reproduce non-power-of-2 tall multi-group geometry (e.g. 1313x8008):
        // channels 0..10 span all PassGroups s=30..222 uniformly, while channel 11
        // alternates at every 6th group (right-edge strip) across 32 tile rows.
        // Min-crossing cut selection must isolate channels 0..10 once each without
        // slicing them across the 64 stream_id breaks of channel 11.
        let mut boxes = Vec::new();
        for ch in 0..10u32 {
            boxes.push(MulBox {
                ch_lo: ch,
                ch_hi: ch + 1,
                s_lo: 30,
                s_hi: 222,
                multiplier: 10 + ch,
                predictor: Predictor::Zero,
                allow_multi_pred: true,
            });
        }
        for row in 0..32u32 {
            let s0 = 30 + row * 6;
            boxes.push(MulBox {
                ch_lo: 10,
                ch_hi: 11,
                s_lo: s0,
                s_hi: s0 + 5,
                multiplier: 100,
                predictor: Predictor::Zero,
                allow_multi_pred: true,
            });
            boxes.push(MulBox {
                ch_lo: 10,
                ch_hi: 11,
                s_lo: s0 + 5,
                s_hi: s0 + 6,
                multiplier: 200,
                predictor: Predictor::Zero,
                allow_multi_pred: true,
            });
        }

        let skel = build_forced_skeleton(&boxes, 11, 222);
        let mut slot_counts = vec![0usize; boxes.len()];
        for node in &skel {
            if let SkeletonNode::BoxSlot {
                box_idx: Some(bi), ..
            } = *node
            {
                slot_counts[bi] += 1;
            }
        }
        for (bi, &cnt) in slot_counts.iter().enumerate() {
            assert_eq!(cnt, 1, "box {bi} was duplicated {cnt} times in skeleton");
        }
        assert!(
            skel.len() <= boxes.len() * 2 + 1,
            "skeleton bloated to {} nodes for {} boxes",
            skel.len(),
            boxes.len()
        );
    }
}
