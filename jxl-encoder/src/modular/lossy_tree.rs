// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fast parallel MA-tree construction and specialized residual collection for
//! lossy modular encoding.
//!
//! Key architectural advantages over generic 14-predictor lossless tree learning:
//! 1. **Merged `(channel, stream_id)` multiplier boxes:** across a 4K multi-group
//!    image, all PassGroups sharing a subband quantizer merge into a single box
//!    (`~20` boxes total instead of `>1000`), keeping the forced-split skeleton
//!    shallow (`depth <= 6`) and pooling histogram statistics globally.
//! 2. **True context splitting + cross-channel reference properties (`16..=23`)
//!    inside multiplier boxes:** splits on local neighbor magnitudes (`|N|`, `|W|`,
//!    `N`, `W`, `W-NW`, `NW-N`, ...) AND preceding same-dimension reference channels
//!    (`|ref0|`, `ref0 - grad(ref0)`, `|ref1|`, ...), capturing strong `Y -> X -> B-Y`
//!    co-occurrence in Haar Squeeze subbands.
//! 3. **Homogeneous multi-predictor selection (`Zero`, `Gradient`, `Left`, `Top`,
//!    `Select`) for arbitrary `multiplier >= 1`:** all 5 predictors satisfy
//!    `pred(q*N, q*W, q*NW) == q * pred(N, W, NW)`, preserving exact residual
//!    divisibility by `q` while allowing per-box (at `e5..e6`) and per-leaf (at
//!    `e7+`) predictor adaptation across flat regions, horizontal/vertical UI edges,
//!    and smooth DC gradients.
//! 4. **Zero-gather ultra-fast static trees at `e1..e2`** and **exact reciprocal
//!    division + subtree-local property masks** during token collection.

use super::channel::Channel;
use super::predictor::{Predictor, clamped_gradient};
use super::tree::{MAX_TREE_DEPTH, PropertyDecisionNode, Tree, count_contexts, validate_tree_djxl};
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::entropy_coding::token::Token as AnsToken;
use crate::error::Result;
use alloc::vec;
use alloc::vec::Vec;

/// Modular data HybridUint config `{4, 2, 0}` matching `build_entropy_code_ans`.
const MODULAR_HYBRID_UINT: HybridUintConfig = HybridUintConfig {
    split_exponent: 4,
    split: 16,
    msb_in_token: 2,
    lsb_in_token: 0,
};

/// Maximum HybridUint token value we histogram inside tree learning.
const MAX_HISTO_TOKEN: usize = 256;

/// Maximum reference channels tracked per channel (`refs[0] = c-1`, `refs[1] = c-2`).
const MAX_LOSSY_REFS: usize = 2;

/// Total property slots supported by the fast lossy collector (`0..16` + `2*4` refs).
const LOSSY_NUM_PROPS: usize = 16 + MAX_LOSSY_REFS * 4;

/// Homogeneous predictors preserving `(pixel - pred) % mult == 0` for any `mult >= 1`.
const HOMOG_PREDICTORS_4: [Predictor; 4] = [
    Predictor::Zero,
    Predictor::Gradient,
    Predictor::Left,
    Predictor::Top,
];

const HOMOG_PREDICTORS_5: [Predictor; 5] = [
    Predictor::Zero,
    Predictor::Gradient,
    Predictor::Left,
    Predictor::Top,
    Predictor::Select,
];

/// Fast exact signed integer divider by a runtime constant `d >= 1` using a
/// precomputed reciprocal multiply-shift (replaces ~25-cycle `idiv` with ~3 cycles).
#[derive(Clone, Copy, Debug)]
struct FastDiv {
    d: i32,
    mul: u64,
    shift: u32,
    is_pow2: bool,
}

impl FastDiv {
    #[inline]
    fn new(d: i32) -> Self {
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
    fn div(self, v: i32) -> i32 {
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
fn eval_homog_predictor(pred: Predictor, n: i32, w: i32, nw: i32) -> i32 {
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

/// One encoded modular section (Global, LfGroup, or PassGroup) feeding the
/// lossy tree learner and token collector.
pub(crate) struct LossySection<'a> {
    pub stream_id: u32,
    pub channels: &'a [Channel],
    pub quants: &'a [u32],
    pub predictors: &'a [Predictor],
}

/// Merged `(channel_range, stream_range)` box with uniform `(multiplier, default_predictor)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MulBox {
    ch_lo: u32,
    ch_hi: u32,
    s_lo: u32,
    s_hi: u32,
    multiplier: u32,
    predictor: Predictor,
    allow_multi_pred: bool,
}

/// Fast signed zigzag packing (`0 -> 0, -1 -> 1, 1 -> 2, ...`).
#[inline(always)]
fn pack_signed(v: i32) -> u32 {
    ((v as u32) << 1) ^ ((v >> 31) as u32)
}

/// Find up to `MAX_LOSSY_REFS` preceding channels in `channels` with identical
/// `(width, height, hshift, vshift)`, matching JXL spec `PrecomputeReferences`.
#[inline]
fn find_section_refs(channels: &[Channel], ch_idx: usize) -> [Option<usize>; MAX_LOSSY_REFS] {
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
    // 1. `crossings`: number of overlapping boxes split by the cut (0 = zero duplication!).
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

// ────────────────────────────────────────────────────────────────────────────
// Per-Box Context & Multi-Predictor Learner
// ────────────────────────────────────────────────────────────────────────────

/// Compact sample buffer for a single multiplier box.
struct BoxSamples {
    /// Column-major dynamic property values: `props[prop_slot][sample_idx]`.
    props: Vec<Vec<i32>>,
    /// Candidate predictors evaluated for this box (length 1 for fast/closed-loop,
    /// 4 at e5..e6, 5 at e7+).
    cand_predictors: Vec<Predictor>,
    /// Per-candidate HybridUint token (`0..=255`).
    cand_tokens: Vec<Vec<u8>>,
    /// Per-candidate HybridUint extra bits.
    cand_ebits: Vec<Vec<u8>>,
    /// Index of best root predictor in `cand_predictors`.
    best_root_pred: usize,
    /// Sample count.
    n: usize,
}

/// Learner parameters per effort tier.
#[derive(Clone, Copy)]
struct BoxLearnParams {
    props: &'static [usize],
    ref_props: &'static [usize],
    max_leaves: usize,
    max_buckets: usize,
    split_threshold: f64,
    target_samples_per_box: usize,
    per_leaf_pred_refine: bool,
}

fn params_for_box(effort: u8, predictor: Predictor) -> BoxLearnParams {
    if predictor == Predictor::Zero {
        // Squeeze detail subbands: |N|, |W|, N, W, W-NW, NW-N + cross-channel refs!
        match effort {
            0..=2 => BoxLearnParams {
                props: &[4, 5],
                ref_props: &[],
                max_leaves: 3,
                max_buckets: 8,
                split_threshold: 250.0,
                target_samples_per_box: 0,
                per_leaf_pred_refine: false,
            },
            3..=4 => BoxLearnParams {
                props: &[4, 5, 6, 7],
                ref_props: &[],
                max_leaves: 8,
                max_buckets: 16,
                split_threshold: 160.0,
                target_samples_per_box: 6_144,
                per_leaf_pred_refine: false,
            },
            5..=6 => BoxLearnParams {
                props: &[4, 5, 6, 7, 10, 11],
                ref_props: &[16, 19, 20],
                max_leaves: 20,
                max_buckets: 28,
                split_threshold: 105.0,
                target_samples_per_box: 18_432,
                per_leaf_pred_refine: false,
            },
            7 => BoxLearnParams {
                props: &[4, 5, 6, 7, 9, 10, 11, 12],
                ref_props: &[16, 17, 19, 20, 23],
                max_leaves: 32,
                max_buckets: 36,
                split_threshold: 92.0,
                target_samples_per_box: 32_768,
                per_leaf_pred_refine: true,
            },
            8 => BoxLearnParams {
                props: &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                ref_props: &[16, 17, 18, 19, 20, 21, 22, 23],
                max_leaves: 44,
                max_buckets: 48,
                split_threshold: 88.0,
                target_samples_per_box: 53_248,
                per_leaf_pred_refine: true,
            },
            _ => BoxLearnParams {
                props: &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                ref_props: &[16, 17, 18, 19, 20, 21, 22, 23],
                max_leaves: 64,
                max_buckets: 64,
                split_threshold: 80.0,
                target_samples_per_box: 98_304,
                per_leaf_pred_refine: true,
            },
        }
    } else {
        // DC base channels / closed-loop Gradient / lossless alpha: edge-delta + ref props!
        match effort {
            0..=2 => BoxLearnParams {
                props: &[10, 11],
                ref_props: &[],
                max_leaves: 3,
                max_buckets: 8,
                split_threshold: 250.0,
                target_samples_per_box: 0,
                per_leaf_pred_refine: false,
            },
            3..=4 => BoxLearnParams {
                props: &[10, 11, 4, 5],
                ref_props: &[],
                max_leaves: 8,
                max_buckets: 16,
                split_threshold: 150.0,
                target_samples_per_box: 6_144,
                per_leaf_pred_refine: false,
            },
            5..=6 => BoxLearnParams {
                props: &[9, 10, 11, 12, 4, 5],
                ref_props: &[16, 19, 20],
                max_leaves: 20,
                max_buckets: 28,
                split_threshold: 100.0,
                target_samples_per_box: 18_432,
                per_leaf_pred_refine: false,
            },
            7 => BoxLearnParams {
                props: &[4, 5, 6, 7, 9, 10, 11, 12, 13, 14],
                ref_props: &[16, 17, 19, 20, 23],
                max_leaves: 32,
                max_buckets: 36,
                split_threshold: 88.0,
                target_samples_per_box: 32_768,
                per_leaf_pred_refine: true,
            },
            8 => BoxLearnParams {
                props: &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                ref_props: &[16, 17, 18, 19, 20, 21, 22, 23],
                max_leaves: 44,
                max_buckets: 48,
                split_threshold: 80.0,
                target_samples_per_box: 53_248,
                per_leaf_pred_refine: true,
            },
            _ => BoxLearnParams {
                props: &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                ref_props: &[16, 17, 18, 19, 20, 21, 22, 23],
                max_leaves: 64,
                max_buckets: 64,
                split_threshold: 74.0,
                target_samples_per_box: 81_920,
                per_leaf_pred_refine: true,
            },
        }
    }
}

/// Static fast subtree for `effort <= 2` (zero sample gathering!).
fn build_static_box_subtree(b: MulBox, effort: u8, total_px: usize) -> Tree {
    let mult = b.multiplier as i32;
    // Skip splitting tiny subband boxes (< 1024 px): avoids MA-tree + ANS header bloat on tiny images!
    if total_px < 1024 {
        return vec![PropertyDecisionNode {
            property: -1,
            predictor: b.predictor,
            multiplier: mult,
            ..Default::default()
        }];
    }
    if effort <= 1 {
        if b.predictor == Predictor::Zero && mult > 1 {
            return vec![
                PropertyDecisionNode {
                    property: 5, // |W|
                    splitval: 0,
                    lchild: 1,
                    rchild: 2,
                    ..Default::default()
                },
                PropertyDecisionNode {
                    property: -1,
                    predictor: Predictor::Zero,
                    multiplier: mult,
                    ..Default::default()
                },
                PropertyDecisionNode {
                    property: -1,
                    predictor: Predictor::Zero,
                    multiplier: mult,
                    ..Default::default()
                },
            ];
        }
        return vec![PropertyDecisionNode {
            property: -1,
            predictor: b.predictor,
            multiplier: mult,
            ..Default::default()
        }];
    }
    if b.predictor == Predictor::Zero {
        vec![
            PropertyDecisionNode {
                property: 4, // |N|
                splitval: 0,
                lchild: 1,
                rchild: 2,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: 5, // |W|
                splitval: 0,
                lchild: 3,
                rchild: 4,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: -1,
                predictor: Predictor::Zero,
                multiplier: mult,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: -1,
                predictor: Predictor::Zero,
                multiplier: mult,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: -1,
                predictor: Predictor::Zero,
                multiplier: mult,
                ..Default::default()
            },
        ]
    } else {
        vec![
            PropertyDecisionNode {
                property: 10, // W - NW
                splitval: 0,
                lchild: 1,
                rchild: 2,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: 10,
                splitval: -1,
                lchild: 3,
                rchild: 4,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: -1,
                predictor: b.predictor,
                multiplier: mult,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: -1,
                predictor: b.predictor,
                multiplier: mult,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: -1,
                predictor: b.predictor,
                multiplier: mult,
                ..Default::default()
            },
        ]
    }
}

#[derive(Clone, Copy)]
struct PropNeighbors {
    n: i32,
    w: i32,
    nw: i32,
    ne: i32,
    nn: i32,
    ww: i32,
    prev_grad: i32,
}

/// Compute one pixel's dynamic property value `prop_id ∈ 4..=14`.
#[inline(always)]
fn eval_dynamic_prop(prop_id: usize, nb: PropNeighbors) -> i32 {
    match prop_id {
        4 => nb.n.wrapping_abs(),
        5 => nb.w.wrapping_abs(),
        6 => nb.n,
        7 => nb.w,
        8 => nb.w.wrapping_sub(nb.prev_grad),
        9 => nb.w.wrapping_add(nb.n).wrapping_sub(nb.nw),
        10 => nb.w.wrapping_sub(nb.nw),
        11 => nb.nw.wrapping_sub(nb.n),
        12 => nb.n.wrapping_sub(nb.ne),
        13 => nb.n.wrapping_sub(nb.nn),
        14 => nb.w.wrapping_sub(nb.ww),
        _ => 0,
    }
}

/// Compute the 4 JXL spec reference properties for reference channel `ref_ch` at `(x, y)`:
/// `[|v|, v, |v - grad|, v - grad]`.
#[inline(always)]
fn eval_ref_props(ref_ch: &Channel, x: usize, y: usize, need_grad: bool) -> [i32; 4] {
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

/// Gather strided samples (plus optional candidate predictors & cross-channel ref props)
/// for a single `MulBox`.
fn gather_box_samples(
    b: MulBox,
    sections: &[LossySection<'_>],
    params: &BoxLearnParams,
    effort: u8,
    allow_stream_split: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<(BoxSamples, Vec<usize>, f64, usize)> {
    // Count total pixels & check max available reference channels in this box.
    let mut total_px = 0usize;
    let mut max_refs_in_box = 0usize;
    for s in sections {
        if s.stream_id < b.s_lo || s.stream_id >= b.s_hi {
            continue;
        }
        let c_lo = (b.ch_lo as usize).min(s.channels.len());
        let c_hi = (b.ch_hi as usize).min(s.channels.len());
        for ci in c_lo..c_hi {
            let ch = &s.channels[ci];
            total_px += ch.width() * ch.height();
            if !params.ref_props.is_empty() {
                let rc = find_section_refs(s.channels, ci)
                    .iter()
                    .filter(|r| r.is_some())
                    .count();
                max_refs_in_box = max_refs_in_box.max(rc);
            }
        }
    }

    // Build active property ID list:
    // - Base local-neighbor properties
    // - Global `(y, x)` coordinates (props 2, 3) at e>=9 ONLY for single-stream boxes
    //   where `(y, x)` are true image coordinates (not repeated tile-local offsets)
    // - `stream_id` (prop 1) at e>=5 for multi-group boxes (>= 4 streams) so hybrid
    //   webpages and heterogeneous 4K frames can separate flat UI vs textured regions
    // - Cross-channel reference properties (16..=23) when reference channels exist
    let mut active_prop_ids: Vec<usize> = params.props.to_vec();
    if effort >= 9 && b.s_hi.saturating_sub(b.s_lo) == 1 && b.predictor == Predictor::Zero {
        active_prop_ids.push(2);
        active_prop_ids.push(3);
    }
    if allow_stream_split && effort >= 5 && b.s_hi.saturating_sub(b.s_lo) >= 4 {
        active_prop_ids.push(1);
    }
    for &rp in params.ref_props {
        let ref_slot = (rp - 16) / 4;
        if ref_slot < max_refs_in_box {
            active_prop_ids.push(rp);
        }
    }

    let cand_predictors: Vec<Predictor> = if b.allow_multi_pred
        && (effort >= 8 || (effort >= 7 && (b.multiplier <= 3 || b.predictor != Predictor::Zero)))
    {
        HOMOG_PREDICTORS_5.to_vec()
    } else if b.allow_multi_pred && effort >= 5 {
        HOMOG_PREDICTORS_4.to_vec()
    } else {
        vec![b.predictor]
    };

    if total_px == 0 {
        return Ok((
            BoxSamples {
                props: vec![Vec::new(); active_prop_ids.len()],
                cand_tokens: vec![Vec::new(); cand_predictors.len()],
                cand_ebits: vec![Vec::new(); cand_predictors.len()],
                best_root_pred: 0,
                cand_predictors,
                n: 0,
            },
            active_prop_ids,
            1.0,
            0,
        ));
    }

    let mut stride = (total_px / params.target_samples_per_box.max(1)).max(1);
    if stride > 1 {
        stride |= 1; // Odd stride prevents power-of-2 column aliasing on 256/128/64/32px Squeeze tiles!
    }
    let est = total_px.div_ceil(stride) + 16;
    let num_props = active_prop_ids.len();
    let num_cands = cand_predictors.len();
    let needs_prev_grad = active_prop_ids.contains(&8);
    let needs_ne = active_prop_ids.contains(&12);
    let needs_nn = active_prop_ids.contains(&13);
    let needs_ww = active_prop_ids.contains(&14);
    let needs_ref0 = active_prop_ids.iter().any(|&p| (16..20).contains(&p));
    let needs_ref0_grad = active_prop_ids.contains(&18) || active_prop_ids.contains(&19);
    let needs_ref1 = active_prop_ids.iter().any(|&p| (20..24).contains(&p));
    let needs_ref1_grad = active_prop_ids.contains(&22) || active_prop_ids.contains(&23);

    let mut props: Vec<Vec<i32>> = (0..num_props).map(|_| Vec::with_capacity(est)).collect();
    let mut cand_tokens: Vec<Vec<u8>> = (0..num_cands).map(|_| Vec::with_capacity(est)).collect();
    let mut cand_ebits: Vec<Vec<u8>> = (0..num_cands).map(|_| Vec::with_capacity(est)).collect();
    let fdiv = FastDiv::new(b.multiplier as i32);

    let mut counter = 0usize;
    for s in sections {
        if s.stream_id < b.s_lo || s.stream_id >= b.s_hi {
            continue;
        }
        crate::error::check_stop(stop)?;
        let c_lo = (b.ch_lo as usize).min(s.channels.len());
        let c_hi = (b.ch_hi as usize).min(s.channels.len());
        for ci in c_lo..c_hi {
            let ch = &s.channels[ci];
            let width = ch.width();
            let height = ch.height();
            if width == 0 || height == 0 {
                continue;
            }
            let refs = if needs_ref0 || needs_ref1 {
                find_section_refs(s.channels, ci)
            } else {
                [None; MAX_LOSSY_REFS]
            };
            let ref0_ch = refs[0].map(|idx| &s.channels[idx]);
            let ref1_ch = refs[1].map(|idx| &s.channels[idx]);

            for y in 0..height {
                if y & 0x3F == 0 {
                    crate::error::check_stop(stop)?;
                }
                let row = ch.row(y);
                let row_m1 = if y > 0 { Some(ch.row(y - 1)) } else { None };
                let row_m2 = if needs_nn && y > 1 {
                    Some(ch.row(y - 2))
                } else {
                    None
                };

                let rem = counter % stride;
                let mut x = if rem == 0 { 0 } else { stride - rem };
                counter += width;

                while x < width {
                    let pixel = row[x];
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
                    let ne_px = if needs_ne {
                        if x + 1 < width {
                            if let Some(rm1) = row_m1 {
                                rm1[x + 1]
                            } else {
                                n_px
                            }
                        } else {
                            n_px
                        }
                    } else {
                        0
                    };
                    let nn_px = if needs_nn {
                        if let Some(rm2) = row_m2 { rm2[x] } else { n_px }
                    } else {
                        0
                    };
                    let ww_px = if needs_ww {
                        if x > 1 { row[x - 2] } else { w_px }
                    } else {
                        0
                    };
                    let prev_grad = if needs_prev_grad && x > 0 {
                        let px = x - 1;
                        let pw = if px > 0 {
                            row[px - 1]
                        } else if let Some(rm1) = row_m1 {
                            rm1[0]
                        } else {
                            0
                        };
                        let pn = if let Some(rm1) = row_m1 { rm1[px] } else { pw };
                        let pnw = if px > 0 {
                            if let Some(rm1) = row_m1 {
                                rm1[px - 1]
                            } else {
                                pw
                            }
                        } else {
                            pw
                        };
                        pw.wrapping_add(pn).wrapping_sub(pnw)
                    } else {
                        0
                    };

                    for (ci_p, &pred_kind) in cand_predictors.iter().enumerate() {
                        let pred = eval_homog_predictor(pred_kind, n_px, w_px, nw_px);
                        let res = pixel.wrapping_sub(pred);
                        let qres = fdiv.div(res);
                        let (tok, _, nbits) = MODULAR_HYBRID_UINT.encode(pack_signed(qres));
                        cand_tokens[ci_p].push(tok.min((MAX_HISTO_TOKEN - 1) as u32) as u8);
                        cand_ebits[ci_p].push(nbits.min(255) as u8);
                    }

                    let r0 = if needs_ref0 {
                        if let Some(rc) = ref0_ch {
                            eval_ref_props(rc, x, y, needs_ref0_grad)
                        } else {
                            [0; 4]
                        }
                    } else {
                        [0; 4]
                    };
                    let r1 = if needs_ref1 {
                        if let Some(rc) = ref1_ch {
                            eval_ref_props(rc, x, y, needs_ref1_grad)
                        } else {
                            [0; 4]
                        }
                    } else {
                        [0; 4]
                    };

                    let nb = PropNeighbors {
                        n: n_px,
                        w: w_px,
                        nw: nw_px,
                        ne: ne_px,
                        nn: nn_px,
                        ww: ww_px,
                        prev_grad,
                    };
                    for (slot, &pid) in active_prop_ids.iter().enumerate() {
                        let val = if pid == 1 {
                            s.stream_id as i32
                        } else if pid == 2 {
                            y as i32
                        } else if pid == 3 {
                            x as i32
                        } else if pid < 16 {
                            eval_dynamic_prop(pid, nb)
                        } else if pid < 20 {
                            r0[pid - 16]
                        } else {
                            r1[pid - 20]
                        };
                        props[slot].push(val);
                    }

                    x += stride;
                }
            }
        }
    }

    let n = cand_tokens[0].len();
    // Pick best root predictor among candidates.
    let mut best_root_pred = 0usize;
    if num_cands > 1 && n > 0 {
        let all_idx: Vec<usize> = (0..n).collect();
        let mut histo = [0u32; MAX_HISTO_TOKEN];
        let mut best_bits = f64::INFINITY;
        for (ci_p, (toks, ebs)) in cand_tokens.iter().zip(cand_ebits.iter()).enumerate() {
            let bits = slice_entropy_bits(&all_idx, toks, ebs, &mut histo);
            if bits < best_bits {
                best_bits = bits;
                best_root_pred = ci_p;
            }
        }
    }

    let pixel_fraction = (n as f64 / total_px.max(1) as f64).min(1.0);
    Ok((
        BoxSamples {
            props,
            cand_predictors,
            cand_tokens,
            cand_ebits,
            best_root_pred,
            n,
        },
        active_prop_ids,
        pixel_fraction,
        total_px,
    ))
}

/// Compute Shannon entropy + extra bits of a slice of sample indices using
/// `jxl_simd::estimate_bits_u32`.
fn slice_entropy_bits(
    indices: &[usize],
    tokens: &[u8],
    extra_bits: &[u8],
    histo: &mut [u32; MAX_HISTO_TOKEN],
) -> f64 {
    if indices.is_empty() {
        return 0.0;
    }
    histo.fill(0);
    let mut ebits = 0u64;
    let mut max_tok = 0usize;
    for &idx in indices {
        let t = tokens[idx] as usize;
        histo[t] += 1;
        if t > max_tok {
            max_tok = t;
        }
        ebits += extra_bits[idx] as u64;
    }
    let total = indices.len() as u32;
    let sym_bits = jxl_simd::estimate_bits_u32(&histo[..=max_tok], total);
    sym_bits + ebits as f64
}

fn count_box_pixels(b: MulBox, sections: &[LossySection<'_>]) -> usize {
    let mut total_px = 0usize;
    for s in sections {
        if s.stream_id < b.s_lo || s.stream_id >= b.s_hi {
            continue;
        }
        let c_lo = (b.ch_lo as usize).min(s.channels.len());
        let c_hi = (b.ch_hi as usize).min(s.channels.len());
        for ch in &s.channels[c_lo..c_hi] {
            total_px += ch.width() * ch.height();
        }
    }
    total_px
}

/// Learn a compact, valid context + multi-predictor subtree for a single `MulBox`.
fn learn_box_subtree(
    b: MulBox,
    sections: &[LossySection<'_>],
    effort: u8,
    max_subtree_depth: usize,
    allow_stream_split: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Tree> {
    let params = params_for_box(effort, b.predictor);
    if effort <= 2 || max_subtree_depth == 0 {
        let total_px = count_box_pixels(b, sections);
        return Ok(build_static_box_subtree(b, effort, total_px));
    }

    let (samples, active_prop_ids, pixel_fraction, total_px) =
        gather_box_samples(b, sections, &params, effort, allow_stream_split, stop)?;
    let mult = b.multiplier as i32;
    let root_pred = samples.cand_predictors[samples.best_root_pred];
    if samples.n < 32 {
        return Ok(vec![PropertyDecisionNode {
            property: -1,
            predictor: root_pred,
            multiplier: mult,
            ..Default::default()
        }]);
    }

    let root_toks = &samples.cand_tokens[samples.best_root_pred];
    let root_ebits = &samples.cand_ebits[samples.best_root_pred];
    let max_tok = root_toks.iter().copied().max().unwrap_or(0) as usize;
    let histo_len = max_tok + 1;
    // Guard subsampled boxes against Miller-Madow finite-sample entropy overfitting:
    // header cost scales with `pixel_fraction`, whereas finite-sample histogram bias
    // is a constant floor (~40 sample bits) regardless of subsampling ratio.
    let mut threshold = params.split_threshold * pixel_fraction + 40.0 * (1.0 - pixel_fraction);
    if total_px < 2048 {
        threshold = threshold.max(160.0);
    }
    // Scale max leaves by actual box pixel count so small DC/coarse/tiny bands never over-split!
    let eff_max_leaves = if total_px < 2048 {
        (total_px / 1024).clamp(1, 2)
    } else {
        (total_px / 512).clamp(2, params.max_leaves)
    };
    let max_nodes = eff_max_leaves * 2 - 1;
    let num_props = active_prop_ids.len();

    // Fast subsampled quantile thresholds (<= 4096 values sorted per property -> ~10x faster!).
    let mut prop_thresholds: Vec<Vec<i32>> = Vec::with_capacity(num_props);
    let q_step = (samples.n / 4096).max(1);
    let mut scratch_vals: Vec<i32> = Vec::with_capacity(samples.n.div_ceil(q_step) + 4);
    for col in samples.props.iter().take(num_props) {
        scratch_vals.clear();
        if q_step == 1 {
            scratch_vals.extend_from_slice(col);
        } else {
            let mut idx = 0usize;
            while idx < col.len() {
                scratch_vals.push(col[idx]);
                idx += q_step;
            }
        }
        scratch_vals.sort_unstable();
        scratch_vals.dedup();
        if scratch_vals.len() <= 1 {
            prop_thresholds.push(Vec::new());
            continue;
        }
        let unique_cuts = scratch_vals.len() - 1;
        let mut cuts = Vec::with_capacity(params.max_buckets.min(unique_cuts) + 2);
        if unique_cuts <= params.max_buckets {
            cuts.extend_from_slice(&scratch_vals[..unique_cuts]);
        } else {
            for step in 0..params.max_buckets {
                let idx = (step * unique_cuts) / params.max_buckets;
                cuts.push(scratch_vals[idx]);
            }
            for special in [-1i32, 0] {
                if special >= scratch_vals[0] && special < *scratch_vals.last().unwrap() {
                    cuts.push(special);
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
        }
        prop_thresholds.push(cuts);
    }

    // Pre-bucketize each sample's property values (`0..=cuts.len()`).
    let mut buckets: Vec<Vec<u8>> = Vec::with_capacity(num_props);
    for slot in 0..num_props {
        let cuts = &prop_thresholds[slot];
        if cuts.is_empty() {
            buckets.push(Vec::new());
            continue;
        }
        let mut col = Vec::with_capacity(samples.n);
        for &v in &samples.props[slot] {
            let b_idx = cuts.partition_point(|&c| c < v);
            col.push(b_idx.min(255) as u8);
        }
        buckets.push(col);
    }

    let mut indices: Vec<usize> = (0..samples.n).collect();
    let mut histo = [0u32; MAX_HISTO_TOKEN];
    let root_bits = slice_entropy_bits(&indices, root_toks, root_ebits, &mut histo);

    struct NodeJob {
        node_idx: usize,
        start: usize,
        end: usize,
        base_bits: f64,
        depth: usize,
        prop_ranges: Vec<(i32, i32)>,
    }

    let mut tree: Tree = vec![PropertyDecisionNode {
        property: -1,
        predictor: root_pred,
        multiplier: mult,
        ..Default::default()
    }];
    let mut leaf_ranges: Vec<(usize, usize, usize)> = Vec::new();
    let mut stack = vec![NodeJob {
        node_idx: 0,
        start: 0,
        end: samples.n,
        base_bits: root_bits,
        depth: 0,
        prop_ranges: vec![(i32::MIN, i32::MAX); num_props],
    }];

    let max_b = prop_thresholds
        .iter()
        .map(|c| c.len() + 1)
        .max()
        .unwrap_or(1);
    let mut b_histos = vec![0u32; max_b * histo_len];
    let mut b_totals = vec![0u32; max_b];
    let mut b_ebits = vec![0u64; max_b];
    let mut left_histo = vec![0u32; histo_len];
    let mut right_histo = vec![0u32; histo_len];

    while let Some(job) = stack.pop() {
        let count = job.end - job.start;
        if count < 16
            || job.depth >= max_subtree_depth
            || tree.len() + 2 > max_nodes
            || job.base_bits <= threshold
        {
            leaf_ranges.push((job.node_idx, job.start, job.end));
            continue;
        }
        crate::error::check_stop(stop)?;

        let mut best_gain = threshold;
        let mut best_slot = 0usize;
        let mut best_cut_idx = 0usize;
        let mut best_splitval = 0i32;
        let mut best_left_bits = 0.0f64;
        let mut best_right_bits = 0.0f64;
        let mut found = false;

        let slice = &indices[job.start..job.end];

        // Compute tight per-node max token so child splits scan only active symbols (~3-5x faster!).
        let mut node_max_tok = 0usize;
        for &idx in slice {
            let t = root_toks[idx] as usize;
            if t > node_max_tok {
                node_max_tok = t;
            }
        }
        let n_hlen = (node_max_tok + 1).min(histo_len);

        for slot in 0..num_props {
            let cuts = &prop_thresholds[slot];
            if cuts.is_empty() {
                continue;
            }
            let (p_lo, p_hi) = job.prop_ranges[slot];
            let nb = cuts.len() + 1;
            b_histos[..nb * n_hlen].fill(0);
            b_totals[..nb].fill(0);
            b_ebits[..nb].fill(0);

            let b_col = &buckets[slot];
            for &idx in slice {
                let bi = (b_col[idx] as usize).min(nb - 1);
                let t = root_toks[idx] as usize;
                b_histos[bi * n_hlen + t] += 1;
                b_totals[bi] += 1;
                b_ebits[bi] += root_ebits[idx] as u64;
            }

            right_histo[..n_hlen].fill(0);
            let mut right_total = 0u32;
            let mut right_ebits = 0u64;
            for bi in 0..nb {
                if b_totals[bi] == 0 {
                    continue;
                }
                right_total += b_totals[bi];
                right_ebits += b_ebits[bi];
                let src = &b_histos[bi * n_hlen..(bi + 1) * n_hlen];
                for t in 0..n_hlen {
                    right_histo[t] += src[t];
                }
            }

            left_histo[..n_hlen].fill(0);
            let mut left_total = 0u32;
            let mut left_ebits = 0u64;

            for (cut_idx, &splitval) in cuts.iter().enumerate() {
                // Empty bucket does not change left/right partition — skip redundant entropy eval!
                if b_totals[cut_idx] == 0 {
                    continue;
                }
                left_total += b_totals[cut_idx];
                right_total -= b_totals[cut_idx];
                left_ebits += b_ebits[cut_idx];
                right_ebits -= b_ebits[cut_idx];
                let src = &b_histos[cut_idx * n_hlen..(cut_idx + 1) * n_hlen];
                for t in 0..n_hlen {
                    let c = src[t];
                    left_histo[t] += c;
                    right_histo[t] -= c;
                }

                if splitval < p_lo || splitval >= p_hi {
                    continue;
                }
                if left_total < 4 || right_total < 4 {
                    continue;
                }

                let lb = jxl_simd::estimate_bits_u32(&left_histo[..n_hlen], left_total)
                    + left_ebits as f64;
                let rb = jxl_simd::estimate_bits_u32(&right_histo[..n_hlen], right_total)
                    + right_ebits as f64;
                let gain = job.base_bits - (lb + rb);
                if gain > best_gain {
                    best_gain = gain;
                    best_slot = slot;
                    best_cut_idx = cut_idx;
                    best_splitval = splitval;
                    best_left_bits = lb;
                    best_right_bits = rb;
                    found = true;
                }
            }
        }

        if !found {
            leaf_ranges.push((job.node_idx, job.start, job.end));
            continue;
        }

        let b_col = &buckets[best_slot];
        let cut_u8 = best_cut_idx as u8;
        let mut lo_i = job.start;
        let mut hi_i = job.end;
        while lo_i < hi_i {
            if b_col[indices[lo_i]] <= cut_u8 {
                lo_i += 1;
            } else {
                hi_i -= 1;
                indices.swap(lo_i, hi_i);
            }
        }
        let mid = lo_i;
        if mid == job.start || mid == job.end {
            leaf_ranges.push((job.node_idx, job.start, job.end));
            continue;
        }

        let lchild = tree.len();
        let rchild = tree.len() + 1;
        tree.push(PropertyDecisionNode {
            property: -1,
            predictor: root_pred,
            multiplier: mult,
            ..Default::default()
        });
        tree.push(PropertyDecisionNode {
            property: -1,
            predictor: root_pred,
            multiplier: mult,
            ..Default::default()
        });
        tree[job.node_idx] = PropertyDecisionNode {
            property: active_prop_ids[best_slot] as i32,
            splitval: best_splitval,
            lchild,
            rchild,
            ..Default::default()
        };

        let mut left_ranges = job.prop_ranges.clone();
        left_ranges[best_slot].1 = best_splitval;
        let mut right_ranges = job.prop_ranges;
        right_ranges[best_slot].0 = best_splitval + 1;

        stack.push(NodeJob {
            node_idx: rchild,
            start: mid,
            end: job.end,
            base_bits: best_right_bits,
            depth: job.depth + 1,
            prop_ranges: right_ranges,
        });
        stack.push(NodeJob {
            node_idx: lchild,
            start: job.start,
            end: mid,
            base_bits: best_left_bits,
            depth: job.depth + 1,
            prop_ranges: left_ranges,
        });
    }

    // Per-leaf homogeneous predictor refinement at e7+.
    // Require statistically significant sample-bit gain (higher when subsampled) so
    // small subsampled leaves never flip predictors on finite-sample noise.
    if params.per_leaf_pred_refine && samples.cand_predictors.len() > 1 {
        let min_switch_gain = 12.0 + 16.0 * (1.0 - pixel_fraction);
        let min_leaf_n = if pixel_fraction < 0.5 { 64 } else { 24 };
        for (node_idx, start, end) in leaf_ranges {
            if end - start < min_leaf_n {
                continue;
            }
            let slice = &indices[start..end];
            let base = slice_entropy_bits(slice, root_toks, root_ebits, &mut histo);
            let mut best_p = samples.best_root_pred;
            let mut best_b = base;
            for (ci_p, (toks, ebs)) in samples
                .cand_tokens
                .iter()
                .zip(samples.cand_ebits.iter())
                .enumerate()
            {
                if ci_p == samples.best_root_pred {
                    continue;
                }
                let b_cost = slice_entropy_bits(slice, toks, ebs, &mut histo);
                if b_cost + min_switch_gain < best_b {
                    best_b = b_cost;
                    best_p = ci_p;
                }
            }
            tree[node_idx].predictor = samples.cand_predictors[best_p];
        }
    }

    Ok(tree)
}

/// Assign sequential BFS context IDs to all reachable leaves (matching decoder).
fn assign_bfs_contexts(tree: &mut Tree) {
    let mut queue = alloc::collections::VecDeque::new();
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
pub(crate) fn build_lossy_multiplier_tree(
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

    // Learn each box's context subtree IN PARALLEL via Rayon (deterministic order!).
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

// ────────────────────────────────────────────────────────────────────────────
// Fast Specialized Token Collector (FastDiv + Subtree Property Mask!)
// ────────────────────────────────────────────────────────────────────────────

/// Walk `tree` from `start_node` using precomputed properties `props[0..LOSSY_NUM_PROPS]`.
#[inline(always)]
fn traverse_fast<'a>(
    tree: &'a [PropertyDecisionNode],
    start_node: usize,
    props: &[i32; LOSSY_NUM_PROPS],
) -> &'a PropertyDecisionNode {
    let mut idx = start_node;
    loop {
        let node = &tree[idx];
        if node.property < 0 {
            return node;
        }
        let val = props[node.property as usize];
        idx = if val <= node.splitval {
            node.lchild
        } else {
            node.rchild
        };
    }
}

/// Pre-walk the top static `(channel, stream_id)` splits of `tree` once per channel.
#[inline]
fn resolve_static_subtree_root(
    tree: &[PropertyDecisionNode],
    ch_idx: i32,
    stream_id: i32,
) -> usize {
    let mut idx = 0usize;
    loop {
        let node = &tree[idx];
        if node.property == 0 {
            idx = if ch_idx <= node.splitval {
                node.lchild
            } else {
                node.rchild
            };
        } else if node.property == 1 {
            idx = if stream_id <= node.splitval {
                node.lchild
            } else {
                node.rchild
            };
        } else {
            return idx;
        }
    }
}

/// Inspect a subtree rooted at `root`: returns `(used_prop_mask, uniform_mult, all_zero_pred)`.
fn analyze_subtree(tree: &[PropertyDecisionNode], root: usize) -> (u32, Option<i32>, bool) {
    let mut mask = 0u32;
    let mut mult: Option<i32> = None;
    let mut uniform_mult = true;
    let mut all_zero = true;
    let mut stack = vec![root];
    while let Some(idx) = stack.pop() {
        let node = &tree[idx];
        if node.property < 0 {
            if let Some(m) = mult {
                if m != node.multiplier {
                    uniform_mult = false;
                }
            } else {
                mult = Some(node.multiplier);
            }
            if node.predictor != Predictor::Zero {
                all_zero = false;
            }
        } else {
            let p = node.property as u32;
            if p < 32 {
                mask |= 1u32 << p;
            }
            stack.push(node.lchild);
            stack.push(node.rchild);
        }
    }
    (mask, if uniform_mult { mult } else { None }, all_zero)
}

/// Fast residual token collector for lossy modular sections using properties
/// `0..=23` and homogeneous predictors (`Zero`, `Gradient`, `Left`, `Top`, `Select`).
///
/// Uses subtree-local property bitmasks, precomputed exact reciprocal division,
/// and branchless interior scanlines to minimize per-pixel overhead.
pub(crate) fn collect_lossy_section_tokens(
    section: &LossySection<'_>,
    tree: &Tree,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<AnsToken>> {
    let total_px: usize = section
        .channels
        .iter()
        .map(|c| c.width() * c.height())
        .sum();
    let mut tokens = Vec::with_capacity(total_px);
    if total_px == 0 {
        return Ok(tokens);
    }

    for (ch_idx, ch) in section.channels.iter().enumerate() {
        let w = ch.width();
        let h = ch.height();
        if w == 0 || h == 0 {
            continue;
        }

        let sub_root = resolve_static_subtree_root(tree, ch_idx as i32, section.stream_id as i32);

        // 1. Ultra-fast single-leaf channel path (no tree walk at all!).
        if tree[sub_root].property < 0 {
            let leaf = &tree[sub_root];
            let ctx = leaf.context_id;
            let fdiv = FastDiv::new(leaf.multiplier);
            let pred_kind = leaf.predictor;
            if pred_kind == Predictor::Zero {
                for y in 0..h {
                    if y & 0x3F == 0 {
                        crate::error::check_stop(stop)?;
                    }
                    for &px in ch.row(y) {
                        tokens.push(AnsToken::new(ctx, pack_signed(fdiv.div(px))));
                    }
                }
            } else {
                for y in 0..h {
                    if y & 0x3F == 0 {
                        crate::error::check_stop(stop)?;
                    }
                    let row = ch.row(y);
                    let row_m1 = if y > 0 { Some(ch.row(y - 1)) } else { None };
                    for x in 0..w {
                        let px = row[x];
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
                        let pred = eval_homog_predictor(pred_kind, n_px, w_px, nw_px);
                        let res = super::fuzz_safety::checked_residual(px, pred)?;
                        tokens.push(AnsToken::new(ctx, pack_signed(fdiv.div(res))));
                    }
                }
            }
            continue;
        }

        // Analyze exact properties & multiplier used by this channel's subtree!
        let (used_mask, uniform_mult, all_zero_pred) = analyze_subtree(tree, sub_root);
        let fast_div = uniform_mult.map(FastDiv::new);

        // 2. Super-fast Squeeze path when subtree only inspects stream_id + |N|, |W|, N, W
        //    (props 1, 4..=7) and all leaves use Predictor::Zero!
        if all_zero_pred && (used_mask & !0b1111_0010) == 0 {
            let fdiv = fast_div.unwrap_or_else(|| FastDiv::new(1));
            let mut props = [0i32; LOSSY_NUM_PROPS];
            props[1] = section.stream_id as i32;
            for y in 0..h {
                if y & 0x3F == 0 {
                    crate::error::check_stop(stop)?;
                }
                let row = ch.row(y);
                let row_m1 = if y > 0 { Some(ch.row(y - 1)) } else { None };
                if let Some(rm1) = row_m1 {
                    // x = 0
                    let w0 = rm1[0];
                    let n0 = rm1[0];
                    props[4] = n0.wrapping_abs();
                    props[5] = w0.wrapping_abs();
                    props[6] = n0;
                    props[7] = w0;
                    let leaf0 = traverse_fast(tree, sub_root, &props);
                    let div0 = if uniform_mult.is_some() {
                        fdiv.div(row[0])
                    } else {
                        row[0] / leaf0.multiplier
                    };
                    tokens.push(AnsToken::new(leaf0.context_id, pack_signed(div0)));

                    // Branchless interior x = 1..w
                    for x in 1..w {
                        let w_px = row[x - 1];
                        let n_px = rm1[x];
                        props[4] = n_px.wrapping_abs();
                        props[5] = w_px.wrapping_abs();
                        props[6] = n_px;
                        props[7] = w_px;
                        let leaf = traverse_fast(tree, sub_root, &props);
                        let div = if uniform_mult.is_some() {
                            fdiv.div(row[x])
                        } else {
                            row[x] / leaf.multiplier
                        };
                        tokens.push(AnsToken::new(leaf.context_id, pack_signed(div)));
                    }
                } else {
                    for x in 0..w {
                        let w_px = if x > 0 { row[x - 1] } else { 0 };
                        props[4] = w_px.wrapping_abs();
                        props[5] = w_px.wrapping_abs();
                        props[6] = w_px;
                        props[7] = w_px;
                        let leaf = traverse_fast(tree, sub_root, &props);
                        let div = if uniform_mult.is_some() {
                            fdiv.div(row[x])
                        } else {
                            row[x] / leaf.multiplier
                        };
                        tokens.push(AnsToken::new(leaf.context_id, pack_signed(div)));
                    }
                }
            }
            continue;
        }

        // 3. General dynamic subtree path (supports props 0..=23 and all homogeneous predictors!).
        let uses_nw =
            !all_zero_pred || (used_mask & ((1 << 8) | (1 << 9) | (1 << 10) | (1 << 11))) != 0;
        let uses_prop8 = (used_mask & (1 << 8)) != 0;
        let uses_prop9_11 = (used_mask & ((1 << 9) | (1 << 10) | (1 << 11))) != 0;
        let uses_prop12 = (used_mask & (1 << 12)) != 0;
        let uses_prop13 = (used_mask & (1 << 13)) != 0;
        let uses_prop14 = (used_mask & (1 << 14)) != 0;
        let uses_ref0 = (used_mask & (0b1111 << 16)) != 0;
        let uses_ref0_grad = (used_mask & (0b1100 << 16)) != 0;
        let uses_ref1 = (used_mask & (0b1111 << 20)) != 0;
        let uses_ref1_grad = (used_mask & (0b1100 << 20)) != 0;

        let refs = if uses_ref0 || uses_ref1 {
            find_section_refs(section.channels, ch_idx)
        } else {
            [None; MAX_LOSSY_REFS]
        };
        let ref0_ch = refs[0].map(|idx| &section.channels[idx]);
        let ref1_ch = refs[1].map(|idx| &section.channels[idx]);

        let mut props = [0i32; LOSSY_NUM_PROPS];
        props[0] = ch_idx as i32;
        props[1] = section.stream_id as i32;

        for y in 0..h {
            if y & 0x3F == 0 {
                crate::error::check_stop(stop)?;
            }
            props[2] = y as i32;
            let row = ch.row(y);
            let row_m1 = if y > 0 { Some(ch.row(y - 1)) } else { None };
            let row_m2 = if uses_prop13 && y > 1 {
                Some(ch.row(y - 2))
            } else {
                None
            };
            let mut prev_grad = 0i32;

            for x in 0..w {
                let px = row[x];
                let w_px = if x > 0 {
                    row[x - 1]
                } else if let Some(rm1) = row_m1 {
                    rm1[0]
                } else {
                    0
                };
                let n_px = if let Some(rm1) = row_m1 { rm1[x] } else { w_px };

                props[3] = x as i32;
                props[4] = n_px.wrapping_abs();
                props[5] = w_px.wrapping_abs();
                props[6] = n_px;
                props[7] = w_px;

                let nw_px = if uses_nw {
                    if x > 0 {
                        if let Some(rm1) = row_m1 {
                            rm1[x - 1]
                        } else {
                            w_px
                        }
                    } else {
                        w_px
                    }
                } else {
                    0
                };

                if uses_prop8 || uses_prop9_11 {
                    let grad = w_px.wrapping_add(n_px).wrapping_sub(nw_px);
                    if uses_prop8 {
                        props[8] = w_px.wrapping_sub(prev_grad);
                    }
                    props[9] = grad;
                    prev_grad = grad;
                    props[10] = w_px.wrapping_sub(nw_px);
                    props[11] = nw_px.wrapping_sub(n_px);
                }
                if uses_prop12 {
                    let ne_px = if x + 1 < w {
                        if let Some(rm1) = row_m1 {
                            rm1[x + 1]
                        } else {
                            n_px
                        }
                    } else {
                        n_px
                    };
                    props[12] = n_px.wrapping_sub(ne_px);
                }
                if uses_prop13 {
                    let nn_px = if let Some(rm2) = row_m2 { rm2[x] } else { n_px };
                    props[13] = n_px.wrapping_sub(nn_px);
                }
                if uses_prop14 {
                    let ww_px = if x > 1 { row[x - 2] } else { w_px };
                    props[14] = w_px.wrapping_sub(ww_px);
                }
                if uses_ref0 {
                    let r0 = if let Some(rc) = ref0_ch {
                        eval_ref_props(rc, x, y, uses_ref0_grad)
                    } else {
                        [0; 4]
                    };
                    props[16] = r0[0];
                    props[17] = r0[1];
                    props[18] = r0[2];
                    props[19] = r0[3];
                }
                if uses_ref1 {
                    let r1 = if let Some(rc) = ref1_ch {
                        eval_ref_props(rc, x, y, uses_ref1_grad)
                    } else {
                        [0; 4]
                    };
                    props[20] = r1[0];
                    props[21] = r1[1];
                    props[22] = r1[2];
                    props[23] = r1[3];
                }

                let leaf = traverse_fast(tree, sub_root, &props);
                let pred = eval_homog_predictor(leaf.predictor, n_px, w_px, nw_px);
                let res = super::fuzz_safety::checked_residual(px, pred)?;
                let div = if let Some(fd) = fast_div {
                    fd.div(res)
                } else if leaf.multiplier == 1 {
                    res
                } else {
                    res / leaf.multiplier
                };
                tokens.push(AnsToken::new(leaf.context_id, pack_signed(div)));
            }
        }
    }

    Ok(tokens)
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
        use super::super::predictor::Neighbors;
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
