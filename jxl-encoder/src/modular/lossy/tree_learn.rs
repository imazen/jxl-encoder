// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Per-box context splitting and homogeneous multi-predictor MA-tree learning
//! for lossy modular encoding.

use super::tree_skeleton::{
    FastDiv, HOMOG_PREDICTORS_4, HOMOG_PREDICTORS_5, LossySection, MAX_LOSSY_REFS, MulBox,
    eval_homog_predictor, eval_ref_props, fetch_wnw, find_section_refs,
};
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::error::Result;
use crate::modular::predictor::{Predictor, pack_signed};
use crate::modular::tree::{PropertyDecisionNode, Tree};
use alloc::vec;
use alloc::vec::Vec;

/// Modular data HybridUint config `{4, 2, 0}` matching `build_entropy_code_ans`.
const MODULAR_HYBRID_UINT: HybridUintConfig = HybridUintConfig {
    split_exponent: 4,
    split: 16,
    msb_in_token: 2,
    lsb_in_token: 0,
};

/// Maximum HybridUint token value histogrammed inside tree learning.
const MAX_HISTO_TOKEN: usize = 256;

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
        // Squeeze detail subbands: |N|, |W|, N, W, W-NW, NW-N + cross-channel refs.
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
        // DC base channels / closed-loop Gradient / lossless alpha: edge-delta + ref props.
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

#[inline]
fn single_leaf(predictor: Predictor, multiplier: i32) -> Tree {
    vec![PropertyDecisionNode {
        property: -1,
        predictor,
        multiplier,
        ..Default::default()
    }]
}

/// Static fast subtree for `effort <= 2` (zero sample gathering).
fn build_static_box_subtree(
    b: MulBox,
    effort: u8,
    total_px: usize,
    max_subtree_depth: usize,
) -> Tree {
    let mult = b.multiplier as i32;
    // Skip splitting tiny subband boxes (< 1024 px): avoids MA-tree + ANS header bloat on tiny images.
    if total_px < 1024 || max_subtree_depth == 0 {
        return single_leaf(b.predictor, mult);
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
        return single_leaf(b.predictor, mult);
    }
    if max_subtree_depth < 2 {
        return single_leaf(b.predictor, mult);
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
        stride |= 1; // Odd stride prevents power-of-2 column aliasing on 256/128/64/32px Squeeze tiles.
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
                    let (w_px, n_px, nw_px) = fetch_wnw(row, row_m1, x);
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
                        let (pw, pn, pnw) = fetch_wnw(row, row_m1, x - 1);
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

/// Compute fast subsampled quantile thresholds (`<= 4096` values sorted per property).
fn build_prop_thresholds(
    props: &[Vec<i32>],
    sample_count: usize,
    max_buckets: usize,
) -> Vec<Vec<i32>> {
    let num_props = props.len();
    let mut prop_thresholds: Vec<Vec<i32>> = Vec::with_capacity(num_props);
    let q_step = (sample_count / 4096).max(1);
    let mut scratch_vals: Vec<i32> = Vec::with_capacity(sample_count.div_ceil(q_step) + 4);

    for col in props {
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
        let mut cuts = Vec::with_capacity(max_buckets.min(unique_cuts) + 2);
        if unique_cuts <= max_buckets {
            cuts.extend_from_slice(&scratch_vals[..unique_cuts]);
        } else {
            for step in 0..max_buckets {
                let idx = (step * unique_cuts) / max_buckets;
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
    prop_thresholds
}

/// Pre-bucketize each sample's property values (`0..=cuts.len()`).
fn bucketize_props(
    props: &[Vec<i32>],
    prop_thresholds: &[Vec<i32>],
    sample_count: usize,
) -> Vec<Vec<u8>> {
    let mut buckets: Vec<Vec<u8>> = Vec::with_capacity(props.len());
    for (col_vals, cuts) in props.iter().zip(prop_thresholds.iter()) {
        if cuts.is_empty() {
            buckets.push(Vec::new());
            continue;
        }
        let mut col = Vec::with_capacity(sample_count);
        for &v in col_vals {
            let b_idx = cuts.partition_point(|&c| c < v);
            col.push(b_idx.min(255) as u8);
        }
        buckets.push(col);
    }
    buckets
}

struct SplitScratch {
    b_histos: Vec<u32>,
    b_totals: Vec<u32>,
    b_ebits: Vec<u64>,
    left_histo: Vec<u32>,
    right_histo: Vec<u32>,
}

struct BestSplit {
    slot: usize,
    cut_idx: usize,
    splitval: i32,
    left_bits: f64,
    right_bits: f64,
}

#[allow(clippy::too_many_arguments)]
fn find_best_split(
    slice: &[usize],
    base_bits: f64,
    threshold: f64,
    prop_ranges: &[(i32, i32)],
    prop_thresholds: &[Vec<i32>],
    buckets: &[Vec<u8>],
    root_toks: &[u8],
    root_ebits: &[u8],
    histo_len: usize,
    scratch: &mut SplitScratch,
) -> Option<BestSplit> {
    let mut best_gain = threshold;
    let mut best: Option<BestSplit> = None;

    // Compute tight per-node max token so child splits scan only active symbols (~3-5x faster).
    let mut node_max_tok = 0usize;
    for &idx in slice {
        let t = root_toks[idx] as usize;
        if t > node_max_tok {
            node_max_tok = t;
        }
    }
    let n_hlen = (node_max_tok + 1).min(histo_len);

    for slot in 0..prop_thresholds.len() {
        let cuts = &prop_thresholds[slot];
        if cuts.is_empty() {
            continue;
        }
        let (p_lo, p_hi) = prop_ranges[slot];
        let nb = cuts.len() + 1;
        scratch.b_histos[..nb * n_hlen].fill(0);
        scratch.b_totals[..nb].fill(0);
        scratch.b_ebits[..nb].fill(0);

        let b_col = &buckets[slot];
        for &idx in slice {
            let bi = (b_col[idx] as usize).min(nb - 1);
            let t = root_toks[idx] as usize;
            scratch.b_histos[bi * n_hlen + t] += 1;
            scratch.b_totals[bi] += 1;
            scratch.b_ebits[bi] += root_ebits[idx] as u64;
        }

        scratch.right_histo[..n_hlen].fill(0);
        let mut right_total = 0u32;
        let mut right_ebits = 0u64;
        for bi in 0..nb {
            if scratch.b_totals[bi] == 0 {
                continue;
            }
            right_total += scratch.b_totals[bi];
            right_ebits += scratch.b_ebits[bi];
            let src = &scratch.b_histos[bi * n_hlen..(bi + 1) * n_hlen];
            for t in 0..n_hlen {
                scratch.right_histo[t] += src[t];
            }
        }

        scratch.left_histo[..n_hlen].fill(0);
        let mut left_total = 0u32;
        let mut left_ebits = 0u64;

        for (cut_idx, &splitval) in cuts.iter().enumerate() {
            // Empty bucket does not change left/right partition — skip redundant entropy eval.
            if scratch.b_totals[cut_idx] == 0 {
                continue;
            }
            left_total += scratch.b_totals[cut_idx];
            right_total -= scratch.b_totals[cut_idx];
            left_ebits += scratch.b_ebits[cut_idx];
            right_ebits -= scratch.b_ebits[cut_idx];
            let src = &scratch.b_histos[cut_idx * n_hlen..(cut_idx + 1) * n_hlen];
            for t in 0..n_hlen {
                let c = src[t];
                scratch.left_histo[t] += c;
                scratch.right_histo[t] -= c;
            }

            if splitval < p_lo || splitval >= p_hi {
                continue;
            }
            if left_total < 4 || right_total < 4 {
                continue;
            }

            let lb = jxl_simd::estimate_bits_u32(&scratch.left_histo[..n_hlen], left_total)
                + left_ebits as f64;
            let rb = jxl_simd::estimate_bits_u32(&scratch.right_histo[..n_hlen], right_total)
                + right_ebits as f64;
            let gain = base_bits - (lb + rb);
            if gain > best_gain {
                best_gain = gain;
                best = Some(BestSplit {
                    slot,
                    cut_idx,
                    splitval,
                    left_bits: lb,
                    right_bits: rb,
                });
            }
        }
    }

    best
}

/// Per-leaf homogeneous predictor refinement at e7+.
///
/// Requires statistically significant sample-bit gain (higher when subsampled) so
/// small subsampled leaves never flip predictors on finite-sample noise.
fn refine_leaf_predictors(
    tree: &mut Tree,
    leaf_ranges: &[(usize, usize, usize)],
    indices: &[usize],
    samples: &BoxSamples,
    pixel_fraction: f64,
    histo: &mut [u32; MAX_HISTO_TOKEN],
) {
    let root_toks = &samples.cand_tokens[samples.best_root_pred];
    let root_ebits = &samples.cand_ebits[samples.best_root_pred];
    let min_switch_gain = 12.0 + 16.0 * (1.0 - pixel_fraction);
    let min_leaf_n = if pixel_fraction < 0.5 { 64 } else { 24 };

    for &(node_idx, start, end) in leaf_ranges {
        if end - start < min_leaf_n {
            continue;
        }
        let slice = &indices[start..end];
        let mut best_p = samples.best_root_pred;
        let mut best_b = slice_entropy_bits(slice, root_toks, root_ebits, histo);
        for (ci_p, (toks, ebs)) in samples
            .cand_tokens
            .iter()
            .zip(samples.cand_ebits.iter())
            .enumerate()
        {
            if ci_p == samples.best_root_pred {
                continue;
            }
            let b_cost = slice_entropy_bits(slice, toks, ebs, histo);
            if b_cost + min_switch_gain < best_b {
                best_b = b_cost;
                best_p = ci_p;
            }
        }
        tree[node_idx].predictor = samples.cand_predictors[best_p];
    }
}

/// Learn a compact, valid context + multi-predictor subtree for a single `MulBox`.
pub(super) fn learn_box_subtree(
    b: MulBox,
    sections: &[LossySection<'_>],
    effort: u8,
    max_subtree_depth: usize,
    allow_stream_split: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Tree> {
    if max_subtree_depth == 0 {
        return Ok(single_leaf(b.predictor, b.multiplier as i32));
    }
    let params = params_for_box(effort, b.predictor);
    if effort <= 2 {
        let total_px = count_box_pixels(b, sections);
        return Ok(build_static_box_subtree(
            b,
            effort,
            total_px,
            max_subtree_depth,
        ));
    }

    let (samples, active_prop_ids, pixel_fraction, total_px) =
        gather_box_samples(b, sections, &params, effort, allow_stream_split, stop)?;
    let mult = b.multiplier as i32;
    let root_pred = samples.cand_predictors[samples.best_root_pred];
    if samples.n < 32 {
        return Ok(single_leaf(root_pred, mult));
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
    // Scale max leaves by actual box pixel count so small DC/coarse/tiny bands never over-split.
    let eff_max_leaves = if total_px < 2048 {
        (total_px / 1024).clamp(1, 2)
    } else {
        (total_px / 512).clamp(2, params.max_leaves)
    };
    let max_nodes = eff_max_leaves * 2 - 1;
    let num_props = active_prop_ids.len();

    let prop_thresholds = build_prop_thresholds(&samples.props, samples.n, params.max_buckets);
    let buckets = bucketize_props(&samples.props, &prop_thresholds, samples.n);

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

    let mut tree: Tree = single_leaf(root_pred, mult);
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
    let mut scratch = SplitScratch {
        b_histos: vec![0u32; max_b * histo_len],
        b_totals: vec![0u32; max_b],
        b_ebits: vec![0u64; max_b],
        left_histo: vec![0u32; histo_len],
        right_histo: vec![0u32; histo_len],
    };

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

        let Some(best) = find_best_split(
            &indices[job.start..job.end],
            job.base_bits,
            threshold,
            &job.prop_ranges,
            &prop_thresholds,
            &buckets,
            root_toks,
            root_ebits,
            histo_len,
            &mut scratch,
        ) else {
            leaf_ranges.push((job.node_idx, job.start, job.end));
            continue;
        };

        let b_col = &buckets[best.slot];
        let cut_u8 = best.cut_idx as u8;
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
            property: active_prop_ids[best.slot] as i32,
            splitval: best.splitval,
            lchild,
            rchild,
            ..Default::default()
        };

        let mut left_ranges = job.prop_ranges.clone();
        left_ranges[best.slot].1 = best.splitval;
        let mut right_ranges = job.prop_ranges;
        right_ranges[best.slot].0 = best.splitval + 1;

        stack.push(NodeJob {
            node_idx: rchild,
            start: mid,
            end: job.end,
            base_bits: best.right_bits,
            depth: job.depth + 1,
            prop_ranges: right_ranges,
        });
        stack.push(NodeJob {
            node_idx: lchild,
            start: job.start,
            end: mid,
            base_bits: best.left_bits,
            depth: job.depth + 1,
            prop_ranges: left_ranges,
        });
    }

    if params.per_leaf_pred_refine && samples.cand_predictors.len() > 1 {
        refine_leaf_predictors(
            &mut tree,
            &leaf_ranges,
            &indices,
            &samples,
            pixel_fraction,
            &mut histo,
        );
    }

    Ok(tree)
}
