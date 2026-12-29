// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fast specialized residual token collector for lossy modular sections.
//!
//! Uses pre-walked `(channel, stream_id)` subtree roots, subtree-local property
//! bitmasks, exact reciprocal division ([`FastDiv`]), and branchless interior
//! scanlines to minimize per-pixel overhead.

use super::tree_skeleton::{
    FastDiv, LOSSY_NUM_PROPS, LossySection, MAX_LOSSY_REFS, eval_homog_predictor, eval_ref_props,
    fetch_wnw, find_section_refs,
};
use crate::entropy_coding::token::Token as AnsToken;
use crate::error::Result;
use crate::modular::fuzz_safety::checked_residual;
use crate::modular::predictor::{Predictor, pack_signed};
use crate::modular::tree::{PropertyDecisionNode, Tree};
use alloc::vec;
use alloc::vec::Vec;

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
pub(super) fn collect_lossy_section_tokens(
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

        // 1. Ultra-fast single-leaf channel path (no tree walk at all).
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
                        let (w_px, n_px, nw_px) = fetch_wnw(row, row_m1, x);
                        let pred = eval_homog_predictor(pred_kind, n_px, w_px, nw_px);
                        let res = checked_residual(px, pred)?;
                        tokens.push(AnsToken::new(ctx, pack_signed(fdiv.div(res))));
                    }
                }
            }
            continue;
        }

        // Analyze exact properties & multiplier used by this channel's subtree.
        let (used_mask, uniform_mult, all_zero_pred) = analyze_subtree(tree, sub_root);
        let fast_div = uniform_mult.map(FastDiv::new);

        // 2. Super-fast Squeeze path when subtree only inspects stream_id + |N|, |W|, N, W
        //    (props 1, 4..=7) and all leaves use Predictor::Zero.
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

        // 3. General dynamic subtree path (supports props 0..=23 and all homogeneous predictors).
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
                let (w_px, n_px, nw_px) = if uses_nw {
                    fetch_wnw(row, row_m1, x)
                } else {
                    let w_p = if x > 0 {
                        row[x - 1]
                    } else if let Some(rm1) = row_m1 {
                        rm1[0]
                    } else {
                        0
                    };
                    let n_p = if let Some(rm1) = row_m1 { rm1[x] } else { w_p };
                    (w_p, n_p, 0)
                };

                props[3] = x as i32;
                props[4] = n_px.wrapping_abs();
                props[5] = w_px.wrapping_abs();
                props[6] = n_px;
                props[7] = w_px;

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
                let res = checked_residual(px, pred)?;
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
