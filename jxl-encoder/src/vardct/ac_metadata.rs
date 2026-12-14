// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Learn a separate Modular subtree for each physical AC metadata part.

use super::bitstream::{PreparedVarDctFrame, build_ac_metadata_stream_image};
use super::entropy_code::BuiltEntropyCode;
use crate::budget::MemoryBudget;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
};
use crate::entropy_coding::encode_ans::OwnedAnsEntropyCode;
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};
use crate::modular::channel::ModularImage;
use crate::modular::predictor::{Predictor, WeightedPredictorParams, pack_signed};
use crate::modular::tree::{
    MAX_TREE_DEPTH, PropertyDecisionNode, Tree, assign_sequential_contexts, cap_tree_depth,
    collect_tree_tokens, depth_from_bfs_decisions, simple_tree, tree_from_wire_tokens,
    validate_tree_djxl,
};
use crate::modular::tree_learn::{
    TreeLearningParams, TreeSamples, WpCacheMode,
    collect_residuals_with_tree_offset_with_budget_wp, compute_best_tree_with_budget,
    gather_samples_strided_with_budget,
};
use alloc::sync::Arc;

pub(super) struct Candidate {
    pub(super) wire_tree: Vec<(u32, u32)>,
    pub(super) contexts: u32,
    pub(super) dc: Vec<Vec<Token>>,
    pub(super) metadata: Vec<Vec<Token>>,
    pub(super) code: BuiltEntropyCode<'static>,
    pub(super) fixed_dc: Option<BuiltEntropyCode<'static>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn propose(
    frame: &PreparedVarDctFrame<'_>,
    wire_tree: &[(u32, u32)],
    dc: &[Vec<Token>],
    dc_code: &OwnedAnsEntropyCode,
    params: TreeLearningParams,
    ans: AnsBuildOptions,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<Candidate>> {
    let Some(old_tree) = tree_from_wire_tokens(wire_tree) else {
        return Ok(None);
    };
    let dims = (frame.xsize_blocks, frame.ysize_blocks);
    let _scratch = MemoryBudget::reserve_opt(budget, (dims.0 * dims.1) as u64 * 240)?;
    let mut images = Vec::with_capacity(frame.num_dc_groups);
    for g in 0..frame.num_dc_groups {
        check_stop(stop)?;
        images.push(build_ac_metadata_stream_image(
            g,
            frame.xsize_dc_groups,
            dims,
            frame.quant_field,
            frame.cfl_map,
            frame.ac_strategy,
            frame.sharpness_map,
        )?);
    }
    let last_dc_stream = (2 * frame.num_dc_groups) as i32;
    // The AC metadata header always signals the default weighted predictor.
    let wp = WeightedPredictorParams::default();
    let meta = learn_parts(
        &images,
        last_dc_stream as u32 + 1,
        &wp,
        params,
        budget,
        stop,
    )?;

    let mut tree = vec![PropertyDecisionNode::default()];
    let dc_root = copy_dc(&old_tree, 0, (0, last_dc_stream), &mut tree);
    let dc_end = tree.len();
    let meta_root = append(&mut tree, meta);
    tree[0] = split(1, last_dc_stream, dc_root, meta_root);
    let tree_tokens = collect_tree_tokens(&tree);
    if validate_tree_djxl(&tree).is_err()
        || depth_from_bfs_decisions(
            tree_tokens
                .iter()
                .filter(|t| t.context == 1)
                .map(|t| t.value != 0),
        ) > MAX_TREE_DEPTH
    {
        return Ok(None);
    }
    let old_contexts: Vec<_> = tree[..dc_end]
        .iter()
        .enumerate()
        .filter_map(|(i, n)| (n.property < 0).then_some((i, n.context_id as usize)))
        .collect();
    let contexts = assign_sequential_contexts(&mut tree);
    let mut remap = vec![None; old_tree.iter().filter(|n| n.property < 0).count()];
    let mut source_dc = vec![None; contexts as usize];
    for (node, old) in old_contexts {
        remap[old] = Some(tree[node].context_id);
        source_dc[tree[node].context_id as usize] = Some(old);
    }
    let mut dc_new = Vec::with_capacity(dc.len());
    for group in dc {
        check_stop(stop)?;
        let mut next = Vec::with_capacity(group.len());
        for token in group {
            let Some(Some(context)) = remap.get(token.context() as usize) else {
                return Ok(None);
            };
            if token.is_lz77_length() {
                return Ok(None);
            }
            next.push(Token::new(*context, token.value));
        }
        dc_new.push(next);
    }
    let metadata = images
        .iter()
        .enumerate()
        .map(|(g, image)| {
            collect_residuals_with_tree_offset_with_budget_wp(
                image,
                &tree,
                last_dc_stream as u32 + 1 + g as u32,
                0,
                &wp,
                budget,
                WpCacheMode::Off,
                stop,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let token_groups: Vec<_> = dc_new.iter().chain(&metadata).map(Vec::as_slice).collect();
    let fixed_dc = keep_dc_tables(&source_dc, dc_code, &metadata, &ans)?.map(BuiltEntropyCode::Ans);
    let code = build_entropy_code_ans_from_token_groups_with_strategy(
        &token_groups,
        contexts as usize,
        None,
        ans,
    );
    let wire_tree = tree_tokens
        .into_iter()
        .map(|t| {
            (
                t.context as u32,
                if t.is_signed {
                    pack_signed(t.value)
                } else {
                    t.value as u32
                },
            )
        })
        .collect();
    Ok(Some(Candidate {
        wire_tree,
        contexts,
        dc: dc_new,
        metadata,
        code: BuiltEntropyCode::Ans(code),
        fixed_dc,
    }))
}

/// Keep the DC probability tables and optimize only the new metadata
/// contexts. The writer can compare this with joint clustering using the
/// exact header and stream sizes.
fn keep_dc_tables(
    source_dc: &[Option<usize>],
    dc: &OwnedAnsEntropyCode,
    metadata: &[Vec<Token>],
    ans: &AnsBuildOptions,
) -> Result<Option<OwnedAnsEntropyCode>> {
    use crate::entropy_coding::ans::AnsDistribution;

    let mut meta_context = vec![0u32; source_dc.len()];
    let mut n_meta = 0;
    for (i, source) in source_dc.iter().enumerate() {
        if source.is_none() {
            meta_context[i] = n_meta;
            n_meta += 1;
        }
    }
    let compact: Vec<Vec<Token>> = metadata
        .iter()
        .map(|stream| {
            stream
                .iter()
                .map(|t| Token::new(meta_context[t.context() as usize], t.value))
                .collect()
        })
        .collect();
    let slices: Vec<_> = compact.iter().map(Vec::as_slice).collect();
    let meta = build_entropy_code_ans_from_token_groups_with_strategy(
        &slices,
        n_meta as usize,
        None,
        *ans,
    );
    let log_alpha_size = dc.log_alpha_size.max(meta.log_alpha_size);
    let mut context_map = Vec::with_capacity(source_dc.len());
    let mut histograms = Vec::new();
    let mut uint_configs = Vec::new();
    let mut remaps = [
        vec![None; dc.histograms.len()],
        vec![None; meta.histograms.len()],
    ];
    for (i, source) in source_dc.iter().enumerate() {
        let part = usize::from(source.is_none());
        let model = [dc, &meta][part];
        let context = source.unwrap_or(meta_context[i] as usize);
        let Some(&old_cluster) = model.context_map.get(context) else {
            return Ok(None);
        };
        let old_cluster = old_cluster as usize;
        let slot = &mut remaps[part][old_cluster];
        let cluster = if let Some(cluster) = *slot {
            cluster
        } else {
            let Ok(cluster) = u8::try_from(histograms.len()) else {
                return Ok(None);
            };
            histograms.push(model.histograms[old_cluster].clone());
            uint_configs.push(
                model
                    .uint_configs
                    .get(old_cluster)
                    .copied()
                    .unwrap_or_default(),
            );
            *slot = Some(cluster);
            cluster
        };
        context_map.push(cluster);
    }
    let distributions = histograms
        .iter()
        .map(|h| AnsDistribution::from_normalized_counts_with_log_alpha(&h.counts, log_alpha_size))
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(OwnedAnsEntropyCode {
        context_map,
        histograms,
        distributions,
        log_alpha_size,
        uint_configs,
        libjxl_log_alpha: dc.libjxl_log_alpha,
    }))
}

pub(super) fn metadata_bits(tokens: &[Vec<Token>], code: &BuiltEntropyCode<'_>) -> Result<usize> {
    let mut bits = 0;
    for group in tokens {
        let mut writer = crate::bit_writer::BitWriter::with_capacity(1024);
        code.write_tokens(group, None, &mut writer)?;
        bits += writer.bits_written();
    }
    Ok(bits)
}

fn learn_parts(
    images: &[ModularImage],
    first_stream: u32,
    wp: &WeightedPredictorParams,
    mut params: TreeLearningParams,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Tree> {
    let mut all = TreeSamples::new();
    for (g, image) in images.iter().enumerate() {
        gather_samples_strided_with_budget(
            &mut all,
            image,
            first_stream + g as u32,
            0,
            1,
            wp,
            budget,
            stop,
        )?;
    }
    let mut rows: [Vec<u32>; 4] = Default::default();
    for i in 0..all.num_samples {
        let part = match all.property_at(0, i) {
            0 | 1 => 0,
            2 if all.property_at(2, i) == 0 => 1,
            2 => 2,
            _ => 3,
        };
        rows[part].push(i as u32);
    }
    params.properties.retain(|&p| p != 1);
    // Share the existing metadata tree's node and split-cost budget across
    // the four parts. The routing prefix consumes three nodes.
    params.max_nodes = (params.max_nodes.min(127).saturating_sub(3) / 4).max(1);
    params.split_threshold = 40.0;
    let mut tree = vec![PropertyDecisionNode::default(); 3];
    let mut roots = [0; 4];
    for (part, indices) in rows.iter().enumerate() {
        let mut samples = all.copy_rows(indices);
        let mut subtree = if indices.is_empty() {
            simple_tree(Predictor::Zero)
        } else {
            compute_best_tree_with_budget(&mut samples, &params, budget, stop)?
        };
        cap_tree_depth(&mut subtree, MAX_TREE_DEPTH - 4);
        roots[part] = append(&mut tree, subtree);
    }
    let [cfl, strategy, quant, epf] = roots;
    tree[0] = split(0, 2, 1, epf);
    tree[1] = split(0, 1, cfl, 2);
    tree[2] = split(2, 0, strategy, quant);
    Ok(tree)
}

fn split(property: i32, splitval: i32, lchild: usize, rchild: usize) -> PropertyDecisionNode {
    PropertyDecisionNode {
        property,
        splitval,
        lchild,
        rchild,
        ..Default::default()
    }
}

fn append(tree: &mut Tree, subtree: Tree) -> usize {
    let offset = tree.len();
    tree.extend(subtree.into_iter().map(|mut n| {
        if n.property >= 0 {
            n.lchild += offset;
            n.rchild += offset;
        }
        n
    }));
    offset
}

/// Clone only reachable leaves for these stream IDs. Preserve their old
/// context IDs until the joint tree has assigned its new wire order.
fn copy_dc(old: &Tree, node: usize, (lo, hi): (i32, i32), tree: &mut Tree) -> usize {
    let n = &old[node];
    if n.property == 1 {
        if n.splitval < lo {
            return copy_dc(old, n.rchild, (lo, hi), tree);
        }
        if n.splitval >= hi {
            return copy_dc(old, n.lchild, (lo, hi), tree);
        }
    }
    let index = tree.len();
    tree.push(n.clone());
    if n.property >= 0 {
        let (left, right) = if n.property == 1 {
            ((lo, n.splitval), (n.splitval + 1, hi))
        } else {
            ((lo, hi), (lo, hi))
        };
        tree[index].lchild = copy_dc(old, n.lchild, left, tree);
        tree[index].rchild = copy_dc(old, n.rchild, right, tree);
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copying_dc_keeps_leaf_routes_on_the_original_stream_domain() {
        let old = vec![
            split(1, 4, 1, 2),
            split(1, 0, 3, 4),
            PropertyDecisionNode {
                context_id: 5,
                ..Default::default()
            },
            PropertyDecisionNode {
                context_id: 9,
                ..Default::default()
            },
            PropertyDecisionNode {
                context_id: 7,
                predictor: Predictor::Weighted,
                predictor_offset: -2,
                ..Default::default()
            },
        ];
        let mut new = vec![PropertyDecisionNode::default()];
        let side = copy_dc(&old, 0, (0, 4), &mut new);
        let metadata = append(&mut new, simple_tree(Predictor::Zero));
        new[0] = split(1, 4, side, metadata);
        validate_tree_djxl(&new).unwrap();
        assert_eq!(new.len(), 5);
        let leaf = |tree: &Tree, stream| {
            let mut node = &tree[0];
            while node.property >= 0 {
                assert_eq!(node.property, 1);
                node = &tree[if stream > node.splitval {
                    node.rchild
                } else {
                    node.lchild
                }];
            }
            (node.context_id, node.predictor, node.predictor_offset)
        };
        for stream in 0..=4 {
            assert_eq!(leaf(&new, stream), leaf(&old, stream));
        }
        assert_eq!(leaf(&new, 5).1, Predictor::Zero);
    }
}
