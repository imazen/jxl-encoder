// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use crate::budget::MemoryBudget;
use crate::error::{Result, check_stop};
use crate::modular::tree::{PropertyDecisionNode, Tree};
use crate::modular::tree_learn::{TreeLearningParams, TreeSamples, compute_best_tree_with_budget};
use alloc::sync::Arc;

const MIN_SAMPLES: usize = 64;
const MAX_LEAVES: [usize; 4] = [8, 25, 25, 2];

fn part(channel: i32, row: i32) -> usize {
    match (channel, row) {
        (0 | 1, _) => 0,
        (2, 0) => 1,
        (2, _) => 2,
        _ => 3,
    }
}

fn join(parts: [Tree; 4]) -> Tree {
    let mut tree = vec![PropertyDecisionNode::default(); 3];
    let mut roots = [0; 4];
    for (index, subtree) in parts.into_iter().enumerate() {
        let offset = tree.len();
        roots[index] = offset;
        tree.extend(subtree.into_iter().map(|mut node| {
            if node.property >= 0 {
                node.lchild += offset;
                node.rchild += offset;
            }
            node
        }));
    }
    // Greater values go right. Assigning the global context IDs remains the
    // caller's job when it grafts this subtree beside the learned DC side.
    for (slot, (property, splitval, lchild, rchild)) in [
        (0, 2, 1, roots[3]),
        (0, 1, roots[0], 2),
        (2, 0, roots[1], roots[2]),
    ]
    .into_iter()
    .enumerate()
    {
        tree[slot] = PropertyDecisionNode {
            property,
            splitval,
            lchild,
            rchild,
            ..Default::default()
        };
    }
    tree
}

/// Learn independent subtrees for CfL, strategy, QF and EPF samples in the
/// original raster. The strategy and QF rows keep their cross-row predictors.
pub(in crate::vardct) fn learn(
    samples: &TreeSamples,
    params: &mut TreeLearningParams,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Tree> {
    let bytes = samples.heap_bytes().total() as u64 + samples.num_samples as u64 * 8;
    let _memory = MemoryBudget::reserve_opt(budget, bytes)?;
    let mut indices: [Vec<u32>; 4] = Default::default();
    for sample in 0..samples.num_samples {
        if sample % 1024 == 0 {
            check_stop(stop)?;
        }
        let channel = samples.property_at(0, sample);
        let row = samples.property_at(2, sample);
        indices[part(channel, row)].push(sample as u32);
    }
    let mut results = [const { Vec::new() }; 4];
    for ((result, rows), leaves) in results.iter_mut().zip(&indices).zip(MAX_LEAVES) {
        if rows.len() < MIN_SAMPLES {
            result.push(PropertyDecisionNode::default());
            continue;
        }
        let mut subset = samples.copy_rows(rows);
        let limit = params.max_nodes;
        params.max_nodes = limit.min(2 * leaves - 1);
        let learned = compute_best_tree_with_budget(&mut subset, params, budget, stop);
        params.max_nodes = limit;
        *result = learned?;
    }
    Ok(join(results))
}

#[cfg(test)]
#[test]
fn separate_metadata_rows_follow_the_decoded_tree() {
    use crate::modular::channel::{Channel, ModularImage};
    use crate::modular::predictor::{Predictor, WeightedPredictorParams};
    use crate::modular::tree::validate_tree_djxl;
    use crate::modular::tree_learn::{
        WpCacheMode, collect_residuals_with_tree_offset_with_budget_wp,
    };

    let pixels = |w, h, v| Channel::from_vec(vec![v; w * h], w, h).unwrap();
    let mut info = pixels(3, 2, 15);
    info.row_mut(1).fill(16);
    let image = ModularImage {
        channels: vec![pixels(1, 2, 14), pixels(1, 2, 14), info, pixels(6, 2, 17)],
        bit_depth: 16,
        is_grayscale: false,
        has_alpha: false,
    };
    let tree = join(core::array::from_fn(|i| {
        vec![PropertyDecisionNode {
            context_id: i as u32,
            predictor: Predictor::Zero,
            predictor_offset: 14 + i as i32,
            ..Default::default()
        }]
    }));
    validate_tree_djxl(&tree).unwrap();
    let tokens = collect_residuals_with_tree_offset_with_budget_wp(
        &image,
        &tree,
        3,
        0,
        &WeightedPredictorParams::default(),
        None,
        WpCacheMode::Off,
        None,
    )
    .unwrap();
    let expected = [0; 4]
        .into_iter()
        .chain([1; 3])
        .chain([2; 3])
        .chain([3; 12]);
    assert!(tokens.iter().all(|t| t.value == 0));
    assert!(tokens.iter().map(|t| t.context()).eq(expected));
}
