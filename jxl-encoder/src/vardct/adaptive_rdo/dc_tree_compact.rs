// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use crate::modular::predictor::pack_signed;
use crate::modular::tree::{Tree, collect_tree_tokens, tree_from_wire_tokens};

pub(in crate::vardct) struct Compacted {
    pub(in crate::vardct) wire: Vec<(u32, u32)>,
    pub(in crate::vardct) context_map: Vec<u8>,
    pub(in crate::vardct) leaf_remap: Vec<u32>,
}

/// Collapse subtrees whose branches make the same prediction and use the
/// same entropy distribution. Neither the residuals nor their ANS state
/// transitions change, so the group's previously priced payload still holds.
pub(in crate::vardct) fn compact(wire: &[(u32, u32)], map: &[u8]) -> Option<Compacted> {
    let tree = tree_from_wire_tokens(wire)?;
    if tree.iter().filter(|node| node.property < 0).count() != map.len() {
        return None;
    }
    let mut summary = vec![None; tree.len()];
    let mut changed = false;
    for (i, node) in tree.iter().enumerate().rev() {
        if node.property < 0 {
            summary[i] = Some(i);
        } else if let (Some(a), Some(b)) = (summary[node.rchild], summary[node.lchild]) {
            let (left, right) = (&tree[a], &tree[b]);
            if left.predictor == right.predictor
                && left.predictor_offset == right.predictor_offset
                && left.multiplier == right.multiplier
                && map[left.context_id as usize] == map[right.context_id as usize]
            {
                summary[i] = Some(a);
                changed = true;
            }
        }
    }
    // The one-leaf encoding uses an implicit map and has its own wire path.
    if !changed || summary[0].is_some() {
        return None;
    }

    let mut context_map = Vec::with_capacity(map.len());
    let mut remapped = vec![0; tree.len()];
    let mut compacted: Tree = Vec::with_capacity(tree.len());
    let mut order = vec![0];
    while let Some(&i) = order.get(compacted.len()) {
        if let Some(leaf) = summary[i] {
            let mut node = tree[leaf].clone();
            remapped[i] = context_map.len() as u32;
            context_map.push(map[node.context_id as usize]);
            node.context_id = remapped[i];
            compacted.push(node);
        } else {
            let mut node = tree[i].clone();
            let next = order.len();
            order.extend([node.rchild, node.lchild]);
            node.rchild = next;
            node.lchild = next + 1;
            compacted.push(node);
        }
    }
    for (i, node) in tree.iter().enumerate() {
        if node.property >= 0 && summary[i].is_some() {
            remapped[node.rchild] = remapped[i];
            remapped[node.lchild] = remapped[i];
        }
    }
    let leaf_remap = tree
        .iter()
        .zip(remapped)
        .filter_map(|(node, index)| (node.property < 0).then_some(index))
        .collect();
    Some(Compacted {
        wire: to_wire(&compacted),
        context_map,
        leaf_remap,
    })
}

fn to_wire(tree: &Tree) -> Vec<(u32, u32)> {
    collect_tree_tokens(tree)
        .into_iter()
        .map(|token| {
            let value = if token.is_signed {
                pack_signed(token.value)
            } else {
                token.value as u32
            };
            (token.context as u32, value)
        })
        .collect()
}

#[cfg(test)]
#[test]
fn preserves_leaf_prediction_and_cluster_across_nested_collapses() {
    use crate::modular::tree::PropertyDecisionNode;

    let split = |prop, greater, equal| PropertyDecisionNode {
        property: prop,
        rchild: greater,
        lchild: equal,
        ..Default::default()
    };
    let leaf = || PropertyDecisionNode::default();
    let original = vec![
        split(1, 1, 2),
        split(0, 3, 4),
        leaf(),
        split(2, 5, 6),
        leaf(),
        leaf(),
        leaf(),
    ];
    let map = [4, 6, 6, 6];
    let compressed = compact(&to_wire(&original), &map).unwrap();
    assert_eq!(compressed.context_map, [6, 4]);
    assert_eq!(compressed.leaf_remap, [1, 0, 0, 0]);
    assert_eq!(
        compressed.wire,
        to_wire(&vec![split(1, 1, 2), leaf(), leaf()])
    );
    assert!(compact(&to_wire(&original), &[4, 6, 7, 8]).is_none());
}
