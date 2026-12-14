// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fixed-grid LF coding experiments. The group owns its MA tree and entropy
//! code. The original LFGlobal tree remains available to AC metadata.

use crate::bit_writer::BitWriter;
use crate::budget::MemoryBudget;
use crate::effort::EffortProfile;
use crate::entropy_coding::{
    encode_ans::{
        build_entropy_code_ans_with_options_stop, write_entropy_code_ans, write_tokens_ans,
    },
    lz77::write_lz77_header,
};
use crate::error::Result;
use crate::modular::channel::ModularImage;
use crate::modular::encode::{write_num_transforms, write_rct_transform, write_squeeze_transform};
use crate::modular::encode_tree::write_tree;
use crate::modular::predictor::WeightedPredictorParams;
use crate::modular::rct::{RctType, forward_rct_stop};
use crate::modular::squeeze::{SqueezeParams, apply_squeeze_stop, default_squeeze_params};
use crate::modular::tree::{
    PropertyDecisionNode, Tree, assign_sequential_contexts, cap_tree_depth, count_contexts,
};
use crate::modular::tree_learn::{
    TreeLearningParams, TreeSamples, collect_residuals_with_tree_with_budget,
    compute_best_tree_with_budget, compute_gather_stride_from_profile,
    gather_samples_strided_with_budget,
};
use alloc::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Coding {
    Plain,
    Gradient,
    LumaSqueeze,
    Squeeze,
    Rct(u8),
}

impl Coding {
    const ORIGINAL: [Self; 3] = [Self::Plain, Self::LumaSqueeze, Self::Squeeze];

    // Y, X and B are already decorrelated by CfL. Include ways to retain
    // Y as the central predictor as well as permutations led by X or B.
    const RCT: [Self; 7] = [
        Self::Rct(2),
        Self::Rct(3),
        Self::Rct(6),
        Self::Rct(10),
        Self::Rct(17),
        Self::Rct(24),
        Self::Rct(31),
    ];

    fn transforms(self, image: &ModularImage) -> Vec<SqueezeParams> {
        match self {
            Self::Plain | Self::Gradient | Self::Rct(_) => Vec::new(),
            Self::LumaSqueeze => [true, false]
                .into_iter()
                .filter(|&horizontal| {
                    if horizontal {
                        image.width() > 1
                    } else {
                        image.height() > 1
                    }
                })
                .map(|horizontal| SqueezeParams {
                    horizontal,
                    in_place: false,
                    begin_c: 0,
                    num_c: 1,
                })
                .collect(),
            Self::Squeeze => default_squeeze_params(image),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Trial {
    Compare,
    Choose,
    CompareRct,
    ChooseRct,
    Force(Coding),
}

impl Trial {
    pub(super) fn from_env() -> Option<Self> {
        match std::env::var("IMAZEN_JXLRDO_LF_LOCAL").as_deref() {
            Ok("compare-v1") => Some(Self::Compare),
            Ok("choose-v1") => Some(Self::Choose),
            Ok("compare-rct-v1") => Some(Self::CompareRct),
            Ok("choose-rct-v1") => Some(Self::ChooseRct),
            Ok("force-rct6-v1") => Some(Self::Force(Coding::Rct(6))),
            Ok("force-plain-v1") => Some(Self::Force(Coding::Plain)),
            Ok("force-gradient-v1") => Some(Self::Force(Coding::Gradient)),
            Ok("force-luma-squeeze-v1") => Some(Self::Force(Coding::LumaSqueeze)),
            Ok("force-squeeze-v1") => Some(Self::Force(Coding::Squeeze)),
            _ => None,
        }
    }

    pub(super) fn candidates(self) -> impl Iterator<Item = Coding> {
        let original = matches!(self, Self::Compare | Self::Choose);
        let rct = matches!(self, Self::CompareRct | Self::ChooseRct);
        Coding::ORIGINAL
            .into_iter()
            .filter(move |_| original)
            .chain(Coding::RCT.into_iter().filter(move |_| rct))
            .chain(match self {
                Self::Force(coding) => Some(coding),
                _ => None,
            })
    }

    pub(super) fn chooses_shorter(self) -> bool {
        matches!(self, Self::Choose | Self::ChooseRct)
    }
}

pub(super) fn payload(
    mut image: ModularImage,
    group_id: u32,
    coding: Coding,
    profile: &EffortProfile,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<BitWriter>> {
    let squeeze = coding.transforms(&image);
    let rct = match coding {
        Coding::Rct(value) => Some(RctType(value)),
        _ => None,
    };
    if matches!(coding, Coding::LumaSqueeze | Coding::Squeeze) && squeeze.is_empty() {
        return Ok(None);
    }

    // Scope the research trial to small signed samples. Reversible lifting can
    // widen intermediate values even if the untransformed grids fit i16.
    if !image.channels.iter().all(small_samples) {
        return Ok(None);
    }
    if let Some(ty) = rct {
        forward_rct_stop(&mut image.channels, 0, ty, stop)?;
    }
    apply_squeeze_stop(&mut image, &squeeze, stop)?;
    if !image.channels.iter().all(small_samples) {
        return Ok(None);
    }

    let wp = WeightedPredictorParams::default();
    let total: usize = image.channels.iter().map(|c| c.width() * c.height()).sum();
    let tree = if coding == Coding::Gradient {
        // Use the same fixed Gradient tree as the decoder-speed trial but
        // keep the existing shared tree and predictors for AC metadata.
        let (dc_tree, _) = super::dc_tree_learn::build_gradient_fixed_dc_tree(total, 8);
        let mut tree: Tree = dc_tree
            .into_iter()
            .map(|node| PropertyDecisionNode {
                property: node.property,
                splitval: node.splitval,
                lchild: node.lchild,
                rchild: node.rchild,
                ..PropertyDecisionNode::default()
            })
            .collect();
        assign_sequential_contexts(&mut tree);
        tree
    } else {
        let stride = compute_gather_stride_from_profile(total, profile);
        let mut samples = TreeSamples::new();
        gather_samples_strided_with_budget(
            &mut samples,
            &image,
            group_id,
            0,
            stride,
            &wp,
            budget,
            stop,
        )?;
        let mut params = TreeLearningParams::from_profile(profile)
            .with_total_pixels(total)
            .with_pixel_fraction(samples.total_gathered_weight() as f64 / total as f64);
        params.properties.retain(|&property| property != 1);
        let mut tree = compute_best_tree_with_budget(&mut samples, &params, budget, stop)?;
        cap_tree_depth(&mut tree, crate::modular::tree::MAX_TREE_DEPTH);
        tree
    };

    let tokens =
        collect_residuals_with_tree_with_budget(&image, &tree, group_id, &wp, budget, stop)?;
    let code = build_entropy_code_ans_with_options_stop(
        &tokens,
        count_contexts(&tree) as usize,
        true,
        true,
        None,
        Some(total),
        stop,
    )?;

    let mut out = BitWriter::with_capacity(1024);
    out.write(1, 0)?; // GroupHeader.use_global_tree = false.
    out.write(1, 1)?; // Weighted predictor defaults.
    write_num_transforms(&mut out, u32::from(rct.is_some() || !squeeze.is_empty()))?;
    if let Some(ty) = rct {
        write_rct_transform(&mut out, 0, ty)?;
    }
    if !squeeze.is_empty() {
        write_squeeze_transform(&mut out, &squeeze)?;
    }
    write_tree(&mut out, &tree)?;
    write_lz77_header(None, &mut out)?;
    write_entropy_code_ans(&code, &mut out)?;
    write_tokens_ans(&tokens, &code, None, &mut out)?;
    Ok(Some(out))
}

fn small_samples(channel: &crate::modular::Channel) -> bool {
    (0..channel.height()).all(|y| channel.row(y).iter().all(|&v| (-8192..=8191).contains(&v)))
}
