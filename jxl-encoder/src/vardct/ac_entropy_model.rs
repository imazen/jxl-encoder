// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Shared training and quoting for a single-pass AC entropy model.

use alloc::vec::Vec;

use super::ac_context::{BlockCtxMap, compute_block_ctx_map};
use super::ac_strategy::AcStrategyMap;
use super::ac_trellis::AnsCostTable;
use super::bitstream::tokenize_ac_group_for_model;
use super::coeff_order::{compute_custom_orders_with_tuning, count_zero_coefficients};
use super::common::{GROUP_DIM_IN_BLOCKS, div_ceil};
use super::encoder::VarDctEncoder;
use super::transform::TransformOutput;
use super::tuning_policy::Ssim2TuneKnobs;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
};
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};

#[derive(Clone, Copy)]
pub(super) enum FirstOwnerPrediction {
    Legacy,
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    Emitted,
}

impl FirstOwnerPrediction {
    fn nonzeros(self) -> i32 {
        match self {
            Self::Legacy => 0,
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            Self::Emitted => super::bitstream::AC_GROUP_INITIAL_NONZEROS,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct FrameAc<'a> {
    pub(super) blocks: (usize, usize),
    pub(super) layout: &'a AcStrategyMap,
    pub(super) quant: &'a [u8],
    pub(super) distance: f32,
}

pub(super) struct AcEntropyModel {
    pub(super) contexts: BlockCtxMap,
    pub(super) orders: Option<Vec<Vec<Vec<u32>>>>,
    pub(super) used_orders: u32,
    pub(super) costs: AnsCostTable,
    prediction: FirstOwnerPrediction,
}

impl AcEntropyModel {
    pub(super) fn train(
        encoder: &VarDctEncoder,
        frame: FrameAc<'_>,
        seed: &TransformOutput,
        knobs: &Ssim2TuneKnobs,
        prediction: FirstOwnerPrediction,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let (xb, yb) = frame.blocks;
        let contexts = if knobs.bcm_15_ctx {
            BlockCtxMap::libjxl_default()
        } else {
            let distance = if knobs.bcm_no_dist_scale {
                1.0
            } else {
                frame.distance
            };
            compute_block_ctx_map(
                frame.quant,
                frame.layout,
                distance,
                xb,
                yb,
                encoder.resolved_improvements.block_ctx_map_15_cluster,
                encoder.profile.bcm_qf_zero_based,
            )
        };
        let (orders, used_orders) = if xb >= 5 || yb >= 5 {
            let zc = count_zero_coefficients(&seed.quant_ac, frame.layout, xb, yb, false)?;
            let (orders, used) =
                compute_custom_orders_with_tuning(&zc, false, false, false, true, Some(0.40));
            ((used != 0).then_some(orders), used)
        } else {
            (None, 0)
        };
        let tokens = token_groups(
            frame,
            seed,
            &contexts,
            orders.as_deref(),
            used_orders,
            prediction,
            stop,
        )?;
        let groups: Vec<_> = tokens.iter().map(Vec::as_slice).collect();
        let code = build_entropy_code_ans_from_token_groups_with_strategy(
            &groups,
            contexts.num_ac_contexts(),
            None,
            AnsBuildOptions {
                enhanced_clustering: encoder.profile.enhanced_clustering_vardct,
                optimize_uint_configs: encoder.profile.optimize_uint_configs_vardct,
                total_pixel_hint: None,
                ans_strategy: encoder.profile.ans_histogram_strategy_vardct,
                libjxl_params: false,
            },
        );
        Ok(Self {
            contexts,
            orders,
            used_orders,
            costs: AnsCostTable::from_ans(&code),
            prediction,
        })
    }

    pub(super) fn tokens(
        &self,
        frame: FrameAc<'_>,
        levels: &TransformOutput,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Vec<Vec<Token>>> {
        token_groups(
            frame,
            levels,
            &self.contexts,
            self.orders.as_deref(),
            self.used_orders,
            self.prediction,
            stop,
        )
    }
}

fn token_groups(
    frame: FrameAc<'_>,
    levels: &TransformOutput,
    contexts: &BlockCtxMap,
    orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    prediction: FirstOwnerPrediction,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<Vec<Token>>> {
    let (xb, yb) = frame.blocks;
    let columns = div_ceil(xb, GROUP_DIM_IN_BLOCKS);
    let groups = columns * div_ceil(yb, GROUP_DIM_IN_BLOCKS);
    crate::parallel::parallel_map(groups, |group| {
        check_stop(stop)?;
        Ok(tokenize_ac_group_for_model(
            group,
            xb,
            yb,
            columns,
            &levels.quant_ac,
            &levels.nzeros,
            &levels.raw_nzeros,
            frame.quant,
            frame.layout,
            contexts,
            orders,
            used_orders,
            prediction.nonzeros(),
        ))
    })
    .into_iter()
    .collect()
}
