// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Tier-2 budget-scaled spatial RDO passes (layout, DCT64/DCT128 split-vs-merge,
//! tile QF, parallel cropped AC/DC coefficient polish, and dense adjoint polish).

#![allow(unused_variables, unused_mut)]

use alloc::vec;
use alloc::vec::Vec;
use std::sync::{Arc, Mutex, MutexGuard};

use super::super::ac_context::BlockCtxMap;
use super::super::ac_group::{collect_ac_coefficients_into, predict_from_top_and_left};
use super::super::ac_strategy::{
    AcStrategyMap, RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV1, RAW_STRATEGY_AFV2, RAW_STRATEGY_AFV3,
    RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8,
    RAW_STRATEGY_DCT8X4, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16,
    RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT64X64,
    RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128, RAW_STRATEGY_IDENTITY,
};
use super::super::ac_trellis::AnsCostTable;
use super::super::chroma_from_luma::{CflMap, ytob_ratio, ytox_ratio};
use super::super::coeff_order::get_custom_order;
use super::super::common::{
    BLOCK_DIM, DCT_BLOCK_SIZE, GROUP_DIM_IN_BLOCKS, TILE_DIM_IN_BLOCKS, div_ceil,
};
use super::super::encoder::VarDctEncoder;
use super::super::frame::DistanceParams;
use super::super::quant::quant_weights_for;
use super::super::quantize::adjust_quant_bias;
use super::super::rdo_oracle::IqaObjective;
use super::super::ssim2_adjoint::{DcEntropyModel, dc_residual_bits, gather_flat_block};
use super::super::ssim2_rdo::{Ssim2Ref, Ssim2Scratch};
use super::super::transform::{GroupTransformResult, TransformOutput};
use super::crop::{
    CropGeom, LocalCropBuffers, apply_dc_quant_pass, clone_acs, exact_custom_dequant_header_bits,
    expand_to_transforms, get_flat_coeff, local_dc_2x2_bits, local_dc_pred,
    measure_candidate_site_bits, measure_local_transform_bits, measure_site_bits,
    rebuild_entropy_models, scatter_group_into_crop, scatter_group_result, set_flat_coeff,
    site_is_closed, site_median_qf, slice_ref_crop, update_local_block_views,
};
use super::hotspot::surgical_hotspot_prune;
use super::state::{CompactQuantAc, EntropyCache, FrameState, Mode2Context};
use crate::entropy_coding::token::Token;
use crate::error::Result;

/// Stage 2.2: Exact-arbitrated 32x32 + 16x16 + rectangular transform layout loop.
pub(super) fn pass_layout(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    obj: &mut IqaObjective,
) -> Result<()> {
    let encoder = ctx.encoder;
    let width = ctx.width;
    let height = ctx.height;
    let padded_width = ctx.padded_width;
    let padded_height = ctx.padded_height;
    let xsize_blocks = ctx.xsize_blocks;
    let ysize_blocks = ctx.ysize_blocks;
    let num_blocks = ctx.num_blocks;
    let n_vis = ctx.n_vis;
    let need_s2_scalar = ctx.need_s2_scalar;
    let xyb_x = ctx.xyb_x;
    let xyb_y = ctx.xyb_y;
    let xyb_b = ctx.xyb_b;
    let knobs = &ctx.knobs.clone();
    let constraints = ctx.constraints;
    let trace = ctx.trace;
    let stop = ctx.stop;
    let patches_data = ctx.patches_data;
    let splines_data = ctx.splines_data;
    let EntropyCache {
        mut bcm,
        mut custom_orders,
        mut used_orders,
        mut ans_cost,
        mut dc_emp,
    } = state.take_entropy(ctx)?;
    let params = &mut *state.params;
    let quant_field = &mut *state.quant_field;
    let cfl_map = &mut *state.cfl_map;
    let ac_strategy = &mut *state.ac_strategy;
    let transform_out = &mut *state.transform_out;
    let epf_sharpness = &mut *state.epf_sharpness;
    let mut cur_sharp = core::mem::take(&mut state.cur_sharp);
    let mut cur_losses = core::mem::take(&mut state.cur_losses);
    let mut cur_bits = state.cur_bits;
    let mut combined_block_map = core::mem::take(&mut state.combined_block_map);
    let mut active_dc_knobs = state.active_dc_knobs;
    let dc_smooth =
        params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing);

    // -------------------------------------------------------------------
    // Stage 2.2: Exact-Arbitrated 32x32 + 16x16 Layout Loop
    // -------------------------------------------------------------------
    if obj.mode2_layout_loop && encoder.ac_strategy_enabled && encoder.force_strategy.is_none() {
        crate::error::check_stop(stop)?;
        let pre_layout_hdr_bits =
            exact_custom_dequant_header_bits(params.custom_dequant.as_deref(), ac_strategy);
        let saved_acs = clone_acs(ac_strategy, xsize_blocks, ysize_blocks);
        let saved_qf = quant_field.clone();
        let saved_qdc = transform_out.quant_dc.clone();
        let saved_qac = transform_out.quant_ac.clone();
        let saved_nz = transform_out.nzeros.clone();
        let saved_rnz = transform_out.raw_nzeros.clone();
        let saved_fdc = transform_out.float_dc.clone();
        let mut layout_wins = 0usize;

        // Pass A: 4x4-block (32x32 px) sites -> {DCT32X32, 2xDCT32X16, 2xDCT16X32, [4xDCT32X8, 4xDCT8X32], 4xDCT16X16}
        let plans_32_full: &[&[(usize, usize, u8)]] = &[
            &[(0, 0, RAW_STRATEGY_DCT32X32)],
            &[(0, 0, RAW_STRATEGY_DCT32X16), (2, 0, RAW_STRATEGY_DCT32X16)],
            &[(0, 0, RAW_STRATEGY_DCT16X32), (0, 2, RAW_STRATEGY_DCT16X32)],
            &[
                (0, 0, RAW_STRATEGY_DCT32X8),
                (1, 0, RAW_STRATEGY_DCT32X8),
                (2, 0, RAW_STRATEGY_DCT32X8),
                (3, 0, RAW_STRATEGY_DCT32X8),
            ],
            &[
                (0, 0, RAW_STRATEGY_DCT8X32),
                (0, 1, RAW_STRATEGY_DCT8X32),
                (0, 2, RAW_STRATEGY_DCT8X32),
                (0, 3, RAW_STRATEGY_DCT8X32),
            ],
            &[
                (0, 0, RAW_STRATEGY_DCT16X16),
                (2, 0, RAW_STRATEGY_DCT16X16),
                (0, 2, RAW_STRATEGY_DCT16X16),
                (2, 2, RAW_STRATEGY_DCT16X16),
            ],
        ];
        let plans_32_nostrip: &[&[(usize, usize, u8)]] = &[
            &[(0, 0, RAW_STRATEGY_DCT32X32)],
            &[(0, 0, RAW_STRATEGY_DCT32X16), (2, 0, RAW_STRATEGY_DCT32X16)],
            &[(0, 0, RAW_STRATEGY_DCT16X32), (0, 2, RAW_STRATEGY_DCT16X32)],
            &[
                (0, 0, RAW_STRATEGY_DCT16X16),
                (2, 0, RAW_STRATEGY_DCT16X16),
                (0, 2, RAW_STRATEGY_DCT16X16),
                (2, 2, RAW_STRATEGY_DCT16X16),
            ],
        ];
        let plans_32 = if constraints.allow_dct32x8 {
            plans_32_full
        } else {
            plans_32_nostrip
        };
        for &(ph_x, ph_y) in &[(0usize, 0usize), (2, 0), (0, 2), (2, 2)] {
            layout_wins += mode2_layout_pass(
                encoder,
                obj,
                ctx.linear_rgb,
                width,
                height,
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp,
                cur_bits,
                4,
                4,
                ph_x,
                ph_y,
                plans_32,
                need_s2_scalar,
                dc_smooth,
                ctx.overlay_xyb.as_ref(),
            );
        }

        // Pass A_rect: 2x4 (DCT32X16 <-> 2xDCT16X16 / 2xDCT32X8 / 4xDCT8X16) and
        // 4x2 (DCT16X32 <-> 2xDCT16X16 / 2xDCT8X32 / 4xDCT16X8) catches shifted/straddling
        // rectangular 32x16/16x32 blocks AND unlocks fine 8x32/32x8/8x16/16x8 splits!
        let plans_2x4_full: &[&[(usize, usize, u8)]] = &[
            &[(0, 0, RAW_STRATEGY_DCT32X16)],
            &[(0, 0, RAW_STRATEGY_DCT16X16), (0, 2, RAW_STRATEGY_DCT16X16)],
            &[(0, 0, RAW_STRATEGY_DCT32X8), (1, 0, RAW_STRATEGY_DCT32X8)],
            &[
                (0, 0, RAW_STRATEGY_DCT8X16),
                (0, 1, RAW_STRATEGY_DCT8X16),
                (0, 2, RAW_STRATEGY_DCT8X16),
                (0, 3, RAW_STRATEGY_DCT8X16),
            ],
        ];
        let plans_2x4_nostrip: &[&[(usize, usize, u8)]] = &[
            &[(0, 0, RAW_STRATEGY_DCT32X16)],
            &[(0, 0, RAW_STRATEGY_DCT16X16), (0, 2, RAW_STRATEGY_DCT16X16)],
            &[
                (0, 0, RAW_STRATEGY_DCT8X16),
                (0, 1, RAW_STRATEGY_DCT8X16),
                (0, 2, RAW_STRATEGY_DCT8X16),
                (0, 3, RAW_STRATEGY_DCT8X16),
            ],
        ];
        let plans_2x4 = if constraints.allow_dct32x8 {
            plans_2x4_full
        } else {
            plans_2x4_nostrip
        };
        for &(ph_x, ph_y) in &[(0usize, 0usize), (0, 2), (1, 0), (1, 2)] {
            layout_wins += mode2_layout_pass(
                encoder,
                obj,
                ctx.linear_rgb,
                width,
                height,
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp,
                cur_bits,
                2,
                4,
                ph_x,
                ph_y,
                plans_2x4,
                need_s2_scalar,
                dc_smooth,
                ctx.overlay_xyb.as_ref(),
            );
        }
        let plans_4x2_full: &[&[(usize, usize, u8)]] = &[
            &[(0, 0, RAW_STRATEGY_DCT16X32)],
            &[(0, 0, RAW_STRATEGY_DCT16X16), (2, 0, RAW_STRATEGY_DCT16X16)],
            &[(0, 0, RAW_STRATEGY_DCT8X32), (0, 1, RAW_STRATEGY_DCT8X32)],
            &[
                (0, 0, RAW_STRATEGY_DCT16X8),
                (1, 0, RAW_STRATEGY_DCT16X8),
                (2, 0, RAW_STRATEGY_DCT16X8),
                (3, 0, RAW_STRATEGY_DCT16X8),
            ],
        ];
        let plans_4x2_nostrip: &[&[(usize, usize, u8)]] = &[
            &[(0, 0, RAW_STRATEGY_DCT16X32)],
            &[(0, 0, RAW_STRATEGY_DCT16X16), (2, 0, RAW_STRATEGY_DCT16X16)],
            &[
                (0, 0, RAW_STRATEGY_DCT16X8),
                (1, 0, RAW_STRATEGY_DCT16X8),
                (2, 0, RAW_STRATEGY_DCT16X8),
                (3, 0, RAW_STRATEGY_DCT16X8),
            ],
        ];
        let plans_4x2 = if constraints.allow_dct32x8 {
            plans_4x2_full
        } else {
            plans_4x2_nostrip
        };
        for &(ph_x, ph_y) in &[(0usize, 0usize), (2, 0), (0, 1), (2, 1)] {
            layout_wins += mode2_layout_pass(
                encoder,
                obj,
                ctx.linear_rgb,
                width,
                height,
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp,
                cur_bits,
                4,
                2,
                ph_x,
                ph_y,
                plans_4x2,
                need_s2_scalar,
                dc_smooth,
                ctx.overlay_xyb.as_ref(),
            );
        }

        // Pass B: 2x2-block (16x16 px) sites across aligned + shifted phases
        // (DCT16X8 = 1w x 2h, DCT8X16 = 2w x 1h)
        let plans_16: &[&[(usize, usize, u8)]] = &[
            &[
                (0, 0, RAW_STRATEGY_DCT8),
                (1, 0, RAW_STRATEGY_DCT8),
                (0, 1, RAW_STRATEGY_DCT8),
                (1, 1, RAW_STRATEGY_DCT8),
            ],
            &[(0, 0, RAW_STRATEGY_DCT16X16)],
            &[(0, 0, RAW_STRATEGY_DCT16X8), (1, 0, RAW_STRATEGY_DCT16X8)],
            &[(0, 0, RAW_STRATEGY_DCT8X16), (0, 1, RAW_STRATEGY_DCT8X16)],
        ];
        for &(ph_x, ph_y) in &[(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
            layout_wins += mode2_layout_pass(
                encoder,
                obj,
                ctx.linear_rgb,
                width,
                height,
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp,
                cur_bits,
                2,
                2,
                ph_x,
                ph_y,
                plans_16,
                need_s2_scalar,
                dc_smooth,
                ctx.overlay_xyb.as_ref(),
            );
        }

        // Pass A2: Isolated 4x1 (DCT8X32) horizontal & 1x4 (DCT32X8) vertical strip merges
        // along edges/borders across all 4 alignment phases.
        if constraints.allow_dct32x8 {
            let plans_8x32: &[&[(usize, usize, u8)]] = &[
                &[(0, 0, RAW_STRATEGY_DCT8X32)],
                &[(0, 0, RAW_STRATEGY_DCT8X16), (2, 0, RAW_STRATEGY_DCT8X16)],
                &[
                    (0, 0, RAW_STRATEGY_DCT8),
                    (1, 0, RAW_STRATEGY_DCT8),
                    (2, 0, RAW_STRATEGY_DCT8),
                    (3, 0, RAW_STRATEGY_DCT8),
                ],
            ];
            for &ph_x in &[0usize, 1, 2, 3] {
                layout_wins += mode2_layout_pass(
                    encoder,
                    obj,
                    ctx.linear_rgb,
                    width,
                    height,
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    params,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    transform_out,
                    &cur_sharp,
                    &bcm,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                    &dc_emp,
                    cur_bits,
                    4,
                    1,
                    ph_x,
                    0,
                    plans_8x32,
                    need_s2_scalar,
                    dc_smooth,
                    ctx.overlay_xyb.as_ref(),
                );
            }
            let plans_32x8: &[&[(usize, usize, u8)]] = &[
                &[(0, 0, RAW_STRATEGY_DCT32X8)],
                &[(0, 0, RAW_STRATEGY_DCT16X8), (0, 2, RAW_STRATEGY_DCT16X8)],
                &[
                    (0, 0, RAW_STRATEGY_DCT8),
                    (0, 1, RAW_STRATEGY_DCT8),
                    (0, 2, RAW_STRATEGY_DCT8),
                    (0, 3, RAW_STRATEGY_DCT8),
                ],
            ];
            for &ph_y in &[0usize, 1, 2, 3] {
                layout_wins += mode2_layout_pass(
                    encoder,
                    obj,
                    ctx.linear_rgb,
                    width,
                    height,
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    params,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    transform_out,
                    &cur_sharp,
                    &bcm,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                    &dc_emp,
                    cur_bits,
                    1,
                    4,
                    0,
                    ph_y,
                    plans_32x8,
                    need_s2_scalar,
                    dc_smooth,
                    ctx.overlay_xyb.as_ref(),
                );
            }
        }

        // Pass C: High-error 1x1-block sharp-edge sub-8x8 transform race
        // ({DCT8, DCT4X8, DCT8X4, DCT4X4, DCT2X2, IDENTITY/Hornuss, AFV0..3}).
        if constraints.allow_sub8x8 {
            layout_wins += mode2_sub8x8_pass(
                encoder,
                obj,
                ctx.linear_rgb,
                width,
                height,
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &combined_block_map,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp,
                cur_bits,
                need_s2_scalar,
                dc_smooth,
                ctx.overlay_xyb.as_ref(),
            );
        }

        if layout_wins > 0 {
            apply_dc_quant_pass(
                encoder,
                params,
                transform_out,
                xsize_blocks,
                ysize_blocks,
                &active_dc_knobs,
            );
            let (nbcm, nco, nuo, nac, ndc) = rebuild_entropy_models(
                encoder,
                transform_out,
                ac_strategy,
                quant_field,
                params,
                xsize_blocks,
                ysize_blocks,
                knobs,
            )?;
            bcm = nbcm;
            custom_orders = nco;
            used_orders = nuo;
            ans_cost = nac;
            dc_emp = ndc;
            let (nl, nb) = ctx.eval_full(
                obj,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp,
                false,
                &mut combined_block_map,
            )?;
            let post_layout_hdr_bits =
                exact_custom_dequant_header_bits(params.custom_dequant.as_deref(), ac_strategy);
            let eff_nb = (nb + (post_layout_hdr_bits - pre_layout_hdr_bits)).max(1.0);
            let dr = 100.0 * (eff_nb / cur_bits.max(1.0)).ln();
            let base_dec = ctx.estimate_decode_cost(params, &saved_acs, epf_sharpness.is_some());
            let cand_dec = ctx.estimate_decode_cost(params, ac_strategy, epf_sharpness.is_some());
            let (ok, net) = obj.eval_move_with_decode(&cur_losses, &nl, dr, base_dec, cand_dec);
            let mut eval_cb = |o: &mut IqaObjective,
                               p: &DistanceParams,
                               qf: &[u8],
                               cfl: &CflMap,
                               acs: &AcStrategyMap,
                               to: &TransformOutput,
                               sh: &[u8],
                               b: &BlockCtxMap,
                               co: Option<&[Vec<Vec<u32>>]>,
                               uo: u32,
                               ac: &AnsCostTable,
                               de: &DcEntropyModel,
                               cm: bool,
                               bm: &mut [f32]| {
                ctx.eval_full(o, p, qf, cfl, acs, to, sh, b, co, uo, ac, de, cm, bm)
            };
            let (ok, nl, nb, dr, net, rolled_back, total_comps) = surgical_hotspot_prune(
                encoder,
                obj,
                params,
                cfl_map,
                &cur_sharp,
                patches_data,
                splines_data,
                knobs,
                &active_dc_knobs,
                width,
                height,
                padded_width,
                padded_height,
                xsize_blocks,
                ysize_blocks,
                &saved_acs,
                &saved_qf,
                &saved_qdc,
                &saved_qac,
                &saved_nz,
                &saved_rnz,
                &saved_fdc,
                ac_strategy,
                quant_field,
                transform_out,
                &mut bcm,
                &mut custom_orders,
                &mut used_orders,
                &mut ans_cost,
                &mut dc_emp,
                &mut combined_block_map,
                &cur_losses,
                cur_bits,
                pre_layout_hdr_bits,
                nl,
                nb,
                dr,
                ok,
                net,
                &mut eval_cb,
            )?;
            if trace {
                if rolled_back > 0 {
                    std::eprintln!(
                        "  [M2:layout] wins={layout_wins} pruned={rolled_back}/{total_comps} dr={dr:+.2}% net={net:+.2}% {}",
                        if ok { "ACCEPT" } else { "REVERT" }
                    );
                } else {
                    std::eprintln!(
                        "  [M2:layout] wins={layout_wins} dr={dr:+.2}% net={net:+.2}% {}",
                        if ok { "ACCEPT" } else { "REVERT" }
                    );
                }
            }
            if ok {
                cur_losses = nl;
                cur_bits = nb;
            } else {
                *ac_strategy = saved_acs;
                *quant_field = saved_qf;
                transform_out.quant_dc = saved_qdc;
                transform_out.quant_ac = saved_qac;
                transform_out.nzeros = saved_nz;
                transform_out.raw_nzeros = saved_rnz;
                transform_out.float_dc = saved_fdc;
                let (nbcm, nco, nuo, nac, ndc) = rebuild_entropy_models(
                    encoder,
                    transform_out,
                    ac_strategy,
                    quant_field,
                    params,
                    xsize_blocks,
                    ysize_blocks,
                    knobs,
                )?;
                bcm = nbcm;
                custom_orders = nco;
                used_orders = nuo;
                ans_cost = nac;
                dc_emp = ndc;
            }
        }
    }

    state.cur_sharp = cur_sharp;
    state.cur_losses = cur_losses;
    state.cur_bits = cur_bits;
    state.combined_block_map = combined_block_map;
    state.active_dc_knobs = active_dc_knobs;
    state.put_entropy(EntropyCache {
        bcm,
        custom_orders,
        used_orders,
        ans_cost,
        dc_emp,
    });
    state.recompute_decode_cost(ctx);
    Ok(())
}

/// Stage 2.1: Exact-arbitrated DCT64 + DCT128 joint split-vs-merge.
pub(super) fn pass_large_dct(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    obj: &mut IqaObjective,
) -> Result<()> {
    let encoder = ctx.encoder;
    let width = ctx.width;
    let height = ctx.height;
    let padded_width = ctx.padded_width;
    let padded_height = ctx.padded_height;
    let xsize_blocks = ctx.xsize_blocks;
    let ysize_blocks = ctx.ysize_blocks;
    let num_blocks = ctx.num_blocks;
    let n_vis = ctx.n_vis;
    let need_s2_scalar = ctx.need_s2_scalar;
    let xyb_x = ctx.xyb_x;
    let xyb_y = ctx.xyb_y;
    let xyb_b = ctx.xyb_b;
    let knobs = &ctx.knobs.clone();
    let constraints = ctx.constraints;
    let trace = ctx.trace;
    let stop = ctx.stop;
    let patches_data = ctx.patches_data;
    let splines_data = ctx.splines_data;
    let EntropyCache {
        mut bcm,
        mut custom_orders,
        mut used_orders,
        mut ans_cost,
        mut dc_emp,
    } = state.take_entropy(ctx)?;
    let params = &mut *state.params;
    let quant_field = &mut *state.quant_field;
    let cfl_map = &mut *state.cfl_map;
    let ac_strategy = &mut *state.ac_strategy;
    let transform_out = &mut *state.transform_out;
    let epf_sharpness = &mut *state.epf_sharpness;
    let mut cur_sharp = core::mem::take(&mut state.cur_sharp);
    let mut cur_losses = core::mem::take(&mut state.cur_losses);
    let mut cur_bits = state.cur_bits;
    let mut combined_block_map = core::mem::take(&mut state.combined_block_map);
    let mut active_dc_knobs = state.active_dc_knobs;
    let dc_smooth =
        params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing);
    // -------------------------------------------------------------------
    // Stage 2.1: Exact-Arbitrated DCT64 + DCT128 Joint Split-vs-Merge
    //            (Aligned + Shifted Half-Phases, Apples-to-Apples Un-Trellised
    //             SIMD AC + Local DC Pricing + Cold-Context Fallback)
    // -------------------------------------------------------------------
    if obj.mode2_dct128_loop
        && encoder.ac_strategy_enabled
        && encoder.force_strategy.is_none()
        && (constraints.allow_dct64 || constraints.allow_dct128)
        && xsize_blocks >= 8
        && ysize_blocks >= 8
        && (cur_bits / n_vis.max(1) as f64) <= 3.5
    {
        crate::error::check_stop(stop)?;

        let s21_x_qm_mul = super::super::tuning_policy::qm_scale_mul(params.x_qm_scale);
        let s21_b_qm_mul = super::super::tuning_policy::qm_scale_mul(params.b_qm_scale);
        let s21_qm_muls = [s21_x_qm_mul, 1.0f32, s21_b_qm_mul];
        let s21_strict_dct = encoder.profile.dct_pass_order_libjxl;
        let s21_strict_qm = encoder.profile.quant_weights_libjxl;
        let s21_custom_dq = params.custom_dequant.as_deref();

        // Helper: build empirical QF residual bit LUT + per-block-ctx counts once per substage.
        let build_s21_priors = |acs: &AcStrategyMap,
                                qf: &[u8],
                                bcm_cur: &BlockCtxMap|
         -> ([f64; 64], f64, Vec<usize>) {
            let mut hist = [0u32; 64];
            let mut n_xf = 0usize;
            let mut prev_q = 0i32;
            let mut bctx_counts = vec![0usize; bcm_cur.num_ctxs];
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    if !acs.is_first(bx, by) {
                        continue;
                    }
                    n_xf += 1;
                    let q = qf[by * xsize_blocks + bx] as i32;
                    let pred = if by == 0 && bx == 0 {
                        q
                    } else if by == 0 {
                        prev_q
                    } else if bx == 0 {
                        qf[(by - 1) * xsize_blocks + bx] as i32
                    } else {
                        let w = prev_q;
                        let n = qf[(by - 1) * xsize_blocks + bx] as i32;
                        let nw = qf[(by - 1) * xsize_blocks + (bx - 1)] as i32;
                        (w + n - nw).clamp(w.min(n), w.max(n))
                    };
                    let u = super::super::common::pack_signed(q - pred) as usize;
                    if u < 64 {
                        hist[u] += 1;
                    }
                    prev_q = q;
                    let scode = acs.strategy_code(bx, by);
                    let qv = q as u32;
                    for c in 0..3 {
                        let b = bcm_cur.block_context(c, scode, qv);
                        if b < bctx_counts.len() {
                            bctx_counts[b] += 1;
                        }
                    }
                }
            }
            let tot = n_xf.max(1) as f64;
            let unseen = (tot / 0.5).log2();
            let mut lut = [unseen; 64];
            for (u, &cnt) in hist.iter().enumerate() {
                if cnt > 0 {
                    lut[u] = (tot / cnt as f64).log2();
                }
            }
            (lut, unseen, bctx_counts)
        };

        let qf_res_cost = |lut: &[f64; 64], unseen: f64, diff: i32| -> f64 {
            let u = super::super::common::pack_signed(diff) as usize;
            if u < 64 {
                lut[u].min(dc_residual_bits(diff))
            } else {
                unseen.min(dc_residual_bits(diff))
            }
        };

        let resolve_bctx = |bcm_cur: &BlockCtxMap,
                            bctx_counts: &[usize],
                            c: usize,
                            strategy_code: u8,
                            qf_val: u32|
         -> usize {
            let mut b = bcm_cur.block_context(c, strategy_code, qf_val);
            if bctx_counts.get(b).copied().unwrap_or(0) < 8 {
                for &fb_raw in &[
                    RAW_STRATEGY_DCT64X64,
                    RAW_STRATEGY_DCT32X32,
                    RAW_STRATEGY_DCT16X16,
                    RAW_STRATEGY_DCT8,
                ] {
                    let fb_code = super::super::ac_strategy::STRATEGY_CODE_LUT[fb_raw as usize];
                    let fb = bcm_cur.block_context(c, fb_code, qf_val);
                    if bctx_counts.get(fb).copied().unwrap_or(0) >= 8 {
                        b = fb;
                        break;
                    }
                }
            }
            b
        };

        // Measure current site bits with exact empirical QF LUT, cold-context fallback,
        // and true frame neighbor `predicted_nz`.
        let measure_cur_s21_bits = |acs: &AcStrategyMap,
                                    qf: &[u8],
                                    tout: &TransformOutput,
                                    sx: usize,
                                    sy: usize,
                                    sw: usize,
                                    sh: usize,
                                    bcm_cur: &BlockCtxMap,
                                    bctx_counts: &[usize],
                                    co: Option<&[Vec<Vec<u32>>]>,
                                    uo: u32,
                                    ac_tbl: &AnsCostTable,
                                    dc_m: &DcEntropyModel,
                                    qf_lut: &[f64; 64],
                                    qf_unseen: f64|
         -> f64 {
            let mut toks = Vec::with_capacity(512);
            let mut full_block = vec![0i32; 16384];
            let mut ac_bits = 0.0f64;
            let mut n_xforms = 0usize;
            let mut qf_bits = 0.0f64;
            let start_bx = (sx / GROUP_DIM_IN_BLOCKS) * GROUP_DIM_IN_BLOCKS;
            let start_by = (sy / GROUP_DIM_IN_BLOCKS) * GROUP_DIM_IN_BLOCKS;
            let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
            for by in sy..(sy + sh) {
                for bx in sx..(sx + sw) {
                    if !acs.is_first(bx, by) {
                        continue;
                    }
                    n_xforms += 1;
                    let covered_x = acs.covered_blocks_x(bx, by);
                    let covered_y = acs.covered_blocks_y(bx, by);
                    let cb = covered_x * covered_y;
                    let size = cb * DCT_BLOCK_SIZE;
                    let raw = acs.raw_strategy(bx, by);
                    let scode = acs.strategy_code(bx, by);
                    let qv = qf[by * xsize_blocks + bx] as u32;
                    let (cx, cy) = if covered_y > covered_x {
                        (covered_y, covered_x)
                    } else {
                        (covered_x, covered_y)
                    };
                    let transpose = covered_y > covered_x;
                    let local_bx = bx - start_bx;
                    toks.clear();
                    for &c in &[1usize, 0, 2] {
                        let cord = co.and_then(|o| get_custom_order(o, uo, scode, c));
                        let bctx = resolve_bctx(bcm_cur, bctx_counts, c, scode, qv);
                        let fb: &[i32] = if cb == 1 {
                            &tout.quant_ac[c][by][bx]
                        } else {
                            gather_flat_block(
                                &tout.quant_ac[c],
                                bx,
                                by,
                                cx,
                                cy,
                                transpose,
                                &mut full_block,
                            );
                            &full_block[..size]
                        };
                        let nz = tout.raw_nzeros[c][by][bx];
                        let row_top = if by > start_by {
                            Some(&tout.nzeros[c][by - 1][start_bx..end_bx])
                        } else {
                            None
                        };
                        let row_cur = &tout.nzeros[c][by][start_bx..end_bx];
                        let pnz = predict_from_top_and_left(row_top, row_cur, local_bx, 0);
                        collect_ac_coefficients_into(
                            &mut toks,
                            fb,
                            raw,
                            nz,
                            pnz,
                            bctx,
                            bcm_cur.num_ctxs,
                            cord,
                        );
                    }
                    for t in &toks {
                        ac_bits += ac_tbl.token_bits(t.context() as usize, t.value) as f64;
                    }
                    let q = qv as i32;
                    let pred = if bx > 0 && by > 0 {
                        let w = qf[by * xsize_blocks + (bx - 1)] as i32;
                        let n = qf[(by - 1) * xsize_blocks + bx] as i32;
                        let nw = qf[(by - 1) * xsize_blocks + (bx - 1)] as i32;
                        (w + n - nw).clamp(w.min(n), w.max(n))
                    } else if bx > 0 {
                        qf[by * xsize_blocks + (bx - 1)] as i32
                    } else if by > 0 {
                        qf[(by - 1) * xsize_blocks + bx] as i32
                    } else {
                        q
                    };
                    qf_bits += qf_res_cost(qf_lut, qf_unseen, q - pred);
                }
            }
            let dx1 = (sx + sw + 1).min(xsize_blocks);
            let dy1 = (sy + sh + 1).min(ysize_blocks);
            let mut dc_bits = 0.0f64;
            for c in 0..3 {
                let plane = &tout.quant_dc[c];
                for by in sy..dy1 {
                    for bx in sx..dx1 {
                        let pred = if bx == 0 && by == 0 {
                            0
                        } else if by == 0 {
                            plane[by][bx - 1]
                        } else if bx == 0 {
                            plane[by - 1][bx]
                        } else {
                            let w = plane[by][bx - 1];
                            let n = plane[by - 1][bx];
                            let nw = plane[by - 1][bx - 1];
                            (w + n - nw).clamp(w.min(n), w.max(n))
                        };
                        dc_bits += dc_m.bits(c, plane[by][bx] - pred);
                    }
                }
            }
            ac_bits + 0.75 * dc_bits + qf_bits + 2.4 * n_xforms as f64
        };

        // Run a joint split-vs-merge pass for a list of `(sw, sh, phases, plans)` where each
        // plan is a slice of `(dx, dy, raw_strategy)` covering `[0..sw, 0..sh]`.
        type S21Plan = &'static [(usize, usize, u8)];
        let mut run_s21_substage = |label: &str,
                                    stages: &[(usize, usize, &[(usize, usize)], &[S21Plan])],
                                    obj: &mut IqaObjective,
                                    ac_strategy: &mut AcStrategyMap,
                                    quant_field: &mut Vec<u8>,
                                    transform_out: &mut TransformOutput,
                                    bcm: &mut BlockCtxMap,
                                    custom_orders: &mut Option<Vec<Vec<Vec<u32>>>>,
                                    used_orders: &mut u32,
                                    ans_cost: &mut AnsCostTable,
                                    dc_emp: &mut DcEntropyModel,
                                    cur_losses: &mut Vec<f64>,
                                    cur_bits: &mut f64,
                                    combined_block_map: &mut [f32]|
         -> Result<()> {
            let saved_acs = clone_acs(ac_strategy, xsize_blocks, ysize_blocks);
            let saved_qf = quant_field.clone();
            let saved_qdc = transform_out.quant_dc.clone();
            let saved_qac = transform_out.quant_ac.clone();
            let saved_nz = transform_out.nzeros.clone();
            let saved_rnz = transform_out.raw_nzeros.clone();
            let saved_fdc = transform_out.float_dc.clone();
            let pre_cdt_hdr_bits =
                exact_custom_dequant_header_bits(params.custom_dequant.as_deref(), ac_strategy);

            let (qf_lut, qf_unseen, bctx_counts) = build_s21_priors(ac_strategy, quant_field, bcm);
            let mut substage_wins = 0usize;

            for &(sw, sh, phases, plans) in stages {
                if xsize_blocks < sw || ysize_blocks < sh {
                    continue;
                }
                for &(ph_x, ph_y) in phases {
                    if xsize_blocks < ph_x + sw || ysize_blocks < ph_y + sh {
                        continue;
                    }
                    let mut sites: Vec<(usize, usize)> = Vec::new();
                    let mut sy = ph_y;
                    while sy + sh <= ysize_blocks {
                        let mut sx = ph_x;
                        while sx + sw <= xsize_blocks {
                            if site_is_closed(ac_strategy, sx, sy, sw, sh) {
                                sites.push((sx, sy));
                            }
                            sx += sw;
                        }
                        sy += sh;
                    }
                    if sites.is_empty() {
                        continue;
                    }
                    let obj_ro: &IqaObjective = obj;
                    let frame_bits = (*cur_bits).max(1.0);
                    let acs_ro: &AcStrategyMap = ac_strategy;
                    let qf_ro: &[u8] = quant_field;
                    let tout_ro: &TransformOutput = transform_out;
                    let bcm_ro: &BlockCtxMap = bcm;
                    let co_ro = custom_orders.as_deref();
                    let uo_ro = *used_orders;
                    let ac_tbl_ro: &AnsCostTable = ans_cost;
                    let dc_m_ro: &DcEntropyModel = dc_emp;

                    type SiteWin = (
                        usize,
                        usize,
                        Vec<(usize, usize, u8, u8)>,
                        GroupTransformResult,
                    );
                    let max_par_crops = obj_ro.memory_budget.effective_crop_parallelism(
                        32 * 1024 * 1024,
                        crate::parallel::effective_threads(),
                    );
                    let results: Vec<Option<SiteWin>> = crate::parallel::parallel_map_bounded(
                        sites.len(),
                        max_par_crops,
                        |idx| {
                            let (sx, sy) = sites[idx];
                            let geom = CropGeom::from_site(
                                acs_ro,
                                sx,
                                sy,
                                sw,
                                sh,
                                2,
                                xsize_blocks,
                                ysize_blocks,
                                width,
                                height,
                            );
                            let (ref_planes, ref_inter) =
                                slice_ref_crop(ctx.linear_rgb, width, geom);
                            let area_share = geom.area_share(width, height);
                            let mut crop_obj = obj_ro.prepare_crop_evaluator(
                                [&ref_planes[0], &ref_planes[1], &ref_planes[2]],
                                geom.pw,
                                geom.ph,
                                area_share,
                            );
                            let crop_s2_ref = if need_s2_scalar {
                                Ssim2Ref::new_interleaved(
                                    &ref_inter,
                                    geom.pw,
                                    geom.ph,
                                    encoder.intensity_target,
                                )
                            } else {
                                None
                            };
                            let mut crop_s2_sc = crop_s2_ref
                                .as_ref()
                                .map(|_| Ssim2Scratch::new(geom.pw, geom.ph));

                            let mut crop = LocalCropBuffers::from_frame(
                                geom,
                                acs_ro,
                                qf_ro,
                                &cur_sharp,
                                cfl_map,
                                tout_ro,
                                xsize_blocks,
                            );
                            // Rebuild `crop.sub_acs` via `set_crop_local` so DCT128* /
                            // shifted DCT64* transforms in the halo or site are never
                            // silently dropped by `AcStrategyMap::set`'s local % 32 check.
                            let cbw = geom.bw();
                            let cbh = geom.bh();
                            crop.sub_acs = AcStrategyMap::new_dct8(cbw, cbh);
                            for ly in 0..cbh {
                                let by = geom.cby0 + ly;
                                for lx in 0..cbw {
                                    let bx = geom.cbx0 + lx;
                                    if acs_ro.is_first(bx, by) {
                                        crop.sub_acs.set_crop_local(
                                            lx,
                                            ly,
                                            acs_ro.raw_strategy(bx, by),
                                        );
                                    }
                                }
                            }
                            let pad_w = crop
                                .reconstruct_linear(
                                    encoder,
                                    params,
                                    dc_smooth,
                                    ctx.overlay_xyb.as_ref(),
                                    padded_width,
                                )
                                .ok()?;
                            let cur_sc = crop.score_with(
                                pad_w,
                                crop_s2_ref.as_ref(),
                                &mut crop_s2_sc,
                                &mut crop_obj,
                            );
                            let cur_site_bits = measure_cur_s21_bits(
                                acs_ro,
                                qf_ro,
                                tout_ro,
                                sx,
                                sy,
                                sw,
                                sh,
                                bcm_ro,
                                &bctx_counts,
                                co_ro,
                                uo_ro,
                                ac_tbl_ro,
                                dc_m_ro,
                                &qf_lut,
                                qf_unseen,
                            );

                            let ox = sx - geom.cbx0;
                            let oy = sy - geom.cby0;
                            let bw = geom.bw();
                            let grp_bx0 = (sx / GROUP_DIM_IN_BLOCKS) * GROUP_DIM_IN_BLOCKS;
                            let grp_by0 = (sy / GROUP_DIM_IN_BLOCKS) * GROUP_DIM_IN_BLOCKS;

                            // Reusable per-site scratch buffers (no full-frame clones!).
                            let mut dct_buf: [Vec<f32>; 3] =
                                core::array::from_fn(|_| vec![0.0f32; 16384]);
                            let mut flat_q = vec![0i32; 16384];
                            let mut toks: Vec<Token> = Vec::with_capacity(512);
                            let channels = [xyb_x, xyb_y, xyb_b];

                            let mut best_net = 0.0f64;
                            let mut best_win: Option<(
                                Vec<(usize, usize, u8, u8)>,
                                GroupTransformResult,
                            )> = None;

                            // Build concrete candidate `(dx, dy, raw_strategy, qf)` lists.
                            for &plan in plans {
                                // Skip if current layout already matches this plan.
                                let already_matches = plan.iter().all(|&(dx, dy, st)| {
                                    acs_ro.is_first(sx + dx, sy + dy)
                                        && acs_ro.raw_strategy(sx + dx, sy + dy) == st
                                });
                                if already_matches {
                                    continue;
                                }
                                // For single-transform plans test `med_q`, plus `max_q` only
                                // when the site has high QF spread (`max_q >= med_q + 2`);
                                // for multi-transform split plans use per-subblock median QF.
                                let qf_variants: Vec<Vec<(usize, usize, u8, u8)>> = if plan.len()
                                    == 1
                                {
                                    let (dx, dy, st) = plan[0];
                                    let mq = site_median_qf(qf_ro, sx, sy, sw, sh, xsize_blocks);
                                    let mut max_q = mq;
                                    for ly in 0..sh {
                                        let row = (sy + ly) * xsize_blocks + sx;
                                        for lx in 0..sw {
                                            max_q = max_q.max(qf_ro[row + lx]);
                                        }
                                    }
                                    let mut qs = vec![vec![(dx, dy, st, mq)]];
                                    if max_q >= mq.saturating_add(2) {
                                        qs.push(vec![(dx, dy, st, max_q)]);
                                    }
                                    qs
                                } else {
                                    let items: Vec<(usize, usize, u8, u8)> = plan
                                        .iter()
                                        .map(|&(dx, dy, st)| {
                                            let tcx =
                                                super::super::ac_strategy::COVERED_X[st as usize];
                                            let tcy =
                                                super::super::ac_strategy::COVERED_Y[st as usize];
                                            let mq = site_median_qf(
                                                qf_ro,
                                                sx + dx,
                                                sy + dy,
                                                tcx,
                                                tcy,
                                                xsize_blocks,
                                            );
                                            (dx, dy, st, mq)
                                        })
                                        .collect();
                                    vec![items]
                                };

                                for placed in qf_variants {
                                    let mut res = GroupTransformResult::new(sx, sy, sw, sh);
                                    let gw = res.width;
                                    let mut site_qf = vec![0u8; sw * sh];
                                    for ly in 0..sh {
                                        for lx in 0..sw {
                                            crop.sub_acs.set_crop_local(
                                                ox + lx,
                                                oy + ly,
                                                RAW_STRATEGY_DCT8,
                                            );
                                        }
                                    }
                                    for &(dx, dy, st, cq) in &placed {
                                        let tcx = super::super::ac_strategy::COVERED_X[st as usize];
                                        let tcy = super::super::ac_strategy::COVERED_Y[st as usize];
                                        crop.sub_acs.set_crop_local(ox + dx, oy + dy, st);
                                        for iy in 0..tcy {
                                            for ix in 0..tcx {
                                                site_qf[(dy + iy) * sw + (dx + ix)] = cq;
                                                crop.sub_qf[(oy + dy + iy) * bw + (ox + dx + ix)] =
                                                    cq;
                                            }
                                        }
                                    }

                                    let mut cand_ac_bits = 0.0f64;
                                    let mut cand_qf_bits = 0.0f64;
                                    let dc_mul = (1u32 << params.extra_dc_precision) as f32;

                                    // Helper to read causal neighbor `nzeros` (local if inside
                                    // `[sx..sx+sw, sy..sy+sh]`, else frame `tout_ro.nzeros`).
                                    let get_pred_nz_local =
                                        |c: usize, bx: usize, by: usize, res_nz: &[u8]| -> usize {
                                            let has_l = bx > grp_bx0;
                                            let has_t = by > grp_by0;
                                            let read_nz = |nx: usize, ny: usize| -> usize {
                                                if nx >= sx
                                                    && nx < sx + sw
                                                    && ny >= sy
                                                    && ny < sy + sh
                                                {
                                                    res_nz[(ny - sy) * gw + (nx - sx)] as usize
                                                } else {
                                                    tout_ro.nzeros[c][ny][nx] as usize
                                                }
                                            };
                                            match (has_l, has_t) {
                                                (true, true) => {
                                                    (read_nz(bx - 1, by) + read_nz(bx, by - 1) + 1)
                                                        >> 1
                                                }
                                                (true, false) => read_nz(bx - 1, by),
                                                (false, true) => read_nz(bx, by - 1),
                                                (false, false) => 0,
                                            }
                                        };

                                    // Transform, RDOQ-quantize, extract DC, and measure AC bits
                                    // for each placed transform in raster order.
                                    for &(dx, dy, raw_strat, cq) in &placed {
                                        let bx = sx + dx;
                                        let by = sy + dy;
                                        let covered_x = super::super::ac_strategy::COVERED_X
                                            [raw_strat as usize];
                                        let covered_y = super::super::ac_strategy::COVERED_Y
                                            [raw_strat as usize];
                                        let cb = covered_x * covered_y;
                                        let log2_cb = cb.trailing_zeros() as usize;
                                        let size = cb * DCT_BLOCK_SIZE;
                                        let (cx, cy) = if covered_y > covered_x {
                                            (covered_y, covered_x)
                                        } else {
                                            (covered_x, covered_y)
                                        };
                                        let transpose_slots = covered_y > covered_x;
                                        let block_width = cx * BLOCK_DIM;
                                        let block_height = cy * BLOCK_DIM;
                                        let scode = super::super::ac_strategy::STRATEGY_CODE_LUT
                                            [raw_strat as usize];
                                        let qac = params.scale * cq as f32;
                                        let tx = bx / TILE_DIM_IN_BLOCKS;
                                        let ty_cfl = by / TILE_DIM_IN_BLOCKS;
                                        let x_factor = ytox_ratio(cfl_map.ytox_at(tx, ty_cfl));
                                        let b_factor = ytob_ratio(cfl_map.ytob_at(tx, ty_cfl));

                                        for &c in &[1usize, 0, 2] {
                                            VarDctEncoder::apply_dct(
                                                channels[c],
                                                padded_width,
                                                bx,
                                                by,
                                                raw_strat,
                                                &mut dct_buf[c],
                                                s21_strict_dct,
                                            );
                                        }

                                        // Extract raw float DC & initial rounded quant_dc
                                        // (Y first, then X/B with DC CfL).
                                        for &c in &[1usize, 0, 2] {
                                            let inv_f =
                                                params.inv_dc_quant[c] * params.scale_dc * dc_mul;
                                            let dc_cfl =
                                                if c == 1 { 0.0 } else { params.dc_cfl_factor(c) };
                                            let mut dcs_arr = [0.0f32; 256];
                                            match raw_strat {
                                                RAW_STRATEGY_DCT32X32 => {
                                                    let a: &[f32; 1024] =
                                                        dct_buf[c][..1024].try_into().unwrap();
                                                    let d = if s21_strict_dct {
                                                        super::super::dct::dc_from_dct_32x32_lj(a)
                                                    } else {
                                                        super::super::dct::dc_from_dct_32x32(a)
                                                    };
                                                    dcs_arr[..16].copy_from_slice(&d);
                                                }
                                                RAW_STRATEGY_DCT64X64 => {
                                                    let d = super::super::dct::dc_from_dct_64x64(
                                                        &dct_buf[c],
                                                    );
                                                    dcs_arr[..64].copy_from_slice(&d);
                                                }
                                                RAW_STRATEGY_DCT64X32 => {
                                                    let d = super::super::dct::dc_from_dct_64x32(
                                                        &dct_buf[c],
                                                    );
                                                    dcs_arr[..32].copy_from_slice(&d);
                                                }
                                                RAW_STRATEGY_DCT32X64 => {
                                                    let d = super::super::dct::dc_from_dct_32x64(
                                                        &dct_buf[c],
                                                    );
                                                    dcs_arr[..32].copy_from_slice(&d);
                                                }
                                                RAW_STRATEGY_DCT128X128 => {
                                                    let d = super::super::dct::dc_from_dct_128x128(
                                                        &dct_buf[c],
                                                    );
                                                    dcs_arr[..256].copy_from_slice(&d);
                                                }
                                                RAW_STRATEGY_DCT128X64 => {
                                                    let d = super::super::dct::dc_from_dct_128x64(
                                                        &dct_buf[c],
                                                    );
                                                    dcs_arr[..128].copy_from_slice(&d);
                                                }
                                                RAW_STRATEGY_DCT64X128 => {
                                                    let d = super::super::dct::dc_from_dct_64x128(
                                                        &dct_buf[c],
                                                    );
                                                    dcs_arr[..128].copy_from_slice(&d);
                                                }
                                                _ => {
                                                    dcs_arr[0] = dct_buf[c][0];
                                                }
                                            }
                                            for iy in 0..covered_y {
                                                for ix in 0..covered_x {
                                                    let dval = dcs_arr[iy * covered_x + ix];
                                                    let dst_i = (dy + iy) * gw + (dx + ix);
                                                    res.float_dc[c][dst_i] = dval;
                                                    let qv_dc = if c == 1 {
                                                        (dval * inv_f).round() as i32
                                                    } else {
                                                        let yq = res.quant_dc[1][dst_i] as f32;
                                                        (dval * inv_f - yq * dc_cfl).round() as i32
                                                    };
                                                    res.quant_dc[c][dst_i] = qv_dc;
                                                }
                                            }
                                        }

                                        // Quantize Y -> subtract CfL -> quantize X, B with
                                        // apples-to-apples un-trellised SIMD quantization
                                        // matching the pre-Stage-2.1 baseline bit-for-bit!
                                        for &c in &[1usize, 0, 2] {
                                            let weights = if s21_strict_qm {
                                                super::super::quant::inv_dequant_matrix_lj(
                                                    raw_strat as usize,
                                                    c,
                                                )
                                            } else {
                                                quant_weights_for(
                                                    s21_custom_dq,
                                                    raw_strat as usize,
                                                    c,
                                                )
                                            };
                                            let cord = co_ro
                                                .and_then(|o| get_custom_order(o, uo_ro, scode, c));
                                            let bctx = resolve_bctx(
                                                bcm_ro,
                                                &bctx_counts,
                                                c,
                                                scode,
                                                cq as u32,
                                            );
                                            let pnz = get_pred_nz_local(c, bx, by, &res.nzeros[c]);
                                            let qac_qm = qac * s21_qm_muls[c];
                                            let thresholds = VarDctEncoder::default_thresholds(
                                                c, covered_x, covered_y,
                                            );

                                            if s21_strict_qm {
                                                jxl_simd::quantize_block_large_libjxl(
                                                    &dct_buf[c][..size],
                                                    &weights[..size],
                                                    qac_qm,
                                                    &thresholds,
                                                    block_width,
                                                    block_height,
                                                    cx,
                                                    cy,
                                                    &mut flat_q[..size],
                                                );
                                            } else {
                                                jxl_simd::quantize_block_large(
                                                    &dct_buf[c][..size],
                                                    &weights[..size],
                                                    qac_qm,
                                                    &thresholds,
                                                    block_width,
                                                    block_height,
                                                    cx,
                                                    cy,
                                                    &mut flat_q[..size],
                                                );
                                            }

                                            // Count nonzeros (non-LLF only) and subtract
                                            // roundtripped Y CfL from X/B AC coefficients.
                                            let mut total_nz = 0usize;
                                            if c == 1 {
                                                let dq_w = if s21_strict_qm {
                                                    super::super::quant::dequant_matrix_lj(
                                                        raw_strat as usize,
                                                        1,
                                                    )
                                                } else {
                                                    weights
                                                };
                                                let inv_qac = if s21_strict_qm {
                                                    params.inv_scale / cq as f32
                                                } else {
                                                    1.0 / qac
                                                };
                                                for y in 0..block_height {
                                                    let xs = if y < cy { cx } else { 0 };
                                                    let row = y * block_width;
                                                    for x in xs..block_width {
                                                        let p = row + x;
                                                        let q = flat_q[p];
                                                        if q != 0 {
                                                            total_nz += 1;
                                                            let adj = if s21_strict_qm {
                                                                super::super::quantize::adjust_quant_bias_lj(q, 1)
                                                            } else {
                                                                adjust_quant_bias(q, 1)
                                                            };
                                                            let yv = adj * dq_w[p] * inv_qac;
                                                            dct_buf[0][p] -= x_factor * yv;
                                                            dct_buf[2][p] -= b_factor * yv;
                                                        }
                                                    }
                                                }
                                            } else {
                                                for y in 0..block_height {
                                                    let xs = if y < cy { cx } else { 0 };
                                                    let row = y * block_width;
                                                    for x in xs..block_width {
                                                        if flat_q[row + x] != 0 {
                                                            total_nz += 1;
                                                        }
                                                    }
                                                }
                                            }

                                            // Scatter flat_q into 8x8 block slots in `res`.
                                            for y in 0..block_height {
                                                let slot_y = y / BLOCK_DIM;
                                                let pos_base = (y % BLOCK_DIM) * BLOCK_DIM;
                                                for slot_x in 0..cx {
                                                    let (pr, pc) = if transpose_slots {
                                                        (slot_x, slot_y)
                                                    } else {
                                                        (slot_y, slot_x)
                                                    };
                                                    let src = y * block_width + slot_x * BLOCK_DIM;
                                                    res.quant_ac[c][(dy + pr) * gw + (dx + pc)]
                                                        [pos_base..pos_base + BLOCK_DIM]
                                                        .copy_from_slice(
                                                            &flat_q[src..src + BLOCK_DIM],
                                                        );
                                                }
                                            }

                                            let nz_u16 = total_nz as u16;
                                            let shifted_nz = ((total_nz + cb - 1) >> log2_cb) as u8;
                                            res.raw_nzeros[c][dy * gw + dx] = nz_u16;
                                            for iy in 0..covered_y {
                                                for ix in 0..covered_x {
                                                    res.nzeros[c][(dy + iy) * gw + (dx + ix)] =
                                                        shifted_nz;
                                                }
                                            }

                                            toks.clear();
                                            collect_ac_coefficients_into(
                                                &mut toks,
                                                &flat_q[..size],
                                                raw_strat,
                                                nz_u16,
                                                pnz as i32,
                                                bctx,
                                                bcm_ro.num_ctxs,
                                                cord,
                                            );
                                            for t in &toks {
                                                cand_ac_bits += ac_tbl_ro
                                                    .token_bits(t.context() as usize, t.value)
                                                    as f64;
                                            }
                                        }

                                        // Empirical QF residual cost matching `measure_cur_s21_bits`.
                                        let read_qf = |qx: usize, qy: usize| -> i32 {
                                            if qx >= sx && qx < sx + sw && qy >= sy && qy < sy + sh
                                            {
                                                site_qf[(qy - sy) * sw + (qx - sx)] as i32
                                            } else {
                                                qf_ro[qy * xsize_blocks + qx] as i32
                                            }
                                        };
                                        let q = cq as i32;
                                        let pred = if bx > 0 && by > 0 {
                                            let w = read_qf(bx - 1, by);
                                            let n = read_qf(bx, by - 1);
                                            let nw = read_qf(bx - 1, by - 1);
                                            (w + n - nw).clamp(w.min(n), w.max(n))
                                        } else if bx > 0 {
                                            read_qf(bx - 1, by)
                                        } else if by > 0 {
                                            read_qf(bx, by - 1)
                                        } else {
                                            q
                                        };
                                        cand_qf_bits += qf_res_cost(&qf_lut, qf_unseen, q - pred);
                                    }

                                    // Apples-to-apples local DC pricing matching `active_dc_knobs`!
                                    // Seed a small `(sx-px0+sw) x (sy-py0+sh)` patch with real
                                    // frame neighbors so WP / chroma DC pricing sees exact
                                    // causal context and matches `apply_dc_quant_pass`.
                                    {
                                        let px0 = sx.saturating_sub(2);
                                        let py0 = sy.saturating_sub(2);
                                        let pw_b = sx + sw - px0;
                                        let ph_b = sy + sh - py0;
                                        let mut p_qdc: [Vec<Vec<i32>>; 3] =
                                            core::array::from_fn(|c| {
                                                (0..ph_b)
                                                    .map(|ly| {
                                                        let by = py0 + ly;
                                                        (0..pw_b)
                                                            .map(|lx| {
                                                                let bx = px0 + lx;
                                                                if bx >= sx && by >= sy {
                                                                    res.quant_dc[c]
                                                                        [(by - sy) * gw + (bx - sx)]
                                                                } else {
                                                                    tout_ro.quant_dc[c][by][bx]
                                                                }
                                                            })
                                                            .collect()
                                                    })
                                                    .collect()
                                            });
                                        let p_fdc: [Vec<f32>; 3] = core::array::from_fn(|c| {
                                            let mut v = vec![0.0f32; pw_b * ph_b];
                                            for ly in 0..ph_b {
                                                let by = py0 + ly;
                                                for lx in 0..pw_b {
                                                    let bx = px0 + lx;
                                                    v[ly * pw_b + lx] = if bx >= sx && by >= sy {
                                                        res.float_dc[c][(by - sy) * gw + (bx - sx)]
                                                    } else {
                                                        tout_ro.float_dc[c][by * xsize_blocks + bx]
                                                    };
                                                }
                                            }
                                            v
                                        });
                                        if active_dc_knobs.dc_nl_wp {
                                            super::super::quantize_wp::requantize_dc_group_custom_wp(
                                                    &mut p_qdc,
                                                    &p_fdc,
                                                    pw_b,
                                                    ph_b,
                                                    params.inv_dc_quant,
                                                    params.dc_cfl_factors(),
                                                    params.scale_dc,
                                                    params.extra_dc_precision,
                                                    active_dc_knobs.dc_nl_wp_dz,
                                                    active_dc_knobs.dc_nl_wp_snap,
                                                );
                                        } else if encoder.profile.use_libjxl_wp_dc_quant {
                                            super::super::quantize_wp::requantize_dc_group(
                                                &mut p_qdc,
                                                &p_fdc,
                                                pw_b,
                                                0,
                                                0,
                                                pw_b,
                                                ph_b,
                                                params.scale_dc,
                                                params.extra_dc_precision,
                                                encoder.uses_gradient_dc_quantization(),
                                                encoder.reference_dc_y_factor(params),
                                            );
                                        } else if active_dc_knobs.dc_y_price_lambda > 0.0
                                            || active_dc_knobs.dc_chroma_price_lambda > 0.0
                                        {
                                            super::super::quantize_wp::price_all_dc_group(
                                                &mut p_qdc,
                                                &p_fdc,
                                                pw_b,
                                                ph_b,
                                                params.inv_dc_quant,
                                                params.dc_cfl_factors(),
                                                params.scale_dc,
                                                params.extra_dc_precision,
                                                active_dc_knobs.dc_y_price_lambda,
                                                active_dc_knobs.dc_chroma_price_lambda,
                                            );
                                        } else {
                                            super::super::quantize_wp::price_chroma_dc_group(
                                                &mut p_qdc,
                                                &p_fdc,
                                                pw_b,
                                                ph_b,
                                                params.inv_dc_quant,
                                                params.dc_cfl_factors(),
                                                params.scale_dc,
                                                params.extra_dc_precision,
                                            );
                                        }
                                        for c in 0..3 {
                                            for ly in 0..sh {
                                                for lx in 0..sw {
                                                    res.quant_dc[c][ly * gw + lx] =
                                                        p_qdc[c][sy - py0 + ly][sx - px0 + lx];
                                                }
                                            }
                                        }
                                    }

                                    // Compute candidate DC bits over `[sx..min(sx+sw+1), sy..min(sy+sh+1)]`.
                                    let px0 = sx.saturating_sub(1);
                                    let py0 = sy.saturating_sub(1);
                                    let px1 = (sx + sw + 1).min(xsize_blocks);
                                    let py1 = (sy + sh + 1).min(ysize_blocks);
                                    let mut cand_dc_bits = 0.0f64;
                                    for c in 0..3 {
                                        let dc_at = |bx: usize, by: usize| -> i32 {
                                            if bx >= sx && bx < sx + sw && by >= sy && by < sy + sh
                                            {
                                                res.quant_dc[c][(by - sy) * gw + (bx - sx)]
                                            } else {
                                                tout_ro.quant_dc[c][by][bx]
                                            }
                                        };
                                        for by in sy..py1 {
                                            for bx in sx..px1 {
                                                let pred = if bx == 0 && by == 0 {
                                                    0
                                                } else if by == 0 {
                                                    dc_at(bx - 1, by)
                                                } else if bx == 0 {
                                                    dc_at(bx, by - 1)
                                                } else {
                                                    let w = dc_at(bx - 1, by);
                                                    let n = dc_at(bx, by - 1);
                                                    let nw = dc_at(bx - 1, by - 1);
                                                    (w + n - nw).clamp(w.min(n), w.max(n))
                                                };
                                                cand_dc_bits +=
                                                    dc_m_ro.bits(c, dc_at(bx, by) - pred);
                                            }
                                        }
                                    }
                                    let _ = (px0, py0);
                                    let cand_site_bits = cand_ac_bits
                                        + 0.75 * cand_dc_bits
                                        + cand_qf_bits
                                        + 2.4 * placed.len() as f64;

                                    scatter_group_into_crop(&res, &mut crop);
                                    let pad_w2 = crop
                                        .reconstruct_linear(
                                            encoder,
                                            params,
                                            dc_smooth,
                                            ctx.overlay_xyb.as_ref(),
                                            padded_width,
                                        )
                                        .ok()?;
                                    let dr_pct =
                                        100.0 * (cand_site_bits - cur_site_bits) / frame_bits;
                                    let (ok, net, _) = crop.score_and_eval_with(
                                        pad_w2,
                                        &cur_sc,
                                        dr_pct,
                                        crop_s2_ref.as_ref(),
                                        &mut crop_s2_sc,
                                        &mut crop_obj,
                                    );
                                    if ok && net > best_net {
                                        best_net = net;
                                        best_win = Some((placed, res));
                                    }
                                }
                            }
                            best_win.map(|(placed, res)| (sx, sy, placed, res))
                        },
                    );

                    let mut applied = 0usize;
                    for (sx, sy, placed, res) in results.into_iter().flatten() {
                        for (dx, dy, st, cq) in placed {
                            ac_strategy.set(sx + dx, sy + dy, st);
                            let tcx = super::super::ac_strategy::COVERED_X[st as usize];
                            let tcy = super::super::ac_strategy::COVERED_Y[st as usize];
                            for iy in 0..tcy {
                                for ix in 0..tcx {
                                    quant_field[(sy + dy + iy) * xsize_blocks + (sx + dx + ix)] =
                                        cq;
                                }
                            }
                        }
                        scatter_group_result(&res, transform_out);
                        applied += 1;
                    }
                    substage_wins += applied;
                }
            }

            if substage_wins > 0 {
                apply_dc_quant_pass(
                    encoder,
                    params,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                let (nbcm, nco, nuo, nac, ndc) = rebuild_entropy_models(
                    encoder,
                    transform_out,
                    ac_strategy,
                    quant_field,
                    params,
                    xsize_blocks,
                    ysize_blocks,
                    knobs,
                )?;
                *bcm = nbcm;
                *custom_orders = nco;
                *used_orders = nuo;
                *ans_cost = nac;
                *dc_emp = ndc;
                let (nl, nb) = ctx.eval_full(
                    obj,
                    params,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    transform_out,
                    &cur_sharp,
                    bcm,
                    custom_orders.as_deref(),
                    *used_orders,
                    ans_cost,
                    dc_emp,
                    false,
                    combined_block_map,
                )?;
                // Account for exact serialized Mode-6 custom dequant header delta
                // (newly activated or retired slots in `write_to_bitstream_masked`).
                let post_cdt_hdr_bits =
                    exact_custom_dequant_header_bits(params.custom_dequant.as_deref(), ac_strategy);
                let slot_hdr_bits = post_cdt_hdr_bits - pre_cdt_hdr_bits;
                let eff_nb = (nb + slot_hdr_bits).max(1.0);
                let dr = 100.0 * (eff_nb / (*cur_bits).max(1.0)).ln();
                let base_dec =
                    ctx.estimate_decode_cost(params, &saved_acs, epf_sharpness.is_some());
                let cand_dec =
                    ctx.estimate_decode_cost(params, ac_strategy, epf_sharpness.is_some());
                let (ok, net) = obj.eval_move_with_decode(cur_losses, &nl, dr, base_dec, cand_dec);
                let mut eval_cb = |o: &mut IqaObjective,
                                   p: &DistanceParams,
                                   qf: &[u8],
                                   cfl: &CflMap,
                                   acs: &AcStrategyMap,
                                   to: &TransformOutput,
                                   sh: &[u8],
                                   b: &BlockCtxMap,
                                   co: Option<&[Vec<Vec<u32>>]>,
                                   uo: u32,
                                   ac: &AnsCostTable,
                                   de: &DcEntropyModel,
                                   cm: bool,
                                   bm: &mut [f32]| {
                    ctx.eval_full(o, p, qf, cfl, acs, to, sh, b, co, uo, ac, de, cm, bm)
                };
                let (ok, nl, nb, dr, net, rolled_back, total_comps) = surgical_hotspot_prune(
                    encoder,
                    obj,
                    params,
                    cfl_map,
                    &cur_sharp,
                    patches_data,
                    splines_data,
                    knobs,
                    &active_dc_knobs,
                    width,
                    height,
                    padded_width,
                    padded_height,
                    xsize_blocks,
                    ysize_blocks,
                    &saved_acs,
                    &saved_qf,
                    &saved_qdc,
                    &saved_qac,
                    &saved_nz,
                    &saved_rnz,
                    &saved_fdc,
                    ac_strategy,
                    quant_field,
                    transform_out,
                    bcm,
                    custom_orders,
                    used_orders,
                    ans_cost,
                    dc_emp,
                    combined_block_map,
                    cur_losses,
                    *cur_bits,
                    pre_cdt_hdr_bits,
                    nl,
                    nb,
                    dr,
                    ok,
                    net,
                    &mut eval_cb,
                )?;
                if trace {
                    if rolled_back > 0 {
                        std::eprintln!(
                            "  [M2:{label}] wins={substage_wins} pruned={rolled_back}/{total_comps} dr={dr:+.2}% net={net:+.2}% {}",
                            if ok { "ACCEPT" } else { "REVERT" }
                        );
                    } else {
                        std::eprintln!(
                            "  [M2:{label}] wins={substage_wins} dr={dr:+.2}% net={net:+.2}% {}",
                            if ok { "ACCEPT" } else { "REVERT" }
                        );
                    }
                }
                if ok {
                    *cur_losses = nl;
                    *cur_bits = nb;
                } else {
                    *ac_strategy = saved_acs;
                    *quant_field = saved_qf;
                    transform_out.quant_dc = saved_qdc;
                    transform_out.quant_ac = saved_qac;
                    transform_out.nzeros = saved_nz;
                    transform_out.raw_nzeros = saved_rnz;
                    transform_out.float_dc = saved_fdc;
                    let (nbcm, nco, nuo, nac, ndc) = rebuild_entropy_models(
                        encoder,
                        transform_out,
                        ac_strategy,
                        quant_field,
                        params,
                        xsize_blocks,
                        ysize_blocks,
                        knobs,
                    )?;
                    *bcm = nbcm;
                    *custom_orders = nco;
                    *used_orders = nuo;
                    *ans_cost = nac;
                    *dc_emp = ndc;
                }
            }
            Ok(())
        };

        // Substage 2.1a: DCT64-class joint split-vs-merge + shifted half-phases.
        // Competes `DCT64x64`, `2xDCT64x32`, `2xDCT32x64`, and `4xDCT32x32` jointly on 8x8
        // superblocks (allowing over-merged Mode-1 DCT64x64 to split so Stage 2.2 can refine
        // textured regions!), followed by shifted half-phases for misaligned rectangular regions.
        if constraints.allow_dct64 {
            let plans_8x8_joint: &[S21Plan] = &[
                &[(0, 0, RAW_STRATEGY_DCT64X64)],
                &[(0, 0, RAW_STRATEGY_DCT64X32), (4, 0, RAW_STRATEGY_DCT64X32)],
                &[(0, 0, RAW_STRATEGY_DCT32X64), (0, 4, RAW_STRATEGY_DCT32X64)],
                &[
                    (0, 0, RAW_STRATEGY_DCT32X32),
                    (4, 0, RAW_STRATEGY_DCT32X32),
                    (0, 4, RAW_STRATEGY_DCT32X32),
                    (4, 4, RAW_STRATEGY_DCT32X32),
                ],
            ];
            let plans_8x8_shifted: &[S21Plan] = &[&[(0, 0, RAW_STRATEGY_DCT64X64)]];
            let plans_4x8: &[S21Plan] = &[&[(0, 0, RAW_STRATEGY_DCT64X32)]];
            let plans_8x4: &[S21Plan] = &[&[(0, 0, RAW_STRATEGY_DCT32X64)]];
            let stages_64: &[(usize, usize, &[(usize, usize)], &[S21Plan])] = &[
                (8, 8, &[(0, 0)], plans_8x8_joint),
                (4, 8, &[(0, 0), (0, 4)], plans_4x8),
                (8, 4, &[(0, 0), (4, 0)], plans_8x4),
                (8, 8, &[(4, 0), (0, 4), (4, 4)], plans_8x8_shifted),
            ];
            run_s21_substage(
                "dct64",
                stages_64,
                obj,
                ac_strategy,
                quant_field,
                transform_out,
                &mut bcm,
                &mut custom_orders,
                &mut used_orders,
                &mut ans_cost,
                &mut dc_emp,
                &mut cur_losses,
                &mut cur_bits,
                &mut combined_block_map,
            )?;
        }

        // Substage 2.1b: DCT128-class joint split-vs-merge + shifted half-phases.
        // Competes `DCT128x128`, `2xDCT128x64`, `2xDCT64x128`, and `4xDCT64x64` jointly on
        // 16x16 superblocks, plus shifted 8-block half-phases `(0,8)`, `(8,0)`, `(8,8)` and
        // 4-block rect half-phases `(4,0)` / `(0,4)` inside 32x32 AC groups!
        if constraints.allow_dct128 {
            let plans_16x16_with64: &[S21Plan] = &[
                &[(0, 0, RAW_STRATEGY_DCT128X128)],
                &[
                    (0, 0, RAW_STRATEGY_DCT128X64),
                    (8, 0, RAW_STRATEGY_DCT128X64),
                ],
                &[
                    (0, 0, RAW_STRATEGY_DCT64X128),
                    (0, 8, RAW_STRATEGY_DCT64X128),
                ],
                &[
                    (0, 0, RAW_STRATEGY_DCT64X64),
                    (8, 0, RAW_STRATEGY_DCT64X64),
                    (0, 8, RAW_STRATEGY_DCT64X64),
                    (8, 8, RAW_STRATEGY_DCT64X64),
                ],
            ];
            let plans_16x16_no64: &[S21Plan] = &[
                &[(0, 0, RAW_STRATEGY_DCT128X128)],
                &[
                    (0, 0, RAW_STRATEGY_DCT128X64),
                    (8, 0, RAW_STRATEGY_DCT128X64),
                ],
                &[
                    (0, 0, RAW_STRATEGY_DCT64X128),
                    (0, 8, RAW_STRATEGY_DCT64X128),
                ],
            ];
            let plans_16x16 = if constraints.allow_dct64 {
                plans_16x16_with64
            } else {
                plans_16x16_no64
            };
            let plans_16x16_shifted: &[S21Plan] = &[&[(0, 0, RAW_STRATEGY_DCT128X128)]];
            let plans_8x16: &[S21Plan] = &[&[(0, 0, RAW_STRATEGY_DCT128X64)]];
            let plans_16x8: &[S21Plan] = &[&[(0, 0, RAW_STRATEGY_DCT64X128)]];
            let stages_128: &[(usize, usize, &[(usize, usize)], &[S21Plan])] = &[
                (16, 16, &[(0, 0)], plans_16x16),
                (8, 16, &[(0, 0), (0, 8), (4, 0)], plans_8x16),
                (16, 8, &[(0, 0), (8, 0), (0, 4)], plans_16x8),
                (16, 16, &[(8, 0), (0, 8), (8, 8)], plans_16x16_shifted),
            ];
            run_s21_substage(
                "dct128",
                stages_128,
                obj,
                ac_strategy,
                quant_field,
                transform_out,
                &mut bcm,
                &mut custom_orders,
                &mut used_orders,
                &mut ans_cost,
                &mut dc_emp,
                &mut cur_losses,
                &mut cur_bits,
                &mut combined_block_map,
            )?;
        }
    }

    state.cur_sharp = cur_sharp;
    state.cur_losses = cur_losses;
    state.cur_bits = cur_bits;
    state.combined_block_map = combined_block_map;
    state.active_dc_knobs = active_dc_knobs;
    state.put_entropy(EntropyCache {
        bcm,
        custom_orders,
        used_orders,
        ans_cost,
        dc_emp,
    });
    state.recompute_decode_cost(ctx);
    Ok(())
}

/// Stage 2.3: Map-ranked exact-arbitrated tile QF loop (scaled by `EncodeBudget`).
pub(super) fn pass_tile_qf(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    obj: &mut IqaObjective,
) -> Result<()> {
    let encoder = ctx.encoder;
    let width = ctx.width;
    let height = ctx.height;
    let padded_width = ctx.padded_width;
    let padded_height = ctx.padded_height;
    let xsize_blocks = ctx.xsize_blocks;
    let ysize_blocks = ctx.ysize_blocks;
    let num_blocks = ctx.num_blocks;
    let n_vis = ctx.n_vis;
    let need_s2_scalar = ctx.need_s2_scalar;
    let xyb_x = ctx.xyb_x;
    let xyb_y = ctx.xyb_y;
    let xyb_b = ctx.xyb_b;
    let knobs = &ctx.knobs.clone();
    let constraints = ctx.constraints;
    let trace = ctx.trace;
    let stop = ctx.stop;
    let patches_data = ctx.patches_data;
    let splines_data = ctx.splines_data;
    let EntropyCache {
        mut bcm,
        mut custom_orders,
        mut used_orders,
        mut ans_cost,
        mut dc_emp,
    } = state.take_entropy(ctx)?;
    let params = &mut *state.params;
    let quant_field = &mut *state.quant_field;
    let cfl_map = &mut *state.cfl_map;
    let ac_strategy = &mut *state.ac_strategy;
    let transform_out = &mut *state.transform_out;
    let epf_sharpness = &mut *state.epf_sharpness;
    let mut cur_sharp = core::mem::take(&mut state.cur_sharp);
    let mut cur_losses = core::mem::take(&mut state.cur_losses);
    let mut cur_bits = state.cur_bits;
    let mut combined_block_map = core::mem::take(&mut state.combined_block_map);
    let mut active_dc_knobs = state.active_dc_knobs;
    let dc_smooth =
        params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing);
    // -------------------------------------------------------------------
    // Stage 2.3: Map-Ranked Exact-Arbitrated Tile QF Loop
    // -------------------------------------------------------------------
    let qf_iters = ctx.budget.scale_iter_budget(obj.mode2_qf_iters, 1);
    let mut entry_loss_and_rate = (qf_iters > 0).then(|| (cur_losses.clone(), cur_bits));
    let mut qf_pre_snap = None;
    let mut total_qf_wins = 0usize;
    for qf_it in 0..qf_iters {
        crate::error::check_stop(stop)?;
        let (nl, nb) = ctx.eval_full(
            obj,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            transform_out,
            &cur_sharp,
            &bcm,
            custom_orders.as_deref(),
            used_orders,
            &ans_cost,
            &dc_emp,
            true,
            &mut combined_block_map,
        )?;
        cur_losses = nl;
        cur_bits = nb;

        // Rank 4x4-block tiles by combined distortion map share.
        const TW: usize = 4;
        let ntx = div_ceil(xsize_blocks, TW);
        let nty = div_ceil(ysize_blocks, TW);
        let mut tile_scores: Vec<(f32, usize, usize)> = Vec::with_capacity(ntx * nty);
        for ty in 0..nty {
            let y0 = ty * TW;
            let y1 = (y0 + TW).min(ysize_blocks);
            for tx in 0..ntx {
                let x0 = tx * TW;
                let x1 = (x0 + TW).min(xsize_blocks);
                let mut sum = 0.0f32;
                let mut cnt = 0usize;
                for by in y0..y1 {
                    for bx in x0..x1 {
                        sum += combined_block_map[by * xsize_blocks + bx];
                        cnt += 1;
                    }
                }
                tile_scores.push((sum / cnt.max(1) as f32, tx, ty));
            }
        }
        tile_scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal));

        // Select top-25% worst tiles for finer (+1/+2) and bottom-25% quietest for coarser (-1).
        let k_each = (tile_scores.len() / 4).clamp(4, 48);
        let mut cand_tiles: Vec<(usize, usize, i32)> = Vec::new();
        for &(_, tx, ty) in tile_scores.iter().take(k_each) {
            cand_tiles.push((tx, ty, 1));
        }
        for &(_, tx, ty) in tile_scores.iter().rev().take(k_each) {
            cand_tiles.push((tx, ty, -1));
        }

        let mut tile_wins = 0usize;
        // Run in 4 checkerboard phases so parallel tiles never share transform units or halo.
        for parity in 0..4usize {
            let px = parity & 1;
            let py = (parity >> 1) & 1;
            let batch: Vec<(usize, usize, i32)> = cand_tiles
                .iter()
                .copied()
                .filter(|&(tx, ty, _)| (tx & 1) == px && (ty & 1) == py)
                .collect();
            if batch.is_empty() {
                continue;
            }
            let obj_ro: &IqaObjective = obj;
            let frame_bits = cur_bits.max(1.0);
            let max_par_crops = obj_ro
                .memory_budget
                .effective_crop_parallelism(24 * 1024 * 1024, crate::parallel::effective_threads());
            let wins: Vec<Option<(usize, usize, usize, usize, i32, GroupTransformResult)>> =
                crate::parallel::parallel_map_bounded(batch.len(), max_par_crops, |idx| {
                    let (tx, ty, dir) = batch[idx];
                    let sx = tx * TW;
                    let sy = ty * TW;
                    let sw = (sx + TW).min(xsize_blocks) - sx;
                    let sh = (sy + TW).min(ysize_blocks) - sy;
                    // Expand site to cover any transform intersecting it (skip only if > 24x24 blocks).
                    let (rx0, ry0, rx1, ry1) = expand_to_transforms(
                        ac_strategy,
                        sx,
                        sy,
                        sx + sw,
                        sy + sh,
                        xsize_blocks,
                        ysize_blocks,
                    );
                    let rw = rx1 - rx0;
                    let rh = ry1 - ry0;
                    if rw > 24 || rh > 24 {
                        return None;
                    }
                    let geom = CropGeom::from_site(
                        ac_strategy,
                        rx0,
                        ry0,
                        rw,
                        rh,
                        2,
                        xsize_blocks,
                        ysize_blocks,
                        width,
                        height,
                    );
                    let (ref_planes, ref_inter) = slice_ref_crop(ctx.linear_rgb, width, geom);
                    let area_share = geom.area_share(width, height);
                    let mut crop_obj = obj_ro.prepare_crop_evaluator(
                        [&ref_planes[0], &ref_planes[1], &ref_planes[2]],
                        geom.pw,
                        geom.ph,
                        area_share,
                    );
                    let crop_s2_ref = if need_s2_scalar {
                        Ssim2Ref::new_interleaved(
                            &ref_inter,
                            geom.pw,
                            geom.ph,
                            encoder.intensity_target,
                        )
                    } else {
                        None
                    };
                    let mut crop_s2_sc = crop_s2_ref
                        .as_ref()
                        .map(|_| Ssim2Scratch::new(geom.pw, geom.ph));

                    let mut crop = LocalCropBuffers::from_frame(
                        geom,
                        ac_strategy,
                        quant_field,
                        &cur_sharp,
                        cfl_map,
                        transform_out,
                        xsize_blocks,
                    );
                    let pad_w = crop
                        .reconstruct_linear(
                            encoder,
                            params,
                            dc_smooth,
                            ctx.overlay_xyb.as_ref(),
                            padded_width,
                        )
                        .ok()?;
                    let cur_sc = crop.score_with(
                        pad_w,
                        crop_s2_ref.as_ref(),
                        &mut crop_s2_sc,
                        &mut crop_obj,
                    );
                    let cur_site_bits = measure_site_bits(
                        ac_strategy,
                        quant_field,
                        &transform_out.quant_dc,
                        &transform_out.quant_ac,
                        &transform_out.nzeros,
                        &transform_out.raw_nzeros,
                        rx0,
                        ry0,
                        rw,
                        rh,
                        xsize_blocks,
                        ysize_blocks,
                        &bcm,
                        custom_orders.as_deref(),
                        used_orders,
                        &ans_cost,
                        &dc_emp,
                    );

                    // Scale QF step proportionally to tile median QF so high-QF tiles
                    // move meaningfully (e.g. +/-2, +/-4 at qf=12) instead of crawling +/-1.
                    let mut q_sum = 0u32;
                    let mut q_cnt = 0u32;
                    for by in ry0..ry1 {
                        for bx in rx0..rx1 {
                            q_sum += quant_field[by * xsize_blocks + bx] as u32;
                            q_cnt += 1;
                        }
                    }
                    let q_med = (q_sum / q_cnt.max(1)) as i32;
                    let s1 = (q_med / 6).max(1);
                    let s2 = (q_med / 3).max(s1 + 1);
                    let steps: [i32; 2] = if dir > 0 { [s1, s2] } else { [-s1, -s2] };
                    let mut best_net = 0.0f64;
                    let mut best_res: Option<(i32, GroupTransformResult)> = None;
                    let bw = geom.bw();
                    for &dq in &steps {
                        let mut trial_qf = quant_field.clone();
                        let mut any_chg = false;
                        for by in ry0..ry1 {
                            for bx in rx0..rx1 {
                                let q0 = trial_qf[by * xsize_blocks + bx] as i32;
                                let q1 = (q0 + dq).clamp(1, 255) as u8;
                                if q1 != q0 as u8 {
                                    any_chg = true;
                                }
                                trial_qf[by * xsize_blocks + bx] = q1;
                                crop.sub_qf[(by - geom.cby0) * bw + (bx - geom.cbx0)] = q1;
                            }
                        }
                        if !any_chg {
                            continue;
                        }
                        let mut res = GroupTransformResult::new(rx0, ry0, rw, rh);
                        encoder.transform_blocks_into(
                            xyb_x,
                            xyb_y,
                            xyb_b,
                            padded_width,
                            xsize_blocks,
                            params,
                            &trial_qf,
                            cfl_map,
                            ac_strategy,
                            ry0,
                            ry1,
                            rx0,
                            rx1,
                            &mut res,
                        );
                        scatter_group_into_crop(&res, &mut crop);
                        let pad_w2 = crop
                            .reconstruct_linear(
                                encoder,
                                params,
                                dc_smooth,
                                ctx.overlay_xyb.as_ref(),
                                padded_width,
                            )
                            .ok()?;
                        let cand_site_bits = measure_candidate_site_bits(
                            ac_strategy,
                            &trial_qf,
                            &transform_out.quant_dc,
                            &res,
                            rx0,
                            ry0,
                            rw,
                            rh,
                            xsize_blocks,
                            ysize_blocks,
                            &bcm,
                            custom_orders.as_deref(),
                            used_orders,
                            &ans_cost,
                            &dc_emp,
                        );
                        let dr_pct = 100.0 * (cand_site_bits - cur_site_bits) / frame_bits;
                        let (ok, net, _) = crop.score_and_eval_with(
                            pad_w2,
                            &cur_sc,
                            dr_pct,
                            crop_s2_ref.as_ref(),
                            &mut crop_s2_sc,
                            &mut crop_obj,
                        );
                        if ok && net > best_net {
                            best_net = net;
                            best_res = Some((dq, res));
                        }
                    }
                    best_res.map(|(dq, res)| (rx0, ry0, rw, rh, dq, res))
                });

            for win in wins.into_iter().flatten() {
                let (rx0, ry0, rw, rh, dq, res) = win;
                // Save the original coefficients only before the first
                // accepted local edit. A search with no edits needs no
                // rollback buffer.
                if let Some((losses, bits)) = entry_loss_and_rate.take() {
                    qf_pre_snap = Some((
                        quant_field.clone(),
                        transform_out.quant_dc.clone(),
                        CompactQuantAc::from_quant_ac(&transform_out.quant_ac),
                        transform_out.nzeros.clone(),
                        transform_out.raw_nzeros.clone(),
                        transform_out.float_dc.clone(),
                        losses,
                        bits,
                    ));
                }
                for by in ry0..(ry0 + rh) {
                    for bx in rx0..(rx0 + rw) {
                        let idx = by * xsize_blocks + bx;
                        quant_field[idx] = (quant_field[idx] as i32 + dq).clamp(1, 255) as u8;
                    }
                }
                scatter_group_result(&res, transform_out);
                tile_wins += 1;
            }
        }
        total_qf_wins += tile_wins;
        if trace {
            std::eprintln!("  [M2:qf iter={qf_it}] tile_wins={tile_wins}");
        }
        if tile_wins == 0 {
            break;
        }
    }
    if let Some((sqf, sqdc, sqac, snz, srnz, sfdc, sloss, sbits)) = qf_pre_snap {
        apply_dc_quant_pass(
            encoder,
            params,
            transform_out,
            xsize_blocks,
            ysize_blocks,
            &active_dc_knobs,
        );
        let (nbcm, nco, nuo, nac, ndc) = rebuild_entropy_models(
            encoder,
            transform_out,
            ac_strategy,
            quant_field,
            params,
            xsize_blocks,
            ysize_blocks,
            knobs,
        )?;
        bcm = nbcm;
        custom_orders = nco;
        used_orders = nuo;
        ans_cost = nac;
        dc_emp = ndc;
        let (nl, nb) = ctx.eval_full(
            obj,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            transform_out,
            &cur_sharp,
            &bcm,
            custom_orders.as_deref(),
            used_orders,
            &ans_cost,
            &dc_emp,
            false,
            &mut combined_block_map,
        )?;
        let dr = 100.0 * (nb / sbits.max(1.0)).ln();
        let (ok, net) = obj.eval_move(&sloss, &nl, dr);
        if trace {
            std::eprintln!(
                "  [M2:qf-done] wins={total_qf_wins} dr={dr:+.2}% net={net:+.2}% {}",
                if ok { "ACCEPT" } else { "REVERT" }
            );
        }
        if ok {
            cur_losses = nl;
            cur_bits = nb;
        } else {
            *quant_field = sqf;
            transform_out.quant_dc = sqdc;
            sqac.restore_into(&mut transform_out.quant_ac);
            transform_out.nzeros = snz;
            transform_out.raw_nzeros = srnz;
            transform_out.float_dc = sfdc;
            cur_losses = sloss;
            cur_bits = sbits;
            let (nbcm, nco, nuo, nac, ndc) = rebuild_entropy_models(
                encoder,
                transform_out,
                ac_strategy,
                quant_field,
                params,
                xsize_blocks,
                ysize_blocks,
                knobs,
            )?;
            bcm = nbcm;
            custom_orders = nco;
            used_orders = nuo;
            ans_cost = nac;
            dc_emp = ndc;
        }
    }

    state.cur_sharp = cur_sharp;
    state.cur_losses = cur_losses;
    state.cur_bits = cur_bits;
    state.combined_block_map = combined_block_map;
    state.active_dc_knobs = active_dc_knobs;
    state.put_entropy(EntropyCache {
        bcm,
        custom_orders,
        used_orders,
        ans_cost,
        dc_emp,
    });
    state.recompute_decode_cost(ctx);
    Ok(())
}

/// Stage 2.5: Parallel cropped dual-arbiter AC + DC coefficient polish (scaled by `EncodeBudget` & `MemoryBudget`).
pub(super) fn pass_coef_polish(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    obj: &mut IqaObjective,
) -> Result<()> {
    use super::ranked_moves::RankedMoves;

    let encoder = ctx.encoder;
    let width = ctx.width;
    let height = ctx.height;
    let padded_width = ctx.padded_width;
    let padded_height = ctx.padded_height;
    let xsize_blocks = ctx.xsize_blocks;
    let ysize_blocks = ctx.ysize_blocks;
    let num_blocks = ctx.num_blocks;
    let n_vis = ctx.n_vis;
    let need_s2_scalar = ctx.need_s2_scalar;
    let xyb_x = ctx.xyb_x;
    let xyb_y = ctx.xyb_y;
    let xyb_b = ctx.xyb_b;
    let knobs = &ctx.knobs.clone();
    let constraints = ctx.constraints;
    let trace = ctx.trace;
    let stop = ctx.stop;
    let patches_data = ctx.patches_data;
    let splines_data = ctx.splines_data;
    let EntropyCache {
        mut bcm,
        mut custom_orders,
        mut used_orders,
        mut ans_cost,
        mut dc_emp,
    } = state.take_entropy(ctx)?;
    let params = &mut *state.params;
    let quant_field = &mut *state.quant_field;
    let cfl_map = &mut *state.cfl_map;
    let ac_strategy = &mut *state.ac_strategy;
    let transform_out = &mut *state.transform_out;
    let epf_sharpness = &mut *state.epf_sharpness;
    let mut cur_sharp = core::mem::take(&mut state.cur_sharp);
    let mut cur_losses = core::mem::take(&mut state.cur_losses);
    let mut cur_bits = state.cur_bits;
    let mut combined_block_map = core::mem::take(&mut state.combined_block_map);
    let mut active_dc_knobs = state.active_dc_knobs;
    let dc_smooth =
        params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing);
    // -------------------------------------------------------------------
    // Stage 2.5: Parallel Cropped Dual-Arbiter AC + DC Coefficient Polish
    //            (revives zeroed coeffs `|ideal| >= 0.25` + trims/nudges + DC snap/nudge!)
    // -------------------------------------------------------------------
    if obj.mode2_coef_polish && obj.mode2_polish_budget > 0 && !ctx.budget.is_exhausted() {
        crate::error::check_stop(stop)?;
        let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
        let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
        let num_groups = xsize_groups * ysize_groups;
        let budget_per_group = ctx.budget.scale_iter_budget(obj.mode2_polish_budget, 8);
        let max_par_crops = obj
            .memory_budget
            .effective_crop_parallelism(64 * 1024 * 1024, crate::parallel::effective_threads());
        let obj_ro: &IqaObjective = obj;
        let frame_bits = cur_bits.max(1.0);
        let x_qm_mul = super::super::tuning_policy::qm_scale_mul(params.x_qm_scale);
        let b_qm_mul = super::super::tuning_policy::qm_scale_mul(params.b_qm_scale);
        let custom_dq = params.custom_dequant.as_deref();

        let dc_mul_prec = (1u32 << params.extra_dc_precision) as f32;
        let inv_dc = [
            params.inv_dc_quant[0] * params.scale_dc * dc_mul_prec,
            params.inv_dc_quant[1] * params.scale_dc * dc_mul_prec,
            params.inv_dc_quant[2] * params.scale_dc * dc_mul_prec,
        ];
        let deq_y_dc = 1.0 / inv_dc[1].max(1e-12);
        let cfl_x_dc = params.ytox_lf as f32 / 84.0;
        let cfl_b_dc = 1.0 + params.ytob_lf as f32 / 84.0;
        let dc_budget_per_group = (budget_per_group / 2).clamp(12, 48);
        let replace_gradient_dc = encoder.effort >= 12
            && encoder.use_ans
            && !encoder.libjxl_compat_exact
            && !encoder.is_grayscale
            && !encoder.bit_depth_16
            && !encoder.use_lf_frame
            && encoder.upsampling == 1
            && patches_data.is_none()
            && splines_data.is_none()
            && !super::super::perceptual_loop::recon_hook::capture_enabled()
            && super::dc_spatial::replaces_gradient_polish();

        struct GroupPolishEdit {
            start_bx: usize,
            start_by: usize,
            gw: usize,
            gh: usize,
            qac: [Vec<[i32; DCT_BLOCK_SIZE]>; 3],
            nz: [Vec<u8>; 3],
            rnz: [Vec<u16>; 3],
            qdc: [Vec<i32>; 3],
            ac_wins: usize,
            dc_wins: usize,
        }

        let mut group_edits: Vec<GroupPolishEdit> =
            crate::parallel::parallel_map_bounded(num_groups, max_par_crops, |g| {
                let gx = g % xsize_groups;
                let gy = g / xsize_groups;
                let start_bx = gx * GROUP_DIM_IN_BLOCKS;
                let start_by = gy * GROUP_DIM_IN_BLOCKS;
                let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                let gw = end_bx - start_bx;
                let gh = end_by - start_by;

                let mut out_qac: [Vec<[i32; DCT_BLOCK_SIZE]>; 3] = core::array::from_fn(|c| {
                    let mut v = Vec::with_capacity(gw * gh);
                    for by in start_by..end_by {
                        for bx in start_bx..end_bx {
                            v.push(transform_out.quant_ac[c][by][bx]);
                        }
                    }
                    v
                });
                let mut out_nz: [Vec<u8>; 3] = core::array::from_fn(|c| {
                    let mut v = Vec::with_capacity(gw * gh);
                    for by in start_by..end_by {
                        for bx in start_bx..end_bx {
                            v.push(transform_out.nzeros[c][by][bx]);
                        }
                    }
                    v
                });
                let mut out_raw_nz: [Vec<u16>; 3] = core::array::from_fn(|c| {
                    let mut v = Vec::with_capacity(gw * gh);
                    for by in start_by..end_by {
                        for bx in start_bx..end_bx {
                            v.push(transform_out.raw_nzeros[c][by][bx]);
                        }
                    }
                    v
                });
                let mut out_qdc: [Vec<i32>; 3] = core::array::from_fn(|c| {
                    let mut v = Vec::with_capacity(gw * gh);
                    for by in start_by..end_by {
                        for bx in start_bx..end_bx {
                            v.push(transform_out.quant_dc[c][by][bx]);
                        }
                    }
                    v
                });

                // Build 384x384-style crop (`halo = 8` blocks = 64 px) aligned to tile boundaries.
                let geom = CropGeom::from_site(
                    ac_strategy,
                    start_bx,
                    start_by,
                    gw,
                    gh,
                    8,
                    xsize_blocks,
                    ysize_blocks,
                    width,
                    height,
                );
                let (ref_planes, ref_inter) = slice_ref_crop(ctx.linear_rgb, width, geom);
                let area_share = geom.area_share(width, height);
                let mut crop_obj = obj_ro.prepare_crop_evaluator(
                    [&ref_planes[0], &ref_planes[1], &ref_planes[2]],
                    geom.pw,
                    geom.ph,
                    area_share,
                );
                let crop_s2_ref = if need_s2_scalar {
                    Ssim2Ref::new_interleaved(
                        &ref_inter,
                        geom.pw,
                        geom.ph,
                        encoder.intensity_target,
                    )
                } else {
                    None
                };
                let mut crop_s2_sc = crop_s2_ref
                    .as_ref()
                    .map(|_| Ssim2Scratch::new(geom.pw, geom.ph));
                let mut crop = LocalCropBuffers::from_frame(
                    geom,
                    ac_strategy,
                    quant_field,
                    &cur_sharp,
                    cfl_map,
                    transform_out,
                    xsize_blocks,
                );
                let Ok(pad_w) = crop.reconstruct_linear(
                    encoder,
                    params,
                    dc_smooth,
                    ctx.overlay_xyb.as_ref(),
                    padded_width,
                ) else {
                    return GroupPolishEdit {
                        start_bx,
                        start_by,
                        gw,
                        gh,
                        qac: out_qac,
                        nz: out_nz,
                        rnz: out_raw_nz,
                        qdc: out_qdc,
                        ac_wins: 0,
                        dc_wins: 0,
                    };
                };
                let mut cur_sc =
                    crop.score_with(pad_w, crop_s2_ref.as_ref(), &mut crop_s2_sc, &mut crop_obj);

                // Collect candidate single-coeff moves across all DCT8 / DCT16 transforms in group:
                // - Zeroed-coeff revivals (`q == 0`, `|ideal| >= 0.25`)
                // - Active-coeff trims (`|q| >= 1` -> `q - sign(q)`) and nudges (`|ideal - q| >= 0.35`)
                // Ranked by perceptual energy proxy `(|ideal - q_cur| * step)` descending.
                struct CandMove {
                    bx: usize,
                    by: usize,
                    c: usize,
                    k: usize,
                    new_q: i32,
                }
                let mut cands = RankedMoves::new(budget_per_group);
                let mut dct_buf = vec![0.0f32; 4096];
                let mut y_dct = vec![0.0f32; 4096];

                for by in start_by..end_by {
                    for bx in start_bx..end_bx {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let cx = ac_strategy.covered_blocks_x(bx, by);
                        let cy = ac_strategy.covered_blocks_y(bx, by);
                        // Support all transforms up to DCT64x64 (cx*cy <= 64), including
                        // transposed vertical rects (`cy > cx`) via `scx = max(cx, cy)`.
                        if cx * cy > 64 {
                            continue;
                        }
                        let raw_strat = ac_strategy.raw_strategy(bx, by);
                        let size = cx * cy * DCT_BLOCK_SIZE;
                        let scx = cx.max(cy);
                        let scy = cx.min(cy);
                        let qf_val = quant_field[by * xsize_blocks + bx] as f32;
                        let qac = qf_val * params.scale;
                        let tx = bx / TILE_DIM_IN_BLOCKS;
                        let ty = by / TILE_DIM_IN_BLOCKS;
                        let ti = ty * cfl_map.xsize_tiles + tx;
                        let x_fac = ytox_ratio(cfl_map.ytox[ti]);
                        let b_fac = ytob_ratio(cfl_map.ytob[ti]);

                        // Forward DCT for Y first (needed for CfL residual on X/B).
                        let src_planes = [xyb_x, xyb_y, xyb_b];
                        let extract_and_dct = |ch: usize, out: &mut [f32]| {
                            VarDctEncoder::apply_dct(
                                src_planes[ch],
                                padded_width,
                                bx,
                                by,
                                raw_strat,
                                &mut out[..size],
                                encoder.profile.dct_pass_order_libjxl,
                            );
                        };
                        extract_and_dct(1, &mut y_dct);

                        for &c in &[1usize, 0, 2] {
                            if c == 1 {
                                dct_buf[..size].copy_from_slice(&y_dct[..size]);
                            } else {
                                extract_and_dct(c, &mut dct_buf);
                            }
                            let weights = quant_weights_for(custom_dq, raw_strat as usize, c);
                            let qm_mul = match c {
                                0 => x_qm_mul,
                                2 => b_qm_mul,
                                _ => 1.0,
                            };
                            let ch_w = match c {
                                1 => 1.0f32,
                                0 => 0.85,
                                _ => 0.55,
                            };
                            let cfl_r = if c == 0 {
                                x_fac
                            } else if c == 2 {
                                b_fac
                            } else {
                                0.0
                            };
                            for k in 0..size {
                                // Skip LLF / DC positions (always in top-left scx x scy of flat grid).
                                let (kx, ky) = if cx == 1 && cy == 1 {
                                    (k % 8, k / 8)
                                } else {
                                    let stride = scx * BLOCK_DIM;
                                    (k % stride, k / stride)
                                };
                                if kx < scx && ky < scy {
                                    continue;
                                }
                                let step = weights[k] / (qac * qm_mul).max(1e-9);
                                if step <= 1e-12 || !step.is_finite() {
                                    continue;
                                }
                                let src_val = if c == 1 {
                                    dct_buf[k]
                                } else {
                                    // Subtract reconstructed quantized Y CfL contribution.
                                    let qy = get_flat_coeff(
                                        &out_qac[1],
                                        bx - start_bx,
                                        by - start_by,
                                        gw,
                                        cx,
                                        cy,
                                        k,
                                    );
                                    let y_step =
                                        quant_weights_for(custom_dq, raw_strat as usize, 1)[k]
                                            / qac.max(1e-9);
                                    let dq_y = adjust_quant_bias(qy, 1) * y_step;
                                    dct_buf[k] - cfl_r * dq_y
                                };
                                let ideal = src_val / step;
                                let q_cur = get_flat_coeff(
                                    &out_qac[c],
                                    bx - start_bx,
                                    by - start_by,
                                    gw,
                                    cx,
                                    cy,
                                    k,
                                );
                                if q_cur == 0 {
                                    if ideal.abs() >= 0.25 {
                                        let nq = if ideal > 0.0 { 1 } else { -1 };
                                        let prio = ideal.abs() * step * ch_w * 1.25;
                                        cands.push(
                                            prio,
                                            CandMove {
                                                bx,
                                                by,
                                                c,
                                                k,
                                                new_q: nq,
                                            },
                                        );
                                    }
                                } else {
                                    // Trim toward zero (rate-saving)
                                    let trim_q = q_cur - q_cur.signum();
                                    let err_trim = (ideal - trim_q as f32).abs();
                                    if err_trim <= 0.95 {
                                        let prio = (1.0 - err_trim.min(0.95)) * step * ch_w;
                                        cands.push(
                                            prio,
                                            CandMove {
                                                bx,
                                                by,
                                                c,
                                                k,
                                                new_q: trim_q,
                                            },
                                        );
                                    }
                                    // Nudge away from zero if quantized short of ideal
                                    let diff = ideal - q_cur as f32;
                                    if diff.abs() >= 0.38
                                        && diff.signum() == (q_cur as f32).signum()
                                    {
                                        let nudged = q_cur + q_cur.signum();
                                        let prio = diff.abs() * step * ch_w;
                                        cands.push(
                                            prio,
                                            CandMove {
                                                bx,
                                                by,
                                                c,
                                                k,
                                                new_q: nudged,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }

                let mut accepted_in_group = 0usize;
                let mut toks = Vec::with_capacity(512);
                let mut full_blk = vec![0i32; 4096];
                let mut local_qac_view: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3] =
                    core::array::from_fn(|c| {
                        (0..gh)
                            .map(|ly| out_qac[c][ly * gw..(ly + 1) * gw].to_vec())
                            .collect()
                    });
                let mut local_nz_view: [Vec<Vec<u8>>; 3] = core::array::from_fn(|c| {
                    (0..gh)
                        .map(|ly| out_nz[c][ly * gw..(ly + 1) * gw].to_vec())
                        .collect()
                });
                let mut local_raw_nz_view: [Vec<Vec<u16>>; 3] = core::array::from_fn(|c| {
                    (0..gh)
                        .map(|ly| out_raw_nz[c][ly * gw..(ly + 1) * gw].to_vec())
                        .collect()
                });

                for mv in cands.into_rank_order() {
                    let cx = ac_strategy.covered_blocks_x(mv.bx, mv.by);
                    let cy = ac_strategy.covered_blocks_y(mv.bx, mv.by);
                    let lx = mv.bx - start_bx;
                    let ly = mv.by - start_by;
                    let ox = mv.bx - geom.cbx0;
                    let oy = mv.by - geom.cby0;

                    let old_q = get_flat_coeff(&out_qac[mv.c], lx, ly, gw, cx, cy, mv.k);
                    if old_q == mv.new_q {
                        continue;
                    }
                    let old_bits = measure_local_transform_bits(
                        &local_qac_view,
                        &local_nz_view,
                        &local_raw_nz_view,
                        ac_strategy,
                        quant_field,
                        mv.bx,
                        mv.by,
                        start_bx,
                        start_by,
                        xsize_blocks,
                        &bcm,
                        custom_orders.as_deref(),
                        used_orders,
                        &ans_cost,
                        &mut toks,
                        &mut full_blk,
                    );

                    // Apply candidate coeff to local views + crop buffer.
                    set_flat_coeff(&mut out_qac[mv.c], lx, ly, gw, cx, cy, mv.k, mv.new_q);
                    update_local_block_views(
                        mv.c,
                        lx,
                        ly,
                        ox,
                        oy,
                        gw,
                        cx,
                        cy,
                        &out_qac[mv.c],
                        &mut out_nz[mv.c],
                        &mut out_raw_nz[mv.c],
                        &mut local_qac_view[mv.c],
                        &mut local_nz_view[mv.c],
                        &mut local_raw_nz_view[mv.c],
                        &mut crop.sub_qac[mv.c],
                        old_q,
                        mv.new_q,
                    );

                    let new_bits = measure_local_transform_bits(
                        &local_qac_view,
                        &local_nz_view,
                        &local_raw_nz_view,
                        ac_strategy,
                        quant_field,
                        mv.bx,
                        mv.by,
                        start_bx,
                        start_by,
                        xsize_blocks,
                        &bcm,
                        custom_orders.as_deref(),
                        used_orders,
                        &ans_cost,
                        &mut toks,
                        &mut full_blk,
                    );
                    let Ok(pad_w2) = crop.reconstruct_linear(
                        encoder,
                        params,
                        dc_smooth,
                        ctx.overlay_xyb.as_ref(),
                        padded_width,
                    ) else {
                        // Revert
                        set_flat_coeff(&mut out_qac[mv.c], lx, ly, gw, cx, cy, mv.k, old_q);
                        update_local_block_views(
                            mv.c,
                            lx,
                            ly,
                            ox,
                            oy,
                            gw,
                            cx,
                            cy,
                            &out_qac[mv.c],
                            &mut out_nz[mv.c],
                            &mut out_raw_nz[mv.c],
                            &mut local_qac_view[mv.c],
                            &mut local_nz_view[mv.c],
                            &mut local_raw_nz_view[mv.c],
                            &mut crop.sub_qac[mv.c],
                            mv.new_q,
                            old_q,
                        );
                        continue;
                    };
                    let dr_pct = 100.0 * (new_bits - old_bits) / frame_bits;
                    let (ok, _net, cand_sc_opt) = crop.score_and_eval_with(
                        pad_w2,
                        &cur_sc,
                        dr_pct,
                        crop_s2_ref.as_ref(),
                        &mut crop_s2_sc,
                        &mut crop_obj,
                    );
                    if ok {
                        if let Some(cand_sc) = cand_sc_opt {
                            cur_sc = cand_sc;
                        }
                        accepted_in_group += 1;
                    } else {
                        // Revert
                        set_flat_coeff(&mut out_qac[mv.c], lx, ly, gw, cx, cy, mv.k, old_q);
                        update_local_block_views(
                            mv.c,
                            lx,
                            ly,
                            ox,
                            oy,
                            gw,
                            cx,
                            cy,
                            &out_qac[mv.c],
                            &mut out_nz[mv.c],
                            &mut out_raw_nz[mv.c],
                            &mut local_qac_view[mv.c],
                            &mut local_nz_view[mv.c],
                            &mut local_raw_nz_view[mv.c],
                            &mut crop.sub_qac[mv.c],
                            mv.new_q,
                            old_q,
                        );
                    }
                }

                // Stage 2.5b: Cropped Dual-Arbiter DC Polish in the same warm 384x384 crop!
                // Restrict interior range so adjacent parallel groups never conflict on 2x2
                // causal gradient predictor or 3x3 AdaptiveDCSmoothing neighborhoods.
                struct DcCand {
                    bx: usize,
                    by: usize,
                    c: usize,
                    new_q: i32,
                }
                let dc_bx0 = if start_bx == 0 { 0 } else { start_bx + 1 };
                let dc_bx1 = if end_bx == xsize_blocks {
                    end_bx
                } else {
                    end_bx.saturating_sub(1)
                };
                let dc_by0 = if start_by == 0 { 0 } else { start_by + 1 };
                let dc_by1 = if replace_gradient_dc {
                    dc_by0
                } else if end_by == ysize_blocks {
                    end_by
                } else {
                    end_by.saturating_sub(1)
                };
                let mut dc_cands = RankedMoves::new(dc_budget_per_group);
                for by in dc_by0..dc_by1 {
                    let oy = by - geom.cby0;
                    for bx in dc_bx0..dc_bx1 {
                        let ox = bx - geom.cbx0;
                        let fidx = by * xsize_blocks + bx;
                        let qy_cur = crop.sub_qdc[1][oy][ox] as f32;
                        let y_rec = qy_cur * deq_y_dc;
                        for &c in &[1usize, 0, 2] {
                            let cur_q = crop.sub_qdc[c][oy][ox];
                            let ideal = match c {
                                1 => transform_out.float_dc[1][fidx] * inv_dc[1],
                                0 => {
                                    (transform_out.float_dc[0][fidx] - cfl_x_dc * y_rec) * inv_dc[0]
                                }
                                _ => {
                                    (transform_out.float_dc[2][fidx] - cfl_b_dc * y_rec) * inv_dc[2]
                                }
                            };
                            let pred = local_dc_pred(&crop.sub_qdc[c], ox, oy, bx, by);
                            let res = cur_q - pred;
                            let ch_w = match c {
                                1 => 1.0f32,
                                0 => 0.85,
                                _ => 0.60,
                            };
                            // Rate-saving snap toward predictor (especially +-1/+-2 -> 0!)
                            if res != 0 && res.abs() <= 2 {
                                let snap_q = cur_q - res.signum();
                                let err = (ideal - snap_q as f32).abs();
                                if err <= 1.25 {
                                    let prio = (1.6 / (err + 0.35)) * ch_w;
                                    dc_cands.push(
                                        prio,
                                        DcCand {
                                            bx,
                                            by,
                                            c,
                                            new_q: snap_q,
                                        },
                                    );
                                }
                            }
                            // Distortion-fixing nudge toward ideal float DC
                            let diff = ideal - cur_q as f32;
                            if diff.abs() >= 0.42 {
                                let nudge_q = cur_q + if diff > 0.0 { 1 } else { -1 };
                                dc_cands.push(
                                    diff.abs() * 1.4 * ch_w,
                                    DcCand {
                                        bx,
                                        by,
                                        c,
                                        new_q: nudge_q,
                                    },
                                );
                            }
                        }
                    }
                }
                let mut accepted_dc_in_group = 0usize;
                for dmv in dc_cands.into_rank_order() {
                    let ox = dmv.bx - geom.cbx0;
                    let oy = dmv.by - geom.cby0;
                    let old_q = crop.sub_qdc[dmv.c][oy][ox];
                    if old_q == dmv.new_q {
                        continue;
                    }
                    let old_db = local_dc_2x2_bits(
                        &dc_emp,
                        dmv.c,
                        &crop.sub_qdc[dmv.c],
                        ox,
                        oy,
                        dmv.bx,
                        dmv.by,
                        xsize_blocks,
                        ysize_blocks,
                    );
                    crop.sub_qdc[dmv.c][oy][ox] = dmv.new_q;
                    let new_db = local_dc_2x2_bits(
                        &dc_emp,
                        dmv.c,
                        &crop.sub_qdc[dmv.c],
                        ox,
                        oy,
                        dmv.bx,
                        dmv.by,
                        xsize_blocks,
                        ysize_blocks,
                    );
                    let Ok(pad_w2) = crop.reconstruct_linear(
                        encoder,
                        params,
                        dc_smooth,
                        ctx.overlay_xyb.as_ref(),
                        padded_width,
                    ) else {
                        crop.sub_qdc[dmv.c][oy][ox] = old_q;
                        continue;
                    };
                    let dr_pct = 100.0 * (new_db - old_db) / frame_bits;
                    let (ok, _net, cand_sc_opt) = crop.score_and_eval_with(
                        pad_w2,
                        &cur_sc,
                        dr_pct,
                        crop_s2_ref.as_ref(),
                        &mut crop_s2_sc,
                        &mut crop_obj,
                    );
                    if ok {
                        if let Some(cand_sc) = cand_sc_opt {
                            cur_sc = cand_sc;
                        }
                        let lx = dmv.bx - start_bx;
                        let ly = dmv.by - start_by;
                        out_qdc[dmv.c][ly * gw + lx] = dmv.new_q;
                        accepted_dc_in_group += 1;
                    } else {
                        crop.sub_qdc[dmv.c][oy][ox] = old_q;
                    }
                }

                GroupPolishEdit {
                    start_bx,
                    start_by,
                    gw,
                    gh,
                    qac: out_qac,
                    nz: out_nz,
                    rnz: out_raw_nz,
                    qdc: out_qdc,
                    ac_wins: accepted_in_group,
                    dc_wins: accepted_dc_in_group,
                }
            });

        let total_ac_wins: usize = group_edits.iter().map(|g| g.ac_wins).sum();
        let total_dc_wins: usize = group_edits.iter().map(|g| g.dc_wins).sum();
        if total_ac_wins > 0 || total_dc_wins > 0 {
            // Swap AC block edits in-place with `group_edits` so `ge.qac`/`nz`/`rnz` hold the
            // original block values for exact zero-clone rollback (`-146 MiB` at 12 MP).
            let saved_qdc = transform_out.quant_dc.clone();
            for ge in &mut group_edits {
                if ge.ac_wins > 0 {
                    for c in 0..3 {
                        for ly in 0..ge.gh {
                            for lx in 0..ge.gw {
                                let i = ly * ge.gw + lx;
                                core::mem::swap(
                                    &mut transform_out.quant_ac[c][ge.start_by + ly]
                                        [ge.start_bx + lx],
                                    &mut ge.qac[c][i],
                                );
                                core::mem::swap(
                                    &mut transform_out.nzeros[c][ge.start_by + ly]
                                        [ge.start_bx + lx],
                                    &mut ge.nz[c][i],
                                );
                                core::mem::swap(
                                    &mut transform_out.raw_nzeros[c][ge.start_by + ly]
                                        [ge.start_bx + lx],
                                    &mut ge.rnz[c][i],
                                );
                            }
                        }
                    }
                }
                if ge.dc_wins > 0 {
                    for c in 0..3 {
                        for ly in 0..ge.gh {
                            for lx in 0..ge.gw {
                                let i = ly * ge.gw + lx;
                                transform_out.quant_dc[c][ge.start_by + ly][ge.start_bx + lx] =
                                    ge.qdc[c][i];
                            }
                        }
                    }
                }
            }
            let cand_dc_emp_opt = (total_dc_wins > 0).then(|| {
                DcEntropyModel::from_dc(&transform_out.quant_dc, xsize_blocks, ysize_blocks, true)
            });
            let active_dc_emp = cand_dc_emp_opt.as_ref().unwrap_or(&dc_emp);
            let (nl, nb) = ctx.eval_full(
                obj,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                active_dc_emp,
                false,
                &mut combined_block_map,
            )?;
            let dr = 100.0 * (nb / cur_bits.max(1.0)).ln();
            let (ok, net) = obj.eval_move(&cur_losses, &nl, dr);
            if trace {
                std::eprintln!(
                    "  [M2:polish] ac={total_ac_wins} dc={total_dc_wins} dr={dr:+.2}% net={net:+.2}% {}",
                    if ok { "ACCEPT" } else { "REVERT" }
                );
            }
            if ok {
                cur_losses = nl;
                cur_bits = nb;
                if let Some(ndc) = cand_dc_emp_opt {
                    dc_emp = ndc;
                }
            } else {
                transform_out.quant_dc = saved_qdc;
                let mut revert_ac = true;
                if total_ac_wins > 0 && total_dc_wins > 0 {
                    // Retry AC-only polish before reverting completely.
                    let (nl_ac, nb_ac) = ctx.eval_full(
                        obj,
                        params,
                        quant_field,
                        cfl_map,
                        ac_strategy,
                        transform_out,
                        &cur_sharp,
                        &bcm,
                        custom_orders.as_deref(),
                        used_orders,
                        &ans_cost,
                        &dc_emp,
                        false,
                        &mut combined_block_map,
                    )?;
                    let dr_ac = 100.0 * (nb_ac / cur_bits.max(1.0)).ln();
                    let (ok_ac, net_ac) = obj.eval_move(&cur_losses, &nl_ac, dr_ac);
                    if ok_ac {
                        if trace {
                            std::eprintln!(
                                "  [M2:polish] AC-only fallback ACCEPT ac={total_ac_wins} dr={dr_ac:+.2}% net={net_ac:+.2}%"
                            );
                        }
                        cur_losses = nl_ac;
                        cur_bits = nb_ac;
                        revert_ac = false;
                    }
                }
                if revert_ac {
                    for ge in &mut group_edits {
                        if ge.ac_wins > 0 {
                            for c in 0..3 {
                                for ly in 0..ge.gh {
                                    for lx in 0..ge.gw {
                                        let i = ly * ge.gw + lx;
                                        core::mem::swap(
                                            &mut transform_out.quant_ac[c][ge.start_by + ly]
                                                [ge.start_bx + lx],
                                            &mut ge.qac[c][i],
                                        );
                                        core::mem::swap(
                                            &mut transform_out.nzeros[c][ge.start_by + ly]
                                                [ge.start_bx + lx],
                                            &mut ge.nz[c][i],
                                        );
                                        core::mem::swap(
                                            &mut transform_out.raw_nzeros[c][ge.start_by + ly]
                                                [ge.start_bx + lx],
                                            &mut ge.rnz[c][i],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    state.cur_sharp = cur_sharp;
    state.cur_losses = cur_losses;
    state.cur_bits = cur_bits;
    state.combined_block_map = combined_block_map;
    state.active_dc_knobs = active_dc_knobs;
    state.put_entropy(EntropyCache {
        bcm,
        custom_orders,
        used_orders,
        ans_cost,
        dc_emp,
    });
    state.recompute_decode_cost(ctx);
    Ok(())
}

/// Stage 2.5c: Post-Mode-2 multi-IQA dense adjoint polish (unlocks/relocks `obj_arc` safely).
pub(super) fn pass_adjoint_polish<'g>(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    obj_arc: &'g Arc<Mutex<IqaObjective>>,
    mut obj_guard: MutexGuard<'g, IqaObjective>,
) -> Result<MutexGuard<'g, IqaObjective>> {
    let encoder = ctx.encoder;
    let width = ctx.width;
    let height = ctx.height;
    let padded_width = ctx.padded_width;
    let padded_height = ctx.padded_height;
    let xsize_blocks = ctx.xsize_blocks;
    let ysize_blocks = ctx.ysize_blocks;
    let num_blocks = ctx.num_blocks;
    let n_vis = ctx.n_vis;
    let need_s2_scalar = ctx.need_s2_scalar;
    let xyb_x = ctx.xyb_x;
    let xyb_y = ctx.xyb_y;
    let xyb_b = ctx.xyb_b;
    let knobs = &ctx.knobs.clone();
    let constraints = ctx.constraints;
    let trace = ctx.trace;
    let stop = ctx.stop;
    let patches_data = ctx.patches_data;
    let splines_data = ctx.splines_data;
    let EntropyCache {
        mut bcm,
        mut custom_orders,
        mut used_orders,
        mut ans_cost,
        mut dc_emp,
    } = state.take_entropy(ctx)?;
    let params = &mut *state.params;
    let quant_field = &mut *state.quant_field;
    let cfl_map = &mut *state.cfl_map;
    let ac_strategy = &mut *state.ac_strategy;
    let transform_out = &mut *state.transform_out;
    let epf_sharpness = &mut *state.epf_sharpness;
    let mut cur_sharp = core::mem::take(&mut state.cur_sharp);
    let mut cur_losses = core::mem::take(&mut state.cur_losses);
    let mut cur_bits = state.cur_bits;
    let mut combined_block_map = core::mem::take(&mut state.combined_block_map);
    let mut active_dc_knobs = state.active_dc_knobs;
    // -------------------------------------------------------------------
    // Stage 2.5c (Optional): Post-Mode-2 Multi-IQA Dense Adjoint Polish
    //            Runs when `knobs.adj_iters > 0`, verified & rollback-guarded
    //            against the full active `IqaObjective`!
    // -------------------------------------------------------------------
    if knobs.adj_iters > 0 {
        crate::error::check_stop(stop)?;
        let saved_qdc = transform_out.quant_dc.clone();
        let saved_qac = CompactQuantAc::from_quant_ac(&transform_out.quant_ac);
        let saved_nz = transform_out.nzeros.clone();
        let saved_rnz = transform_out.raw_nzeros.clone();
        let saved_cfl = cfl_map.clone();

        // Shed idle full-frame Mode 2 scratch (`ssim2_scratch` + `recon_r/g/b`, ~605 MiB at 12 MP)
        // before allocating `Ssim2AdjointScratch`, and shed external oracle references if a tight
        // `MemoryBudget` is active.
        ctx.release_transient_scratch();
        if let Some(cap) = obj_guard.memory_budget.max_working_bytes {
            let ref_bytes = obj_guard.estimated_reference_bytes(width, height);
            if ref_bytes > 0
                && (ctx.padded_n as u64)
                    .saturating_mul(160)
                    .saturating_add(ref_bytes)
                    > cap
            {
                obj_guard.release_references();
            }
        }

        // Save calibrated slopes before `optimize_coeffs_ssim2_adjoint_with_ref` calls
        // `obj_guard.prepare_reference(...)` (which resets slopes to 0.0)!
        let saved_s2_slope = obj_guard.ssim2_slope;
        let saved_term_slopes: Vec<f64> = obj_guard.terms.iter().map(|t| t.slope).collect();

        // Release `obj` mutex cleanly while `optimize_coeffs_ssim2_adjoint_with_ref` queries
        // `current_rdo_objective()` for spatial map steering & exact calibrated trust-region!
        // Force `adj_use_exact_lam = true` so `lam` is freshly calibrated on the post-Stage-2.5
        // Mode 2 state rather than stale pre-Mode-2 `ctx.ssim2_global_lambda`.
        let mut adj_knobs = *knobs;
        adj_knobs.adj_iters = ctx.budget.scale_iter_budget(knobs.adj_iters, 2);
        adj_knobs.adj_use_exact_lam = true;
        drop(obj_guard);
        let adj_res = encoder.optimize_coeffs_ssim2_adjoint_with_ref(
            ctx.linear_rgb,
            width,
            height,
            padded_width,
            padded_height,
            xsize_blocks,
            ysize_blocks,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            Some(&cur_sharp),
            patches_data,
            splines_data,
            transform_out,
            ctx.ssim2_global_lambda,
            &adj_knobs,
            stop,
            ctx.ssim2_ref.as_ref(),
        );
        obj_guard = obj_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        obj_guard.ssim2_slope = saved_s2_slope;
        for (t, s) in obj_guard.terms.iter_mut().zip(saved_term_slopes) {
            t.slope = s;
        }
        adj_res?;

        let (abcm, aco, auo, aac, adc) = rebuild_entropy_models(
            encoder,
            transform_out,
            ac_strategy,
            quant_field,
            params,
            xsize_blocks,
            ysize_blocks,
            knobs,
        )?;
        let (nl, nb) = ctx.eval_full(
            &mut obj_guard,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            transform_out,
            &cur_sharp,
            &abcm,
            aco.as_deref(),
            auo,
            &aac,
            &adc,
            false,
            &mut combined_block_map,
        )?;
        let dr = 100.0 * (nb / cur_bits.max(1.0)).ln();
        let (ok, net) = obj_guard.eval_move(&cur_losses, &nl, dr);
        if trace {
            std::eprintln!(
                "  [M2:adj iters={}] dr={dr:+.2}% net={net:+.2}% {}",
                knobs.adj_iters,
                if ok { "ACCEPT" } else { "REVERT" }
            );
        }
        if ok {
            cur_losses = nl;
            cur_bits = nb;
            bcm = abcm;
            custom_orders = aco;
            used_orders = auo;
            ans_cost = aac;
            dc_emp = adc;
            // Post-adjoint 1D-raster zero-AC `quant_field` snapping: newly all-zero blocks
            // snap their `qf` to their raster neighbor, verified via `eval_full` for exact
            // EPF `inv_sigma` + `AcMetadata` bit accounting!
            if knobs.adj_post_qf_snap {
                let mut cand_qf = quant_field.to_vec();
                let mut snapped = 0usize;
                let dc_w = super::super::common::DC_GROUP_DIM_IN_BLOCKS;
                let x_dc_g = super::super::common::div_ceil(xsize_blocks, dc_w);
                let y_dc_g = super::super::common::div_ceil(ysize_blocks, dc_w);
                for dgy in 0..y_dc_g {
                    let sy0 = dgy * dc_w;
                    let sy1 = (sy0 + dc_w).min(ysize_blocks);
                    for dgx in 0..x_dc_g {
                        let sx0 = dgx * dc_w;
                        let sx1 = (sx0 + dc_w).min(xsize_blocks);
                        let mut prev_qf: Option<u8> = None;
                        for by in sy0..sy1 {
                            for bx in sx0..sx1 {
                                if !ac_strategy.is_first(bx, by) {
                                    continue;
                                }
                                let orig_qf = cand_qf[by * xsize_blocks + bx];
                                let all_zero = transform_out.raw_nzeros[0][by][bx] == 0
                                    && transform_out.raw_nzeros[1][by][bx] == 0
                                    && transform_out.raw_nzeros[2][by][bx] == 0;
                                let new_qf = if all_zero {
                                    prev_qf.unwrap_or(orig_qf)
                                } else {
                                    orig_qf
                                };
                                if new_qf != orig_qf {
                                    snapped += 1;
                                    let cx = ac_strategy.covered_blocks_x(bx, by);
                                    let cy = ac_strategy.covered_blocks_y(bx, by);
                                    for dy in 0..cy {
                                        let row = (by + dy) * xsize_blocks + bx;
                                        for dx in 0..cx {
                                            cand_qf[row + dx] = new_qf;
                                        }
                                    }
                                }
                                prev_qf = Some(new_qf);
                            }
                        }
                    }
                }
                if snapped > 0 {
                    let (sbcm, sco, suo, sac, sdc) = rebuild_entropy_models(
                        encoder,
                        transform_out,
                        ac_strategy,
                        &cand_qf,
                        params,
                        xsize_blocks,
                        ysize_blocks,
                        knobs,
                    )?;
                    let (sl, sb) = ctx.eval_full(
                        &mut obj_guard,
                        params,
                        &cand_qf,
                        cfl_map,
                        ac_strategy,
                        transform_out,
                        &cur_sharp,
                        &sbcm,
                        sco.as_deref(),
                        suo,
                        &sac,
                        &sdc,
                        false,
                        &mut combined_block_map,
                    )?;
                    let sdr = 100.0 * (sb / cur_bits.max(1.0)).ln();
                    let (sok, snet) = obj_guard.eval_move(&cur_losses, &sl, sdr);
                    if sok {
                        quant_field.copy_from_slice(&cand_qf);
                        cur_losses = sl;
                        cur_bits = sb;
                        bcm = sbcm;
                        custom_orders = sco;
                        used_orders = suo;
                        ans_cost = sac;
                        dc_emp = sdc;
                        if trace {
                            std::eprintln!(
                                "  [M2:adj-qfsnap] snapped={snapped} dr={sdr:+.2}% net={snet:+.2}%",
                            );
                        }
                    }
                }
            }
        } else {
            transform_out.quant_dc = saved_qdc;
            saved_qac.restore_into(&mut transform_out.quant_ac);
            transform_out.nzeros = saved_nz;
            transform_out.raw_nzeros = saved_rnz;
            *cfl_map = saved_cfl;
        }
    }

    state.cur_sharp = cur_sharp;
    state.cur_losses = cur_losses;
    state.cur_bits = cur_bits;
    state.combined_block_map = combined_block_map;
    state.active_dc_knobs = active_dc_knobs;
    state.put_entropy(EntropyCache {
        bcm,
        custom_orders,
        used_orders,
        ans_cost,
        dc_emp,
    });
    state.recompute_decode_cost(ctx);
    Ok(obj_guard)
}

#[allow(clippy::too_many_arguments)]
fn mode2_layout_pass(
    encoder: &VarDctEncoder,
    obj_ro: &IqaObjective,
    linear_rgb: &[f32],
    width: usize,
    height: usize,
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    padded_width: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    params: &DistanceParams,
    quant_field: &mut [u8],
    cfl_map: &CflMap,
    ac_strategy: &mut AcStrategyMap,
    transform_out: &mut TransformOutput,
    cur_sharp: &[u8],
    bcm: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    ans_cost: &AnsCostTable,
    dc_emp: &DcEntropyModel,
    cur_bits: f64,
    sw: usize,
    sh: usize,
    ph_x: usize,
    ph_y: usize,
    plans: &[&[(usize, usize, u8)]],
    need_s2_scalar: bool,
    dc_smooth: bool,
    overlay_xyb: Option<&[Vec<f32>; 3]>,
) -> usize {
    if xsize_blocks < ph_x + sw || ysize_blocks < ph_y + sh {
        return 0;
    }
    let mut sites: Vec<(usize, usize)> = Vec::new();
    let mut sy = ph_y;
    while sy + sh <= ysize_blocks {
        let mut sx = ph_x;
        while sx + sw <= xsize_blocks {
            if site_is_closed(ac_strategy, sx, sy, sw, sh) {
                sites.push((sx, sy));
            }
            sx += sw;
        }
        sy += sh;
    }
    if sites.is_empty() {
        return 0;
    }
    let frame_bits = cur_bits.max(1.0);
    let max_par_crops = obj_ro
        .memory_budget
        .effective_crop_parallelism(16 * 1024 * 1024, crate::parallel::effective_threads());
    let results: Vec<Option<(usize, usize, usize, u8, GroupTransformResult)>> =
        crate::parallel::parallel_map_bounded(sites.len(), max_par_crops, |idx| {
            let (sx, sy) = sites[idx];
            let geom = CropGeom::from_site(
                ac_strategy,
                sx,
                sy,
                sw,
                sh,
                2,
                xsize_blocks,
                ysize_blocks,
                width,
                height,
            );
            let (ref_planes, ref_inter) = slice_ref_crop(linear_rgb, width, geom);
            let area_share = geom.area_share(width, height);
            let mut crop_obj = obj_ro.prepare_crop_evaluator(
                [&ref_planes[0], &ref_planes[1], &ref_planes[2]],
                geom.pw,
                geom.ph,
                area_share,
            );
            let crop_s2_ref = if need_s2_scalar {
                Ssim2Ref::new_interleaved(&ref_inter, geom.pw, geom.ph, encoder.intensity_target)
            } else {
                None
            };
            let mut crop_s2_sc = crop_s2_ref
                .as_ref()
                .map(|_| Ssim2Scratch::new(geom.pw, geom.ph));

            let mut crop = LocalCropBuffers::from_frame(
                geom,
                ac_strategy,
                quant_field,
                cur_sharp,
                cfl_map,
                transform_out,
                xsize_blocks,
            );
            let pad_w = crop
                .reconstruct_linear(encoder, params, dc_smooth, overlay_xyb, padded_width)
                .ok()?;
            let cur_sc =
                crop.score_with(pad_w, crop_s2_ref.as_ref(), &mut crop_s2_sc, &mut crop_obj);
            let cur_site_bits = measure_site_bits(
                ac_strategy,
                quant_field,
                &transform_out.quant_dc,
                &transform_out.quant_ac,
                &transform_out.nzeros,
                &transform_out.raw_nzeros,
                sx,
                sy,
                sw,
                sh,
                xsize_blocks,
                ysize_blocks,
                bcm,
                custom_orders,
                used_orders,
                ans_cost,
                dc_emp,
            );

            let med_q = site_median_qf(quant_field, sx, sy, sw, sh, xsize_blocks);
            let ox = sx - geom.cbx0;
            let oy = sy - geom.cby0;
            let bw = geom.bw();

            let mut best_net = 0.0f64;
            let mut best_win: Option<(usize, u8, GroupTransformResult)> = None;

            for (pi, plan) in plans.iter().enumerate() {
                // Skip if current layout already matches this plan.
                let already_matches = plan.iter().all(|&(dx, dy, st)| {
                    ac_strategy.is_first(sx + dx, sy + dy)
                        && ac_strategy.raw_strategy(sx + dx, sy + dy) == st
                });
                if already_matches {
                    continue;
                }
                let mut trial_acs = AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks);
                let mut trial_qf = quant_field.to_vec();
                for iy in 0..sh {
                    for ix in 0..sw {
                        crop.sub_acs.set(ox + ix, oy + iy, RAW_STRATEGY_DCT8);
                    }
                }
                for &(dx, dy, st) in *plan {
                    trial_acs.set(sx + dx, sy + dy, st);
                    crop.sub_acs.set_crop_local(ox + dx, oy + dy, st);
                    let tcx = trial_acs.covered_blocks_x(sx + dx, sy + dy);
                    let tcy = trial_acs.covered_blocks_y(sx + dx, sy + dy);
                    let q_use = if tcx * tcy == 1 {
                        quant_field[(sy + dy) * xsize_blocks + (sx + dx)]
                    } else {
                        site_median_qf(quant_field, sx + dx, sy + dy, tcx, tcy, xsize_blocks)
                    };
                    for iy in 0..tcy {
                        for ix in 0..tcx {
                            trial_qf[(sy + dy + iy) * xsize_blocks + (sx + dx + ix)] = q_use;
                            crop.sub_qf[(oy + dy + iy) * bw + (ox + dx + ix)] = q_use;
                        }
                    }
                }
                let mut res = GroupTransformResult::new(sx, sy, sw, sh);
                encoder.transform_blocks_into(
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    params,
                    &trial_qf,
                    cfl_map,
                    &trial_acs,
                    sy,
                    sy + sh,
                    sx,
                    sx + sw,
                    &mut res,
                );
                scatter_group_into_crop(&res, &mut crop);
                let pad_w2 = crop
                    .reconstruct_linear(encoder, params, dc_smooth, overlay_xyb, padded_width)
                    .ok()?;
                let cand_site_bits = measure_candidate_site_bits(
                    &trial_acs,
                    &trial_qf,
                    &transform_out.quant_dc,
                    &res,
                    sx,
                    sy,
                    sw,
                    sh,
                    xsize_blocks,
                    ysize_blocks,
                    bcm,
                    custom_orders,
                    used_orders,
                    ans_cost,
                    dc_emp,
                );
                let dr_pct = 100.0 * (cand_site_bits - cur_site_bits) / frame_bits;
                let (ok, net, _) = crop.score_and_eval_with(
                    pad_w2,
                    &cur_sc,
                    dr_pct,
                    crop_s2_ref.as_ref(),
                    &mut crop_s2_sc,
                    &mut crop_obj,
                );
                if ok && net > best_net {
                    best_net = net;
                    best_win = Some((pi, med_q, res));
                }
            }
            best_win.map(|(pi, q, res)| (sx, sy, pi, q, res))
        });

    let mut wins = 0usize;
    for win in results.into_iter().flatten() {
        let (sx, sy, pi, _med_q, res) = win;
        for &(dx, dy, st) in plans[pi] {
            ac_strategy.set(sx + dx, sy + dy, st);
            let tcx = ac_strategy.covered_blocks_x(sx + dx, sy + dy);
            let tcy = ac_strategy.covered_blocks_y(sx + dx, sy + dy);
            if tcx * tcy > 1 {
                let q_use = site_median_qf(quant_field, sx + dx, sy + dy, tcx, tcy, xsize_blocks);
                for iy in 0..tcy {
                    for ix in 0..tcx {
                        quant_field[(sy + dy + iy) * xsize_blocks + (sx + dx + ix)] = q_use;
                    }
                }
            }
        }
        scatter_group_result(&res, transform_out);
        wins += 1;
    }
    wins
}

/// Pass C: Exact-arbitrated 1x1-block sharp-edge transform race on the worst-error
/// 1x1 blocks (`{DCT8, DCT4X8, DCT8X4, DCT4X4, DCT2X2, IDENTITY/Hornuss, AFV0..3}`),
/// executed in 4 checkerboard parities for 100% disjoint 2x2 DC predictor windows.
#[allow(clippy::too_many_arguments)]
fn mode2_sub8x8_pass(
    encoder: &VarDctEncoder,
    obj_ro: &IqaObjective,
    linear_rgb: &[f32],
    width: usize,
    height: usize,
    xyb_x: &[f32],
    xyb_y: &[f32],
    xyb_b: &[f32],
    padded_width: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    params: &DistanceParams,
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &mut AcStrategyMap,
    transform_out: &mut TransformOutput,
    cur_sharp: &[u8],
    combined_block_map: &[f32],
    bcm: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    ans_cost: &AnsCostTable,
    dc_emp: &DcEntropyModel,
    cur_bits: f64,
    need_s2_scalar: bool,
    dc_smooth: bool,
    overlay_xyb: Option<&[Vec<f32>; 3]>,
) -> usize {
    const SUB_STRATS: &[u8] = &[
        RAW_STRATEGY_DCT8,
        RAW_STRATEGY_DCT4X8,
        RAW_STRATEGY_DCT8X4,
        RAW_STRATEGY_DCT4X4,
        RAW_STRATEGY_DCT2X2,
        RAW_STRATEGY_IDENTITY,
        RAW_STRATEGY_AFV0,
        RAW_STRATEGY_AFV1,
        RAW_STRATEGY_AFV2,
        RAW_STRATEGY_AFV3,
    ];
    let mut blk_scores: Vec<(f32, usize, usize)> = Vec::new();
    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            if ac_strategy.is_first(bx, by)
                && ac_strategy.covered_blocks_x(bx, by) == 1
                && ac_strategy.covered_blocks_y(bx, by) == 1
            {
                let err = combined_block_map
                    .get(by * xsize_blocks + bx)
                    .copied()
                    .unwrap_or(0.0);
                blk_scores.push((err, bx, by));
            }
        }
    }
    if blk_scores.is_empty() {
        return 0;
    }
    blk_scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal));
    let k_sub = (blk_scores.len() / 5).clamp(16, 192).min(blk_scores.len());
    blk_scores.truncate(k_sub);

    let frame_bits = cur_bits.max(1.0);
    let mut total_wins = 0usize;
    for parity in 0..4usize {
        let px = parity & 1;
        let py = (parity >> 1) & 1;
        let batch: Vec<(usize, usize)> = blk_scores
            .iter()
            .filter(|&&(_, bx, by)| (bx & 1) == px && (by & 1) == py)
            .map(|&(_, bx, by)| (bx, by))
            .collect();
        if batch.is_empty() {
            continue;
        }
        let max_par_crops = obj_ro
            .memory_budget
            .effective_crop_parallelism(16 * 1024 * 1024, crate::parallel::effective_threads());
        let results: Vec<Option<(usize, usize, u8, GroupTransformResult)>> =
            crate::parallel::parallel_map_bounded(batch.len(), max_par_crops, |idx| {
                let (sx, sy) = batch[idx];
                let cur_st = ac_strategy.raw_strategy(sx, sy);
                let geom = CropGeom::from_site(
                    ac_strategy,
                    sx,
                    sy,
                    1,
                    1,
                    2,
                    xsize_blocks,
                    ysize_blocks,
                    width,
                    height,
                );
                let (ref_planes, ref_inter) = slice_ref_crop(linear_rgb, width, geom);
                let area_share = geom.area_share(width, height);
                let mut crop_obj = obj_ro.prepare_crop_evaluator(
                    [&ref_planes[0], &ref_planes[1], &ref_planes[2]],
                    geom.pw,
                    geom.ph,
                    area_share,
                );
                let crop_s2_ref = if need_s2_scalar {
                    Ssim2Ref::new_interleaved(
                        &ref_inter,
                        geom.pw,
                        geom.ph,
                        encoder.intensity_target,
                    )
                } else {
                    None
                };
                let mut crop_s2_sc = crop_s2_ref
                    .as_ref()
                    .map(|_| Ssim2Scratch::new(geom.pw, geom.ph));

                let mut crop = LocalCropBuffers::from_frame(
                    geom,
                    ac_strategy,
                    quant_field,
                    cur_sharp,
                    cfl_map,
                    transform_out,
                    xsize_blocks,
                );
                let pad_w = crop
                    .reconstruct_linear(encoder, params, dc_smooth, overlay_xyb, padded_width)
                    .ok()?;
                let cur_sc =
                    crop.score_with(pad_w, crop_s2_ref.as_ref(), &mut crop_s2_sc, &mut crop_obj);
                let cur_strat_pen = if cur_st == RAW_STRATEGY_DCT8 {
                    0.0
                } else {
                    2.5
                };
                let cur_site_bits = measure_site_bits(
                    ac_strategy,
                    quant_field,
                    &transform_out.quant_dc,
                    &transform_out.quant_ac,
                    &transform_out.nzeros,
                    &transform_out.raw_nzeros,
                    sx,
                    sy,
                    1,
                    1,
                    xsize_blocks,
                    ysize_blocks,
                    bcm,
                    custom_orders,
                    used_orders,
                    ans_cost,
                    dc_emp,
                ) + cur_strat_pen;

                let ox = sx - geom.cbx0;
                let oy = sy - geom.cby0;
                let mut trial_acs = AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks);
                let mut best_net = 0.0f64;
                let mut best_win: Option<(u8, GroupTransformResult)> = None;

                for &cand_st in SUB_STRATS {
                    if cand_st == cur_st {
                        continue;
                    }
                    trial_acs.set(sx, sy, cand_st);
                    crop.sub_acs.set(ox, oy, cand_st);
                    let mut res = GroupTransformResult::new(sx, sy, 1, 1);
                    encoder.transform_blocks_into(
                        xyb_x,
                        xyb_y,
                        xyb_b,
                        padded_width,
                        xsize_blocks,
                        params,
                        quant_field,
                        cfl_map,
                        &trial_acs,
                        sy,
                        sy + 1,
                        sx,
                        sx + 1,
                        &mut res,
                    );
                    scatter_group_into_crop(&res, &mut crop);
                    let pad_w2 = crop
                        .reconstruct_linear(encoder, params, dc_smooth, overlay_xyb, padded_width)
                        .ok()?;
                    let cand_strat_pen = if cand_st == RAW_STRATEGY_DCT8 {
                        0.0
                    } else {
                        2.5
                    };
                    let cand_site_bits = measure_candidate_site_bits(
                        &trial_acs,
                        quant_field,
                        &transform_out.quant_dc,
                        &res,
                        sx,
                        sy,
                        1,
                        1,
                        xsize_blocks,
                        ysize_blocks,
                        bcm,
                        custom_orders,
                        used_orders,
                        ans_cost,
                        dc_emp,
                    ) + cand_strat_pen;
                    let dr_pct = 100.0 * (cand_site_bits - cur_site_bits) / frame_bits;
                    let (ok, net, _) = crop.score_and_eval_with(
                        pad_w2,
                        &cur_sc,
                        dr_pct,
                        crop_s2_ref.as_ref(),
                        &mut crop_s2_sc,
                        &mut crop_obj,
                    );
                    if ok && net > best_net {
                        best_net = net;
                        best_win = Some((cand_st, res));
                    }
                }
                best_win.map(|(st, res)| (sx, sy, st, res))
            });

        for win in results.into_iter().flatten() {
            let (sx, sy, st, res) = win;
            ac_strategy.set(sx, sy, st);
            scatter_group_result(&res, transform_out);
            total_wins += 1;
        }
    }
    total_wins
}
