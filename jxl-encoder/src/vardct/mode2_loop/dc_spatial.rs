// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Spatial DC polish on the writer's selected predictor and entropy model.

#[cfg(feature = "adaptive-rdo-polish")]
pub(in crate::vardct) mod source;

use super::super::bitstream::{PreparedVarDctFrame, build_vardct_dc_stream_image};
use super::super::common::{BLOCK_DIM, DC_GROUP_DIM_IN_BLOCKS};
use super::super::dc_entropy_refit::{LiteralPrices, Trial, choose_level};
use super::super::dc_tree_rate::DcTreeRate;
use super::super::encoder::VarDctEncoder;
use super::super::entropy_code::BuiltEntropyCode;
use super::super::rdo_oracle::{IqaObjective, current_rdo_objective};
use super::super::reconstruct::{
    gab_smooth_visible, normalize_metric_rgb, reconstruct_xyb, xyb_to_linear_rgb_planar,
};
use super::super::ssim2_rdo::{Ssim2Ref, Ssim2Scratch};
use super::crop::{CropGeom, LocalCropBuffers, slice_ref_crop};
use crate::budget::MemoryBudget;
use crate::entropy_coding::encode_ans::{OwnedAnsEntropyCode, refit_literal_distributions};
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};
use crate::modular::predictor::WeightedPredictorParams;
use crate::modular::tree::tree_from_wire_tokens;
use crate::modular::tree_learn::{WpCacheMode, collect_residuals_with_tree_offset_with_budget_wp};
use crate::modular::tree_revisit::TreeRaster;
use alloc::vec::Vec;

const TILE_BLOCKS: usize = 32;
const HALO_BLOCKS: usize = 8;
const CHANNELS: [usize; 3] = [1, 0, 2];

pub(in crate::vardct) fn enabled() -> bool {
    matches!(
        std::env::var("IMAZEN_JXLRDO_DC_ENTROPY_REFIT").as_deref(),
        Ok("spatial-tree-v1" | "spatial-tree-replace-v1" | "spatial-tree-fast-v1")
    )
}

pub(super) fn calibration_only() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT").as_deref()
        == Some("spatial-tree-fast-v1".as_ref())
}

pub(super) fn replaces_gradient_polish() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT").as_deref()
        == Some("spatial-tree-replace-v1".as_ref())
}

pub(in crate::vardct) struct SelectedModel<'a> {
    pub tree_tokens: &'a [(u32, u32)],
    pub wp: &'a WeightedPredictorParams,
    pub dc_tokens: &'a [Vec<Token>],
    pub metadata: &'a [Vec<Token>],
    pub code: &'a OwnedAnsEntropyCode,
}

pub(in crate::vardct) struct Proposal {
    pub tokens: Vec<Vec<Token>>,
    pub code: BuiltEntropyCode<'static>,
    pub levels: super::super::transform::DcLevels,
}

pub(in crate::vardct) struct OriginalDc<'a> {
    pub levels: &'a super::super::transform::DcLevels,
    pub native_loss: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(in crate::vardct) fn polish(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    source_dc: &[Vec<f32>; 3],
    source: &[[f32; 3]],
    model: SelectedModel<'_>,
    frame_bits: usize,
    original: Option<OriginalDc<'_>>,
    measure_saving: impl Fn(&BuiltEntropyCode<'_>, &[Vec<Token>]) -> Result<Option<usize>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<Proposal>> {
    let trace =
        std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref() == Some("1".as_ref());
    let Some(objective) = current_rdo_objective() else {
        return Ok(None);
    };
    let mut objective = objective
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !objective.has_valid_slope() || objective.prepared_dims != (frame.width, frame.height) {
        if trace {
            eprintln!("spatial_dc skipped=no-calibrated-objective");
        }
        return Ok(None);
    }
    let Some(tree) = tree_from_wire_tokens(model.tree_tokens) else {
        return Ok(None);
    };
    if tree
        .iter()
        .any(|node| node.property < 0 && node.multiplier != 1)
    {
        return Ok(None);
    }
    let xb = frame.xsize_blocks;
    let yb = frame.ysize_blocks;
    if source.len() != frame.width * frame.height || source_dc.iter().any(|p| p.len() != xb * yb) {
        return Ok(None);
    }
    let pix = source.as_flattened();
    let budget = encoder.budget.as_ref();
    // Both quantized DC planes, group levels, repriced tokens and two banks
    // of checkpoint histories. Per-crop pixel buffers have a separate guard.
    let _group_guard = MemoryBudget::reserve_opt(budget, xb as u64 * yb as u64 * 144)?;
    let mut levels = frame.quant_dc.clone();
    let prices = LiteralPrices::new(model.code);
    let params = frame.params;
    let scales = params
        .inv_dc_quant
        .map(|inv| inv * params.scale_dc * (1u32 << params.extra_dc_precision) as f32);
    let cfl = params.dc_cfl_factors();
    let dc_smooth =
        params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing);
    let need_ssim2 = objective.ssim2_weight > 0.0 || objective.ssim2_veto;
    let trial = Trial::for_spatial();
    let frame_bits = frame_bits.max(1) as f64;
    let mut proposals = 0;
    let mut accepted = 0;
    let mut changes = 0;
    let mut quoted = 0.0;
    let mut streams = Vec::with_capacity(model.dc_tokens.len());

    for (g, stock_tokens) in model.dc_tokens.iter().enumerate() {
        let mut group = build_vardct_dc_stream_image(&levels, g, frame.xsize_dc_groups, xb, yb)?;
        let raster = TreeRaster {
            tree: &tree,
            group_id: g as u32 + 1,
        };
        let Some(mut rate) = DcTreeRate::new(
            &prices,
            raster,
            &group,
            stock_tokens,
            model.wp,
            budget,
            stop,
        )?
        else {
            if trace {
                eprintln!("spatial_dc skipped=writer-token-mismatch group={g}");
            }
            return Ok(None);
        };
        let mut proposal = group.clone();
        let gx = g % frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        let gy = g / frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        let w = group.channels[0].width();
        let h = group.channels[0].height();
        let start_accepted = accepted;
        let start_quoted = quoted;
        for y0 in (0..h).step_by(TILE_BLOCKS) {
            for x0 in (0..w).step_by(TILE_BLOCKS) {
                check_stop(stop)?;
                let x1 = (x0 + TILE_BLOCKS).min(w);
                let y1 = (y0 + TILE_BLOCKS).min(h);
                for (dst, src) in proposal.channels.iter_mut().zip(&group.channels) {
                    dst.data_mut().copy_from_slice(src.data());
                }
                let Some(update) = rate.quote(
                    &mut proposal,
                    x0..x1,
                    y0..y1,
                    stop,
                    |mc, x, y, old, previous, pred| {
                        let c = CHANNELS[mc];
                        let wanted = source_dc[c][(gy + y) * xb + gx + x] * scales[c];
                        let old_y = group.channels[0].get(x, y) as f32;
                        let new_y = previous.first().map_or(old_y, |p| p.get(x, y) as f32);
                        let old_error = wanted - old_y * cfl[c] - old as f32;
                        choose_level(
                            &prices,
                            pred,
                            old,
                            wanted - new_y * cfl[c],
                            old_error,
                            trial,
                        )
                    },
                )?
                else {
                    continue;
                };
                if update.changes == 0 || update.delta_bits >= 0.0 {
                    continue;
                }
                proposals += 1;
                let geom = CropGeom::from_site(
                    frame.ac_strategy,
                    gx + x0,
                    gy + y0,
                    x1 - x0,
                    y1 - y0,
                    HALO_BLOCKS,
                    xb,
                    yb,
                    frame.width,
                    frame.height,
                );
                let _crop_guard = MemoryBudget::reserve_opt(
                    budget,
                    (geom.bw() * geom.bh()) as u64 * BLOCK_DIM as u64 * BLOCK_DIM as u64 * 160,
                )?;
                let (reference, interleaved) = slice_ref_crop(pix, frame.width, geom);
                let mut crop_obj = objective.prepare_crop_evaluator(
                    [&reference[0], &reference[1], &reference[2]],
                    geom.pw,
                    geom.ph,
                    geom.area_share(frame.width, frame.height),
                );
                let crop_ref = need_ssim2
                    .then(|| {
                        Ssim2Ref::new_interleaved(
                            &interleaved,
                            geom.pw,
                            geom.ph,
                            encoder.intensity_target,
                        )
                    })
                    .flatten();
                let mut scratch = crop_ref
                    .as_ref()
                    .map(|_| Ssim2Scratch::new(geom.pw, geom.ph));
                let mut crop = LocalCropBuffers::from_levels(
                    geom,
                    frame.ac_strategy,
                    frame.quant_field,
                    frame.sharpness_map,
                    frame.cfl_map,
                    &levels,
                    frame.quant_ac,
                    xb,
                );
                let stride =
                    crop.reconstruct_linear(encoder, params, dc_smooth, None, xb * BLOCK_DIM)?;
                let before =
                    crop.score_with(stride, crop_ref.as_ref(), &mut scratch, &mut crop_obj);
                for (mc, c) in CHANNELS.into_iter().enumerate() {
                    let x = gx + x0 - geom.cbx0;
                    for y in y0..y1 {
                        crop.sub_qdc[c][gy + y - geom.cby0][x..x + x1 - x0]
                            .copy_from_slice(&proposal.channels[mc].row(y)[x0..x1]);
                    }
                }
                crop.reconstruct_linear(encoder, params, dc_smooth, None, xb * BLOCK_DIM)?;
                let (keep, _, _) = crop.score_and_eval_with(
                    stride,
                    &before,
                    100.0 * update.delta_bits / frame_bits,
                    crop_ref.as_ref(),
                    &mut scratch,
                    &mut crop_obj,
                );
                if keep {
                    accepted += 1;
                    changes += update.changes;
                    quoted += update.delta_bits;
                    rate.accept(update);
                    core::mem::swap(&mut group, &mut proposal);
                    for (mc, c) in CHANNELS.into_iter().enumerate() {
                        for y in y0..y1 {
                            levels[c][gy + y][gx + x0..gx + x1]
                                .copy_from_slice(&group.channels[mc].row(y)[x0..x1]);
                        }
                    }
                }
            }
        }
        if accepted == start_accepted {
            streams.push(stock_tokens.clone());
        } else {
            let tokens = collect_residuals_with_tree_offset_with_budget_wp(
                &group,
                &tree,
                raster.group_id,
                0,
                model.wp,
                budget,
                WpCacheMode::Off,
                stop,
            )?;
            if trace {
                let bits = |tokens: &[Token]| {
                    tokens
                        .iter()
                        .map(|&t| prices.cost(t).map(f64::from))
                        .sum::<Option<f64>>()
                };
                match bits(&tokens).zip(bits(stock_tokens)) {
                    Some((after, before))
                        if (after - before - (quoted - start_quoted)).abs() <= 1e-6 => {}
                    _ => {
                        return Err(crate::error::Error::InvalidInput(
                            "spatial DC rate checkpoint mismatch".into(),
                        ));
                    }
                }
            }
            streams.push(tokens);
        }
    }
    if accepted == 0 {
        if trace {
            eprintln!("spatial_dc proposals={proposals} accepted=0");
        }
        return Ok(None);
    }
    let Some(code) = refit_literal_distributions(
        model.code,
        model.dc_tokens,
        &streams,
        model.metadata,
        encoder.profile.ans_histogram_strategy_vardct,
        stop,
    )?
    else {
        return Ok(None);
    };
    let code = BuiltEntropyCode::Ans(code);
    let Some(saved_bits) = measure_saving(&code, &streams)? else {
        if trace {
            eprintln!(
                "spatial_dc proposals={proposals} accepted={accepted} quoted_bits={quoted:.1} rejected=wire-rate"
            );
        }
        return Ok(None);
    };

    let judgment = judge_levels(
        encoder,
        frame,
        source,
        original.unwrap_or(OriginalDc {
            levels: frame.quant_dc,
            native_loss: None,
        }),
        &levels,
        &mut objective,
        saved_bits,
        frame_bits,
        trace,
        stop,
    )?;
    if trace {
        let Judgment {
            keep,
            net,
            before,
            after,
        } = &judgment;
        eprintln!(
            "spatial_dc proposals={proposals} accepted={accepted} levels={changes} quoted_bits={quoted:.1} saved_bits={saved_bits} losses={before:?}->{after:?} net={net:.5} selected={keep}"
        );
    }
    Ok(judgment.keep.then_some(Proposal {
        tokens: streams,
        code,
        levels,
    }))
}

pub(in crate::vardct) fn accept_rounding(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    source: &[[f32; 3]],
    levels: &[Vec<Vec<i32>>; 3],
    saved_bits: usize,
    frame_bits: usize,
    trace: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<(bool, Option<f64>)> {
    let Some(objective) = current_rdo_objective() else {
        return Ok((false, None));
    };
    let mut objective = objective
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !objective.has_valid_slope() || objective.prepared_dims != (frame.width, frame.height) {
        return Ok((false, None));
    }
    let Judgment {
        keep,
        net,
        before,
        after,
    } = judge_levels(
        encoder,
        frame,
        source,
        OriginalDc {
            levels: frame.quant_dc,
            native_loss: None,
        },
        levels,
        &mut objective,
        saved_bits,
        frame_bits.max(1) as f64,
        trace,
        stop,
    )?;
    if trace {
        eprintln!(
            "dc_pipeline_rounding saved_bits={saved_bits} losses={before:?}->{after:?} net={net:.5} selected={keep}"
        );
    }
    let native_loss = (objective.terms.is_empty()
        && (objective.ssim2_weight > 0.0 || objective.ssim2_veto))
        .then_some(before[0]);
    Ok((keep, native_loss))
}

struct Judgment {
    keep: bool,
    net: f64,
    before: Vec<f64>,
    after: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn judge_levels(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    source: &[[f32; 3]],
    original: OriginalDc<'_>,
    levels: &[Vec<Vec<i32>>; 3],
    objective: &mut IqaObjective,
    saved_bits: usize,
    frame_bits: f64,
    trace: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Judgment> {
    check_stop(stop)?;
    let _score_guard = MemoryBudget::reserve_opt(
        encoder.budget.as_ref(),
        frame.xsize_blocks as u64 * frame.ysize_blocks as u64 * 64 * 160,
    )?;
    let sref = (objective.ssim2_weight > 0.0 || objective.ssim2_veto)
        .then(|| {
            Ssim2Ref::new_interleaved(
                source.as_flattened(),
                frame.width,
                frame.height,
                encoder.intensity_target,
            )
        })
        .flatten();
    let mut scratch = sref
        .as_ref()
        .map(|_| Ssim2Scratch::new(frame.width, frame.height));
    // Rounding and spatial polish compare against the same pre-rounding
    // levels, AC coefficients, quantizers and filter state in this writer.
    let native_loss = original
        .native_loss
        .filter(|_| objective.terms.is_empty() && sref.is_some());
    let before = match native_loss {
        Some(loss) => {
            if trace {
                let replay = score_frame(
                    encoder,
                    frame,
                    original.levels,
                    objective,
                    sref.as_ref(),
                    &mut scratch,
                )?;
                if replay[0].to_bits() != loss.to_bits() {
                    return Err(crate::error::Error::InvalidInput(
                        "reused native DC baseline disagrees with dense scoring".into(),
                    ));
                }
                eprintln!(
                    "dc_pipeline_baseline native_loss_bits={:016x} verified=true",
                    loss.to_bits()
                );
            }
            vec![loss]
        }
        None => score_frame(
            encoder,
            frame,
            original.levels,
            objective,
            sref.as_ref(),
            &mut scratch,
        )?,
    };
    check_stop(stop)?;
    let after = score_frame(
        encoder,
        frame,
        levels,
        objective,
        sref.as_ref(),
        &mut scratch,
    )?;
    let (keep, net) = objective.eval_move(
        &before,
        &after,
        100.0 * (-(saved_bits as f64 / frame_bits)).ln_1p(),
    );
    Ok(Judgment {
        keep,
        net,
        before,
        after,
    })
}

/// Reconstruct with the decoder-visible quantizers, levels and filters.
pub(super) fn render_metric_rgb(
    enc: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    levels: &[Vec<Vec<i32>>; 3],
) -> Result<[Vec<f32>; 3]> {
    let xb = frame.xsize_blocks;
    let yb = frame.ysize_blocks;
    let w = xb * BLOCK_DIM;
    let h = yb * BLOCK_DIM;
    let p = frame.params;
    let mut xyb = reconstruct_xyb(
        levels,
        frame.quant_ac,
        p,
        frame.quant_field,
        frame.cfl_map,
        frame.ac_strategy,
        xb,
        yb,
        p.dc_adaptive_smoothing(enc.resolved_improvements.dc_adaptive_smoothing),
        enc.profile.quant_weights_libjxl,
        enc.profile.dct_pass_order_libjxl,
    );
    if enc.enable_gaborish {
        gab_smooth_visible(&mut xyb, w, h, frame.width, frame.height);
    }
    if p.epf_iters != 0 {
        let default;
        let sharp = if let Some(sharp) = frame.sharpness_map {
            sharp
        } else {
            default = vec![0; xb * yb];
            &default
        };
        super::super::epf::apply_epf_with_sigma(
            &mut xyb,
            frame.quant_field,
            sharp,
            p.scale,
            p.epf_iters,
            xb,
            yb,
            w,
            h,
            frame.ac_strategy,
            (frame.width, frame.height),
            enc.budget.as_ref(),
            p.epf_sigma,
        )?;
    }
    let [mut r, mut g, mut b] = core::array::from_fn(|_| vec![0.0f32; w * h]);
    xyb_to_linear_rgb_planar(&xyb[0], &xyb[1], &xyb[2], &mut r, &mut g, &mut b, w * h);
    normalize_metric_rgb(
        [&mut r, &mut g, &mut b],
        frame.width,
        frame.height,
        w,
        enc.intensity_target,
    );
    Ok([r, g, b])
}

pub(super) fn score_frame(
    enc: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    levels: &[Vec<Vec<i32>>; 3],
    objective: &mut IqaObjective,
    sref: Option<&Ssim2Ref>,
    sc: &mut Option<Ssim2Scratch>,
) -> Result<Vec<f64>> {
    let xb = frame.xsize_blocks;
    let yb = frame.ysize_blocks;
    let w = xb * BLOCK_DIM;
    let [r, g, b] = render_metric_rgb(enc, frame, levels)?;
    let loss = if let (Some(sref), Some(sc)) = (sref, sc) {
        let (score, _) = sref.compare_and_block_grad(
            &r,
            &g,
            &b,
            w,
            xb,
            yb,
            1.0,
            1.0,
            &[],
            &[],
            &mut [],
            &mut [],
            sc,
        );
        (100.0 - score).max(0.0)
    } else {
        0.0
    };
    Ok(objective.score_all(loss, [&r, &g, &b], w, frame.width, frame.height))
}
