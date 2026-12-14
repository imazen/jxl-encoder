// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Tier-0 calibration and Tier-1 high-ROI global RDO passes (Mode-6/DC, QF snap,
//! custom dequant/QM/2-D DC-AC trade/CfL, Viterbi AC trellis, and decode-aware EPF).

#![allow(unused_variables, unused_mut)]

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use super::super::chroma_from_luma::CflMap;
use super::super::frame::DistanceParams;
use super::super::quant::DC_QUANT;
use super::super::rdo_budget::DecodeCostModel;
use super::super::rdo_oracle::IqaObjective;
use super::super::ssim2_adjoint::DcEntropyModel;
use super::super::transform::TransformOutput;
use super::crop::{
    apply_dc_quant_pass, dc_levels_in_range, exact_custom_dequant_header_bits,
    rebuild_entropy_models, requant_dc_only,
};
use super::state::{CompactQuantAc, EntropyCache, EpfTrials, FrameState, Mode2Context};
use crate::error::Result;

/// Stage 2.0: Calibrate per-metric frame exchange slopes (Adaptive-style).
pub(super) fn pass_calibrate_slopes(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    obj: &mut IqaObjective,
    prepare_only: bool,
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
    {
        let mut probe_tout = TransformOutput::new(xsize_blocks, ysize_blocks, None)?;
        // Evaluate plain, finer, and coarser through the EXACT same un-trellised quantizer
        // path so trellis/adjoint deltas never skew `r_fine` or `r_coarse`!
        let mut qf_plain = quant_field.clone();
        encoder.transform_and_quantize_into_rdoq(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            params,
            &mut qf_plain,
            cfl_map,
            ac_strategy,
            &mut probe_tout,
            None,
            stop,
        );
        apply_dc_quant_pass(
            encoder,
            params,
            &mut probe_tout,
            xsize_blocks,
            ysize_blocks,
            knobs,
        );
        let dc_emp_p =
            DcEntropyModel::from_dc(&probe_tout.quant_dc, xsize_blocks, ysize_blocks, true);
        let (losses_p, bits_p) = ctx.eval_full(
            obj,
            params,
            &qf_plain,
            cfl_map,
            ac_strategy,
            &probe_tout,
            &cur_sharp,
            &bcm,
            custom_orders.as_deref(),
            used_orders,
            &ans_cost,
            &dc_emp_p,
            false,
            &mut combined_block_map,
        )?;

        // Always calibrate the global R-D frontier tangent by jointly perturbing BOTH QF
        // and DC quant step (+/-18%) through the exact same un-trellised quantizer path with
        // fresh `DcEntropyModel::from_dc`. On AC-dominated frames this moves AC+DC together
        // like a +/-15% distance shift; on DC-dominated smooth native frames (80% DC) it
        // measures the true global frontier slope instead of a 5x-too-shallow AC-only chord!
        let dc_mul_prec = (1u32 << params.extra_dc_precision) as f32;
        let base_dq = params.dc_quant_custom.unwrap_or([
            DC_QUANT[0] * dc_mul_prec,
            DC_QUANT[1] * dc_mul_prec,
            DC_QUANT[2] * dc_mul_prec,
        ]);
        let scale_dc_params = |mul: f32| -> DistanceParams {
            let mut p = params.clone();
            let mut ndq = base_dq;
            for c in 0..3 {
                let wire = (base_dq[c] * mul * 128.0).clamp(1e-3, 65000.0);
                if let Ok(rt) = crate::f16::f16_roundtrip(wire)
                    && rt > 0.0
                    && rt.is_finite()
                {
                    ndq[c] = rt / 128.0;
                    p.inv_dc_quant[c] = 1.0 / ndq[c];
                }
            }
            p.dc_quant_custom = Some(ndq);
            p
        };

        // Joint finer probe: QF * 1.18 (min +1) + DC step * 0.84
        let p_jf = scale_dc_params(0.84);
        let mut qf_jf: Vec<u8> = quant_field
            .iter()
            .map(|&q| {
                let step = ((q as f32 * 0.18).round() as u8).max(1);
                q.saturating_add(step)
            })
            .collect();
        encoder.transform_and_quantize_into_rdoq(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            &p_jf,
            &mut qf_jf,
            cfl_map,
            ac_strategy,
            &mut probe_tout,
            None,
            stop,
        );
        apply_dc_quant_pass(
            encoder,
            &p_jf,
            &mut probe_tout,
            xsize_blocks,
            ysize_blocks,
            knobs,
        );
        let dc_emp_jf =
            DcEntropyModel::from_dc(&probe_tout.quant_dc, xsize_blocks, ysize_blocks, true);
        let (losses_f, bits_f) = ctx.eval_full(
            obj,
            &p_jf,
            &qf_jf,
            cfl_map,
            ac_strategy,
            &probe_tout,
            &cur_sharp,
            &bcm,
            custom_orders.as_deref(),
            used_orders,
            &ans_cost,
            &dc_emp_jf,
            false,
            &mut combined_block_map,
        )?;

        // Joint coarser probe: QF * 0.84 (min -1, clamp >= 1) + DC step * 1.19
        let p_jc = scale_dc_params(1.19);
        let mut qf_jc = quant_field.clone();
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                if !ac_strategy.is_first(bx, by) {
                    continue;
                }
                let q0 = quant_field[by * xsize_blocks + bx];
                let step = ((q0 as f32 * 0.16).round() as u8).max(1);
                let q1 = q0.saturating_sub(step).max(1);
                let cx = ac_strategy.covered_blocks_x(bx, by);
                let cy = ac_strategy.covered_blocks_y(bx, by);
                for dy in 0..cy {
                    for dx in 0..cx {
                        qf_jc[(by + dy) * xsize_blocks + (bx + dx)] = q1;
                    }
                }
            }
        }
        encoder.transform_and_quantize_into_rdoq(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            &p_jc,
            &mut qf_jc,
            cfl_map,
            ac_strategy,
            &mut probe_tout,
            None,
            stop,
        );
        apply_dc_quant_pass(
            encoder,
            &p_jc,
            &mut probe_tout,
            xsize_blocks,
            ysize_blocks,
            knobs,
        );
        let dc_emp_jc =
            DcEntropyModel::from_dc(&probe_tout.quant_dc, xsize_blocks, ysize_blocks, true);
        let (losses_c, bits_c) = ctx.eval_full(
            obj,
            &p_jc,
            &qf_jc,
            cfl_map,
            ac_strategy,
            &probe_tout,
            &cur_sharp,
            &bcm,
            custom_orders.as_deref(),
            used_orders,
            &ans_cost,
            &dc_emp_jc,
            false,
            &mut combined_block_map,
        )?;

        let r_fine = 100.0 * (bits_f.max(1.0) / bits_p.max(1.0)).ln();
        let r_coarse = 100.0 * (bits_c.max(1.0) / bits_p.max(1.0)).ln();

        obj.calibrate_slopes(&losses_p, &losses_f, &losses_c, 0.0, r_fine, r_coarse);

        // Fallback wider probe if any active primary/veto metric collapsed (`slope == 0`),
        // had non-monotonic fine jitter (`losses_f >= losses_p`), or had a collapsed fine
        // chord (`raw_sf < 0.40 * raw_sc` — catches deadzone/EPF threshold dips like
        // 11552-native d=25.0 and 11554-native d=14.0 before calibrating final slopes).
        let chord_collapsed = |lp: f64, lf: f64, lc: f64| -> bool {
            let raw_sf = if r_fine >= 0.5 {
                (lp - lf) / r_fine
            } else {
                0.0
            };
            let raw_sc = if -r_coarse >= 0.5 {
                (lc - lp) / (-r_coarse)
            } else {
                0.0
            };
            raw_sf <= 0.0 || (raw_sc > 0.0 && raw_sf < 0.40 * raw_sc) || r_fine < 2.0
        };
        let s2_active = obj.ssim2_weight > 0.0 || obj.ssim2_veto;
        let s2_needs_wf = s2_active
            && (obj.ssim2_slope <= 1e-12 || chord_collapsed(losses_p[0], losses_f[0], losses_c[0]));
        let terms_need_wf: Vec<bool> = obj
            .terms
            .iter()
            .enumerate()
            .map(|(i, t)| {
                (t.weight > 0.0 || t.veto_guard)
                    && (t.slope <= 1e-12
                        || chord_collapsed(losses_p[i + 1], losses_f[i + 1], losses_c[i + 1]))
            })
            .collect();
        if s2_needs_wf || terms_need_wf.iter().any(|&b| b) {
            let p_wf = scale_dc_params(0.62);
            let mut qf_wf: Vec<u8> = quant_field
                .iter()
                .map(|&q| {
                    let step = ((q as f32 * 0.40).round() as u8).max(2);
                    q.saturating_add(step)
                })
                .collect();
            encoder.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                &p_wf,
                &mut qf_wf,
                cfl_map,
                ac_strategy,
                &mut probe_tout,
                None,
                stop,
            );
            apply_dc_quant_pass(
                encoder,
                &p_wf,
                &mut probe_tout,
                xsize_blocks,
                ysize_blocks,
                knobs,
            );
            let dc_emp_wf =
                DcEntropyModel::from_dc(&probe_tout.quant_dc, xsize_blocks, ysize_blocks, true);
            let (losses_wf, bits_wf) = ctx.eval_full(
                obj,
                &p_wf,
                &qf_wf,
                cfl_map,
                ac_strategy,
                &probe_tout,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp_wf,
                false,
                &mut combined_block_map,
            )?;
            let r_wf = 100.0 * (bits_wf.max(1.0) / bits_p.max(1.0)).ln();
            if r_wf >= 2.0 {
                let slope_scale = obj.mode2_slope_scale;
                let combine_wf = |lp: f64, lwf: f64, lc: f64| -> Option<f64> {
                    let s_wf = (lp - lwf) / r_wf;
                    if !(s_wf.is_finite() && s_wf > 0.0) {
                        return None;
                    }
                    let dr_c = -r_coarse;
                    let s_c = if dr_c >= 0.5 && lc > lp {
                        (lc - lp) / dr_c
                    } else {
                        0.0
                    };
                    let s = if s_c > 0.0 {
                        let s_f_floor = if dr_c >= 5.0 {
                            s_wf.max(0.5 * s_c)
                        } else {
                            s_wf
                        };
                        let s_c_clamped = s_c.min(2.0 * s_f_floor);
                        let s_f_clamped = s_f_floor.min(2.0 * s_c);
                        (s_f_clamped * s_c_clamped).sqrt()
                    } else {
                        s_wf
                    };
                    Some(s * slope_scale)
                };
                if s2_needs_wf && let Some(s) = combine_wf(losses_p[0], losses_wf[0], losses_c[0]) {
                    obj.ssim2_slope = s;
                }
                for (i, term) in obj.terms.iter_mut().enumerate() {
                    if terms_need_wf[i]
                        && let Some(s) =
                            combine_wf(losses_p[i + 1], losses_wf[i + 1], losses_c[i + 1])
                    {
                        term.slope = s;
                    }
                }
            }
        }
        if trace {
            std::eprintln!(
                "[MODE2:{}] init bits={:.0} (bpp={:.3}) r_f={:+.2}% r_c={:+.2}% s2_slope={:.5} ext_slopes={:?}",
                obj.label,
                cur_bits,
                cur_bits / n_vis.max(1) as f64,
                r_fine,
                r_coarse,
                obj.ssim2_slope,
                obj.terms
                    .iter()
                    .map(|t| (t.oracle.name(), t.slope))
                    .collect::<Vec<_>>(),
            );
        }
    }

    if prepare_only || !obj.has_valid_slope() {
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
        return Ok(());
    }

    // Reset AC cleanly to un-trellised quantization BEFORE Stages 2.0b..2.4 so every
    // dct128 / layout / qf / qm candidate compares 100% apples-to-apples (un-trellised vs
    // un-trellised, mirroring Adaptive!), followed by Stage 2.4b exact Viterbi AC trellis on the
    // winning structure. Pre-Mode-2 trellised snapshot (`pre_m2_*`) guarantees monotonicity!
    // Keep WP DC pricing OFF (`0.0`) during Stages 2.0b..2.4c so every layout,
    // DCT64/128, QF, and dequant crop/frame candidate compares 100% apples-to-apples
    // (un-trellised AC + raw DC, matching `transform_blocks_into`). Stage 2.4d then
    // runs the exact multi-metric WP DC RDO lambda race unconditionally before trellis!
    active_dc_knobs = *knobs;
    active_dc_knobs.dc_y_price_lambda = 0.0;
    active_dc_knobs.dc_chroma_price_lambda = 0.0;
    {
        encoder.transform_and_quantize_into_rdoq(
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
            None,
            stop,
        );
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
            true,
            &mut combined_block_map,
        )?;
        cur_losses = nl;
        cur_bits = nb;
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

/// Stage 2.0b: Early AdaptiveDCSmoothing, wide DC step, and apples-to-apples Mode-6 drop.
pub(super) fn pass_early_dc_and_mode6(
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
    // Stage 2.0b (EARLY): AdaptiveDCSmoothing + Wide Absolute DC Step Race
    // Unlocks smooth native images (e.g. 11552-native) BEFORE DCT128/layout
    // so DC doesn't bloat frame bits by 2x and mask large-transform savings!
    // -------------------------------------------------------------------
    if obj.mode2_chroma_qm_race {
        crate::error::check_stop(stop)?;
        // 1) Race AdaptiveDCSmoothing (`false` vs `true`) directly under `IqaObjective`.
        let cur_sm =
            params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing);
        let mut p_sm = params.clone();
        p_sm.dc_adaptive_smoothing_override = Some(!cur_sm);
        let (cl_sm, cb_sm) = ctx.eval_full(
            obj,
            &p_sm,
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
        let dr_sm = 100.0 * (cb_sm / cur_bits.max(1.0)).ln();
        let (ok_sm, net_sm) = obj.eval_move(&cur_losses, &cl_sm, dr_sm);
        if ok_sm {
            params.dc_adaptive_smoothing_override = Some(!cur_sm);
            cur_losses = cl_sm;
            cur_bits = cb_sm;
            if trace {
                std::eprintln!(
                    "  [M2:dc-smooth] {} -> {} net={net_sm:+.2}%",
                    cur_sm,
                    !cur_sm
                );
            }
        }

        // 2) Wide absolute per-channel DC step race (F16-roundtripped exact) with
        //    fresh empirical `DcEntropyModel` per candidate so sparser zero-heavy DC
        //    gets its true entropy credit!
        let dc_mul_prec = (1u32 << params.extra_dc_precision) as f32;
        let std_dq = [
            DC_QUANT[0] * dc_mul_prec,
            DC_QUANT[1] * dc_mul_prec,
            DC_QUANT[2] * dc_mul_prec,
        ];
        let base_dq = params.dc_quant_custom.unwrap_or(std_dq);
        for c in [1usize, 0, 2] {
            let cur_dq_c = params.dc_quant_custom.unwrap_or(base_dq)[c];
            let mut best_dq_c = cur_dq_c;
            let mut best_net = 0.0f64;
            let mut best_losses = cur_losses.clone();
            let mut best_bits = cur_bits;
            for &abs_mul in &[
                0.25f32, 0.35, 0.45, 0.60, 0.80, 1.00, 1.25, 1.60, 2.10, 2.80,
            ] {
                let scaled = std_dq[c] * abs_mul * 128.0;
                if !scaled.is_finite() || !(1e-3..=65000.0).contains(&scaled) {
                    continue;
                }
                let Ok(rt) = crate::f16::f16_roundtrip(scaled) else {
                    continue;
                };
                let cand_dq_c = rt / 128.0;
                if !cand_dq_c.is_finite() || cand_dq_c <= 0.0 || (cand_dq_c - cur_dq_c).abs() < 1e-7
                {
                    continue;
                }
                let mut p_cand = params.clone();
                let mut ndq = p_cand.dc_quant_custom.unwrap_or(base_dq);
                ndq[c] = cand_dq_c;
                p_cand.dc_quant_custom = Some(ndq);
                p_cand.inv_dc_quant[c] = 1.0 / cand_dq_c;
                if knobs.dc_lf_cfl_opt {
                    super::super::quantize_wp::optimize_dc_cfl_lf(
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        &mut p_cand,
                    );
                }

                let mut cand_tout_dc = transform_out.quant_dc.clone();
                requant_dc_only(
                    &p_cand,
                    &transform_out.float_dc,
                    &mut cand_tout_dc,
                    xsize_blocks,
                    ysize_blocks,
                );
                if !dc_levels_in_range(&cand_tout_dc) {
                    continue;
                }
                let saved_dc = core::mem::replace(&mut transform_out.quant_dc, cand_tout_dc);
                apply_dc_quant_pass(
                    encoder,
                    &p_cand,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                let cand_dc_emp = DcEntropyModel::from_dc(
                    &transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                    true,
                );
                let (cl, cb) = ctx.eval_full(
                    obj,
                    &p_cand,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    transform_out,
                    &cur_sharp,
                    &bcm,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                    &cand_dc_emp,
                    false,
                    &mut combined_block_map,
                )?;
                transform_out.quant_dc = saved_dc;
                let dr = 100.0 * (cb / cur_bits.max(1.0)).ln();
                let (ok, net) = obj.eval_move(&cur_losses, &cl, dr);
                if ok && net > best_net {
                    best_net = net;
                    best_dq_c = cand_dq_c;
                    best_losses = cl;
                    best_bits = cb;
                }
            }
            if (best_dq_c - cur_dq_c).abs() > 1e-7 {
                let mut ndq = params.dc_quant_custom.unwrap_or(base_dq);
                ndq[c] = best_dq_c;
                params.dc_quant_custom = Some(ndq);
                params.inv_dc_quant[c] = 1.0 / best_dq_c;
                if knobs.dc_lf_cfl_opt {
                    super::super::quantize_wp::optimize_dc_cfl_lf(
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        params,
                    );
                }
                requant_dc_only(
                    params,
                    &transform_out.float_dc,
                    &mut transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                );
                apply_dc_quant_pass(
                    encoder,
                    params,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                dc_emp = DcEntropyModel::from_dc(
                    &transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                    true,
                );
                if trace {
                    std::eprintln!(
                        "  [M2:dc-early] ch={c} dq {:.5} -> {:.5} (mul={:.2}x) net={best_net:+.2}%",
                        cur_dq_c,
                        best_dq_c,
                        best_dq_c / std_dq[c],
                    );
                }
                cur_losses = best_losses;
                cur_bits = best_bits;
            }
        }

        // 3) Joint (AdaptiveDCSmoothing = ON, coarse Y DC) check: prevents getting stuck in
        //    the (dc_smooth = OFF, fine DC) local optimum on smooth images where smoothing
        //    unlocks 2x coarser Y DC without visible banding!
        let active_sm =
            params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing);
        if !active_sm {
            let mut best_sm_net = 0.0f64;
            let mut best_sm_dq_y: Option<f32> = None;
            let mut best_sm_losses = cur_losses.clone();
            let mut best_sm_bits = cur_bits;
            let cur_dq = params.dc_quant_custom.unwrap_or(base_dq);
            let mut y_cands = vec![cur_dq[1]];
            for &abs_mul in &[1.05f32, 1.35, 1.75, 2.30] {
                let scaled = std_dq[1] * abs_mul * 128.0;
                if scaled.is_finite()
                    && (1e-3..=65000.0).contains(&scaled)
                    && let Ok(rt) = crate::f16::f16_roundtrip(scaled)
                {
                    let v = rt / 128.0;
                    if v.is_finite() && v > 0.0 && (v - cur_dq[1]).abs() > 1e-7 {
                        y_cands.push(v);
                    }
                }
            }
            for cand_dq_y in y_cands {
                let mut p_cand = params.clone();
                p_cand.dc_adaptive_smoothing_override = Some(true);
                let mut ndq = cur_dq;
                ndq[1] = cand_dq_y;
                p_cand.dc_quant_custom = Some(ndq);
                p_cand.inv_dc_quant[1] = 1.0 / cand_dq_y;
                if knobs.dc_lf_cfl_opt {
                    super::super::quantize_wp::optimize_dc_cfl_lf(
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        &mut p_cand,
                    );
                }
                let mut cand_tout_dc = transform_out.quant_dc.clone();
                requant_dc_only(
                    &p_cand,
                    &transform_out.float_dc,
                    &mut cand_tout_dc,
                    xsize_blocks,
                    ysize_blocks,
                );
                let saved_dc = core::mem::replace(&mut transform_out.quant_dc, cand_tout_dc);
                apply_dc_quant_pass(
                    encoder,
                    &p_cand,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                let cand_dc_emp = DcEntropyModel::from_dc(
                    &transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                    true,
                );
                let (cl, cb) = ctx.eval_full(
                    obj,
                    &p_cand,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    transform_out,
                    &cur_sharp,
                    &bcm,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                    &cand_dc_emp,
                    false,
                    &mut combined_block_map,
                )?;
                transform_out.quant_dc = saved_dc;
                let dr = 100.0 * (cb / cur_bits.max(1.0)).ln();
                let (ok, net) = obj.eval_move(&cur_losses, &cl, dr);
                if ok && net > best_sm_net {
                    best_sm_net = net;
                    best_sm_dq_y = Some(cand_dq_y);
                    best_sm_losses = cl;
                    best_sm_bits = cb;
                }
            }
            if let Some(win_dq_y) = best_sm_dq_y {
                params.dc_adaptive_smoothing_override = Some(true);
                let mut ndq = params.dc_quant_custom.unwrap_or(base_dq);
                ndq[1] = win_dq_y;
                params.dc_quant_custom = Some(ndq);
                params.inv_dc_quant[1] = 1.0 / win_dq_y;
                if knobs.dc_lf_cfl_opt {
                    super::super::quantize_wp::optimize_dc_cfl_lf(
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        params,
                    );
                }
                requant_dc_only(
                    params,
                    &transform_out.float_dc,
                    &mut transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                );
                apply_dc_quant_pass(
                    encoder,
                    params,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                dc_emp = DcEntropyModel::from_dc(
                    &transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                    true,
                );
                if trace {
                    std::eprintln!(
                        "  [M2:dc-joint] smooth=true y_dq={:.5} (mul={:.2}x) net={best_sm_net:+.2}%",
                        win_dq_y,
                        win_dq_y / std_dq[1],
                    );
                }
                cur_losses = best_sm_losses;
                cur_bits = best_sm_bits;
            }
        }

        // 4) Early low-bitrate Mode-6 drop check (`< 50 KB`): if Mode-1 left custom Mode-6
        //    dequant matrices active (~2393 bits = 299 B + ~391 bits/slot for DCT128), compare
        //    apples-to-apples un-trellised `all_default = 1` vs un-trellised current Mode-6
        //    with fresh entropy models BEFORE Stage 2.2/2.1 so low-bitrate files don't pay
        //    ~2-3% header overhead or block DCT128/DCT128x64/DCT64x128 with Mode-6 slot taxes!
        //    Stage 2.4a still races custom knots later if they truly earn their exact bits.
        if params.custom_dequant.is_some() && cur_bits < 400_000.0 {
            let saved_hdr_bits =
                exact_custom_dequant_header_bits(params.custom_dequant.as_deref(), ac_strategy);
            // Baseline: un-trellised current Mode-6 (apples-to-apples with un-trellised std!).
            let mut qf_cur_nt = quant_field.clone();
            let mut probe_cur = TransformOutput::new(xsize_blocks, ysize_blocks, None)?;
            encoder.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                &mut qf_cur_nt,
                cfl_map,
                ac_strategy,
                &mut probe_cur,
                None,
                stop,
            );
            apply_dc_quant_pass(
                encoder,
                params,
                &mut probe_cur,
                xsize_blocks,
                ysize_blocks,
                &active_dc_knobs,
            );
            let (bcm_c, co_c, uo_c, ac_c, dc_c) = rebuild_entropy_models(
                encoder,
                &probe_cur,
                ac_strategy,
                &qf_cur_nt,
                params,
                xsize_blocks,
                ysize_blocks,
                knobs,
            )?;
            let (cl_cur_nt, cb_cur_nt) = ctx.eval_full(
                obj,
                params,
                &qf_cur_nt,
                cfl_map,
                ac_strategy,
                &probe_cur,
                &cur_sharp,
                &bcm_c,
                co_c.as_deref(),
                uo_c,
                &ac_c,
                &dc_c,
                false,
                &mut combined_block_map,
            )?;

            let mut p_std = params.clone();
            p_std.custom_dequant = None;
            let mut qf_std = quant_field.clone();
            let mut probe_std = TransformOutput::new(xsize_blocks, ysize_blocks, None)?;
            encoder.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                &p_std,
                &mut qf_std,
                cfl_map,
                ac_strategy,
                &mut probe_std,
                None,
                stop,
            );
            apply_dc_quant_pass(
                encoder,
                &p_std,
                &mut probe_std,
                xsize_blocks,
                ysize_blocks,
                &active_dc_knobs,
            );
            let (bcm_s, co_s, uo_s, ac_s, dc_s) = rebuild_entropy_models(
                encoder,
                &probe_std,
                ac_strategy,
                &qf_std,
                &p_std,
                xsize_blocks,
                ysize_blocks,
                knobs,
            )?;
            let (cl_std, cb_std) = ctx.eval_full(
                obj,
                &p_std,
                &qf_std,
                cfl_map,
                ac_strategy,
                &probe_std,
                &cur_sharp,
                &bcm_s,
                co_s.as_deref(),
                uo_s,
                &ac_s,
                &dc_s,
                false,
                &mut combined_block_map,
            )?;
            let cb_eff = (cb_std - saved_hdr_bits).max(1.0);
            let dr_std = 100.0 * (cb_eff / cb_cur_nt.max(1.0)).ln();
            let (ok_std, net_std) = obj.eval_move(&cl_cur_nt, &cl_std, dr_std);
            if ok_std {
                params.custom_dequant = None;
                *transform_out = probe_std;
                bcm = bcm_s;
                custom_orders = co_s;
                used_orders = uo_s;
                ans_cost = ac_s;
                dc_emp = dc_s;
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
                if trace {
                    std::eprintln!(
                        "  [M2:dequant-early] -> std (saved {:.0} hdr bits) dr={dr_std:+.2}% net={net_std:+.2}%",
                        saved_hdr_bits,
                    );
                }
                cur_losses = nl;
                cur_bits = nb;
            }
        }

        // WP DC RDO lambda race runs unconditionally in Stage 2.4d after layout/DCT64/QF/dequant
        // so all intermediate crop/frame searches compare raw DC apples-to-apples.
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

/// Stage 2.3b: Compact quant-field quantile palette snap race.
pub(super) fn pass_qf_snap(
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
    // Stage 2.3b: Compact Quant-Field Palette Snap Race (`4/6/8` levels)
    //             Tests snapping fragmented QF histograms to a compact
    //             quantile palette (cuts `H_qf_1d` and cleans EPF sigma).
    // -------------------------------------------------------------------
    if obj.mode2_qf_snap_race && !quant_field.is_empty() {
        crate::error::check_stop(stop)?;
        let mut uniq_vals: Vec<u8> = quant_field.clone();
        uniq_vals.sort_unstable();
        let sorted_all = uniq_vals.clone();
        uniq_vals.dedup();
        if uniq_vals.len() > 4 {
            let mut probe_tout = TransformOutput::new(xsize_blocks, ysize_blocks, None)?;
            // Apples-to-apples non-trellis baseline for current `quant_field` so Mode-1
            // trellis quantization does not penalize snapped QF palettes by ~1.5-2.0%.
            let mut qf_base = quant_field.clone();
            encoder.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                &mut qf_base,
                cfl_map,
                ac_strategy,
                &mut probe_tout,
                None,
                stop,
            );
            apply_dc_quant_pass(
                encoder,
                params,
                &mut probe_tout,
                xsize_blocks,
                ysize_blocks,
                &active_dc_knobs,
            );
            let (base_snap_losses, base_snap_bits) = ctx.eval_full(
                obj,
                params,
                &qf_base,
                cfl_map,
                ac_strategy,
                &probe_tout,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp,
                false,
                &mut combined_block_map,
            )?;
            let mut best_snap_net = 0.0f64;
            let mut best_snap_k = 0usize;
            let mut best_snap_qf: Option<Vec<u8>> = None;
            let mut best_snap_losses = base_snap_losses.clone();
            let mut best_snap_bits = base_snap_bits;
            for &n_lvl in &[4usize, 6, 8] {
                if n_lvl >= uniq_vals.len() {
                    continue;
                }
                // Build `n_lvl` quantile representatives across sorted QF values.
                let n_all = sorted_all.len();
                let mut pal: Vec<u8> = (0..n_lvl)
                    .map(|i| {
                        let idx = ((2 * i + 1) * n_all / (2 * n_lvl)).min(n_all - 1);
                        sorted_all[idx]
                    })
                    .collect();
                pal.sort_unstable();
                pal.dedup();
                if pal.len() >= uniq_vals.len() {
                    continue;
                }
                let mut qf_cand = quant_field.clone();
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let cx = ac_strategy.covered_blocks_x(bx, by);
                        let cy = ac_strategy.covered_blocks_y(bx, by);
                        let q0 = quant_field[by * xsize_blocks + bx];
                        let nearest = *pal
                            .iter()
                            .min_by_key(|&&p| (p as i32 - q0 as i32).abs())
                            .unwrap_or(&q0);
                        for iy in 0..cy {
                            for ix in 0..cx {
                                qf_cand[(by + iy) * xsize_blocks + (bx + ix)] = nearest;
                            }
                        }
                    }
                }
                encoder.transform_and_quantize_into_rdoq(
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    params,
                    &mut qf_cand,
                    cfl_map,
                    ac_strategy,
                    &mut probe_tout,
                    None,
                    stop,
                );
                apply_dc_quant_pass(
                    encoder,
                    params,
                    &mut probe_tout,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                let (cl, cb) = ctx.eval_full(
                    obj,
                    params,
                    &qf_cand,
                    cfl_map,
                    ac_strategy,
                    &probe_tout,
                    &cur_sharp,
                    &bcm,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                    &dc_emp,
                    false,
                    &mut combined_block_map,
                )?;
                let dr = 100.0 * (cb / base_snap_bits.max(1.0)).ln();
                let (ok, net) = obj.eval_move(&base_snap_losses, &cl, dr);
                if ok && net > best_snap_net {
                    best_snap_net = net;
                    best_snap_k = pal.len();
                    best_snap_qf = Some(qf_cand);
                    best_snap_losses = cl;
                    best_snap_bits = cb;
                }
            }
            if let Some(win_qf) = best_snap_qf {
                *quant_field = win_qf;
                encoder.transform_and_quantize_into_rdoq(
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
                    None,
                    stop,
                );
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
                if trace {
                    std::eprintln!(
                        "  [M2:qf-snap] uniq {} -> {} dr={:+.2}% net={best_snap_net:+.2}%",
                        uniq_vals.len(),
                        best_snap_k,
                        100.0 * (best_snap_bits / base_snap_bits.max(1.0)).ln(),
                    );
                }
                cur_losses = best_snap_losses;
                cur_bits = best_snap_bits;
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

/// Stage 2.4: Frame-level custom_dequant, QM scales, DC steps, 2-D DC/AC trade, DC RDO, and CfL prune.
pub(super) fn pass_frame_params(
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
    // Stage 2.4: Frame-level `custom_dequant` matrix + (x_qm, b_qm) + DC step race
    // -------------------------------------------------------------------
    if obj.mode2_chroma_qm_race {
        crate::error::check_stop(stop)?;
        let mut probe_tout = TransformOutput::new(xsize_blocks, ysize_blocks, None)?;

        // 2.4a: Multi-metric `custom_dequant` matrix race + 1-round radial knot coordinate
        // polish (`ky[0..5], kb[0..3], kx[0..3], slot_scales[1..4]`) directly arbitrated by
        // `IqaObjective` (`SSIM2 + BA_p3 + ZA7 + ZB`), charging the exact ~1760-bit (220 B)
        // Mode-6 HfGlobal header delta when toggling `None <-> Some`.
        // Apples-to-apples non-trellis baseline shared across Stages 2.4a & 2.4b so
        // Mode-1 trellis quantization does not penalize dequant/QM candidates by ~1.5-2.0%.
        let mut nt_losses: Vec<f64>;
        let mut nt_bits: f64;
        {
            let mut qf_nt = quant_field.clone();
            encoder.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                &mut qf_nt,
                cfl_map,
                ac_strategy,
                &mut probe_tout,
                None,
                stop,
            );
            apply_dc_quant_pass(
                encoder,
                params,
                &mut probe_tout,
                xsize_blocks,
                ysize_blocks,
                &active_dc_knobs,
            );
            let (bl, bb) = ctx.eval_full(
                obj,
                params,
                &qf_nt,
                cfl_map,
                ac_strategy,
                &probe_tout,
                &cur_sharp,
                &bcm,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                &dc_emp,
                false,
                &mut combined_block_map,
            )?;
            nt_losses = bl;
            nt_bits = bb;
        }
        {
            let had_custom = params.custom_dequant.is_some();
            let start_dq_losses = nt_losses.clone();
            let start_dq_bits = nt_bits;
            let mk_knot = |y: [f32; 5], x: [f32; 3], b: [f32; 3], ss: [f32; 6]| {
                super::super::quant::build_ssim2_persize_knot_dequant(
                    y,
                    y,
                    y,
                    x,
                    b,
                    b,
                    b,
                    ss,
                    knobs.knot_dist_slope,
                    encoder.distance,
                    knobs.mat_skip_dct64,
                )
            };
            let mut presets: Vec<(&'static str, Option<([f32; 5], [f32; 3], [f32; 3])>)> = vec![
                ("std", None),
                ("knot-def", Some((knobs.knot_y, knobs.knot_x, knobs.knot_b))),
                (
                    "knot-half",
                    Some((
                        knobs.knot_y.map(|v| v * 0.5),
                        knobs.knot_x.map(|v| v * 0.5),
                        knobs.knot_b.map(|v| v * 0.5),
                    )),
                ),
                (
                    "knot-ba-hf",
                    Some(([-0.35, -0.15, 0.0, 0.15, 0.35], [0.0; 3], [0.0; 3])),
                ),
                (
                    "knot-s2-ba",
                    Some((
                        [0.35, -0.35, -0.15, 0.0, 0.30],
                        [0.30, 0.0, 0.0],
                        [0.0, 0.30, 0.0],
                    )),
                ),
            ];
            // Closed-form KKT radial-knot candidate from current AC activity & spatial
            // perceptual sensitivity map (`< 0.5 ms`, zero extra forward passes).
            if let Some(kkt) = estimate_kkt_mode6_knots_from_frame(
                transform_out,
                quant_field,
                &combined_block_map,
                xsize_blocks,
                ysize_blocks,
            ) {
                presets.push((
                    "kkt-analytic",
                    Some((kkt.y_knots, kkt.x_knots, kkt.b_knots)),
                ));
            }
            let mut best_dq_name: Option<&'static str> = None;
            let mut best_dq_tbl: Option<Option<Arc<super::super::quant::CustomDequantTables>>> =
                None;
            let mut best_dq_knots: Option<([f32; 5], [f32; 3], [f32; 3])> = None;
            let mut best_dq_net = 0.0f64;
            let mut best_dq_losses = start_dq_losses.clone();
            let mut best_dq_bits = start_dq_bits;
            let mut best_knot_seed = (knobs.knot_y, knobs.knot_x, knobs.knot_b);
            let mut best_knot_seed_net = f64::NEG_INFINITY;
            for (cname, cspec) in presets {
                if !had_custom && cspec.is_none() {
                    continue;
                }
                let ctbl = cspec.map(|(y, x, b)| mk_knot(y, x, b, knobs.knot_slot_scale));
                let mut p_cand = params.clone();
                p_cand.custom_dequant = ctbl.clone();
                let mut qf_tmp = quant_field.clone();
                encoder.transform_and_quantize_into_rdoq(
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    &p_cand,
                    &mut qf_tmp,
                    cfl_map,
                    ac_strategy,
                    &mut probe_tout,
                    None,
                    stop,
                );
                apply_dc_quant_pass(
                    encoder,
                    &p_cand,
                    &mut probe_tout,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                let (cl, cb) = ctx.eval_full(
                    obj,
                    &p_cand,
                    &qf_tmp,
                    cfl_map,
                    ac_strategy,
                    &probe_tout,
                    &cur_sharp,
                    &bcm,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                    &dc_emp,
                    false,
                    &mut combined_block_map,
                )?;
                let cur_hdr =
                    exact_custom_dequant_header_bits(params.custom_dequant.as_deref(), ac_strategy);
                let cand_hdr = exact_custom_dequant_header_bits(ctbl.as_deref(), ac_strategy);
                let hdr_delta = cand_hdr - cur_hdr;
                let cb_eff = (cb + hdr_delta).max(1.0);
                let dr = 100.0 * (cb_eff / start_dq_bits.max(1.0)).ln();
                let (ok, net) = obj.eval_move(&start_dq_losses, &cl, dr);
                if let Some(sp) = cspec
                    && net > best_knot_seed_net
                {
                    best_knot_seed_net = net;
                    best_knot_seed = sp;
                }
                if ok && net > best_dq_net {
                    best_dq_net = net;
                    best_dq_name = Some(cname);
                    best_dq_tbl = Some(ctbl);
                    best_dq_knots = cspec;
                    best_dq_losses = cl;
                    best_dq_bits = cb;
                }
            }
            let mut dq_changed = false;
            if let (Some(win_name), Some(win_tbl)) = (best_dq_name, best_dq_tbl) {
                params.custom_dequant = win_tbl;
                nt_losses = best_dq_losses;
                nt_bits = best_dq_bits;
                dq_changed = true;
                if trace {
                    std::eprintln!(
                        "  [M2:dequant] -> {win_name} dr={:+.2}% net={best_dq_net:+.2}%",
                        100.0 * (nt_bits / start_dq_bits.max(1.0)).ln(),
                    );
                }
            }

            // Multi-metric 1-round radial knot coordinate descent (`ky[0..5]`, `kb[0..3]`,
            // `kx[0..3]`, `sscales[1..4]`) whenever custom knots are active or beat default!
            let run_knot_cd = params.custom_dequant.is_some()
                && (knobs.use_knot_dequant || best_dq_knots.is_some());
            if run_knot_cd {
                let (mut ky, mut kx, mut kb) = best_dq_knots.unwrap_or(best_knot_seed);
                let mut ss = knobs.knot_slot_scale;
                let mut cd_wins = 0usize;
                let mut try_knot = |ny: [f32; 5],
                                    nx: [f32; 3],
                                    nb: [f32; 3],
                                    nss: [f32; 6],
                                    cur_l: &mut Vec<f64>,
                                    cur_b: &mut f64,
                                    params: &mut DistanceParams,
                                    obj: &mut IqaObjective,
                                    probe_tout: &mut TransformOutput,
                                    combined_block_map: &mut [f32]|
                 -> Result<bool> {
                    let ctbl = mk_knot(ny, nx, nb, nss);
                    let mut p_cand = params.clone();
                    p_cand.custom_dequant = Some(ctbl);
                    let mut qf_tmp = quant_field.clone();
                    encoder.transform_and_quantize_into_rdoq(
                        xyb_x,
                        xyb_y,
                        xyb_b,
                        padded_width,
                        xsize_blocks,
                        ysize_blocks,
                        &p_cand,
                        &mut qf_tmp,
                        cfl_map,
                        ac_strategy,
                        probe_tout,
                        None,
                        stop,
                    );
                    apply_dc_quant_pass(
                        encoder,
                        &p_cand,
                        probe_tout,
                        xsize_blocks,
                        ysize_blocks,
                        &active_dc_knobs,
                    );
                    let (cl, cb) = ctx.eval_full(
                        obj,
                        &p_cand,
                        &qf_tmp,
                        cfl_map,
                        ac_strategy,
                        probe_tout,
                        &cur_sharp,
                        &bcm,
                        custom_orders.as_deref(),
                        used_orders,
                        &ans_cost,
                        &dc_emp,
                        false,
                        combined_block_map,
                    )?;
                    let hdr_delta_start = if had_custom { 0.0 } else { 1760.0 };
                    let dr_step = 100.0 * (cb.max(1.0) / (*cur_b).max(1.0)).ln();
                    let dr_cum =
                        100.0 * ((cb + hdr_delta_start).max(1.0) / start_dq_bits.max(1.0)).ln();
                    let (ok, net) = obj.eval_move(cur_l, &cl, dr_step);
                    let (cum_ok, cum_net) = obj.eval_move(&start_dq_losses, &cl, dr_cum);
                    if ok && net > 0.02 && cum_ok && cum_net > 0.0 {
                        params.custom_dequant = p_cand.custom_dequant;
                        *cur_l = cl;
                        *cur_b = cb;
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                };
                for idx in 0..5 {
                    let orig = ky[idx];
                    for &dir in &[1.0f32, -1.0f32] {
                        let v = (orig + dir * 0.45).clamp(-1.8, 1.8);
                        if (v - orig).abs() < 1e-4 {
                            continue;
                        }
                        let mut ny = ky;
                        ny[idx] = v;
                        if try_knot(
                            ny,
                            kx,
                            kb,
                            ss,
                            &mut nt_losses,
                            &mut nt_bits,
                            params,
                            obj,
                            &mut probe_tout,
                            &mut combined_block_map,
                        )? {
                            ky = ny;
                            cd_wins += 1;
                            dq_changed = true;
                            break;
                        }
                    }
                }
                for idx in 0..3 {
                    let orig = kb[idx];
                    for &dir in &[-1.0f32, 1.0f32] {
                        let v = (orig + dir * 0.55).clamp(-2.4, 1.8);
                        if (v - orig).abs() < 1e-4 {
                            continue;
                        }
                        let mut nb = kb;
                        nb[idx] = v;
                        if try_knot(
                            ky,
                            kx,
                            nb,
                            ss,
                            &mut nt_losses,
                            &mut nt_bits,
                            params,
                            obj,
                            &mut probe_tout,
                            &mut combined_block_map,
                        )? {
                            kb = nb;
                            cd_wins += 1;
                            dq_changed = true;
                            break;
                        }
                    }
                }
                for idx in 0..3 {
                    let orig = kx[idx];
                    for &dir in &[-1.0f32, 1.0f32] {
                        let v = (orig + dir * 0.55).clamp(-2.0, 1.8);
                        if (v - orig).abs() < 1e-4 {
                            continue;
                        }
                        let mut nx = kx;
                        nx[idx] = v;
                        if try_knot(
                            ky,
                            nx,
                            kb,
                            ss,
                            &mut nt_losses,
                            &mut nt_bits,
                            params,
                            obj,
                            &mut probe_tout,
                            &mut combined_block_map,
                        )? {
                            kx = nx;
                            cd_wins += 1;
                            dq_changed = true;
                            break;
                        }
                    }
                }
                for slot_i in 1..=3 {
                    let orig = ss[slot_i];
                    for &dir in &[-1.0f32, 1.0f32] {
                        let v = (orig + dir * 0.12).clamp(0.65, 1.45);
                        if (v - orig).abs() < 1e-4 {
                            continue;
                        }
                        let mut nss = ss;
                        nss[slot_i] = v;
                        if try_knot(
                            ky,
                            kx,
                            kb,
                            nss,
                            &mut nt_losses,
                            &mut nt_bits,
                            params,
                            obj,
                            &mut probe_tout,
                            &mut combined_block_map,
                        )? {
                            ss = nss;
                            cd_wins += 1;
                            dq_changed = true;
                            break;
                        }
                    }
                }
                if cd_wins > 0 && trace {
                    let dr_tot = 100.0 * (nt_bits / start_dq_bits.max(1.0)).ln();
                    let (_, net_tot) = obj.eval_move(&start_dq_losses, &nt_losses, dr_tot);
                    std::eprintln!(
                        "  [M2:dequant-cd] wins={cd_wins} dr={dr_tot:+.2}% net={net_tot:+.2}%",
                    );
                }
            }

            if dq_changed {
                encoder.transform_and_quantize_into_rdoq(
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
                    None,
                    stop,
                );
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
                let (rl, rb) = ctx.eval_full(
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
                nt_losses = rl.clone();
                nt_bits = rb;
                cur_losses = rl;
                cur_bits = rb;
            }
        }

        // Coordinate walk over x_qm_scale in 1..=6, then b_qm_scale in 0..=6.
        for is_b in [false, true] {
            let mut best_scale = if is_b {
                params.b_qm_scale
            } else {
                params.x_qm_scale
            };
            let mut best_net = 0.0f64;
            let mut best_losses = nt_losses.clone();
            let mut best_bits = nt_bits;
            let lo = if is_b { 0u32 } else { 1u32 };
            for sc in lo..=6u32 {
                if sc == best_scale {
                    continue;
                }
                let mut p_cand = params.clone();
                if is_b {
                    p_cand.b_qm_scale = sc;
                } else {
                    p_cand.x_qm_scale = sc;
                }
                let mut qf_tmp = quant_field.clone();
                encoder.transform_and_quantize_into_rdoq(
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    &p_cand,
                    &mut qf_tmp,
                    cfl_map,
                    ac_strategy,
                    &mut probe_tout,
                    None,
                    stop,
                );
                apply_dc_quant_pass(
                    encoder,
                    &p_cand,
                    &mut probe_tout,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                let (cl, cb) = ctx.eval_full(
                    obj,
                    &p_cand,
                    &qf_tmp,
                    cfl_map,
                    ac_strategy,
                    &probe_tout,
                    &cur_sharp,
                    &bcm,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                    &dc_emp,
                    false,
                    &mut combined_block_map,
                )?;
                let dr = 100.0 * (cb / nt_bits.max(1.0)).ln();
                let (ok, net) = obj.eval_move(&nt_losses, &cl, dr);
                if ok && net > best_net {
                    best_net = net;
                    best_scale = sc;
                    best_losses = cl;
                    best_bits = cb;
                }
            }
            let orig = if is_b {
                params.b_qm_scale
            } else {
                params.x_qm_scale
            };
            if best_scale != orig {
                if is_b {
                    params.b_qm_scale = best_scale;
                } else {
                    params.x_qm_scale = best_scale;
                }
                encoder.transform_and_quantize_into_rdoq(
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
                    None,
                    stop,
                );
                apply_dc_quant_pass(
                    encoder,
                    params,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                if trace {
                    std::eprintln!(
                        "  [M2:qm] {}_qm_scale {} -> {} net={best_net:+.2}%",
                        if is_b { "b" } else { "x" },
                        orig,
                        best_scale
                    );
                }
                nt_losses = best_losses.clone();
                nt_bits = best_bits;
                cur_losses = best_losses;
                cur_bits = best_bits;
            }
        }

        // Per-channel DC step fine-tuning race (with fresh empirical `DcEntropyModel`!).
        let dc_mul_prec_s24 = (1u32 << params.extra_dc_precision) as f32;
        let std_dq_s24 = [
            DC_QUANT[0] * dc_mul_prec_s24,
            DC_QUANT[1] * dc_mul_prec_s24,
            DC_QUANT[2] * dc_mul_prec_s24,
        ];
        let base_dq = params.dc_quant_custom.unwrap_or(std_dq_s24);
        let mut stage24_dc_changed = false;
        for c in [1usize, 0, 2] {
            let cur_dq_c = params.dc_quant_custom.unwrap_or(base_dq)[c];
            let mut best_dq_c = cur_dq_c;
            let mut best_net = 0.0f64;
            let mut best_losses = cur_losses.clone();
            let mut best_bits = cur_bits;
            let mut cand_dqs: Vec<f32> = [0.75f32, 0.88, 1.15, 1.35, 1.65]
                .iter()
                .map(|&mul| cur_dq_c * mul)
                .collect();
            if cur_dq_c < 0.90 * std_dq_s24[c] {
                cand_dqs.push(std_dq_s24[c]);
            }
            for raw_dq in cand_dqs {
                let scaled = raw_dq * 128.0;
                if !scaled.is_finite() || !(1e-3..=65000.0).contains(&scaled) {
                    continue;
                }
                let Ok(rt) = crate::f16::f16_roundtrip(scaled) else {
                    continue;
                };
                let cand_dq_c = rt / 128.0;
                if !cand_dq_c.is_finite() || cand_dq_c <= 0.0 {
                    continue;
                }
                let mut p_cand = params.clone();
                let mut ndq = p_cand.dc_quant_custom.unwrap_or(base_dq);
                ndq[c] = cand_dq_c;
                p_cand.dc_quant_custom = Some(ndq);
                p_cand.inv_dc_quant[c] = 1.0 / cand_dq_c;
                if knobs.dc_lf_cfl_opt {
                    super::super::quantize_wp::optimize_dc_cfl_lf(
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        &mut p_cand,
                    );
                }

                // Re-quantize DC only (AC is untouched!).
                let mut cand_tout_dc = transform_out.quant_dc.clone();
                requant_dc_only(
                    &p_cand,
                    &transform_out.float_dc,
                    &mut cand_tout_dc,
                    xsize_blocks,
                    ysize_blocks,
                );
                let saved_dc = core::mem::replace(&mut transform_out.quant_dc, cand_tout_dc);
                apply_dc_quant_pass(
                    encoder,
                    &p_cand,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                let cand_dc_emp = DcEntropyModel::from_dc(
                    &transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                    true,
                );
                let (cl, cb) = ctx.eval_full(
                    obj,
                    &p_cand,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    transform_out,
                    &cur_sharp,
                    &bcm,
                    custom_orders.as_deref(),
                    used_orders,
                    &ans_cost,
                    &cand_dc_emp,
                    false,
                    &mut combined_block_map,
                )?;
                transform_out.quant_dc = saved_dc;
                let dr = 100.0 * (cb / cur_bits.max(1.0)).ln();
                let (ok, net) = obj.eval_move(&cur_losses, &cl, dr);
                if ok && net > best_net {
                    best_net = net;
                    best_dq_c = cand_dq_c;
                    best_losses = cl;
                    best_bits = cb;
                }
            }
            if (best_dq_c - cur_dq_c).abs() > 1e-9 {
                stage24_dc_changed = true;
                let mut ndq = params.dc_quant_custom.unwrap_or(base_dq);
                ndq[c] = best_dq_c;
                params.dc_quant_custom = Some(ndq);
                params.inv_dc_quant[c] = 1.0 / best_dq_c;
                if knobs.dc_lf_cfl_opt {
                    super::super::quantize_wp::optimize_dc_cfl_lf(
                        &transform_out.float_dc,
                        xsize_blocks,
                        ysize_blocks,
                        params,
                    );
                }
                requant_dc_only(
                    params,
                    &transform_out.float_dc,
                    &mut transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                );
                apply_dc_quant_pass(
                    encoder,
                    params,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                if trace {
                    std::eprintln!(
                        "  [M2:dc] ch={c} dq {:.5} -> {:.5} net={best_net:+.2}%",
                        cur_dq_c,
                        best_dq_c
                    );
                }
                cur_losses = best_losses;
                cur_bits = best_bits;
            }
        }
        if stage24_dc_changed {
            dc_emp =
                DcEntropyModel::from_dc(&transform_out.quant_dc, xsize_blocks, ysize_blocks, true);
        }

        // Stage 2.4c-joint: Constant-Rate 2-D `(coarser DC, finer AC via global_scale)` Trade!
        // When DC consumes >= 28% of frame bits (every low/mid-bitrate photo & native frame),
        // single-channel DC coarsening at fixed AC suffers from linear-slope curvature and
        // asymmetric vetoes, leaving DC 1.25x-2.0x over-fine while starving AC. Jointly
        // coarsening DC and boosting `params.global_scale` (continuous 0.1%-precision AC scale,
        // zero `quant_field` fragmentation) compares pure perceptual quality at matched total
        // bitrate (`dr ≈ 0%`) across all metrics simultaneously!
        {
            let cur_dc_bits_j = dc_emp.total_bits_ma_calibrated(
                &transform_out.quant_dc,
                xsize_blocks,
                ysize_blocks,
            );
            if cur_dc_bits_j >= 0.28 * cur_bits.max(1.0) {
                let cur_ac_bits_j = (cur_bits - cur_dc_bits_j).max(1000.0);
                let cur_dq_j = params.dc_quant_custom.unwrap_or(std_dq_s24);
                // Build un-trellised baseline for apples-to-apples AC re-quantization comparison.
                let mut base_nt_tout = TransformOutput::new(xsize_blocks, ysize_blocks, None)?;
                let mut qf_nt_tmp = quant_field.clone();
                encoder.transform_and_quantize_into_rdoq(
                    xyb_x,
                    xyb_y,
                    xyb_b,
                    padded_width,
                    xsize_blocks,
                    ysize_blocks,
                    params,
                    &mut qf_nt_tmp,
                    cfl_map,
                    ac_strategy,
                    &mut base_nt_tout,
                    None,
                    stop,
                );
                apply_dc_quant_pass(
                    encoder,
                    params,
                    &mut base_nt_tout,
                    xsize_blocks,
                    ysize_blocks,
                    &active_dc_knobs,
                );
                let (base_bcm, base_co, base_uo, base_ac, base_dc_emp) = rebuild_entropy_models(
                    encoder,
                    &base_nt_tout,
                    ac_strategy,
                    quant_field,
                    params,
                    xsize_blocks,
                    ysize_blocks,
                    knobs,
                )?;
                let (base_nt_losses, base_nt_bits) = ctx.eval_full(
                    obj,
                    params,
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    &base_nt_tout,
                    &cur_sharp,
                    &base_bcm,
                    base_co.as_deref(),
                    base_uo,
                    &base_ac,
                    &base_dc_emp,
                    false,
                    &mut combined_block_map,
                )?;
                let base_dc_bits_j = base_dc_emp.total_bits_ma_calibrated(
                    &base_nt_tout.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                );

                // Candidate effective-DC coarsening multipliers `[X, Y, B]`.
                let mut dc_profiles: Vec<(&'static str, [f32; 3])> = vec![
                    ("dc1.25x", [1.25, 1.25, 1.25]),
                    ("dc1.55x", [1.55, 1.55, 1.55]),
                    ("dc1.95x", [1.95, 1.95, 1.95]),
                    ("y1.45x-c1.15x", [1.15, 1.45, 1.15]),
                ];
                if cur_dq_j[1] < 0.88 * std_dq_s24[1] {
                    let y_to_std = (std_dq_s24[1] / cur_dq_j[1]).clamp(1.10, 2.60);
                    let x_to_std = (std_dq_s24[0] / cur_dq_j[0]).clamp(1.00, 2.20);
                    let b_to_std = (std_dq_s24[2] / cur_dq_j[2]).clamp(1.00, 2.20);
                    dc_profiles.push(("dc-std1.0x", [x_to_std, y_to_std, b_to_std]));
                }

                let mut best_j_net = 0.15f64; // require clear win before replacing Stage 2.4 state
                let mut best_j_name: &'static str = "";
                let mut best_j_ac_mul = 1.0f32;
                let mut best_j_params: Option<DistanceParams> = None;
                let mut best_j_dr = 0.0f64;

                let mut cand_tout = TransformOutput::new(xsize_blocks, ysize_blocks, None)?;
                for &(pname, dc_muls) in &dc_profiles {
                    // First estimate DC bits saved using DC-only requantization (0 AC cost!).
                    let mut p_dc_only = params.clone();
                    let mut ndq_probe = cur_dq_j;
                    let mut valid = true;
                    for c in 0..3 {
                        let target = (cur_dq_j[c] * dc_muls[c])
                            .clamp(std_dq_s24[c] * 0.25, std_dq_s24[c] * 2.80);
                        let wire = (target * 128.0).clamp(1e-3, 65000.0);
                        match crate::f16::f16_roundtrip(wire) {
                            Ok(rt) if rt > 0.0 && rt.is_finite() => {
                                ndq_probe[c] = rt / 128.0;
                                p_dc_only.inv_dc_quant[c] = 1.0 / ndq_probe[c];
                            }
                            _ => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if !valid {
                        continue;
                    }
                    p_dc_only.dc_quant_custom = Some(ndq_probe);
                    if knobs.dc_lf_cfl_opt {
                        super::super::quantize_wp::optimize_dc_cfl_lf(
                            &transform_out.float_dc,
                            xsize_blocks,
                            ysize_blocks,
                            &mut p_dc_only,
                        );
                    }
                    let mut probe_dc = transform_out.quant_dc.clone();
                    requant_dc_only(
                        &p_dc_only,
                        &transform_out.float_dc,
                        &mut probe_dc,
                        xsize_blocks,
                        ysize_blocks,
                    );
                    if !dc_levels_in_range(&probe_dc) {
                        continue;
                    }
                    let saved_dc_tmp = core::mem::replace(&mut cand_tout.quant_dc, probe_dc);
                    cand_tout.float_dc = transform_out.float_dc.clone();
                    apply_dc_quant_pass(
                        encoder,
                        &p_dc_only,
                        &mut cand_tout,
                        xsize_blocks,
                        ysize_blocks,
                        &active_dc_knobs,
                    );
                    let est_dc_emp = DcEntropyModel::from_dc(
                        &cand_tout.quant_dc,
                        xsize_blocks,
                        ysize_blocks,
                        true,
                    );
                    let est_dc_bits = est_dc_emp.total_bits_ma_calibrated(
                        &cand_tout.quant_dc,
                        xsize_blocks,
                        ysize_blocks,
                    );
                    cand_tout.quant_dc = saved_dc_tmp;
                    let dc_saved = base_dc_bits_j - est_dc_bits;
                    if dc_saved < 400.0 {
                        continue;
                    }

                    // Bracket `dr ≈ 0%` with 3 continuous `global_scale` AC multipliers.
                    let est_ac_mul =
                        (1.0 + 0.65 * (dc_saved / cur_ac_bits_j) as f32).clamp(1.06, 1.65);
                    for &ac_fac in &[0.92f32, 1.00, 1.14] {
                        let ac_mul = (est_ac_mul * ac_fac).clamp(1.04, 1.85);
                        let new_gs =
                            ((params.global_scale as f32 * ac_mul).round() as i32).clamp(1, 65536);
                        if new_gs == params.global_scale {
                            continue;
                        }
                        let mut p_cand = params.clone();
                        p_cand.global_scale = new_gs;
                        p_cand.scale = new_gs as f32 / 65536.0;
                        p_cand.inv_scale = 1.0 / p_cand.scale;
                        p_cand.scale_dc = (p_cand.quant_dc as f32) * p_cand.scale;
                        let eff_ratio = p_cand.scale_dc / params.scale_dc.max(1e-12);
                        let mut ndq = cur_dq_j;
                        let mut ok_dq = true;
                        for c in 0..3 {
                            let target = (ndq_probe[c] * eff_ratio).clamp(1e-5, 500.0);
                            let wire = (target * 128.0).clamp(1e-3, 65000.0);
                            match crate::f16::f16_roundtrip(wire) {
                                Ok(rt) if rt > 0.0 && rt.is_finite() => {
                                    ndq[c] = rt / 128.0;
                                    p_cand.inv_dc_quant[c] = 1.0 / ndq[c];
                                }
                                _ => {
                                    ok_dq = false;
                                    break;
                                }
                            }
                        }
                        if !ok_dq {
                            continue;
                        }
                        p_cand.dc_quant_custom = Some(ndq);
                        if knobs.dc_lf_cfl_opt {
                            super::super::quantize_wp::optimize_dc_cfl_lf(
                                &transform_out.float_dc,
                                xsize_blocks,
                                ysize_blocks,
                                &mut p_cand,
                            );
                        }
                        let mut qf_c = quant_field.clone();
                        encoder.transform_and_quantize_into_rdoq(
                            xyb_x,
                            xyb_y,
                            xyb_b,
                            padded_width,
                            xsize_blocks,
                            ysize_blocks,
                            &p_cand,
                            &mut qf_c,
                            cfl_map,
                            ac_strategy,
                            &mut cand_tout,
                            None,
                            stop,
                        );
                        if !dc_levels_in_range(&cand_tout.quant_dc) {
                            continue;
                        }
                        apply_dc_quant_pass(
                            encoder,
                            &p_cand,
                            &mut cand_tout,
                            xsize_blocks,
                            ysize_blocks,
                            &active_dc_knobs,
                        );
                        let (c_bcm, c_co, c_uo, c_ac, cand_dc_emp) = rebuild_entropy_models(
                            encoder,
                            &cand_tout,
                            ac_strategy,
                            &qf_c,
                            &p_cand,
                            xsize_blocks,
                            ysize_blocks,
                            knobs,
                        )?;
                        let (cl, cb) = ctx.eval_full(
                            obj,
                            &p_cand,
                            &qf_c,
                            cfl_map,
                            ac_strategy,
                            &cand_tout,
                            &cur_sharp,
                            &c_bcm,
                            c_co.as_deref(),
                            c_uo,
                            &c_ac,
                            &cand_dc_emp,
                            false,
                            &mut combined_block_map,
                        )?;
                        let dr = 100.0 * (cb / base_nt_bits.max(1.0)).ln();
                        let (ok_j, net_j) = obj.eval_move(&base_nt_losses, &cl, dr);
                        if ok_j && net_j > best_j_net {
                            best_j_net = net_j;
                            best_j_name = pname;
                            best_j_ac_mul = ac_mul;
                            best_j_dr = dr;
                            best_j_params = Some(p_cand);
                        }
                    }
                }

                if let Some(win_p) = best_j_params {
                    *params = win_p;
                    encoder.transform_and_quantize_into_rdoq(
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
                        None,
                        stop,
                    );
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
                    if trace {
                        std::eprintln!(
                            "  [M2:dc-ac-trade] {best_j_name} ac={best_j_ac_mul:.2}x gs={} dr={best_j_dr:+.2}% net={best_j_net:+.2}%",
                            params.global_scale,
                        );
                    }
                    cur_losses = nl;
                    cur_bits = nb;
                }
            }
        }
        if obj.mode2_dc_rdo_race && !knobs.dc_nl_wp && !encoder.profile.use_libjxl_wp_dc_quant {
            let mut best_lam_net = 0.0f64;
            let mut best_lam_pair = (
                active_dc_knobs.dc_y_price_lambda,
                active_dc_knobs.dc_chroma_price_lambda,
            );
            let mut best_lam_losses = cur_losses.clone();
            let mut best_lam_bits = cur_bits;
            let mut best_lam_qdc: Option<[Vec<Vec<i32>>; 3]> = None;
            for &(yl, cl_lam) in &[
                (0.0f32, 0.0f32),
                (0.0, 0.08),
                (0.0, 0.16),
                (0.0, 0.28),
                (0.02, 0.08),
                (0.04, 0.14),
                (0.08, 0.24),
            ] {
                if (yl - active_dc_knobs.dc_y_price_lambda).abs() < 1e-4
                    && (cl_lam - active_dc_knobs.dc_chroma_price_lambda).abs() < 1e-4
                {
                    continue;
                }
                let mut cand_qdc = transform_out.quant_dc.clone();
                requant_dc_only(
                    params,
                    &transform_out.float_dc,
                    &mut cand_qdc,
                    xsize_blocks,
                    ysize_blocks,
                );
                let mut cand_knobs = active_dc_knobs;
                cand_knobs.dc_y_price_lambda = yl;
                cand_knobs.dc_chroma_price_lambda = cl_lam;
                let saved_dc = core::mem::replace(&mut transform_out.quant_dc, cand_qdc);
                apply_dc_quant_pass(
                    encoder,
                    params,
                    transform_out,
                    xsize_blocks,
                    ysize_blocks,
                    &cand_knobs,
                );
                let cand_dc_emp = DcEntropyModel::from_dc(
                    &transform_out.quant_dc,
                    xsize_blocks,
                    ysize_blocks,
                    true,
                );
                let (cl, cb) = ctx.eval_full(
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
                    &cand_dc_emp,
                    false,
                    &mut combined_block_map,
                )?;
                let tried_qdc = core::mem::replace(&mut transform_out.quant_dc, saved_dc);
                let dr = 100.0 * (cb / cur_bits.max(1.0)).ln();
                let (ok, net) = obj.eval_move(&cur_losses, &cl, dr);
                if ok && net > best_lam_net {
                    best_lam_net = net;
                    best_lam_pair = (yl, cl_lam);
                    best_lam_losses = cl;
                    best_lam_bits = cb;
                    best_lam_qdc = Some(tried_qdc);
                }
            }
            if let Some(win_qdc) = best_lam_qdc {
                transform_out.quant_dc = win_qdc;
                active_dc_knobs.dc_y_price_lambda = best_lam_pair.0;
                active_dc_knobs.dc_chroma_price_lambda = best_lam_pair.1;
                if trace {
                    std::eprintln!(
                        "  [M2:dc-rdo] y_lam={:.2} c_lam={:.2} dr={:+.2}% net={best_lam_net:+.2}%",
                        best_lam_pair.0,
                        best_lam_pair.1,
                        100.0 * (best_lam_bits / cur_bits.max(1.0)).ln(),
                    );
                }
                cur_losses = best_lam_losses;
                cur_bits = best_lam_bits;
            }
        }

        // Stage 2.4e: Exact-arbitrated low-rate CfL plane pruning (zeroing `ytob` or both
        // `ytox`/`ytob` when chroma AC is sparse saves ~150-250 B of LfGroup modular bits!).
        {
            let has_b = cfl_map.ytob.iter().any(|&v| v != 0);
            let has_x = cfl_map.ytox.iter().any(|&v| v != 0);
            if has_b || has_x {
                let mut cfl_cands: Vec<(&'static str, CflMap)> = Vec::new();
                if has_b {
                    let mut cb = cfl_map.clone();
                    cb.ytob.fill(0);
                    cfl_cands.push(("ytob=0", cb));
                }
                if has_x && has_b {
                    let mut cboth = cfl_map.clone();
                    cboth.ytox.fill(0);
                    cboth.ytob.fill(0);
                    cfl_cands.push(("ytox=0,ytob=0", cboth));
                }
                let mut best_cfl_net = 0.0f64;
                let mut best_cfl_tag: Option<&'static str> = None;
                let mut best_cfl_map: Option<CflMap> = None;
                let mut best_cfl_losses = cur_losses.clone();
                let mut best_cfl_bits = cur_bits;
                for (tag, cand_cfl) in cfl_cands {
                    let mut qf_tmp = quant_field.clone();
                    encoder.transform_and_quantize_into_rdoq(
                        xyb_x,
                        xyb_y,
                        xyb_b,
                        padded_width,
                        xsize_blocks,
                        ysize_blocks,
                        params,
                        &mut qf_tmp,
                        &cand_cfl,
                        ac_strategy,
                        &mut probe_tout,
                        None,
                        stop,
                    );
                    apply_dc_quant_pass(
                        encoder,
                        params,
                        &mut probe_tout,
                        xsize_blocks,
                        ysize_blocks,
                        &active_dc_knobs,
                    );
                    let (cl, cb) = ctx.eval_full(
                        obj,
                        params,
                        &qf_tmp,
                        &cand_cfl,
                        ac_strategy,
                        &probe_tout,
                        &cur_sharp,
                        &bcm,
                        custom_orders.as_deref(),
                        used_orders,
                        &ans_cost,
                        &dc_emp,
                        false,
                        &mut combined_block_map,
                    )?;
                    let dr = 100.0 * (cb / cur_bits.max(1.0)).ln();
                    let (ok, net) = obj.eval_move(&cur_losses, &cl, dr);
                    if ok && net > best_cfl_net {
                        best_cfl_net = net;
                        best_cfl_tag = Some(tag);
                        best_cfl_map = Some(cand_cfl);
                        best_cfl_losses = cl;
                        best_cfl_bits = cb;
                    }
                }
                if let (Some(tag), Some(win_cfl)) = (best_cfl_tag, best_cfl_map) {
                    *cfl_map = win_cfl;
                    encoder.transform_and_quantize_into_rdoq(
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
                        None,
                        stop,
                    );
                    apply_dc_quant_pass(
                        encoder,
                        params,
                        transform_out,
                        xsize_blocks,
                        ysize_blocks,
                        &active_dc_knobs,
                    );
                    if trace {
                        std::eprintln!(
                            "  [M2:cfl-zero] {tag} dr={:+.2}% net={best_cfl_net:+.2}%",
                            100.0 * (best_cfl_bits / cur_bits.max(1.0)).ln(),
                        );
                    }
                    cur_losses = best_cfl_losses;
                    cur_bits = best_cfl_bits;
                }
            }
        }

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

/// Stage 2.4b: Post-layout/QF/QM exact Viterbi AC trellis race.
pub(super) fn pass_ac_trellis(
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
    let mut cur_losses;
    let mut cur_bits;
    let mut combined_block_map = core::mem::take(&mut state.combined_block_map);
    let mut active_dc_knobs = state.active_dc_knobs;
    // -------------------------------------------------------------------
    // Stage 2.4b: Post-Layout/QF/QM Exact Viterbi AC Trellis Race
    //             Driven by active IQA objective's spatial map + exact ANS!
    // -------------------------------------------------------------------
    {
        crate::error::check_stop(stop)?;
        // Refresh combined spatial distortion map on the final layout/QF/QM state.
        let (nl_m, nb_m) = ctx.eval_full(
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
        cur_losses = nl_m;
        cur_bits = nb_m;

        let pre_qac = CompactQuantAc::from_quant_ac(&transform_out.quant_ac);
        let pre_nz = transform_out.nzeros.clone();
        let pre_rnz = transform_out.raw_nzeros.clone();
        let base_lam = if knobs.trellis_lambda > 0.0 {
            knobs.trellis_lambda
        } else {
            0.042
        };

        let mut best_net = 0.0f64;
        let mut best_scale = 0.0f32;
        let mut best_qac: Option<CompactQuantAc> = None;
        let mut best_nz: Option<[Vec<Vec<u8>>; 3]> = None;
        let mut best_rnz: Option<[Vec<Vec<u16>>; 3]> = None;
        let mut best_losses = cur_losses.clone();
        let mut best_bits = cur_bits;

        for &scale in &[0.15f32, 0.35, 0.65, 1.00, 1.45, 2.00] {
            pre_qac.restore_into(&mut transform_out.quant_ac);
            transform_out.nzeros = pre_nz.clone();
            transform_out.raw_nzeros = pre_rnz.clone();
            let mut knobs_t = *knobs;
            knobs_t.trellis_viterbi = true;
            knobs_t.trellis_lambda = base_lam * scale;
            knobs_t.trellis_ans_passes = 1;
            knobs_t.trellis_ssim2_exact = false;
            knobs_t.trellis_d_prime_pow = knobs.trellis_d_prime_pow.max(0.25);

            encoder.optimize_ac_trellis_two_pass(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                quant_field,
                None,
                cfl_map,
                ac_strategy,
                transform_out,
                &combined_block_map,
                0.0,
                None,
                &knobs_t,
                None,
                stop,
            )?;
            let (tbcm, tco, tuo, tac, tdc) = rebuild_entropy_models(
                encoder,
                transform_out,
                ac_strategy,
                quant_field,
                params,
                xsize_blocks,
                ysize_blocks,
                knobs,
            )?;
            let (cl, cb) = ctx.eval_full(
                obj,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &tbcm,
                tco.as_deref(),
                tuo,
                &tac,
                &tdc,
                false,
                &mut combined_block_map,
            )?;
            let dr = 100.0 * (cb / cur_bits.max(1.0)).ln();
            let (ok, net) = obj.eval_move(&cur_losses, &cl, dr);
            if ok && net > best_net {
                best_net = net;
                best_scale = scale;
                best_qac = Some(CompactQuantAc::from_quant_ac(&transform_out.quant_ac));
                best_nz = Some(transform_out.nzeros.clone());
                best_rnz = Some(transform_out.raw_nzeros.clone());
                best_losses = cl;
                best_bits = cb;
            }
        }

        if best_scale > 0.0 {
            // Refine the winning scale with a 2-pass ANS-converged Viterbi trellis and keep
            // whichever of 1-pass vs 2-pass achieves higher exact `IqaObjective` net gain.
            pre_qac.restore_into(&mut transform_out.quant_ac);
            transform_out.nzeros = pre_nz.clone();
            transform_out.raw_nzeros = pre_rnz.clone();
            let mut knobs_t2 = *knobs;
            knobs_t2.trellis_viterbi = true;
            knobs_t2.trellis_lambda = base_lam * best_scale;
            knobs_t2.trellis_ans_passes = 2;
            knobs_t2.trellis_ssim2_exact = false;
            knobs_t2.trellis_d_prime_pow = knobs.trellis_d_prime_pow.max(0.25);

            encoder.optimize_ac_trellis_two_pass(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                quant_field,
                None,
                cfl_map,
                ac_strategy,
                transform_out,
                &combined_block_map,
                0.0,
                None,
                &knobs_t2,
                None,
                stop,
            )?;
            let (tbcm2, tco2, tuo2, tac2, tdc2) = rebuild_entropy_models(
                encoder,
                transform_out,
                ac_strategy,
                quant_field,
                params,
                xsize_blocks,
                ysize_blocks,
                knobs,
            )?;
            let (cl2, cb2) = ctx.eval_full(
                obj,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &tbcm2,
                tco2.as_deref(),
                tuo2,
                &tac2,
                &tdc2,
                false,
                &mut combined_block_map,
            )?;
            let dr2 = 100.0 * (cb2 / cur_bits.max(1.0)).ln();
            let (ok2, net2) = obj.eval_move(&cur_losses, &cl2, dr2);
            if ok2 && net2 >= best_net {
                best_net = net2;
                cur_losses = cl2;
                cur_bits = cb2;
                bcm = tbcm2;
                custom_orders = tco2;
                used_orders = tuo2;
                ans_cost = tac2;
                dc_emp = tdc2;
            } else {
                best_qac.unwrap().restore_into(&mut transform_out.quant_ac);
                transform_out.nzeros = best_nz.unwrap();
                transform_out.raw_nzeros = best_rnz.unwrap();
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
                cur_losses = best_losses;
                cur_bits = best_bits;
                bcm = nbcm;
                custom_orders = nco;
                used_orders = nuo;
                ans_cost = nac;
                dc_emp = ndc;
            }
            if trace {
                std::eprintln!(
                    "  [M2:trellis] scale={best_scale:.2}x (lam={:.4}) net={best_net:+.2}% bits={:.0}",
                    base_lam * best_scale,
                    cur_bits,
                );
            }
        } else {
            pre_qac.restore_into(&mut transform_out.quant_ac);
            transform_out.nzeros = pre_nz;
            transform_out.raw_nzeros = pre_rnz;
            if trace {
                std::eprintln!("  [M2:trellis] no scale improved objective; kept pre-trellis AC");
            }
        }
    }

    state.trellis_applied = true;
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

/// Stage 2.6: Post-polish exact EPF iters/sharpness/sigma/map race with continuous `lambda_decode`.
pub(super) fn pass_epf(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    obj: &mut IqaObjective,
    pre_m2_sharp: Option<&[u8]>,
) -> Result<()> {
    if !obj.mode2_epf_race {
        state.recompute_decode_cost(ctx);
        return Ok(());
    }
    crate::error::check_stop(ctx.stop)?;
    // This last pass only asks for scalar losses.
    if let Some(scratch) = &mut ctx.ssim2_scratch {
        scratch.release_spatial_errors();
    }

    let xsize_blocks = ctx.xsize_blocks;
    let ysize_blocks = ctx.ysize_blocks;
    let num_blocks = ctx.num_blocks;
    let constraints = ctx.constraints;
    let trace = ctx.trace;
    let params = &mut *state.params;
    let ac_strategy = &*state.ac_strategy;
    let transform_out = &*state.transform_out;
    let (d128_frac, sub8_frac) =
        DecodeCostModel::strategy_area_fractions(ac_strategy, xsize_blocks, ysize_blocks);
    let gaborish = ctx.encoder.enable_gaborish;
    let patches = ctx.patches_data.is_some();
    let decode_cost = |iters, adaptive| {
        DecodeCostModel::estimate_relative_cost(
            iters, adaptive, gaborish, patches, d128_frac, sub8_frac,
        )
    };
    let epf_sharpness = &mut *state.epf_sharpness;
    let mut cur_sharp = core::mem::take(&mut state.cur_sharp);
    let mut cur_losses = core::mem::take(&mut state.cur_losses);
    let cur_bits = state.cur_bits;
    let mut trials = EpfTrials::new(
        ctx,
        params,
        state.quant_field,
        state.cfl_map,
        ac_strategy,
        transform_out,
        obj.memory_budget.max_working_bytes,
    );

    let mut best_iters = params.epf_iters;
    let mut best_sigma = params.epf_sigma;
    let mut best_sharp = cur_sharp.clone();
    let mut best_is_custom = epf_sharpness.is_some();
    let mut best_net = 0.0f64;
    let mut best_losses = cur_losses.clone();
    let sharp_meta_bits = 0.35 * num_blocks as f64;
    let cur_extra_bits = if best_is_custom { sharp_meta_bits } else { 0.0 };

    let mut candidates: Vec<(u32, Option<u8>, Option<super::super::epf::EpfSigmaParams>)> =
        vec![(0, None, None)];
    let sigma_opts: Vec<Option<super::super::epf::EpfSigmaParams>> = if params.epf_sigma.is_some() {
        vec![params.epf_sigma, None]
    } else {
        vec![None]
    };
    for sig in sigma_opts {
        for it in 1..=constraints.max_epf_iters.min(3) {
            for sv in [1u8, 2, 4, 6, 7] {
                candidates.push((it, Some(sv), sig));
            }
        }
    }
    for (cand_it, cand_sv, cand_sig) in candidates {
        let mut p_cand = params.clone();
        p_cand.epf_iters = cand_it;
        p_cand.epf_sigma = cand_sig;
        let sharp_vec = match cand_sv {
            Some(v) => vec![v; num_blocks],
            None => cur_sharp.clone(),
        };
        let cl = trials.score(ctx, obj, p_cand.epf_iters, p_cand.epf_sigma, &sharp_vec)?;
        // Uniform sharpness costs 0 extra bits vs existing per-block sharpness map!
        let cand_extra = 0.0f64;
        let dr = 100.0 * (cand_extra - cur_extra_bits) / cur_bits.max(1.0);
        let base_dec = decode_cost(params.epf_iters, epf_sharpness.is_some());
        let cand_dec = decode_cost(cand_it, false);
        let (ok, net) = obj.eval_move_with_decode(&cur_losses, &cl, dr, base_dec, cand_dec);
        if ok && net > best_net {
            best_net = net;
            best_iters = cand_it;
            best_sigma = cand_sig;
            best_sharp = sharp_vec;
            best_is_custom = false;
            best_losses = cl;
        }
    }
    if best_net > 0.0 {
        params.epf_iters = best_iters;
        params.epf_sigma = best_sigma;
        *epf_sharpness = Some(best_sharp.clone());
        cur_sharp = best_sharp;
        cur_losses = best_losses;
        if trace {
            std::eprintln!(
                "  [M2:epf] iters={} sharp={} custom_sig={} net={best_net:+.2}%",
                params.epf_iters,
                cur_sharp[0],
                params.epf_sigma.is_some(),
            );
        }
    } else if best_is_custom {
        *epf_sharpness = Some(best_sharp);
    }

    // Refine `epf_sigma.quant_mul` (gentle 0.18..0.35 or strong 0.62..1.20) AND
    // `pass0_sigma_scale` (Adaptive-style 0.9..3.6 when `epf_iters == 3`) around winning EPF!
    if params.epf_iters > 0 {
        let had_custom_sig = params.epf_sigma.is_some();
        let mut best_sig_net = 0.0f64;
        let mut best_sig: Option<super::super::epf::EpfSigmaParams> = params.epf_sigma;
        let mut best_sig_losses = cur_losses.clone();
        let base_sig = params.epf_sigma.unwrap_or_default();
        for &qmul in &[
            0.10f32, 0.13, 0.18, 0.25, 0.35, 0.46, 0.62, 0.80, 0.96, 1.20,
        ] {
            let mut sig = base_sig;
            sig.quant_mul = qmul;
            let Ok(rt_sig) = sig.f16_roundtripped() else {
                continue;
            };
            let cl = trials.score(ctx, obj, params.epf_iters, Some(rt_sig), &cur_sharp)?;
            // Custom epf_sigma header costs ~50 bits if not already custom.
            let extra_bits = if had_custom_sig { 0.0 } else { 50.0 };
            let dr = 100.0 * extra_bits / cur_bits.max(1.0);
            let (ok, net) = obj.eval_move(&cur_losses, &cl, dr);
            if ok && net > best_sig_net {
                best_sig_net = net;
                best_sig = Some(rt_sig);
                best_sig_losses = cl;
            }
        }
        if best_sig_net > 0.0 {
            params.epf_sigma = best_sig;
            cur_losses = best_sig_losses;
            if trace {
                std::eprintln!(
                    "  [M2:epf-sig] quant_mul={:.3} net={best_sig_net:+.2}%",
                    params.epf_sigma.map(|s| s.quant_mul).unwrap_or(0.46),
                );
            }
        }
        if params.epf_iters >= 2 {
            let had_custom2 = params.epf_sigma.is_some();
            let cur_sig = params.epf_sigma.unwrap_or_default();
            let mut best_p0_net = 0.0f64;
            let mut best_p0_sig: Option<super::super::epf::EpfSigmaParams> = params.epf_sigma;
            let mut best_p0_losses = cur_losses.clone();
            let cur_p2 = cur_sig.pass2_sigma_scale;
            let p2_cands: &[f32] = if (cur_p2 - 6.5).abs() > 0.25 {
                &[cur_p2, 6.5]
            } else {
                &[cur_p2]
            };
            let p0_cands: &[f32] = if params.epf_iters == 3 {
                &[0.9f32, 1.8, 2.8, 3.6]
            } else {
                &[cur_sig.pass0_sigma_scale]
            };
            for &p2 in p2_cands {
                for &p0 in p0_cands {
                    if (p0 - cur_sig.pass0_sigma_scale).abs() < 0.05 && (p2 - cur_p2).abs() < 0.05 {
                        continue;
                    }
                    let mut sig = cur_sig;
                    sig.pass0_sigma_scale = p0;
                    sig.pass2_sigma_scale = p2;
                    if (p2 - 6.5).abs() < 0.05 {
                        sig.border_sad_mul = 2.0 / 3.0;
                    }
                    let Ok(rt_sig) = sig.f16_roundtripped() else {
                        continue;
                    };
                    let cl = trials.score(ctx, obj, params.epf_iters, Some(rt_sig), &cur_sharp)?;
                    let extra_bits = if had_custom2 { 0.0 } else { 50.0 };
                    let dr = 100.0 * extra_bits / cur_bits.max(1.0);
                    let (ok, net) = obj.eval_move(&cur_losses, &cl, dr);
                    if ok && net > best_p0_net {
                        best_p0_net = net;
                        best_p0_sig = Some(rt_sig);
                        best_p0_losses = cl;
                    }
                }
            }
            if best_p0_net > 0.0 {
                params.epf_sigma = best_p0_sig;
                cur_losses = best_p0_losses;
                if trace {
                    std::eprintln!(
                        "  [M2:epf-p0] pass0={:.2} pass2={:.2} qmul={:.3} net={best_p0_net:+.2}%",
                        params.epf_sigma.map(|s| s.pass0_sigma_scale).unwrap_or(0.9),
                        params.epf_sigma.map(|s| s.pass2_sigma_scale).unwrap_or(6.5),
                        params.epf_sigma.map(|s| s.quant_mul).unwrap_or(0.46),
                    );
                }
            }
        }

        // Stage 2.6b: Per-block activity-adaptive EPF sharpness map race
        // (preserves crisp high-contrast edges while smoothing flat/large blocks).
        if obj.mode2_epf_map_race && constraints.allow_epf_sharpness_map && num_blocks >= 4 {
            let base_sv = cur_sharp[0];
            // Compute per-block Y AC energy (0 ms, already in memory).
            let mut ac_energy = vec![0.0f32; num_blocks];
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    let blk = &transform_out.quant_ac[1][by][bx];
                    let mut e = 0.0f32;
                    for &v in &blk[1..] {
                        e += (v as f32).abs();
                    }
                    ac_energy[by * xsize_blocks + bx] = e;
                }
            }
            let mut sorted_e = ac_energy.clone();
            sorted_e.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
            let p80 = sorted_e[(sorted_e.len() * 80) / 100].max(1.0);
            let p50 = sorted_e[(sorted_e.len() * 50) / 100].max(0.5);

            let mut map_cands: Vec<(&'static str, Vec<u8>)> = Vec::with_capacity(4);
            if let Some(orig_map) = pre_m2_sharp
                && orig_map.len() == num_blocks
                && orig_map.iter().any(|&v| v != orig_map[0])
            {
                map_cands.push(("orig-adaptive", orig_map.to_vec()));
            }
            // Candidate 1: edge_protect_light
            let mut m_light = vec![base_sv; num_blocks];
            // Candidate 2: edge_protect_strong
            let mut m_strong = vec![base_sv; num_blocks];
            // Candidate 3: flat_boost (boost smooth/zero-AC blocks, protect sharp edges)
            let mut m_flat = vec![base_sv; num_blocks];
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    let idx = by * xsize_blocks + bx;
                    let e = ac_energy[idx];
                    let large = ac_strategy.covered_blocks_x(bx, by)
                        * ac_strategy.covered_blocks_y(bx, by)
                        >= 4;
                    if e >= p80 {
                        m_light[idx] = base_sv.saturating_sub(3).max(1);
                        m_strong[idx] = 1;
                        m_flat[idx] = base_sv.saturating_sub(2).max(1);
                    } else if e >= p50 {
                        m_light[idx] = base_sv.saturating_sub(1).max(1);
                        m_strong[idx] = base_sv.saturating_sub(2).max(2);
                        m_flat[idx] = base_sv;
                    } else if large || e < 0.5 {
                        m_light[idx] = base_sv;
                        m_strong[idx] = (base_sv + 1).min(7);
                        m_flat[idx] = (base_sv + 2).min(7);
                    }
                }
            }
            map_cands.push(("edge-light", m_light));
            map_cands.push(("edge-strong", m_strong));
            map_cands.push(("flat-boost", m_flat));

            let currently_uniform = cur_sharp.iter().all(|&v| v == cur_sharp[0]);
            let map_extra_bits = if currently_uniform {
                0.18 * num_blocks as f64
            } else {
                0.0
            };
            let mut best_map_net = 0.0f64;
            let mut best_map_name = "";
            let mut best_map: Option<Vec<u8>> = None;
            let mut best_map_losses = cur_losses.clone();
            for (name, cand_map) in map_cands {
                if cand_map == cur_sharp {
                    continue;
                }
                let cl = trials.score(ctx, obj, params.epf_iters, params.epf_sigma, &cand_map)?;
                let dr = 100.0 * map_extra_bits / cur_bits.max(1.0);
                let base_dec = decode_cost(params.epf_iters, epf_sharpness.is_some());
                let cand_dec = decode_cost(params.epf_iters, true);
                let (ok, net) = obj.eval_move_with_decode(&cur_losses, &cl, dr, base_dec, cand_dec);
                if ok && net > best_map_net {
                    best_map_net = net;
                    best_map_name = name;
                    best_map = Some(cand_map);
                    best_map_losses = cl;
                }
            }
            if let Some(win_map) = best_map {
                cur_sharp = win_map.clone();
                *epf_sharpness = Some(win_map);
                cur_losses = best_map_losses;
                if trace {
                    std::eprintln!(
                        "  [M2:epf-map] profile={best_map_name} net={best_map_net:+.2}%"
                    );
                }
            }
        }
    }

    state.cur_sharp = cur_sharp;
    state.cur_losses = cur_losses;
    state.recompute_decode_cost(ctx);
    Ok(())
}

/// Build a closed-form KKT radial-knot Mode-6 dequant candidate directly from the current
/// frame's AC activity and spatial perceptual sensitivity map (`< 0.5 ms`, zero forward passes).
fn estimate_kkt_mode6_knots_from_frame(
    transform_out: &TransformOutput,
    quant_field: &[u8],
    combined_block_map: &[f32],
    xsize_blocks: usize,
    ysize_blocks: usize,
) -> Option<super::super::rdo_math::KktMode6Knobs> {
    use super::super::rdo_math::{RadialBandStats, kkt_fit_mode6_dequant_knots, sqrt_f64};

    let n_blks = xsize_blocks * ysize_blocks;
    if n_blks == 0 || quant_field.len() < n_blks || combined_block_map.len() < n_blks {
        return None;
    }

    const NBINS: usize = 8;
    let mut energy = [[0.0f64; NBINS]; 3];
    let mut active = [[0.0f64; NBINS]; 3];
    let mut u_sum = [[0.0f64; NBINS]; 3];
    let mut u_cnt = [[0usize; NBINS]; 3];

    // Precompute normalized physical radial coordinate `u in [0, 1]` and bin for each 8x8 AC index.
    let mut bin_of = [0usize; 64];
    let mut u_of = [0.0f64; 64];
    let inv_rmax = 1.0 / sqrt_f64(98.0);
    for k in 1..64usize {
        let fx = (k % 8) as f64;
        let fy = (k / 8) as f64;
        let u = (sqrt_f64(fx * fx + fy * fy) * inv_rmax).min(1.0);
        let b = ((u * (NBINS as f64 - 1e-6)) as usize).min(NBINS - 1);
        bin_of[k] = b;
        u_of[k] = u;
    }

    let mean_map = (combined_block_map
        .iter()
        .map(|&v| f64::from(v.max(0.0)))
        .sum::<f64>()
        / n_blks as f64)
        .max(1e-6);

    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            let bidx = by * xsize_blocks + bx;
            let w_blk = (0.5 + 0.5 * f64::from(combined_block_map[bidx].max(0.0)) / mean_map)
                .clamp(0.25, 4.0);
            let qf = f64::from(quant_field[bidx].max(1));
            let inv_q2 = 1.0 / (qf * qf);
            for c in 0..3 {
                let blk = &transform_out.quant_ac[c][by][bx];
                for k in 1..64usize {
                    let b = bin_of[k];
                    let aq = blk[k].unsigned_abs();
                    if aq > 0 {
                        active[c][b] += 1.0;
                        energy[c][b] += w_blk * inv_q2 * (1.0 + 0.25 * (aq.min(8) as f64));
                    } else {
                        active[c][b] += 0.05;
                        energy[c][b] += 0.05 * w_blk * inv_q2;
                    }
                    u_sum[c][b] += u_of[k];
                    u_cnt[c][b] += 1;
                }
            }
        }
    }

    // Normalize `lambda` to the Y-channel iso-mean ratio so KKT redistributes bits across
    // radial bands without shifting aggregate bitrate.
    let tot_y_e: f64 = energy[1].iter().sum();
    let tot_y_a: f64 = active[1].iter().sum();
    if tot_y_e <= 1e-18 || tot_y_a <= 1e-18 {
        return None;
    }
    let lambda = (2.0 * core::f64::consts::LN_2 * tot_y_e) / tot_y_a;

    let build_stats = |c: usize| -> Vec<RadialBandStats> {
        (0..NBINS)
            .filter_map(|b| {
                if u_cnt[c][b] == 0 {
                    None
                } else {
                    Some(RadialBandStats {
                        u: u_sum[c][b] / u_cnt[c][b] as f64,
                        energy: energy[c][b],
                        active_mass: active[c][b],
                    })
                }
            })
            .collect()
    };

    let sx = build_stats(0);
    let sy = build_stats(1);
    let sb = build_stats(2);
    Some(kkt_fit_mode6_dequant_knots(&sx, &sy, &sb, lambda, 0.20))
}
