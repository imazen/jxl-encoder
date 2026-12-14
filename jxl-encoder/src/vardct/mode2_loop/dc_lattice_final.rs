// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Requantize the polished DC signal on a coarser luma grid and arbitrate it
//! using the selected tree, LF serialization and the calibrated frame metric.

use super::super::bitstream::{PreparedVarDctFrame, build_vardct_dc_stream_image};
use super::super::encoder::VarDctEncoder;
use super::super::entropy_code::BuiltEntropyCode;
use super::super::quant::DC_QUANT;
use super::super::rdo_oracle::current_rdo_objective;
use super::super::ssim2_rdo::{Ssim2Ref, Ssim2Scratch};
use super::dc_spatial::{Proposal, SelectedModel, score_frame};
use crate::budget::MemoryBudget;
use crate::entropy_coding::{encode_ans::refit_literal_distributions, token::Token};
use crate::error::{Result, check_stop};
use crate::modular::tree::tree_from_wire_tokens;
use crate::modular::tree_learn::{WpCacheMode, collect_residuals_with_tree_offset_with_budget_wp};

pub(in crate::vardct) fn enabled() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT").as_deref()
        == Some("polished-luma-lattice-v1".as_ref())
}

fn requantize(
    frame: &PreparedVarDctFrame<'_>,
    old: [f32; 3],
    new: [f32; 3],
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<[Vec<Vec<i32>>; 3]>> {
    let mut levels = frame.quant_dc.clone();
    let [xo, yo, bo] = old.map(f64::from);
    let [xn, yn, bn] = new.map(f64::from);
    let cfl_x = f64::from(frame.params.ytox_lf) / 84.0;
    let cfl_b = 1.0 + f64::from(frame.params.ytob_lf) / 84.0;
    let [x, y, b] = &mut levels;
    for row in 0..frame.ysize_blocks {
        check_stop(stop)?;
        for col in 0..frame.xsize_blocks {
            let old_y = f64::from(y[row][col]) * yo;
            let new_y = (old_y / yn).round();
            let shift = old_y - new_y * yn;
            let new_x = ((f64::from(x[row][col]) * xo + cfl_x * shift) / xn).round();
            let new_b = ((f64::from(b[row][col]) * bo + cfl_b * shift) / bn).round();
            for (level, value) in [
                (&mut x[row][col], new_x),
                (&mut y[row][col], new_y),
                (&mut b[row][col], new_b),
            ] {
                if !(f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&value) {
                    return Ok(None);
                }
                *level = value as i32;
            }
        }
    }
    Ok(Some(levels))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::vardct) fn polish(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    source: &[[f32; 3]],
    model: SelectedModel<'_>,
    written: Option<[f32; 3]>,
    frame_bits: usize,
    measure: impl Fn(Option<[f32; 3]>, &BuiltEntropyCode<'_>, &[Vec<Token>]) -> Result<Option<usize>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<([f32; 3], Proposal)>> {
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
            eprintln!("polished_luma skipped=no-calibrated-objective");
        }
        return Ok(None);
    }
    let Some(tree) = tree_from_wire_tokens(model.tree_tokens) else {
        return Ok(None);
    };
    if source.len() != frame.width * frame.height
        || tree.iter().any(|n| n.property < 0 && n.multiplier != 1)
    {
        return Ok(None);
    }
    let budget = encoder.budget.as_ref();
    let _reservation = MemoryBudget::reserve_opt(
        budget,
        frame.xsize_blocks as u64 * frame.ysize_blocks as u64 * (144 + 64 * 160),
    )?;
    let old = written.unwrap_or(DC_QUANT);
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
    let mut sc = sref
        .as_ref()
        .map(|_| Ssim2Scratch::new(frame.width, frame.height));
    let mut baseline = None;
    let mut best = None;
    let mut best_net = 0.0;
    for factor in [1.20, 1.40, 1.60] {
        check_stop(stop)?;
        let mut steps = old;
        steps[1] *= factor;
        for step in &mut steps {
            *step = crate::f16::f16_roundtrip(*step * 128.0)? / 128.0;
        }
        if steps.iter().any(|&v| v <= 0.0) || steps[1] <= old[1] {
            continue;
        }
        let Some(levels) = requantize(frame, old, steps, stop)? else {
            continue;
        };
        let mut streams = Vec::with_capacity(frame.num_dc_groups);
        for g in 0..frame.num_dc_groups {
            let group = build_vardct_dc_stream_image(
                &levels,
                g,
                frame.xsize_dc_groups,
                frame.xsize_blocks,
                frame.ysize_blocks,
            )?;
            streams.push(collect_residuals_with_tree_offset_with_budget_wp(
                &group,
                &tree,
                g as u32 + 1,
                0,
                model.wp,
                budget,
                WpCacheMode::Off,
                stop,
            )?);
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
            continue;
        };
        let code = BuiltEntropyCode::Ans(code);
        let Some(saved_bits) = measure(Some(steps), &code, &streams)? else {
            continue;
        };
        if baseline.is_none() {
            baseline = Some(score_frame(
                encoder,
                frame,
                frame.quant_dc,
                &mut objective,
                sref.as_ref(),
                &mut sc,
            )?);
        }
        let mut params = frame.params.clone();
        params.inv_dc_quant = steps.map(f32::recip);
        params.dc_quant_custom = Some(steps);
        let variant = PreparedVarDctFrame {
            params: &params,
            quant_dc: &levels,
            ..*frame
        };
        let after = score_frame(
            encoder,
            &variant,
            &levels,
            &mut objective,
            sref.as_ref(),
            &mut sc,
        )?;
        let rate = 100.0 * (-((saved_bits as f64) / frame_bits.max(1) as f64)).ln_1p();
        let before = baseline.as_ref().unwrap();
        let (keep, net) = objective.eval_move(before, &after, rate);
        if trace {
            eprintln!(
                "polished_luma factor={factor} weights={steps:?} saved_bits={saved_bits} losses={before:?}->{after:?} net={net:.5} accepted={keep}"
            );
        }
        if keep && net > best_net {
            best = Some((
                steps,
                Proposal {
                    tokens: streams,
                    code,
                    levels,
                },
            ));
            best_net = net;
        }
    }
    Ok(best)
}
