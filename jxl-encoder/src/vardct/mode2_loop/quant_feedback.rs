// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fixed-layout joint choice of the LF lattice and HF quantization. Prepare
//! one finalist with cached source DCTs and refitted HF prices, then compare
//! complete codestreams using the DC levels each writer actually selected.

use super::super::ac_trellis::{AcTrellis, AnsCostTable, GroupRect};
use super::super::bitstream::ProgressivePassConfig;
use super::super::common::GROUP_DIM_IN_BLOCKS;
use super::super::dc_lattice;
use super::super::frame::DistanceParams;
use super::super::quant::{DC_QUANT, build_ssim2_custom_dequant};
use super::super::quantize_wp::requantize_dc_from_float;
use super::super::rdo_oracle::IqaObjective;
use super::super::transform::{FrameDctCache, TransformOutput};
use super::ac_feedback::{coded_bits, default_rate_lambda, fit_code, frame_losses, frame_tokens};
use super::crop::{estimate_ac_meta_bits, estimate_cfl_bits, exact_custom_dequant_header_bits};
use super::state::{FrameState, Mode2Context};
use super::wire_trial::Candidate;
use crate::api::ProgressiveMode;
use crate::budget::MemoryBudget;
use crate::error::{Error, Result, check_stop};

#[derive(Clone, Copy)]
pub(in crate::vardct) enum Trial {
    Lattice,
    Matrices,
    Joint,
    Phase,
    PhaseMatrices,
}

impl Trial {
    pub(in crate::vardct) fn from_env() -> Option<Self> {
        match std::env::var_os("IMAZEN_JXLRDO_QUANT_FEEDBACK").as_deref() {
            Some(s) if s == "lattice-v2" => Some(Self::Lattice),
            Some(s) if s == "matrices-v2" => Some(Self::Matrices),
            Some(s) if s == "joint-v2" => Some(Self::Joint),
            Some(s) if s == "phase-v1" => Some(Self::Phase),
            Some(s) if s == "phase-matrices-v1" => Some(Self::PhaseMatrices),
            _ => None,
        }
    }

    fn moves(self) -> &'static [Move] {
        match self {
            Self::Lattice => &[LATTICE],
            Self::Matrices => &[MATRICES],
            Self::Joint => &[LATTICE, MATRICES, JOINT],
            Self::Phase => &[PHASE],
            Self::PhaseMatrices => &[PHASE, PHASE_MATRICES],
        }
    }
}

#[derive(Clone, Copy)]
struct Move {
    name: &'static str,
    lf: [f32; 3],
    ac_scale: f32,
    custom_matrices: bool,
    phase: bool,
}

// In the coupled proposal, spend some of the coarser luma DC savings on
// chroma DC and the low-frequency part of AC. Flatten B's high-frequency
// AC steps so this transfer does not make chroma uniformly more expensive.
const LATTICE: Move = Move {
    name: "lattice",
    lf: [1.0, 5.0 / 4.0, 1.0],
    ac_scale: 1.0,
    custom_matrices: false,
    phase: false,
};
const MATRICES: Move = Move {
    name: "matrices",
    lf: [1.0; 3],
    ac_scale: 1.0,
    custom_matrices: true,
    phase: false,
};
const JOINT: Move = Move {
    name: "joint",
    lf: [1.0, 5.0 / 4.0, 0.9],
    ac_scale: 0.96,
    custom_matrices: true,
    phase: false,
};
const PHASE: Move = Move {
    name: "phase",
    lf: [1.0; 3],
    ac_scale: 1.0,
    custom_matrices: false,
    phase: true,
};
const PHASE_MATRICES: Move = Move {
    name: "phase-matrices",
    custom_matrices: true,
    ..PHASE
};

/// Convert effective step multipliers to representable LF quantizer
/// weights. An AC global-scale change also moves `scale_dc`, which the
/// factors must cancel to preserve independently specified LF steps.
fn move_params(base: &DistanceParams, proposed: Move) -> Option<DistanceParams> {
    let mut params = base.clone();
    params.apply_quant_ac_rescale(proposed.ac_scale);
    if proposed.lf != [1.0; 3] || params.scale_dc != base.scale_dc {
        let scale_dc_ratio = params.scale_dc / base.scale_dc;
        let mut steps = base.dc_quant_custom.unwrap_or(DC_QUANT);
        for (step, multiplier) in steps.iter_mut().zip(proposed.lf) {
            *step = crate::f16::f16_roundtrip(*step * multiplier * scale_dc_ratio * 128.0).ok()?
                / 128.0;
            if *step <= 0.0 || !step.is_finite() {
                return None;
            }
        }
        dc_lattice::install_steps(&mut params, steps);
    }
    Some(params)
}

pub(super) fn propose(
    trial: Trial,
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    group_lambdas: Option<&[Option<f32>]>,
) -> Result<Option<Candidate>> {
    if !objective.has_valid_slope() || !ctx.budget.can_afford_full_evals(4) {
        return Ok(None);
    }
    match screen(trial, ctx, state, objective, group_lambdas) {
        Err(Error::AllocationLimit { .. }) => Ok(None),
        result => result,
    }
}

fn screen(
    trial: Trial,
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    group_lambdas: Option<&[Option<f32>]>,
) -> Result<Option<Candidate>> {
    let budget = ctx.encoder.budget.as_ref();
    let _working = MemoryBudget::reserve_opt(budget, ctx.padded_n as u64 * 32)?;
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let phase_steps = if trial.moves().iter().any(|m| m.phase) {
        let mut phase = state.params.clone();
        phase.dc_quant_custom.get_or_insert(DC_QUANT);
        let steps = dc_lattice::choose_steps(
            &state.transform_out.float_dc,
            &phase,
            xb,
            yb,
            budget,
            ctx.stop,
        )?;
        if steps.is_none() {
            if ctx.trace {
                eprintln!("quant_feedback_screen phase_declined=true");
            }
            return Ok(None);
        }
        steps
    } else {
        None
    };
    let source = [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b];
    let cache = trial
        .moves()
        .iter()
        .any(|m| m.custom_matrices)
        .then(|| {
            FrameDctCache::prepare(
                source,
                ctx.padded_width,
                (xb, yb),
                state.ac_strategy,
                ctx.encoder.source_dct(),
                budget,
                ctx.stop,
            )
        })
        .transpose()?;
    let entropy = state.take_entropy(ctx)?;
    let columns = xb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = columns * yb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let config = ProgressivePassConfig::from_mode(ProgressiveMode::Single);
    let tokens = |transform: &TransformOutput| {
        crate::parallel::parallel_map(groups, |g| {
            frame_tokens(
                g,
                columns,
                state,
                transform,
                (&entropy).into(),
                &config,
                (xb, yb),
            )
        })
    };
    let original = tokens(state.transform_out);
    let original = original.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let code = fit_code(ctx, (&entropy).into(), &original);
    let original_hf = coded_bits(&code, original.into_iter(), ctx.stop)?;
    let prices = AnsCostTable::from_ans(&code);
    drop(code);
    let dc_bits = |transform: &TransformOutput| {
        entropy
            .dc_emp
            .total_bits_ma_calibrated(&transform.quant_dc, xb, yb)
    };
    let fixed_bits = estimate_ac_meta_bits(state.ac_strategy, state.quant_field, xb, yb)
        + estimate_cfl_bits(state.cfl_map);
    let matrix_bits = |params: &DistanceParams| {
        exact_custom_dequant_header_bits(params.custom_dequant.as_deref(), state.ac_strategy)
    };
    let base_bits =
        original_hf as f64 + dc_bits(state.transform_out) + fixed_bits + matrix_bits(state.params);
    let base_losses = frame_losses(ctx, state, objective)?;
    let matrices = trial.moves().iter().any(|m| m.custom_matrices).then(|| {
        build_ssim2_custom_dequant(
            [1.0, 1.0, 1.0],
            [0.0, 0.35, 0.0],
            [0.0; 3],
            [1.0; 3],
            [0.0; 3],
            [1.0, 1.0, 0.75],
            [0.0; 3],
            [0.0; 3],
            state.params.distance,
            0.0,
            1.0,
            false,
        )
    });

    let mut best = None;
    let mut best_net = f64::NEG_INFINITY;
    for &proposed in trial.moves() {
        check_stop(ctx.stop)?;
        if !ctx.budget.can_afford_full_evals(3) {
            break;
        }
        let Some(mut params) = move_params(state.params, proposed) else {
            continue;
        };
        if let Some(steps) = phase_steps.filter(|_| proposed.phase) {
            dc_lattice::install_steps(&mut params, steps);
        }
        if proposed.custom_matrices {
            params.custom_dequant.clone_from(&matrices);
        }
        let mut transform = TransformOutput::new(xb, yb, budget)?;
        if params.inv_dc_quant == state.params.inv_dc_quant
            && params.scale_dc == state.params.scale_dc
        {
            transform.quant_dc.clone_from(&state.transform_out.quant_dc);
        } else {
            requantize_dc_from_float(
                &mut transform.quant_dc,
                &state.transform_out.float_dc,
                xb,
                yb,
                &params,
            );
        }
        if transform
            .quant_dc
            .iter()
            .flatten()
            .flatten()
            .any(|&v| i16::try_from(v).is_err())
        {
            // The trial cannot change the frame's Modular buffer-width class.
            continue;
        }
        let hf = if let Some(cache) = cache.as_ref().filter(|_| proposed.custom_matrices) {
            let default_lambda = default_rate_lambda(ctx);
            let groups = crate::parallel::parallel_map(groups, |group| {
                let mut knobs = ctx.knobs;
                knobs.trellis_lambda = group_lambdas
                    .and_then(|values| values[group])
                    .unwrap_or(default_lambda);
                let trellis = AcTrellis {
                    channels: source,
                    padded_width: ctx.padded_width,
                    blocks: (xb, yb),
                    params: &params,
                    cfl_map: state.cfl_map,
                    ac_strategy: state.ac_strategy,
                    block_ctx_map: &entropy.bcm,
                    custom_orders: entropy.custom_orders.as_deref(),
                    used_orders: entropy.used_orders,
                    ans_cost: &prices,
                    knobs: &knobs,
                    quant_field_float: None,
                    block_d_prime: &[],
                    mean_d_prime: None,
                    block_sens: None,
                    global_lambda: ctx.ssim2_global_lambda,
                    source_dct: ctx.encoder.source_dct(),
                    initial_nzeros: [32; 3],
                    initial_luma_bands: None,
                    block_salience: ctx.encoder.block_salience.as_ref(),
                };
                let rect = GroupRect::at(group, columns, (xb, yb));
                trellis.quantize(rect, |x, y| state.quant_field[y * xb + x], Some(cache))
            });
            for mut group in groups {
                group.swap_into(&mut transform);
            }
            check_stop(ctx.stop)?;
            let candidate_tokens = tokens(&transform);
            let candidate_tokens = candidate_tokens
                .iter()
                .map(Vec::as_slice)
                .collect::<Vec<_>>();
            let code = fit_code(ctx, (&entropy).into(), &candidate_tokens);
            coded_bits(&code, candidate_tokens.into_iter(), ctx.stop)?
        } else {
            transform.quant_ac.clone_from(&state.transform_out.quant_ac);
            transform.nzeros.clone_from(&state.transform_out.nzeros);
            transform
                .raw_nzeros
                .clone_from(&state.transform_out.raw_nzeros);
            original_hf
        };
        let dc = dc_bits(&transform);
        let total = hf as f64 + dc + fixed_bits + matrix_bits(&params);
        let losses = ctx.score_frame(
            objective,
            &params,
            state.quant_field,
            state.cfl_map,
            state.ac_strategy,
            &transform,
            &state.cur_sharp,
            false,
            &mut [],
        )?;
        ctx.budget.record_full_eval(ctx.n_vis, None);
        let rate = 100.0 * (total.max(1.0) / base_bits.max(1.0)).ln();
        let (_, net) = objective.eval_move(&base_losses, &losses, rate);
        if ctx.trace {
            eprintln!(
                "quant_feedback_screen arm={} hf={original_hf}->{hf} dc={dc:.1} rate={rate:.5} net={net:.5} steps={:?}",
                proposed.name, params.dc_quant_custom,
            );
        }
        if net.is_finite() && net > best_net {
            best_net = net;
            best = Some(Candidate {
                stage: "quant_feedback",
                name: proposed.name,
                params,
                transform,
                layout: None,
                decode_cost: None,
            });
        }
    }
    // The final decision uses the actual writer's length and LF state. A
    // negative quote can nominate a finalist, since it omits writer refits.
    Ok(best)
}
