// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Final rate and quality arbitration shared by layout and quantizer passes.

use super::super::ac_strategy::AcStrategyMap;
use super::super::bitstream::{PreparedVarDctFrame, WrittenDc};
use super::super::encoder::{FrameBytes, VarDctEncoder};
use super::super::frame::DistanceParams;
use super::super::quant::DC_QUANT;
use super::super::rdo_oracle::{IqaObjective, current_rdo_objective};
use super::super::ssim2_rdo::{Ssim2Ref, Ssim2Scratch};
use super::super::transform::{DcLevels, TransformOutput};
use super::dc_spatial::score_frame;
use crate::budget::MemoryBudget;
use crate::error::{Error, Result, check_stop};

pub(in crate::vardct) struct Candidate {
    pub(super) stage: &'static str,
    pub(super) name: &'static str,
    pub(super) params: DistanceParams,
    pub(super) transform: TransformOutput,
    pub(super) layout: Option<(AcStrategyMap, Vec<u8>)>,
    pub(super) decode_cost: Option<(f64, f64)>,
}

fn write_observed(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    source_dc: &[Vec<f32>; 3],
    stop: Option<&dyn enough::Stop>,
) -> Result<(FrameBytes, WrittenDc)> {
    let mut dc = WrittenDc::default();
    let data = encoder.encode_two_pass_observed(
        frame,
        &[],
        None,
        None,
        Some(source_dc),
        Some(&mut dc),
        stop,
    )?;
    Ok((data, dc))
}

fn written_params(params: &DistanceParams, dc: &WrittenDc) -> DistanceParams {
    let mut params = params.clone();
    if dc.weights != params.dc_quant_custom {
        params.dc_quant_custom = dc.weights;
        params.inv_dc_quant = dc.weights.unwrap_or(DC_QUANT).map(f32::recip);
    }
    params
}

pub(in crate::vardct) fn encode(
    encoder: &VarDctEncoder,
    baseline: &PreparedVarDctFrame<'_>,
    source_dc: &[Vec<f32>; 3],
    candidates: Vec<Candidate>,
    regional: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<(FrameBytes, Option<[u32; 19]>)> {
    let (base, base_dc) = write_observed(encoder, baseline, source_dc, stop)?;
    let (Some(source), Some(objective)) = (baseline.linear_rgb, current_rdo_objective()) else {
        return Ok((base, None));
    };
    let _work = match MemoryBudget::reserve_opt(
        encoder.budget.as_ref(),
        baseline.width as u64 * baseline.height as u64 * 160,
    ) {
        Ok(guard) => guard,
        Err(Error::AllocationLimit { .. }) => return Ok((base, None)),
        Err(err) => return Err(err),
    };
    let use_ssim2 = {
        let objective = objective
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        objective.ssim2_weight > 0.0 || objective.ssim2_veto
    };
    let sref = use_ssim2
        .then(|| {
            Ssim2Ref::new_interleaved(
                source.as_flattened(),
                baseline.width,
                baseline.height,
                encoder.intensity_target,
            )
        })
        .flatten();
    let mut scratch = sref
        .as_ref()
        .map(|_| Ssim2Scratch::new(baseline.width, baseline.height));
    let score = |frame: &PreparedVarDctFrame<'_>,
                 dc: &WrittenDc,
                 objective: &mut IqaObjective,
                 scratch: &mut Option<Ssim2Scratch>| {
        check_stop(stop)?;
        let params = written_params(frame.params, dc);
        score_frame(
            encoder,
            &PreparedVarDctFrame {
                params: &params,
                ..*frame
            },
            dc.levels.as_ref().unwrap_or(frame.quant_dc),
            objective,
            sref.as_ref(),
            scratch,
        )
    };

    let base_bytes = base.data.len();
    let before = score(
        baseline,
        &base_dc,
        &mut objective
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        &mut scratch,
    )?;
    if regional && super::super::regional_pipeline::trace_enabled() {
        eprintln!(
            "regional_pipeline wire bytes={base_bytes} reconstructed_loss={before:?} dc_refit={}",
            base_dc.levels.is_some(),
        );
    }
    let mut best = base;
    let mut best_net = 0.0;
    let mut strategy_counts = None;
    for candidate in candidates {
        check_stop(stop)?;
        let transform = &candidate.transform;
        let (ac_strategy, quant_field, float_dc) = match &candidate.layout {
            Some((layout, qf)) => (layout, qf.as_slice(), &transform.float_dc),
            None => (baseline.ac_strategy, baseline.quant_field, source_dc),
        };
        let frame = PreparedVarDctFrame {
            params: &candidate.params,
            ac_strategy,
            quant_field,
            quant_dc: &transform.quant_dc,
            quant_ac: &transform.quant_ac,
            nzeros: &transform.nzeros,
            raw_nzeros: &transform.raw_nzeros,
            ..*baseline
        };
        let mut trial_dc = WrittenDc::default();
        let trial = match encoder.encode_two_pass_observed(
            &frame,
            &[],
            None,
            None,
            Some(float_dc),
            Some(&mut trial_dc),
            stop,
        ) {
            Ok(trial) => trial,
            Err(Error::AllocationLimit { .. }) => continue,
            Err(err) => return Err(err),
        };
        let mut objective = objective
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let after = score(&frame, &trial_dc, &mut objective, &mut scratch)?;
        let rate = 100.0 * (trial.data.len() as f64 / base_bytes as f64).ln();
        let (keep, net) = if let Some((base_cost, trial_cost)) = candidate.decode_cost {
            objective.eval_move_with_decode(&before, &after, rate, base_cost, trial_cost)
        } else {
            objective.eval_move(&before, &after, rate)
        };
        let selected = keep && net > best_net;
        if objective.trace_stderr {
            eprintln!(
                "{}_wire arm={} bytes={}->{} dc_refit={}->{} loss={before:?}->{after:?} net={net:.5} selected={selected} dc_digest={:016x}->{:016x}",
                candidate.stage,
                candidate.name,
                base_bytes,
                trial.data.len(),
                base_dc.levels.is_some(),
                trial_dc.levels.is_some(),
                dc_fingerprint(base_dc.levels.as_ref().unwrap_or(baseline.quant_dc)),
                dc_fingerprint(trial_dc.levels.as_ref().unwrap_or(frame.quant_dc)),
            );
        }
        if selected {
            best_net = net;
            best = trial;
            strategy_counts = candidate
                .layout
                .as_ref()
                .map(|(map, _)| map.strategy_histogram());
        }
    }
    Ok((best, strategy_counts))
}

fn dc_fingerprint(levels: &DcLevels) -> u64 {
    levels
        .iter()
        .flatten()
        .flatten()
        .flat_map(|level| level.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        })
}
