// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Regional VarDCT decision pipeline.
//!
//! Calibrate a frame exchange rate, select a cover in independent regional
//! roots, and train causal coefficient prices on the selected layout. The
//! normal VarDCT frame writer consumes the resulting layout and levels.

use alloc::vec::Vec;

use super::ac_entropy_model::{AcEntropyModel, FirstOwnerPrediction, FrameAc};
use super::ac_strategy::{AcStrategyMap, requantize_multiblock_from_float};
use super::ac_strategy_rd::LayoutSearch;
use super::ac_trellis::luma_band;
use super::chroma_from_luma::CflMap;
use super::encoder::VarDctEncoder;
use super::frame::DistanceParams;
use super::ssim2_rdo::{QuantizerSchedule, Ssim2BlockSens};
use super::transform::TransformOutput;
use super::tuning_policy::{Ssim2TuneKnobs, TuningPolicy, ssim2_knobs_for_effort};
use crate::api::LossyTuning;
use crate::error::{Error, Result, check_stop};

pub(super) mod allocation;

#[derive(Clone, Copy)]
pub(super) enum Policy {
    Regional,
    RegionalSpatial,
    RegionalAllocated,
    RegionalGuarded,
    RegionalGroups,
    RegionalOverlay,
    RegionalTiles,
}

impl Policy {
    pub(super) fn from_env() -> Option<Self> {
        match std::env::var_os("IMAZEN_JXLRDO_PIPELINE").as_deref() {
            Some(arm) if arm == "regional-v1" => Some(Self::Regional),
            Some(arm) if arm == "regional-spatial-v1" => Some(Self::RegionalSpatial),
            Some(arm) if arm == "regional-allocate-v1" => Some(Self::RegionalAllocated),
            Some(arm) if arm == "regional-guarded-v1" => Some(Self::RegionalGuarded),
            Some(arm) if arm == "regional-groups-v1" => Some(Self::RegionalGroups),
            Some(arm) if arm == "regional-overlay-v1" => Some(Self::RegionalOverlay),
            Some(arm) if arm == "regional-tiles-v1" => Some(Self::RegionalTiles),
            _ => None,
        }
    }

    pub(super) fn for_encoder(encoder: &VarDctEncoder) -> Option<Self> {
        Self::from_env().or_else(|| {
            if !(encoder.adaptive_rdo && cfg!(feature = "adaptive-rdo")) {
                return None;
            }
            let policy = super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive();
            let need_rdo = policy.budgets.closed_loop_qf
                || policy.budgets.rdoq != super::adaptive_rdo::policy::RdoqMode::None;
            need_rdo.then_some(Self::RegionalTiles)
        })
    }

    pub(super) fn uses_spatial_rdo(self) -> bool {
        matches!(self, Self::RegionalSpatial)
    }

    pub(super) fn guards_coefficients(self) -> bool {
        matches!(
            self,
            Self::RegionalGuarded
                | Self::RegionalGroups
                | Self::RegionalOverlay
                | Self::RegionalTiles
        )
    }

    pub(super) fn keeps_patch_overlay(self) -> bool {
        matches!(self, Self::RegionalOverlay | Self::RegionalTiles)
    }

    pub(super) fn uses_native_tiles(self) -> bool {
        matches!(self, Self::RegionalTiles)
    }

    fn allocates_groups(self) -> bool {
        matches!(self, Self::RegionalAllocated)
    }
}

pub(super) fn trace_enabled() -> bool {
    super::rdo_oracle::current_rdo_objective().is_some_and(|objective| {
        objective
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .trace_stderr
    })
}

pub(super) fn admitted(
    encoder: &VarDctEncoder,
    tuning: Option<TuningPolicy>,
    staged_rdo_frame: bool,
    visible: (usize, usize),
) -> Option<Policy> {
    if visible.0 < 8
        || visible.1 < 8
        || !staged_rdo_frame
        || !tuning.is_some_and(|policy| policy.tuning == LossyTuning::Ssim2)
        || !encoder.optimize_codes
        || !encoder.ac_strategy_enabled
        || encoder.force_strategy.is_some()
        || encoder.profile.dct_pass_order_libjxl
    {
        return None;
    }
    #[cfg(feature = "butteraugli-loop")]
    if encoder.cvvdp_loop
        || encoder.zensim_loop
        || !matches!(
            encoder.hdr_loss.resolve(None),
            super::hdr_metrics::HdrLoss::Butteraugli
        )
    {
        return None;
    }
    #[cfg(feature = "__external_metric")]
    if encoder.external_metric.is_some() {
        return None;
    }
    // An explicitly installed experimental oracle still owns its original path.
    if super::rdo_oracle::current_rdo_objective().is_some_and(|objective| {
        let objective = objective
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !objective.terms.is_empty()
    }) {
        return None;
    }
    Policy::for_encoder(encoder)
}

#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub(super) visible: (usize, usize),
    pub(super) padded: (usize, usize),
    pub(super) blocks: (usize, usize),
}

pub(super) struct LayoutInput<'a> {
    pub(super) geometry: Geometry,
    pub(super) linear_rgb: &'a [f32],
    pub(super) xyb: [&'a [f32]; 3],
    pub(super) cfl: &'a CflMap,
    pub(super) patches: Option<&'a super::patches::PatchesData>,
    pub(super) tuning: TuningPolicy,
}

pub(super) struct LayoutState<'a> {
    pub(super) params: &'a mut DistanceParams,
    pub(super) quant: &'a mut [u8],
    pub(super) quant_float: &'a mut [f32],
    pub(super) layout: &'a mut AcStrategyMap,
}

pub(super) struct LayoutDecision {
    pub(super) lambda: f64,
    pub(super) block_gradient: Vec<f32>,
    pub(super) sensitivity: Ssim2BlockSens,
    pub(super) bands: luma_band::Plan,
}

fn sample(
    encoder: &VarDctEncoder,
    input: &LayoutInput<'_>,
    state: &mut LayoutState<'_>,
    decision: &mut LayoutDecision,
    schedule: QuantizerSchedule,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let Geometry {
        visible: (width, height),
        padded: (stride, rows),
        blocks: (xb, yb),
    } = input.geometry;
    let [x, y, b] = input.xyb;
    *state.params = encoder.ssim2_rdo_refine_quant_field(
        input.linear_rgb,
        width,
        height,
        x,
        y,
        b,
        stride,
        rows,
        xb,
        yb,
        state.params,
        state.quant,
        state.quant_float,
        input.cfl,
        state.layout,
        input.patches,
        None,
        input.tuning,
        schedule,
        false,
        matches!(schedule, QuantizerSchedule::RegionalAllocation),
        &mut decision.block_gradient,
        &mut decision.lambda,
        &mut decision.sensitivity,
        #[cfg(feature = "__external_metric")]
        None,
        stop,
    )?;
    if !decision.lambda.is_finite() || decision.lambda <= 0.0 {
        return Err(Error::InvalidInput(
            "regional rate calibration has no finite exchange rate".into(),
        ));
    }
    Ok(())
}

/// One frame calibration feeds one cached hierarchical layout search. The
/// legacy policy independently controls repeated global quant-field sweeps.
pub(super) fn select_layout(
    encoder: &VarDctEncoder,
    input: LayoutInput<'_>,
    mut state: LayoutState<'_>,
    policy: Policy,
    stop: Option<&dyn enough::Stop>,
) -> Result<LayoutDecision> {
    let Geometry {
        visible: (width, height),
        padded: (stride, _),
        blocks: (xb, yb),
    } = input.geometry;
    let [x, y, b] = input.xyb;
    let mut decision = LayoutDecision {
        lambda: 0.0,
        block_gradient: Vec::new(),
        sensitivity: Ssim2BlockSens::default(),
        bands: luma_band::Plan::default(),
    };
    if encoder.adaptive_rdo {
        // Non-closed-loop tiers (`Medium`..`Slow`) never consume the native
        // SSIM2 calibration lambda, and `ExtraSlow` reference judges overwrite the
        // exchange slope directly inside `nominate_adaptive`. Skipping the dead
        // `Ssim2Ref` calibration pyramid saves ~350–450 ms and ~100 MiB RSS.
        let adaptive_policy = super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive();
        if !adaptive_policy.budgets.closed_loop_qf
            || super::mode2_loop::spatial_qf::adaptive_cross_replaces_ssim2(
                encoder,
                policy,
                width,
                height,
                input.patches.is_some(),
                true,
            )
        {
            decision.lambda = 1.0;
            return Ok(decision);
        }
        // The reference selects the seed ownership and integer field before its
        // regional moves. Calibrate the native judge without taking ownership
        // of either. Accepted regional edits remain the only later changes.
        let mut params = state.params.clone();
        let mut quant = state.quant.to_vec();
        let mut quant_float = state.quant_float.to_vec();
        let mut layout = state.layout.copy_for_trial();
        sample(
            encoder,
            &input,
            &mut LayoutState {
                params: &mut params,
                quant: &mut quant,
                quant_float: &mut quant_float,
                layout: &mut layout,
            },
            &mut decision,
            QuantizerSchedule::Calibrate,
            stop,
        )?;
        return Ok(decision);
    }
    sample(
        encoder,
        &input,
        &mut state,
        &mut decision,
        QuantizerSchedule::Calibrate,
        stop,
    )?;
    let mut seed = TransformOutput::new(xb, yb, encoder.budget.as_ref())?;
    let mut seed_qf = state.quant.to_vec();
    encoder.transform_and_quantize_into_rdoq(
        x,
        y,
        b,
        stride,
        xb,
        yb,
        state.params,
        &mut seed_qf,
        input.cfl,
        state.layout,
        &mut seed,
        None,
        stop,
    );
    let knobs = Ssim2TuneKnobs {
        rd_acs_enable: true,
        rd_acs_shifted: true,
        rd_acs_allow_64: true,
        rd_acs_allow_128: true,
        rd_acs_price_dc: true,
        rd_acs_exact_lambda: false,
        ..ssim2_knobs_for_effort(encoder.effort)
    };
    decision.bands = encoder.select_ac_strategy_rd(
        input.linear_rgb,
        width,
        height,
        x,
        y,
        b,
        stride,
        xb,
        yb,
        state.params,
        state.quant,
        state.quant_float,
        input.cfl,
        state.layout,
        &seed,
        decision.lambda,
        &knobs,
        false,
        Some(LayoutSearch::Hierarchical),
        None,
        stop,
    )?;
    drop(seed);
    if policy.allocates_groups() {
        sample(
            encoder,
            &input,
            &mut state,
            &mut decision,
            QuantizerSchedule::RegionalAllocation,
            stop,
        )?;
    }
    *state.params = state.params.with_quant_field(state.quant_float);
    requantize_multiblock_from_float(
        state.layout,
        state.quant_float,
        state.quant,
        state.params.inv_scale,
    );
    Ok(decision)
}

/// Coherent source and selected layout for a coefficient decision. The writer
/// and the rate model see the same distances, transform owners, and QF field.
pub(super) struct CoefficientInput<'a> {
    pub(super) geometry: Geometry,
    pub(super) xyb: [&'a [f32]; 3],
    pub(super) params: &'a DistanceParams,
    pub(super) quant: &'a [u8],
    pub(super) quant_float: Option<&'a [f32]>,
    pub(super) cfl: &'a CflMap,
    pub(super) layout: &'a AcStrategyMap,
    pub(super) lambda: f64,
    pub(super) block_gradient: &'a [f32],
    pub(super) sensitivity: Option<&'a Ssim2BlockSens>,
    pub(super) bands: Option<&'a luma_band::Plan>,
}

/// One causal trellis tour uses the writer's first-owner prediction and
/// consumes exactly the entropy model trained on its seed levels.
pub(super) fn decide_coefficients(
    encoder: &VarDctEncoder,
    input: CoefficientInput<'_>,
    output: &mut TransformOutput,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    let mut knobs = ssim2_knobs_for_effort(encoder.effort);
    // This scale is dimensionless in the local perceptual branch: the
    // measured exchange rate supplies distortion units per bit.
    knobs.trellis_parseval_ssim = true;
    knobs.trellis_ssim2_exact = false;
    knobs.trellis_viterbi = false;
    knobs.trellis_lambda = 1.0;
    if input.params.distance >= knobs.chroma_trim_min_d {
        knobs.trellis_x_hf_w = knobs.trellis_x_hf_w.min(0.45);
        knobs.trellis_b_lf_w = knobs.trellis_b_lf_w.min(0.75);
        knobs.trellis_b_hf_w = knobs.trellis_b_hf_w.min(0.20);
    }
    check_stop(stop)?;
    let prices = AcEntropyModel::train(
        encoder,
        FrameAc {
            blocks: input.geometry.blocks,
            layout: input.layout,
            quant: input.quant,
            distance: input.params.distance,
        },
        output,
        &knobs,
        FirstOwnerPrediction::Emitted,
        stop,
    )?;
    check_stop(stop)?;
    let [x, y, b] = input.xyb;
    let (xb, yb) = input.geometry.blocks;
    encoder.run_trellis_pass_with_ans_cost(
        x,
        y,
        b,
        input.geometry.padded.0,
        xb,
        yb,
        input.params,
        input.quant,
        input.quant_float,
        input.cfl,
        input.layout,
        output,
        input.block_gradient,
        input.lambda,
        input.sensitivity,
        &prices.contexts,
        prices.orders.as_deref(),
        prices.used_orders,
        &prices.costs,
        &knobs,
        input.bands,
        super::bitstream::AC_GROUP_INITIAL_NONZEROS,
    );
    check_stop(stop)
}
