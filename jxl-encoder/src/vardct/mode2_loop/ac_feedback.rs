// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fixed-layout AC feedback. Probe only the affected group's coefficients,
//! writer tokens and reconstruction halo. Join independent group edits and
//! arbitrate them together before passing the selected state to the writer.

use super::super::ac_context::BlockCtxMap;
use super::super::ac_strategy::AcStrategyMap;
use super::super::ac_trellis::{
    AcTrellis, AnsCostTable, CoefficientSearch, GroupRect, GroupTrellisOut,
};
use super::super::bitstream::{
    ProgressivePassConfig, tokenize_ac_group, tokenize_ac_group_observed,
};
use super::super::chroma_from_luma::CflMap;
use super::super::common::{BLOCK_DIM, GROUP_DIM_IN_BLOCKS};
use super::super::encoder::VarDctEncoder;
use super::super::frame::DistanceParams;
use super::super::patches::PatchesData;
use super::super::rdo_budget::BudgetTracker;
use super::super::rdo_oracle::IqaObjective;
use super::super::regional_pipeline::{Geometry, Policy, trace_enabled};
use super::super::ssim2_adjoint::DcEntropyModel;
use super::super::ssim2_rdo::{Ssim2Ref, Ssim2Scratch};
use super::super::transform::{FrameDctCache, TransformOutput};
use super::super::tuning_policy::Ssim2TuneKnobs;
use super::crop::{
    CropGeom, LocalCropBuffers, affected_metric_rect, block_metric_rect, edit_crop,
    estimate_ac_meta_bits, estimate_cfl_bits, prepare_ac_contexts, reconstruction_crop,
    slice_ref_crop,
};
use super::reconstruction_memo::{PendingReconstruction, ReconstructionMemo};
use super::ssim2_checkpoint::{Checkpoint, FrameSsim2, Rect, Region, SavedPixels, ScoreScratch};
use super::state::{EntropyCache, FrameState, Mode2Context};
use crate::api::ProgressiveMode;
use crate::bit_writer::BitWriter;
use crate::budget::MemoryBudget;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
};
use crate::entropy_coding::encode_ans::{
    OwnedAnsEntropyCode, count_token_groups_ans_stop, write_entropy_code_ans,
};
use crate::entropy_coding::token::Token;
use crate::error::{Error, Result, check_stop};

#[derive(Clone, Copy)]
pub(in crate::vardct) enum Trial {
    Trellis,
    QuantField,
    Counted,
    RefineCounted,
    RefineRegional,
    NativeRegional,
    NativeFixedField,
}

impl Trial {
    pub(in crate::vardct) fn from_env() -> Option<Self> {
        match std::env::var_os("IMAZEN_JXLRDO_AC_FEEDBACK").as_deref() {
            Some(s) if s == "trellis-v1" => Some(Self::Trellis),
            Some(s) if s == "group-qf-v1" => Some(Self::QuantField),
            Some(s) if s == "group-counted-v1" => Some(Self::Counted),
            Some(s) if s == "group-counted-refine-v1" => Some(Self::RefineCounted),
            Some(s) if s == "group-counted-regional-v1" => Some(Self::RefineRegional),
            _ => None,
        }
    }

    fn moves(self) -> &'static [(i16, f32)] {
        match self {
            Self::Trellis => &[(0, 1.0), (0, 4.0)],
            Self::NativeRegional => &[(0, 1.0), (-1, 1.0), (1, 1.0)],
            Self::NativeFixedField => &[(0, 1.0)],
            Self::QuantField | Self::Counted | Self::RefineCounted | Self::RefineRegional => {
                &[(0, 1.0), (0, 4.0), (-1, 2.0), (1, 2.0)]
            }
        }
    }

    fn refines(self) -> bool {
        matches!(self, Self::RefineCounted | Self::RefineRegional)
    }

    fn native(self) -> bool {
        matches!(self, Self::NativeRegional | Self::NativeFixedField)
    }
}

struct RegionalJudge<'a> {
    frame: FrameSsim2<'a>,
    memo: Option<ReconstructionMemo>,
    loss: f64,
    weighted_sum: f64,
}

impl<'a> RegionalJudge<'a> {
    fn new(
        reference: &'a Ssim2Ref,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        native: bool,
    ) -> Result<Option<Self>> {
        let (memo, pixels) = ReconstructionMemo::start_with_default(ctx, state, native)?;
        if ctx.patches_data.is_some() && memo.is_none() {
            return Ok(None);
        }
        let frame = FrameSsim2::new(
            reference,
            Region {
                pixels: pixels.each_ref().map(Vec::as_slice),
                stride: ctx.padded_width,
                rect: Rect::full(ctx.width, ctx.height),
            },
            ctx.encoder.budget.as_ref(),
            ctx.stop,
        )?;
        let loss = frame.loss();
        let weighted_sum = frame.weighted_sum();
        Ok(Some(Self {
            frame,
            memo,
            loss,
            weighted_sum,
        }))
    }
}

struct Change {
    coefficients: GroupTrellisOut,
    quant_field: Vec<u8>,
    tokens: Vec<Token>,
    rate_lambda: f32,
    refined: bool,
    pixels: Option<SavedPixels>,
    pending: Option<PendingReconstruction>,
}

#[derive(Clone, Copy)]
pub(super) struct AcCoding<'a> {
    pub(super) contexts: &'a BlockCtxMap,
    pub(super) orders: Option<&'a [Vec<Vec<u32>>]>,
    pub(super) used_orders: u32,
}

pub(super) struct AdaptiveSeedPrices {
    pub(super) contexts: BlockCtxMap,
    pub(super) orders: Option<Vec<Vec<Vec<u32>>>>,
    pub(super) used_orders: u32,
    pub(super) prices: AnsCostTable,
}

impl<'a> From<&'a EntropyCache> for AcCoding<'a> {
    fn from(entropy: &'a EntropyCache) -> Self {
        Self {
            contexts: &entropy.bcm,
            orders: entropy.custom_orders.as_deref(),
            used_orders: entropy.used_orders,
        }
    }
}

impl Change {
    fn swap_into(&mut self, state: &mut FrameState<'_>, stride: usize) {
        self.coefficients.swap_into(state.transform_out);
        let GroupRect { x, y, w, h } = self.coefficients.rect;
        for dy in 0..h {
            let start = (y + dy) * stride + x;
            state.quant_field[start..start + w]
                .swap_with_slice(&mut self.quant_field[dy * w..(dy + 1) * w]);
        }
    }
}

pub(in crate::vardct) struct NativeFrame<'a> {
    pub(in crate::vardct) geometry: Geometry,
    pub(in crate::vardct) linear_rgb: &'a [f32],
    pub(in crate::vardct) xyb: [&'a [f32]; 3],
    pub(in crate::vardct) params: &'a mut DistanceParams,
    pub(in crate::vardct) quant: &'a mut Vec<u8>,
    pub(in crate::vardct) cfl: &'a mut CflMap,
    pub(in crate::vardct) layout: &'a mut AcStrategyMap,
    pub(in crate::vardct) transform: &'a mut TransformOutput,
    pub(in crate::vardct) sharpness: &'a mut Option<Vec<u8>>,
    pub(in crate::vardct) lambda: f64,
    pub(in crate::vardct) patches: Option<&'a PatchesData>,
    pub(in crate::vardct) adaptive_trials: &'a [super::super::adaptive_rdo::layout::TileTrial],
}

/// Use the same group search as Mode 2, with the regional pipeline's measured
/// exchange rate in native weighted-sum units and no external oracle.
pub(in crate::vardct) fn apply_native_rdo(
    encoder: &VarDctEncoder,
    frame: NativeFrame<'_>,
    policy: Policy,
    stop: Option<&dyn enough::Stop>,
) -> Result<bool> {
    let Geometry {
        visible: (width, height),
        padded: (padded_width, padded_height),
        blocks: (xsize_blocks, ysize_blocks),
    } = frame.geometry;
    let linear_rgb = frame.linear_rgb;
    if linear_rgb.is_empty() {
        return Ok(false);
    }
    let [xyb_x, xyb_y, xyb_b] = frame.xyb;
    let knobs = super::super::tuning_policy::ssim2_knobs_for_effort(encoder.effort);
    let mut objective = IqaObjective::default();
    let trace = trace_enabled();
    let adaptive_closed_loop = !encoder.adaptive_rdo
        || super::super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive()
            .budgets
            .closed_loop_qf;
    let cross_only = !adaptive_closed_loop
        || super::spatial_qf::adaptive_cross_replaces_ssim2(
            encoder,
            policy,
            width,
            height,
            frame.patches.is_some(),
            objective.constraints.allow_dct128,
        );
    let _reference = MemoryBudget::reserve_opt(
        encoder.budget.as_ref(),
        if cross_only {
            0
        } else {
            (width * height) as u64 * 64
        },
    )?;
    let ssim2_ref = if cross_only {
        None
    } else {
        Ssim2Ref::new_interleaved(linear_rgb, width, height, encoder.intensity_target)
    };
    let _overlay_guard;
    let overlay_xyb: Option<[Vec<f32>; 3]> = if let Some(pd) = frame.patches {
        let padded_n = xyb_y.len();
        _overlay_guard = crate::budget::MemoryBudget::reserve_opt(
            encoder.budget.as_ref(),
            (padded_n as u64).saturating_mul(12),
        )?;
        let mut ov = [
            crate::budget::vec_f32_zeroed_fallible(true, padded_n)?,
            crate::budget::vec_f32_zeroed_fallible(true, padded_n)?,
            crate::budget::vec_f32_zeroed_fallible(true, padded_n)?,
        ];
        super::super::patches::add_patches(&mut ov, padded_width, pd, encoder.distance);
        Some(ov)
    } else {
        _overlay_guard = crate::budget::BudgetGuard::inert();
        None
    };
    let mut ctx = Mode2Context {
        encoder,
        retained_layout: None,
        linear_rgb,
        xyb_x,
        xyb_y,
        xyb_b,
        width,
        height,
        padded_width,
        padded_height,
        xsize_blocks,
        ysize_blocks,
        num_blocks: xsize_blocks * ysize_blocks,
        n_vis: width * height,
        padded_n: xyb_y.len(),
        patches_data: frame.patches,
        splines_data: None,
        overlay_xyb,
        ssim2_global_lambda: frame.lambda,
        knobs,
        constraints: objective.constraints,
        trace,
        stop,
        budget: BudgetTracker::new(objective.encode_budget, width, height),
        ssim2_ref,
        ssim2_scratch: None,
        recon_r: Vec::new(),
        recon_g: Vec::new(),
        recon_b: Vec::new(),
        ssim2_block_map: Vec::new(),
        ssim2_block_h: Vec::new(),
        need_s2_scalar: true,
        need_s2_map: false,
    };
    let cur_sharp = frame.sharpness.clone().unwrap_or_else(|| {
        vec![
            if super::super::tuning_policy::use_uniform_epf_for(
                crate::api::LossyTuning::Ssim2,
                encoder.distance
            ) {
                7
            } else {
                4
            };
            ctx.num_blocks
        ]
    });
    let mut state = FrameState {
        params: frame.params,
        quant_field: frame.quant,
        cfl_map: frame.cfl,
        ac_strategy: frame.layout,
        transform_out: frame.transform,
        epf_sharpness: frame.sharpness,
        cur_sharp,
        entropy: None,
        cur_losses: Vec::new(),
        cur_bits: 0.0,
        cur_decode_cost: 0.0,
        combined_block_map: Vec::new(),
        active_dc_knobs: knobs,
        trellis_applied: false,
    };
    let changed = if policy.uses_native_tiles() {
        // Freeze a price from the plain groups, then offer one coefficient
        // pass at the existing integer field before spatial quantizer edits.
        let mut initial_prices: Option<AdaptiveSeedPrices> = None;
        let coefficient_seed = if encoder.adaptive_rdo {
            match std::env::var("IMAZEN_JXLRDO_ADAPTIVE_AC").as_deref() {
                Ok("one-pass-v1") => run(
                    Trial::NativeFixedField,
                    &mut ctx,
                    &mut state,
                    &mut objective,
                    None,
                )?,
                #[cfg(feature = "adaptive-rdo")]
                Err(_) | Ok("extraslow-pass-v1") => {
                    let prices = install_extraslow_seed(&ctx, &mut state, objective.memory_budget)?;
                    if super::spatial_qf::adaptive_causal_prices(encoder) {
                        initial_prices = Some(prices);
                    }
                    true
                }
                _ => false,
            }
        } else {
            false
        };
        if !adaptive_closed_loop {
            return Ok(coefficient_seed);
        }
        let source_order = super::spatial_qf::adaptive_source_order(encoder);
        let retiled = !source_order
            && super::late_layout::apply_adaptive_trials(
                &mut ctx,
                &mut state,
                frame.adaptive_trials,
            )?;
        let late_trials = if source_order {
            Some(frame.adaptive_trials)
        } else if super::late_layout::adaptive_large_layout(&ctx) {
            // The small retile is already installed. The 128 family starts
            // from the quantizer pass's accepted state.
            Some(&[][..])
        } else {
            None
        };
        let refined = super::spatial_qf::apply_native(
            &mut ctx,
            &mut state,
            &mut objective,
            late_trials,
            initial_prices,
        )?;
        coefficient_seed || retiled || refined
    } else {
        run(
            Trial::NativeRegional,
            &mut ctx,
            &mut state,
            &mut objective,
            None,
        )?
    };
    if trace {
        eprintln!(
            "regional_pipeline coefficients entropy=writer-ac objective=native-group-ssim2 proposed={changed}"
        );
    }
    Ok(changed)
}

/// The reference's initial priced pass commits at the current field. Subsequent
/// spatial and layout decisions start from those group-local causal levels.
#[cfg(feature = "adaptive-rdo")]
fn install_extraslow_seed(
    ctx: &Mode2Context<'_>,
    state: &mut FrameState<'_>,
    memory: super::super::rdo_budget::MemoryBudget,
) -> Result<AdaptiveSeedPrices> {
    let blocks = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = blocks.0.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = columns * blocks.1.div_ceil(GROUP_DIM_IN_BLOCKS);
    let (contexts, orders, used_orders) = prepare_ac_contexts(
        ctx.encoder,
        state.transform_out,
        state.ac_strategy,
        state.quant_field,
        state.params,
        blocks,
        &ctx.knobs,
        extraslow_contexts(ctx.encoder, state.quant_field),
    )?;
    let coding = AcCoding {
        contexts: &contexts,
        orders: orders.as_deref(),
        used_orders,
    };
    let config = ProgressivePassConfig::from_mode(ProgressiveMode::Single);
    let tokens = crate::parallel::parallel_map(groups, |group| {
        frame_tokens(
            group,
            columns,
            state,
            state.transform_out,
            coding,
            &config,
            blocks,
        )
    });
    let token_rows: Vec<_> = tokens.iter().map(Vec::as_slice).collect();
    let prices = fit_prices(ctx, coding, &token_rows)?;
    drop(tokens);
    let budget = ctx.encoder.budget.as_ref();
    const WORKING_BYTES: u64 = 4 * 1024 * 1024;
    let workers =
        memory.effective_crop_parallelism(WORKING_BYTES, crate::parallel::effective_threads());
    let _groups = MemoryBudget::reserve_opt(budget, workers.min(groups) as u64 * WORKING_BYTES)?;
    for start in (0..groups).step_by(workers) {
        check_stop(ctx.stop)?;
        let count = (groups - start).min(workers);
        let trellis = group_trellis(
            ctx,
            state,
            state.ac_strategy,
            coding,
            &prices,
            &ctx.knobs,
            [32; 3],
        );
        let rows = crate::parallel::parallel_map_bounded(count, workers, |group| {
            trellis.quantize_extraslow(
                GroupRect::at(start + group, columns, blocks),
                (ctx.width, ctx.height),
                |x, y| state.quant_field[y * blocks.0 + x],
                ctx.stop,
            )
        });
        for row in rows {
            row?.swap_into(state.transform_out);
        }
    }
    if ctx.trace {
        eprintln!(
            "ac_feedback extraslow_seed groups={groups} contexts={}",
            contexts.num_ac_contexts()
        );
    }
    Ok(AdaptiveSeedPrices {
        contexts,
        orders,
        used_orders,
        prices,
    })
}

pub(super) fn run(
    trial: Trial,
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    retained_lambdas: Option<&mut [Option<f32>]>,
) -> Result<bool> {
    if (!trial.native() && !objective.has_valid_slope()) || !ctx.budget.can_afford_full_evals(2) {
        return Ok(false);
    }
    let budget = ctx.encoder.budget.as_ref();
    let _working = match MemoryBudget::reserve_opt(budget, ctx.padded_n as u64 * 32) {
        Ok(guard) => guard,
        Err(Error::AllocationLimit { .. }) => return Ok(false),
        Err(err) => return Err(err),
    };
    let trace = ctx.trace;
    if trace {
        match trial {
            Trial::Counted => eprintln!("ac_feedback coefficient_search=counted"),
            Trial::RefineCounted | Trial::RefineRegional => {
                eprintln!("ac_feedback coefficient_search=counted-refine")
            }
            _ => {}
        }
    }
    let regional = if (matches!(trial, Trial::RefineRegional) || trial.native())
        && objective.terms.is_empty()
        && ctx.overlay_xyb.is_none()
        && let Some(reference) = ctx.ssim2_ref.as_ref()
        && !reference.psy_cfg.is_frame_active()
    {
        match RegionalJudge::new(reference, ctx, state, trial.native()) {
            Ok(judge) => judge,
            Err(Error::AllocationLimit { .. }) => None,
            Err(err) => return Err(err),
        }
    } else {
        None
    };
    if trial.native() && regional.is_none() {
        return Ok(false);
    }
    if trace && (matches!(trial, Trial::RefineRegional) || trial.native()) {
        eprintln!("ac_feedback regional_ssim2={}", regional.is_some());
    }
    let xb = ctx.xsize_blocks;
    let yb = ctx.ysize_blocks;
    let legacy;
    let local;
    let (coding, dc) = if trial.native() {
        // The native trial fits its prices to the writer's actual tokens
        // below. The legacy proxy ANS table cannot price those tokens.
        local = prepare_ac_contexts(
            ctx.encoder,
            state.transform_out,
            state.ac_strategy,
            state.quant_field,
            state.params,
            (xb, yb),
            &ctx.knobs,
            extraslow_contexts(ctx.encoder, state.quant_field),
        )?;
        let (contexts, orders, used_orders) = &local;
        let dc = DcEntropyModel::from_dc(&state.transform_out.quant_dc, xb, yb, true);
        (
            AcCoding {
                contexts,
                orders: orders.as_deref(),
                used_orders: *used_orders,
            },
            dc.total_bits_ma_calibrated(&state.transform_out.quant_dc, xb, yb),
        )
    } else {
        legacy = state.take_entropy(ctx)?;
        (
            AcCoding::from(&legacy),
            legacy
                .dc_emp
                .total_bits_ma_calibrated(&state.transform_out.quant_dc, xb, yb),
        )
    };
    let columns = xb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = columns * yb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let config = ProgressivePassConfig::from_mode(ProgressiveMode::Single);
    let original = crate::parallel::parallel_map(groups, |g| {
        frame_tokens(
            g,
            columns,
            state,
            state.transform_out,
            coding,
            &config,
            (xb, yb),
        )
    });
    let original_tokens: Vec<&[Token]> = original.iter().map(Vec::as_slice).collect();
    let code = (!trial.native()).then(|| fit_code(ctx, coding, &original_tokens));
    let prices = if let Some(code) = &code {
        AnsCostTable::from_ans(code)
    } else {
        fit_prices(ctx, coding, &original_tokens)?
    };
    let base_ac = if trial.native() {
        original
            .iter()
            .map(|tokens| token_prices(&prices, tokens))
            .sum()
    } else {
        coded_bits(
            code.as_ref().expect("counted feedback uses a writer code"),
            original.iter().map(Vec::as_slice),
            ctx.stop,
        )? as f64
    };
    drop(code);
    let meta = |s: &FrameState<'_>| estimate_ac_meta_bits(s.ac_strategy, s.quant_field, xb, yb);
    let base_meta = meta(state);
    let base_bits = base_ac + base_meta + dc + estimate_cfl_bits(state.cfl_map);
    let base_bits = base_bits.max(1.0);
    let max_crops = objective
        .memory_budget
        .effective_crop_parallelism(32 * 1024 * 1024, crate::parallel::effective_threads());
    let mut winners = Vec::new();
    let mut examined = 0;
    for batch in (0..groups).step_by(max_crops.max(1)) {
        check_stop(ctx.stop)?;
        if !ctx.budget.can_afford_full_evals(2) {
            break;
        }
        let count = max_crops.max(1).min(groups - batch);
        let results = crate::parallel::parallel_map_bounded(count, max_crops, |i| {
            let g = batch + i;
            evaluate_group(
                trial,
                ctx,
                state,
                objective,
                GroupRect::at(g, columns, (xb, yb)),
                coding,
                &config,
                &prices,
                &original[g],
                base_bits,
                regional.as_ref(),
            )
        });
        for (i, result) in results.into_iter().enumerate() {
            let (change, pixels) = result?;
            if pixels > 0 {
                ctx.budget.record_crop_eval(pixels, None);
                examined += 1;
            }
            if let Some(change) = change {
                winners.push((batch + i, change));
            }
        }
    }
    let native_baseline = trial
        .native()
        .then(|| regional.as_ref().expect("native group score").weighted_sum);
    let mut native_pixels = regional
        .filter(|_| trial.native())
        .map(|judge| (judge.frame.into_pixels(), judge.memo));
    if trace && trial.refines() {
        let refined = winners
            .iter()
            .filter(|(_, proposal)| proposal.refined)
            .count();
        eprintln!("ac_feedback refined_groups={refined}");
    }
    if winners.is_empty() || !ctx.budget.can_afford_full_evals(2) {
        if trace {
            eprintln!(
                "ac_feedback groups={groups} examined={examined} proposals={} selected=false",
                winners.len()
            );
        }
        return Ok(false);
    }
    let before = if let Some(sum) = native_baseline {
        vec![sum]
    } else {
        frame_losses(ctx, state, objective)?
    };
    let new_ac = if trial.native() {
        // The code remains frozen while testing groups. Unchanged tokens
        // never need to be encoded again to judge the selected edits.
        base_ac
            + winners
                .iter()
                .map(|(group, change)| {
                    token_prices(&prices, &change.tokens) - token_prices(&prices, &original[*group])
                })
                .sum::<f64>()
    } else {
        let mut next_tokens = original_tokens;
        for (g, candidate) in &winners {
            next_tokens[*g] = &candidate.tokens;
        }
        let code = fit_code(ctx, coding, &next_tokens);
        coded_bits(&code, next_tokens.into_iter(), ctx.stop)? as f64
    };
    for (_, candidate) in &mut winners {
        candidate.swap_into(state, xb);
    }
    // Check the coefficient/metadata/quality join with all edits in place.
    // An error drops this encode and a veto restores every original group.
    if trace {
        for (g, candidate) in &winners {
            let actual = frame_tokens(
                *g,
                columns,
                state,
                state.transform_out,
                coding,
                &config,
                (xb, yb),
            );
            if actual[..] != candidate.tokens[..] {
                return Err(Error::InvalidInput(
                    "AC group trial disagrees with frame writer tokens".into(),
                ));
            }
        }
    }
    let after = if let Some(((pixels, _budget), memo)) = &mut native_pixels {
        let (reused, rendered) = join_group_pixels(pixels, ctx, state, &mut winners, memo.take())?;
        if trace {
            let dense = ctx.render_metric_frame(state)?;
            for (plane, expected) in pixels.iter().zip(dense) {
                for (actual, expected) in plane
                    .chunks_exact(ctx.width)
                    .zip(expected.chunks_exact(ctx.padded_width))
                {
                    if actual
                        .iter()
                        .zip(expected)
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        return Err(Error::InvalidInput(
                            "joined group pixels disagree with the full frame".into(),
                        ));
                    }
                }
            }
            eprintln!(
                "ac_feedback joined_pixels_match=true edited_groups={} cached_pixels={reused} rendered_pixels={rendered}",
                winners.len()
            );
        }
        let reference = ctx.ssim2_ref.as_ref().expect("native group score");
        let mut scratch = Ssim2Scratch::new(ctx.width, ctx.height);
        let (_, sum) = reference.compare_and_block_grad(
            &pixels[0],
            &pixels[1],
            &pixels[2],
            ctx.width,
            xb,
            yb,
            1.0,
            1.0,
            &[],
            &[],
            &mut [],
            &mut [],
            &mut scratch,
        );
        ctx.budget.record_full_eval(ctx.n_vis, None);
        vec![sum]
    } else {
        frame_losses(ctx, state, objective)?
    };
    let new_bits = (base_bits + new_ac - base_ac + meta(state) - base_meta).max(1.0);
    let delta = 100.0 * (new_bits / base_bits).ln();
    let (keep, net) = if trial.native() {
        let net = native_net(
            before[0],
            after[0],
            new_bits - base_bits,
            ctx.ssim2_global_lambda,
        );
        (net > 0.0, net)
    } else {
        objective.eval_move(&before, &after, delta)
    };
    if trace {
        let changed_qf = winners
            .iter()
            .filter(|(_, c)| {
                let GroupRect { x, y, w, h } = c.coefficients.rect;
                (0..h).any(|dy| {
                    let start = (y + dy) * xb + x;
                    state.quant_field[start..start + w] != c.quant_field[dy * w..(dy + 1) * w]
                })
            })
            .count();
        eprintln!(
            "ac_feedback groups={groups} examined={examined} proposals={} qf_groups={changed_qf} hf_bits={base_ac:.2}->{new_ac:.2} rate_delta={delta:.5} losses={before:?}->{after:?} net={net:.5} selected={keep}",
            winners.len()
        );
    }
    if !keep {
        for (_, candidate) in &mut winners {
            candidate.swap_into(state, xb);
        }
    } else if let Some(lambdas) = retained_lambdas {
        for (group, candidate) in winners {
            lambdas[group] = Some(candidate.rate_lambda);
        }
    }
    Ok(keep)
}

/// Copy each independently scored winner. Only intersections can depend on
/// multiple edits, so redraw those pixels using all accepted coefficients.
fn join_group_pixels(
    pixels: &mut [Vec<f32>; 3],
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    winners: &mut [(usize, Change)],
    mut memo: Option<ReconstructionMemo>,
) -> Result<(usize, usize)> {
    let mut cached = Vec::<Rect>::new();
    let mut redraw = Vec::new();
    let mut reuse_count = 0;
    for (_, change) in winners {
        if let Some(memo) = &mut memo {
            memo.keep(change.pending.take().expect("winning transform memo"));
        }
        if let Some(saved) = &change.pixels {
            let region = saved.region();
            region.copy_into(pixels, ctx.width);
            reuse_count += region.rect.width() * region.rect.height();
            redraw.extend(
                cached
                    .iter()
                    .filter_map(|&rect| rect.intersection(region.rect)),
            );
            cached.push(region.rect);
        } else {
            let GroupRect { x, y, w, h } = change.coefficients.rect;
            redraw.push(block_metric_rect(ctx, state, (x, y, x + w, y + h)));
        }
    }

    let sigma = (memo.is_some() && !redraw.is_empty() && state.params.epf_iters > 0).then(|| {
        super::super::epf::compute_inv_sigma_map_with_sigma(
            state.quant_field,
            &state.cur_sharp,
            state.params.scale,
            ctx.xsize_blocks,
            ctx.ysize_blocks,
            state.ac_strategy,
            state.params.epf_sigma,
        )
    });
    let smooth = state
        .params
        .dc_adaptive_smoothing(ctx.encoder.resolved_improvements.dc_adaptive_smoothing);
    let mut render_count = 0;
    for rect in redraw {
        check_stop(ctx.stop)?;
        if let Some(memo) = &memo {
            render_count += memo.refilter(ctx, state, sigma.as_deref(), rect, pixels)?;
            continue;
        }
        let mut crop = LocalCropBuffers::from_frame(
            reconstruction_crop(ctx, state, rect),
            state.ac_strategy,
            state.quant_field,
            &state.cur_sharp,
            state.cfl_map,
            state.transform_out,
            ctx.xsize_blocks,
        );
        crop.reconstruct_linear(ctx.encoder, state.params, smooth, None, ctx.padded_width)?;
        crop.metric_region(rect)?.copy_into(pixels, ctx.width);
        render_count += crop.geom.pw * crop.geom.ph;
    }
    Ok((reuse_count, render_count))
}

fn native_net(before: f64, after: f64, delta_bits: f64, quantizer_lambda: f64) -> f64 {
    before - after - 0.5 * quantizer_lambda * delta_bits
}

#[allow(clippy::too_many_arguments)]
fn evaluate_group(
    trial: Trial,
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    objective: &IqaObjective,
    rect: GroupRect,
    coding: AcCoding<'_>,
    config: &ProgressivePassConfig,
    prices: &AnsCostTable,
    original: &[Token],
    frame_bits: f64,
    regional: Option<&RegionalJudge<'_>>,
) -> Result<(Option<Change>, usize)> {
    check_stop(ctx.stop)?;
    let GroupRect { x, y, w, h } = rect;
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let low = (x, y);
    let high = (x + w, y + h);
    let dirty = regional.map(|_| {
        if trial.native() {
            block_metric_rect(ctx, state, (x, y, x + w, y + h))
        } else {
            affected_metric_rect(ctx, state, low, high)
        }
    });
    let geom = if trial.native()
        && let Some(rect) = dirty
    {
        reconstruction_crop(ctx, state, rect)
    } else if regional.is_some() {
        edit_crop(ctx, state, low, high)
    } else {
        CropGeom::from_site(
            state.ac_strategy,
            x,
            y,
            w,
            h,
            8,
            xb,
            yb,
            ctx.width,
            ctx.height,
        )
    };
    let pixels = geom.pw * geom.ph;
    let budget = ctx.encoder.budget.as_ref();
    let _crop = match MemoryBudget::reserve_opt(
        budget,
        (geom.bw() * geom.bh() * BLOCK_DIM * BLOCK_DIM) as u64 * 160,
    ) {
        Ok(guard) => guard,
        Err(Error::AllocationLimit { .. }) => return Ok((None, 0)),
        Err(err) => return Err(err),
    };
    let source = [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b];
    let cache = FrameDctCache::prepare_region(
        source,
        ctx.padded_width,
        (x, y),
        (w, h),
        state.ac_strategy,
        ctx.encoder.source_dct(),
        budget,
        ctx.stop,
    )?;
    let mut crop = LocalCropBuffers::from_frame(
        geom,
        state.ac_strategy,
        state.quant_field,
        &state.cur_sharp,
        state.cfl_map,
        state.transform_out,
        xb,
    );
    let dc_smooth = state
        .params
        .dc_adaptive_smoothing(ctx.encoder.resolved_improvements.dc_adaptive_smoothing);
    let mut dense = if regional.is_none() {
        let (planes, interleaved) = slice_ref_crop(ctx.linear_rgb, ctx.width, geom);
        let mut evaluator = objective.prepare_crop_evaluator(
            planes.each_ref().map(Vec::as_slice),
            geom.pw,
            geom.ph,
            geom.area_share(ctx.width, ctx.height),
        );
        let reference = ctx
            .need_s2_scalar
            .then(|| {
                Ssim2Ref::new_interleaved(
                    &interleaved,
                    geom.pw,
                    geom.ph,
                    ctx.encoder.intensity_target,
                )
            })
            .flatten();
        let mut scratch = reference
            .as_ref()
            .map(|_| Ssim2Scratch::new(geom.pw, geom.ph));
        let stride =
            crop.reconstruct_linear(ctx.encoder, state.params, dc_smooth, None, ctx.padded_width)?;
        let base = crop.score_with(stride, reference.as_ref(), &mut scratch, &mut evaluator);
        Some((evaluator, reference, scratch, base))
    } else {
        None
    };
    let mut region_scratch = ScoreScratch::default();
    let original_qf: Vec<u8> = (y..y + h)
        .flat_map(|row| {
            state.quant_field[row * xb + x..row * xb + x + w]
                .iter()
                .copied()
        })
        .collect();
    let mut local_layout = AcStrategyMap::new_dct8(w, h);
    for dy in 0..h {
        for dx in 0..w {
            if state.ac_strategy.is_first(x + dx, y + dy) {
                local_layout.set(dx, dy, state.ac_strategy.raw_strategy(x + dx, y + dy));
            }
        }
    }
    let base_meta = estimate_ac_meta_bits(&local_layout, &original_qf, w, h);
    let base = token_prices(prices, original) + base_meta;
    let rate_lambda = default_rate_lambda(ctx);
    let mut footprint = usize::from(dense.is_some()) * pixels;
    let mut evaluate = |qf: Vec<u8>,
                        rate_lambda: f32,
                        search: CoefficientSearch<'_>,
                        incumbent: f64| {
        check_stop(ctx.stop)?;
        let mut knobs = ctx.knobs;
        knobs.trellis_lambda = rate_lambda;
        let trellis = group_trellis(
            ctx,
            state,
            state.ac_strategy,
            coding,
            prices,
            &knobs,
            [32; 3],
        );
        let coefficients = trellis.quantize_with_search(
            rect,
            |bx, by| qf[(by - y) * w + bx - x],
            Some(&cache),
            search,
        );
        if let CoefficientSearch::Refine(seed) = search
            && coefficients.quant_ac == seed.quant_ac
        {
            return Ok(None);
        }
        let ac = rows(&coefficients.quant_ac, w);
        let nz = rows(&coefficients.nzeros, w);
        let raw = rows(&coefficients.raw_nzeros, w);
        let tokens = tokenize_ac_group(
            0,
            w,
            h,
            1,
            &ac,
            &nz,
            &raw,
            &qf,
            &local_layout,
            coding.contexts,
            coding.orders,
            coding.used_orders,
            config,
        )
        .pop()
        .expect("one AC pass");
        if tokens[..] == original[..] && qf == original_qf {
            return Ok(None);
        }
        let bits = token_prices(prices, &tokens) + estimate_ac_meta_bits(&local_layout, &qf, w, h);
        let (ox, oy) = (x - geom.cbx0, y - geom.cby0);
        let bw = geom.bw();
        for dy in 0..h {
            let crop_row = (oy + dy) * bw + ox;
            crop.sub_qf[crop_row..crop_row + w].copy_from_slice(&qf[dy * w..(dy + 1) * w]);
            for c in 0..3 {
                crop.sub_qac[c][oy + dy][ox..ox + w].copy_from_slice(&ac[c][dy]);
            }
        }
        let rate = 100.0 * (bits - base) / frame_bits;
        let mut pending = None;
        let (keep, net) = if let (Some(regional), Some(dirty)) = (regional, dirty) {
            if let Some(memo) = &regional.memo {
                let change = memo.draw(&mut crop, ctx, state, (x, y, x + w, y + h), dirty)?;
                if trial.native() {
                    pending = Some(change);
                }
            } else {
                crop.reconstruct_linear(
                    ctx.encoder,
                    state.params,
                    dc_smooth,
                    None,
                    ctx.padded_width,
                )?;
            }
            let region = crop.metric_region(dirty)?;
            let loss = if trial.native() {
                regional
                    .frame
                    .score_region_weighted_sum(region, &mut region_scratch, ctx.stop)?
            } else {
                regional
                    .frame
                    .score_region(region, &mut region_scratch, ctx.stop)?
            };
            if ctx.trace && (x, y) == (0, 0) && footprint == 0 {
                let reference = ctx.ssim2_ref.as_ref().expect("regional SSIM2 reference");
                let mut replay = FrameSsim2::new(
                    reference,
                    regional.frame.pixels(),
                    ctx.encoder.budget.as_ref(),
                    ctx.stop,
                )?;
                replay.apply(region, &mut Checkpoint::default(), ctx.stop)?;
                let replay = if trial.native() {
                    replay.weighted_sum()
                } else {
                    replay.loss()
                };
                if replay.to_bits() != loss.to_bits() {
                    return Err(Error::InvalidInput(
                        "read-only regional AC score disagrees with checkpoint replay".into(),
                    ));
                }
                eprintln!("ac_feedback regional_checkpoint_match=true loss={loss:.12}");
            }
            footprint += dirty.width() * dirty.height();
            if trial.native() {
                let net = native_net(
                    regional.weighted_sum,
                    loss,
                    bits - base,
                    ctx.ssim2_global_lambda,
                );
                (net > 0.0, net)
            } else {
                objective.eval_move(&[regional.loss], &[loss], rate)
            }
        } else {
            let stride = crop.reconstruct_linear(
                ctx.encoder,
                state.params,
                dc_smooth,
                None,
                ctx.padded_width,
            )?;
            let (evaluator, reference, scratch, base) = dense.as_mut().expect("dense crop judge");
            let (keep, net, _) = crop.score_and_eval_with(
                stride,
                base,
                rate,
                reference.as_ref(),
                scratch,
                evaluator,
            );
            footprint += pixels;
            (keep, net)
        };
        if !(keep && net > incumbent) {
            return Ok(None);
        }
        let pixels = if trial.native()
            && let Some(dirty) = dirty
        {
            match SavedPixels::capture(crop.metric_region(dirty)?, budget) {
                Ok(patch) => Some(patch),
                Err(Error::AllocationLimit { .. }) => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        Ok::<_, Error>(Some((
            net,
            Change {
                coefficients,
                quant_field: qf,
                tokens,
                rate_lambda,
                refined: matches!(search, CoefficientSearch::Refine(_)),
                pixels,
                pending,
            },
        )))
    };

    let search = match trial {
        Trial::Counted => CoefficientSearch::Counted,
        _ => CoefficientSearch::Incumbent,
    };
    let mut best: Option<(f64, Change)> = None;
    for &(direction, rate_mul) in trial.moves() {
        let qf = original_qf
            .iter()
            .map(|&q| {
                let q = i16::from(q);
                (q + direction * (q / 8).max(1)).clamp(1, 255) as u8
            })
            .collect();
        let incumbent = best.as_ref().map_or(0.0, |(net, _)| *net);
        if let Some(proposal) = evaluate(qf, rate_lambda * rate_mul, search, incumbent)? {
            best = Some(proposal);
        }
    }
    if trial.refines()
        && let Some((net, incumbent)) = best.as_ref()
        && let Some(refined) = evaluate(
            incumbent.quant_field.clone(),
            incumbent.rate_lambda,
            CoefficientSearch::Refine(&incumbent.coefficients),
            *net,
        )?
    {
        best = Some(refined);
    }
    Ok((best.map(|(_, proposal)| proposal), footprint))
}

/// Use the writer's context map, order, and ANS model for both fixed-layout
/// group requantization and transform replacements.
pub(super) fn group_trellis<'a>(
    ctx: &'a Mode2Context<'_>,
    state: &'a FrameState<'_>,
    layout: &'a AcStrategyMap,
    coding: AcCoding<'a>,
    prices: &'a AnsCostTable,
    knobs: &'a Ssim2TuneKnobs,
    initial_nzeros: [i32; 3],
) -> AcTrellis<'a> {
    AcTrellis {
        channels: [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
        padded_width: ctx.padded_width,
        blocks: (ctx.xsize_blocks, ctx.ysize_blocks),
        params: state.params,
        cfl_map: state.cfl_map,
        ac_strategy: layout,
        block_ctx_map: coding.contexts,
        custom_orders: coding.orders,
        used_orders: coding.used_orders,
        ans_cost: prices,
        knobs,
        quant_field_float: None,
        block_d_prime: &[],
        mean_d_prime: None,
        global_lambda: ctx.ssim2_global_lambda,
        block_sens: None,
        source_dct: ctx.encoder.source_dct(),
        initial_luma_bands: None,
        initial_nzeros,
        block_salience: ctx.encoder.block_salience.as_ref(),
    }
}

pub(super) fn default_rate_lambda(ctx: &Mode2Context<'_>) -> f32 {
    if ctx.knobs.trellis_lambda > 0.0 {
        ctx.knobs.trellis_lambda
    } else {
        ctx.knobs.ac_rdoq_lambda
    }
}

fn rows<T: Copy>(planes: &[Vec<T>; 3], width: usize) -> [Vec<Vec<T>>; 3] {
    core::array::from_fn(|c| planes[c].chunks_exact(width).map(<[T]>::to_vec).collect())
}

pub(super) fn token_prices(code: &AnsCostTable, tokens: &[Token]) -> f64 {
    tokens
        .iter()
        .map(|t| f64::from(code.token_bits(t.context() as usize, t.value)))
        .sum()
}

pub(super) fn frame_tokens(
    group: usize,
    columns: usize,
    state: &FrameState<'_>,
    t: &TransformOutput,
    coding: AcCoding<'_>,
    config: &ProgressivePassConfig,
    (xb, yb): (usize, usize),
) -> Vec<Token> {
    frame_tokens_observed(
        group,
        columns,
        state,
        t,
        coding,
        config,
        (xb, yb),
        |_, _, _| {},
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn frame_tokens_observed(
    group: usize,
    columns: usize,
    state: &FrameState<'_>,
    t: &TransformOutput,
    coding: AcCoding<'_>,
    config: &ProgressivePassConfig,
    (xb, yb): (usize, usize),
    observe: impl FnMut(usize, usize, &[Token]),
) -> Vec<Token> {
    tokenize_ac_group_observed(
        group,
        xb,
        yb,
        columns,
        &t.quant_ac,
        &t.nzeros,
        &t.raw_nzeros,
        state.quant_field,
        state.ac_strategy,
        coding.contexts,
        coding.orders,
        coding.used_orders,
        config,
        &[1, 0, 2],
        observe,
    )
    .pop()
    .expect("one AC pass")
}

pub(super) fn fit_code(
    ctx: &Mode2Context<'_>,
    coding: AcCoding<'_>,
    groups: &[&[Token]],
) -> OwnedAnsEntropyCode {
    let profile = &ctx.encoder.profile;
    build_entropy_code_ans_from_token_groups_with_strategy(
        groups,
        coding.contexts.num_ac_contexts(),
        None,
        AnsBuildOptions {
            enhanced_clustering: profile.enhanced_clustering_vardct,
            optimize_uint_configs: profile.optimize_uint_configs_vardct,
            total_pixel_hint: None,
            ans_strategy: profile.ans_histogram_strategy_vardct,
            libjxl_params: false,
        },
    )
}

pub(super) fn extraslow_contexts(encoder: &VarDctEncoder, quant: &[u8]) -> Option<BlockCtxMap> {
    #[cfg(feature = "adaptive-rdo")]
    {
        use archmage::SimdToken as _;
        if encoder.adaptive_rdo && archmage::X64V3Token::summon().is_some() {
            return Some(BlockCtxMap::extraslow_price_contexts(quant));
        }
    }
    let _ = (encoder, quant);
    None
}

pub(super) fn fit_prices(
    ctx: &Mode2Context<'_>,
    coding: AcCoding<'_>,
    groups: &[&[Token]],
) -> Result<AnsCostTable> {
    #[cfg(feature = "adaptive-rdo")]
    if coding.contexts.is_extraslow_price_map() {
        let count = coding.contexts.num_ac_contexts();
        let frozen = crate::entropy_coding::extraslow_prices::train(
            groups,
            count,
            ctx.encoder.budget.as_ref(),
            ctx.stop,
        )?;
        if ctx.trace {
            eprintln!(
                "ac_feedback extraslow_prices contexts={count} clusters={}",
                frozen.symbols.len()
            );
        }
        return Ok(AnsCostTable::from_frozen_prices(frozen));
    }
    Ok(AnsCostTable::from_ans(&fit_code(ctx, coding, groups)))
}

pub(super) fn coded_bits<'a>(
    code: &OwnedAnsEntropyCode,
    tokens: impl Iterator<Item = &'a [Token]>,
    stop: Option<&dyn enough::Stop>,
) -> Result<usize> {
    let mut writer = BitWriter::with_capacity(1024);
    write_entropy_code_ans(code, &mut writer)?;
    let header = writer.bits_written().div_ceil(8) * 8;
    let groups: Vec<&'a [Token]> = tokens.collect();
    let payload = count_token_groups_ans_stop(&groups, code, None, true, stop)?;
    Ok(header + payload)
}

pub(super) fn frame_losses(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    objective: &mut IqaObjective,
) -> Result<Vec<f64>> {
    check_stop(ctx.stop)?;
    let loss = ctx.score_frame(
        objective,
        state.params,
        state.quant_field,
        state.cfl_map,
        state.ac_strategy,
        state.transform_out,
        &state.cur_sharp,
        false,
        &mut [],
    )?;
    ctx.budget.record_full_eval(ctx.n_vis, None);
    Ok(loss)
}
