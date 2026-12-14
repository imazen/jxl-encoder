// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Mode 2: Modular closed-loop exact-arbitrated perceptual RDO pipeline.
//!
//! Organized around four orthogonal axes (`QualityTarget` via [`IqaObjective`],
//! `DecodeBudget` via [`DecodeConstraints`] + continuous `lambda_decode`,
//! `EncodeBudget` via [`BudgetTracker`], and `MemoryBudget`) over a single
//! typed [`state::FrameState`] + [`state::EntropyCache`] and cleanly separated
//! pass modules:
//! - [`state`]: `FrameState`, `EntropyCache`, `FrameSnapshot`, `Mode2Context`.
//! - [`crop`]: local crop geometry, scratch reconstruction, bit-cost & DC pricing.
//! - [`hotspot`]: closed conflict-component partitioning & surgical single-term rollback.
//! - [`passes_global`]: Tier-0 slope calibration & Tier-1 high-ROI global passes
//!   (Mode-6/DC, QF snap, dequant/QM/2-D DC-AC/CfL, Viterbi AC trellis, decode-aware EPF).
//! - [`passes_spatial`]: Tier-2 budget-scaled spatial passes (layout, DCT64/DCT128,
//!   tile QF, cropped AC/DC coefficient polish, and dense adjoint polish).

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
pub(in crate::vardct) mod ac_feedback;
pub(in crate::vardct) mod chroma_qm;
mod crop;
pub(in crate::vardct) mod dc_lattice_final;
pub(in crate::vardct) mod dc_spatial;
#[cfg(feature = "adaptive-rdo")]
mod extraslow_terminal;
mod hf_payload;
mod hotspot;
pub(in crate::vardct) mod late_layout;
mod pass_dc_bands;
mod passes_global;
mod passes_spatial;
pub(in crate::vardct) mod quant_feedback;
mod ranked_moves;
mod reconstruction_memo;
pub(in crate::vardct) mod spatial_qf;
mod ssim2_checkpoint;
mod state;
pub(in crate::vardct) mod wire_trial;

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use std::sync::{Arc, Mutex};

use self::state::{EntropyCache, FrameState, Mode2Context};
use super::ac_strategy::AcStrategyMap;
use super::chroma_from_luma::CflMap;
use super::dc_band_search::Trial as DcBandTrial;
use super::encoder::VarDctEncoder;
use super::frame::DistanceParams;
use super::rdo_budget::BudgetTracker;
use super::rdo_oracle::IqaObjective;
use super::ssim2_rdo::Ssim2Ref;
use super::transform::TransformOutput;
use super::tuning_policy::Ssim2TuneKnobs;
use crate::error::Result;

impl VarDctEncoder {
    /// Run Mode 2 closed-loop exact-arbitrated perceptual RDO pipeline.
    ///
    /// Executes as an anytime ROI-ordered pass schedule governed by `obj.encode_budget`:
    /// Tier 0 baseline & slope calibration → Tier 1 high-ROI global passes →
    /// Tier 2 budget-scaled spatial passes → decode-aware EPF → final monotonicity guard.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mode2_closed_loop(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &mut DistanceParams,
        quant_field: &mut Vec<u8>,
        cfl_map: &mut CflMap,
        ac_strategy: &mut AcStrategyMap,
        transform_out: &mut TransformOutput,
        epf_sharpness: &mut Option<Vec<u8>>,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        ssim2_global_lambda: f64,
        obj_arc: Arc<Mutex<IqaObjective>>,
        knobs: &Ssim2TuneKnobs,
        dc_band_trial: Option<DcBandTrial>,
        staged_dc_pipeline: bool,
        ac_feedback: Option<ac_feedback::Trial>,
        spatial_qf: bool,
        chroma_qm: bool,
        large_layout: Option<late_layout::Trial>,
        retained_layout: Option<&super::ac_strategy_rd::retained::Plan>,
        quant_feedback: Option<quant_feedback::Trial>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Vec<wire_trial::Candidate>> {
        crate::error::check_stop(stop)?;
        let num_blocks = xsize_blocks * ysize_blocks;
        let padded_n = padded_width * padded_height;
        let n_vis = width * height;
        let calibrate_only = self.effort >= 12
            && self.use_ans
            && !self.use_lf_frame
            && !self.is_grayscale
            && !self.bit_depth_16
            && self.upsampling == 1
            && patches_data.is_none()
            && splines_data.is_none()
            && !super::perceptual_loop::recon_hook::capture_enabled()
            && (dc_spatial::calibration_only()
                || staged_dc_pipeline
                || ac_feedback.is_some()
                || spatial_qf
                || chroma_qm
                || large_layout.is_some()
                || quant_feedback.is_some());

        let ssim2_ref = Ssim2Ref::new_interleaved(linear_rgb, width, height, self.intensity_target);
        // Precompute additive XYB overlay for patches/splines ONCE so all Mode 2 crop
        // reconstructions match `eval_full` bit-for-bit without per-crop patch re-decoding.
        let _overlay_guard;
        let overlay_xyb: Option<[Vec<f32>; 3]> = if patches_data.is_some() || splines_data.is_some()
        {
            _overlay_guard = crate::budget::MemoryBudget::reserve_opt(
                self.budget.as_ref(),
                (padded_n as u64).saturating_mul(12),
            )?;
            let mut ov = [
                crate::budget::vec_f32_zeroed_fallible(true, padded_n)?,
                crate::budget::vec_f32_zeroed_fallible(true, padded_n)?,
                crate::budget::vec_f32_zeroed_fallible(true, padded_n)?,
            ];
            if let Some(pd) = patches_data {
                super::patches::add_patches(&mut ov, padded_width, pd, self.distance);
            }
            if let Some(sd) = splines_data {
                super::splines::add_splines(&mut ov, padded_width, width, height, sd);
            }
            Some(ov)
        } else {
            _overlay_guard = crate::budget::BudgetGuard::inert();
            None
        };

        let mut obj = obj_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let constraints = obj.constraints;
        // Enforce decode-speed EPF cap BEFORE slope calibration so every RDO stage
        // compensates for the constrained loop filter rather than optimizing for epf_iters=3.
        if params.epf_iters > constraints.max_epf_iters {
            params.epf_iters = constraints.max_epf_iters;
        }
        let mut active_knobs = *knobs;
        if constraints.max_block_ctxs.is_some_and(|m| m <= 3) {
            active_knobs.bcm_15_ctx = false;
        }
        // Only build a temporary planar RGB reference when external oracle terms exist,
        // dropping it immediately after `prepare_reference` (`-140 MiB` permanent at 12 MP).
        if !obj.terms.is_empty() {
            let _ref_guard = crate::budget::MemoryBudget::reserve_opt(
                self.budget.as_ref(),
                (n_vis as u64).saturating_mul(12),
            )?;
            let mut ref_r = crate::budget::vec_f32_zeroed_fallible(true, n_vis)?;
            let mut ref_g = crate::budget::vec_f32_zeroed_fallible(true, n_vis)?;
            let mut ref_b = crate::budget::vec_f32_zeroed_fallible(true, n_vis)?;
            for i in 0..n_vis {
                ref_r[i] = linear_rgb[i * 3];
                ref_g[i] = linear_rgb[i * 3 + 1];
                ref_b[i] = linear_rgb[i * 3 + 2];
            }
            obj.prepare_reference([&ref_r, &ref_g, &ref_b], width, height);
        } else {
            obj.ssim2_slope = 0.0;
            obj.prepared_dims = (width, height);
        }
        let trace = obj.trace_stderr;
        let need_s2_scalar = obj.ssim2_weight > 0.0 || obj.ssim2_veto;
        let need_s2_map = !calibrate_only && obj.ssim2_map_weight > 0.0;
        let budget = BudgetTracker::new(obj.encode_budget, width, height);

        let default_sharp_val = if super::tuning_policy::use_uniform_epf_for(
            crate::api::LossyTuning::Ssim2,
            self.distance,
        ) {
            7u8
        } else {
            4u8
        };
        let cur_sharp: Vec<u8> = epf_sharpness
            .clone()
            .unwrap_or_else(|| vec![default_sharp_val; num_blocks]);

        let mut ctx = Mode2Context {
            encoder: self,
            retained_layout,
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
            num_blocks,
            padded_n,
            n_vis,
            patches_data,
            splines_data,
            overlay_xyb,
            ssim2_global_lambda,
            knobs: active_knobs,
            constraints,
            trace,
            stop,
            budget,
            ssim2_ref,
            ssim2_scratch: None,
            recon_r: Vec::new(),
            recon_g: Vec::new(),
            recon_b: Vec::new(),
            ssim2_block_map: vec![0.0f32; num_blocks],
            ssim2_block_h: vec![0.0f32; num_blocks],
            need_s2_scalar,
            need_s2_map,
        };

        let entropy = EntropyCache::rebuild(
            ctx.encoder,
            transform_out,
            ac_strategy,
            quant_field,
            params,
            xsize_blocks,
            ysize_blocks,
            &ctx.knobs,
        )?;
        let mut combined_block_map = Vec::new();
        let (cur_losses, cur_bits) = if calibrate_only {
            (Vec::new(), 0.0)
        } else {
            combined_block_map.resize(num_blocks, 0.0f32);
            ctx.eval_full(
                &mut obj,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                transform_out,
                &cur_sharp,
                &entropy.bcm,
                entropy.custom_orders.as_deref(),
                entropy.used_orders,
                &entropy.ans_cost,
                &entropy.dc_emp,
                true,
                &mut combined_block_map,
            )?
        };
        let cur_decode_cost =
            ctx.estimate_decode_cost(params, ac_strategy, epf_sharpness.is_some());

        let mut state = FrameState {
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            transform_out,
            epf_sharpness,
            cur_sharp,
            entropy: Some(entropy),
            cur_losses,
            cur_bits,
            cur_decode_cost,
            combined_block_map,
            active_dc_knobs: active_knobs,
            trellis_applied: false,
        };

        // Full snapshot of pre-Mode-2 state for final monotonicity guard.
        let pre_m2_snap = (!calibrate_only).then(|| state.snapshot(&ctx));

        // Tier 0: Calibrate per-metric frame exchange slopes (always runs so every
        // subsequent pass has valid %-BD-rate slopes).
        passes_global::pass_calibrate_slopes(&mut ctx, &mut state, &mut obj, calibrate_only)?;
        let mut group_lambdas = (ac_feedback.is_some()
            && (spatial_qf || chroma_qm || quant_feedback.is_some()))
        .then(|| {
            use super::common::GROUP_DIM_IN_BLOCKS;
            let groups = xsize_blocks.div_ceil(GROUP_DIM_IN_BLOCKS)
                * ysize_blocks.div_ceil(GROUP_DIM_IN_BLOCKS);
            vec![None; groups]
        });
        if calibrate_only && let Some(trial) = ac_feedback {
            ac_feedback::run(
                trial,
                &mut ctx,
                &mut state,
                &mut obj,
                group_lambdas.as_deref_mut(),
            )?;
        }
        if calibrate_only {
            let mut finalists = Vec::new();
            let mut layout = large_layout.filter(|&trial| {
                trial != late_layout::Trial::SmallSeed && obj.constraints.allow_dct128
            });
            if spatial_qf {
                crate::error::check_stop(stop)?;
                let followup = layout
                    .filter(|trial| trial.uses_frame_checkpoint() && spatial_qf::seeds_layout());
                let proposed = spatial_qf::propose(
                    &mut ctx,
                    &mut state,
                    &mut obj,
                    group_lambdas.as_deref(),
                    followup,
                )?;
                if followup.is_some() && proposed.spatial.is_some() {
                    layout = None;
                }
                finalists.extend(proposed.spatial);
                finalists.extend(proposed.combined);
            }
            if chroma_qm {
                crate::error::check_stop(stop)?;
                let seed = finalists
                    .first()
                    .filter(|candidate| candidate.stage == "spatial_qf");
                let candidate = chroma_qm::propose(
                    &mut ctx,
                    &mut state,
                    &mut obj,
                    seed,
                    group_lambdas.as_deref(),
                )?;
                finalists.extend(candidate);
            }
            if let Some(trial) = layout {
                crate::error::check_stop(stop)?;
                finalists.extend(late_layout::propose(trial, &mut ctx, &mut state, &mut obj)?);
            }
            if let Some(trial) = quant_feedback {
                crate::error::check_stop(stop)?;
                if let Some(candidate) = quant_feedback::propose(
                    trial,
                    &mut ctx,
                    &mut state,
                    &mut obj,
                    group_lambdas.as_deref(),
                )? {
                    finalists.push(candidate);
                }
            }
            return Ok(finalists);
        }
        let Some(pre_m2_snap) = pre_m2_snap.filter(|_| obj.has_valid_slope()) else {
            return Ok(Vec::new());
        };

        // Tier 1 (Early): AdaptiveDCSmoothing + wide DC step + apples-to-apples Mode-6 drop.
        if !ctx.budget.is_exhausted() {
            passes_global::pass_early_dc_and_mode6(&mut ctx, &mut state, &mut obj)?;
        }

        // Tier 2 (Spatial): Layout -> DCT64/DCT128 split-vs-merge -> Tile QF.
        if !ctx.budget.is_exhausted() {
            passes_spatial::pass_layout(&mut ctx, &mut state, &mut obj)?;
        }
        if !ctx.budget.is_exhausted() {
            passes_spatial::pass_large_dct(&mut ctx, &mut state, &mut obj)?;
        }
        if !ctx.budget.is_exhausted() {
            passes_spatial::pass_tile_qf(&mut ctx, &mut state, &mut obj)?;
        }

        // Tier 1 (Global): Compact QF palette snap + custom dequant / QM / DC / 2-D DC-AC / CfL.
        if !ctx.budget.is_exhausted() {
            passes_global::pass_qf_snap(&mut ctx, &mut state, &mut obj)?;
        }
        if !ctx.budget.is_exhausted() {
            passes_global::pass_frame_params(&mut ctx, &mut state, &mut obj)?;
        }
        if !ctx.budget.is_exhausted() {
            passes_global::pass_ac_trellis(&mut ctx, &mut state, &mut obj)?;
        }

        // Tier 2 (Polish): Cropped AC/DC coefficient polish + dense adjoint polish.
        if !ctx.budget.is_exhausted() {
            passes_spatial::pass_coef_polish(&mut ctx, &mut state, &mut obj)?;
        }
        if !ctx.budget.is_exhausted() {
            obj = passes_spatial::pass_adjoint_polish(&mut ctx, &mut state, &obj_arc, obj)?;
        }
        if let Some(trial) = dc_band_trial
            && ctx.budget.can_afford_full_evals(1)
        {
            pass_dc_bands::run(&mut ctx, &mut state, &mut obj, trial)?;
        }

        // Tier 1 (Loop Filter): Decode-aware EPF iters / sharpness / sigma / adaptive map race.
        if !ctx.budget.is_exhausted() {
            passes_global::pass_epf(
                &mut ctx,
                &mut state,
                &mut obj,
                pre_m2_snap.epf_sharpness.as_deref(),
            )?;
        }

        // Final monotonicity guard against pre-Mode-2 snapshot: never exit worse
        // than entry under the active `IqaObjective` + `DecodeBudget`.
        let start_bits = pre_m2_snap.bits;
        let start_losses = pre_m2_snap.losses.clone();
        let start_dec = pre_m2_snap.decode_cost;
        let dr_tot = 100.0 * (state.cur_bits / start_bits.max(1.0)).ln();
        let (ok_tot, net_tot) = obj.eval_move_with_decode(
            &start_losses,
            &state.cur_losses,
            dr_tot,
            start_dec,
            state.cur_decode_cost,
        );
        if !ok_tot && net_tot < -0.05 {
            let cur_b = state.cur_bits;
            state.restore(pre_m2_snap);
            if trace {
                std::eprintln!(
                    "[MODE2:{}] REVERT-TO-PRE-M2 bits {:.0}->{:.0} ({dr_tot:+.2}%) total_net={net_tot:+.2}% (evals={}/{}, units={})",
                    obj.label,
                    start_bits,
                    cur_b,
                    ctx.budget.full_evals(),
                    ctx.budget.crop_evals(),
                    ctx.budget.units_spent(),
                );
            }
        } else if trace {
            let mut per_m = Vec::new();
            if obj.ssim2_slope > 1e-12 {
                let s2_net = (start_losses[0] - state.cur_losses[0]) / obj.ssim2_slope - dr_tot;
                per_m.push(format!("s2={s2_net:+.2}%"));
            }
            for (i, t) in obj.terms.iter().enumerate() {
                if t.tier != super::rdo_oracle::EvalTier::CropScreenOnly
                    && t.slope > 1e-12
                    && (t.weight > 0.0 || t.veto_guard)
                {
                    let mn = (start_losses[i + 1] - state.cur_losses[i + 1]) / t.slope - dr_tot;
                    per_m.push(format!("{}={mn:+.2}%", t.oracle.name()));
                }
            }
            std::eprintln!(
                "[MODE2:{}] DONE bits {:.0}->{:.0} ({dr_tot:+.2}%) total_net={net_tot:+.2}% [{}] (evals={}/{}, units={})",
                obj.label,
                start_bits,
                state.cur_bits,
                per_m.join(" "),
                ctx.budget.full_evals(),
                ctx.budget.crop_evals(),
                ctx.budget.units_spent(),
            );
        }

        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::crop::clone_acs;
    use super::hotspot::build_layout_conflict_components;
    use super::*;
    use crate::vardct::ac_strategy::{
        AcStrategyMap, RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32,
        RAW_STRATEGY_DCT32X16,
    };
    use crate::vardct::rdo_budget::EncodeBudget;

    fn make_synthetic_rgb(w: usize, h: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let r = ((x as f32 / w as f32) * 200.0 + ((x ^ y) & 15) as f32 * 3.0) as u8;
                let g = ((y as f32 / h as f32) * 220.0 + ((x * 3 + y) % 23) as f32) as u8;
                let b = (128.0 + 60.0 * ((x as f32 * 0.25).sin() * (y as f32 * 0.2).cos())) as u8;
                rgb[i] = r;
                rgb[i + 1] = g;
                rgb[i + 2] = b;
            }
        }
        rgb
    }

    #[test]
    fn mode2_closed_loop_encodes_non_mod8_image_cleanly() {
        use crate::{LossyConfig, LossyTuning, PixelLayout};

        let (w, h) = (77usize, 59usize);
        let rgb = make_synthetic_rgb(w, h);
        let obj = Arc::new(Mutex::new(IqaObjective {
            label: alloc::string::String::from("test-s2-m2"),
            ssim2_weight: 1.0,
            ssim2_map_weight: 1.0,
            mode2_enable: true,
            mode2_qf_iters: 2,
            mode2_dct128_loop: true,
            mode2_layout_loop: true,
            mode2_chroma_qm_race: true,
            mode2_coef_polish: true,
            mode2_polish_budget: 16,
            mode2_epf_race: true,
            trace_stderr: true,
            ..Default::default()
        }));
        let _guard = super::super::rdo_oracle::set_rdo_objective(Some(obj));
        let jxl = LossyConfig::new(2.5)
            .with_effort(9)
            .with_lossy_tuning(LossyTuning::Ssim2)
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .encode(&rgb)
            .expect("Mode 2 encode succeeded");
        assert!(jxl.len() > 100);
        // Verify decoder roundtrip with jxl-oxide!
        let oxide = jxl_oxide::JxlImage::builder()
            .read(jxl.as_slice())
            .expect("decode Mode 2 jxl");
        let frame = oxide.render_frame(0).expect("render Mode 2 frame");
        let img = frame.image_all_channels();
        assert_eq!((img.width(), img.height()), (w, h));
    }

    #[test]
    fn epf_trials_match_when_memory_budget_disables_reconstruction_reuse() {
        use crate::vardct::rdo_budget::MemoryBudget;
        use crate::{LossyConfig, LossyTuning, PixelLayout};

        let _knob_serialization = crate::vardct::tuning_policy::lock_ssim2_knobs_for_test();
        let (w, h) = (77usize, 59usize);
        let rgb = make_synthetic_rgb(w, h);
        let encode = |max_working_bytes| {
            let objective = IqaObjective {
                ssim2_weight: 1.0,
                mode2_enable: true,
                mode2_qf_iters: 0,
                mode2_dct128_loop: false,
                mode2_layout_loop: false,
                mode2_coef_polish: false,
                mode2_epf_race: true,
                memory_budget: MemoryBudget {
                    max_working_bytes,
                    max_parallel_crops: Some(1),
                },
                ..Default::default()
            };
            let _objective_guard =
                super::super::rdo_oracle::set_rdo_objective(Some(Arc::new(Mutex::new(objective))));
            LossyConfig::new(2.5)
                .with_effort(9)
                .with_lossy_tuning(LossyTuning::Ssim2)
                .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
                .encode(&rgb)
                .expect("Mode 2 EPF encode")
        };
        assert_eq!(encode(None), encode(Some(1)));
    }

    #[test]
    fn mode2_respects_tight_work_units_budget_and_produces_valid_jxl() {
        use crate::{LossyConfig, LossyTuning, PixelLayout};

        let (w, h) = (64usize, 64usize);
        let rgb = make_synthetic_rgb(w, h);
        // Tight budget: 150 work units (~2 full evals for 64x64 = 64 units/eval)
        // forces anytime early exit right after calibration while producing a valid bitstream.
        let obj = Arc::new(Mutex::new(IqaObjective {
            label: alloc::string::String::from("test-tight-budget"),
            ssim2_weight: 1.0,
            ssim2_map_weight: 1.0,
            mode2_enable: true,
            encode_budget: EncodeBudget::WorkUnits(150),
            lambda_decode: 3.0,
            trace_stderr: false,
            ..Default::default()
        }));
        let _guard = super::super::rdo_oracle::set_rdo_objective(Some(obj));
        let jxl = LossyConfig::new(2.5)
            .with_effort(9)
            .with_lossy_tuning(LossyTuning::Ssim2)
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .encode(&rgb)
            .expect("tight-budget Mode 2 encode succeeded");
        assert!(jxl.len() > 80);
        let oxide = jxl_oxide::JxlImage::builder()
            .read(jxl.as_slice())
            .expect("decode tight-budget Mode 2 jxl");
        let frame = oxide.render_frame(0).expect("render tight-budget frame");
        let img = frame.image_all_channels();
        assert_eq!((img.width(), img.height()), (w, h));
    }

    #[test]
    fn conflict_components_partition_and_restore_valid_strategy_map() {
        let xb = 8usize;
        let yb = 8usize;
        let mut saved = AcStrategyMap::new_dct8(xb, yb);
        saved.set(0, 0, RAW_STRATEGY_DCT16X32);
        saved.set(4, 4, RAW_STRATEGY_DCT16X16);
        let saved_qf = vec![10u8; xb * yb];

        let mut cand = clone_acs(&saved, xb, yb);
        for by in 0..2 {
            for bx in 0..4 {
                cand.set(bx, by, RAW_STRATEGY_DCT8);
            }
        }
        cand.set(0, 0, RAW_STRATEGY_DCT16X16);
        cand.set(2, 0, RAW_STRATEGY_DCT32X16);
        for by in 4..6 {
            for bx in 4..6 {
                cand.set(bx, by, RAW_STRATEGY_DCT8);
            }
        }
        let mut cand_qf = saved_qf.clone();
        cand_qf[0] = 12;

        let comps = build_layout_conflict_components(&saved, &cand, &saved_qf, &cand_qf, xb, yb);
        assert_eq!(comps.len(), 2, "expected 2 disjoint conflict components");

        let mut restored = clone_acs(&cand, xb, yb);
        for &(bx, by) in &comps[0] {
            if saved.is_first(bx, by) {
                restored.set(bx, by, saved.raw_strategy(bx, by));
            }
        }
        let mut cover = vec![0usize; xb * yb];
        for by in 0..yb {
            for bx in 0..xb {
                if restored.is_first(bx, by) {
                    let cx = restored.covered_blocks_x(bx, by);
                    let cy = restored.covered_blocks_y(bx, by);
                    for dy in 0..cy {
                        for dx in 0..cx {
                            cover[(by + dy) * xb + (bx + dx)] += 1;
                        }
                    }
                }
            }
        }
        assert!(
            cover.iter().all(|&c| c == 1),
            "restored AcStrategyMap must cover every block exactly once: {cover:?}"
        );
    }

    #[test]
    fn compact_quant_ac_roundtrip_bit_exact() {
        use super::state::CompactQuantAc;
        use crate::vardct::common::DCT_BLOCK_SIZE;

        let (xb, yb) = (7usize, 5usize);
        let orig: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3] = core::array::from_fn(|c| {
            (0..yb)
                .map(|by| {
                    (0..xb)
                        .map(|bx| {
                            let mut blk = [0i32; DCT_BLOCK_SIZE];
                            if (c + bx + by) % 2 == 0 {
                                blk[1] = (c as i32) * 13 + (bx as i32) * 5 - (by as i32) * 3 - 4;
                                blk[7] = -((bx * 11 + by * 7 + 1) as i32);
                                blk[63] = (c as i32 + 1) * 99999;
                            }
                            blk
                        })
                        .collect()
                })
                .collect()
        });
        let snap = CompactQuantAc::from_quant_ac(&orig);
        let mut dst: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3] =
            core::array::from_fn(|_| vec![vec![[42i32; DCT_BLOCK_SIZE]; xb]; yb]);
        snap.restore_into(&mut dst);
        assert_eq!(orig, dst);
    }
}
