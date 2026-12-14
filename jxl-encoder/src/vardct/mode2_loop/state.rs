// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Typed Mode 2 frame state, entropy cache, snapshot/rollback, and evaluation context
//! with integrated [`BudgetTracker`] and [`DecodeCostModel`] accounting.

use alloc::vec::Vec;

use super::super::ac_context::BlockCtxMap;
use super::super::ac_strategy::AcStrategyMap;
use super::super::ac_trellis::AnsCostTable;
use super::super::chroma_from_luma::CflMap;
use super::super::encoder::VarDctEncoder;
use super::super::epf;
use super::super::frame::DistanceParams;
use super::super::rdo_budget::{BudgetTracker, DecodeConstraints, DecodeCostModel};
use super::super::rdo_oracle::IqaObjective;
use super::super::reconstruct::{
    gab_smooth_visible, normalize_metric_rgb, reconstruct_xyb, xyb_to_linear_rgb_planar,
};
use super::super::ssim2_adjoint::{DcEntropyModel, measure_ac_bits_with_cost};
use super::super::ssim2_rdo::{Ssim2Ref, Ssim2Scratch};
use super::super::transform::TransformOutput;
use super::super::tuning_policy::Ssim2TuneKnobs;
use super::crop::{clone_acs, estimate_ac_meta_bits, estimate_cfl_bits, rebuild_entropy_models};
use crate::budget::{BudgetGuard, MemoryBudget};
use crate::error::{Error, Result};

/// Cached AC + DC entropy models kept synchronized with [`FrameState`].
pub(super) struct EntropyCache {
    pub(super) bcm: BlockCtxMap,
    pub(super) custom_orders: Option<Vec<Vec<Vec<u32>>>>,
    pub(super) used_orders: u32,
    pub(super) ans_cost: AnsCostTable,
    pub(super) dc_emp: DcEntropyModel,
}

impl EntropyCache {
    pub(super) fn rebuild(
        encoder: &VarDctEncoder,
        transform_out: &TransformOutput,
        ac_strategy: &AcStrategyMap,
        quant_field: &[u8],
        params: &DistanceParams,
        xsize_blocks: usize,
        ysize_blocks: usize,
        knobs: &Ssim2TuneKnobs,
    ) -> Result<Self> {
        let (bcm, custom_orders, used_orders, ans_cost, dc_emp) = rebuild_entropy_models(
            encoder,
            transform_out,
            ac_strategy,
            quant_field,
            params,
            xsize_blocks,
            ysize_blocks,
            knobs,
        )?;
        Ok(Self {
            bcm,
            custom_orders,
            used_orders,
            ans_cost,
            dc_emp,
        })
    }
}

pub(super) use super::super::transform::CompactQuantAc;

/// Complete rollback snapshot of the frame state at Mode 2 entry.
pub(super) struct FrameSnapshot {
    pub(super) params: DistanceParams,
    pub(super) quant_field: Vec<u8>,
    pub(super) cfl_map: CflMap,
    pub(super) ac_strategy: AcStrategyMap,
    pub(super) quant_dc: [Vec<Vec<i32>>; 3],
    pub(super) quant_ac: CompactQuantAc,
    pub(super) nzeros: [Vec<Vec<u8>>; 3],
    pub(super) raw_nzeros: [Vec<Vec<u16>>; 3],
    pub(super) float_dc: [Vec<f32>; 3],
    pub(super) epf_sharpness: Option<Vec<u8>>,
    pub(super) losses: Vec<f64>,
    pub(super) bits: f64,
    pub(super) decode_cost: f64,
}

/// Mutable frame decision state + synchronized entropy and perceptual caches.
pub(super) struct FrameState<'a> {
    pub(super) params: &'a mut DistanceParams,
    pub(super) quant_field: &'a mut Vec<u8>,
    pub(super) cfl_map: &'a mut CflMap,
    pub(super) ac_strategy: &'a mut AcStrategyMap,
    pub(super) transform_out: &'a mut TransformOutput,
    pub(super) epf_sharpness: &'a mut Option<Vec<u8>>,
    pub(super) cur_sharp: Vec<u8>,
    pub(super) entropy: Option<EntropyCache>,
    pub(super) cur_losses: Vec<f64>,
    pub(super) cur_bits: f64,
    pub(super) cur_decode_cost: f64,
    pub(super) combined_block_map: Vec<f32>,
    pub(super) active_dc_knobs: Ssim2TuneKnobs,
    pub(super) trellis_applied: bool,
}

impl<'a> FrameState<'a> {
    /// Take ownership of cached entropy models, lazily rebuilding if invalidated.
    pub(super) fn take_entropy(&mut self, ctx: &Mode2Context<'_>) -> Result<EntropyCache> {
        if let Some(e) = self.entropy.take() {
            Ok(e)
        } else {
            EntropyCache::rebuild(
                ctx.encoder,
                self.transform_out,
                self.ac_strategy,
                self.quant_field,
                self.params,
                ctx.xsize_blocks,
                ctx.ysize_blocks,
                &ctx.knobs,
            )
        }
    }

    /// Return updated entropy models into the cache.
    #[inline]
    pub(super) fn put_entropy(&mut self, cache: EntropyCache) {
        self.entropy = Some(cache);
    }

    /// Invalidate cached entropy models after mutating quantization/strategy.
    #[inline]
    #[allow(dead_code)]
    pub(super) fn invalidate_entropy(&mut self) {
        self.entropy = None;
    }

    /// Update `cur_decode_cost` from current `params`, `ac_strategy`, and `epf_sharpness`.
    pub(super) fn recompute_decode_cost(&mut self, ctx: &Mode2Context<'_>) {
        self.cur_decode_cost =
            ctx.estimate_decode_cost(self.params, self.ac_strategy, self.epf_sharpness.is_some());
    }

    /// Capture a full pre-Mode-2 snapshot for final monotonicity rollback.
    pub(super) fn snapshot(&self, ctx: &Mode2Context<'_>) -> FrameSnapshot {
        FrameSnapshot {
            params: self.params.clone(),
            quant_field: self.quant_field.clone(),
            cfl_map: self.cfl_map.clone(),
            ac_strategy: clone_acs(self.ac_strategy, ctx.xsize_blocks, ctx.ysize_blocks),
            quant_dc: self.transform_out.quant_dc.clone(),
            quant_ac: CompactQuantAc::from_quant_ac(&self.transform_out.quant_ac),
            nzeros: self.transform_out.nzeros.clone(),
            raw_nzeros: self.transform_out.raw_nzeros.clone(),
            float_dc: self.transform_out.float_dc.clone(),
            epf_sharpness: self.epf_sharpness.clone(),
            losses: self.cur_losses.clone(),
            bits: self.cur_bits,
            decode_cost: self.cur_decode_cost,
        }
    }

    /// Restore a previously captured [`FrameSnapshot`].
    pub(super) fn restore(&mut self, snap: FrameSnapshot) {
        *self.params = snap.params;
        *self.quant_field = snap.quant_field;
        *self.cfl_map = snap.cfl_map;
        *self.ac_strategy = snap.ac_strategy;
        self.transform_out.quant_dc = snap.quant_dc;
        snap.quant_ac.restore_into(&mut self.transform_out.quant_ac);
        self.transform_out.nzeros = snap.nzeros;
        self.transform_out.raw_nzeros = snap.raw_nzeros;
        self.transform_out.float_dc = snap.float_dc;
        *self.epf_sharpness = snap.epf_sharpness;
        self.cur_losses = snap.losses;
        self.cur_bits = snap.bits;
        self.cur_decode_cost = snap.decode_cost;
    }
}

/// Immutable frame inputs, lazily allocated reconstruction/SSIM2 scratch, and runtime budget tracker.
pub(super) struct Mode2Context<'a> {
    pub(super) encoder: &'a VarDctEncoder,
    pub(super) retained_layout: Option<&'a super::super::ac_strategy_rd::retained::Plan>,
    pub(super) linear_rgb: &'a [f32],
    pub(super) xyb_x: &'a [f32],
    pub(super) xyb_y: &'a [f32],
    pub(super) xyb_b: &'a [f32],
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) padded_width: usize,
    pub(super) padded_height: usize,
    pub(super) xsize_blocks: usize,
    pub(super) ysize_blocks: usize,
    pub(super) num_blocks: usize,
    pub(super) padded_n: usize,
    pub(super) n_vis: usize,
    pub(super) patches_data: Option<&'a super::super::patches::PatchesData>,
    pub(super) splines_data: Option<&'a super::super::splines::SplinesData>,
    pub(super) overlay_xyb: Option<[Vec<f32>; 3]>,
    pub(super) ssim2_global_lambda: f64,
    pub(super) knobs: Ssim2TuneKnobs,
    pub(super) constraints: DecodeConstraints,
    pub(super) trace: bool,
    pub(super) stop: Option<&'a dyn enough::Stop>,
    pub(super) budget: BudgetTracker,
    pub(super) ssim2_ref: Option<Ssim2Ref>,
    pub(super) ssim2_scratch: Option<Ssim2Scratch>,
    pub(super) recon_r: Vec<f32>,
    pub(super) recon_g: Vec<f32>,
    pub(super) recon_b: Vec<f32>,
    pub(super) ssim2_block_map: Vec<f32>,
    pub(super) ssim2_block_h: Vec<f32>,
    pub(super) need_s2_scalar: bool,
    pub(super) need_s2_map: bool,
}

/// A filter-only race over fixed coefficients, quantizers, and block layout.
pub(super) struct EpfTrials<'a> {
    params: DistanceParams,
    quant_field: &'a [u8],
    cfl: &'a CflMap,
    ac_strategy: &'a AcStrategyMap,
    transform: &'a TransformOutput,
    before_epf: Option<([Vec<f32>; 3], BudgetGuard)>,
    native_scores: Vec<NativeEpfScore>,
}

struct NativeEpfScore {
    iters: u32,
    sigma_bits: [u32; 4],
    sharpness: Vec<u8>,
    losses: Vec<f64>,
}

fn effective_epf_sigma_bits(iters: u32, sigma: Option<epf::EpfSigmaParams>) -> [u32; 4] {
    let [quant, pass0, pass2, border] = sigma.unwrap_or_default().to_array().map(f32::to_bits);
    if iters == 0 {
        [0; 4]
    } else {
        [
            quant,
            if iters >= 3 { pass0 } else { 0 },
            if iters >= 2 { pass2 } else { 0 },
            border,
        ]
    }
}

impl<'a> EpfTrials<'a> {
    pub(super) fn new(
        ctx: &Mode2Context<'_>,
        params: &DistanceParams,
        quant_field: &'a [u8],
        cfl: &'a CflMap,
        ac_strategy: &'a AcStrategyMap,
        transform: &'a TransformOutput,
        max_working_bytes: Option<u64>,
    ) -> Self {
        let budget = ctx.encoder.budget.as_ref();
        let bytes = (ctx.padded_n as u64).saturating_mul(3 * size_of::<f32>() as u64);
        let used = budget.map_or(0, |b| b.used());
        let before_epf = if max_working_bytes.is_none_or(|cap| used.saturating_add(bytes) <= cap) {
            MemoryBudget::reserve_opt(budget, bytes).ok().map(|guard| {
                (
                    ctx.reconstruct_before_epf(params, quant_field, cfl, ac_strategy, transform),
                    guard,
                )
            })
        } else {
            None
        };
        Self {
            params: params.clone(),
            quant_field,
            cfl,
            ac_strategy,
            transform,
            before_epf,
            native_scores: Vec::new(),
        }
    }

    /// Each trial changes only EPF parameters. Rate modeling for the fixed
    /// coefficients is shared by the race, and the pass prices filter metadata.
    pub(super) fn score(
        &mut self,
        ctx: &mut Mode2Context<'_>,
        obj: &mut IqaObjective,
        iters: u32,
        sigma: Option<epf::EpfSigmaParams>,
        sharp: &[u8],
    ) -> Result<Vec<f64>> {
        // Keep callback order and repeat evaluations for caller-supplied metrics.
        let native = obj.terms.is_empty();
        let sigma_bits = effective_epf_sigma_bits(iters, sigma);
        if native
            && let Some(cached) = self.native_scores.iter().find(|trial| {
                trial.iters == iters
                    && trial.sigma_bits == sigma_bits
                    && (iters == 0 || trial.sharpness == sharp)
            })
        {
            ctx.budget.record_full_eval(ctx.n_vis, None);
            return Ok(cached.losses.clone());
        }
        let t0 = std::time::Instant::now();
        self.params.epf_iters = iters;
        self.params.epf_sigma = sigma;
        let prepared = match &self.before_epf {
            Some((planes, _)) => ctx.prepare_cached_epf_pixels(
                planes,
                &self.params,
                self.quant_field,
                self.ac_strategy,
                sharp,
            ),
            None => ctx.prepare_metric_pixels(
                self.reconstruct(ctx),
                &self.params,
                self.quant_field,
                self.ac_strategy,
                sharp,
            ),
        };
        match prepared {
            Ok(()) => {}
            Err(Error::AllocationLimit { .. }) if self.before_epf.is_some() => {
                // Give the filter its original allocation headroom. No metric
                // has been called yet, so replaying the filter is safe.
                self.before_epf = None;
                let planes = self.reconstruct(ctx);
                ctx.prepare_metric_pixels(
                    planes,
                    &self.params,
                    self.quant_field,
                    self.ac_strategy,
                    sharp,
                )?;
            }
            Err(error) => return Err(error),
        }
        let losses = ctx.score_metric_pixels(obj, false, &mut [])?;
        ctx.budget
            .record_full_eval(ctx.n_vis, Some(t0.elapsed().as_secs_f64() * 1000.0));
        if native {
            self.native_scores.push(NativeEpfScore {
                iters,
                sigma_bits,
                sharpness: sharp.to_vec(),
                losses: losses.clone(),
            });
        }
        Ok(losses)
    }

    fn reconstruct(&self, ctx: &Mode2Context<'_>) -> [Vec<f32>; 3] {
        ctx.reconstruct_before_epf(
            &self.params,
            self.quant_field,
            self.cfl,
            self.ac_strategy,
            self.transform,
        )
    }
}

impl<'a> Mode2Context<'a> {
    pub(super) fn can_score_ssim2_region(
        &self,
        objective: &IqaObjective,
        reference: &Ssim2Ref,
    ) -> bool {
        objective.terms.is_empty()
            && self.overlay_xyb.is_none()
            && !reference.psy_cfg.is_frame_active()
    }

    /// Ensure full-frame planar reconstruction scratch (`recon_r/g/b`) is allocated.
    pub(super) fn ensure_recon_rgb(&mut self) {
        if self.recon_r.len() < self.padded_n {
            self.recon_r.resize(self.padded_n, 0.0);
        }
        if self.recon_g.len() < self.padded_n {
            self.recon_g.resize(self.padded_n, 0.0);
        }
        if self.recon_b.len() < self.padded_n {
            self.recon_b.resize(self.padded_n, 0.0);
        }
    }

    /// Release large transient full-frame scratch (`ssim2_scratch` + `recon_r/g/b`, ~605 MiB at 12 MP)
    /// before entering peak-memory passes such as `pass_adjoint_polish`. Lazily reallocated on demand.
    pub(super) fn release_transient_scratch(&mut self) {
        self.ssim2_scratch = None;
        self.recon_r = Vec::new();
        self.recon_g = Vec::new();
        self.recon_b = Vec::new();
    }
    /// Estimate relative decode time per pixel for a candidate frame configuration.
    pub(super) fn estimate_decode_cost(
        &self,
        p: &DistanceParams,
        acs: &AcStrategyMap,
        adaptive_epf: bool,
    ) -> f64 {
        let (d128_frac, sub8_frac) =
            DecodeCostModel::strategy_area_fractions(acs, self.xsize_blocks, self.ysize_blocks);
        DecodeCostModel::estimate_relative_cost(
            p.epf_iters,
            adaptive_epf,
            self.encoder.enable_gaborish,
            self.patches_data.is_some(),
            d128_frac,
            sub8_frac,
        )
    }

    /// Full-frame exact reconstruction → multi-IQA losses + exact frame bits,
    /// recording both deterministic work units and wall-clock time into [`Self::budget`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_full(
        &mut self,
        obj: &mut IqaObjective,
        p: &DistanceParams,
        qf: &[u8],
        cfl: &CflMap,
        acs: &AcStrategyMap,
        tout: &TransformOutput,
        sharp: &[u8],
        bcm: &BlockCtxMap,
        co: Option<&[Vec<Vec<u32>>]>,
        uo: u32,
        ac: &AnsCostTable,
        dc_m: &DcEntropyModel,
        want_map: bool,
        out_map: &mut [f32],
    ) -> Result<(Vec<f64>, f64)> {
        let t0 = std::time::Instant::now();
        let losses = self.score_frame(obj, p, qf, cfl, acs, tout, sharp, want_map, out_map)?;

        let ac_bits = measure_ac_bits_with_cost(
            &tout.quant_ac,
            &tout.nzeros,
            &tout.raw_nzeros,
            acs,
            qf,
            self.xsize_blocks,
            self.ysize_blocks,
            bcm,
            co,
            uo,
            ac,
        );
        let dc_bits =
            dc_m.total_bits_ma_calibrated(&tout.quant_dc, self.xsize_blocks, self.ysize_blocks);
        let meta_bits = estimate_ac_meta_bits(acs, qf, self.xsize_blocks, self.ysize_blocks);
        let cfl_bits = estimate_cfl_bits(cfl);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.budget.record_full_eval(self.n_vis, Some(elapsed_ms));
        Ok((losses, ac_bits + dc_bits + meta_bits + cfl_bits))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn score_frame(
        &mut self,
        obj: &mut IqaObjective,
        p: &DistanceParams,
        qf: &[u8],
        cfl: &CflMap,
        acs: &AcStrategyMap,
        tout: &TransformOutput,
        sharp: &[u8],
        want_map: bool,
        out_map: &mut [f32],
    ) -> Result<Vec<f64>> {
        let planes = self.reconstruct_before_epf(p, qf, cfl, acs, tout);
        self.prepare_metric_pixels(planes, p, qf, acs, sharp)?;
        self.score_metric_pixels(obj, want_map, out_map)
    }

    /// Render the incumbent to the same normalized RGB used by every frame oracle.
    pub(super) fn render_metric_frame(&self, state: &FrameState<'_>) -> Result<[Vec<f32>; 3]> {
        self.metric_frame_from_unfiltered(state, self.unfiltered_frame(state))
    }

    pub(super) fn unfiltered_frame(&self, state: &FrameState<'_>) -> [Vec<f32>; 3] {
        self.reconstruct_unfiltered(
            state.params,
            state.quant_field,
            state.cfl_map,
            state.ac_strategy,
            state.transform_out,
        )
    }

    pub(super) fn metric_frame_from_unfiltered(
        &self,
        state: &FrameState<'_>,
        planes: [Vec<f32>; 3],
    ) -> Result<[Vec<f32>; 3]> {
        self.normalize_metric_frame(state, state.quant_field, planes)
    }

    pub(super) fn render_metric_frame_with_levels(
        &self,
        state: &FrameState<'_>,
        qf: &[u8],
        transform: &TransformOutput,
    ) -> Result<[Vec<f32>; 3]> {
        let planes = self.reconstruct_unfiltered(
            state.params,
            qf,
            state.cfl_map,
            state.ac_strategy,
            transform,
        );
        self.normalize_metric_frame(state, qf, planes)
    }

    fn normalize_metric_frame(
        &self,
        state: &FrameState<'_>,
        qf: &[u8],
        mut planes: [Vec<f32>; 3],
    ) -> Result<[Vec<f32>; 3]> {
        self.filter_gaborish(&mut planes);
        self.filter_xyb(
            &mut planes,
            state.params,
            qf,
            state.ac_strategy,
            &state.cur_sharp,
        )?;
        convert_xyb_in_place(&mut planes);
        let [r, g, b] = &mut planes;
        normalize_metric_rgb(
            [r, g, b],
            self.width,
            self.height,
            self.padded_width,
            self.encoder.intensity_target,
        );
        Ok(planes)
    }

    fn reconstruct_before_epf(
        &self,
        p: &DistanceParams,
        qf: &[u8],
        cfl: &CflMap,
        acs: &AcStrategyMap,
        tout: &TransformOutput,
    ) -> [Vec<f32>; 3] {
        let mut planes = self.reconstruct_unfiltered(p, qf, cfl, acs, tout);
        self.filter_gaborish(&mut planes);
        planes
    }

    fn reconstruct_unfiltered(
        &self,
        p: &DistanceParams,
        qf: &[u8],
        cfl: &CflMap,
        acs: &AcStrategyMap,
        tout: &TransformOutput,
    ) -> [Vec<f32>; 3] {
        let dc_smooth =
            p.dc_adaptive_smoothing(self.encoder.resolved_improvements.dc_adaptive_smoothing);
        reconstruct_xyb(
            &tout.quant_dc,
            &tout.quant_ac,
            p,
            qf,
            cfl,
            acs,
            self.xsize_blocks,
            self.ysize_blocks,
            dc_smooth,
            self.encoder.profile.quant_weights_libjxl,
            self.encoder.profile.dct_pass_order_libjxl,
        )
    }

    fn filter_gaborish(&self, planes: &mut [Vec<f32>; 3]) {
        if self.encoder.enable_gaborish {
            gab_smooth_visible(
                planes,
                self.padded_width,
                self.padded_height,
                self.width,
                self.height,
            );
        }
    }

    fn prepare_metric_pixels(
        &mut self,
        mut planes: [Vec<f32>; 3],
        p: &DistanceParams,
        qf: &[u8],
        acs: &AcStrategyMap,
        sharp: &[u8],
    ) -> Result<()> {
        self.filter_xyb(&mut planes, p, qf, acs, sharp)?;
        self.ensure_recon_rgb();
        xyb_to_linear_rgb_planar(
            &planes[0],
            &planes[1],
            &planes[2],
            &mut self.recon_r,
            &mut self.recon_g,
            &mut self.recon_b,
            self.padded_n,
        );
        self.normalize_metric_pixels();
        Ok(())
    }

    fn prepare_cached_epf_pixels(
        &mut self,
        before_epf: &[Vec<f32>; 3],
        p: &DistanceParams,
        qf: &[u8],
        acs: &AcStrategyMap,
        sharp: &[u8],
    ) -> Result<()> {
        // Lend the RGB buffers to the filter and convert the result back in
        // place. This keeps the cached source from adding a third frame-sized
        // set of planes while EPF and its scratch are live.
        let mut planes = [
            core::mem::take(&mut self.recon_r),
            core::mem::take(&mut self.recon_g),
            core::mem::take(&mut self.recon_b),
        ];
        for (work, source) in planes.iter_mut().zip(before_epf) {
            work.clone_from(source);
        }
        let result = self.filter_xyb(&mut planes, p, qf, acs, sharp);
        if result.is_ok() {
            convert_xyb_in_place(&mut planes);
        }
        [self.recon_r, self.recon_g, self.recon_b] = planes;
        result?;
        self.normalize_metric_pixels();
        Ok(())
    }

    fn filter_xyb(
        &self,
        planes: &mut [Vec<f32>; 3],
        p: &DistanceParams,
        qf: &[u8],
        acs: &AcStrategyMap,
        sharp: &[u8],
    ) -> Result<()> {
        if p.epf_iters > 0 {
            epf::apply_epf_with_sigma(
                planes,
                qf,
                sharp,
                p.scale,
                p.epf_iters,
                self.xsize_blocks,
                self.ysize_blocks,
                self.padded_width,
                self.padded_height,
                acs,
                (self.width, self.height),
                self.encoder.budget.as_ref(),
                p.epf_sigma,
            )?;
        }
        if let Some(pd) = self.patches_data {
            super::super::patches::add_patches(
                planes,
                self.padded_width,
                pd,
                self.encoder.distance,
            );
        }
        if let Some(sd) = self.splines_data {
            super::super::splines::add_splines(
                planes,
                self.padded_width,
                self.width,
                self.height,
                sd,
            );
        }
        Ok(())
    }

    fn normalize_metric_pixels(&mut self) {
        normalize_metric_rgb(
            [&mut self.recon_r, &mut self.recon_g, &mut self.recon_b],
            self.width,
            self.height,
            self.padded_width,
            self.encoder.intensity_target,
        );
    }

    fn score_metric_pixels(
        &mut self,
        obj: &mut IqaObjective,
        want_map: bool,
        out_map: &mut [f32],
    ) -> Result<Vec<f64>> {
        // If external oracle references were shed under a tight `MemoryBudget`, lazily re-prepare
        // them while preserving calibrated slopes, dropping the temporary planar buffer right away.
        if !obj.terms.is_empty() && obj.prepared_dims != (self.width, self.height) {
            let _ref_guard = MemoryBudget::reserve_opt(
                self.encoder.budget.as_ref(),
                (self.n_vis as u64).saturating_mul(12),
            )?;
            let mut tmp_r = crate::budget::vec_f32_zeroed_fallible(true, self.n_vis)?;
            let mut tmp_g = crate::budget::vec_f32_zeroed_fallible(true, self.n_vis)?;
            let mut tmp_b = crate::budget::vec_f32_zeroed_fallible(true, self.n_vis)?;
            for i in 0..self.n_vis {
                tmp_r[i] = self.linear_rgb[i * 3];
                tmp_g[i] = self.linear_rgb[i * 3 + 1];
                tmp_b[i] = self.linear_rgb[i * 3 + 2];
            }
            obj.prepare_reference_if_needed([&tmp_r, &tmp_g, &tmp_b], self.width, self.height);
        }

        let ssim2_loss = if let Some(ref sref) = self.ssim2_ref {
            if want_map && self.need_s2_map {
                let s2_sc = self
                    .ssim2_scratch
                    .get_or_insert_with(|| Ssim2Scratch::new(self.width, self.height));
                let (s2, _) = sref.compare_and_block_grad(
                    &self.recon_r,
                    &self.recon_g,
                    &self.recon_b,
                    self.padded_width,
                    self.xsize_blocks,
                    self.ysize_blocks,
                    1.0,
                    1.0,
                    &[],
                    &[],
                    &mut self.ssim2_block_map,
                    &mut self.ssim2_block_h,
                    s2_sc,
                );
                (100.0 - s2).max(0.0)
            } else if self.need_s2_scalar {
                let s2_sc = self
                    .ssim2_scratch
                    .get_or_insert_with(|| Ssim2Scratch::new(self.width, self.height));
                let (s2, _) = sref.compare_and_block_grad(
                    &self.recon_r,
                    &self.recon_g,
                    &self.recon_b,
                    self.padded_width,
                    self.xsize_blocks,
                    self.ysize_blocks,
                    1.0,
                    1.0,
                    &[],
                    &[],
                    &mut [],
                    &mut [],
                    s2_sc,
                );
                (100.0 - s2).max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let scores = if want_map {
            let s2m: &[f32] = if self.need_s2_map {
                &self.ssim2_block_map
            } else {
                &[]
            };
            obj.score_all_and_map(
                ssim2_loss,
                s2m,
                [&self.recon_r, &self.recon_g, &self.recon_b],
                self.padded_width,
                self.width,
                self.height,
                self.xsize_blocks,
                self.ysize_blocks,
                out_map,
            )
        } else {
            obj.score_all(
                ssim2_loss,
                [&self.recon_r, &self.recon_g, &self.recon_b],
                self.padded_width,
                self.width,
                self.height,
            )
        };
        Ok(scores)
    }
}

fn convert_xyb_in_place(planes: &mut [Vec<f32>; 3]) {
    // A multiple of the planar SIMD width keeps the original scalar tail in
    // the last chunk only.
    const CHUNK: usize = 512;
    let mut scratch = [[0.0f32; CHUNK]; 3];
    let [x, y, b] = planes;
    let [r, g, blue] = &mut scratch;
    for ((x, y), b) in x
        .chunks_mut(CHUNK)
        .zip(y.chunks_mut(CHUNK))
        .zip(b.chunks_mut(CHUNK))
    {
        let n = x.len();
        xyb_to_linear_rgb_planar(x, y, b, r, g, blue, n);
        x.copy_from_slice(&r[..n]);
        y.copy_from_slice(&g[..n]);
        b.copy_from_slice(&blue[..n]);
    }
}
