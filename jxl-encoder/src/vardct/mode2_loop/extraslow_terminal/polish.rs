// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::AdaptiveExchange;
use super::group_judge::active_display_preset;
#[cfg(feature = "psy-loop")]
use super::group_judge::region_to_patch;
use super::group_judge::{ActiveGroupVeto, ActiveVeto, GroupJudge, LocalRanker};
use super::polish_reconstruction::{InverseScratch, to_linear, to_linear_in_place};
use super::{ACCEPT, AcCoding, AnsCostTable, Block, FrameState, GroupRect, Mode2Context};
use super::{GROUP_DIM_IN_BLOCKS, Move, PolishJudge, Rect, Region, group_trellis};
use crate::api::ProgressiveMode;
use crate::budget::{BudgetGuard, MemoryBudget};
use crate::error::{Error, Result, check_stop};
use crate::vardct::ac_trellis::extraslow::{Owner, Quantizer};
use crate::vardct::ac_trellis::{AcTrellis, gather_coefficients};
use crate::vardct::bitstream::{ProgressivePassConfig, tokenize_ac_group_observed};
use crate::vardct::common::DCT_BLOCK_SIZE;
use crate::vardct::transform::TransformOutput;
use fast_ssim2::incremental::{
    EvalScratch, IncrementalRef, IncrementalState, LinearPlanes as SsimPlanes, Rect as SsimRect,
};

pub(in crate::vardct::mode2_loop) type PreparedReference = IncrementalRef;

type Planes = [Vec<f32>; 3];

pub(in crate::vardct::mode2_loop) fn invalid(error: fast_ssim2::Ssimulacra2Error) -> Error {
    Error::InvalidInput(format!("ExtraSlow SSIMULACRA2 polish: {error}"))
}

pub(in crate::vardct::mode2_loop) fn image(region: Region<'_>) -> Result<SsimPlanes<'_>> {
    SsimPlanes::new(
        region.pixels,
        region.rect.width(),
        region.rect.height(),
        region.stride,
    )
    .map_err(invalid)
}

fn region(planes: &Planes, rect: Rect) -> Region<'_> {
    Region {
        pixels: planes.each_ref().map(Vec::as_slice),
        stride: rect.width(),
        rect,
    }
}

pub(in crate::vardct::mode2_loop) fn probe_reference(
    ctx: &Mode2Context<'_>,
) -> Result<PreparedReference> {
    check_stop(ctx.stop)?;
    let _memory = MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), ctx.n_vis as u64 * 24)?;
    let rect = Rect::full(ctx.width, ctx.height);
    let source = linear_window_with_overlay(
        [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
        ctx.padded_width,
        rect,
        None,
        ctx.overlay_xyb.as_ref().map(|ov| (ov, ctx.padded_width)),
    )?;
    check_stop(ctx.stop)?;
    PreparedReference::new(image(region(&source, rect))?).map_err(invalid)
}

fn dc_error(ctx: &Mode2Context<'_>, state: &FrameState<'_>) -> Result<Planes> {
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let len = xb * yb;
    let mut dc = [
        crate::budget::vec_f32_zeroed_fallible(true, len)?,
        crate::budget::vec_f32_zeroed_fallible(true, len)?,
        crate::budget::vec_f32_zeroed_fallible(true, len)?,
    ];
    let params = &*state.params;
    let precision = (1u32 << params.extra_dc_precision) as f32;
    let steps = params
        .inv_dc_quant
        .map(|q| (q * params.scale_dc * precision).recip());
    let cfl = params.dc_cfl_factors();
    let qdc = &state.transform_out.quant_dc;
    let source = [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b];
    if yb >= 32 && crate::parallel::effective_threads() > 1 {
        const STRIP: usize = 16;
        let strips = yb.div_ceil(STRIP);
        let parts = crate::parallel::parallel_map(strips, |s| {
            let by0 = s * STRIP;
            let by1 = (by0 + STRIP).min(yb);
            let count = (by1 - by0) * xb;
            let mut out = [
                vec![0.0f32; count],
                vec![0.0f32; count],
                vec![0.0f32; count],
            ];
            for (local, by) in (by0..by1).enumerate() {
                check_stop(ctx.stop)?;
                let rows = by * 8..((by + 1) * 8).min(ctx.height);
                for bx in 0..xb {
                    let cols = bx * 8..((bx + 1) * 8).min(ctx.width);
                    let denom = (rows.len() * cols.len()) as f32;
                    let qy = qdc[1][by][bx] as f32;
                    for c in 0..3 {
                        let sum: f32 = rows
                            .clone()
                            .map(|y| {
                                let base = y * ctx.padded_width;
                                source[c][base + cols.start..base + cols.end]
                                    .iter()
                                    .sum::<f32>()
                            })
                            .sum();
                        let q = qdc[c][by][bx] as f32;
                        let decoded = if c == 1 {
                            q * steps[c]
                        } else {
                            qy.mul_add(cfl[c], q) * steps[c]
                        };
                        out[c][local * xb + bx] = decoded - sum / denom;
                    }
                }
            }
            Ok::<_, Error>((by0, out))
        });
        for part in parts {
            let (by0, out) = part?;
            let off = by0 * xb;
            for c in 0..3 {
                dc[c][off..off + out[c].len()].copy_from_slice(&out[c]);
            }
        }
        return Ok(dc);
    }
    for c in 0..3 {
        for by in 0..yb {
            check_stop(ctx.stop)?;
            let rows = by * 8..((by + 1) * 8).min(ctx.height);
            for bx in 0..xb {
                let cols = bx * 8..((bx + 1) * 8).min(ctx.width);
                let sum: f32 = rows
                    .clone()
                    .map(|y| {
                        let base = y * ctx.padded_width;
                        source[c][base + cols.start..base + cols.end]
                            .iter()
                            .sum::<f32>()
                    })
                    .sum();
                let q = qdc[c][by][bx] as f32;
                let decoded = if c == 1 {
                    q * steps[c]
                } else {
                    (qdc[1][by][bx] as f32).mul_add(cfl[c], q) * steps[c]
                };
                dc[c][by * xb + bx] = decoded - sum / (rows.len() * cols.len()) as f32;
            }
        }
    }
    Ok(dc)
}

#[derive(Clone, Copy)]
pub(in crate::vardct::mode2_loop) struct Slopes {
    primary: f32,
    veto: Option<f32>,
}

impl Slopes {
    pub(in crate::vardct::mode2_loop) const fn new(primary: f32, veto: Option<f32>) -> Self {
        Self { primary, veto }
    }

    pub(super) fn weights(self, settled_bits: f32) -> Option<(f32, Option<f32>)> {
        let weight = |slope| slope * 100.0 / settled_bits;
        (settled_bits.is_finite() && settled_bits > 0.0)
            .then(|| (weight(self.primary), self.veto.map(weight)))
    }
}

pub(super) struct GroupCapture {
    pixels: Planes,
    rect: Rect,
    _memory: BudgetGuard,
}

impl GroupCapture {
    fn record(&mut self, source: &Planes, rect: Rect) {
        let width = self.rect.width();
        let x = rect.x0 - self.rect.x0;
        let y = rect.y0 - self.rect.y0;
        for (c, plane) in self.pixels.iter_mut().enumerate() {
            for (dy, src) in source[c].chunks_exact(rect.width()).enumerate() {
                let at = (y + dy) * width + x;
                plane[at..][..src.len()].copy_from_slice(src);
            }
        }
    }
}

pub(super) struct CrossFrame {
    xyb: Planes,
    dc: Planes,
    dc_width: usize,
    _memory: BudgetGuard,
}

pub(super) struct WindowBuffers {
    source: Planes,
    primary: Planes,
    corrected: Planes,
    w: usize,
    h: usize,
}

impl WindowBuffers {
    #[cfg(feature = "psy-loop")]
    pub(super) fn source_region(&self) -> Region<'_> {
        region(&self.source, Rect::full(self.w, self.h))
    }
}

impl CrossFrame {
    pub(super) fn new(
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        coding: AcCoding<'_>,
        prices: &AnsCostTable,
    ) -> Result<Self> {
        let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
        let _memory = MemoryBudget::reserve_opt(
            ctx.encoder.budget.as_ref(),
            (2 * ctx.n_vis + xb * yb) as u64 * 12,
        )?;
        let dc = dc_error(ctx, state)?;
        let xyb = capture(
            ctx,
            state,
            coding,
            prices,
            state.quant_field,
            state.transform_out,
        )?;
        Ok(Self {
            xyb,
            dc,
            dc_width: xb,
            _memory,
        })
    }

    pub(super) fn capture_group(
        &self,
        ctx: &Mode2Context<'_>,
        group: GroupRect,
    ) -> Result<GroupCapture> {
        let rect = visible_rect(group, ctx);
        let area = rect.width() * rect.height();
        let _memory = MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), area as u64 * 12)?;
        let mut pixels = Planes::default();
        for (c, plane) in pixels.iter_mut().enumerate() {
            *plane = crate::budget::vec_with_capacity_fallible(true, area)?;
            for y in rect.y0..rect.y1 {
                plane.extend_from_slice(&self.xyb[c][y * ctx.width + rect.x0..][..rect.width()]);
            }
        }
        Ok(GroupCapture {
            pixels,
            rect,
            _memory,
        })
    }

    pub(super) fn into_ac_capture(
        mut self,
        groups: impl Iterator<Item = GroupCapture>,
        width: usize,
        rates: [f32; 2],
    ) -> super::super::dc_spatial::source::AcCapture {
        for group in groups {
            region(&group.pixels, group.rect).copy_into(&mut self.xyb, width);
        }
        super::super::dc_spatial::source::AcCapture {
            pixels: self.xyb,
            rates,
            _memory: self._memory,
        }
    }

    pub(super) fn prepare_window(
        &self,
        ctx: &Mode2Context<'_>,
        window: Rect,
    ) -> Result<WindowBuffers> {
        let w = window.width();
        let h = window.height();
        check_stop(ctx.stop)?;
        let source = linear_window_with_overlay(
            [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
            ctx.padded_width,
            window,
            None,
            ctx.overlay_xyb.as_ref().map(|ov| (ov, ctx.padded_width)),
        )?;
        let primary = linear_window(
            self.xyb.each_ref().map(Vec::as_slice),
            ctx.width,
            window,
            None,
        )?;
        let corrected = linear_window(
            self.xyb.each_ref().map(Vec::as_slice),
            ctx.width,
            window,
            Some((&self.dc, self.dc_width)),
        )?;
        check_stop(ctx.stop)?;
        Ok(WindowBuffers {
            source,
            primary,
            corrected,
            w,
            h,
        })
    }

    pub(super) fn group_from_window<'a>(
        &'a self,
        ctx: &Mode2Context<'_>,
        window: Rect,
        bufs: &WindowBuffers,
        lambda: f32,
        veto_lambda: Option<f32>,
        area_budget: bool,
        #[cfg(feature = "psy-loop")] prepared_ranker: Option<
            &'a (dyn crate::loop_metric::ErasedPreparedGroup + Send),
        >,
        #[cfg(feature = "psy-loop")] prepared_veto: Option<
            &'a (dyn crate::loop_metric::ErasedPreparedGroup + Send),
        >,
    ) -> Result<CrossJudge<'a>> {
        let w = bufs.w;
        let h = bufs.h;
        let local = Rect::full(w, h);
        let share = ctx.n_vis as f32 / (w * h) as f32;

        #[cfg(feature = "psy-loop")]
        let ranker = if let Some(prepared) = prepared_ranker {
            ActiveCrossRanker::Custom(prepared.make_ranker(
                region_to_patch(region(&bufs.primary, local)),
                lambda * share,
                ctx.stop,
            )?)
        } else {
            let reference =
                PreparedReference::new(image(region(&bufs.source, local))?).map_err(invalid)?;
            let state = reference
                .incremental(image(region(&bufs.primary, local))?)
                .map_err(invalid)?;
            ActiveCrossRanker::Native(CrossRanker {
                metric: CrossSsim2::from_state(state, w, h),
                rate_weight: lambda * share,
            })
        };
        #[cfg(not(feature = "psy-loop"))]
        let ranker = {
            let reference =
                PreparedReference::new(image(region(&bufs.source, local))?).map_err(invalid)?;
            let state = reference
                .incremental(image(region(&bufs.primary, local))?)
                .map_err(invalid)?;
            ActiveCrossRanker::Native(CrossRanker {
                metric: CrossSsim2::from_state(state, w, h),
                rate_weight: lambda * share,
            })
        };

        let metric_policy =
            crate::vardct::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive().metric;
        #[cfg(feature = "psy-loop")]
        let veto = match &ctx.encoder.rdo_veto {
            crate::loop_metric::RdoVetoPolicy::Disabled => None,
            crate::loop_metric::RdoVetoPolicy::Custom(judge) => {
                let veto_scale = judge.veto_scale();
                if veto_scale > 0.0 {
                    match (veto_lambda, prepared_veto) {
                        (Some(v), Some(prepared)) => {
                            Some(ActiveGroupVeto::Custom(prepared.make_veto(
                                region_to_patch(region(&bufs.corrected, local)),
                                Some((v / veto_scale) * share),
                                ctx.stop,
                            )?))
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            }
            crate::loop_metric::RdoVetoPolicy::Default => {
                let veto_scale = metric_policy.veto_scale();
                if metric_policy.cvvdp_veto && veto_scale > 0.0 {
                    veto_lambda
                        .map(|v| {
                            ActiveVeto::new_planar(
                                region(&bufs.source, local),
                                region(&bufs.corrected, local),
                                Some((v / veto_scale) * share),
                            )
                            .map(ActiveGroupVeto::Native)
                        })
                        .transpose()?
                } else {
                    None
                }
            }
        };
        #[cfg(not(feature = "psy-loop"))]
        let veto = {
            let veto_scale = metric_policy.veto_scale();
            if metric_policy.cvvdp_veto && veto_scale > 0.0 {
                veto_lambda
                    .map(|v| {
                        ActiveVeto::new_planar(
                            region(&bufs.source, local),
                            region(&bufs.corrected, local),
                            Some((v / veto_scale) * share),
                        )
                        .map(ActiveGroupVeto::Native)
                    })
                    .transpose()?
            } else {
                None
            }
        };

        Ok(CrossJudge {
            source: self,
            metrics: GroupJudge::new(window, ranker, veto),
            xyb: Default::default(),
            linear: Default::default(),
            corrected: Default::default(),
            correction_row: Default::default(),
            preview: Default::default(),
            capture: None,
            inverse: InverseScratch::default(),
            owner_rect: Rect::full(0, 0),
            area_budget,
            step: None,
            may_have_negative_zero: [true; 3],
        })
    }
}

fn cv_error(error: cvvdp::Error) -> Error {
    Error::InvalidInput(format!("ExtraSlow CVVDP polish: {error}"))
}

fn cv_image(pixels: &Planes, rect: Rect) -> Result<cvvdp::incremental::LinearPlanes<'_>> {
    cvvdp::incremental::LinearPlanes::new(
        pixels.each_ref().map(Vec::as_slice),
        rect.width(),
        rect.height(),
        rect.width(),
    )
    .map_err(cv_error)
}

#[allow(clippy::large_enum_variant)]
enum ProbeBackend {
    Cvvdp {
        cv: cvvdp::incremental::IncrementalRef,
        workspace: cvvdp::incremental::FrameWorkspace,
    },
}

/// Reusable secondary-metric probe (CVVDP or lightweight Zensim-B) for scoring
/// already-captured XYB shift frames inside `spatial_qf::marginals::nominate_adaptive`,
/// eliminating a duplicate three-frame quantization + capture + SSIMULACRA2 pass.
pub(in crate::vardct::mode2_loop) struct CvProbe {
    dc: Planes,
    backend: ProbeBackend,
    rect: Rect,
    pitch: usize,
    _memory: BudgetGuard,
}

impl CvProbe {
    pub(in crate::vardct::mode2_loop) fn new(
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
    ) -> Result<Self> {
        let budget = ctx.encoder.budget.as_ref();
        let bytes_per_px = 96;
        let _memory = MemoryBudget::reserve_opt(budget, (ctx.n_vis as u64) * bytes_per_px)?;
        let rect = Rect::full(ctx.width, ctx.height);
        let dc = dc_error(ctx, state)?;
        check_stop(ctx.stop)?;
        let source = linear_window_with_overlay(
            [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
            ctx.padded_width,
            rect,
            None,
            ctx.overlay_xyb.as_ref().map(|ov| (ov, ctx.padded_width)),
        )?;
        check_stop(ctx.stop)?;
        let cv = cvvdp::incremental::IncrementalRef::from_preset(
            active_display_preset(),
            cv_image(&source, rect)?,
        )
        .map_err(cv_error)?;
        let backend = ProbeBackend::Cvvdp {
            cv,
            workspace: cvvdp::incremental::FrameWorkspace::new(),
        };
        drop(source);
        Ok(Self {
            dc,
            backend,
            rect,
            pitch: ctx.xsize_blocks,
            _memory,
        })
    }

    pub(in crate::vardct::mode2_loop) fn score_xyb(&mut self, xyb: &Planes) -> Result<f32> {
        let raw = xyb.each_ref().map(Vec::as_slice);
        let linear = linear_window(
            raw,
            self.rect.width(),
            self.rect,
            Some((&self.dc, self.pitch)),
        )?;
        match &mut self.backend {
            ProbeBackend::Cvvdp { cv, workspace } => Ok(workspace
                .compare(cv, cv_image(&linear, self.rect)?)
                .map_err(cv_error)?
                .distortion as f32),
        }
    }
}

/// Calibrate on the field before the spatial search. Terminal polish uses
/// these chords with the settled coefficients' adaptive AC rate.
pub(super) fn calibrate(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    coding: AcCoding<'_>,
    prices: &AnsCostTable,
    exchange: AdaptiveExchange,
    shared_reference: Option<&PreparedReference>,
) -> Result<Option<Slopes>> {
    let budget = ctx.encoder.budget.as_ref();
    let _memory = MemoryBudget::reserve_opt(budget, (ctx.n_vis as u64) * 144)?;
    let rect = Rect::full(ctx.width, ctx.height);
    let dc = dc_error(ctx, state)?;
    check_stop(ctx.stop)?;
    let source = linear_window_with_overlay(
        [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
        ctx.padded_width,
        rect,
        None,
        ctx.overlay_xyb.as_ref().map(|ov| (ov, ctx.padded_width)),
    )?;
    check_stop(ctx.stop)?;
    #[cfg(feature = "psy-loop")]
    let mut custom_ranker_probe = ctx
        .encoder
        .rdo_ranker
        .as_ref()
        .map(|judge| judge.prepare_group(region_to_patch(region(&source, rect)), ctx.stop))
        .transpose()?;
    #[cfg(feature = "psy-loop")]
    let need_native_ranker = custom_ranker_probe.is_none();
    #[cfg(not(feature = "psy-loop"))]
    let need_native_ranker = true;
    let owned_reference = if need_native_ranker && shared_reference.is_none() {
        Some(PreparedReference::new(image(region(&source, rect))?).map_err(invalid)?)
    } else {
        None
    };
    let reference = if need_native_ranker {
        Some(
            shared_reference
                .or(owned_reference.as_ref())
                .expect("SSIMULACRA2 reference"),
        )
    } else {
        None
    };
    let metric_policy =
        crate::vardct::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive().metric;
    #[allow(clippy::large_enum_variant)]
    enum CalibrateVeto {
        Native(ProbeBackend),
        #[cfg(feature = "psy-loop")]
        Custom(alloc::boxed::Box<dyn crate::loop_metric::ErasedPreparedGroup + Send>),
    }
    #[cfg(feature = "psy-loop")]
    let mut veto_probe = match &ctx.encoder.rdo_veto {
        crate::loop_metric::RdoVetoPolicy::Disabled => None,
        crate::loop_metric::RdoVetoPolicy::Custom(judge) => Some(CalibrateVeto::Custom(
            judge.prepare_group(region_to_patch(region(&source, rect)), ctx.stop)?,
        )),
        crate::loop_metric::RdoVetoPolicy::Default => {
            if metric_policy.cvvdp_veto {
                Some(CalibrateVeto::Native(ProbeBackend::Cvvdp {
                    cv: cvvdp::incremental::IncrementalRef::from_preset(
                        active_display_preset(),
                        cv_image(&source, rect)?,
                    )
                    .map_err(cv_error)?,
                    workspace: cvvdp::incremental::FrameWorkspace::new(),
                }))
            } else {
                None
            }
        }
    };
    #[cfg(not(feature = "psy-loop"))]
    let mut veto_probe = if metric_policy.cvvdp_veto {
        Some(CalibrateVeto::Native(ProbeBackend::Cvvdp {
            cv: cvvdp::incremental::IncrementalRef::from_preset(
                active_display_preset(),
                cv_image(&source, rect)?,
            )
            .map_err(cv_error)?,
            workspace: cvvdp::incremental::FrameWorkspace::new(),
        }))
    } else {
        None
    };
    drop(source);

    let blocks = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = blocks.0.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = columns * blocks.1.div_ceil(GROUP_DIM_IN_BLOCKS);
    let mut levels = TransformOutput::new(blocks.0, blocks.1, budget)?;
    let mut measure = |shift: i8, alternating: bool| -> Result<[f32; 3]> {
        let mut field = state.quant_field.clone();
        for index in (0..groups).step_by(if alternating { 2 } else { 1 }) {
            let r = GroupRect::at(index, columns, blocks);
            for y in r.y..r.y + r.h {
                for q in &mut field[y * blocks.0 + r.x..][..r.w] {
                    *q = q.saturating_add_signed(shift).max(1);
                }
            }
        }
        let trellis = group_trellis(
            ctx,
            state,
            state.ac_strategy,
            coding,
            prices,
            &ctx.knobs,
            [32; 3],
        );
        let changed = crate::parallel::parallel_map(
            if alternating {
                groups.div_ceil(2)
            } else {
                groups
            },
            |index| {
                trellis.quantize_extraslow_plain(
                    GroupRect::at(index * if alternating { 2 } else { 1 }, columns, blocks),
                    (ctx.width, ctx.height),
                    |x, y| field[y * blocks.0 + x],
                    ctx.stop,
                )
            },
        );
        for group in changed {
            group?.swap_into(&mut levels);
        }
        let bits = frame_bits(
            state, coding, prices, &field, &levels, blocks, columns, groups, ctx.stop,
        )?;
        check_stop(ctx.stop)?;
        let xyb = capture(ctx, state, coding, prices, &field, &levels)?;
        let raw = xyb.each_ref().map(Vec::as_slice);
        let linear = linear_window(raw, ctx.width, rect, None)?;
        check_stop(ctx.stop)?;
        #[cfg(feature = "psy-loop")]
        let loss = if let Some(probe) = custom_ranker_probe.as_mut() {
            probe.score_candidate(region_to_patch(region(&linear, rect)), ctx.stop)? as f32
        } else {
            (100.0
                - reference
                    .expect("SSIMULACRA2 reference")
                    .compare(image(region(&linear, rect))?)
                    .map_err(invalid)?) as f32
        };
        #[cfg(not(feature = "psy-loop"))]
        let loss = (100.0
            - reference
                .expect("SSIMULACRA2 reference")
                .compare(image(region(&linear, rect))?)
                .map_err(invalid)?) as f32;
        drop(linear);
        check_stop(ctx.stop)?;
        let cv_loss = match veto_probe.as_mut() {
            Some(CalibrateVeto::Native(ProbeBackend::Cvvdp { cv, workspace })) => {
                let linear = linear_window(raw, ctx.width, rect, Some((&dc, blocks.0)))?;
                check_stop(ctx.stop)?;
                workspace
                    .compare(cv, cv_image(&linear, rect)?)
                    .map_err(cv_error)?
                    .distortion as f32
            }
            #[cfg(feature = "psy-loop")]
            Some(CalibrateVeto::Custom(probe)) => {
                let linear = linear_window(raw, ctx.width, rect, Some((&dc, blocks.0)))?;
                check_stop(ctx.stop)?;
                probe.score_candidate(region_to_patch(region(&linear, rect)), ctx.stop)? as f32
            }
            None => 0.0,
        };
        check_stop(ctx.stop)?;
        Ok([
            100.0 * (bits / exchange.reference_bits as f32).ln(),
            loss,
            cv_loss,
        ])
    };
    // Coarse changes even groups, reusing the plain odd groups.
    let fine = measure(1, false)?;
    let plain = measure(0, false)?;
    let coarse = measure(-1, true)?;
    let fine_rate = fine[0] - plain[0];
    let coarse_rate = plain[0] - coarse[0];
    let slope = |i: usize| {
        if fine_rate < 1e-3 {
            return None;
        }
        let fine = (plain[i] - fine[i]) / fine_rate;
        let coarse = if coarse_rate > 1e-3 {
            (coarse[i] - plain[i]) / coarse_rate
        } else {
            fine
        };
        let slope = 0.85 * 0.5 * (fine + coarse);
        (slope.is_finite() && slope > 0.0).then_some(slope)
    };
    Ok(slope(1).map(|primary| Slopes {
        primary,
        veto: slope(2),
    }))
}

pub(super) fn settled_bits(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    coding: AcCoding<'_>,
    prices: &AnsCostTable,
) -> Result<f32> {
    let blocks = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = blocks.0.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = columns * blocks.1.div_ceil(GROUP_DIM_IN_BLOCKS);
    frame_bits(
        state,
        coding,
        prices,
        state.quant_field,
        state.transform_out,
        blocks,
        columns,
        groups,
        ctx.stop,
    )
}

fn frame_bits(
    state: &FrameState<'_>,
    coding: AcCoding<'_>,
    costs: &AnsCostTable,
    field: &[u8],
    levels: &TransformOutput,
    blocks: (usize, usize),
    columns: usize,
    groups: usize,
    stop: Option<&dyn enough::Stop>,
) -> Result<f32> {
    let config = ProgressivePassConfig::from_mode(ProgressiveMode::Single);
    let streams = crate::parallel::parallel_map(groups, |group| -> Result<_> {
        check_stop(stop)?;
        Ok(tokenize_ac_group_observed(
            group,
            blocks.0,
            blocks.1,
            columns,
            &levels.quant_ac,
            &levels.nzeros,
            &levels.raw_nzeros,
            field,
            state.ac_strategy,
            coding.contexts,
            coding.orders,
            coding.used_orders,
            &config,
            &[1, 0, 2],
            |_, _, _| {},
        )
        .pop()
        .expect("single AC stream"))
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    check_stop(stop)?;
    Ok(costs.adaptive_bits(streams.iter().flatten()))
}

fn linear_window(
    source: [&[f32]; 3],
    stride: usize,
    window: Rect,
    dc: Option<(&Planes, usize)>,
) -> Result<Planes> {
    linear_window_with_overlay(source, stride, window, dc, None)
}

fn linear_window_with_overlay(
    source: [&[f32]; 3],
    stride: usize,
    window: Rect,
    dc: Option<(&Planes, usize)>,
    overlay: Option<(&Planes, usize)>,
) -> Result<Planes> {
    let w = window.width();
    let h = window.height();
    let area = w * h;
    let mut r = crate::budget::vec_f32_zeroed_fallible(true, area)?;
    let mut g = crate::budget::vec_f32_zeroed_fallible(true, area)?;
    let mut b = crate::budget::vec_f32_zeroed_fallible(true, area)?;
    if area >= 65_536 && h >= 64 && crate::parallel::effective_threads() > 1 {
        const STRIP: usize = 32;
        let strips = h.div_ceil(STRIP);
        let parts = crate::parallel::parallel_map(strips, |s| {
            let r0 = s * STRIP;
            let r1 = (r0 + STRIP).min(h);
            let sh = r1 - r0;
            let mut sr = vec![0.0f32; sh * w];
            let mut sg = vec![0.0f32; sh * w];
            let mut sb = vec![0.0f32; sh * w];
            let mut correction = core::array::from_fn(|_| Vec::new());
            for (local, row) in (r0..r1).enumerate() {
                let y = window.y0 + row;
                let base = y * stride + window.x0;
                let input = source.map(|p| &p[base..base + w]);
                let range = local * w..(local + 1) * w;
                let output = [
                    &mut sr[range.clone()],
                    &mut sg[range.clone()],
                    &mut sb[range],
                ];
                match (dc, overlay) {
                    (Some((planes, pitch)), None) => {
                        corrected_row(&mut correction, input, window.x0, y, planes, pitch);
                        to_linear(correction.each_ref().map(Vec::as_slice), output);
                    }
                    (None, Some((ov, ov_stride))) => {
                        let ov_base = y * ov_stride + window.x0;
                        for c in 0..3 {
                            correction[c].clear();
                            correction[c].extend(
                                input[c]
                                    .iter()
                                    .zip(&ov[c][ov_base..ov_base + w])
                                    .map(|(&s, &o)| s + o),
                            );
                        }
                        to_linear(correction.each_ref().map(Vec::as_slice), output);
                    }
                    (Some((planes, pitch)), Some((ov, ov_stride))) => {
                        let ov_base = y * ov_stride + window.x0;
                        for c in 0..3 {
                            correction[c].clear();
                            let dc_row = &planes[c][y / 8 * pitch..][..pitch];
                            correction[c].extend(
                                input[c]
                                    .iter()
                                    .zip(&ov[c][ov_base..ov_base + w])
                                    .enumerate()
                                    .map(|(i, (&s, &o))| s + o + dc_row[(window.x0 + i) / 8]),
                            );
                        }
                        to_linear(correction.each_ref().map(Vec::as_slice), output);
                    }
                    (None, None) => to_linear(input, output),
                }
            }
            (r0, sr, sg, sb)
        });
        for (r0, sr, sg, sb) in parts {
            let off = r0 * w;
            let len = sr.len();
            r[off..off + len].copy_from_slice(&sr);
            g[off..off + len].copy_from_slice(&sg);
            b[off..off + len].copy_from_slice(&sb);
        }
        return Ok([r, g, b]);
    }
    let mut correction = core::array::from_fn(|_| Vec::new());
    for (row, y) in (window.y0..window.y1).enumerate() {
        let base = y * stride + window.x0;
        let input = source.map(|p| &p[base..base + w]);
        let range = row * w..(row + 1) * w;
        let output = [&mut r[range.clone()], &mut g[range.clone()], &mut b[range]];
        match (dc, overlay) {
            (Some((planes, pitch)), None) => {
                corrected_row(&mut correction, input, window.x0, y, planes, pitch);
                to_linear(correction.each_ref().map(Vec::as_slice), output);
            }
            (None, Some((ov, ov_stride))) => {
                let ov_base = y * ov_stride + window.x0;
                for c in 0..3 {
                    correction[c].clear();
                    correction[c].extend(
                        input[c]
                            .iter()
                            .zip(&ov[c][ov_base..ov_base + w])
                            .map(|(&s, &o)| s + o),
                    );
                }
                to_linear(correction.each_ref().map(Vec::as_slice), output);
            }
            (Some((planes, pitch)), Some((ov, ov_stride))) => {
                let ov_base = y * ov_stride + window.x0;
                for c in 0..3 {
                    correction[c].clear();
                    let dc_row = &planes[c][y / 8 * pitch..][..pitch];
                    correction[c].extend(
                        input[c]
                            .iter()
                            .zip(&ov[c][ov_base..ov_base + w])
                            .enumerate()
                            .map(|(i, (&s, &o))| s + o + dc_row[(window.x0 + i) / 8]),
                    );
                }
                to_linear(correction.each_ref().map(Vec::as_slice), output);
            }
            (None, None) => to_linear(input, output),
        }
    }
    Ok([r, g, b])
}

fn corrected_row(
    scratch: &mut Planes,
    xyb: [&[f32]; 3],
    x: usize,
    y: usize,
    dc: &Planes,
    pitch: usize,
) {
    for c in 0..3 {
        scratch[c].clear();
        let row = &dc[c][y / 8 * pitch..][..pitch];
        scratch[c].extend(
            xyb[c]
                .iter()
                .enumerate()
                .map(|(i, &v)| v + row[(x + i) / 8]),
        );
    }
}

pub(in crate::vardct::mode2_loop) fn capture(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    coding: AcCoding<'_>,
    prices: &AnsCostTable,
    field: &[u8],
    levels: &TransformOutput,
) -> Result<Planes> {
    let trellis = group_trellis(
        ctx,
        state,
        state.ac_strategy,
        coding,
        prices,
        &ctx.knobs,
        [32; 3],
    );
    capture_with_trellis(ctx, field, levels, &trellis)
}

pub(in crate::vardct::mode2_loop) fn capture_with_trellis(
    ctx: &Mode2Context<'_>,
    field: &[u8],
    levels: &TransformOutput,
    trellis: &AcTrellis<'_>,
) -> Result<Planes> {
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = xb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = crate::parallel::parallel_map(columns * yb.div_ceil(GROUP_DIM_IN_BLOCKS), |i| {
        let group = GroupRect::at(i, columns, (xb, yb));
        capture_region(
            ctx,
            trellis,
            group,
            |x, y| field[y * xb + x],
            |c, x, y| &levels.quant_ac[c][y][x],
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let mut pixels = [
        crate::budget::vec_f32_zeroed_fallible(true, ctx.n_vis)?,
        crate::budget::vec_f32_zeroed_fallible(true, ctx.n_vis)?,
        crate::budget::vec_f32_zeroed_fallible(true, ctx.n_vis)?,
    ];
    for (rect, group) in groups {
        region(&group, rect).copy_into(&mut pixels, ctx.width);
    }
    Ok(pixels)
}

/// Render a transform-closed region from its source coefficients and current
/// levels. This is the ExtraSlow metric input before DC and loop filters.
pub(in crate::vardct::mode2_loop) fn capture_region<'a>(
    ctx: &Mode2Context<'_>,
    trellis: &AcTrellis<'_>,
    blocks: GroupRect,
    field: impl Fn(usize, usize) -> u8,
    coeff: impl Fn(usize, usize, usize) -> &'a [i32; DCT_BLOCK_SIZE],
) -> Result<(Rect, Planes)> {
    capture_region_with(ctx, trellis, blocks, field, coeff, None, |_| true)
}

/// Reuse the settled RGB samples of the unchanged transform owners.
/// The caller supplies transform-closed rectangles for the affected owners.
pub(in crate::vardct::mode2_loop) fn capture_prefilter_edit<'a>(
    ctx: &Mode2Context<'_>,
    trellis: &AcTrellis<'_>,
    blocks: GroupRect,
    field: impl Fn(usize, usize) -> u8,
    coeff: impl Fn(usize, usize, usize) -> &'a [i32; DCT_BLOCK_SIZE],
    incumbent: Region<'_>,
    changed: impl Fn(GroupRect) -> bool,
) -> Result<(Rect, Planes)> {
    capture_region_with(ctx, trellis, blocks, field, coeff, Some(incumbent), changed)
}

fn capture_region_with<'a>(
    ctx: &Mode2Context<'_>,
    trellis: &AcTrellis<'_>,
    blocks: GroupRect,
    field: impl Fn(usize, usize) -> u8,
    coeff: impl Fn(usize, usize, usize) -> &'a [i32; DCT_BLOCK_SIZE],
    incumbent: Option<Region<'_>>,
    changed: impl Fn(GroupRect) -> bool,
) -> Result<(Rect, Planes)> {
    let rect = visible_rect(blocks, ctx);
    let width = rect.width();
    let area = width * rect.height();
    let mut pixels = core::array::from_fn(|_| Vec::new());
    let baseline = incumbent.map(|region| region.crop(rect));
    for (c, plane) in pixels.iter_mut().enumerate() {
        if let Some(baseline) = baseline {
            *plane = crate::budget::vec_with_capacity_fallible(true, area)?;
            for row in 0..rect.height() {
                plane.extend_from_slice(baseline.row(c, row));
            }
        } else {
            plane.resize(area, 0.0);
        }
    }
    let mut quant = Quantizer::default();
    let mut inverse = InverseScratch::default();
    let mut capture = Default::default();
    for y in blocks.y..blocks.y + blocks.h {
        check_stop(ctx.stop)?;
        for x in blocks.x..blocks.x + blocks.w {
            if !trellis.ac_strategy.is_first(x, y) {
                continue;
            }
            let owner = Owner::new(trellis, (x, y), field(x, y), (ctx.width, ctx.height));
            if !changed(owner.rect) {
                continue;
            }
            for c in 0..3 {
                quant.source[c].resize(owner.size(), 0.0);
                quant.levels[c].resize(owner.size(), 0);
                gather_coefficients(
                    owner.cx * 8,
                    owner.transpose(),
                    &mut quant.levels[c],
                    |dx, dy| coeff(c, x + dx, y + dy),
                );
            }
            quant.load_source(&owner, None);
            owner.subtract_chroma(&mut quant.source, &quant.levels[1]);
            let bounds = visible_rect(owner.rect, ctx);
            capture_owner(ctx, &owner, &quant, bounds, &mut inverse, &mut capture);
            if baseline.is_some() {
                to_linear_in_place(capture.each_mut().map(Vec::as_mut_slice));
            }
            for c in 0..3 {
                for row in 0..bounds.height() {
                    let start = (bounds.y0 - rect.y0 + row) * width + bounds.x0 - rect.x0;
                    let from = row * bounds.width();
                    pixels[c][start..start + bounds.width()]
                        .copy_from_slice(&capture[c][from..from + bounds.width()]);
                }
            }
        }
    }
    Ok((rect, pixels))
}

pub(in crate::vardct::mode2_loop) fn prefilter_rgb(mut xyb: Planes) -> Planes {
    to_linear_in_place(xyb.each_mut().map(Vec::as_mut_slice));
    xyb
}

fn visible_rect(rect: GroupRect, ctx: &Mode2Context<'_>) -> Rect {
    Rect {
        x0: rect.x * 8,
        y0: rect.y * 8,
        x1: ((rect.x + rect.w) * 8).min(ctx.width),
        y1: ((rect.y + rect.h) * 8).min(ctx.height),
    }
}

fn capture_owner(
    ctx: &Mode2Context<'_>,
    owner: &Owner<'_>,
    quant: &Quantizer,
    rect: Rect,
    inverse: &mut InverseScratch,
    pixels: &mut Planes,
) {
    let source = [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b];
    let overlay = ctx.overlay_xyb.as_ref();
    let stride = owner.rect.w * 8;
    let width = rect.width();
    for c in 0..3 {
        pixels[c].resize(width * rect.height(), 0.0);
        let error = inverse.capture(owner, c, &quant.source[c], &quant.levels[c]);
        for (row, dst) in pixels[c].chunks_exact_mut(width).enumerate() {
            let at = (rect.y0 + row) * ctx.padded_width + rect.x0;
            if let Some(ov) = overlay {
                for (((out, &sample), &change), &add) in dst
                    .iter_mut()
                    .zip(&source[c][at..at + width])
                    .zip(&error[row * stride..][..width])
                    .zip(&ov[c][at..at + width])
                {
                    *out = sample + change + add;
                }
            } else {
                for ((out, &sample), &change) in dst
                    .iter_mut()
                    .zip(&source[c][at..at + width])
                    .zip(&error[row * stride..][..width])
                {
                    *out = sample + change;
                }
            }
        }
    }
}

/// Incremental ExtraSlow SSIMULACRA2 state using our own `fast-ssim2::incremental`.
///
/// Speculative [`Self::quote`] and [`Self::try_install`] evaluate candidate patches
/// read-only via `eval_patch` (zero pixel copy, zero checkpoint save, zero rollback
/// on rejected trials) and commit via `apply_patch` only when a move wins.
pub(in crate::vardct::mode2_loop) struct CrossSsim2 {
    state: IncrementalState,
    eval: EvalScratch,
    bounds: Rect,
}

impl CrossSsim2 {
    fn from_state(state: IncrementalState, width: usize, height: usize) -> Self {
        Self {
            state,
            eval: EvalScratch::default(),
            bounds: Rect::full(width, height),
        }
    }

    pub(in crate::vardct::mode2_loop) fn new(
        reference: &PreparedReference,
        initial: Region<'_>,
    ) -> Result<Self> {
        let w = initial.rect.width();
        let h = initial.rect.height();
        let state = reference.incremental(image(initial)?).map_err(invalid)?;
        Ok(Self::from_state(state, w, h))
    }

    pub(in crate::vardct::mode2_loop) fn pixels(&self) -> Region<'_> {
        Region {
            pixels: self.state.linear_planes(),
            stride: self.bounds.width(),
            rect: self.bounds,
        }
    }

    pub(in crate::vardct::mode2_loop) fn deficit(&self) -> f32 {
        (100.0 - self.state.score()) as f32
    }

    pub(in crate::vardct::mode2_loop) fn quote(
        &mut self,
        patch: Region<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32> {
        check_stop(stop)?;
        let r = patch.rect;
        let rect = SsimRect::new(r.x0, r.y0, r.x1, r.y1);
        let score = self
            .state
            .eval_patch(rect, image(patch)?, &mut self.eval)
            .map_err(invalid)?;
        Ok((100.0 - score) as f32)
    }

    pub(in crate::vardct::mode2_loop) fn install(
        &mut self,
        patch: Region<'_>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        check_stop(stop)?;
        let r = patch.rect;
        let rect = SsimRect::new(r.x0, r.y0, r.x1, r.y1);
        self.state
            .apply_patch(rect, image(patch)?)
            .map_err(invalid)?;
        Ok(())
    }

    /// Evaluate `patch` read-only, check `accept(deficit)`, and commit via
    /// `apply_patch` only when accepted — zero checkpoint/rollback on rejected moves.
    pub(in crate::vardct::mode2_loop) fn try_install(
        &mut self,
        patch: Region<'_>,
        stop: Option<&dyn enough::Stop>,
        accept: impl FnOnce(f32) -> bool,
    ) -> Result<(f32, bool)> {
        check_stop(stop)?;
        let r = patch.rect;
        let rect = SsimRect::new(r.x0, r.y0, r.x1, r.y1);
        let view = image(patch)?;
        let score = self
            .state
            .eval_patch(rect, view, &mut self.eval)
            .map_err(invalid)?;
        let deficit = (100.0 - score) as f32;
        if accept(deficit) {
            self.state.apply_patch(rect, view).map_err(invalid)?;
            Ok((deficit, true))
        } else {
            Ok((deficit, false))
        }
    }
}

struct CrossRanker {
    metric: CrossSsim2,
    rate_weight: f32,
}

impl LocalRanker for CrossRanker {
    fn delta(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32> {
        let base = self.metric.deficit();
        Ok(self.metric.quote(patch, stop)? - base + self.rate_weight * bits)
    }

    fn install(&mut self, patch: Region<'_>, stop: Option<&dyn enough::Stop>) -> Result<()> {
        self.metric.install(patch, stop)
    }
}

#[allow(clippy::large_enum_variant)]
enum ActiveCrossRanker<'a> {
    Native(CrossRanker),
    #[cfg(feature = "psy-loop")]
    Custom(alloc::boxed::Box<dyn crate::loop_metric::ErasedLocalRanker + 'a>),
    #[cfg(not(feature = "psy-loop"))]
    _Marker(core::marker::PhantomData<&'a ()>),
}

impl LocalRanker for ActiveCrossRanker<'_> {
    fn delta(
        &mut self,
        patch: Region<'_>,
        bits: f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32> {
        match self {
            Self::Native(r) => r.delta(patch, bits, stop),
            #[cfg(feature = "psy-loop")]
            Self::Custom(r) => r.delta(region_to_patch(patch), bits, stop),
            #[cfg(not(feature = "psy-loop"))]
            Self::_Marker(_) => Ok(0.0),
        }
    }

    fn install(&mut self, patch: Region<'_>, stop: Option<&dyn enough::Stop>) -> Result<()> {
        match self {
            Self::Native(r) => r.install(patch, stop),
            #[cfg(feature = "psy-loop")]
            Self::Custom(r) => r.install(region_to_patch(patch), stop),
            #[cfg(not(feature = "psy-loop"))]
            Self::_Marker(_) => Ok(()),
        }
    }
}

pub(super) struct CrossJudge<'a> {
    source: &'a CrossFrame,
    metrics: GroupJudge<ActiveCrossRanker<'a>, Option<ActiveGroupVeto<'a>>>,
    xyb: Planes,
    linear: Planes,
    corrected: Planes,
    correction_row: Planes,
    preview: Planes,
    pub(super) capture: Option<GroupCapture>,
    inverse: InverseScratch,
    owner_rect: Rect,
    area_budget: bool,
    step: Option<(usize, usize, i32, i32)>,
    may_have_negative_zero: [bool; 3],
}

impl CrossJudge<'_> {
    fn apply(&mut self, owner: &Owner<'_>, change: Move, sign: f32) {
        let key = (change.channel, change.index, change.from, change.to);
        if self.step != Some(key) {
            self.inverse.impulse(owner, change);
            self.step = Some(key);
        }
        self.apply_cached_impulse(change.channel, owner.cfl, owner.rect.w * 8, sign);
    }

    fn apply_cached_impulse(&mut self, channel: usize, cfl: [f32; 3], stride: usize, sign: f32) {
        let delta = self.inverse.pixels();
        let w = self.owner_rect.width();
        for c in 0..3 {
            let scale = if channel == 1 {
                cfl[c]
            } else if channel == c {
                1.0
            } else {
                0.0
            };
            if sign > 0.0 && (channel == 1 || scale == 0.0) && self.may_have_negative_zero[c] {
                for value in &mut self.xyb[c] {
                    *value += 0.0;
                }
                self.may_have_negative_zero[c] = false;
            }
            if scale == 0.0 {
                continue;
            }
            let factor = sign * scale;
            for (y, row) in self.xyb[c].chunks_exact_mut(w).enumerate() {
                for (p, &d) in row.iter_mut().zip(&delta[y * stride..][..w]) {
                    // This rounding boundary is part of ExtraSlow's witness.
                    *p += d * factor;
                }
            }
        }
    }

    fn render(&mut self, veto: bool) {
        let rect = self.owner_rect;
        let w = rect.width();
        let h = rect.height();
        let output = if veto {
            &mut self.corrected
        } else {
            &mut self.linear
        };
        for plane in output.iter_mut() {
            plane.resize(w * h, 0.0);
        }
        let [r, g, b] = output;
        if veto {
            for (row, y) in (rect.y0..rect.y1).enumerate() {
                let span = row * w..(row + 1) * w;
                corrected_row(
                    &mut self.correction_row,
                    self.xyb.each_ref().map(|p| &p[span.clone()]),
                    rect.x0,
                    y,
                    &self.source.dc,
                    self.source.dc_width,
                );
                to_linear(
                    self.correction_row.each_ref().map(Vec::as_slice),
                    [&mut r[span.clone()], &mut g[span.clone()], &mut b[span]],
                );
            }
        } else {
            to_linear(self.xyb.each_ref().map(Vec::as_slice), [r, g, b]);
        }
    }
}

impl PolishJudge for CrossJudge<'_> {
    fn needs_crop(&self) -> bool {
        false
    }
    fn area_budget(&self) -> bool {
        self.area_budget
    }
    fn shortlist(&self) -> usize {
        self.metrics.shortlist()
    }
    fn veto_trials(&self) -> (usize, usize) {
        self.metrics.veto_trials()
    }

    fn start_owner(
        &mut self,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        _: &FrameState<'_>,
        quant: &Quantizer,
        recode: bool,
    ) -> Result<()> {
        let rect = visible_rect(block.owner.rect, ctx);
        self.owner_rect = rect;
        self.step = None;
        self.may_have_negative_zero = [true; 3];
        if recode {
            capture_owner(
                ctx,
                &block.owner,
                quant,
                rect,
                &mut self.inverse,
                &mut self.xyb,
            );
            self.render(false);
            self.render(true);
            self.metrics.install_distinct(
                region(&self.linear, rect),
                region(&self.corrected, rect),
                ctx.stop,
            )?;
            if let Some(capture) = &mut self.capture {
                capture.record(&self.xyb, rect);
            }
        } else {
            for c in 0..3 {
                self.xyb[c].clear();
                for y in rect.y0..rect.y1 {
                    let start = y * ctx.width + rect.x0;
                    self.xyb[c].extend_from_slice(&self.source.xyb[c][start..start + rect.width()]);
                }
            }
        }
        Ok(())
    }

    fn trial(
        &mut self,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        _: &FrameState<'_>,
        change: Move,
    ) -> Result<f32> {
        check_stop(ctx.stop)?;
        self.apply(&block.owner, change, 1.0);
        self.render(false);
        let weighted_bits = super::owner_weighted_bits(ctx, &block.owner, change.bits);
        let outcome = self.metrics.delta(
            region(&self.linear, self.owner_rect),
            weighted_bits,
            ctx.stop,
        );
        self.apply(&block.owner, change, -1.0);
        outcome
    }

    fn accept(
        &mut self,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        change: Move,
        check_primary: bool,
    ) -> Result<bool> {
        if check_primary && self.trial(block, ctx, state, change)? >= ACCEPT {
            return Ok(false);
        }
        check_stop(ctx.stop)?;
        self.apply(&block.owner, change, 1.0);
        self.render(false);
        self.render(true);
        let rect = self.owner_rect;
        let keep = self.metrics.accept_distinct(
            region(&self.linear, rect),
            region(&self.corrected, rect),
            change.bits,
            ctx.stop,
        )?;
        if keep {
            self.preview.clone_from(&self.xyb);
        }
        self.apply(&block.owner, change, -1.0);
        if keep {
            self.apply(&block.owner, change, 1.0);
            if self
                .preview
                .iter()
                .zip(&self.xyb)
                .any(|(a, b)| a.iter().zip(b).any(|(a, b)| a.to_bits() != b.to_bits()))
            {
                self.render(false);
                self.render(true);
                self.metrics.install_distinct(
                    region(&self.linear, rect),
                    region(&self.corrected, rect),
                    ctx.stop,
                )?;
            }
            if let Some(capture) = &mut self.capture {
                capture.record(&self.xyb, rect);
            }
        }
        Ok(keep)
    }
}

#[cfg(test)]
mod replay_tests;
