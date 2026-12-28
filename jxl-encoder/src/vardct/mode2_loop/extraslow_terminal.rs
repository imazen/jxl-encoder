// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fixed-layout AC repricing, followed by decoder-domain coefficient polish.
//! The normal frame writer consumes the accepted coefficient and count grids.

use super::ac_feedback::{AcCoding, group_trellis};
use super::crop::{LocalCropBuffers, block_metric_rect, reconstruction_crop};
use super::reconstruction_memo::ReconstructionMemo;
use super::spatial_qf::AdaptiveExchange;
use super::ssim2_checkpoint::{Rect, Region};
use super::state::{FrameState, Mode2Context};
use crate::budget::MemoryBudget;
use crate::error::{Error, Result, check_stop};
use crate::vardct::ac_group::{count_nonzero_except_llf, predict_from_top_and_left};
use crate::vardct::ac_trellis::extraslow::{Owner, Quantizer};
use crate::vardct::ac_trellis::{AnsCostTable, GroupRect, GroupTrellisOut, gather_coefficients};
use crate::vardct::adaptive_rdo::rdoq::polish::{
    Budget as PolishBudget, MAX_COST_BITS, Move, Quote,
};
use crate::vardct::common::{BLOCK_DIM, DCT_BLOCK_SIZE, GROUP_DIM_IN_BLOCKS};
use crate::vardct::ssim2_rdo::Ssim2Ref;

#[cfg(feature = "adaptive-rdo-polish")]
pub(super) fn calibrate_cross(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    coding: AcCoding<'_>,
    prices: &AnsCostTable,
    exchange: AdaptiveExchange,
    shared_reference: Option<&polish::PreparedReference>,
) -> Result<Option<polish::Slopes>> {
    if !use_polish() {
        return Ok(None);
    }
    match polish::calibrate(ctx, state, coding, prices, exchange, shared_reference) {
        Err(Error::AllocationLimit { .. }) => Ok(None),
        result => result,
    }
}

#[cfg(feature = "adaptive-rdo-polish")]
pub(super) fn use_polish() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_ADAPTIVE_POLISH").as_deref()
        != Some(std::ffi::OsStr::new("filtered"))
}

#[cfg(feature = "adaptive-rdo-polish")]
pub(super) use polish::Slopes as CrossSlopes;
#[cfg(feature = "adaptive-rdo-polish")]
pub(super) use polish_reconstruction::{
    to_linear as source_to_linear, to_linear_in_place as source_to_linear_in_place,
};

pub(super) fn apply(
    ctx: &Mode2Context<'_>,
    state: &mut FrameState<'_>,
    reference: Option<&Ssim2Ref>,
    coding: AcCoding<'_>,
    prices: &AnsCostTable,
    exchange: AdaptiveExchange,
    cvvdp_slope: Option<f32>,
    #[cfg(feature = "adaptive-rdo-polish")] cross_slopes: Option<CrossSlopes>,
) -> Result<bool> {
    let blocks = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = blocks.0.div_ceil(GROUP_DIM_IN_BLOCKS);
    let count = columns * blocks.1.div_ceil(GROUP_DIM_IN_BLOCKS);
    let bytes_per_block =
        3 * (2 * (DCT_BLOCK_SIZE * size_of::<i32>() + size_of::<u16>() + size_of::<u8>()));
    let _storage = match MemoryBudget::reserve_opt(
        ctx.encoder.budget.as_ref(),
        (blocks.0 * blocks.1 * bytes_per_block) as u64,
    ) {
        Ok(guard) => guard,
        Err(Error::AllocationLimit { .. }) => return Ok(false),
        Err(error) => return Err(error),
    };
    let trellis = group_trellis(
        ctx,
        state,
        state.ac_strategy,
        coding,
        prices,
        &ctx.knobs,
        [32; 3],
    );
    let mut groups = crate::parallel::parallel_map(count, |group| {
        trellis.quantize_extraslow(
            GroupRect::at(group, columns, blocks),
            (ctx.width, ctx.height),
            |x, y| state.quant_field[y * blocks.0 + x],
            ctx.stop,
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    check_stop(ctx.stop)?;
    for group in &mut groups {
        group.swap_into(state.transform_out);
    }

    match polish(
        ctx,
        state,
        reference,
        coding,
        prices,
        exchange,
        cvvdp_slope,
        #[cfg(feature = "adaptive-rdo-polish")]
        cross_slopes,
    ) {
        Ok(Counts {
            moves,
            recoded,
            checked,
            rejected,
        }) => {
            state.invalidate_entropy();
            if ctx.trace {
                eprintln!(
                    "extraslow_terminal groups={count} polished_levels={moves} repriced_owners={recoded} cvvdp_checked={checked} cvvdp_rejected={rejected} cvvdp_slope={cvvdp_slope:?}"
                );
            }
            Ok(true)
        }
        Err(error) => {
            for group in &mut groups {
                group.swap_into(state.transform_out);
            }
            if matches!(error, Error::AllocationLimit { .. }) {
                Ok(false)
            } else {
                Err(error)
            }
        }
    }
}

const GROUP_MARGIN: usize = 64;
const ACCEPT: f32 = -1e-6;

/// Scale primary polish bit cost by `1 / site_merit_weight` when salience focus
/// is enabled (equivalent to weighting primary distortion delta by
/// `site_merit_weight`). Returns `bits` untouched when salience focus is off.
#[inline]
fn owner_weighted_bits(ctx: &Mode2Context<'_>, owner: &Owner<'_>, bits: f32) -> f32 {
    if let Some(ref sal) = ctx.encoder.block_salience {
        let w = sal
            .site_merit_weight(owner.rect.x, owner.rect.y, owner.rect.w, owner.rect.h)
            .max(0.25);
        bits / w
    } else {
        bits
    }
}

mod group_judge;
#[cfg(feature = "adaptive-rdo-polish")]
pub(super) mod polish;
#[cfg(feature = "adaptive-rdo-polish")]
mod polish_reconstruction;

#[cfg(feature = "adaptive-rdo-cvvdp")]
use group_judge::ActiveVeto;
#[cfg(feature = "adaptive-rdo-cvvdp")]
pub(super) use group_judge::FrameCvvdp;
#[cfg(feature = "adaptive-rdo-polish")]
pub(super) use group_judge::active_display_preset;
use group_judge::{ActiveGroupVeto, ActiveLocalRanker, GroupJudge, Ssim2Ranker};

type Metrics<'a> = GroupJudge<ActiveLocalRanker<'a>, Option<ActiveGroupVeto<'a>>>;

trait PolishJudge {
    fn needs_crop(&self) -> bool {
        true
    }
    fn area_budget(&self) -> bool {
        false
    }
    fn shortlist(&self) -> usize;
    fn veto_trials(&self) -> (usize, usize);
    fn start_owner(
        &mut self,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        quant: &Quantizer,
        recode: bool,
    ) -> Result<()>;
    fn trial(
        &mut self,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        change: Move,
    ) -> Result<f32>;
    fn accept(
        &mut self,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        change: Move,
        check_primary: bool,
    ) -> Result<bool>;
}

struct Judge<'a> {
    metrics: Metrics<'a>,
    memo: ReconstructionMemo,
}

impl PolishJudge for Judge<'_> {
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
        state: &FrameState<'_>,
        quant: &Quantizer,
        recode: bool,
    ) -> Result<()> {
        if !recode {
            return Ok(());
        }
        let crop = block.crop.as_mut().expect("decoder crop");
        let (x, y, _, _) = block.bounds;
        let (cx, cy) = (crop.geom.cbx0, crop.geom.cby0);
        for c in 0..3 {
            for (i, &level) in quant.levels[c].iter().enumerate() {
                let (dx, dy, k) = block.owner.slot(i);
                crop.sub_qac[c][y + dy - cy][x + dx - cx][k] = level;
            }
        }
        let pending = self
            .memo
            .draw(crop, ctx, state, block.bounds, block.dirty)?;
        self.metrics
            .install(crop.metric_region(block.dirty)?, ctx.stop)?;
        self.memo.keep(pending);
        Ok(())
    }

    fn trial(
        &mut self,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        change: Move,
    ) -> Result<f32> {
        check_stop(ctx.stop)?;
        block.set(change, change.to);
        self.memo.draw_region(
            block.crop.as_mut().expect("decoder crop"),
            ctx,
            state,
            block.bounds,
            block.dirty,
            false,
        )?;
        let weighted_bits = owner_weighted_bits(ctx, &block.owner, change.bits);
        let delta = self.metrics.delta(
            block
                .crop
                .as_ref()
                .expect("decoder crop")
                .metric_region(block.dirty)?,
            weighted_bits,
            ctx.stop,
        )?;
        block.set(change, change.from);
        Ok(delta)
    }

    fn accept(
        &mut self,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        change: Move,
        check_primary: bool,
    ) -> Result<bool> {
        check_stop(ctx.stop)?;
        block.set(change, change.to);
        let pending = self.memo.draw(
            block.crop.as_mut().expect("decoder crop"),
            ctx,
            state,
            block.bounds,
            block.dirty,
        )?;
        let patch = block
            .crop
            .as_ref()
            .expect("decoder crop")
            .metric_region(block.dirty)?;
        let weighted_bits = owner_weighted_bits(ctx, &block.owner, change.bits);
        let primary_keeps =
            !check_primary || self.metrics.delta(patch, weighted_bits, ctx.stop)? < ACCEPT;
        if primary_keeps && self.metrics.accept(patch, change.bits, ctx.stop)? {
            self.memo.keep(pending);
            Ok(true)
        } else {
            block.set(change, change.from);
            Ok(false)
        }
    }
}

struct Block<'a> {
    owner: Owner<'a>,
    bounds: (usize, usize, usize, usize),
    dirty: Rect,
    crop: Option<LocalCropBuffers>,
}

impl Block<'_> {
    fn set(&mut self, change: Move, level: i32) {
        let (dx, dy, k) = self.owner.slot(change.index);
        let (x, y, _, _) = self.bounds;
        let crop = self.crop.as_mut().expect("decoder crop");
        let local_x = x + dx - crop.geom.cbx0;
        let local_y = y + dy - crop.geom.cby0;
        crop.sub_qac[change.channel][local_y][local_x][k] = level;
    }
}

#[derive(Default)]
struct Counts {
    moves: usize,
    recoded: usize,
    checked: usize,
    rejected: usize,
}

fn polish(
    ctx: &Mode2Context<'_>,
    state: &mut FrameState<'_>,
    reference: Option<&Ssim2Ref>,
    coding: AcCoding<'_>,
    prices: &AnsCostTable,
    exchange: AdaptiveExchange,
    _cvvdp_slope: Option<f32>,
    #[cfg(feature = "adaptive-rdo-polish")] cross_slopes: Option<CrossSlopes>,
) -> Result<Counts> {
    if !exchange.slope.is_finite() || exchange.slope <= 0.0 {
        return Ok(Counts::default());
    }
    #[cfg(feature = "adaptive-rdo-polish")]
    if use_polish() {
        return match cross_slopes {
            Some(slopes) => polish_cross(ctx, state, coding, prices, slopes),
            None => Ok(Counts::default()),
        };
    }
    let Some(reference) = reference else {
        return Ok(Counts::default());
    };
    let (memo, pixels) = ReconstructionMemo::start_with_default(ctx, state, true)?;
    let Some(memo) = memo else {
        return Ok(Counts::default());
    };
    let (blocks, columns, groups, workers) = group_workers(ctx);
    let min_window = custom_judge_min_size(ctx, true);
    let results = crate::parallel::parallel_map_bounded(groups, workers, |index| {
        check_stop(ctx.stop)?;
        let rect = GroupRect::at(index, columns, blocks);
        let span = (rect.x, rect.y, rect.x + rect.w, rect.y + rect.h);
        let geom = reconstruction_crop(ctx, state, block_metric_rect(ctx, state, span));
        let raw_rect = Rect {
            x0: geom.cbx0 * BLOCK_DIM,
            y0: geom.cby0 * BLOCK_DIM,
            x1: geom.cbx1 * BLOCK_DIM,
            y1: geom.cby1 * BLOCK_DIM,
        };
        let memo = memo.fork(raw_rect, ctx.encoder.budget.as_ref())?;
        let window = group_window(rect, (ctx.width, ctx.height), min_window);
        let w = window.width();
        let h = window.height();
        // FrameSsim2 and the raw halo hold their own reserves. Also charge
        // the local reference, CVVDP state and maximum candidate scratch.
        let _metric_memory = MemoryBudget::reserve_opt(
            ctx.encoder.budget.as_ref(),
            (w * h) as u64
                * if cfg!(feature = "adaptive-rdo-cvvdp") {
                    192
                } else {
                    64
                },
        )?;
        let mut source = crate::budget::vec_with_capacity_fallible(true, w * h * 3)?;
        for y in window.y0..window.y1 {
            let offset = (y * ctx.width + window.x0) * 3;
            source.extend_from_slice(&ctx.linear_rgb[offset..offset + w * 3]);
        }
        let local_ref = Ssim2Ref::new_interleaved_with_psy(
            &source,
            w,
            h,
            ctx.encoder.intensity_target,
            reference.psy_cfg,
        )
        .expect("group window includes at least the frame minimum");
        let offset = window.y0 * ctx.padded_width + window.x0;
        let baseline = Region {
            pixels: pixels.each_ref().map(|p| &p[offset..]),
            stride: ctx.padded_width,
            rect: Rect::full(w, h),
        };
        let share = ctx.n_vis as f32 / (w * h) as f32;
        #[cfg(feature = "psy-loop")]
        let (prepared_ranker, prepared_veto) = {
            let need_planar = ctx.encoder.rdo_ranker.is_some()
                || matches!(
                    ctx.encoder.rdo_veto,
                    crate::loop_metric::RdoVetoPolicy::Custom(_)
                );
            if need_planar {
                let mut planar = [
                    crate::budget::vec_with_capacity_fallible(true, w * h)?,
                    crate::budget::vec_with_capacity_fallible(true, w * h)?,
                    crate::budget::vec_with_capacity_fallible(true, w * h)?,
                ];
                for rgb in source.as_chunks::<3>().0 {
                    planar[0].push(rgb[0]);
                    planar[1].push(rgb[1]);
                    planar[2].push(rgb[2]);
                }
                let src_region = Region {
                    pixels: planar.each_ref().map(Vec::as_slice),
                    stride: w,
                    rect: Rect::full(w, h),
                };
                let src_patch = group_judge::region_to_patch(src_region);
                let pr = ctx
                    .encoder
                    .rdo_ranker
                    .as_ref()
                    .map(|judge| judge.prepare_group(src_patch, ctx.stop))
                    .transpose()?;
                let pv = match &ctx.encoder.rdo_veto {
                    crate::loop_metric::RdoVetoPolicy::Custom(judge) => {
                        Some(judge.prepare_group(src_patch, ctx.stop)?)
                    }
                    _ => None,
                };
                (pr, pv)
            } else {
                (None, None)
            }
        };
        #[cfg(feature = "psy-loop")]
        let ranker = if let Some(prepared) = prepared_ranker.as_deref() {
            let lambda_bits = exchange.slope * 100.0 / exchange.reference_bits as f32 * share;
            ActiveLocalRanker::Custom(prepared.make_ranker(
                group_judge::region_to_patch(baseline),
                lambda_bits,
                ctx.stop,
            )?)
        } else {
            ActiveLocalRanker::Native(Ssim2Ranker::new(
                &local_ref,
                baseline,
                exchange,
                ctx.n_vis,
                ctx.encoder.budget.as_ref(),
                ctx.stop,
            )?)
        };
        #[cfg(not(feature = "psy-loop"))]
        let ranker = ActiveLocalRanker::Native(Ssim2Ranker::new(
            &local_ref,
            baseline,
            exchange,
            ctx.n_vis,
            ctx.encoder.budget.as_ref(),
            ctx.stop,
        )?);
        #[cfg(feature = "psy-loop")]
        let veto: Option<ActiveGroupVeto<'_>> = match &ctx.encoder.rdo_veto {
            crate::loop_metric::RdoVetoPolicy::Disabled => None,
            crate::loop_metric::RdoVetoPolicy::Custom(judge) => {
                let veto_scale = judge.veto_scale();
                let rate_weight = _cvvdp_slope.and_then(|slope| {
                    if veto_scale > 0.0 {
                        Some((slope / veto_scale) * 100.0 / exchange.reference_bits as f32 * share)
                    } else {
                        None
                    }
                });
                prepared_veto
                    .as_deref()
                    .map(|prepared| {
                        prepared
                            .make_veto(
                                group_judge::region_to_patch(baseline),
                                rate_weight,
                                ctx.stop,
                            )
                            .map(ActiveGroupVeto::Custom)
                    })
                    .transpose()?
            }
            crate::loop_metric::RdoVetoPolicy::Default => {
                #[cfg(feature = "adaptive-rdo-cvvdp")]
                {
                    Some(ActiveGroupVeto::Native(ActiveVeto::new(
                        &source,
                        baseline,
                        _cvvdp_slope
                            .map(|slope| slope * 100.0 / exchange.reference_bits as f32 * share),
                    )?))
                }
                #[cfg(not(feature = "adaptive-rdo-cvvdp"))]
                {
                    Some(ActiveGroupVeto::Native(group_judge::NoVeto))
                }
            }
        };
        #[cfg(not(feature = "psy-loop"))]
        let veto: Option<ActiveGroupVeto<'_>> = {
            #[cfg(feature = "adaptive-rdo-cvvdp")]
            {
                Some(ActiveGroupVeto::Native(ActiveVeto::new(
                    &source,
                    baseline,
                    _cvvdp_slope
                        .map(|slope| slope * 100.0 / exchange.reference_bits as f32 * share),
                )?))
            }
            #[cfg(not(feature = "adaptive-rdo-cvvdp"))]
            {
                let _ = share;
                Some(ActiveGroupVeto::Native(group_judge::NoVeto))
            }
        };
        drop(source);
        let mut judge = Judge {
            metrics: GroupJudge::new(window, ranker, veto),
            memo,
        };
        polish_group(ctx, state, coding, prices, rect, &mut judge)
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    publish_groups(ctx, state, results)
}

fn group_workers(ctx: &Mode2Context<'_>) -> ((usize, usize), usize, usize, usize) {
    let blocks = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = blocks.0.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = columns * blocks.1.div_ceil(GROUP_DIM_IN_BLOCKS);
    let lane_budget = 56 * 1024 * 1024;
    let threads = crate::parallel::effective_threads();
    let workers = ctx.encoder.budget.as_ref().map_or(threads, |budget| {
        let available = budget.cap().saturating_sub(budget.used());
        threads.min((available / lane_budget).max(1) as usize)
    });
    (blocks, columns, groups, workers)
}

fn publish_groups(
    ctx: &Mode2Context<'_>,
    state: &mut FrameState<'_>,
    results: Vec<(GroupTrellisOut, Counts)>,
) -> Result<Counts> {
    check_stop(ctx.stop)?;
    let mut total = Counts::default();
    for (mut group, counts) in results {
        group.swap_into(state.transform_out);
        total.moves += counts.moves;
        total.recoded += counts.recoded;
        total.checked += counts.checked;
        total.rejected += counts.rejected;
    }
    Ok(total)
}

#[cfg(feature = "adaptive-rdo-polish")]
fn polish_cross(
    ctx: &Mode2Context<'_>,
    state: &mut FrameState<'_>,
    coding: AcCoding<'_>,
    prices: &AnsCostTable,
    slopes: CrossSlopes,
) -> Result<Counts> {
    use crate::vardct::adaptive_rdo::{Opsin, polish_area_budget};
    check_stop(ctx.stop)?;
    let source = Opsin::new(
        [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
        ctx.width,
        ctx.height,
        ctx.padded_width,
    );
    let area = polish_area_budget(source, state.params.distance, ctx.stop)?;
    let frame = polish::CrossFrame::new(ctx, state, coding, prices)?;
    let Some((rate_weight, veto_weight)) =
        slopes.weights(polish::settled_bits(ctx, state, coding, prices)?)
    else {
        return Ok(Counts::default());
    };
    let (blocks, columns, groups, workers) = group_workers(ctx);
    let capture = veto_weight.is_some()
        && !ctx.encoder.has_custom_rdo_judge()
        && super::dc_spatial::source::enabled();
    if ctx.trace {
        eprintln!(
            "extraslow_polish area_budget={area} rate_weight={rate_weight} veto_weight={veto_weight:?}"
        );
    }
    let min_window = custom_judge_min_size(ctx, veto_weight.is_some());
    let results = crate::parallel::parallel_map_bounded(groups, workers, |index| {
        check_stop(ctx.stop)?;
        let rect = GroupRect::at(index, columns, blocks);
        let window = group_window(rect, (ctx.width, ctx.height), min_window);
        let _memory = MemoryBudget::reserve_opt(
            ctx.encoder.budget.as_ref(),
            (window.width() * window.height()) as u64 * 256,
        )?;
        let bufs = frame.prepare_window(ctx, window)?;
        #[cfg(feature = "psy-loop")]
        let prepared_ranker = ctx
            .encoder
            .rdo_ranker
            .as_ref()
            .map(|judge| {
                judge.prepare_group(group_judge::region_to_patch(bufs.source_region()), ctx.stop)
            })
            .transpose()?;
        #[cfg(feature = "psy-loop")]
        let prepared_veto = match &ctx.encoder.rdo_veto {
            crate::loop_metric::RdoVetoPolicy::Custom(judge) if veto_weight.is_some() => Some(
                judge
                    .prepare_group(group_judge::region_to_patch(bufs.source_region()), ctx.stop)?,
            ),
            _ => None,
        };
        let mut judge = frame.group_from_window(
            ctx,
            window,
            &bufs,
            rate_weight,
            veto_weight,
            area,
            #[cfg(feature = "psy-loop")]
            prepared_ranker.as_deref(),
            #[cfg(feature = "psy-loop")]
            prepared_veto.as_deref(),
        )?;
        drop(bufs);
        judge.capture = capture
            .then(|| frame.capture_group(ctx, rect))
            .transpose()?;
        let group = polish_group(ctx, state, coding, prices, rect, &mut judge)?;
        Ok((group, judge.capture))
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let (groups, pixels): (Vec<_>, Vec<_>) = results.into_iter().unzip();
    let counts = publish_groups(ctx, state, groups)?;
    if let Some(veto) = veto_weight.filter(|_| capture) {
        state.transform_out.dc_polish = Some(frame.into_ac_capture(
            pixels.into_iter().flatten(),
            ctx.width,
            [rate_weight, veto],
        ));
    }
    Ok(counts)
}

fn custom_judge_min_size(ctx: &Mode2Context<'_>, include_veto: bool) -> Option<(usize, usize)> {
    #[cfg(feature = "psy-loop")]
    {
        let mut min_size: Option<(usize, usize)> = None;
        let mut fold = |sz: (u32, u32)| {
            let (w, h) = (sz.0 as usize, sz.1 as usize);
            min_size = Some(match min_size {
                Some((mw, mh)) => (mw.max(w), mh.max(h)),
                None => (w, h),
            });
        };
        if let Some(ref ranker) = ctx.encoder.rdo_ranker {
            fold(ranker.min_size());
        }
        if include_veto
            && let crate::loop_metric::RdoVetoPolicy::Custom(ref veto) = ctx.encoder.rdo_veto
        {
            fold(veto.min_size());
        }
        min_size
    }
    #[cfg(not(feature = "psy-loop"))]
    {
        let _ = (ctx, include_veto);
        None
    }
}

fn group_window(
    group: GroupRect,
    (width, height): (usize, usize),
    min_size: Option<(usize, usize)>,
) -> Rect {
    let mut x0 = (group.x * BLOCK_DIM).saturating_sub(GROUP_MARGIN);
    let mut y0 = (group.y * BLOCK_DIM).saturating_sub(GROUP_MARGIN);
    let mut x1 = ((group.x + group.w) * BLOCK_DIM + GROUP_MARGIN).min(width);
    let mut y1 = ((group.y + group.h) * BLOCK_DIM + GROUP_MARGIN).min(height);
    if let Some((min_w, min_h)) = min_size {
        if width >= min_w && x1 - x0 < min_w {
            let need = min_w - (x1 - x0);
            let grow_left = x0.min(need);
            x0 -= grow_left;
            let rem = need - grow_left;
            if rem > 0 {
                x1 = (x1 + rem).min(width);
            }
        }
        if height >= min_h && y1 - y0 < min_h {
            let need = min_h - (y1 - y0);
            let grow_up = y0.min(need);
            y0 -= grow_up;
            let rem = need - grow_up;
            if rem > 0 {
                y1 = (y1 + rem).min(height);
            }
        }
    }
    Rect { x0, y0, x1, y1 }
}

fn polish_group(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    coding: AcCoding<'_>,
    prices: &AnsCostTable,
    rect: GroupRect,
    judge: &mut impl PolishJudge,
) -> Result<(GroupTrellisOut, Counts)> {
    let mut group = GroupTrellisOut::copy_from_frame(rect, state.transform_out);
    let trellis = group_trellis(
        ctx,
        state,
        state.ac_strategy,
        coding,
        prices,
        &ctx.knobs,
        [32; 3],
    );
    let mut scratch = PolishScratch::default();
    let mut total = Counts::default();
    for ly in 0..rect.h {
        check_stop(ctx.stop)?;
        for lx in 0..rect.w {
            let (x, y) = (rect.x + lx, rect.y + ly);
            if !state.ac_strategy.is_first(x, y) {
                continue;
            }
            let predicted = core::array::from_fn(|c| {
                let plane = &group.nzeros[c];
                let top = ly
                    .checked_sub(1)
                    .map(|t| &plane[t * rect.w..(t + 1) * rect.w]);
                let row = &plane[ly * rect.w..(ly + 1) * rect.w];
                predict_from_top_and_left(top, row, lx, 32) as usize
            });
            let recode = predicted != predict_seed(&state.transform_out.nzeros, rect, x, y);
            let owner = Owner::new(
                &trellis,
                (x, y),
                state.quant_field[y * ctx.xsize_blocks + x],
                (ctx.width, ctx.height),
            );
            let bounds = (x, y, x + owner.rect.w, y + owner.rect.h);
            let dirty = block_metric_rect(ctx, state, bounds);
            let crop = judge.needs_crop().then(|| {
                let geom = reconstruction_crop(ctx, state, dirty);
                let mut crop = LocalCropBuffers::from_frame(
                    geom,
                    state.ac_strategy,
                    state.quant_field,
                    &state.cur_sharp,
                    state.cfl_map,
                    state.transform_out,
                    ctx.xsize_blocks,
                );
                if ctx.trace {
                    // The dense verification reconstructs neighbours as well.
                    // The ordinary trial reads their already-current raw pixels.
                    let left = geom.cbx0.max(rect.x);
                    let right = geom.cbx1.min(rect.x + rect.w);
                    for c in 0..3 {
                        for y in geom.cby0.max(rect.y)..geom.cby1.min(rect.y + rect.h) {
                            let base = (y - rect.y) * rect.w;
                            crop.sub_qac[c][y - geom.cby0][left - geom.cbx0..right - geom.cbx0]
                                .copy_from_slice(
                                    &group.quant_ac[c][base + left - rect.x..base + right - rect.x],
                                );
                        }
                    }
                }
                crop
            });
            let mut block = Block {
                owner,
                bounds,
                dirty,
                crop,
            };
            let counts = scratch.polish(
                judge, &mut block, ctx, state, predicted, recode, coding, prices,
            )?;
            if !recode && scratch.accepted.is_empty() {
                continue;
            }
            let (w, h) = (block.owner.rect.w, block.owner.rect.h);
            for (c, &count) in counts.iter().enumerate() {
                if recode {
                    for (i, &level) in scratch.quantizer.levels[c].iter().enumerate() {
                        let (dx, dy, k) = block.owner.slot(i);
                        group.quant_ac[c][(ly + dy) * rect.w + lx + dx][k] = level;
                    }
                }
                group.raw_nzeros[c][ly * rect.w + lx] = count as u16;
                let shifted = count.div_ceil(w * h) as u8;
                for y in ly..ly + h {
                    let base = y * rect.w + lx;
                    group.nzeros[c][base..base + w].fill(shifted);
                }
            }
            if !recode {
                for &(dx, dy, k, change) in &scratch.accepted {
                    group.quant_ac[change.channel][(ly + dy) * rect.w + lx + dx][k] = change.to;
                }
            }
            total.moves += scratch.accepted.len();
            total.recoded += usize::from(recode);
        }
    }
    (total.checked, total.rejected) = judge.veto_trials();
    Ok((group, total))
}

fn predict_seed(grid: &[Vec<Vec<u8>>; 3], group: GroupRect, x: usize, y: usize) -> [usize; 3] {
    core::array::from_fn(|c| {
        let plane = &grid[c];
        let range = group.x..group.x + group.w;
        let top = (y > group.y).then(|| &plane[y - 1][range.clone()]);
        predict_from_top_and_left(top, &plane[y][range], x - group.x, 32) as usize
    })
}

#[derive(Default)]
struct PolishScratch {
    quantizer: Quantizer,
    options: Vec<Move>,
    ranked: [Vec<Move>; 3],
    scored: Vec<(Move, f32)>,
    accepted: Vec<(usize, usize, usize, Move)>,
}

impl PolishScratch {
    fn polish(
        &mut self,
        judge: &mut impl PolishJudge,
        block: &mut Block<'_>,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        predicted: [usize; 3],
        recode: bool,
        coding: AcCoding<'_>,
        prices: &AnsCostTable,
    ) -> Result<[usize; 3]> {
        let size = block.owner.size();
        let covered = block.owner.cx * block.owner.cy;
        let (x, y, _, _) = block.bounds;
        let mut counts = core::array::from_fn(|c| state.transform_out.raw_nzeros[c][y][x] as usize);
        if recode {
            // A changed causal predictor invalidates the banded incumbent.
            // Refresh only this owner before pricing its polish proposals.
            self.quantizer.quantize(&block.owner, predicted);
            for (c, count) in counts.iter_mut().enumerate() {
                let levels = &self.quantizer.levels[c];
                *count = count_nonzero_except_llf(block.owner.cx, block.owner.cy, levels) as usize;
            }
        } else {
            for c in 0..3 {
                self.quantizer.source[c].resize(size, 0.0);
                self.quantizer.levels[c].resize(size, 0);
                gather_coefficients(
                    block.owner.cx * BLOCK_DIM,
                    block.owner.transpose(),
                    &mut self.quantizer.levels[c],
                    |dx, dy| &state.transform_out.quant_ac[c][y + dy][x + dx],
                );
            }
            self.quantizer.load_source(&block.owner, None);
            block
                .owner
                .subtract_chroma(&mut self.quantizer.source, &self.quantizer.levels[1]);
        }
        judge.start_owner(block, ctx, state, &self.quantizer, recode)?;
        let budget = PolishBudget::for_block(covered, judge.area_budget());
        self.accepted.clear();
        let channel_order = [1, 0, 2];
        let mut reprice = [true; 3];
        for _ in 0..budget.rounds {
            // The transform, source coefficients, and incoming predictors
            // are fixed during this owner's polish. A winning move only
            // changes the rate-ranked proposals in its own channel.
            for c in channel_order {
                if !core::mem::take(&mut reprice[c]) {
                    continue;
                }
                self.ranked[c].clear();
                let quote = block.quote(
                    c,
                    predicted[c],
                    &self.quantizer.source[c],
                    covered,
                    coding,
                    prices,
                );
                quote.nominate(
                    &self.quantizer.levels[c],
                    counts[c],
                    block.owner.distance,
                    block.owner.lambda,
                    budget,
                    &mut self.options,
                    &mut self.ranked[c],
                );
            }
            self.scored.clear();
            for &change in channel_order.iter().flat_map(|&c| &self.ranked[c]) {
                let delta = judge.trial(block, ctx, state, change)?;
                if delta < ACCEPT {
                    self.scored.push((change, delta));
                }
            }
            self.scored.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut winner = None;
            for (i, &(change, _)) in self
                .scored
                .iter()
                .take(judge.shortlist().min(budget.cv_tries))
                .enumerate()
            {
                if judge.accept(block, ctx, state, change, false)? {
                    winner = Some((i, change));
                    break;
                }
            }
            let Some((best_index, best)) = winner else {
                break;
            };
            self.record(block, &mut counts, best);
            reprice[best.channel] = true;

            let mut tries = 0;
            let mut touched = [(best.channel, best.index); 5];
            let mut kept = 1;
            for i in 0..self.scored.len() {
                if tries == budget.extra_tries {
                    break;
                }
                if i == best_index {
                    continue;
                }
                let (mut change, _) = self.scored[i];
                let c = change.channel;
                if touched[..kept].contains(&(c, change.index)) {
                    continue;
                }
                change.bits = {
                    let quote = block.quote(
                        c,
                        predicted[c],
                        &self.quantizer.source[c],
                        covered,
                        coding,
                        prices,
                    );
                    quote.bits(&self.quantizer.levels[c], counts[c], Some(change))
                        - quote.bits(&self.quantizer.levels[c], counts[c], None)
                };
                if change.bits > MAX_COST_BITS {
                    continue;
                }
                tries += 1;
                if judge.accept(block, ctx, state, change, true)? {
                    self.record(block, &mut counts, change);
                    reprice[c] = true;
                    touched[kept] = (c, change.index);
                    kept += 1;
                }
            }
        }
        Ok(counts)
    }

    fn record(&mut self, block: &Block<'_>, counts: &mut [usize; 3], change: Move) {
        let c = change.channel;
        let (dx, dy, slot) = block.owner.slot(change.index);
        self.quantizer.levels[c][change.index] = change.to;
        counts[c] = change.nonzero_after(counts[c]);
        self.accepted.push((dx, dy, slot, change));
    }
}

impl Block<'_> {
    fn quote<'a>(
        &'a self,
        c: usize,
        predicted: usize,
        source: &'a [f32],
        covered: usize,
        coding: AcCoding<'_>,
        prices: &'a AnsCostTable,
    ) -> Quote<'a, impl Fn(usize, u32) -> f32 + use<'a>> {
        Quote {
            input: self.owner.channel(c, predicted, source),
            covered,
            contexts: coding.contexts.num_ctxs,
            price: |ctx, value| prices.token_bits(ctx, value),
        }
    }
}
